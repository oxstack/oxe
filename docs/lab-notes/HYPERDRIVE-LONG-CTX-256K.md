# Hyperdrive Wave 2 — long-context KV at 128K and 256K

## Configuration

Use `oxe-server --engine oxe --model MODEL.gguf --ctx-size 262144 --oxe-kv-quant q4_0` for mixed Q8_0 keys and Q4_0 values. Use `q8_0` for Q8_0 on both sides or `f16` for half precision. The combined flag overrides the two cache-type flags and inherited `OXE_KV_TYPE`. Without overrides the native engine keeps F16 except for aligned Nanbeige heads, which keep Q8_0. The existing Qwen4 engine accepts Q8_0 and mixed Q4_0, defaulting to Q8_0.

Quantization is lossy relative to F16. Each choice defines a separate target. Strict verification and prompt prefill use that target. Changing a request suffix never changes the storage format. The trained context in the GGUF still limits capacity. Reserve generation room inside it, for example 261120 input positions and 1024 output positions at 256K. No full-length hardware run is claimed here.

## Exact payload and scan arithmetic

For each layer, KV head and position, D=128 means four blocks per side. F16 uses 256 bytes per side. Q8_0 uses 4 × (2 + 32) = 136 bytes. Q4_0 uses 4 × (2 + 16) = 72 bytes. Each packed block includes a binary16 scale. Multiply the K+V sum by logical attention layers and KV heads. These are contiguous payload sizes and the ideal bytes read by one dense scan, excluding padding, allocator metadata, indexes, recurrent state, scratch, repeated loads and writes.

| Geometry and K/V | Bytes/position | Bytes/256 positions | 131072 GiB | 262144 GiB |
| --- | ---: | ---: | ---: | ---: |
| MiniCPM5 28 × 2, F16/F16 | 28672 | 7340032 | 3.5 | 7 |
| MiniCPM5 Q8/Q8 | 15232 | 3899392 | 1.859375 | 3.71875 |
| MiniCPM5 Q8/Q4 | 11648 | 2981888 | 1.421875 | 2.84375 |
| Nanbeige 44 × 8, F16/F16 | 180224 | 46137344 | 22 | 44 |
| Nanbeige Q8/Q8 | 95744 | 24510464 | 11.6875 | 23.375 |
| Nanbeige Q8/Q4 | 73216 | 18743296 | 8.9375 | 17.875 |
| Qwen4 QSA 10 × 2, D=256, Q8/Q8 | 10880 | 2785280 | 1.328125 | 2.65625 |
| Qwen4 QSA Q8/Q4 | 8320 | 2129920 | 1.015625 | 2.03125 |

MiniCPM5 mixed saves 2231369728 bytes per scan at 128K and 4462739456 bytes at 256K. The reduction from F16 is 59.375% (2.462× smaller) and from Q8/Q8 is 23.529%. At a hypothetical 20 full scans/s, 256K costs 140 GiB/s F16, 74.375 GiB/s Q8/Q8 or 56.875 GiB/s mixed. Actual DRAM traffic and decode throughput need counters on silicon. Q4/Q4 would occupy 1.96875 GiB for MiniCPM5 at 256K and is outside the implemented formats.

Nanbeige repeats weight blocks across loops but keeps separate logical KV. At 256K its mixed payload alone consumes 17.875 GiB. A 32 GiB label cannot guarantee admission. Qwen4 uses sparse selection and an optional NVMe pager. Its table rows count the full logical K/V payload. The pooled index adds 64 bytes per layer per position plus the raw tail ring. Resident pager frames and selected-row traffic depend on the workload.

## Storage, verification and recovery

- Native `model/src/engine.rs` uses demand-paged mappings. Packed offsets are layer, head, position, block. F16 V stays transposed. Reset clears each packed head through its written high-water mark. Linux fork copies live ranges into a sealed memfd and maps private followers. A write to a shared page can incur a private page charge.
- `engine/kv8.rs` keeps the Q8 key scorer. Mixed V uses signed-extremum Q4_0 blocks with low and high nibbles separated by 16 channels. The output kernel expands at most 256 positions × 32 dimensions at a time into existing thread scratch and runs the F16 dot tile. Tree verification shares complete prefix tiles and gathers the branch tail in ancestor order. Q8-only fused V, Vulkan and NPU attention paths exclude mixed storage. There is no new hand-written NEON kernel.
- Native state writes preserve raw packed bytes. The server embeds the engine layout (`f16kv`, `kv=kv8`, `kv=k8v4`) in the identity for prefix files, parked sessions and chained 256-token state blocks. A checkpoint includes the final partial block and recurrent snapshot. Restore requires matching identity at the store boundary. Raw row streams carry no independent tag. Fast-mode taint rules are unchanged. Native disk parking restores a prefix before use. It does not stream cold dense attention pages during decode.
- Qwen4 already selects V row width in `qwen4exp/src/graph.rs` and `csrc/flash_graph.cpp`. Its segmented and compact identities include the V format. The existing QSA pager owns the SSD archive and RAM frame budget independently of native COW slots.

## Admission and evidence

At native capacity ≥131072 the server samples the minimum of Linux MemAvailable and remaining bytes under every finite cgroup v2 ancestor. Missing counters fail closed. Before loading weights it estimates one lane from the source file and descriptor. Before serving it checks actual weight and state/KV mappings, draft weights and KV, scratch for retained thread pools, session RAM and a 5 GiB reserve for desktop, drivers and transient allocations. The reserve is a policy estimate. Device heaps and other processes can change after sampling.

Primary admission checks remaining growth through prompt plus output limit, or full capacity for unbounded output. Anonymous positions already charged can be reused. Shared prefixes are charged for replacement. Extra lanes include outstanding commitments, scratch, partial pages at both ends of strided rows and recurrent state. Fork checks include transient prefix copies and private tails. Insufficient room declines extra work to serial scheduling or refuses the request. The service must still enforce `MemorySwapMax=0`. Admission samples cannot guarantee OOM immunity.

Portable checks on x86_64 used deterministic 32-channel noise, an all-ones query and a boosted key at position 98311. At both 131072 and 262144 positions all three formats retrieved that key with over 90% softmax mass. Q8/Q8 and Q8/Q4 had maximum absolute attention score error 0.0094982 against F16. Output cosines were 0.9999956 and 0.9980155 respectively. This uses a scalar reference Q8 writer and the production Q4 codec. It measures attention scores and outputs only. Vocabulary logits, natural-language retrieval and end-to-end performance remain unmeasured.

```sh
cargo test --locked -p model -p server --lib mixed_kv -- --nocapture
OXE_PF_ATTN=tiled cargo test --locked -p oxe-cli --test admission
```

On each Snapdragon target, run the model tests for state blocks, tree commits and multi-slot forks, then measure cold and warm generation with the actual model and draft under the service cgroup. Record prompt/output lengths, exact GGUF identity, VmHWM, memory.events, memory.swap.current, faults, TTFT, sustained decode, idle CPU and request overhead. Repeat after rewind, eviction and restart. No X Plus or X Elite zero-swap or speed result has been verified in this checkout.
