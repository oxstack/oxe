# Apple M4 Pro Metal prefill experiments for v0.7.1

**Keep the existing server defaults.** llama.cpp Metal led whole-prompt prefill on all four summaries. MiniCPM5 strict reached 325.1 tok/s at 2,129 tokens, short of the 1,000 tok/s target. The experimental matrix graph changed logits and remains isolated from strict inference, prefix reuse and disk caches.

[Implementation](https://github.com/oxstack/oxe/commit/b74e56e70c8473f25fca0c80fbe6d019cd63cc24) · [Raw timings, counters and SHA-256 digests](V071-APPLE-M4-PRO-METAL-PREFILL.json) · [Original protocol](V070-APPLE-M4-PRO-VS-LLAMACPP.md)

## HTTP comparison

Apple M4 Pro, 8 performance and 4 efficiency cores, 48 GiB unified RAM, macOS 27.2.1 arm64. These are development measurements. The branch still reports version 0.7.0. The new Metal graph and grouped matrix kernels are research paths. No HTTP row uses them.

Each cell is one run in tok/s. PP covers every uncached prompt token. TG covers summary decode (64 tokens). The other rows show decode for prose (128), Rust LRU (160), and identical cold and warm Rust edits (192 each). The warm request reused the whole prompt in oxe. llama Metal processed one remaining token on Nanbeige and MiniCPM5 and four on Qwen4. The relaxed modes can change generated text. Prompt processing remains strict.

The v0.7.0 column is a fresh replay of the pinned reference. The other oxe columns use the branch. The JSON also records the reference plain, fast and turbo runs. Peak RSS includes startup and can omit GPU allocations. The Nanbeige plain control was repeated in isolation after an earlier run overlapped an expert test. Only the isolated run is shown.

**16/16 strict responses matched same-build plain CPU on each build.** All 16 strict response hashes also agreed across builds. For each request, the compact request JSON digest, raw UTF-8 assistant content SHA-256, usage and finish reason agreed. This covers the 15 original requests and one additional MiniCPM5 summary. It does not establish logit equality, sampled parity or cross-engine output equality.

Strict decode beat llama Metal on all six edits. Cold wall time still favored llama Metal for Nanbeige and MiniCPM5. Timings below run from HTTP submission through the complete non-streaming response, in milliseconds.

| Model | Strict cold | Metal cold | Strict warm | Metal warm |
|---|---:|---:|---:|---:|
| Nanbeige | 10,335 | 8,381 | 2,185 | 5,550 |
| MiniCPM5 | 4,352 | 3,165 | 937 | 2,103 |
| Qwen4 | 4,825 | 6,219 | 1,155 | 4,500 |

Across 48 branch requests with drafts, median queue, chat rendering and tokenization times were 0.010, 0.072 and 0.007 ms. Maxima were 0.094, 1.800 and 1.236 ms. This direct HTTP run excludes SSE and proxy overhead.

## Nanbeige4.3-3B Q6_K + DFlash2 Q4_K_M

| Workload | v0.7.0 strict | Plain | Strict | :fast | :turbo | llama Metal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,414 summary PP | 139.5 | 154.8 | 136.2 | 136.1 | 140.6 | 346.5 |
| 2,414 summary TG | 32.2 | 31.5 | 30.9 | 35.2 | 25.6 | 32.9 |
| Prose | 41.1 | 36.7 | 41.9 | 29.9 | 28.3 | 35.8 |
| Rust LRU | 35.4 | 36.6 | 37.4 | 29.3 | 29.8 | 35.6 |
| Cold edit | 55.8 | 34.0 | 54.4 | 47.9 | 51.0 | 35.0 |
| Warm edit | 90.2 | 33.5 | 88.0 | 94.6 | 94.9 | 34.6 |

Peak process RSS was 4.64 GiB for plain, 6.20 GiB for the shared draft process and 6.40 GiB for llama Metal. The draft process used 0.0% CPU over five idle seconds.

## MiniCPM5-15B-A2.5B Q4_K_M + DSpark

| Workload | v0.7.0 strict | Plain | Strict | :fast | :turbo | llama Metal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,129 summary PP | 328.3 | 322.1 | 325.1 | 328.1 | 334.0 | 885.1 |
| 2,129 summary TG | 51.0 | 67.9 | 53.7 | 64.9 | 69.7 | 86.8 |
| Prose | 100.5 | 115.7 | 108.7 | 89.1 | 142.4 | 96.7 |
| Rust LRU | 103.1 | 119.1 | 108.1 | 98.4 | 124.1 | 96.6 |
| Cold edit | 131.5 | 88.7 | 116.5 | 127.6 | 173.2 | 91.3 |
| Warm edit | 201.4 | 92.4 | 205.3 | 193.2 | 151.1 | 91.5 |
| 3,942 summary PP | 284.1 | 275.9 | 280.7 | 283.1 | 285.5 | 823.8 |
| 3,942 summary TG | 74.2 | 93.8 | 86.7 | 60.4 | 57.8 | 81.6 |

Peak process RSS was 11.22 GiB for plain, 12.13 GiB for the shared draft process and 9.08 GiB for llama Metal. The draft process used 0.0% CPU over five idle seconds.

## Qwen4-35B-A3B UD-Q4_K_S + DFlash2 BF16

| Workload | v0.7.0 strict | Plain | Strict | :fast | :turbo | llama Metal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5,548 summary PP | 211.3 | 209.7 | 210.0 | 258.4 | 252.0 | 555.2 |
| 5,548 summary TG | 59.6 | 34.2 | 58.7 | 77.1 | 88.0 | 41.9 |
| Prose | 50.9 | 33.9 | 50.5 | 59.3 | 59.6 | 42.6 |
| Rust LRU | 66.4 | 34.9 | 70.0 | 101.8 | 99.0 | 43.0 |
| Cold edit | 150.5 | 36.3 | 154.8 | 148.7 | 152.5 | 42.6 |
| Warm edit | 167.5 | 36.4 | 166.5 | 162.4 | 166.7 | 42.9 |

Peak process RSS was 21.64 GiB for plain, 23.08 GiB for the shared draft process and 22.38 GiB for llama Metal. The draft process used 0.0% CPU over five idle seconds.

## Why the new paths stay experimental

### Hybrid server

One extra strict summary request per model with `OXE_METAL=on` allowed Metal panels alongside eligible SME2 paths. These settings permit CPU fallback. Each response SHA-256 matched its plain control. The run showed lower decode on all three models. Single-run differences include scheduling and cache variation.

| Summary | Auto PP | Hybrid PP | Auto TG | Hybrid TG |
|---|---:|---:|---:|---:|
| Nanbeige | 136.2 | 144.5 | 30.9 | 24.9 |
| MiniCPM5 | 325.1 | 341.8 | 53.7 | 40.8 |
| Qwen4 | 210.0 | 200.9 | 58.7 | 56.4 |

### Resident Nanbeige graph

Same 2,414 summary IDs as HTTP, one unaudited run per mode. PP includes prompt feature ingestion. TG counts 64 further IDs after the first prediction, with 20 eight-row verification rounds. Loading, pipeline compilation and HTTP are outside the timer. The CPU row uses integer Metal verification too.

| Prefill / verify | PP tok/s | TG tok/s | 65-ID SHA-256 vs CPU prefill |
|---|---:|---:|---|
| CPU / integer | 137.78 | 5.65 | Control |
| FP16 / integer | 212.30 | 5.68 | Match |
| BF16 / BF16 | 212.37 | 6.10 | Different |

A separate FP16 prefill audit matched all 65 CPU top-1 predictions along the generated trajectory. The logits failed the bitwise check, with maximum absolute difference 1.7302 and mean KL 0.002151. The audit compares the two engines at shared prefixes and does not qualify the graph for strict use.

The matrix path streams 32 keys per eight queries, retaining the online softmax and FP32 output accumulators on chip. The BF16 mode uses BF16 projection operands. Both modes use FP16 attention tiles. Verification still reads the integer KV cache. A separate short 406-token probe with integer prefill and integer verification matched 63 of 65 CPU top-1 predictions.

### Expert projections and recurrence

On the 2,129-token MiniCPM5 input, an eight-thread CPU `prefill-bench --profile` probe attributed 28.8% of thread time to routed gate/up projections, 14.1% to routed down projections and 26.3% to attention. The projection stages before and after attention took 13.9% and 7.4%. These phase shares include barrier waits and come from a separate diagnostic run during testing.

The grouped projection gathers FP32 inputs by token ID, unpacks the CPU weight cache into FP16 tiles and accumulates in FP32. Each dispatch maps packed weights without copying them. The harness still stages inputs and reads results back. The 64 MiB output cap splits down projections into two submissions.

| Checkpoint | Synthetic routing, 64 rows per expert | Experts | Median ms |
|---|---|---:|---:|
| MiniCPM5 | Q4_K gate | 160 | 13.160 |
| MiniCPM5 | Q4_K down | 160 | 18.380 |
| MiniCPM5 | Q6_K down | 160 | 21.208 |
| Qwen4 | Q4_K gate | 256 | 15.156 |
| Qwen4 | Q5_K down | 256 | 26.198 |

These are single projections using actual weights. Three measured calls follow one warm-up. Packing is excluded. Three sampled output coordinates per expert had maximum absolute error divided by the sum of absolute products of 0.0000421 or less. The separate identity tests include an empty expert, repeated tokens, partial tiles and Q8_0.

The Qwen4 GDN fixture uses 37 synthetic positions, 16 key heads, 32 value heads and width 128. It supplies decay and beta directly. The GPU output and final state matched the CPU reduction bitwise. The separate attention fixture checked 48 heads at five prefix offsets through 4,096 positions against a double-precision reference. Maximum absolute error was 0.000202.

MiniCPM5 and Qwen4 still lack end-to-end resident graphs. The isolated kernels do not implement the full routing, QSA indexer, convolution, IQ4_XS expert path or a production KV and recurrent-state handoff. No new server setting was added.

## Reproduction

1. Build [v0.7.0 reference](https://github.com/oxstack/oxe/commit/23cf397a257f3be137d6a7fd8fc401727914c9f6) and this branch separately with the [production ggml cache](V070-MACOS-APPLE-M4-PRO.md) and `cargo build --release --locked -p server --features flash --bin oxe-server`. Build [llama.cpp](https://github.com/ggml-org/llama.cpp/commit/a4b2f3b199bf8aef260b04c13ddddad32225a0ea) in Release with native CPU and Metal enabled.
2. Use the arguments, model files, environment, templates and request options in the [v0.7.0 manifest](V070-APPLE-M4-PRO-VS-LLAMACPP.json). Start one server at a time. Use the primary prewarmed Qwen4 entries. Wait for all 40 layers before sending requests. Keep a single speculative process for strict, fast and turbo in that order. No OS cache flush. Run the 3,942-token MiniCPM5 extension last for each server, in its own session per mode. It uses the 2K summary template with the first 14,000 characters of the same pinned source. Verify the compact sorted-key UTF-8 JSON request hashes.
3. Use `/apply-template` with `return_tokens=true` to obtain the Nanbeige summary IDs. Write the integers separated by spaces to `prompt.ids`. The graph accepts 9–4,025 IDs, reserves space for verification and rounds storage up to 64 positions. One target submission spans all 44 logical layers. Weights are mapped into shared Metal storage. The graph retains its KV, while CPU DFlash2 consumes five copied feature taps. CPU prefill seeds the graph by copying KV. Neither handoff populates the production server's cache.
4. Run these commands from the checkout with the three model paths and Nanbeige draft path set. The final audit exits unsuccessfully on drift.

```sh
clang++ -O2 -std=c++17 -fobjc-arc -framework Foundation -framework Metal \
  tools/lab/macos/metal_prefill.mm -o /tmp/metal-prefill-check
/tmp/metal-prefill-check
cargo test --locked -p kernels-sys --lib metal:: -- --ignored
cargo build --release --locked -p oxe-metal --example metal_graph \
  -p kernels-sys --example metal_routes
target/release/examples/metal_routes "$MINICPM"
target/release/examples/metal_routes "$QWEN_SHARD_1"
graph=target/release/examples/metal_graph
for mode in gpu-prefill gpu-bf16 cpu-prefill; do
  "$graph" "$NANBEIGE" "$DRAFT" "$mode" prompt.ids
done
OXE_TRIPLE_AUDIT=1 "$graph" "$NANBEIGE" "$DRAFT" gpu-prefill prompt.ids
```
