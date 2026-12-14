# Phase-by-phase Vulkan FFN experiment on Apple M2 Linux

14 December 2026 · experimental build based on `e272ed9` · aarch64 Linux · Apple M2 (4P + 4E, 16 GiB unified memory), G14G B0, Mesa Borealis. The Vulkan backend reported a 32-wide subgroup, 32 KiB shared memory and KHR cooperative matrices. The selected tuple uses 8×8×8 FP16 inputs and FP32 accumulation.

**Keep strict inference on CPU for these FFNs.** The GPU path changes activation quantization, reduction order and SwiGLU rounding. A matching greedy winner on one step cannot qualify that math for strict sampling, speculative acceptance or KV reuse. The isolated generator accepts `OXE_LLM_VULKAN=on` with the `llm-vulkan` feature. Unset, `off` and `auto` use CPU. The normal engine and server never attach this backend. Snapdragon placement and NPU prefill are unchanged.

## Scope and memory

The installed [GGUFs and their hashes](APPLE-M2-OXE-VS-LLAMACPP.json) are Nanbeige4.3-3B-Q6_K and MiniCPM5-15B-A2.5B-Q4_K_M. The latter is the model behind the earlier 85.1 tok/s llama.cpp comparison. No 8B-A1B GGUF was present. This run uses the target alone and synthetic token IDs. No chat template, HTTP, sampling, draft generation or prefix store participates.

- Rust checks packed sizes, formats, row multiples, expert IDs, signed shader indices and device storage limits. Admission stops at the first unsupported layer or the smaller of 512 MiB and one eighth of MemAvailable for weights. Activations and output scratch have separate bounded allocations. The CPU retains the file-backed repack. The GPU gets a **one-time host copy** of original GGUF blocks into mapped, device-local, coherent memory. This avoids transfers during inference but still consumes extra RAM.
- One resident queue reuses a recorded command buffer. Its first indirect dispatch computes gate and up together and writes only SwiGLU. A compute write-to-read barrier precedes down projection. A host barrier and one fence publish the result. Each admitted FFN batch uses one submit within capacity. Large route lists split into bounded batches. Other transformer operations, including attention, GDN where present, norms, residuals, and the output head stay on CPU. A full-transformer GPU implementation would also need resident KV and recurrent state, rollback and exact target attention. That comparison remains unmeasured.
- Decode reduces across a subgroup on Borealis. A portable shared-memory reduction covers devices without the required cooperative tuple. Cooperative panels share a decoded weight tile across 8 or 32 rows. The MoE path sorts routes by expert, pads complete panels when worthwhile, then scatters to the original token and route slots for the CPU sum. Decode workers can run the shared expert while worker zero waits for routed work. Padding and per-FFN synchronization cost time.
- No Metal or MTPLX implementation was used. The clean-room design follows the command batching and expert reuse ideas in the cross-silicon audit. Adreno execution has not been measured.

## Phase qualification

The phase runner resets before each pass. Decode and verification replay the same 64-token CPU prefix and evaluate the next consecutive IDs without committing a candidate. Prefill starts empty. The prompt starts at ID 1024. All 512 tested embedding rows contain nonzero data in both files. We discarded the initial sweep starting at ID 101 because Nanbeige had all-zero embedding rows for its first 16 inputs and 30 of 64. The harness rejects zero-norm comparisons. Each shape warms both paths, then times one CPU and one hybrid pass. Decode uses CPUs 7–4. Prefill and wide verification use all eight cores. Verify rows/s counts scored target rows, not generated or accepted draft tokens. The verify pass exercises the target kernel used by multi-row speculation without running DSpark or DFlash2.

ULP is maximum distance in sign-ordered binary32 encodings, counting signed zero separately. Sign changes across zero can produce large distances. Cosine is over concatenated logits in f64. Top-1 counts all verify lanes or the final prompt row. Submits count successful FFN submissions inside the timed phase. Timings exclude loading and pipeline construction. Final comparisons ran sequentially under a user scope with `MemorySwapMax=0`. Process RSS includes mapped CPU weights and does not necessarily account for all driver allocations.

| Model | Phase | Rows | CPU rows/s | Hybrid rows/s | Submits | Max ULP | Cosine | Top-1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Nanbeige | decode | 1 | 7.56 | 6.25 | 6 | 2072640449 | 0.999965456 | 1/1 |
| Nanbeige | verify | 8 | 30.78 | 16.66 | 6 | 2081497976 | 0.999935669 | 8/8 |
| Nanbeige | verify | 16 | 34.12 | 20.54 | 6 | 2081497976 | 0.999942022 | 16/16 |
| Nanbeige | verify | 32 | 34.76 | 28.55 | 6 | 2084177523 | 0.999943635 | 32/32 |
| Nanbeige | prefill | 16 | 68.71 | 26.39 | 6 | 2095757179 | 0.999706504 | 1/1 |
| Nanbeige | prefill | 64 | 88.34 | 51.89 | 6 | 2088484083 | 0.999807537 | 1/1 |
| Nanbeige | prefill | 256 | 83.16 | 52.34 | 6 | 2082669642 | 0.999911078 | 1/1 |
| Nanbeige | prefill | 512 | 80.71 | 50.30 | 6 | 2080709309 | 0.999931517 | 1/1 |
| MiniCPM5 | decode | 1 | 18.84 | 21.96 | 2 | 2092326497 | 0.998632899 | 0/1 |
| MiniCPM5 | verify | 8 | 73.04 | 40.70 | 2 | 2107152321 | 0.997750196 | 6/8 |
| MiniCPM5 | verify | 16 | 35.75 | 50.40 | 2 | 2107221061 | 0.997318536 | 11/16 |
| MiniCPM5 | verify | 32 | 90.83 | 62.16 | 2 | 2109918821 | 0.997210559 | 25/32 |
| MiniCPM5 | prefill | 16 | 61.13 | 48.85 | 2 | 2109726745 | 0.996351876 | 1/1 |
| MiniCPM5 | prefill | 64 | 166.56 | 97.25 | 2 | 2102168233 | 0.997684807 | 1/1 |
| MiniCPM5 | prefill | 256 | 188.63 | 128.85 | 4 | 2109504005 | 0.984174134 | 1/1 |
| MiniCPM5 | prefill | 512 | 197.52 | 125.40 | 6 | 2110246813 | 0.994485500 | 1/1 |

None of the 16 measurements achieved zero ULP. Nanbeige matched all 56 wide verify winners, yet each width was slower with the GPU. MiniCPM5 matched 42 of 56. Its isolated one-row and 16-row hybrid timings were faster, but the one-row winner changed and five of the 16 winners differed. The one-row phase uses a fixed next input, whereas the greedy test feeds back the model’s own winner. These single measurements do not establish a durable speed advantage.

The image GEMM result did not carry over to prefill. Both models still spend most layers on CPU. Each accelerated FFN crosses the queue boundary and leaves the CPU team waiting for device output. MiniCPM5 additionally computes padded route rows. Dense cooperation and routed staging therefore need to earn their cost at the whole-phase level before deployment.

## Whole greedy runs

Separate four-P-core runs warm the full trajectory, reset state, prefill IDs 1024–1087 and take 16 greedy steps. PP and TG are prompt and decode tok/s. Each SHA-256 covers the prefill winner followed by the 16 decode winners as little-endian u32 IDs. Decode GB/s divides logical packed panel bytes by host submit-through-fence time. The metric includes synchronization and does not measure physical DRAM traffic.

| Model | Backend | PP64 | TG16 | Top-1 | Decode GB/s |
|---|---|---:|---:|---:|---:|
| Nanbeige | CPU | 70.153 | 7.566 | 13 | — |
| Nanbeige | Hybrid | 46.898 | 6.231 | 13 | 12.65 |
| MiniCPM5 | CPU | 138.076 | 26.989 | 666 | — |
| MiniCPM5 | Hybrid | 79.139 | 21.925 | 666 | 7.22 |

- Nanbeige CPU `d4b2d2ee94399777e0bdf32d1035e8b0a82ebeeda6be83a2dc00de741baed49d`
- Nanbeige Hybrid `7349b879de12a35ff564c89854850c0f229964722c498e742d6782470b60a321`
- Nanbeige resident FFNs cover 6 plan layers and 495,710,208 packed bytes. First logits and trajectory give `max_ulp=2088484083 cosine=0.9998075367 equal_ids=2/17`. Peak process RSS was 3884.0 MiB for the phase sweep and 3621.9 MiB for the combined greedy comparison.
- MiniCPM5 CPU `e09fed9f53593dbdb92ac7e1aa911a74ab5654866bd1f4bbd7672d05b660ff1e`
- MiniCPM5 Hybrid `699f06238b7171ee5c44b3b680a3fa5b73d8d2ea8373d5c9b5429dcd9b7fc1ce`
- MiniCPM5 resident FFNs cover 2 plan layers and 359,006,208 packed bytes. First logits and trajectory give `max_ulp=2102168233 cosine=0.9976848069 equal_ids=5/17`. Peak process RSS was 7822.0 MiB for the phase sweep and 6980.9 MiB for the combined greedy comparison.

## llama.cpp Vulkan control

[llama.cpp build](https://github.com/ggml-org/llama.cpp/commit/330962f16de2aa57a27a5a7ba391675f29841302), GGML_VULKAN enabled. llama-bench uses its own input generator and separate PP and TG tests. Compare these as shape controls. The token histories differ. Two repetitions, mapped GGUF, eight CPU threads for PP, four P cores for TG. Nanbeige requests all layers, MiniCPM5 requests 16 of 29. The latter required explicit mmap here. Automatic loading allocated a large Vulkan host buffer and failed to reserve the compute buffer even after reducing offload to eight layers.

| Model | PP16 | PP64 | PP256 | PP512 | TG16 |
|---|---:|---:|---:|---:|---:|
| Nanbeige | 41.25 ± 0.28 | 80.40 ± 0.06 | 92.65 ± 0.00 | 90.90 ± 0.10 | 9.57 ± 0.09 |
| MiniCPM5 | 17.97 ± 5.03 | 41.84 ± 0.80 | 116.67 ± 0.06 | 160.09 ± 0.10 | 5.61 ± 2.62 |

The MiniCPM5 TG16 control varied sharply. A fresh five-repetition run with the same settings and `-r 5` returned **13.68 ± 6.29 tok/s**. Retain both results and avoid inferring a stable speed ratio from either short run. No crossover here is evidence for a strict GPU default.

## AGX kernel investigation

With the Mesa shader cache disabled, the final cooperative compute shader reported 2,109 instructions, 97 GPRs, 148 uniforms, 0 scratch and 0 spills/fills. The AIR dump shows four-component device loads and SIMD reductions. Each cooperative K step still stages fragments through shared memory and synchronizes the subgroup. The image engine’s already-dense FP16 throughput does not predict the cost of unpacking GGUF blocks inside this loop.

The synthetic FFN has 2,048 input and 8,192 hidden channels, one warm-up and 12 timed submissions. One row per dispatch showed the following logical GB/s during development. Background compilation was active, so treat these as exploratory. The vector trial used two or three aligned 128-bit loads and subgroup shuffles per 32-byte strip. The retained variant reads Q4_K headers as aligned uvec4, consumes both nibbles of each code byte, extracts four Q6_K values per high byte and uses direct Q8_0 reads. Repacking larger shared-memory strips also lost throughput.

| Format | Initial | Vector trial | Retained | Relative L2, 1 row | 8 rows | 32 rows |
|---|---:|---:|---:|---:|---:|---:|
| Q4_K | 3.60 | 3.84 | 11.17 | 7.51e-7 | 3.35e-4 | 3.48e-4 |
| Q6_K | 15.63 | 7.17 | 15.17 | 4.98e-7 | 4.44e-4 | 4.44e-4 |
| Q8_0 | 9.96 | 6.39 | 9.94 | 5.78e-7 | 3.64e-4 | 3.70e-4 |

The numerical test uses a separate deterministic two-expert fixture with 256 input and 512 hidden channels. It selects expert 1 and compares the complete FFN against CPU GGUF dequantization and float dot products. This checks block addressing and arithmetic independently of the engine’s activation quantization. All nine cases passed. With cooperative code omitted, the portable Q8_0 path on Borealis returned 374.30194 vs 374.302 for eight rows of constant input (256 inputs of 1/256, 512 hidden channels, unit weights). The 70–85 GB/s goal remains open.

## Reproduction

Use a Vulkan loader, glslangValidator with cooperative matrix support, and the repository CI Rust toolchain (1.100.1). Run models sequentially. The example deliberately compares CPU and Vulkan. Its phase mode explicitly attaches the GPU only to the evaluated phase.

```sh
cargo build --release -p model --features llm-vulkan --example vulkan_llm
cargo test --release -p model --features llm-vulkan --lib packed_ffn_vs_dequantized -- --ignored --nocapture
AGX_MESA_DEBUG=shaders,shaderdb MESA_SHADER_CACHE_DISABLE=true \
  cargo test --release -p model --features llm-vulkan --lib packed_ffn_vs_dequantized -- --ignored --nocapture
cargo test --release -p oxe-gpu --features image packed_bandwidth -- --ignored --nocapture
# Set MODEL and NGL per file (Nanbeige 99, MiniCPM5 16).
systemd-run --user --scope -p MemorySwapMax=0 -p SendSIGKILL=no -p TimeoutStopSec=infinity \
  target/release/examples/vulkan_llm "$MODEL" phases
systemd-run --user --scope -p MemorySwapMax=0 -p SendSIGKILL=no -p TimeoutStopSec=infinity \
  target/release/examples/vulkan_llm "$MODEL"
taskset -c 0-7 llama-bench -m "$MODEL" -lm mmap -ngl "$NGL" -p 16,64,256,512 -n 0 -r 2 -t 8 -b 512 -ub 512
taskset -c 4-7 llama-bench -m "$MODEL" -lm mmap -ngl "$NGL" -p 0 -n 16 -r 2 -t 4 -b 64 -ub 64
```
