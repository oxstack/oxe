# M4 Pro GDN parity and resident Metal verification

[Raw measurements](V072-M4-GDN-FIX-AND-METAL-V4.json) from a 48 GiB Apple M4 Pro running macOS 27.2.1, Apple Clang 21.0.0 and Rust 1.100.1. The baseline was [4cf4e93](https://github.com/oxstack/oxe/commit/4cf4e930364cc6d34a8e26431ad1bf073506ba22). All rates below are local lab results.

## Where the first bit changed

The first one-thread Q8_0 case differed at zero-based channel 2 **before SiLU**. Replaying the seeded inputs against the production Q8_0 dot identified the second tap. The two accumulators agreed after tap 0. Tap 1 gave `0x1.cde052p-5` in ggml and `0x1.cde054p-5` with fused multiply-add. The difference survived the final tap and SiLU, then propagated through Q/K normalization and the recurrence.

In both production Darwin archives (llama.cpp `7ac98f4`), the four-tap branch of `_ggml_compute_forward_ssm_conv` executes `fmul.4s` at 0x33e78 and four ordered scalar adds at 0x33e88–0x33e94. The scalar tail's `fmadd` does not run for four taps. The strict linear and tree loops now round the product separately on Darwin. Linux keeps explicit FMA. SiLU and RMS arithmetic are unchanged.

The combined GDN and attention self-test passed at 1, 6, 8 and 12 threads. All 24 strict GDN cases matched bitwise, including the new raw and post-SiLU checks, normalized Q/K, V, state, recurrence and output projection. The separate fast NEON tolerance remains unchanged. Non-finite comparisons fail closed.

## What the attention change reaches

Nanbeige's integer attention assigns 256-position score tiles to four SIMDgroups at 1,024 or more positions. Each score still uses the same four dot products. The shared score buffer retains token order. The same SIMDgroup computes the softmax sum, and the four PV channel blocks each retain their original sequential fold of 256-position partials. There is no new KV or weight allocation.

The standalone test used 48 query heads, 8 KV heads, 128 channels, seeded KV8 data and 20 dispatches per timed command buffer. Each pair alternated order across three passes after warmup. Every output byte matched. Times are median GPU microseconds per dispatch, including all 48 heads.

| Final length | Rows | One group | Four groups | Speedup |
|---:|---:|---:|---:|---:|
| 2048 | 1 | 1653 | 540 | 3.06× |
| 2048 | 4 | 3102 | 1032 | 3.01× |
| 2048 | 8 | 4796 | 1699 | 2.82× |
| 4096 | 1 | 3827 | 1075 | 3.56× |
| 4096 | 4 | 11687 | 3381 | 3.46× |
| 4096 | 8 | 20496 | 5708 | 3.59× |
| 6144 | 1 | 6878 | 1624 | 4.24× |
| 6144 | 4 | 23920 | 8755 | 2.73× |
| 6144 | 8 | 43346 | 13738 | 3.16× |

## Contiguous Q4_K experiment

A standalone shader assigned four output channels to each SIMDgroup. Eight lanes per channel read contiguous 16-byte payload segments from the original 144-byte blocks. SIMD shuffles shared Q8_K activations across channels. The integer products retained eight sums and the scalar minimum correction, with the ordered final fold used by the engine's `ggml_vec_dot_q4_K_q8_K_generic` assembly.

The sweep used K in {2048, 4096, 8192}, N in {1024, 8192, 32768} and M in {1, 4, 8, 16}. Each command rotated through 288 MiB of distinct weights, with separate outputs for every matrix. The untimed validation compared every output to the assembly reference at 0 ULP. Effective bandwidth counts each matrix once per batch. The best three-pass medians were 107.67, 27.26, 13.66 and 6.84 GB/s respectively. Each activation row dispatched independently, so larger batches did not amortize weight reads. The prototype missed 240 GB/s and was removed. Nanbeige's verifier binds packed Q6_K and Q8_0 projections, so these Q4_K measurements cannot predict its speed.

A second shader reduced and scattered the eight partials to one lane each before accumulating. Its best medians were 113.27, 28.83, 14.45 and 7.23 GB/s. The same full reference check passed. Neither prototype required a model repack.

## Nanbeige resident verifier

The optimized test-profile `metal_graph` example ran the Nanbeige Q6_K target and DFlash2 Q4_K_M draft with `gpu-prefill` on the 2,414 rendered server prompt IDs. Each speculation round verified the anchor and seven proposals. The plain control used the same Metal prefill followed by 64 single-row graph calls. All six speculative runs and the serial control produced the same SHA-256 over 65 little-endian token IDs, `26cff53b9eef40cee4d536092af2db9a3303e3f08c6e91cbaa17bbed662dc79a`.

| Pass | Order | Main decode (tok/s) | Branch decode (tok/s) |
|---:|---|---:|---:|
| 1 | Main first | 5.23 | 10.12 |
| 2 | Branch first | 5.01 | 8.96 |
| 3 | Main first | 5.08 | 9.68 |

These developer runs overlapped some CPU compilation and tests. A separate diagnostic pair with `OXE_METAL_RESIDENT_PROFILE=1` summed 8,876.92 ms on main and 2,874.49 ms on the branch for the 20 × 44 attention dispatches. Profiling splits command buffers and changes timing. This result covers the optional verifier. The production HTTP path uses CPU verification after resident prefill, so the speedup does not apply to its decode loop.

## Server protocol

The release builds used `CARGO_PROFILE_RELEASE_DEBUG=0`, the Flash feature and the same production ggml archives. The workload and launch arguments follow the [M4 Pro comparison](V070-APPLE-M4-PRO-VS-LLAMACPP.json) with Metal auto selection for plain and speculative oxe. MiniCPM5 also used a 14,000-character source slice for the 4K case. Targets were MiniCPM5-15B-A2.5B Q4_K_M with DSpark, Qwen4-35B-A3B UD-Q4_K_S with BF16 DFlash2 and Nanbeige4.3-3B Q6_K with Q4_K_M DFlash2. The llama.cpp Metal build directory identified source a4b2f3b1. Its executable reported an unknown commit, so the receipt includes the executable digest.

The client timed nonstreaming, temperature-zero chat completions. Within each model, the engine order rotated from main/branch/llama.cpp to branch/llama.cpp/main to llama.cpp/main/branch. Each server started fresh and ran the same sequence of requests. Only the warm edit requested prompt reuse. Content hashes cover UTF-8 response text. The JSON also records request hashes, finish reasons, token counts, cache hits, reported engine times and process peak RSS.

## Median HTTP measurements

All 48 strict branch responses matched the same-backend plain control on content SHA-256, finish reason and output length. Main also matched 48/48. llama.cpp serves as a performance comparator. Each engine decoded its own text. The warm rows reused the prompt and are excluded from prompt-rate counts.

| Case | Wall ms main | Branch | llama.cpp | Decode tok/s main | Branch | llama.cpp | Prompt tok/s main | Branch | llama.cpp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mini prefill2k | 2843.0 | 2813.2 | 3093.5 | 97.6 | 98.6 | 87.7 | 995.9 | 992.8 | 898.4 |
| mini prose | 1203.7 | 1221.8 | 1412.8 | 119.7 | 119.0 | 96.6 | 226.5 | 221.5 | 329.2 |
| mini code | 1546.7 | 1492.8 | 1735.9 | 116.8 | 121.6 | 98.2 | 256.2 | 250.9 | 381.9 |
| mini edit cold | 2502.1 | 2408.0 | 3126.6 | 132.3 | 146.2 | 92.2 | 902.9 | 913.5 | 934.1 |
| mini edit warm | 854.1 | 867.3 | 2086.4 | 225.2 | 221.8 | 92.2 | — | — | — |
| mini prefill4k | 4790.6 | 4812.3 | 5488.4 | 82.7 | 82.2 | 82.2 | 975.9 | 982.2 | 835.7 |
| nano prefill2k | 8158.5 | 8218.3 | 8776.3 | 36.6 | 35.7 | 33.5 | 375.6 | 377.0 | 350.5 |
| nano prose | 3358.4 | 3341.4 | 3670.9 | 41.6 | 41.9 | 36.3 | 187.4 | 188.9 | 307.3 |
| nano code | 4132.0 | 4162.6 | 4645.9 | 41.9 | 41.5 | 36.2 | 208.7 | 212.2 | 256.6 |
| nano edit cold | 6120.8 | 6134.1 | 8326.2 | 58.2 | 58.2 | 35.0 | 376.1 | 377.9 | 371.0 |
| nano edit warm | 2138.8 | 2102.9 | 5476.4 | 89.8 | 91.4 | 35.1 | — | — | — |
| qwen prefill6k | 9713.6 | 9573.5 | 11383.9 | 62.3 | 60.4 | 42.1 | 639.4 | 654.2 | 562.3 |
| qwen prose | 2371.3 | 2568.7 | 3269.6 | 61.4 | 56.1 | 43.2 | 155.1 | 137.2 | 135.5 |
| qwen code | 2542.4 | 2539.1 | 3961.8 | 70.4 | 71.5 | 43.6 | 192.2 | 177.3 | 170.9 |
| qwen edit cold | 3085.5 | 3099.8 | 6161.3 | 153.5 | 153.2 | 42.9 | 543.4 | 534.0 | 577.3 |
| qwen edit warm | 1053.4 | 1094.2 | 4511.0 | 182.7 | 175.9 | 42.8 | — | — | — |

The branch won 16/16 wall, 15/16 decode and 7/13 prompt comparisons against llama.cpp Metal. Against main it won 7/16 wall, 6/16 decode and 7/13 prompt comparisons. These are counts of faster medians across workloads. They do not establish a production server speedup.

| Long prompt | Input tokens | Main prompt ms | Branch prompt ms | Main GPU ms | Branch GPU ms | GPU region |
|---|---:|---:|---:|---:|---:|---|
| mini prefill2k | 2129 | 2137.82 | 2144.48 | 196.98 | 196.98 | Flash attention |
| mini prefill4k | 3942 | 4039.20 | 4013.48 | 653.84 | 653.93 | Flash attention |
| qwen prefill6k | 5548 | 8677.09 | 8480.60 | 8484.67 | 8339.72 | 40-layer chain |
| nano prefill2k | 2414 | 6427.05 | 6404.02 | 589.02 | 588.96 | Flash attention |

The 2K, 4K and 6K labels identify workload names. The table reports actual input sizes. Prompt milliseconds come from the uninstrumented requests. Separate interleaved profiling runs measured Flash attention GPU time for MiniCPM5 and Nanbeige. Qwen's production command buffer reports one GPU interval for all 40 layers, including QSA and recurrent layers. An isolated Qwen attention time is unavailable. These three prefill routes bypass the modified integer attention kernel. The Mini 4K decode median was 82.21 tok/s against 82.23 for llama.cpp, the one missed decode comparison.

Profiling changes the MiniCPM5 execution schedule. In particular, `moe.mm` disables overlapped gate work when the timer is active. Both profiled MiniCPM5 prompts produced different text from ordinary execution on both main and the branch. A fresh plain run with profiling enabled matched every profiled speculative response for both MiniCPM5 and Nanbeige. The receipt keeps these diagnostic hashes separate from the 48 ordinary comparisons.

## Checks

The locked model and qwen4exp suites passed 490 tests with 21 ignored. The two oxe-metal tests and both gguf environment documentation checks passed. The initial disk-backed run exhausted storage on synthetic fixtures. The successful reruns used temporary RAM-backed volumes for test data and builds. Formatting and workspace Clippy with warnings denied and qwen4exp excluded passed on Rust 1.100.1. The branch server linked only system frameworks and libraries. The repository scan found no secrets or SDK material.
