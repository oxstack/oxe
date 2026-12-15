# Wave 7 on Apple M4 Pro

[Raw HTTP receipts](V072-M4-WAVE7-DREAM-LAB.json) · [Starting revision](https://github.com/oxstack/oxe/tree/46c21821eb555bf28bae14c506d53ef0a753dd85)

**Keep the Wave 6B engine unchanged.** No experiment met its promotion criteria. The final three-pass medians beat llama.cpp Metal on **7/13 whole-prompt prefill, 16/16 decode and 16/16 HTTP wall** comparisons, or **39/45**. Each oxe arm matched plain decoding on **48/48** visible response hashes. MiniCPM5 reached 94.0 tok/s at 2K and 84.0 at 4K, below the 115 and 100 tok/s goals.

Four prefill losses were short prose and code on Mini and Nano. The other two were Mini and Qwen cold edits. The closest wall result was Nano code, ahead by just 16 ms over 4.75 seconds. Individual passes won 16, 15 and 15 wall comparisons. Ordinary variation can reverse small leads.

## Final HTTP comparison

Each cell gives **selected / control / llama.cpp Metal**. Since all experiments were removed, selected and control ran the same freshly compiled binary in separate processes. Against control, selected won 4/13 prefill, 4/16 decode and 5/16 wall medians. Those differences measure run variation. The extra prefill win over the historical Wave 6B tally cannot be credited to a code change.

| Request | Prefill tok/s | Decode tok/s | HTTP ms |
| --- | ---: | ---: | ---: |
| mini prefill2k | 981.6 / 994.2 / 896.0 | 94.0 / 91.4 / 88.3 | 2822 / 2846 / 3097 |
| mini prose | 216.0 / 222.5 / 330.0 | 116.2 / 118.6 / 97.5 | 1255 / 1225 / 1400 |
| mini code | 240.2 / 253.9 / 381.5 | 118.8 / 121.0 / 97.8 | 1532 / 1499 / 1743 |
| mini edit_cold | 900.5 / 913.3 / 933.0 | 116.0 / 145.7 / 92.8 | 2746 / 2396 / 3116 |
| mini edit_warm | — | 212.6 / 224.1 / 93.5 | 905 / 858 / 2058 |
| mini prefill4k | 886.9 / 977.5 / 835.8 | 84.0 / 81.1 / 82.3 | 5205 / 4816 / 5487 |
| qwen prefill6k | 669.5 / 635.3 / 550.6 | 69.5 / 60.0 / 41.9 | 9211 / 9775 / 11592 |
| qwen prose | 161.4 / 163.5 / 135.5 | 58.0 / 58.4 / 42.9 | 2465 / 2479 / 3288 |
| qwen code | 198.3 / 188.3 / 170.9 | 66.7 / 67.1 / 43.6 | 2668 / 2643 / 3955 |
| qwen edit_cold | 558.6 / 548.1 / 568.9 | 150.5 / 150.6 / 42.5 | 3039 / 3154 / 6204 |
| qwen edit_warm | — | 175.7 / 172.9 / 42.5 | 1095 / 1113 / 4543 |
| nano prefill2k | 365.9 / 375.6 / 350.2 | 35.3 / 35.5 / 33.4 | 8570 / 8204 / 8783 |
| nano prose | 187.4 / 182.4 / 307.2 | 38.8 / 39.9 / 36.3 | 3593 / 3494 / 3675 |
| nano code | 199.6 / 206.2 / 255.5 | 36.3 / 39.0 / 35.3 | 4738 / 4409 / 4754 |
| nano edit_cold | 344.2 / 376.6 / 337.2 | 52.8 / 57.6 / 34.1 | 6702 / 6165 / 8772 |
| nano edit_warm | — | 85.2 / 89.7 / 33.2 | 2254 / 2142 / 5789 |

Selected peak process RSS was 10.25 GiB for Mini, 21.80 for Qwen and 5.47 for Nano. Median queue, render and tokenize times were 0.011, 0.081 and 0.077 ms. Their maxima were 0.114, 1.474 and 2.392 ms. These component timings exclude proxy and SSE overhead. The Mini server recorded 0.0% idle CPU over five seconds after pass three, at the resolution of process CPU time.

## What changed in the ablation build

Every experiment ran in the same release executable. All switches started off. `off` denotes that executable with no experimental flags. Each switch below was set to 1 for its own arm. `ABCD` enabled all four together on prose and code for each model. Each model used only the paths it supports. No experimental flag remains in the engine.

### A · Short prefill

`OXE_M4_SHORT_PREFILL_METAL` lowered the cold resident threshold from 128 rows to 32 for MiniCPM5 and Qwen4. The lab separated the short schedule in the persisted backend identity. Logs confirmed the Mini resident path at 32 and 44 rows and all 40 Qwen layers at 44 and 53 rows. The first screen was decisive.

| Prompt | Off tok/s | Short Metal tok/s | Off HTTP ms | Short Metal HTTP ms |
| --- | ---: | ---: | ---: | ---: |
| Mini prose | 246.9 | 123.8 | 1176 | 1310 |
| Mini code | 285.1 | 146.8 | 1447 | 1622 |
| Qwen prose | 160.9 | 48.8 | 2440 | 2929 |
| Qwen code | 183.4 | 98.1 | 2885 | 3200 |

The Qwen GPU chains alone took 851 and 481 ms. Both exceeded the corresponding full off-arm prefill times. Moving the cutoff cannot eliminate that work. Mini still streams routed weights for small expert batches. These timings do not isolate the cost of individual Mini kernels.

Nanbeige already used Metal from 32 rows. Code used 64 resident rows plus a one-row CPU tail. In a separate diagnostic run, 264 Q6_K projections consumed 213.1 ms of GPU time at 54 rows and 181.4 ms at 64. Attention took 2.3 ms at 54 rows. Profiling synchronizes between dispatches, so those timings cannot be added to normal HTTP measurements. The lab loaded paired eight-code stripes and reused a scale for 16 weights in the resident Q6_K shader. Across three passes, prose prefill fell from 170.5 to 167.3 tok/s and code moved from 205.7 to 206.0. Both HTTP medians regressed.

Mini and Qwen changed all four visible hashes against the original plain schedule. With the same prefill schedule on both sides, A and ABCD each matched plain on all six requests. This comparison distinguishes a backend change from a speculative mismatch. It does not establish numerical superiority. No new backend qualified for default use.

### B · MiniCPM5 decode

The baseline already assigns a fused gate/up, SwiGLU and down path to each active expert. `OXE_M4_MINICPM5_FAST_DECODE` kept shared expert panels together when the union could occupy the worker team, used the existing 16-lane scratch specialization, and increased the grouped F16 key score tile from 64 to 128 positions for up to eight lanes. That gives a 32 KiB key tile at head dimension 128. The value reduction order stayed unchanged.

| Request | Off decode tok/s | B decode tok/s | Off HTTP ms | B HTTP ms |
| --- | ---: | ---: | ---: | ---: |
| 2K | 100.5 | 98.0 | 2854 | 2818 |
| Prose | 119.3 | 120.0 | 1217 | 1208 |
| Code | 122.3 | 120.0 | 1483 | 1504 |
| Cold edit | 154.0 | 146.2 | 2623 | 2663 |
| Warm edit | 223.6 | 219.3 | 860 | 877 |
| 4K | 83.7 | 83.6 | 4963 | 4833 |

All 18 responses matched plain. B won one decode median. Faster prompt processing on the two summaries explains why the HTTP result can improve while decode slows.

### C · Qwen4 DFlash2

`OXE_M4_QWEN4_FAST_DRAFTER` selected BF16 and persistent SME2 BFMOPA panels for the Qwen draft without forcing target projections onto SME2. The separate `OXE_ANE` arm used the [Core ML implementation](https://github.com/oxstack/oxe/tree/f6825b0b7f674f953d1259f7764535c2d6a5e958/crates/oxe-ane) with the mixed-quant draft and five resident W8 feed-forward graphs. Each logged a completed prediction in each pass. The compute plan preferred ANE. Core ML controls actual device scheduling.

| Request | CPU tok/s | BF16 tok/s | Core ML tok/s | CPU ms | BF16 ms | Core ML ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 6K | 65.0 | 48.1 | 60.0 | 9371 | 9756 | 9436 |
| Prose | 59.1 | 55.9 | 59.3 | 2440 | 2561 | 2430 |
| Code | 63.7 | 67.7 | 69.0 | 2855 | 2629 | 2580 |
| Cold edit | 146.3 | 141.5 | 146.5 | 3342 | 3120 | 3033 |
| Warm edit | 178.3 | 176.5 | 180.4 | 1080 | 1091 | 1067 |

These are decode and HTTP medians. All 45 responses matched plain. Peak process RSS reached 21.43 GiB for CPU, 21.78 for BF16 and 21.93 for Core ML. Core ML won four wall medians but lost the long request and increased memory. BF16 won only code decode. The draft can change proposal probabilities and acceptance. Verification still used the ordinary strict target.

### D · CPU and Metal split

`OXE_M4_METAL_M1_GEMV` sent worker zero’s single-row output-head partition to the existing quantized Metal encoder while the remaining workers ran CPU partitions. The Rust path borrowed the activation and destination directly. The encoder still creates Metal buffers per submission. Both model logs confirmed a one-panel, one-row submission. All four hashes matched. Mini prose and code worsened from 1176 and 1447 ms to 1667 and 1954 ms. Nano moved from 3554 and 4163 ms to 3482 and 4492 ms. The combined arm lost all but one wall comparison against off. This screen covers the concurrent split only.

## Protocol and limits

Measured 15 December 2026 on macOS 27.2.1, Apple M4 Pro, 12 CPU cores, 48 GiB. MiniCPM5-15B-A2.5B Q4_K_M used DSpark, Qwen4-35B-A3B UD-Q4_K_S used BF16-source DFlash2, and Nanbeige4.3-3B Q6_K used Q4_K_M DFlash2. The comparison used [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/a4b2f3b199bf8aef260b04c13ddddad32225a0ea) with Metal and 99 GPU layers. The receipt records SHA-256 values of the executables, launch arguments, model basenames, timing fields and content hashes.

Build the [control](https://github.com/oxstack/oxe/tree/46c21821eb555bf28bae14c506d53ef0a753dd85) with production ggml including the M1 archives and `CARGO_PROFILE_RELEASE_DEBUG=0 cargo +1.100.1 build --release --locked -p server --features flash --bin oxe-server`. The lab binary included the experiments described above. Its implementation was discarded after measurement. The final branch has identical production sources to the control.

The [Wave 6B request protocol](V072-M4-SME2-PRODUCTION.md) uses [these templates](V070-APPLE-M4-PRO-VS-LLAMACPP.json), the first 14,000 characters of the same source for Mini 4K and the strict request body from [tiers.py](../../tools/lab/macos/tiers.py). The 2K, 4K and 6K labels refer to cases. Actual rendered lengths were 2,129 and 3,942 for Mini, 5,548 for Qwen and 2,414 for Nano. Send nonstreaming, temperature-zero localhost requests after health and Qwen prewarm. Use the mode and case stem joined by a hyphen for the session. Only the repeated edit requests prompt caching. Server rates use prompt and predicted tokens respectively. Wall time spans the HTTP call through JSON parsing. Startup and Core ML preparation are outside the timer.

The JSON groups measurements by arm and appends 2 or 3 for repeat passes. The order log preserves the actual sequence. Initial screens used the Wave 6B plain binary. The fresh `finalplain` build produced the same 16 content hashes. `sameplain` used the lab's short Metal schedule. The final comparison rotated control / selected / llama, selected / llama / control, then llama / control / selected within each model. Compare unrounded medians per metric. Exclude three warm prefill rates because cache hits differ. An equal median counts as no win.

SHA-256 covers the UTF-8 assistant content. These checks concern greedy HTTP output on this workload. They do not certify zero ULP error, full-vocabulary KL, sampling distributions, replay or isolation across sessions. No new strict backend or persisted cache identity ships.

## Verification

Rust 1.100.1 workspace Clippy with all targets and warnings denied, formatting, both environment documentation tests and the staged tree scan passed. The scan found zero issues in 1,339 files. The lab and final binaries linked only system libraries and frameworks. No runtime switches survived, so the environment reference is unchanged.

Library tests across gguf, int8-gemm, kernels-sys, model, oxe-metal, server and qwen4exp recorded **982 passes, 78 ignored and one failure**. Three stream fixtures first exhausted the available disk. After clearing build artifacts, the same Qwen test executable ran serially with 186 passes and six ignored. Only `graph::s1_tests::fuse_gdn_and_attn_selftest` still failed at one thread, as in [Wave 6B](V072-M4-SME2-PRODUCTION.md). This numerical check remains open despite the HTTP matches.
