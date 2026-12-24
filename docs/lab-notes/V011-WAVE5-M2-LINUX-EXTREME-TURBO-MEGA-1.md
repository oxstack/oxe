# V011-WAVE5-M2-LINUX-EXTREME-TURBO-MEGA-1

Physical Apple M2 on Linux ARM64 with 16 GiB unified memory, four performance cores, four efficiency cores and Vulkan 1.4. Base `5515c59e`. All results are local diagnostics. No new throughput default qualified for release.

## Packed Nanbeige4.3-3B Q6_K

Built the resident example with `resident,oxe-gpu/jit-4k`, 16 release codegen units, debug info and LTO disabled. Each `packed-widths` process prefilled IDs 1024 through 1087. A used four 32-lane subgroups in each narrow workgroup. B doubled this to eight, keeping two strips, the same activation vectors and the same reduction order. Each timed forward used one submit. The table reports rows/s for 16 M=1 calls and three calls at each other width after warmup.

| M | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| 1 | 9.519 | 9.534 | 9.516 | 9.523 |
| 2 | 15.584 | 15.578 | 15.569 | 15.576 |
| 3 | 20.544 | 20.362 | 20.551 | 20.542 |
| 4 | 22.452 | 22.399 | 22.452 | 22.466 |
| 5 | 25.662 | 25.545 | 25.642 | 25.717 |
| 6 | 25.902 | 25.852 | 25.914 | 25.891 |
| 7 | 26.470 | 26.409 | 26.346 | 26.422 |
| 8 | 26.593 | 26.515 | 26.592 | 26.608 |

Harmonic M=1 rates were 9.521 and 9.525 tok/s. The difference of 0.04% does not justify changing workgroup size. Reverted B. The final A2 widths overlapped the start of a CPU build, so treat those as noisy. Sampled GPU peaks in order were 75.298, 78.225, 81.563 and 81.607 °C.

All four processes matched 166,144/166,144 FP32 logits per row bitwise against sequential greedy decoding on this backend for M=1–8. They checked compact winners, KV digests and shifted eight-row replay. Each sequential 16-row logit digest was `cf22ac7499398d122c2c33a6d4cd21f7e0c9f71146a175bd499d6c203b8222a4`. This establishes replay parity for the tested inputs only.

### Aligned weight trial

A used packed 212-byte Q6_K blocks and B used the existing aligned 256-byte representation with one uvec4 load per 16 codes. Same workload and gates, now including the extra untimed width profiles. All four runs passed with the same digest above. GPU allocations rose from 5,454,145,412 to 5,959,403,396 bytes. M=8 gained 9.0% but M=1 fell 16.3% to 7.975 tok/s. Keep the aligned layout opt-in. Peak GPU readings were 82.424, 85.876, 83.704 and 83.691 °C.

| M | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| 1 | 9.534 | 8.007 | 7.943 | 9.521 |
| 2 | 15.576 | 15.488 | 15.312 | 15.581 |
| 3 | 20.518 | 21.691 | 21.494 | 20.532 |
| 4 | 22.389 | 24.300 | 24.165 | 22.389 |
| 5 | 25.543 | 26.005 | 25.833 | 25.565 |
| 6 | 25.899 | 27.591 | 27.481 | 25.911 |
| 7 | 26.498 | 28.255 | 28.272 | 26.486 |
| 8 | 26.569 | 28.990 | 28.922 | 26.570 |

### Timestamp breakdown

Separate A run. Times in ms for 444 dispatches grouped by stage, including intervening synchronization. Host recording, queue submission and fence wait are measured separately. GPU work can overlap submit. Timestamp queries force fresh recordings, so these times cannot quantify cached host overhead. The embed interval rounded to zero. The dominant measured stage is fused gate/up. At M=1 its 41.60 ms alone is more than half the entire 76.92 ms budget for 13 tok/s.

| M | Record | Submit | Wait | QKV | Gate/up | Down | Attention out | Head | Attention | Norm | RoPE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 14.79 | 9.87 | 111.45 | 22.27 | 41.6 | 23.81 | 13.07 | 8.96 | 2.27 | 5.72 | 1.75 |
| 3 | 8.49 | 3.48 | 158.95 | 29.11 | 59.92 | 33.39 | 18.51 | 10.25 | 2.39 | 5.71 | 1.83 |
| 4 | 0.61 | 5.72 | 192.15 | 33.67 | 73.66 | 41.36 | 22.69 | 12.75 | 2.56 | 5.76 | 2.16 |
| 5 | 0.64 | 3.63 | 211.85 | 39.53 | 77.63 | 45.94 | 26.06 | 14.4 | 3.04 | 5.77 | 1.92 |
| 6 | 0.77 | 3.77 | 248.7 | 47.3 | 91.84 | 53.7 | 31.36 | 15.78 | 3.24 | 5.85 | 2.14 |
| 7 | 0.64 | 5.25 | 280.25 | 53.64 | 101.75 | 62.03 | 35.7 | 18.07 | 3.42 | 5.77 | 2.06 |
| 8 | 0.71 | 3.67 | 318.4 | 60.15 | 118.41 | 70.01 | 40.36 | 20.56 | 3.56 | 5.74 | 1.97 |

## Thermal response

The [Wave 4 comparison](V011-WAVE4-M2-LINUX-MEGA-1.md) reached 90.644 °C with a 64 °C admission check on 256-row calls. It did not measure an unpaced baseline. Here `thermal-4k` submits 128 batches of 32 consecutive IDs starting at 1024. This is a separate resident prefill diagnostic. The server keeps its original prefill boundaries to preserve strict arithmetic and cache behavior. The governor cannot interrupt an in-flight call or guarantee the temperature of larger server chunks.

The monitor sampled the die and maximum of six GPU sensors every 100 ms. Processes started at or below 64 °C. Elapsed seconds include waiting and exclude model open. Compute seconds sum synchronous forward calls. The curve reports cumulative sampled peaks at 512-token intervals within each run, with chunk boundaries aligned to process exit to within approximately one sample. The 512 and 2,048 rows are checkpoints in the same cold prompt. The unpaced process was terminated after 3,840 tokens at 95.777 °C. No 4K unpaced result is extrapolated.

| Policy | Tokens | Elapsed s | Compute s | Die °C | GPU °C | Last winner |
|---|---:|---:|---:|---:|---:|---:|
| off | 512 | 6.215 | 6.208 | 83.341 | 83.341 | 825 |
| off | 1024 | 13.141 | 13.132 | 93.824 | 93.824 | 13 |
| off | 1536 | 20.831 | 20.819 | 93.824 | 93.824 | 454 |
| off | 2048 | 29.28 | 29.265 | 93.824 | 93.824 | 3468 |
| off | 2560 | 38.533 | 38.513 | 93.824 | 93.824 | 152382 |
| off | 3072 | 48.557 | 48.533 | 94.535 | 94.535 | 1761 |
| off | 3584 | 59.36 | 59.333 | 94.54 | 94.54 | 454 |
| fixed 78 | 512 | 10.785 | 6.184 | 81.902 | 81.902 | 825 |
| fixed 78 | 1024 | 28.429 | 13.12 | 81.992 | 81.992 | 13 |
| fixed 78 | 1536 | 47.718 | 20.818 | 83.445 | 83.445 | 454 |
| fixed 78 | 2048 | 67.717 | 29.304 | 83.445 | 83.445 | 3468 |
| fixed 78 | 2560 | 86.766 | 38.573 | 84.204 | 84.204 | 152382 |
| fixed 78 | 3072 | 110.831 | 48.607 | 84.204 | 84.204 | 1761 |
| fixed 78 | 3584 | 133.25 | 59.429 | 84.204 | 84.204 | 454 |
| fixed 78 | 4096 | 158.912 | 71.03 | 84.204 | 84.204 | 152388 |
| auto | 512 | 13.689 | 6.16 | 78.827 | 78.827 | 825 |
| auto | 1024 | 31.19 | 13.079 | 78.827 | 78.827 | 13 |
| auto | 1536 | 50.268 | 20.794 | 78.827 | 78.827 | 454 |
| auto | 2048 | 76.353 | 29.293 | 78.827 | 78.827 | 3468 |
| auto | 2560 | 100.472 | 38.582 | 78.827 | 78.827 | 152382 |
| auto | 3072 | 128.525 | 48.647 | 78.827 | 78.827 | 1761 |
| auto | 3584 | 152.67 | 59.514 | 78.827 | 78.827 | 454 |
| auto | 4096 | 180.718 | 71.128 | 78.968 | 78.968 | 152388 |

The initial fixed 78 °C trigger overshot. Final auto starts at 78 °C and switches to a 70 °C trigger after its first wait in a segment. Both policies wait for less than 65 °C with a five-second sleep budget per boundary. The final curve reached 78.968 °C with 109.590 seconds outside forward calls. All 128 winners matched the first paced run and all 120 available unpaced winners agreed. These are top-1 checks only. Even the first 512 tokens crossed the trigger. Zero cold overhead is unproven. No sleep occurs before activation, but reading the sensor costs time. This build caps resident context at 4,096 and provides no 8K evidence.

## Forge on the performance cores

Tested the production emitter and fixtures from `bef2fc37` in an isolated build. No Forge merge. Used native GCC with the Apple profile (`OXE_FORGE_PROFILE=apple` and explicit `apple` generator argument), ARMv8.2 dot product and fast contraction. Each invocation ran on one pinned performance core. Each passed 1,296 bitwise row comparisons. Timed the first alignment of the K=2,048, N=4,096 dense fixture, 200 calls per arm with process CPU time in µs/call. A is the generic Wave 6 assembly. B is the corresponding generated fixed-K Apple assembly.

| Core | Weight | A1 | B1 | B2 | A2 | Time change |
|---|---|---:|---:|---:|---:|---:|
| 4 | Q4 | 121.830 | 121.405 | 119.460 | 123.175 | -1.7% |
| 4 | Q6 | 137.005 | 128.775 | 128.765 | 136.790 | -5.9% |
| 5 | Q4 | 138.290 | 124.290 | 120.830 | 125.735 | -7.2% |
| 5 | Q6 | 137.530 | 130.480 | 130.900 | 138.525 | -5.3% |
| 6 | Q4 | 170.740 | 156.535 | 166.590 | 175.570 | -6.7% |
| 6 | Q6 | 150.525 | 134.310 | 133.285 | 139.660 | -7.8% |
| 7 | Q4 | 122.165 | 119.525 | 119.280 | 122.990 | -2.6% |
| 7 | Q6 | 138.185 | 131.045 | 131.155 | 138.780 | -5.3% |

Q6 took 5.3–7.8% less time on these fixtures. The evidence covers hot single-core calls. A full four-worker server comparison with generated objects remains necessary before selecting them by default.

## Server aliases

Nanbeige4.3-3B Q6_K with DFlash2 Q4_K_M and MiniCPM5-15B-A2.5B Q4_K_M with DSpark. No local Qwen4 checkpoint. Each process ran strict, fast and turbo in that order with four performance cores for decode, all eight CPUs for prefill, 128-token microbatches, context 1,024, draft cap seven, temperature zero, thinking off and at most 32 output tokens. MiniCPM5 requested file-backed weights. These are single observations of server decode tok/s. Cache counts, output lengths and SHA-256 prefixes of response content follow mode order. Different answer lengths and uncontrolled file cache state limit comparisons.

Prose requested one short sentence explaining slippery ice. Rust requested a function doubling an i32 without markdown. JSON requested a single key n with value 7. Edits renamed an increment function to add_one (A) or increment (B). The first Nanbeige A/B pair reused just the common system prefix. Cold and repeat use the identical A request with prompt caching disabled then enabled. Nanbeige ran those in a fresh process. Repeats include reuse and can benefit from suffix copying.

| Model | Request | Strict | Fast | Turbo | Cached | Output | Content hashes |
|---|---|---:|---:|---:|---|---|---|
| Nanbeige | prose | 9.64 | 10.13 | 10.08 | 0 / 0 / 0 | 24 / 24 / 24 | d7983d69 / d7983d69 / d7983d69 |
| Nanbeige | Rust | 24.02 | 24.67 | 21.55 | 0 / 0 / 0 | 28 / 28 / 28 | c5538b16 / c5538b16 / c5538b16 |
| Nanbeige | JSON | 30.06 | 17.89 | 16.17 | 0 / 0 / 0 | 7 / 7 / 7 | b867a3a2 / b867a3a2 / b867a3a2 |
| Nanbeige | edit A | 11.97 | 14.20 | 14.55 | 21 / 21 / 21 | 30 / 30 / 30 | 6104e599 / 6104e599 / 6104e599 |
| Nanbeige | edit B | 19.08 | 17.69 | 17.65 | 21 / 21 / 21 | 28 / 28 / 28 | c05020c0 / c05020c0 / c05020c0 |
| MiniCPM5 | prose | 7.07 | 13.38 | 9.76 | 0 / 0 / 0 | 31 / 32 / 28 | b3e84105 / 91b14891 / 3fef3b9b |
| MiniCPM5 | Rust | 20.46 | 19.56 | 22.09 | 0 / 0 / 0 | 15 / 19 / 19 | b7e4ee77 / ae0a8ff4 / ae0a8ff4 |
| MiniCPM5 | JSON | 31.90 | 23.04 | 41.48 | 0 / 0 / 0 | 7 / 7 / 7 | b867a3a2 / b867a3a2 / b867a3a2 |
| MiniCPM5 | cold edit | 25.50 | 25.72 | 35.76 | 0 / 0 / 0 | 24 / 24 / 24 | 6104e599 / 6104e599 / 6104e599 |
| MiniCPM5 | repeat | 78.56 | 67.59 | 90.43 | 44 / 44 / 44 | 24 / 24 / 24 | 6104e599 / 6104e599 / 6104e599 |
| Nanbeige | cold edit | 25.72 | 24.99 | 26.14 | 0 / 0 / 0 | 30 / 30 / 30 | 6104e599 / 6104e599 / 6104e599 |
| Nanbeige | repeat | 39.12 | 39.25 | 25.56 | 73 / 73 / 73 | 30 / 30 / 30 | 6104e599 / 6104e599 / 6104e599 |

All six JSON replies parsed to the requested object. All 24 Rust outputs matched the expected function and arithmetic after stripping optional fences and whitespace. Nanbeige wrapped its doubling function in a code fence despite the formatting request. Both models produced readable prose about a lubricating layer. This checks coherence only. MiniCPM5 changed prose and Rust formatting across modes.

The monotonicity gate failed on both models. For example, turbo lost to strict on Nanbeige repeat and fast lost to strict on MiniCPM5 repeat. Keep the existing mode and core defaults. The short JSON outputs in particular do not justify tuning a global margin.

## Swap and verification

The host reported zero configured swap throughout. Benchmark processes ran in user scopes with `MemorySwapMax=0`. The Vulkan and server harnesses checked `memory.swap.max` before launch and read `memory.swap.peak` after each Vulkan process or server response. All readings were 0 B, including the terminated process. Two early Vulkan launches failed the allocation preflight before inference. Reclaimed stale RAM-backed build artifacts and repeated without lowering the 1,536 MiB reserve.

Release measurements used Rust 1.99.1. Its Clippy reported existing model loop lints. Final checks used CI Rust 1.100.1, test optimization level zero and locked dependencies. Workspace formatting and Clippy with all targets, `model/resident` and warnings denied passed. Cargo emitted an existing optional dependency manifest warning. Environment documentation passed both tests after fixing the row classification. CLI environment scrubbing, core record step, both pacing tests, 25 startup checks and both Vulkan suites passed. Each GPU suite ran 13 tests including ignored device and SPIR-V checks under `jit` and `jit-4k`. The repository scanner reported zero findings.

Server generation and batch regression filters with pacing disabled passed 77 tests with two ignored, including strict taint isolation and suffix replay.
