# V011-SUPERNOVA-2 on Apple M4 Pro

MiniCPM5-15B-A2.5B Q4_K_M, FP16 KV, Metal, stacked on [b05beea2](https://github.com/oxstack/oxe/commit/b05beea2). Release builds used eight codegen units with LTO and incremental compilation disabled. The packed target was reused. Times below are development measurements. No hardware bandwidth counters were collected.

## Target verification at 4,096 tokens

Each arm used a new process, context capacity 4,352 and the greedy head. Each value is the median command-buffer GPU time in ms over eight verifies after one warmup at that width. Columns follow execution order. The two experiments use different prompts and should be compared within each row.

| Experiment | Width | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|---:|
| Cross-row KV | 1 | 13.394 | 12.960 | 12.940 | 13.412 |
| Cross-row KV | 5 | 33.615 | 33.415 | 33.843 | 33.489 |
| Cross-row KV | 6 | 38.576 | 38.432 | 38.534 | 38.418 |
| Cross-row KV | 7 | 42.061 | 44.986 | 44.248 | 41.985 |
| Cross-row KV | 8 | 46.738 | 48.982 | 48.655 | 46.887 |
| Matrix trunk and head | 1 | 12.965 | 13.472 | 13.420 | 12.877 |
| Matrix trunk and head | 5 | 31.830 | 32.713 | 32.651 | 32.632 |
| Matrix trunk and head | 6 | 37.589 | 36.333 | 36.273 | 37.652 |
| Matrix trunk and head | 7 | 42.415 | 38.892 | 38.771 | 41.418 |
| Matrix trunk and head | 8 | 46.294 | 42.225 | 42.214 | 46.265 |

The cross-row trial used the stock mini_decode --profile-widths prompt. One group covered eight heads and all live rows at widths 2–8. Two SIMD groups per row kept eight float4 scores per lane. Each 256-key prefix interval streamed 32 keys at a time through 8 KiB of shared memory, then reused it for 16 transposed value channels at a time. The original kernel handled partial intervals and tree suffixes. A separate 4,096-token replay using repeated multiples of 731 from 731 through 11,696 matched sequential winners, finite bitwise logits and taps at widths 2–8 on both builds. The first attempted opening control exited without a sample during another probe and the whole block was restarted. Reject the schedule. Width eight rose from 46.81 to 48.82 ms and neither narrower multi-row case showed a repeatable win.

The Q4_K and Q6_K trial staged eight rows of 256 half activations per group of 128 threads. Each SIMD group unpacked eight output channels and accumulated half matrix products into float matrices. The stock replay passed widths 1–4 and failed the bitwise comparison at width 5, lane 0. The table uses a separate timing-only driver with the repeated-ID prompt above, identical trial binary for A and B, and repeated winner checks within each arm. The 42.22 ms result is ineligible for strict decoding. FP32 accumulation does not preserve the original FP32 inputs or reduction order. Reject both target replacements.

## DSpark isolation trials

Each cell is the median five-layer draft GPU time in ms from a fresh strict depth-five server replaying the 11-token prose prompt for 64 output IDs. Exclude the first draft submission. Adjacent trials in each series share the intervening control. Each arm matched all 64 plain IDs. Pending counts and proposal counts vary between processes, so small one-leg differences are inconclusive.

| Change | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Row-major panel, 128 threads, widths 5–16 | 3.2712 | 3.2741 | 3.3136 | 3.2717 |
| Session rotation table | 3.2717 | 3.3715 | 3.2498 | 3.3628 |
| Shared K/V across 16 heads and all draft rows | 3.3628 | 4.0164 | 4.1254 | 3.3900 |
| Accepted tap gather | 3.3900 | 3.3902 | 3.3865 | 3.2611 |
| Transposed panel, 256 threads, widths 5–16 | 3.3811 | 3.2115 | 3.2740 | 3.2435 |
| Transposed panel, 256 threads, widths 9–16 | 3.2435 | 3.2353 | 3.2431 | 3.3735 |
| Transposed panel, 128 threads, widths 5–16 | 3.3735 | 3.3622 | 3.3970 | 3.3580 |

The rotation table trial used the session angles wherever the position was in bounds. The shared attention trial staged 16 keys or values per block with a SIMD group per query head. It regressed both legs. The draft interface receives a copied slice of accepted features without source indices. The gather trial retained session-owned taps, checked each proposed source row byte-for-byte and dispatched a GPU gather on a complete match. It gathered 18 and 23 batches respectively, copying unmatched batches as before. This still requires host comparisons and the upstream copy. Drop all three changes.

The wide-only trial replaced the 16-lane SIMT path with two eight-row planes. Each group stages 4 KiB of half activations for eight SIMD groups. The second plane writes only live outputs, including the single live row for nine pending features. Widths 5–8 retain the register tile. The draft uses different arithmetic from SIMT and may propose different tokens. The target verifier is unchanged.

## Server protocol

Each arm started a fresh local server with context 4,608, eight workers, microbatch 4,096, echo and idle reprefill disabled. Requests used explicit mode, temperature zero, repeat penalty one, ignored EOS, and returned 64 token IDs. The prompts in order were a river explanation (11 tokens), Rust duplicate lookup (24), a generated Rust increment module (1,050), that module plus three tokens (1,053), and Rust offset functions (4,096). Only the edit pair enabled prompt caching. Every warm edit reused 1,050 tokens and all other cache counts were zero.

Rates are server-reported decode tok/s. Total divides 320 by summed decode seconds. Differences count ID mismatches against the plain strict control. Relaxed modes allow different output. A uses the base and B uses the wide-only candidate. The server used the five-layer Q4_K DSpark sidecar with a 16,384-row shortlist. The profile trace recorded resident Metal target and draft submissions. The server calls below use depth five except where labeled. Plain controls explicitly disabled the draft.

| Mode and arm | Prose | Code | Cold edit | Warm edit | 4K | Total | Differences |
|---|---:|---:|---:|---:|---:|---:|---:|
| plainA | 76.66 | 87.26 | 82.59 | 82.23 | 65.49 | 78.07 | 0 |
| plainB | 75.80 | 84.80 | 69.82 | 83.28 | 64.20 | 74.75 | 0 |
| strictA1 | 74.43 | 97.93 | 74.43 | 124.90 | 69.33 | 84.02 | 0 |
| strictB1 | 71.91 | 97.72 | 84.34 | 125.68 | 68.99 | 85.55 | 0 |
| strictB2 | 71.77 | 99.97 | 83.12 | 123.88 | 68.05 | 85.13 | 0 |
| strictA2 | 72.87 | 102.46 | 76.96 | 125.69 | 69.33 | 84.95 | 0 |
| fastA1 | 72.67 | 101.91 | 77.89 | 124.48 | 69.55 | 85.00 | 0 |
| fastB1 | 73.81 | 99.24 | 75.59 | 125.20 | 68.70 | 84.18 | 0 |
| fastB2 | 72.23 | 99.16 | 82.17 | 124.12 | 70.24 | 85.63 | 0 |
| fastA2 | 73.91 | 101.55 | 79.92 | 125.93 | 68.77 | 85.66 | 0 |
| turboA1 | 84.32 | 102.91 | 82.05 | 97.73 | 70.36 | 85.90 | 36 |
| turboB1 | 81.88 | 101.01 | 74.00 | 123.67 | 70.17 | 86.26 | 36 |
| turboB2 | 72.12 | 102.14 | 73.64 | 118.15 | 68.81 | 83.01 | 0 |
| turboA2 | 72.96 | 102.05 | 79.58 | 127.55 | 70.36 | 86.02 | 0 |

Both strict speculative arms matched the corresponding plain Metal arrays on every workload, including all 320 IDs per run. Across both arms, strict rose from 84.48 to 85.34 tok/s, fast fell from 85.33 to 84.90 and turbo fell from 85.96 to 84.61. The strict cold edit improved in both legs, while strict prose and 4K slowed. Neither relaxed mode lost aggregate throughput on both legs. Turbo output varied between repeats even on the baseline. These runs do not establish a general server speedup.

Median GPU time in ms for the complete DSpark submission, excluding the first draft call of each process, follows. The count and shape of calls depend on the accepted path.

| Mode | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Strict | 3.8963 | 3.3734 | 3.3838 | 3.5168 |
| Fast | 3.5453 | 3.3852 | 3.3789 | 3.5263 |
| Turbo | 3.4306 | 3.3063 | 3.3697 | 3.5392 |

## Fixed-shape draft projection controls

A separate Metal probe compared the original Q4_K SIMT dispatch (A) with the wide panel (B) on synthetic packed data. Each cell is the median of nine GPU times in microseconds per projection after one warmup dispatch per arm. Each command buffer repeated the same projection 128 times for K/V or eight times for FC. These hot-buffer times isolate the scheduling decision. They cannot be added to predict server speed. Every live output was finite and bitwise equal to two independent eight-row draft matrix tiles. The guard region through row 17 was untouched. This comparison checks the new tile layout, while the plain target comparisons check the change in draft precision relative to SIMT.

| Input × output | Rows | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|---:|
| 2048 × 256 | 9 | 33.232 | 20.459 | 20.471 | 33.240 |
| 2048 × 256 | 10 | 34.235 | 20.458 | 20.473 | 34.236 |
| 2048 × 256 | 11 | 35.501 | 20.454 | 20.477 | 35.501 |
| 2048 × 256 | 12 | 36.537 | 20.463 | 20.463 | 36.539 |
| 2048 × 256 | 13 | 37.753 | 20.479 | 22.347 | 39.382 |
| 2048 × 256 | 14 | 40.545 | 22.140 | 22.193 | 40.661 |
| 2048 × 256 | 15 | 42.811 | 22.358 | 22.330 | 42.810 |
| 2048 × 256 | 16 | 44.842 | 22.321 | 22.358 | 44.868 |
| 10240 × 2048 | 9 | 359.781 | 236.526 | 236.844 | 359.807 |

## Strict depth sweep

Each row combines two processes. The first pass reused strict B1 for depth five and measured 3, 4, 6 and 7 in that order. The second ran 7 through 3. The first two rates are whole-run totals. Workload rates and the final column pool the output IDs and elapsed decode time from both passes. Every pass matched all 320 IDs against plain B. The trace confirmed each requested depth.

| Depth | First | Second | Prose | Code | Cold edit | Warm edit | 4K | Pooled tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 87.75 | 88.08 | 72.40 | 100.63 | 90.12 | 125.66 | 71.07 | 87.91 |
| 4 | 81.01 | 83.98 | 71.56 | 98.49 | 83.46 | 94.32 | 71.86 | 82.47 |
| 5 | 85.55 | 86.78 | 73.37 | 98.49 | 82.17 | 126.75 | 70.47 | 86.16 |
| 6 | 86.33 | 85.69 | 72.93 | 99.75 | 80.11 | 122.67 | 72.66 | 86.01 |
| 7 | 81.06 | 81.64 | 72.44 | 94.55 | 71.81 | 121.48 | 67.00 | 81.35 |

Depth three led both passes and reached 87.91 tok/s pooled. Depth six led the 4K case and depth five led warm edits. The result depends on the workload. Leave the default unchanged.

## Qualification and limits

Keep the transposed DSpark panel only above eight rows. It won both fixed-shape legs at every measured width and reduced median draft time in all three server modes. The target still takes 46.36 ms at width eight on the stock 4K prompt. The 25–30 ms goal remains open.

The final stock replay passed all 16 widths with finite bitwise full logits, taps and serialized KV, plus tree, copy, restore, partial commit and resident continuation. Width eight reported zero bytes of Metal allocation growth between endpoints over 64 warm verify ticks. All measured widths (1, 2, 4, 8 and 16) reported zero growth on verify and multi-slot decode. The server logs showed resident Metal decode and DSpark and no fallback reports. The traces count submitted work and cannot independently exclude a silent bypass before dispatch.

Release benchmarks used Rust 1.99.0. Formatting, the environment documentation tests, and the Metal suite passed, including the ignored hardware tests. The MLX reload test initially lacked a checkpoint and passed with the synthetic two-layer Qwen2 testkit fixture extended to 512 positions. Clippy with warnings denied passed for all Metal targets including dependencies on Rust 1.100.1. Rust 1.99.0 passed the Metal-only check but reported existing lint errors in the model dependency.
