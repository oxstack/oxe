# V0910-F1-QWEN-OTHER on Apple M4 Pro

The five-row Q6_K head fell from 4.858 to 3.492 ms and the isolated five-row GPU step fell from 48.124 to 46.320 ms. The seven-row projection improved by 8.65% in the direct test. The broader throughput, Other and gap targets remain unmet. Several live means declined. This is a partial result.

Strict speculative output matched all 736 same-build plain token IDs per arm, including cold and warm edits. No CPU fallback was reported in the live logs. The logs do not contain a dedicated fallback counter. The Metal test ran with the full 248,320-token vocabulary, with additional bitwise projection comparisons and a guard row at widths 5 through 25.

A is `e740fc04`. B uses single-pass Q6_K projections at five and seven rows. Both arms use the same Qwen4-35B-A3B UD-Q4_K_S shards and the same model-adjacent R4 sidecar. The Metal kernels keep FP32 accumulation, the original half conversion and SIMD reduction order. Both new head widths launch 124,160 threadgroups of 32 threads for 248,320 logits.

## Live ABBA

Values are tok/s. The 4K workload measures whole-prompt prefill. Other rows measure sustained decode. Changes compare arithmetic means of two runs per arm. A single block cannot establish a small gain or rule out regressions.

The local server used a 21,504-token context, reasoning off and idle reprefill disabled. The fixtures come from `tools/lab/m4-night/live.py` with the source pinned at `v0.5.18`. Each arm started a fresh plain server with `--spec-type none` and a fresh speculative server with built-in MTP. Requests used greedy sampling, repeat penalty 1 and the indicated mode. Each edit started cold and the warm request reused all 985 prompt tokens. Prompt/output counts were 4096/64, 44/128, 53/160 and 985/192 for both edits.

| Measurement | A1 | B1 | B2 | A2 | A mean | B mean | Change |
|---|---:|---:|---:|---:|---:|---:|---:|
| plain 4k | 730.03 | 737.95 | 736.39 | 733.77 | 731.90 | 737.17 | +0.72% |
| plain prose | 51.77 | 51.42 | 52.44 | 53.75 | 52.76 | 51.93 | -1.58% |
| plain code | 51.92 | 52.71 | 53.70 | 52.58 | 52.25 | 53.21 | +1.83% |
| plain edit | 52.65 | 53.02 | 52.86 | 52.07 | 52.36 | 52.94 | +1.11% |
| plain warm | 52.48 | 51.68 | 52.33 | 52.38 | 52.43 | 52.01 | -0.81% |
| strict 4k | 716.97 | 715.23 | 711.35 | 709.11 | 713.04 | 713.29 | +0.03% |
| strict prose | 75.76 | 76.96 | 66.91 | 76.72 | 76.24 | 71.94 | -5.65% |
| strict code | 80.92 | 77.88 | 82.65 | 82.28 | 81.60 | 80.27 | -1.64% |
| strict edit | 139.77 | 139.10 | 139.33 | 139.25 | 139.51 | 139.21 | -0.21% |
| strict warm | 165.08 | 165.02 | 165.32 | 165.52 | 165.30 | 165.17 | -0.08% |
| fast 4k | 754.21 | 750.52 | 751.44 | 720.49 | 737.35 | 750.98 | +1.85% |
| fast prose | 79.05 | 83.50 | 78.10 | 80.93 | 79.99 | 80.80 | +1.01% |
| fast code | 84.65 | 83.61 | 85.90 | 79.44 | 82.05 | 84.76 | +3.30% |
| fast edit | 138.06 | 138.17 | 137.96 | 137.64 | 137.85 | 138.06 | +0.16% |
| fast warm | 161.31 | 161.08 | 160.98 | 161.55 | 161.43 | 161.03 | -0.25% |
| turbo 4k | 751.10 | 719.79 | 748.51 | 746.11 | 748.61 | 734.15 | -1.93% |
| turbo prose | 70.86 | 90.38 | 93.27 | 90.69 | 80.78 | 91.83 | +13.68% |
| turbo code | 82.19 | 84.47 | 91.22 | 84.10 | 83.14 | 87.85 | +5.66% |
| turbo edit | 142.36 | 142.01 | 143.04 | 142.21 | 142.28 | 142.53 | +0.17% |
| turbo warm | 164.43 | 160.70 | 161.67 | 162.80 | 163.61 | 161.18 | -1.49% |

## Isolated GPU profiles

Values are ms per step from `OXE_METAL_STEP_PROFILE=isolated` on the first 64 prose tokens. M=1 uses plain decoding. M=4 and M=5 use draft limits 3 and 4. Each cell is the median for that exact width after skipping its first occurrence. Conv includes the recurrent gates. Other here sums HyperDown, HyperRaise, Router, Conv, Norm and Index per step. This definition is explicit because isolated encoder intervals can overlap and the earlier profile was unavailable in this checkout.

| Measurement | A1 | B1 | B2 | A2 | A mean | B mean | Change |
|---|---:|---:|---:|---:|---:|---:|---:|
| M=1 HyperDown | 1.139 | 1.141 | 1.139 | 1.139 | 1.139 | 1.140 | +0.09% |
| M=1 HyperRaise | 1.126 | 1.124 | 1.119 | 1.125 | 1.126 | 1.122 | -0.36% |
| M=1 Router | 0.913 | 0.926 | 0.927 | 0.921 | 0.917 | 0.926 | +1.02% |
| M=1 Conv | 0.469 | 0.475 | 0.472 | 0.470 | 0.470 | 0.474 | +0.77% |
| M=1 Norm | 1.462 | 1.500 | 1.482 | 1.476 | 1.469 | 1.491 | +1.50% |
| M=1 Index | 0.124 | 0.125 | 0.123 | 0.125 | 0.124 | 0.124 | -0.12% |
| M=1 Other | 5.241 | 5.296 | 5.264 | 5.259 | 5.250 | 5.280 | +0.57% |
| M=1 Head | 1.791 | 1.793 | 1.793 | 1.791 | 1.791 | 1.793 | +0.12% |
| M=1 Argmax | 0.015 | 0.018 | 0.015 | 0.016 | 0.015 | 0.017 | +9.04% |
| M=1 gpu | 28.453 | 28.284 | 28.385 | 28.417 | 28.435 | 28.334 | -0.36% |
| M=4 HyperDown | 2.436 | 2.393 | 2.397 | 2.388 | 2.412 | 2.395 | -0.70% |
| M=4 HyperRaise | 1.551 | 1.720 | 1.715 | 1.716 | 1.633 | 1.717 | +5.14% |
| M=4 Router | 1.071 | 1.111 | 1.113 | 1.104 | 1.087 | 1.112 | +2.28% |
| M=4 Conv | 0.470 | 0.585 | 0.571 | 0.567 | 0.518 | 0.578 | +11.44% |
| M=4 Norm | 2.401 | 2.625 | 2.564 | 2.608 | 2.505 | 2.595 | +3.58% |
| M=4 Index | 0.198 | 0.242 | 0.239 | 0.241 | 0.220 | 0.241 | +9.53% |
| M=4 Other | 8.109 | 8.676 | 8.594 | 8.646 | 8.378 | 8.635 | +3.07% |
| M=4 Head | 2.457 | 2.456 | 2.454 | 2.456 | 2.456 | 2.455 | -0.06% |
| M=4 Argmax | 0.019 | 0.024 | 0.022 | 0.022 | 0.020 | 0.023 | +12.33% |
| M=4 gpu | 32.660 | 34.713 | 34.905 | 34.846 | 33.753 | 34.809 | +3.13% |
| M=5 HyperDown | 4.966 | 4.950 | 4.960 | 4.979 | 4.973 | 4.955 | -0.35% |
| M=5 HyperRaise | 2.459 | 2.449 | 2.454 | 2.460 | 2.460 | 2.451 | -0.33% |
| M=5 Router | 1.076 | 1.076 | 1.085 | 1.086 | 1.081 | 1.080 | -0.03% |
| M=5 Conv | 0.618 | 0.611 | 0.622 | 0.624 | 0.621 | 0.616 | -0.81% |
| M=5 Norm | 2.540 | 2.550 | 2.640 | 2.569 | 2.555 | 2.595 | +1.58% |
| M=5 Index | 0.287 | 0.286 | 0.287 | 0.290 | 0.288 | 0.287 | -0.57% |
| M=5 Other | 11.943 | 11.930 | 12.041 | 11.974 | 11.958 | 11.985 | +0.23% |
| M=5 Head | 4.859 | 3.491 | 3.492 | 4.858 | 4.858 | 3.492 | -28.13% |
| M=5 Argmax | 0.027 | 0.025 | 0.025 | 0.025 | 0.026 | 0.025 | -3.29% |
| M=5 gpu | 48.346 | 46.246 | 46.395 | 47.903 | 48.124 | 46.320 | -3.75% |

## Host timing

The production schedule used `OXE_METAL_STEP_PROFILE=host` on 128 strict prose tokens. The gap estimate is server predicted time less summed Metal step wall time, divided by step count. It includes drafting and other work outside those intervals. This accounting estimate includes any timing overhead.

| Measurement | A1 | B1 | B2 | A2 | A mean | B mean | Change |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mean step gpu (ms) | 27.185 | 26.217 | 26.868 | 26.422 | 26.804 | 26.543 | -0.97% |
| Mean step wall (ms) | 32.146 | 31.093 | 31.424 | 31.160 | 31.653 | 31.259 | -1.25% |
| Gap estimate (ms) | 6.204 | 4.278 | 4.258 | 3.233 | 4.718 | 4.268 | -9.54% |

## Batch ABBA

Aggregate tok/s from the ignored server test `metal_swarm_greedy` with a temporary 64-tick loop, eight reference prompts and widths 1, 2, 4 and 8. Each test process checked solo Metal parity and asserted zero change in Metal allocation at every tick after tick 4 through tick 64. All four processes passed. None of these fixed widths directly selects the new five- or seven-row pipeline.

| Measurement | A1 | B1 | B2 | A2 | A mean | B mean | Change |
|---|---:|---:|---:|---:|---:|---:|---:|
| B=1 | 52.056 | 52.700 | 52.251 | 52.169 | 52.112 | 52.475 | +0.70% |
| B=2 | 83.851 | 83.444 | 82.335 | 83.834 | 83.843 | 82.889 | -1.14% |
| B=4 | 114.620 | 113.841 | 113.544 | 113.943 | 114.281 | 113.692 | -0.52% |
| B=8 | 118.290 | 118.892 | 119.662 | 117.756 | 118.023 | 119.277 | +1.06% |

## Direct projection ABBA

The model-free Apple M4 Pro test used the production Metal library, 248,320 outputs, K=2048, synthetic packed Q6_K weights and finite deterministic inputs. Each cell is median GPU command time in ms over 17 dispatches after a warm pass per variant. A uses two four-row tiles. B uses one exact-width tile. All output bytes matched. This isolates the projection from adaptive MTP scheduling. A six-token draft limit did not force seven-row verification in the live prose run.

| Measurement | A1 | B1 | B2 | A2 | A mean | B mean | Change |
|---|---:|---:|---:|---:|---:|---:|---:|
| W=5 | 4.84354 | 3.49246 | 3.48975 | 4.84413 | 4.84384 | 3.49111 | -27.93% |
| W=7 | 4.93638 | 4.50837 | 4.50938 | 4.93538 | 4.93588 | 4.50887 | -8.65% |

## Rejected experiments

- Parallel route grouping lowered four-row router time but raised one-row router time from 0.916 to 0.942 ms in a combined ABBA run. The combined variant also lost throughput on several live workloads. The FP32 multi-row score experiment did not show a consistent improvement across widths.
- Direct two-row HyperDown with two-way unrolling rose from about 2.39 to 3.43 ms at four rows. The wider HyperRaise unroll, vector convolution loads, tiled Q8_0 gates and fused norm schedule did not establish reproducible gains.
- A four-byte radix histogram preserved the full ordering and tie rules but increased four-row Index time on the 4K prompt from 1.215 to 1.484 ms. Three eight-bit passes alone cannot distinguish all 31 ordering bits.
- Indexed recurrent, PLE and tail reads preserved strict edit tokens but gave no clear improvement in the estimated gap. The trial kept the small attention KV suffix copies. The final build retains the original journal and CPU MTP.

The changes leave argmax, logit materialization, recurrent normalization, output projection and submission scheduling unchanged. The run does not evaluate compressed router weights, GPU MTP or Metal 4. The local build introduced no new SDK calls. A macOS 15 runner was not used locally.

## Strict prose follow-up

Two additional ABBA blocks used fresh servers and the same 4K warmup followed by a single 128-token prose completion. The main block remains in the live table. A separate same-process diagnostic showed substantially faster subsequent generations on identical text even with zero prompt-cache hits. Those repeated requests are excluded from the fresh-server comparison.

| Measurement | A1 | B1 | B2 | A2 | A mean | B mean | Change |
|---|---:|---:|---:|---:|---:|---:|---:|
| Strict prose 2 | 65.466 | 75.293 | 75.293 | 75.361 | 70.413 | 75.293 | +6.93% |
| Strict prose 3 | 75.945 | 73.894 | 76.572 | 75.526 | 75.736 | 75.233 | -0.66% |

Across the three blocks, the unweighted strict prose means were 74.13 tok/s for A and 74.15 tok/s for B. The direction varied across blocks.
