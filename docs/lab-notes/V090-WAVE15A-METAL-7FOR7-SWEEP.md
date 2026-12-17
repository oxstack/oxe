# Wave 15A · Qwen4 on Apple M4 Pro

**Default Metal won all seven median comparisons against CPU steps.** The two prompt workloads score complete HTTP wall time. The other five score sustained generation. Both arms used automatic Metal prefill and the same [preview build](https://github.com/oxstack/oxe/commit/d1b652d53e2fc2e79bbcafafe6c49818bdb139e6). [Measurements and hashes](V090-WAVE15A-METAL-7FOR7-SWEEP.json) · [Wave 14A](V090-WAVE14A-METAL-DEFAULT-CROWN.md)

The 4K median cleared the 7.95 s target. Warm edit missed 175 tok/s by 30.00 tok/s. Prose and code missed 73 tok/s by 5.42 and 1.08 tok/s. Compared with Wave 14A Metal, warm edit rose from 141.43 to 145.00 tok/s, prose fell from 68.31 to 67.58 and code was essentially flat at 71.92 versus 71.91. CPU baselines also shifted between waves.

## Interleaved medians

Each column is the median of three runs. Rates are whole-prompt tok/s for the first two requests and decode tok/s for the rest. A negative wall change is faster.

| Request, input → output | CPU tok/s | Metal tok/s | Rate change | CPU wall ms | Metal wall ms | Wall change |
|---|---:|---:|---:|---:|---:|---:|
| 4K 4,096 → 64 | 582.60 | 653.97 | +12.25% | 8,722.7 | 7,671.3 | -12.05% |
| 16K 16,384 → 64 | 411.54 | 433.70 | +5.39% | 41,012.6 | 39,140.5 | -4.56% |
| Prose 44 → 128 | 66.16 | 67.58 | +2.13% | 2,251.5 | 2,177.7 | -3.28% |
| Code 53 → 160 | 65.50 | 71.92 | +9.80% | 2,788.5 | 2,477.7 | -11.15% |
| Cold edit 985 → 192 | 70.49 | 116.65 | +65.49% | 4,549.4 | 3,393.4 | -25.41% |
| Warm edit 985 cached → 192 | 141.38 | 145.00 | +2.56% | 1,361.1 | 1,326.6 | -2.54% |
| Sampled 44 → 48 | 63.22 | 79.64 | +25.98% | 1,022.2 | 801.4 | -21.60% |

The medians hide overlap. Metal won two of three warm-edit pairs and two prose pairs. CPU warm edit ranged from 133.61 to 147.26 tok/s and Metal from 139.34 to 145.98. The third Metal 4K request took 7.974 s. CPU cold edit ranged from 65.82 to 109.46 tok/s. Treat these as three paired observations on one machine.

At 4K, CPU and Metal ingested the prompt in 7,030.6 and 6,263.3 ms. The 64-token tails took 1,671.5 and 1,372.4 ms. Independent stage medians need not sum to the median wall time.

The 16K tail favored CPU despite the total wall win. Neither comparison isolates kernel speed.

CPU and Metal median process peaks were 20.81 and 18.36 GiB, with maxima of 20.90 and 19.02 GiB. Both arms measured 0.00% median idle CPU. Maximum combined queue, render and tokenization time was 0.170 and 0.068 ms. These local pretokenized, nonstreaming requests exclude chat rendering, proxy and SSE costs.

## Verification profile

Milliseconds per verification step except for distinct layer–expert pairs. T4 pools prose, code and sampled requests. Wave 15A includes 84 complete T4 steps and excludes one first prose step with invalid GPU timestamps. T25 uses all seven such steps from the second edit. Wave 14A had 70 T4 and six T25 observations. Each cell is a median. Counter sampling changes encoder boundaries. The intervals overlap, so adding the pass times overstates potential savings.

| Metric | Wave 14A T4 | Wave 15A T4 | Wave 14A T25 | Wave 15A T25 |
|---|---:|---:|---:|---:|
| experts | 769.000000 | 758.500000 | 3020.000000 | 3058.000000 |
| history | 0.000041 | 0.000041 | 0.000042 | 0.000042 |
| state | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| cache | 0.001086 | 0.001207 | 0.000273 | 0.001126 |
| ple_wait | 0.277125 | 0.571584 | 0.012042 | 0.013458 |
| encode_other | 2.830084 | 2.113958 | 2.643978 | 2.853793 |
| buffer_gap | -0.712084 | 0.000812 | -4.464250 | 0.000708 |
| commit | 0.018625 | 0.022021 | 0.007770 | 0.014875 |
| submit_to_gpu | 0.494895 | 0.477834 | 0.072604 | 0.084792 |
| wake | 0.094042 | 0.107583 | 0.120708 | 0.108417 |
| wall | 32.801771 | 34.220541 | 165.635105 | 167.576708 |
| gpu | 31.418375 | 32.828875 | 164.163354 | 166.229833 |
| gather | 0.204000 | 0.187000 | 0.025500 | 0.027000 |
| Norm | 1.130022 | 1.092379 | 1.463315 | 1.482792 |
| HyperDown | 2.536957 | 2.500419 | 20.987849 | 21.362209 |
| HyperRaise | 1.605355 | 1.713333 | 7.117879 | 7.429542 |
| Ple | 0.384562 | 0.405334 | 1.220375 | 1.211584 |
| GdnQkv | 3.510129 | 3.650895 | 19.168374 | 19.445331 |
| Z | 3.230687 | 3.347626 | 13.212231 | 14.282621 |
| Conv | 1.721148 | 1.648439 | 2.871273 | 2.842417 |
| Gdn | 0.501977 | 0.520126 | 2.240481 | 2.272294 |
| Index | 0.192126 | 0.192583 | 0.661209 | 0.630543 |
| Query | 0.819729 | 0.843001 | 4.515583 | 4.311334 |
| Key | 0.418500 | 0.456416 | 2.854459 | 2.429667 |
| Value | 0.420436 | 0.458249 | 2.143791 | 2.428748 |
| Rope | 0.323148 | 0.326854 | 0.351020 | 0.369084 |
| Attention | 0.850000 | 0.889583 | 5.227436 | 5.447792 |
| Output | 1.843606 | 1.901603 | 8.843978 | 8.967502 |
| Router | 1.661980 | 1.782871 | 7.714753 | 8.135628 |
| GateUp | 7.932063 | 8.285792 | 38.954649 | 40.055919 |
| Down | 4.376187 | 4.553894 | 21.171126 | 21.666126 |
| Post | 0.209726 | 0.229189 | 0.412793 | 0.420833 |
| Shared | 1.696481 | 1.823126 | 9.768706 | 9.651959 |
| SharedDown | 2.431310 | 2.580603 | 15.558584 | 15.959627 |
| Head | 2.457708 | 2.618271 | 20.993333 | 19.588667 |
| Argmax | 0.020563 | 0.021125 | 0.082042 | 0.081792 |
| pass_sum_less_gpu | 8.865497 | 9.040672 | 43.224537 | 44.213871 |
| Wall less GPU | 1.338104 | 1.421750 | 1.471750 | 1.402000 |

## What changed

Expert prewarm registers 40 no-copy views and requests residency before publishing readiness. The model owns these views until idle eviction or teardown. Each context retains a separate dense weight set. The first step can submit early once the arena checks succeed. The bounded host worker gathers 16 n-gram IDs per row for a single PLE consumer at layer 1. There is no later layer-wise PLE batch. The trial split after layer 0 reduced measured waiting but left a gap between buffers. The selected split covers three layers.

The wide Q6_K head groups adjacent four-row SIMD tiles for the same output channels and predicates partial tiles. This preserves the lane order, FP32 activation dots and SIMD reduction. Co-scheduling tiles allows cache reuse. It does not establish a particular reduction in DRAM traffic.

T4 encoding outside the named operations dropped from 2.830 to 2.114 ms. PLE wait rose from 0.277 to 0.572 ms and the GPU span grew by 1.411 ms. A separate first 4K step still showed 120.31 ms from commit to GPU start and a 9.04 ms buffer gap. Prewarming removes the need to build the expert set in that step. It does not eliminate first-use latency.

The T25 head fell from 20.99 to 19.59 ms while step wall rose from 165.64 to 167.58 ms. The warm improvement came with fewer verification calls. When all 128 suffix tokens match and there is no recorded workspace disagreement, greedy Metal can propose up to 24 workspace tokens immediately. The target verifies each row. A miss restores staged growth. Sampling and CPU proposals retain their old schedule. The profiled warm request used seven 25-row steps and one 16-row step, down from ten steps in Wave 14A. All three scored Metal runs accepted 183/183 warm drafts.

### Alternatives tested

These development probes used earlier builds and are excluded from the scored results.

- A combined eight-row dense, Hyper and shared trial with a single-output shared down slowed T25 to 205.69 ms. On synthetic 2,048 → 8,192 Q8 projections at T25, 30 four-row, four-output dispatches took 12.52 ms versus 17.62 ms with eight rows and two outputs. A single 248,320-output Q6 head took 23.19 versus 35.30 ms in the same comparison. Four outputs at eight rows reached 23.17 ms. These probes used an initial warmup and seven samples. Keep four-row reuse for Q8 and group the Q6 tiles.
- At 25 routes per expert, eight-route tiles beat both 12 and 16 for Q4_K, R4 and Q5_K in a synthetic sweep. R4 at exactly 12 routes was one exception. Each sample repeated ten dispatches on uniform route counts, with two warmups and seven timed samples. Reference work ran concurrently. The production kernels retain eight routes per pass.
- With profiling and the original confirmation schedule, capping the window at 16 rows gave 131.91 tok/s. Rounding the 9, 17 and 25 windows down to 8, 16 and 24 gave 141.01 versus 141.15 at the original widths. All three generated the same warm hash. These single probes motivated keeping width 25.

## Exactness and numerical quality

The scored responses matched 42/42 plain token-ID SHA-256 oracles. Each backend used its own plain continuation with the same prompt schedule. The sample checks use a fixed seed. They do not test the entire sampling distribution.

The [teacher-forced comparison](V071-APPLE-M4-PRO-METAL-PREFILL-WAVE4.md#reproduction) used 5,548 rendered IDs and 64 aligned rows with 248,320 finite logits each. [llama.cpp](https://github.com/ggml-org/llama.cpp/commit/a4b2f3b199bf8aef260b04c13ddddad32225a0ea) offloaded 42/42 layers. The independent reference used dequantized weights, FP32 projections and FP32 KV. KL is in nats, with the reference distribution first.

| Reference → candidate | Top-1 | First KL | Decode KL, 63 rows | All 64 KL |
|---|---:|---:|---:|---:|
| fp32 → llama | 63/64 | 0.065276 | 0.002589 | 0.003568 |
| fp32 → cpu | 64/64 | 0.042339 | 0.003618 | 0.004223 |
| fp32 → metal | 63/64 | 0.014766 | 0.002923 | 0.003108 |
| llama → cpu | 63/64 | 0.006997 | 0.003650 | 0.003702 |
| llama → metal | 64/64 | 0.033360 | 0.001506 | 0.002004 |

The first row drives oxe Metal’s all-row advantage against FP32. llama.cpp had lower KL over the remaining 63 rows.

The rebased release reproduced the Metal logit and continuation files byte-for-byte. The aligned CPU, FP32 and llama.cpp references were computed before the rebase. Both resident tests passed, including quiet replay, full-logit rejection, rewind, poisoned siblings and checkpoint export through width 25. Both Metal shader suites passed, including 18 grouped Q6 widths and the 1–25 expert panel comparison. Formatting, workspace Clippy with warnings denied, locked workspace tests (1,898 passed and 127 ignored), five release SAM tests and the tree scan passed. The [test-only follow-up](https://github.com/oxstack/oxe/commit/93521bee14f39f5d265ecc78fc288eb60c5109dd) updates the scoped copy fixture for the new argument.

## Reproduction

Use an M4 Pro with 16 GPU cores and 48 GiB on macOS 27.3, Qwen4-35B-A3B-UD-Q4_K_S and the pinned production ggml libraries. Build the locked Flash release with Rust 1.100.1 and OpenMP_ROOT unset. Render once from v0.5.18 with the [live driver](../../tools/lab/m4-night/live.py). Follow the [Wave 14A protocol](V090-WAVE14A-METAL-DEFAULT-CROWN.md#reproduction) with one binary. A sets `OXE_METAL_QWEN_STEP=0`. B leaves it unset. Use strict mode, one sequence, context 18,432, ubatch 2,048, Q8 KV, native MTP depth three, eight decode and eight batch threads, idle reprefill off and KMP_BLOCKTIME=0. Start a fresh process and cache for each arm. Wait for all 40 layers at 256/256 R4 experts. Only the warm edit reuses the preceding prompt. Sample at temperature 0.6 with seed 42. Include that request in each plain arm with `--spec-type none`.

Use the two plain runs for hashes only. Builds and tests overlapped those controls. Run A B / B A / A B without profiling, tests or builds. Measure peak process RSS with wait4 and idle process CPU for three seconds after settling for two. Background services, filesystem caches and clocks were uncontrolled. Profile separately with `OXE_METAL_STEP_PROFILE=1`. Keep inputs, raw traces and logits local.
