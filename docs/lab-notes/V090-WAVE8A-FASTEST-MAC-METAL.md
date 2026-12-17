# Wave 8A · M4 Pro resident Metal verification

**Keep OXE_METAL_QWEN_STEP=1 opt-in.** On Qwen4-35B-A3B-UD-Q4_K_S, cold edit reached 90.28 tok/s, 28.8% above the CPU default. All five decode medians increased over Wave 7A in this run. The other four decode workloads and both prompt medians trailed the CPU control. Prose, code and sampled decode also fell short of the proposed 75.5 tok/s bandwidth-normalized target. That target is an estimate, with no direct Strata run in this experiment. Mean KL missed the numerical gate.

[Measurements and hashes](V090-WAVE8A-FASTEST-MAC-METAL.json) · [CPU control](https://github.com/oxstack/oxe/commit/be6f9f50db03cedba5461592828f5361c35989e3) · [Wave 7A control and branch base](https://github.com/oxstack/oxe/commit/bfba0036bd31d28691394805089431799691bc72)

## Interleaved server medians

| Strict workload, tok/s | CPU default | Wave 7A | Wave 8A | vs CPU | vs 7A |
|---|---:|---:|---:|---:|---:|
| Prefill 4,096 → 64 | 639.22 | 636.91 | 631.10 | −1.3% | −0.9% |
| Prefill 16,384 → 64 | 441.13 | 441.29 | 437.52 | −0.8% | −0.9% |
| Prose 44 → 128 | 69.98 | 55.55 | 58.42 | −16.5% | +5.2% |
| Code 53 → 160 | 69.43 | 60.11 | 63.26 | −8.9% | +5.2% |
| Cold edit 985 → 192 | 70.07 | 88.84 | 90.28 | +28.8% | +1.6% |
| Warm edit 985 cached → 192 | 158.25 | 142.43 | 142.97 | −9.7% | +0.4% |
| Sampled 44 → 48 | 68.26 | 55.65 | 56.59 | −17.1% | +1.7% |

The first two rows measure whole-prompt ingestion. The remaining rows measure decode. Small differences are within observed run variability. For example, CPU code ranged from 61.43 to 74.92 tok/s. The 16K request used a resident initial chunk and continuation passes. The CPU control was built from main before the workflow-only change in #263.

All nine timed servers measured 0.00% idle CPU. Median peak process RSS was 21.45 GiB for CPU, 19.01 for Wave 7A and 18.75 for Wave 8A. Wave 8A ranged from 17.97 to 19.21 GiB. Both Metal medians exceed the earlier 15.82 GiB Wave 7A measurement. File residency varies between runs.

| Workload | Arm | Drafts accepted | Drafts proposed | Estimated steps | Tokens per estimated step |
|---|---|---:|---:|---:|---:|
| Prose | CPU | 60 | 79 | 67 | 1.90 |
| | 7A | 53 | 70 | 74 | 1.72 |
| | 8A | 53 | 70 | 74 | 1.72 |
| Code | CPU | 80 | 119 | 79 | 2.01 |
| | 7A | 81 | 120 | 78 | 2.04 |
| | 8A | 86 | 131 | 73 | 2.18 |
| Sampled | CPU | 24 | 42 | 23 | 2.04 |
| | 7A | 17 | 26 | 30 | 1.57 |
| | 8A | 17 | 26 | 30 | 1.57 |

These are per-column medians. The direct profile below counts actual submissions separately, including singleton work outside the estimated speculative steps. Prose and sampled decode show a persistent acceptance gap. Code also changed its adaptive schedule, which limits attribution to individual kernels.

## Correctness and reproduction

All three arms matched their own plain decoder on **18/18 greedy streams**. All three Wave 8A samples matched the first Wave 7A sample. CPU was repeatable across its three samples but produced a different stream. The [resident replay test](../../crates/server/src/qwen4_engine.rs) passed full-logit checks through width 25, branch rejection, checkpoint export and rewind. Use the [Wave 5A commands](V090-WAVE5A-M4-PRO-GGML-GRADE-METAL.md#reproduction) with the first model shard in OXE_MODEL_QWEN4. The comparison measures same-backend speculative parity separately from cross-backend numerical agreement.

## What changed

The resident step used to read 16 sparse per-layer embedding (PLE) rows per token directly from the mapped model before command encoding. The step now submits the checked IDs to the existing bounded PLE row cache and worker. It gathers the token embedding, encodes all forty layers, then drains the worker directly into shared Metal input before commit. Cache misses can overlap encoding. A failed launch or read falls back to the original mapped rows and the same IQ4_NL converter. The worker owns a copy of the IDs and drains an abandoned batch before reuse. This removes one 2,048-float host buffer per token and its copy.

At T1–4, at most 32 routes exist across all tokens. Each token's SIMD group selects eight experts using the existing score order, lowest-index tie rule and normalization. The first SIMD group writes one descriptor per distinct expert in order of first occurrence. The original token and rank still index the contributions summed by the combine. This removes the 256-counter clear and a separate tile dispatch per layer. Wider windows keep the counting path. The shader test compares picked IDs, bitwise weights, tile coverage and both indirect grids at all four widths with identical, partially overlapping and disjoint sets.

The concurrent encoder now pairs QKV with Z, convolution with the recurrent gates, and the two PLE projections. Each pair reads shared inputs and writes separate outputs. The dependent dispatch following each pair retains its barrier. Wave 7A already overlapped shared with routed gate/up and the two down projections for multi-token windows. Native MTP, the scheduler, the full-logit sampler, KV layout and prefill arithmetic are unchanged.

## Method

Apple M4 Pro, 16 GPU cores, 48 GiB, macOS 27.3. Qwen4-35B-A3B-UD-Q4_K_S, Q8 KV, 256/256 R4 experts per layer. Rust 1.100.1 locked release Flash builds with the pinned production ggml archives and OpenMP_ROOT unset. The CPU control uses the server defaults, including eligible Metal prefill. Both Metal arms set OXE_METAL_QWEN_STEP=1. All runs use Metal auto, one sequence, context 18,432, ubatch 2,048, eight decode and eight batch threads, KMP_BLOCKTIME=0 and no idle reprefill.

Use the [live driver](../../tools/lab/m4-night/live.py) with the v0.5.18 fixture rendered once. Use a fresh process and cache per run and wait for 40/40 layers to prewarm. Run 4K, 16K, prose, code, edit, warm edit and sampled prose in that order. Only warm edit reuses the full cached prompt. Sampling uses temperature 0.6 and seed 42. Run CPU, Wave 7A, Wave 8A, Wave 8A, Wave 7A, CPU, CPU, Wave 7A, Wave 8A. Filtering for either control gives A B B A A B. Then disable speculation with --spec-type none and collect one greedy oracle per arm. Compare full output token hashes to the oracle for that arm. Compare seeded streams separately to the first Wave 7A sample. Repetition of one seed cannot verify a distribution.

The server reports whole-prompt and predicted token rates. Use the median of three rates per arm. The estimated verification count subtracts the initial prefill prediction and accepted drafts from generated tokens. Divide the remaining generated tokens after the first by this count for tokens per estimated step. Process peak RSS comes from wait4 and excludes some GPU memory. Idle CPU uses the change in process CPU time over three seconds after settling for two. No concurrent lab builds or tests during timed runs. System services and clocks were uncontrolled.

## Live profile

The [Wave 7A fixed-width profile](V090-WAVE7A-M4-METAL-BREAKTHROUGH.md#fixed-width-candidate-profile) restored a checkpoint and excluded MTP. Its 3.19 ms wall-minus-GPU measurement includes restoration, encoding and synchronization. Native draft time is outside the step timer. The GPU profiler splits work into serial encoders. Timestamp intervals can overlap and include waits. Subtracting selected counters from command-buffer time cannot isolate a barrier cost.

For a separate diagnostic process per Metal arm, set OXE_METAL_STEP_PROFILE=1 and request prose, code, then sampled prose. The following medians in ms use live banks only. The JSON includes all widths and imports. The candidate groups the Z projection with QKV, changing the profiler's pass boundaries. Dense counter changes cannot establish a dense kernel speedup.

| Workload | Steps at width | GPU | Hyper | PLE | Dense | GDN | QSA | Router | Gate/up | Down | Shared | Head | Argmax |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 7A prose T2 | 68 | 24.37 | 4.04 | 0.22 | 9.31 | 2.04 | 1.31 | 1.36 | 5.01 | 2.87 | 1.49 | 1.88 | 0.27 |
| 8A prose T2 | 68 | 25.06 | 4.36 | 0.22 | 6.46 | 2.86 | 1.35 | 1.30 | 5.03 | 2.95 | 1.58 | 1.88 | 0.27 |
| 7A code T4 | 33 | 32.43 | 5.33 | 0.38 | 10.19 | 2.59 | 1.52 | 1.76 | 7.77 | 4.74 | 2.30 | 2.46 | 0.25 |
| 8A code T4 | 18 | 33.73 | 5.85 | 0.39 | 7.16 | 2.89 | 1.68 | 1.69 | 7.96 | 4.94 | 2.48 | 2.46 | 0.24 |
| 7A sampled T2 | 24 | 24.75 | 4.27 | 0.22 | 9.54 | 1.81 | 1.15 | 1.44 | 5.05 | 2.93 | 1.52 | 1.90 | 0.27 |
| 8A sampled T2 | 24 | 24.19 | 4.01 | 0.22 | 6.39 | 2.74 | 1.12 | 1.27 | 5.07 | 2.86 | 1.58 | 1.88 | 0.27 |

| Workload | Gather before timer | Exposed PLE wait and conversion | Other encoding | Submit and wait less GPU | Wall less GPU | Draft observation |
|---|---:|---:|---:|---:|---:|---:|
| 7A prose T2 | 3.236 | included in gather | 1.255 | 0.583 | 1.833 | 0.910 |
| 8A prose T2 | 0.168 | 1.967 | 1.111 | 0.590 | 3.658 | 1.710 |
| 7A code T4 | 4.866 | included in gather | 1.241 | 0.609 | 1.842 | 0.596 |
| 8A code T4 | 0.156 | 4.715 | 1.148 | 0.629 | 6.476 | 0.686 |
| 7A sampled T2 | 1.297 | included in gather | 1.221 | 0.567 | 1.795 | 1.605 |
| 8A sampled T2 | 0.008 | 0.001 | 1.126 | 0.543 | 1.685 | 0.645 |

Draft observations cover all widths for each request. Live history, recurrent imports and cache setup each had medians under 0.002 ms in these groups. PLE overlap varied. Code T4 still waited nearly the full gather duration. Changing width mixes and page residency complicate attribution. On sampled prose, 31 full verification-logit copies took 0.761 ms in total, median 0.024 ms. This measures the host memcpy alone. The 31 Metal verification steps for 48 tokens matter much more. We retained the existing stochastic path. T4 missed the 24 ms threshold, so no depth or tree policy change was justified.

## Single-pass matrix experiment

Build [qwen_step.mm](../../tools/lab/macos/qwen_step.mm) using the [Wave 5A commands](V090-WAVE5A-M4-PRO-GGML-GRADE-METAL.md#reproduction). Run with --panels and without arguments in three successive pairs. Each process reports the median of seven GPU samples after two warmups per shape. The table uses the median of those three reports. Decimal GB/s counts logical packed weight bytes once. It does not measure physical DRAM reads.

| Projection, effective GB/s | T1 | T4 | T8 | T16 | T25 |
|---|---:|---:|---:|---:|---:|
| Q8_0 2048 → 8192, strict | 238.45 | 217.92 | 127.00 | — | — |
| Q8_0 panels | 179.96 | 174.90 | 175.99 | 103.78 | 58.54 |
| Q6_K 2048 → 248320, strict | 233.83 | 170.02 | 83.19 | — | — |
| Q6_K panels | 152.36 | 152.20 | 151.92 | 97.23 | 55.09 |
| R4 gate/up | 175.48 | 104.07 | 58.85 | — | — |
| Q4_K gate/up | 134.64 | 100.66 | 48.82 | — | — |
| Q5_K down | 136.00 | 72.69 | 55.45 | — | — |

One SIMD group owns 32 output channels and stages a 32-element weight stripe once across up to four eight-token panels. It multiplies half fragments into FP32 accumulators. The lab checks every output of the uniform packed fixture against an independent host calculation, including padded rows. T8 improved by 39% and 83% respectively. The matrix path loses at T1 and T4 and changes activation rounding and reduction order. It remains lab-only. The routed probes use eight experts selected by every token. Real routing includes many singletons. Bundling four channel pairs per group in a development probe reduced R4 T1 from 182.67 to 152.31 GB/s while improving Q5_K T4 from 75.46 to 93.30. We kept the current production grouping.

## Numerical gate

The [teacher-forced procedure](V071-APPLE-M4-PRO-METAL-PREFILL-WAVE4.md#reproduction) uses the v0.5.18 summary fixture, 5,548 prompt tokens, one prefill prediction and 63 singleton predictions. Enable the step on the Metal producer, disable Metal prefill and step for the CPU follower, and check both prewarm logs. Use the same continuation for both independent references. [llama.cpp](https://github.com/ggml-org/llama.cpp/commit/a4b2f3b199bf8aef260b04c13ddddad32225a0ea) offloaded 42/42 layers. The FP32 projection reference used dequantized weights and FP32 KV. The comparison checked 248,320 finite logits per row and computed KL(reference ‖ oxe) in double precision.

| Reference | Top-1 | Mean KL, nats | Max absolute difference |
|---|---:|---:|---:|
| llama.cpp Metal | 64/64 | 0.00200406830979 | 3.388228 |
| Independent FP32 | 63/64 | 0.00310808769365 | 4.347700 |

All three logit exports match the [Wave 7A hashes](V090-WAVE7A-M4-METAL-BREAKTHROUGH.json). The llama.cpp comparison gives 0.03336025 for row zero and a mean of 0.00150635 for the following 63 predictions. All rows count. The full mean misses 0.002.

The prefill chain returns the residual to ggml for the final hyperconnection mix and Q6_K projection. In a discarded build, applying the Metal singleton normalization, mix and head to that residual raised the first-row KL to 0.03474926. The step state handoff follows this prediction. Replacing the head alone did not explain the discrepancy. The cause earlier in the computation remains unresolved. Only row zero from this experiment is informative. Its subsequent verifier mistakenly skipped dispatching the router score projection. Restoring that dispatch and rerunning the full comparison produced the hashes above.
