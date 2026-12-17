# Wave 9A · Qwen4 resident verification on M4 Pro

**Keep `OXE_METAL_QWEN_STEP=1` opt-in.** Cold edit reached 81.82 tok/s, 11.7% ahead of the CPU default. Warm edit and 16K prompt ingestion finished within 2% of CPU. Prose, code, sampled decode, 4K prompt ingestion, idle CPU and numerical accuracy missed the targets. The measurements cover three oxe builds on one machine.

[Measurements, token hashes and profiles](V090-WAVE9A-MAC-WORLD-RECORD.json) · [Wave 8A methodology](V090-WAVE8A-FASTEST-MAC-METAL.md)

## Interleaved server medians

| Workload, tok/s | CPU default | Wave 8A | Wave 9A | 9A vs CPU | 9A vs 8A |
|---|---:|---:|---:|---:|---:|
| Prefill 4,096 → 64 | 604.33 | 601.80 | 577.44 | −4.5% | −4.0% |
| Prefill 16,384 → 64 | 435.98 | 444.03 | 442.60 | +1.5% | −0.3% |
| Prose 44 → 128 | 70.15 | 57.29 | 61.24 | −12.7% | +6.9% |
| Code 53 → 160 | 70.23 | 65.16 | 65.38 | −6.9% | +0.3% |
| Cold edit 985 → 192 | 73.26 | 90.17 | 81.82 | +11.7% | −9.3% |
| Warm edit 985 cached → 192 | 142.10 | 142.52 | 142.50 | +0.3% | −0.02% |
| Sampled 44 → 48 | 69.18 | 53.44 | 55.38 | −20.0% | +3.6% |

The 16K run includes the initial resident chunk and all continuation passes. Cold edit median request wall time was 4,517 ms against CPU’s 4,468 ms. The 16K request took 39.02 s against CPU’s 38.64 s. With three runs per arm, small differences are inconclusive.

Eight timed servers measured 0.00% idle CPU. Wave 9A run 2 measured 0.33%, one 10 ms tick during the idle interval. Median peak process RSS was 21.36 GiB on CPU, 18.81 GiB on 8A and 25.78 GiB on 9A.

| 9A run | PLE view admitted | Peak RSS, GiB | 4K prefill | 16K prefill | Prose | Code | Cold edit |
|---|---|---:|---:|---:|---:|---:|
| 1 | Yes | 28.35 | 594.56 | 442.60 | 65.02 | 65.38 | 80.94 |
| 2 | No | 18.02 | 577.44 | 455.05 | 59.11 | 59.79 | 90.14 |
| 3 | Yes | 25.78 | 567.70 | 431.16 | 61.24 | 67.95 | 81.82 |

Admission depends on available memory at load. Both admitted runs had higher RSS, faster prose and slower cold edit than the fallback run. The 28.35 GiB high exceeded the highest CPU observation by 6.89 GiB. These are associations across three runs with uncontrolled file residency. We did not demonstrate the proposed 11.4 ms step saving.

## Adaptive verification

The [native MTP scheduler](../../crates/server/src/qwen4_engine.rs) initializes its cost model per engine. It updates observed verify times and serial draft costs, estimates cumulative acceptance by depth and compares expected throughput across depths and copy candidates. A fresh server has no previous server's PLE timings. Slow reads during the current run still enter observed wall time.

| Workload | CPU accepted / proposed | 8A accepted / proposed | 9A accepted / proposed | Estimated tokens per step, CPU / 8A / 9A |
|---|---:|---:|---:|---:|
| Prose | 63 / 90 | 53 / 70 | 53 / 70 | 1.98 / 1.72 / 1.72 |
| Code | 65 / 93 | 90 / 138 | 76 / 120 | 1.69 / 2.30 / 1.92 |
| Sample | 24 / 40 | 17 / 26 | 17 / 26 | 2.04 / 1.57 / 1.57 |

Each count is a median. For N outputs and A accepted drafts the estimate is (N − 1) / (N − 1 − A). It excludes the prompt prediction. Code changed its draft schedule. Prose and sampling showed no sustained increase in depth. We retained the existing policy and rejection sampler.

## Diagnostic passes

Run prose, code and sampled prose in a separate server with `OXE_METAL_STEP_PROFILE=1`. Each stage boundary ends a serial compute encoder for GPU timestamp sampling. The production encoder overlaps independent work. Times below are per-width medians in milliseconds, including every observed step of that width. Wall time starts after the host embedding gather. PLE wait measures exposed host work after encoding, separate from the GPU PLE stage.

| Workload | Arm | Count | Wall | GPU | Hyper | Shared | PLE wait |
|---|---|---:|---:|---:|---:|---:|---:|
| Prose T2 | 8A | 68 | 27.705 | 24.923 | 4.301 | 1.567 | 0.893 |
| Prose T2 | 9A | 68 | 27.874 | 24.962 | 4.015 | 1.473 | 1.094 |
| Code T4 | 8A | 9 | 38.281 | 33.331 | 5.734 | 3.060 | 3.413 |
| Code T4 | 9A | 35 | 38.055 | 33.576 | 5.788 | 2.445 | 3.108 |
| Sample T2 | 8A | 24 | 27.025 | 24.547 | 4.085 | 1.589 | 0.006 |
| Sample T2 | 9A | 24 | 27.527 | 24.966 | 4.037 | 1.476 | 0.060 |

Both final diagnostic servers used the host PLE worker. These traces do not measure the GPU gather savings. At T2, prose used 68 of 74 submissions and sampled prose used 24 of 31 on both arms. Code used T4 on 9 of 83 steps for 8A and 35 of 71 for 9A. A second 9A profile used T4 on only 7 of 89 code steps. The width mix changes with live calibration.

An earlier candidate shuffled Q8 scales and unrolled eight stripes for shared gate/up at T4. The serialized code T4 shared stage measured 3.45, 3.40 and 2.93 ms in three diagnostics against 2.53 ms on 8A. The final candidate keeps the original shared vector reader and unrolls only T1 and T2. We repeated the interleaved measurements after the change.

## Correctness

All three arms matched their own plain decoder on 18/18 greedy streams. All three 9A sampled streams matched the first 8A sample at seed 42. The [shader tests](../../crates/qwen4exp/tests/metal_step.mm) checked the IQ4_NL gather and compared hyperconnection and shared outputs bitwise against the unfused reference at ten widths. The [live rejection test](../../crates/server/src/qwen4_engine.rs) verified full logits across widths 1–25, tree isolation, recurrent rewind and checkpoint export. Use the [Wave 5A test commands](V090-WAVE5A-M4-PRO-GGML-GRADE-METAL.md#reproduction).

## What ran

The [final candidate](https://github.com/oxstack/oxe/commit/ea904f523daa926c8065983a159ff805d4b01492) used the same crate sources as the submitted PR. The [CPU control](https://github.com/oxstack/oxe/commit/9d650d674abbc26596a0d927c9c76957aedebece) used server defaults, including eligible Metal prompt ingestion. This was main when the control was built, before #265 merged. The [Wave 8A control](https://github.com/oxstack/oxe/commit/9a2e5623c9666ffb60b77e061f5b45a1d68d65c6) and Wave 9A enabled `OXE_METAL_QWEN_STEP=1`. All ran Qwen4-35B-A3B-UD-Q4_K_S in strict mode with Q8 KV, native MTP and 256/256 resident R4 experts on the same 48 GiB M4 Pro with 16 GPU cores. Builds used Rust 1.100.1, locked release Flash and both pinned ggml archives with OpenMP_ROOT unset.

Use the [live driver](../../tools/lab/m4-night/live.py) with its v0.5.18 source and templates. Render once, then use a fresh server and cache per arm, waiting for the 40/40 expert prewarm message. Keep Metal auto, prewarm enabled, one sequence, context 18,432, ubatch 2,048, eight decode and eight batch threads, KMP_BLOCKTIME=0 and idle reprefill disabled. Run the table in order, reusing only the warm edit prompt. The sampled request repeats prose with temperature 0.6 and seed 42. The arm order is CPU, 8A, 9A, 9A, 8A, CPU, CPU, 8A, 9A. Filtering to either comparison with 9A gives A B B A A B.

Use median server prompt rates for whole-prompt ingestion and median predicted-token rates for decode. The JSON includes request wall time. Process peak RSS from wait4 omits some GPU allocations. The idle measurement uses process CPU time over three seconds after two seconds of settling. Background services and clock rates were uncontrolled. For each arm run the same greedy requests once more with `--spec-type none`. Compare the full output token hashes to that arm's oracle. We reused the plain runs of the unchanged CPU and 8A binaries in the final comparison. Repetition at one seed tests repeatability only.

## Resident step

The [shape checks](../../crates/qwen4exp/csrc/chain.inc) require **256 → 8,192** Q8_0 raise matrices. Each has 2,228,224 packed bytes, equal to the 8,192 → 256 down matrix. Across 81 mixes those two projections alone read 360,972,288 logical bytes. At 238 GB/s that represents 1.52 ms before normalization, injection or activation. The profiled Hyper interval includes all of those operations.

Four SIMD groups now compute four adjacent features in each of four streams. They keep gates in threadgroup memory, synchronize locally and mix in stream order. This removes 81 intermediate dispatches and the corresponding encoder barriers. On four-row hyperconnection down and injection tiles, each lane loads a Q8 scale for a block and shares it across the eight lanes consuming that block. Smaller tiles keep the existing vector reader. The original reader already uses a packed char4 load. The shared and routed paths already overlap on the concurrent encoder and shared down already uses the multi-output dense reader.

The IQ4_NL n-gram table has 160,003,584 rows × 72 bytes, or 10.73 GiB. Before expert prewarm the candidate requires room for the table, 18.0625 GiB of R4 experts and 6 GiB of reserve in both available memory and the device working set. It borrows complete mapped pages, touches them in a cancellable background pass and gathers 16 checked rows per token on the GPU. The file pages remain reclaimable. Insufficient headroom, unavailable mapping, unfinished warmup or an ID in the partial tail keeps the batch on the bounded host path. The token embedding still uses the host. This trades startup I/O and page residency for fewer synchronous sparse reads.

## Rejected verifier experiment

A diagnostic build used the [Wave 8A matrix panels](../../tools/lab/macos/qwen_step.mm) for Q8_0 and Q6_K dense projections above four rows. It staged the final panel in threadgroup memory and stored only live rows. After exercising widths through 25 the resident test failed the full-logit comparison at row zero of the six-node tree. Half activation rounding and matrix reduction order differ from singleton execution. The shipped verifier keeps the same reduction across widths.

## Full-vocabulary accuracy

Follow the [teacher-forcing procedure](V071-APPLE-M4-PRO-METAL-PREFILL-WAVE4.md#reproduction) with the v0.5.18 summary, 5,548 prompt tokens, one prompt prediction and 63 singleton predictions. The final producer used Metal step with the host PLE fallback, the CPU follower disabled Metal prefill and step, and the two independent references consumed the same continuation. [llama.cpp Metal](https://github.com/ggml-org/llama.cpp/commit/a4b2f3b199bf8aef260b04c13ddddad32225a0ea) offloaded 42/42 layers. The independent CPU projection reference used FP32 KV and dequantized weights. The comparison checked 248,320 finite logits per row. Values are KL(reference ‖ candidate) in nats.

| Prefill arithmetic | llama.cpp row 0 | llama.cpp 64-row mean | FP32 row 0 | FP32 64-row mean |
|---|---:|---:|---:|---:|
| Shipped, same logit hash as 8A | 0.03336025 | 0.00200407 | 0.01476646 | 0.00310809 |
| Direct GDN instead of eight-row WY | 0.00062962 | 0.00293162 | 0.06674203 | 0.00412723 |
| FP32 attention probabilities and value product | 0.03868975 | 0.00337271 | 0.01032322 | 0.00220875 |
| Also retain FP32 queries and score products | 0.06255414 | 0.00353037 | 0.21874225 | 0.00534197 |
| Metal panel for recurrent Z instead of Accelerate SGEMM | 0.12131076 | 0.00378561 | 0.00034418 | 0.00112540 |
| FP32 panel activations with existing rounded weights | 0.10359719 | — | 0.00001666 | — |

The final diagnostic changed the continuation. Only its first prediction is compared. The other cases all scored 64/64 top-1 against llama.cpp and 63/64 against FP32. The shipped mean against llama.cpp is **0.00200406830979**, above 0.002. The 63 singleton predictions average 0.00150635. All rows count.

Both GDN kernels use FP32 state and accumulation. Switching to the direct recurrence changes the order of operations, the handed-off state and subsequent predictions. The first prediction improved against llama.cpp, while the full mean worsened against both references. On the first prediction alone, KL(FP32 ‖ llama.cpp) was 0.06527577. These tests show sensitivity to arithmetic upstream of the head. They do not establish a single faulty prefill operator. We retained the existing prompt schedule, numerical path and cache identity.
