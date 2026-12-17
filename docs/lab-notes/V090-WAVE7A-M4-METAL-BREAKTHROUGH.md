# Wave 7A · M4 Pro routed Metal verification

[Measurements and output hashes](V090-WAVE7A-M4-METAL-BREAKTHROUGH.json) · [Control](https://github.com/oxstack/oxe/commit/be6f9f50db03cedba5461592828f5361c35989e3) · [Wave 6A](V090-WAVE6A-M4-SME2-AND-METAL-TREE.md)

## Routed weights

The existing Metal verifier already buckets tokens by expert, fuses gate/up with SwiGLU and reuses decoded weights across up to eight routes. **Route count is local to one expert.** A four-token verification window can execute many singleton tiles. The synthetic eight-expert probe gives every expert all four tokens.

R4 stores rows 0 and 2 in opposite nibbles of the same bytes, likewise rows 1 and 3. A SIMD group now computes these pairs together. For one to four routes, each lane reads the eight packed bytes once and produces both rows for two consecutive float4 dots. Q4_K and Q5_K share scale and minimum extraction across the two dots and read each eight-code stripe as a uint2. Q5_K also reads its high bits as a pair. The singleton down path uses the same decoder. Weight rounding, activation precision, lane assignment along K, FP32 reduction order and ranked accumulation stay unchanged. There are no additional buffers or synchronization points.

The eight-route gate/up tile holds 32 FP32 accumulators per lane. Eagerly expanding both halves of each stripe drove R4 down to 42.12 GB/s in a development run. The selected path keeps the new R4 channel mapping and expands four values at a time for five to eight routes.

| Effective GB/s, control → candidate | T1 | T4 | T8 |
|---|---:|---:|---:|
| R4 IQ4_XS gate/up | 118.41 → 181.96 | 89.36 → 106.21 | 53.05 → 59.77 |
| Q4_K gate/up | 89.46 → 139.75 | 72.96 → 99.60 | 50.11 → 49.72 |
| Q5_K down | 87.93 → 142.90 | 70.24 → 75.44 | 53.46 → 56.01 |
| Q8_0 2048 → 8192 | 244.78 → 231.18 | 220.31 → 217.88 | 129.31 → 128.43 |
| Q6_K 2048 → 248320 | 232.88 → 226.42 | 170.01 → 169.52 | 83.17 → 83.13 |

Three process medians per arm in A B B A A B order, each with two warmups and seven GPU timings from [qwen_step.mm](../../tools/lab/macos/qwen_step.mm). Compilation of unrelated CPU code overlapped these probes. Decimal GB/s counts logical packed bytes once. The singleton down probe omits the production combine. The unchanged dense kernels give a sense of run variation. T8 Q4_K was slightly lower and the T4 and T8 bandwidth goals remain open.

### Dense trials

Two four-column tiles address the same Q8_0 weights. Physical DRAM reads depend on cache behavior. A single eight-column, four-output register tile reached 80.64 GB/s. The existing half-input SIMD matrix panel reached 117.38 GB/s at T8 and changes operand rounding. Grouping neighboring four-column tiles in one workgroup reached 126.15 GB/s. Changing the output tile to two or eight channels reached 99.48 and 105.16 GB/s. A paired Q6_K unpack trial reached 156.81 and 73.33 GB/s at T4 and T8. These exploratory measurements did not justify a dense dispatch change.

## Live stage profile

The [server driver](../../tools/lab/m4-night/live.py) ran prose then code in each fresh process, after the 40/40 prewarm message. Only Metal used `OXE_METAL_STEP_PROFILE=1`. The profiler splits the encoder into passes. Stage counters can overlap and include waits, so the columns do not sum to command-buffer GPU time. Wall less GPU is calculated per step. The CPU embedding gather precedes that wall timer.

| Median ms across 40 layers | GPU | Gate/up + SwiGLU | Down | Dense | GDN | QSA | Head | Wall less GPU | Gather |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Prose T2 control, 68 steps | 28.43 | 7.08 | 4.42 | 9.47 | 2.01 | 1.35 | 1.90 | 1.84 | 4.02 |
| Prose T2 candidate, 68 steps | 24.95 | 5.00 | 2.94 | 9.35 | 1.95 | 1.35 | 1.88 | 1.76 | 3.64 |
| Code T2 control, 77 steps | 28.55 | 7.05 | 4.44 | 9.38 | 2.03 | 1.48 | 1.88 | 1.80 | 0.04 |
| Code T2 candidate, 23 steps | 24.39 | 5.11 | 2.88 | 9.39 | 2.04 | 1.20 | 1.89 | 1.87 | 0.04 |
| Code T4 candidate, 31 steps | 32.73 | 7.75 | 4.85 | 10.17 | 2.68 | 1.55 | 2.46 | 1.84 | 1.44 |

The live scheduler chose T2 most often on prose and reached T5 on code. Prose took 74 verification steps and accepted 53/70 drafts on both Metal arms. CPU accepted 60/83. Code changed from 68/87 to 88/134, reducing Metal verification from 91 to 71 steps. CPU accepted 77/102. The candidate's median MTP observation was 1.67 ms for prose and 0.64 ms for code. Total observed draft times were 118 and 131 ms. Routed work and dense projections dominated these traces. The code width mix varied, so its overall throughput difference also includes scheduling effects. There is no isolated evidence supporting a copy threshold change. Draft selection and verification policy stay unchanged.

## Strict server medians

**Keep `OXE_METAL_QWEN_STEP=1` opt-in.** The candidate improved all five decode medians over Wave 6A Metal. It beat CPU on cold edit. Warm edit came within 1.3% of CPU. Prose, code and seeded sampling missed the CPU gate.

| Workload | CPU default | Wave 6A Metal | Wave 7A Metal | Δ vs 6A | Δ vs CPU |
|---|---:|---:|---:|---:|---:|
| 4,096 → 64 prefill | 593.91 | 586.68 | 592.51 | +1.0% | -0.2% |
| 16,384 → 64 prefill | 416.60 | 406.53 | 417.20 | +2.6% | +0.1% |
| Prose 44 → 128 | 66.03 | 49.99 | 55.10 | +10.2% | -16.5% |
| Code 53 → 160 | 73.65 | 59.11 | 63.05 | +6.7% | -14.4% |
| Edit 985 → 192 | 70.79 | 79.47 | 88.24 | +11.0% | +24.6% |
| Warm edit 985 cached → 192 | 143.79 | 127.60 | 141.99 | +11.3% | -1.3% |
| Sampled prose 44 → 48 | 71.49 | 48.37 | 54.11 | +11.9% | -24.3% |

All rates are server tok/s. The first two rows report whole-prompt prefill. The step patch leaves prefill unchanged, so the small prefill differences do not establish a speedup. Other rows measure sustained decode. The edit pair reused the entire prompt on the second call only. Native MTP and SAM were enabled. Sampling used temperature 0.6 and seed 42. Both Metal arms accepted 159/171 cold and 181/181 warm edit drafts in every timed run. CPU warm edits accepted 173/177, 181/181 and 170/174. Different continuations and adaptive widths limit attribution across backends.

Median process peak RSS from wait4 was 20.08 GiB for CPU, 15.88 for Wave 6A and 15.82 for Wave 7A. The maximum candidate peak was 15.86 GiB. These numbers include file residency effects and do not measure total unified memory. Every timed process reported 0.00% idle CPU from the change in ps CPU time over three seconds after settling for two seconds.

Apple M4 Pro, 48 GiB, macOS 27.3, Qwen4-35B-A3B-UD-Q4_K_S, Q8 KV, all 256 R4 experts per layer. Rust 1.100.1 release Flash binaries with pinned production ggml archives and OpenMP_ROOT unset. Context 18,432, ubatch 2,048, one sequence, eight decode and eight batch threads, Metal auto, no idle reprefill. Host clocks and background system services were uncontrolled. No concurrent lab builds or tests during timed runs.

Run the Wave 6A live driver with its v0.5.18 fixture, rendering once. Wait for all 40 layers to warm before requests. Use a new server and cache per process. Run CPU, old, new, new, old, CPU, CPU, old, new. Filtering for either control gives A B B A A B with three shared candidate runs. CPU leaves the step flag unset. Both Metal arms set it to 1. Disable profiling for these runs. Follow with one plain process per arm using `--spec-type none`.

## Fixed-width candidate profile

To cover widths missing from the adaptive trace, a disposable release test captured each prompt and its greedy continuation from the candidate profile. It prefills the 44 or 53 prompt IDs, saves the compact checkpoint, then restores it before verifying the first four or eight continuation IDs as a linear window. Each row is the median of nine verifies, all with finite logits. The test commits the full window after each verify. These are forced windows, with restoration costs inside the encoder where applicable. They exclude draft generation. The live scheduler does not have to choose these widths.

| Median ms across 40 layers | GPU | Gate/up + SwiGLU | Down | Dense | GDN | QSA | Head | Wall less GPU | Gather |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Prose T4 | 32.76 | 8.87 | 5.13 | 9.44 | 0.95 | 1.04 | 2.46 | 3.19 | 0.024 |
| Prose T8 | 55.50 | 14.83 | 7.96 | 17.13 | 1.35 | 1.09 | 5.01 | 3.22 | 0.045 |
| Code T4 | 32.34 | 7.95 | 4.94 | 9.44 | 1.03 | 1.09 | 2.46 | 3.10 | 0.018 |
| Code T8 | 54.82 | 14.25 | 7.85 | 16.99 | 1.36 | 1.08 | 5.01 | 3.17 | 0.046 |

## Correctness

Each arm matched its own plain decoder on **18/18 greedy streams**. The two Metal plain runs also agreed. All three candidate seed-42 samples matched the first Wave 6A sample. CPU samples were repeatable but differed from Metal. This tests one seeded request and cannot establish distributional equality. The JSON records draft counts and estimates target steps as generated tokens minus the initial prefill token and accepted drafts. The profile counts actual Metal commands separately.

The [shader test](../../crates/qwen4exp/tests/metal_step.mm) checks 131,072 eight-value stripes per format against the original unpacker bitwise and compares routed tiles against singleton execution. The [resident replay test](../../crates/server/src/qwen4_engine.rs) passed full-logit comparison through width 25, branch rejection, checkpoint export and rewind. Use the [Wave 5A commands](V090-WAVE5A-M4-PRO-GGML-GRADE-METAL.md#reproduction) with the local GGUF in `OXE_MODEL_QWEN4`.

### Numerical gate

The [teacher-forced comparison](V071-APPLE-M4-PRO-METAL-PREFILL-WAVE4.md#reproduction) used the 5,548-token summary, the Metal continuation and freshly computed references. Enable the step flag on the Metal producer. The CPU follower has Metal prefill and step disabled. Both prewarmed all 40 layers. The [pinned llama.cpp build](https://github.com/ggml-org/llama.cpp/commit/a4b2f3b199bf8aef260b04c13ddddad32225a0ea) offloaded 42/42 layers. Each comparison checks 248,320 finite logits per row, with double-precision KL(reference ‖ candidate) in nats.

| Reference | Top-1 matches | Mean KL | Max absolute logit difference |
|---|---:|---:|---:|
| llama.cpp Metal | 64/64 | 0.00200406830979 | 3.388228 |
| Independent FP32 | 63/64 | 0.00310808769365 | 4.347700 |

**The 0.002 gate failed.** Both means reproduce Wave 6A to the reported precision. The prefill prediction alone contributes 0.03336025 nats, 26% of total KL against llama.cpp. The worst three predictions (zero-based rows 0, 18 and 7) account for 61.2%. The 63 singleton decode rows average 0.00150635, including the effect of the existing prompt state. This split locates the outliers without isolating their arithmetic cause. All 64 predictions count toward promotion. No prefill, KV encoding or logit adjustments were made.
