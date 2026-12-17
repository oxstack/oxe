# Wave 6A · M4 Pro router scheduling and Metal tree verification

[Measurements](V090-WAVE6A-M4-SME2-AND-METAL-TREE.json) · [Control](https://github.com/oxstack/oxe/commit/1195a6ee) · [Wave 5A](V090-WAVE5A-M4-PRO-GGML-GRADE-METAL.md)

## Router scheduling

**Keep the ordered FP32 router opt-in.** The control already used one streaming worker when enabled. The trial keeps that worker, writes the full 256-channel output directly to the graph and retains the existing synchronization before top-k. Packing still costs up to 80 MiB for Qwen4. The switch is `OXE_SME2_ROUTERS=1`. The paired LUT4 experiment was off.

Times in µs for a 2048 → 256 FP32 router. Each entry is the median of three process medians, each with 21 interleaved samples after two warmups. The panel benchmark includes activation packing and output copying and checks byte equality to NEON. It times the standalone projection, including the copy removed from the live graph. Dispatch uses the macOS scheduler. Two workers could run on different clusters, but their placement was neither pinned nor observed.

| T | NEON 8 | SME2 1 | SME2 2 | SME2 8 |
|---:|---:|---:|---:|---:|
| 1 | 28.58 | 9.50 | 13.67 | 11.83 |
| 4 | 109.00 | 15.25 | 19.04 | 26.62 |
| 8 | 96.54 | 20.92 | 24.33 | 37.12 |
| 12 | 112.12 | 27.50 | 34.62 | 45.50 |
| 16 | 132.00 | 34.33 | 43.04 | 52.88 |
| 17 | 134.42 | 44.96 | 54.29 | 73.62 |
| 25 | 180.21 | 56.54 | 63.33 | 87.33 |

For Q8_0 4096 → 2048, the T8 medians were 134.62 µs for eight-worker NEON, 292.33 for one-worker SME2 and 165.17 for two-worker SME2. Two-worker SME2 lost at all seven widths on this shape. On 2048 → 2048 it won at T4 (64.17 vs 68.71 µs) and lost at T8 (95.33 vs 89.42). The receipt also covers 2048 → 8192 and 2048 → 12288. No Q8_0 dispatch change.

## Live strict measurements

Apple M4 Pro, 48 GiB, Qwen4-35B-A3B-UD-Q4_K_S, Q8 KV, 100% resident R4 expert allocation. Rust 1.100.1 release Flash build with pinned ggml archives and OpenMP_ROOT unset. Context 18,432, ubatch 2,048, eight decode and eight batch threads, one sequence, Metal auto, no idle reprefill. Each fresh process had a new cache directory. Native MTP and SAM were enabled except in the plain oracles. Processes ran on a shared machine with uncontrolled clocks.

The CPU series ran A B B A A B, with A the unmodified control and B the ordered router alone. Both arms matched the plain oracle on all 18 greedy token streams. All three B samples matched the first A sample at seed 42. This tests repeatability for one request. The 16K prefill, prose, code and edit medians each regressed by over 1%. Adaptive speculation varied across runs, including 173/177, 174/178 and 173/177 accepted warm-edit drafts on A versus 180/180, 173/177 and 174/178 on B.

| Median | CPU control | SME2 alone | Metal control | Metal tree |
|---|---:|---:|---:|---:|
| 4,096 prefill → 64 | 368.00 | 365.76 | 366.35 | 418.63 |
| 16,384 prefill → 64 | 403.97 | 391.12 | 395.49 | 439.26 |
| Prose 44 → 128 | 68.75 | 66.21 | 50.80 | 51.05 |
| Code 53 → 160 | 69.58 | 59.09 | 58.70 | 56.50 |
| Edit 985 → 192 | 71.15 | 69.31 | 44.30 | 80.99 |
| Warm edit 985 cached → 192 | 147.61 | 151.92 | 48.28 | 127.65 |
| Sampled prose 44 → 48 | 69.83 | 71.00 | 48.89 | 49.39 |
| Peak RSS, GiB | 19.67 | 19.54 | 14.90 | 19.46 |
| Idle CPU, % | 0.00 | 0.00 | 0.00 | 0.00 |

Rates are server-reported tok/s in request order. The two long cases report whole-prompt prefill. The others report decode. Only warm edit reused KV. Sampling used temperature 0.6 and seed 42. RSS comes from wait4. Idle is the change in process CPU time over three seconds after settling for two seconds. One SME2 run recorded 0.33%, all other readings were zero at the resolution of ps.

**Keep Metal opt-in.** Three Metal control processes were followed by three tree processes, with a separate plain run before each series. Each series matched its plain Metal reference on 18/18 greedy streams. Both plain oracles agreed, and all six seeded speculative samples agreed with one another. Warm edit rose 2.64×, from 84/108 to 181/181 drafts accepted in every run. The tree build reached width 25. Code slowed and only edit exceeded the default CPU median. The KL gate also failed.

Median Metal peak RSS increased by 4.57 GiB. Even the plain run increased from 15.11 to 19.38 GiB. New path and candidate pool buffers account for under 70 KiB per context. The series ran at different times, with distinct file residency and system load possible. The prefill path was unchanged. Neither the observed RSS difference nor the faster prefill can be attributed to tree execution from this series.

## Metal implementation and bandwidth

Each verification row gets a bounded root-to-node path. GDN continues in registers along a chain. At a fork it replays only the ancestors' rounded deltas from the pre-verification state. The same path selects the GDN and PLE convolution taps. QSA uses depth for rotation, physical rows for writes and ancestor indices for the causal mask. A pool completed by siblings can have different keys, so tree windows hold a separate candidate pool per node. Commit compacts KV, index history, completed pools, convolution histories and the recurrent journal forward in path order. A rewind then uses the linear prefix of that journal.

The server retains siblings and lets greedy Metal copies with confidence at least 0.9 use their existing match and streak limits before consulting the cost model. This lets wide copies run when calibration has seen only short MTP windows. Sampled selection keeps its existing policy. The live comparison includes both scheduling and kernel changes.

The wide Q8_0 kernel predicates the last four-column tile. T4 retains its branch-free specialization. For eight or more tokens the routed grid groups four adjacent SIMD groups into one workgroup. Each SIMD group still owns two channels. The K traversal, half unpack rounding and FP32 reduction order are unchanged.

| Effective GB/s, control → trial | T1 | T4 | T8 |
|---|---:|---:|---:|
| Q8_0 2048 → 8192 | 231.72 → 234.68 | 217.62 → 224.54 | 116.68 → 129.32 |
| R4 IQ4_XS gate/up | 117.70 → 118.62 | 87.09 → 89.40 | 48.47 → 53.13 |
| Q4_K gate/up | 89.59 → 89.46 | 72.79 → 72.94 | 44.90 → 50.18 |
| Q5_K down | 88.38 → 88.02 | 68.55 → 70.15 | 37.06 → 53.96 |

Both T8 goals remain open. The synthetic probe counts packed bytes once, uses eight experts shared across all tokens, and reports the median of seven GPU times after two warmups. It does not measure DRAM traffic or model route frequency. A single eight-column Q8_0 tile reached 106.12 GB/s in the control's wide probe. Splitting into four-column tiles retained higher throughput while preserving the singleton reduction order.

## Correctness and reproduction

* With the ordered router disabled and enabled on the trial tree, all **20,610,560** finite FP32 values were byte-identical (0 ULP). Each width started with a reset, the same 44-token prose prefix and the first T edit tokens. The seven widths sum to 83 rows of 248,320 values.
* The Metal shader tests check GDN replay, identical siblings, sparse selection through 65,536 positions including a fork across a pool boundary, indirect grids and routed output against singleton execution. The resident full-model test checks widths 1–25 against singleton Metal, poisons a rejected sibling branch, commits nodes 0, 2, 4, 5, exports the checkpoint, rewinds to three and verifies two more tokens.
* Against fresh llama.cpp Metal, **64/64** top-1 choices matched and mean KL was **0.00200406830979** nats. This misses the 0.002 gate. Against the independent FP32 projection fixture the result was 63/64 and 0.00310808769365. The teacher-forced test covers one prefill row and 63 singleton steps. It evaluates numerical agreement separately from speculative tree correctness.

Use the [M4 panel instructions](V090-NIGHT-M4-SME2-FUSED-AND-PAIRED-LUT4.md#reproduction) on macOS 27.2.1. Run the updated panel lab three times with the build output containing liboxe_ordered.a. Use [live.py](../../tools/lab/m4-night/live.py) with the v0.5.18 prompt fixture. Set only the router switch on B processes. For the isolated teacher-forced router test use that driver's probe IDs and [probe.rs](../../tools/lab/m4-night/probe.rs) with widths 1, 4, 8, 12, 16, 17 and 25 in a disposable build.

For Metal, set `OXE_METAL_QWEN_STEP=1` for both controls and trials, with the SME2 router off. Use [Wave 5A's commands](V090-WAVE5A-M4-PRO-GGML-GRADE-METAL.md#reproduction) for the shader, resident replay and packed-weight probes on each corresponding tree. Use the [Wave 4 teacher-forcing protocol](V071-APPLE-M4-PRO-METAL-PREFILL-WAVE4.md#reproduction) with the same 5,548-token summary and llama.cpp revision a4b2f3b1. The saved independent FP32 reference was reused after comparing the complete prompt and continuation ID file bytewise. Both CPU and Metal producers reported all 40 layers warm before prefill.
