# V0101-TRACK2-APPLE-METAL-1

Apple M4 Pro, 48 GiB unified memory, macOS arm64. Baseline A is [v0.10.0](https://github.com/oxstack/oxe/commit/df598fa65444445d2244efc4281ad797e248cfd4). B tested three changes together. C isolates the Qwen4 tile. These are engineering measurements.

## Decision

**Keep production code at the baseline.** The isolated tile reduced GPU time by 17.6% at seven rows and 15.9% at eight. With C, median strict Qwen4 continuation latency increased 13.3% and the worst observed latency increased 31.2%. That failed the no-regression gate. All experiments were reverted.

| Strict Qwen4 continuation, wall ms | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 1135.62 | 1128.00 | 1163.67 | 1147.82 | 1203.93 |
| C | 1119.01 | 1337.28 | 1165.39 | 1579.45 | 1300.08 |

Timing varied even on unchanged control models. These samples do not establish the cause of every slowdown or demonstrate stall elimination.

## Candidate C

Qwen4 Q8 hyper-connection down and injection projections reuse each unpacked weight for seven or eight verification rows. The eighth input for a seven-row tree repeats the last valid row and the store stays predicated. The experiment instantiated `step_hc<8>` in `step.metal`, registered it in `chain.mm` and selected it in `step_encoder.inc` only for the default tiled, non-routed schedule with seven or eight rows. The raise projection, lane reductions and alternative routed schedule remained unchanged.

## Candidate B

B paired the same eight-row tile with two changes to residency and attention. The combined run failed the latency gate. Comparing A with B cannot attribute a specific delay to one change.

* Qwen4 prewarm already commits and requests one standalone expert set. B stopped attaching that same set to the prefill and verification queues, leaving the original prewarm owner responsible for eviction and teardown. With B, the worst observed strict continuation rose from 1,163.67 to 1,753.26 ms. Median 16K decode was 57.92 → 58.17 tok/s, including one B run at 36.28 tok/s.
* MiniCPM5 already separates contiguous prefix blocks from the gathered tree suffix in 256-position blocks. Its merge weights the partial values and masses by the exponential of the difference between local and global maxima. B shared two threadgroup barriers across both four-head vectors, preserving the order within each reduction and the final merge. Across three independent processes, median strict continuation decode fell from 32.87 to 26.21 tok/s and worst wall time rose from 3,052.18 to 3,585.94 ms. The isolated timing gain did not qualify this shader for inclusion.

## Isolated comparisons

GPU times in µs per dispatch. Each Qwen4 observation divides a command containing 40 dispatches by 40. Each MiniCPM5 observation divides 10 dispatches by 10. Use 25 commands per series, safe math and precise functions. Compare the complete output buffers byte for byte on synthetic inputs. The Qwen4 test includes all 256 down outputs and four injection outputs, 64 threads per group. MiniCPM5 uses eight causal rows, 256 threads per group, and compares the full partial buffers before merge.

| Kernel | A median | B median | A 24th of 25 | B 24th of 25 |
| --- | ---: | ---: | ---: | ---: |
| Qwen4 7 rows | 81.093 | 66.785 | 81.515 | 67.234 |
| Qwen4 8 rows | 81.144 | 68.211 | 81.560 | 68.625 |
| MiniCPM5 4,096 prefix | 324.350 | 319.283 | 512.250 | 321.125 |
| MiniCPM5 16,384 prefix | 1304.825 | 1281.525 | 1311.650 | 1283.037 |

Qwen4 reports the median of three series for each statistic. MiniCPM5 shows the first pair in ABBA order. The reverse pair yielded B/A medians of 318.879/324.063 and 1281.150/1304.200 µs respectively. All compared buffers matched.

A separate ABBA probe kept a standalone request active for 40 allocations of 16 MiB. Each series submitted 1,000 empty command buffers and waited for completion. The probe baseline also added and removed the set on the queue each time. Median wall times were 14.667, 13.292, 13.334 and 14.416 µs. Corresponding p95 values were 16.250, 14.916, 14.000 and 24.916 µs. These timings measure queue bookkeeping. They cannot establish a per-token saving or a bound on stalls.

## Paths left unchanged

* One 8,192-wide FP32 row is 32 KiB. Splitting six rows into two groups of three increased down-only time from 45.547 to 54.966 µs. At nine rows the eight-row tile took 160.522 µs versus 88.820 µs with one-row groups including injection. A universal 160 KiB cutoff did not predict the best schedule.
* The eight-row router experiment took 13.048 versus 11.905 µs at five rows and 15.005 versus 14.917 µs at six. The existing verification matrix kernel already reuses a weight tile across eight rows. The grouped and dense prefill paths already reuse matrix fragments. No general tile replacement passed these gates.
* Qwen4 QSA uses a per-query sparse selector, capped at 2,051 entries, even at 16K. Sharing a prompt does not make queries or selectors identical. Splitting its ordered FP32 recurrence at a new boundary would change rounding. The dense graph also merges independently rounded partials in position order. No new KV cache, precision or arithmetic identity was introduced.
* Dense Qwen4 prefill still has a command-scoped set. The step set is committed on admission and detached after drain. MiniCPM5 attaches at session creation and changes allocations on KV rebind. The optional dense graph set is created once for internally owned buffers. These paths have different ownership from the already requested expert set. The probe does not establish a gain from replacing them.

## Server protocol

Build each revision with `cargo build --locked --release -p server --bin oxe-server --features flash`. Use the server arguments and environment from `tools/lab/round10_http.py` with one process per model per pass and 21,504 context for Qwen4 and MiniCPM5. Nanbeige uses 8,192. Existing packed weights and OS file caches can be warm. No concurrent builds during server measurements.

* Qwen4-35B-A3B UD-Q4_K_S uses native MTP-3. MiniCPM5-15B-A2.5B Q4_K_M uses DSpark-7. Nanbeige4.3-3B Q6_K uses DFlash2-7.
* Render the harness code prompt with thinking disabled. Prime with 16 strict tokens, then request 96 greedy tokens with seed 42 and prompt caching disabled. Rotate strict, fast and turbo by one place on each of three passes. Keep the same server, including its speculative history. Repeated prompts can accelerate later passes. Relaxed outputs may vary.
* For the 16K case, render the harness long template with three copies of the baseline `crates/server/src/workspace_sam.rs`. Keep the first 16,352 and final 32 tokens. Request 64 strict tokens from an empty prompt cache. Append the code prompt to the original input and request 64 tokens successively in strict, fast and turbo with caching on. The strict continuation reuses 16,384 tokens. Both relaxed continuations reuse the entire extended prompt.

The first comparison ran in A B B A A B order. The comparisons above for rejected experiments refer to these first three passes per arm. C repeated the same protocol three times, with the unchanged MiniCPM5 long cases run once. A final Qwen4 A C C A replay used the same requests. MiniCPM5 long prefill includes CPU work beyond its resident prompt window.

## Isolated tile server results

Each cell gives A → C. Rates are median server-reported tok/s. Wall times are median and maximum elapsed ms for the whole streaming request. These sample sizes do not support p99 estimates. Qwen4 has 15 code and five long observations per arm. The controls have nine code observations per arm. MiniCPM5 long cases have three for A and one for C. A dash indicates a fully cached prompt. MiniCPM5 and Nanbeige are unchanged controls for C.

| Model | Request | Mode | Prefill | Decode | Wall ms | Max ms |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Qwen4 | code | strict | 224.31 → 224.66 | 159.05 → 158.94 | 852.51 → 845.57 | 1462.76 → 1581.31 |
| Qwen4 | code | fast | 202.43 → 223.96 | 87.37 → 80.00 | 1449.96 → 1437.54 | 2098.22 → 1580.77 |
| Qwen4 | code | turbo | 203.30 → 218.25 | 82.24 → 83.25 | 1411.68 → 1402.07 | 1752.85 → 1591.58 |
| Qwen4 | 16k | strict | 706.61 → 705.27 | 56.78 → 58.08 | 24295.24 → 24329.79 | 26749.40 → 24804.90 |
| Qwen4 | tail | strict | 147.93 → 135.83 | 81.69 → 79.79 | 1147.82 → 1300.08 | 1203.93 → 1579.45 |
| Qwen4 | tail | fast | — | 82.99 → 82.40 | 775.51 → 780.79 | 815.38 → 810.12 |
| Qwen4 | tail | turbo | — | 87.64 → 90.18 | 734.62 → 714.09 | 788.17 → 733.45 |
| MiniCPM5 | code | strict | 297.74 → 291.32 | 204.17 → 172.12 | 619.11 → 713.53 | 1108.33 → 1327.32 |
| MiniCPM5 | code | fast | 304.17 → 288.01 | 109.58 → 128.18 | 1018.24 → 906.90 | 1234.29 → 1390.91 |
| MiniCPM5 | code | turbo | 285.62 → 282.02 | 98.57 → 99.62 | 1132.67 → 1139.79 | 1680.51 → 1833.36 |
| MiniCPM5 | 16k | strict | 123.17 → 120.25 | 31.42 → 25.79 | 135056.16 → 138732.27 | 140245.95 → 138732.27 |
| MiniCPM5 | tail | strict | 51.51 → 49.67 | 32.87 → 28.36 | 2805.05 → 3146.37 | 3052.18 → 3146.37 |
| MiniCPM5 | tail | fast | — | 31.27 → 26.66 | 2052.07 → 2405.56 | 2583.89 → 2405.56 |
| MiniCPM5 | tail | turbo | — | 34.25 → 42.83 | 1873.94 → 1499.47 | 2403.76 → 1499.47 |
| Nanbeige | code | strict | 216.57 → 211.86 | 100.97 → 118.87 | 1252.06 → 1127.82 | 2482.88 → 3238.07 |
| Nanbeige | code | fast | 207.68 → 211.95 | 90.94 → 81.75 | 1377.13 → 1491.24 | 4546.37 → 3033.21 |
| Nanbeige | code | turbo | 212.18 → 211.56 | 101.68 → 88.83 | 1273.79 → 1392.16 | 3571.07 → 2856.85 |

The Qwen4 fast code median fell from 87.37 to 80.00 tok/s. Different relaxed outputs affected that comparison. The arithmetic means were 86.39 and 87.52. Grouping by identical output token sequences, the four groups had A → C median rates of 90.81 → 96.59 (3/1 requests), 97.66 → 103.39 (5/5), 78.47 → 79.01 (2/4) and 78.59 → 79.50 (5/5). These small groups do not override the full measurements.

## Combined experiment server results

A → B medians from the first three processes per model and arm, using the same units as above.

| Model | Request | Mode | Prefill | Decode | Wall ms |
| --- | --- | --- | ---: | ---: | ---: |
| Qwen4 | code | strict | 217.67 → 223.11 | 159.40 → 160.00 | 849.37 → 899.25 |
| Qwen4 | code | fast | 205.38 → 224.88 | 87.37 → 80.75 | 1433.40 → 1425.02 |
| Qwen4 | code | turbo | 187.36 → 217.94 | 82.40 → 82.17 | 1455.26 → 1396.40 |
| Qwen4 | 16k | strict | 707.36 → 708.11 | 57.92 → 58.17 | 24293.62 → 24220.97 |
| Qwen4 | tail | strict | 149.89 → 133.47 | 82.02 → 82.97 | 1135.62 → 1146.04 |
| Qwen4 | tail | fast | — | 82.99 → 80.20 | 775.51 → 802.34 |
| Qwen4 | tail | turbo | — | 87.62 → 90.81 | 734.62 → 709.07 |
| MiniCPM5 | code | strict | 297.74 → 304.46 | 204.17 → 196.23 | 619.11 → 641.88 |
| MiniCPM5 | code | fast | 304.17 → 290.26 | 109.58 → 111.67 | 1018.24 → 1012.30 |
| MiniCPM5 | code | turbo | 285.62 → 304.49 | 98.57 → 124.88 | 1132.67 → 911.31 |
| MiniCPM5 | 16k | strict | 123.17 → 123.15 | 31.42 → 33.19 | 135056.16 → 135313.83 |
| MiniCPM5 | tail | strict | 51.51 → 51.05 | 32.87 → 26.21 | 2805.05 → 3296.42 |
| MiniCPM5 | tail | fast | — | 31.27 → 29.90 | 2052.07 → 2145.42 |
| MiniCPM5 | tail | turbo | — | 34.25 → 58.13 | 1873.94 → 1106.01 |
| Nanbeige | code | strict | 216.57 → 213.19 | 100.97 → 102.78 | 1252.06 → 1262.23 |
| Nanbeige | code | fast | 207.68 → 211.68 | 90.94 → 121.71 | 1377.13 → 1107.72 |
| Nanbeige | code | turbo | 212.18 → 204.25 | 101.68 → 93.12 | 1273.79 → 1415.36 |

## Correctness and checks

* All strict token-ID sequence digests matched across A, B, C and a separate greedy run with speculation disabled on the same backend and prompt schedule. The seven distinct plain cases covered 544 tokens. Including repeats, A emitted 4,192 strict tokens, B emitted 3,360 and C emitted 3,936. This checks the tested greedy outputs only. Sampling, cross-backend logit quality and disk-state reuse were outside the experiment.
* The model-free Metal replay test passed at widths 1–25. A temporary copy of the hyper-connection check included seven rows and selected the new width for both seven and eight rows. Down, injection and mixed outputs matched unfused execution byte for byte.
* The release server, formatting check, Arcade all-target check, environment documentation test and SDK scan passed. Standard test runs passed 326 Qwen4 tests and four Metal tests. The five hardware-only Metal unit tests also passed. The separate MLX checkpoint test was skipped.
* Workspace Clippy with warnings denied failed. The default toolchain reported unfulfilled lint expectations and range-loop diagnostics in unchanged chat, image-dit and model code. The CI toolchain (1.100.1) reported unused `waiters` fields in `crates/qwen4exp/src/qwen4_experts.rs` and `crates/qwen4exp/src/stream.rs`. A diagnostic run allowing dead code passed. The flagged files were outside the experiment.
