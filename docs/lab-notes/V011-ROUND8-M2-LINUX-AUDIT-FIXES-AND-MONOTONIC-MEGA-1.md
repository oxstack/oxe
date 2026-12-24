# V011-ROUND8-M2-LINUX-AUDIT-FIXES-AND-MONOTONIC-MEGA-1

This is a qualification experiment on Apple M2, Linux aarch64, 16 GiB, four performance and four efficiency cores. Honeykrisp Vulkan 1.4 is present. Chat uses the CPU. These are preview measurements.

**Six of eight pooled comparisons met turbo ≥ fast ≥ strict.** MiniCPM5 cold edit and Nanbeige code missed the target. All 48 strict text comparisons matched plain decoding. Replay remains opt-in.

## Source and scope

The code under test is `3fe39b321913a41c89bd132290407dd94e2f84f5`. The base is `f2f4e472c8f42fdcdd84d4d58f2077682346f11e` from #763, descending from `2ba3960cc59b6bfd58fba5f599d6b275e16c34c1`. Applied the 19-file delta through `a0ff8a7574ecea229628508114c06ae7cf75b9d8` from #764. Kept the existing bounded supervisor diagnostics handler where the two PRs overlapped.

Removed a stale macOS MiniBurst field and inspected both initializers. Native macOS compilation was unavailable on Linux. Registered the replay switch for startup validation, cleared replay on decode teardown, serialized submissions and idle waits on each shared Vulkan queue, and reset the prefill team on unwind. Cancelled team selection leaves the controller untouched. Each PI wait increments the pause count once even if it sleeps in multiple slices.

## Profiling

Early exploratory runs overlapped other build or test work. They identify work counts and potential bottlenecks. Their elapsed times cannot establish a speedup.

* At `08673a3b6c7be2b318163bb51ff8e3c8fb98dc5b`, MiniCPM5 strict code proposed 15 and accepted 11. Fast proposed 27 and accepted 13. The fixed fast router disables relaxed acceptance. The strict-only adaptive depth controller and the extra rejected rows make the two modes different workloads. The fast arm was quicker in this pilot. The machine saw major page faults during MiniCPM5 runs, so the historical 21.84 versus 17.75 tok/s result cannot be attributed solely to routing.
* At that same revision Nanbeige prose accepted 13 proposals in each mode, from 41 fast and 56 turbo proposals. Cold turbo verified 16 workspace rows and 16 live rows, accepting 3 and 7 candidates. At `c1b3817b61620e338f3e8453a7638159335ca066` the initial eight-row windows accepted 3 and 7 with total cold verification falling from 1,260,102 to 1,020,560 µs. Globally setting draft depth to three in a separate pilot cut warm throughput to 14.30 tok/s.
* At `bedaed66c5ca88ffce2cb3dcd1839f9acb70b592`, backoff after low acceptance fixed the measured MiniCPM5 code ordering (19.67 / 20.60 / 30.63 tok/s), but prose fast incurred 28,582 and 17,778 major faults and fell behind strict. Nanbeige turbo beat fast on prose, code and cold edit. Across the original and one repeated mirrored fast/turbo pair, warm averaged 38.957 fast versus 38.736 turbo. Both modes verified 26 rows and accepted 25 proposals.
* At `a0792a190ebe3fc4093172d0ca0d09fa6f25bafb`, forcing single-token DSpark steps under file cache pressure on short relaxed requests except replay improved fast prose to 22.56 tok/s but dropped fast code to 21.93 against 30.29 strict. Discarded the single-token policy.
* At `a99721d63bb74971af83220d74e59e1382bf3c9a`, isolated Nanbeige was ordered on all four tasks. MiniCPM5 was ordered on edits but fast lost on prose and code. Repeating on the same executable with the resident harness at `d6d978d50839d742a34020add737292e32e61926` gave four ordered MiniCPM5 cases and three on Nanbeige. The Nanbeige fast prose arm offered 53 and 48 tokens versus strict 42 and 44. A four-token cap after eight proposals at half acceptance or below hurt cold edits in a follow-up. The later fast rule requires 12 proposals at one third acceptance or below.
* At `1daa523b44aa17e73b546bcd3a98e72d18ade17c`, two Nanbeige turbo cold edits each had a full seven-candidate live hit followed by a 16-row copy accepting zero and one respectively. On short prompts the next live match must now cover the proposed window up to 16 tokens. The final first block omitted both wasted continuations.
* The final candidate extends opt-in cost-based depth to short M2 greedy MiniCPM5 fast and turbo requests without full prompt replay. It keeps the existing strict policy. Short greedy M2 Nanbeige requests cap draft depth at three for turbo after at least eight proposals with at most half accepted, and at four for fast after at least 12 with at most one third accepted. This cap lifts on recovery, after a copy or at position 256. Fully cached prompts retain full depth. Greedy turbo workspace replay tries the existing packed verifier when eligible and otherwise uses the normal verifier. Sampled policies are unchanged.

## Protocol

Rust 1.100.1 release, target CPU apple-m1, LTO off, 16 codegen units, no debug info. Run `tools/lab/m2/isolated_modes.py` for each target and draft with `--short --arms plain strict fast turbo turbo fast strict strict`. Set `OXE_EV_DEPTH=1`, `OXE_DSPARK_LOG=1`, `OXE_FORBID_FALLBACK=1`, `OXE_THERMAL_PI_TARGET_C=72` and `OXE_M2_REPLAY_K14=1`. For final qualification add `--resident`. Plain runs separately without a draft. Each mirrored block runs all speculative arms in one loopback server, with a distinct session and workspace history per arm. Each arm primes in strict, then runs prose, code, cold edit and the repeated warm edit. Only the last request enables prompt reuse. File-backed weights, Forge off, four performance cores for both phases, 4352 context, microbatch 64, greedy, no thinking, draft depth seven, output limit 96. OS file cache is shared. No service changes.

The final release-profile checkout binary ran twice per model. The second block repeats the entire first block after a small code inversion on Nanbeige. All observations are included. For timing use the symmetric six arms between plain and the extra strict parity run. Sum predicted tokens and divide by summed predicted seconds. Count response text SHA-256 matches against plain across all three speculative strict runs per model, excluding primes. This only checks these greedy responses. Major faults cover the whole request including prompt processing.

## Resident ABBA results

All rates are predicted tokens per second in strict / fast / turbo order. Each block has two timed observations per mode. The pooled calculation uses all four observations per mode.

| Model | Case | Block 1 | Block 2 | Pooled | Ordered | Strict matches |
|---|---|---:|---:|---:|---|---:|
| MiniCPM5 | prose | 17.37 / 18.67 / 20.63 | 19.61 / 20.60 / 20.07 | 18.42 / 19.59 / 20.35 | yes | 6/6 |
| MiniCPM5 | code | 31.97 / 31.89 / 27.77 | 25.02 / 30.23 / 36.64 | 28.07 / 31.04 / 31.59 | yes | 6/6 |
| MiniCPM5 | cold | 32.04 / 23.53 / 28.89 | 30.78 / 39.10 / 31.13 | 31.40 / 29.38 / 29.97 | no | 6/6 |
| MiniCPM5 | warm | 73.86 / 84.30 / 88.85 | 73.78 / 83.43 / 93.45 | 73.82 / 83.87 / 91.09 | yes | 6/6 |
| Nanbeige | prose | 6.17 / 6.28 / 6.76 | 6.07 / 6.15 / 6.41 | 6.12 / 6.21 / 6.58 | yes | 6/6 |
| Nanbeige | code | 11.41 / 15.40 / 15.13 | 11.93 / 15.43 / 14.84 | 11.66 / 15.42 / 14.98 | no | 6/6 |
| Nanbeige | cold | 9.24 / 13.26 / 14.53 | 9.22 / 11.54 / 14.59 | 9.23 / 12.34 / 14.56 | yes | 6/6 |
| Nanbeige | warm | 26.10 / 39.05 / 39.29 | 33.22 / 39.04 / 39.26 | 29.24 / 39.04 / 39.28 | yes | 6/6 |

48/48 strict response hashes matched. VmSwap was 0 B across 160 snapshots with no swap configured. Only warm edits reported nonzero cached prompt counts.

### MiniCPM5-15B-A2.5B Q4_K_M with DSpark

Peak sampled temperature was 76.039 °C. Within each cell the first two entries are from block 1, followed by the two from block 2.

| Case | Mode | Output tokens | Decode ms | Drafted | Accepted | Major faults |
|---|---|---:|---:|---:|---:|---:|
| prose | strict | 33 / 33 / 33 / 33 | 2044.295 / 1754.591 / 1643.119 / 1722.378 | 26 / 8 / 8 / 4 | 10 / 2 / 2 / 1 | 639 / 455 / 499 / 3 |
| prose | fast | 34 / 34 / 34 / 34 | 1910.266 / 1731.665 / 1711.328 / 1589.16 | 7 / 4 / 5 / 4 | 1 / 2 / 3 / 1 | 3695 / 454 / 78 / 0 |
| prose | turbo | 38 / 38 / 38 / 38 | 2033.501 / 1650.281 / 1958.771 / 1828.261 | 35 / 6 / 18 / 17 | 16 / 4 / 7 / 9 | 7393 / 1165 / 48 / 6 |
| code | strict | 19 / 19 / 19 / 19 | 570.421 / 618.177 / 976.924 / 541.915 | 15 / 13 / 13 / 14 | 12 / 10 / 11 / 11 | 511 / 120 / 344 / 3 |
| code | fast | 19 / 19 / 19 / 19 | 580.6 / 610.869 / 654.836 / 602.124 | 14 / 13 / 9 / 15 | 12 / 10 / 8 / 10 | 4868 / 188 / 6 / 6 |
| code | turbo | 19 / 19 / 19 / 19 | 833.518 / 534.789 / 506.397 / 530.831 | 17 / 11 / 11 / 15 | 10 / 9 / 10 / 10 | 5736 / 0 / 0 / 0 |
| cold | strict | 22 / 22 / 22 / 22 | 539.698 / 833.687 / 899.537 / 530.024 | 15 / 27 / 25 / 15 | 15 / 14 / 12 / 15 | 115 / 183 / 379 / 0 |
| cold | fast | 22 / 22 / 22 / 22 | 1035.893 / 833.751 / 616.604 / 508.816 | 38 / 27 / 14 / 15 | 14 / 14 / 13 / 15 | 3121 / 347 / 3 / 0 |
| cold | turbo | 22 / 22 / 22 / 22 | 813.619 / 709.176 / 545.811 / 867.398 | 28 / 27 / 14 / 36 | 14 / 14 / 13 / 14 | 4155 / 109 / 6 / 17 |
| warm | strict | 22 / 22 / 22 / 22 | 299.276 / 296.408 / 298.552 / 297.8 | 19 / 19 / 19 / 19 | 19 / 19 / 19 / 19 | 0 / 0 / 0 / 0 |
| warm | fast | 22 / 22 / 22 / 22 | 262.51 / 259.409 / 266.195 / 261.166 | 20 / 20 / 20 / 20 | 20 / 20 / 20 / 20 | 3 / 0 / 5 / 0 |
| warm | turbo | 22 / 22 / 22 / 22 | 258.864 / 236.328 / 235.179 / 235.677 | 20 / 20 / 20 / 20 | 20 / 20 / 20 / 20 | 124 / 0 / 0 / 0 |

### Nanbeige4.3-3B Q6_K with DFlash2 Q4_K_M

Peak sampled temperature was 83.599 °C. Within each cell the first two entries are from block 1, followed by the two from block 2.

| Case | Mode | Output tokens | Decode ms | Drafted | Accepted | Major faults |
|---|---|---:|---:|---:|---:|---:|
| prose | strict | 26 / 26 / 26 / 26 | 4243.343 / 4190.607 / 4337.412 / 4223.122 | 47 / 47 / 45 / 44 | 12 / 12 / 12 / 12 | 0 / 0 / 154 / 0 |
| prose | fast | 26 / 26 / 26 / 26 | 4113.819 / 4163.829 / 4335.698 / 4124.907 | 47 / 48 / 49 / 47 | 13 / 13 / 13 / 13 | 0 / 0 / 2 / 1 |
| prose | turbo | 26 / 26 / 26 / 26 | 3844.576 / 3842.569 / 4138.123 / 3974.854 | 41 / 41 / 43 / 42 | 13 / 13 / 13 / 13 | 0 / 0 / 1 / 0 |
| code | strict | 28 / 28 / 28 / 28 | 2575.692 / 2331.401 / 2365.332 / 2329.072 | 25 / 25 / 25 / 25 | 20 / 20 / 20 / 20 | 0 / 0 / 35 / 0 |
| code | fast | 28 / 28 / 28 / 28 | 1865.726 / 1770.159 / 1875.97 / 1752.322 | 25 / 25 / 25 / 25 | 23 / 23 / 23 / 23 | 0 / 0 / 0 / 0 |
| code | turbo | 28 / 28 / 28 / 28 | 1844.695 / 1857.487 / 1899.725 / 1874.501 | 25 / 25 / 25 / 25 | 23 / 23 / 23 / 23 | 0 / 0 / 0 / 0 |
| cold | strict | 27 / 27 / 27 / 27 | 2924.023 / 2917.166 / 2940.058 / 2916.36 | 43 / 43 / 43 / 43 | 19 / 19 / 19 / 19 | 0 / 0 / 24 / 0 |
| cold | fast | 27 / 27 / 27 / 27 | 2025.563 / 2048.062 / 2173.943 / 2506.102 | 31 / 31 / 31 / 31 | 20 / 20 / 20 / 20 | 0 / 0 / 5 / 0 |
| cold | turbo | 27 / 27 / 27 / 27 | 1817.67 / 1900.012 / 1862.061 / 1839.783 | 29 / 29 / 29 / 29 | 21 / 21 / 21 / 21 | 0 / 0 / 0 / 0 |
| warm | strict | 27 / 27 / 27 / 27 | 1256.467 / 812.125 / 812.743 / 812.61 | 24 / 24 / 24 / 24 | 24 / 24 / 24 / 24 | 0 / 0 / 0 / 0 |
| warm | fast | 27 / 27 / 27 / 27 | 692.063 / 690.742 / 692.763 / 690.53 | 25 / 25 / 25 / 25 | 25 / 25 / 25 / 25 | 0 / 0 / 0 / 0 |
| warm | turbo | 27 / 27 / 27 / 27 | 687.021 / 687.423 / 686.787 / 688.521 | 25 / 25 / 25 / 25 | 25 / 25 / 25 / 25 | 0 / 0 / 0 / 0 |

### Plain response SHA-256

| Model | Case | SHA-256 |
|---|---|---|
| MiniCPM5 | prose | `7019d0c44824c6c3e48f5ca9259972958785de4b78de96f100f50eadab8e29cc` |
| MiniCPM5 | code | `ae0a8ff4b4e5af90c7cacce40f9d59bd0fd0dc918509eec86fa060f4db5b0c3b` |
| MiniCPM5 | cold | `31a3814d85fef4a9cd94696aed4a6d0b1e19add21e743e3fa782b9c399d3cadf` |
| MiniCPM5 | warm | `31a3814d85fef4a9cd94696aed4a6d0b1e19add21e743e3fa782b9c399d3cadf` |
| Nanbeige | prose | `500558d4ebd20a6f9b3f173223276126353be6cd7adeb08aab4ab033b193f609` |
| Nanbeige | code | `54f641bbd12c680db6a2fcd0c9edea91eb5f5155dbbe2d56e91148d1f77b4dd8` |
| Nanbeige | cold | `31a3814d85fef4a9cd94696aed4a6d0b1e19add21e743e3fa782b9c399d3cadf` |
| Nanbeige | warm | `31a3814d85fef4a9cd94696aed4a6d0b1e19add21e743e3fa782b9c399d3cadf` |

## Prior isolated and resident comparison

At `a99721d6` the isolated harness used separate processes. The resident run at `d6d978d5` changed the harness only. Both runs had 24/24 strict matches and zero swap. Rates are strict / fast / turbo in tok/s.

| Model | Case | Isolated | Resident |
|---|---|---:|---:|
| MiniCPM5 | prose | 19.35 / 18.66 / 21.21 | 16.92 / 19.96 / 22.44 |
| MiniCPM5 | code | 26.76 / 12.91 / 31.05 | 22.60 / 33.59 / 35.76 |
| MiniCPM5 | cold | 19.57 / 19.83 / 22.78 | 18.03 / 27.09 / 30.68 |
| MiniCPM5 | warm | 70.91 / 78.14 / 90.41 | 74.22 / 81.91 / 91.27 |
| Nanbeige | prose | 6.38 / 6.43 / 6.80 | 6.21 / 6.04 / 6.50 |
| Nanbeige | code | 12.43 / 13.35 / 15.00 | 12.06 / 13.99 / 15.49 |
| Nanbeige | cold | 8.75 / 13.41 / 14.72 | 8.61 / 13.05 / 13.70 |
| Nanbeige | warm | 33.20 / 38.11 / 39.17 | 33.23 / 39.03 / 39.22 |

## Interpretation

The original MiniCPM5 code and Nanbeige prose and cold-edit gaps closed on the pooled numbers. MiniCPM5 cold edit varied between blocks. In the first block fast proposed 38 and 27 tokens and accepted 14 in each run. In the second block it proposed 14 and 15 and accepted 13 and 15. Strict had a full 15-token hit in each block. Paging also varied. On Nanbeige code every fast and turbo arm accepted 23 of 25 proposals with zero major faults. Turbo trailed fast in both blocks. These traces do not isolate a cause for that residual gap.

In the earlier process comparison, the isolated MiniCPM5 code fast arms proposed fewer candidates than strict and still lost time. In the first pair, verify took 1,192,536 µs fast versus 546,276 µs strict. The corresponding request major fault counts were 14,763 versus 512. In the resident fast pair, faults fell to 194 and zero. These counters include prefill. The difference is consistent with file-backed weight paging and variable draft costs, without identifying a single cause. The second resident strict arm also saw elevated faults. A resident result cannot guarantee ordering after a process restart.

Keep `OXE_M2_REPLAY_K14` off by default. The two process schedules show why one observed ordering is insufficient for promotion. The relaxed modes can change output, including MiniCPM5 prose length. No release speed claim or cross-backend accuracy claim follows from these tests.

## Verification

Rust 1.100.1 passed workspace formatting, locked all-target Clippy with warnings denied, environment documentation, server startup validation, CLI runtime environment scrubbing, scheduler and GPU library tests. The CLI test `documented_runtime_environment_survives_scrubbing` ran and passed. The additional GPU library build with `jit,hyperdrive` passed 12 tests with 11 ignored. The focused server filter `short_` passed 12 tests. The repository scan found no secrets or SDK material.

The original #763 head and its squash on main `c7f8031eafef59afe2aab16e7c0c1e4d75cc21dd` share tree `e043deec7e2d0559872b45aa956bad6ddc86a11e`. The ancestry merge preserved the tested tree. Checkout binaries only, no installed service changes.
