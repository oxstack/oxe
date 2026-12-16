# Oryon routed Q2 and WY production gates

On an eight-core Snapdragon X Plus (32 GiB, Linux AArch64), only the Q2_0 routed tile cleared the production gates. The comparison starts at [828ec8e8](https://github.com/oxstack/oxe/commit/828ec8e84fa1963107aeef551005ebb14af3c665), including the singleton specialization from #252. [Per-run medians and control token IDs](V090-ORYON-Q2-WY-PROD.json) accompany the tables.

## Routed experts

The routed kernel in #255 was `routed.S`. The separate `q2.S` computes a ggml dot with a four-lane FP fold and split multiply/add. Substituting that fold would change the routed result. The promoted kernel expands each 18-byte weight block once with TBL, reduces each half with integer ADDP and executes two ordered scalar FMADDs per lane. The existing C++ path handles batches above eight, empty inputs, unsupported shapes and builds with assembly disabled. macOS and non-AArch64 targets keep their previous paths.

| Lanes | Main cycles | Branch cycles | Speedup | Main GB/s | Branch GB/s |
|---:|---:|---:|---:|---:|---:|
| 1 | 12.322 | 8.306 | 1.483× | 20.50 | 30.42 |
| 2 | 15.618 | 12.325 | 1.267× | 28.98 | 36.78 |
| 3 | 19.666 | 16.361 | 1.202× | 33.21 | 39.90 |
| 4 | 22.827 | 20.391 | 1.119× | 37.39 | 41.85 |
| 5 | 27.012 | 24.410 | 1.107× | 38.98 | 43.18 |
| 6 | 30.574 | 28.435 | 1.075× | 41.00 | 44.07 |
| 7 | 34.586 | 32.484 | 1.065× | 42.00 | 44.76 |
| 8 | 38.370 | 36.527 | 1.050× | 43.09 | 45.29 |

Each unit is 64 weights across all listed lanes. Tests compare output bytes for 512 calls per lane count, eight rows each, with widths from 64 to 2,048. The Rust test independently unpacks the codes, computes integer dots and uses an ordered scalar `mul_add` fold. It covers 11 rows, widths 64, 192, 512, 640 and 2,048, and one through nine lanes including the multi-tile fallback. Input widths must contain whole quantization blocks.

**Q2_K singleton** matched all 16,384 rows at width 2,048. The merged C++ specialization took 26.6129 cycles per 256-weight block (41.56 GB/s) and the assembly took 25.1650 (43.94 GB/s). The 5.44% cycle reduction falls below the 10% threshold. The earlier 50.54-cycle result predates the specialization. C++ stays in production.

## WY and GDN

The graph uses GCC's default fast contraction, while the old lab reference used `-ffp-contract=off`. GCC contracts the initial value times beta minus Delta. The lab assembly uses FMUL then FSUB before the ordered FMLS recurrence. With full-precision random inputs, all 1,024 contiguous 64 × 128 solves differed by at least one bit. A temporary variant initialized each chain with FMLA into negated Delta and matched all 1,024. The solve benchmark includes identical Delta copies for all variants.

| Contiguous solve | Cycles | Logical GB/s | Differing solves |
|---|---:|---:|---:|
| C++ with graph flags | 30,046.7 | 10.44 | reference |
| Original lab assembly | 23,185.0 | 13.53 | 1,024 |
| Fused experiment | 23,065.4 | 13.60 | 0 |

A temporary instrumented baseline used real Qwen4 prefill inputs across 30 GDN layers. Head 0 produced 50 full 64-row solves. Every V row stride was 32,768 bytes, versus 512 for contiguous rows. After copying V into contiguous scratch solely for comparison, the original lab implementation differed on 25 solves and the fused variant on 0. No sampled full solve qualified for contiguous dispatch. The 600 layer-level verification calls at widths 1, 2, 3, 4 use recurrence and never enter the solve.

For timing, head 1 ran the original graph without the shadow copies. Across 30 whole 145-token head calls the median was 660,232 user cycles, with 101,531 median cycles summed over the WY stages per call. The measurements include counter overhead and exclude other heads, expert I/O and the rest of the server.

The shipped code keeps the original 32-column solve, including strided inputs, shorter chunks and the scalar fallback. No GDN or WY speedup is claimed.

## Method

Release graph objects were built with GCC 16.1.1 at `-O3` targeting Oryon. The A/B harness linked the two versions of `fg_q2_rows` under different names with section garbage collection, including the branch dispatch. The Q2_K comparison calls the baseline and `lab_q2k` directly. Input generation uses the night-oryon routines (MT19937 seed 904) with synthetic blocks and 1,024 Q8_0 rows from Qwen4 UD-Q4_K_S, also requantized into Q2 fixtures. Timing uses 256-row calls at width 2,048, rotating through 4,096 rows. The shipped lab build now extracts the singleton and grouped helpers with the entry point.

Three runs pinned to CPU 7 each used a warmup and 15 rotating-order trials. Tables report the median of run medians. User cycles come from `perf_event_open`, elapsed nanoseconds from `CLOCK_MONOTONIC_RAW`. GB/s is logical work divided by elapsed time, including reused activation bytes. Per-unit byte counts are 18 + 68 × lanes for Q2_0, 84 + 292 for Q2_K and 106,624 for WY. These rates include cache hits.

## Live strict controls

Each measured process ran on loopback port 18094 with a private HOME and cache, CPU only, 2,048 context, 256 ubatch, temperature zero, and a cold prompt. Each scope had a 12 GiB limit and `MemorySwapMax=0`. Background expert prewarming was disabled for both builds. Idle CPU uses process ticks over five seconds after five seconds of settling. The JSON records memory counters in KiB.

| Model | Build | Prompt / output | Prefill tok/s | Decode tok/s | Peak RSS MiB | Swap KiB | Idle CPU |
|---|---|---:|---:|---:|---:|---:|---:|
| MiniCPM5-1B Q4_K_M | main | 144 / 32 | 1181.01 | 301.37 | 953.5 | 0 | 0.20% |
| MiniCPM5-1B Q4_K_M | branch | 144 / 32 | 1183.18 | 217.71 | 969.1 | 0 | 0.00% |
| Qwen4-35B-A3B UD-IQ2_M, MTP depth 2 | main | 145 / 32 | 28.20 | 11.36 | 8365.3 | 0 | 0.00% |
| Qwen4-35B-A3B UD-IQ2_M, MTP depth 2 | branch | 145 / 32 | 26.39 | 11.10 | 8350.6 | 0 | 0.00% |

All 64 greedy output IDs matched between main and branch. The instrumented Qwen4 run also matched. MiniCPM rates are medians of three fresh processes per build in alternating order, with maximum peak RSS. Qwen4 ran once per build with automatic expert cache sizes of 6.30 GiB on main and 6.24 GiB on the branch. Different speculative acceptance counts and cache sizes limit throughput comparisons. Neither checkpoint contains native routed Q2_0 weights, so the speedups above apply only to the measured kernel. The existing service remained healthy on port 8090 throughout the sampled checks.

The short MiniCPM decode rates ranged from 269.40 to 301.38 tok/s on main and 209.38 to 301.57 on the branch. The idle column shows the maximum across runs. One main process accrued one tick, and the other five accrued none. In a separate startup observation with expert prewarming enabled, Qwen4 on main still showed CPU activity two seconds after the request. The idle result above applies to prewarming disabled.

A longer MiniCPM control disabled speculation and generated 128 tokens from the same prompt. All 128 IDs matched across builds, including the first 32 from the speculative runs. Main measured 1,183.41 prefill and 159.22 decode tok/s. The branch measured 1,178.21 and 160.22 respectively. Both recorded zero swap and 0.00% idle CPU over ten seconds.
