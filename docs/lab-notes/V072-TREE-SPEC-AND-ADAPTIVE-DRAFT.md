# V072 · Tree verification and adaptive drafting

**Keep the existing defaults.** No experimental policy improved median
decode across every workload. On Nanbeige, simultaneous live SAM forks
and neural backoff improved summary throughput 22.9% but cut cold-edit
throughput 31.9%. On MiniCPM5 the same combination gained 7.8% on the
summary and lost 4.1% on cold edits. The experimental switches and timing
instrumentation were removed. The randomized parity tests remain.

[Raw JSON, prompts, settings and hashes](V072-TREE-SPEC-AND-ADAPTIVE-DRAFT.json)

## Single-build ablation

Each model's base row is median decode in tok/s. Other rows show percent
change relative to that model's base. Each cell uses three independent
processes. Read small differences cautiously, particularly for short
copy bursts and Qwen4's early requests while expert pages are warming.

| Model | Arm | Summary | Prose | Code | Cold edit | Warm edit |
|---|---|---:|---:|---:|---:|---:|
| mini | base | 50.46 | 55.62 | 76.65 | 120.35 | 207.30 |
| mini | linear | +3.2% | -14.2% | +11.7% | +23.3% | +10.2% |
| mini | fusion | -3.2% | +5.2% | -25.3% | -1.2% | +9.9% |
| mini | live | -2.3% | -1.2% | -14.5% | -4.1% | +9.2% |
| mini | gate | +2.0% | +5.4% | +4.7% | -0.7% | +9.8% |
| mini | both | +7.8% | +4.9% | +5.5% | -4.1% | +9.8% |
| nan | base | 16.71 | 16.03 | 39.25 | 41.58 | 35.68 |
| nan | linear | -4.5% | +3.6% | -9.4% | -15.3% | +1.3% |
| nan | fusion | +26.6% | +1.2% | -6.8% | -28.1% | +12.1% |
| nan | live | +24.6% | -1.2% | -11.4% | -30.1% | +9.4% |
| nan | gate | +22.9% | -0.4% | -7.0% | -31.3% | +9.1% |
| nan | both | +22.9% | +4.2% | -5.8% | -31.9% | +13.7% |
| q4 | base | 33.51 | 10.45 | 7.17 | 26.51 | 112.06 |
| q4 | linear | -3.4% | +3.5% | +10.9% | +22.7% | +2.6% |
| q4 | fusion | -3.9% | +0.1% | +9.2% | +11.8% | +1.2% |
| q4 | live | +22.2% | -4.6% | -3.6% | +0.7% | -20.8% |
| q4 | gate | +10.4% | -7.8% | +9.5% | +13.4% | -13.9% |
| q4 | both | -11.1% | -0.4% | +12.1% | -13.8% | -21.0% |
| q4 | recompute | +4.3% | -8.1% | -5.2% | +84.3% | -4.4% |
| q4 | both_recompute | -11.2% | -12.1% | +14.1% | +0.6% | -16.4% |

At the requested baseline `b83ddeb`, both drafters already support
branching. Target verification uses depth-based RoPE, ancestor-only
attention, a target-winner walk and path compaction. Qwen4 handles QSA
compaction and two-bank GDN replay in its own graph. A tree requires
correct parent state at every branch, so the replay control always
preserves that dependency.

- **base** uses the existing tree scheduler. **linear** disables neural
  tree drafting with `OXE_DSPARK_TREE=0` and `OXE_DFLASH2_TREE=0`.
  Existing cheap copy paths stay available.
- **fusion** enables the existing `OXE_SPEC_TREE=on` planner. Compare
  live and gate against fusion to isolate their incremental effects.
- **live** adds `OXE_SPEC_LIVE_FORK=1` in the lab binary. Merge a live
  SAM continuation before workspace hints. Reserve the common stem and
  both first divergent edges when they fit. Price remaining rows within
  16 inputs including the anchor. Target lane dropping still applies.
- **gate** adds `OXE_SPEC_GATE=1` to fusion. Cap the next verification
  at three drafts after one miss and one draft after two. After three
  consecutive zero-accept neural rounds skip `19 + round(20 × D)`
  eligible calls. D is a zero-initialized EWMA of draft time divided by
  draft plus verify time with weight 0.25. Keep cheap copies available.
  An accepted probe restores the full budget. One probe still runs the
  fixed neural block. The steady-state call bound of 1 in 20 during
  continuous misses does not imply equivalent wall-time savings.
- **both** combines live and gate. **recompute** and **both_recompute**
  set `OXE_GDN_DELTA_REPLAY=0` on base and both respectively. Other
  Qwen4 arms use `auto`. Recomputing dot products tests the cost of
  replay while retaining branched recurrence.

## Base → both

Median of each metric separately. Accepted/round is each request's
accepted draft tokens divided by driver rounds, including plain fallback
rounds. A final speculative round may commit beyond the output limit.
Draft is cumulative driver-reported draft time. Wall covers the local
HTTP request including prefill. Mini's warm edit can take a separate
31-draft copy path with zero neural cost, so timing changes on that path
cannot establish a gain from neural scheduling.

| Model | Workload | Decode tok/s | Accepted/round | Draft ms | Wall ms |
|---|---|---:|---:|---:|---:|
| mini | summary | 50.46 → 54.39 | 0.29 → 0.11 | 52.90 → 47.14 | 2688.80 → 2660.25 |
| mini | prose | 55.62 → 58.34 | 0.29 → 0.10 | 89.64 → 45.02 | 673.95 → 645.63 |
| mini | code | 76.65 → 80.84 | 1.62 → 2.00 | 66.60 → 95.02 | 540.30 → 490.53 |
| mini | cold | 120.35 → 115.43 | 11.67 → 10.00 | 7.91 → 24.33 | 613.08 → 657.46 |
| mini | warm | 207.30 → 227.63 | 30.00 → 30.00 | 0.00 → 0.00 | 232.90 → 211.44 |
| nan | summary | 16.71 → 20.53 | 1.12 → 1.27 | 277.04 → 277.67 | 6088.38 → 5975.91 |
| nan | prose | 16.03 → 16.70 | 0.45 → 0.00 | 275.24 → 51.71 | 2221.68 → 2139.37 |
| nan | code | 39.25 → 36.96 | 3.86 → 3.25 | 151.48 → 172.38 | 1068.87 → 1111.58 |
| nan | cold | 41.58 → 28.30 | 4.67 → 2.20 | 105.83 → 258.81 | 1704.11 → 2030.19 |
| nan | warm | 35.68 → 40.56 | 4.67 → 4.17 | 86.87 → 79.75 | 1094.45 → 954.19 |
| q4 | summary | 33.51 → 29.78 | 1.14 → 1.50 | 70.71 → 173.27 | 3518.51 → 3667.02 |
| q4 | prose | 10.45 → 10.41 | 0.03 → 0.00 | 182.57 → 79.14 | 4191.11 → 4107.51 |
| q4 | code | 7.17 → 8.04 | 1.21 → 1.36 | 181.42 → 199.26 | 5606.72 → 5125.06 |
| q4 | cold | 26.51 → 22.84 | 7.50 → 12.67 | 0.00 → 39.62 | 4427.17 → 4582.12 |
| q4 | warm | 112.06 → 88.53 | 14.00 → 12.33 | 0.00 → 28.18 | 425.35 → 500.04 |

## Protocol and scope

Snapdragon X Plus, eight CPU cores, 32 GiB, Linux aarch64. Rust 1.100.1
release server with Flash enabled. One instrumented binary for all
`matrix` arms. The counters were logged at `spec_counters`. All runs
used default CPU placement, 2,048 context, disabled echo and idle
reprefill, and strict greedy decoding. No compilation overlapped timing.

- **mini** ran MiniCPM5-15B-A2.5B Q4_K_M with DSpark.
- **nan** ran Nanbeige4.3-3B Q6_K with DFlash2 Q4_K_M.
- **q4** ran Qwen4-35B-A3B UD-IQ2_M with the BF16 DFlash2 file loaded
  as Q4_K, a 15.50 GiB R4 cache and asynchronous PLE reads.

Start a fresh process for each arm. Warm up with eight tokens following
“Once upon a time”. Use `/completion` with temperature 0, seed 42,
`ignore_eos`, `cache_prompt` and `return_tokens` enabled, requesting
32 tokens at depth seven or with no drafter for plain. Run prose, code,
cold edit, revised edit, summary and JSON tool-call text in that order.
The summary has 533–563 input tokens. JSON runs only on pass one.
Qwen4 primes the common edit prefix ending immediately before “Answer:”
with one generated token before the revised edit. The warm rows reuse
98, 112 and 111 tokens respectively. All other rows have zero cache hits.

Run plain once per model. For the first pass use base, linear, fusion,
live, gate, both and the two Qwen4 replay variants where applicable.
Reverse that order on pass two and rotate the first order by half its
length on pass three. The raw file preserves execution order. These are
short screening runs. They do not measure sustained decode or Apple
Silicon performance.

The earlier `rows` run compared the pinned baseline and combined change
in separate binaries with identical counters, alternating AB, BA, AB.
All 96 speculative responses matched plain. Qwen4 reused zero tokens
on the revised edit in that series. The separate `warm_recheck` used
one-token prefix priming after warmup and all six speculative responses
matched plain. Its median was 19.47 → 16.73 tok/s. The single-build
matrix uses priming for all Qwen4 warm edits.

<details>
<summary>Separate binaries, pinned baseline → combined prototype</summary>

The prototype used a single probe switch for both changes. These rows
show why the later single-build comparison matters. For example, the
MiniCPM5 summary median changed direction across series.

| Model | Workload | Decode tok/s | Accepted/round | Draft ms | Wall ms | Decode change |
|---|---|---:|---:|---:|---:|---:|
| mini | summary | 54.17 → 50.57 | 0.32 → 0.11 | 62.14 → 46.25 | 2746.28 → 2851.67 | -6.6% |
| mini | prose | 60.22 → 59.19 | 0.29 → 0.10 | 89.21 → 44.45 | 633.28 → 638.55 | -1.7% |
| mini | code | 86.69 → 79.51 | 1.38 → 2.00 | 55.70 → 99.70 | 470.09 → 497.50 | -8.3% |
| mini | cold | 149.24 → 116.34 | 11.67 → 10.00 | 7.85 → 23.71 | 616.77 → 638.12 | -22.0% |
| mini | warm | 178.23 → 225.29 | 30.00 → 30.00 | 0.00 → 0.00 | 251.66 → 218.26 | +26.4% |
| nan | summary | 17.63 → 18.97 | 1.43 → 1.27 | 307.63 → 314.04 | 6001.92 → 5831.15 | +7.6% |
| nan | prose | 16.86 → 16.71 | 0.88 → 0.00 | 301.62 → 51.57 | 2119.97 → 2138.23 | -0.9% |
| nan | code | 36.37 → 34.13 | 3.86 → 3.25 | 174.35 → 176.75 | 1142.08 → 1188.10 | -6.2% |
| nan | cold | 41.02 → 28.89 | 4.67 → 2.20 | 105.28 → 250.50 | 1761.96 → 2003.84 | -29.6% |
| nan | warm | 36.07 → 42.30 | 4.67 → 4.17 | 90.61 → 75.05 | 1077.96 → 950.23 | +17.3% |
| q4 | summary | 33.13 → 29.07 | 1.31 → 1.50 | 59.61 → 181.06 | 3736.40 → 3793.84 | -12.3% |
| q4 | prose | 9.56 → 9.73 | 0.03 → 0.00 | 128.29 → 58.73 | 4487.52 → 4399.61 | +1.8% |
| q4 | code | 7.31 → 7.57 | 1.38 → 1.36 | 180.49 → 191.59 | 5642.17 → 6265.69 | +3.5% |
| q4 | cold | 27.52 → 26.00 | 7.50 → 12.67 | 0.00 → 41.31 | 4533.08 → 4858.36 | -5.5% |
| q4 | revised, uncached | 51.53 → 96.83 | 17.00 → 14.00 | 0.00 → 18.88 | 2237.09 → 1849.73 | +87.9% |
| q4 | warm recheck | 19.47 → 16.73 | 6.75 → 13.33 | 0.00 → 58.71 | 2417.73 → 2577.68 | -14.1% |

</details>

## Correctness

All 320 speculative outputs in the single-build matrix matched their 18
plain references by SHA-256 over little-endian u32 token IDs. This checks
greedy output on these prompts. It cannot establish universal zero-ULP
logit equality. Existing sampled rejection and residual paths were left
unchanged. Distributional parity does not imply identical seeded draws.

The new transformer fixtures compare the mask with independently traced
parents, compare every lane's full logits bitwise with serial replay and
check two follow-up tokens after partial compaction. The GDN slab test
retains fixed forks and adds deterministic random parent layouts at the
other widths from 3 to 16. It compares every truncated prefix and retained
state with the full reference tree. Existing tests cover two-bank rewind,
QSA, sampled walks and cache isolation.

## Memory and isolation

Maximum process VmHWM over the matrix runs in GiB (base → both) was
10.23 → 10.24 for mini, 5.41 → 5.46 for nan and 18.88 → 18.94 for q4.
The test scopes used a 23 GiB ceiling and `MemorySwapMax=0`. Peak scope
swap was zero. The resident service stayed up with zero swap. Host-wide
zram use was already about 6.2 GiB before testing and varied throughout,
so these measurements do not meet a host-wide zero-swap condition.

## Final checks

After removing the experiments, the model, qwen4exp and server library
suites with Flash enabled passed 975 tests with 65 ignored. Both environment
tests passed. Workspace Clippy with warnings denied, formatting and the
repository scan passed. No new runtime flags remain.
