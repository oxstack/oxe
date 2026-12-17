# Qwen4 on Snapdragon X Elite under a 16 GiB limit

Automatic admission reached **256/256 slots** on the 16 GiB service. For a smaller footprint, the 8607 MiB expert ceiling reached **192 minimum slots at 11.86 GiB peak RSS**, with 25.87 tok/s on code and 52.10 tok/s on warm edit. Neither tested barrier change produced a repeatable improvement across the required workloads. Runtime defaults remain unchanged.

[Raw timings, binary hashes, profiles and exactness checks](V090-HYPERION-XELITE-BARRIERS-16GB.json)

## Where the 76 slots came from

[The earlier run](V090-XELITE-Q3K-XXS-REBENCH.md) set `T2B_BENCH=10` at build time. That capped the unweighted quota at 86 and verification width at ten. The Q2 layer weighting then produced a minimum of 76. Production admission already takes the smallest of physical, available and cgroup headroom, subtracts reserves and rounds down. A process RSS measurement alone cannot establish a safe arena size.

On [main](https://github.com/oxstack/oxe/commit/47211758418f94fb0f35ea99f03a3333deddb519), the 16 GiB service reported 13,887,758,336 bytes of cgroup headroom at admission. After reserves of 3,240,749,568 bytes and rounding it admitted 10,645,143,552 bytes, enough for the 10,548,674,560-byte sidecar. All 40 layers reached full residency. The host had 32 GiB installed. A physical 16 GiB desktop can have much less available RAM.

### GSQ-RCO Q3_K_XXS with the IQ4_NL n-gram shard

One fresh server per row in the order shown. Rates are strict decode tok/s for 96 output tokens. RSS is process VmHWM. The ceiling in MiB is `OXE_QWEN4_EXPERT_LIMIT_MIB`. It can only reduce the admitted budget. Slots are the minimum across layers after weighting.

| Ceiling | Slots | Arena GiB | RSS GiB | Prose | Code | Cold edit | Warm edit | Sampled |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Automatic | 256 | 9.82 | 13.28 | 32.85 | 35.94 | 44.10 | 54.69 | 32.64 |
| 7545 | 168 | 7.37 | 10.88 | 21.26 | 20.04 | 27.29 | 39.23 | 17.78 |
| 8607 | 192 | 8.40 | 11.86 | 24.08 | 25.87 | 40.40 | 52.10 | 23.94 |
| 9157 | 204 | 8.94 | 12.43 | 19.79 | 26.53 | 43.23 | 57.37 | 26.20 |
| 9510 | 212 | 9.29 | 12.70 | 22.08 | 32.23 | 36.03 | 52.55 | 26.74 |

For this workload 192 was the highest tested minimum below 12 GiB RSS. Its cgroup peak was 12.25 GiB. The 35 tok/s target was workload-dependent. Forcing a lower ceiling on all 16 GiB services would displace experts even where full residency fits.

## What the barriers synchronize

The [single-wave change](https://github.com/oxstack/oxe/commit/cdf15ddb) assigns both 256-row gate/up halves and four 512-row down tiles to one worker per expert. The destination still separates each token and rank. Rank reduction is unchanged. Workers skip pending reads on the first pass and revisit deferred experts. This removes one team wait but coarsens work stealing. Fully warm small verification batches already bypass that wait. Single-token execution has a separate path.

[Candidate B](https://github.com/oxstack/oxe/commit/08cfd1bbbf23a8cd0997b96031aeb729bdfc588c) also groups consecutive pinned worker IDs by physical L2 on complete 8- or 12-worker pools with four siblings per group. The measured L2 sets were 0–3, 4–7 and 8–11. The baseline selects workers round-robin across L2s while the C++ fusion barrier groups consecutive IDs. Pool sense slots already have 128-byte alignment and fusion arrival slots have 64-byte alignment. The pool parks idle workers after a 150 µs spin.

### CPU profiles

Separate Q3 runs used `perf record -e cpu-clock:u -F 199` attached to all server threads for the short replay including the prime. Counts use the [same symbol patterns as #264](V090-XELITE-Q3K-XXS-REBENCH.json), `ex_pool_barrier` and `FuseBarrier::wait`. The share includes waiting on uneven work and excludes blocked time. It cannot attribute the entire cost to a particular rendezvous in Rust.

| Service limit | Minimum slots | Build | Pool | Fusion | Total samples | Combined share |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| 16 GiB | 168 | A | 9,375 | 1,987 | 41,954 | 27.08% |
| 16 GiB | 168 | B | 18,229 | 1,722 | 48,864 | 40.83% |
| 32 GiB | 256 | A | 5,622 | 781 | 30,624 | 20.91% |
| 32 GiB | 256 | B | 7,437 | 740 | 32,036 | 25.52% |

A third resident profile (C) added 128-byte padded per-L2 arrival counters to B. Each fourth sibling published to the central sense barrier, with a scheduler yield every 65,536 spins. Its 5,984 pool and 527 fusion samples out of 31,036 gave 20.98%, close to A. This was an isolated prototype.

Both A/B comparisons show fewer fusion samples and more pool samples. Removing a synchronization point inside the node can move waiting to its consumer. These single profiles cannot separate the effects of worker placement and expert scheduling.

## Reproduction

Run on a 12-core X1E-80-100 with Linux aarch64. Use release builds of `server` with `--locked --bin oxe-server`, `flash-npu` for Q3 CPU prefill and `flash-npu-device` for UD-Q4_K_S device prefill. The Q3 pair used the workspace Oryon Rust target flags. The device pair used the default aarch64 Rust target. Compare within each pair. Keep both shard directories and R4 sidecars mounted read-only. Use a fresh process per run, `MemorySwapMax=0`, the indicated service limit, prewarm enabled, a single sequence, native MTP depth three, reasoning off, context 4608, ubatch 512 and idle reprefill disabled. Set `OXE_DSPARK_SAM=1`. Wait six seconds after health readiness. Shut down with SIGTERM.

Use one pass of [mtp_replay.py](../../tools/lab/snapdragon/mtp_replay.py) with the prefill sizes replaced by a single 256-token prompt. Keep one session. Run the 7-token prime and 256-token case for 8 outputs each, then prose (12), code (15), edit twice (828) and sampled prose (12) for 96 outputs each. Only warm edit reuses KV. Sampling uses temperature 0.6, seed 42, top-k 32 and top-p 0.9. For profiles use `--short` to omit the 256-token case. After a two-second pause measure process user and system ticks over five seconds.

## Interleaved results

Each resident series used A/B/B/A/A/B with a fresh 32 GiB service per pass. The table gives medians over three runs per build in tok/s and maximum VmHWM in GiB. The 256 column measures whole-prompt prefill. Decode combines the five 96-token completions in each pass as 480 divided by their summed decode seconds, then takes the median. This excludes both short outputs and prompt time. The remaining workload columns measure decode separately.

| Quant | Build | 256 | Decode | Prose | Code | Cold edit | Warm edit | Sampled | RSS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q3 | A | 184.52 | 39.65 | 30.96 | 39.64 | 46.66 | 61.90 | 31.87 | 13.28 |
| Q3 | B | 194.81 | 37.93 | 29.05 | 39.71 | 41.78 | 49.48 | 30.91 | 13.28 |
| UD | A | 205.78 | 46.49 | 39.67 | 43.15 | 56.90 | 85.14 | 41.43 | 21.30 |
| UD | B | 195.22 | 52.55 | 40.13 | 49.51 | 61.27 | 101.97 | 42.48 | 21.31 |

The initial UD pair had 243 versus 256 slots. We excluded both runs, moved the executables off tmpfs and restarted the sequence with an extra eight seconds between servers. All six replacement runs admitted 256 slots per layer, with nine or ten hot RPC slots per layer and a total 18.06 GiB arena. Device logs confirmed Hexagon prefill and session release. The 256-token prefill median fell 5.1% on UD while decode rose 13.0%. Q3 decode fell 4.3%. The sample size and variable edit rates limit the precision of these estimates.

### Placement alone with production compiler flags

A second UD A/B/B/A/A/B series used the workspace Oryon flags and device prefill on both builds. OA is main. OB applies only the worker placement diff from [08cfd1bb](https://github.com/oxstack/oxe/commit/08cfd1bbbf23a8cd0997b96031aeb729bdfc588c) to main. Two preliminary starts reached 252 and 253 slots. We excluded them and used context 2048 and ubatch 256 throughout this series to reduce memory pressure. All six runs reached 256/256. Compare within this series because ubatch changes the edit prompt schedule.

| Build | 256 | Decode | Prose | Code | Cold edit | Warm edit | Sampled | RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OA | 218.68 | 51.71 | 40.03 | 51.36 | 60.26 | 92.78 | 40.64 | 21.26 |
| OB | 191.14 | 47.69 | 39.36 | 47.88 | 53.16 | 80.89 | 42.99 | 21.28 |

Placement alone lost on combined decode in every adjacent pair and reduced the median by 7.8%. This weakens the case for promoting the earlier UD result. Changing both the compiler target and the prompt schedule prevents isolating the reason for the difference across series.

All 28 included server runs recorded zero process swap, zero cgroup swap peak and zero idle CPU ticks (0.00% over the five-second window). None exhausted an expert pool or hit OOM. The device allocator sometimes reduced a hot slab after a mapping refusal. It retained command buffer headroom and continued successfully.

## Strict checks

In each of the three series the three adjacent pairs matched token IDs and UTF-8 hashes for all 18 greedy requests (including primes) and all three seed-42 requests. The four Q3 ceilings also reproduced the automatic run's outputs. This checks one sampling schedule.

The separate [native MTP replay](../../crates/server/src/tests_qwen4_strict_gate.rs) used device prefill on both models, 4096 prompt tokens and a 4608-token context. Each run repeated prefill and checked finite logits, then compared dense verification to reconstructed full rows after checkpoint restoration and partial commit. Both resident builds matched bitwise on 39/39 rows per model at widths 2, 4, 8 and 25. Prefill, checkpoint and width hashes agreed across builds. Each width hash covers the concatenated row SHA-256 strings, each taken over 248,320 little-endian FP32 bit patterns. This verifies the device schedule. The Q3 CPU timing comparison checks output hashes only.

The 16 GiB B replays at 7545, 8607, 9157 and 9510 MiB reached minimums of 168, 192, 204 and 212. All matched the 256-slot Q3 A reference on prefill, checkpoint and all 39 full rows. Each replay ran in a fresh service with zero cgroup swap. The JSON keys for constrained replays are the ceilings in MiB.
