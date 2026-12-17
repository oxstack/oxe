# Wave 1C on Yoga, Snapdragon X Elite

**Both PRs stay in draft.** On the same 32 GiB Yoga Slim 7x running Linux aarch64, neither experiment improved all four strict greedy decode workloads against v0.9.0. The measurements describe preview branches. No v0.9.1 release was benchmarked.

- [#298](https://github.com/oxstack/oxe/pull/298) rebased to `707b03f4` with all three changes active. Its three-pass median changes against `b1cfb3e8` were +3.57% whole-prompt prefill, −5.73% prose, −1.03% code, −0.51% cold edit, −11.82% warm edit and −2.30% sampled. The pushed [0cca6532](https://github.com/oxstack/oxe/commit/0cca6532c2d14f5c5f55175c47d611de2ef9b313) keeps each experiment off by default. Set `OXE_MTP_TREE_RESIDENT=1` for pricing, `OXE_MTP_HIGH_IDS=1` for the 49,152-row prefix plus specials and up to 64 recent high IDs, or `OXE_MTP_SAM_FIRST=1` for SAM arbitration. Each single-pass isolation run lost at least one workload. On the original bundle, the last per-request counters across prose, code and both edits totalled 37 bypasses, 824 skipped depths and four high-ID top-k entries over three passes.
- [#299](https://github.com/oxstack/oxe/pull/299) at [93da1b28](https://github.com/oxstack/oxe/commit/93da1b288915d6ef98d8de33d6cc05bd7177c251) keeps `OXE_PAIRED_WINDOW_SPEC=1` opt-in. Median deltas were −7.68% prefill, +9.32% prose, +6.29% code, −4.60% cold edit, −15.79% warm edit and −4.64% sampled. No continuation was appended on prose or code, so those increases cannot be attributed to pairing. The GDN mask is advisory. The graph still materializes its verification rows.

## Paired window telemetry

The trace counts windows reaching the observation hook. A hit means at least one appended continuation row was on the verified path. Row acceptance counts the individual appended rows on that path. Both measures come before any final output truncation.

| Workload | Observed | Paired | Hit windows | Accepted / appended rows |
|---|---:|---:|---:|---:|
| Prose | 85 | 0 | — | 0 / 0 |
| Code | 81 | 0 | — | 0 / 0 |
| Cold edit | 67 | 2 | 2 / 2 | 2 / 2 |
| Warm edit | 67 | 4 | 2 / 4 | 5 / 11 |
| Total | 300 | 6 (2.00%) | 4 / 6 (66.67%) | 7 / 13 (53.85%) |

## Reading the measurements

All rates are tok/s. The 4K column covers whole-prompt prefill. Other rates are server-reported decode. Tables use the median across fresh processes, maximum process VmHWM, and maximum change in process user plus system CPU ticks over three seconds after one second settling. Every completed timed service recorded 0 B peak cgroup swap under `MemorySwapMax=0`. The host already used swap and host usage varied. Process RSS excludes some device memory and includes mapped pages. A single pass cannot establish a stable ranking.

## Qwen4-35B-A3B-UD-Q4_K_S

| Build | Runs | 4K | Prose | Code | Cold edit | Warm edit | Sampled | Peak RSS GiB | Max idle ticks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| llama.cpp v1.2.0 | 3 | 68.03 | 16.80 | 17.91 | 18.93 | 21.27 | — | 27.27 | 0 |
| v0.9.0 | 3 | 384.43 | 41.80 | 42.91 | 58.52 | 61.92 | 32.50 | 21.22 | 0 |
| #298 combined (707b03f4) | 3 | 398.14 | 39.41 | 42.47 | 58.23 | 54.60 | 31.76 | 21.20 | 0 |
| #299 paired (93da1b28) | 3 | 354.92 | 45.70 | 45.61 | 55.83 | 52.14 | 31.00 | 21.22 | 0 |
| #298 defaults (0cca6532) | 3 | 392.81 | 46.37 | 49.66 | 58.11 | 66.36 | 26.38 | 21.23 | 0 |
| v0.9.0 plain | 1 | 401.55 | 25.95 | 21.02 | 28.09 | 17.47 | 18.50 | 20.41 | 0 |
| #298 SAM only | 1 | 378.81 | 45.49 | 41.52 | 57.38 | 60.83 | 22.31 | 21.22 | 0 |
| #298 pricing only | 1 | 286.37 | 38.55 | 44.80 | 51.80 | 55.82 | 27.29 | 21.22 | 0 |
| #298 high IDs only | 1 | 355.91 | 48.40 | 37.49 | 56.87 | 61.26 | 34.17 | 21.20 | 0 |
| #298 all enabled (0cca6532) | 1 | 383.20 | 40.21 | 46.63 | 26.29 | 55.85 | 20.25 | 21.20 | 0 |

## MiniCPM5-15B-A2.5B-Q4_K_M

| Build | Runs | 4K | Prose | Code | Cold edit | Warm edit | Sampled | Peak RSS GiB | Max idle ticks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| llama.cpp v1.2.0 | 1 | 108.05 | 37.84 | 46.85 | 46.62 | 46.78 | — | 16.73 | 0 |
| v0.9.0 | 1 | 615.21 | 55.18 | 78.86 | 86.61 | 69.40 | — | 11.72 | 0 |
| #299 build | 1 | 699.63 | 54.04 | 72.75 | 86.53 | 66.71 | — | 11.69 | 0 |
| #298 defaults (0cca6532) | 1 | 698.33 | 57.02 | 76.70 | 62.11 | 71.99 | — | 11.70 | 0 |
| v0.9.0 plain | 1 | 647.71 | 59.76 | 61.08 | 61.03 | 59.91 | — | 10.75 | 0 |

## Nanbeige4.3-3B-Q6_K

| Build | Runs | 4K | Prose | Code | Cold edit | Warm edit | Sampled | Peak RSS GiB | Max idle ticks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| llama.cpp v1.2.0 | 1 | 61.46 | 13.80 | 13.78 | 13.80 | 10.38 | — | 7.94 | 0 |
| v0.9.0 | 1 | 265.14 | 28.68 | 36.68 | 31.83 | 25.63 | — | 6.72 | 0 |
| #299 build | 1 | 257.58 | 28.34 | 42.42 | 36.86 | 30.79 | — | 6.72 | 0 |
| #298 defaults (0cca6532) | 1 | 256.26 | 27.79 | 45.48 | 35.58 | 25.72 | — | 6.72 | 0 |
| v0.9.0 plain | 1 | 265.20 | 14.97 | 16.86 | 16.94 | 16.79 | — | 4.98 | 0 |

## Protocol and scope

- The [receipt](V091-YOGA-WAVE1C.json) records prompts, timing fields, input and output token SHA-256 values, build identifiers, idle ticks, peak RSS, cgroup swap and replay fingerprints. Run keys begin with the zero-based model index and end with the pass number. The middle names `adaptive`, `qual`, `paired`, `plain` and `llama` denote combined #298, pushed #298 defaults, #299 with pairing enabled, v0.9.0 without speculation and llama.cpp respectively. `price`, `high`, `sam` and `all` select the corresponding experiments on the pushed #298 build. Token hashes use Python's default JSON array serialization.
- The 4,096 IDs are 42 through 297 repeated 16 times, followed by one output token. Other prompts use the [H7C suite](V090-HYPERION-XELITE-H7C-VERIFY-PROMOTE.md), tokenized without special tokens, with 96 generated IDs and EOS ignored. All input token arrays match within each model. One sequence, one session per process, context 5,120, ubatch 2,048, reasoning off. Greedy temperature 0. Qwen4 also ran temperature 0.6 with seed 42, top-k 16, top-p 1 and min-p 0, then the same text greedily. Cold edit reused zero tokens. Warm edit extends it with a rename. Qwen4 reused 46 of 53 tokens in oxe and 42 in llama.cpp. MiniCPM5 reused 42 of 48 and Nanbeige 46 of 53 on both engines.
- Locked server release with `flash,flash-npu-device`, Oryon-1, installed v73 DSP runtime, strict device prefill, one sequence, no idle reprefill. Each timed Qwen4 launch prewarmed all 40 layers with 256/256 experts, 10 decode and batch threads, and tree tracing enabled. Native MTP uses depth five. The original version 4 sidecar and GGUFs were mounted read-only. A temporary version 5 sidecar was generated from those weights. Partial admissions were excluded before timing. MiniCPM5 used DSpark Q8_0 and Nanbeige DFlash2 Q4_K_M, each depth seven with eight decode and ten batch threads. The Qwen4-specific PR features do not apply to those models.
- The [llama.cpp tag](https://github.com/ggml-org/llama.cpp/releases/tag/v1.2.0) resolves to `7b923e60` and reports `1.2.0-dev`. Clang 23.1.5, CMake Release, `-mcpu=oryon-1`, CPU-only, no BLAS, OpenSSL or UI. One slot, no warmup, same thread counts. This is an end-to-end comparison of oxe with NPU prefill and speculation against CPU llama-server without a drafter. Output text can differ across engines.
- Qwen4 order was plain then A/B/C, B/C/A, C/A/B, with A = v0.9.0, B = original #298, C = #299. Independent switches and the pushed #298 defaults were tested separately. The llama.cpp runs followed the PR qualification. Background activity, temperature, file residency and timing-dependent speculation can vary. No causal inference should be drawn from prefill variance in decode-only changes.
- Across 30 timed processes, 126/126 speculative greedy outputs and 16/16 seeded samples matched the corresponding plain oxe token arrays. For each original Qwen4 arm, 18/18 greedy request hashes and 3/3 seeded sample hashes matched v0.9.0 plain. A fixed seed checks repeatability only. Each secondary model matched its plain control for all five greedy requests on all three oxe builds. The live `native_mtp_full_row_replay` test on the original #298 and both pushed heads matched dense verification with argmax replay at widths 2, 4, 8 and 25, all 39 rows × 248,320 logits at 0 ULP per build. The prefill and row hashes also matched across builds. This independent device test uses 12 threads, depth three and context 4,608. It checks the verifier, while the timed runs check emitted token IDs.
