# V011-WAVE4-SNAPDRAGON-MEGA-1

**Hold default changes.** On Snapdragon X Elite with 12 Oryon cores, Hexagon v73, Adreno X1-85 and 32 GiB RAM, the 10/11 prompt/decode team raised Qwen4 strict 4K throughput 18.49% over 12/12 but lowered subsequent decode 35.09%. MiniCPM5 gained 6.29% on that prompt and lost 14.79% on warm edits. Neither qualifies for promotion.

**Strict parity failed on one visit.** On Qwen4 at 11/11, the first visit's plain and MTP 4K responses agreed through token four, then differed at all 28 remaining positions. Both evaluated 4,096 tokens with empty prompt caches. The fifth IDs were 14289 and 52304. The plain digest began `3143079a`, the MTP digest `724dd1d5`. The return visit passed. A separate 11/11 service ran two cold plain requests followed by two cold MTP requests. All four reproduced the original plain digest. All 30 fresh Qwen4 polling probes reproduced it too. The source of the first mismatch remains unresolved. Keep this change in draft.

## Measurement protocol

Base `ddb9b865` with `00865cbd`, `2cb33421` and `db20d0cf`. Linux AArch64, offline locked release build of `oxe-server` with `flash-npu-device`. The main measurements precede the addition of the Adreno tier to persisted keys and further regression tests. No persisted state was supplied. [Individual visits and audit hashes](V011-WAVE4-SNAPDRAGON-MEGA-1.csv) include cache counts, rates, draft counters, service peaks and reserved pages. Each service's memory figures repeat on its request rows.

Each arm launched a new process with device prefill required, native experts, context 8192, microbatch 2048, mask 1021, echo and idle reprefill disabled. Both SAM switches were off. MiniCPM5-15B-A2.5B Q4_K_M used the DSpark sidecar at depth seven. Qwen4-35B-A3B UD-Q4_K_S used MTP depth three with a 15360 MiB expert limit. Requests began after prewarm. Qwen4 streams cold experts, so cold reads and prewarm variability affect these short measurements.

Teams used the first N entries of `4,8,1,5,9,2,6,10,3,7,11,0`. Each table lists the outbound order. The return order was its reverse, giving ABBA for any pair. MiniCPM5 used separate decode and prefill CPU lists. Qwen4 used the larger list and set decode and batch widths separately. Its batch width also determines multi-token verification width. At 12 workers CPU 0 is shared with helpers. Pinning cannot guarantee exclusive worker cores at full width.

Follow the [five prompt definitions](V011-SILICON-SNAPDRAGON-1.md#physical-sweep-protocol) using this checkout, 32 output tokens, greedy decoding, repeat penalty one, EOS ignored. Only the edit pair enabled prompt caching. Each visit ran strict plain with speculation disabled, then strict speculative, fast and turbo. Mode came from response timings. Strict comparisons use paired token IDs and the server's committed-row audit with `OXE_TRIPLE_AUDIT=1`. All plain sequences also matched on return within each configuration. Cross-schedule digests can differ.

Tables report arithmetic means of both visits in tok/s. Only the first numeric column measures prefill. Remaining columns measure decode, including the first output token. Percentage changes use unrounded means. These samples measure short requests with fixed request order, without a separate main-branch control. They do not establish sustained rates or isolate the effect of any one barrier change.

Every completed service enforced `MemoryMax=26G` (27917287424 bytes), `MemorySwapMax=0`, `OXN_ATTENDED=1` and disabled automatic SIGKILL. The supervisor waited for SIGTERM shutdown and checked reserved CMA two seconds later. All recorded services used **0 B peak swap** with **506640 → 506640 reserved CMA pages**. These values cover each service, not system-wide swap. Startup pilots excluded from timings encountered an unset runtime library and a temporary filesystem quota. Both returned CMA intact with zero swap. Subsequent runs used the installed runtime and a disk-backed build cache.

## MiniCPM5

3200/3200 strict IDs matched and 100/100 audit digests matched. Peak service charges ranged from 3,612,651,520 to 3,816,628,224 bytes.

| Prompt/decode | Mode | 4K prefill | Prose | Code | Cold edit | Warm edit | After 4K |
|---|---|---:|---:|---:|---:|---:|---:|
| 10/10 | Plain | 695.85 | 53.71 | 48.72 | 8.73 | 8.88 | 8.39 |
| 10/10 | Strict | 765.34 | 47.58 | 84.73 | 45.26 | 77.45 | 62.39 |
| 10/10 | Fast | 773.36 | 67.30 | 95.33 | 72.22 | 88.33 | 52.62 |
| 10/10 | Turbo | 797.48 | 73.31 | 121.68 | 76.74 | 90.48 | 102.44 |
| 11/11 | Plain | 703.33 | 44.89 | 53.99 | 7.16 | 7.01 | 8.34 |
| 11/11 | Strict | 787.90 | 58.27 | 75.87 | 44.57 | 69.93 | 64.18 |
| 11/11 | Fast | 775.49 | 67.16 | 97.79 | 61.14 | 70.50 | 69.46 |
| 11/11 | Turbo | 756.38 | 74.03 | 101.63 | 61.35 | 84.33 | 102.88 |
| 8/8 | Plain | 754.90 | 53.54 | 55.97 | 7.35 | 7.38 | 8.33 |
| 8/8 | Strict | 794.10 | 60.14 | 84.92 | 65.01 | 83.57 | 57.99 |
| 8/8 | Fast | 763.54 | 67.61 | 64.98 | 67.71 | 75.15 | 56.83 |
| 8/8 | Turbo | 782.58 | 78.73 | 132.15 | 75.37 | 78.43 | 84.19 |
| 9/9 | Plain | 753.60 | 53.20 | 55.57 | 9.09 | 9.06 | 6.95 |
| 9/9 | Strict | 789.13 | 58.83 | 88.97 | 48.74 | 75.23 | 59.72 |
| 9/9 | Fast | 791.56 | 73.09 | 89.59 | 35.77 | 71.64 | 49.97 |
| 9/9 | Turbo | 794.09 | 82.19 | 122.79 | 60.29 | 84.10 | 70.83 |
| 12/12 | Plain | 686.32 | 42.11 | 44.09 | 6.66 | 7.17 | 8.36 |
| 12/12 | Strict | 754.56 | 44.06 | 73.43 | 57.85 | 72.57 | 60.36 |
| 12/12 | Fast | 724.48 | 55.78 | 97.55 | 68.25 | 77.46 | 53.33 |
| 12/12 | Turbo | 743.44 | 65.32 | 98.73 | 47.86 | 48.52 | 89.60 |
| 10/11 | Plain | 743.54 | 51.49 | 53.73 | 8.38 | 8.90 | 8.17 |
| 10/11 | Strict | 802.05 | 46.36 | 69.00 | 59.94 | 61.84 | 61.55 |
| 10/11 | Fast | 785.92 | 45.37 | 80.57 | 68.05 | 78.56 | 56.64 |
| 10/11 | Turbo | 800.42 | 83.25 | 82.31 | 75.01 | 90.05 | 103.68 |
| 11/10 | Plain | 746.02 | 52.45 | 55.57 | 8.92 | 8.44 | 7.64 |
| 11/10 | Strict | 727.95 | 49.98 | 59.89 | 51.33 | 66.29 | 46.37 |
| 11/10 | Fast | 791.81 | 67.05 | 101.41 | 70.32 | 88.64 | 55.26 |
| 11/10 | Turbo | 791.98 | 78.07 | 118.45 | 79.43 | 102.04 | 102.19 |
| 8/11 | Plain | 744.29 | 53.50 | 56.44 | 8.38 | 9.05 | 8.28 |
| 8/11 | Strict | 800.85 | 44.07 | 81.90 | 62.56 | 80.85 | 60.86 |
| 8/11 | Fast | 788.78 | 50.76 | 72.75 | 69.94 | 82.80 | 45.53 |
| 8/11 | Turbo | 799.70 | 78.47 | 82.53 | 69.34 | 94.04 | 102.34 |
| 8/10 | Plain | 732.72 | 51.36 | 53.62 | 7.27 | 7.37 | 6.89 |
| 8/10 | Strict | 793.56 | 59.84 | 88.58 | 61.53 | 71.70 | 59.47 |
| 8/10 | Fast | 785.31 | 65.54 | 94.70 | 71.74 | 62.28 | 62.37 |
| 8/10 | Turbo | 777.28 | 53.16 | 126.13 | 55.11 | 96.71 | 102.14 |
| 12/11 | Plain | 714.20 | 52.21 | 52.96 | 7.18 | 7.21 | 6.72 |
| 12/11 | Strict | 728.78 | 59.11 | 84.46 | 48.84 | 76.61 | 55.21 |
| 12/11 | Fast | 710.16 | 65.87 | 96.49 | 70.23 | 89.82 | 71.65 |
| 12/11 | Turbo | 703.66 | 76.16 | 135.49 | 79.28 | 87.38 | 102.01 |

### Changes against strict

| Comparison | 4K prefill | Prose | Code | Cold edit | Warm edit | After 4K |
|---|---:|---:|---:|---:|---:|---:|
| 11/11 vs 10/10 | +2.95% | +22.49% | -10.45% | -1.54% | -9.70% | +2.87% |
| 10/11 vs 12/12 | +6.29% | +5.22% | -6.02% | +3.62% | -14.79% | +1.97% |
| 12/12 fast | -3.99% | +26.61% | +32.85% | +17.99% | +6.75% | -11.64% |
| 12/12 turbo | -1.47% | +48.25% | +34.47% | -17.26% | -33.13% | +48.45% |

## Qwen4

3172/3200 strict IDs matched and 99/100 audit digests matched. Peak service charges ranged from 20,381,872,128 to 22,920,810,496 bytes.
Exceptions included Q11-11a (132/160 IDs, 4/5 digests).

| Prompt/decode | Mode | 4K prefill | Prose | Code | Cold edit | Warm edit | After 4K |
|---|---|---:|---:|---:|---:|---:|---:|
| 10/10 | Plain | 321.48 | 12.65 | 14.26 | 19.99 | 21.03 | 19.16 |
| 10/10 | Strict | 338.52 | 31.08 | 38.15 | 32.70 | 35.75 | 22.69 |
| 10/10 | Fast | 330.61 | 20.80 | 27.70 | 20.71 | 30.90 | 36.97 |
| 10/10 | Turbo | 327.32 | 29.35 | 39.27 | 35.50 | 40.80 | 45.54 |
| 11/11 | Plain | 284.22 | 12.44 | 14.15 | 17.61 | 22.52 | 11.18 |
| 11/11 | Strict | 295.28 | 28.81 | 35.99 | 25.70 | 26.89 | 27.30 |
| 11/11 | Fast | 283.09 | 26.96 | 36.22 | 26.88 | 34.89 | 32.41 |
| 11/11 | Turbo | 288.63 | 25.07 | 44.12 | 26.33 | 45.38 | 32.30 |
| 8/8 | Plain | 337.76 | 14.23 | 15.26 | 20.75 | 24.14 | 17.02 |
| 8/8 | Strict | 343.69 | 23.58 | 25.86 | 35.12 | 39.88 | 26.61 |
| 8/8 | Fast | 349.00 | 23.48 | 37.84 | 32.18 | 29.62 | 36.27 |
| 8/8 | Turbo | 332.54 | 31.48 | 42.63 | 28.88 | 39.56 | 33.75 |
| 9/9 | Plain | 357.91 | 12.32 | 15.34 | 22.02 | 24.08 | 20.80 |
| 9/9 | Strict | 348.69 | 29.23 | 32.48 | 27.70 | 33.48 | 26.96 |
| 9/9 | Fast | 317.20 | 22.58 | 37.75 | 30.39 | 39.97 | 29.07 |
| 9/9 | Turbo | 361.12 | 31.80 | 42.64 | 38.94 | 40.00 | 40.97 |
| 12/12 | Plain | 241.31 | 16.38 | 10.52 | 18.45 | 23.27 | 18.23 |
| 12/12 | Strict | 245.26 | 30.30 | 36.44 | 23.74 | 29.95 | 27.53 |
| 12/12 | Fast | 246.32 | 24.59 | 36.05 | 32.91 | 37.07 | 29.11 |
| 12/12 | Turbo | 251.75 | 30.33 | 43.98 | 30.43 | 27.58 | 34.21 |
| 10/11 | Plain | 293.06 | 14.97 | 10.30 | 20.93 | 20.34 | 17.32 |
| 10/11 | Strict | 290.60 | 30.77 | 36.34 | 34.14 | 36.92 | 17.87 |
| 10/11 | Fast | 292.26 | 27.43 | 34.31 | 25.45 | 34.51 | 31.53 |
| 10/11 | Turbo | 300.38 | 27.23 | 42.05 | 35.76 | 42.96 | 36.18 |
| 11/10 | Plain | 279.66 | 15.37 | 14.33 | 22.71 | 23.43 | 19.95 |
| 11/10 | Strict | 288.36 | 27.89 | 39.04 | 32.73 | 35.18 | 19.11 |
| 11/10 | Fast | 289.92 | 22.57 | 36.30 | 28.02 | 37.32 | 27.89 |
| 11/10 | Turbo | 295.86 | 23.25 | 28.58 | 36.28 | 33.09 | 40.80 |
| 8/11 | Plain | 279.49 | 12.87 | 13.81 | 21.50 | 22.35 | 19.07 |
| 8/11 | Strict | 293.74 | 28.72 | 42.01 | 25.56 | 37.12 | 27.95 |
| 8/11 | Fast | 291.46 | 24.76 | 24.69 | 34.41 | 29.84 | 33.53 |
| 8/11 | Turbo | 296.24 | 26.58 | 41.24 | 30.91 | 41.50 | 34.67 |
| 8/10 | Plain | 325.85 | 13.39 | 13.09 | 22.08 | 22.05 | 10.54 |
| 8/10 | Strict | 347.08 | 28.26 | 37.08 | 33.36 | 40.36 | 32.77 |
| 8/10 | Fast | 331.75 | 26.25 | 34.66 | 20.07 | 45.08 | 34.97 |
| 8/10 | Turbo | 325.06 | 31.39 | 33.80 | 34.90 | 39.57 | 28.79 |
| 12/11 | Plain | 235.26 | 15.01 | 12.17 | 22.62 | 21.80 | 14.87 |
| 12/11 | Strict | 257.09 | 26.90 | 36.83 | 24.65 | 31.65 | 29.40 |
| 12/11 | Fast | 248.97 | 29.45 | 32.48 | 16.92 | 27.20 | 23.30 |
| 12/11 | Turbo | 236.14 | 25.23 | 41.20 | 28.96 | 38.63 | 38.18 |

### Changes against strict

| Comparison | 4K prefill | Prose | Code | Cold edit | Warm edit | After 4K |
|---|---:|---:|---:|---:|---:|---:|
| 11/11 vs 10/10 | -12.77% | -7.32% | -5.66% | -21.40% | -24.78% | +20.33% |
| 10/11 vs 12/12 | +18.49% | +1.56% | -0.27% | +43.80% | +23.27% | -35.09% |
| 12/12 fast | +0.43% | -18.84% | -1.09% | +38.61% | +23.76% | +5.74% |
| 12/12 turbo | +2.65% | +0.12% | +20.68% | +28.17% | -7.92% | +24.27% |

## Poll and spin sensitivity

One change per arm. A uses poll 10000, wait 64 and spin cap 16384. B disables polling, C sets wait 16, D sets wait 4096, E sets spin cap 2048. Order ABCDEEDCBA. Fresh services ran one strict 4096 + 32 request each. Entries give mean prompt / decode tok/s. The first timed request includes cold-start effects.

| Model | Team | A | B | C | D | E |
|---|---:|---:|---:|---:|---:|---:|
| MiniCPM5 | 11 | 676.98 / 61.83 | 712.04 / 62.69 | 741.84 / 66.21 | 687.26 / 67.56 | 704.11 / 51.33 |
| MiniCPM5 | 10 | 729.15 / 47.45 | 709.39 / 64.45 | 736.37 / 60.04 | 709.46 / 33.09 | 725.88 / 61.28 |
| MiniCPM5 | 12 | 668.19 / 47.86 | 658.22 / 23.99 | 682.36 / 33.49 | 652.59 / 31.96 | 638.58 / 29.38 |
| Qwen4 | 11 | 206.18 / 23.06 | 208.09 / 19.13 | 227.62 / 22.22 | 208.19 / 20.40 | 222.00 / 19.27 |
| Qwen4 | 10 | 256.56 / 23.86 | 258.89 / 24.80 | 254.71 / 23.72 | 254.63 / 23.31 | 253.46 / 16.13 |
| Qwen4 | 12 | 196.79 / 21.93 | 190.40 / 16.67 | 184.61 / 19.62 | 179.61 / 23.77 | 183.14 / 16.65 |

Service peaks spanned 3,641,569,280 to 21,245,923,328 bytes. No single alternative improved both metrics across all six rows.

## Adreno split at eight workers

MiniCPM5 strict, 4096 + 32. A forced the previous X Plus percentages with hybrid GPU 500 permille and both legacy GPU overrides at 850. B used automatic device-tree selection. The comparison covers the active path. It does not separately exercise every branch.

| Arm | 4K prefill tok/s | Decode tok/s | Audit prefix |
|---|---:|---:|---|
| A1 | 738.01 | 57.99 | 0c4d41b4 |
| B1 | 719.66 | 58.43 | 25cbe8a5 |
| B2 | 704.03 | 59.25 | 25cbe8a5 |
| A2 | 789.00 | 57.88 | 0c4d41b4 |

Detected X1-85 averaged 711.85 versus 763.51 tok/s prefill and 58.84 versus 57.94 decode. The classifier change fixes device identification but regressed this prompt rate. The two schedules produced different digests. The NPU cache identity now includes the detected tier for both teams.

## Direct Oryon assembly trials

Pinned single-core ABBA on CPU 4. Each cell is ms per call over 12 calls, lower is better. A was the existing kernel. B unrolled four K blocks with non-temporal paired loads and streaming prefetch. Q4_K and Q6_K already used LDNP and PRFM in Wave 14. IQ2_S and IQ3_S used the R4 GEMV implementations. Synthetic packed inputs used K=2048 and a single activation row. Each variant matched the listed number of finite FP32 outputs byte for byte. The calls linked directly to both implementations. The repository has no reader for `OXE_FORBID_FALLBACK`, so setting it to 1 provides no independent dispatch guarantee.

| Format | Outputs | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|---:|
| Q4_K | 131072 | 4.9430 | 5.0182 | 5.0897 | 4.9773 |
| Q6_K | 131072 | 10.6368 | 10.0418 | 10.0172 | 10.0365 |
| IQ2_S | 32768 | 2.9106 | 3.1612 | 3.1590 | 2.9144 |
| IQ3_S | 32768 | 5.9000 | 5.7551 | 5.7582 | 5.8985 |

An earlier Q4_K / Q6_K pilot during compilation measured 4.9116 / 4.9964 / 4.9684 / 4.8823 and 10.5600 / 10.4601 / 10.4624 / 10.5357. Q4_K and IQ2_S lost. Q6_K overlapped its final control. IQ3_S improved in isolation. No variant established a multi-core, low-row, end-to-end gain with verified dispatch. Temporary variants stayed outside the release sources.

## Output checks

Separate chat requests used temperature zero, thinking disabled and a 128-token cap. Each mode explained a blue sky in two sentences, implemented an i32 square function and emitted an add call with integer arguments 7 and 5. The prose described stronger scattering of shorter wavelengths. All six Rust answers returned the requested function in a fenced block. Source inspection confirmed the expression `x * x`. The JSON checks parsed the text and compared the complete object. This is a small sample, without a general quality guarantee.

| Model | Mode | Prose | Rust | Raw JSON |
|---|---|---|---|---|
| MiniCPM5 | Strict | Pass | Pass | Pass |
| MiniCPM5 | Fast | Pass | Pass | Pass |
| MiniCPM5 | Turbo | Pass | Pass | Pass |
| Qwen4 | Strict | Pass | Pass | Fenced |
| Qwen4 | Fast | Pass | Pass | Fenced |
| Qwen4 | Turbo | Pass | Pass | Fenced |

MiniCPM5 used 10/10 without DSpark for this check so the configured minimums were 10 and 8. The timed DSpark runs retain a fast floor of at least 14 for fixed-target replay. Minimums do not measure actual per-layer fanout. Qwen4 used 11/11 with MTP. All Qwen4 objects parsed after stripping Markdown fences. None passed raw JSON, including strict.

The local 95B OXQ2H pack reported 8680 routes per request. A 10-worker, 2048-context smoke test generated 32 tokens after a 12-token prose prefix. Fast measured 2.76 tok/s with 2326 misses. Turbo measured 10.41 tok/s with zero misses on the repeated prompt. The warmed expert cache prevents a mode comparison. Peak service memory was 16626556928 bytes.

Nanbeige and Ideogram 4.6 weights were unavailable. No live text rate, image latency, PSNR, or improvement over 2144 seconds is established for those models. The synthetic temporal quality test passed.

## Verification threshold and HMX split trials

Each row averages two visits in ABBA order with strict speculation. The threshold trial used MiniCPM5 with a wider prefill pool so eight-token verification could use a wider team. A used the main benchmark binary with threshold 12. B used a temporary release build with threshold 8 and the updated cache key. This selector only affects the model engine, not Qwen4's separate verification implementation.

| Prompt/decode | Threshold | 4K prefill | Prose | Code | Cold edit | Warm edit | After 4K |
|---|---:|---:|---:|---:|---:|---:|---:|
| 11/10 | 12 | 753.08 | 51.43 | 84.70 | 59.98 | 63.62 | 61.85 |
| 11/10 | 8 | 730.69 | 57.31 | 82.59 | 59.28 | 76.49 | 48.45 |
| 12/11 | 12 | 722.23 | 58.26 | 81.37 | 67.07 | 59.79 | 58.73 |
| 12/11 | 8 | 719.14 | 46.83 | 65.31 | 60.70 | 76.46 | 69.05 |

The split trial interpolated target percentages between eight and twelve workers using existing overrides. MiniCPM5 used the dense percentage, which dual dispatch can bypass. Qwen4 used a numeric routed-expert percentage, which also overrides the serial target. The trial cannot isolate the serial effect. A used automatic settings. B used the indicated percentage.

| Model | Workers | B target | A prefill | B prefill | A decode | B decode |
|---|---:|---:|---:|---:|---:|---:|
| MiniCPM5 | 10 | 70% | 692.51 | 672.38 | 50.52 | 59.86 |
| MiniCPM5 | 11 | 68% | 669.01 | 681.97 | 29.37 | 43.70 |
| Qwen4 | 10 | 83% | 249.74 | 249.33 | 20.41 | 22.99 |
| Qwen4 | 11 | 82% | 213.27 | 216.29 | 22.88 | 23.93 |

Keep threshold 12. Both threshold settings reproduced the same five strict digests across all eight visits, but neither won on every workload. The interpolated splits improved both metrics at eleven workers, with mixed results at ten. Both Qwen4 overrides changed the 4K digest relative to automatic placement. Keep current percentages.

## Verification

The Linux device tests passed for queue capacity, the reserved command slot and column-major MoE capability. The successful device-test service peaked at 11517952 bytes, used zero swap and returned all reserved CMA pages. The scheduler suite passed 56 tests, including strided cluster grouping and parking. The model split and verification selection suite passed 23 tests. Seven device-feature server tests passed, including strict KV isolation, NPU state identity, token tiers, cumulative margin and exact-hit refill. The cumulative margin is a per-walk logit-gap heuristic. It does not prove a sequence-level KL bound.
