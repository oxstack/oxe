# MiniCPM5 Metal DSpark on Apple M4 Pro

Development measurements against [a94a7c32](https://github.com/oxstack/oxe/commit/a94a7c32a4928b4d5e358eb68d0604076a3a17a1). **The performance gates remain open.** The draft projections still take 2.86 ms. At a fixed 4,096-token prefix, width-8 attention takes 12.12 ms. The short-context and whole-draft figures from earlier runs use different workloads and timing boundaries.

## GPU phase measurements

Apple M4 Pro, 48 GiB, macOS arm64, MiniCPM5-15B-A2.5B Q4_K_M, FP16 KV, resident Metal target and five-layer DSpark. Both builds used the existing weight pack, incremental compilation disabled, release LTO off and eight codegen units. The baseline profiler build adds the same stage counters and width driver to the base kernels. The throughput control uses the unchanged base.

Run `mini_decode MODEL --profile-widths` with `OXE_METAL_RESIDENT_PROFILE=decode`. The driver uses a 4,352-position engine, prefills 4,096 tokens from the generated Rust workload, and verifies the same lanes without committing. For each width, discard the first verification and pool eight repetitions per arm in A B B A order. Values are medians. Ordered GPU passes add overhead. The last column measures the complete target command buffer.

| Width | Attention ms | Trunk GB/s | Head GB/s | GPU ms |
|---:|---:|---:|---:|---:|
| 1 | 2.67 → 2.46 | 130.15 → 130.05 | 222.83 → 222.98 | 14.78 → 14.35 |
| 5 | 8.23 → 7.50 | 45.02 → 58.59 | 68.41 → 115.88 | 39.15 → 35.21 |
| 6 | 10.14 → 9.02 | 44.62 → 47.42 | 67.37 → 93.58 | 43.17 → 40.94 |
| 7 | 11.44 → 10.37 | 43.43 → 43.29 | 66.38 → 73.75 | 46.92 → 45.58 |
| 8 | 12.75 → 12.12 | 42.77 → 42.59 | 65.09 → 64.96 | 50.68 → 50.21 |

Effective bandwidth divides logical packed weight bytes by measured GPU time. Trunk counts 414,769,152 bytes across Q, K, V, gate and output projections in 28 layers, including 14 Q6_K value matrices. Its denominator is the sum of QKV/gate and output times. Head counts 219,340,800 Q6_K bytes. These rates do not measure physical DRAM traffic.

The separate server profile uses the strict workloads below with 33 outputs for the long prompt and 385 for prose. Across both arms, 237 baseline and 220 candidate seven-row drafts with pending features had valid counters. The projection measurement includes the FC, all five layers and the shortlist matrix, including calls using the general linear kernels. It excludes attention, normalization, rotation, activation and selection. The 222,363,648-byte numerator counts each packed matrix once.

| Draft measurement | Base | Candidate |
|---|---:|---:|
| Projections, ms | 3.2362 | 2.8573 |
| Effective projection GB/s | 68.71 | 77.82 |
| Top 64 selection, ms | 0.0703 | 0.0387 |

The original selection kernel rescanned the winning thread's stripe. The candidate gives each row 32 independent 512-entry lists and merges their first 64 entries with deterministic index tie-breaking. The lists reuse FFN storage. The draft matrix kernel uses register fragments for five through eight rows. The smaller widths retain the existing FP32 reduction path.

Target flash attention already assigns adjacent prefix positions to adjacent SIMD lanes. The candidate processes four channels at a time, writes vector partials and bypasses path mapping for complete prefix tiles. It retains the 256-position partition, partial buffer and independent lane reductions. It does not share KV reads between verification rows.

A trial that repeated fused QKV for every row increased width-8 QKV/gate time from 7.24 to 13.06 ms. It was removed. Adding all projection widths to the original pipeline degraded width-8 head throughput to 56 GB/s, so widths 5–7 have separate pipelines. The weight layout is unchanged.

The host queues accepted lanes in path order, skips CPU input staging on successful Metal drafts, and copies the resulting slice to the draft input once. There is no layer-25 overlap. The resident verification path has no ready callback, and accepted siblings are selected after the head. A future overlap implementation would need provisional projections isolated from committed draft KV.

## Server measurements

Use `oxe-server` with 8,192 positions, idle reprefill disabled, and either `--spec-type none` or `--spec-type draft-dspark` with the matching sidecar. Each arm starts a fresh server. Run the modes in table order using greedy completion, seed 42, repeat penalty 1, EOS ignored and token IDs returned. The long prompt is the first 4,096 tokens of the first 32,000 characters of the base revision's `crates/model/src/dflash.rs`. Its little-endian u32 token SHA-256 is `80cecf63eb5635c80f7182142a526315e74b68daa7985bdd41c86c082e2e9234`. Request two output tokens for prefill and 65 for each decode workload.

Prose, cold edit and warm edit use `prose`, `fresh` and `warm` from `tools/lab/wave5_spec.py`. Code uses `Write a Python function that merges overlapping intervals.\ndef merge_intervals(intervals):\n`. Only the edit pair shares a session and prompt cache. The warm edit reuses 324 tokens and processes 13 more. All other requests have zero cache hits. The table reports arithmetic means of two samples per build in A B B A order in tokens per second, using whole-prompt throughput for 4K and predicted throughput elsewhere. Fast and turbo permit relaxed acceptance.

| Mode | Workload | Plain base | Plain candidate | DSpark base | DSpark candidate |
|---|---|---:|---:|---:|---:|
| strict | 4K prefill | 904.73 | 888.87 | 918.76 | 890.85 |
| strict | Prose | 83.18 | 80.01 | 77.47 | 82.73 |
| strict | Code | 83.86 | 84.32 | 90.38 | 90.84 |
| strict | Cold edit | 78.33 | 81.47 | 93.31 | 93.11 |
| strict | Warm edit | 82.41 | 81.84 | 154.03 | 149.37 |
| fast | 4K prefill | 897.93 | 854.43 | 912.89 | 826.72 |
| fast | Prose | 82.02 | 83.66 | 77.54 | 77.85 |
| fast | Code | 83.92 | 85.82 | 80.11 | 89.45 |
| fast | Cold edit | 83.73 | 79.08 | 88.53 | 91.86 |
| fast | Warm edit | 81.57 | 81.27 | 146.06 | 152.43 |
| turbo | 4K prefill | 900.91 | 818.09 | 860.73 | 825.92 |
| turbo | Prose | 83.75 | 83.67 | 74.37 | 79.79 |
| turbo | Code | 86.06 | 86.18 | 86.74 | 92.44 |
| turbo | Cold edit | 80.36 | 78.35 | 92.63 | 86.20 |
| turbo | Warm edit | 80.11 | 81.31 | 154.32 | 153.61 |

In this series strict DSpark beat same-build Plain for prose and code. Strict warm edit declined 3.0% from the base and Plain prose declined 3.8%. The two samples per build do not establish a regression-free result. The 4K rates include cold work in each fresh server. These tests do not support the requested 115+ tok/s prose and code, 150+ cold edit, 230+ warm edit or 107+ Plain targets.

## Strict repeat

A second A B B A series ran one 4K request followed by three cycles of the four decode workloads in each fresh server. Each cycle used new sessions, retaining the same 324-token edit reuse. All returned token IDs matched. The table shows mean decode tokens per second over six samples per configuration.

| Workload | Plain base | Plain candidate | DSpark base | DSpark candidate |
|---|---:|---:|---:|---:|
| Prose | 83.82 | 84.74 | 77.67 | 79.89 |
| Code | 84.24 | 84.65 | 83.65 | 91.07 |
| Cold edit | 83.58 | 83.53 | 95.06 | 99.27 |
| Warm edit | 81.66 | 81.31 | 157.14 | 158.36 |

DSpark improved over its own baseline on all four workloads in the repeat. The lead over Plain on prose did not reproduce. The warm edit result changed direction between series. Treat the small differences as inconclusive.

## Correctness

All 262 returned strict token IDs per arm matched across the four configurations and both runs. The separate longer strict profiles also matched across builds. Fast and turbo are excluded from this equality claim.

The real-weight `mini_decode MODEL` run passed all 16 widths with bitwise logits, taps and KV, plus multi-span, tree, restore, copy, partial commit and resident-prefix continuation. The width-8 verifier showed zero bytes of Metal growth across 64 repetitions. In both candidate server profiles the session allocation counter stayed at 9,855,696,896 bytes for every draft tick from 4 through 64.
