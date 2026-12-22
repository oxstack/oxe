# v0.9.7 pre-merge — Snapdragon X Elite

**Physical verification completed. Strict MiniCPM5 correctness passed. The host is restored, active and idle.**

| Headline | Result |
|---|---:|
| Best fixed decode pool | **11 quiet cores** |
| Recommended `OXE_DYNAMIC_TILES` | **`off`** |
| Strict 4K prefill, default | **616.58 tok/s** |
| Strict 4K prefill, historical batch size | **667.83 tok/s** |
| Fast W4A8 4K prefill, HMX-only | **760.40 tok/s** |
| Fastest observed W4A8 prefill | **854.66 tok/s** |
| Strict cold edit | **100.74 tok/s** |
| Strict warm edit, fixed 11 cores | **172.91 tok/s** |
| Strict warm edit, automatic pool | **180.93 tok/s** |
| Full-vocabulary parity, T=1–16 | **PASS — 0 ULP** |
| DSpark example exactness | **228/228** |
| MiniCPM5 server exactness | **33/33** |
| Qwen4 server exactness | **5/5** |
| W4A8 live reload | **PASS — 0 → 27 → 0 layers** |
| Qwen4 performance versus v0.9.4 | **FAIL — incomplete residency** |
| Host restoration | **PASS** |

**Recommendation:** Use 11 quiet workers and static tiles for fixed-pool MiniCPM5 decoding. Keep the production 8/11 automatic pool available. It remains particularly competitive on warm edits. I would hold publication of a Qwen4 speed improvement until a fully resident MTP run succeeds.

---

## 1. Build and merge verification

Physical Snapdragon X Elite, 12 Oryon cores, three four-core clusters, 32 GiB installed RAM, Hexagon v73, Adreno, Linux AArch64, AC power.

| Component | Verified commit |
|---|---|
| v0.9.6 baseline | `a358900d` |
| PR #598 | `dd5105f7` |
| PR #597 | `011b4f01` |
| PR #599 | `2569a010` |
| Temporary merged commit | `298d51e34d7b7e27429ed3eb1e4971e6ff26687c` |
| Merged source tree | `1fb19f237ffa27b924c74bcd6dea30d11cf1846b` |

### Merge conflicts

PRs #598 and #597 merged cleanly. PR #599 produced two conflicts.

| File | Resolution |
|---|---|
| `crates/oxe-cli/src/admission_cmd.rs` | Retained both independent admission test groups. |
| `crates/server/src/main.rs` | Combined W4A8 and attention CLI help with the new batch defaults. Retained #599's Qwen4 thread resolution and removed the conflicting nine-thread reassignment. |

The physical Qwen4 launch subsequently confirmed the intended eight-thread settings.

Release builds succeeded with Rust 1.100.1 and the requested features. The Cargo package is named `server`, with executable `oxe-server`. I also built the separate `flash-npu-device` variant required for Qwen4 Hexagon prefill.

Both MiniCPM5 files, both Qwen4 GGUF shards, and the Qwen4 expert data matched the archived SHA-256 hashes. The installed DSP skeleton and expert-sidecar metadata differed from v0.9.1.

All builds, model copies, instrumentation and benchmark caches were temporary.

---

## 2. Suite 1 — MiniCPM5 strict decode

### Two complete ABBA sweeps

Each row contains four independent measurements per build, with the second sweep reversing configuration order. Rates are arithmetic means in tok/s. All slow samples remain included.

| Quiet cores | Tiles | Build | Plain | Prose | Rust | Cold edit | Warm edit | Geo. mean |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 8 | Off | v0.9.6 | 57.98 | 54.80 | 80.57 | 60.35 | 72.32 | 64.51 |
| 8 | Off | Stack | 57.65 | 56.20 | 84.12 | 60.59 | 74.78 | 65.82 |
| 8 | 64 | v0.9.6 | 56.38 | 53.39 | 73.87 | 55.70 | 71.10 | 61.51 |
| 8 | 64 | Stack | 57.64 | 55.39 | 81.21 | 55.59 | 74.07 | 63.93 |
| 10 | Off | v0.9.6 | 57.31 | 56.26 | 82.63 | 59.71 | 71.89 | 64.81 |
| 10 | Off | Stack | 53.33 | 57.87 | 85.54 | 61.92 | 75.63 | 65.83 |
| 10 | 64 | v0.9.6 | 56.36 | 55.31 | 83.85 | 59.62 | 64.32 | 63.13 |
| 10 | 64 | Stack | **59.27** | 57.66 | 81.97 | 62.71 | 75.36 | 66.74 |
| 11 | Off | v0.9.6 | 57.00 | 52.16 | 81.12 | 61.77 | 73.16 | 64.19 |
| **11** | **Off** | **Stack** | **58.92** | **60.30** | **88.23** | **63.53** | **79.49** | **69.17** |
| 11 | 64 | v0.9.6 | 56.63 | 58.53 | 85.19 | 63.69 | 75.78 | 67.13 |
| 11 | 64 | Stack | 55.63 | 56.92 | 77.00 | 60.91 | 71.80 | 63.91 |

### Winning configuration versus v0.9.6

| Workload | Baseline | Stack | Change |
|---|---:|---:|---:|
| Plain | 57.00 | 58.92 | **+3.4%** |
| Prose | 52.16 | 60.30 | **+15.6%** |
| Rust | 81.12 | 88.23 | **+8.8%** |
| Cold edit | 61.77 | 63.53 | **+2.9%** |
| Warm edit | 73.16 | 79.49 | **+8.7%** |
| Geometric mean | 64.19 | 69.17 | **+7.7%** |

The baseline experienced several scheduling stalls. The median comparison below gives a more conservative estimate.

### Median sensitivity check

| Stack configuration | Plain | Prose | Rust | Cold | Warm | Geo. mean |
|---|---:|---:|---:|---:|---:|---:|
| 8 off | 57.68 | 55.75 | 84.27 | 60.78 | 74.52 | 65.74 |
| 8 / 64 | 57.72 | 55.46 | 80.50 | 59.82 | 72.96 | 64.60 |
| 10 off | 58.36 | 57.80 | 85.59 | 61.27 | 74.97 | 66.76 |
| 10 / 64 | 59.24 | 57.49 | 83.43 | 62.85 | 75.14 | 66.92 |
| **11 off** | **59.12** | **60.71** | **87.94** | **63.83** | **78.69** | **69.19** |
| 11 / 64 | 58.61 | 57.94 | 85.57 | 63.33 | 77.83 | 67.79 |

The equivalent 11-core static baseline scored 66.39 by median, giving a **4.2% improvement**.

The winning CPU order was `[11,1,5,9,2,6,10,3,7,8,4]`. The ten-worker configuration excluded CPUs 0 and 4.

<details>
<summary>All 48 individual ABBA throughput measurements</summary>

Each cell contains Plain / Prose / Rust / Cold / Warm, in tok/s. A is v0.9.6 and B is the stack.

| Configuration | Run | Measurements |
|---|---|---|
| 8 off | A1 | 57.562 / 55.561 / 83.311 / 60.254 / 76.052 |
| | B1 | 57.505 / 55.208 / 82.381 / 61.410 / 74.118 |
| | B2 | 57.347 / 58.127 / 85.115 / 60.924 / 74.916 |
| | A2 | 58.722 / 54.541 / 80.461 / 60.187 / 74.593 |
| | A3 | 57.922 / 54.770 / 79.561 / 60.497 / 68.689 |
| | B3 | 57.884 / 55.195 / 85.579 / 59.367 / 76.922 |
| | B4 | 57.864 / 56.287 / 83.415 / 60.646 / 73.171 |
| | A4 | 57.731 / 54.347 / 78.949 / 60.467 / 69.930 |
| 8 / 64 | A1 | 56.470 / 53.559 / 81.913 / 57.769 / 68.981 |
| | B1 | 56.985 / 55.711 / 80.557 / 41.341 / 73.223 |
| | B2 | 57.461 / 54.921 / 84.199 / 59.994 / 71.819 |
| | A2 | 56.485 / 52.402 / 78.344 / 60.025 / 69.847 |
| | A3 | 56.201 / 53.491 / 53.432 / 60.094 / 72.290 |
| | B3 | 57.977 / 55.335 / 79.642 / 59.647 / 78.553 |
| | B4 | 58.130 / 55.581 / 80.437 / 61.389 / 72.699 |
| | A4 | 56.348 / 54.089 / 81.790 / 44.931 / 73.285 |
| 10 off | A1 | 55.525 / 57.218 / 85.774 / 60.029 / 70.928 |
| | B1 | 58.996 / 56.575 / 83.693 / 64.719 / 73.518 |
| | B2 | 37.598 / 59.666 / 83.239 / 60.774 / 75.693 |
| | A2 | 57.613 / 54.822 / 85.256 / 61.109 / 73.141 |
| | A3 | 58.460 / 56.716 / 86.106 / 57.782 / 69.459 |
| | B3 | 58.392 / 59.026 / 87.722 / 61.757 / 74.242 |
| | B4 | 58.335 / 56.212 / 87.492 / 60.432 / 79.054 |
| | A4 | 57.634 / 56.298 / 73.365 / 59.910 / 74.036 |
| 10 / 64 | A1 | 56.738 / 53.917 / 82.049 / 57.150 / 41.300 |
| | B1 | 59.387 / 59.671 / 87.360 / 61.976 / 74.554 |
| | B2 | 59.527 / 56.992 / 83.158 / 63.720 / 74.869 |
| | A2 | 56.969 / 57.215 / 85.439 / 60.610 / 73.159 |
| | A3 | 55.577 / 54.491 / 82.802 / 60.114 / 72.799 |
| | B3 | 59.080 / 55.992 / 73.644 / 63.745 / 75.412 |
| | B4 | 59.101 / 57.991 / 83.705 / 61.392 / 76.622 |
| | A4 | 56.147 / 55.632 / 85.128 / 60.599 / 70.039 |
| 11 off | A1 | 57.950 / 59.672 / 81.424 / 59.113 / 72.940 |
| | B1 | 59.987 / 60.371 / 85.973 / 66.300 / 84.227 |
| | B2 | 58.945 / 61.263 / 87.658 / 61.891 / 78.893 |
| | A2 | 55.026 / 58.269 / 88.300 / 62.512 / 68.988 |
| | A3 | 58.223 / 32.396 / 65.407 / 62.641 / 78.396 |
| | B3 | 59.300 / 58.504 / 88.217 / 65.762 / 76.346 |
| | B4 | 57.446 / 61.056 / 91.052 / 60.181 / 78.484 |
| | A4 | 56.817 / 58.316 / 89.354 / 62.807 / 72.306 |
| 11 / 64 | A1 | 54.055 / 58.723 / 82.800 / 63.475 / 76.151 |
| | B1 | 59.229 / 60.519 / 90.031 / 48.785 / 52.909 |
| | B2 | 45.605 / 51.269 / 46.835 / 68.205 / 78.629 |
| | A2 | 57.857 / 57.275 / 89.461 / 63.851 / 77.007 |
| | A3 | 57.037 / 61.395 / 88.314 / 63.887 / 75.935 |
| | B3 | 59.693 / 57.737 / 84.489 / 61.872 / 78.332 |
| | B4 | 57.989 / 58.137 / 86.648 / 64.782 / 77.319 |
| | A4 | 57.571 / 56.729 / 80.201 / 63.542 / 74.016 |

</details>

---

## 3. PR #598 — instrumented phase breakdown

I built standalone #598 as a third control to isolate its contribution.

Three instrumented passes per build, 11 quiet cores, static tiles. Values are medians in **ms/output token**, except Draft/step, which is ms/speculative step. Worker work and barrier waits are normalized across workers.

| Build | Workload | Wall | Experts | Attn | Wait | Head | Router | Draft/step | Draft/tok |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v0.9.6 | Plain | 24.605 | 8.355 | 4.672 | 8.906 | 1.400 | 0.647 | — | — |
| #598 | Plain | 16.834 | 8.102 | 4.568 | 1.694 | 1.378 | 0.620 | — | — |
| Stack | Plain | 16.997 | 8.086 | 4.551 | 1.858 | 1.365 | 0.621 | — | — |
| v0.9.6 | Prose | 17.195 | 8.087 | 3.444 | 1.088 | 1.131 | 0.471 | 7.320 | 2.745 |
| #598 | Prose | 17.018 | 8.017 | 3.432 | 1.239 | 1.157 | 0.460 | 5.978 | 2.335 |
| Stack | Prose | 16.472 | 7.884 | 3.254 | 1.048 | 1.080 | 0.448 | 6.024 | 2.259 |
| v0.9.6 | Rust | 11.870 | 6.275 | 2.218 | 0.501 | 0.602 | 0.309 | 6.198 | 1.549 |
| #598 | Rust | 11.655 | 6.455 | 2.196 | 0.583 | 0.590 | 0.308 | 5.009 | 1.340 |
| Stack | Rust | 11.098 | 6.172 | 2.077 | 0.541 | 0.585 | 0.292 | 5.029 | 1.257 |
| v0.9.6 | Cold | 16.256 | 7.219 | 3.415 | 1.451 | 0.841 | 0.376 | 9.527 | 2.956 |
| #598 | Cold | 15.513 | 7.215 | 3.297 | 0.892 | 0.838 | 0.362 | 7.684 | 2.641 |
| Stack | Cold | 15.662 | 7.311 | 3.381 | 0.787 | 0.826 | 0.371 | 8.530 | 2.666 |
| v0.9.6 | Warm | 14.005 | 6.710 | 3.223 | 0.697 | 0.688 | 0.341 | 7.617 | 1.952 |
| #598 | Warm | 13.087 | 6.528 | 2.901 | 0.701 | 0.654 | 0.310 | 5.702 | 1.693 |
| Stack | Warm | 13.104 | 6.299 | 2.813 | 0.785 | 0.654 | 0.300 | 6.142 | 1.728 |

### Isolated #598 changes

Negative values indicate time saved.

| Workload | Δ Experts | Δ Wait | Δ Head | Δ Draft/step | Draft reduction |
|---|---:|---:|---:|---:|---:|
| Plain | −0.253 | −7.212 | −0.022 | — | — |
| Prose | −0.070 | +0.152 | +0.026 | −1.341 | **18.3%** |
| Rust | +0.180 | +0.082 | −0.013 | −1.188 | **19.2%** |
| Cold edit | −0.005 | −0.559 | −0.003 | −1.843 | **19.3%** |
| Warm edit | −0.182 | +0.003 | −0.034 | −1.915 | **25.1%** |

**The clearest #598 improvement is DSpark draft execution.** All four speculative workloads showed lower median draft time. Expert and barrier results were mixed. The baseline's large plain barrier stalls make the apparent plain wait reduction particularly sensitive to scheduling noise.

### Strict exactness

| Gate | Result |
|---|---|
| Full-vocabulary captures | 12/12 byte-identical |
| Verification widths | T=1 through 16 |
| Vocabulary | 130,560 |
| Logits per capture | 17,756,160 |
| Nonfinite logits | 0 |
| Maximum difference | **0 ULP** |
| Timed DSpark comparisons | 192/192 |
| Profiled DSpark comparisons | 36/36 |
| Combined DSpark comparisons | **228/228** |

Every capture produced the same SHA-256.

```text
15ab929c7a42190dfe4699663ba78bbf0d3b5d5bf1c00e1feb4ed02e3062c307
```

---

## 4. Suite 2 — MiniCPM5 website benchmarks

### Cold 4K prefill

MiniCPM5-15B-A2.5B Q4_K_M, F16 KV, 262,144 context, 4,096 input tokens, 16 greedy output tokens, fresh server per run, prompt caching disabled, zero reused tokens.

All W4A8 runs used CLI configuration without inference environment overrides. The device reported 27 W4A8 layers and three CDSP sessions.

| Configuration | Run 1 | Run 2 | Run 3 | Median tok/s | Median prefill |
|---|---:|---:|---:|---:|---:|
| Strict default | 570.52 | 646.82 | 616.58 | **616.58** | 6.643 s |
| Strict hybrid | 623.42 | 605.83 | 652.40 | **623.42** | 6.570 s |
| Fast W4A8 auto | 705.98 | 749.90 | 755.70 | **749.90** | 5.462 s |
| Fast W4A8 HMX-only | 756.10 | 760.40 | 854.66 | **760.40** | 5.387 s |
| Strict historical ubatch 2048 | 667.83 | 701.95 | 658.63 | **667.83** | 6.133 s |

The first four configurations used #599's new automatic NPU ubatch of 1,024.

| Configuration | Run 1 ms | Run 2 ms | Run 3 ms |
|---|---:|---:|---:|
| Strict default | 7179.371 | 6332.476 | 6643.136 |
| Strict hybrid | 6570.183 | 6760.993 | 6278.331 |
| W4A8 auto | 5801.894 | 5462.062 | 5420.132 |
| W4A8 HMX-only | 5417.235 | 5386.620 | 4792.574 |
| Strict ubatch 2048 | 6133.315 | 5835.178 | 6218.942 |

Separate plain controls measured 761.58 tok/s default, 736.95 hybrid and 793.29 with ubatch 2048.

All nine strict speculative prefill outputs matched their respective plain controls.

**Important finding for #599:** The historical 2,048-token batch delivered an 8.3% higher strict median than the new automatic 1,024-token batch on this hardware. I recommend retaining 2,048 as an explicit X Elite tuning candidate.

### Website workload replay

The exact archived prompt templates were recovered using the historical workspace source. Every rendered input token-array hash matched the v0.9.1 archive.

Greedy temperature 0, repeat penalty 1, thinking disabled, nonstreaming, independent sessions except for the repeated edit. The warm edit reused all 983 input tokens.

#### Recommended fixed 11-core pool

| Workload | llama.cpp 1.2.0 | v0.9.1 | v0.9.7 preview | vs v0.9.1 | vs llama.cpp |
|---|---:|---:|---:|---:|---:|
| 4K prefill¹ | 101.34 | 592.57 | **667.83** | **+12.7%** | 6.59× |
| Prose 32→128 | 4.78 | 62.85 | **57.08** | −9.2% | 11.94× |
| Code 44→160 | 4.94 | 61.82 | **59.50** | −3.8% | 12.04× |
| Cold edit 983→192 | 4.67 | 83.16 | **100.74** | **+21.1%** | 21.57× |
| Warm edit 983→192 | 4.67 | 154.21 | **172.91** | **+12.1%** | 37.03× |

¹ Historical ubatch 2048, using the automatic prefill pool and a fresh server. The new default measured 616.58 tok/s, +4.1% over v0.9.1.

#### All server decode measurements

| Pool | Run | Prose | Code | Cold edit | Warm edit |
|---|---|---:|---:|---:|---:|
| Fixed 11 | Plain | 56.570 | 57.001 | 54.768 | 55.247 |
| Fixed 11 | 1 | 55.695 | 62.104 | 100.740 | 181.693 |
| Fixed 11 | 2 | 66.341 | 58.523 | 104.079 | 164.011 |
| Fixed 11 | 3 | 57.081 | 59.500 | 92.321 | 172.915 |
| **Fixed 11** | **Median** | **57.081** | **59.500** | **100.740** | **172.915** |
| Auto 8/11 | Plain | 59.806 | 59.483 | 57.194 | 56.644 |
| Auto 8/11 | 1 | 61.571 | 62.478 | 96.070 | 180.925 |
| Auto 8/11 | 2 | 37.665 | 55.730 | 85.735 | 153.641 |
| Auto 8/11 | 3 | 59.469 | 58.475 | 89.063 | 181.694 |
| **Auto 8/11** | **Median** | **59.469** | **58.475** | **89.063** | **180.925** |

The geometric mean across the four server workloads was **87.70 tok/s fixed 11** versus **86.52 tok/s automatic 8/11**.

The automatic pool won prose and warm edit. Fixed eleven won code and cold edit. The aggregate advantage of fixed eleven was 1.4%.

### Publication qualification

- All 24 server decode comparisons matched their same-build plain controls, including content hashes and generated IDs.
- All nine strict 4K comparisons also matched plain.
- The archived prompt IDs matched exactly.
- Generated IDs differed across releases, beginning at token 15 for prose, 69 for code, and 80 for edits.
- The historical DSP binary differed, and the historical DSpark log reported Q8_0 where this build reported Q4_K.
- The historical prefill ran after the other workloads. This sweep used the requested fresh-server protocol.

These are suitable **preview measurements with those qualifications**. Cross-release token identity and a fully identical software stack cannot be claimed.

---

## 5. PR #597 — live W4A8 reload and quality

### Live supervisor reload

The scratch supervisor automatically advertised the W4A8 launch profile. Three separate engine children were created and cleanly reaped.

| Stage | W4A8 layers | Live DMA-BUF bytes | After exit |
|---|---:|---:|---:|
| Strict | 0 | 9,613,430,784 | 0 B |
| Fast | **27** | 8,388,694,016 | 0 B |
| Strict replay | 0 | 9,546,321,920 | 0 B |

- W4A8 hot residency reached **4,347/4,347 slots**.
- All nine requests used zero cached input tokens.
- Strict replay reproduced **3/3** original strict responses.
- All three children reported release of their reserved DMA allocations.
- Reserved CMA remained at 506,640 available pages.

The zero-byte measurement covers the benchmark processes and their descriptors. The privileged global DMA-BUF debug counter was inaccessible, so I cannot independently certify every kernel-held reference system-wide.

### Real-prompt greedy quality

| Prompt | Input | Strict output | Fast output | Result |
|---|---:|---:|---:|---|
| Python order-preserving deduplication | 100 | 48 | 43 | Both passed functional tests |
| Rust sum of even integers | 111 | 58 | 57 | Both compiled and passed tests |
| Factual astronomy question | 92 | 28 | 25 | Both correctly identified Mars and iron oxide |

Python was tested with empty inputs, duplicates, mixed hashable values and iterators. Rust was tested with empty slices, negative values, odd-only inputs and integer-overflow boundary cases.

**Quality verdict:** Both modes passed all three semantic checks. Fast produced different text on all three prompts and left the Rust Markdown fence open. Strict also added code fences despite the formatting instruction. This small sample supports functional viability while leaving broader quality qualification open.

---

## 6. Suite 3 — Qwen4-35B-A3B

Verified UD-Q4_K_S two-shard weights and expert data, 16,384 context, ubatch 2048, MTP depth 5, Hexagon device prefill.

PR #599 resolved the requested quiet topology correctly.

| Setting | Observed |
|---|---|
| Decode / verify / prefill | **8 / 8 / 8** |
| Compute CPUs | `[4,8,1,5,9,2,6,10]` |
| I/O CPUs | `[0,3,7,11]` |
| Plain residency | 256/256 |
| MTP decode residency | 251/256 |
| MTP prefill residency | 249/256 |
| Explicit auto-tier selection | 16 GiB |
| Auto-tier actual cache | 15.95 GiB, 226/256 |
| Benchmark swap | 0 B |

### Throughput

| Workload | v0.9.4 fully resident | Plain control | Stack MTP | Change |
|---|---:|---:|---:|---:|
| 4K prefill 4096→16 | 389.81 | 422.04 | **334.28** | −14.3% |
| Prose 44→128 | 36.09 | 28.87 | **33.81** | −6.3% |
| Code 53→160 | 42.03 | 30.47 | **40.01** | −4.8% |
| Cold edit 985→192 | 97.27 | 28.20 | **64.54** | −33.6% |
| Warm edit 985→192 | 127.46 | 28.58 | **75.81** | −40.5% |

The explicit 16 GiB auto-tier prose check measured **31.59 tok/s**.

| Launch | Cache | Quota | Prewarm |
|---|---:|---:|---:|
| Plain decode | 18.06 GiB | 256/256 | 6.50 s |
| Plain 4K | 18.06 GiB | 256/256 | 5.25 s |
| MTP decode | 17.71 GiB | 251/256 | 4.49 s |
| MTP 4K | 17.57 GiB | 249/256 | 4.43 s |
| Auto tier | 15.95 GiB | 226/256 | 3.40 s |
| Residency retry 1 | 17.64 GiB | 250/256 | 5.70 s |
| Residency retry 2 | 17.71 GiB | 251/256 | 4.89 s* |
| Residency retry 3 | 17.64 GiB | 250/256 | 4.21 s |

\* The second retry's prewarm duration was not independently retained for final reporting. Its residency was verified.

All five MTP workload outputs matched plain decoding, including the archive's generated token IDs. The additional auto-tier prose output also matched.

**Verdict:** Quiet-core selection and cache-tier enforcement worked. The performance target failed under available memory. The MTP launches required streaming, and several transparent huge-page allocation attempts failed. I preserved the admission reserve, avoided forced allocation, and excluded the three partial-residency retries from throughput scoring.

These results cannot establish a fully resident performance regression against v0.9.4.

---

## 7. Final pre-merge recommendation

| Change | Verdict |
|---|---|
| PR #598 strict ARM64 decode | **PASS** — exactness and measurable draft-time improvement |
| PR #597 automatic W4A8 routing | **PASS** — live reload and functional smoke tests |
| PR #599 quiet CPU pools | **PASS** — runtime topology confirmed |
| PR #599 automatic NPU ubatch | **Review** — 2048 outperformed 1024 here |
| PR #599 Qwen4 cache tiering | **Functional pass** — full-residency performance gate remains open |
| Dynamic tiles 64 | **Keep opt-in** |
| Fixed MiniCPM5 decode default | **11 quiet, static tiles** |
| Website release claim | **Preview only** pending merged-build evidence |

### Host restoration

| Safety check | Final state |
|---|---|
| `oxe.service` | **active** |
| `oxe status` | **Empty** |
| Remaining benchmark servers | **0** |
| Remaining benchmark examples | **0** |
| Benchmark-scope swap peak | **0 B** |
| Reserved CMA available | **506,640 pages** |
| CMA allocation failures | **0** |
| Original Git HEAD | `a358900d` |
| Git working tree | **Clean** |
| Temporary branch | Removed |
| Scratch builds and model copies | Removed |
| Installed binaries, DSP and models | Unmodified |
| Reboots | **0** |
| Pushes | **0** |

The website and repository documentation were left unchanged as requested.