# Wave M1 on Apple M4 Pro

20 December 2026 · macOS 27.3 · 48 GiB · Qwen4-35B-A3B UD-Q4_K_S · [per-request results and Metal counters](M4-METAL-WAVE-M1.json)

Post-v0.9.3 draft. Compare [main at 3de2443f](https://github.com/oxstack/oxe/commit/3de2443f60296ccb3a568f3b7e40b4d95ad5e1c5) with two resident Metal prefill changes. The router reuses each FP32 weight across four tokens while retaining each lane's dot order and SIMD reduction. Packed Q5_K panels load eight codes together, folding in the matching high bits before the original FP32 dequantization and half conversion. Neither change introduces a new allocation or changes the strict decode path.

## Method

Follow the [v0.9.1 standard sweep](V091-APPLE-M4-PRO-FINAL.md#reproduction-and-checks) for oxe Q4 only. Both servers used Rust 1.99.0, locked release builds with flash, the cached pinned ggml libraries and APFS clones of both local shards and R4 sidecars. Each process used a fresh HOME and XDG cache, the default 16,384 context and six seconds after readiness. All admitted 256/256 experts per layer. Power, background services and OS caches were uncontrolled.

Run separate plain controls with `--spec-type none` for both builds, then three interleaved pairs in AB, BA, AB order. Each process received the same seven requests in table order. Only the repeated edit reused a prefix (985 tokens). Each prefill generated 64 tokens. Both builds reported truncation at 16,320 + 64. Prose, code, cold edit, warm edit and sampled prose generated 128, 160, 192, 192 and 48 tokens. Sampling used temperature 0.6 and seed 42. Report whole-prompt prefill for the first two rows and sustained decode thereafter in tok/s. RSS is the macOS wait4 lifetime peak after SIGTERM and excludes some unified memory costs.

## Measurements

In each series the candidate matched its separate plain replay on all 21 requests and matched all 21 historical v0.9.1 output token hashes. Compare token arrays directly against plain and SHA-256 over little-endian uint32 IDs against history. Also compare input hashes, output text hashes, lengths, cache counts, stop types and truncation. One seed checks replay only. These comparisons do not establish full-logit identity or sampled distribution equivalence.

The first series had lower decode medians and higher peak RSS. Spotlight used roughly a CPU core during part of the sweep. The follow-up reversed the paired order to BA, AB, BA on the same binaries with the same plain controls. All timed runs are included. Neither series establishes the cause of the differences. Keep the zero-regression gate open.

| Workload | Base | Candidate | Change | Follow-up base | Follow-up candidate | Change |
|---|---:|---:|---:|---:|---:|---:|
| 4,096 input | 586.42 | 601.92 | +2.64% | 607.18 | 642.36 | +5.79% |
| 16,320 input | 623.51 | 647.68 | +3.88% | 652.04 | 673.55 | +3.30% |
| Prose | 67.81 | 67.61 | -0.30% | 68.02 | 67.82 | -0.29% |
| Code | 71.87 | 71.81 | -0.09% | 71.92 | 72.10 | +0.26% |
| Cold edit | 117.45 | 111.88 | -4.74% | 117.53 | 116.97 | -0.47% |
| Warm edit | 149.28 | 139.40 | -6.62% | 149.79 | 149.48 | -0.20% |
| Sampled prose | 75.24 | 74.77 | -0.62% | 75.50 | 75.58 | +0.10% |
| Peak RSS (GiB) | 15.85 | 17.14 | +8.13% | 16.87 | 17.81 | +5.61% |

## Isolation and diagnostics

Fresh 4,096-token runs in forward and reverse order isolated the two changes. A temporary router-only server linked the changed chain against baseline shaders for the packed matrix code. Each stage improved both whole-prompt rates and chain GPU time in both orders. Earlier exploratory runs overlapping compilation and tests varied from 512 to 600 tok/s and were excluded before the isolated series.

| Build | Forward tok/s | Reverse tok/s | Forward GPU ms | Reverse GPU ms |
|---|---:|---:|---:|---:|
| Base | 624.17 | 618.12 | 6172.461 | 6181.430 |
| Router only | 627.95 | 631.86 | 6111.970 | 6071.286 |
| Both | 640.98 | 633.49 | 6000.606 | 5967.627 |

For prefill diagnostics only, split named chain dispatches into timestamped Metal compute passes, using two counter buffers of 1,024 passes each. Keep command submission and shared events intact. The 4,096-token totals below are single observations in ms. Intervals may overlap or include scheduling delays. See the JSON for all stages. The timed builds omit these probes.

| Stage | Base | Router only | Both |
|---|---:|---:|---:|
| GPU chain | 6209.875 | 5975.734 | 5918.319 |
| Dense panel16 | 2157.569 | 2153.584 | 2157.110 |
| Q4_K gate/up | 901.037 | 901.228 | 900.225 |
| IQ4 gate/up | 264.206 | 264.495 | 264.501 |
| Q5_K down | 666.636 | 668.937 | 582.856 |
| Router scores | 314.568 | 190.146 | 189.605 |

Separate `OXE_METAL_STEP_PROFILE=1` runs measured the following mean ms per valid target call (base / candidate). The calls mix widths and include rejected proposals. The JSON records width counts, host timings and total MTP draft time. Each build reported one invalid timestamp sample, excluded from GPU means.

| Stage | Prose | Code | Warm edit |
|---|---:|---:|---:|
| GPU | 30.482 / 30.441 | 29.792 / 29.946 | 158.427 / 158.588 |
| Gate/up | 7.435 / 7.473 | 7.112 / 7.102 | 38.354 / 38.550 |
| Down | 4.109 / 4.115 | 3.970 / 3.977 | 20.792 / 20.836 |
| Head | 2.397 / 2.432 | 2.372 / 2.400 | 18.429 / 18.746 |

Eight-row Q6/Q8 tiles increased profiled warm-edit GPU time to 189.639 ms per call. Four-route gate specialization, wider expert threadgroups with six-row hyperconnections, and paired scale loads did not establish end-to-end gains. All were reverted. The full head and sampling path remain intact.
