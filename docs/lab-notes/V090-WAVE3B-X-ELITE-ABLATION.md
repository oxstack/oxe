# Wave 3B on Snapdragon X Elite

## Interleaved confirmation on main 6d053895

**Keep singleton GEMV opt-in.** Cold edit was slower in all three pairs, including the reversed pair. Its median fell 8.75%. Code lost 3.82% and warm edit gained 1.65%. Sampled throughput also fell in every pair, though the generated sequences varied. The candidate failed the decode gate.

| Pass | 4K | 16K | Prose | Code | Edit | Warm edit | Sampled | Peak RSS GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A1 | 354.85 | 322.74 | 36.76 | 47.89 | 65.23 | 81.92 | 41.45 | 21.820 |
| B1 | 367.57 | 319.01 | 39.21 | 46.19 | 58.83 | 107.57 | 35.81 | 21.812 |
| B2 | 299.33 | 335.98 | 38.33 | 51.51 | 54.12 | 82.18 | 25.22 | 21.812 |
| A2 | 360.99 | 322.26 | 38.58 | 50.36 | 59.32 | 76.47 | 33.63 | 21.834 |
| A3 | 371.42 | 317.68 | 39.83 | 48.02 | 54.81 | 104.26 | 36.54 | 21.806 |
| B3 | 279.67 | 340.44 | 33.36 | 40.78 | 53.72 | 83.28 | 36.47 | 21.824 |
| A median | 360.99 | 322.26 | 38.58 | 48.02 | 59.32 | 81.92 | 36.54 | 21.834 |
| B median | 299.33 | 335.98 | 38.33 | 46.19 | 54.12 | 83.28 | 35.81 | 21.824 |
| B vs A | −17.08% | +4.26% | −0.66% | −3.82% | −8.75% | +1.65% | −2.00% | |

All six passes used candidate `6d3ed4c8` on Yoga with the same Qwen4 model, read-only R4 sidecar, HMX device prefill, strict native MTP depth 3, prompts, token counts and sampling settings described below. A set `OXE_SINGLETON_GEMV=0`. B left the default-on candidate unset. Plane V2, wide GDN and WY 32 stayed off. To reproduce B after rollback set `OXE_SINGLETON_GEMV=1`. A includes the other rebased PR changes and main’s SAM and admission changes. This comparison does not isolate the contribution of WorkspaceSam or slot SAM.

Each row above the medians used a fresh server and cache, in table order, with one warm-up and one pass. This avoids training SAM on earlier passes. Only warm edit reused the 828-token prompt. Compare within this table because the original runs below reused a server across passes. All timed launches had 256/256 experts warm in 40/40 layers and ten hot slots per layer. Rates are tok/s. RSS summaries use the maximum VmHWM. All six reported 0 B peak cgroup swap, 0 B process swap and 0.00% idle CPU over ten seconds. The temporary desktop swap allowance was reset to zero before timing. Benchmark units always had MemorySwapMax=0.

The 16K increase exceeds the 2% noise allowance and the 4K decrease is large. Singleton dispatch does not run during long prefill. These runs show substantial variation outside the changed code and do not establish a causal prefill effect. The cold-edit losses were 6.40, 5.20 and 1.09 tok/s by pair.

Each arm matched a fresh plain autoregressive run on 18/18 greedy responses by token-ID and UTF-8 hashes. Plain used 256 experts with eleven hot slots per layer. Sampled hashes varied despite seed 42. The dense control, dense candidate and candidate with Plane V2 enabled solely for `wave2b_full_rows` matched bit for bit (0 ULP) over prefill and 39 verification rows of 248,320 finite logits each. The sparse test also matched exhaustive filtered probabilities on 39/39 rows at the ranks below.

### Partial residency caveat

Excluded launches with fewer than 256 experts produced inconsistent full-row hashes at width 25, including a control with singleton disabled. The receipt preserves these observations separately. The launches had different expert quotas, so they cannot isolate the cause. The 0-ULP result applies only to the matched resident fixture.

## Original ablation

Keep Plane V2, wide GDN and singleton GEMV opt-in. Every tested candidate lost at 16K and on sampled prose. Singleton won five of seven medians, the most of any candidate. No tolerance was applied. WY 32 stayed off throughout because it failed [Wave 2B parity](V090-WAVE2B-PLANE-HEAD-GDN-SINGLETON.md).

### Matched runs

[Raw rates, hash checks and resource measurements](V090-WAVE3B-X-ELITE-ABLATION.json) cover Yoga, Linux aarch64, X1E-80-100, 12 cores, 32 GiB, v73 HMX W8 device prefill and Qwen4-35B-A3B-UD-Q4_K_S with its R4 sidecar mounted read-only. All timed servers used the same release Flash and flash-npu-device binary from e4b475b6, verified by SHA-256 against Wave 2B. Only documentation changed through f64ee94b. Each prewarmed all 256 experts in all 40 layers with ten FastRPC hot slots per layer. Launches missing either condition were excluded before timing.

| Arm | 4K | 16K | Prose | Code | Edit | Warm edit | Sampled | Peak RSS GiB | Idle CPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 All off | 344.54 | 325.12 | 64.13 | 97.96 | 33.28 | 38.49 | 92.57 | 21.962 | 0.00% |
| 1 Plane V2 | 370.41 | 319.48 | 79.30 | 81.98 | 37.08 | 33.64 | 70.35 | 22.020 | 0.00% |
| 2 Wide GDN | 359.59 | 322.96 | 96.94 | 95.45 | 38.92 | 39.94 | 88.77 | 21.937 | 0.00% |
| 3 Singleton GEMV | 361.85 | 319.92 | 101.34 | 100.62 | 38.03 | 40.91 | 92.50 | 21.949 | 0.00% |
| 4 Wide + singleton | 358.94 | 320.11 | 103.81 | 93.40 | 35.94 | 37.73 | 85.11 | 21.769 | 0.10% |
| Unchanged default | 331.74 | 327.05 | 77.45 | 101.11 | 32.90 | 42.39 | 66.01 | 21.923 | 0.00% |

Rates are three-pass medians in tok/s. Every service had MemorySwapMax=0, 0 B peak cgroup swap and 0 B process swap. RSS is lifetime VmHWM. Idle CPU measures process ticks for ten seconds after three seconds at rest.

Arms 0–4 set only the indicated switches to 1 and the rest to 0 among `OXE_PLANE_V2`, `OXE_GDN_WIDE` and `OXE_SINGLETON_GEMV`. The default control left all three unset. Run order was 0, 1, 2, 3, default, plain AR, 4. Arm 4 paired the two single flags with the smallest code and sampling losses relative to baseline.

Each fresh server used a separate cache, strict native MTP depth 3, context 17,408, ubatch 2,048 and one eight-token warm-up. Each pass followed the table order. Uncached integer prompts of 4,096 and 16,384 tokens generated eight tokens each. Decode generated 96 tokens per case. Only warm edit reused prompt tokens, all 828 of them. Sampled prose used T=0.6, k=32, p=0.9 and seed 42.

### Interpreting the losses

Plane V2 alone reproduced the largest code and sampling drops. Code on passes two and three ran at 82.0 and 82.6 versus 98.0 and 103.0 all off. In `flash_graph.cpp`, V2 permits multi-lane plane selection where the regular verify path can share the weight unpack. Greedy verification can also probe child groups. Sampled rank 32 uses partition candidates, and shared thresholds bypass the unshared assembly scan in `plane_head.inc`. These paths add work when pruning saves little. The run did not count survivor lanes or isolate the cost of each path.

Wide GDN raises the journal capacity from 16 to 24. Short paths already benefit from deferred replay. Singleton GEMV also moves groups of five to eight off the small-batch path. The measurements do not establish a safe width threshold for either optimization.

Repeated prompts can train live SAM. Baseline prose rose from 38.0 to 105.1 across three passes. Even the equivalent default control moved sampled throughput from 92.57 to 66.01. The medians support withholding promotion, but cannot establish a causal speedup from a single flag or attribute the entire Wave 2B regression to one switch.

### Exactness

Each of the six speculative runs matched a fresh plain AR server on 18/18 greedy responses by SHA-256 of token-ID arrays and UTF-8 content. The plain reference used 256 experts and twelve hot slots per layer. Sampled HTTP hashes record replay only.

The original `wave2b_full_rows` requires Plane V2. With the switch off, its sparse-size assertion rejected the exhaustive fallback. The new `wave3b_exhaustive_full_rows` calls dense verify directly, preserving the original sparse-size and probability assertions in the Plane V2 test.

Run both ignored tests separately with the release server library built with `flash,flash-npu-device`, device prefill, the FastRPC runtime and DSP paths, `OXE_MODEL_QWEN4`, `OXE_NPU_STRICT=1` and `OXE_PREWARM=1`. Leave the three switches unset for the dense control and set only `OXE_PLANE_V2=1` for the sparse test. Both replay the same 4,096-token input and commit the same prefixes at widths 2, 4, 8 and 25. Compare prefill and all four SHA-256 groups across processes.

The receipt labels the new pair `dense` and `sparse`. Both used 256 experts and ten hot slots per layer. The original Wave 2B test binary also ran with Plane V2 alone (`gate1`) and all three flags (`gate2`), both with 256 experts and nine hot slots. All four processes produced identical hashes over the full 248,320 finite logits per row, including prefill and all 39 verification rows. Each sparse run matched exhaustive filtered probabilities on 39/39 rows at T=0.6, p=0.9 and ranks 8, 16, 32 and 64.

The ARM plane fixture passed 10,048 cases with zero false prunes or bit mismatches. The GDN replay fixture passed at 0 ULP through depth 24, including cancellation, restore and 1,000 partial commits.
