# Wave 3B on Snapdragon X Elite

Keep Plane V2, wide GDN and singleton GEMV opt-in. Every tested candidate lost at 16K and on sampled prose. Singleton won five of seven medians, the most of any candidate. No tolerance was applied. WY 32 stayed off throughout because it failed [Wave 2B parity](V090-WAVE2B-PLANE-HEAD-GDN-SINGLETON.md).

## Matched runs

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

## Interpreting the losses

Plane V2 alone reproduced the largest code and sampling drops. Code on passes two and three ran at 82.0 and 82.6 versus 98.0 and 103.0 all off. In `flash_graph.cpp`, V2 permits multi-lane plane selection where the regular verify path can share the weight unpack. Greedy verification can also probe child groups. Sampled rank 32 uses partition candidates, and shared thresholds bypass the unshared assembly scan in `plane_head.inc`. These paths add work when pruning saves little. The run did not count survivor lanes or isolate the cost of each path.

Wide GDN raises the journal capacity from 16 to 24. Short paths already benefit from deferred replay. Singleton GEMV also moves groups of five to eight off the small-batch path. The measurements do not establish a safe width threshold for either optimization.

Repeated prompts can train live SAM. Baseline prose rose from 38.0 to 105.1 across three passes. Even the equivalent default control moved sampled throughput from 92.57 to 66.01. The medians support withholding promotion, but cannot establish a causal speedup from a single flag or attribute the entire Wave 2B regression to one switch.

## Exactness

Each of the six speculative runs matched a fresh plain AR server on 18/18 greedy responses by SHA-256 of token-ID arrays and UTF-8 content. The plain reference used 256 experts and twelve hot slots per layer. Sampled HTTP hashes record replay only.

The original `wave2b_full_rows` requires Plane V2. With the switch off, its sparse-size assertion rejected the exhaustive fallback. The new `wave3b_exhaustive_full_rows` calls dense verify directly, preserving the original sparse-size and probability assertions in the Plane V2 test.

Run both ignored tests separately with the release server library built with `flash,flash-npu-device`, device prefill, the FastRPC runtime and DSP paths, `OXE_MODEL_QWEN4`, `OXE_NPU_STRICT=1` and `OXE_PREWARM=1`. Leave the three switches unset for the dense control and set only `OXE_PLANE_V2=1` for the sparse test. Both replay the same 4,096-token input and commit the same prefixes at widths 2, 4, 8 and 25. Compare prefill and all four SHA-256 groups across processes.

The receipt labels the new pair `dense` and `sparse`. Both used 256 experts and ten hot slots per layer. The original Wave 2B test binary also ran with Plane V2 alone (`gate1`) and all three flags (`gate2`), both with 256 experts and nine hot slots. All four processes produced identical hashes over the full 248,320 finite logits per row, including prefill and all 39 verification rows. Each sparse run matched exhaustive filtered probabilities on 39/39 rows at T=0.6, p=0.9 and ranks 8, 16, 32 and 64.

The ARM plane fixture passed 10,048 cases with zero false prunes or bit mismatches. The GDN replay fixture passed at 0 ULP through depth 24, including cancellation, restore and 1,000 partial commits.
