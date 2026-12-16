# Wave 2B on Snapdragon X Elite

Keep all four experiments opt-in. The combined changes did not clear the speed gate. The tests did not measure DRAM bandwidth.

Linux aarch64, X1E-80-100, 12 cores, 32 GiB, v73 HMX W8 device prefill, Qwen4-35B-A3B-UD-Q4_K_S with its original R4 sidecar mounted read-only. Both matched servers prewarmed 256 experts per layer with 10 FastRPC hot slots per layer. The [receipt](V090-WAVE2B-PLANE-HEAD-GDN-SINGLETON.json) includes binary hashes, raw runs and the earlier 4eb866d9 trial with nine hot slots.

| Three-pass median, tok/s unless marked | f8b0d76a | e4b475b6 |
|---|---:|---:|
| 4,096 input | 326.57 | 359.09 |
| 16,384 input | 334.53 | 323.09 |
| Prose | 71.78 | 81.31 |
| Code | 105.16 | 62.73 |
| Edit | 36.80 | 25.33 |
| Warm edit | 37.41 | 33.93 |
| Sampled prose | 88.12 | 69.83 |
| Peak RSS, GiB | 21.900 | 22.018 |

Use the release Flash and flash-npu-device build, one server per configuration, strict native MTP depth 3, context 17,408 and ubatch 2,048. The combined candidate sets `OXE_PLANE_V2=1`, `OXE_SINGLETON_GEMV=1` and `OXE_GDN_WIDE=1`. The 64-token WY policy is unchanged. The matched runs use the same request order, one eight-token warm-up and separate caches. RSS is process lifetime VmHWM. Both matched services had 0 B peak cgroup swap and 0.00% idle CPU. Idle CPU uses process ticks over ten seconds after three seconds at rest.

Prefill rates cover whole uncached integer prompts with eight generated tokens. Decode uses 96 tokens, including a repeated 828-token rename request with all prompt tokens cached on the second call. Other cases have zero prompt hits. Repeated inputs can train live SAM within each process. Sampled prose uses T=0.6, k=32, p=0.9 and seed 42.

## Gates

- All 18 timed greedy responses in each complete speculative run matched token IDs and UTF-8 hashes from a separate plain AR process with 253 resident experts per layer. A sampled hash is a replay observation only.
- The ARM plane fixture recorded no false prunes across 10,048 cases. Partition merges matched exhaustive results through k=64 and width 25. A shared threshold needs k exact witnesses for the same activations and rank. The sampler still applies its original filters and rejection rule. Bias, penalties, retained logits and unsupported ranks stay exhaustive.
- The baseline already replayed accepted rounded deltas through depth 16. The wider journal passed 0 ULP through depth 24 in linear/tree fixtures, including rewind, cancellation and restore. The 30-layer fixture measured 60 MiB fewer state reads per eligible pair against eager replay. This saving already applied to short paths on main.
- `OXE_GDN_WY_CHUNK=32` alone measured 370.94 tok/s at 4K and 326.51 tok/s at 16K. It lost at 16K. It has a separate state identity. The existing NEON fallback remains available and decode uses no new HMX work.

## Full-logit check

Run the ignored `wave2b_full_rows` test from the release server library with device support in fresh processes. Set the FastRPC runtime and DSP library locations, `OXE_MODEL_QWEN4`, `OXE_PREWARM=1`, `OXE_NPU_STRICT=1` and the three candidate switches. The test cycles IDs 42 through 297 to 4,096 tokens, resets and replays, then verifies widths 2, 4, 8 and 25 at ranks 8, 16, 32 and 64 respectively. All 39 rows gave exactly the same filtered probabilities as exhaustive scoring at T=0.6 and p=0.9. With WY capped at 64, the full 248,320-logit hashes also matched the same build with singleton dispatch and wide replay disabled.

**WY 32 failed cross-configuration parity.** Each cap replayed its own prefill exactly, but the prefill winner changed from 42 to 38039 at 32. All four verify hash groups changed. Matching short HTTP generations did not establish numerical equivalence. Keep 32 for isolated experiments only.
