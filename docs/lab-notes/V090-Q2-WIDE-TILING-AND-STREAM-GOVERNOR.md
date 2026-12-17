# v0.9.0 preview — wide Q2 and streaming expert predictions

**Keep both defaults unchanged.** On a 12-core Snapdragon X Elite X1E-80-100 running Linux AArch64, fixed-width dispatch sped up the isolated wide dots. Resident Q3_K_XXS edit prefill improved in all three pairs, but total request time rose in two. Restricting expert predictions reduced storage reads in every constrained pair while slowing sampled decode in every pair.

[Raw timings, traffic, resource counters and fingerprints](V090-Q2-WIDE-TILING-AND-STREAM-GOVERNOR.json) accompany this experiment on [ee3ca0e9](https://github.com/oxstack/oxe/commit/ee3ca0e98d48b177df502186f2e717bb47c31e7e). The host had 32 GiB installed. Each fresh server ran with a 16 or 32 GiB cgroup limit and MemorySwapMax=0. Model directories were read-only. The Q3_K_XXS first shard used the existing R4 sidecar and IQ4_NL n-gram shard as in [#264](https://github.com/oxstack/oxe/pull/264). UD-Q4_K_S used its own first shard and sidecar.

## Fixed-width dispatch

The grouped kernel already tiles at eight. The experiment exposes each tile width to GCC for Q2_K and calls the matching Q2_0 assembly entry. Each tile begins at the same weight address and advances only activation and output pointers. The 10.20% CPU sample share in #264 includes prefill. It gives no breakdown by width or request stage.

The isolated harness used the Q2 functions from flash_graph.cpp, linked oxe_q2_0.S, GCC 16 with -O3 and the graph's Oryon CPU flags, pinned to CPU 8. Both formats matched fg_q2_grouped at **0 ULP** on all 64 output rows per lane for every T from 1 to 25 at K=512 and 2048. Inputs used deterministic packed bytes, finite scales and recomputed Q8_K block sums. Each timing sample averaged 100 calls with warm buffers, K=2048. Ratios divide median grouped time by median tiled time in A/B/B/A/A/B order.

The first two columns of results use the checked-in compile-time option. The last two show the private switch build used for live testing. Both passed the direct bit comparison.

| T | Q2_K | Q2_0 | Private Q2_K | Private Q2_0 |
|---:|---:|---:|---:|---:|
| 9 | 1.57× | 1.13× | 1.70× | 1.14× |
| 12 | 1.53× | 1.08× | 1.64× | 1.08× |
| 16 | 1.47× | 1.05× | 1.63× | 1.06× |
| 25 | 1.48× | 1.08× | 1.64× | 1.09× |

To exercise the lab path, build with `CXXFLAGS=-DFG_Q2_WIDE cargo build --locked --release -p server --features flash --bin oxe-server`. The live comparison used one private release executable with process-start switches for the two experiments. The checked-in build uses a compile-time option for wide tiles only.

## Which reads were wasted?

Qwen4Engine::verify_cap combines graph capacity with Qwen4Experts::speculative_cap. Partial residency normally applies a cold-byte estimate. The T2B_BENCH override in #264 takes the per-token cap path. Here an expert ceiling of 3380 MiB kept the ordinary policy active and yielded the same 76/256 minimum. The runs use a shorter schedule than #264, so compare arms within this experiment.

The shutdown counters track predicted next-layer slots, including predictions left unused on shutdown. They cannot attribute those bytes to rejected draft tokens. The private streaming candidate left MTP depth, tree selection and acceptance alone. To reproduce it, extend the local backoff condition in SpecPrefetcher just before budget_for_layer to `self.backoff_countdown > 0 || np.n < EXPERTS`. This keeps confidence ≥2 transitions and suppresses the three weaker fallback sources for partial pools. Full pools retain their existing policy.

| Median per 16 GiB server | Control | High confidence |
|---|---:|---:|
| Logical speculative GB | 3.596 | 1.737 |
| Logical wasted GB | 3.068 | 1.484 |
| Logical demand GB | 346.74 | 350.64 |
| Process storage GB during code | 7.249 | 7.084 |
| Process storage GB across requests | 32.756 | 30.830 |

Logical waste fell 51.6%. The proportion wasted stayed near 85% in both arms. Process read_bytes fell 2.3% for code and 5.9% across requests. These counters exclude startup and include all process storage reads during the requests. Code decode improved in every pair. Warm edit and sampled decode lost throughput at the median, and the second pair took 64.97 s against 61.69 s for control. The streaming policy remains a lab result.

## Live comparisons

Each cell gives control → candidate medians from three fresh servers per arm, ordered A/B/B/A/A/B in each group. Only the constrained group tested prediction gating. Both resident groups tested wide tiles alone. Rates are tok/s. Edit prefill covers the full 828-token prompt. Seconds sum client request times including the prime, excluding startup, tokenization setup and idle sampling. Peak process VmHWM is the maximum in GiB.

| Model and slots | Edit prefill | Prose decode | Code decode | Edit decode | Warm decode | Sample decode | Seconds | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Q3_K_XXS 76 | 79.95 → 85.72 | 10.19 → 9.90 | 8.38 → 10.74 | 11.54 → 10.34 | 20.86 → 17.22 | 7.87 → 7.42 | 61.69 → 60.84 | 6.81 → 6.83 |
| Q3_K_XXS 256 | 182.31 → 199.03 | 30.69 → 31.31 | 39.02 → 37.21 | 44.93 → 37.70 | 54.96 → 49.32 | 31.95 → 32.13 | 18.64 → 19.48 | 13.27 → 13.26 |
| UD-Q4_K_S 256 | 216.44 → 172.13 | 39.94 → 39.96 | 47.24 → 48.57 | 58.95 → 55.46 | 79.26 → 93.83 | 40.70 → 42.27 | 16.47 → 15.84 | 21.96 → 21.93 |

Use CPU prefill, context 4608, ubatch 512, alias lab, Qwen4, MTP draft 3, reasoning off and no idle reprefill. Set OXE_PREWARM, OXE_BATCH_MAX_SEQS and OXE_DSPARK_SAM to 1. Set OXE_QWEN4_EXPERT_LIMIT_MIB only for constrained runs. Wait six seconds after health readiness. Run [mtp_replay.py](../../tools/lab/snapdragon/mtp_replay.py) with `--short --passes 1` in one session. The eight-token prime precedes prose, code, cold edit, warm edit and sampled prose at 96 output tokens each. Only warm edit reused KV. Sampling used temperature 0.6, top-k 32, top-p 0.9 and seed 42. Other cases were greedy.

All 18 servers recorded 0 B VmSwap and cgroup swap peak, and 0.00% idle CPU over five seconds after a two-second pause. Shutdown used SIGTERM. Every strict token-ID and UTF-8 digest matched for the same case and model, including across Q3 residency levels. This checks the specified seed and schedule only.

## Full-row replay

All five Q3_K_XXS processes matched on **39/39 rows at 0 ULP**. The JSON keys rrow and srow denote resident and constrained controls (A) and wide tiles (B). The sgrow run used the prediction gate alone at 76 slots. All five had identical prefill and compact-state fingerprints.

The private CPU test used [native_mtp_full_row_replay](../../crates/server/src/tests_qwen4_strict_gate.rs) with the device set to None and the NPU-call assertion removed. It prefills 4096 tokens twice with a reset between passes. At widths 2, 4, 8 and 25 it compares all 248,320 finite FP32 logits per row to argmax replay after a partial commit and restore. It includes the discarded lane and checks filtered sampling distributions. Cross-process comparisons use SHA-256 of each window's row hashes. The live UD check covers generated outputs only.
