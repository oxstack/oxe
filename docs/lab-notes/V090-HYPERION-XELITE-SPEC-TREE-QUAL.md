# Native MTP trees on Snapdragon X Elite

**Keep native MTP at its existing default.** On fully resident UD-Q4_K_S with stock device prefill, the original tree improved median Prose, Code and Warm Edit throughput by 18–23%. Cold Edit fell 18% and Sampled fell 27%. The resident cost experiment was slower than the original tree on all five stock decode medians. Neither cleared the speed gate. Three short passes per arm leave considerable timing uncertainty. The 4K request also precedes speculative decode, so its spread reflects prefill variability.

Sampled illustrates the cost. The original tree committed 285 tokens in 144 steps, compared with 174 steps at baseline. Mean draft time rose from 2.48 to 10.50 ms and verification rose from 57.97 to 94.78 ms per step. The cost threshold brought draft time down to 7.91 ms but left verification at 95.88 ms. On Prose the price threshold also cut useful branches, increasing steps from 83 to 143.

**Correctness depends on configuration.** With stock device placement, each speculative arm matched both plain references on 18/18 greedy and 3/3 fixed-seed outputs. In each device placement the existing `native_mtp_full_row_replay` test repeated 4K prefill, verified device activity, then compared all 248,320 logits bit for bit across 39 rows at widths 2, 4, 8 and 25. Both passed at 0 ULP, including discarded rows. This exercises dense versus checkpoint-replayed argmax verification. It does not compare every branch of a sampled tree or prove equality across different prefill graphs.

The reduced-placement experiment matched plain requests with MTP loaded. Starting without MTP changed the first 4K token and the Code, Cold Edit and Warm Edit hashes in that configuration. Under the 16 GiB Q3 limit, the default and original tree agreed on all 18 paired responses, but two pairs differed from all four plain controls on Code, Warm Edit and Sampled. The mismatches affected both main and the original tree. A fully lossless result for this configuration remains unverified.

**Resource checks.** All 46 server launches retained in the receipt and both replay tests had 0 B peak cgroup swap. We measured idle user plus system CPU ticks for three seconds after one second of settling. All UD launches and all tree runs recorded zero ticks (0.00% at 100 Hz). One resident Q3 default run recorded one tick (0.33% of one core). These readings cover isolated servers. Host swap was in use and the production service was outside the measurement. VmHWM includes mapped process pages and does not capture every device allocation.

## How to read the results

[Per-run timings, token hashes, width counts and pooled step costs](V090-HYPERION-XELITE-SPEC-TREE-QUAL.json) cover Qwen4-35B-A3B on a 32 GiB Snapdragon X Elite X1E-80-100 running Linux aarch64. The tables show median server tok/s. The 4K column measures all 4,096 input tokens, followed by one output token. Other speed columns measure 96-token decode. Changes use the displayed medians.

* A uses [main at d5cca613](https://github.com/oxstack/oxe/commit/d5cca6130529f9c53dc4fd59cc6d03fcb0a6df87) with native MTP at default depth three and timing enabled.
* B uses the same settings plus the original calibrated tree with `OXE_MTP_TREE=10` and `--spec-draft-n-max 5`.
* T uses the same requested width and depth with `OXE_MTP_TREE_RESIDENT=1` for resident pricing. The planner can select two or more rows when proposals exist. It expands a branch only if its estimated probability of being reached is at least twice the draft cost divided by one-row verification cost, clamped to 5–50%. It retains the existing quarter-of-best threshold and sibling caps. A selected greedy copy longer than the available draft depth takes the existing copy path.
* P starts with `--spec-type none`. R keeps native MTP loaded but sends `"speculative": false` on every request. The parity tables use R on UD to preserve device weight placement and P on Q3. No acceptance, target sampling, RNG or KV commit rules changed.

Each pass used a fresh release server with `flash,flash-npu-device`, read-only shards and sidecars, a private cache, one sequence, prewarming on and idle reprefill off. Server arguments included `--engine qwen4 --draft-model none --flash-threads 12 --flash-threads-batch 12 --ctx-size 5120 --ubatch-size 2048 --reasoning off`. A, B and T used `--spec-type mtp`. All runs used strict mode. The 27 GiB service limit dropped to 16 GiB for the partial-residency series. Every benchmark used `MemorySwapMax=0`.

UD used A B T / T B A / A B T followed by R and P (P then R on reduced placement). Both Q3 profiles used A B / B A / A B then P. The three resident Q3 tuning passes followed the original comparisons, so their deltas can include time drift. Partial residency keeps the original planner. Two further P runs checked repeatability there. Each Q3 configuration also ran R after those series. Q3 used CPU prefill throughout. Its 16 GiB series used an 8,610 MiB expert ceiling. Weighted allocation admitted at least 192 slots per layer, 86% overall. This is a service limit on a 32 GiB host.

UD used `--oxe-npu-prefill device`, strict NPU initialization, two malloc arenas and a 128 KiB trim threshold. Stock placement used 336 dense linears (1.87 GiB W8), HMX attention and MoE offload. The 32-token offload threshold leaves short prompts on CPU. Reported residency counts expert slots per layer across the host arena and RPC memory. The JSON records the hot subset separately.

**Secondary device experiment.** During initial memory pressure the stock placement did not reliably admit 256 experts. For a separate UD series, a lab build lowered `DEFAULT_WEIGHT_BUDGET` in `npu_prefill.rs` from 2,560 to 256 MiB, retaining 16 dense linears (0.25 GiB W8), HMX attention and MoE offload. A lab-only switch bypassed resident pricing for A, B and plain controls. The shipped source excludes both changes. When host headroom recovered, we repeated the full series with stock placement. Underfilled launches and earlier pilot runs with default decode threading are excluded.

The completion endpoint received integers 42 through 297 repeated 16 times, then the [five prompts from #272](V090-HYPERION-SPEC-TREE-BREAKTHROUGH.json) in order. Only Warm Edit reused KV, with 46 cached tokens. Sampled used temperature 0.6, seed 42, top-k 16, top-p 1 and min-p 0. All other requests used temperature zero. UD added a greedy replay of the Sampled prompt for a sixth greedy check, counting 4K. All requests ignored EOS for fixed length. Hashes use SHA-256 over the token ID array serialized with Python json.dumps defaults.

Accepted and committed fractions pool steps across passes. Committed includes the anchor, accepted excludes it. The first token comes from prefill and the last verified path can exceed the remaining output budget. Width counts include the anchor and any longer copy paths. With `OXE_MTP_TREE_TRACE=1`, draft time spans planning, history catch-up and proposal generation, including steps using only copies. Verify time spans target verification and path selection through the point immediately before commit. Both timings are mean milliseconds per step. These phase timings include host overhead.

The measurements used separate builds of the traced baseline and the candidate before the final opt-in switch. The reduced-placement series used one diagnostic binary for both. After introducing the switch, we checked [the final engine](https://github.com/oxstack/oxe/commit/6e893f817104edc33c8e2fd4b0d69eb26830eca0) in one additional stock A/B/T series. All three matched R on every request. Those runs (`xA5`, `xB5`, `xT5`) count toward resource checks only. The receipt identifies the executable per run and the two replay binaries (`gate` for stock, `replay` for reduced). No model shards or sidecars were rewritten.

## UD-Q4_K_S · 256/256 · stock device placement

| Arm | 4K | Prose | Code | Cold edit | Warm edit | Sampled |
|---|---:|---:|---:|---:|---:|---:|
| A | 186.75 | 30.99 | 38.84 | 49.45 | 47.88 | 26.57 |
| B | 202.12 | 37.96 | 45.80 | 40.38 | 58.65 | 19.36 |
| B vs A | +8.2% | +22.5% | +17.9% | -18.3% | +22.5% | -27.1% |
| T | 208.47 | 24.67 | 40.40 | 36.06 | 50.93 | 19.04 |
| T vs A | +11.6% | -20.4% | +4.0% | -27.1% | +6.4% | -28.3% |

| Arm | Request | Accepted/steps | Committed/steps | Draft ms | Verify ms |
|---|---|---:|---:|---:|---:|
| A | Prose | 169/118 | 287/118 | 5.235 | 72.544 |
| A | Code | 180/105 | 285/105 | 3.965 | 73.523 |
| A | Edit | 199/95 | 294/95 | 2.936 | 69.624 |
| A | Warm Edit | 210/80 | 290/80 | 5.956 | 77.418 |
| A | Sampled | 111/174 | 285/174 | 2.483 | 57.968 |
| B | Prose | 211/83 | 294/83 | 10.488 | 81.150 |
| B | Code | 210/75 | 285/75 | 5.811 | 76.978 |
| B | Edit | 228/72 | 300/72 | 8.051 | 100.633 |
| B | Warm Edit | 234/63 | 297/63 | 6.892 | 92.177 |
| B | Sampled | 141/144 | 285/144 | 10.499 | 94.775 |
| T | Prose | 146/143 | 289/143 | 5.812 | 72.022 |
| T | Code | 198/87 | 285/87 | 6.799 | 81.238 |
| T | Edit | 224/71 | 295/71 | 8.383 | 97.941 |
| T | Warm Edit | 233/62 | 295/62 | 6.832 | 78.850 |
| T | Sampled | 144/141 | 285/141 | 7.910 | 95.877 |

Greedy and seeded matches against plain decoding were A (18/18, 3/3), B (18/18, 3/3), T (18/18, 3/3).

Peak process VmHWM was 21.233 GiB.

## UD-Q4_K_S · 256/256 · reduced device placement

| Arm | 4K | Prose | Code | Cold edit | Warm edit | Sampled |
|---|---:|---:|---:|---:|---:|---:|
| A | 165.67 | 37.69 | 31.14 | 66.32 | 33.32 | 22.77 |
| B | 159.31 | 35.13 | 39.62 | 62.72 | 64.65 | 22.90 |
| B vs A | -3.8% | -6.8% | +27.2% | -5.4% | +94.0% | +0.6% |
| T | 164.93 | 28.22 | 36.54 | 85.50 | 60.94 | 23.08 |
| T vs A | -0.4% | -25.1% | +17.3% | +28.9% | +82.9% | +1.4% |

| Arm | Request | Accepted/steps | Committed/steps | Draft ms | Verify ms |
|---|---|---:|---:|---:|---:|
| A | Prose | 161/126 | 287/126 | 3.116 | 64.481 |
| A | Code | 168/117 | 285/117 | 3.019 | 78.571 |
| A | Edit | 254/69 | 323/69 | 3.081 | 74.785 |
| A | Warm Edit | 219/74 | 293/74 | 4.216 | 101.410 |
| A | Sampled | 112/173 | 285/173 | 3.355 | 70.503 |
| B | Prose | 210/84 | 294/84 | 8.520 | 95.607 |
| B | Code | 200/85 | 285/85 | 7.134 | 84.594 |
| B | Edit | 246/51 | 297/51 | 8.894 | 78.618 |
| B | Warm Edit | 231/58 | 289/58 | 9.196 | 93.553 |
| B | Sampled | 141/144 | 285/144 | 9.179 | 86.338 |
| T | Prose | 126/162 | 288/162 | 5.421 | 57.818 |
| T | Code | 196/89 | 285/89 | 9.754 | 83.759 |
| T | Edit | 264/42 | 306/42 | 4.056 | 73.390 |
| T | Warm Edit | 238/56 | 294/56 | 4.792 | 79.483 |
| T | Sampled | 144/141 | 285/141 | 6.975 | 82.509 |

Greedy and seeded matches against plain decoding were A (18/18, 3/3), B (18/18, 3/3), T (18/18, 3/3).

Peak process VmHWM was 19.628 GiB.

## Q3_K_XXS · 256/256 · CPU prefill

| Arm | 4K | Prose | Code | Cold edit | Warm edit | Sampled |
|---|---:|---:|---:|---:|---:|---:|
| A | 155.30 | 22.75 | 22.13 | 42.71 | 37.59 | 18.13 |
| B | 161.41 | 23.77 | 23.63 | 39.42 | 33.86 | 13.43 |
| B vs A | +3.9% | +4.5% | +6.8% | -7.7% | -9.9% | -25.9% |
| T | 160.86 | 21.20 | 25.21 | 40.50 | 43.50 | 14.81 |
| T vs A | +3.6% | -6.8% | +13.9% | -5.2% | +15.7% | -18.3% |

| Arm | Request | Accepted/steps | Committed/steps | Draft ms | Verify ms |
|---|---|---:|---:|---:|---:|
| A | Prose | 133/154 | 287/154 | 2.310 | 77.598 |
| A | Code | 162/125 | 287/125 | 2.529 | 98.032 |
| A | Edit | 245/59 | 304/59 | 2.121 | 110.502 |
| A | Warm Edit | 207/79 | 286/79 | 2.873 | 102.168 |
| A | Sampled | 99/189 | 288/189 | 2.818 | 85.934 |
| B | Prose | 198/96 | 294/96 | 6.192 | 121.260 |
| B | Code | 210/75 | 285/75 | 9.973 | 155.595 |
| B | Edit | 234/57 | 291/57 | 17.859 | 146.757 |
| B | Warm Edit | 228/57 | 285/57 | 12.096 | 126.297 |
| B | Sampled | 150/138 | 288/138 | 11.832 | 136.385 |
| T | Prose | 126/159 | 285/159 | 5.237 | 81.600 |
| T | Code | 204/81 | 285/81 | 8.104 | 132.683 |
| T | Edit | 242/68 | 310/68 | 7.994 | 111.810 |
| T | Warm Edit | 227/59 | 286/59 | 9.233 | 128.948 |
| T | Sampled | 87/201 | 288/201 | 4.791 | 93.765 |

Greedy and seeded matches against plain decoding were A (15/15, 3/3), B (15/15, 3/3), T (15/15, 3/3).

Peak process VmHWM was 14.254 GiB.

## Q3_K_XXS · 192 minimum · CPU prefill

| Arm | 4K | Prose | Code | Cold edit | Warm edit | Sampled |
|---|---:|---:|---:|---:|---:|---:|
| A | 152.72 | 8.02 | 11.46 | 18.78 | 22.25 | 12.10 |
| B | 144.48 | 8.61 | 10.43 | 19.65 | 18.51 | 8.62 |
| B vs A | -5.4% | +7.4% | -9.0% | +4.6% | -16.8% | -28.8% |

| Arm | Request | Accepted/steps | Committed/steps | Draft ms | Verify ms |
|---|---|---:|---:|---:|---:|
| A | Prose | 116/170 | 286/170 | 3.413 | 213.201 |
| A | Code | 169/118 | 287/118 | 3.915 | 215.870 |
| A | Edit | 235/66 | 301/66 | 4.506 | 240.349 |
| A | Warm Edit | 204/84 | 288/84 | 4.111 | 153.207 |
| A | Sampled | 104/184 | 288/184 | 2.513 | 128.493 |
| B | Prose | 198/96 | 294/96 | 8.010 | 344.967 |
| B | Code | 210/77 | 287/77 | 10.006 | 361.335 |
| B | Edit | 232/57 | 289/57 | 8.207 | 255.907 |
| B | Warm Edit | 230/59 | 289/59 | 11.952 | 236.215 |
| B | Sampled | 148/140 | 288/140 | 9.072 | 233.578 |

Greedy and seeded matches against plain decoding were A (11/15, 1/3), B (11/15, 1/3).

Peak process VmHWM was 12.200 GiB.
