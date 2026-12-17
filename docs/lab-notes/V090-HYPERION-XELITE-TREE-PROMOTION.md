# H7B · Resident Qwen4 native MTP on Snapdragon X Elite

**Keep calibrated trees opt-in.** Neither configuration cleared the speed gate on both models. At depth five, UD Code and Warm Edit gained 28% and 62%, but Prose fell 13%. Q3 gained on four decode workloads and lost 6.4% on Cold Edit. Depth four lost 4% on UD Code and 25% on Q3 Warm Edit. Both candidates passed the token checks.

[Per-run rates, hashes, phase times, widths and resources](V090-HYPERION-XELITE-TREE-PROMOTION.json) cover Linux aarch64 on Yoga, a 32 GiB X1E-80-100 with 12 decode and batch threads. Values are three-run median server tok/s. Compare each candidate with its own interleaved baseline. The UD Prose baseline moved from 42.56 to 24.19 tok/s between series. These short passes leave substantial timing uncertainty. The 4K request finishes before speculative decode can affect it.

* A used the default depth-three chain with `OXE_MTP_TREE=0`.
* B used `OXE_MTP_TREE=10 --spec-draft-n-max 5`.
* C used `OXE_MTP_TREE=6 --spec-draft-n-max 4`.

## UD-Q4_K_S · 256/256 · stock device prefill

| Workload | A | B | B change | Fresh A | C | C change |
|---|---:|---:|---:|---:|---:|---:|
| 4K prefill | 196.68 | 195.72 | -0.5% | 194.10 | 202.59 | +4.4% |
| Prose | 42.56 | 36.98 | -13.1% | 24.19 | 35.44 | +46.5% |
| Code | 35.82 | 46.02 | +28.4% | 39.07 | 37.50 | -4.0% |
| Cold Edit | 41.48 | 48.21 | +16.2% | 36.10 | 34.19 | -5.3% |
| Warm Edit | 37.00 | 59.98 | +62.1% | 40.73 | 43.25 | +6.2% |
| Sampled | 18.84 | 22.30 | +18.4% | 21.69 | 22.95 | +5.8% |

## GSQ-RCO Q3_K_XXS · 256/256 · CPU prefill

| Workload | A | B | B change | Fresh A | C | C change |
|---|---:|---:|---:|---:|---:|---:|
| 4K prefill | 151.60 | 147.30 | -2.8% | 143.89 | 146.84 | +2.0% |
| Prose | 22.15 | 23.33 | +5.3% | 21.25 | 19.34 | -9.0% |
| Code | 25.99 | 27.09 | +4.2% | 24.23 | 26.43 | +9.1% |
| Cold Edit | 40.94 | 38.32 | -6.4% | 39.83 | 41.63 | +4.5% |
| Warm Edit | 35.53 | 40.72 | +14.6% | 33.90 | 25.40 | -25.1% |
| Sampled | 18.41 | 18.52 | +0.6% | 18.54 | 20.29 | +9.5% |

## What changed

Linux AArch64 now skips calibrated expansion on partial residency, sampled paths and relaxed requests. A copy selected by the existing race or prompt lookup with at least two proposed tokens takes precedence. The fallback MTP chain uses at most three levels. CPU trees already use batched `mtp_step_batch_topk` for competing branches. No new drafting kernel or target acceptance rule was required.

The planner allows up to four additional rows above six, budgeting 40 ms divided by the estimated cost of adding a seventh chain row. This heuristic uses the live verify model. Packing then scores expected tokens against measured draft time plus predicted verification time. The [previous qualification](V090-HYPERION-XELITE-SPEC-TREE-QUAL.md) used a width limit of ten but its Q3 tree actually verified six rows throughout. Lowering the ceiling alone has little leverage there.

B recorded calibrated hits or misses on 52 of 71 UD Cold Edit steps and 36 of 51 Q3 Cold Edit steps. On Q3, pooled mean verification rose from 86.1 to 133.7 ms per step and draft time rose from 2.6 to 4.2 ms. The step reduction did not cover that cost. Neither candidate recorded a calibrated top-1 observation on any Sampled step.

## Protocol and correctness

The release build used `flash,flash-npu-device` on Wave 11A `bcbffcd5` with the H7B patch before rebasing onto `3ff787e4`. The rebase retained #278's earlier trace start and optional resident pricing. Pricing was unset. Each series launched fresh servers in A B B A A B or A C C A A C order with private caches, prewarming, one sequence and idle reprefill disabled. All ran strict Qwen4-35B-A3B with context 5,120 and ubatch 2,048. UD used 336 dense W8 linears, HMX attention and MoE offload, two malloc arenas and a 128 KiB trim threshold. Two underfilled UD launches and a Q3 pilot during compilation were excluded.

Each /completion pass used [#278's prompts](V090-HYPERION-XELITE-SPEC-TREE-QUAL.json) in order, starting with IDs 42 through 297 repeated 16 times and one output token. The five decode rows generated 96 tokens each, ignoring EOS. Only Warm Edit reused KV (46 tokens). Sampled used temperature 0.6, seed 42, top-k 16, top-p 1 and min-p 0. All other requests used temperature zero. UD repeated Sampled greedily as an additional correctness control.

For each candidate and each corresponding baseline, SHA-256 of the returned token IDs matched plain decoding on **18/18 greedy and 3/3 seeded** UD requests and **15/15 greedy and 3/3 seeded** Q3 requests. One plain reference per model followed the first series. UD kept MTP loaded and set `speculative=false` to preserve placement. Q3 used `--spec-type none`.

On stock UD, `native_mtp_full_row_replay` repeated device prefill and matched dense verification against checkpoint-replayed argmax rows at **0 ULP across 39/39 rows**, all 248,320 logits per row, widths 2, 4, 8 and 25. This is a verifier replay check. The request checks compare token IDs, without a full-logit comparison of every proposed branch.

All 26 timed and plain servers used read-only model directories, a 27 GiB limit and `MemorySwapMax=0`. All completed prewarming at 256/256 and recorded 0 B peak cgroup swap and 0.00% idle CPU over three seconds after a one-second settling period. Peak process VmHWM was 21.27 GiB on UD and 14.24 GiB on Q3. Replay also recorded 0 B peak cgroup swap. Host swap was in use. These figures cover isolated servers and exclude the production service.

After rebasing, a fresh release build repeated B once per model. All seven UD and six Q3 outputs matched the original plain references. These two checks are separate from the medians. The receipt records both executable hashes.
