# V011-WAVE5-SNAPDRAGON-BREAKTHROUGH-MEGA-1

Snapdragon X Elite, 12 cores, 32 GiB, Hexagon v73 and Adreno X1-85, Linux AArch64. These are short diagnostic runs, with 32 generated tokens per request. They do not establish sustained throughput.

## Strict checks

[Initial visit receipts](V011-WAVE5-SNAPDRAGON-BREAKTHROUGH-MEGA-1.csv) compare `0a630d03` with `8e936684`. [Follow-up receipts](V011-WAVE5-SNAPDRAGON-BREAKTHROUGH-MEGA-1-FINAL.csv) compare `b2b4c7c6` with `261fa0b4`. Each pair compares plain against speculative decoding at the same width, mode and placement. The audit hashes the committed FP32 vocabulary rows. The ID hash covers the JSON list of generated IDs. All comparisons also used the IDs directly.

* Qwen4 passed all 100 original-workload pairs (3,200/3,200 IDs), plus four JSON pairs, for 104/104 and 3,328/3,328. This includes twenty cold 4K pairs. The Wave 4 11/11 mismatch did not recur. Every initial Qwen4 4K visit returned the original `3143079a` audit prefix.
* MiniCPM5 passed 99/100 original-workload pairs (3,174/3,200 IDs). In visit 37, 12/12, the first differing token was number three, 6011 plain vs 328 DSpark. Only six positions matched. The plain digest began `25cbe8a5`, DSpark `3c5a0184`. Four additional JSON pairs and five fresh 12/12 4K repeats passed. The mismatched visit is retained in the rates and counts.
* A separate 20-cycle MiniCPM5 11/11 stress test on the merged build passed 99/100 pairs (3,173/3,200 IDs). In zero-based iteration 12 the plain 4K output changed at token three to 17730, digest `838ccfd6`. DSpark returned the usual 6011 and `25cbe8a5`. Both adjacent iterations matched. Neither failing service reported an MoE CPU retry or NPU error. Plain decoding can also diverge. The evidence does not identify the cause.
* A separate 20-cycle 11/11 run with `OXE_DUAL_MICROBATCH=0` passed 100/100 MiniCPM5 pairs and 3,200/3,200 IDs. The 4K digest changed to `d8efd4de`. Prefill and decode averaged 742.61 and 60.16 tok/s compared with 763.82 and 60.57 under the default schedule. This is a separate arithmetic schedule. The runs were sequential without reverse visits and do not prove the cause of the intermittent error.

## Method

Offline locked release builds of the server with `flash-npu-device`. Device prefill required, native experts, 8192 context, 2048 microbatch, mask 1021, echo and idle reprefill disabled. Disable workspace SAM, DSpark SAM and SAM tree merging. Enable the triple audit. MiniCPM5-15B-A2.5B Q4_K_M used DSpark depth seven. Qwen4-35B-A3B UD-Q4_K_S used native MTP depth three and a 15360 MiB expert ceiling. Wait for prewarm. The CPU order was `4,8,1,5,9,2,6,10,3,7,11,0`, truncated to each team. Qwen4 used the larger pool and verified on the decode team unless marked batch. The first number is prefill width.

Use the [five prompts](V011-SILICON-SNAPDRAGON-1.md#physical-sweep-protocol) with the source frozen at `ad2f11b2`. Temperature zero, repeat penalty one, ignore EOS. Only the edit pair permits cache reuse. Full visits add `Return only JSON with keys a and b and values 7 and 5.` followed by a newline before the 4K workload. Each visit runs plain then strict speculative, with fast and turbo following on full visits. The response mode was checked. An excluded startup pilot caught a missing turbo alias, so measured requests used explicit `oxe_mode`. Raw completion timing with EOS ignored is unsuitable for scoring JSON compliance.

Arms ran outbound then in reverse order. Each arm launched a fresh service. Values are two-visit arithmetic means in tok/s. Only the first numeric column is prefill. Rates include the first generated token. A numeric suffix gives the spin limit, using the expert and fused barriers for Qwen4 and short scheduler phases for MiniCPM5. Defaults were 2048 and 16384 respectively. The default and explicit 2048 Qwen4 settings duplicate the same policy. The device poll limit was 4096. Forge rows enable `OXE_FORGE_KERNELS=on`. No per-kernel attribution was collected. Service memory figures repeat on each request. Read bytes cover the server process for the whole request.

## Qwen4

| Arm | 4K prefill | After 4K | Prose | Rust | Cold edit | Warm edit | JSON |
|---|---:|---:|---:|---:|---:|---:|---:|
| main 12/12 | 283.49 | 28.54 | 31.76 | 28.43 | 29.18 | 26.10 | — |
| 11/11 | 278.81 | 31.40 | 28.07 | 31.09 | 25.01 | 37.30 | 29.66 |
| 10/8 | 330.46 | 33.94 | 30.25 | 35.88 | 35.98 | 28.27 | — |
| 10/9 | 335.15 | 27.73 | 30.29 | 40.49 | 33.22 | 36.05 | — |
| 10/10 | 334.41 | 26.19 | 32.18 | 35.04 | 34.85 | 25.99 | — |
| 10/11 | 285.63 | 28.06 | 25.72 | 21.35 | 25.88 | 30.44 | — |
| 12/12 | 243.04 | 31.24 | 20.95 | 33.35 | 22.52 | 31.15 | — |
| 10/11 64 | 285.65 | 30.57 | 29.49 | 32.91 | 27.92 | 36.20 | — |
| 10/11 512 | 294.78 | 27.14 | 28.39 | 39.63 | 30.09 | 36.24 | — |
| 10/11 2048 | 287.24 | 29.83 | 29.87 | 27.98 | 33.43 | 32.96 | — |
| 11/11 Forge | 281.95 | 31.71 | 15.17 | 16.95 | 31.75 | 34.16 | 36.26 |

### Modes at 11/11

| Arm | 4K prefill | After 4K | Prose | Rust | Cold edit | Warm edit | JSON |
|---|---:|---:|---:|---:|---:|---:|---:|
| strict | 278.81 | 31.40 | 28.07 | 31.09 | 25.01 | 37.30 | 29.66 |
| fast | 285.01 | 30.57 | 13.90 | 42.68 | 28.69 | 34.27 | 35.31 |
| turbo | 279.54 | 46.79 | 31.07 | 44.53 | 40.48 | 40.68 | 34.00 |
| strict Forge | 281.95 | 31.71 | 15.17 | 16.95 | 31.75 | 34.16 | 36.26 |
| fast Forge | 279.92 | 36.74 | 20.64 | 28.57 | 22.07 | 34.97 | 29.65 |
| turbo Forge | 274.11 | 46.22 | 21.81 | 41.21 | 34.64 | 47.98 | 29.39 |

### Qwen4 cold 4K probes

These probes ran one speculative request per fresh service. Both I/O arms pinned one worker to CPU 0 through the same explicit I/O override. The first two rows also differ in team size. See the matched ISB comparison below.

| Team and setting | First prefill / decode | Return prefill / decode |
|---|---:|---:|
| 10/11, verify 10 | 199.00 / 24.15 | 206.61 / 20.23 |
| 11/11, ISB | 193.65 / 24.90 | 189.93 / 15.13 |
| 11/11, I/O idle spins 0 | 200.29 / 21.32 | 206.54 / 25.13 |
| 11/11, I/O idle spins 20000 | 212.15 / 23.69 | 206.22 / 13.35 |

## MiniCPM5

| Arm | 4K prefill | After 4K | Prose | Rust | Cold edit | Warm edit | JSON |
|---|---:|---:|---:|---:|---:|---:|---:|
| main 12/12 | 739.06 | 56.98 | 48.34 | 57.98 | 47.14 | 57.98 | — |
| 11/11 | 700.97 | 72.09 | 56.99 | 87.38 | 65.21 | 83.00 | 74.64 |
| 10/8 | 799.37 | 35.56 | 59.65 | 84.86 | 47.99 | 74.86 | — |
| 10/9 | 774.54 | 54.63 | 56.99 | 90.96 | 61.81 | 64.09 | — |
| 10/10 | 779.81 | 44.25 | 60.52 | 79.46 | 59.05 | 53.10 | — |
| 10/11 | 808.52 | 35.53 | 59.04 | 89.17 | 47.54 | 77.62 | — |
| 12/12 | 748.84 | 49.23 | 41.26 | 56.14 | 58.28 | 66.65 | — |
| 10/11 64 | 768.60 | 30.25 | 54.94 | 80.30 | 56.64 | 58.22 | — |
| 10/11 512 | 752.53 | 60.89 | 51.76 | 51.91 | 53.94 | 38.91 | — |
| 10/11 2048 | 769.59 | 62.55 | 44.23 | 63.04 | 53.18 | 46.06 | — |
| 11/11 Forge | 797.58 | 67.82 | 59.02 | 81.30 | 64.82 | 79.23 | 87.68 |

### Modes at 11/11

| Arm | 4K prefill | After 4K | Prose | Rust | Cold edit | Warm edit | JSON |
|---|---:|---:|---:|---:|---:|---:|---:|
| strict | 700.97 | 72.09 | 56.99 | 87.38 | 65.21 | 83.00 | 74.64 |
| fast | 809.25 | 67.40 | 51.22 | 76.49 | 69.01 | 82.25 | 89.13 |
| turbo | 803.39 | 72.06 | 82.53 | 132.81 | 76.62 | 99.56 | 81.19 |
| strict Forge | 797.58 | 67.82 | 59.02 | 81.30 | 64.82 | 79.23 | 87.68 |
| fast Forge | 769.19 | 54.85 | 62.45 | 90.88 | 60.76 | 79.67 | 99.41 |
| turbo Forge | 694.37 | 74.38 | 50.72 | 37.84 | 51.98 | 84.08 | 60.52 |

## Follow-up ABBA on merged sources

| Model and team | 4K prefill | After 4K | Prose | Rust | Cold edit | Warm edit |
|---|---:|---:|---:|---:|---:|---:|
| Qwen4 main 12/12 | 288.13 | 28.30 | 24.23 | 24.79 | 30.60 | 34.44 |
| Qwen4 10/8 | 335.69 | 30.24 | 31.73 | 42.74 | 31.40 | 36.96 |
| MiniCPM5 main 12/12 | 782.37 | 66.38 | 53.99 | 80.90 | 51.52 | 79.67 |
| MiniCPM5 11/11 Forge | 747.10 | 48.00 | 39.51 | 65.07 | 57.19 | 62.36 |
| MiniCPM5 8/8 | 827.18 | 55.05 | 47.85 | 80.72 | 60.45 | 76.13 |
| MiniCPM5 main 8/8 | 808.89 | 45.57 | 60.81 | 85.10 | 64.85 | 86.37 |

The MiniCPM5 eight-worker split restored the narrow `0c4d41b4` digest. Its prefill rate beat the eight-worker control by 2.26%. Prose and warm edits lost. For Qwen4, 10/8 gained 16.5% on prefill and 6.8% on post-4K decode against the updated 12/12 control. The earlier comparison had a prose loss. Mode inversions remain on both models, including Qwen4 fast prose and MiniCPM5 fast Rust. Forge also lost individual workloads. No global mode, spin or Forge promotion follows.

Matched cold Qwen4 11/11 YIELD, ISB, ISB, YIELD measured 194.40/14.51, 216.99/25.70, 202.92/13.64 and 202.59/24.18 prefill/decode. The direction reversed between visits. Keep YIELD.

Separate 128-token chat checks with thinking disabled used MiniCPM5 11/11 and Qwen4 10/8. All six model/mode combinations described blue-light scattering, returned a Rust square function with `x * x`, and emitted exactly the requested JSON object with a=7 and b=5. This small sample does not establish general quality.

## Audit findings

* Partial dispatch rebuilt topology from sysfs on each call. Pool construction now caches the prefix barriers. The outer join orders reuse, and participants sample the previous phase sense before entering a new job. The odd-phase regression test exercises 10 and 11 lanes. The scheduler counts actual L2 membership and the fused barrier divides strided workers into 4/3/3 and 4/4/3. Neither requires equal cluster sizes.
* The generation barrier publishes with sequential consistency and rechecks after waiter registration. A sleeping participant is needed to finish the next generation. Forced wrap and parking passed. Wave collection waits for the FIFO result under the mutex, unpacks disjoint tiles and rendezvouses before bank reuse. The relaxed readiness count is a work-stealing hint. The 64-spin wait is specific to device collection. The scheduler short-phase Linux default was already 16384.
* Device wait errors already latched failure on the backend error path. A failed launch, wait or unpack could still lead to CPU recomputation. Workers finish collectively, then the server rejects the affected pass and latches the device failure. Qwen4 audit logs expose cumulative retry, wait and unpack counts. No such failure was seen in the measured candidate services. These safeguards do not prove the earlier incident came from a fallback.
* The hardware placement percentage selects different arithmetic. Prompt width and verification width participate in state identity. The experiments did not vary the MoE percentage. Cold expert polling now yields after spinning. The dispatch, polling and placement changes were tested together, so the measured recovery cannot be attributed to one of them.

## Default decision

The actual Qwen4 X Elite default in main is 8/8. The final comparison used the same strided CPU order at this width. Follow-up visits 19–22 ran 8/8, 10/8, 10/8, 8/8.

| Model and team | 4K prefill | After 4K | Prose | Rust | Cold edit | Warm edit |
|---|---:|---:|---:|---:|---:|---:|
| Qwen4 main 8/8 | 337.94 | 31.25 | 35.66 | 43.28 | 36.48 | 39.71 |
| Qwen4 10/8 | 327.43 | 34.16 | 31.10 | 36.59 | 26.26 | 37.19 |

Keep 8/8 on X Elite. The 10/8 team gained 9.3% after 4K but lost 3.1% on prefill and regressed all short workloads. Its prompt uses the wide expert split and produced a different digest than 8/8 (`3143079a` vs `26f7d08f`). To reproduce 10/8, set `OXE_QWEN4_VERIFY_DECODE_TEAM=1` with `--threads 8 --threads-batch 10 --oxe-cpus 4,8,1,5,9,2,6,10,3,7`. All twenty additional Qwen4 candidate pairs across the two merged-source comparisons passed. The X Plus policy selects eight on the full eight-core X1P42100 device-tree match. Previously the generic fallback selected six. This is a requested change with synthetic topology coverage only. No X Plus hardware was tested here.

## Operational receipts and verification

Each benchmark service used `OXN_ATTENDED=1`, `MemoryMax=26G` (27917287424 bytes), `MemorySwapMax=0`, `SendSIGKILL=no` and graceful shutdown. Two seconds after each service, reserved CMA available pages equaled the starting value. All 79 service records showed **506640 → 506640 pages, 0 pages lost, 0 B peak cgroup swap**. The largest service charge was 22552883200 bytes. System-wide swap was already in use before the experiment. This check covers only the service cgroups. The CSV files cover 53 initial and 22 follow-up timed services, including the interrupted MiniCPM5 visit. Remaining services are listed below.

| Service | Peak bytes | Swap peak bytes | CMA pages before / after |
|---|---:|---:|---:|
| Live Hexagon queue tests | 23040000 | 0 | 506640 / 506640 |
| Excluded alias pilot | 13016375296 | 0 | 506640 / 506640 |
| MiniCPM5 chat | 10710384640 | 0 | 506640 / 506640 |
| Qwen4 chat | 19861442560 | 0 | 506640 / 506640 |

Both live Hexagon tests passed, covering queue headroom and column-major MoE capability. The Linux scheduler suite passed 60 tests. Eleven Adreno tests passed. The expert barrier wrap test, emulated failure latch test, server placement and mode tests, environment documentation and scrubbing tests, record-step test, formatting, default Clippy and device-feature server Clippy passed. Cargo used offline, locked resolution throughout. The tree scan found no SDK material or secrets.

The later merge with `cc95167a` and the review correction to normalized pruned routes have no physical timing claims here. Normalized routers divide by the surviving sum. The added test drops 36% of the mass and checks the full target sum after scaling. Square-root rescaling is confined to unnormalized high-fanout routes that actually lost mass. Both targeted pruning tests passed.
