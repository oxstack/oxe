# V011-YEAR4-SNAPDRAGON-3ENGINE-SOC-MEGA-1

Preview on Snapdragon X Elite, 12 Oryon cores, 32 GiB, Linux aarch64. Starting points were Wave 5 `e8d14f46` and Year 2 `f63c57fb`. No release or default accelerator promotion is justified by these tests.

## Correctness and placement

Wave 5 observed the third-token change on either side of the plain versus DSpark comparison. The separate single-microbatch run changed the arithmetic schedule and digest. A matching run cannot by itself identify the source of an intermittent mismatch.

* Qwen4 checks the MoE retry latch after verification and before consuming verified lanes. The lead worker invalidates the session weight cache on failure after all unpack workers join. CPU recovery still completes collectively.
* The server reserves both compute teams for helper placement. Helpers share a spare lane when needed. If the inherited mask contains no spare, Linux schedules them within that mask. A full-width team can still contend with helpers.
* MiniCPM5 retains at least 12 routes in fast mode and 11 in turbo, with relaxation caps of 0.5 and 1.1 respectively. A fixed replay target may raise the floor further. Both modes use a six-token live SAM match. The normalized route mass test and cached barriers remain in place.
* The shadow probe requires an empty token cache. Mixed row-major weights use one row per block.

## Measurement protocol

Run one visit with `tools/bench/snapdragon_scope.sh COMMAND [ARGS...]`. The wrapper sets attended mode, a 26 GiB limit and zero swap allowance. It checks peak scope swap, reserved CMA availability, balanced page allocation and release, and failed allocations. The CMA pool is global. A CPU timing pilot using the movable-page-sensitive CmaFree reading changed from 2,176 to 132 KiB during compilation and was excluded. The host had pre-existing swap usage.

## ARM64 projections

The release `fitq` test `fq35_verify_shapes` passed all 11 shapes at each M from 1 through 16. It forces SDOT and checks output bits against scalar tile decoding and the fallback counter after each projection. Result was 176/176 with zero scalar fallbacks, 506,640 CMA pages before and after, no CMA allocations or failures and 0 B peak scope swap.

The `fq35_abba` example compares hot 2048 by 2048 synthetic packed projections on CPU 4. A is the native multi-lane K-quant kernel and B is Fq3p5 SDOT. One warmup ABBA precedes ten timed ABBA cycles. Each rate uses packed weight bytes divided by the median of 20 times. The ratio is A time divided by B time. These are effective decimal GB/s. They exclude packing and activation preparation and do not measure DRAM traffic or whole-model speed.

## Image work

Klein retains the concatenated stream, attention and gated MLP buffers for compatible steps within a request. The final image normalization overwrites the dead attention prefix. Prompt clearing releases the scratch and packed model transfer omits it. The existing text projection cache remains request-local. Other projections and returned outputs still allocate. No claim of zero step allocations, cross-edit encoder reuse or chained device projections is made.

## Hot projection results

| A | M | A GB/s | Fq3p5 GB/s | Fq3p5 speed ratio |
|---|---:|---:|---:|---:|
| Q4_K | 1 | 26.95 | 8.87 | 0.423 |
| Q4_K | 4 | 18.13 | 6.19 | 0.439 |
| Q4_K | 8 | 10.01 | 4.50 | 0.578 |
| Q4_K | 16 | 4.91 | 2.97 | 0.777 |
| Q6_K | 1 | 26.12 | 8.79 | 0.631 |
| Q6_K | 4 | 21.56 | 6.19 | 0.538 |
| Q6_K | 8 | 14.35 | 4.50 | 0.588 |
| Q6_K | 16 | 8.12 | 2.97 | 0.686 |

All eight ratios were below one. Keep Fq3p5 opt-in. The scope recorded 506,640 available pages at entry and exit, no CMA allocations or failures and 0 B peak swap. Timings are within-process ABBA with prepared operands.

## Calibration

This host exposed no CPU cache sizes through sysfs. With no reported size, the recognized X Elite device tree now permits a conservative 48 MiB sizing input to the existing fourfold rotation. The first physical MiniCPM5 calibration with this budget rejected every candidate. Four-row calibration used a different reduction order from the per-row GEMV reference. The revised path uses the routed four-row kernel with GEMV accumulation order and a separate profile version. The finite bitwise gate stays in place.

The isolated, uncached MiniCPM5 Q4_K_M calibration selected six decode cores, eight prefill cores, a 16-lane verify cap and Q4_K Forge off. It recorded 506,640 CMA pages before and after and 0 B swap. A concurrent-build pilot selected six rather than eight prefill cores. This is a kernel-based estimate. The HTTP sweep below fixes decode at eight and cannot establish the optimum at six.

## Device prefill and strict results

Use the offline locked release server with `flash-npu-device`, installed device runtime, 8,192 context, 2,048 microbatch, mask 1021 and the default dual schedule. The [visit driver](../../tools/bench/snapdragon_visit.py) uses Wave 5 prompts from `ad2f11b2`. Only the edit pair permits prefix reuse. Each request generates 32 IDs at temperature zero, repeat penalty one and EOS ignored. CPU order is 4,8,1,5,9,2,6,10,3,7,11,0. MiniCPM5-15B-A2.5B Q4_K_M uses DSpark depth seven. Qwen4-35B-A3B UD-Q4_K_S uses native MTP depth three with a 15,360 MiB expert ceiling. Its parity service completed prewarm at 212/256 experts per layer.

For each model use one fresh service for 20 cycles, with all five plain prompts then the same five speculative prompts per cycle. Compare IDs directly and hash the committed FP32 logit rows. [Request receipts](V011-YEAR4-SNAPDRAGON-3ENGINE-SOC-MEGA-1.csv) use visit 0 for this check. The IDs column hashes a JSON array. The audit column is the logit digest. Timed mode visits omit the audit.

| Model at 11/11 | IDs equal by pair | IDs and logits equal by pair | Matching IDs | Pairs with drafts | 4K pairs |
|---|---:|---:|---:|---:|---:|
| MiniCPM5 | 100/100 | 100/100 | 3200/3200 | 98/100 | 20/20 |
| Qwen4 | 99/100 | 98/100 | 3189/3200 | 100/100 | 20/20 |

Both scopes had 0 B peak swap and 506,640 reserved pages before and after. No MoE retry was reported. MiniCPM5 cycle 14 code and cold edit reported zero drafts. All 40 MiniCPM5 long inputs had digest prefix `25cbe8a5`. All 40 Qwen4 long inputs had `3143079a`. Qwen4 failed in zero-based cycle 12. The cold edit matched 21 IDs and changed digest from `4ffe37d1` to `2c8b223e`. Its warm continuation reused 336 tokens and matched 32 IDs but changed digest from `0084b767` to `1952c906`. This rules out treating the cold discrepancy as only a final token selection problem. The end-to-end strict gate remains open.

An earlier MiniCPM5 pilot under concurrent build pressure released a three-session device layout and restored two sessions. The server then used CPU prefill despite required device mode. The cold and warm edit witnesses changed. The run was stopped gracefully and excluded. Required device mode now rejects failed or incompatible restores and preserves the original recipe for retry. A synthetic restore test verifies rejection, no persisted identity during pressure and recovery of the original logits. This explains a backend switch in the pilot. It does not establish the cause of Wave 5's intermittent 4K discrepancy.

## Isolated mode comparisons

Visits 1 through 6 use strict, fast, turbo, turbo, fast, strict. Selecting any two modes gives ABBA. Each visit starts a new process. The following rates are two-visit arithmetic means in tok/s. Only the first numeric column measures prefill. The last column measures decode after the long prompt. Short samples include first-token accounting. These rates cannot establish sustained throughput. All 12 scopes had 0 B peak swap, no failed CMA allocations and 506,640 pages before and after.

| Model | Mode | 4K prefill | Prose | Code | Cold | Warm | After 4K |
|---|---|---:|---:|---:|---:|---:|---:|
| MiniCPM5 | strict | 700.11 | 61.09 | 84.62 | 45.96 | 70.32 | 58.68 |
| MiniCPM5 | fast | 718.93 | 55.26 | 92.23 | 70.17 | 90.55 | 58.47 |
| MiniCPM5 | turbo | 738.48 | 75.04 | 99.31 | 86.73 | 98.37 | 97.69 |
| Qwen4 | strict | 270.14 | 19.10 | 21.26 | 31.57 | 35.62 | 20.14 |
| Qwen4 | fast | 273.26 | 17.66 | 21.60 | 30.45 | 32.52 | 14.29 |
| Qwen4 | turbo | 283.94 | 15.58 | 16.34 | 25.73 | 34.00 | 37.56 |

MiniCPM5 fast prose and after-4K decode trailed strict. Qwen4 showed inversions on multiple workloads. Qwen4 turbo prose varied from 23.66 to 7.49 tok/s. No monotonicity claim or new default follows from these samples.

## Strict width and Forge sweep

[Width receipts](V011-YEAR4-SNAPDRAGON-3ENGINE-SOC-MEGA-1-WIDTH.csv) use eight decode cores throughout. For prefill widths 10, 8 and 12 run Forge dispatch off then on, then reverse all six visits. Each row averages the two matching visits. The switch requests dispatch and does not prove a generated leaf executed. Every one of the 24 scopes recorded 0 B peak swap, 506,640 pages before and after and zero CMA allocation failures.

| Model | Prefill cores | Forge | 4K prefill | Prose | Code | Cold | Warm | After 4K |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| MiniCPM5 | 10 | off | 725.81 | 48.62 | 67.50 | 58.25 | 64.14 | 59.39 |
| MiniCPM5 | 10 | on | 781.37 | 52.04 | 68.88 | 57.00 | 62.02 | 51.50 |
| MiniCPM5 | 8 | off | 750.46 | 60.91 | 92.90 | 55.75 | 85.42 | 42.96 |
| MiniCPM5 | 8 | on | 785.47 | 44.08 | 65.98 | 55.61 | 65.97 | 54.45 |
| MiniCPM5 | 12 | off | 707.12 | 61.15 | 78.85 | 56.96 | 76.59 | 49.11 |
| MiniCPM5 | 12 | on | 742.69 | 50.78 | 61.34 | 45.79 | 59.70 | 50.74 |
| Qwen4 | 10 | off | 294.44 | 21.16 | 21.49 | 26.83 | 25.77 | 27.26 |
| Qwen4 | 10 | on | 316.09 | 23.32 | 22.12 | 30.32 | 36.20 | 24.81 |
| Qwen4 | 8 | off | 363.78 | 18.67 | 17.08 | 23.73 | 37.98 | 22.67 |
| Qwen4 | 8 | on | 338.94 | 18.19 | 18.50 | 32.55 | 37.31 | 22.50 |
| Qwen4 | 12 | off | 240.06 | 22.24 | 19.75 | 32.46 | 35.90 | 22.83 |
| Qwen4 | 12 | on | 222.84 | 18.43 | 16.83 | 30.70 | 34.56 | 26.15 |

The largest observed prefill mean was 785.47 for MiniCPM5 at 8/8 on and 363.78 for Qwen4 at 8/8 off. MiniCPM5 visits 1 and 6 reported reduced hot slab allocation. Visit 1 code, cold and warm had no drafts. The two visits for MiniCPM5 8/8 off and Qwen4 10/8 off each disagreed on 4K output IDs within their own configuration. There are no paired plain witnesses for the width sweep. These are diagnostic timings with unresolved variation in arithmetic or placement. They do not establish safe break-even points.

## Quality and shadow checks

Six fresh visits used the chat template with thinking disabled, up to 192 generated tokens and normal EOS handling. Both models in strict, fast and turbo passed a small Python function contract checked by comparing parsed syntax trees without executing the response. All six failed the combined JSON parsing, arithmetic, sorting and explanation contract in `v011_qual.quality`. The runner retained the combined result only. These probes do not demonstrate general code or prose quality.

The quality requests recorded no shadow rows. A separate short first request with `OXE_SHADOW_STRICT=on` under the default scheduler recorded zero rows for MiniCPM5 fast, MiniCPM5 turbo and Qwen4 fast. Qwen4 turbo measured two matching tokens with mean KL 0.059486 and switched to strict. The sliced generation path can bypass the monitor in `Worker::generate`. The visit driver's `--shadow` option selects FIFO with a zero fair quantum to exercise that entry point.

| FIFO visit | Requested | Effective | Matched rows | Mean KL | Trips |
|---|---|---|---:|---:|---:|
| MiniCPM5 | fast | strict | 2/2 | 0.005292 | 1 |
| MiniCPM5 | turbo | strict | 2/2 | 0.022658 | 1 |
| Qwen4 | fast | fast | 4/4 | 0 | 0 |
| Qwen4 | turbo | strict | 2/2 | 0.059486 | 1 |

The monitor compares individual rows and may stop before four rows. The mean alone cannot explain a trip. All six quality visits and eight short shadow visits had 0 B peak swap and unchanged 506,640 available CMA pages.

## Verification and remaining work

Formatting, requested all-target Clippy with warnings denied, unique environment keys, runtime scrubbing, environment documentation and the tracked tree scan passed. Targeted tests covered mixed GGUF row layouts, allocation-free dense FITQ reduction, Qwen4 emulated fault latching, device restoration, helper placement, mode defaults and KV isolation, shadow isolation, tuning panels and Klein buffer reuse. Cargo ran offline with the lockfile.

The installed weights supported the two text models above. No matching Nanbeige 4.3, Ideogram 4.6 or FLUX.2 Klein weights were located. There are no physical image timings, hashes or PSNR measurements. This branch retains existing HMX command and Vulkan staging paths. New DMA overlap, descriptor pooling, chained DiT projections, elimination of all step allocations, and a verified three-engine utilization improvement remain outstanding. The same-schedule failures and mode inversions block promotion. No release charts were changed.
