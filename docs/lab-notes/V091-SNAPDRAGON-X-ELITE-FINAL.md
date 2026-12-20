# Snapdragon X Elite · oxe v0.9.1 candidate

**Qwen4 completed all three warm edits at full residency.** Median warm decode reached **123.12 tok/s** versus **2.18** for llama.cpp on the same Yoga and inputs. All 45 greedy comparisons across three models matched plain decoding, including every warm edit. The image suite produced one PNG hash across eight requests.

**The zero-regression gate remains open.** Three throughput medians fell below v0.9.0. Peak server RSS also rose slightly for Qwen4 and MiniCPM5. These results describe [961776f6](https://github.com/oxstack/oxe/commit/961776f6827b56183cbbd3203580b0fd2b56c052) including [PR #330](https://github.com/oxstack/oxe/pull/330) and [PR #331](https://github.com/oxstack/oxe/pull/331). [Raw measurements, token IDs, hashes and commands](V091-SNAPDRAGON-X-ELITE-FINAL.json)

## Text generation

Lenovo Yoga Slim 7x, Snapdragon X Elite, 12 Oryon cores, 32 GiB installed, Linux aarch64 and Hexagon v73 HMX, 18 December 2026. Rates are three-pass medians in tok/s. The 4K column covers all 4,096 uncached input tokens. Other columns measure server decode. Peak GiB is the maximum timed process VmHWM, including mapped file pages and excluding separate DSP allocations.

| Model | Build | 4K | Prose | Code | Cold edit | Warm edit | Sample | Peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4 UD-Q4_K_S | 961776f6 | 402.74 | 37.63 | 42.86 | 92.68 | 123.12 | 42.12 | 21.53 |
| Qwen4 UD-Q4_K_S | llama.cpp 1.2.0 | 57.11 | 2.17 | 2.21 | 2.18 | 2.18 | 2.22 | 24.26 |
| Qwen4 UD-Q4_K_S | oxe 0.9.0 | 348.85 | 35.32 | 41.24 | 82.75 | 116.66 | 38.40 | 21.45 |
| MiniCPM5 Q4_K_M | 961776f6 | 592.57 | 62.85 | 61.82 | 83.16 | 154.21 | — | 17.06 |
| MiniCPM5 Q4_K_M | llama.cpp 1.2.0 | 101.34 | 4.78 | 4.94 | 4.67 | 4.67 | — | 17.21 |
| MiniCPM5 Q4_K_M | oxe 0.9.0 | 563.00 | 63.88 | 55.97 | 70.31 | 161.27 | — | 17.00 |
| Nanbeige Q6_K | 961776f6 | 263.00 | 27.09 | 19.83 | 43.37 | 77.59 | — | 8.15 |
| Nanbeige Q6_K | llama.cpp 1.2.0 | 49.94 | 5.38 | 5.26 | 4.67 | 4.66 | — | 9.11 |
| Nanbeige Q6_K | oxe 0.9.0 | 256.10 | 22.93 | 21.21 | 39.76 | 70.27 | — | 8.31 |

The [llama.cpp v1.2.0 results](https://github.com/oxstack/oxe/blob/6d09d53ef9e952e95dee2e8b54281a08486249b5/docs/lab-notes/V091-SNAPDRAGON-X-ELITE-FINAL.md#text-diagnostics) are archived measurements of [7b923e60](https://github.com/ggml-org/llama.cpp/commit/7b923e60af99239b876f33c192b736623ab573cf) on this machine, one native CPU slot, 12 threads and 16,384 positions. The earlier session reported memory pressure after an oxe abort. We reused the measurements as recorded. The staged weights matched their hashes and each prompt ID hash matched the llama.cpp reference. Output content can differ across engines.

### Changes from [v0.9.0 candidate c720bd72](V090-SNAPDRAGON-X-ELITE-FINAL.md)

| Model | 4K | Prose | Code | Cold edit | Warm edit | Sample | Peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4 UD-Q4_K_S | +15.5% | +6.5% | +3.9% | +12.0% | +5.5% | +9.7% | +0.3% |
| MiniCPM5 Q4_K_M | +5.3% | -1.6% | +10.5% | +18.3% | -4.4% | — | +0.4% |
| Nanbeige Q6_K | +2.7% | +18.1% | -6.5% | +9.1% | +10.4% | — | -1.8% |

MiniCPM5 prose and warm edit and Nanbeige code declined. Qwen4 improved on all six rates. These are separate runs. Three observations cannot establish the cause or rule out measurement noise. MiniCPM5 4K ranged from 482.14 to 666.34 tok/s and Nanbeige code from 18.14 to 25.52. We kept every completed pass.

### Strictness and cache reuse

| Model | Greedy | Seed 42 |
| --- | ---: | ---: |
| Qwen4 UD-Q4_K_S | 15/15 | 3/3 |
| MiniCPM5 Q4_K_M | 15/15 | — |
| Nanbeige Q6_K | 15/15 | — |

Each match requires identical generated IDs and identical SHA-256 of UTF-8 content against a separate plain server with the same context, automatic NPU prefill and `--spec-type none` without a draft. The timed servers used strict defaults. No request included `exactness`. Sampled prose used T=0.6 and seed 42. One seed cannot verify distributional equivalence.

| Model | Context | Speculation | Prose | Code | Each edit | 4K | Sample |
|---|---:|---|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B | 16,384 | MTP depth 5 | 44/128 | 53/160 | 985/192 | 4096/16 | 44/128 |
| MiniCPM5-15B-A2.5B | 262,144 | DSpark | 32/128 | 44/160 | 983/192 | 4096/16 | — |
| Nanbeige4.3-3B | 131,072 | DFlash2 | 54/128 | 65/160 | 1066/192 | 4096/16 | — |

Cells show input/output counts. We followed the [v0.9.0 prompt protocol](V090-SNAPDRAGON-X-ELITE-FINAL.md#reproduction) using thinking-disabled `/apply-template` IDs and nonstreaming `/completion` with returned tokens. Each fresh server ran prose, code, cold edit, repeated warm edit, optional sample and 4K in order. Only the repeated edit shared its session and requested reuse. All nine timed warm edits reused the entire prompt. All other timed requests reported zero cached tokens.

All four Qwen4 servers completed 40/40 layers at 256/256 experts before requests. Automatic placement used 12 hot RPC slots per layer for plain and 10 for MTP, with the rest resident in host memory. MiniCPM5 used 49 hot slots per layer in every completed run. Its first DSpark launch refused admission with 27,200,049,152 bytes available against 27,437,617,792 required. It served no requests. We read staged weights into the OS file cache and reused packed weights with separate empty session caches. The retry and both subsequent servers passed admission at full context.

## Historical Qwen4 agent turns

All values are milliseconds to first nonempty streamed content, excluding startup. Each source ran one pass per size with frozen prompt IDs, 20,480 positions and a 64-token output limit. The restore columns add llama.cpp slot loading on restart. oxe recovers within the request. These are earlier builds only. No agent TTFT is attributed to 961776f6.

- [A · 6d09d53e](https://github.com/oxstack/oxe/blob/6d09d53ef9e952e95dee2e8b54281a08486249b5/docs/lab-notes/V091-SNAPDRAGON-X-ELITE-FINAL.md#qwen4-agent-turns) measured oxe 8f76eb43 with partial expert residency and llama.cpp 7b923e60.
- [B · b730116f](https://github.com/oxstack/oxe/blob/b730116ff071e99d95d0d2e518b6aadbef0aa543/docs/lab-notes/V091-YOGA-AGENT-TTFT.md) measured oxe 22d9b79c with exactness enabled and llama.cpp 7b923e60.

| Size | Turn | Input | A oxe | A llama | A + restore | B oxe | B llama | B + restore |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8K | cold | 8192 | 38797.4 | 149308.0 | 149308.0 | 43987.335 | 165908.23 | 165908.23 |
| 8K | append | 8246 | 1156.3 | 2168.2 | 2168.2 | 492.986 | 2472.976 | 2472.976 |
| 8K | edit | 8275 | 22679.4 | 164170.6 | 164170.6 | 24208.225 | 177343.304 | 177343.304 |
| 8K | restart | 8299 | 1486.8 | 1706.1 | 1977.6 | 505.394 | 1920.704 | 2175.163 |
| 16K | cold | 16373 | 74905.2 | 332079.1 | 332079.1 | 96467.299 | 358661.724 | 358661.724 |
| 16K | append | 16427 | 1547.0 | 2386.5 | 2386.5 | 1133.757 | 3108.171 | 3108.171 |
| 16K | edit | 16456 | 41364.6 | 342556.3 | 342556.3 | 51789.304 | 368643.675 | 368643.675 |
| 16K | restart | 16480 | 1589.7 | 2114.1 | 2494.3 | 689.238 | 1935.57 | 2325.609 |

## FLUX.2 Klein 4B Q8_0

Fast medians were **14.424 s cold** and **11.467 s warm**, with median packing of 0.500 and 0.494 s respectively. Each fresh image server processed two identical requests. Cold refers to process state. OS file cache warmth varied. HTTP timings include PNG encoding and JSON transfer.

| Pair | Cold s | Warm s | HMX cold / warm | Pack s cold / warm |
| --- | ---: | ---: | ---: | ---: |
| Fast 1 | 18.751 | 11.467 | 72 / 72 | 1.854348 / 0.493812 |
| Fast 2 | 14.424 | 10.588 | 72 / 72 | 0.500497 / 0.494245 |
| Fast 3 | 14.339 | 12.164 | 72 / 72 | 0.484976 / 0.48406 |
| Turbo | 14.677 | 10.760 | 72 / 72 | 0.497038 / 0.494735 |

All eight 512×512 PNGs had SHA-256 `5bee8b03cb4dd93dd07240219a7c94647cbde10606909ace92eaf5ec72f10068`. Each generation used 72 of 80 DiT linears on HMX with 11 packing workers. The first cold pack took 1.854 s. VAE load time fell to microseconds on warm requests, consistent with stage reuse. We did not count conditioning cache hits independently.

The manifest enabled NPU encoding and DiT with Qwen3-4B Q8_0 and the FLUX.2 VAE. We sent “A letterpress card reading OXE” to `/v1/images/generations` with seed 7 and four steps, using the base alias for fast and `klein:turbo` for the last pair. We enabled `OXI_NPU_STATS=1`.

After all image servers exited, a fresh Nanbeige server at 131,072 positions answered “What is two plus two? Answer with the number.” with `4`. This checks chat availability after image generation. Conversation restoration was outside this test.

## Resource checks and reproduction

- Yoga had 26,873,824 KiB of MemAvailable at the first check and 27,312,080 KiB after exit. Uptime was 1 h 28 min at the first check. Both debugfs snapshots showed the same four FastRPC attachments totaling 532,480 bytes. Only adsprpcd and cdsprpcd held the device nodes. No additional attachments remained.
- All 18 systemd scopes enforced `MemorySwapMax=0` and recorded zero peak swap, including the admission refusal. All 17 completed servers measured 0.00% idle CPU over five seconds starting three seconds after the last request (user plus system ticks at 100 Hz). Each received SIGTERM and exited with status 0. Scopes used `SendSIGKILL=no`.
- Build the pinned commit on a Snapdragon X Plus host using the command in the JSON. The transferred server reported 0.9.1. Use isolated text weights and per-server state directories. The private Qwen4 sidecar rebuild preserved the binary hash and changed metadata. Use the registered arguments in each receipt, the installed v73 DSP library, attended CDSP, system libcdsprpc and the launcher DSP search path. Run one server at a time. Weight preparation and startup are outside request timings.
