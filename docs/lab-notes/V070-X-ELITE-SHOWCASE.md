# v0.7.0 clean-boot showcase

Snapdragon X Elite 12c (X1E80100, 32 GiB, Linux aarch64, cma=2G)

[Release source 23cf397](https://github.com/oxstack/oxe/commit/23cf397a257f3be137d6a7fd8fc401727914c9f6) · [Measurements and hashes](V070-X-ELITE-SHOWCASE.json)

Qwen4 processed 5,548 uncached tokens at **347.6 tok/s** in strict mode, up 30.3% from v0.6.0. All four strict prefill rates improved. Seven of 20 strict decode rates fell, with the largest drop on MiniCPM5’s 4,061-token first turn (44.8 to 36.5 tok/s). All 20 strict responses matched their plain controls.

Each speed cell reports one observation in tok/s. Plain disables speculation. Strict uses the default draft alias. Fast and turbo trade exactness for potential speed. All modes prefill under strict policy. Prefill rows measure the whole uncached prompt. Turn 1 and Turn 2 report decode rates. A warm edit repeats the cold request in the same session. The final column shows strict results from the [v0.6.0 run](V060-X-ELITE-SHOWCASE.md). Single runs cannot establish the absence of regressions.

## Qwen4-35B-A3B UD-Q4_K_S + DFlash2 BF16

Counts are strict input / cached / output tokens. Summary follow-ups include the previous answer for that mode.

| Workload | Counts | Plain | Strict | Fast | Turbo | Prior strict |
|---|---|---:|---:|---:|---:|---:|
| Prefill | 5548 / 0 / 64 | 278.3 | 347.6 | 357.7 | 347.2 | 266.8 |
| Turn 1 | 5548 / 0 / 64 | 30.0 | 45.0 | 59.3 | 40.0 | 44.1 |
| Turn 2 | 5639 / 5611 / 64 | 30.0 | 32.5 | 34.4 | 42.9 | 32.5 |
| Prose | 44 / 0 / 128 | 31.2 | 41.4 | 46.3 | 76.8 | 40.8 |
| Fresh Rust LRU | 53 / 0 / 160 | 31.3 | 48.6 | 56.9 | 71.5 | 44.3 |
| Cold edit | 985 / 0 / 192 | 30.8 | 124.8 | 90.8 | 107.6 | 105.3 |
| Warm edit | 985 / 985 / 192 | 31.5 | 139.5 | 109.8 | 115.5 | 137.3 |

## MiniCPM5-15B-A2.5B Q4_K_M + DSpark

Counts are strict input / cached / output tokens. Summary follow-ups include the previous answer for that mode.

| Workload | Counts | Plain | Strict | Fast | Turbo | Prior strict |
|---|---|---:|---:|---:|---:|---:|
| Prefill | 2129 / 0 / 64 | 757.3 | 700.9 | 785.0 | 748.6 | 692.4 |
| Turn 1 | 2129 / 0 / 64 | 36.9 | 47.7 | 45.7 | 53.1 | 39.8 |
| Turn 2 | 2222 / 2192 / 64 | 37.4 | 39.9 | 44.3 | 56.2 | 45.1 |
| Prefill | 4061 / 0 / 64 | 634.4 | 682.1 | 713.6 | 709.1 | 664.0 |
| Turn 1 | 4061 / 0 / 64 | 50.7 | 36.5 | 55.5 | 46.7 | 44.8 |
| Turn 2 | 4154 / 4124 / 64 | 52.0 | 46.7 | 36.0 | 36.5 | 46.5 |
| Prose | 32 / 0 / 128 | 63.6 | 56.7 | 73.2 | 66.6 | 61.5 |
| Fresh Rust LRU | 44 / 0 / 160 | 62.7 | 66.8 | 85.3 | 75.1 | 61.4 |
| Cold edit | 983 / 0 / 192 | 49.6 | 75.2 | 120.6 | 67.1 | 80.5 |
| Warm edit | 983 / 983 / 192 | 48.9 | 216.8 | 178.3 | 174.0 | 204.7 |

## Nanbeige4.3-3B Q6_K + DFlash2 Q4_K_M

Counts are strict input / cached / output tokens. Summary follow-ups include the previous answer for that mode.

| Workload | Counts | Plain | Strict | Fast | Turbo | Prior strict |
|---|---|---:|---:|---:|---:|---:|
| Prefill | 2414 / 0 / 64 | 404.3 | 423.4 | 448.5 | 428.7 | 413.6 |
| Turn 1 | 2414 / 0 / 64 | 9.2 | 28.5 | 15.6 | 15.6 | 31.1 |
| Turn 2 | 2510 / 2477 / 64 | 9.2 | 22.1 | 12.9 | 10.2 | 25.9 |
| Prose | 54 / 0 / 128 | 10.8 | 31.7 | 18.8 | 19.2 | 29.1 |
| Fresh Rust LRU | 65 / 0 / 160 | 10.4 | 27.3 | 17.2 | 20.0 | 26.1 |
| Cold edit | 1066 / 0 / 192 | 10.1 | 54.1 | 36.1 | 37.6 | 50.7 |
| Warm edit | 1066 / 1066 / 192 | 10.1 | 85.4 | 98.1 | 90.3 | 94.2 |

## Concurrent strict requests

A barrier released B clients with distinct zero-based `Example {i}. ` prefixes on the prose prompt, session `short` and caching enabled. Aggregate tok/s includes prefill and runs through the last response. B counts clients. Admission can split a batch. MiniCPM5 logged strict forks with 8 and 32 lanes respectively. Mini denotes MiniCPM5 and nano denotes Nanbeige.

| Model | B | Output | Wall s | Aggregate tok/s |
|---|---:|---:|---:|---:|
| mini | 8 | 512 | 5.238 | 97.8 |
| mini | 32 | 2048 | 14.749 | 138.9 |
| nano | 8 | 512 | 11.177 | 45.8 |
| nano | 16 | 1024 | 16.586 | 61.7 |

## Memory and service

One server ran at a time in a user scope with `MemorySwapMax=0`. CMA readings bracket each server process.

| Run | VmHWM GiB | Swap KiB | CmaFree before KiB | After KiB |
|---|---:|---:|---:|---:|
| qwen-plain | 20.83 | 0 | 2026556 | 1677872 |
| qwen-dflash2 | 22.10 | 0 | 1677872 | 1863052 |
| mini-plain | 11.07 | 0 | 1863052 | 1871400 |
| mini-dspark | 12.25 | 0 | 1679908 | 1577744 |
| mini-b8 | 10.34 | 0 | 1577744 | 1650424 |
| mini-b32 | 11.12 | 0 | 1650424 | 1617336 |
| nano-plain | 5.59 | 0 | 1617336 | 1667804 |
| nano-dflash2 | 7.32 | 0 | 1641360 | 1674180 |
| nano-b8 | 6.64 | 0 | 1674180 | 1676592 |
| nano-b16 | 6.88 | 0 | 1676592 | 1677136 |

After restoration the service returned HTTP 200 on port 8090. Idle CPU measured 0.000% over 15.0 s using process ticks. Median serial HTTP wall time minus server prompt and decode times was 1.19 ms. This includes queueing and request handling.

## Method

All 20 plain and strict pairs matched on input message SHA-256, UTF-8 content and assistant message SHA-256, finish reason and output length. This checks greedy HTTP responses only. It does not establish logit equality. Hash JSON uses sorted keys, compact separators and literal Unicode.

The run used the installed Zero-SDK Open-LLVM Hexagon v73 HMX skeleton, device NPU prefill and the default doorbell policy. Both Qwen4 servers reported 40/40 warm layers and 256/256 experts before timing. The context was 16,384 with a 2,048 microbatch for Qwen4 and 4,096 otherwise. Serial runs set OXE_BATCH_MAX_SEQS=1. Concurrent runs set it to B with OXE_BATCH_SPEC and OXE_HTTP_BATCH on. OXN_ATTENDED and OXE_NPU_STRICT were set to 1, with OXE_PREWARM=1 for Qwen4.

The initial job started 15 seconds after boot. MiniCPM5 DSpark, both MiniCPM5 batch runs and the Nanbeige plain control were repeated in a separate scope on the same boot to exclude concurrent build activity. The tables and JSON use only the replacement measurements for those runs. The Nanbeige plain control ran last, so its decode rate and the earlier speculative rates may reflect different operating conditions.

Use the v0.5.18 source, character slices and templates in the JSON. Send non-streaming greedy chat requests with thinking disabled. Start each task with caching off. Enable it for the second turn and repeated edit in the same session. The JSON records each response and request by hash.
