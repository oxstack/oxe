# Snapdragon X Elite tier benchmarks for the v0.7.1 preview

[Source including PR #187](https://github.com/oxstack/oxe/commit/8bee144b97447c8af0900da1c1bc2a1198dcc8f1) · [HTTP timings, counts and SHA-256 hashes](V071-SNAPDRAGON-TIERS.json)

All 30 greedy strict responses matched their same-build plain controls. We compared request, UTF-8 content and full assistant message SHA-256, finish reason and token usage. This checks these HTTP responses only. It does not establish logit equality or sampled decoding parity. Fast and turbo can change text and can be slower. All modes use strict prefill.

## Three-pass medians in tokens per second

Prefill covers the entire uncached summary prompt. Summary reports decode for that same request. All other rows report decode. Counts are input / cached / output tokens. Each warm edit repeats the preceding cold edit in the same session.

| Model | Workload | Counts | Strict | Fast | Turbo | Plain |
|---|---|---|---:|---:|---:|---:|
| MiniCPM5 | Cold edit | 983 / 0 / 192 | 71.3 | 67.8 | 172.4 | 50.6 |
| MiniCPM5 | Warm edit | 983 / 983 / 192 | 168.3 | 108.8 | 160.0 | 48.4 |
| MiniCPM5 | Prefill | 2129 / 0 / 64 | 830.6 | 845.8 | 851.4 | 796.2 |
| MiniCPM5 | Summary | 2129 / 0 / 64 | 39.5 | 49.3 | 50.2 | 37.5 |
| MiniCPM5 | Prose | 32 / 0 / 128 | 64.5 | 60.9 | 66.2 | 61.2 |
| MiniCPM5 | Code | 44 / 0 / 160 | 74.0 | 67.5 | 75.5 | 61.1 |
| Qwen4 | Cold edit | 985 / 0 / 192 | 90.0 | 111.6 | 115.3 | 29.6 |
| Qwen4 | Warm edit | 985 / 985 / 192 | 114.5 | 127.9 | 131.5 | 30.0 |
| Qwen4 | Prefill | 5548 / 0 / 64 | 320.8 | 312.0 | 320.8 | 316.1 |
| Qwen4 | Summary | 5548 / 0 / 64 | 65.6 | 59.7 | 116.0 | 29.3 |
| Qwen4 | Prose | 44 / 0 / 128 | 69.4 | 81.4 | 119.5 | 30.9 |
| Qwen4 | Code | 53 / 0 / 160 | 79.1 | 75.9 | 143.2 | 31.0 |

## Reproduction

- Snapdragon X Elite 12c (X1E80100, 32 GiB, Linux aarch64, cma=2G). The release build used the locked server dependencies with `flash,flash-npu-device`, the installed Open-LLVM Hexagon v73 skeleton and `--oxe-npu-prefill device`. The resident service was stopped during measurement.
- MiniCPM5-15B-A2.5B Q4_K_M with DSpark used a 4,096 microbatch. Qwen4-35B-A3B UD-Q4_K_S with DFlash2 BF16 used 2,048. Both Qwen4 starts prewarmed all 40 layers with 256/256 experts.
- Use a 16,384-token context, no idle reprefill, draft depth 7, `OXN_ATTENDED=1`, `OXE_NPU_STRICT=1`, `OXE_BATCH_MAX_SEQS=1` and Qwen4 `OXE_PREWARM=1`. Run three passes with `--spec-type none` first. Restart with the draft and rotate strict, fast, turbo one place per pass.
- Replay the [original prompts](V070-X-ELITE-SHOWCASE.json) with the v0.5.18 character slices using [the tier request builder](../../tools/lab/macos/tiers.py). Send serial nonstreaming chat at temperature zero with thinking disabled. Use the base alias `lab` for plain and strict. Within each tier send summary, prose, Rust LRU, cold edit and warm edit in order. Only the last request enables cache reuse. Hash sorted compact JSON with literal Unicode.
- Median client wall time minus reported prompt and decode time was 1.07 ms over 120 requests. This includes queueing and local HTTP handling.

## Process memory

Each server ran with MemorySwapMax=0. We sampled VmHWM and VmSwap every 100 ms. Peaks cover the entire server run and exclude external driver allocations. Each speculative process served all three tiers.

| Process | Peak RSS (GiB) | Swap (B) |
|---|---:|---:|
| mini-plain | 10.15 | 0 |
| mini-spec | 11.12 | 0 |
| qwen-plain | 20.88 | 0 |
| qwen-spec | 22.09 | 0 |

## Checking the Qwen4 warm edit

An earlier draft selected the first matching shard across model directories. That selected the OBLITERATED Q4_K_M variant. Discard the earlier 32.8 tok/s result. We repeated all 60 Qwen4 requests with exact filenames and verified the server arguments and mapped GGUFs. Each corrected Qwen4 run records its target, draft and mapped files in the JSON. All 15 plain requests also matched the [archived controls](V070-X-ELITE-SHOWCASE.json) on request and response hashes, finish reason and usage.

The [v0.7.0 clean-boot run](V070-X-ELITE-SHOWCASE.md) reported a single strict warm edit at 139.5 tok/s. We also measured the installed v0.7.0 server on the same live desktop with the same model, draft, skeleton, prewarm checks and prompt order. Rates below cover 192 output tokens after all 985 input tokens were reused.

| Strict decode (tok/s) | Pass 1 | Pass 2 | Pass 3 | Median |
|---|---:|---:|---:|---:|
| v0.7.0 strict only | 130.3 | 129.0 | 109.7 | 129.0 |
| v0.7.1 preview strict only | 116.8 | 86.6 | 125.5 | 116.8 |
| v0.7.1 preview with tier rotation | 119.3 | 114.5 | 106.8 | 114.5 |

Both controls started fresh servers and ran the five requests in the same order three times, with no fast or turbo requests between passes. Their 30 requests are separate from the 120 tier measurements. All 30 matched the archived controls. Peak RSS was 22.11 GiB for v0.7.0 and 22.01 GiB for the preview, both with 0 B process swap. The runs were sequential on a live desktop. The strict-only preview median was 9.5% lower than v0.7.0 using the displayed rates. The pass ranges overlap. These three passes cannot establish how much of the difference came from the build.

Cold means zero prompt tokens reused. The server stays resident across passes, so other state can persist. For example, MiniCPM5 turbo cold edits ranged from 70.1 to 207.6 tok/s. The JSON retains every pass. Differences in prefill across aliases reflect run variation under the same strict policy.

After restoration, the models endpoint returned HTTP 200. The service used 0 B swap and recorded no CPU time over 15 idle seconds.
