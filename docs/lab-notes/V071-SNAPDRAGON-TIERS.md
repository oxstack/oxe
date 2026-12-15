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
| Qwen4 | Cold edit | 985 / 0 / 192 | 35.8 | 34.7 | 38.5 | 19.1 |
| Qwen4 | Warm edit | 985 / 985 / 192 | 32.8 | 38.8 | 34.7 | 19.5 |
| Qwen4 | Prefill | 5548 / 0 / 64 | 316.4 | 330.0 | 316.7 | 337.3 |
| Qwen4 | Summary | 5548 / 0 / 64 | 21.3 | 24.9 | 26.2 | 18.9 |
| Qwen4 | Prose | 44 / 0 / 128 | 29.5 | 26.8 | 40.1 | 19.4 |
| Qwen4 | Code | 53 / 0 / 160 | 24.4 | 25.0 | 42.9 | 19.5 |

## Reproduction

- Snapdragon X Elite 12c (X1E80100, 32 GiB, Linux aarch64, cma=2G). The release build used the locked server dependencies with `flash,flash-npu-device`, the installed Open-LLVM Hexagon v73 skeleton and `--oxe-npu-prefill device`. The resident service was stopped during measurement.
- MiniCPM5-15B-A2.5B Q4_K_M with DSpark used a 4,096 microbatch. Qwen4-35B-A3B UD-Q4_K_S with DFlash2 BF16 used 2,048. Both Qwen4 starts prewarmed all 40 layers with 256/256 experts.
- Use a 16,384-token context, no idle reprefill, draft depth 7, `OXN_ATTENDED=1`, `OXE_NPU_STRICT=1`, `OXE_BATCH_MAX_SEQS=1` and Qwen4 `OXE_PREWARM=1`. Run three passes with `--spec-type none` first. Restart with the draft and rotate strict, fast, turbo one place per pass.
- Replay the [original prompts](V070-X-ELITE-SHOWCASE.json) with the v0.5.18 character slices using [the tier request builder](../../tools/lab/macos/tiers.py). Send serial nonstreaming chat at temperature zero with thinking disabled. Use the base alias `lab` for plain and strict. Within each tier send summary, prose, Rust LRU, cold edit and warm edit in order. Only the last request enables cache reuse. Hash sorted compact JSON with literal Unicode.
- Median client wall time minus reported prompt and decode time was 1.11 ms over 120 requests. This includes queueing and local HTTP handling.

## Process memory

Each server ran with MemorySwapMax=0. We sampled VmHWM and VmSwap every 100 ms. Peaks cover the entire server run and exclude external driver allocations. Each speculative process served all three tiers.

| Process | Peak RSS (GiB) | Swap (B) |
|---|---:|---:|
| mini-plain | 10.15 | 0 |
| mini-spec | 11.12 | 0 |
| qwen-plain | 19.58 | 0 |
| qwen-spec | 20.79 | 0 |

## Reading the results

The [v0.7.0 clean-boot run](V070-X-ELITE-SHOWCASE.md) recorded 139.5 tok/s for the Qwen4 strict warm edit and 31.5 for plain. This run measured 32.8 and 19.5 respectively. Investigate this drop before release. The earlier figures are single observations on a fresh boot. This run used a live desktop with existing system swap use, so the comparison cannot isolate a code change.

Cold means zero prompt tokens reused. The server stays resident across passes, so other state can persist. For example, MiniCPM5 turbo cold edits ranged from 70.1 to 207.6 tok/s. The JSON retains every pass. Differences in prefill across aliases reflect run variation under the same strict policy.

After restoration, the models endpoint returned HTTP 200. The service used 0 B swap and recorded no CPU time over 15 idle seconds.
