# Snapdragon X Elite · oxe v0.9.0 release candidate

[PR #305](https://github.com/oxstack/oxe/pull/305) · [Measured source c720bd72](https://github.com/oxstack/oxe/commit/c720bd728fee7eb03c329a3376935fa10d8699cb) · [Raw requests, token IDs and resource checks](V090-SNAPDRAGON-X-ELITE-FINAL.json) · [v0.8.0 results](V080-BENCH-X-ELITE.md)

The Lenovo Yoga Slim 7x ran Linux aarch64 on 12 Oryon cores with 32 GiB installed. The Q3_K_XXS runs used a 16 GiB process group limit on this laptop. All timed text servers used the arguments that bare `oxe models add` registered. These preview results cover the PR commit.

## Strict generation

The 4K rate covers all 4,096 uncached input tokens across all microbatches. Other rates cover generated tokens. Units are tok/s. For the PR, each rate is the median of three fresh servers. Peak GiB is the largest server VmHWM, including file-backed pages and excluding separate DSP allocations.

| Model | Build | 4K | Prose | Code | Cold edit | Warm edit | Sample | Peak GiB | Greedy |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen4 UD-Q4_K_S | 0.8.0 | 326.74 | 40.38 | 47.90 | 81.92 | 119.30 | 40.13 | 21.79 | 15/15 |
| Qwen4 UD-Q4_K_S | 0.9.0 PR | 348.85 | 35.32 | 41.24 | 82.75 | 116.66 | 38.40 | 21.45 | 15/15 |
| Qwen4 Q3_K_XXS · 16 GiB | 0.9.0 PR | — | 22.80 | 28.28 | 49.50 | 54.86 | 29.30 | 12.55 | 12/12 |
| MiniCPM5 Q4_K_M | 0.8.0 | 542.17 | 54.75 | 65.25 | 60.55 | 194.92 | 49.01 | 11.17 | 14/14 |
| MiniCPM5 Q4_K_M | 0.9.0 PR | 563.00 | 63.88 | 55.97 | 70.31 | 161.27 | — | 17.00 | 15/15 |
| Nanbeige Q6_K | 0.8.0 | 263.43 | 26.30 | 21.19 | 26.44 | 72.49 | 19.22 | 7.48 | 14/14 |
| Nanbeige Q6_K | 0.9.0 PR | 256.10 | 22.93 | 21.21 | 39.76 | 70.27 | — | 8.31 | 15/15 |

The [v0.8.0 benchmark](V080-BENCH-X-ELITE.md) used one 4K measurement and three decode passes with explicit tuning. It included longer prefill prompts in peak RSS and parity totals. Its context sizes, cache settings and scheduling differed. The comparison describes both launch profiles and cannot isolate the effect of this patch. There was no matching 16 GiB Q3 run.

Input / output tokens per request

| Model | Prose | Code | Each edit | 4K | Sample |
|---|---:|---:|---:|---:|---:|
| Both Qwen4 builds | 44 / 128 | 53 / 160 | 985 / 192 | 4096 / 16 for Q4 | 44 / 128 |
| MiniCPM5 | 32 / 128 | 44 / 160 | 983 / 192 | 4096 / 16 | — |
| Nanbeige | 54 / 128 | 65 / 160 | 1066 / 192 | 4096 / 16 | — |

The PR passed **57/57 greedy comparisons** against plain decoding. The same requests produced identical generated token IDs, UTF-8 content hashes, finish reasons and usage. All six sampled comparisons matched at T=0.6 with seed 42. This checks that seed and schedule only. The API did not provide full logits for a numerical comparison. All 12 timed warm edits reused every input token. Every other timed request reported zero cached tokens.

Compared with the [earlier v0.9.0 preview](https://github.com/oxstack/oxe/blob/def0124aea5a503d0624adf7a1a5faa915a5fbee/docs/lab-notes/V090-SNAPDRAGON-X-ELITE-FINAL.md), fully resident Q4 rose from 68.96 to 348.85 tok/s on whole-prompt prefill and from 15.62 to 116.66 tok/s on warm edit. Against v0.8.0, Q4 prefill and cold edit improved while prose, code, warm edit and sampled decode were slower. MiniCPM5 and Nanbeige also used more peak RSS with the larger default contexts.

## Registration and memory

- Qwen4 used 16,384 positions, native MTP and Hexagon prefill. Q4 prewarmed all 40 layers at 256/256 in all three timed runs and the plain control. Two starts at 236 and 254 slots exited cleanly before timing. Automatic admission depends on free RAM. The JSON lists both excluded starts. The idle compiler cache was stopped after the build.
- Q3_K_XXS used the GSQ-RCO first shard and the UD-Q4_K_S second shard. The three timed servers admitted 199, 217 and 223 minimum expert slots per layer. The plain control admitted 256. Each scope had `MemoryMax=16G` and the largest timed scope peak was 14.00 GiB.
- MiniCPM5 with DSpark registered 262,144 positions. Nanbeige with DFlash2 Q4_K_M registered 131,072. Both trained lengths were 524,288. The server admitted both registered budgets. Logs show decode CPUs `[0, 4, 8, 1, 5, 9, 2, 6]` and ten prefill and verification threads. Neither registration supplied CPU lists or a context override. These workloads test startup and short requests, without filling the full context.
- All 16 text servers exited with status 0 under `MemorySwapMax=0`. VmSwap and peak scope swap were 0 B. All used 0.00% idle CPU over five seconds beginning three seconds after the last request, measured by user and system ticks at 100 Hz. The median loopback wall time minus server prompt and decode time was 1.15 ms across 63 timed requests. This measures direct nonstreaming HTTP and excludes chat rendering, proxying and SSE.

## FLUX.2 Klein 4B Q8_0

The image results below come from [5ca5967b](https://github.com/oxstack/oxe/commit/5ca5967bd63b03dc52715db1190c5e411130f2c3). The v0.8.0 single-request sanity checks took 26.32 s fast and 23.50 s turbo. The PR run covered text only.

Each of three fresh servers received the base alias (fast) followed by `:turbo`. The manifest supplied the transformer, Qwen3-4B Q8_0 encoder and VAE paths with optional NPU settings omitted. Each loopback POST to `/v1/images/generations` used seed 7, size 512×512 and the prompt “A letterpress card reading OXE”. HTTP time includes setup inside the request, four steps, PNG encoding and JSON transfer. Turbo ran second on the same server, so cache warmth may affect this comparison.

| Mode | HTTP seconds by run | Median seconds | Peak RSS GiB |
|---|---|---:|---:|
| Fast | 34.49, 30.41, 28.85 | 30.41 | 8.39 |
| Turbo | 28.24, 26.65, 26.62 | 26.65 | 8.39 |

All six PNGs decoded in ImageMagick at 512×512 with nonzero pixel variation. Each had SHA-256 `998ddea1bb4a0ae40cf02a7ac9dadf58d2c8345d462eca76656f8e7a2ca93e8d`. VmHWM is cumulative within a server.

## Reproduction

1. Build with `OX_BUILD_VERSION=0.9.0 FASTRPC_INC=/usr/include/fastrpc cargo build --locked --release -p server -p oxe-cli --bin oxe --bin oxe-server --features flash,flash-npu-device`. Both executables reported 0.9.0.
2. Use isolated copies of the text weights and sidecars. The JSON records source file hashes. Paths in registration and launch arguments use basenames. Launch the release server directly on loopback with the generated arguments in the JSON and the same [device defaults as the launcher](../../crates/oxe-cli/src/serve_cmd.rs#L3306-L3335). The launcher supplies the attended CDSP setting, FastRPC library and DSP search path. No inference tuning overrides were set.
3. Use the [Wave 5 templates](V070-APPLE-M4-PRO-VS-LLAMACPP.json) and [v0.5.18 workspace_sam.rs](https://github.com/oxstack/oxe/blob/v0.5.18/crates/server/src/workspace_sam.rs). For 4K, substitute the source character counts in the JSON into the prefill2k template. Render a single user message with thinking disabled through `/apply-template`. Submit its exact IDs to nonstreaming `/completion` with `return_tokens=true`. Run prose, code, cold edit, warm edit, then sampled prose and 4K where applicable. Use separate sessions except for the repeated edit. Only the warm request enables prompt caching and reuses the entire input.
4. Iteration 0 is the plain control, with companion arguments removed and `--spec-type none`. Iterations 1–3 use the defaults. The SHA-256 inputs are compact sorted-key UTF-8 JSON for the request, compact JSON arrays for token IDs and UTF-8 bytes for response content. The JSON stores VmHWM and VmSwap in KiB, scope counters in bytes and timing fields ending in `_ms` in milliseconds. Servers received SIGTERM after their last measurement and were awaited through exit.
