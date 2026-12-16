# oxe v0.8.0 on Snapdragon X Elite

[Source at ff74bc3](https://github.com/oxstack/oxe/commit/ff74bc36b5f5317011fa4bbc28d2b5c160bc0087) · [Request hashes and measurements](V080-BENCH-X-ELITE.json)

On the Lenovo Slim 7x with 12 Oryon cores, 32 GiB RAM and Linux aarch64, **43/43 greedy comparisons matched plain decoding**. All benchmark scopes recorded **0 B peak swap**. Strict verification covers response equality. No logit ULP distances were measured.

## Whole-prompt prefill and memory

Each rate covers one uncached prompt at the exact token count, divided by server prompt time across all microbatches. Each generated up to 16 tokens. Each length also had an independent plain control. RSS is the highest sampled speculative server VmHWM across prefill and decode, including file-backed memory and excluding separate DSP allocations.

| Model | 4,096 tok/s | 16,384 tok/s | 32,768 tok/s | Peak RSS GiB | Scope swap B | Greedy matches |
|---|---:|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B UD-Q4_K_S | 326.74 | 236.25 | 295.38 | 21.79 | 0 | 15/15 |
| MiniCPM5-15B-A2.5B Q4_K_M | 542.17 | 257.52 | — | 11.17 | 0 | 14/14 |
| Nanbeige4.3-3B Q6_K | 263.43 | 140.51 | — | 7.48 | 0 | 14/14 |

## Strict decode

Each cell gives **median / arithmetic mean** in tok/s across three fresh servers. Rates use server output token count divided by decode time. All runs are included. Qwen4 cold edits ranged from 28.78 to 97.92 tok/s and warm edits from 34.30 to 121.88 tok/s. The warm request repeats the immediately preceding edit with full prompt reuse in RAM.

| Model | Prose | Code | Cold edit | Warm edit | Prose T=0.6 |
|---|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B UD-Q4_K_S | 40.38 / 41.32 | 47.90 / 47.77 | 81.92 / 69.54 | 119.30 / 91.83 | 40.13 / 40.59 |
| MiniCPM5-15B-A2.5B Q4_K_M | 54.75 / 54.69 | 65.25 / 64.70 | 60.55 / 61.10 | 194.92 / 194.08 | 49.01 / 48.98 |
| Nanbeige4.3-3B Q6_K | 26.30 / 26.49 | 21.19 / 22.19 | 26.44 / 28.76 | 72.49 / 63.87 | 19.22 / 19.66 |

Input / output tokens per request, identical across the three runs

| Model | Prose | Code | Cold edit | Warm edit | Prose T=0.6 |
|---|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B UD-Q4_K_S | 44 / 128 | 53 / 160 | 985 / 192 | 985 / 192 | 44 / 128 |
| MiniCPM5-15B-A2.5B Q4_K_M | 32 / 128 | 44 / 160 | 983 / 192 | 983 / 192 | 32 / 128 |
| Nanbeige4.3-3B Q6_K | 54 / 128 | 65 / 160 | 1066 / 192 | 1066 / 192 | 54 / 128 |

## Reproduction and checks

- Built the locked release binaries with the Linux release feature set, `OX_BUILD_VERSION=0.8.0`, `cargo build --release --locked -p server --bin oxe-server --features flash,flash-npu-device` and `cargo build --release --locked -p oxe-cli --bin oxe`. Both reported 0.8.0. Built a fresh v73 HMX skeleton with `tools/setup-hexagon-npu.sh --open-llvm --build-only` in a separate output directory and placed it first in `DSP_LIBRARY_PATH`. The audit found zero HVX instructions in 100 T0 symbols. Device echo, W4A8, W8A8, batch, SwiGLU and attention v2 passed.
- Used `--alias lab --ubatch-size 2048 --oxe-npu-prefill auto --no-idle-reprefill`, `OXN_ATTENDED=1`, `OXE_NPU_STRICT=1`, `OXE_BATCH_MAX_SEQS=1` and separate cache directories. Device prefill was active on all three models. The probe confirms W4A8 capability. The LLM logs reported W8 placement. Context limits were 8,192 for decode and 17,408 for 4K and 16K. The 32K context limit was 33,792.
- Qwen4 used the original two UD-Q4_K_S shards and existing R4 sidecar, `--engine qwen4 --spec-type mtp` and `OXE_PREWARM=1`. Prewarming completed with all 256 experts per layer resident for decode, 4K and 32K. The automatic R4 budget selected 240/256 for speculative 16K and 256/256 for its plain control. Single-checkpoint drafting used the built-in blk.40 head at depth 3 with default widened SAM and zero external draft weights. MiniCPM5 used DSpark and Nanbeige used DFlash2 Q4_K_M, both at depth 7 with SAM.
- Used the [Wave 5 templates](V070-APPLE-M4-PRO-VS-LLAMACPP.json) and [request construction](../../tools/lab/macos/tiers.py) with the v0.5.18 workspace_sam.rs source. Long prompts use the prefill2k template over the repeated source truncated at the character count in the JSON. For Qwen4 16K only, append one space followed by x to the finished user prompt to reach the exact count. Token counts include chat formatting. Each server handled sequential nonstreaming requests with thinking disabled and separate sessions except for the edit pair. Only the warm edit enabled prompt caching.
- Iteration 0 used `--spec-type none`. Compared each greedy run at T=0 to its matching plain request, requiring identical request SHA-256, UTF-8 content SHA-256, full assistant message SHA-256, finish reason and usage. Message hashes use sorted compact UTF-8 JSON. Sampled prose used seed 42 and T=0.6. Sampling measures speed only.
- Each scope enforced `MemorySwapMax=0`. Both scope swap peak and server VmSwap stayed zero. The host already used swap. The largest observed host-wide increase during an LLM server run was 344.34 MiB. JSON deltas are relative to each server launch. Temporary servers received SIGTERM and exited cleanly.
- Median loopback HTTP wall time minus server prompt and decode time was 1.44 ms across 71 requests. The first speculative server for each model accrued 2, 0 and 0 CPU ticks respectively in five seconds before requests at 100 Hz. These checks cover the benchmark servers and nonstreaming HTTP only.

## Image sanity checks

One 512×512 loopback request per mode in table order, seed 7, prompt “A letterpress card reading OXE”. The base alias selects fast. Times include server setup within the request, generation, PNG encoding and JSON transfer. Builds overlapped some requests and cache warmth varied. Use these as sanity checks only.

| Cached checkpoint | Fast s | Turbo s | Strict s |
|---|---:|---:|---:|
| FLUX.2 Klein 4B Q8_0 | 26.32 | 23.50 | 501.98 |
| Ideogram 4.6 | 276.79 | 130.50 | Cancelled |

FLUX used four steps per mode. Fast and turbo yielded identical PNG hashes. Ideogram used eight and six steps. Strict Ideogram was cancelled by request and the server exited cleanly. All five completed PNGs decoded at 512×512 with nonzero pixel variation. The JSON includes their SHA-256 hashes and normalized pixel standard deviations.
