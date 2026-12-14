# oxe v0.7.0 and llama.cpp on Linux

Apple M2 (8-core: 4P+4E, 16 GiB unified RAM, Linux aarch64, Mesa Borealis Vulkan)

[Release build 23cf397](https://github.com/oxstack/oxe/commit/23cf397a257f3be137d6a7fd8fc401727914c9f6) · [Upstream a4b2f3b](https://github.com/ggml-org/llama.cpp/commit/a4b2f3b199bf8aef260b04c13ddddad32225a0ea) · [Raw results](V070-APPLE-M2-VS-LLAMACPP.json)

**Strict matched plain on 14/14 greedy responses** across 1,728 output tokens. We compared both request SHA-256 and UTF-8 assistant text SHA-256. This checks text only. The release server supplied no token IDs for comparison. The strongest strict gains came on repeated edits. Plain led MiniCPM5 4K summary decode at 23.70 versus 20.48 tok/s.

PP counts the entire uncached prompt. TG measures server decode. Parentheses give input tokens for PP and output tokens for TG. The cold edit starts with an empty session. The warm edit repeats the same prompt, reusing all input in oxe and re-evaluating one token in llama.cpp. Follow-ups include each run’s own answer. `:fast` and `:turbo` keep strict prefill but each differed from plain on all 14 responses.

## MiniCPM5-15B-A2.5B Q4_K_M + DSpark

| Workload (tok/s) | Plain | Strict | `:fast` | `:turbo` | llama CPU | llama Vulkan |
|---|---:|---:|---:|---:|---:|---:|
| PP 2K summary (2129) | 159.65 | 156.03 | 150.07 | 151.55 | 55.60 | 85.08 |
| TG 2K summary (64) | 21.05 | 21.14 | 24.05 | 41.68 | 15.12 | 17.62 |
| TG 2K follow-up (64) | 21.35 | 22.41 | 19.97 | 25.40 | 15.01 | 18.77 |
| PP 4K summary (4061) | 129.93 | 128.71 | 126.75 | 127.76 | 46.71 | 72.67 |
| TG 4K summary (64) | 23.70 | 20.48 | 24.81 | 26.62 | 11.16 | 15.66 |
| TG 4K follow-up (64) | 23.60 | 19.82 | 23.73 | 27.04 | 10.86 | 15.34 |
| TG Prose (128) | 27.68 | 29.22 | 31.47 | 33.18 | 25.09 | 25.04 |
| TG Fresh Rust LRU (160) | 27.11 | 28.91 | 36.53 | 38.23 | 24.83 | 24.54 |
| TG Cold edit (192) | 24.13 | 59.41 | 29.33 | 35.11 | 18.63 | 20.90 |
| TG Warm edit (192) | 24.15 | 85.38 | 36.04 | 73.21 | 18.64 | 21.37 |

## Nanbeige4.3-3B Q6_K + DFlash2 Q4_K_M

| Workload (tok/s) | Plain | Strict | `:fast` | `:turbo` | llama CPU | llama Vulkan |
|---|---:|---:|---:|---:|---:|---:|
| PP 2K summary (2414) | 66.71 | 65.56 | 63.07 | 61.20 | 24.22 | 71.48 |
| TG 2K summary (64) | 7.06 | 10.55 | 8.21 | 9.15 | 3.97 | 8.17 |
| TG 2K follow-up (64) | 7.00 | 10.82 | 8.13 | 7.79 | 3.63 | 8.13 |
| TG Prose (128) | 7.54 | 13.76 | 8.57 | 8.56 | 7.18 | 9.54 |
| TG Fresh Rust LRU (160) | 7.54 | 11.95 | 9.19 | 9.78 | 7.11 | 9.56 |
| TG Cold edit (192) | 7.26 | 21.42 | 16.46 | 17.12 | 5.56 | 8.86 |
| TG Warm edit (192) | 7.28 | 35.82 | 24.34 | 36.78 | 5.56 | 8.87 |

## Server protocol

One pass per mode, temperature zero, thinking disabled. Replay the [archived v0.5.18 prompts and session settings](APPLE-M2-OXE-VS-LLAMACPP.json), including 32 / 44 / 983 input tokens for MiniCPM5 prose / LRU / edit and 54 / 65 / 1,066 for Nanbeige. Use the archive’s plain and draft commands with the stock release binary, automatic CPU placement (4P decode, all eight cores for long prefill), default attention, one sequence, 16,384 context and microbatch 1,024 / 4,096 respectively. Start plain without speculation, then serve default strict, fast and turbo on one depth-seven draft process per model. No OS cache flush.

Both tables reuse the archived `ll-4-full` and `llvk-4-full` runs. Both use four performance cores. CPU uses 16,384 context and 4,096 microbatch. Vulkan uses 8,192 and 512 with 16/29 layers offloaded for MiniCPM5 and 45/45 for Nanbeige.

Each fresh run used a separate `systemd-run --user --scope -p MemorySwapMax=0` scope, one process at a time. Plain / draft process VmHWM reached **9.64 / 10.55 GiB** for MiniCPM5 and **4.61 / 6.20 GiB** for Nanbeige. Scope peak swap and process VmSwap were zero. Draft peaks cover all three modes. Process RSS excludes any driver memory outside the process.

Across 56 non-streaming HTTP calls the median client wall time minus prompt and decode time was 1.19 ms. Each loaded server accumulated zero CPU ticks over five idle seconds after its last response.

## Nanbeige Q6_K · isolated Vulkan experiment

**Pure-Rust direct SPIR-V 1.6 JIT v2** delivered 93.98, 93.37 and 93.45 tok/s for aligned PP512. The median beat the fresh upstream Vulkan mean by 2.8%. Only the first run exceeded 93.97 tok/s. The [earlier 90.94 Vulkan baseline](MOONSHOT-SPIRV-JIT-V2.md) used llama.cpp `330962f`.

| Path (tok/s) | PP512 | TG64 |
|---|---:|---:|
| oxe CPU control | 58.11 | 7.53 |
| oxe aligned | 93.45 | 7.82 |
| oxe packed | 87.90 | 9.36 |
| oxe GPU target + CPU DFlash2 | — | 9.73 |
| llama.cpp CPU | 28.80 | 7.35 |
| llama.cpp Vulkan | 90.93 | 9.66 |

These GPU paths are approximate. Aligned and packed each matched 63/65 CPU winners on identical histories. DFlash2 accepted 35/203 proposals and produced the same digest as GPU greedy. The strict server never used this KV.

Use the [resident protocol](MOONSHOT-SPIRV-JIT-V2.md) with sequential IDs from 1024 and empty KV after warm-up. TG64 follows PP64. Each cell is one run except aligned PP512 (three runs, last two GPU-only) and upstream (two-run means). CPU control accompanies aligned. Upstream `llama-bench` uses separate PP and TG workloads with different histories, mmap and batch/microbatch 512 for PP or 64 for TG. Pin 4P except Vulkan PP on all eight cores. Request 99 layers for Vulkan and disable devices for CPU. The source archive inherited the enclosing checkout’s build banner. We verified its embedded commit and compared all 5,124 source files byte for byte. All isolated scopes recorded zero swap.
