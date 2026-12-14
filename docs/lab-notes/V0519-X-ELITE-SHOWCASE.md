# v0.5.19 preview on Snapdragon X Elite 12c (X1E80100)

14 December 2026 · [Measured commit `cda5b53`](https://github.com/oxstack/oxe/commit/cda5b532ee02b4acd6fa1d58b49a6836a7beb8bd) · [Raw responses, timings, hashes and checks](V0519-X-ELITE-SHOWCASE.json)

**Strict matched plain on 20/20 requests (100%).** Qwen4 also matched across ubatch sizes (1/1). All 7/7 switches from `:turbo` to strict passed. These checks cover greedy chat responses with the default prefill formats in one serial sweep.

- **Qwen4** processed 5,548 uncached tokens at **239.4 tok/s** in strict mode at ubatch 2048, up from 109.1 in the [previous sweep on `fbce26e`](https://github.com/oxstack/oxe/blob/255ad99e5933f1b9a55226380fba733d71ef73a4/docs/lab-notes/V0519-X-ELITE-SHOWCASE.md). The 64-token answer changed between builds. Plain and both strict configurations agreed on this build.
- **Nanbeige** reached **102.6 tok/s** in `:fast` and **90.6 tok/s** in `:turbo` on the fully cached Rust edit, up from 47.4 and 46.4 respectively. Strict was faster than both relaxed modes on the other five workloads.
- **MiniCPM5** generated the repeated edit at **172.1 tok/s** in strict mode against 51.2 for plain. With a cold prompt, the same edit ran at 76.0 and 51.3 respectively.

## Whole-prompt prefill

Each row starts with zero cached prompt tokens and produces 64 output tokens. Rates are input tokens per second over server prompt time. The last column shows that time in seconds for strict. Every mode uses strict prefill. Differences between columns can reflect execution order, expert residency and run-to-run variation.

| Model | Ubatch | Input | Plain | Strict | `:fast` | `:turbo` | Strict s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4 | 2048 | 5,548 | 196.5 | 239.4 | 249.3 | 261.3 | 23.179 |
| Qwen4 | 4096 | 5,548 | — | 233.6 | — | — | 23.749 |
| Nanbeige | 4096 | 2,414 | 455.0 | 418.5 | 441.8 | 433.6 | 5.768 |
| MiniCPM5 | 4096 | 2,129 | 740.3 | 773.8 | 685.6 | 804.9 | 2.751 |
| MiniCPM5 | 4096 | 4,061 | 713.4 | 679.4 | 692.3 | 704.0 | 5.977 |

### Qwen4 prewarm and ubatch check

Each process logged `qwen4-prewarm: complete` before its three-second idle check and first request. The server enabled device prefill for 331 dense W8 linears with fused MoE offload enabled. Each process had a partial expert quota. A layer counts as `all_warm` only when all 256 experts are resident. The server loaded the BF16 DFlash2 file as Q4_K.

| Process | Ubatch | Expert quota | `all_warm` layers | Prewarm s | Host idle |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen4 plain | 2048 | 239/256 | 0/40 | 4.19 | 99.42% |
| Qwen4 DFlash2 | 2048 | 238/256 | 0/40 | 3.83 | 96.73% |
| Qwen4 DFlash2 strict | 4096 | 241/256 | 0/40 | 3.47 | 98.52% |

The content SHA-256 for plain at 2048 and strict at both sizes was `7d188d1ec11c2df60fb3c9412a7ae7919e836103b5d8cbfed62fec6d6f760cc6`. Strict decode averaged 15.1 tok/s at 2048 and 16.1 at 4096 on this prompt.

### MiniCPM5 opt-in W4A8

A separate strict DSpark process at ubatch 4096 used `OXN_W4A8_MOE=auto`. The device reported 27 W4A8 routed layers, 4,347/4,347 resident slots and three sessions. Dense prefill remained W8.

| Run | Input | Cached | Output | Prompt s | Prefill tok/s | Decode tok/s | SHA-256 prefix |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2K cold | 2,129 | 0 | 64 | 2.966 | 717.9 | 52.7 | `485f609d3262` |
| 2K repeat | 2,129 | 0 | 64 | 2.703 | 787.6 | 185.3 | `485f609d3262` |
| 4K cold | 4,061 | 0 | 64 | 6.370 | 637.5 | 44.7 | `aaaaea168a51` |

The 2K repeat recomputed every prompt token in the same process. It matched the first W4A8 response (1/1). All three W4A8 responses differed from default-format plain (0/3 matches). W4A8 changes prefill arithmetic, so the default strict parity count excludes these comparisons. The repeat could still benefit from draft history.

## Decode

Rates are output tokens per second over the full server prediction interval. Input includes the rendered conversation. Each follow-up appended that mode’s first reply and the same second user message. Equal token counts can therefore describe different conversations.

### Qwen4-35B-A3B · `UD-Q4_K_S` + `DFlash2-BF16` · ubatch 2048

| Request | Input | Cached | Output | Plain | Strict | `:fast` | `:turbo` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6K summary | 5,548 | 0 | 64 | 15.7 | 15.1 | 30.4 | 31.9 |
| 6K follow-up | 5,639 | 5,611 | 64 | 24.1 | 22.7 | 28.6 | 26.3 |
| Prose | 44 | 0 | 128 | 29.8 | 37.2 | 29.1 | 43.9 |
| Rust LRU | 53 | 0 | 160 | 29.4 | 43.0 | 58.5 | 43.0 |
| Cold edit | 985 | 0 | 192 | 29.6 | 50.3 | 77.2 | 90.1 |
| Warm edit | 985 | 985 | 192 | 30.6 | 107.2 | 118.4 | 122.0 |

### Nanbeige4.3-3B · `Q6_K` + `Dflash2-Q4_K_M` · ubatch 4096

| Request | Input | Cached | Output | Plain | Strict | `:fast` | `:turbo` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2K summary | 2,414 | 0 | 64 | 14.3 | 30.5 | 15.5 | 19.6 |
| 2K follow-up | 2,510 | 2,477 | 64 | 14.2 | 23.7 | 10.1 | 10.7 |
| Prose | 54 | 0 | 128 | 17.0 | 31.0 | 18.4 | 18.4 |
| Rust LRU | 65 | 0 | 160 | 16.8 | 24.7 | 20.0 | 18.0 |
| Cold edit | 1,066 | 0 | 192 | 15.2 | 46.9 | 35.8 | 39.5 |
| Warm edit | 1,066 | 1,066 | 192 | 15.2 | 89.3 | 102.6 | 90.6 |

#### Loop-1 verification

A separate replay of the Rust LRU request and both edits used the same binary and Nanbeige configuration. GDB counted calls to [`compact_loop1_kv`](https://github.com/oxstack/oxe/blob/cda5b532ee02b4acd6fa1d58b49a6836a7beb8bd/crates/model/src/engine.rs#L4843-L4848). Its [only production call](https://github.com/oxstack/oxe/blob/cda5b532ee02b4acd6fa1d58b49a6836a7beb8bd/crates/model/src/dflash.rs#L19975-L20028) follows Loop-1 verification and lane selection inside the cascade.

| Replay | Strict calls | `:fast` calls | `:turbo` calls |
| --- | ---: | ---: | ---: |
| Rust LRU | 0 | 63 | 62 |
| Cold edit | 0 | 24 | 29 |
| Warm edit | 0 | 0 | 0 |

Both relaxed modes reached the cascade on Rust LRU and the cold edit. Neither warm replay hit this step. The warm-edit speed alone cannot establish which verification path ran. The JSON records per-request breakpoint timestamps in `nanbeige_path_check`. Diagnostic requests are outside all timing, memory and parity tables.

### MiniCPM5-15B-A2.5B · `Q4_K_M` + `DSpark` · ubatch 4096

| Request | Input | Cached | Output | Plain | Strict | `:fast` | `:turbo` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2K summary | 2,129 | 0 | 64 | 37.5 | 47.2 | 49.8 | 56.8 |
| 2K follow-up | 2,222 | 2,192 | 64 | 37.9 | 37.8 | 40.4 | 50.7 |
| 4K methods | 4,061 | 0 | 64 | 52.1 | 45.1 | 56.6 | 49.3 |
| 4K follow-up | 4,154 | 4,124 | 64 | 50.3 | 42.4 | 35.4 | 36.5 |
| Prose | 32 | 0 | 128 | 62.5 | 64.6 | 72.7 | 75.8 |
| Rust LRU | 44 | 0 | 160 | 61.6 | 70.5 | 82.5 | 93.1 |
| Cold edit | 983 | 0 | 192 | 51.3 | 76.0 | 138.0 | 63.1 |
| Warm edit | 983 | 983 | 192 | 51.2 | 172.1 | 202.6 | 170.6 |

## Correctness and cache isolation

Each plain control ran in a separate process with `--spec-type none`. Strict comparisons required identical canonical request, assistant content and complete assistant message SHA-256 values, token usage and finish reason. The API returned text and counts, so these checks do not establish raw token-ID or logit equality.

| Model | Ubatch | Strict vs plain | Switches | `:fast` vs plain | `:turbo` vs plain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen4 | 2048 | 6/6 | 2/2 | 3/6 | 2/5 |
| Nanbeige | 4096 | 6/6 | 2/2 | 0/5 | 1/6 |
| MiniCPM5 | 4096 | 8/8 | 3/3 | 0/6 | 0/6 |
| Qwen4 vs 2048 plain | 4096 | 1/1 | — | — | — |

The relaxed columns count identical content hashes only where the input message history matched plain. They exclude follow-ups whose first reply changed. Both relaxed modes trade exactness for speed.

### Same-process `:turbo` to strict replay

Each strict replay kept the turbo process, session and input messages. For all four follow-ups, strict stopped at the first prompt boundary and excluded 63 cached tokens from the turbo answer. A subsequent `"speculative": false` request checked the same history on the restored strict cache. The three edit controls came from the independent plain warm runs.

| Model | Replay | Turbo cached | Reuse limit | Strict cached | Control SHA-256 |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen4 | 6K follow-up | 5,611 | 5,548 | 5,548 | Match |
| Qwen4 | Warm edit | 985 | 985 | 985 | Match |
| Nanbeige | 2K follow-up | 2,477 | 2,414 | 2,414 | Match |
| Nanbeige | Warm edit | 1,066 | 1,066 | 1,066 | Match |
| MiniCPM5 | 2K follow-up | 2,192 | 2,129 | 2,129 | Match |
| MiniCPM5 | 4K follow-up | 4,124 | 4,061 | 4,061 | Match |
| MiniCPM5 | Warm edit | 983 | 983 | 983 | Match |

## Memory, HTTP overhead and idle CPU

Peak is the largest sampled Linux `VmHWM` in GiB after a response or the idle interval. This process measurement excludes separate device allocations. Across 84 main requests, the median HTTP overhead beyond server prompt and prediction time was **1.122 ms**.

| Process | Ubatch | Main | Probes | Peak GiB | Median ms | Idle ticks | Idle CPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4 plain | 2048 | 6 | 0 | 19.54 | 1.371 | 0 | 0.000% |
| Qwen4 DFlash2 | 2048 | 18 | 3 | 20.66 | 1.056 | 1 | 0.333% |
| Qwen4 DFlash2 strict | 4096 | 1 | 0 | 20.36 | 2.556 | 0 | 0.000% |
| Nanbeige plain | 4096 | 6 | 0 | 5.59 | 1.137 | 0 | 0.000% |
| Nanbeige DFlash2 | 4096 | 18 | 3 | 7.28 | 1.142 | 0 | 0.000% |
| MiniCPM5 plain | 4096 | 8 | 0 | 11.06 | 0.997 | 0 | 0.000% |
| MiniCPM5 DSpark | 4096 | 24 | 5 | 12.21 | 1.113 | 0 | 0.000% |
| MiniCPM5 DSpark W4A8 | 4096 | 3 | 0 | 11.94 | 2.117 | 0 | 0.000% |

- Each non-streamed request used a fresh connection. Wall time ran from after JSON encoding until the complete response arrived. Added time equals wall time minus `prompt_ms + predicted_ms`. The table excludes the 11 isolation probes from medians. The JSON also includes medians with probes.
- After 1.5 seconds to settle, the harness measured process user and system ticks across all threads for three seconds at 100 ticks/s. Idle CPU is a percentage of one core. Zero means no tick registered in that interval.
- The minimum host idle reading before a model load or main mode was 96.73% over three seconds. All eight servers reported zero swap. The scope recorded zero OOM events.

## Reproduction

The measured [PR #93](https://github.com/oxstack/oxe/pull/93) build includes [`dffe69b`](https://github.com/oxstack/oxe/commit/dffe69b27b36d4d71c4288e99d32f3f5ff540c05) and the [`cda5b53` verification change](https://github.com/oxstack/oxe/blob/cda5b532ee02b4acd6fa1d58b49a6836a7beb8bd/crates/model/src/engine.rs#L2508-L2514). Both binaries reported `0.5.18`. All three models used the same rebuilt binaries on Linux AArch64 7.3.6-47-omarchy with 30.72 GiB visible, USB power online, `schedutil`, a 3.4176 GHz ceiling and boost disabled. The build used Rust 1.100.1, GCC 16.1.1, Oryon code generation and the local production ggml libraries.

```sh
FASTRPC_INC=/usr/include/fastrpc cargo build --release --locked --features flash,flash-npu-device -p server -p oxe-cli
export FASTRPC_LIB=/usr/lib/libcdsprpc.so
export DSP_LIBRARY_PATH="$HOME/.local/lib/oxe/dsp;/usr/share/qcom/hexagon/v73"
export OXN_ATTENDED=1 OXE_NPU_STRICT=1 OXE_BATCH_MAX_SEQS=1
```

- The harness waited for disk trim to finish, stopped `oxe.service` and used a serial `systemd-run --user --scope` with `MemorySwapMax=0`, `SendSIGKILL=no` and `TimeoutStopSec=infinity`. Each measured process received SIGTERM, logged accelerator release and exited with status zero. The harness restored the service after the sweep and after the separate diagnostics.
- Common options were `--ctx-size 16384 --oxe-npu-prefill device --spec-draft-n-max 7 --no-idle-reprefill`. Qwen4 also used `OXE_PREWARM=1`. No explicit NPU verification override or disk prefix store was configured. Short prompts can stay on CPU.
- The main draft process for each model served `lab`, `lab:fast` and `lab:turbo` in that order. The unsuffixed alias selects strict. Each primary mode ran its long prompt and follow-up pairs, prose, Rust LRU, then cold and warm edits. The JSON records the full order including probes, process arguments and model filenames.
- Requests used `POST /v1/chat/completions`, `temperature=0.0`, `stream=false` and `chat_template_kwargs={"enable_thinking":false}`. EOS remained enabled. Every measured response reached its output limit. Cold requests used `cache_prompt=false`. Warm edits and follow-ups enabled reuse and retained the pair’s `X-Oxe-Session`. OS file caches remained intact.

### Matched user messages

The [v0.5.18 source](https://github.com/oxstack/oxe/blob/b019b8c8db4b0bbfcad5f2d2afaafa4f710d8d26/crates/server/src/workspace_sam.rs) came from `git show v0.5.18:crates/server/src/workspace_sam.rs`. For the code excerpts, the harness decoded the source as UTF-8 and inserted the first N Unicode characters into each template. All seven user messages matched the [prior v0.5.18 / llama.cpp definitions](https://github.com/oxstack/oxe/blob/255ad99e5933f1b9a55226380fba733d71ef73a4/docs/lab-notes/V0519-X-ELITE-SHOWCASE.json) by SHA-256. The only request-body differences from the prior sweep were follow-ups containing newly generated replies. Labels such as 6K identify workloads. The tables give actual token counts.

| User message | Source characters | UTF-8 bytes | Output limit | SHA-256 prefix |
| --- | ---: | ---: | ---: | ---: |
| prose | — | 122 | 128 | `bfa66d8deb39` |
| code | — | 126 | 160 | `941af57c0136` |
| edit | 3200 | 3,363 | 192 | `7600a3ac7651` |
| turn2 | — | 66 | 64 | `17b254621683` |
| prefill2k | 7200 | 7,283 | 64 | `2940115165b0` |
| prefill4k | 14500 | 14,576 | 64 | `e6ae86843965` |
| prefill6k | 20000 | 20,083 | 64 | `82419099e65f` |
