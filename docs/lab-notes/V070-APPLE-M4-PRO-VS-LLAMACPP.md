# oxe v0.7.0 vs llama.cpp on macOS

Apple M4 Pro (12-core: 8P+4E, 48 GiB unified RAM, macOS arm64) · [Raw timings, arguments and SHA-256 digests](V070-APPLE-M4-PRO-VS-LLAMACPP.json)

**Strict matched plain CPU on 15/15 greedy responses.** Metal led whole-summary prefill on every model. Strict decoded all six edits faster than either llama.cpp backend, but prompt time changed the cold result.

From HTTP request to complete response, Metal finished the cold Nanbeige and MiniCPM5 edits in 8.32 and 3.10 seconds versus 9.95 and 4.18 for strict. Qwen4 strict took 4.97 seconds versus 6.14 on Metal. Repeating those same edits took 2.05, 0.93 and 1.20 seconds respectively for strict versus 5.47, 2.07 and 4.51 on Metal.

Each rate is one run in tok/s using the server’s own counters. Summary PP covers the full uncached prompt (2,414, 2,129 and 5,548 tokens in table order). Summary TG covers 64 generated tokens. Other speed rows measure decode for prose (128), LRU (160) and edits (192 each). Small differences may reflect run variation. Draft names apply only to the three speculative oxe columns.

## Nanbeige4.3-3B Q6_K + DFlash2 Q4_K_M

| Workload | Plain | Strict | :fast | :turbo | llama CPU | llama Metal |
|---|---:|---:|---:|---:|---:|---:|
| Summary PP | 158.1 | 144.2 | 146.5 | 147.0 | 85.3 | 342.5 |
| Summary TG | 31.8 | 26.9 | 28.6 | 32.9 | 17.7 | 32.9 |
| Prose | 36.8 | 41.9 | 30.7 | 28.8 | 30.2 | 36.4 |
| Fresh Rust LRU | 36.7 | 37.6 | 29.9 | 31.1 | 30.4 | 36.4 |
| Cold Rust edit | 34.2 | 55.9 | 53.8 | 50.7 | 24.2 | 35.1 |
| Warm Rust edit | 34.1 | 93.9 | 100.2 | 99.1 | 23.5 | 35.1 |
| Peak RSS (GiB) | 4.64 | 6.21 | 6.21 | 6.21 | 9.24 | 6.43 |

## MiniCPM5-15B-A2.5B Q4_K_M + DSpark

| Workload | Plain | Strict | :fast | :turbo | llama CPU | llama Metal |
|---|---:|---:|---:|---:|---:|---:|
| Summary PP | 337.1 | 323.7 | 344.3 | 327.3 | 180.3 | 820.9 |
| Summary TG | 77.4 | 53.0 | 62.6 | 65.0 | 60.3 | 84.2 |
| Prose | 122.6 | 114.4 | 141.0 | 105.3 | 92.6 | 98.9 |
| Fresh Rust LRU | 120.7 | 110.3 | 123.3 | 105.8 | 91.5 | 97.8 |
| Cold Rust edit | 93.8 | 117.3 | 162.7 | 103.8 | 71.9 | 93.6 |
| Warm Rust edit | 94.8 | 207.1 | 175.4 | 170.2 | 71.4 | 93.1 |
| Peak RSS (GiB) | 9.83 | 10.64 | 10.64 | 10.64 | 17.78 | 9.13 |

## Qwen4-35B-A3B UD-Q4_K_S + DFlash2 BF16

| Workload | Plain | Strict | :fast | :turbo | llama CPU | llama Metal |
|---|---:|---:|---:|---:|---:|---:|
| Summary PP | 239.5 | 248.7 | 248.6 | 250.3 | 109.7 | 531.4 |
| Summary TG | 30.8 | 58.2 | 81.0 | 88.5 | 19.8 | 41.4 |
| Prose | 30.9 | 58.4 | 73.8 | 59.4 | 39.8 | 43.7 |
| Fresh Rust LRU | 31.5 | 70.9 | 91.4 | 76.9 | 41.8 | 43.7 |
| Cold Rust edit | 31.2 | 147.9 | 150.7 | 163.0 | 41.6 | 43.1 |
| Warm Rust edit | 31.3 | 160.2 | 162.7 | 167.7 | 42.0 | 42.8 |
| Peak RSS (GiB) | 21.43 | 23.11 | 23.11 | 23.11 | 37.24 | 22.42 |

## Reproduction

- Build [oxe v0.7.0](https://github.com/oxstack/oxe/commit/23cf397a257f3be137d6a7fd8fc401727914c9f6) with the [production ggml cache](V070-MACOS-APPLE-M4-PRO.md) and `cargo build --release --locked -p server --bin oxe-server --features flash`. Build the CLI with `cargo build --release --locked -p oxe-cli --bin oxe`. The server reported 0.7.0. Cargo linked static OpenMP, `nm` found a defined `_omp_get_num_threads` and `otool -L` showed only system dependencies.
- Build [upstream llama.cpp](https://github.com/ggml-org/llama.cpp/commit/a4b2f3b199bf8aef260b04c13ddddad32225a0ea) with `-DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_METAL=ON`. Use eight threads for both stages, matching the performance-core count. macOS schedules them. CPU used `-ngl 0 --device none --no-op-offload`. Metal used `-ngl 99`. Separate startups with `-lv 4` confirmed 45/45, 29/29 and 42/42 layers offloaded respectively.
- Start one server at a time with the JSON arguments and a 16,384-token context. Substitute the matching GGUF paths for basenames. Plain used `OXE_METAL=off` without a draft. Strict, `:fast` and `:turbo` used one resident process per model in that order with `OXE_METAL=auto` (CPU with eligible SME2 acceleration). The relaxed modes can change generated text. Prompt processing stays strict.
- Use the JSON templates and first 7,200 characters for the two smaller summaries, 20,000 for Qwen4 and 3,200 for edits from [v0.5.18 workspace_sam.rs](https://github.com/oxstack/oxe/blob/b019b8c8db4b0bbfcad5f2d2afaafa4f710d8d26/crates/server/src/workspace_sam.rs). POST one user message to `/v1/chat/completions` with the recorded alias, temperature 0, streaming off and `chat_template_kwargs.enable_thinking=false`. Use a fresh `X-Oxe-Session` per mode and workload. Repeat the identical edit in the same session, switching `cache_prompt` from false to true. oxe reused the whole edit. llama.cpp evaluated one remaining token on Nanbeige and MiniCPM5, four on Qwen4.
- Hash raw UTF-8 assistant content and compact sorted-key UTF-8 request JSON with literal Unicode. Compare each strict response with its plain control, including usage and finish reason. This verifies greedy response text on these requests only. Token IDs, logits, sampling and cross-engine output equality were outside the test.
- Qwen4 used the resident expert cache. The primary oxe runs waited for all 40 layers to finish prewarming. The JSON retains the earlier runs started at server readiness under `initial-qwen-*`. No OS cache flush. Peak RSS is Darwin `wait4` maximum process RSS in bytes divided by 2³⁰, including startup. The three draft columns share one peak. GPU allocations can fall outside RSS, so these figures cannot establish total unified memory use.
