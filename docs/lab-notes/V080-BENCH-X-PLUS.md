# oxe v0.8.0 candidate on Snapdragon X Plus 8c

[Measured commit ff74bc3](https://github.com/oxstack/oxe/commit/ff74bc36b5f5317011fa4bbc28d2b5c160bc0087) · [Raw samples, hashes, arguments and comparisons](V080-BENCH-X-PLUS.json) · 16 December 2026

**All 48 strict greedy responses matched plain decoding.** Qwen4 used its built-in draft head without a separate draft model. Its warm edit ranged from 40.87 to 97.38 tok/s across the three runs. Expert quotas were 223, 224 and 229 of 256 per layer, versus 246 for plain. The remaining experts can require storage reads. The sweep does not isolate the effect of quota on speed.

## Strict chat throughput

Each rate shows **median / arithmetic mean** in tok/s across three fresh servers. The input count includes cached tokens. Prefill covers every newly evaluated token across all microbatches. Warm edits reuse the entire prompt and have no prefill rate. Decode uses the server's predicted tokens per second. HTTP shows median loopback wall time through JSON parsing, excluding server startup.

| Model | Task | Input / cached / output | Prefill | Decode | HTTP ms |
|---|---|---:|---:|---:|---:|
| MiniCPM5 | Summary | 2129 / 0 / 64 | 518.23 / 523.60 | 42.85 / 42.70 | 5612 |
| MiniCPM5 | Prose | 32 / 0 / 128 | 152.93 / 142.24 | 58.13 / 60.02 | 2412 |
| MiniCPM5 | Code | 44 / 0 / 160 | 119.53 / 119.34 | 67.14 / 65.85 | 2752 |
| MiniCPM5 | Cold edit | 983 / 0 / 192 | 629.67 / 613.59 | 68.92 / 68.49 | 4426 |
| MiniCPM5 | Warm edit | 983 / 983 / 192 | — | 187.76 / 186.70 | 1024 |
| MiniCPM5 | Prose T=0.6 | 32 / 0 / 128 | 159.90 / 159.98 | 54.13 / 53.92 | 2566 |
| Nanbeige | Summary | 2414 / 0 / 64 | 327.60 / 327.83 | 24.79 / 24.64 | 9955 |
| Nanbeige | Prose | 54 / 0 / 128 | 106.28 / 104.48 | 28.54 / 28.69 | 4984 |
| Nanbeige | Code | 65 / 0 / 160 | 81.54 / 73.61 | 24.21 / 24.16 | 7839 |
| Nanbeige | Cold edit | 1066 / 0 / 192 | 337.81 / 328.11 | 44.50 / 44.40 | 7473 |
| Nanbeige | Warm edit | 1066 / 1066 / 192 | — | 83.00 / 67.75 | 2315 |
| Nanbeige | Prose T=0.6 | 54 / 0 / 128 | 106.79 / 85.45 | 23.97 / 21.39 | 5848 |
| Qwen4 | 4K | 4096 / 0 / 64 | 177.21 / 180.08 | 17.79 / 18.27 | 26905 |
| Qwen4 | 16K | 16384 / 0 / 64 | 200.79 / 205.27 | 19.72 / 20.24 | 85028 |
| Qwen4 | Prose | 44 / 0 / 128 | 25.36 / 25.26 | 30.44 / 29.31 | 5941 |
| Qwen4 | Code | 53 / 0 / 160 | 33.77 / 34.89 | 28.49 / 29.23 | 7188 |
| Qwen4 | Cold edit | 985 / 0 / 192 | 153.27 / 157.38 | 36.48 / 37.91 | 11063 |
| Qwen4 | Warm edit | 985 / 985 / 192 | — | 66.50 / 68.25 | 2897 |
| Qwen4 | Prose T=0.6 | 44 / 0 / 128 | 28.83 / 25.97 | 26.31 / 26.11 | 6393 |

## Memory and latency

| Model | Greedy matches | Strict peak GiB | Plain peak GiB | Max idle CPU | Tokenize ms | HTTP residual ms |
|---|---:|---:|---:|---:|---:|---:|
| MiniCPM5 | 15/15 | 10.84 | 9.78 | 0.00% | 0.035 | 1.142 |
| Nanbeige | 15/15 | 7.21 | 5.52 | 0.00% | 0.090 | 1.197 |
| Qwen4 | 18/18 | 19.86 | 19.92 | 0.00% | 0.053 | 1.397 |

Peak RSS uses server VmHWM, including file-backed pages and excluding separately allocated DSP memory. The benchmark scope ran under MemorySwapMax=0. Its swap peak and all server VmSwap samples were 0 B. Other host processes used swap and host swap usage rose during the sweep. The zero-swap result applies only to the benchmark. Idle CPU is the largest three-second post-run sample as a percentage of one core. Latencies are medians across speculative requests. The residual subtracts server prompt and decode time from wall time and includes client overhead. The client used nonstreaming chat directly, without a proxy.

The first MiniCPM5 control stopped after one request because the harness misread a memory field. The first Qwen4 control stopped after 4K during 16K input calibration. Both exited cleanly and were rerun in full. The report excludes both partial attempts.

## Reproduction

- Linux aarch64, 32 GiB installed, 2 GiB CMA, schedutil. The pinned workspace declares 0.7.2. Both locked release builds used OX_BUILD_VERSION=0.8.0, Rust 1.100.1 and the repository's Oryon configuration. The server used flash and flash-npu-device with verified cached production ggml archives and the pinned open FastRPC headers.
- A fresh Zero-SDK Open-LLVM v73 skeleton passed the T0 check on 100 symbols with zero HVX instructions. A live CDSP echo and capability probe confirmed 8 MiB VTCM, W4A8, W8A8 and W8A8 SwiGLU. DSP_LIBRARY_PATH selected the fresh skeleton first and the system shell second. FASTRPC_LIB selected libcdsprpc.so. OXN_ATTENDED, OXE_NPU_STRICT and OXE_BATCH_MAX_SEQS were each 1. The server used automatic NPU prefill, microbatch 2,048 and disabled idle reprefill.
- MiniCPM5-15B-A2.5B Q4_K_M used DSpark plus SAM. Nanbeige4.3-3B Q6_K used DFlash2 Q4_K_M plus SAM. Both used 16,384 context and depth seven. Qwen4-35B-A3B UD-Q4_K_S used 18,432 context and OXE_PREWARM=1. The Qwen4 target ships here as two GGUF shards. Its built-in blk.40 head ran at default depth three with widened SAM. The argument `--draft-model none` excludes external DFlash2. All passes waited for expert prewarm to finish.
- Each model ran once with `--spec-type none` and three times with speculation. Each process handled the listed tasks in order. Only speculative passes included sampled prose. The isolated loopback servers shut down by SIGTERM with an exit wait. The existing service stayed in place and returned HTTP 200 before and after the sweep.
- Use [Wave 5 request construction](../../tools/lab/macos/tiers.py) and [prompt templates](V070-APPLE-M4-PRO-VS-LLAMACPP.json) with [frozen Rust source](https://github.com/oxstack/oxe/blob/v0.5.18/crates/server/src/workspace_sam.rs). Use the prefill2k template for all summaries. MiniCPM5 and Nanbeige take 7,200 Unicode characters. For Qwen4, concatenate the source twice and take the slice_chars prefix recorded per row, appending the recorded suffix before inserting it into the template (a period for 16K only). The apply-template count includes the chat wrapper. Edits share a session and identical text. Only the repeat enables cache_prompt. Sampled prose uses the prose body with temperature 0.6 and seeds 801, 802 and 803 in order.
- Every greedy comparison checks request, UTF-8 assistant content and complete assistant message SHA-256, finish reason and full usage against the same case on the plain server. JSON hashes use sorted keys, compact separators and unescaped UTF-8. These checks measure visible greedy output parity. They cannot establish zero ULP logit differences, hidden token identity or distributional equivalence at positive temperature. Sampled rows measure throughput only.
