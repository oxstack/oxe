# Apple M4 Pro live Metal prefill, Wave 2

**Keep the current default.** Metal prompt projections improved Nanbeige prefill by 16.0% over the same binary with offload disabled. MiniCPM5 slowed down and Qwen4 was close to unchanged. llama.cpp Metal led all four whole-prompt summary comparisons. Oxe won warm wall time on all three edits and cold wall time on Qwen4. Strict warm-edit decode was 2.27× to 3.88× as fast as llama.cpp Metal.

[Implementation](https://github.com/oxstack/oxe/commit/33cf17fd81ec7bf1b3ac0e7e64cd32782e7b60d2) · [HTTP timings, memory and SHA-256 digests](V071-APPLE-M4-PRO-METAL-PREFILL-WAVE2.json) · [Wave 1](V071-APPLE-M4-PRO-METAL-PREFILL.md)

## Live HTTP results

Apple M4 Pro, 8 performance and 4 efficiency cores, 48 GiB unified memory, macOS 27.2.1 arm64. Development build. Each pair is **oxe strict / llama.cpp Metal**. PP covers every uncached prompt token. TG is generation throughput. Wall time covers the entire non-streaming HTTP request, including both phases. Each measurement is a single run. Cold means an uncached request on a loaded server. Warm repeats the identical edit with cache reuse enabled. The OS file cache stayed warm.

| Model | Task | Input / output tokens | PP tok/s | TG tok/s | Wall ms |
|---|---|---:|---:|---:|---:|
| MiniCPM5 | Summary | 2,129 / 64 | 285.9 / 890.0 | 49.6 / 86.9 | 8,740 / 3,122 |
| MiniCPM5 | Prose | 32 / 128 | 214.9 / 324.2 | 103.4 / 96.8 | 1,387 / 1,411 |
| MiniCPM5 | Rust LRU | 44 / 160 | 264.5 / 374.6 | 105.1 / 96.1 | 1,738 / 1,773 |
| MiniCPM5 | Cold edit | 983 / 192 | 347.4 / 916.4 | 127.4 / 92.0 | 4,353 / 3,152 |
| MiniCPM5 | Warm edit | 983 / 192 | — / 75.5 | 207.3 / 91.3 | 955 / 2,109 |
| MiniCPM5 | Summary | 3,942 / 64 | 279.8 / 823.1 | 74.7 / 81.9 | 14,965 / 5,565 |
| Qwen4 | Summary | 5,548 / 64 | 209.2 / 556.2 | 64.5 / 41.9 | 27,509 / 11,483 |
| Qwen4 | Prose | 44 / 128 | 177.5 / 134.0 | 49.5 / 42.9 | 2,836 / 3,290 |
| Qwen4 | Rust LRU | 53 / 160 | 186.1 / 168.2 | 67.3 / 42.9 | 2,663 / 4,023 |
| Qwen4 | Cold edit | 985 / 192 | 278.7 / 566.8 | 155.1 / 42.4 | 4,775 / 6,247 |
| Qwen4 | Warm edit | 985 / 192 | — / 83.5 | 164.3 / 42.3 | 1,171 / 4,562 |
| Nanbeige | Summary | 2,414 / 64 | 167.9 / 346.1 | 32.7 / 32.8 | 16,337 / 8,901 |
| Nanbeige | Prose | 54 / 128 | 123.0 / 303.7 | 40.4 / 35.7 | 3,606 / 3,733 |
| Nanbeige | Rust LRU | 65 / 160 | 116.6 / 251.5 | 35.1 / 35.2 | 5,119 / 4,775 |
| Nanbeige | Cold edit | 1,066 / 192 | 191.5 / 347.4 | 54.4 / 34.6 | 9,099 / 8,598 |
| Nanbeige | Warm edit | 1,066 / 192 | — / 33.2 | 90.0 / 34.4 | 2,135 / 5,585 |

Oxe reused the entire edit prompt. llama.cpp processed one remaining token for MiniCPM5 and Nanbeige and four for Qwen4. The warm PP values describe only that remainder.

## Same-build control

The control kept the same draft and ran strict requests only, with `OXE_METAL_PREFILL=0`. These rows are recorded as `*-auto` in the JSON. The opt-in runs are `*-spec`. All 16 strict response hashes also agreed between these two series.

| Model and prompt | Off PP | On PP | Off cold edit TG | On cold edit TG | Off warm edit TG | On warm edit TG |
|---|---:|---:|---:|---:|---:|---:|
| MiniCPM5 2,129 | 353.3 | 285.9 | 125.9 | 127.4 | 220.5 | 207.3 |
| MiniCPM5 3,942 | 292.5 | 279.8 | — | — | — | — |
| Qwen4 5,548 | 212.3 | 209.2 | 153.7 | 155.1 | 167.5 | 164.3 |
| Nanbeige 2,414 | 144.8 | 167.9 | 57.5 | 54.4 | 94.3 | 90.0 |

Warm-edit generation measured lower in each opt-in process. These requests ran no prompt projections. Single runs cannot distinguish scheduling variation from a persistent effect of enabling Metal. The no-regression requirement remains unverified. Nanbeige cold wall time improved from 10,145 to 9,099 ms, still above llama.cpp’s 8,598 ms.

## Process footprint

RSS captures the maximum reported by wait4 from startup to shutdown and can omit GPU allocations. The speculative server processed strict, fast and turbo requests in one process. Idle CPU is the change in process CPU time over five seconds after settling for one second. The measurement has a resolution of 0.2 percentage points.

| Model | oxe plain GiB | oxe with draft GiB | llama Metal GiB | Idle CPU with draft |
|---|---:|---:|---:|---:|
| MiniCPM5 | 11.20 | 12.25 | 9.08 | 0.0% |
| Qwen4 | 21.61 | 23.13 | 22.36 | 0.0% |
| Nanbeige | 4.64 | 6.34 | 6.38 | 0.0% |

Across 48 requests with drafts, median queue time was 0.010 ms, chat rendering took 0.073 ms and tokenization took 0.007 ms. These direct HTTP measurements exclude proxy and SSE costs.

## Correctness

**16/16 strict responses matched plain CPU on the same build.** The runner compared compact request SHA-256, assistant UTF-8 content SHA-256, finish reason and usage. The JSON also includes fast and turbo runs. Their relaxed decode policies can change generated text.

A separate logit audit used the four summaries and plain generation with the draft disabled. The server hashed all vocabulary logits as little-endian FP32 values at each generated position with `OXE_TRIPLE_AUDIT=1`. Each digest matched the CPU control. The 256 rows therefore have **max absolute difference 0, mean KL 0 and top-1 agreement 256/256** by byte identity. Both sides ran the same final binary. During development the first Qwen4 submission had only 1,432 rows. Raising the eligibility limit from 2,048 to 4,096 admitted the full first graph pass. These audits cover the observed greedy trajectories only. They do not establish parity for sampling, every possible prompt or intermediate KV bytes.

## What ran

`OXE_METAL_PREFILL=1` with `OXE_METAL=auto` gives Metal a column range of eligible prompt projections. CPU workers calculate disjoint columns. One command buffer groups the selected projections at each eligible phase. The engine waits for completion before publishing the results and recomputes failed groups on CPU. The encoder maps packed weights and eligible large activation buffers directly. It still stages results and limits each submission to 64 MiB of activations and outputs.

Each SIMD group handles a 32-by-32 output tile. Half operands hold integer codes exactly. Even the largest 32-element Q8_0 dot has magnitude at most 524,288, well within exact FP32 integer range. The kernel applies Q4_K minimum corrections and Q6_K scales in integer arithmetic, then reproduces the CPU's block update order. A hardware test compared complete and partial tiles bit for bit with CPU GEMM.

MiniCPM5 and Nanbeige use the model engine's dense projection scheduler. Qwen4 uses a Q8_0 strip inside the production ggml graph. Its live prefill uses a chunked recurrence, so the Wave 1 single-step GDN comparison does not qualify a replacement. CPU workers retain attention, routed experts, KV and recurrent state. The design still synchronizes at projection boundaries and leaves much of each layer on CPU. The standalone FP16 graph and approximate acceptance paths are excluded from strict prefill.

## Reproduction

1. Build the pinned implementation with the [production ggml archive](V070-MACOS-APPLE-M4-PRO.md) and `cargo build --release --locked -p server --features flash --bin oxe-server`. Check `otool -L target/release/oxe-server` for system-only dependencies. Build [llama.cpp](https://github.com/ggml-org/llama.cpp/commit/a4b2f3b199bf8aef260b04c13ddddad32225a0ea) in Release with native CPU and Metal.
2. Use the [original manifest](V070-APPLE-M4-PRO-VS-LLAMACPP.json) for model files, server arguments, prompts and request options. Use MiniCPM5-15B-A2.5B Q4_K_M with DSpark, Nanbeige4.3-3B Q6_K with DFlash2 Q4_K_M and Qwen4-35B-A3B UD-Q4_K_S with DFlash2 BF16. Use the primary prewarmed Qwen4 entries and wait for all 40 layers. Set `OXE_METAL_PREFILL=1` only for the speculative oxe process. Keep plain CPU at `OXE_METAL=off`. Start one server at a time.
3. Follow [Wave 1](V071-APPLE-M4-PRO-METAL-PREFILL.md#reproduction) including the 14,000-character MiniCPM5 extension, separate sessions by mode and workload, temperature zero and identical cold and warm edit inputs. Verify compact sorted-key UTF-8 request digests against the JSON. For the separate audit, repeat the summaries without drafts, first with the Metal override and then with Metal off.
