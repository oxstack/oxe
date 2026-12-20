# oxe v0.9.0 on Snapdragon X Plus 8c

[Measured 5ca5967b](https://github.com/oxstack/oxe/commit/5ca5967bd63b03dc52715db1190c5e411130f2c3) · [v0.8.0 baseline](V080-BENCH-X-PLUS.md) · [Raw samples, controls and hashes](V090-SNAPDRAGON-X-PLUS-FINAL.json) · 2026-12-17

**The zero-regression check failed.** Both settings passed 48/48 strict greedy comparisons against their own plain controls. With automatic batching, every MiniCPM5 and Nanbeige repeat edit reevaluated the entire prompt. Median HTTP time rose from 1,024 to 2,769 ms and from 2,315 to 5,909 ms respectively. The two cross-version plain comparisons that differed changed only cached-token usage. Assistant hashes matched.

Setting `OXE_BATCH_MAX_SEQS=1` restored full reuse with the same 250 ms quantum. The default repeats are cache misses, so compare end-to-end latency before interpreting decode speed. Nanbeige showed the same behavior with no host swap-outs across its sweep. The fixed-sequence 0 ms versus 250 ms replays moved in both directions across tasks. They do not establish a general fairness penalty. Several rates remained more than 5% below baseline even at one sequence.

Qwen4 reused all 985 tokens in both sweeps. Prewarm finished on all nine starts. Completion covered the configured quota, with zero of 40 layers reporting all experts warm. Default quotas were 200 for plain and 215, 216, 223 for speculative runs. Single-sequence quotas were 235 and 229, 232, 233 respectively, with 226 for FIFO. The baseline had 246 and 223, 224, 229 out of 256. Single-sequence repeat decode ranged from 38.70 to 99.07 tok/s. Host paging, changing quotas and fixed run order limit attribution of throughput changes to code.

## Baseline settings with OXE_BATCH_MAX_SEQS=1

Median tok/s across three fresh speculative servers. Percentages compare with v0.8.0 at one sequence. HTTP is median loopback time in milliseconds. Input includes reused tokens. Prefill covers all newly evaluated tokens.

| Model | Task | Input / cached / output | 0.8 prefill | 0.9 prefill | 0.8 decode | 0.9 decode | 0.8 HTTP | 0.9 HTTP |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| MiniCPM5 | Summary | 2129 / 0 / 64 | 518.23 | 437.94 (-15.5%) | 42.85 | 42.60 (-0.6%) | 5612 | 6511 |
| MiniCPM5 | Prose | 32 / 0 / 128 | 152.93 | 156.69 (+2.5%) | 58.13 | 57.36 (-1.3%) | 2412 | 2436 |
| MiniCPM5 | Code | 44 / 0 / 160 | 119.53 | 115.11 (-3.7%) | 67.14 | 62.42 (-7.0%) | 2752 | 3002 |
| MiniCPM5 | Cold edit | 983 / 0 / 192 | 629.67 | 579.73 (-7.9%) | 68.92 | 62.56 (-9.2%) | 4426 | 4726 |
| MiniCPM5 | Repeat edit | 983 / 983 / 192 | — | — | 187.76 | 184.68 (-1.6%) | 1024 | 1041 |
| MiniCPM5 | Prose T=0.6 | 32 / 0 / 128 | 159.90 | 158.76 (-0.7%) | 54.13 | 45.21 (-16.5%) | 2566 | 3032 |
| Nanbeige | Summary | 2414 / 0 / 64 | 327.60 | 299.18 (-8.7%) | 24.79 | 23.12 (-6.7%) | 9955 | 10985 |
| Nanbeige | Prose | 54 / 0 / 128 | 106.28 | 103.11 (-3.0%) | 28.54 | 26.96 (-5.5%) | 4984 | 5248 |
| Nanbeige | Code | 65 / 0 / 160 | 81.54 | 80.18 (-1.7%) | 24.21 | 23.41 (-3.3%) | 7839 | 7623 |
| Nanbeige | Cold edit | 1066 / 0 / 192 | 337.81 | 312.92 (-7.4%) | 44.50 | 42.15 (-5.3%) | 7473 | 7964 |
| Nanbeige | Repeat edit | 1066 / 1066 / 192 | — | — | 83.00 | 73.34 (-11.6%) | 2315 | 2619 |
| Nanbeige | Prose T=0.6 | 54 / 0 / 128 | 106.79 | 106.10 (-0.6%) | 23.97 | 21.96 (-8.4%) | 5848 | 6347 |
| Qwen4 | 4K | 4096 / 0 / 64 | 177.21 | 195.67 (+10.4%) | 17.79 | 22.12 (+24.4%) | 26905 | 23775 |
| Qwen4 | 16K | 16384 / 0 / 64 | 200.79 | 208.18 (+3.7%) | 19.72 | 25.31 (+28.3%) | 85028 | 81462 |
| Qwen4 | Prose | 44 / 0 / 128 | 25.36 | 27.18 (+7.1%) | 30.44 | 31.62 (+3.9%) | 5941 | 5668 |
| Qwen4 | Code | 53 / 0 / 160 | 33.77 | 40.10 (+18.7%) | 28.49 | 32.77 (+15.0%) | 7188 | 6140 |
| Qwen4 | Cold edit | 985 / 0 / 192 | 153.27 | 171.09 (+11.6%) | 36.48 | 34.15 (-6.4%) | 11063 | 11164 |
| Qwen4 | Repeat edit | 985 / 985 / 192 | — | — | 66.50 | 38.83 (-41.6%) | 2897 | 4954 |
| Qwen4 | Prose T=0.6 | 44 / 0 / 128 | 28.83 | 38.30 (+32.8%) | 26.31 | 33.37 (+26.9%) | 6393 | 4984 |

## Shipping defaults with automatic batching

Median tok/s across three fresh speculative servers. Percentages compare with v0.8.0 at one sequence. HTTP is median loopback time in milliseconds. Input includes reused tokens. Prefill covers all newly evaluated tokens.

| Model | Task | Input / cached / output | 0.8 prefill | 0.9 prefill | 0.8 decode | 0.9 decode | 0.8 HTTP | 0.9 HTTP |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| MiniCPM5 | Summary | 2129 / 0 / 64 | 518.23 | 507.22 (-2.1%) | 42.85 | 39.03 (-8.9%) | 5612 | 5840 |
| MiniCPM5 | Prose | 32 / 0 / 128 | 152.93 | 160.53 (+5.0%) | 58.13 | 60.07 (+3.3%) | 2412 | 2334 |
| MiniCPM5 | Code | 44 / 0 / 160 | 119.53 | 127.91 (+7.0%) | 67.14 | 65.77 (-2.0%) | 2752 | 2778 |
| MiniCPM5 | Cold edit | 983 / 0 / 192 | 629.67 | 612.61 (-2.7%) | 68.92 | 57.86 (-16.1%) | 4426 | 4967 |
| MiniCPM5 | Repeat edit | 983 / 0 / 192 | — | 578.47 | 187.76 | 180.96 (-3.6%) | 1024 | 2769 |
| MiniCPM5 | Prose T=0.6 | 32 / 0 / 128 | 159.90 | 142.85 (-10.7%) | 54.13 | 48.44 (-10.5%) | 2566 | 2868 |
| Nanbeige | Summary | 2414 / 0 / 64 | 327.60 | 320.55 (-2.2%) | 24.79 | 21.70 (-12.4%) | 9955 | 10483 |
| Nanbeige | Prose | 54 / 0 / 128 | 106.28 | 110.09 (+3.6%) | 28.54 | 28.51 (-0.1%) | 4984 | 4982 |
| Nanbeige | Code | 65 / 0 / 160 | 81.54 | 82.12 (+0.7%) | 24.21 | 23.45 (-3.2%) | 7839 | 7572 |
| Nanbeige | Cold edit | 1066 / 0 / 192 | 337.81 | 350.89 (+3.9%) | 44.50 | 40.98 (-7.9%) | 7473 | 7725 |
| Nanbeige | Repeat edit | 1066 / 0 / 192 | — | 355.54 | 83.00 | 64.47 (-22.3%) | 2315 | 5909 |
| Nanbeige | Prose T=0.6 | 54 / 0 / 128 | 106.79 | 104.40 (-2.2%) | 23.97 | 21.78 (-9.1%) | 5848 | 6435 |
| Qwen4 | 4K | 4096 / 0 / 64 | 177.21 | 184.86 (+4.3%) | 17.79 | 14.88 (-16.4%) | 26905 | 26461 |
| Qwen4 | 16K | 16384 / 0 / 64 | 200.79 | 194.43 (-3.2%) | 19.72 | 18.41 (-6.7%) | 85028 | 87747 |
| Qwen4 | Prose | 44 / 0 / 128 | 25.36 | 21.42 (-15.6%) | 30.44 | 29.75 (-2.3%) | 5941 | 6342 |
| Qwen4 | Code | 53 / 0 / 160 | 33.77 | 32.70 (-3.2%) | 28.49 | 28.37 (-0.4%) | 7188 | 7262 |
| Qwen4 | Cold edit | 985 / 0 / 192 | 153.27 | 156.39 (+2.0%) | 36.48 | 35.69 (-2.2%) | 11063 | 11988 |
| Qwen4 | Repeat edit | 985 / 985 / 192 | — | — | 66.50 | 55.36 (-16.8%) | 2897 | 3478 |
| Qwen4 | Prose T=0.6 | 44 / 0 / 128 | 28.83 | 23.18 (-19.6%) | 26.31 | 26.48 (+0.7%) | 6393 | 6733 |

## Scheduling controls

Decode in tok/s. Auto and one-sequence columns use three-pass medians at 250 ms. The last pair uses consecutive fresh one-sequence servers, pass one and a FIFO replay, both with sample seed 801. Setting the quantum to zero also disables automatic batching in [server startup](../../crates/server/src/service.rs). Holding the sequence limit fixed isolates that setting. Single passes cannot resolve small differences or control for run order and expert quota.

| Model | Task | Auto | One sequence | 250 ms | 0 ms | 0 vs 250 |
|---|---|---:|---:|---:|---:|---:|
| MiniCPM5 | Summary | 39.03 | 42.60 | 43.15 | 42.67 | -1.1% |
| MiniCPM5 | Prose | 60.07 | 57.36 | 61.62 | 50.71 | -17.7% |
| MiniCPM5 | Code | 65.77 | 62.42 | 62.88 | 63.36 | +0.8% |
| MiniCPM5 | Cold edit | 57.86 | 62.56 | 64.53 | 73.50 | +13.9% |
| MiniCPM5 | Repeat edit | 180.96 | 184.68 | 191.41 | 163.18 | -14.7% |
| MiniCPM5 | Prose T=0.6 | 48.44 | 45.21 | 45.21 | 54.35 | +20.2% |
| Nanbeige | Summary | 21.70 | 23.12 | 21.98 | 25.66 | +16.7% |
| Nanbeige | Prose | 28.51 | 26.96 | 28.19 | 21.46 | -23.9% |
| Nanbeige | Code | 23.45 | 23.41 | 23.41 | 19.42 | -17.0% |
| Nanbeige | Cold edit | 40.98 | 42.15 | 43.65 | 39.61 | -9.2% |
| Nanbeige | Repeat edit | 64.47 | 73.34 | 70.61 | 83.42 | +18.1% |
| Nanbeige | Prose T=0.6 | 21.78 | 21.96 | 24.30 | 23.52 | -3.2% |
| Qwen4 | 4K | 14.88 | 22.12 | 20.27 | 20.07 | -1.0% |
| Qwen4 | 16K | 18.41 | 25.31 | 23.21 | 19.32 | -16.8% |
| Qwen4 | Prose | 29.75 | 31.62 | 29.83 | 28.89 | -3.1% |
| Qwen4 | Code | 28.37 | 32.77 | 32.45 | 31.46 | -3.1% |
| Qwen4 | Cold edit | 35.69 | 34.15 | 31.66 | 40.74 | +28.7% |
| Qwen4 | Repeat edit | 55.36 | 38.83 | 38.70 | 108.25 | +179.7% |
| Qwen4 | Prose T=0.6 | 26.48 | 33.37 | 30.45 | 27.18 | -10.7% |

## Parity, memory and latency

| Setting | Model | Greedy vs plain | Plain vs 0.8 | Spec / plain peak GiB | Max idle CPU | Tokenize ms | HTTP residual ms |
|---|---|---:|---:|---:|---:|---:|---:|
| default | MiniCPM5 | 15/15 | 4/5 | 10.71 / 9.75 | 0.00% | 0.035 | 1.440 |
| default | Nanbeige | 15/15 | 4/5 | 7.16 / 5.54 | 0.00% | 0.088 | 1.366 |
| default | Qwen4 | 18/18 | 6/6 | 19.52 / 16.97 | 0.00% | 0.039 | 1.308 |
| single | MiniCPM5 | 15/15 | 5/5 | 10.70 / 9.75 | 0.00% | 0.035 | 1.186 |
| single | Nanbeige | 15/15 | 5/5 | 7.16 / 5.53 | 0.00% | 0.090 | 1.194 |
| single | Qwen4 | 18/18 | 6/6 | 20.25 / 19.45 | 0.00% | 0.038 | 1.271 |

Peak Linux VmHWM includes mapped files and excludes separate DSP allocations. Idle is the highest three-second post-run CPU sample relative to one core. Latencies are speculative medians. HTTP residual includes client work through JSON parsing minus server prompt and prediction time. Direct nonstreaming chat excludes proxy and SSE.

Every benchmark scope enforced MemorySwapMax=0 with **0 B** peak swap and zero sampled server VmSwap. Host swap usage started at 0 B before building, reached 6.1 MiB before FLUX and peaked at 3.12 GiB in recorded samples. The baseline also reported host paging. Host counters in the JSON cover all processes. The live service on 8090 returned HTTP 200 before and after each measured server. Only health checks went to that port.

## FLUX.2 Klein 4B at 512×512

| Order | Prior seconds | This run, seconds | Median seconds |
|---|---:|---|---:|
| Fast | 22.098 | 27.316, 23.230, 22.185 | 23.230 |
| Turbo after Fast | 21.948 | 23.383, 22.280, 23.735 | 23.383 |
| Turbo | 21.763 | 22.009, 21.834, 22.123 | 22.009 |

All nine seed-42 responses matched the earlier PNG SHA-256 `a649617fa98fbfc62f67e4b3e05678855eceb2fecb8215fb2a95d54c57e3a4f0` with four steps and zero skips. Timing includes on-demand loading and JSON parsing. Base64 decoding and ImageMagick dimension checks followed timing. Fast and standalone Turbo each ran first on three fresh servers. The first Fast result is included.

## Reproduction

- Linux aarch64 on a Snapdragon X Plus host, 32 GiB installed, 2 GiB CMA, schedutil. Locked Oryon release builds used Rust 1.100.1, OX_BUILD_VERSION=0.9.0, server features flash and flash-npu-device, verified production ggml archives and pinned open FastRPC headers. The cached v73 skeleton matched the v0.8.0 hash. Cargo objects were removed before timing. Worktree, temporary files and private packed weights used SSD.
- Follow the [v0.8.0 reproduction steps](V080-BENCH-X-PLUS.md#reproduction) with the recorded argument arrays and environment. Weight basenames resolve under the local models directory. All six GGUF hashes and serialized chat request hashes matched the reference. Each server used a separate HOME on loopback 18094, automatic NPU prefill, microbatch 2048, OXN_ATTENDED=1 and OXE_NPU_STRICT=1. Tree selection remained automatic. Qwen4 used its built-in head with OXE_PREWARM=1. The harness waited for the completion log and health before timing.
- Run MiniCPM5, Nanbeige and Qwen4 in order. For each, run default plain and passes 1–3, then single-sequence plain, pass 1, FIFO, passes 2–3. Each process received SIGTERM and exited with status zero. An initial MiniCPM5 plain attempt stopped after a repeat-edit cache-count assertion. The full replay recorded actual cache counts including misses.
- Compare canonical request, assistant content and message hashes, finish and full usage against plain within each configuration. Sampled prose measures throughput only. Visible greedy equality cannot establish logit equality, hidden token identity or sampled distribution parity.
