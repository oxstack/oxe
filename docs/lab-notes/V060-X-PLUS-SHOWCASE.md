# v0.6.0 showcase on Snapdragon X Plus 8c

14 December 2026 · Snapdragon X Plus 8c (X1P42100), 32 GiB LPDDR5x, Linux, cma=2G · [ef58578](https://github.com/oxstack/oxe/commit/ef58578164c8d682e246c060f50234125bac3530) · [Commands, raw timings and full SHA-256 values](V060-X-PLUS-SHOWCASE.json)

**Strict matched all 20 single-slot controls and 30/30 batched slots.** On the repeated Rust edit, strict decode reached 77.8 tok/s on Nanbeige, 176.9 on MiniCPM5 and 122.1 on Qwen4. All benchmark scopes recorded zero swap. Other processes used swap during the Qwen4 sweep.

The installed binaries report `0.5.20-dev.26+ef58578` at the v0.6.0 version bump. Kernel `7.3.6-47-omarchy`, eight CPUs online, schedutil. First uptime reading 315.66 s. Wave 20 Hexagon v73 DSP SHA-256 `d260ad9b53043d0c0d41c4bd3bd2d608ca6f6860463b608b6505c5ae13c5c99a`. Initial CmaTotal 2,097,152 KiB and CmaFree 1,961,328 KiB.

## Default prefill

All rates are tok/s. Strict prefill uses new tokens divided by server prompt time. Each summary starts cold with a 64-token output limit. Device prefill was enabled. Small requests can stay on CPU. Single passes include residency and scheduling variation.

| Model | Input | Cached | Strict s | Plain | Strict | :fast | :turbo | Prior Plus | Prior Elite |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Nanbeige | 2414 | 0 | 6.810 | 388.4 | 354.5 | 379.8 | 383.7 | 375.6 | 418.5 |
| MiniCPM5 | 2129 | 0 | 3.783 | 684.5 | 562.8 | 652.6 | 644.2 | 636.7 | 773.8 |
| MiniCPM5 | 4061 | 0 | 8.019 | 542.5 | 506.4 | 508.6 | 508.1 | 502.5 | 679.4 |
| Qwen4 | 5548 | 0 | 27.657 | 209.5 | 200.6 | 312.6 | 244.9 | 224.1 | 239.4 |

Prior columns show strict results from the [v0.5.19 X Plus sweep](V0519-X-PLUS-SHOWCASE.md) and [X Elite preview](V0519-X-ELITE-SHOWCASE.md). The older Plus run used 4,064 tokens for MiniCPM5 methods and reused 13 template tokens on Qwen4 summary, Rust and cold edit. Its MiniCPM5 follow-up order differed. These comparisons span builds, configurations and, for Elite, silicon. They cannot isolate the effect of Wave 20.

## Single-slot decode

Input, cached and output counts describe strict. Decode uses server predicted tokens per second. A check marks exact assistant UTF-8 SHA-256 agreement with the corresponding unspeculated run. This tests greedy output bytes only. The signed server does not return all FP32 logits on this path, so full-row 0-ULP parity remains unverified. Relaxed modes may change output and subsequent follow-up input. A warm edit repeats the complete prompt on the same session.

### Nanbeige4.3-3B Q6_K + DFlash2 Q4_K_M

| Request | Input | Cached | Out | Plain | Strict | :fast | :turbo | Prior Plus | Prior Elite | Strict SHA-256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| prefill2k | 2414 | 0 | 64 | 14.7 | 25.5 | 17.7 | 17.8 | 25.2 | 30.5 | 80c24e1a47f6 ✓ |
| turn2_prefill2k | 2510 | 2477 | 64 | 14.8 | 24.8 | 9.0 | 8.9 | 24.3 | 23.7 | 71d345d073fe ✓ |
| prose | 54 | 0 | 128 | 16.3 | 28.1 | 17.5 | 19.1 | 29.1 | 31.0 | a29abb89fb6c ✓ |
| rust_lru | 65 | 0 | 160 | 14.9 | 24.6 | 17.3 | 20.8 | 25.2 | 24.7 | 58bf3ddad427 ✓ |
| cold_edit | 1066 | 0 | 192 | 10.0 | 46.1 | 29.9 | 37.7 | 46.0 | 46.9 | 35549a093daa ✓ |
| warm_edit | 1066 | 1066 | 192 | 15.5 | 77.8 | 76.9 | 72.1 | 66.8 | 89.3 | 35549a093daa ✓ |

### MiniCPM5-15B-A2.5B Q4_K_M + DSpark

| Request | Input | Cached | Out | Plain | Strict | :fast | :turbo | Prior Plus | Prior Elite | Strict SHA-256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| prefill2k | 2129 | 0 | 64 | 48.7 | 44.9 | 49.1 | 58.7 | 43.0 | 47.2 | 9083e7ea494f ✓ |
| turn2_prefill2k | 2222 | 2192 | 64 | 48.7 | 49.2 | 57.3 | 34.1 | — | 37.8 | ed4c6673d2a3 ✓ |
| prefill4k | 4061 | 0 | 64 | 54.2 | 35.3 | 39.5 | 61.3 | 43.0 | 45.1 | 163ba716dbb2 ✓ |
| turn2_prefill4k | 4154 | 4124 | 64 | 54.4 | 37.1 | 22.1 | 26.4 | — | 42.4 | 381b3d1a8f5a ✓ |
| prose | 32 | 0 | 128 | 65.1 | 67.7 | 74.7 | 75.7 | 66.4 | 64.6 | 8d6a3de8de5e ✓ |
| rust_lru | 44 | 0 | 160 | 65.9 | 67.4 | 83.2 | 95.1 | 70.4 | 70.5 | ac2edf1e4acc ✓ |
| cold_edit | 983 | 0 | 192 | 55.5 | 67.7 | 115.5 | 71.2 | 70.5 | 76.0 | dddce8f9d5d9 ✓ |
| warm_edit | 983 | 983 | 192 | 56.1 | 176.9 | 174.2 | 89.9 | 176.7 | 172.1 | dddce8f9d5d9 ✓ |

### Qwen4-35B-A3B UD-Q4_K_S + DFlash2 BF16

| Request | Input | Cached | Out | Plain | Strict | :fast | :turbo | Prior Plus | Prior Elite | Strict SHA-256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| prefill6k | 5548 | 0 | 64 | 21.4 | 36.8 | 63.0 | 29.0 | 11.8 | 15.1 | 7d188d1ec11c ✓ |
| turn2_prefill6k | 5639 | 5611 | 64 | 29.3 | 18.1 | 33.3 | 32.2 | 25.7 | 22.7 | 4c201f4f6219 ✓ |
| prose | 44 | 0 | 128 | 20.5 | 23.4 | 44.8 | 32.8 | 30.1 | 37.2 | 6ccc392f6095 ✓ |
| rust_lru | 53 | 0 | 160 | 30.6 | 34.9 | 56.8 | 45.2 | 26.0 | 43.0 | 6f35905e3c42 ✓ |
| cold_edit | 985 | 0 | 192 | 30.8 | 92.4 | 108.3 | 111.5 | 48.5 | 50.3 | 2d574402d1d1 ✓ |
| warm_edit | 985 | 985 | 192 | 31.0 | 122.1 | 125.0 | 130.7 | 112.1 | 107.2 | 2d574402d1d1 ✓ |

## Nanbeige W8A8 on Wave 20

`OXN_W8A8=auto` changes prefill arithmetic. Each comparison uses a plain server with the same format. The 2,414-token input matches the primary showcase. Shorter probes use the same summary template with shorter source excerpts. They produced the same 16-token completion in one process, so draft history may benefit the second decode.

| Input | Cached | Out | Plain prefill | Strict prefill | Strict decode | SHA-256 | Match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2414 | 0 | 64 | 356.9 | 338.5 | 24.6 | 167e9cea6cf6 | True |
| 512 | 0 | 16 | 342.4 | 328.9 | 19.2 | 1a38be2a0263 | True |
| 1024 | 0 | 16 | 365.2 | 353.8 | 99.5 | 1a38be2a0263 | True |

## MiniCPM5 configured context

Separate DSpark launches used `--oxe-kv-quant q4_0` (Q8_0 keys and Q4_0 values, lossy). These test live generation with the configured ceiling. Only the shown tokens were populated. VmHWM measures process high-water RSS and excludes separate driver allocations. It cannot establish full-window residency.

| Window | Input | Cached | Out | Prefill | Decode | Peak GiB | Swap KiB | SHA-256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 65536 | 2129 | 0 | 64 | 401.4 | 48.7 | 11.131 | 0 | 6a8fd4850f91 |
| 131072 | 2129 | 0 | 64 | 430.8 | 48.4 | 11.680 | 0 | 6a8fd4850f91 |
| 262144 | 2129 | 0 | 64 | 432.9 | 50.8 | 12.739 | 0 | 6a8fd4850f91 |

## MiniCPM5 HTTP batching

One fresh DSpark server per offered width, short burst followed by shared-system burst. `OXE_HTTP_BATCH=on OXE_BATCH_MAX_SEQS=8 OXE_HTTP_BATCH_US=250 OXE_BATCH_SPEC=on`. A client barrier releases B requests with caching enabled and no session header. The control runs all 16 prompts serially with speculation and caching off. Hashes compare by topic and prompt family. Draft counts are accepted / proposed across the burst. Partial forks may use SAM alone. Width is client concurrency. Actual scheduling can vary.

Aggregate is total completion tokens divided by seconds from barrier release through the last parsed reply, including prefill and queueing. Per slot is aggregate / B. Individual client rates follow in topic order.

| Prompt | B | Wall s | Aggregate | Per slot | Client tok/s | Cached by client | Drafts | Matches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| short | 1 | 2.184 | 58.6 | 58.6 | 58.6 | 0 | 66/130 | 1/1 |
| short | 2 | 4.251 | 60.2 | 30.1 | 30.1, 43.4 | 1, 0 | 75/97 | 2/2 |
| short | 4 | 6.011 | 85.2 | 21.3 | 32.0, 21.3, 21.3, 21.3 | 0, 1, 1, 1 | 62/74 | 4/4 |
| short | 8 | 10.115 | 101.2 | 12.7 | 12.7, 12.7, 12.7, 18.0, 12.7, 12.7, 12.7, 12.7 | 1, 1, 1, 0, 1, 1, 1, 1 | 43/48 | 8/8 |
| shared | 1 | 3.159 | 20.3 | 20.3 | 20.3 | 0 | 21/87 | 1/1 |
| shared | 2 | 4.020 | 31.8 | 15.9 | 18.0, 15.9 | 0, 892 | 42/56 | 2/2 |
| shared | 4 | 5.453 | 46.9 | 11.7 | 11.8, 15.5, 11.7, 11.7 | 892, 0, 892, 892 | 34/41 | 4/4 |
| shared | 8 | 8.317 | 61.6 | 7.7 | 7.7, 9.7, 7.7, 7.7, 7.7, 7.7, 7.7, 7.7 | 892, 0, 892, 892, 892, 892, 892, 892 | 24/30 | 8/8 |

The short limit was 128 output tokens and the shared limit was 64. The shared system message measured 886 tokens and rendered prompts measured 919–920 tokens. Short prompts measured 28–29 tokens. The shared fork reused 892 tokens per follower. B=1 has no follower.

## Qwen4 checkpoints

Qwen4 enabled 331 W8 device linears and fused MoE. The BF16 drafter loaded as Q4_K. Plain prewarmed 253/256 experts per layer and DFlash2 reached 256/256. The harness submitted the first prompt on server readiness, allowing background prewarm to overlap. The Elite preview waited for prewarm. The 312.6 tok/s summary prefill under `:fast` came later with warm experts.

The table gives server `ckpt_ms` for [PR #118](https://github.com/oxstack/oxe/pull/118), in request order. The change skips a redundant serial zero-fill and allows buffer reuse. Fresh pages can still fault.

| Request | Plain ms | Strict ms | :fast ms | :turbo ms |
| --- | ---: | ---: | ---: | ---: |
| prefill6k | 43.183 | 32.236 | 24.838 | 13.010 |
| turn2_prefill6k | 72.334 | 18.380 | 11.319 | 11.644 |
| prose | 12.667 | 11.042 | 10.917 | 11.276 |
| code | 11.081 | 12.366 | 11.631 | 11.171 |
| edit_cold | 20.554 | 11.799 | 11.923 | 11.026 |
| edit_warm | 3.147 | 2.832 | 2.747 | 2.962 |

A separate GDB replay with `OXE_PREWARM=0` counted process-wide `/proc/PID/stat` fields 10 and 12 at entry and return of `fg_ctx_save_recurrent`. Counts include concurrent threads during each copy. Instrumentation perturbs latency, so use the uninstrumented table above for timing. Each replay used the same Rust edit and session.

| Replay | Copies | Minor faults | Major faults | SHA-256 |
| --- | ---: | ---: | ---: | ---: |
| edit0 | 4 | 18192 | 0 | 2d574402d1d1 |
| edit1 | 1 | 11062 | 0 | 2d574402d1d1 |
| edit2 | 1 | 10551 | 0 | 2d574402d1d1 |
| edit3 | 1 | 10551 | 0 | 2d574402d1d1 |
| edit4 | 1 | 10551 | 0 | 2d574402d1d1 |

**Zero total faults was not reproduced.** Across eight instrumented copy intervals the process registered 60,907 minor faults and zero major faults. These counters cannot attribute individual faults to a specific buffer. All five replies matched the uninstrumented plain edit.

## Memory and HTTP

CmaFree in KiB before launch, after requests while loaded and after exit. VmHWM in GiB. Single-slot residual in ms is wall time after encoding through response read minus server prompt and prediction times. Each request uses a fresh loopback connection. The median across all 80 primary requests was 1.148 ms. Medians exclude auxiliary short slices. These are direct non-streaming measurements. Idle is user plus system CPU ticks over ten seconds after 1.5 seconds settling, as a percentage of one core.

| Server | Peak | Swap KiB | Before | Loaded | After | Median ms | Idle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| nano-plain | 5.558 | 0 | 1961328 | 1961328 | 1961328 | 1.063 | — |
| nano-dflash2 | 7.261 | 0 | 1961328 | 1961328 | 1961328 | 1.163 | 0.000% |
| mini-plain | 11.030 | 0 | 1961328 | 867056 | 1942532 | 1.297 | — |
| mini-dspark | 11.970 | 0 | 1942532 | 241864 | 1929556 | 1.082 | 0.000% |
| qwen-plain | 20.270 | 0 | 1929556 | 0 | 1959064 | 1.250 | — |
| qwen-dflash2 | 21.494 | 0 | 1959064 | 1408 | 1961344 | 1.104 | 0.200% |
| extra-w8a8-plain | 5.556 | 0 | 1961344 | 1961344 | 1961344 | — | — |
| extra-w8a8-spec | 7.151 | 0 | 1961344 | 1961344 | 1961344 | — | — |
| extra-ctx64 | 11.131 | 0 | 1961344 | 1961344 | 1961344 | — | — |
| extra-ctx128 | 11.680 | 0 | 1961344 | 1961344 | 1961344 | — | — |
| extra-ctx256 | 12.739 | 0 | 1961344 | 1961344 | 1961344 | — | — |
| extra-cold | 9.622 | 0 | 1961344 | 1961344 | 1961344 | — | — |
| extra-batch1 | 10.449 | 0 | 1961344 | 1961344 | 1961344 | — | — |
| extra-batch2 | 10.337 | 0 | 1961344 | 1961344 | 1961344 | — | — |
| extra-batch4 | 10.310 | 0 | 1961344 | 1961344 | 1961344 | — | — |
| extra-batch8 | 10.425 | 0 | 1961344 | 1961344 | 1961344 | — | — |
| extra-fault | 19.140 | 0 | 1961344 | 1408 | 1961344 | — | — |

All 17 server processes exited normally after SIGTERM. The restored `oxe.service` reported HTTP 200 on port 8090 and 0.000% CPU over ten seconds with no model loaded. The Qwen4 draft server registered two ticks at 100 Hz. All benchmark scopes recorded zero peak swap and zero OOM events under `MemorySwapMax=0`. Host swap was enabled. At the Qwen4 draft process sample, host swap use was 2.257 GiB outside the scope. CmaFree reached zero during Qwen4 plain and recovered to 1,961,344 KiB after the draft process exited.

## Reproduction

Use the installed build above and the [pinned source excerpt](https://github.com/oxstack/oxe/blob/b019b8c8db4b0bbfcad5f2d2afaafa4f710d8d26/crates/server/src/workspace_sam.rs). Each JSON run includes the exact shell command, environment, model paths and ordered request records. Start one server at a time on loopback inside the scope. After its requests, send SIGTERM and wait for exit before the next launch. Leave OS caches intact.

```sh
oxe --version
oxe-server --version
sha256sum ~/.local/lib/oxe/dsp/liboxn_skel_v73.so
grep -E 'CmaTotal|CmaFree' /proc/meminfo
uname -r
git show v0.5.18:crates/server/src/workspace_sam.rs
python3 -c 'import json; print(*[r["command"] for r in json.load(open("docs/lab-notes/V060-X-PLUS-SHOWCASE.json"))["runs"].values()], sep="\n")'
systemctl --user stop oxe.service
systemd-run --user --scope -p MemorySwapMax=0 -p SendSIGKILL=no -p TimeoutStopSec=infinity bash
# Run the listed commands and requests inside the scope, then exit the shell.
systemctl --user start oxe.service
curl -fsS -w '%{http_code}' http://127.0.0.1:8090/health
```

POST `/v1/chat/completions` with `model` set to the recorded alias, `temperature=0.0`, `stream=false`, `chat_template_kwargs={"enable_thinking":false}`, `max_tokens=limit`, and the recorded `cache_prompt`. Set `X-Oxe-Session` only for non-null sessions. Use the JSON prompt templates and first N Unicode characters from the source. Check each user message digest. Send one user message except for follow-ups, which append the actual assistant answer and `turn2` to the preceding conversation. Request and message hashes use compact sorted-key UTF-8 JSON with literal Unicode. Follow-ups can differ across releases because generated replies differ.

The serial sweep replays the main [Elite requests](V0519-X-ELITE-SHOWCASE.json) without isolation probes. Plain disables speculation. Draft servers run the unsuffixed alias, then `:fast`, then `:turbo`. Context 16,384, depth seven, ubatch 4,096 except Qwen4 at 2,048. No disk prefix store. Auxiliary Nanbeige `sliceN` requests replace the summary excerpt with N characters. W8A8 short requests use the recorded character count plus `pad` repetitions of ` x` after the message.

The batch workload follows the [Wave 8 prompt recipe](X-ELITE-HYPERDRIVE-WAVE8-BATCH.md#prompt-construction). Use `Task {j}: Write a comprehensive tutorial with code examples on {topic}.` for zero-based topics suffix automata, LRU caches, Rust iterators, prefix trees, memory mapping, unit testing, hash tables and dynamic programming. For shared prompts prepend a system message with `Use the following Rust source as background.`, a newline and 3,000 source characters. Remove 100 trailing characters at a time until at most 886 tokens, then append ` x` per missing token using `/tokenize` without special tokens. Each burst uses the first B topics.
