# v0.7.0 preview on Snapdragon X Plus 8c

14 December 2026 · Snapdragon X Plus 8c (X1P42100), 32 GiB, Linux aarch64, cma=2G · [329009e](https://github.com/oxstack/oxe/commit/329009ec733f0381ac9b724d09aeace0c10105ac) · [Raw timings, commands and SHA-256 values](V070-X-PLUS-SHOWCASE.json)

**Strict matched 194/194 greedy controls** across 20 default requests, six W8A8 requests, four doorbell summaries and 164 HTTP batch slots. All 20 default strict request and output hashes also matched v0.6.0. Every benchmark scope recorded zero swap.

MiniCPM5 reached 144.1 tok/s aggregate at 32 concurrent short requests. On repeated edits, Nanbeige improved from 77.8 to 85.1 tok/s, MiniCPM5 moved from 176.9 to 175.2 and Qwen4 fell from 122.1 to 105.5. Qwen4 summary decode dropped from 36.8 to 19.2 tok/s, and its follow-up trailed the local llama.cpp run (12.4 versus 16.7). These are single observations.

Tables abbreviate Nanbeige4.3-3B as nano, MiniCPM5-15B-A2.5B as mini and Qwen4-35B-A3B as qwen. The v0.6 columns show prior X Plus strict rates. The llama.cpp column uses a new run on this same X Plus. A dash means no matching comparison.

## Whole-prompt prefill

Rates are new input tokens per second from server prompt time. Summaries start with zero cached tokens and allow 64 output tokens. Bell means a fresh draft server with `OXN_DOORBELL=on`. Its check compares the completion against default plain. The W8A8 row uses a separate plain control.

| Model | Input | Plain | Strict | :fast | :turbo | Bell | v0.6 strict | llama.cpp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| nano | 2414 | 362.3 | 354.1 | 387.2 | 386.9 | 346.4✓ | 354.5 | 69.9 |
| nano W8A8 | 2414 | 347.9 | 336.7 | 348.3 | 341.8 | — | 338.5 | — |
| mini | 2129 | 374.4 | 576.1 | 643.7 | 671.0 | 619.3✓ | 562.8 | 118.6 |
| mini | 4061 | 496.2 | 468.5 | 484.0 | 508.1 | 486.2✓ | 506.4 | 106.0 |
| qwen | 5548 | 185.1 | 201.3 | 294.6 | 294.2 | 206.4✓ | 200.6 | 55.0 |

## Single-slot decode

Rates use server predicted tok/s. Counts show input/cached/output for strict and llama.cpp. A check compares the strict assistant UTF-8 SHA-256 and complete input messages with unspeculated generation on this build. It does not test FP32 logits. Relaxed modes can change the output and subsequent follow-up.

### Nanbeige4.3-3B Q6_K + DFlash2 Q4_K_M

| Request | Strict counts | Plain | Strict | :fast | :turbo | v0.6 strict | llama.cpp | llama counts | Strict SHA-256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| prefill2k | 2414/0/64 | 14.4 | 24.7 | 17.9 | 17.2 | 25.5 | 7.4 | 2414/0/64 | 80c24e1a47f6 ✓ |
| turn2_prefill2k | 2510/2477/64 | 14.3 | 22.9 | 8.9 | 8.1 | 24.8 | 7.4 | 2509/2477/64 | 71d345d073fe ✓ |
| prose | 54/0/128 | 11.4 | 29.0 | 17.4 | 17.2 | 28.1 | 13.7 | 54/0/128 | a29abb89fb6c ✓ |
| rust_lru | 65/0/160 | 16.5 | 25.1 | 18.1 | 19.9 | 24.6 | 14.1 | 65/0/160 | 58bf3ddad427 ✓ |
| cold_edit | 1066/0/192 | 15.8 | 47.7 | 33.7 | 36.5 | 46.1 | 10.2 | 1066/0/192 | 35549a093daa ✓ |
| warm_edit | 1066/1066/192 | 15.0 | 85.1 | 82.1 | 90.9 | 77.8 | 10.0 | 1066/1065/192 | 35549a093daa ✓ |

### MiniCPM5-15B-A2.5B Q4_K_M + DSpark

| Request | Strict counts | Plain | Strict | :fast | :turbo | v0.6 strict | llama.cpp | llama counts | Strict SHA-256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| prefill2k | 2129/0/64 | 20.4 | 43.1 | 49.7 | 57.2 | 44.9 | 21.2 | 2129/0/64 | 9083e7ea494f ✓ |
| turn2_prefill2k | 2222/2192/64 | 45.9 | 47.4 | 51.4 | 58.1 | 49.2 | 21.4 | 2222/2192/64 | ed4c6673d2a3 ✓ |
| prefill4k | 4061/0/64 | 54.3 | 47.0 | 50.5 | 57.4 | 35.3 | 16.0 | 4061/0/64 | 163ba716dbb2 ✓ |
| turn2_prefill4k | 4154/4124/64 | 53.5 | 38.8 | 14.9 | 20.2 | 37.1 | 15.7 | 4154/4124/64 | 381b3d1a8f5a ✓ |
| prose | 32/0/128 | 65.2 | 65.2 | 64.1 | 73.3 | 67.7 | 43.1 | 32/0/128 | 8d6a3de8de5e ✓ |
| rust_lru | 44/0/160 | 64.7 | 66.2 | 68.0 | 86.8 | 67.4 | 47.0 | 44/0/160 | ac2edf1e4acc ✓ |
| cold_edit | 983/0/192 | 49.1 | 62.7 | 109.8 | 123.2 | 67.7 | 27.4 | 983/0/192 | dddce8f9d5d9 ✓ |
| warm_edit | 983/983/192 | 49.8 | 175.2 | 107.7 | 184.5 | 176.9 | 24.6 | 983/982/192 | dddce8f9d5d9 ✓ |

### Qwen4-35B-A3B UD-Q4_K_S + DFlash2 BF16

| Request | Strict counts | Plain | Strict | :fast | :turbo | v0.6 strict | llama.cpp | llama counts | Strict SHA-256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| prefill6k | 5548/0/64 | 23.0 | 19.2 | 40.8 | 27.8 | 36.8 | 12.9 | 5548/0/64 | 7d188d1ec11c ✓ |
| turn2_prefill6k | 5639/5611/64 | 27.5 | 12.4 | 29.0 | 22.8 | 18.1 | 16.7 | 5639/5611/64 | 4c201f4f6219 ✓ |
| prose | 44/0/128 | 27.5 | 24.1 | 25.0 | 43.1 | 23.4 | 20.3 | 44/0/128 | 6ccc392f6095 ✓ |
| rust_lru | 53/0/160 | 30.6 | 35.3 | 49.2 | 51.6 | 34.9 | 21.3 | 53/0/160 | 6f35905e3c42 ✓ |
| cold_edit | 985/0/192 | 29.9 | 92.1 | 104.1 | 108.5 | 92.4 | 16.7 | 985/0/192 | 2d574402d1d1 ✓ |
| warm_edit | 985/985/192 | 31.1 | 105.5 | 121.6 | 122.5 | 122.1 | 11.1 | 985/981/192 | 2d574402d1d1 ✓ |

### Nanbeige with Wave 20 W8A8

| Request | Strict counts | Plain | Strict | :fast | :turbo | v0.6 strict | llama.cpp | llama counts | Strict SHA-256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| prefill2k | 2414/0/64 | 14.6 | 25.3 | 16.7 | 14.2 | 24.6 | — | — | 167e9cea6cf6 ✓ |
| turn2_prefill2k | 2510/2477/64 | 14.7 | 18.8 | 9.5 | 9.0 | — | — | — | 71d345d073fe ✓ |
| prose | 54/0/128 | 17.3 | 28.3 | 17.5 | 19.4 | — | — | — | a29abb89fb6c ✓ |
| rust_lru | 65/0/160 | 17.4 | 26.6 | 18.0 | 19.3 | — | — | — | 84aa3f3d3d2c ✓ |
| cold_edit | 1066/0/192 | 15.5 | 48.7 | 36.8 | 35.4 | — | — | — | 35549a093daa ✓ |
| warm_edit | 1066/1066/192 | 15.7 | 84.5 | 76.3 | 89.7 | — | — | — | 35549a093daa ✓ |

## Strict HTTP batching

B is offered concurrency. Aggregate tok/s counts every completion token from barrier release through the last parsed response, including queueing and prefill. Each width gets a fresh draft server with a short burst then a shared-system burst. The controls run serially without speculation or caching. Hashes compare by family and index. The v0.6.0 sweep covered MiniCPM5 through B=8. No llama.cpp batching was measured.

| Model | Prompt | B | Out | Wall s | Aggregate | Per slot | v0.6 aggregate | Matches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| mini | short | 1 | 128 | 2.196 | 58.3 | 58.3 | 58.6 | 1/1 |
| mini | shared | 1 | 64 | 2.871 | 22.3 | 22.3 | 20.3 | 1/1 |
| mini | short | 8 | 1024 | 10.084 | 101.6 | 12.7 | 101.2 | 8/8 |
| mini | shared | 8 | 512 | 11.678 | 43.8 | 5.5 | 61.6 | 8/8 |
| mini | short | 32 | 4096 | 28.429 | 144.1 | 4.5 | — | 32/32 |
| mini | shared | 32 | 2048 | 25.997 | 78.8 | 2.5 | — | 32/32 |
| nano | short | 1 | 128 | 5.661 | 22.6 | 22.6 | — | 1/1 |
| nano | shared | 1 | 64 | 5.836 | 11.0 | 11.0 | — | 1/1 |
| nano | short | 8 | 1024 | 19.316 | 53.0 | 6.6 | — | 8/8 |
| nano | shared | 8 | 512 | 28.038 | 18.3 | 2.3 | — | 8/8 |
| nano | short | 32 | 4096 | 62.464 | 65.6 | 2.0 | — | 32/32 |
| nano | shared | 32 | 2048 | 111.287 | 18.4 | 0.6 | — | 32/32 |

## Memory and idle CPU

VmHWM is the sampled process high-water RSS before shutdown, excluding separate driver allocations. CmaFree is system-wide in KiB before launch and one second after exit. Swap peak covers the benchmark scope. Idle is process CPU as a percentage of one core over five seconds after one second of settling, with 0.2 percentage point resolution. Batch 0 denotes the serial controls.

| Run | Peak KiB | Peak GiB | Swap KiB | CMA before | CMA after | Idle % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| mini-batch0 | 10093448 | 9.626 | 0 | 1959936 | 1960500 | 0.0 |
| mini-batch1 | 10817228 | 10.316 | 0 | 1960500 | 1960508 | 0.0 |
| mini-batch32 | 12397268 | 11.823 | 0 | 1960508 | 1917400 | 0.0 |
| mini-batch8 | 10946300 | 10.439 | 0 | 1960508 | 1960508 | 0.0 |
| mini-bell | 12545916 | 11.965 | 0 | 1953152 | 1953152 | 0.0 |
| mini-llama | 18488484 | 17.632 | 0 | 1944800 | 1434012 | 0.0 |
| mini-plain | 11451904 | 10.921 | 0 | 1953152 | 1953152 | 0.0 |
| mini-spec | 12557972 | 11.976 | 0 | 1953152 | 1953152 | 0.0 |
| nano-batch0 | 5593628 | 5.334 | 0 | 1917400 | 1943600 | 0.0 |
| nano-batch1 | 7096840 | 6.768 | 0 | 1943668 | 1943808 | 0.0 |
| nano-batch32 | 10419428 | 9.937 | 0 | 1944700 | 1944792 | 0.0 |
| nano-batch8 | 7850744 | 7.487 | 0 | 1943808 | 1944700 | 0.0 |
| nano-bell | 7461308 | 7.116 | 0 | 1959296 | 1955200 | 0.0 |
| nano-llama | 10173548 | 9.702 | 0 | 1944792 | 1944800 | 0.0 |
| nano-plain | 5824228 | 5.554 | 0 | 1951604 | 1957248 | 0.0 |
| nano-spec | 7534884 | 7.186 | 0 | 1957248 | 1959296 | 0.0 |
| nano-wplain | 5819960 | 5.550 | 0 | 1955200 | 1924480 | 0.0 |
| nano-wspec | 7539848 | 7.191 | 0 | 1924480 | 1953152 | 0.0 |
| qwen-bell | 21927960 | 20.912 | 0 | 1961344 | 1959936 | 0.2 |
| qwen-llama | 26208540 | 24.994 | 0 | 1434012 | 1961344 | 0.0 |
| qwen-plain | 20912516 | 19.944 | 0 | 1953152 | 1957248 | 0.2 |
| qwen-spec | 22233252 | 21.203 | 0 | 1957248 | 1961344 | 0.2 |

After restoring `oxe.service`, `GET http://127.0.0.1:8090/v1/models` returned HTTP 200. The restored process recorded zero CPU ticks over 10.001 s at 100 Hz (0.000% idle CPU usage by the v0.6.0 method). Higher-resolution service cgroup samples measured 0.002% over 15 s and 0.006% over 30 s. The second sample used 1,741,000 ns over 30.02 s (0.006% of one core).

## Request overhead

Medians in ms across the default strict requests. Residual is client wall time minus server prompt and predicted time. It includes checkpoint work and other server costs, so it cannot isolate HTTP transport. These requests use direct, non-streaming HTTP. SSE and proxy paths were outside this sweep.

| Model | Queue | Render | Tokenize | Checkpoint | Residual |
| --- | ---: | ---: | ---: | ---: | ---: |
| nano | 0.011 | 0.099 | 0.14 | 8.852 | 1.325 |
| mini | 0.052 | 0.087 | 0.096 | 2.982 | 1.224 |
| qwen | 0.052 | 0.135 | 0.072 | 60.913 | 1.352 |

## Reproduction

Both native binaries report `0.6.0` at the pinned preview revision. The [v0.6.0 controls](V060-X-PLUS-SHOWCASE.json) came from a separate run at ef58578. Single passes include residency, scheduling and thermal effects. They cannot isolate the compiler or any individual optimization.

The Zero-SDK open LLVM v73 build used `npu/oxn/dsp/build-open-llvm.sh --out "$OUT"` with the default LLVM directory. Its linked `open_abi/audit.py` check found zero HVX instructions in 100 T0 symbols. Installed SHA-256 `bce6b743e57d75f063c1c13c03ca596d7fa022cd63d15d1393ea6125022b4edc`. The previous skeleton was backed up. Kernel `7.3.6-47-omarchy`, eight CPUs online, schedutil, CmaTotal 2,097,152 KiB.

```sh
export FASTRPC_INC=/usr/include/fastrpc
cargo build --release --locked -p server --bin oxe-server --features flash,flash-npu-device
cargo build --release --locked -p oxe-cli --bin oxe
```

Replace `$MODEL_DIR` in the archived arguments with your local model directory.

The CPU baseline uses [upstream llama.cpp a4b2f3b](https://github.com/ggml-org/llama.cpp/commit/a4b2f3b199bf8aef260b04c13ddddad32225a0ea) built locally from the source archive with CMake Release and `GGML_NATIVE=ON`, eight threads, one slot and no GPU layers. It receives the same user messages, completion limits, temperature, thinking setting and cache flags. Each engine applies its own chat template, tokenizer and cache policy. Follow-ups include the engine’s own answer. Compare token counts and cache reuse before interpreting rates. No cross-engine output parity is assumed.

Use the per-run arguments and environment in the JSON with the listed systemd scope command. Send the [v0.6.0 requests](V060-X-PLUS-SHOWCASE.md) in row order to the recorded chat endpoint. Replace `{slice}` with the indicated number of Unicode characters from `v0.5.18:crates/server/src/workspace_sam.rs`. Send the recorded session as `X-Oxe-Session` when present. Repeat the full edit for the warm request. Message and body hashes use compact sorted-key UTF-8 JSON with literal Unicode. Plain disables speculation. Draft servers run strict, then the two relaxed aliases. The doorbell environment requests persistent dispatch on capable sessions. There is no independent count of doorbell operations here.

For each burst use `Task {i}: Write a comprehensive tutorial with code examples on {topic}.` with zero-based i and topic at i modulo eight in the JSON list. B=32 extends the original eight tasks with distinct indices. Shared prompts prepend a system message with `Use the following Rust source as background.`, a newline and 3,000 source characters. Trim by 100 characters until at most 886 tokens, then append ` x` per missing token using the model’s `/tokenize` without special tokens. Limits are 128 short and 64 shared. Batch requests have no session header. The server cap is eight for B=1 and B=8, and 32 for B=32.
