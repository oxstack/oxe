# v0.6.0 showcase on Snapdragon X Elite 12c

14 December 2026 · Snapdragon X Elite 12c (X1E80100), 32 GiB LPDDR5x, Linux, cma=2G · [source ef58578](https://github.com/oxstack/oxe/commit/ef58578164c8d682e246c060f50234125bac3530) · [measurements and hashes](V060-X-ELITE-SHOWCASE.json)

Strict greedy responses matched unspeculated responses on **20/20** default-format requests. Comparisons require matching input messages, UTF-8 content and full assistant message SHA-256, finish reason and output count. The signed HTTP build does not expose full logits here, so these checks cannot establish zero ULP across prediction rows.

Qwen4 processed 5,548 uncached tokens at **266.8 tok/s** and decoded at **44.1 tok/s** in strict mode. Its peak grew from 20.66 to 22.05 GiB with full expert residency. MiniCPM5 reached **204.7 tok/s** on the cached edit, while its 2K prefill fell from 773.8 to 692.4 tok/s. All **30/30** MiniCPM5 slot comparisons and **3/3** separate Nanbeige W8A8 comparisons matched their respective controls.

## Whole-prompt prefill

All paired rates show [v0.5.19 preview](V0519-X-ELITE-SHOWCASE.md) → this run in tok/s. Each summary starts with zero cached tokens and generates 64 tokens. Prefill always uses strict mode. Single observations include warm-up and residency effects. These cross-build differences cannot isolate the DSP change.

| Model | Input | Plain | Strict | Fast | Turbo | Strict s now |
| --- | --- | --- | --- | --- | --- | --- |
| MiniCPM5 | 2129 | 740.3 → 722.8 | 773.8 → 692.4 | 685.6 → 697.9 | 804.9 → 719.5 | 3.075 |
| MiniCPM5 | 4061 | 713.4 → 725.1 | 679.4 → 664.0 | 692.3 → 703.9 | 704.0 → 709.0 | 6.116 |
| Nanbeige | 2414 | 455.0 → 433.3 | 418.5 → 413.6 | 441.8 → 440.9 | 433.6 → 441.6 | 5.837 |
| Qwen4 | 5548 | 196.5 → 249.9 | 239.4 → 266.8 | 249.3 → 338.0 | 261.3 → 354.3 | 20.797 |

## Decode

Input, cached and output counts describe the new strict run. Each follow-up uses its own preceding answer, so relaxed inputs can differ. The unsuffixed draft alias selects strict. Fast and turbo trade exactness for potential speed. Code is the Rust LRU workload. The warm edit repeats the cold edit in the same session.

### MiniCPM5-15B-A2.5B Q4_K_M + DSpark

| Request | Input | Cached | Out | Plain | Strict | Fast | Turbo | Match |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| prefill2k | 2129 | 0 | 64 | 37.5 → 39.4 | 47.2 → 39.8 | 49.8 → 47.0 | 56.8 → 52.5 | yes |
| turn2_prefill2k | 2222 | 2192 | 64 | 37.9 → 37.5 | 37.8 → 45.1 | 40.4 → 42.4 | 50.7 → 60.8 | yes |
| prefill4k | 4061 | 0 | 64 | 52.1 → 51.7 | 45.1 → 44.8 | 56.6 → 44.0 | 49.3 → 41.3 | yes |
| turn2_prefill4k | 4154 | 4124 | 64 | 50.3 → 51.5 | 42.4 → 46.5 | 35.4 → 30.4 | 36.5 → 28.2 | yes |
| prose | 32 | 0 | 128 | 62.5 → 63.6 | 64.6 → 61.5 | 72.7 → 78.7 | 75.8 → 71.8 | yes |
| code | 44 | 0 | 160 | 61.6 → 63.4 | 70.5 → 61.4 | 82.5 → 85.7 | 93.1 → 91.6 | yes |
| edit_cold | 983 | 0 | 192 | 51.3 → 51.9 | 76.0 → 80.5 | 138.0 → 140.0 | 63.1 → 82.1 | yes |
| edit_warm | 983 | 983 | 192 | 51.2 → 52.3 | 172.1 → 204.7 | 202.6 → 197.0 | 170.6 → 173.6 | yes |

### Nanbeige4.3-3B Q6_K + DFlash2 Q4_K_M

| Request | Input | Cached | Out | Plain | Strict | Fast | Turbo | Match |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| prefill2k | 2414 | 0 | 64 | 14.3 → 14.5 | 30.5 → 31.1 | 15.5 → 14.8 | 19.6 → 15.9 | yes |
| turn2_prefill2k | 2510 | 2477 | 64 | 14.2 → 14.6 | 23.7 → 25.9 | 10.1 → 10.2 | 10.7 → 10.8 | yes |
| prose | 54 | 0 | 128 | 17.0 → 17.6 | 31.0 → 29.1 | 18.4 → 17.6 | 18.4 → 20.5 | yes |
| code | 65 | 0 | 160 | 16.8 → 17.5 | 24.7 → 26.1 | 20.0 → 18.2 | 18.0 → 20.5 | yes |
| edit_cold | 1066 | 0 | 192 | 15.2 → 15.8 | 46.9 → 50.7 | 35.8 → 35.7 | 39.5 → 39.8 | yes |
| edit_warm | 1066 | 1066 | 192 | 15.2 → 15.4 | 89.3 → 94.2 | 102.6 → 97.2 | 90.6 → 74.1 | yes |

### Qwen4-35B-A3B UD-Q4_K_S + DFlash2 BF16

| Request | Input | Cached | Out | Plain | Strict | Fast | Turbo | Match |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| prefill6k | 5548 | 0 | 64 | 15.7 → 28.5 | 15.1 → 44.1 | 30.4 → 59.6 | 31.9 → 36.4 | yes |
| turn2_prefill6k | 5639 | 5611 | 64 | 24.1 → 29.2 | 22.7 → 32.5 | 28.6 → 48.7 | 26.3 → 42.9 | yes |
| prose | 44 | 0 | 128 | 29.8 → 31.4 | 37.2 → 40.8 | 29.1 → 45.4 | 43.9 → 44.7 | yes |
| code | 53 | 0 | 160 | 29.4 → 26.5 | 43.0 → 44.3 | 58.5 → 54.5 | 43.0 → 64.1 | yes |
| edit_cold | 985 | 0 | 192 | 29.6 → 31.0 | 50.3 → 105.3 | 77.2 → 130.8 | 90.1 → 123.3 | yes |
| edit_warm | 985 | 985 | 192 | 30.6 → 31.1 | 107.2 → 137.3 | 118.4 → 138.3 | 122.0 → 145.8 | yes |

### Qwen4 checkpoint timing

Both processes reported 40 fully warm layers and a 256/256 quota, up from 239 plain and 238 with DFlash2. The BF16 draft loaded as Q4_K. The server reports cumulative checkpoint time per request. Linux fault deltas cover the entire request across threads. They cannot identify faults in the snapshot routine alone.

| Strict request | ckpt_ms | Minor faults | Major faults |
| --- | --- | --- | --- |
| prefill6k | 26.708 | 208522 | 288 |
| turn2_prefill6k | 13.745 | 6894 | 236 |
| prose | 10.95 | 7203 | 399 |
| code | 10.782 | 5928 | 354 |
| edit_cold | 11.358 | 5074 | 56 |
| edit_warm | 3.017 | 345 | 0 |

## Nanbeige W8A8

Separate three-pass INT8 prefill trial with OXN_W8A8=auto. The default W8 baseline above uses different arithmetic. The two shorter prompts repeat a space followed by “test” 477 and 989 times. The JSON also includes two W8 calibration requests with 500 and 1,012 repetitions.

| Input | Output | Prefill tok/s | Decode tok/s | Plain match |
| --- | --- | --- | --- | --- |
| 2414 | 64 | 361.5 | 13.5 | True |
| 512 | 16 | 140.0 | 10.6 | True |
| 1024 | 16 | 338.0 | 23.3 | True |

## MiniCPM5 concurrent HTTP

One barrier releases B strict clients. Aggregate throughput divides total output by wall time through the last response, including prefill. Per slot divides aggregate by B. Individual response timings are in the JSON. The shared workload adds a system message of 900 repetitions of “ test” before distinct user turns. The cache column lists reused tokens per slot. Each lane has its own cold, unbatched, unspeculated control. B=1 uses serial DSpark. Higher widths request speculative batching. All shared followers reported a fork at 906 tokens, including template tokens. Client concurrency alone cannot prove internal verifier width.

| Prompt | B | Input first | Cache | Aggregate | Per slot | Match |
| --- | --- | --- | --- | --- | --- | --- |
| short | 1 | 36 | 0 | 55.7 | 55.7 | 1/1 |
| short | 2 | 36 | 0, 1 | 53.9 | 27.0 | 2/2 |
| short | 4 | 36 | 1, 1, 1, 0 | 87.8 | 21.9 | 4/4 |
| short | 8 | 36 | 1, 1, 1, 1, 1, 1, 0, 1 | 111.0 | 13.9 | 8/8 |
| shared | 1 | 941 | 1 | 24.4 | 24.4 | 1/1 |
| shared | 2 | 941 | 906, 0 | 30.4 | 15.2 | 2/2 |
| shared | 4 | 941 | 906, 906, 906, 0 | 49.6 | 12.4 | 4/4 |
| shared | 8 | 941 | 906, 906, 0, 906, 906, 906, 906, 906 | 68.2 | 8.5 | 8/8 |

## MiniCPM5 context capacity

Each fresh process uses lossy Q8_0 keys and Q4_0 values. Each processes 2,129 input tokens and generates 64. The configured windows were not filled. VmHWM covers pages touched by this workload and excludes separate driver allocations.

| Window | Prefill tok/s | Decode tok/s | VmHWM KiB | Swap KiB |
| --- | --- | --- | --- | --- |
| 65536 | 561.9 | 48.2 | 11864792 | 0 |
| 131072 | 554.7 | 48.4 | 12505516 | 0 |
| 262144 | 552.4 | 40.4 | 13831124 | 0 |

## Memory and overhead

After restoration, oxe.service returned HTTP 200 on /health. Its main process recorded zero ticks in 10.001 seconds (0.000% of one core). CmaFree recovered from a sampled low of 1,088 KiB during Qwen4 to 2,026,560 KiB, compared with 2,026,556 KiB at the start.

All processes ran with MemorySwapMax=0 and recorded zero VmSwap. CmaTotal was 2,097,152 KiB. CMA values below are free KiB before launch, lowest sampled after requests and one second after exit. Idle CPU measures process ticks across threads for ten seconds as a percentage of one core. Across 80 serial requests, HTTP wall time less prompt and prediction time had median **1.084 ms**, p95 **2.859 ms** and max **6.293 ms**. This includes client handling, queueing, rendering and tokenization. It excludes SSE and proxy hops.

| Process | Peak KiB | CMA before | Low | After | Idle % |
| --- | --- | --- | --- | --- | --- |
| mini-plain | 11603836 | 2026556 | 169972 | 1991356 | — |
| mini-dspark | 12811864 | 1991356 | 430860 | 1862328 | 0.0 |
| nano-plain | 5861900 | 1862328 | 1863316 | 1863960 | — |
| nano-dflash2 | 7711000 | 1863960 | 1865840 | 1869436 | 0.0 |
| qwen-plain | 21854876 | 1869436 | 1088 | 2024512 | — |
| qwen-dflash2 | 23122388 | 2024512 | 1088 | 2024512 | 0.3 |
| batch0 | 10108976 | 2024512 | 2024512 | 2024512 | — |
| batch1 | 10861504 | 2024512 | 2024512 | 2024512 | — |
| batch2 | 10853908 | 2024512 | 2024512 | 2024512 | — |
| batch4 | 11006132 | 2024512 | 2024512 | 2024512 | — |
| batch8 | 10982380 | 2024512 | 2024512 | 2024512 | — |
| ctx65536 | 11864792 | 2024512 | 2024512 | 2024512 | — |
| ctx131072 | 12505516 | 2024512 | 2024512 | 2024512 | — |
| ctx262144 | 13831124 | 2024512 | 2024512 | 2024512 | — |
| w8plain | 5877516 | 2024512 | 2024512 | 2026560 | — |
| w8spec | 7597376 | 2026560 | 2026560 | 2026560 | — |

The table compares v0.5.19 preview → this run. Peaks include any probes in the respective process. Median residuals use only primary requests.

| Process | Peak GiB | Median residual ms |
| --- | --- | --- |
| mini-plain | 11.062 → 11.066 | 0.997 → 1.025 |
| mini-dspark | 12.206 → 12.218 | 1.113 → 1.035 |
| qwen-plain | 19.544 → 20.842 | 1.371 → 1.097 |
| qwen-dflash2 | 20.659 → 22.051 | 1.056 → 1.010 |
| nano-plain | 5.587 → 5.590 | 1.137 → 1.126 |
| nano-dflash2 | 7.276 → 7.354 | 1.142 → 1.255 |

## Reproduction

The host reported X1E80100, 12 online cores, schedutil and a 3.4176 GHz ceiling. The tests used the existing boot with cma=2G. The service was restored between the main sweep and the separate W8A8 trial.

The binaries report `0.5.20-dev.26+ef58578`. Wave 20 SHA-256 is `1a9be8ef4fe6251b094d1a91f3e5f01fd73c504fbeac73d9a87660eab6357b49`. A fresh SDK 6.7.0.0 build with Clang 21.0.04 passed v73 DYN, SONAME, invoke export and SWIV checks with only libc.so and libgcc.so needed. This hash differs from the supplied d260ad9b reference. [Clean links can vary](X-PLUS-WAVE20-DSP-PINGPONG.md). No byte identity with that artifact is claimed.

The linked disassembly had zero vector register, predicate or vmem hits in invoke, all 16 op handlers, six locked dispatchers and the T0 GEMM, MoE, HC and attention drivers. The only undecoded words were zero in oxn_dmatest and push.

The SDK stayed outside Git. The temporary sysroot came from Debian bookworm-slim amd64 with libatomic1 and a relative loader link. QEMU used binfmt_misc.

```sh
export X86_SYSROOT=/tmp/oxn-dsp-w20/sysroot QEMU_LD_PREFIX=/tmp/oxn-dsp-w20/sysroot
npu/oxn/dsp/build.sh --sdk ~/.local/opt/qualcomm/Hexagon_SDK --out /tmp/oxn-dsp-w20
~/.local/opt/qualcomm/Hexagon_SDK/6.7.0.0/tools/HEXAGON_Tools/21.0.04/Tools/bin/hexagon-llvm-objdump -d --mcpu=hexagonv73 --mattr=+hvxv73,+hvx-length128b,+hmx /tmp/oxn-dsp-w20/liboxn_skel_v73.so
```

The first six commands reproduce the primary sweep. Batch0 generates controls. The final two commands cover W8A8. Run one server at a time with oxe.service stopped. MODEL_DIR below denotes a directory containing the named model files or links. The harness used the same systemd scope around the serial Python client and its child servers, with SIGTERM and a blocking wait between processes. The OS file cache remained intact. A temporary user unit override disabled SIGKILL and the stop timeout during service stops.

```sh
# mini-plain
systemd-run --user --scope -p MemorySwapMax=0 -p SendSIGKILL=no -p TimeoutStopSec=infinity env OXN_ATTENDED="1" OXE_NPU_STRICT="1" OXE_BATCH_MAX_SEQS="1" FASTRPC_LIB="/usr/lib/libcdsprpc.so" DSP_LIBRARY_PATH="$HOME/.local/lib/oxe/dsp;/usr/share/qcom/hexagon/v73" ~/.local/bin/oxe-server --host 127.0.0.1 --port 18519 --alias lab --fast-alias lab:fast --turbo-alias lab:turbo --engine oxe --model "$MODEL_DIR/MiniCPM5-15B-A2.5B-Q4_K_M.gguf" --ctx-size 16384 --ubatch-size 4096 --oxe-npu-prefill device --spec-draft-n-max 7 --no-idle-reprefill --spec-type none
# mini-dspark
systemd-run --user --scope -p MemorySwapMax=0 -p SendSIGKILL=no -p TimeoutStopSec=infinity env OXN_ATTENDED="1" OXE_NPU_STRICT="1" OXE_BATCH_MAX_SEQS="1" FASTRPC_LIB="/usr/lib/libcdsprpc.so" DSP_LIBRARY_PATH="$HOME/.local/lib/oxe/dsp;/usr/share/qcom/hexagon/v73" ~/.local/bin/oxe-server --host 127.0.0.1 --port 18519 --alias lab --fast-alias lab:fast --turbo-alias lab:turbo --engine oxe --model "$MODEL_DIR/MiniCPM5-15B-A2.5B-Q4_K_M.gguf" --ctx-size 16384 --ubatch-size 4096 --oxe-npu-prefill device --spec-draft-n-max 7 --no-idle-reprefill --spec-type draft-dspark --draft-model "$MODEL_DIR/MiniCPM5-15B-A2.5B-DSpark.gguf"
# nano-plain
systemd-run --user --scope -p MemorySwapMax=0 -p SendSIGKILL=no -p TimeoutStopSec=infinity env OXN_ATTENDED="1" OXE_NPU_STRICT="1" OXE_BATCH_MAX_SEQS="1" FASTRPC_LIB="/usr/lib/libcdsprpc.so" DSP_LIBRARY_PATH="$HOME/.local/lib/oxe/dsp;/usr/share/qcom/hexagon/v73" ~/.local/bin/oxe-server --host 127.0.0.1 --port 18519 --alias lab --fast-alias lab:fast --turbo-alias lab:turbo --engine oxe --model "$MODEL_DIR/Nanbeige4.3-3B-Q6_K.gguf" --ctx-size 16384 --ubatch-size 4096 --oxe-npu-prefill device --spec-draft-n-max 7 --no-idle-reprefill --spec-type none
# nano-dflash2
systemd-run --user --scope -p MemorySwapMax=0 -p SendSIGKILL=no -p TimeoutStopSec=infinity env OXN_ATTENDED="1" OXE_NPU_STRICT="1" OXE_BATCH_MAX_SEQS="1" FASTRPC_LIB="/usr/lib/libcdsprpc.so" DSP_LIBRARY_PATH="$HOME/.local/lib/oxe/dsp;/usr/share/qcom/hexagon/v73" ~/.local/bin/oxe-server --host 127.0.0.1 --port 18519 --alias lab --fast-alias lab:fast --turbo-alias lab:turbo --engine oxe --model "$MODEL_DIR/Nanbeige4.3-3B-Q6_K.gguf" --ctx-size 16384 --ubatch-size 4096 --oxe-npu-prefill device --spec-draft-n-max 7 --no-idle-reprefill --spec-type draft-dflash2 --draft-model "$MODEL_DIR/Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf"
# qwen-plain
systemd-run --user --scope -p MemorySwapMax=0 -p SendSIGKILL=no -p TimeoutStopSec=infinity env OXN_ATTENDED="1" OXE_NPU_STRICT="1" OXE_BATCH_MAX_SEQS="1" OXE_PREWARM="1" FASTRPC_LIB="/usr/lib/libcdsprpc.so" DSP_LIBRARY_PATH="$HOME/.local/lib/oxe/dsp;/usr/share/qcom/hexagon/v73" ~/.local/bin/oxe-server --host 127.0.0.1 --port 18519 --alias lab --fast-alias lab:fast --turbo-alias lab:turbo --engine qwen4 --model "$MODEL_DIR/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf" --ctx-size 16384 --ubatch-size 2048 --oxe-npu-prefill device --spec-draft-n-max 7 --no-idle-reprefill --spec-type none
# qwen-dflash2
systemd-run --user --scope -p MemorySwapMax=0 -p SendSIGKILL=no -p TimeoutStopSec=infinity env OXN_ATTENDED="1" OXE_NPU_STRICT="1" OXE_BATCH_MAX_SEQS="1" OXE_PREWARM="1" FASTRPC_LIB="/usr/lib/libcdsprpc.so" DSP_LIBRARY_PATH="$HOME/.local/lib/oxe/dsp;/usr/share/qcom/hexagon/v73" ~/.local/bin/oxe-server --host 127.0.0.1 --port 18519 --alias lab --fast-alias lab:fast --turbo-alias lab:turbo --engine qwen4 --model "$MODEL_DIR/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf" --ctx-size 16384 --ubatch-size 2048 --oxe-npu-prefill device --spec-draft-n-max 7 --no-idle-reprefill --spec-type draft-dflash2 --draft-model "$MODEL_DIR/Qwen4-35B-A3B-DFlash2-BF16.gguf"
# batch0
systemd-run --user --scope -p MemorySwapMax=0 -p SendSIGKILL=no -p TimeoutStopSec=infinity env OXN_ATTENDED="1" OXE_NPU_STRICT="1" OXE_BATCH_MAX_SEQS="1" FASTRPC_LIB="/usr/lib/libcdsprpc.so" DSP_LIBRARY_PATH="$HOME/.local/lib/oxe/dsp;/usr/share/qcom/hexagon/v73" ~/.local/bin/oxe-server --host 127.0.0.1 --port 18519 --alias lab --fast-alias lab:fast --turbo-alias lab:turbo --engine oxe --model "$MODEL_DIR/MiniCPM5-15B-A2.5B-Q4_K_M.gguf" --ctx-size 16384 --ubatch-size 4096 --oxe-npu-prefill device --spec-draft-n-max 7 --no-idle-reprefill --spec-type none
# batch1
systemd-run --user --scope -p MemorySwapMax=0 -p SendSIGKILL=no -p TimeoutStopSec=infinity env OXN_ATTENDED="1" OXE_NPU_STRICT="1" OXE_BATCH_MAX_SEQS="1" OXE_BATCH_SPEC="on" OXE_HTTP_BATCH="off" FASTRPC_LIB="/usr/lib/libcdsprpc.so" DSP_LIBRARY_PATH="$HOME/.local/lib/oxe/dsp;/usr/share/qcom/hexagon/v73" ~/.local/bin/oxe-server --host 127.0.0.1 --port 18519 --alias lab --fast-alias lab:fast --turbo-alias lab:turbo --engine oxe --model "$MODEL_DIR/MiniCPM5-15B-A2.5B-Q4_K_M.gguf" --ctx-size 16384 --ubatch-size 4096 --oxe-npu-prefill device --spec-draft-n-max 7 --no-idle-reprefill --spec-type draft-dspark --draft-model "$MODEL_DIR/MiniCPM5-15B-A2.5B-DSpark.gguf"
# batch2
systemd-run --user --scope -p MemorySwapMax=0 -p SendSIGKILL=no -p TimeoutStopSec=infinity env OXN_ATTENDED="1" OXE_NPU_STRICT="1" OXE_BATCH_MAX_SEQS="2" OXE_BATCH_SPEC="on" OXE_HTTP_BATCH="on" FASTRPC_LIB="/usr/lib/libcdsprpc.so" DSP_LIBRARY_PATH="$HOME/.local/lib/oxe/dsp;/usr/share/qcom/hexagon/v73" ~/.local/bin/oxe-server --host 127.0.0.1 --port 18519 --alias lab --fast-alias lab:fast --turbo-alias lab:turbo --engine oxe --model "$MODEL_DIR/MiniCPM5-15B-A2.5B-Q4_K_M.gguf" --ctx-size 16384 --ubatch-size 4096 --oxe-npu-prefill device --spec-draft-n-max 7 --no-idle-reprefill --spec-type draft-dspark --draft-model "$MODEL_DIR/MiniCPM5-15B-A2.5B-DSpark.gguf"
# batch4
systemd-run --user --scope -p MemorySwapMax=0 -p SendSIGKILL=no -p TimeoutStopSec=infinity env OXN_ATTENDED="1" OXE_NPU_STRICT="1" OXE_BATCH_MAX_SEQS="4" OXE_BATCH_SPEC="on" OXE_HTTP_BATCH="on" FASTRPC_LIB="/usr/lib/libcdsprpc.so" DSP_LIBRARY_PATH="$HOME/.local/lib/oxe/dsp;/usr/share/qcom/hexagon/v73" ~/.local/bin/oxe-server --host 127.0.0.1 --port 18519 --alias lab --fast-alias lab:fast --turbo-alias lab:turbo --engine oxe --model "$MODEL_DIR/MiniCPM5-15B-A2.5B-Q4_K_M.gguf" --ctx-size 16384 --ubatch-size 4096 --oxe-npu-prefill device --spec-draft-n-max 7 --no-idle-reprefill --spec-type draft-dspark --draft-model "$MODEL_DIR/MiniCPM5-15B-A2.5B-DSpark.gguf"
# batch8
systemd-run --user --scope -p MemorySwapMax=0 -p SendSIGKILL=no -p TimeoutStopSec=infinity env OXN_ATTENDED="1" OXE_NPU_STRICT="1" OXE_BATCH_MAX_SEQS="8" OXE_BATCH_SPEC="on" OXE_HTTP_BATCH="on" FASTRPC_LIB="/usr/lib/libcdsprpc.so" DSP_LIBRARY_PATH="$HOME/.local/lib/oxe/dsp;/usr/share/qcom/hexagon/v73" ~/.local/bin/oxe-server --host 127.0.0.1 --port 18519 --alias lab --fast-alias lab:fast --turbo-alias lab:turbo --engine oxe --model "$MODEL_DIR/MiniCPM5-15B-A2.5B-Q4_K_M.gguf" --ctx-size 16384 --ubatch-size 4096 --oxe-npu-prefill device --spec-draft-n-max 7 --no-idle-reprefill --spec-type draft-dspark --draft-model "$MODEL_DIR/MiniCPM5-15B-A2.5B-DSpark.gguf"
# ctx65536
systemd-run --user --scope -p MemorySwapMax=0 -p SendSIGKILL=no -p TimeoutStopSec=infinity env OXN_ATTENDED="1" OXE_NPU_STRICT="1" OXE_BATCH_MAX_SEQS="1" FASTRPC_LIB="/usr/lib/libcdsprpc.so" DSP_LIBRARY_PATH="$HOME/.local/lib/oxe/dsp;/usr/share/qcom/hexagon/v73" ~/.local/bin/oxe-server --host 127.0.0.1 --port 18519 --alias lab --fast-alias lab:fast --turbo-alias lab:turbo --engine oxe --model "$MODEL_DIR/MiniCPM5-15B-A2.5B-Q4_K_M.gguf" --ctx-size 65536 --ubatch-size 4096 --oxe-npu-prefill device --spec-draft-n-max 7 --no-idle-reprefill --spec-type draft-dspark --draft-model "$MODEL_DIR/MiniCPM5-15B-A2.5B-DSpark.gguf" --oxe-kv-quant q4_0
# ctx131072
systemd-run --user --scope -p MemorySwapMax=0 -p SendSIGKILL=no -p TimeoutStopSec=infinity env OXN_ATTENDED="1" OXE_NPU_STRICT="1" OXE_BATCH_MAX_SEQS="1" FASTRPC_LIB="/usr/lib/libcdsprpc.so" DSP_LIBRARY_PATH="$HOME/.local/lib/oxe/dsp;/usr/share/qcom/hexagon/v73" ~/.local/bin/oxe-server --host 127.0.0.1 --port 18519 --alias lab --fast-alias lab:fast --turbo-alias lab:turbo --engine oxe --model "$MODEL_DIR/MiniCPM5-15B-A2.5B-Q4_K_M.gguf" --ctx-size 131072 --ubatch-size 4096 --oxe-npu-prefill device --spec-draft-n-max 7 --no-idle-reprefill --spec-type draft-dspark --draft-model "$MODEL_DIR/MiniCPM5-15B-A2.5B-DSpark.gguf" --oxe-kv-quant q4_0
# ctx262144
systemd-run --user --scope -p MemorySwapMax=0 -p SendSIGKILL=no -p TimeoutStopSec=infinity env OXN_ATTENDED="1" OXE_NPU_STRICT="1" OXE_BATCH_MAX_SEQS="1" FASTRPC_LIB="/usr/lib/libcdsprpc.so" DSP_LIBRARY_PATH="$HOME/.local/lib/oxe/dsp;/usr/share/qcom/hexagon/v73" ~/.local/bin/oxe-server --host 127.0.0.1 --port 18519 --alias lab --fast-alias lab:fast --turbo-alias lab:turbo --engine oxe --model "$MODEL_DIR/MiniCPM5-15B-A2.5B-Q4_K_M.gguf" --ctx-size 262144 --ubatch-size 4096 --oxe-npu-prefill device --spec-draft-n-max 7 --no-idle-reprefill --spec-type draft-dspark --draft-model "$MODEL_DIR/MiniCPM5-15B-A2.5B-DSpark.gguf" --oxe-kv-quant q4_0
# w8plain
systemd-run --user --scope -p MemorySwapMax=0 -p SendSIGKILL=no -p TimeoutStopSec=infinity env OXN_ATTENDED="1" OXE_NPU_STRICT="1" OXE_BATCH_MAX_SEQS="1" OXN_W8A8="auto" FASTRPC_LIB="/usr/lib/libcdsprpc.so" DSP_LIBRARY_PATH="$HOME/.local/lib/oxe/dsp;/usr/share/qcom/hexagon/v73" ~/.local/bin/oxe-server --host 127.0.0.1 --port 18519 --alias lab --fast-alias lab:fast --turbo-alias lab:turbo --engine oxe --model "$MODEL_DIR/Nanbeige4.3-3B-Q6_K.gguf" --ctx-size 16384 --ubatch-size 4096 --oxe-npu-prefill device --spec-draft-n-max 7 --no-idle-reprefill --spec-type none
# w8spec
systemd-run --user --scope -p MemorySwapMax=0 -p SendSIGKILL=no -p TimeoutStopSec=infinity env OXN_ATTENDED="1" OXE_NPU_STRICT="1" OXE_BATCH_MAX_SEQS="1" OXN_W8A8="auto" FASTRPC_LIB="/usr/lib/libcdsprpc.so" DSP_LIBRARY_PATH="$HOME/.local/lib/oxe/dsp;/usr/share/qcom/hexagon/v73" ~/.local/bin/oxe-server --host 127.0.0.1 --port 18519 --alias lab --fast-alias lab:fast --turbo-alias lab:turbo --engine oxe --model "$MODEL_DIR/Nanbeige4.3-3B-Q6_K.gguf" --ctx-size 16384 --ubatch-size 4096 --oxe-npu-prefill device --spec-draft-n-max 7 --no-idle-reprefill --spec-type draft-dflash2 --draft-model "$MODEL_DIR/Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf"
```

POST to /v1/chat/completions on loopback port 18519 with X-Oxe-Session set to session. Use model=alias, cache_prompt=cache, temperature=0.0, stream=false and chat_template_kwargs.enable_thinking=false. Use the listed output counts as max_tokens for length finishes. Start with one user message. For follow-ups append the previous assistant content and turn2. Use the JSON templates and character slices from the UTF-8 output of `git show v0.5.18:crates/server/src/workspace_sam.rs`. All 40 plain and strict request hashes match the v0.5.19 preview. The replay omits separate turbo isolation probes. Batch user content is `Example {i}. ` followed by prose, with i starting at zero and a limit of 64. SHA-256 uses UTF-8 JSON with sorted keys, literal Unicode and compact separators, or raw UTF-8 for content. Values named VmHWM, VmRSS, VmSwap, MemAvailable and CmaFree are in KiB.
