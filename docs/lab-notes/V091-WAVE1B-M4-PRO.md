# Qwen4 Metal kernel qualification on M4 Pro

17 December 2026 · Preview for PR #296 · [Passes, output hashes and references](V091-WAVE1B-M4-PRO.json)

Keep all six switches off. No variant beat or matched v0.9.0 across all seven medians. The strongest candidate, `q8`, improved prose by 2.7% and warm edits by 1.4% over v0.9.0, while sampled decode fell 0.8% and 16K prefill fell 1.3%. Against the switches-off build it also lost 0.5% on cold edits. These small differences can reflect run noise. The step switches do not accelerate the whole-prompt prefill graph. The fused `hc` path cut prose throughput by 68%.

## Three interleaved passes

The first two rates measure whole-prompt prefill. The next five measure sustained decode. All rates are medians in tokens/s. The last two columns give the median and maximum process peak RSS in GiB from Darwin wait4 after SIGTERM. They exclude any unified memory outside process RSS.

| Arm | 4,096 | 16,320 | Prose | Code | Cold edit | Warm edit | Sampled | Median peak | Max peak |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 641.43 | 460.19 | 68.47 | 73.09 | 116.78 | 145.76 | 79.47 | 19.20 | 19.75 |
| off | 650.11 | 462.91 | 69.11 | 71.08 | 117.41 | 146.22 | 78.67 | 19.46 | 19.78 |
| gate | 654.88 | 453.23 | 64.71 | 68.93 | 111.34 | 139.02 | 75.44 | 20.14 | 20.35 |
| down | 650.60 | 451.87 | 69.08 | 71.08 | 113.67 | 141.95 | 78.53 | 20.36 | 20.38 |
| split | 655.88 | 461.69 | 67.30 | 71.21 | 113.68 | 142.59 | 78.79 | 19.61 | 20.31 |
| tail | 654.40 | 459.38 | 65.72 | 71.20 | 108.32 | 132.23 | 76.92 | 19.78 | 19.84 |
| q8 | 649.38 | 454.33 | 70.34 | 73.44 | 116.81 | 147.76 | 78.83 | 19.86 | 20.44 |
| hc | 653.43 | 457.74 | 21.66 | 22.19 | 64.49 | 109.86 | 23.31 | 19.94 | 20.18 |
| llama | 529.01 | 507.27 | 43.30 | 43.44 | 43.45 | 43.28 | 43.38 | 23.92 | 24.22 |

The base was [v0.9.0](https://github.com/oxstack/oxe/commit/b1cfb3e87bd2bf68f46c5508694ddd1fd4309dd7). The [rebased trial](https://github.com/oxstack/oxe/commit/a85af87a422e0156239e30b633b74dfe09288cb4) used an empty OXE_METAL_QWEN_KERNELS value for off or one named switch per process. The subsequent startup registry change only removes a spurious unknown-variable warning. Each oxe binary used the pinned production ggml build and Rust 1.99.0 release Flash server. [llama.cpp v1.2.0](https://github.com/ggml-org/llama.cpp/commit/7b923e60af99239b876f33c192b736623ab573cf) used a native release build with embedded Metal, one slot, 99 GPU layers requested and 16,384 context. Each engine used its own default sampling filters and speculation settings.

On a 48 GiB M4 Pro running macOS 27.3, each pass used fresh loopback servers with separate cache directories, a six-second settling delay after preparation or readiness, and the same Qwen4-35B-A3B UD-Q4_K_S shards including IQ4_NL n-grams. Filesystem cache and clocks were uncontrolled. We used the [v0.9.0 prompt protocol](V090-APPLE-M4-PRO-FINAL.md#reproduction) and sent the same rendered IDs to both engines. Outputs were 64, 64, 128, 160, 192, 192 and 48 tokens. Only the repeated edit enabled prompt caching. It reused 985 of 985 IDs on oxe and 981 on llama.cpp. Only sampled prose used temperature 0.6 and seed 42. The 16K request filled context and oxe reported truncation after all 64 tokens.

## Correctness

All eight oxe arms matched their respective separate plain servers and the v0.9.0 plain oracle on all three passes. The 144 greedy and 24 sampled checks compare token IDs, text, count, stop type and truncation. A single seed cannot establish sampling distribution equivalence. Across engines only the two edit token sequences matched on each pass. The model-free Metal step suite passed using runtime compilation. The optional offline compiler was unavailable.

The [teacher-forced procedure](V071-APPLE-M4-PRO-METAL-PREFILL-WAVE4.md#reproduction) used the 5,548-ID summary, the current llama.cpp tag for both references and 64 aligned positions. All 248,320 logits per position were finite. All eight oxe Metal dumps and continuations were byte-identical. Mean KL in nats from the independent FP32 projection and KV reference was 0.00310809 for oxe and 0.00356808 for llama.cpp Metal. Each agreed with FP32 on 63 of 64 winners. The two Metal paths agreed on 64 of 64, with mean KL of 0.00200407 from llama.cpp to oxe.
