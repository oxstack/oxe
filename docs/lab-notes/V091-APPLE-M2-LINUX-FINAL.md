# v0.9.1 release benchmark on Apple M2 Linux

On a 16 GiB MacBook Air, **oxe 8f76eb43 beat llama.cpp v1.2.0 on all ten median rates**. MiniCPM5 processed a 4,096-token prompt at 94.43 tok/s, 2.42× llama.cpp. Nanbeige generated code at 17.44 tok/s, 2.40× llama.cpp. Both models matched plain oxe on every greedy ID and text tested.

**The v0.9.0 regression check remains open.** Nanbeige code was 7.18% slower than the previous release. Two smaller declines are detailed below.

## Three-pass medians

Rates are tokens per second. Prefill covers the full prompt. The other columns measure decode over 32 output tokens. Warm edit repeats the previous request with prompt reuse enabled.

| Model and build | 4K prefill | Prose | Code | Cold edit | Warm edit |
|---|---:|---:|---:|---:|---:|
| MiniCPM5 oxe 8f76eb43 | 94.43 | 14.79 | 18.95 | 13.22 | 73.77 |
| MiniCPM5 llama.cpp v1.2.0 | 39.07 | 11.29 | 12.74 | 8.24 | 17.09 |
| MiniCPM5 oxe v0.9.0 | 50.94 | 2.45 | 4.61 | 4.24 | 36.51 |
| Nanbeige oxe 8f76eb43 | 45.98 | 9.01 | 17.44 | 9.45 | 37.77 |
| Nanbeige llama.cpp v1.2.0 | 25.70 | 6.95 | 7.27 | 6.76 | 6.80 |
| Nanbeige oxe v0.9.0 | 46.04 | 8.57 | 18.79 | 7.72 | 37.77 |

MiniCPM5 automatically selected the `tight_mini` policy in all three candidate launches. The server logged memory pressure, skipped the available DSpark companion and enabled lossless SAM. v0.9.0 loaded DSpark. The candidate improved all five medians against v0.9.0, from 1.85× on prefill to 6.04× on prose. These results apply to this memory pressure and request order.

Nanbeige used DFlash2 at depth seven on both oxe builds. Against v0.9.0, prose improved 5.11% and cold edit improved 22.31%. Prefill fell 0.14% and warm edit fell 0.0045% (37.76695 versus 37.76866 tok/s). Code measured 18.28, 17.44 and 15.54 versus 17.01, 18.79 and 21.76 tok/s. The candidate drafted 45 tokens and accepted 25 in each code pass. The previous release drafted 51, 32 and 43 and accepted 25, 24 and 26. Three passes cannot establish the cause or distinguish small changes from run variation.

## Memory and correctness

Each memory cell gives the median and maximum of three process peaks. MiniCPM5 reduced anonymous memory while its median total peak exceeded llama.cpp by 0.166 GiB. All 20 processes, including the plain controls, recorded **0 B swap, 0.00% idle CPU and zero OOM kills**.

| Model and build | Peak RSS (GiB) | Peak anonymous RSS (MiB) |
|---|---:|---:|
| MiniCPM5 oxe 8f76eb43 | 8.152 / 8.182 | 574.6 / 574.7 |
| MiniCPM5 llama.cpp v1.2.0 | 7.986 / 8.131 | 760.5 / 760.5 |
| MiniCPM5 oxe v0.9.0 | 8.097 / 8.291 | 1322.5 / 1323.4 |
| Nanbeige oxe 8f76eb43 | 5.710 / 5.711 | 5269.2 / 5270.5 |
| Nanbeige llama.cpp v1.2.0 | 7.735 / 7.907 | 6701.2 / 6701.2 |
| Nanbeige oxe v0.9.0 | 5.711 / 5.711 | 5270.4 / 5270.5 |

All oxe responses reported strict mode. For each model, compare the three candidate passes to one independent plain pass on the same build, CPU backend and request schedule. MiniCPM5 matched **390/390 IDs and 15/15 texts**. Nanbeige matched **390/390 IDs and 15/15 texts**. This checks greedy outputs on these prompts only. It does not test full logits, sampling or cross-engine equivalence.

## Reproduction

The [raw requests, responses, startup settings and counters](V091-APPLE-M2-LINUX-FINAL.json) use M for MiniCPM5-15B-A2.5B Q4_K_M and N for Nanbeige4.3-3B Q6_K. Each record identifies the build and pass. SHA-256 hashes cover all binaries, targets and companions.

- **Host.** On 18 December 2026, the Apple M2 host was a fanless 13-inch M2 MacBook Air with 16 GiB, Omarchy Linux aarch64 7.3.0-11-1-ARCH and performance governors. The Asahi ICD advertises Vulkan 1.4.363. Both engines ran on CPU with four decode workers on cores 4–7, eight prefill workers on cores 0–7 and a 16,384-token context.
- **oxe.** Build [8f76eb43](https://github.com/oxstack/oxe/commit/8f76eb438b2f25e3846583c85bf917a7427e8146) and [v0.9.0](https://github.com/oxstack/oxe/commit/b1cfb3e87bd2bf68f46c5508694ddd1fd4309dd7) separately with Rust 1.99.1 and `CARGO_TARGET_DIR=/tmp/oxe-target-v091-final cargo build --locked --release -p server --features flash --bin oxe-server -j4`. Copy each binary off tmpfs and clear the target directory before inference. Both crates declare 0.9.0. Launch with only `--model` and a loopback `--port`, leaving companions beside the targets.
- **llama.cpp.** Build [v1.2.0](https://github.com/ggml-org/llama.cpp/commit/7b923e60af99239b876f33c192b736623ab573cf) with GCC 16.1.1, CMake Release, GGML_NATIVE on, shared libraries, UI and OpenSSL off. The shallow tag build prints `1.2.0-dev` and `7b923e6`. Use the same model and port with `-c 16384 -np 1 -t 4 -tb 8 -C f0 -Cb ff --cpu-strict 1 -ngl 0 --no-webui` and add `--no-repack` only for MiniCPM5, following the [Air baseline](V091-AIR-RESIDENCY.md).
- **Order.** Complete MiniCPM5 first. For each model, start fresh processes in the order candidate, llama.cpp, v0.9.0. Rotate the first build to the end for each subsequent round. Finish with one separate candidate run adding `--spec-type none`. Wait up to 45 seconds before each launch for the hottest thermal zone to fall below 55 °C. Leave the OS file cache intact. File residency and available RAM can vary across runs.
- **Requests.** Send five serial greedy `/completion` requests with EOS ignored and token IDs returned. Omit `exactness` throughout. Measure the server's whole-prompt rate for 4,096 uncached IDs (1024–5119) followed by two outputs. This differs from the earlier 128-ID prefill. Use each server's prediction rate for 32 outputs per remaining request. These short decode samples exclude prompt time and server startup. Prose, code and cold edit take 21, 22 and 122 input tokens for MiniCPM5 and 22, 24 and 123 for Nanbeige. Only the immediate identical edit repeat enables prompt reuse. oxe reused the entire prompt and llama.cpp recomputed its last token. Cold refers to prompt reuse only. Equal output lengths can involve different continuations and expert traffic.
- **Accounting.** Sample server RssAnon every 50 ms and read VmHWM for total peak RSS, including file-backed pages. Short anonymous peaks can escape sampling. Check VmSwap and the fresh systemd scope's memory.swap.peak with MemorySwapMax=0 and host swap disabled. After two seconds of rest, measure process user plus system ticks over five seconds at 100 Hz. Zero observed ticks gives 0.00% at this resolution.
