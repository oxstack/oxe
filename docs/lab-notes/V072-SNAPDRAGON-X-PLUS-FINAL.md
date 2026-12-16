# v0.7.2 release benchmark on Snapdragon X Plus 8c

16 December 2026 · [Tested source at 8f3a8b6](https://github.com/oxstack/oxe/commit/8f3a8b62027a07cf38b3f7e1625b935b73117cbd) · [Raw timings, commands, hashes and NPU status](V072-SNAPDRAGON-X-PLUS-FINAL.json)

**Strict greedy matched plain on 45 of 45 responses.** All nine speculative warm edits reused the complete input. Each model had three speculative passes and one plain control. These results cover the pinned build ahead of the release tag.

## Strict single-slot medians

| Model | Request | Input / cached / output | Prefill tok/s | Decode tok/s | HTTP ms | Accepted / drafted | Peak RSS GiB |
|---|---|---:|---:|---:|---:|---:|---:|
| MiniCPM5 | Summary 2k | 2129 / 0 / 64 | 501.8 | 40.9 | 5805 | 27 / 58 | 10.49 |
| MiniCPM5 | Prose | 32 / 0 / 128 | 151.8 | 60.8 | 2314 | 50 / 82 | 10.70 |
| MiniCPM5 | Code | 44 / 0 / 160 | 121.0 | 63.2 | 2919 | 76 / 142 | 10.72 |
| MiniCPM5 | Cold edit | 983 / 0 / 192 | 602.6 | 65.8 | 4572 | 134 / 300 | 10.76 |
| MiniCPM5 | Warm edit | 983 / 983 / 192 | — | 170.4 | 1128 | 185 / 185 | 10.77 |
| Qwen4 | Summary 6k | 5548 / 0 / 64 | 199.7 | 15.7 | 31881 | 39 / 70 | 19.26 |
| Qwen4 | Prose | 44 / 0 / 128 | 29.3 | 23.8 | 6854 | 73 / 150 | 19.26 |
| Qwen4 | Code | 53 / 0 / 160 | 40.5 | 21.6 | 8653 | 70 / 143 | 19.26 |
| Qwen4 | Cold edit | 985 / 0 / 192 | 165.5 | 37.0 | 11145 | 198 / 230 | 19.26 |
| Qwen4 | Warm edit | 985 / 985 / 192 | — | 100.4 | 1923 | 204 / 204 | 19.26 |
| Nanbeige | Summary 2k | 2414 / 0 / 64 | 346.5 | 22.0 | 9873 | 46 / 100 | 7.12 |
| Nanbeige | Prose | 54 / 0 / 128 | 106.9 | 28.5 | 5011 | 89 / 224 | 7.14 |
| Nanbeige | Code | 65 / 0 / 160 | 82.9 | 23.1 | 7837 | 101 / 371 | 7.16 |
| Nanbeige | Cold edit | 1066 / 0 / 192 | 380.9 | 43.2 | 7245 | 174 / 267 | 7.16 |
| Nanbeige | Warm edit | 1066 / 1066 / 192 | — | 80.8 | 2378 | 183 / 198 | 7.19 |

## How to read the measurements

Each cell is the independent median of three fresh speculative servers. Counts show input / cached / output tokens. Prefill measures all newly processed input tokens divided by server prompt time. A dash means full prompt reuse. Decode uses server predicted tokens per second. Wall time covers a loopback HTTP request through the complete nonstreaming response, excluding startup and prewarm. RSS is the server process high-water mark sampled after that response, so it includes earlier requests. It excludes separately reserved DSP memory.

## Reproduction

- The X Plus X1P42100 ran Linux aarch64 with 32 GiB installed, 2 GiB CMA and the schedutil governor. The installed service was stopped during measurement. Every server ran directly from the worktree in its own user scope with `MemorySwapMax=0`. The scope swap peak and process swap were zero throughout the measured runs.
- The checkout still declares 0.7.1. Both locked release builds used `OX_BUILD_VERSION=0.7.2`. The server used `flash,flash-npu-device`, the production ggml libraries and the pinned public BSD-3 FastRPC headers. The receipt includes binary and model hashes.
- MiniCPM5-15B-A2.5B Q4_K_M used DSpark, Qwen4-35B-A3B UD-Q4_K_S used DFlash2 BF16, and Nanbeige4.3-3B Q6_K used DFlash2 Q4_K_M. Each used 16,384 context, 2,048 microbatch, automatic NPU prefill, draft depth 7, and disabled idle reprefill. Single-slot runs used `OXE_BATCH_MAX_SEQS=1` and `OXE_NPU_STRICT=1`. Two preliminary MiniCPM5 starts with automatic batching missed warm reuse and were excluded before collecting the single-slot set.
- The first five [Wave 5 requests](V071-APPLE-M4-PRO-METAL-PREFILL-WAVE5.json) per model ran in order. Summary names refer to the prompt keys. The exact input counts appear above. The Rust excerpts use Unicode character slices of [the frozen source](https://github.com/oxstack/oxe/blob/v0.5.18/crates/server/src/workspace_sam.rs). Each request uses one user message, temperature zero and thinking disabled. Both edits share a session and identical text. Only the repeat sets `cache_prompt=true`.
- Each speculative response was compared with the corresponding response from one fresh `--spec-type none` server per model. SHA-256 covers UTF-8 assistant content and, separately, the full assistant message. JSON hashes use sorted keys, compact separators and unescaped UTF-8. The comparison also checks request hash, finish reason and complete usage. This tests greedy HTTP outputs on this backend. It establishes neither logit equality nor sampled decoding parity. Omitted zero draft counters are recorded as zero.

## Hexagon and memory

The installed Open-LLVM v73 DSP matched the skeleton in the [v0.7.1 Linux aarch64 archive](https://github.com/oxstack/oxe/releases/download/v0.7.1/oxe-v0.7.1-linux-aarch64.tar.gz) byte for byte. An independent live CDSP echo and capability probe reported 8 MiB VTCM, `CAP_GEMM_W4A8`, `CAP_GEMM_W8A8` and W8A8 SwiGLU. The capability flags describe device support. The automatic path selected W8 dense prefill. Nanbeige used two CDSP sessions. MiniCPM5 and Qwen4 reported MoE W4A8 disabled.

Qwen4 enabled 331 dense linears, fused MoE FFN and QSA HMX. The harness waited for `OXE_PREWARM=1` to complete before timing. The plain expert quota was 218/256 per layer. Speculative quotas were 223/256, 224/256, 226/256. The remaining experts could require storage reads. The zero-swap results apply to the benchmark scopes. Other host processes used swap.

## FLUX.2 Klein at 512 × 512

One server handled the default fast request first and turbo second. Both used seed 7 and the same prompt. Both PNGs decoded at the requested dimensions with nonzero pixel variance. SHA-256 covers the PNG bytes. These single observations include HTTP transfer and can reflect first-use costs. The PNG hashes were identical for this prompt and seed. Other inputs can differ.

| Mode | Steps | HTTP ms | Peak RSS GiB | PNG SHA-256 |
|---|---:|---:|---:|---|
| fast | 4 | 26285 | 7.64 | `46bcab00f6d5b5cb2673b6f272be70ce23bb237b1945a8b8e7dc0fea3c73c8a8` |
| turbo | 4 | 22092 | 7.64 | `46bcab00f6d5b5cb2673b6f272be70ce23bb237b1945a8b8e7dc0fea3c73c8a8` |
