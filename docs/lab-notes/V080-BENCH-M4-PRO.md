# oxe v0.8.0 release sweep on Apple M4 Pro

16 December 2026 · macOS 27.2.1 · 12 cores · 48 GiB unified memory · [Raw measurements and hashes](V080-BENCH-M4-PRO.json)

Qwen4 reached **65.48 tok/s on prose and 156.65 tok/s on warm edits** with built-in `blk.40` MTP at depth 3 and the default widened SAM. No external Qwen drafter was used. All 48 GGUF and nine MLX greedy comparisons matched their plain controls on generated token IDs, text and stop reason.

## Strict GGUF throughput

Rates are **median / arithmetic mean** in tok/s across three fresh servers, calculated before rounding. RSS is the maximum process peak across those passes in GiB. Prefill uses exact input counts. The remaining rate columns measure decode.

| Model | 4,096 prefill | 16,384 prefill | Prose | Code | Cold edit | Warm edit | Prose T=0.6 | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B | 346.80 / 346.33 | 390.17 / 386.99 | 65.48 / 65.18 | 66.96 / 67.02 | 139.27 / 140.24 | 156.65 / 156.96 | 70.57 / 70.68 | 19.56 |
| MiniCPM5-15B | 969.14 / 966.39 | — | 112.89 / 110.54 | 114.30 / 113.42 | 130.81 / 131.01 | 203.48 / 204.70 | 78.40 / 77.79 | 17.02 |
| Nanbeige4.3-3B | 323.33 / 333.63 | — | 37.32 / 35.99 | 35.67 / 35.10 | 48.56 / 48.64 | 84.26 / 84.04 | 47.28 / 48.50 | 6.98 |

The 4,096-token request ran first after health, so its rate includes first-use work. Every Qwen process logged the same three 40-layer Metal passes, with 4,096 rows for the first request, 4,096 for the start of the 16,384-token input and 985 for the cold edit. The [resident path](https://github.com/oxstack/oxe/blob/ff74bc36b5f5317011fa4bbc28d2b5c160bc0087/crates/server/src/qwen4_engine.rs#L6238-L6242) requires position zero and 128–6,144 rows. The 16K rate covers the initial Metal pass and the remaining prompt processing. Startup and scheduling differ between the two sizes.

The warm edit reused all 985 Qwen, 983 MiniCPM and 1,066 Nanbeige input tokens. Both edits generated 192 tokens. MiniCPM used DSpark and Nanbeige used DFlash2. Their process peaks include building a fresh packed weight cache.

## Qwen2.5-3B-Instruct-4bit on MLX Metal

With `OXE_METAL=on`, SAM more than doubled copy throughput but slowed prose and long-input decode. Plain is one control pass. SAM rates are median / mean across three passes, in tok/s.

| Case | Input | Output | Plain prefill | SAM prefill | Plain decode | SAM decode |
|---|---:|---:|---:|---:|---:|---:|
| short | 50 | 128 | 386.62 | 397.64 / 401.25 | 66.04 | 40.61 / 40.56 |
| long | 1435 | 64 | 499.38 | 498.61 / 498.58 | 48.22 | 27.10 / 27.10 |
| copy | 278 | 128 | 632.09 | 639.65 / 640.03 | 63.03 | 130.97 / 130.77 |

Warm HTTP time to first text was 187.59 ms plain and 184.82 / 185.41 ms with SAM. All three streamed text hashes matched plain. Peak RSS was 3.38 GiB with SAM.

## Verification and limits

Each greedy comparison checks SHA-256 of little-endian u32 generated IDs and UTF-8 content, output length and stop reason against run 0 on the same backend. Input hashes must match. GGUF bodies must also match byte for byte. Qwen passed 18/18, including 3/3 first-request 4K checks and 3/3 at 16K. MiniCPM and Nanbeige each passed 15/15. MLX passed 9/9. These checks establish exact output for the measured prompts. They cannot establish 0-ULP equality of full-vocabulary logits.

A separate **3/3 cold-start replay** used four new 16,384-position Qwen servers with `OXE_PREWARM=1`. Send the [prior receipt’s](V080-NATIVE-MTP-M4-PRO.json) `preliminary.prompts.warm_edit` string with its top-level request options as the first request. Dispatch began 2.01–3.74 ms after health. No prewarm completion had been logged. Every process ran the 40-layer Metal chain on 154 uncached tokens and reproduced the prior 48-token SHA-256 `d8d909a10f24a48451f242747c6cccdf20514a7eb22e3ee604035fb72e920c1a`.

All 16 main servers measured 0.0% idle CPU. Across the 66 default nonstreaming requests, HTTP wall time minus reported prompt and decode time had a median of 0.99 ms and a maximum of 5.32 ms. Three exceeded 3 ms. This includes client work and omits proxy and chat-template processing. Pretokenized requests cannot measure end-to-end tokenizer overhead.

FLUX.2 Klein weights were absent. There are no image wall times, Core ML W8 cache or IOSurface reuse results, or image parity claims in this sweep.

## How to reproduce the sweep

Use the [pinned source](https://github.com/oxstack/oxe/tree/ff74bc36b5f5317011fa4bbc28d2b5c160bc0087) on a 12-core Apple M4 Pro with 48 GiB of unified memory and macOS 27.2.1 (26B131). The workspace declares 0.7.2. The macOS release workflow supplies the version stamp. Both local arm64 binaries reported 0.8.0. The receipt includes their SHA-256 hashes and those of the model files and production ggml archives.

```sh
unset OpenMP_ROOT
export RUSTUP_TOOLCHAIN=1.100.1 OX_BUILD_VERSION=0.8.0
export OXF_GGML_PROD="$(mktemp -d)"
GGML_PROD_JOBS=10 bash tools/ci/build_ggml_prod.sh "$(mktemp -d)"
cargo build --release --locked -p server --bin oxe-server --features flash
cargo build --release --locked -p oxe-cli --bin oxe
```

For each model, start one plain server and then three default servers in sequence. Run one server at a time with a fresh `XDG_CACHE_HOME`, `OMP_NUM_THREADS=8`, `KMP_BLOCKTIME=0`, `OXE_BATCH_MAX_SEQS=1` and `OXE_METAL=auto` (MLX uses `on`). Use `--host 127.0.0.1 --port 19879 --alias lab --no-idle-reprefill --ubatch-size 2048` and set `--model` and `--ctx-size` as follows.

- Qwen4 uses the first UD-Q4_K_S shard, its sibling shard and the R4 cache, with 18,432 positions and `--engine qwen4 --flash-threads 8 --flash-threads-batch 8`. Only the target and R4 files are in its directory. The embedded head removes the need for a separate draft download. This cached target spans two GGUF files.
- MiniCPM5 Q4_K_M and Nanbeige Q6_K use 8,192 positions with adjacent DSpark and Q4_K_M DFlash2 files respectively. Both report SAM enabled and depth 7. All three GGUF plain controls use `--spec-type none`.
- MLX uses the Qwen2.5-3B-Instruct-4bit directory and 4,096 positions. Plain requests set `speculative` to false. The other three passes use the default SAM path.

### Inputs and timing

Render each user message ahead of time through a separate server's `/apply-template` with `return_tokens=true` and `chat_template_kwargs.enable_thinking=false`. Use the [Wave 5 prompt templates](V070-APPLE-M4-PRO-VS-LLAMACPP.json) and [workspace_sam.rs](https://github.com/oxstack/oxe/blob/b4e16c003722c2e95514ab4f321bcb8af43baba2/crates/server/src/workspace_sam.rs). For long prompts insert the source twice, concatenated, into the prefill2k template. Keep the first N−32 rendered IDs and the final 32. Edit uses the first 3,200 source characters.

POST the ID arrays to `/completion` with `return_tokens=true`, temperature zero and a distinct `X-Oxe-Session` per case except the edit pair. Send the 4,096-token prompt immediately after the first successful health check, then 16,384 for Qwen, then prose, code, edit and the same edit again. Output limits are 64 per long input, 128 for prose, 160 for code and 192 per edit. Only the second edit enables `cache_prompt`. Check zero reuse elsewhere and full reuse on the second edit. End each default GGUF pass with prose at T=0.6, seed 42 and a 48-token limit. Repeating one seed measures throughput and cannot validate a sampling distribution.

MLX runs prose, the 1,435-token prompt and a copy task in that order. The copy prompt starts with “Copy the following exactly, including repetitions:” and a newline, then “The quick brown fox jumps over the lazy dog. ” repeated 24 times including each trailing space. Finish with a streamed `/v1/chat/completions` request for “Explain how a binary search works in two sentences.” at temperature zero with a 48-token cap and cache reuse disabled. Time loopback HTTP to the first nonempty content delta on the warm server.

Rates use server `prompt_per_second` and `predicted_per_second`. Prefill covers the whole uncached ID array and excludes chat rendering and tokenization. RSS is the Darwin `wait4` process high-water mark through SIGTERM shutdown, including startup and any weight repacking. It does not measure total GPU or system memory. Idle CPU uses the process CPU-time change over three seconds after two seconds of settling. OS file pages may be warm throughout.
