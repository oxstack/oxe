# v0.8.0 Track 3 preview · MLX affine inference on M4 Pro

On 16 December 2026 the parallel CPU path processed **30.50 prompt tok/s and 10.57 decode tok/s** on four short Qwen2.5 prompts. The original single-thread NEON path achieved 5.49 and 1.93 tok/s. Both matched the portable scalar implementation on every generated token. These are development measurements from a branch based on `bb231ea`. The binary still reports 0.7.2.

## Try the checkpoint

With release builds of `oxe` and `oxe-server` in the same directory, a local run can install the checkpoint automatically.

```sh
id=hf:mlx-community/Qwen2.5-3B-Instruct-4bit
oxe run "$id" 'What is 17 + 25? Answer only with the number.'
```

For an explicit install and persistent server, use the following commands.

```sh
oxe pull "$id" --dry-run
oxe pull "$id"
oxe serve --listen 127.0.0.1:8090
```

A matching GGUF retains priority. Use `hf:owner/repo:mlx` to force the checkpoint and use that same ID when chatting. Pull resolves the current Hub commit, downloads the files into `<model root>/<owner>--<repo>` and registers the directory. Rerun to resume an interrupted transfer.

The [tested Hub revision](https://huggingface.co/mlx-community/Qwen2.5-3B-Instruct-4bit/tree/4f83f8f146fdf28b512a06562b671d7af4fab457) has one 1,736,293,090-byte weight file and an index. The real pull resumed a curl-seeded partial file at byte 1,730,000,000 and verified the full LFS SHA-256. The original loader rejected the unpadded 105,178-byte header. Reading packed little-endian values from bytes works at this offset. The loader still validates tensor lengths, bounds and complete data coverage. After the fix, pull registered the checkpoint, explicit `models add` succeeded and a separate `run` with a fresh catalog reused the files and returned `42`. Two-shard loading was exercised with a local mock Hub.

## Plain greedy measurements

Apple M4 Pro, 48 GiB, macOS 27.2.1, eight performance cores. The model uses Qwen2, tied embeddings, affine U32-packed four-bit weights, group size 64 and F16 scales and biases. All runs used FP32 accumulation and KV. The CPU measurements used Rust 1.99.0 with release optimization, fat LTO and the repository's apple-m1 target. No GPU or SME backend was involved.

| Path | Runs | Prefill tok/s | Decode tok/s | Mean first token ms | Peak RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Portable scalar, one thread | 1 | 1.60 | 0.88 | 12,992 | 1,743.5 |
| Original NEON, one thread | 1 | 5.49 | 1.93 | 3,776 | 1,743.7 |
| Parallel NEON, eight workers | 2 | 30.50 | 10.57 | 680 | 1,795.5 |

The original engine already processed 16 prompt tokens per batch with eight-token NEON tiles. The baseline includes the header fix. The new kernel shares a weight read across a full 16-token tile. Workers claim output rows dynamically and preserve the four FP32 reduction lanes per row. FMA is used for F16 dequantization because the scale times an unsigned byte is exactly representable in FP32. Fusing the activation dot product would change rounding, so that multiply and add stay separate.

Each run used four independent ChatML user prompts without a system turn, 17/21/24/21 input tokens and 8/4/3/14 output tokens including end markers. Each prompt started with empty KV, 256-token capacity, no speculation and a 24-token generation limit. File pages were warm. The timer starts after tokenization, includes the output head and first argmax, and excludes model open. Prefill divides 83 tokens by summed first-token time. Decode divides 25 subsequent tokens by their elapsed time. Rates pool all runs for each path. Peak RSS is the largest process maximum reported by macOS `/usr/bin/time -l` around a standalone build of the greedy test body. The parallel path used about 52 MiB more peak RSS. The short workload and concurrent host activity limit extrapolation to longer sustained generation.

All **29/29 IDs** matched the scalar run on both parallel repetitions. Each decoded UTF-8 SHA-256 also matched. The [JSON receipt](V080-MLX-SAFETENSORS-BENCH.json) records prompts, IDs, hashes, per-prompt timings and RSS. The combined token digest uses little-endian u32 IDs in prompt order, including end markers. This checks greedy parity for this checkpoint and workload. It does not establish cross-backend logit accuracy.

## Live HTTP streaming

Both server builds used `oxe serve` on loopback, the checkpoint chat template, a 16,384-token context, temperature zero, automatic SAM and a 32-token cap. Wall time starts before the request and ends at the first nonempty text delta. The first request includes engine startup and 45 uncached tokens. The next four reuse 21 prefix tokens each. The public HTTP path includes the template's default system text, so its prose can differ from the plain harness.

| Route and task | Original ms | Parallel ms | Output on both builds |
| --- | ---: | ---: | --- |
| OpenAI cold math | 11,225 | 2,743 | 42 |
| OpenAI prose | 7,481 | 1,329 | Paris is the capital of France. |
| Anthropic code | 4,703 | 1,043 | `x**2` |
| OpenAI math | 6,000 | 1,164 | 42 |
| Anthropic JSON | 5,028 | 954 | `{"color": "blue"}` inside a Markdown fence |

Mean warm TTFT fell from 5,803 to 1,122 ms. The JSON value was correct but the fence prevents direct JSON parsing. The HTTP checks compare streamed content hashes between builds. The plain harness supplies token IDs. The optimized server sampled 0.0% CPU three seconds after the stream ended. The JSON includes the server's OpenAI timings and Anthropic token accounting.

## Repeat the parity check

Set `MLX_CHECKPOINT` to the downloaded directory at the measured revision. The ignored live test checks input IDs, generated IDs and output hashes against the receipt.

```sh
MLX_SCALAR=1 cargo test --release -p oxe-cli --test mlx_live -- --ignored --nocapture
cargo test --release -p oxe-cli --test mlx_live -- --ignored --nocapture
```
