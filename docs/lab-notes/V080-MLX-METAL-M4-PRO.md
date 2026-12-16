# v0.8.0 preview · Native MLX affine Metal on M4 Pro

Use `OXE_METAL=on` on Apple Silicon to try the resident graph. The default `auto` and explicit `off` use the existing CPU engine. This experiment builds on [Track 3](V080-MLX-SAFETENSORS-BENCH.md) at `685334995ece1561599dd073c589074506f5fd8d`. The [machine-readable receipt](V080-MLX-METAL-M4-PRO.json) includes independent greedy IDs and timings, logit comparisons, allocation counts and streamed request results.

```sh
cargo build --release -p oxe-cli -p server
export PATH="$PWD/target/release:$PATH"
OXE_METAL=on oxe run hf:mlx-community/Qwen2.5-3B-Instruct-4bit:mlx 'What is 17 + 25?'
```

## What runs on Metal

Every cache owns a command queue, compiled pipelines, packed weights, FP32 KV and reusable scratch. Weight upload happens once at cache creation. The tied output head shares the embedding buffers. The mapped checkpoint remains available to the CPU. The launcher budgets for the upload overlapping those file-backed pages. Admission checks validate context without uploading a graph.

The 32-lane GEMV and four-row verification kernels share the FP32 dot product. Proposals always use the same lane reduction as single-token decode. Prefill above 16 rows uses 32 × 32 tiles with FP32 SIMD-group matrix accumulation, including a masked tail. A serial compute encoder records embedding lookup, RMSNorm, projections, bias, split-half RoPE with the model's frequency table, causal grouped-query attention, residuals, SwiGLU and final readout. Long attention merges eight partial online softmax reductions per head. Each chunk of up to 128 IDs commits and waits once. The server can request a single greedy winner. Sampling and verification read full logits. Rewinding changes the valid length and later steps overwrite discarded rows.

Eligible models have fully affine dense projections and embeddings, four or eight bits, groups of 32, 64 or 128, F16 or BF16 parameters, and head widths of 32, 64 or 128. This covers compatible Qwen2, Qwen3, Llama and Mistral configurations. Gemma, MoE, mixed dense projections, unsupported sizes and logit caps stay on CPU. An eligible graph that fails to allocate or execute returns an error. CPU and GPU use distinct server arithmetic IDs. The CPU engine remains available on other platforms.

## Measurements

Apple M4 Pro, 48 GiB, eight performance cores, macOS 27.2.1, Rust 1.99.0 release build with the repository's apple-m1 target and fat LTO. File pages were warm. The machine was shared with build and test activity. These single runs describe this preview, with no claim of an isolated hardware maximum.

### Plain greedy, same four Track 3 prompts

| Backend | Prefill tok/s | Decode tok/s | Mean TTFT ms | Peak RSS MiB | Exact IDs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Portable scalar | 1.63 | 0.93 | 12,735 | 1,744.0 | 29/29 |
| NEON, eight workers | 28.72 | 10.24 | 723 | 1,752.0 | 29/29 |
| Metal, fresh cache per prompt | 259.04 | 71.75 | 80 | 3,414.8 | 29/29 |
| Metal, same graph rewound | 340.83 | 75.17 | 61 | — | 29/29 |

Each user-only ChatML prompt started at position zero with 256-token capacity, no speculation and a 24-token limit. Rates divide 83 total inputs by summed first-token time and 25 subsequent outputs by summed decode time. TTFT begins after tokenization and cache construction and includes the output head and host argmax. The rewound run also processed the longer prompts below, with a combined process peak of 3,421.4 MiB. The fresh-cache figures are the direct Track 3 comparison. They clear the original **30.50 / 10.57** gate by **8.49× / 6.79×**. Short prompts fell below the 500 / 80 tok/s targets.

### Long prompts and full-vocabulary comparison

| Prompt tokens | Decode tokens including first | Metal prefill tok/s | Metal decode tok/s | TTFT ms | Exact IDs |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,435 | 128 | 502.16 | 51.88 | 2,858 | 128/128 |
| 2,491 | 128 | 411.35 | 41.41 | 6,056 | 128/128 |

The two additional cases repeat a lighthouse passage 128 and 224 times and request a story. They use empty KV and 4,096-token capacity. The JSON includes the generator text and all IDs. The longer NEON run overlapped other work and a brief scheduling pause, so its timings are diagnostic only. The comparison used a standalone release build of the CPU test body, with the same reference row format as the included harness.

**285/285** independent greedy IDs matched NEON across the four short tasks and two long cases. Replaying the CPU prefixes separately also matched **285/285** winners. Over all 151,936 finite logits at each step, maximum absolute difference was 0.001142 or less, minimum cosine was 0.99999999819 and maximum KL(NEON ‖ Metal) was below 2.68e-8 nats. Reduction order differs. These measurements do not prove equivalence on arbitrary prompts. The portable scalar test covers the four short prompts and synthetic 4-bit and 8-bit fixtures. The real model was 4-bit only.

**Promotion remains pending.** RSS includes both the mapped checkpoint and shared upload. The peak grew by about 1,663 MiB relative to NEON. macOS reported a separate Metal process peak footprint of 1,862.4 MiB. Four real checkpoint load, replay and drop cycles each reported 1,786,265,600 Metal bytes before and after replay and 475,136 bytes after drop. No growth was observed. The reload test checks all 16 verification rows bit for bit against single-token forward calls, then overwrites KV and replays the prompt. Independent FP32 and llama.cpp Metal reference gates remain outstanding. Keep the default CPU policy while those gates and upload memory are unresolved.

### Live HTTP streaming

| Route | Cold math TTFT ms | Warm prose TTFT ms | 128-token copy tok/s |
| --- | ---: | ---: | ---: |
| OpenAI chat completions | 985.5 | 121.6 | 67.54 plain, 132.79 SAM |
| Anthropic messages | 705.8 | 121.7 | 132.57 with SAM requested |

The first cycle reproduced the five mixed Track 3 outputs by SHA-256, including the JSON fence. Its four warm requests averaged 90.7 ms to first nonempty text. The second cycle started fresh on Messages. Cold TTFT includes child startup and graph preparation. Warm prose reuses 21 prompt tokens. Complete copy-prompt reuse reduced TTFT to about 3–6 ms. Each cycle sampled 0.0% CPU for both proxy and child three seconds after the last stream. Maximum sampled child RSS was 3,464.5 MiB.

Sustained rates pool two repetitions per setting, using tokens after the first divided by wall time from first text through stream close. The 222-token copy prompt produced identical 128-token content hashes across both routes and settings. SAM gave a 1.97× OpenAI speedup. On the shorter 20-token repetition output it slowed OpenAI decode from 63.98 to 37.41 tok/s. The Messages route ran at similar rates with either requested flag, so these results establish no separate Messages plain baseline. The JSON records requested flags, endpoint accounting, output hashes and OpenAI phase timings.

## Reproduce

The model is [mlx-community/Qwen2.5-3B-Instruct-4bit at 4f83f8f](https://huggingface.co/mlx-community/Qwen2.5-3B-Instruct-4bit/tree/4f83f8f146fdf28b512a06562b671d7af4fab457), with F16 affine parameters, group 64 and tied embeddings. Set `MLX_CHECKPOINT` to that local directory. Check the weight SHA-256 against the receipt before comparing. Use a fresh scratch file for the CPU logits. Run the tests separately to isolate GPU allocation accounting.

```sh
export MLX_CHECKPOINT
export MLX_LOGITS="$(mktemp -d)/reference.f32"
cargo test --release -p oxe-cli --test mlx_live --no-run
MLX_SCALAR=1 OXE_METAL=off cargo test --release -p oxe-cli --test mlx_live greedy_receipt -- --ignored --nocapture
for mode in off on; do
    OXE_METAL=$mode cargo test --release -p oxe-cli --test mlx_live greedy_receipt -- --ignored --nocapture
    OXE_METAL=$mode cargo test --release -p oxe-cli --test mlx_live metal_receipt -- --ignored --nocapture
done
OXE_METAL=on cargo test -p model --lib mlx_metal_scalar_and_replay -- --ignored
OXE_METAL=on cargo test -p oxe-metal --test mlx -- --ignored --nocapture
OXE_METAL=on cargo test -p server --lib mlx_strict_prefill_sam_and_replay
python3 -I tools/lab/mlx_metal_http.py
```

For peak RSS, run the emitted release test executable directly under `/usr/bin/time -l` with the same environment and test filter. Running Cargo under the timer can include compiler memory. The HTTP harness creates a temporary catalog and starts a fresh proxy and child for each cycle. It registers the same checkpoint at 16,384 tokens, sends loopback SSE requests at temperature zero and shuts down with SIGTERM.
