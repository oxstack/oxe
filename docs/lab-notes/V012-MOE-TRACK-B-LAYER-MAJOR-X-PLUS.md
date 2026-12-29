# Qwen4 layer-major prefill on Snapdragon X Plus

**Archived negative result (PR #824 closed without merging; `OXE_QWEN4_LAYER_MAJOR` is not present on `main`).** Keep the ordinary schedule. On this device, layer-major cut cold process reads by 16.2–23.3% at 4,096–16,384 tokens, but every long-prompt pair lost throughput (-12% to -19%) because giving up cross-layer CPU/NPU overlap cost more than larger expert batches saved. The largest strict prompt took 10.22 seconds longer cold and 11.78 seconds longer warm. The measurements below preserve the physical Snapdragon X Plus qualification of the experimental branch based on `91ac265d`.

## Paired device results

Values are **A / B**, ordinary / layer-major. Each cell combines two observations per arm. The percentage is the change in prompt throughput. Wall seconds and GiB read are arithmetic means, RSS is the larger high-water mark. All 80 requests recorded **0 B** scope swap, with no MoE retries, wait failures or unpack failures. [Per-request measurements](V012-MOE-TRACK-B-LAYER-MAJOR-X-PLUS.csv) include exact byte counts, prompt times, admitted windows and strict logit digests.

| Tokens | Mode | State | Prefill tok/s | Change | Wall s | Read GiB | Peak RSS GiB |
|---:|---|---|---:|---:|---:|---:|---:|
| 2,048 | strict | cold | 251.77 / 249.52 | -0.9% | 8.50 / 8.58 | 17.02 / 17.02 | 15.78 / 15.78 |
| 2,048 | strict | warm | 395.55 / 382.19 | -3.4% | 5.47 / 5.65 | 4.41 / 4.41 | 15.86 / 15.86 |
| 4,096 | strict | cold | 266.17 / 265.50 | -0.2% | 15.78 / 15.97 | 22.48 / 17.25 | 15.84 / 16.15 |
| 4,096 | strict | warm | 357.30 / 308.23 | -13.7% | 11.77 / 13.58 | 9.51 / 7.09 | 15.92 / 16.22 |
| 4,096 | fast | cold | 282.03 / 250.50 | -11.2% | 14.86 / 16.89 | 22.49 / 17.26 | 15.84 / 16.15 |
| 4,096 | fast | warm | 359.15 / 308.53 | -14.1% | 11.68 / 13.54 | 9.51 / 7.09 | 15.92 / 16.22 |
| 4,096 | turbo | cold | 281.95 / 271.15 | -3.8% | 14.87 / 15.63 | 22.50 / 17.25 | 15.84 / 16.15 |
| 4,096 | turbo | warm | 356.61 / 305.40 | -14.4% | 11.76 / 13.67 | 9.52 / 7.11 | 15.93 / 16.22 |
| 10,357 | strict | cold | 295.64 / 259.54 | -12.2% | 35.41 / 40.33 | 36.74 / 30.77 | 16.00 / 16.53 |
| 10,357 | strict | warm | 329.33 / 270.24 | -17.9% | 31.77 / 38.66 | 23.30 / 20.32 | 16.06 / 16.60 |
| 10,357 | fast | cold | 297.76 / 258.91 | -13.0% | 35.10 / 40.39 | 36.74 / 30.77 | 16.00 / 16.53 |
| 10,357 | fast | warm | 328.09 / 278.76 | -15.0% | 31.86 / 37.44 | 23.33 / 20.31 | 16.06 / 16.60 |
| 10,357 | turbo | cold | 297.04 / 260.25 | -12.4% | 35.20 / 40.18 | 36.74 / 30.77 | 16.00 / 16.53 |
| 10,357 | turbo | warm | 316.13 / 276.76 | -12.5% | 33.05 / 37.71 | 23.42 / 20.33 | 16.06 / 16.61 |
| 16,384 | strict | cold | 306.07 / 257.40 | -15.9% | 53.91 / 64.13 | 48.37 / 38.61 | 16.05 / 16.62 |
| 16,384 | strict | warm | 327.86 / 265.25 | -19.1% | 50.31 / 62.09 | 34.38 / 27.96 | 16.11 / 16.70 |
| 16,384 | fast | cold | 305.97 / 254.83 | -16.7% | 53.89 / 64.77 | 48.37 / 38.63 | 16.05 / 16.62 |
| 16,384 | fast | warm | 327.13 / 267.95 | -18.1% | 50.38 / 61.42 | 34.48 / 27.93 | 16.11 / 16.70 |
| 16,384 | turbo | cold | 306.37 / 253.98 | -17.1% | 53.82 / 64.95 | 48.38 / 38.56 | 16.05 / 16.62 |
| 16,384 | turbo | warm | 327.46 / 269.86 | -17.6% | 50.35 / 60.99 | 34.20 / 28.07 | 16.10 / 16.69 |

Both arms used the ordinary path at 2,048. The two observations per arm cannot establish zero regression. The measured B windows at 4,096, 10,357 and 16,384 were respectively 4,096, 8,192 + 2,165 and 8,192 + 8,192 on every leg. All eight output IDs agreed within each length and mode. Strict full-logit digests matched across A and B.

## Method

Snapdragon X Plus, 32 GiB, Linux aarch64 and Hexagon v73. Qwen4-35B-A3B-UD-Q4_K_S, release build with `flash-npu,npu-device`, LTO off, eight codegen units. The same binary ran both arms. A used `OXE_QWEN4_LAYER_MAJOR=0`, B used `1`. Each prompt length and mode ran A1, B1, B2, A2 with a fresh server for each leg. Every leg issued two serial requests. Cold means the first request with prewarm off and empty expert slots. Warm means another full prefill on that server. No host page caches were dropped. Prompt caching was off and every measured request evaluated the complete input with zero prefix hits.

Context 17,408, ubatch 2,048, six decode threads and seven batch threads. Device prefill, strict NPU error handling, no speculative decode, single-sequence serving. The 13,824 MiB expert limit yielded 191 of 256 experts per layer. Each scope had a 25 GiB memory limit and swap disabled. Client wall time covers the entire loopback completion including eight greedy output tokens. Throughput divides total input tokens by summed server prompt seconds, excluding decode. Reads are request deltas of the server's Linux `read_bytes` counter, including all storage traffic attributed to the process. RSS is the process high-water mark sampled after each response. Warm RSS includes the cold request.

Input IDs came from the start of `docs/CPU-TARGET-AND-PLACEMENT.md` followed by `docs/ENVIRONMENT.md` at `91ac265d`, tokenized without special tokens. Each prefix left room for the separately tokenized suffix `\nWrite a detailed summary of the above technical document.\nSummary:\n`. The two longer prompts extend the same document. The independent quality test uses three different source texts.

## Correctness

The device test `layer_major_device_parity` compared 128 greedy choices at each length on matching histories, with finite logits over all 248,320 entries. All **384/384** choices matched. Mean KL from baseline to candidate was **0.0000000000** at each length at the reported precision. The 4,096 and 16,384 cases admitted one 4,096-row and two 8,192-row passes respectively. The 10,357 case admitted 8,192 rows and used the ordinary tail under memory pressure. A separate check of 8,192 + 2,165 matched the eight-row baseline checksum cold and warm.

After a 4,096-token prompt and 16 generated tokens in each relaxed mode, strict replay reused 4,096 tokens and recomputed the suffix. Both the next 16 greedy IDs and the full-logit digest matched uncached strict replay for both transitions.

## FFN window choice

A separate 8,192-token strict check compared one fresh server per implementation, each with one cold and one warm request. Both prototypes used the same attention projection splits. These are single observations outside the ABBA series.

| FFN schedule | Cold / warm tok/s | Cold / warm GiB read | Eight-position logit digest |
|---|---:|---:|---|
| Ordinary | 293.16 / 339.72 | 31.81 / 18.73 | Reference |
| Two 4,096-row windows | 267.36 / 289.66 | 25.07 / 14.52 | Match |
| One 8,192-row token-sharded reduction | 275.40 / 296.62 | 17.98 / 7.87 | Mismatch |

The compact version was faster than the windowed version here, but diverged at greedy token three. The opt-in path retains router-slot summation order and bounds the FP32 expert output at 256 MiB. It processes both windows before moving to the next layer. FP32 residuals span all layers. Matching the synchronous and asynchronous CPU/HMX projection splits was necessary for logit parity. Reduced storage traffic did not make up for the longer compute schedule on this configuration.
