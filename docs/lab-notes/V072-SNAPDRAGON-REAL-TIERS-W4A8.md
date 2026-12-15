# Snapdragon X Elite tier ablation

**Keep the existing tier defaults.** No tested combination passed the speed, quality and strict parity gates together. The biggest warning came from MiniCPM5. Capping its 16 routed experts at six sped up prose by 28% but cut warm edit throughput by 52%. At four experts it failed all three raw JSON requests. These are development measurements on Linux aarch64, Snapdragon X Elite 12-core, 32 GiB shared RAM, 2 GiB CMA and Hexagon v73.

[Per-request timings, SHA-256 digests and model answers](V072-SNAPDRAGON-REAL-TIERS-W4A8.json) include failed cases. The answers are model output and may contain incorrect or incomplete code. No release or showcase claims change.

## Decode with exact candidate matching

Medians in tokens/s over three greedy passes. The summary column measures generation following the prefill prompt. Cold and warm edits used the same source, with full prompt reuse only on the warm request.

| Model | Configuration | Summary | Prose | Code | Cold edit | Warm edit |
|---|---|---:|---:|---:|---:|---:|
| Qwen4 | Plain | 29.3 | 30.5 | 30.8 | 29.7 | 30.2 |
| Qwen4 | Strict | 56.5 | 54.2 | 57.6 | 89.1 | 133.8 |
| Qwen4 | Six + 5% | 67.6 | 68.7 | 69.2 | 121.1 | 129.8 |
| Qwen4 | Four | 58.7 | 63.1 | 43.9 | 115.5 | 107.4 |
| Qwen4 | Combined six | 59.0 | 66.4 | 37.1 | 131.1 | 129.2 |
| Qwen4 | Combined four | 53.2 | 44.9 | 42.9 | 121.5 | 129.2 |
| MiniCPM5 | Plain | 37.6 | 60.6 | 60.8 | 50.1 | 48.9 |
| MiniCPM5 | Strict | 41.3 | 60.8 | 66.9 | 66.1 | 218.6 |
| MiniCPM5 | Six + 5% | 44.1 | 77.8 | 73.0 | 57.8 | 103.9 |
| MiniCPM5 | Four | 41.7 | 74.8 | 78.3 | 58.5 | 147.6 |
| MiniCPM5 | Combined six | 46.7 | 68.2 | 80.7 | 70.6 | 86.5 |
| MiniCPM5 | Combined four | 55.4 | 74.0 | 76.8 | 63.6 | 86.1 |

Each server ran the same ordered workloads. The main trial rotated Strict, six and four across passes. The combined trial paired the caps with W4A8, the private FFN edge request and sparse budgets of 512 and 256. Startup placement required separate processes for plain, W4A8 and other weight configurations. No Strict request used a W4A8 process. The two-mode trial order was AB, BA, AB. Repeated prompts can warm SAM even with zero prompt KV reuse. Differences in accepted tokens, answer length, shared experts and run order all affect decode speed. The individual lever results cannot be multiplied together.

## Whole-prompt prefill

Median prompt tokens/s with no prompt cache hit, using 2,181 Qwen4 or 2,129 MiniCPM5 input tokens. The standard column uses the Strict rows of the rotating run. Explicit W8A8 and W4A8 used full router budgets. The VTCM column adds `OXN_WAVE18_FFN=1` for eligible gate/up, SwiGLU and down batches.

| Model | Standard device | W8A8 | W4A8 | W4A8 with VTCM requested | Combined six | Combined four |
|---|---:|---:|---:|---:|---:|---:|
| Qwen4 | 310.7 | 301.0 | 278.1 | 251.1 | 264.0 | 246.5 |
| MiniCPM5 | 754.6 | 477.4 | 646.9 | 624.2 | 638.7 | 639.2 |

MiniCPM5 W4A8 beat explicit W8A8 by 35.5% but trailed its standard device schedule by 14.3%. Qwen4 W4A8 trailed both controls. The standard server can select native quantized weights. The 58 MiniCPM5 and 171 Qwen4 W4A8 plan counts describe packing requests. Some operations keep their original format. The MiniCPM5 counters recorded three private FFN submissions in the dedicated VTCM trial and twelve in the combined trial. Qwen4 reported a fused shared-expert chain at startup. We did not measure its VTCM transactions. The private edge only covers eligible pairs and has a 2 MiB limit within the 8 MiB VTCM.

## Other decode probes

Prose tokens/s with the standard prompt backend. The mass and unthresholded six arms shared one process. Five and three shared another. These screening arms used the quality probes and prose only.

| Model | Five + 5% | Three | Mass 0.78 | Six alone |
|---|---:|---:|---:|---:|
| Qwen4 | 49.9 | 41.0 | 54.6 | 44.5 |
| MiniCPM5 | 60.7 | 71.9 | 62.6 | 66.8 |

For `OXE_KV_SPARSE_TOPK`, the full-router control and sparse arm generated 96 tokens from 17,000 source characters using the summary template. The existing Qwen4 QSA selector retained sinks and local pools within a 256-token budget. MiniCPM5 used its existing sparse attention selector with one middle chunk plus sink and local chunks above 4K. This measures a change in selection, with no new KV quantizer.

| Model | Input tokens | Standard selection | Sparse | Combined six | Combined four |
|---|---:|---:|---:|---:|---:|
| Qwen4 | 4,773 | 120.7 | 67.0 | 52.9 | 57.9 |
| MiniCPM5 | 4,676 | 129.7 | 46.8 | 51.6 | 60.5 |

The long-context control and sparse arm reused a resident drafter. Qwen4's first pair ran at 40.2 and 53.9 tokens/s and the order flipped on later passes. These end-to-end results cannot isolate attention kernel latency.

## Correctness and quality

**Strict parity failed on one mixed-tier MiniCPM5 code completion.** Comparing the same iteration, request hash, content hash, message hash, usage and finish reason gave 24/24 matches for Qwen4 and 23/24 for MiniCPM5. All three plain MiniCPM5 LRU answers hashed to `ac2edf1e4acc…`. The third Strict answer in the rotating run hashed to `66a179251363…`. A fresh Strict-only MiniCPM5 process matched 24/24, including that case. The cause remains unresolved. This check covers greedy HTTP outputs in the lab binary. It cannot establish full-logit zero-ULP equivalence, sampled exactness or KV isolation.

Each cell below counts successes out of three repeated requests per probe. The native tool probe used a separate process with the same tier settings. The plain-text JSON task required the entire response to parse as the requested object. Qwen4 put correct objects inside Markdown fences, which failed that requirement. Native calls required one parsed `get_weather` call with only `city=Oslo` and a tool-call finish reason. No external tool was invoked.

| Model | Configuration | Rust | Raw JSON | Native call | Capital |
|---|---|---:|---:|---:|---:|
| Qwen4 | Strict | 3 | 0 | 3 | 3 |
| Qwen4 | Six + 5% | 3 | 0 | 3 | 3 |
| Qwen4 | Four | 3 | 0 | 3 | 3 |
| Qwen4 | Combined six | 3 | 0 | 3 | 3 |
| Qwen4 | Combined four | 3 | 0 | 3 | 3 |
| MiniCPM5 | Strict | 3 | 3 | 0 | 3 |
| MiniCPM5 | Six + 5% | 0 | 3 | 0 | 3 |
| MiniCPM5 | Four | 0 | 0 | 0 | 3 |
| MiniCPM5 | Combined six | 1 | 3 | 3 | 3 |
| MiniCPM5 | Combined four | 0 | 1 | 2 | 3 |

The Rust probe requested a widening square function in 96 tokens. We removed a leading code fence, took the code before the closing fence, appended a function pointer signature check and compiled unique replies using Rust 1.100.1 with `--crate-type=lib --emit=metadata`. Truncated or malformed answers count as failures. Generated code was never executed. The longer LRU task was a throughput sample. MiniCPM5 four-way output included corrupted syntax even before the token limit. Full-router W4A8 alone passed the short Rust and capital probes on both models in all three passes. One Oslo question cannot establish broad factual accuracy.

Manual review found recognizable summary openings about the tenant-scoped suffix automaton on MiniCPM5 and the turn sentinel on Qwen4. The 64-token cap truncated explanations. MiniCPM5's four-way prose and code included malformed phrases or syntax, and three-way Rust included gibberish. There is no general coherence or loop-free guarantee.

Across 558 HTTP responses, peak sampled process high-water marks were 21.97 GiB for Qwen4 and 12.35 GiB for MiniCPM5. Both cgroups reported zero swap. After the final trial the installed service returned HTTP 200 with zero swap. The installed v0.7.1 skeleton hash was unchanged.

## Method

One corrected release binary built from `fcf0364` plus temporary lab changes ran all recorded trials. The first build only applied the overrides to schema requests. We discarded its runs and checked the ordinary chat configuration in the replacement server logs. The lab switches and DSP modifications were removed after testing. The added router regression covers fixed top-6/5/4/3 selection and renormalization on two lanes in the existing MiniCPM5 fixture.

* The model resolver in `tools/lab/snapdragon` checked both UD-Q4_K_S shards, the MiniCPM5 Q4_K_M file and the matching BF16 DFlash2 and DSpark files against the showcase byte counts. Qwen4 prewarmed all 40 layers at 256/256 quota. No model file hashes were taken.
* The harness used the v0.7.0 showcase templates and verified their source slices against `b019b8c` before sending requests. Context was 16,384, microbatch 2,048 for Qwen4 and 4,096 for MiniCPM5, temperature zero, thinking off, one sequence, draft limit seven. Summary, prose, LRU and edit budgets were 64, 128, 160 and 192 tokens. Plain disabled speculation. The lab candidates kept CPU drafting and set relaxation to zero, with no additional draft vocabulary cap.
* The decode trial used `OXE_MOE_TOPK_CAP` and `OXE_MOE_MIN_PROB_RATIO` on middle layers, preserving the first three and last two. Selection kept the heaviest routes up to the cap, dropped weights below the given fraction of the largest, and renormalized survivors with the model scale. A nominal zero used a floor of 1e-10. The mass arm (encoded as 78 in the logs) stopped at 78% of the original selected weight. Exact-copy paths can bypass pruning. These are configured budgets, without per-layer DRAM counters.
* `OXE_TIER_W4A8_PREFILL` requested group-128 dense packing on eligible W8A8 projections. The prototype adapted the HVX SwiGLU and batched down projection from `65efe46`. The device retained the existing routed MoE placement. A fresh, isolated process owned each placement, with no disk state or prefix store configured. The previous `87fe4f9` study used repeated 512-token inputs, CPU routed experts and a CPU control. Those timings cannot establish improvement over the standard device backend here.
* The Open-LLVM build used a separate DSP directory via `DSP_LIBRARY_PATH`. Its linked audit checked 100 T0 symbols with zero HVX violations. The test cgroup had a 25 GiB memory limit and zero swap allowance. The harness sampled process high-water RSS and swap every 100 ms and waited for graceful server exit. The receipts include the binary and skeleton hashes.
