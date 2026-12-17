# Wave 10A · Qwen4 strict Metal verification on M4 Pro

**Keep `OXE_METAL_QWEN_STEP=1` opt-in.** Cold edit gained 39.9% and sampled decode gained 5.1% against the current CPU default. Warm edit gained 1.3%, within the observed variation. Prose lost 8.8% and code lost 5.8%. More accepted tokens per step did not cover the cost of the wider verifier on those two requests.

[Run data, token digests, profiles and numerical results](V090-WAVE10A-MAC-METAL-CROWN.json) · [Wave 9A](V090-WAVE9A-MAC-WORLD-RECORD.md)

## Three-run medians

Rates use whole-prompt tok/s for ingestion and predicted tok/s for generation. Wall times include the entire request, including any generation after prefill. Each column is a separate median.

| Request, input → output | CPU tok/s | Metal tok/s | Change | CPU wall ms | Metal wall ms |
|---|---:|---:|---:|---:|---:|
| Prefill 4,096 → 64 | 590.81 | 588.81 | −0.3% | 8,172 | 8,692 |
| Prefill 16,384 → 64 | 409.62 | 413.12 | +0.9% | 41,106 | 41,276 |
| Prose 44 → 128 | 67.45 | 61.52 | −8.8% | 2,191 | 2,468 |
| Code 53 → 160 | 71.78 | 67.64 | −5.8% | 2,531 | 2,658 |
| Cold edit 985 → 192 | 71.19 | 99.58 | +39.9% | 4,642 | 3,995 |
| Warm edit 985 cached → 192 | 140.99 | 142.80 | +1.3% | 1,365 | 1,347 |
| Sampled 44 → 48 | 67.75 | 71.17 | +5.1% | 950 | 931 |

Every timed Metal process used the host PLE fallback. Median peak RSS was 16.90 GiB on Metal and 20.41 GiB on CPU. Maxima were 17.19 and 20.53 GiB respectively. **The 22 GiB limit remains unverified for GPU-direct PLE on this workload.** Median idle CPU was 0.00% on both arms. Combined server queue, render and tokenization time stayed below 0.40 ms for these token-ID requests. They do not measure chat templating, proxy transport or streaming overhead.

Each arm matched its own plain greedy decoder on 18/18 streams. Metal also matched its plain seed-42 stream on 3/3 runs. The two backends produced different greedy digests on both prefill prompts, prose and code. On prose, CPU proposed 93 drafts and accepted 63 at the median, while Metal proposed 104 and accepted 68. Code increased from 103/71 to 151/93. Sampled changed from 42/24 to 36/28. Acceptance counts alone cannot establish speed or numerical quality.

## Why two rows dominated

The [scheduler](../../crates/server/src/qwen4_engine.rs) estimates depth from past acceptance and timing before it has seen the current proposal. There is a second decision after paying for each additional draft. It requires the joint probability to cover the expected tokens per millisecond times the marginal verification cost. The first measurement at a width initializes the [cost estimate](../../crates/model/src/dflash.rs). A slow first use can make that product exceed one. Avoiding the width then prevents a fresh measurement.

In the first cold diagnostic, width four took 967 ms including 313 ms of host encoding. The initial policy reopened the chain at root probability 0.65 but still used the unbounded marginal test. The final policy also caps the required probability at 0.45 until two chain observations at the proposed width. The existing local and cumulative floors remain in force. This is a scheduling heuristic. The confidence scores come from a 16,384-token draft vocabulary and do not measure target acceptance directly.

For a split root with at least five slots, two levels of configured depth and leading probabilities of at least 0.45 and 0.25, one CPU blk.40 batch evaluates both children at the same position in separate temporary cells. The second continuation must pay for its row with joint probability and its parent must already have a slot. The verifier still selects the committed path. Native MTP trees retain the eight-node limit. Wider SAM copies use the existing verifier.

Seed 42 uses point proposals and draws from the target CDF. It bypasses the sparse collision test. Unseeded sparse proposals still have one child per parent, a reach decision before drawing and the existing rejection and residual sampler. Matching a seed only checks that stream.

### Cold diagnostic servers

Both servers ran prose, code and sampled prose in order with stage counters enabled and host PLE. These profiles include first-use work. The promotion runs above use a different prompt schedule and no counters.

| Policy | Request | Two-row steps / total | Drafted | Accepted | Tokens per step |
|---|---|---:|---:|---:|---:|
| Root only | Prose | 68 / 74 | 71 | 53 | 1.72 |
| With retries | Prose | 9 / 59 | 103 | 68 | 2.15 |
| Root only | Code | 7 / 65 | 146 | 94 | 2.45 |
| With retries | Code | 4 / 66 | 151 | 93 | 2.41 |
| Root only | Sampled | 3 / 20 | 35 | 27 | 2.35 |
| With retries | Sampled | 2 / 19 | 36 | 28 | 2.47 |

Tokens per step excludes the first prompt prediction. The step totals agree with the recorded submissions. The final profile had 367 timed CPU MTP calls, median 0.576 ms. This mixes fused catch-up and extension calls. GPU-resident drafting and a median below 0.5 ms remain open.

## Memory and kernels

Wave 9A already used a checked no-copy view of the read-only mapping. Its background thread then touched the entire 10.73 GiB table. This build removes that sweep, advises random access and includes the clean PLE range in page release. The existing full-table admission budget, complete-page bounds and host fallback remain. The final 512-context replay admitted the view and measured 18.45 GiB maximum RSS and 22.02 GiB peak memory footprint with the system time utility. These are distinct OS counters. Peak RSS is the process high-water mark from wait4 and excludes some GPU allocations.

The Hyper down and injection kernels share one scale per lane over eight stripes. Raise loads eight blocks of four scales per SIMD group. Both keep the original half rounding and FP32 dot order. Across the final diagnostic, median Hyper time was 3.97 ms at two rows and 5.66 ms at four. At four rows, routed gate/up and down took 7.81 and 4.86 ms respectively. These results miss the Hyper target. There is no measured 200 GB/s claim.

A scratch variant of the existing eight-row layout used aligned uint4 reads across adjacent rows. The Q4_K stripe check passed. For 25 singleton expert tiles in one dispatch, its median GPU duration over 30 post-warmup dispatches was 0.904 ms against 0.876 ms with uint2. Q5_K failed the unpack comparison, including a retry that widened only the low bits. The shipped routed readers and file layout are unchanged. This test did not compile or benchmark an OXW model.

## Independent numerical checks

Follow the [teacher-forcing procedure](V071-APPLE-M4-PRO-METAL-PREFILL-WAVE4.md#reproduction) using the 20,000-character v0.5.18 summary slice and 5,548 rendered prompt tokens. Use Metal step for the producer and turn off Metal for the CPU follower. Compare all 248,320 finite logits at each shared prefix against [llama.cpp](https://github.com/ggml-org/llama.cpp/commit/a4b2f3b199bf8aef260b04c13ddddad32225a0ea) Metal with 42/42 layers offloaded and the independent CPU reference with dequantized FP32 projections and FP32 KV. Accumulate the same comparison separately for prediction zero and predictions 1–63. The oxe CPU, Metal and FP32 files each reproduced their corresponding Wave 9A SHA-256.

KL is in nats with the reference distribution first.

| Reference → candidate | Prompt row | Decode mean, 63 | All 64 mean | Top-1 matches |
|---|---:|---:|---:|---:|
| llama.cpp Metal → oxe Metal | 0.03336025 | 0.00150635 | 0.00200407 | 64/64 |
| FP32 → oxe Metal | 0.01476646 | 0.00292303 | 0.00310809 | 63/64 |
| FP32 → llama.cpp Metal | 0.06527577 | 0.00258860 | 0.00356808 | 63/64 |

The 63-row decode mean against llama.cpp clears 0.0016. The full mean exceeds it. The prompt row accounts for the overall advantage against FP32. On the 63 decode rows alone llama.cpp has lower KL against FP32. Strict speculative parity compares against the same oxe backend, independently of these cross-backend results.

### Recurrent Z diagnostic

One separate build bypassed the `rows >= 768` Accelerate allocation in `chain.mm`, selecting the existing Metal projection for recurrent Z. A single untimed-for-promotion server measured 552.15 tok/s at 4K and 444.89 at 16K. Relative to the B medians this was slower at 4K and faster at 16K. The run was outside the interleave and overlapped unrelated CLI tests. [Wave 9A's panel experiment](V090-WAVE9A-MAC-WORLD-RECORD.md#full-vocabulary-accuracy) reported 64-row KL of 0.00112540 against FP32 and 0.00378561 against llama.cpp. Those numerical results are historical. The shipping prefill path and persisted cache identity remain unchanged.

## Reproduction and limits

Compare [main](https://github.com/oxstack/oxe/commit/d0e3216a38b0cb2b4936ef06df04ee95d74df037) with the [timed code](https://github.com/oxstack/oxe/commit/04e91ab8d2d8b83c9c16a1c3d2ec505ca0c70b57) based on [Wave 9A](https://github.com/oxstack/oxe/commit/1ae99586e005d9ccaf5598934380bbd31b2b8a47). Use Rust 1.100.1, locked release Flash and both pinned ggml archives with OpenMP_ROOT unset. The model was Qwen4-35B-A3B-UD-Q4_K_S on one Apple M4 Pro with 16 GPU cores and 48 GiB. Keep Q8 KV and strict mode, default Metal prompt ingestion and CPU steps on A. Enable `OXE_METAL_QWEN_STEP=1` on B.

Use the [live driver](../../tools/lab/m4-night/live.py) with its v0.5.18 source and templates. Render once, start a fresh process and cache for each arm and wait for full 40/40 prewarm at 256/256 R4 experts. Keep native MTP depth three, one sequence, context 18,432, ubatch 2,048, eight decode and eight batch threads, KMP_BLOCKTIME=0 and idle reprefill disabled. Run the table in order with cache reuse only on warm edit. Sample prose at temperature 0.6 and seed 42. Use A B / B A / A B. Measure process CPU time over three idle seconds after two seconds of settling. Background services and clocks were uncontrolled.

Run each plain oracle separately with `--spec-type none`, including the seeded request on Metal. The [plain Metal build](https://github.com/oxstack/oxe/commit/e3d20900639383c47b4456622cfb1c09338e1bbc) preceded only the change to the speculative marginal test, which plain generation does not execute. The same revision produced the teacher-forced logits. The final build passed the [resident replay test](V090-WAVE5A-M4-PRO-GGML-GRADE-METAL.md#reproduction) through width 25 including sibling isolation, rewind and checkpoint export. The [shader tests](../../crates/qwen4exp/tests/metal_step.sh) matched the unfused Hyper and shared results bitwise at ten widths and checked routed unpacking, gather and recurrent replay.
