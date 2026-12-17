# Wave 12A · Qwen4 Metal on M4 Pro

**Keep `OXE_METAL_QWEN_STEP=1` opt-in.** Host PLE gather removed the multi-second first-use stall. Metal won cold edit and sampled decode against main. Prose, code and warm edit remained slower. Only the two edit routes exceeded 75.5 tok/s. Both prompt rates were within 2% of CPU, but the first 4K request still took 6.4% longer than CPU and exceeded 7.9 seconds. The 16K request met the 39-second goal.

[Run data, output digests, controls and numerical comparisons](V090-WAVE12A-HALF4-RESIDENCY-CROWN.json) · [Measured implementation](https://github.com/oxstack/oxe/commit/7c5629e4bb2930094d4283edba0d3672bfa8a64f) · [CPU baseline](https://github.com/oxstack/oxe/commit/8b96620055496cce9c6ba949715dc828eb0cdefe)

## Three-run medians

The first two rates cover prompt ingestion. The rest cover generation. Wall time covers the full HTTP request, including generation. Each column uses its own median.

| Request, input → output | CPU tok/s | Metal tok/s | Change | CPU wall ms | Metal wall ms |
|---|---:|---:|---:|---:|---:|
| Prefill 4,096 → 64 | 626.86 | 631.72 | +0.78% | 7,612 | 8,102 |
| Prefill 16,384 → 64 | 448.81 | 442.89 | −1.32% | 37,932 | 38,400 |
| Prose 44 → 128 | 70.01 | 59.95 | −14.36% | 2,092 | 2,424 |
| Code 53 → 160 | 70.30 | 64.20 | −8.68% | 2,556 | 2,785 |
| Cold edit 985 → 192 | 72.55 | 113.96 | +57.06% | 4,418 | 3,436 |
| Warm edit 985 cached → 192 | 149.58 | 141.11 | −5.66% | 1,286 | 1,363 |
| Sampled 44 → 48 | 69.86 | 73.13 | +4.68% | 905 | 871 |

Both arms matched their own plain outputs on 18/18 greedy and 3/3 seeded streams. These are same-backend replay checks. The resident tests passed plain versus quiet prompt replay and full-logit rejection, sibling isolation, rewind and checkpoint export through width 25. The shader suite passed routed, Hyper, shared, replay, sparse attention and indirect dispatch comparisons.

Median peak RSS was 19.75 GiB on Metal and 21.45 GiB on CPU. Maximum peak RSS was 19.925 and 21.63 GiB respectively. Both recorded 0.00% median idle CPU. One Metal observation reached 0.33%. Queue, rendering and tokenization together took at most 0.32 ms for these token-ID requests. Chat templating, proxy and streaming latency were outside this test.

Median startup to HTTP health was 1.10 seconds on Metal and 1.17 seconds on CPU. Full expert prewarm completed by 3.99 and 4.02 seconds at the median, measured from process launch. Timed Metal 4K requests took 8.10–8.13 seconds after prewarm. Wave 11A recorded 19.57 seconds in a separate session.

## First request

The step library used to compile lazily, separately from the prompt library. The experimental step path now prepares its pipelines at model load. A separate command queue per context keeps the weight and expert residency set scoped to that context. The set is populated after encoding the first step, when the checked buffers are available. A changed expert arena invalidates the set. The first command buffer still binds each argument explicitly. This change does not establish how much validation the driver skips.

To isolate the large PLE view, I profiled two fresh development processes with precompiled pipelines and residency sets. Both ran prose first. The first four-row GPU interval measured **5,829 ms with the view and 48 ms with host gather**. Measured PLE compute took about 1.7 ms in both. Submission and waiting outside the GPU interval still took 948 and 1,043 ms respectively. These single traces overlapped build activity. They implicate first use of the large mapping but cannot distinguish page faults, mapping work and memory pressure. Neither trace enters the medians.

The step path now uses the bounded host row cache while the CPU encodes the transformer. This avoids binding the 10.73 GiB PLE table. `OXE_METAL_QWEN_PLE=1` restores the diagnostic GPU view only when host and device budgets cover the entire mapping and reserve. Check admission in the startup log.

The development binary also ran these single controls with profiling off and fresh caches. They used the earlier 32-thread down/inject launch and a shared queue. The workspace integration suite was active, so these are diagnostics. All six completions matched the plain Metal oracle.

| Gather | Residency set | 4K wall ms | 4K tok/s | 16K wall ms | 16K tok/s |
|---|---|---:|---:|---:|---:|
| Host | Off | 9,184 | 577.74 | 39,771 | 427.70 |
| Host | On | 7,955 | 644.53 | 38,349 | 443.33 |
| GPU view | On | 19,302 | 653.10 | 43,373 | 394.32 |

The GPU view had the highest reported 4K prompt rate and the longest request. The extra time arrived after prompt ingestion, during the first decode submission. The single host comparisons are insufficient to assign a repeatable speedup to residency alone. The JSON keys Bcontrol0 through Bcontrol2 follow this table order.

On the measured implementation, re-enabling the view for a separate run (Btable) reproduced 19,267 ms at 4K and 46,839 ms at 16K. Repeating the development host control without a set (Bnoset) gave 8,103 and 37,898 ms. Neither control enters the medians.

A separate `OXE_METAL_STEP_PROFILE=1` process ran prose, code and sampled decode. Its first four-row step took 371 ms including 43 ms of GPU time. Across 78 four-row steps the median was 37.70 ms wall and 32.44 ms GPU. Hyper took 5.20 ms, routed gate/up 7.85 ms and down 4.89 ms. These miss the 2.0–2.5 ms Hyper and 8.5–9.5 ms combined routed targets. Profiling serializes passes. Across all widths, the remaining host PLE wait was 2.79 ms at the median and 26.83 ms at maximum. The 361 CPU draft calls had a 0.61 ms median. These timings include overlapping work and cannot be added to estimate recoverable time.

## Shader and draft experiments

Casting activations to half and accumulating half-vector dots in float failed the existing bitwise Hyper comparison. The shipped path multiplies half scales by exactly representable signed byte codes in `half4` for Hyper, keeps unpacked expert weights in half vectors until the dot, and retains FP32 activations, dots, accumulators and SIMD reductions. Routed scales and minima still use float. The test tolerances are unchanged.

A synthetic four-row probe timed 80 down/inject dispatches with 260 outputs each. Each output retained one 32-lane SIMD group. Median GPU time across three batches was 2.58, 2.37 and 2.51 ms at 32, 64 and 128 threads respectively. Each batch skipped four warmups and measured 20 command buffers. The implementation uses 64 threads for down/inject. Raise/mix already uses 128 to reduce across four streams.

I stopped the GPU draft prototype at the projection stage. A synthetic one-command-buffer probe used the production Q6_K kernels on resident buffers. The 248,320-row head alone took 1.81 ms. The current CPU draft uses a restricted 16,384-row head. That shape took 0.13 ms on GPU. Adding the four-stream input projection and Q, K, V and output projections brought it to 0.30 ms before Hyper, attention, expert routing, FFN, selection or host synchronization. These timings measure dispatch shapes with synthetic weights. They do not measure a functioning GPU drafter or prove a lower bound. Native blk.40 remains on CPU.

## Numerical quality

I regenerated the [teacher-forced comparison](V071-APPLE-M4-PRO-METAL-PREFILL-WAVE4.md#reproduction) with the 20,000-character summary slice and 5,548 rendered IDs. All 248,320 logits were finite at each of 64 matching prefixes. The candidate Metal logits matched the Wave 11A digest byte for byte. The independent projection reference used FP32 products on dequantized weights and FP32 KV. [llama.cpp Metal](https://github.com/ggml-org/llama.cpp/commit/a4b2f3b199bf8aef260b04c13ddddad32225a0ea) offloaded 42/42 layers. KL is in nats with the reference distribution first.

| Reference → candidate | Top-1 | First row KL | Following 63 KL | All 64 KL |
|---|---:|---:|---:|---:|
| llama.cpp → oxe Metal | 64/64 | 0.033360 | 0.001506 | 0.002004 |
| FP32 → oxe Metal | 63/64 | 0.014766 | 0.002923 | 0.003108 |
| FP32 → llama.cpp | 63/64 | 0.065276 | 0.002589 | 0.003568 |
| FP32 → oxe CPU steps | 64/64 | 0.042339 | 0.003618 | 0.004223 |

The first row explains the lower all-row KL for oxe Metal versus FP32. llama.cpp was closer to FP32 over the 63 decode rows alone. Top-1 agreement with llama.cpp and a KL below 0.0016 on this continuation do not establish identical distributions across backends.

## Reproduction

Use [the Wave 11A setup](V090-WAVE11A-METAL-CLEAN-SWEEP.md#reproduction) with the revisions and executable hashes in the JSON. Build locked release Flash binaries in separate targets with Rust 1.100.1 and both pinned ggml variants, keeping `OpenMP_ROOT` unset. Run [the live driver](../../tools/lab/m4-night/live.py) templates with the v0.5.18 source on Apple M4 Pro, 16 GPU cores, 48 GiB, macOS 27.3 and Qwen4-35B-A3B-UD-Q4_K_S. Use default Metal prompt ingestion for both, main CPU steps for A and `OXE_METAL_QWEN_STEP=1` for B. Start fresh processes with empty caches. Wait for all 40 layers at 256/256 experts. Use Q8 KV, strict mode, context 18,432, ubatch 2,048, one sequence, eight threads each for batch and decode, native MTP depth three, idle reprefill off and KMP_BLOCKTIME=0.

Render once. Send token IDs in table order, reusing only the preceding edit. Sample prose at temperature 0.6 with seed 42. Run plain oracles with speculation off on each backend, including the seeded stream. Compare SHA-256 of little-endian output IDs. Exclude oracle, diagnostic and profiler timings from A B / B A / A B. Measure process CPU time over three seconds after two seconds idle and peak RSS via wait4. Background services and clock rates were uncontrolled.
