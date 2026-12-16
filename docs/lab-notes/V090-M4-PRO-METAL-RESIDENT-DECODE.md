# Qwen4 Metal expert windows on M4 Pro · v0.9.0 preview

16 December 2026 · [Measurements and hashes](V090-M4-PRO-METAL-RESIDENT-DECODE.json) · [Preview source](https://github.com/oxstack/oxe/commit/c91c91ad8a483da7e21c4ab350d4f0715c971f69) · [v0.8.0 control](https://github.com/oxstack/oxe/commit/e2c2e8234572f43d5c2ed5c61151d5be8bfbd7ab)

**Keep the window experiment off.** The routed expert kernel reuses weights across up to eight routes, but the host still submits and waits once per layer. The 40 waits and expert work outweigh the savings on this M4 Pro. This preview does not establish a speed advantage over Strata.

## End-to-end medians

The first eight rows are tokens per second. The first three measure complete prompt processing. The next five measure generation. The peak RSS row gives the median of process high-water marks from wait4. CPU is the change in process CPU time over three idle seconds after a two-second settling period.

| Workload | v0.8.0 rebuild | Opt-in preview | Guarded default |
|---|---:|---:|---:|
| Warm 4,096 prefill | 648.62 | 673.91 | 683.44 |
| First 4,096 prefill | 367.73 | 368.02 | 369.97 |
| 16,384 prefill | 397.54 | 414.89 | 414.12 |
| Prose 44 → 128 | 68.26 | 17.03 | 68.23 |
| Code 53 → 160 | 65.65 | 19.68 | 67.12 |
| Cold edit 985 → 192 | 134.81 | 48.83 | 131.72 |
| Warm edit 985 → 192 | 149.32 | 59.39 | 158.79 |
| Prose T=0.6, 44 → 48 | 73.26 | 18.65 | 72.95 |
| Peak RSS, GiB | 19.81 | 16.01 | 20.10 |
| Idle CPU, % | 0.00 | 0.00 | 0.00 |

The guarded default reached **68.23 tok/s prose and 158.79 tok/s warm edit**. Both medians cleared the requested 65.5 and 156.7 thresholds. One warm edit ran at 154.81 tok/s. These medians do not guarantee a minimum for every request. The guarded default matched the v0.8.0 plain token and UTF-8 hashes on all 18 greedy requests.

### Protocol

Apple M4 Pro, 48 GiB, macOS 27.2.1, Qwen4-35B-A3B UD-Q4_K_S, R4 expert cache, Q8 K/V. All three release builds use the Flash server, eight threads each for decode and batch, context 18,432, ubatch 2,048, Metal auto, strict mode, native blk.40 depth three and the existing widened SAM. The preview sets `OXE_METAL_QWEN_WINDOW=1`. The guarded default retains CPU short-window experts and the original prefill schedule. The guarded default reuses the v0.8.0 plain hashes for regression testing. Cache identity v10 distinguishes the experimental setting, layout, profiling and MTP capture.

The [v0.8.0 release protocol](V080-BENCH-M4-PRO.md) supplies the same token arrays. Each measured pass starts a fresh server with an empty disk cache and sends 4K immediately after health, then 16K, prose, code, edit, warm edit and seeded sampling. Only the warm edit reuses KV, all 985 prompt tokens. The prefill requests generate 64 tokens. A separate warm prefill series repeats the 4K prompt four times in one server with reuse disabled and one output token, discarding the first call. Protocol medians exclude builds and instrumented runs. The plain controls supply correctness hashes only.

## Executor profile

The table shows milliseconds per graph call, including all rows of a verification window. The region column measures elapsed executor time. Operator columns are mean worker time, including internal waits. Barrier time measures graph barriers separately. Width 1 averages 25 calls. Each other width records one diagnostic call following a 154-token prefill. These figures include tracing overhead.

| Mode | Width | Region | Experts | GDN input | GDN state | QSA + index | LM head | Barriers |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| control | 1 | 20.554 | 3.192 | 3.913 | 0.477 | 0.302 | 1.785 | 2.173 |
| control | 2 | 22.100 | 4.349 | 4.237 | 0.661 | 0.780 | 2.046 | 2.021 |
| control | 4 | 28.590 | 6.861 | 4.426 | 0.864 | 1.210 | 2.670 | 2.515 |
| control | 8 | 43.111 | 11.106 | 5.943 | 1.694 | 2.158 | 4.221 | 2.488 |
| control | 16 | 81.442 | 20.836 | 16.170 | 3.914 | 4.096 | 7.249 | 3.180 |
| control | 25 | 130.463 | 30.588 | 23.278 | 6.106 | 6.945 | 13.848 | 4.162 |
| preview | 1 | 130.567 | 110.204 | 4.426 | 0.523 | 0.308 | 1.804 | 2.005 |
| preview | 2 | 127.541 | 108.593 | 4.644 | 0.688 | 0.846 | 2.067 | 1.486 |
| preview | 4 | 189.857 | 154.520 | 7.300 | 0.981 | 1.188 | 2.962 | 6.275 |
| preview | 8 | 251.882 | 191.446 | 15.000 | 2.092 | 2.571 | 4.115 | 10.567 |
| preview | 16 | 222.548 | 146.462 | 22.511 | 4.182 | 3.945 | 7.719 | 4.827 |
| preview | 25 | 359.391 | 241.366 | 29.517 | 6.315 | 7.174 | 12.370 | 11.707 |

The JSON gives logical tensor bytes from GGUF metadata and R4 records. Eight selected experts per layer occupy 606,076,928 bytes per target row before reuse. One read and write of 30 recurrent states is 125,829,120 bytes. The 421,666,816-byte output group includes the hyperconnection and LM projection. These are shape-based counts. Actual DRAM traffic depends on cache residency and route overlap. The trace does not separate GPU wait from expert math or time the draft head independently.

## Verification and limits

The standalone `bash crates/qwen4exp/tests/metal_window.sh` test compares every output for 1–25 rows, Q4_K and IQ4_XS gate/up, Q5_K down and a reversed slot map. All 50 cases matched the 128-row Metal panel with finite results. The test requires the production ggml include directory.

Only the opt-in prefill chain dispatches K/V together and shared gate/up together. It skips unused SwiGLU slots. Decode and verification still run dense projections, GDN, QSA and LM head on CPU. The native MTP head and its catch-up schedule are unchanged. There is no new stateful continuation graph. No independent FP32 or llama.cpp KL comparison was performed. An idle CPU reading and Mach-port snapshots cannot rule out long-run resource leaks.

## Why generation slowed down

At width one the traced CPU expert nodes averaged **3.19 ms** across 40 layers. The preview averaged **110.20 ms** in those nodes. Total traced executor time grew from 20.55 to 130.57 ms. The expert path accounts for about 97% of the increase. Each layer requires CPU routing, descriptor construction, a GPU submission for gate/up and down, a completion wait, copying the route outputs back and releasing the CPU workers. The next layer depends on that result. Retaining the Metal views removes repeated weight registration, but still leaves 40 handoffs per window. At width 25, expert time grew from 30.59 to 241.37 ms per call. Wider groups amortize weight reads without removing the serial dependencies. These timings include math, waiting and copies. They cannot identify the cost of a single Metal fence.

The [guarded build](https://github.com/oxstack/oxe/commit/bead67a1f07d0745ab328a8b2c357bedb4414039) keeps all of these scheduling changes opt-in. The combined preview reached 673.91 tok/s on warm 4K prefill versus 648.62 in the control. The guarded default reached 683.44 tok/s with the original prefill schedule. The runs did not isolate the effect of pairing, so the default keeps separate projections. Compare the fresh control with the [published medians](V080-BENCH-M4-PRO.md) of 65.48 prose and 156.65 warm edit. Warm edits in the control ranged from 144.42 to 161.65 tok/s. This spread matters when interpreting the threshold.

## Wave 2 PR plan

1. Add a separate linear decode and verify encoder for widths 1–25. Bind validated tensor views and expert arenas once per engine. Allocate fixed scratch for live rows and bound route descriptors to eight picks per row. Submit **one command buffer for all 40 target layers**. Keep prompt continuation, branch verification and unsupported layouts on their existing paths until each has a parity gate.
2. Keep residual streams, RMS normalization, hyperconnections, dense Q8 projections, router top-eight, route grouping, shared experts and combination on GPU. Use narrow GEMV at width one and SIMD-group panels for shared verification rows. Pass GPU-produced route counts to indirect dispatch. Require zero intermediate host reads, CPU routing calls or event waits.
3. Run convolution and GDN on GPU, preserving the committed bank until acceptance. Journal rounded decay, key and delta per row and stage both convolution histories. Reconstruct exactly the accepted prefix on rejection. Compute position-aware QSA pools and causal masks from the existing compact Q8 cache plus provisional rows, and publish only accepted rows and ring entries.
4. Finish the target LM projection on GPU. Return winners for greedy generation and full finite logits for exact sampling. Chain blk.40 catch-up from accepted residual rows with a GPU dependency before the next neural draft. Let widened SAM supply linear candidates. Use the existing rejection sampler and preserve the CPU tail boundaries after a reusable system anchor.
5. Measure command count, wait time, physical memory, port counts and idle CPU. Gate promotion on full-logit numerical comparisons against independent FP32 and llama.cpp Metal references, same-backend token and text hashes, rejection replay, cold-start cache isolation and fresh three-run medians. Treat 80–110 tok/s prose as a target.

## Strict replay and resource checks

- The opt-in HTTP series matched its own plain server on all 18 greedy requests, including the 16K prompt and the warmed 985-token edit. The v0.8.0 control also matched 18/18. Token IDs and text were hashed separately. The experimental experts can change outputs relative to CPU experts. Each series uses its own arithmetic identity.
- The cold probe used the [154-token edit](V080-NATIVE-MTP-M4-PRO.json), 16,384 context and 48 generated tokens. Both the control and the preview matched the respective plain reference 3/3. All four preview processes logged the Metal chain. The first request was dispatched 3.99–8.15 ms after health, before a prewarm completion message.
- The guarded build passed the live native prompt and quiet replay test with the flag off and on. The rejection test starts from one compact checkpoint after 154 tokens. At widths 2, 4, 8, 16 and 25 it checks finite logits and greedy winners against sequential width-one verification. It commits all rows and rewinds to half the width, then compares with a direct partial commit. Recurrent snapshots and the next full-vocabulary logits matched bit for bit in both modes.
- A diagnostic that traced only the first arm initially failed at the first GDN byte. Tracing changes fusion and QSA graph selection. The result above uses production execution on both arms. The diagnostic timings are from the earlier instrumented build with CPU or Metal experts selected. They are separate from the wall-clock medians.
- The existing Leviathan rejection and rewind unit test passed. The seeded T=0.6 HTTP series measures throughput only. It cannot establish distributional equivalence.
- The preview's three server processes showed 104, 113 and 110 Mach ports after the series, respectively. The count stayed constant across each idle interval. Process RSS does not measure the full unified memory footprint of Metal.
