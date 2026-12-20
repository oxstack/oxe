# Qwen4 Metal scheduling on M4 Pro

This preview falls short of the requested barrier, bandwidth and prefill targets. The 4K prefill improvement in one run did not carry over to 16K. The changes use the existing automatic resident path. No new flags or changes to strict acceptance, KV layout or persistence are involved.

[Timing and parity receipts](QWEN4-M4-STRIKE2.json) compare the candidate with [0869d372](https://github.com/oxstack/oxe/commit/0869d3725ed211200043ef932de4d021e9b364dd). One isolated release run per arm, baseline first, on macOS with the same local Qwen4-35B-A3B UD-Q4_K_S and all 40 expert layers prewarmed. Small differences may be noise. Preliminary runs during compilation are excluded.

| Workload | Input / output | Main tok/s | Candidate tok/s |
|---|---:|---:|---:|
| Whole-prompt prefill | 4,096 / 32 | 668.04 | 701.36 |
| Whole-prompt prefill | 16,384 / 32 | 686.36 | 686.45 |
| Prose decode | 44 / 96 | 65.97 | 67.84 |
| Code decode | 53 / 96 | 69.80 | 71.85 |
| Cold edit decode | 985 / 96 | 86.09 | 86.51 |
| Warm edit decode | 985 / 96 | 151.43 | 151.87 |
| Seeded sampled decode | 44 / 48 | 74.60 | 76.40 |

Peak RSS increased from 13.150 to 13.169 GiB (+18.97 MiB). All 496 emitted token IDs matched, as did all six greedy score receipts. The live window test passed sequential full-logit comparisons at widths 2–25, recurrent byte comparisons and replay after rewind.

A separate pair of local diagnostic builds enabled the existing generation audit and logit tracing for every request with `--spec-type none`. The audit hashes the little-endian FP32 bits of all 248,320 logits at each of 496 positions. All seven SHA-256 pairs matched, covering 123,166,720 values including the seeded sample. Both plain runs also matched the release IDs. These receipts cover the tested output positions. They do not cover every rejected speculative branch, prompt or model.

## What changed on the device

| Explicit buffer barriers per step | Main | Candidate |
|---|---:|---:|
| T=1, first observed fresh step | 643 | 620 |
| T=1, live, most frequent | 674 | 620 |
| T=1, other live cases | 694 / 704 | 620 / 650 |
| T=4, fresh | 713 / 733 | 690 |
| T=4, live | 744 / 764 | 690 |

These counts come from matched calls on the 4K, prose and code prompts. The proposed baseline of 733 at T=1 and 834 at T=4 did not reproduce. At T=4 the common live case saves 54 barriers (7.3%). Forcing the buffer count below 80 by dropping producer-consumer dependencies would risk stale reads.

| T=4 diagnostic medians, 54 matched calls | Main | Candidate |
|---|---:|---:|
| Gate/up ms | 8.058 | 8.049 |
| Down ms | 4.377 | 4.270 |
| Combined ms | 12.451 | 12.341 |
| Effective packed GB/s | 117.14 | 118.33 |
| Command buffer interval ms | 0.000917 | 0.000958 |
| Other host encoding ms | 2.168 | 3.531 |

Match by position, width and SHA-256 of all FP32 logits in the step. Exclude invalid timestamps. Speculative schedules can differ, so 54 of 59 and 60 timed calls were comparable. The host encoding median increased. The measured buffer interval was under one microsecond in both arms.

The 4K instrumented panel and expert passes fell from 522 to 472. Panel16 took 2,116.49 ms on main and 1,965.93 ms plus 148.69 ms for paired panels on the candidate. Routed gate/up, activation and down took 1,774.03 and 1,774.32 ms. Pairing saved dispatches with little change to aggregate panel time.

Moving all recurrent Z projections to Metal in a separate 4K experiment eliminated 30 CPU event pairs. All 32 IDs matched but the target-score SHA-256 changed from `1d659e6b…` to `8cdc2ba8…`. The candidate keeps the original overlapping Accelerate computation. The 62 encoder boundaries remain.

## Reproduction

Run from the repository root on the physical 16-core M4 Pro with 48 GiB unified memory. Build each arm with `cargo build --locked --release -p server --features flash --bin oxe-server` and preserve the binaries separately. Use the existing two UD-Q4_K_S shards and R4 cache. The script requires the v0.5.18 Git fixture.

```sh
python3 -B tools/lab/m4-night/strike2.py "$BASE" "$TRIAL" "$SHARD_ONE" "$RESULTS"
```

Both servers use the Qwen4 engine, 18,432 context, reasoning off, idle reprefill off and the built-in MTP head. Each starts with an isolated home and cache. No OXE or OXN flags are set. The workload order is fixed. Warm edit repeats the preceding 985-token edit with the entire prompt cached. The sample uses the prose input, temperature 0.6 and seed 42. RSS comes from Darwin wait4, including startup. GPU allocations may fall outside process RSS. OS file caches were not flushed.

The greedy receipt hashes the little-endian position, target token and its FP32 score at each output position. The ID digest covers little-endian u32 output tokens. The sampled API does not provide target score receipts.

## GPU measurements

Separate local diagnostic builds counted explicit buffer barriers at dispatch and hashed full step logits. Counts vary with the recurrent bank, pooling boundary and search depth. Timings use Metal timestamp samples with serial passes. The production concurrent encoder overlaps independent dispatches, so pass sums cannot predict wall time. The routed interval adds GateUp and Down. Each active expert contributes two packed gate-sized matrices plus 720,896 down bytes at T=4. The effective decimal GB/s rate counts each distinct routed expert once per layer within a step, irrespective of how many rows select it. Hardware DRAM transactions and occupancy were not measured. Median rates are calculated per call.

The existing router builds one descriptor per selected expert at T≤4. Its kernel already uses aligned vector reads and reuses unpacked weights across matching routes. A synthetic sweep of one, two, four and eight SIMD groups showed different optima for gate/up and down. Grouping four SIMD groups on both projections slowed several gate cases. Only T=4 down uses two groups in this candidate. Each SIMD group retains its channel pair, lane mapping and dot order.

Index K and optional index Q now run alongside the attention projections. After the join, KV append, tail copy and optional query rotation have disjoint outputs. The next pool or mask consumes those outputs. Per-layer history copies also overlap unrelated work. Cross-layer residual dependencies and the normalization, projection and routing chains still require ordering.

The long prefill path pairs compatible Q8 K/V and shared gate/up panels using the existing matrix tile. The CPU computes Z concurrently with GPU recurrent work. The 30 event handoffs and the PLE boundary remain. The second decode command buffer already submits without a CPU completion wait on the first. Host encoding time overlaps device execution.
