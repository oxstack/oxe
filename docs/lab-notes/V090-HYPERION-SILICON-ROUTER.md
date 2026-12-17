# H6 · Adaptive silicon routing

Run with `OXE_SILICON_ROUTER=auto` or `strict`. The default is `off`.
Both modes preserve the target arithmetic. Strict also excludes background
prefill from overlap plans. No mode enables an accelerator, packs extra
weights, changes a sampling rule or overrides the prompt's strict mode.

## What runs today

* An already admitted macOS ordered FP32 panel (`OXE_SME2_ROUTERS=1`)
  measures the first three successful projections on each of SME2 and the
  serial NEON fallback for each T from 1 through 25. The median seeds each
  entry. Worker zero writes directly into the graph's logits and reaches the
  existing barrier. A failed SME2 projection recomputes all rows before the
  barrier and does not train the estimator. No cluster affinity is assumed.
  Read `ordered_measurements` on that worker.
* On Apple Arm and recognized Qualcomm Arm hosts the PLE loader times
  launch through completion by width and probe policy. After three consecutive
  misses at a width it sends the batch directly to the existing worker. An
  all-hit worker completion restores inline probing. Large batches retain
  the existing worker path. `PleIo::gather_measurements` reports aggregate
  prediction and observation totals after initial calibration.
* The other backend choices, session binding and Agent B overlap are library
  plans. The server still owns its existing backend and cache selection.
  No new server scheduler, ANE draft graph, Metal state import or FastRPC
  submission is installed. There is no measured end-to-end speedup here.

## Dispatch and state ownership

Build one [profile](../../crates/qwen4exp/src/silicon_router.rs) per model,
quantization, device, thread configuration and graph revision. Register only
supported, independently qualified kernels. Each of at most 256 sorted rows
contains up to four candidates keyed by stage, width, context bucket and
residency. The caller supplies the bucket and sustainable shared bandwidth.
Missing rows leave dispatch with the owner. Adreno attention uses the existing
automatic KV floor. Borealis requires a nonempty working set within the
available heap and a positive feature probe for cooperative kernels. Refresh
the profile before changing allocations. HMX and Linux H14 ANE serve prefill
only. Apple ANE is reserved for a future drafter.

Call `bind_session` before looking up a prefix, supplying the baseline and
one representative step per requested stage. Retain that session through
replay, rejection, rewind and seeded continuation. Append `cache_tag()` to
the existing model and graph key. The versioned suffix includes prefill,
verification, draft, attention, layout and prompt schedule. Use a separate
session for Agent B. Only the ordered 2048 × 256 FP32 router shares a domain
between NEON and SME2. A change of tree width never authorizes a domain change.
The existing prefix anchor and CPU tail schedule remain the graph owner's
responsibility.

`UnifiedStateView` lends the original GDN and KV slices exclusively. The
producer must complete its device fence before lending a coherent bank and
the consumer must finish before the borrow ends. A mismatched session,
layout, schedule, position or plan fails handoff. A bank past the first fast
token is rejected in full because shortening KV cannot rewind GDN. This API
allocates and copies no state. It does not eliminate the native graph's
existing import or prove that dissimilar layouts can alias. The live hooks
leave persisted state unchanged.

`plan_step` uses a binary search and a bounded scan without heap allocation.
A challenger must improve on the incumbent by more than 20%. The EWMA
uses weight 1/8 and clips each latency sample to 0.5–1.5 times the previous
estimate. Counters retain raw completed times. An unknown DRAM demand blocks
overlap and known peak demand only increases within a profile.

`plan_concurrent_overlap` returns a bit mask over the first 64 independent
jobs in priority order. One side lane executes them serially. Each job must
fit in the remaining verification window, use a different execution lane,
and fit the shared GB/s budget together with verification. CPU verification
may overlap host prep or PLE only with a separately reserved worker and
timings for that placement. Replan before
each submission. A spike can withdraw the next admission, never cancel an
in-flight device command. The caller must enforce dependencies, disjoint
state, memory headroom and existing device leases. Saved ms is a prediction
of hidden work. It excludes launch cost unless included in the input timings.

## Calibration evidence and limits

| Source | Replay input | Interpretation |
|---|---|---|
| [M4 Pro Wave 6A](V090-WAVE6A-M4-SME2-AND-METAL-TREE.md) | T8 NEON 96.54 µs, SME2 20.92 µs | Eight-worker NEON control. Live calibration measures the actual one-worker fallback. |
| [M4 Pro Wave 8A](V090-WAVE8A-FASTEST-MAC-METAL.md) | Prose T2 GPU 25.06 ms, observed draft 1.710 ms, exposed PLE 1.967 ms | Diagnostic intervals only. The synthetic window test makes these tasks independent. |
| [Wave 9A preview](https://github.com/oxstack/oxe/blob/1ae99586e005d9ccaf5598934380bbd31b2b8a47/docs/lab-notes/V090-WAVE9A-MAC-WORLD-RECORD.md) | 4K/16K prefill 577.44/442.60 tok/s. Cold edit CPU 73.26, Metal 81.82 tok/s | Both controls allow Metal ingestion. Warm edit 142.10 versus 142.50 is effectively tied. Wave 8A favored CPU warm. |
| [X Elite #254](V090-X-ELITE-MTP-REGRESSION-FIX.md) | HMX 4K/16K at 351.6/310.3 tok/s | Resident UD-Q4_K_S. Separate from the streaming model. |
| [X Elite #264](V090-XELITE-Q3K-XXS-REBENCH.md) | Q3_K_XXS MTP3 prose 12.14/29.52 tok/s | 16 GiB streaming versus 32 GiB resident. |
| [M2 #260](V090-M2-Q2K-MULTILANE.md) | Q2_K T4 29.208 µs, 87.79 GB/s | Isolated CPU kernel. Effective bandwidth is not a concurrent DRAM measurement. |
| [M2 #270 preview](https://github.com/oxstack/oxe/blob/dbc32aa9aa8d58a6a07fc94baa461af1d69fcddc/docs/lab-notes/V090-HYPERION-VULKAN14-M2-LINUX.md) | T4 QSA CPU 2.00 µs, Vulkan 211.0 µs, heap 8,201,961,472 bytes | Reduced fixture. Test rejects an oversized arena and a missing required cooperative feature. |

Decode replays compare ms per output token. The T8–25 edit sweep uses
the same workload median at each width because per-width server rates
are unavailable. The Snapdragon concurrency boundary uses synthetic
70 + 30 GB/s against 100 GB/s and rejects 70 + 30.01. Neither that budget
nor the simulated host costs should seed production. New device measurements
must include concurrent traffic, wall time, peak RSS with swap disabled,
idle CPU, same-backend greedy and seeded replay, and finite full-vocabulary
reference comparisons before expanding dispatch. Wave 8A missed its KL gate.

Run `cargo test --locked -p qwen4exp --lib silicon_router`. For the separate
one-million-decision timing loop use
`cargo test --locked -p qwen4exp --lib planner_latency -- --ignored --nocapture`.
An isolated optimized x86-64 run with 256 rows took 75 ns per plan.
Target Arm latency and accelerator throughput remain unverified.
