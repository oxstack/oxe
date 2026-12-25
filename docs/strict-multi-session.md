# Strict multi-session decode experiments

Both switches default to zero. Set `OXE_NEMO_EXPERT_RENDEZVOUS` to override expert grouping for Nano alone or `OXE_QWEN4_HYBRID_COHORT` to override page sharing for Qwen4 alone. For eight Nano HTTP lanes, set `OXE_NEMO_MAX_BATCH=8` and `OXE_BATCH_MAX_SEQS=8` as well. The scheduler can still refuse admission for memory pressure or serialize requests with unsupported options.

## What is shared

* `OXE_EXPERT_RENDEZVOUS=1` submits a sorted union of Nano MXFP4 routes to the shared cache. Every job keeps all rows for its expert, even when the cache needs multiple waves. The final FP32 sum follows each row’s original top-ten rank. The counters count layer batches and layer tokens. Saved bytes are the logical size of repeated expert matrices relative to one complete pair per assignment. Sparse activation masks, hardware caches and prior batching affect physical traffic.
* Qwen4 already packs CPU multi-chat expert calls and deduplicates its cache demand. The switch orders pinned buckets by ID and records reuse while the packed call is active. Oversized waves retain their resident-first partition. Neither switch enables relaxed acceptance.
* `OXE_COHORT_KV_HYBRID=1` coalesces matching rows at a batch boundary after independent prefill. Initial admission must still fit those prefills. Nano checks the shared model arena, exact token IDs and the stored bits of both KV and index rows in the selected FP16 or FP8 layout. It splits each DSA layer into an immutable prefix and an owned tail, including the one-position lag of the teacher. GDP and rewind banks stay private. An in-prefix rewind shortens the visible span immediately and restores the private reservation before the next write.
* Linux Qwen4 compact CPU contexts share page-aligned interiors of K, V and complete pooled index ranges via private mappings of a common memfd. GDN, the unpooled index ring and boundary pages stay private. The scheduler credits only shared pages of live append-only lanes. Unsupported layouts and unavailable mappings retain private storage.

## Reproduction

Run these commands from the repository root. The benchmark checks every logit against isolated decode. It uses real Nano graph stages with miniature weights, 16 experts per layer, top ten routing, 800 cache slots, a two-worker pool and 12 decode ticks per lane. Each baseline starts with empty expert caches. Mode 0 runs independent engines serially, mode 1 uses existing batching and mode 2 enables rendezvous. The cohort switch stays off during timing.

```sh
cargo test --locked -p nemoexp --lib rendezvous_benchmark -- --ignored --nocapture
cargo test --locked -p nemoexp --lib rendezvous_cohort_exact -- --nocapture
g++ -std=c++17 -O2 crates/qwen4exp/tests/cohort_pages.cpp -o "$CARGO_TARGET_DIR/pages"
"$CARGO_TARGET_DIR/pages"
```

On a Linux ARM host with the Qwen4 model available, set `OXE_MODEL_QWEN4` to its path and run the native trajectory check.

```sh
OXE_EXPERT_RENDEZVOUS=1 OXE_COHORT_KV_HYBRID=1 cargo test --locked -p server --features flash live_chat_step_matches_solo_greedy_trajectories -- --ignored
```

## Miniature Nano results on Linux x86_64

The cohort test uses a 2,053-token prefix, a divergent token and a decode step. It checks full logits, greedy IDs and serialized state before and after tail and in-prefix rewinds. The table counts active F16 KV payload, excluding reserved capacity, recurrent banks and weights. It includes eight trunk DSA layers and one lagged teacher layer.

| Lanes | Private KV bytes | Shared plus tail bytes | Arena credit in bytes |
|---:|---:|---:|---:|
| 2 | 1,775,424 | 888,576 | 886,848 |
| 4 | 3,550,848 | 890,304 | 2,660,544 |
| 8 | 7,101,696 | 893,760 | 6,207,936 |

Aggregate tokens/s are medians of nine optimized test-binary runs with CPU affinity 3,4,5 on x86_64 Linux after compilation. The isolated column uses one arena per lane. Both batch columns share an arena. All three returned identical logit bits. B=1 bypasses rendezvous, so its timings show run-to-run variation.

| B | Isolated tok/s | Existing batch tok/s | Switch on tok/s | vs isolated | vs existing batch | Cold misses isolated / existing / on | Expert reuses | Logical weight bytes saved |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 362.53 | 369.55 | 342.76 | 0.95× | 0.93× | 346 / 346 / 346 | 0 | 0 |
| 2 | 393.13 | 519.32 | 584.56 | 1.49× | 1.13× | 686 / 350 / 350 | 3,050 | 3,318,400 |
| 4 | 390.87 | 636.69 | 817.68 | 2.09× | 1.28× | 1,380 / 352 / 352 | 9,566 | 10,407,808 |
| 8 | 408.20 | 758.86 | 821.52 | 2.01× | 1.08× | 2,756 / 353 / 353 | 22,846 | 24,856,448 |

Each miniature MXFP4 pair contains 1,088 bytes. Cold misses count trunk cache fills, and the existing batch path already deduplicates them in this configuration. The comparison counts logical matrix reuse against independent assignments. Physical DRAM and NVMe traffic were not instrumented. Short runs are sensitive to host contention. The results apply to this synthetic overlap distribution only. Full-model ARM throughput, Qwen4 trajectories and macOS builds remain unverified here.
