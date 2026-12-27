# W2.1 · Qwen4 speculative cascade and MTPV1

Keep the dual head and conversation groups opt-in. After review, pooled decode improved from **41.04 to 44.98 committed tokens/s (+9.59%)**. Strict warm edits and fast and turbo code generation still regressed.

## Snapdragon X Elite · 32 GiB · CPU

- Built `oxe-server` in release mode with `--locked --features flash`. A used `0577b322` with DFlash2. B used `965936cb` with the same draft and `OXE_DFLASH2_MTP_CASCADE=1`, `OXE_QWEN4_MTP_TAIL=1` and an explicit `OXE_QWEN4_MTP_VOCAB`. The first study predates the review fixes that preserve single-token calibration and exclude bonus anchors from vocabulary misses.
- Qwen4-35B-A3B UD-Q4_K_S, BF16 DFlash2 packed to Q4_K, draft depth 7, blk.40 capped at 3. Context 18,432. All 40 layers prewarmed with 256 experts each. Decode, verify and prefill used 8, 10 and 10 threads respectively.
- The MTPV1 file ranked IDs 0–12,287 first, then additional IDs by frequency in `server/src/{api,telemetry}.rs` and `qwen4exp/src/graph.rs` under `crates/` (14,275 unique IDs). Control IDs had priority. Built-in selection filled the 16,384 rows. The dynamic tail adds at most 32 groups of eight rows and rebuilds from the last 4,096 committed IDs.
- A plain strict pass (`--spec-type none`) preceded A1 B1 B2 A2 and A3 B3 B4 A4. Each pass started a fresh server on an ephemeral loopback port with idle reprefill disabled. After a 16-token warmup, each case ran in strict, fast, turbo order at temperature 0, seed 42, with 64 returned IDs. Only strict ran on the plain pass.
- Workloads covered cloud formation, a bounded Rust queue, a templated train lookup and Rust parameter renames. Warm edits reused 4,192 or 16,480 tokens from a kept session snapshot and added 14–15 tokens. The replacement varied by mode. Prompts matched across arms within each cell.

## Initial study at `965936cb`

A → B, pooled as returned token count divided by total server `predicted_ms` in seconds. Each arm contributed 3,840 tokens. Warmup, snapshot priming and prompt processing are excluded.

| Case | `:strict` | `:fast` | `:turbo` |
| --- | ---: | ---: | ---: |
| Prose | 33.56 → 35.10 | 46.82 → 38.29 | 39.87 → 32.68 |
| Code | 34.01 → 46.81 | 38.87 → 46.19 | 37.30 → 38.62 |
| Tool call | 37.64 → 37.04 | 27.73 → 36.92 | 29.73 → 39.03 |
| Warm 4K | 48.20 → 57.30 | 64.83 → 36.45 | 70.10 → 63.02 |
| Warm 16K | 45.74 → 51.82 | 62.80 → 51.29 | 50.78 → 50.94 |
| **Pooled** | **38.95 → 44.01** | **43.67 → 41.05** | **41.85 → 42.51** |

The two ABBA sequences measured 40.68 → 41.51 and 42.14 → 43.52 tokens/s. Including measured prompt time gave 35.48 → 35.39 tokens/s overall. Each cell has four samples per arm on a shared host. The comparison measures the combined policy and does not isolate a sidecar speedup.

Candidate acceptance from `/status` deltas was 998/2,425 for SAM, 59/108 for ToolSam, 1,287/2,723 for DFlash2 and 456/752 for MTP. SAM and DFlash2 handled both warm edits.

## Conversation groups above 16K

A separate strict Rust queue task used 16,535 prompt tokens with custom types and 192 output tokens. After plain decoding, B ran with only the dynamic tail toggled off, on, on, off. All 768 candidate IDs matched plain decoding. MTP accepted 10/16 proposals with groups off and 14/18 with groups on. Decode measured 40.07 → 44.33 tokens/s, with individual runs ranging from 38.00 to 53.19. This small sample cannot establish a general speedup or isolate shortlist latency. The CSV labels these passes `Plong`, `Boff` and `Bon`.

## Correctness and resource checks

- Compared the returned ID arrays and stop reasons directly against plain greedy decoding and the baseline. All 1,280 measured candidate strict IDs matched, including warm edits. [Per-request timings, token hashes and stage counters](V011-W2-SPEC-CASCADE-MTPV1-1.csv) use SHA-256 over little-endian u32 IDs. Stage deltas count selected draft tokens before output-limit rewind and exclude the anchor.
- The real-model rollback test observed 91 neural switches in 96 rounds, then 89 in 96 after review. Both heads saw full, partial and zero acceptance. The test compared target winners and retained prefixes with serial decoding, rewound to one or two tokens, cancelled each direction and checked reset. The rerun also verified a single-token calibration with zero drafts and logged the missing explicit sidecar before using the built-in vocabulary.
- All 14 initial qualification servers exited 0 after SIGTERM. The two 27 GiB scopes peaked at 24.14 GiB and 23.25 GiB respectively with swap disabled and peak swap **0 B**. Reserved CMA stayed at 506,640 available pages, 29,205 allocated and 11,557 released on the cumulative counters before and after each pass. **Zero CMA leaks observed** on the CPU path. This run did not exercise FastRPC or measure Apple M4 Pro throughput.

## Post-review ABBA at `17d11c62`

Repeated the same matrix against `0577b322` in order A5 B5 B6 A6 and A7 B7 B8 A8 with the original shortlist and plain greedy reference. Each arm committed 3,840 IDs. The [CSV](V011-W2-SPEC-CASCADE-MTPV1-1.csv) includes the 120 additional requests.

| Committed tokens/s · baseline → head | `:strict` | `:fast` | `:turbo` |
| --- | ---: | ---: | ---: |
| Prose | 29.24 → 41.71 | 34.14 → 44.30 | 44.43 → 43.72 |
| Rust code | 44.35 → 45.88 | 50.25 → 41.12 | 47.48 → 32.95 |
| Tool call | 35.43 → 40.25 | 34.47 → 36.22 | 25.94 → 47.31 |
| Warm 4K | 49.65 → 44.33 | 51.13 → 67.04 | 45.36 → 71.95 |
| Warm 16K | 42.78 → 39.74 | 54.59 → 57.51 | 59.71 → 49.79 |
| Pooled | 38.91 → 42.25 | 43.07 → 46.81 | 41.35 → 46.15 |

Decode took 93.563 → 85.374 seconds. The sequences measured 42.13 → 44.70 and 40.01 → 45.26 tokens/s. Including measured prompt time gave 35.22 → 37.62 tokens/s. All 1,280 strict candidate IDs matched both references. Acceptance was SAM 985/2,427, ToolSam 59/108, DFlash2 1,460/3,050 and MTP 297/489.

All eight processes exited 0 on SIGTERM. The benchmark scope peaked at 24.03 GiB and 0 B swap. Reserved CMA counters stayed unchanged with zero observed leaks.
