# Wave M3 on Apple M4 Pro

**Failed the strict release gate.** The experimental Metal schedules changed generated token IDs relative to all-off. Keep both switches off. The timings below describe the experiment and cannot support a lossless speedup claim.

20 December 2026 · macOS 27.3 arm64 · Apple M4 Pro · 48 GiB unified memory · Qwen4-35B-A3B UD-Q4_K_S · [raw token arrays, input hashes, timings, GPU submissions and counters](QWEN4-M4-WAVE-M3-LONG-CHAIN-LADDER.json).

## Greedy cold prefill

Time to first content includes HTTP and prompt evaluation. Whole-prompt rates use the server's prompt timer. Each cell reports one observation.

| Input | All-off ms | Segment ms | All-off tok/s | Segment tok/s | Segment rows | IDs equal |
|---:|---:|---:|---:|---:|---|---|
| 16,456 | 35,941.21 | 24,814.07 | 457.89 | 663.25 | 16,384 + 72 | Yes, 8 IDs |
| 20,480 | 53,506.33 | 31,138.33 | 382.78 | 657.78 | 16,384 + 4,096 | No, second ID 3172 → 668 |

Both controls submitted an initial 4,096-row chain. Each segmented run submitted a continuation at absolute base 16,384. At 20,480 the last 4,096 rows completed as a resident continuation. The shader for positions above 24,576 has a 32-slot score slice per thread. The 32,768 limit was covered by the planner test only.

## Greedy edit replay

Each row starts with the same 16,456-token agent input. The edits are cumulative, replacing one ID at each zero-based index. Times are milliseconds to first content. Parentheses give the reused prefix length.

| Schedule | Initial | Edit at 12,200 | Edit at 15,000 | IDs equal to all-off in order |
|---|---:|---:|---:|---|
| All off | 35,941.21 | 34,020.21 (0) | 33,606.11 (0) | Reference |
| Ladder, 256 MiB | 31,349.27 | 31,123.82 (0) | 3,442.79 (14,848) | Yes / yes / no |
| Ladder, 768 MiB | 31,500.37 | 9,331.44 (11,776) | 3,390.03 (14,848) | Yes / yes / no |
| Both, 768 MiB | 31,162.93 | 9,356.01 (11,776) | 3,407.07 (14,848) | Yes / yes / no |

At 15,000 the first greedy token changed from 27775 to 2324. All-off emitted 16 tokens and the ladder emitted five. Comparing time to first content avoids charging one schedule for more generated tokens.

Each snapshot contains 66,248,704 recurrent bytes plus exact token IDs, MTP state and record metadata. The engine keeps raw FP32 bytes in a live FIFO. Four rungs fit at 256 MiB. The 768 MiB run held twelve, using 796,029,984 bytes after the edits. Its 44 captures produced two hits and 26,624 reused tokens beyond ordinary live checkpoints. Retained points cost 424 and 152 unchanged rows of replay. An evicted or incompatible prefix has no such bound.

On cacheable long prompts the 512-row boundaries take precedence over the large segment size. Both switches together therefore use the same dense schedule as the ladder alone. These effects do not multiply. The implementation reuses the main Metal panels and recurrent scratch across submissions. Command buffers and transient resource views still have per-submission costs.

## Cold replay with identical boundaries

Run each edited input in a new both-on process with zero cache hits. All four cold outputs matched the corresponding warm arrays from both the 768 MiB ladder-only and combined runs. The 15,000 edit still differed from all-off on a cold run. The discrepancy therefore reproduced without restoring a rung.

| Edit | Greedy cold ms | Greedy warm ms | Seed 42 cold ms | Seed 42 warm ms |
|---|---:|---:|---:|---:|
| 12,200 | 31,381.41 | 9,356.01 | 31,364.67 | 9,399.26 |
| 15,000 | 31,387.83 | 3,407.07 | 31,391.15 | 3,402.38 |

## Why parity matters

The [earlier agent sweep](V091-APPLE-M4-PRO-FINAL.md) compared each schedule with its own plain replay. This experiment also compares **across** schedules. In `chain.metal`, `qsa_cache` uses newly projected FP16 operands while `qsa_prefix` reconstructs earlier operands from Q8 blocks. Every extra boundary changes which rows take each path. The all-off continuation also uses a different graph. The measurements do not isolate the contribution of each operation. Even identical output IDs cannot prove zero ULP for full logits or equality of sampling distributions.

## Temperature 0.6, seed 42

Milliseconds to first content, with the same cache lengths as greedy. A dash means the process omitted that workload. The 20,480-token case changed at output index one. All three ladder runs differed at the first output token of the 15,000 edit.

| Arm | 20,480 cold | 16,456 cold | Edit at 12,200 | Edit at 15,000 | Peak RSS GiB, greedy / sampled |
|---|---:|---:|---:|---:|---:|
| All off | 46,900.93 | 34,642.53 | 34,114.61 | 34,077.22 | 13.983 / 14.654 |
| Segment | 30,607.47 | 25,401.25 | — | — | 6.662 / 6.679 |
| Ladder, 256 MiB | — | 31,366.55 | 31,102.66 | 3,404.44 | 4.431 / 4.428 |
| Ladder, 768 MiB | — | 31,394.38 | 9,342.29 | 3,412.02 | 4.940 / 4.922 |
| Both, 768 MiB | — | 31,102.31 | 9,399.26 | 3,402.38 | 14.122 / 14.109 |

Across both sampling modes, **24 of 32** candidate requests matched all-off. Each sampling mode had 2 segment, 3 ladder, 8 both and 3 default-budget comparisons. No failing case was discarded.

## Standard checks

Whole-prompt prefill for 4K and decode for the other four rows, in tok/s. All ten generated ID arrays matched their corresponding all-off arrays. The standard prompts used 4,096, 44, 53, 985 and 985 input IDs. Only the warm request reused tokens, all 985. Only the two 985-token cases requested caching, so these controls exercise short-prompt overhead and do not measure dense capture at 4K.

| Workload | Output IDs | Greedy off | Greedy both | Seed 42 off | Seed 42 both |
|---|---:|---:|---:|---:|---:|
| 4K | 64 | 626.52 | 678.45 | 700.09 | 680.21 |
| Prose | 128 | 66.03 | 68.77 | 69.38 | 68.94 |
| Code | 160 | 71.41 | 72.22 | 69.17 | 68.69 |
| Cold edit | 192 | 108.70 | 108.32 | 107.01 | 108.44 |
| Warm edit | 192 | 143.79 | 144.25 | 131.93 | 129.74 |

Greedy cold-edit decode and sampled 4K, prose, code and warm-edit rates fell. One observation cannot establish repeatability or clear the no-regression gate. The largest process RSS in the all-off runs was 14.654 GiB and in the both-on runs 14.122 GiB. All-off additionally ran 20,480. Peak RSS covers different request sets and excludes some GPU memory. Avoid interpreting the difference as a memory saving.

## Reproduction

Use Rust 1.100.1 with the local production ggml archive on [9d2dd03b](https://github.com/oxstack/oxe/commit/9d2dd03b079e3780f26f40155b921b0f7122b8e3) plus this change. Build once using `cargo build --locked --release -p server --features m3-lab --bin oxe-server`. The binary SHA-256 was `d89d06c6a76d8576af63472c48781f85dc011d1e7b13242acf4ffa82bb5b68ce`. A subsequent Clippy edit expressed the same inclusive bounds with `contains`. Ordinary builds leave the experimental schedules unavailable.

Run [wave_m3.py](../../tools/lab/m4-night/wave_m3.py) from the repo root with the binary, an isolated local first-shard path and an output directory. Use APFS clones of both shards and the R4 sidecar and have the v0.5.18 tag available locally. The harness exits nonzero after collecting comparisons if any ID differs. Repeat with `--replay` and the same directory for the independent cold evaluations.

Each process used loopback, isolated HOME and XDG cache, 21,504 context, reasoning off, idle reprefill off, default native MTP, all 256 experts per layer and six seconds after preparing prompts. Stop each child with SIGTERM and read peak RSS via wait4. Report cold KV, with uncontrolled OS file caches, clocks and background load. Greedy runs preceded temperature 0.6 with seed 42. Within each group run off, segment, ladder at 768 MiB, both at 768 MiB and ladder at 256 MiB. Use the same binary and compare actual returned IDs, with greedy exactness receipts also recorded.

Use the [agent harness](../../tools/bench_agent_ttft.py) 16K edit token array. Prepend its first 4,024 IDs for 20,480. For each edit change the designated token to 16, or 17 if already 16. The shorter inputs use [live.py](../../tools/lab/m4-night/live.py). Hash prompt IDs as little-endian u32. Long cases request at most 16 output IDs. The JSON records each Metal submission as [rows, absolute base, GPU ms]. The Metal counter counts all successful submissions under the extended limit. Ladder counters are cumulative within one process, with bytes reporting current retained snapshot storage.
