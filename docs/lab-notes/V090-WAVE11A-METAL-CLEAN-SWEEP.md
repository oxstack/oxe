# Wave 11A · M4 Pro Metal qualification

**Keep `OXE_METAL_QWEN_STEP=1` opt-in.** Metal won cold edit and sampled decode. It missed three decode targets and both prefill targets. Output parity, numerical quality, idle CPU and peak RSS passed the requested gates on this configuration.

[Run data, digests, counters and reference comparisons](V090-WAVE11A-METAL-CLEAN-SWEEP.json) · [Wave 10A](V090-WAVE10A-MAC-METAL-CROWN.md)

## Three-run medians

Rates are whole-prompt tok/s for the first two rows and generation tok/s for the rest. Wall time covers the entire HTTP request, including generation after prefill. Each column uses its own median.

| Request, input → output | CPU tok/s | Metal tok/s | Change | CPU wall ms | Metal wall ms |
|---|---:|---:|---:|---:|---:|
| Prefill 4,096 → 64 | 615.00 | 594.38 | −3.35% | 7,801 | 19,568 |
| Prefill 16,384 → 64 | 431.17 | 344.46 | −20.11% | 39,094 | 49,280 |
| Prose 44 → 128 | 67.81 | 65.97 | −2.72% | 2,174 | 2,290 |
| Code 53 → 160 | 68.93 | 68.35 | −0.84% | 2,596 | 2,638 |
| Cold edit 985 → 192 | 72.70 | 81.14 | +11.60% | 4,817 | 4,683 |
| Warm edit 985 cached → 192 | 144.39 | 141.75 | −1.83% | 1,333 | 1,357 |
| Sampled 44 → 48 | 67.88 | 76.27 | +12.35% | 952 | 929 |

Metal peak RSS was 18.05 GiB at the median and 19.94 GiB at maximum. CPU measured 21.45 and 21.73 GiB. Both arms recorded 0.00% median idle CPU. Queue, rendering and tokenization together took at most 0.51 ms on these token-ID requests. Chat templating, proxy and streaming latency remain unmeasured.

All three Metal processes admitted the lazy PLE view. Available memory was 36.01, 34.70 and 38.22 GiB. Only the second fell below the previous 34.79 GiB threshold. Admission does not establish which pages the driver made resident. These measurements compare the complete candidate with the CPU default and cannot isolate the effect of any single change.

## Where time went

The first request exposed a large startup cost. Its 64 generated tokens ran at only 3.82–5.24 tok/s on Metal. In a separate fresh process, run prose, code and sample with `OXE_METAL_STEP_PROFILE=1`. The first three four-row steps took 8,789, 381 and 34 ms. The first GPU interval alone was 8,770 ms. The stage counters do not account for that entire interval. Attributing it all to PLE faults would require a matched host-gather control.

Across that diagnostic, 73 four-row steps had median wall time 34.50 ms, including 5.39 ms for hyperconnections and 6.99 ms for dense projections. Profiling serializes passes. The CPU ran 363 draft calls with median 0.956 ms and sum 398 ms across all three requests. The sum is not a measurement of GPU idle time. The overlap did not eliminate CPU draft latency.

Median Metal drafts proposed/accepted were 139/72 on prose and 163/93 on code. Using output count divided by output count minus accepted drafts as a rough estimate gives 2.29 and 2.39 tokens per step. This estimate includes the initial prediction and can differ from the number of verifier calls. Both fell short of 2.5.

## Correctness

Each arm matched its own plain greedy output on 18/18 streams. Metal matched its plain seeded stream on 3/3. The resident tests passed plain versus quiet prompt replay, full-logit rejection and replay through width 25, sibling isolation, rewind and checkpoint export. The shader suite checked the new advance against the original recurrence at all 25 widths, plus routed tiles, PLE gather, shared projections and hyperconnections.

Follow the [teacher-forcing procedure](V071-APPLE-M4-PRO-METAL-PREFILL-WAVE4.md#reproduction) on the 20,000-character summary slice. Use 5,548 rendered tokens, all 248,320 finite logits per row and [llama.cpp](https://github.com/ggml-org/llama.cpp/commit/a4b2f3b199bf8aef260b04c13ddddad32225a0ea) Metal with 42/42 layers offloaded. Generate the independent CPU projection reference with FP32 dequantization and FP32 KV. The merged build reproduced the pre-merge token file and Metal logits byte for byte. Reuse the FP32 rows from that comparison at the identical prefixes and rerun llama.cpp. Accumulate prediction zero separately from predictions 1–63. KL is in nats, reference first.

| Reference → candidate | Prompt KL | Decode mean KL | All 64 mean KL | Top-1 matches |
|---|---:|---:|---:|---:|
| llama.cpp Metal → oxe Metal | 0.03336025 | 0.00150635 | 0.00200407 | 64/64 |
| FP32 → oxe Metal | 0.01476646 | 0.00292303 | 0.00310809 | 63/64 |
| FP32 → llama.cpp Metal | 0.06527577 | 0.00258860 | 0.00356808 | 63/64 |

The 0.0016 gate applies to the 63 decode rows. The prompt row gives oxe the lower overall KL against FP32. On decode alone llama.cpp has lower KL against FP32.

## What changed

The [PLE admission check](../../crates/qwen4exp/csrc/step_encoder.inc) retains 24.0625 GiB for expert prewarm, graph, KV, scratch and other processes. It budgets up to another 2 GiB for the active table pages in available RAM. Metal must still support the full no-copy view and its working-set allowance must cover the full table plus the reserve. The 2 GiB allowance is an admission estimate, not a hard limit on page residency. A missing view or a row outside its complete pages uses the existing host gather for the batch. No thread sweeps the table.

After a speculative commit the GPU can replay accepted recurrent updates while the CPU runs native blk.40. An extra 2 MiB per recurrent layer holds the result. The next step checks completion before using that bank. A failed advance leaves the original state and journal available for inline replay. Rewind, compaction and export drain pending work. This overlaps part of the work. CPU drafting, hidden-state transfer and the dependency between successive proposals remain.

[Three-row projections](../../crates/qwen4exp/csrc/step.metal) avoid repeating the last activation in a four-column tile. The [greedy scheduler](../../crates/server/src/qwen4_engine.rs) estimates conditional hits by depth and confidence quintile, with eight prior observations weighted by the restricted-head probability. It counts a miss at the first divergent edge and ignores the unreachable suffix. The estimates only affect which proposals get verified. The split-root batch still uses separate temporary cells and a two-level split. The calibrated backbone uses the configured depth of three. Sampling and target selection stay unchanged.

## Reproduction

Use Apple M4 Pro with 16 GPU cores and 48 GiB, Qwen4-35B-A3B-UD-Q4_K_S, Q8 KV, Rust 1.100.1, locked release Flash binaries and the two pinned production ggml variants. Keep `OpenMP_ROOT` unset and build each checkout in a separate Cargo target directory. Compare [main](https://github.com/oxstack/oxe/commit/8b96620055496cce9c6ba949715dc828eb0cdefe) with [Wave 11A](https://github.com/oxstack/oxe/commit/9090117ceb3bbbd165cd77656f2d04cbc5b39a96), branched from [Wave 10A](https://github.com/oxstack/oxe/commit/c66f6011f5605616d48c087a0f5f2820bfcaeaa6) and merged with that main revision.

Use the [live driver](../../tools/lab/m4-night/live.py) templates and v0.5.18 source. Render once and retain the table order. Use the main default CPU steps for A and set `OXE_METAL_QWEN_STEP=1` for B. Keep Metal prompt ingestion on both arms. Start a fresh process and empty cache for every arm. Wait for 40/40 layers at 256/256 R4 experts. Use strict mode, one sequence, context 18,432, ubatch 2,048, eight decode and eight batch threads, native MTP depth three, KMP_BLOCKTIME=0 and idle reprefill disabled. Reuse only the immediately preceding edit for warm edit. Sample the prose prompt at temperature 0.6 and seed 42. All other requests are greedy.

Run each plain oracle with `--spec-type none` and include the seeded request for Metal. Compare output ID digests within each backend. Exclude oracle timings and profiles from the comparison. Time A B / B A / A B without concurrent builds or tests. Measure process CPU time for three seconds after settling for two seconds. Use the process high-water RSS from wait4. Background services and clock rates were uncontrolled.
