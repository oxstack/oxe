# Snapdragon X Plus wide verification and tier experiments

15 December 2026 · Linux aarch64 · 8 Oryon cores · 32 GiB · GCC 16.1.1 · Rust 1.100.1

[Control](https://github.com/oxstack/oxe/tree/bbdb118e738453710ca265f187de19c00cb30c8d) and [candidate](https://github.com/oxstack/oxe/tree/1bad0da10760340b68f3643c7e13ced5dd2fbbee) use the same CPU backend. [Raw measurements](V072-ORYON-ASM-AND-TIERS.json) include the content hashes, token counts, wall times, per-request timings, draft counters when available, process peaks and assembly counts. This is a development experiment.

**Strict parity passed. The speed gates failed.** The candidate matched plain greedy SHA-256 hashes on all 48 strict comparisons in the three-rotation matrix. With the experimental gap only 7/16 rows ordered strict ≤ fast ≤ turbo, up from 5/16. Q8_0 M=16 reached 1.057× on I8MM, below the 1.5× target. DotProd reached 1.699× on the same Oryon core. The isolated GDN tail improved by about 5%, while QSA timings stayed within 2% of the control. The final default replay gave 5/16 across the two runs.

## Q8_0 verification

Median microseconds per K=N=2048 projection on core 7, including activation packing. Each sample averages 24 calls on the same weights. Nine samples alternate A/B order. These are hot scans. I8MM M=1 and M=4 and DotProd M=1 are unchanged controls. Here M denotes the token count.

| ISA | M | Before µs | After µs | Speedup |
|---|---:|---:|---:|---:|
| i8mm | 1 | 88.822 | 88.789 | 1.000× |
| sdot | 1 | 93.772 | 93.995 | 0.998× |
| i8mm | 4 | 114.507 | 114.805 | 0.997× |
| sdot | 4 | 344.173 | 224.594 | 1.532× |
| i8mm | 8 | 212.493 | 214.570 | 0.990× |
| sdot | 8 | 637.388 | 403.096 | 1.581× |
| i8mm | 16 | 448.943 | 424.628 | 1.057× |
| sdot | 16 | 1238.976 | 729.361 | 1.699× |

The [Q8_0 harness](../../tools/wide_verify/run.sh) checks each output byte against one vendored GEMV per lane at K=32, 992 and 2048. The Linux assembly experiment uses one four-row output group, paired activations and eight or sixteen FP32 accumulators. It saves the lower halves of v8–v15 in integer registers, loads the weights once per block and writes unzipped outputs directly. The leaf has zero SP references and zero PRFM instructions. The caller still packs at most 40 KiB. The production I8MM path stays unchanged.

The Apple DotProd variant accumulates four exact SDOT groups before a single pairwise fold for each row pair. It retains the existing Darwin runtime dispatch, FP32 scale and FMA order, odd-lane handling and large-K fallback. The test compiled that path with I8MM and BF16 disabled on Oryon and checked M=1 through 16. These are proxy results. Apple M1 hardware throughput remains unmeasured.

### Instruction audit

GNU objdump on the release objects counts whole symbols, including alternative branches. Each cell gives static SMMLA / SDOT / PRFM / SP-based Q loads or stores. SP counts include intentional tiles and output staging. The release compiler here is GCC. These counts cannot establish LLVM spills.

| Format | M8 | M16 |
|---|---|---|
| Q4_K wide small | 36 / 0 / 20 / 12 | 72 / 0 / 20 / 0 |
| Q5_K fused minimum tile | 64 / 0 / 10 / 70 | 128 / 0 / 10 / 126 |
| Q8_0 lane pairs | 64 / 0 / 4 / 30 | 128 / 0 / 4 / 62 |

Q8_0 already keeps its accumulators live inside the 64-block loop. Q4_K shares nibble unpack across lanes. Q5_K retains its per-subblock minimum correction. The raw IQ4_XS verify entry accepts at most four lanes. Its combined branches contain 24 / 112 / 0 / 6 and the separate decode leaf has 0 / 64 / 4 / 0. Neither is a native M8 or M16 symbol.

## Qwen4 state and attention

A terminal scalar WY fallback now writes the final state directly in row order, eliminating two 128×128 FP32 transposes per head. Intermediate fallbacks still return to the WY layout. The QSA union now writes scales in the order consumed by both QK leaves, avoids clearing untouched position entries on growth and skips a redundant sort for ordered physical positions. Tree and paged positions still sort by logical position. No change to recurrence arithmetic, journals, page ownership or selection.

[Graph checks](../../tools/wide_verify/graph.sh) compare full attention outputs and both GDN outputs and final state bytewise in one thread. The old QSA layout uses a separate thread-local scale array in the harness. Dense Q8 and Q4 values and shuffled sparse paged Q4 values are checked at 512 and 2048 positions with M=4, 8 and 16. Timings use seven alternating samples. Sparse paged checks are parity only. The HTTP prompts do not exercise NVMe paging.

| Path | Positions or state width | M | Before µs | After µs | Speedup |
|---|---:|---:|---:|---:|---:|
| WY | 128 | 16 | 27.19 | 26.72 | 1.018× |
| WY | 128 | 65 | 118.91 | 113.18 | 1.051× |
| WY | 128 | 66 | 121.56 | 115.26 | 1.055× |
| WY | 128 | 67 | 123.75 | 117.50 | 1.053× |
| WY | 128 | 128 | 221.61 | 217.50 | 1.019× |
| V8 | 512 | 4 | 468.18 | 460.78 | 1.016× |
| V4 | 512 | 4 | 466.14 | 463.54 | 1.006× |
| V8 | 2048 | 4 | 1881.66 | 1858.90 | 1.012× |
| V4 | 2048 | 4 | 1858.12 | 1840.31 | 1.010× |
| V8 | 512 | 8 | 904.37 | 899.37 | 1.006× |
| V4 | 512 | 8 | 901.93 | 900.00 | 1.002× |
| V8 | 2048 | 8 | 3619.21 | 3602.81 | 1.005× |
| V4 | 2048 | 8 | 3609.06 | 3591.97 | 1.005× |
| V8 | 512 | 16 | 1810.99 | 1808.75 | 1.001× |
| V4 | 512 | 16 | 1810.00 | 1806.61 | 1.002× |
| V8 | 2048 | 16 | 7277.02 | 7279.99 | 1.000× |
| V4 | 2048 | 16 | 7259.10 | 7242.75 | 1.002× |

## HTTP tier matrix with the 1.2 gap candidate

The matrix uses the first candidate (`1bad0da`). The [final change](https://github.com/oxstack/oxe/tree/e809c7c9f4f9a50a675c21e2b8786a3d9976eac5) restores Qwen4’s 4.5 gap default after a separate challenge below. Set `OXE_QWEN4_TURBO_GAP_LOCK=1.2` to reproduce the candidate policy on that build. MiniCPM5 and Nanbeige do not use the Qwen4 override.

The [replay](../../tools/wide_verify/tiers.py) defines a 16-row smoke matrix. Each model has cold and warm Rust copy edits, prose, Rust expression completion and JSON argument completion. Qwen4 adds binary search. The prompts and token limits differ from the earlier release chart. Rust and JSON supply the prefix and stop at closing delimiters. These short rows are sensitive to timing noise.

* MiniCPM5-15B-A2.5B Q4_K_M uses DSpark. The [opening-copy change](https://github.com/oxstack/oxe/commit/715c77909135a5e7ebf94c560b290c29a58f0bb0) protects at least 256 tokens when the initial 16-token probe finds copy evidence on a wide router. This replay caps edits at 144 generated tokens.
* Nanbeige4.3-3B Q6_K uses DFlash2 Q4_K_M.
* Qwen4-35B-A3B UD-IQ2_M uses DFlash2 BF16. The experimental turbo setting keeps δ=1.90 for a tie and tightens the gap lock from 4.5 to 1.2. The existing linear taper puts the normal-tier runner-up crossover near 0.74 logits, compared with 1.34 before and 0.63 for fast. The C++ Two-Wave and Rust walks receive the same lock. Both sides still apply hard and tight locks. The expert floor and draft vocabulary are unchanged.

Build both versions with `cargo build --locked --release -p server --features flash --bin oxe-server`. Start a fresh CPU server for each model and version with `MemorySwapMax=0`, `OXE_BATCH_MAX_SEQS=1`, `--port 18847 --alias lab --fast-alias lab:fast --turbo-alias lab:turbo --ctx-size 2048 --ubatch-size 512 --no-idle-reprefill` and the model. Use `--engine qwen4` for Qwen4. Run the control once with `--spec-type none` and the replay's `--plain` flag. Then use `--spec-type draft-dspark` or `draft-dflash2`, the draft model and `--spec-draft-n-max 7` on both builds. Pass `--qwen` to the replay for Qwen4. Each process gets a short warm-up. The speculative runs rotate strict, fast and turbo across three passes. All requests use greedy raw completions. Only the edit pair asks for prompt caching.

Median server decode tok/s. Order uses unrounded medians. Approximate modes can change outputs. The plain reference uses the base build and the same CPU prefill schedule.

| Model | Case | Base strict | Base fast | Base turbo | New strict | New fast | New turbo | Ordered |
|---|---|---:|---:|---:|---:|---:|---:|---|
| mini | cold | 129.68 | 142.22 | 130.18 | 137.00 | 133.16 | 130.39 | no |
| mini | warm | 137.75 | 144.89 | 138.97 | 135.81 | 138.08 | 134.53 | no |
| mini | prose | 232.29 | 231.26 | 221.77 | 231.76 | 231.52 | 206.88 | no |
| mini | rust | 94.19 | 102.84 | 107.04 | 95.94 | 104.13 | 108.10 | yes |
| mini | json | 112.64 | 121.40 | 124.84 | 96.56 | 119.31 | 126.19 | yes |
| nan | cold | 68.23 | 71.83 | 70.33 | 74.55 | 73.49 | 67.82 | no |
| nan | warm | 69.90 | 73.97 | 72.91 | 72.95 | 72.96 | 75.63 | yes |
| nan | prose | 97.80 | 101.11 | 104.24 | 76.50 | 103.58 | 97.96 | no |
| nan | rust | 44.53 | 48.09 | 47.41 | 45.40 | 48.05 | 48.11 | yes |
| nan | json | 25.92 | 45.22 | 49.06 | 40.33 | 40.50 | 39.49 | no |
| qw | cold | 106.84 | 114.41 | 119.81 | 112.21 | 114.44 | 120.29 | yes |
| qw | warm | 110.62 | 119.59 | 115.05 | 122.84 | 119.99 | 115.72 | no |
| qw | prose | 134.21 | 144.15 | 143.16 | 130.69 | 138.82 | 153.68 | yes |
| qw | rust | 41.18 | 40.05 | 41.68 | 48.88 | 39.02 | 51.38 | no |
| qw | json | 45.30 | 37.67 | 41.95 | 44.28 | 57.98 | 62.06 | yes |
| qw | code | 140.69 | 118.43 | 133.63 | 139.81 | 130.73 | 137.44 | no |

The six Qwen4 rows moved from one ordered row to three. The prose row now orders correctly. Strict was fastest on warm edits and code. Qwen4 turbo accepted 1,257 of 1,375 reported proposals across all three rotations, versus 1,245 of 1,362 on the control. Prose accepted 59/59 on every pass on both builds. That row provides no evidence that a relaxation change caused the speed difference.

### Paired edit wall time

Median milliseconds for cold plus warm in a single rotation, including prefill and local HTTP overhead. Prompt reuse was zero for cold and complete for warm. Each response generated 144 tokens. The 10% paired-time target failed on all three turbo comparisons.

| Model | Prompt tokens | Strict base → new | Fast base → new | Turbo base → new |
|---|---:|---:|---:|---:|
| MiniCPM5 | 284 | 3024.39 → 2982.85 | 2880.97 → 3024.73 | 2947.17 → 2962.49 |
| Nanbeige | 321 | 6310.76 → 6312.51 | 6240.35 → 6194.20 | 6283.75 → 6395.90 |
| Qwen4 | 319 | 4053.48 → 3787.87 | 3863.11 → 3844.85 | 3906.69 → 3820.78 |

### Output checks and limits

Across 304 HTTP observations, all 288 speculative completions matched the corresponding plain content hash (UTF-8 completion text, excluding the response envelope). Both builds had 48/48 strict matches. The relaxed matches apply only to these prompts. For all 57 Rust completions, appending the generated expression tail and the stop delimiter to the supplied function prefix produced a compilable `a + b` function. All 57 JSON completions parsed as a weather call with city Oslo after restoring the delimiters. Both cases generated just four tokens. These checks cover constrained continuations only.

The requested renamed declaration appeared in 76/114 edit responses. All 38 Nanbeige responses, including plain, missed it. An example assigned `LAST` to `INDEX_06` instead of renaming the declaration. Exact replay preserves model errors. The edit check tests the requested line only, since the 144-token budget truncates the file.

Each Qwen4 launch prewarmed 40/40 layers at 256/256 experts per layer with a 15.50 GiB arena. The BF16 draft file loaded as a Q4_K draft. Candidate process VmHWM was 10.237 GiB on MiniCPM5, 5.275 GiB on Nanbeige and 18.782 GiB on Qwen4. All nine measured processes reported zero VmSwap. Candidate median queue, tokenization and restore times were 0.011, 0.033 and 0.248 ms respectively. These direct requests exclude proxy and SSE. Background system activity was uncontrolled, and small differences across separate launches should be treated as noise.

## Qwen4 open-ended challenge and default decision

The short matrix did not expose drift. Six additional prompts cover creative continuations, translation, scheduling and code. The JSON contains each prompt. Each fresh server prewarmed for 13 seconds, then ran greedy completions with a 128-token limit and prompt caching disabled. On speculative servers each turbo call was immediately followed by strict on the same prompt. The comparison is SHA-256 of plain text. This tests mode switching without exercising prefix reuse.

| Build | Gap lock | Turbo matches | Turbo proposals accepted | Turbo tokens | Median turbo tok/s | Strict matches | Median strict tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Control | 4.5 | 1/6 | 364/485 | 695 | 50.40 | 6/6 | 49.35 |
| First candidate | 1.2 | 0/6 | 400/677 | 668 | 49.19 | 6/6 | 47.14 |
| Final default | 4.5 | 1/6 | 394/664 | 695 | 46.23 | 6/6 | 44.32 |
| Final opt-in | 0.2 | 1/6 | 397/609 | 668 | 49.28 | 6/6 | 49.15 |

**Keep the 4.5 default.** Neither tighter window improved the number of matching responses. A narrower gate can change future draft hits, and expert pruning can change the winner before the gate runs. The data do not isolate those effects. A match measures equality, not the quality of alternative prose. Output lengths and the adaptive router varied, so these single runs cannot establish a throughput ranking.

### Final default replay

The final build repeated the six Qwen4 matrix rows after the default challenge, using the same three rotations. All 54 completions matched their plain hashes, including 18/18 strict comparisons. All nine additional Rust snippets compiled and all nine JSON arguments validated. Peak VmHWM was 18.796 GiB with zero VmSwap.

| Qwen4 case | Strict tok/s | Fast tok/s | Turbo tok/s |
|---|---:|---:|---:|
| cold | 102.75 | 117.12 | 116.41 |
| warm | 120.44 | 112.96 | 110.36 |
| prose | 138.80 | 147.20 | 146.28 |
| rust | 35.54 | 44.04 | 42.39 |
| json | 51.47 | 42.30 | 48.20 |
| code | 127.37 | 136.81 | 137.49 |

Only code ordered correctly (1/6). Together with the four ordered rows from the unchanged MiniCPM5 and Nanbeige paths, this gives 5/16 across the two runs. No production claim of monotonic speed is supported.

### Verification

The five-crate Linux suite with `server/flash` passed 1,157 tests with 90 ignored. The final opt-in change passed the server suite again and both environment-documentation tests. Workspace Clippy passed with warnings denied, including the Flash configuration. See the [first candidate CI run](https://github.com/oxstack/oxe/actions/runs/49599557047) for Apple Silicon build and test status.
