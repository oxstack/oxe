# V011-SILICON-APPLE-1 on Apple M4 Pro

Development measurements on Apple M4 Pro, 48 GiB unified memory. The branch
combines #728 with main and #726 (including #721). Release builds used
`CARGO_INCREMENTAL=0`, `CARGO_PROFILE_RELEASE_LTO=off` and
`CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8`. Each row reports four fresh
processes in A, B, B, A order. Change is the ratio of the two arithmetic
means minus one. Some measurements overlapped compilation. Small differences
and overlapping ranges warrant caution.

## MiniCPM5 target verification

MiniCPM5-15B-A2.5B Q4_K_M with packed weights, F16 KV, 4,352 context
and eight workers. A uses the original FP32 dot path. B uses 8 × 8 half
operands and FP32 accumulation for the Q4_K and Q6_K projections including
the head. The test repeats the same uncommitted token IDs at position zero.
Each value is mean wall ms over 64 calls at eight rows and 12 elsewhere,
after one warmup. Negative changes are faster. Both arms had 0 B net
growth at synchronous boundaries. Width five lost the fast comparison
and remains on the original path in the final build.

| Case | A1 | B1 | B2 | A2 | Mean change |
|---|---:|---:|---:|---:|---:|
| Fast 5 | 27.700 | 28.883 | 27.634 | 27.785 | +1.86% |
| Fast 6 | 32.128 | 30.631 | 29.982 | 32.177 | -5.74% |
| Fast 7 | 35.253 | 32.005 | 31.807 | 35.296 | -9.55% |
| Fast 8 | 38.544 | 34.299 | 34.204 | 38.234 | -10.78% |
| Fast 12 | 53.933 | 48.622 | 48.918 | 54.026 | -9.65% |
| Fast 16 | 63.131 | 56.979 | 58.175 | 63.615 | -9.15% |
| Turbo 5 | 27.836 | 27.799 | 27.637 | 27.782 | -0.33% |
| Turbo 6 | 32.218 | 30.217 | 30.025 | 32.185 | -6.46% |
| Turbo 7 | 35.553 | 31.901 | 31.850 | 35.418 | -10.17% |
| Turbo 8 | 38.309 | 34.246 | 34.245 | 38.712 | -11.07% |
| Turbo 12 | 54.176 | 48.622 | 49.179 | 54.747 | -10.21% |
| Turbo 16 | 63.080 | 57.354 | 58.131 | 63.701 | -8.91% |

## DSpark tree decode

The Metal-only driver used the prompts and setup in `mini_decode` with
SAM off, adaptive trees and the engine fast or turbo preset applied after
prefill. The first two inputs are 128 and 256 IDs of generated Rust, then
a 32-ID duplicate-search prompt, 18-ID prose and the 32-ID edit following
a restored 512-ID prefix. Decode tok/s counts all generated IDs through
the first complete block reaching 64, excluding prompt time. This is an
engine test. Server policies such as SAM or request-specific overrides can
change the schedule. Each candidate matched the corresponding first
control on the first 64 IDs for every workload. These samples do not
establish general quality or a 110 tok/s floor.

### Fast, final threshold six

| Case | A1 | B1 | B2 | A2 | Mean change |
|---|---:|---:|---:|---:|---:|
| Rust 128 | 92.88 | 95.59 | 95.54 | 93.57 | +2.51% |
| Rust 256 | 96.63 | 99.08 | 98.00 | 96.82 | +1.88% |
| Duplicate | 87.77 | 91.72 | 90.70 | 88.35 | +3.58% |
| Prose | 72.35 | 71.91 | 71.74 | 71.30 | +0.00% |
| Restored edit | 70.10 | 69.61 | 71.73 | 72.66 | -0.99% |

### Turbo, final threshold six

| Case | A1 | B1 | B2 | A2 | Mean change |
|---|---:|---:|---:|---:|---:|
| Rust 128 | 92.31 | 91.14 | 92.27 | 91.20 | -0.05% |
| Rust 256 | 96.00 | 99.82 | 96.30 | 96.06 | +2.11% |
| Duplicate | 89.23 | 90.48 | 90.59 | 88.84 | +1.68% |
| Prose | 68.91 | 71.50 | 71.71 | 72.30 | +1.42% |
| Restored edit | 70.82 | 71.99 | 73.09 | 71.63 | +1.85% |

### Fast, initial threshold five

| Case | A1 | B1 | B2 | A2 | Mean change |
|---|---:|---:|---:|---:|---:|
| Rust 128 | 93.66 | 96.94 | 95.34 | 95.25 | +1.78% |
| Rust 256 | 97.43 | 100.38 | 99.97 | 94.71 | +4.27% |
| Duplicate | 90.15 | 91.05 | 90.83 | 89.64 | +1.16% |
| Prose | 72.92 | 73.08 | 72.44 | 72.13 | +0.32% |
| Restored edit | 70.39 | 70.10 | 73.14 | 70.04 | +2.00% |

### Turbo, initial threshold five

| Case | A1 | B1 | B2 | A2 | Mean change |
|---|---:|---:|---:|---:|---:|
| Rust 128 | 92.89 | 95.48 | 96.73 | 94.14 | +2.77% |
| Rust 256 | 94.90 | 97.43 | 100.36 | 97.36 | +2.88% |
| Duplicate | 89.61 | 89.59 | 91.37 | 84.88 | +3.71% |
| Prose | 72.23 | 71.28 | 72.51 | 72.67 | -0.77% |
| Restored edit | 70.90 | 71.13 | 71.21 | 71.01 | +0.30% |

### Rejected matrix experts

Fast tok/s. A uses the initial matrix trunk and head with four-slot
SIMT expert panels. B adds eight-slot panels with matrix gate/up and
down for five to eight live slots. Small timing gains did not qualify
this path. After the ABBA, repeated width-16 verification changed lane
12 from ID 84 to 104. Atomic route ranks can move a row between a full
and a partial panel with different arithmetic. Discard the prototype.

| Case | A1 | B1 | B2 | A2 | Mean change |
|---|---:|---:|---:|---:|---:|
| Rust 128 | 95.47 | 98.96 | 98.28 | 97.22 | +2.36% |
| Rust 256 | 100.18 | 100.15 | 99.17 | 98.18 | +0.48% |
| Duplicate | 92.03 | 91.82 | 92.50 | 91.90 | +0.21% |
| Prose | 71.90 | 72.82 | 72.12 | 72.84 | +0.14% |
| Restored edit | 69.35 | 70.28 | 71.51 | 71.71 | +0.52% |

## Rejected GPU feedback loop

The target and draft each wait once before returning their outputs.
The CPU needs draft candidates for tree selection. For plain greedy
decode the prototype instead encoded eight target passes in one command
buffer, reading each winner directly in the next embedding dispatch.
It advanced the position and KV base on every pass and stored separate
winner records. A waited after each token. B waited once. Both processed
ten independent one-token seeds at position zero, with all 80 generated
IDs matching across all four legs. Median wall ms for eight tokens,
excluding the first seed for warmup, follows. The gain was too small
to justify integrating stop, rollback and streaming handling.

| Case | A1 | B1 | B2 | A2 | Mean change |
|---|---:|---:|---:|---:|---:|
| 8 steps | 90.1042 | 90.0157 | 88.9735 | 90.1065 | -0.68% |

## Strict replay

The same five MiniCPM5 workloads matched plain Metal on 320/320 strict
IDs with 16, 15, 21, 39 and 31 Metal draft rounds respectively. The
real-weight replay covered widths 1–16 with bitwise logits, taps and
serialized KV, top two, packed slots, tree restore, partial commit and
prefix continuation. The width-eight strict run reported 38.722 ms and
0 B growth over 64 calls. No CPU or cross-backend equivalence is implied.

With the final threshold, the extended `mini_decode` driver measured
38.265 ms strict, 34.417 ms fast and 34.332 ms turbo at width eight,
each with 0 B growth over 64 verifies. Both relaxed presets agreed with
124/136 strict winners across the triangular width sweep. Worst per-row
KL(strict || relaxed) across the full finite vocabulary was 0.010245
nats for each preset, computed with FP64 log-sum-exp. Widths 1–5 matched
bitwise. Switching back to strict on the same session reproduced all
16 rows before the full strict replay. This checks uncommitted scratch
reuse. It does not measure server prefix reuse or independent FP32 quality.

## Qwen4-35B-A3B UD-Q4_K_S

### Isolated relaxed head experiment

The real Q6_K head has 248,320 outputs and 2,048 inputs. The standalone
driver repacked the checkpoint into the production eight-channel layout
and used deterministic sine plus cosine activations. The first harness
passed raw GGUF blocks to a packed kernel and produced nonfinite values.
Discard that run. The corrected driver compared the normal Metal step
dispatch against a single half-operand matrix tile with FP32 accumulation.
Each cell is median GPU ms for 15 calls after three warmups in the same
process. The final column is the L2 norm of the difference divided by the
reference norm.

| Rows | A1 | B1 | B2 | A2 | Relative error |
|---:|---:|---:|---:|---:|---:|
| 5 | 4.8451 | 4.0418 | 4.0414 | 4.8465 | 0.000181 |
| 6 | 3.9653 | 4.0417 | 4.0418 | 3.9687 | 0.000183 |
| 7 | 4.9355 | 4.0426 | 4.0425 | 4.9365 | 0.000191 |
| 8 | 5.1382 | 4.0425 | 4.0425 | 5.1419 | 0.000193 |

Drop the head trial. It loses to the six-row kernel and lacks an
end-to-end quality and throughput gate.

### Step profile

The existing `native_metal_relaxed_tree_scores` fixture passed with
`OXE_METAL_STEP_PROFILE=host`, a 154-token prefix and context 512.
The four dispatches at each width are strict, relaxed scoring only,
pruning with all layers protected and pruning with two protected layers
at either end. The first single-row call includes startup. These are
single wall times in ms from diagnostic parameters, separate from the
server fast and turbo presets.

| Rows | Strict | Scores | Protected | Pruned | Strict GPU ms |
|---:|---:|---:|---:|---:|---:|
| 1 | 68.407 | 20.980 | 18.922 | 17.166 | 65.727 |
| 4 | 28.475 | 27.314 | 27.299 | 23.771 | 27.678 |
| 8 | 50.192 | 49.515 | 49.508 | 42.701 | 49.379 |
| 16 | 91.284 | 90.690 | 90.466 | 77.809 | 90.550 |

The strict four-row and eight-row GPU spans both finish within 1 ms
of the wall duration. The host wait overlaps execution. Removing the
whole reported wait from a throughput estimate would double count GPU work.

### DFlash2 backend selection

The old step dispatcher rejected any request with active DFlash2
taps. The admission tag could still say Metal and a long prompt could
use resident prefill. The resulting CPU verification and Metal plain
decoding did not form a same-backend parity check. On the first control,
the speculative part logged zero Metal step timings. Its plain counterpart
logged 315. Prose first differed at zero-based index 8. The earlier
index-3 edit pair was unavailable, so this test uses two explicit cold
edits and a separate prose reproducer.

The step encoder now uses the prefill tap kernel for either pre-attention
mixed features or post-FFN stream means. A single buffer of at most
25 × 8 × 2,048 floats (1,600 KiB) holds the packed rows. The encoder
checks the layer mapping, returns all captured rows after the existing
completion wait and leaves accepted-path selection to the draft driver.
The disk and prefix identities include a new tap backend tag.

The release test `native_metal_dflash2_edit_parity` uses the BF16
DFlash2 companion, depth five, eight threads, context 2,048, compact
Q8 KV and `OXE_METAL_STEP_PROFILE=host`. Every prompt starts after a
reset. The first predicted ID comes from prefill. Decode tok/s excludes
that ID and includes the full last speculative block. Compare the first
64 IDs per prompt. The plain counterpart opens a separate engine.
Controls can generate different text, so elapsed rates against A describe
the backend change and cannot establish a lossless speedup over A.

The first sequence completed every speculative leg with full residency.
Upon reopening for the last plain comparison only 244/256 experts per
layer were guaranteed resident. The test rejected that configuration.
These are the initial speculative rates, kept separate from the repeat.

### DFlash2 decode tok/s

| Case | A1 | B1 | B2 | A2 | Mean change |
|---|---:|---:|---:|---:|---:|
| Prose 15 | 40.54 | 35.64 | 49.81 | 46.04 | -1.31% |
| Code 21 | 34.65 | 91.06 | 87.67 | 61.15 | +86.57% |
| Cold edit 3, 730 | 67.74 | 105.24 | 105.59 | 99.24 | +26.26% |
| Cold edit 7, 730 | 49.09 | 101.84 | 94.20 | 97.17 | +34.04% |
| Explain 1438 | 61.86 | 95.03 | 97.52 | 61.52 | +56.06% |

### Repeat with host timing

All four speculative processes admitted 256/256 experts per layer. Both
A processes again recorded zero speculative Metal step timings. The
opening A later rejected the independent plain comparison at 244/256.
The closing A reproduced the same index-8 prose mismatch. Both B
processes passed all 320 IDs and 64 further cycles with 0 B growth.
At width six their median GPU/wall times were 41.165/41.868 ms and
41.390/42.093 ms over 104 and 96 calls, including the growth check.

### DFlash2 decode tok/s

| Case | A1 | B1 | B2 | A2 | Mean change |
|---|---:|---:|---:|---:|---:|
| Prose 15 | 40.35 | 50.58 | 39.89 | 45.64 | +5.21% |
| Code 21 | 64.14 | 92.97 | 82.33 | 81.60 | +20.28% |
| Cold edit 3, 730 | 77.07 | 105.96 | 108.12 | 99.69 | +21.11% |
| Cold edit 7, 730 | 68.87 | 99.35 | 96.36 | 78.33 | +32.96% |
| Explain 1438 | 47.15 | 94.62 | 94.68 | 74.76 | +55.28% |

### Final comparison without host tracing

All eight engine opens admitted the full 18.06 GiB expert pool.
Both controls failed at prose ID 8 (506 versus 680). Both candidates
matched 320/320 IDs against their own plain Metal engine, then reported
0 B growth across the 64-cycle diagnostic. The growth probe runs before
the plain engine opens. For the five prompts combined, dividing total
generated IDs by total decode seconds gave 68.28, 77.26, 81.73 and
73.95 tok/s in order, a mean change of +11.79%. The largest repeatable
benefit here is restoring the target backend. Code and both edits were
slower than the divergent control in this untraced comparison. Retain the
correctness fix and make no claim of a uniform acceleration. No Qwen4
matrix replacement or speculative scheduling change ships.

### DFlash2 decode tok/s

| Case | A1 | B1 | B2 | A2 | Mean change |
|---|---:|---:|---:|---:|---:|
| Prose 15 | 37.98 | 44.35 | 51.40 | 40.12 | +22.60% |
| Code 21 | 85.13 | 80.71 | 80.79 | 84.20 | -4.62% |
| Cold edit 3, 730 | 108.02 | 105.59 | 106.69 | 107.30 | -1.41% |
| Cold edit 7, 730 | 105.02 | 98.31 | 101.01 | 103.23 | -4.29% |
| Explain 1438 | 60.79 | 94.47 | 95.88 | 83.27 | +32.13% |

### Plain decode tok/s

| Case | A1 | B1 | B2 | A2 | Mean change |
|---|---:|---:|---:|---:|---:|
| Prose 15 | 50.45 | 51.87 | 50.73 | 50.97 | +1.16% |
| Code 21 | 51.61 | 51.55 | 52.75 | 51.58 | +1.08% |
| Cold edit 3, 730 | 53.08 | 53.61 | 52.95 | 53.17 | +0.29% |
| Cold edit 7, 730 | 51.26 | 52.55 | 51.42 | 53.47 | -0.73% |
| Explain 1438 | 51.83 | 50.88 | 50.57 | 51.66 | -1.97% |

## Verification and reproduction

- Use the release `oxe-metal` example `mini_decode` with the packed
  MiniCPM5 target available and no sidecar argument for bitwise replay,
  mode transitions and allocation checks. The DSpark timing adaptation
  and rejected standalone drivers were temporary.
- Run `cargo test --release --locked -p oxe-metal --lib -- --include-ignored --test-threads=1`
  on Metal. All seven tests passed.
- With the production ggml libraries available, set `OXE_MODEL_QWEN4`
  to the first shard and `OXE_DFLASH2_MODEL` to the matching companion.
  Run `cargo test --release --locked -p server --features flash --lib native_metal_dflash2_edit_parity -- --ignored --nocapture --test-threads=1`.
  The fixture requires full expert residency in both engines.
- The separate `native_metal_window_rejection_replays_full_logits` test
  passed widths 2–25. The retained build passed `native_metal_relaxed_tree_scores`
  and the depth-seven `real_qwen4_dflash2_lossless_parity_speed_and_rss`
  fixture with 192/192 strict IDs. The latter reported 53.4 tok/s plain
  and 57.1 tok/s speculative over prose, code and edit. This was one run.
- `cargo fmt --check` and both `gguf` environment documentation tests passed.
  This checkout has no `scripts/tree-scan.sh`. Use the repository scanner
  `python3 -I tools/ci/scan_tree.py`.
- Rust 1.100.1 passed Clippy with `--locked -p model -p oxe-metal -p qwen4exp -p server --features server/flash --lib --tests --no-deps -- -D warnings`.
  The Metal and model all-targets checks passed on that toolchain too.
  The initial Rust 1.99 check reported existing range-loop diagnostics
  and unfulfilled expectations. The pinned version required one iterator
  cleanup in the Metal swarm test. That separate swarm fixture was linted
  but was not rerun.
