# Wave 8 · Qwen4 CPU verification on air

Measured 2026-12-14 on Linux AArch64 7.3.0, Apple M2, CPU 7 (Avalanche,
16 MiB shared L2), GCC 16.1.1. The reference is
[fc2ee02](https://github.com/oxstack/oxe/tree/fc2ee025fa226891d80216956ecdd93d5908f810).
These synthetic single-core tests measure kernel time. They do not establish
Snapdragon throughput or a whole-model speedup. The cited X Elite 6K trace
was absent from the base checkout.

Each cell gives **before → after in µs per complete sweep (before / after)**.
The harness warms each path, alternates order and takes the median of seven
samples per path. The ratio uses unrounded times. L2 and DRAM describe
working-set sizes, without hardware counter attribution. Compare within a
cell because streaming sweeps process several independent buffers. There
was other build activity on the host. Differences near 1× on unchanged
paths are timing noise.

## Q8_0 keys and Q8_0 or Q4_0 values

| Working set | M=1 | M=4 | M=8 | M=16 |
|---|---:|---:|---:|---:|
| 512 · Q8_0 V · L2 | 118.21 → 118.46 (0.998×) | 463.37 → 417.00 (1.111×) | 894.25 → 807.37 (1.108×) | 1967.70 → 1827.08 (1.077×) |
| 512 · Q4_0 V · L2 | 123.42 → 124.17 (0.994×) | 466.71 → 420.46 (1.110×) | 895.83 → 809.16 (1.107×) | 1968.20 → 1822.08 (1.080×) |
| 512 · Q8_0 V · DRAM | 8149.40 → 8163.02 (0.998×) | 30442.81 → 27594.60 (1.103×) | 57773.33 → 52679.13 (1.097×) | 126809.51 → 118410.11 (1.071×) |
| 512 · Q4_0 V · DRAM | 8138.44 → 8161.19 (0.997×) | 30290.93 → 27671.02 (1.095×) | 57823.54 → 52832.26 (1.094×) | 126978.84 → 118374.61 (1.073×) |
| 5548 · Q8_0 V · L2 | 1344.87 → 1347.83 (0.998×) | 4943.28 → 4442.86 (1.113×) | 10893.98 → 10201.23 (1.068×) | 23060.70 → 21670.37 (1.064×) |
| 5548 · Q4_0 V · L2 | 1369.33 → 1357.25 (1.009×) | 5050.15 → 4574.57 (1.104×) | 10453.60 → 9544.15 (1.095×) | 23955.40 → 22402.24 (1.069×) |
| 5548 · Q8_0 V · DRAM | 10992.39 → 11023.85 (0.997×) | 43360.65 → 39799.83 (1.089×) | 88192.76 → 79564.78 (1.108×) | 199751.30 → 181879.42 (1.098×) |
| 5548 · Q4_0 V · DRAM | 11048.31 → 11072.77 (0.998×) | 40680.91 → 37665.21 (1.080×) | 83043.31 → 75883.95 (1.094×) | 191719.57 → 179084.51 (1.071×) |

M=1 times the original single-query GQA block loop for both KV heads,
including query normalization and the partial last bucket. It omits the
final merge. A separate packed-query trial at 5548 gave 0.990× for Q4_0
V and 1.001× for Q8_0 V. Single-query decode stays on the original path.

M=4, 8 and 16 time the full verify union with 16 query heads, two KV
heads, dimension 256, dense shared positions and scale 1/16. This
includes normalization, union construction, attention and final merge.
L2 uses a single KV buffer. DRAM rotates 64 buffers at 512 positions
and eight at 5548, at least 26 MiB of KV data per sweep.

The mask walk in `fg_w8_qk` loads each key block once and visits only
selected queries. It keeps the FP16 multiply and three FMAs, widens the
halves, and preserves the FP32 pairwise reduction and scale order.
Full 256-position lanes reuse the Wave 6 softmax. Transposing the existing
weight scratch makes 16-position stripes contiguous for `fg_w8_pv`.
Each V stripe expands once across all active queries. The scalar mask
checks remain for incomplete stripes. The ascending online bucket merge
is unchanged. Larger unions retain the prior arithmetic.

## Linear Gated DeltaNet

| Working set | M=1 | M=4 | M=8 | M=16 |
|---|---:|---:|---:|---:|
| 8 heads · L2 | 18.75 → 18.46 (1.016×) | 63.38 → 63.21 (1.003×) | 126.83 → 126.46 (1.003×) | 246.50 → 246.50 (1.000×) |
| 512 heads · DRAM | 1894.45 → 1803.70 (1.050×) | 4960.86 → 4005.12 (1.239×) | 9181.31 → 8051.61 (1.140×) | 16843.25 → 15638.72 (1.077×) |

A head has 128 × 128 FP32 state values. The two sweeps read 512 KiB
and 32 MiB of state respectively and write the same amount. M counts
recurrent steps. Context length does not affect this operation.
The reference uses Wave 3 four-row slabs. A forced fused trial on
eight heads gave 0.911×, 0.993×, 0.995× and 0.990× at M=1, 4, 8
and 16. The table shows the final dispatch, with the original kernel
retained for the small bank and M=1.

The new two-row pass consumes the rounded update in registers for the
query readout and the next decay and key dot. A 1 KiB private slab
holds decayed values until the delta reduction completes. Only the last
step stores the state bank. The graph uses the assembly for non-fresh
linear verification with separate banks at least 32 MiB each, aligned
output, width 128 and M=4, 8 or 16. Bank size is a proxy for cache
pressure. Pending seeds, tree branches, snapshots and replay keep their
existing paths. The rounded delta journal is still written when requested.

## Routed expert down projection

| Working set | M=1 | M=2 | M=4 | M=8 | M=16 |
|---|---:|---:|---:|---:|---:|
| Q4_K · L2 | 21.04 → 18.62 (1.130×) | 42.00 → 27.33 (1.537×) | 83.96 → 45.87 (1.830×) | 169.17 → 80.62 (2.098×) | 336.87 → 152.25 (2.213×) |
| Q6_K · L2 | 44.08 → 28.42 (1.551×) | 88.21 → 36.79 (2.397×) | 176.33 → 50.54 (3.489×) | 352.71 → 77.62 (4.544×) | 706.46 → 133.58 (5.289×) |
| Q4_K · DRAM | 1360.96 → 1212.00 (1.123×) | 2722.62 → 1759.87 (1.547×) | 5405.70 → 2962.37 (1.825×) | 10812.02 → 5136.15 (2.105×) | 21695.58 → 9950.19 (2.180×) |
| Q6_K · DRAM | 2841.53 → 1861.79 (1.526×) | 5681.82 → 2440.16 (2.328×) | 11340.27 → 3300.08 (3.436×) | 22703.82 → 5047.61 (4.498×) | 45477.77 → 8660.85 (5.251×) |

Each panel is 2048 outputs × 512 inputs. L2 uses one panel. DRAM
streams 64 panels (36 MiB Q4_K or 52.5 MiB Q6_K). M means **routes
to the same expert on one worker**. Actual routing can produce many
singletons. Timings include batching the down pointers and projecting
already quantized Q8_K activations. Gate/up, SwiGLU, routing, activation
quantization, I/O and the weighted reduction are excluded.

The resident graph previously called ggml separately for every route.
It now batches at most 16 local routes, sharing a panel only on pointer
equality and writing to each original destination. The maximum activation
buffer is 9344 bytes per worker. The streamed Rust expert path already
used the wide kernels. Only the new GCC two-lane Q4_K specialization
changes that kernel dispatch. An isolated comparison against the previous
wide path measured 30.53 → 27.31 µs per hot panel and 30.57 → 27.48 µs
per streamed panel (256 projections per timing). The leaf computes
eight rows × two tokens with SMMLA, ordered low/high scale FMAs and
GCC's separate minimum multiply and subtract. Clang keeps its existing
correction. All other widths and Q6_K use existing lane kernels.
No GGUF or sidecar format changed.

## Reproduction and strict checks

On air with the production ggml cache installed and the base commit
available locally, run `tools/wave8/run.sh 7`. Append `--check` to skip
the timing sweeps. The script extracts the
base functions, builds the current kernels with assembly enabled and
runs the differential cases with the graph switch off and on. The
script uses a fixed seed, byte comparisons, lane counts 1 through 16,
misaligned KV bases, offset float buffers, zero query blocks, sparse
selectors including empty lanes, mixed expert IDs, and bucket edges
1, 15, 16, 17, 255, 256 and 257. Timed cases also check bit parity
before measurement. GDN compares final state, readout and journal
deltas. The untimed resident MoE callback check compares single-route and
batched dispatch with 48 routes, padded output strides and worker counts
1, 2, 5 and 8. Both branches use the same kernels-sys SwiGLU.
The Rust lane test adds the exact 2048 × 512 geometry, and
the graph slab test forces both sides of the bank-size threshold.

Use `OXE_ASM_KERNELS=off cargo test --locked -p qwen4exp -p kernels-sys --lib`
for a separate build without assembly. The harness's runtime switch
alone does not rebuild the underlying ggml or lane kernels.
