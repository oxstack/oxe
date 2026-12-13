# ARM64 Wave 5 on air

Linux AArch64, Apple M2, CPU 7, 2026-12-13. Base commit
`43d185515f2f7836a6132a0bb42ad2b9d83399e5`. GCC 16.1.1, Rust 1.99.1,
release build with the repository's Oryon target flags. Live Snapdragon
X Elite 12c and X Plus 8c validation is pending.

The largest staging win was 2.673× for three residual lanes. The archive
kernel won on structured bit planes and on matrices with seven of eight
rows bytewise zero. Dense archive GEMV still trails resident native GEMV.
These are single-core synthetic measurements. No end-to-end token rate,
power reduction or measured DRAM traffic follows from them.

## Method and correctness

The test alternates baseline and candidate order for nine pairs, reporting
the median time per call in ns for each arm and baseline divided by candidate.
Each sample runs 500 calls, or three whole sweeps for the 32,768-row matrices.
Compilation, archive authentication, model loading, repacking and Q8_K
activation construction are outside the GEMV timer. The tests compare bytes
or float bits before timing. The workspace suite was also running on air.

In the enabled build every compared output matched at 0 ULP. The enabled
and assembly-off builds produced identical 3,296,000-byte reference
snapshots with SHA-256
`eb64e2cf7fd47b6c7eab78cafd5e22b0890998f248050405d18bcc8453d5cc1a`.
The separate engine test compared all lane logits and hidden vectors with
traced single steps and checked KV, history and recurrent state after commit
for T=1 through 8 on a two-worker dense model and one- and three-worker MoE
models. It uses synthetic GGUFs.

```sh
scratch=$(mktemp -d)
OXE_ASM_KERNELS=off CARGO_TARGET_DIR="$scratch/target" WAVE5_SNAPSHOT="$scratch/off" \
  cargo test --locked --release -p kernels-sys --test wave5 cross_build -- --ignored --nocapture
WAVE5_SNAPSHOT="$scratch/on" taskset -c 7 cargo test --locked --release \
  -p kernels-sys --test wave5 -- --include-ignored --nocapture --test-threads=1
cmp "$scratch/off" "$scratch/on"
sha256sum "$scratch/on"
cargo test --locked --release -p model wave5_dense_and_moe_match_traced_steps
```

## Residual, normalization and projection staging

Each lane keeps the reference ordered f64 sum of separately rounded f32
squares. Up to four folds run concurrently. Dense post-attention workers
add the published mixer projection into private residuals while reducing.
Attention input skips the addition. Both issue PRFM hints for the upcoming
weights. The microbenchmark uses hot hint addresses and measures staging
only. The baseline adds separately when applicable, uses Wave 4 for full
groups of four and uses the existing single-lane RMS-to-Q8_K path for tails.

| Width | T | QKV baseline → Wave 5 ns | Gain | Residual baseline → Wave 5 ns | Gain |
|---:|---:|---:|---:|---:|---:|
| 256 | 1 | 293.0 → 290.2 | 1.010× | 306.3 → 291.8 | 1.050× |
| 512 | 1 | 579.1 → 551.9 | 1.049× | 608.4 → 553.8 | 1.099× |
| 2048 | 1 | 2308.4 → 2127.7 | 1.085× | 2426.2 → 2133.0 | 1.137× |
| 2048 | 2 | 4634.7 → 2420.7 | 1.915× | 4860.9 → 2428.9 | 2.001× |
| 2048 | 3 | 6933.0 → 2715.5 | 2.553× | 7295.9 → 2729.9 | 2.673× |
| 2048 | 4 | 3797.2 → 3042.8 | 1.248× | 4245.9 → 3057.8 | 1.389× |
| 2048 | 5 | 6078.8 → 5156.6 | 1.179× | 6637.9 → 5177.6 | 1.282× |
| 2048 | 6 | 8384.3 → 5451.0 | 1.538× | 9190.8 → 5560.0 | 1.653× |
| 2048 | 7 | 10721.9 → 5742.8 | 1.867× | 11766.1 → 5801.1 | 2.028× |
| 2048 | 8 | 7630.0 → 6068.3 | 1.257× | 9306.7 → 6149.1 | 1.514× |

The 256-wide QKV difference is within timing noise. Tracing, unsupported
weight types, optional float consumers and wider batches retain existing
paths. Normalization and SwiGLU each reuse one worker-local 1 KiB tile.
Q8_K needs the signed maximum of 256 floats before emitting codes. The
entire NEON register file holds 512 bytes. The assembly leaves use no
stack spills, but the tile is explicit memory and L1 residency is not
guaranteed.

## Expert staging and recurrence

The gate leaf evaluates the engine's existing SiLU(gate) × up exactly.
It tests exceptional exponential ranges once per block, replays exceptional
blocks with Wave 4, and extracts sixteen quantized bytes with TBL. The
worker publishes only Q8_K for complete routed blocks and for shared experts
whose rows divide into whole blocks across the active team. The existing
split-block schedule still materializes floats where workers share a block.
The expert sweep follows the engine's routing schedule, one local span per
call. It does not aggregate every expert into one register-only call.

| Width | Wave 4 → Wave 5 ns | Gain | Separate SwiGLU + quantize → Wave 5 ns | Gain |
|---:|---:|---:|---:|---:|
| 256 | 140.6 → 136.3 | 1.031× | 152.8 → 136.3 | 1.120× |
| 512 | 280.9 → 272.2 | 1.032× | 315.2 → 272.2 | 1.158× |
| 2048 | 1126.5 → 1090.8 | 1.033× | 1293.1 → 1088.1 | 1.188× |

A scratch-free AArch64 trial reduced the signed extrema over 256 SwiGLU
outputs, then recomputed SwiGLU from gate and up inputs while packing.
It matched all 292 bytes of each of 1,024 synthetic sine/cosine blocks on
CPU 7. This trial covered ordinary finite inputs only and omitted signed-tie
and exceptional-scale handling. Even with those checks omitted, the median
of nine samples of 40,000 calls was 223.7 ns versus 141.2 ns for the
worker-local tile measured first in each pair. The trial was discarded.
Recomputing the nonlinear activation cost more than rereading the tile.

For four-tap GDN, the channel loop shifts history, convolves, evaluates
SiLU and folds Q/K squares before the two L2 multiplications. The C++
head driver reuses the x4 assembly state tile with register-only deltas
and calls the gated RMS leaf in place. Decay and rank-one update still
need two state traversals. Later V heads reuse normalized Q/K. The
baseline runs separate conv, SiLU, copy and L2 followed by the existing x4
step and Wave 4 gate. Timings include one fresh Q/K pair and one V head.
Parity also covers previous-slot and in-place state, shared Q/K, eight
successive steps and widths 16, 64, 128 and 256.

| Width | Baseline → Wave 5 ns | Gain |
|---:|---:|---:|
| 64 | 1538.3 → 824.7 | 1.865× |
| 128 | 3922.2 → 2376.3 | 1.651× |

A separate experiment kept a 64-wide state row in 16 registers through
decay and rank-one update. With aligned state the full step took 922.3
and 933.6 ns versus 827.0 and 826.8 ns for the x4 path in paired runs.
The isolated state loop was faster for unaligned destinations. The full
step did not establish a win there, so the experiment was removed.

## Streaming OXE2 v1

The test compiles and reopens real v1 archives from deterministic synthetic
GGUF matrices. The comparison uses the existing interleaved
`gemv_1lane_raw` on the same source weights and activation bytes. K=2048
throughout. Each large sweep covers 32 chunks and 36 MiB of native Q4_K or
52.5 MiB of Q6_K. Timings exclude the archive directory walk.

`wave5::stream_gemv` reads compressed runs or dense tiles and feeds NEON
SDOT without reconstructing the weight matrix. A split run can retain one
partial tile per plane. Q4_K preserves eight ordered FMAs and the separately
rounded minimum correction. Q6_K preserves integer accumulation followed by
separate multiply and add. Semantic silence alone cannot justify dropping a
Q4_K affine correction. Only certified all-zero cold bytes with finite
activation scales permit skipping whole rows.

`wave5::gemv` is the selective entry point for callers with a native
fallback. It requires at least 64 rows and a raw index. Chunks with at
least seven eighths of their rows in zero-run cold storage qualify. Two
additional cases at K=2048 qualify when cold storage is empty.

- Q4_K has the same single live 32-bit word in each low tile. The reader
  verifies the run boundaries and word masks before direct loads. Each SDOT
  lane completes one group. The kernel gathers the corresponding activation
  words once per block for up to 64 rows.
- Q6_K has a dense low plane and an all-zero run-encoded high plane.
  The kernel interleaves activation halves, hoists the zero-point correction
  out of the row loop and prefetches the next batch of 16 rows. The explicit
  streaming API can also merge dense high bits with TBL and shifts.

A false result asks the caller to use native weights. The ordinary GGUF
loader continues to use its resident path. The archive interface operates
on validated chunks and does not add an archive model loader. Additional
parity cases cover four live-word positions, signed scales, partial batches
and K=256, 768, 2048 and 2304.

| Pattern | Rows | Q4_K native → stream ns | Gain | Q6_K native → stream ns | Gain |
|---|---:|---:|---:|---:|---:|
| 0 random codes and scales | 64 | 2273.3 → 5607.4 | 0.405× | 3517.8 → 11439.4 | 0.308× |
| 1 structured planes | 64 | 2292.3 → 2032.6 | 1.128× | 3517.9 → 2785.0 | 1.263× |
| 2 mixed cold groups and row | 64 | 2335.4 → 8437.4 | 0.277× | 3488.2 → 24684.7 | 0.141× |
| 3 seven zero rows per eight | 64 | 2311.1 → 682.6 | 3.386× | 3433.5 → 1094.6 | 3.137× |
| 4 dense active groups | 64 | 2304.3 → 4727.3 | 0.487× | 3452.8 → 3996.4 | 0.864× |
| 1 structured planes | 32768 | 1199654.3 → 1120668.3 | 1.070× | 1827488.7 → 1459071.3 | 1.253× |
| 3 seven zero rows per eight | 32768 | 1189557.0 → 342528.0 | 3.473× | 1820794.0 → 554181.3 | 3.286× |
| 4 dense active groups | 32768 | 1176126.3 → 2391267.0 | 0.492× | 1832933.0 → 2202669.7 | 0.832× |

Pattern 1 retains the first four bytes of each 16-byte Q4 code vector
or zeros the Q6 high plane. Patterns 1 and 3 selected streaming automatically.
The measured speedup depends on that sparsity. The other rows force the
streaming leaf to expose the cost of decoding the existing row-major layout.

## Repository checks on air

On `ee586ba`, the workspace command `cargo test --locked --workspace --exclude qwen4exp`
reported 1,315 passed, 83 ignored and zero failures. The eleven Wave 5
cases were also run together in release mode with ignored cases enabled.
Formatting, the environment documentation test and the SDK tree scan passed.

The requested `cargo clippy --locked --workspace --exclude qwen4exp --all-targets -- -D warnings`
stopped in the unchanged `oxn` library with 99 errors on Rust 1.99.1,
including two deprecated atomic calls in `shared_memory.rs`. The separate
Clippy run for gguf, kernels-sys and model completed with warnings. The
workspace warning gate remains open.
