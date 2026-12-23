# Qwen4 Metal verification on Apple M4 Pro

The single-buffer serial experiment improved cold edits and regressed prose and
code. All new schedules and attention tiling remain opt-in.

## Live strict ABBA

Apple M4 Pro, 48 GiB, Qwen4-35B-A3B UD-Q4_K_S, 18.06 GiB R4 sidecar,
256 resident expert slots per layer, context 21,504. One request at a time,
native MTP depth three, reasoning off, repeat penalty one, no idle reprefill.
Each process started with fresh caches. Only the warm edit reused KV, covering
all 985 prompt tokens. The file cache was warm. A used e13ca913, B used
`OXE_METAL_STEP_TILES=auto` and `OXE_METAL_STEP_SCHEDULE=serial` together.
The trial preceded the startup validator change for host profiling, the
dispatch counter and an optional early-head replay fix. Early head was off.

| Workload | Input / output | A1 tok/s | B1 | B2 | A2 | Mean paired change |
|---|---:|---:|---:|---:|---:|---:|
| Prose | 44 / 128 | 65.94 | 63.91 | 63.83 | 66.01 | −3.19% |
| Code | 53 / 160 | 79.92 | 77.54 | 76.30 | 79.42 | −3.45% |
| Cold edit | 985 / 192 | 121.26 | 132.11 | 132.77 | 129.04 | +5.91% |
| Warm edit | 985 / 192 | 153.02 | 153.30 | 153.00 | 152.64 | +0.21% |
| Sample, T=0.6, seed 42 | 44 / 48 | 77.57 | 75.36 | 79.62 | 75.33 | +1.42% |

Each run matched all 672 greedy token IDs and SHA-256 receipts over position,
token and FP32 target score bits. Both edits had identical receipts.
The sample matched all 48 token IDs. Sampling did not request a receipt.
The two adjacent comparisons per workload are insufficient for a default change.

## Attention-only ABBA

A separate block compared e13ca913 to the rebuilt trial with only
`OXE_METAL_STEP_TILES=auto` enabled. The concurrent split schedule was
unchanged. The same input, token and receipt checks passed. The sampled
workload lost the first pair by 1.05% and gained 1.15% in the second.
Its paired mean is close to zero, so automatic tiling stays opt-in.

| Workload | A1 tok/s | B1 | B2 | A2 | Mean paired change |
|---|---:|---:|---:|---:|---:|
| Prose | 65.25 | 66.68 | 67.00 | 65.87 | +1.95% |
| Code | 79.63 | 81.13 | 81.27 | 79.63 | +1.98% |
| Cold edit | 123.33 | 132.65 | 130.09 | 116.29 | +9.71% |
| Warm edit | 153.60 | 156.06 | 153.91 | 152.71 | +1.19% |
| Sample | 79.11 | 78.29 | 73.15 | 72.32 | +0.05% |

## Scheduling

The concurrent path already groups QKV and Z, convolution and gates,
attention and index projections, router and shared gate/up, and shared down
and routed gate/up. Q8 shared SwiGLU and hyperconnection projections already
include their elementwise operations. Attention tiling at four or more rows
parallelizes key fragments and value channels and folds gating into writeback.

The fused path combines eight routed results and the shared result once per
token in 8 KiB of threadgroup memory. Four SIMD groups update the residuals
and compute the next stream norms in the original reduction order. This
eliminates 39 dispatches and 39 dependent transitions at M=4. Layer zero
retains the intervening PLE update. The one-row Q5 down path retains its
existing residual fusion.

Serial Metal dispatch implicitly orders adjacent dispatches. Zero explicit
buffer barriers does not mean zero dependencies. The single-buffer modes
encode all 40 layers and the normal head before committing, at the cost of
losing host encoding overlap with the prefix. Asynchronous state advance
after acceptance and optional early head replay are separate work. The normal
greedy readback uses three 32-bit values per row (winner ID, winning score,
watched score), or 48 logical bytes at M=4. Hidden states, optional full
logits and cache-line traffic are outside this count.

## Production timing

For the fixed-width probes both arms used the instrumented build, A with
the baseline schedule and B with serial dispatch and automatic tiles.
M=1 disabled speculation. M=4 capped native drafts at three and retained
only four-row steps. These are live-step medians per process on 128-token
prose, with 126 samples per M=1 run and 27–28 per M=4 run. The tok/s column
includes all generated tokens, including narrower steps.

| M | Arm | CBs | Barriers | Dispatches | Encode ms | PLE ms | Commit ms | GPU ms | Sync ms | Wall ms | GB/s | tok/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | A1 | 2 | 621 | 875 | 0.470 | 0.184 | 0.012 | 19.154 | 19.129 | 19.831 | 157.8 | 33.12 |
| 1 | B1 | 1 | 0 | 875 | 0.241 | 0.001 | 0.007 | 19.954 | 20.673 | 20.964 | 151.5 | 33.30 |
| 1 | B2 | 1 | 0 | 875 | 0.276 | 0.005 | 0.007 | 19.738 | 20.517 | 20.846 | 153.1 | 23.88 |
| 1 | A2 | 2 | 621 | 875 | 0.502 | 0.179 | 0.014 | 18.994 | 18.946 | 19.668 | 159.1 | 32.73 |
| 4 | A1 | 2 | 691 | 945 | 0.512 | 0.207 | 0.013 | 28.320 | 27.960 | 28.692 | 138.6 | 65.73 |
| 4 | B1 | 1 | 0 | 906 | 0.281 | 0.003 | 0.007 | 29.167 | 29.857 | 30.155 | 133.8 | 64.84 |
| 4 | B2 | 1 | 0 | 906 | 0.283 | 0.003 | 0.007 | 28.967 | 29.636 | 29.947 | 134.2 | 64.53 |
| 4 | A2 | 2 | 691 | 945 | 0.558 | 0.208 | 0.015 | 28.381 | 28.189 | 28.947 | 138.2 | 64.27 |

Sync covers the host interval after the final commit and overlaps GPU work.
GB/s estimates mapped dense weights plus allocated slot bytes per expert
tile divided by the GPU span. It excludes KV and activation traffic.
Completing an index pool adds 30 dispatches to M=1 and 30 explicit barriers
to A. All process results are included. Both widths matched the same prose
token IDs. Target score receipts matched within each width and differed
between widths in both schedules.

The schema 3 plan detected SME2, eight performance cores and twelve logical
cores. CPU reads reached 251.5 GB/s and Metal copies reached 224.4 GB/s.

## Verification scope

The shader test compared both fused outputs byte for byte with separate
expert post and stream norm dispatches. The shader suite reported zero
leaks at exit. A separate 128-token server teardown check reported no
Metal buffer leaks. The system leak tool returned nonzero for 248,341
allocations (30,667,200 bytes) rooted in tokenizer tables and an OpenMP
cycle. That check does not establish a leak-free server.

## Reproduction

Build both release servers with Rust 1.100.1, the pinned production archives,
`CARGO_PROFILE_RELEASE_LTO=off` and `CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8`.
Run from the repository root with the v0.5.18 fixture tag available.

```sh
cargo build --locked --release -p server --bin oxe-server --features flash
for width in 0 1 4
do
    python3 tools/lab/m4-night/step_schedule.py "$BASE" "$TRIAL" "$MODEL" "$OUT" --width "$width"
done
python3 tools/lab/m4-night/step_schedule.py "$BASE" "$TRIAL" "$MODEL" "$OUT/auto" --schedule default
```
