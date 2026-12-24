# V011-SILICON-APPLE-2 on Apple M4 Pro

Apple M4 Pro, 48 GiB unified memory. Development measurements only.
The control is main at `c2e65386` with the request-local projection
and DFlash2 capture changes from `cba2f5e5` and `a2470e34`.
The follow-up `0a782816` contains documentation only. Release builds used
`CARGO_INCREMENTAL=0`, `CARGO_PROFILE_RELEASE_LTO=off` and
`CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8`. Each timing table uses fresh
processes in A1, B1, B2, A2 order. Change is 100 × ((B1 + B2) /
(A1 + A2) − 1). Some trials overlapped builds. Small changes with
overlapping ranges are inconclusive.

The retained image tile reduced strict Klein forward time by 34.66%
and resident VAE time by 18.40% on synthetic 1024² fixtures. The
relaxed Klein forward improved by 36.31%. Both new LLM kernel
experiments and their variants were dropped after workload regressions.

## MiniCPM5 strict profile

MiniCPM5-15B-A2.5B Q4_K_M, F16 KV, 4,352 context, eight workers.
The control verified IDs 731 × (1 through M) repeatedly at position
zero. With `OXE_METAL_RESIDENT_PROFILE=decode`, GPU counter boundaries
serialize stages. Times below are mean milliseconds after warmup, eight
calls per width except 64 at width eight. The GPU span includes gaps
between samples and other work. These are diagnostic timings.

| M | GPU | QKV + gate | Attention | Out | Dense | Shared | Routed | Head |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 11.78 | 2.18 | 0.41 | 1.00 | 0.21 | 0.80 | 5.57 | 0.93 |
| 2 | 17.53 | 3.56 | 0.49 | 1.14 | 0.24 | 0.80 | 9.43 | 0.97 |
| 3 | 20.77 | 3.92 | 0.49 | 1.27 | 0.27 | 0.80 | 11.86 | 1.24 |
| 4 | 24.35 | 4.47 | 0.50 | 1.45 | 0.31 | 0.80 | 14.42 | 1.52 |
| 5 | 28.15 | 5.31 | 0.53 | 1.65 | 0.38 | 0.80 | 16.78 | 1.80 |
| 6 | 32.98 | 6.72 | 0.54 | 1.93 | 0.47 | 0.81 | 19.12 | 2.24 |
| 7 | 35.84 | 7.13 | 0.55 | 2.17 | 0.49 | 0.80 | 20.89 | 2.86 |
| 8 | 38.42 | 7.01 | 0.54 | 2.44 | 0.50 | 0.80 | 22.96 | 3.26 |

At eight rows, routed work accounts for 59.8% of the GPU span. QKV
and gate account for another 18.2%. The current pair kernel already
computes gate, up and SwiGLU together. Attention accounts for 1.4%.

## Relaxed MiniCPM5 expert experiment

The earlier mixed-panel prototype could assign a token to different
arithmetic on successive verifies. Atomic rank chooses its panel. With
nine hits, eight slots take matrix arithmetic and the ninth takes SIMT.
An expert occurs at most once per row. Restricting the experiment to
six through eight rows puts every occurrence in the same panel, so
permutation only changes the matrix column. The experiment uses half
operands, FP32 accumulation and FP32 SwiGLU at five or more hits. It
leaves strict execution, prefill and wider requests on the prior paths.
There was no evidence establishing FP16 overflow as the cause.

The first screen ran 64 timed calls at width eight and 12 at width
16 after warmup. Width 16 is an unchanged control. The first two
processes overlapped during other portions of the test, so these
numbers are exploratory. Both modes matched 124 of 136 strict winners
in both arms. Maximum full-vocabulary KL from strict rose from
0.010245 to 0.016956. This short test cannot establish general quality.

The DSpark driver used Metal draft and target, adaptive trees and SAM
off. The five prompts were generated Rust (128 and 256 IDs), duplicate
search (32), prose (18) and a 32-ID edit after restoring 512 IDs.
Throughput includes the complete block crossing 64 generated IDs and
excludes prefill. Strict comparisons use the first 64 IDs.

Repeated verification, ms

| Case | A1 | B1 | B2 | A2 | Mean change |
|---|---:|---:|---:|---:|---:|
| Fast 8 | 34.879 | 33.240 | 32.684 | 34.205 | -4.57% |
| Fast 16 | 57.626 | 57.694 | 56.998 | 56.856 | +0.18% |
| Turbo 8 | 35.261 | 33.402 | 32.738 | 34.202 | -4.78% |
| Turbo 16 | 64.071 | 57.725 | 56.869 | 56.950 | -5.31% |

DSpark fast, tok/s

| Case | A1 | B1 | B2 | A2 | Mean change |
|---|---:|---:|---:|---:|---:|
| Rust 128 | 95.770 | 95.630 | 95.610 | 95.400 | +0.04% |
| Rust 256 | 97.740 | 93.230 | 98.740 | 93.450 | +0.41% |
| Duplicate | 79.350 | 90.840 | 88.950 | 89.760 | +6.32% |
| Prose | 71.920 | 72.190 | 71.910 | 71.020 | +0.81% |
| Restored edit | 68.890 | 69.760 | 67.910 | 68.280 | +0.36% |

DSpark turbo, tok/s

| Case | A1 | B1 | B2 | A2 | Mean change |
|---|---:|---:|---:|---:|---:|
| Rust 128 | 92.280 | 94.550 | 95.140 | 94.930 | +1.32% |
| Rust 256 | 98.540 | 99.200 | 89.580 | 97.910 | -3.90% |
| Duplicate | 90.130 | 91.630 | 92.000 | 90.670 | +1.57% |
| Prose | 72.270 | 69.050 | 71.060 | 72.360 | -3.13% |
| Restored edit | 67.550 | 71.050 | 69.470 | 67.410 | +4.12% |

Reject this policy. Turbo lost 3.90% on the longer Rust prefix and
3.13% on prose. The first prototype also needed more slot storage for
the theoretical case of 128 distinct experts and one shared panel.
Both candidate runs completed 16/16 strict widths with bitwise logits,
taps and state. The separate strict tree check matched plain Metal on
320/320 IDs with 16, 15, 21, 39 and 31 draft rounds respectively.

### Width-eight-only follow-up

The second candidate reserved 1,032 slot words even when the session
started in strict mode. Its separate routing specialization selected
eight-slot panels only at exactly eight relaxed rows. Each process
finished before the next started. The extended replay also tested 64
calls at widths six and seven and checked the return to SIMT at nine.
Both modes returned the same winners over repeated verifies. The
maximum KL remained 0.016956. All 16 strict widths and 320/320 strict
DSpark IDs matched. Live Metal growth was 0 B over 64 width-eight calls
in strict, fast and turbo.


Repeated verification, ms

| Case | A1 | B1 | B2 | A2 | Mean change |
|---|---:|---:|---:|---:|---:|
| Fast 8 | 35.033 | 33.265 | 33.255 | 34.931 | -4.92% |
| Fast 16 | 62.958 | 57.386 | 59.649 | 57.734 | -3.03% |
| Turbo 8 | 35.706 | 33.081 | 33.130 | 34.953 | -6.30% |
| Turbo 16 | 62.359 | 57.576 | 57.102 | 57.399 | -4.24% |

DSpark fast, tok/s

| Case | A1 | B1 | B2 | A2 | Mean change |
|---|---:|---:|---:|---:|---:|
| Rust 128 | 93.160 | 96.040 | 95.140 | 96.260 | +0.93% |
| Rust 256 | 96.190 | 97.720 | 91.890 | 97.940 | -2.33% |
| Duplicate | 88.680 | 88.670 | 89.940 | 86.790 | +1.79% |
| Prose | 70.160 | 70.330 | 70.700 | 71.200 | -0.23% |
| Restored edit | 68.650 | 69.120 | 67.940 | 68.680 | -0.20% |

DSpark turbo, tok/s

| Case | A1 | B1 | B2 | A2 | Mean change |
|---|---:|---:|---:|---:|---:|
| Rust 128 | 94.890 | 94.130 | 96.200 | 94.660 | +0.41% |
| Rust 256 | 96.730 | 99.110 | 98.290 | 97.070 | +1.86% |
| Duplicate | 89.750 | 90.280 | 89.960 | 88.960 | +0.86% |
| Prose | 69.910 | 70.770 | 70.220 | 70.180 | +0.64% |
| Restored edit | 70.810 | 72.480 | 68.870 | 71.240 | -0.49% |

Reject the width-eight change too. It cut the isolated verify time,
but fast Rust 256 and turbo restored edits regressed. The width-16
control also moved substantially, illustrating timing noise. Neither
experimental expert kernel ships. The longer replay remains available
in the MiniCPM5 example.

The retained implementation, with the experimental experts removed,
passed the same 16/16 strict width and 320/320 DSpark checks. Strict
width eight took 38.884 ms in the extended replay and live allocation
growth was 0 B after 64 calls in each mode. This is a single timing.

## Nanbeige4.3-3B Q6_K

The cached pack predates the build flag identity change in
`2d95c981`. The current loader correctly declined to use it. Repacking
3.6 GiB would violate the free space reserve. A temporary release build
at `2dbdcb48` read the existing pack with its original identity.
This is a historical diagnostic only. With token IDs 1 through 128
and `OXE_METAL_RESIDENT_PROFILE=1`, the resident prefill recorded
311.406 ms across 264 panel6 calls, 27.970 ms across 44 panel8
calls and 5.422 ms across 44 flash attention calls. The 64 subsequent
CPU versus Metal comparisons had 64 matching winners, mean KL 0.004274
and different logit hashes. This does not establish strict parity or a
speedup. No Nanbeige change is proposed.

## Klein 4B and resident VAE at 1024²

The available image inputs are deterministic synthetic fixtures.
Each process loads the full five double and twenty single blocks,
warms once, then times one forward with 4,096 image and 512 text
tokens. It drops that model before warming and measuring the resident
decoder separately on its own fixture. Times exclude loading, text
encoding, PNG export and file I/O. The VAE result is independent of
the DiT output. These are single forwards, not a complete sampler run.

The first trial replaced four SIMD groups computing 16 × 16 outputs
each with one group computing 32 × 32. Per eight K elements the group
loads eight fragments instead of sixteen across the old four groups.
Each accumulator still sees the same FP32 products in the same order.
The embedding tail correction stays on its original schedule.

Image, seconds

| Case | A1 | B1 | B2 | A2 | Mean change |
|---|---:|---:|---:|---:|---:|
| Klein | 13.374 | 7.721 | 8.390 | 12.085 | -36.71% |
| VAE | 2.054 | 1.638 | 1.637 | 1.999 | -19.20% |

The final implementation shares the tile between the transposed
Klein projection and the non-transposed Winograd product. The repeat
below uses the same driver with no concurrent build.

Image, seconds

| Case | A1 | B1 | B2 | A2 | Mean change |
|---|---:|---:|---:|---:|---:|
| Klein | 11.816 | 7.717 | 7.719 | 11.808 | -34.66% |
| VAE | 1.978 | 1.607 | 1.610 | 1.964 | -18.40% |

Every warmup and measured output had the same SHA-256 over the
little-endian FP32 bytes in each arm of both comparisons.

| Output | SHA-256 |
|---|---|
| Klein velocity | `8ab1428440df660a32cd9aa872688b864c0f1df6e01a55db066c244c07b544f8` |
| VAE RGB | `091255b3b6cc511d298978bb8783d5fdc44bb6754fbb6d3a9f7e28674d77cc77` |

The permanent `resident_tile_replay` test reproduced both hashes.
All 64 Klein forwards and 64 VAE decodes matched their respective
warmups bit for bit. The live Metal counter differed by 0 B at all
128 synchronous boundaries. This measures net growth, not peak
scratch use. Some replay cycles overlapped compilation and are
excluded from the timing table.

### Relaxed Klein

Fast and turbo use the same relaxed projection pipeline. An independent
ABBA selected fast with the same full fixture, warmup and one timed
forward per process. Both builds omitted release debug information.
All four FP32 output digests were
`64e79f27ea03894337ba58c967127d4780e404bf8aff0e97c0963a228e18c309`.
A separate run repeated the fast forward 64 times after warmup.
Every digest matched and the allocation counter showed 0 B growth.
The 6 s objective remains unmet. These runs reuse no temporal features.

| Case | A1 | B1 | B2 | A2 | Mean change |
|---|---:|---:|---:|---:|---:|
| Relaxed forward, s | 12.09532 | 7.76910 | 7.74746 | 12.26584 | -36.31% |

## Qwen4-35B-A3B UD-Q4_K_S

Two-shard target with all 256 experts per layer resident, BF16 DFlash2
companion, depth five, eight workers and 5,120 context. Each arm runs
speculative then plain Metal. The inputs are prose (15 IDs), code (21),
a cold edit (730), an edit (730) restoring a 512-ID snapshot after
processing a discarded suffix, and repeated Rust (4,096). Timing begins
after the initial prefill winner and counts all subsequent IDs through
the block reaching 64. Compare the first 64 IDs per prompt, including
the initial winner. Each process checks 64 additional speculative
cycles before opening the plain engine.

The first trial toggled `OXE_METAL_MOE_TILES` from 0 to 1. Each
of the four runs matched 320/320 IDs and had 0 B net growth. Reject
default enablement because the 4K speculative and several plain rows
regressed. The first prose control was unusually slow.

Qwen4, tok/s

| Case | A1 | B1 | B2 | A2 | Mean change |
|---|---:|---:|---:|---:|---:|
| DFlash2 Prose | 33.631 | 42.539 | 45.699 | 45.062 | +12.13% |
| DFlash2 Code | 80.465 | 82.096 | 81.566 | 80.456 | +1.70% |
| DFlash2 Cold edit | 104.620 | 106.352 | 108.219 | 106.948 | +1.42% |
| DFlash2 Restored edit | 76.682 | 76.642 | 76.665 | 75.325 | +0.86% |
| DFlash2 4096 | 124.968 | 122.027 | 125.187 | 123.436 | -0.48% |
| Plain Prose | 51.205 | 49.629 | 47.666 | 50.300 | -4.15% |
| Plain Code | 53.006 | 51.717 | 50.022 | 53.235 | -4.24% |
| Plain Cold edit | 53.461 | 52.322 | 51.117 | 51.571 | -1.52% |
| Plain Restored edit | 49.958 | 51.120 | 50.260 | 50.527 | +0.89% |
| Plain 4096 | 46.923 | 46.595 | 47.023 | 46.871 | -0.19% |

### Paired router and shared scale experiment

The second candidate read each router weight once per two tokens
and appended the shared scale to the same grid, removing one dispatch
per layer on the default schedule. A uses the default routing path.
B retained lane reductions and used a separate single-row tail.
B omitted debug information. Both builds used release optimization.
All four processes passed 320/320 strict IDs with 0 B growth over 64
additional cycles. Reject B despite the restored-edit gain because
speculative prose, cold edit and several plain workloads regressed.
Neither Qwen4 experiment changes production dispatch in this PR.

Qwen4, tok/s

| Case | A1 | B1 | B2 | A2 | Mean change |
|---|---:|---:|---:|---:|---:|
| DFlash2 Prose | 45.204 | 39.295 | 45.601 | 45.313 | -6.21% |
| DFlash2 Code | 94.784 | 97.103 | 80.240 | 76.933 | +3.28% |
| DFlash2 Cold edit | 105.217 | 107.449 | 104.773 | 107.752 | -0.35% |
| DFlash2 Restored edit | 70.609 | 74.752 | 77.979 | 71.270 | +7.65% |
| DFlash2 4096 | 125.639 | 126.937 | 125.321 | 123.715 | +1.16% |
| Plain Prose | 50.267 | 50.248 | 50.448 | 52.124 | -1.65% |
| Plain Code | 51.645 | 51.772 | 51.950 | 51.783 | +0.28% |
| Plain Cold edit | 51.389 | 51.924 | 52.466 | 51.548 | +1.41% |
| Plain Restored edit | 50.352 | 50.564 | 50.456 | 50.697 | -0.03% |
| Plain 4096 | 47.661 | 47.447 | 47.474 | 47.735 | -0.50% |

### Retained Qwen4 profile

A separate run of the same five prompts with
`OXE_METAL_STEP_PROFILE=host` produced the following medians over all
logged steps, including startup and the 64-cycle check. The five-row
case is a single sample. The GPU span already overlaps host waiting.

| Rows | Samples | Dispatches | Barriers | Encode ms | GPU ms | Wall ms |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 317 | 875 | 620 | 0.374 | 18.926 | 19.123 |
| 2 | 41 | 950 | 695 | 0.510 | 20.784 | 21.425 |
| 3 | 22 | 950 | 695 | 0.522 | 25.321 | 25.952 |
| 5 | 1 | 999 | 735 | 2.225 | 54.499 | 55.204 |
| 6 | 104 | 1,050 | 735 | 1.148 | 43.644 | 44.617 |

The retained build also passed full-logit rejection replay at widths
2 through 25 and relaxed tree score checks at 1, 4, 8 and 16 rows.
The Qwen4 speed tables cover strict execution. No separate fast or
turbo speed claim follows from the relaxed tree check.

## Reproduction and scope

The permanent image replay checks each returned FP32 bit pattern against
the warmup. Compare its logged digest between builds. The temporary
image timing driver used the same fixture and timed only the first call
after warmup. The temporary Metal-only DSpark driver adapted
`mini_decode` with the prompts above. The rejected kernels and timing
drivers are omitted. Use existing matching packed weights and keep the
model and cache directories read-only.

- Run `cargo test --release --locked -p image-flow --features metal-fixtures --test metal_klein resident_tile_replay -- --ignored --nocapture --test-threads=1` for strict image replay.
- Run `cargo run --release --locked -p oxe-metal --example mini_decode -- "$TARGET"` with the MiniCPM5 GGUF for width, mode, state and allocation checks.
- Set `OXE_MODEL_QWEN4` to the first shard and `OXE_DFLASH2_MODEL` to its companion. Run `cargo test --release --locked -p server --features flash --lib native_metal_dflash2_edit_parity -- --ignored --nocapture --test-threads=1`. The production ggml archives must include both Apple variants.
- Run the Metal library tests with `--include-ignored --test-threads=1`. The `oxe-metal` library passed 7 tests. The `oxe-gpu` library with feature `image` and filter `image::metal` passed 10 tests.
- Formatting and both `gguf` environment documentation tests passed.
  The combined Clippy invocation selected a Vulkan build requiring
  an unavailable shader compiler. Separate `--no-deps -- -D warnings`
  checks passed for the model, Metal, Qwen4 and server libraries and
  tests with server flash, the Metal example, and the GPU and image-flow
  libraries with the Klein integration test and Metal fixtures.
  This tree has no `scripts/tree-scan.sh`. Use
  `python3 -I tools/ci/scan_tree.py`.

These measurements qualify the image kernels on the fixtures above.
The 105–130 tok/s MiniCPM5 goal and a uniform Qwen4 speedup were not
demonstrated. No trained image checkpoint, complete image sampler or
temporal cache was benchmarked.
