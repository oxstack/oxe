# M4 Pro Ideogram 4.6 CPU projections

15 December 2026 · [baseline](https://github.com/oxstack/oxe/commit/63a6afabd45f960b4ec1e585ff8af1644005495e) · [raw timings and output hashes](V072-M4-IDEOGRAM.json)

The accelerated Apple Silicon CPU path automatically packs large weight matrices in parallel. Workers claim 64 output rows at a time, writing separate groups into one packed buffer. The caller participates, so a thread creation failure reduces parallelism. The threads join before GEMM. Strict projections, explicit GPU/device routing and Linux keep the existing behavior.

The measured range is 257 to 1024 input rows. We admit 256–1024 rows on the three matrix shapes below, including the aligned 256-row boundary. A preliminary square projection (4608→4608) improved by only 1.7% and a 4096-row gate regressed 0.5%, both within noise. They retain serial packing.

| Rows | Input → output | Baseline ms | Parallel ms | Time saved | Peak process MiB, before → after |
|---:|---:|---:|---:|---:|---:|
| 257 | 4608 → 12288 | 38.19 | 25.88 | 32.2% | 309.4 → 309.8 |
| 257 | 12288 → 4608 | 39.86 | 29.52 | 25.9% | 304.5 → 304.8 |
| 257 | 4608 → 13824 | 39.22 | 28.01 | 28.6% | 346.5 → 346.4 |
| 512 | 4608 → 12288 | 34.71 | 31.90 | 8.1% | 338.9 → 338.7 |
| 512 | 12288 → 4608 | 36.08 | 26.14 | 27.5% | 327.6 → 327.6 |
| 512 | 4608 → 13824 | 46.48 | 35.46 | 23.7% | 378.8 → 378.9 |
| 1024 | 4608 → 12288 | 65.00 | 55.23 | 15.0% | 348.5 → 348.3 |
| 1024 | 12288 → 4608 | 68.24 | 57.85 | 15.2% | 371.8 → 373.4 |
| 1024 | 4608 → 13824 | 94.11 | 78.34 | 16.8% | 389.7 → 388.3 |

We timed the production `wide` function including input and weight packing, allocation and GEMM on a 48 GiB M4 Pro running macOS 27.2.1. Use 12 threads, no cancellation, and the `apple_wide` test's deterministic f32 generator for both matrices. These are synthetic projection measurements. They exclude checkpoint reads, model execution outside this function and image generation.

Rust 1.100.1 release, eight codegen units, debug info and LTO off. Each shape ran in four new processes in baseline, parallel, parallel, baseline order. Each process made five calls. Discard its first timing, report median over eight remaining calls per arm, and record maximum process RSS including fixtures and output serialization. The final output from each process matched bit for bit by SHA-256. Background machine activity varied, so compare within a row only.
