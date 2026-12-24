# V011-TITAN-1 ARM64 measurements

Apple M2, Linux aarch64, 16 GiB. Base `00cbddd2`. Both CPU policies used the performance governor. Each benchmark ran in a user systemd scope with MemorySwapMax=0, MemoryMax=11G, zero total swap and zero cgroup swap. Builds and trial files used disk. No cache flush or thermal normalization. These are development measurements.

The strongest repeatable gains were in isolated kernels and phase barriers. First-request and replay results were mixed. Keep four performance cores for decode and eight cores for prefill as the starting configuration. Use the live tables below to distinguish paging from compute time.

## What changed

* The four-row OXE2 kernels now use exactly five or seven input and output pointers. The Q6_K SDOT loop holds integer sums in v0–7 and ordered FP sums in v16–23 for M=5,7,8. The Q6_K scale stays signed and the final multiply and add stay separate. Linux M2 selects SDOT at M=4 even with i8mm available. Other CPUs retain their previous ISA selection.
* For M=9–16 and 256 or more rows, Linux M2 uses the existing single-pass Q4_K inline assembly with predecoded scales and minima at K=512–4096. Each sub-block feeds all the pairs. For M=7 Q8_0 at the same K range and at least 2048 rows it uses paired inline assembly with a 20 KiB worker tile. This intentionally trades scratch for throughput. The short-row and streaming paths remain available.
* The seven-lane DSpark gate/up producer writes each 292-byte block directly to its final K offset with the existing 9344-byte lane stride. This preserves the down GEMV ABI. Each layer saves one synchronization and a 65,408-byte copy, or 654,080 bytes of reads plus writes across five layers. The barrier before down still publishes the completed rows.
* Pool phases on 6–12 workers reduce arrivals in fixed groups of four with a final short group as needed. The local leader resets its counter before joining the global quorum. All participants acquire the same sense word. Public barriers and pool joins retain the full quorum. The FFN cluster slots use 128-byte alignment.

## Kernel trials

Each row gives elapsed ms in execution order. Lower is better. A is the control and B the trial. Single-thread trials used a performance core unless specified. The first exploratory trials overlapped build activity. Small differences alone are weak evidence. Inputs used seeded synthetic packed bytes and controlled scales. Comparisons checked output bits before timing. These times exclude model loading and tokenization.

### OXE2 packed panels

K=2048, 2048 output rows, 48 calls. At M=4 A is SDOT and B is SMMLA with the activation pack already prepared. At odd M the control is the next even SDOT leaf and B is the native odd leaf. The second Q6 series uses register FP sums. Q6 M=6 and M=8 compare the original even SDOT leaf against the new register loop. Kept M=8, left M=6 alone.

| Quant | M | Trial | A | B | B | A |
|---|---:|---|---:|---:|---:|---:|
| Q4 | 4 | SMMLA | 8.71 | 9.74 | 9.76 | 8.45 |
| Q4 | 5 | Native | 11.47 | 9.74 | 9.75 | 11.47 |
| Q4 | 7 | Native | 14.91 | 13.19 | 13.22 | 14.91 |
| Q6 | 4 | SMMLA | 7.88 | 9.49 | 9.44 | 7.72 |
| Q6 | 5 | Native, stack | 10.23 | 9.01 | 9.11 | 10.23 |
| Q6 | 7 | Native, stack | 13.25 | 11.56 | 11.62 | 13.21 |
| Q4 | 4 | SMMLA repeat | 8.82 | 10.02 | 9.81 | 8.53 |
| Q4 | 5 | Native repeat | 11.54 | 9.75 | 9.74 | 11.47 |
| Q4 | 7 | Native repeat | 14.98 | 13.25 | 13.28 | 14.98 |
| Q6 | 4 | SMMLA repeat | 8.03 | 9.95 | 9.90 | 7.99 |
| Q6 | 5 | Native, registers | 10.26 | 8.85 | 8.84 | 10.35 |
| Q6 | 7 | Native, registers | 14.19 | 11.52 | 11.51 | 13.32 |
| Q6 | 6 | Register loop | 10.65 | 10.43 | 10.36 | 10.31 |
| Q6 | 8 | Register loop | 13.29 | 12.85 | 12.84 | 13.20 |
| Q6 | 6 | Repeat | 10.83 | 10.56 | 10.41 | 10.30 |
| Q6 | 8 | Repeat | 13.13 | 12.84 | 12.92 | 13.18 |

### Standard Q6_K 8-row panels

Rejected the four-row extension to the wide SMMLA loop. It reused activations across four rows but consumed the mask registers for integer sums. The second trial moved the FP fold to registers for M=2–4 and walked K separately per four rows. No reliable improvement. K=4096, 2048 rows, 32 calls. Parity also exercised 1, 3, 8 and 16 blocks with 255 panels.

| Trial | M | A | B | B | A |
|---|---:|---:|---:|---:|---:|
| Four rows | 2 | 12.62 | 13.00 | 13.13 | 12.60 |
| Four rows | 3 | 15.98 | 16.12 | 16.11 | 15.75 |
| Four rows | 4 | 17.59 | 17.97 | 18.02 | 17.63 |
| Four rows | 5 | 21.41 | 21.38 | 21.23 | 21.32 |
| Four rows | 6 | 23.00 | 23.17 | 23.11 | 23.01 |
| Four rows | 7 | 26.67 | 26.22 | 26.31 | 26.65 |
| Four rows | 8 | 28.41 | 28.95 | 28.38 | 28.30 |
| Register fold | 2 | 12.59 | 13.26 | 13.14 | 12.49 |
| Register fold | 3 | 15.73 | 16.34 | 16.28 | 15.81 |
| Register fold | 4 | 17.51 | 18.00 | 17.99 | 17.51 |

Also rejected copying the fixed-K streaming prefetch schedule into the general Wave 13 LDNP Q6_K four-row leaf. Each sample processed 524,288 rows.

| K | Rows per call | A | B | B | A |
|---:|---:|---:|---:|---:|---:|
| 2048 | 2048 | 27.44 | 27.69 | 27.54 | 27.43 |
| 2048 | 65536 | 27.80 | 29.01 | 28.20 | 28.37 |
| 4096 | 2048 | 55.11 | 55.11 | 55.20 | 54.87 |
| 4096 | 65536 | 56.58 | 56.30 | 56.58 | 56.42 |

Repeating the LDNP body four times per K loop with the same streaming hints also failed to win consistently. Both K values are multiples of four blocks.

| K | Rows per call | A | B | B | A |
|---:|---:|---:|---:|---:|---:|
| 2048 | 2048 | 27.52 | 27.53 | 27.57 | 27.50 |
| 2048 | 65536 | 28.03 | 28.84 | 28.29 | 27.80 |
| 4096 | 2048 | 55.39 | 55.06 | 57.28 | 55.51 |
| 4096 | 65536 | 55.66 | 56.85 | 57.42 | 55.66 |

### Standard Q4_K

A uses split dispatch. B calls the matching single-pass wide assembly body with five to eight activation pairs. Repetitions per sample equal 32768/K for 2048 rows or 262144/K for 256 rows. Gains are clearest at K=2048 and 4096. At K=512 some cases are within noise.

| Rows | K | M | A | B | B | A |
|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 512 | 9 | 6.61 | 6.45 | 6.49 | 6.71 |
| 2048 | 512 | 10 | 7.19 | 6.46 | 6.89 | 6.86 |
| 2048 | 512 | 11 | 7.82 | 7.51 | 7.75 | 7.71 |
| 2048 | 512 | 12 | 7.89 | 7.54 | 7.55 | 7.91 |
| 2048 | 512 | 13 | 9.02 | 8.76 | 8.77 | 8.84 |
| 2048 | 512 | 14 | 9.22 | 9.27 | 8.74 | 9.13 |
| 2048 | 512 | 15 | 10.04 | 9.82 | 9.82 | 10.03 |
| 2048 | 512 | 16 | 10.21 | 9.99 | 9.92 | 10.34 |
| 2048 | 2048 | 9 | 6.55 | 6.31 | 6.36 | 6.54 |
| 2048 | 2048 | 10 | 7.05 | 6.31 | 6.31 | 6.86 |
| 2048 | 2048 | 11 | 7.70 | 7.37 | 7.37 | 7.69 |
| 2048 | 2048 | 12 | 7.91 | 7.39 | 7.39 | 7.91 |
| 2048 | 2048 | 13 | 8.86 | 8.49 | 8.49 | 8.85 |
| 2048 | 2048 | 14 | 9.08 | 8.51 | 8.51 | 9.07 |
| 2048 | 2048 | 15 | 10.05 | 9.83 | 9.55 | 9.97 |
| 2048 | 2048 | 16 | 10.22 | 9.58 | 9.58 | 10.21 |
| 2048 | 4096 | 9 | 7.34 | 6.31 | 6.36 | 6.62 |
| 2048 | 4096 | 10 | 7.07 | 6.30 | 6.30 | 6.96 |
| 2048 | 4096 | 11 | 7.80 | 7.36 | 7.35 | 7.80 |
| 2048 | 4096 | 12 | 8.03 | 7.44 | 7.36 | 8.08 |
| 2048 | 4096 | 13 | 8.98 | 8.45 | 8.44 | 8.97 |
| 2048 | 4096 | 14 | 9.21 | 8.44 | 8.52 | 9.20 |
| 2048 | 4096 | 15 | 10.20 | 9.47 | 9.47 | 10.44 |
| 2048 | 4096 | 16 | 10.44 | 9.47 | 9.48 | 10.37 |
| 256 | 512 | 9 | 6.85 | 6.63 | 6.49 | 6.53 |
| 256 | 512 | 10 | 6.86 | 6.50 | 6.55 | 6.87 |
| 256 | 512 | 11 | 7.70 | 7.60 | 8.06 | 7.75 |
| 256 | 512 | 12 | 7.99 | 7.64 | 7.65 | 7.92 |
| 256 | 512 | 13 | 8.87 | 8.77 | 8.74 | 8.85 |
| 256 | 512 | 14 | 9.10 | 8.87 | 8.89 | 9.09 |
| 256 | 512 | 15 | 10.00 | 9.91 | 9.91 | 10.01 |
| 256 | 512 | 16 | 10.23 | 10.08 | 10.03 | 10.24 |
| 256 | 2048 | 9 | 6.58 | 6.36 | 6.37 | 6.59 |
| 256 | 2048 | 10 | 6.91 | 6.37 | 6.50 | 7.43 |
| 256 | 2048 | 11 | 7.89 | 7.47 | 7.45 | 7.76 |
| 256 | 2048 | 12 | 7.96 | 7.47 | 7.54 | 7.97 |
| 256 | 2048 | 13 | 8.98 | 8.58 | 8.57 | 8.98 |
| 256 | 2048 | 14 | 9.14 | 8.60 | 8.60 | 9.15 |
| 256 | 2048 | 15 | 10.12 | 9.66 | 9.66 | 10.05 |
| 256 | 2048 | 16 | 10.29 | 9.67 | 9.68 | 10.29 |
| 256 | 4096 | 9 | 6.66 | 6.35 | 6.42 | 6.68 |
| 256 | 4096 | 10 | 7.01 | 6.95 | 6.40 | 7.07 |
| 256 | 4096 | 11 | 7.94 | 7.43 | 7.43 | 7.85 |
| 256 | 4096 | 12 | 8.50 | 7.45 | 7.44 | 8.09 |
| 256 | 4096 | 13 | 9.04 | 8.53 | 8.53 | 9.03 |
| 256 | 4096 | 14 | 9.26 | 8.54 | 8.54 | 9.25 |
| 256 | 4096 | 15 | 10.19 | 9.58 | 9.64 | 10.20 |
| 256 | 4096 | 16 | 10.49 | 9.60 | 9.60 | 10.43 |

### Standard Q8_0

2048 output rows and 32768/K calls. For M=3,5,6 the direct Wave 14 reader lost to the existing paired inline assembly. M=7 already used the direct reader. The last three rows compare that control with the paired tile at M=7, which won on both legs.

| K | M | B | A ms | B ms | B ms | A ms |
|---:|---:|---|---:|---:|---:|---:|
| 512 | 3 | Direct | 2.16 | 2.75 | 2.75 | 2.16 |
| 512 | 5 | Direct | 3.05 | 3.92 | 3.91 | 2.96 |
| 512 | 6 | Direct | 2.96 | 3.92 | 3.92 | 2.96 |
| 512 | 7 | Same path | 5.21 | 5.16 | 5.15 | 5.16 |
| 2048 | 3 | Direct | 2.08 | 2.67 | 2.66 | 2.07 |
| 2048 | 5 | Direct | 2.94 | 3.91 | 3.92 | 2.94 |
| 2048 | 6 | Direct | 2.96 | 3.93 | 3.92 | 2.95 |
| 2048 | 7 | Same path | 5.15 | 5.15 | 5.16 | 5.15 |
| 4096 | 3 | Direct | 2.53 | 2.76 | 2.72 | 2.51 |
| 4096 | 5 | Direct | 3.43 | 3.97 | 3.97 | 3.33 |
| 4096 | 6 | Direct | 3.36 | 3.97 | 3.97 | 3.37 |
| 4096 | 7 | Same path | 5.20 | 5.21 | 5.21 | 5.22 |
| 512 | 7 | Paired, exploratory | 6.16 | 4.62 | 4.55 | 6.14 |
| 2048 | 7 | Paired, exploratory | 6.05 | 4.53 | 4.57 | 6.05 |
| 4096 | 7 | Paired, exploratory | 6.08 | 5.13 | 5.00 | 6.08 |
| 512 | 7 | Paired | 5.20 | 3.85 | 3.85 | 5.15 |
| 2048 | 7 | Paired | 5.14 | 3.83 | 3.83 | 5.13 |
| 4096 | 7 | Paired | 5.15 | 3.93 | 3.89 | 5.14 |

A separate DRAM trial used four calls on 65,536 rows for M=7. Paired tiling still won at K=3072 and K=4096, with smaller margins than the short cached tests.

| K | A | B | B | A |
|---:|---:|---:|---:|---:|
| 512 | 10.34 | 7.80 | 7.73 | 10.33 |
| 2048 | 41.35 | 30.60 | 30.71 | 41.31 |
| 3072 | 62.12 | 61.02 | 60.90 | 63.05 |
| 4096 | 85.04 | 79.60 | 80.21 | 82.81 |

### DSpark

Seven lanes, 32 gate/up tiles per iteration, K=2048, contiguous tile ranges per worker. Includes a final publication barrier for both layouts. A stages then copies, B writes directly. The harness used a C++ barrier. All 65,408 bytes matched. The eight-worker saving reproduced. Four-worker timings were effectively tied outside outliers. The first exploratory run had build contention.

| Threads | Iterations | A | B | B | A | B | A | A | B |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 50 | 188.05 | 92.06 | 103.30 | 60.87 | 87.31 | 130.06 | 111.70 | 64.79 |
| 4 | 50 | 60.58 | 60.70 | 60.53 | 60.53 | 60.42 | 60.54 | 60.55 | 60.36 |
| 4 | 50 | 61.31 | 61.12 | 61.37 | 61.11 | 60.91 | 61.04 | 61.22 | 66.55 |
| 4 | 250 | 303.35 | 304.23 | 314.61 | 353.52 | 302.38 | 302.52 | 302.53 | 302.59 |
| 2 | 50 | 83.49 | 83.20 | 83.17 | 83.16 | 83.27 | 83.48 | 83.27 | 83.52 |
| 8 | 50 | 66.09 | 64.57 | 64.07 | 64.50 | 64.00 | 64.41 | 64.62 | 63.92 |
| 8 | 50 | 64.18 | 62.92 | 62.89 | 63.73 | 62.83 | 63.68 | 64.13 | 62.64 |

### Barrier trials

Each sample followed 2,000 warmup phases with 100,000 waits. Threads used descending CPU IDs from 7. The C++ test compiled the barrier definition in isolation. B used 128-byte slots in both comparisons. The Rust pool test used short-phase waits and a 50 µs idle spin. Four workers use the flat path in both Rust binaries.

| C++ control | Threads | A | B | B | A |
|---|---:|---:|---:|---:|---:|
| 64-byte slots | 6 | 67.5 | 46.8 | 46.6 | 67.4 |
| Flat | 6 | 48.6 | 46.6 | 46.5 | 48.9 |
| 64-byte slots | 8 | 128.7 | 103.3 | 97.9 | 112.0 |
| Flat | 8 | 57.5 | 50.6 | 50.7 | 57.5 |
| 64-byte slots | 6 | 67.3 | 46.6 | 46.6 | 67.8 |
| Flat | 6 | 49.9 | 47.2 | 46.7 | 48.9 |
| 64-byte slots | 8 | 138.3 | 50.4 | 50.4 | 78.5 |
| Flat | 8 | 57.8 | 52.3 | 50.4 | 56.1 |

| Rust workers | A | B | B | A | B | A | A | B |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 21.01 | 19.31 | 19.09 | 21.10 | 19.00 | 21.03 | 21.05 | 18.99 |
| 6 | 49.69 | 47.01 | 47.12 | 49.53 | 47.21 | 49.51 | 49.51 | 47.02 |
| 8 | 57.34 | 50.18 | 50.36 | 58.38 | 50.24 | 58.85 | 57.04 | 50.08 |

### FITQ strip experiment

Rejected unconditional register staging across columns with a second slice for T>8. The trial staged each decoded tile once, rewound the bank for a second group of up to four pairs, then advanced columns. Fq4, K=2048, 4000/count calls rounded down. Checked output against the old leaf at T=1–16 with counts 1, 2 and floor(128/T). The wins at 7 and 15 did not generalize to 4, 9 or 12. Other codecs remain unverified.

| T | Count | A | B | B | A |
|---:|---:|---:|---:|---:|---:|
| 4 | 32 | 11.004 | 11.600 | 11.175 | 10.738 |
| 7 | 18 | 14.454 | 13.962 | 13.841 | 14.364 |
| 8 | 16 | 14.203 | 14.007 | 14.014 | 14.094 |
| 9 | 1 | 17.334 | 19.029 | 18.040 | 17.185 |
| 9 | 14 | 15.934 | 16.349 | 16.299 | 15.953 |
| 12 | 1 | 18.863 | 19.554 | 19.488 | 19.308 |
| 12 | 10 | 17.426 | 18.001 | 17.925 | 17.342 |
| 15 | 1 | 22.882 | 22.422 | 22.447 | 22.757 |
| 15 | 8 | 21.036 | 20.654 | 20.494 | 21.014 |
| 16 | 1 | 22.617 | 22.671 | 22.681 | 23.058 |
| 16 | 8 | 20.631 | 20.608 | 20.611 | 20.816 |

### Q5_K minimum correction

A is the contracted one-lane wide reader. B uses Wave 14 with FMLS after each sub-block pair, retaining a single rounding. Each sample covers 524,288 rows. The first run slowed down late in the sweep. After cooling, the second run favored B in both halves except for one 4096 × 256 outlier. The third run checked the integrated leaf alongside workspace tests and shows the impact of contention. The Linux M2 route only applies to contracting builds with K=512–4096 and at least 256 rows. Disassembly confirmed the measured release server's compiler uses the split correction, so its live runs did not exercise the added FMLS leaf. The FMLS change followed the live build.

| Run | K | Rows | A | B | B | A |
|---|---:|---:|---:|---:|---:|---:|
| First | 512 | 256 | 7.69 | 7.35 | 7.28 | 7.63 |
| First | 512 | 2048 | 8.16 | 7.40 | 7.30 | 7.62 |
| First | 512 | 65536 | 7.81 | 7.38 | 7.40 | 7.69 |
| First | 2048 | 256 | 30.41 | 29.35 | 29.60 | 30.61 |
| First | 2048 | 2048 | 30.47 | 33.91 | 36.66 | 32.15 |
| First | 2048 | 65536 | 30.71 | 34.41 | 37.56 | 46.31 |
| First | 4096 | 256 | 86.78 | 87.22 | 87.93 | 95.74 |
| First | 4096 | 2048 | 99.60 | 94.31 | 90.62 | 91.91 |
| First | 4096 | 65536 | 91.29 | 87.62 | 82.87 | 91.03 |
| Cooled | 512 | 256 | 7.64 | 7.28 | 7.29 | 7.63 |
| Cooled | 512 | 2048 | 7.62 | 7.28 | 7.28 | 7.63 |
| Cooled | 512 | 65536 | 7.69 | 7.36 | 7.35 | 7.67 |
| Cooled | 2048 | 256 | 30.49 | 29.71 | 29.11 | 30.55 |
| Cooled | 2048 | 2048 | 30.52 | 29.20 | 29.09 | 30.40 |
| Cooled | 2048 | 65536 | 30.60 | 29.37 | 29.41 | 30.59 |
| Cooled | 4096 | 256 | 61.04 | 66.93 | 59.08 | 61.11 |
| Cooled | 4096 | 2048 | 62.42 | 58.18 | 58.73 | 61.16 |
| Cooled | 4096 | 65536 | 61.50 | 58.94 | 59.71 | 61.72 |
| Contended | 512 | 256 | 8.19 | 8.43 | 8.71 | 9.10 |
| Contended | 512 | 2048 | 8.04 | 7.47 | 10.59 | 13.76 |
| Contended | 512 | 65536 | 13.76 | 13.93 | 9.04 | 9.28 |
| Contended | 2048 | 256 | 42.84 | 43.54 | 49.87 | 44.96 |
| Contended | 2048 | 2048 | 33.71 | 32.74 | 31.12 | 59.30 |
| Contended | 2048 | 65536 | 34.61 | 29.81 | 40.99 | 42.34 |
| Contended | 4096 | 256 | 65.28 | 58.97 | 65.72 | 88.88 |
| Contended | 4096 | 2048 | 62.52 | 88.29 | 58.63 | 62.53 |
| Contended | 4096 | 65536 | 90.73 | 73.47 | 59.75 | 92.50 |

### Qwen4 shared FFN

Rejected extending private SwiGLU, sigmoid and Q8_K quantization above four tokens. The isolated F=512 test used the repository's ggml SwiGLU and Q8_K quantizer, 128-byte cluster slots and a common final barrier. A splits tokens and synchronizes. B repeats every token on every worker. The 584-byte quantized rows and sigmoid values agreed. Each sample covers 1,000 iterations and excludes the down GEMV.

| Workers | Tokens | A | B | B | A |
|---:|---:|---:|---:|---:|---:|
| 4 | 5 | 1.32 | 2.81 | 2.77 | 1.33 |
| 4 | 7 | 1.38 | 3.72 | 3.72 | 1.37 |
| 4 | 8 | 1.41 | 4.71 | 4.73 | 1.45 |
| 4 | 16 | 2.44 | 8.82 | 8.78 | 2.40 |
| 8 | 5 | 2.53 | 8.00 | 7.99 | 2.50 |
| 8 | 7 | 2.53 | 10.89 | 10.90 | 2.52 |
| 8 | 8 | 2.56 | 13.36 | 12.34 | 2.54 |
| 8 | 16 | 4.09 | 24.37 | 24.32 | 4.07 |

## Live CPU controls

Release server with a 1024-token context, both pools pinned to the same descending CPU list starting at CPU 7. Each process received IDs 1024 through 1039, temperature zero, eight outputs, EOS ignored and prompt caching disabled. The second request repeated the prompt with warm speculative history. PP and decode are server tok/s. Faults are process major faults between request submission and completion, excluding startup. A short warm repeat is a replay workload. It cannot establish sustained generation speed.

### Base core sweep

Nanbeige4.3-3B Q6_K used automatic drafting. MiniCPM5-15B-A2.5B Q4_K_M used SAM under memory pressure. A separate four-P plain control supplied the reference IDs. Each model matched 128/128 speculative output IDs across the eight processes. Cold MiniCPM5 rates were sensitive to file residency. Its 8.5 GiB checkpoint exceeded the roughly 7 GiB of available memory before launch. File paging was possible with zero swap.

| Model | Workers | First PP | Decode | Faults | Repeat PP | Decode | Faults |
|---|---|---:|---:|---:|---:|---:|---:|
| Nanbeige | 4P plain | 43.03 | 8.57 | 0 | — | — | — |
| Nanbeige | 4P | 42.24 | 10.2 | 22 | 42.69 | 29.68 | 0 |
| Nanbeige | 2P | 31.27 | 9.2 | 13 | 31.35 | 24.91 | 0 |
| Nanbeige | 2P | 31.31 | 9.68 | 0 | 31.34 | 25.01 | 0 |
| Nanbeige | 4P | 42.49 | 10.36 | 0 | 42.75 | 29.98 | 0 |
| Nanbeige | 4P+2E | 50.06 | 9.32 | 0 | 50.64 | 22.29 | 0 |
| Nanbeige | 4P+4E | 58.68 | 9.56 | 0 | 59.85 | 26.23 | 0 |
| Nanbeige | 4P+4E | 58.8 | 9.21 | 0 | 59.83 | 24.65 | 0 |
| Nanbeige | 4P+2E | 50.02 | 9.36 | 0 | 49.81 | 22.29 | 0 |
| MiniCPM5 | 4P plain | 2.15 | 1.48 | 7358 | — | — | — |
| MiniCPM5 | 4P | 10.82 | 12.04 | 296 | 67.7 | 65.36 | 2 |
| MiniCPM5 | 2P | 23.91 | 28.97 | 41 | 48.75 | 59.74 | 0 |
| MiniCPM5 | 2P | 45.42 | 27.24 | 0 | 51.97 | 60.26 | 0 |
| MiniCPM5 | 4P | 63.18 | 30.18 | 0 | 69.78 | 72.63 | 0 |
| MiniCPM5 | 4P+2E | 6.92 | 8.49 | 388 | 80.35 | 63.82 | 11 |
| MiniCPM5 | 4P+4E | 81.11 | 30.26 | 0 | 89.72 | 75.06 | 0 |
| MiniCPM5 | 4P+4E | 26.05 | 8.08 | 0 | 57.24 | 41.19 | 0 |
| MiniCPM5 | 4P+2E | 73.08 | 29.07 | 0 | 80.72 | 66.31 | 0 |

### Build comparison

A is the base and B is this branch. Explicit MiniCPM5 DSpark, depth seven and SAM disabled for the draft. Nanbeige used automatic drafting. The server reported strict mode and zero cached prompt tokens. The draft columns show accepted/proposed per request. All B outputs matched the plain controls from both builds, 64/64 per model. This covers one short prompt and its repeat. Faults, variable draft lengths and the short output window preclude an end-to-end speedup claim. On Nanbeige four-P first decode the two B samples were slower than both A samples, while repeat decode was essentially unchanged.

| Model | Workers | Build | First PP | Decode | Faults | Draft | Repeat PP | Decode | Faults | Draft |
|---|---|---|---:|---:|---:|---|---:|---:|---:|---|
| Nanbeige | 4P | B plain | 42.47 | 8.6 | 0 | 0/0 | — | — | — | — |
| Nanbeige | 4P | A | 42.18 | 10.21 | 22 | 7/8 | 42.61 | 30.02 | 0 | 10/10 |
| Nanbeige | 4P | B | 42.41 | 9.93 | 0 | 7/8 | 42.65 | 30.01 | 0 | 10/10 |
| Nanbeige | 4P | B | 42.49 | 9.93 | 0 | 7/8 | 42.58 | 29.99 | 0 | 10/10 |
| Nanbeige | 4P | A | 42.43 | 10.3 | 0 | 7/8 | 42.58 | 29.93 | 0 | 10/10 |
| Nanbeige | 4P+4E | A | 6.75 | 4.82 | 1 | 3/5 | 58.44 | 28.37 | 0 | 7/7 |
| Nanbeige | 4P+4E | B | 58.55 | 9.17 | 0 | 6/7 | 59.75 | 26.54 | 0 | 9/9 |
| Nanbeige | 4P+4E | B | 58.42 | 9.07 | 0 | 6/7 | 59.75 | 26.54 | 0 | 9/9 |
| Nanbeige | 4P+4E | A | 58.58 | 9.56 | 0 | 6/7 | 58.72 | 26.52 | 0 | 9/9 |
| MiniCPM5 | 4P | B plain | 2.68 | 2.91 | 5132 | 0/0 | — | — | — | — |
| MiniCPM5 | 4P | A | 4.72 | 6.84 | 3100 | 1/3 | 31.65 | 20.91 | 347 | 0/0 |
| MiniCPM5 | 4P | B | 13.02 | 9.08 | 1638 | 1/4 | 22.48 | 21.12 | 9747 | 0/2 |
| MiniCPM5 | 4P | B | 37.64 | 23.01 | 64 | 1/3 | 70.1 | 23.92 | 0 | 1/4 |
| MiniCPM5 | 4P | A | 36.41 | 23.3 | 102 | 1/3 | 69.95 | 23.78 | 0 | 1/4 |
| MiniCPM5 | 4P+4E | A | 34.75 | 22.81 | 180 | 1/3 | 90.51 | 23.34 | 0 | 1/4 |
| MiniCPM5 | 4P+4E | B | 6.32 | 10.75 | 31109 | 1/4 | 90.06 | 17.28 | 46 | 0/4 |
| MiniCPM5 | 4P+4E | B | 84.02 | 23.12 | 0 | 1/3 | 87.12 | 21.68 | 0 | 1/4 |
| MiniCPM5 | 4P+4E | A | 83.61 | 23.06 | 0 | 1/3 | 76.92 | 14.24 | 58 | 1/7 |

### P-core and E-core verification

The candidate release library ran a fresh engine per row with the same prompt, context and CPU order as the live controls, file-backed weights, 50 µs pool spin and profiling enabled. The harness saved recurrent state after prefill, took seven plain steps, restored the snapshot and verified all seven inputs together. All 112 predictions matched, including the last prediction of every batch. The profile was reset before verify. Each wait fraction is summed phase wait ticks divided by summed work plus wait ticks for the indicated group. Faults cover prefill through verify. The profiled rates are diagnostic.

| Model | Workers | PP tok/s | Plain tok/s | Verify 7 ms | P wait % | E wait % | Faults |
|---|---|---:|---:|---:|---:|---:|---:|
| MiniCPM5 | 4P | 3.58 | 1.65 | 279.21 | 3.34 | — | 5903 |
| MiniCPM5 | 2P | 6.41 | 7.89 | 137.56 | 0.18 | — | 2086 |
| MiniCPM5 | 2P | 6.14 | 1.76 | 139.07 | 0.13 | — | 30898 |
| MiniCPM5 | 4P | 14.61 | 11.88 | 110.42 | 0.64 | — | 1244 |
| MiniCPM5 | 4P+2E | 74.45 | 26.15 | 118.20 | 21.49 | 1.78 | 0 |
| MiniCPM5 | 4P+4E | 78.68 | 26.50 | 105.42 | 20.89 | 2.42 | 0 |
| MiniCPM5 | 4P+4E | 83.48 | 26.84 | 121.11 | 29.81 | 12.71 | 0 |
| MiniCPM5 | 4P+2E | 74.65 | 26.10 | 118.02 | 21.37 | 1.78 | 0 |
| Nanbeige | 4P | 5.74 | 7.39 | 199.56 | 2.09 | — | 1069 |
| Nanbeige | 2P | 29.87 | 7.57 | 262.91 | 0.31 | — | 3 |
| Nanbeige | 2P | 25.75 | 7.42 | 260.04 | 0.13 | — | 0 |
| Nanbeige | 4P | 40.79 | 7.55 | 199.60 | 2.74 | — | 0 |
| Nanbeige | 4P+2E | 49.18 | 7.37 | 317.45 | 54.75 | 5.51 | 0 |
| Nanbeige | 4P+4E | 50.78 | 7.30 | 255.71 | 53.95 | 8.27 | 0 |
| Nanbeige | 4P+4E | 54.76 | 7.00 | 250.10 | 52.88 | 6.36 | 0 |
| Nanbeige | 4P+2E | 49.04 | 7.31 | 293.42 | 52.07 | 0.88 | 0 |

Nanbeige shows the clearest reason to separate pools. Four P cores took 199.56–199.60 ms per seven-token verify. With efficiency cores added, P workers spent 52–55% of measured phase time waiting. The eight-worker pool improved fault-free prefill from 40.79 to 50.78–54.76 tok/s. MiniCPM5 had smaller P wait fractions on mixed teams and no fault-free two- or four-worker plain sample here. Its best placement is less certain. There is no default change in this patch.

## Correctness and limitations

* The randomized panel test compares Q4_K, Q5_K, Q6_K and Q8_0 to per-lane GEMV with output sentinels. M covers 1–17, 24, 31, 32, 47, 48, 63 and 64 at K=512, 2048 and 4096. K-quant tails include 19 logical rows in complete backing panels.
* The same M grid passed a separate checkpoint-backed comparison. For each input dimension, quant and test size we repacked a leading slice from the first matching tensor and quantized deterministic sine activations. MiniCPM5 Q4_K covered K=512, 2048 and 4096, Q6_K covered 512, 2048 and 8192. Nanbeige Q6_K covered K=3072, 6144 and 10752, Q8_0 covered 3072 and 10752. All 15 slices matched single-row results bitwise on 256 or 2048 output rows. These samples do not certify every tensor in either checkpoint.
* The release differential test `crates/kernels-sys/tests/tsunami_p.sh` compared 127,516,320 bytes with assembly off and on, using the required-wide build, release LTO disabled and debug info off. Q4_K, Q5_K and Q6_K matched at M=1–16, K=512/2048/4096/8192/10240 and seven row counts including 259. The check permits the Q4_K wide inline assembly for five to eight pairs. It does not instrument every call site.
* Q5_K retains the compiler-dependent minimum correction. Substituting separate FMUL and FSUB for a contracted operation can change strict outputs. The shape-specific decode routing and Qwen4 FFN path above four tokens remain. No complete fallback census, whole-K Q8_0 scratch elimination, cross-device validation or measured DRAM roofline is claimed.
* A partial pool job uses its private barrier only when the job requests a phase wait. The persistent pool still performs one join to protect the borrowed closure. Removing that join without a different publication protocol risks a worker reading an expired job. Cluster membership follows the supplied CPU order. The test used adjacent groups of four, with no topology discovery or runtime reassignment.

## Asahi Vulkan

A live Vulkan device enumeration returned Apple M2 and API 1.4.363. The earlier [resident Vulkan comparison](V090-APPLE-M2-LINUX-BENCH.md) used 64 input IDs starting at 1024 and 64 greedy outputs. It reported the first disagreement at one-based output 22, CPU 152388 versus Vulkan 297. Replay on Vulkan alone cannot establish equivalence to CPU. A rounding explanation needs the two logits and their margin on the identical first 21 generated IDs, followed by comparison to independent higher-precision logits. This run checked the device only. It did not reproduce or resolve the divergence. CPU defaults remain unchanged.
