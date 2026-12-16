# M2 Linux · Q2_K singleton decode and the Fortran experiment

On a 16 GiB Apple M2, a fixed one-lane call to the existing Q2_K loop cut the median time for 98,304 synthetic rows from **12,408.0 to 6,504.7 µs**. That is **1.91×** on one Avalanche core. An earlier version put both paths in one function. Its Q2_0 singleton slowed by about 1.6% on a 15-sample repeat. Keeping the variable-width loop in a separate function preserves its original code size.

Only Linux AArch64 Q2_K with one active lane takes the new branch. The same loop still handles every group, including Q2_0. Constant propagation lets GCC keep the integer accumulator in a vector register across 16 groups. The half scales, minimum correction, activation sums and order of FP operations stay in the shared body. The server has no Fortran dependency. [Raw timings, static instruction counts and live results](V090-NIGHT-M2-LINUX-ASM-FORTRAN.json) accompany this note.

## Complete rows

Each cell gives **µs per sweep / decimal GB/s**. The sweep streams 98,304 rows of width 2,048 on CPU 7. Bandwidth counts compressed weight bytes once per sweep, even at T=4. Input vectors are reused. Values show useful weight throughput against the nominal 100 GB/s whole-chip ceiling. They exclude activation and output traffic, and no DRAM counters were collected. A single-core result of 10.16 GB/s therefore represents about 10.2% of that nominal ceiling.

| Format | T | Reference | Production candidate | GCC M2 | Clang M2 | Fortran | Hand ASM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q2_K | 1 | 12,408.0 / 5.32 | 6,504.7 / 10.16 | 6,509.0 / 10.15 | 13,010.5 / 5.08 | 8,713.3 / 7.58 | 6,505.0 / 10.16 |
| Q2_K | 4 | 19,442.1 / 3.40 | 19,445.1 / 3.40 | 19,472.0 / 3.39 | 27,040.5 / 2.44 | 34,786.1 / 1.90 | 25,910.6 / 2.55 |
| Q2_0 | 1 | 11,766.0 / 4.81 | 11,775.4 / 4.81 | 11,829.9 / 4.79 | 9,149.3 / 6.19 | 123,072.6 / 0.46 | 13,423.1 / 4.22 |
| Q2_0 | 4 | 22,501.0 / 2.52 | 22,619.1 / 2.50 | 22,632.0 / 2.50 | 19,777.9 / 2.86 | 499,428.9 / 0.11 | 54,248.3 / 1.04 |
| Q3_K | 1 | 4,444.5 / 19.46 | 5,886.6 / 14.70 | 6,257.0 / 13.83 | 6,780.2 / 12.76 | 123,581.8 / 0.70 | in VL |
| Q3_K | 4 | 18,881.4 / 4.58 | 8,472.5 / 10.21 | 9,704.8 / 8.91 | 10,155.1 / 8.52 | 356,217.5 / 0.24 | in VL |
| Q4_K | 1 | 4,252.1 / 26.63 | 3,573.7 / 31.69 | 3,656.6 / 30.97 | 3,296.1 / 34.36 | 203,799.5 / 0.56 | in VL |
| Q4_K | 4 | 16,975.3 / 6.67 | 9,036.5 / 12.53 | 11,025.5 / 10.27 | 11,018.1 / 10.28 | 816,352.5 / 0.14 | in VL |
| Q6_K | 1 | 8,791.7 / 18.78 | 5,460.9 / 30.24 | 6,417.5 / 25.73 | 8,329.6 / 19.83 | 384,212.8 / 0.43 | in VL |
| Q6_K | 4 | 35,329.9 / 4.67 | 12,707.0 / 13.00 | 13,002.3 / 12.70 | 12,708.5 / 13.00 | 1,541,550.9 / 0.11 | in VL |
| IQ4_NL | 1 | 6,367.2 / 17.79 | 6,367.2 / 17.79 | 6,355.5 / 17.82 | 6,388.4 / 17.73 | 54,272.6 / 2.09 | 13,433.6 / 8.43 |
| IQ4_NL | 4 | 25,861.7 / 4.38 | 25,861.7 / 4.38 | 26,178.2 / 4.33 | 25,723.9 / 4.40 | 217,033.2 / 0.52 | 54,357.0 / 2.08 |

- Q2 rows use the native GSQ-RCO layouts and Q8_K or Q8_0 activations. The reference is the [base commit](https://github.com/oxstack/oxe/commit/e71461eda40000093c9227f09175dd5d035081d9) with production graph flags. The candidate uses those flags too. The compiler columns rebuild the candidate for M2.
- Q3_K, Q4_K and Q6_K use 8×8 repacked blocks. The reference runs the single-token GEMV once per lane. The candidate measures the existing variable-lane (VL) implementation with hand-written assembly, including SMMLA for paired lanes. GCC and Clang build its intrinsic alternatives. These are alternative calls on the same inputs. No packed dispatch changed.
- IQ4_NL uses one production vector dot per row and token, including four calls per row at T=4. The reference and candidate columns repeat that measurement. This tests decode, without the eight-token prefill tile.
- GNU Fortran replaces the integer unpack and dot stage for all formats. The new assembly probes do the same for Q2_K, Q2_0 and IQ4_NL. Both use a shared C++ FP32 finish, including the separate Q6_K multiply and add and the IQ4_NL two-block fold. They call per block or half-block and repeat work per lane. This cost is included. Production VL shares weight unpacking.
- Each production alternative was compared bitwise against its reference on finite outputs. The M2 compiler builds also check Q2 against the base and packed VL against their own single-lane GEMV. IQ4_NL compiler-only timings check finiteness. These checks cover the deterministic synthetic inputs. No live Qwen4 model was loaded.

The results favor different paths by width. Q3_K took 4,444.5 µs with single-row GEMV and 5,886.6 µs with the self-paired VL call. At four tokens, VL cut 18,881.4 µs to 8,472.5 µs. Clang's Q2_0 result warrants a look at its unpack sequence. Switching compilers globally would put the Q2_K gain at risk. The final Q2_0 singleton difference was 0.08% and its four-token difference was 0.52%. Q2_K at four tokens differed by 0.02%. No speedup is claimed for these fallback cases.

## FP32 and integer probes

Medians in µs. The integer probe streams all 786,432 Q2_K blocks and reuses one signed activation block. It omits minimum correction and FP scaling.

| Probe | GCC M2 | Clang M2 | GNU Fortran | New ASM |
|---|---:|---:|---:|---:|
| Recurrence | 6.056 | 6.398 | 6.036 | 5.928 |
| WY | 53.205 | 45.806 | 53.465 | 40.022 |
| Integer dot | 7462.789 | 17251.910 | 7520.580 | 5185.290 |

The 128×128 recurrence uses the same ggml dot reductions and varies the rank-one update. State, delta and projected output matched the in-place reference bit for bit. That reference took 4.880 µs including the input copy. The existing four-row assembly path took **2.069 µs**, comfortably ahead of every row-at-a-time version.

The WY probe solves a 128-row unit lower triangular system with 128 right-hand sides. It uses preformed signed coefficients, copies the RHS and accumulates previous rows in increasing order. Every result matched an ordered FP32 FMA reference. The graph-style 32-column NEON loop took 40.282 µs. Hand assembly took 40.022 µs, a small difference on an isolated solve. The live graph uses chunks up to 64 and fuses RHS preparation. Neither replacement cleared the integration gate.

## Disassembly and reproduction

GCC and gfortran each emitted 16 USDOT instructions in the isolated integer probe. Clang kept a loop without a dot instruction. Four independent accumulators and 16 SDOTs gave the hand loop an advantage there. With the full row reduction the assembly probe took 6,505.0 µs, close to the specialized C++ path. The lab object has a 748-byte singleton entry and a 2,180-byte grouped function. The linked server has a 764-byte entry with the same 16 USDOT sites and a 2,180-byte grouped function. The grouped code matches the original size with some differences in register choice and branch encoding. The additional 16 USDOT sites belong to the singleton path. The Q3_K reference helper has 32 SDOTs and the two-pair VL tile has 128 SMMLAs. The hand FP loop has eight FMLAs per 32-column tile. Clang emitted 32 FMLA sites for the full 128-column update. GCC and gfortran each emitted three sites with loop backedges. Instruction counts are static.

Run from a checkout with the base commit available and a fresh target directory. On the test host the target was a private disk-backed bind mount under /tmp. The lab needs Linux AArch64 with dotprod, i8mm and FP16, GCC/G++ and gfortran 16.1.1, Clang 23.1.5 and GNU objdump. Flang was unavailable. The Fortran arrays use explicit extents or contiguous dummy arguments. The C++ fold uses restricted pointers. Compiler probes use -O3 -mcpu=apple-m2 with FMA contraction enabled, without fast math. The shared finish uses explicit FMA and disables implicit contraction.

```sh
export CARGO_TARGET_DIR=/tmp/oxe-night-air-target
cargo build --locked --release -p server --features flash --bin oxe-server
tools/lab/m2/run.sh
```

The [lab](../../tools/lab/m2/run.sh) writes executables, objdump -d listings and samples under the target directory. Each timing follows a warm-up and uses five samples. Each FP32 sample averages 1,000 recurrence calls or 100 solves. Compiler builds were repeated twice more in reverse and forward order, pooling 15 samples. Frequency was free to change. Both compiler probes for the FP and integer table ran in the same executable alongside Fortran and assembly. The table uses the production executable’s five samples for each probe. Small differences are inconclusive.

## MiniCPM5 live control

MiniCPM5-15B-A2.5B Q4_K_M uses different weights from the Q2_K experiment. These runs check strict greedy regression and resource use. They cannot measure a Q2_K speedup. A fresh CPU server per mode used file-backed weights, context 2,048, reasoning and idle reprefill off, four decode and eight prefill threads. Plain used --spec-type none. Default discovered the five-layer DSpark Q8_0 draft with depth seven and SAM. Each server received three identical /completion requests, 22 input tokens and 96 generated IDs with EOS ignored. Prompt caching was disabled and every response reported zero cached tokens. Filesystem and speculation history could warm.

| Build | Mode | Prompt tok/s | Decode tok/s | Peak RSS GiB | Scope swap B | Idle ticks in 5 s |
|---|---|---:|---:|---:|---:|---:|
| before | plain | 10.93 | 6.40 | 7.25 | 0 | 0 |
| before | default | 17.19 | 41.18 | 7.87 | 0 | 0 |
| after | plain | 11.66 | 9.73 | 7.35 | 0 | 0 |
| after | default | 10.41 | 25.07 | 7.94 | 0 | 0 |

All 12 responses matched the same 96/96 greedy IDs. Rates are three-run medians including the first request. The default path reused speculative history on repeated requests. Host zram was already in use and file paging caused large variation. Some exploratory compilation and timing overlapped the baseline. The default decode median fell from 41.18 to 25.07 tok/s while plain rose from 6.40 to 9.73. The variation and different model path prevent attributing either change to Q2_K. Each build ran in a dedicated scope with MemorySwapMax=0 and MemoryMax=11500M. Process CPU ticks were sampled after a two-second pause at 100 Hz. Zero observed ticks corresponds to 0.00% over the sample. Each server received SIGTERM and exited before the next launch.
