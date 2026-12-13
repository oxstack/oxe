# AArch64 prefill and GDN kernels

Measured against the intrinsics at 668cadff5b72a1a5de0c40e3b6acebd10c1ecfdd
with GCC 14.3.1, Clang 23.1.5, Arm GNU objdump 2.44 and QEMU 11.1.3
(`-cpu max`). The counts below use `-O3 -fno-fast-math` and
`-march=armv8.4-a+i8mm+dotprod+fp16`. They measure guest instructions.
Snapdragon latency and throughput still need hardware measurements.

## Selection

I disassembled the shim (which includes the prefill tiles), ops and PFG
objects from both compilers. In the first 32-SMMLA Q8 attention loop,
GCC emitted 139 instructions with two direct stack accesses and Clang
emitted 98 with none. Dense PV Q8 loops with 16 FMLAs took 27 and 26
instructions respectively with no direct stack accesses. The review
also covered MMID, F16 dot tiles, RMSNorm, RoPE, SwiGLU and the Q8_K
quantizer. The following three loops had repeated staging of operands
or sums, or nested row loops in Clang.

* Q8_0 GEMM holds all 16 integer accumulators through four chunks.
  Each 8×8 tile still consumes one block at a time. Each output gets
  a separately rounded product of scales and one FP32 FMLA. Four-row
  and four-column remainders keep the original intrinsics.
* PFG is the prefill attention path in `oxe_pfg.cpp`. Its element-packed
  FP32 QK kernel retains 16 sums for eight rows and eight columns and
  visits K in order. It reloads two B pairs to double-buffer A.
* GDN lives in `oxe_ops.cpp`. The four-row recurrence uses paired loads
  and stores in both passes. Each row keeps the ggml reduction tree
  (0+2)+(1+3) followed by the two pairwise reductions. The existing
  dispatch handles widths outside the 16-element step.

The shim uses the existing `KERNELS_SYS_Q4K_ASM` build gate. The ops
and PFG translation units receive no such define from Cargo. They use
little-endian AArch64 with i8mm. Define `OXE_ASM_KERNELS_OFF` in C++
flags to disable all three changes. Cargo's `OXE_ASM_KERNELS=off` alone
only disables the shim change among these three.

## Loop counts

Each cell runs from intrinsics to assembly. SIMD counts instructions
with a vector register operand written as vN.shape in objdump, excluding
loads and stores. The SIMD and MAC numerators divided by the instruction
column give the exact densities. MAC counts SMMLA for Q8 and FMLA
elsewhere. Q8 also has 16 FP32 FMLAs per iteration on both sides.

| Loop | Compiler | Instructions | SIMD | MAC | Stack loads + stores |
|---|---|---:|---:|---:|---:|
| Q8 8×8 | GCC | 241 → 185 | 167 → 144 | 64 → 64 | 33+2 → 0 |
| Q8 8×8 | Clang | 204 → 188 | 151 → 144 | 64 → 64 | 14+3 → 0 |
| PFG K=8, half tile | GCC | 296 → 178 | 168 → 160 | 128 → 128 | 0+60 → 0 |
| PFG K=8, half tile | Clang | 185 → 178 | 160 → 160 | 128 → 128 | 2+2 → 0 |
| GDN decay, 4×16 | GCC | 79 → 52 | 32 → 32 | 16 → 16 | 0 → 0 |
| GDN update, 4×16 | GCC | 80 → 54 | 32 → 32 | 32 → 32 | 0 → 0 |
| GDN decay, 4×16 | Clang | 212 → 52 | 32 → 32 | 16 → 16 | 16+16 → 0 |
| GDN update, 4×16 | Clang | 202 → 54 | 32 → 32 | 32 → 32 | 32+16 → 0 |

Counts cover one executed steady-state iteration including its back
edge and nested branches. In particular GCC splits the PFG loop over
multiple basic blocks. Count from one load of the first A vector to
the next for a full eight K values. Stack counts are a spill proxy.
They include direct SP-relative vector accesses (including staged
operands), with pairs counted once. For Clang GDN they include the
stack arrays of sums and broadcast deltas addressed via derived pointers.
They exclude scalar row pointers, ABI saves, and GEMM's required tile
and scale buffers. The Q8 SMMLA fraction rises from 26.56% to 34.59%
with GCC and from 31.37% to 34.04% with Clang.

## Whole kernel QEMU traces

The trace helper filters on the linked function ranges, including
GCC's Q8 wrapper and dense implementation. It counts one guest instruction
per translation block, including setup and exit, excluding the harness
and out-of-line callees. Each workload runs once.

| Workload | GCC | Clang |
|---|---:|---:|
| Q8 M=N=32, K=256, stride 37 | 34,676 → 26,153 (−24.58%) | 29,710 → 26,758 (−9.94%) |
| PFG 8×16, K=128 | 9,567 → 5,772 (−39.67%) | 6,002 → 5,762 (−4.00%) |
| GDN width 128, separate state | 44,930 → 30,131 (−32.94%) | 112,132 → 30,049 (−73.20%) |

## Bitwise verification

The standalone harness compares 12,965,568 bytes per compiler and
architecture against the same compiler's intrinsics. All four comparisons
matched at 0 ULP, including signed zeros, subnormals, finite extrema,
deterministic random data, unaligned vector starts and output padding.
Coverage includes 1,176 GEMMs with 1–32 blocks and dimensions on both
sides of 64, 66 packed PFG tiles with K from 8 through 1024, and 144
GDN calls with widths 1–256, both in-place and separate. State, delta
and attention are all compared. This establishes parity on this corpus.
Comparing compilers directly, all assembly cases matched. The unchanged
width-15 GDN fallback differed between compilers in 171 float words,
also present in the original intrinsics comparison.

Run from the repository root with a GNU AArch64 cross toolchain, static
libraries and QEMU user mode. Set the toolchain prefix, Clang sysroot
and QEMU program for the local installation.

```bash
export PATH=/tmp/oxe-arm14/bin:$PATH
export LINK=aarch64-none-linux-gnu-g++
export OBJDUMP=aarch64-none-linux-gnu-objdump
export RUNNER='qemu-aarch64-static -cpu max'
tests=crates/kernels-sys/tests
for cc in gcc clang; do
    export CXX="$LINK"
    if [[ $cc == clang ]]; then
        export CXX='clang++ --target=aarch64-none-linux-gnu --gcc-toolchain=/tmp/oxe-arm14 --sysroot=/tmp/oxe-arm14/aarch64-none-linux-gnu/libc'
    fi
    export OUT="$(mktemp -d)"
    "$tests/asm_tsunami_b.sh"
    python3 "$tests/asm_tsunami_b_trace.py" "$OUT"
    ARCH=armv8.6-a+dotprod+i8mm+fp16+bf16+nosve+nosme OUT="$(mktemp -d)" "$tests/asm_tsunami_b.sh"
done
```

## Snapdragon Linux A/B

Run in a native shell with static C++ and libc development libraries.
Choose an available Oryon core and keep power mode and CPU affinity
fixed. The script checks parity first, then runs ref, asm, asm, ref.
Each result is the mean nanoseconds per call over 1,000 warm calls
on the trace shapes. Repeat to check thermal drift.

```bash
unset RUNNER LINK OBJDUMP OUT ARCH
core=0
for cc in g++ clang++; do
    CXX="$cc" taskset -c "$core" crates/kernels-sys/tests/asm_tsunami_b.sh bench
done
```
