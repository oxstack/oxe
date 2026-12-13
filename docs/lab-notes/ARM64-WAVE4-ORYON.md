# Oryon Wave 4B kernel audit

The Linux little-endian AArch64 build selects the assembly by default.
Set `OXE_ASM_KERNELS=off` **at build time** to select the intrinsics.
The old and new assembly counts below compare against `8053d2f`. The
numerical tests separately compare the new build against its off build.

## Reproduce

From the repository root on X Elite or X Plus with GCC, binutils, static
C++ libraries, Python 3 and taskset, choose an online core and run

```sh
CPU=0 REPS=20 crates/kernels-sys/tests/asm_wave4_oryon.sh native
```

The script prints its output directory, checks the binary results first and
then times off/on/on/off on the same core. Repeat on each machine with the
same power profile. This measures individual kernels on one core. It does
not measure multi-core scaling or end-to-end token rates.

For correctness checks on an x86 host with Arm GNU Toolchain 14.3.Rel1

```sh
ARM=/path/to/arm-gnu-toolchain QEMU=qemu-aarch64-static \
  crates/kernels-sys/tests/asm_wave4_oryon.sh cross
```

The cross runner uses QEMU user mode with `-cpu max`. Compare bytes for
Q4_K, Q6_K and Q8_0 across M=1..16, raw and packed attention, partial
blocks, F16 weights, softmax statistics and PV, Q4_0 and Q8_0 value
expansion, and IQ4_XS. The GQA test also compares scores against the
reference in process for 1..16 heads. A non-power-of-two score scale
exercises rounding in the softmax input. GCC contracts the multiply and
subtract under these flags, while Clang emits separate operations, so the
two assembly entries follow the compiler used for the C++ fallback.

## Counting method

Use GCC 14.3.1 with the script's `-O3 -fno-fast-math`, Armv8.6-A,
dotprod, i8mm, fp16, bf16 and no SVE or SME. IQ4_XS C uses
`-ffp-contract=off`. For the base revision, compile the same translation
units with the same on defines in a separate checkout, omitting new files.
Dump objects with `aarch64-linux-gnu-objdump -dC` (or the Arm toolchain's
`aarch64-none-linux-gnu-objdump`). Run
`python3 crates/kernels-sys/tests/asm_wave4_audit.py FILE.dis` on each
dump. The harness runs `--check` for the new loops and writes `on.loops`.
It rejects explicit SP-relative accesses in the selected inner loops.
The new hand-written loops keep their live accumulators in registers.
Packing buffers, callers, prologues, tails and final reductions outside
the loops are excluded.

Each cell gives instructions / load instructions including the back edge.
LDP and multi-register LD1 each count once. PRFM counts as an instruction
only. The counts describe code shape. They cannot predict memory traffic,
cycles or a Snapdragon speedup.

| Work per comparison | Base | Wave 4B |
|---|---:|---:|
| Q4_K decode, eight rows, one subgroup | 133 / 18 | 127 / 14 |
| Q6_K decode, eight rows, 128 elements each | 523 / 66 | 423 / 48 |
| Q8_0 decode, eight rows, 32 elements each | 62 / 20 | 52 / 15 |
| IQ4_XS decode, four rows, 256 elements each | 573 / 68 | 329 / 25 |
| Q8_0 QK, four rows, C=1..4 | 13+23C / 8+2C | 11+21C / 8+2C |
| Q8_0 QK, 4×8 raw | 139 / 23 | 97 / 14 |
| Q8_0 QK, 4×8 prepacked | 120 / 27 | 83 / 9 |
| Q8_0 PV, 4×16 | 33 / 2 | 31 / 2 |
| Q8_0 PV, 8×8 | 28 / 2 | 26 / 2 |
| F16 QK or PV, 4×1, 32 dimensions | 80 / 20 | 33 / 10 |
| F16 QK or PV, 4×2, 32 dimensions | 68 / 24 | 48 / 12 |
| Softmax weights, common path, four scores | 31 / 1 | 29 / 1 |

The base Q6_K loop at 0x2fc..0xb24 has 41 SP-relative accesses. The new
loop reads the high plane directly and eliminates the activation staging
pass. Q8_0 decode replaces two four-row iterations with one eight-row
iteration sharing the activation. The raw QK loop loses two stack accesses.
For IQ4_XS count the non-final block including prefetch, 0x1464..0x173c
plus three extra passes of 0x14c8..0x16cc in the off object. Both paths
execute 64 SDOTs. The six SP references disappear. F16 counts include all
four stripes, with two passes in the new 4×2 case. The new softmax body
spans 41 instructions including 12 for the exceptional exponential path.

For verify let P be the number of lane pairs rounded up. Q6_K goes from
97+40P / 20+8P to 95+36P / 20+4P. Q8_0 goes from 14+19P / 5+3P to
13+18P / 5+2P. Q4_K uses separate schedules to fit the wider tiles.

| P | Q4_K base | Q4_K Wave 4B |
|---:|---:|---:|
| 1 | 39 / 9 | 38 / 9 |
| 2 | 59 / 13 | 54 / 9 |
| 3 | 79 / 17 | 74 / 13 |
| 4 | 99 / 21 | 90 / 13 |
| 5 | 126 / 30 | 122 / 26 |
| 6 | 142 / 30 | 138 / 26 |
| 7 | 166 / 38 | 158 / 30 |
| 8 | 182 / 38 | 174 / 30 |

## Graph and prefill

In the original OpenMP flash graph the general F16 score loop at 0x8b97c
spans 116 instructions, 47 loads and 31 SP references per four dimensions
including variable-head branches. This is a static span, with paths that
can skip instructions. The new 4/8/12/16-head loops use 17/5, 29/9,
41/13 and 53/17 respectively per **eight** dimensions. Q8_0 groups of
four and eight use 19/5 and 31/9. Each group shares a K load and preserves
the per-head accumulation order. The separate short eight-head path stays
intact. In the standalone value expansion test, Q4_0 changes from 42/2
to 35/2 and Q8_0 from 39/3 to 31/2 per 32 values against the intrinsics.
The assembly converts small integers exactly to half and widens before
multiplication by the scale.

Inspection also covered `oxe_pfa2x`, `oxe_pfg`, `pf_kernels`, expert
packing and `pf_attn`. The existing F16 4×4 score loop already takes
27/8 without stack accesses. The prefill PV 3×32 body takes 41/12
and its 16-FMA variant takes 29/8, both stack-free. These loops and
the existing remainder handling stay in place.
