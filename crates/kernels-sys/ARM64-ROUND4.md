# AArch64 round 4 • Q4_K and FP16 append attention

On little-endian Linux AArch64, the existing build switch
`OXE_ASM_KERNELS=on` selects the assembly paths by default. Use `off`
for intrinsics. The scope is Q4_K lane GEMV and the QK and PV products
of `oxe_pfa2x_unit` (append prefill). KV8 decode is unchanged.

## Selection

Measured on the rolling branch with Arm GNU 14.3.1, Clang 23.1.5,
GNU objdump 2.44 and QEMU 11.1.3 user mode, CPU max. All standalone
builds use `-O3 -DNDEBUG -fno-fast-math -march=armv8.4-a+i8mm+dotprod+fp16`.
The enabled shim and attention .text also matched the build.rs architecture
flags with each compiler.

For one short backward branch containing the indicated work, each cell
gives instructions / SP-relative loads and stores. A paired instruction
counts once. SP accesses include intentional staging, so they are an upper
bound on direct spill traffic. These counts exclude the calling function's
setup and ABI saves.

| Intrinsics candidate | GCC | Clang |
|---|---:|---:|
| Q4_K 4 lanes, 64 SMMLA | 635 / 168 | 300 / 72 |
| Q5_K 4 lanes, 16 SMMLA | 101 / 0 | 98 / 0 |
| Q5_K 16 lanes, 64 SMMLA | 331 / 48 | 290 / 21 |
| Q8_0 4 lanes, 16 SMMLA | 57 / 0 | 57 / 0 |
| Q8_0 16 lanes, 64 SMMLA | 205 / 0 | 185 / 17 |
| oxe_dot_q8_tile, 32 dots | 113 / 0 | 115 / 0 |
| oxe_dot_f16_tile_f32, 8 FMLA | 23 / 0 | 23 / 0 |
| oxe_pv_q8, 16 FMLA | 39 / 0 | 38 / 0 |
| `px_mk_qk<16>`, 240 GCC / 128 Clang FMLA | 880 / 334 | 250 / 32 |
| `px_mk_pv<16>`, 240 GCC / 128 Clang FMLA | 722 / 148 | 252 / 34 |

Clang outlines the first eight attention steps. The full traces below
include that helper. For K=2048 and eight rows, four-lane intrinsics
calls took 16,399 / 16,020 guest instructions (GCC / Clang) for Q4_K,
19,436 / 19,033 for Q5_K and 10,561 / 10,879 for Q8_0. Q4_K has the
most stack traffic at this narrow width. The attention folds have the
largest repeated spill counts. Wide Q5_K remains a candidate. There is
no Q4_0 lane implementation on this base.

## Q4_K

Two through eight lanes interleave low and high activations so each LDP
feeds two independent SMMLA chains. Wider tiles visit all token pairs
for one weight vector before moving on. Odd widths duplicate the last
input and suppress its second store. The activation buffer size and
16-block small, 64-block narrow and 48-block wide staging limits are
unchanged. Each chain applies the low FMLA before the high FMLA. The
existing two-product minimum correction runs once per block. The compiler
retains its own final multiply/subtract contraction.

Below, compare the shortest dot loop in the small-K specialization with
the same number of dots in assembly. For 1–4 lanes this means four
assembly iterations because the intrinsics loop is unrolled. At 2–4
lanes the intrinsics loop also includes bias work. The complete traces
account for the new bias work outside the dot loop. Density is dot count
divided by instruction count. SP columns give stores + loads. The first
row uses SDOT, all others SMMLA. Widths 1 and 15–16 include prior rounds.

| Lanes | Dots | GCC off, instructions / SP / density | Clang off, instructions / SP / density | Both on, instructions / SP / density |
|---|---:|---:|---:|---:|
| 1 | 128 | 873 / 74+148 / 14.66% | 643 / 14+16 / 19.91% | 532 / 0 / 24.06% |
| 2 | 32 | 326 / 21+29 / 9.82% | 180 / 0+30 / 17.78% | 156 / 0 / 20.51% |
| 3–4 | 64 | 635 / 91+77 / 10.08% | 300 / 0+72 / 21.33% | 236 / 0 / 27.12% |
| 5–6 | 24 | 79 / 0+0 / 30.38% | 81 / 0+0 / 29.63% | 79 / 0 / 30.38% |
| 7–8 | 32 | 99 / 0+0 / 32.32% | 100 / 0+0 / 32.00% | 99 / 0 / 32.32% |
| 9–10 | 40 | 124 / 3+2 / 32.26% | 120 / 0+0 / 33.33% | 126 / 0 / 31.75% |
| 11–12 | 48 | 150 / 3+5 / 32.00% | 144 / 0+4 / 33.33% | 142 / 0 / 33.80% |
| 13–14 | 56 | 176 / 5+10 / 31.82% | 172 / 3+7 / 32.56% | 166 / 0 / 33.73% |
| 15–16 | 64 | 197 / 5+11 / 32.49% | 202 / 4+9 / 31.68% | 182 / 0 / 35.16% |

The assembly dot loop has zero SP accesses also in large-K and fallback
builds. At 9–10 lanes the odd fifth pair needs single loads, making the
inner loop slightly longer. The full invocation is shorter with both
compilers. The following QEMU counts cover one K=2048, eight-row call
including staging and output, filtered to Q4_K run and single-lane symbols.

| Lanes | GCC off → on | Clang off → on |
|---:|---:|---:|
| 1 | 7717 → 4735 (−38.64%) | 5940 → 4713 (−20.66%) |
| 2 | 10262 → 9499 (−7.44%) | 10239 → 9268 (−9.48%) |
| 3 | 16394 → 13991 (−14.66%) | 16016 → 13528 (−15.53%) |
| 4 | 16399 → 13995 (−14.66%) | 16020 → 13531 (−15.54%) |
| 5 | 19794 → 18190 (−8.10%) | 20182 → 18012 (−10.75%) |
| 6 | 19797 → 18194 (−8.10%) | 20187 → 18016 (−10.75%) |
| 7 | 25225 → 22506 (−10.78%) | 25328 → 22525 (−11.07%) |
| 8 | 25229 → 22510 (−10.78%) | 25333 → 22530 (−11.06%) |
| 9 | 30691 → 27891 (−9.12%) | 30055 → 27908 (−7.14%) |
| 10 | 30695 → 27895 (−9.12%) | 30060 → 27913 (−7.14%) |
| 11 | 36656 → 31732 (−13.43%) | 35544 → 31679 (−10.87%) |
| 12 | 36660 → 31736 (−13.43%) | 35549 → 31684 (−10.87%) |
| 13 | 42577 → 36544 (−14.17%) | 41351 → 36547 (−11.62%) |
| 14 | 42581 → 36548 (−14.17%) | 41355 → 36552 (−11.61%) |
| 15 | 47695 → 39986 (−16.16%) | 49372 → 40187 (−18.60%) |
| 16 | 47699 → 39990 (−16.16%) | 49377 → 40192 (−18.60%) |

## FP16 append attention

The 8×16 tile uses 16 register chains. Each group of eight steps costs 147
instructions including 128 FP16 vector products (87.07%). The first
step uses FMUL, including the sign of zero, then FMLA follows the
original order. FP32 folding, alpha rescaling and the validity mask
retain the intrinsics arithmetic. GCC advances one row pointer to
avoid keeping a separate address live for every output.

The shortest QK / PV fold loops, including the FP32 work on that path,
are 217 / 329, 364 / 476 and 658 / 770 instructions under GCC for
folds 8, 16 and 32. Clang emits 203 / 320, 350 / 467 and 644 / 761.
All have zero SP accesses. Neither SDOT nor SMMLA applies to FP16.

QEMU runs one unit with head dimension 64, 16 columns, group 8,
start 62, context and chunk 64, V stride 96. Each run executes
16,384 vector FP16 products across QK and PV. The SP column counts
dynamic stores + loads in all px_ functions, including helpers and ABI
saves, by matching trace PCs to linked objdump output. The full column
also includes oxe_pfa2x_unit. External library calls and the driver
are excluded. These are guest instructions. Hardware latency is unmeasured.

| Compiler | Fold | QK + PV instructions | QK + PV SP off → on | Full unit off → on |
|---|---:|---:|---:|---:|
| GCC | 8 | 55696 → 35696 | 2448+3224 → 56+64 | 79748 → 59744 (−25.08%) |
| GCC | 16 | 56816 → 27664 | 5400+9816 → 56+64 | 80870 → 51714 (−36.05%) |
| GCC | 32 | 44368 → 23616 | 3264+3752 → 56+64 | 68421 → 47665 (−30.34%) |
| Clang | 8 | 52456 → 34840 | 400+1248 → 56+64 | 78068 → 60452 (−22.56%) |
| Clang | 16 | 38856 → 27000 | 976+1888 → 56+64 | 64468 → 52612 (−18.39%) |
| Clang | 32 | 30240 → 23080 | 600+904 → 56+64 | 55852 → 48692 (−12.82%) |

## Reproduce bitwise checks and traces

Run from the repository root. Use the Arm GNU Linux cross bundle,
Clang and QEMU with one-instruction translation blocks.

```bash
ARM=/path/to/arm-gnu-toolchain QEMU=qemu-aarch64 bash crates/kernels-sys/tests/arm64_round4.sh
```

Each compiler matched its own disabled build byte for byte. The disabled
shim and attention objects matched the base commit with the same flags.
Across GCC and Clang, 2,240,832 FP32 comparisons gave zero mismatches.

* Q4_K contributed 636,480 floats per compiler. The [round 2 driver](tests/asm_parity.cpp)
  covers 1–16 lanes, 8/24/72 rows, 15 block counts from 1 to 80 including
  staging boundaries, random and extreme codes, signed zeros, negative
  and subnormal half and single scales, and output canaries.
* [Attention](tests/pfa2x_parity.cpp) contributed 483,936 floats per
  compiler across all folds, 1–17, 31, 64 and 256 columns, head dimensions
  32–256, a three-column append starting at position 65,535, partial chunks, masked columns, padded V strides, random finite
  halves, signed zeros, subnormals, negative scales and canaries.

## Live Snapdragon A/B

Use a quiet Linux X Elite with 12 threads or set nt=8 on X Plus.
Compare the dense **vl** time for each width and **fa2x** for each
fold across builds at the same thread count.

```bash
set -e
nt=12
for mode in off on; do
    export OXE_ASM_KERNELS="$mode"
    echo "OXE_ASM_KERNELS=$mode"
    OXE_KBENCH_CASES=dense OXE_KBENCH_THREADS="$nt" OXE_KBENCH_REPS=5 \
        taskset -c "0-$((nt-1))" cargo test --release --locked -p kernels-sys \
        --test vl_kbench -- --ignored --nocapture
    OXE_PFBENCH_THREADS="$nt" OXE_PFBENCH_DEPTH=65536 OXE_PFBENCH_APPEND=2048 \
        OXE_PFBENCH_X=8:128,16:128,32:128 taskset -c "0-$((nt-1))" \
        cargo test --release --locked -p model --test pfattn_kbench \
        -- kbench_append_prefill_attention --ignored --nocapture --test-threads 1
done
```
