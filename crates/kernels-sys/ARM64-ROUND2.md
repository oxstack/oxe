# AArch64 decode and verify, round 2

The existing Linux little-endian `OXE_ASM_KERNELS` build switch now selects
single-lane Q4_K and paired Q6_K (2–16 lanes) as well as [round 1](Q4K-VERIFY.md).
Set it to `off` to build the original intrinsics. All measurements below
use the flags from `build.rs` and the same compiler on both sides.

## Selection

GNU AArch64 objdump 2.44, GCC 14.3.1 and Clang 23.1.5 showed the largest
repeated stack traffic in narrow Q6_K. Clang also called an outlined
helper four times per half-block at 16 lanes. Single-token Q4_K offered
both a smaller instruction count and removal of the duplicated activation
buffer, up to 33 KiB. These are paths through `oxe_vl_gemv`. The separate
ggml single-column entry points are unchanged.

Other candidate loops in the same build follow. Each cell gives
instructions / SP-relative loads and stores for one representative back
edge, with paired accesses counted once. These totals include intentional
scratch and staged operands, so they upper-bound direct spill traffic.

| Candidate | GCC | Clang |
|---|---:|---:|
| Q4_K run_small, two lanes | 326 / 50 | 180 / 30 |
| Q4_K run_small, four lanes | 635 / 168 | 300 / 72 |
| Q4_K run_small, six lanes | 79 / 0 | 81 / 0 |
| Q4_K run_small, eight lanes | 99 / 0 | 100 / 0 |
| Q4_K wide_small, ten lanes | 124 / 5 | 120 / 0 |
| Q4_K wide_small, twelve lanes | 150 / 8 | 144 / 4 |
| Q4_K wide_small, fourteen lanes | 176 / 15 | 172 / 10 |
| Q8 attention dot, first 32 SMMLA | 139 / 2 | 98 / 0 |
| dot_f16_tile_f32, 32 FMLA | 71 / 0 | 59 / 0 |
| pv_q8, 16 FMLA | 39 / 0 | 38 / 0 |
| Q8_0 ggml GEMV, eight SDOT | 32 / 0 | 31 / 0 |
| Q8_0 ggml GEMM, sixteen SMMLA | 63 / 0 | 54 / 0 |

IQ4_XS, Q4_0 and W4A8 have no corresponding lane kernels in this crate.
In the separate qwen4exp build, the IQ4_XS raw eight-SMMLA loop has
eight TBL and zero SP accesses in both compilers (81 GCC, 87 Clang).
Clang's wider LUT4 loop has 120 SMMLA, eight TBL and 51 SP accesses
in 447 instructions. That implementation is outside this change.

## Inner loops

Q4_K uses LD1R on the original Q8_K codes. Two TBL gathers unpack two
12-byte scale records without reading past the last record. Eight SDOT
chains feed ordered low then high FMLA updates. The compiler emits the
same final minimum correction as in the reference.

Q6_K visits sub-blocks 0, 2, 1, 3 to reuse the two high-bit planes. TBL
and SSHR expand two signed scales to four words. Each row pair keeps
all integer sums live and uses four independent SMMLA chains at a time.
At 2–8 lanes this trades extra L1 activation reads for fewer spills.
The worst absolute integer sum is bounded by 256 × 32 × 128 × 128,
well inside int32. The original floating-point update runs once per
block. Odd widths still pair the last token with itself.

The table compares equal numbers of dot instructions. Q4_K assembly
executes four 133-instruction iterations per block. For eight-lane Q6_K,
the old half-block loop handled all four row pairs together. The new loop
executes four 257-instruction iterations for the same work. The 16-lane
Clang count includes four calls to the 251-instruction helper from a
44-instruction loop. Counts include back edges. SP columns give stores
and loads separately. Density is the fraction of instructions in the loop.

| Kernel | Compiler | Instructions off → on | SP stores + loads off → on | Dot count and density off → on | TBL off → on |
|---|---|---:|---:|---|---|
| Q4_K 1 | GCC | 873 → 532 | 74 + 148 → 0 | 128 SDOT 14.66% → 24.06% | 0 → 8 (1.50%) |
| Q4_K 1 | Clang | 656 → 532 | 16 + 22 → 0 | 128 SDOT 19.51% → 24.06% | 0 → 8 (1.50%) |
| Q6_K 8 | GCC | 2297 → 1028 | 535 + 649 → 0 | 256 SMMLA 11.14% → 24.90% | 0 → 32 (3.11%) |
| Q6_K 8 | Clang | 1380 → 1028 | 134 + 161 → 0 | 256 SMMLA 18.55% → 24.90% | 0 → 32 (3.11%) |
| Q6_K 16 | GCC | 552 → 417 | 17 + 14 → 0 | 128 SMMLA 23.19% → 30.70% | 0 → 8 (1.92%) |
| Q6_K 16 | Clang | 1048 → 417 | 11 + 6 → 0 | 128 SMMLA 12.21% → 30.70% | 0 → 8 (1.92%) |

GCC also emits a second Q4_K small-K loop with 905 instructions and
85 + 165 SP accesses. The assembly Q6_K half-block loop has
97 + 40 × ceil(lanes / 2) instructions, eight TBL and zero SP accesses
at every paired width. Setup, output stores and float work outside
the loops still use the stack.

## QEMU guest instructions

QEMU 11.1.3, CPU max, K=2048, eight output rows, one invocation of the
selected kernel including staging, helpers, prologue and stores. The
numbers exclude dispatch and the test driver. These measure executed
instructions. Latency on Snapdragon requires a hardware run.

| Type and lanes | GCC off → on | Fewer | Clang off → on | Fewer |
|---|---:|---:|---:|---:|
| Q4_K 1 | 7717 → 4735 | 38.64% | 5940 → 4713 | 20.66% |
| Q6_K 2 | 17813 → 11061 | 37.90% | 13020 → 11130 | 14.52% |
| Q6_K 4 | 22871 → 14878 | 34.95% | 18519 → 15030 | 18.84% |
| Q6_K 6 | 32789 → 18825 | 42.59% | 23851 → 19522 | 18.15% |
| Q6_K 8 | 43003 → 22872 | 46.81% | 28119 → 22754 | 19.08% |
| Q6_K 10 | 31888 → 26825 | 15.88% | 28421 → 26642 | 6.26% |
| Q6_K 12 | 37419 → 30498 | 18.50% | 36386 → 31807 | 12.58% |
| Q6_K 14 | 41954 → 34578 | 17.58% | 41045 → 35878 | 12.59% |
| Q6_K 16 | 47177 → 38092 | 19.26% | 81142 → 40130 | 50.54% |

## Reproduce the differential test and trace

From the repo root, point ARM at the Arm GNU Toolchain 14.3 Linux
cross bundle. The test emits 636,480 float bit patterns per type per
build, covering 1–16 lanes, 8/24/72 rows, 15 K sizes from 256 to 20480,
random blocks, extreme codes, signed zeros, negative and subnormal FP16
and FP32 scales, and output canaries. Compare each compiler with itself
because float contraction can differ between compilers.

```bash
set -euo pipefail
export PATH="$ARM/bin:$PATH"
d=$(mktemp -d)
v=vendor/ggml-subset
k=crates/kernels-sys
gnu=aarch64-none-linux-gnu
flags=(-O3 -DNDEBUG -fno-fast-math -std=gnu++17 -I"$v" -I"$v/generated" -I"$k/csrc"
       -march=armv8.6-a+dotprod+i8mm+fp16+bf16+nosve+nosme)
"$gnu-g++" -O2 -I"$v" -I"$v/generated" -c "$k/tests/asm_parity.cpp" -o "$d/test.o"
for cc in gcc clang; do
    cxx=("$gnu-g++")
    if [[ $cc == clang ]]; then
        cxx=(clang++ --target="$gnu" --gcc-toolchain="$ARM" --sysroot="$ARM/$gnu/libc")
    fi
    for mode in off on; do
        bin="$d/$cc-$mode"
        defs=()
        if [[ $mode == on ]]; then defs=(-DKERNELS_SYS_Q4K_ASM -DKERNELS_SYS_Q6K_ASM); fi
        "${cxx[@]}" "${flags[@]}" "${defs[@]}" -c "$k/csrc/oxe_shim.cpp" -o "$bin.o"
        "$gnu-objdump" -dC "$bin.o" >"$bin.dis"
        "$gnu-g++" -static "$d/test.o" "$bin.o" -o "$bin"
        for t in 4 6; do
            qemu-aarch64-static -cpu max "$bin" "$t" >"$bin.$t"
            test "$(wc -c <"$bin.$t")" -eq 2545920
            if [[ $mode == on ]]; then cmp "$d/$cc-off.$t" "$bin.$t"; fi
        done
        ranges=$("$gnu-nm" -SC "$bin" | awk '/ [tT] .*oxe_vl_q[46]k_(run|1lane)/ {print "0x"$1"+0x"$2}' | paste -sd,)
        for lanes in 1 2 4 6 8 10 12 14 16; do
            t=6
            if [[ $lanes == 1 ]]; then t=4; fi
            qemu-aarch64-static -cpu max -one-insn-per-tb -d exec,nochain \
                -dfilter "$ranges" -D "$bin.trace" "$bin" "$t" "$lanes" >/dev/null
            echo "$cc $mode $lanes $(grep -c '^Trace' "$bin.trace")"
        done
    done
done
```

## Additional reference checks

All 2,545,920 comparisons above matched bit for bit. For both compilers,
the disabled shim's .text matched the parent commit byte for byte.
Recompiling the enabled shim for `armv8.4-a+i8mm+dotprod+fp16` also gave
identical .text to the production architecture flags.

The Rust tests additionally compare against the separate ggml GEMV.
With default Clang 23 flags, `v0511_q6k_vl_nlanes_1_to_16_bit_exact_vs_scalar`,
`v0517_vl_16lane_all_types_bitwise` and `vl_gemv_bitwise` reproduce the
same one-ULP differences at Q6_K **one lane** with assembly off and on.
For example, at 24 rows and K=512, row 3 gives 402.0164 vs 402.01636.
Clang emits FMLA for the lane intrinsic and FMUL then FADD for ggml.
All five selected Rust tests pass in both modes using GCC 14 or Clang
23 with `-ffp-contract=off` in CXXFLAGS. This change preserves the
original compilation flags and lane results. Use GCC for the default
hardware check below.

## Live Snapdragon A/B

Use a quiet Linux machine with a fixed governor. Set nt=12 on X Elite
or nt=8 on X Plus. Compare the **vl** time at the same width across
builds. The **base** time always measures ggml per lane. The dense
one-lane **vl** line runs Q4_K decode. Head and shared expert runs
exercise Q6_K, including odd tails.

```bash
set -e
nt=12
for mode in off on; do
    export OXE_ASM_KERNELS="$mode"
    echo "OXE_ASM_KERNELS=$mode"
    cargo test --release --locked -p kernels-sys --lib -- q4k_1lane_bitwise v0511_q6k vl_q4k_wide
    OXE_KBENCH_CASES=dense,head,shexp OXE_KBENCH_THREADS="$nt" OXE_KBENCH_REPS=5 \
        taskset -c "0-$((nt-1))" cargo test --release --locked -p kernels-sys \
        --test vl_kbench -- --ignored --nocapture
done
```
