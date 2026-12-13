# Q4_K verify on AArch64 Linux

The 15- and 16-token paths share eight token pairs. The odd tail repeats
the last token and discards the duplicate output. The inline assembly in
`csrc/oxe_vl_q4k_asm.inc` handles one pair of weight rows and one 256-weight
block. Inlining keeps the eight accumulators and eight scale products live
across the loop without an ABI save/restore per tile. The compiler still
emits the final bias update using the reference intrinsic. Clang 23 fuses
it and GCC 14 rounds the product separately. Compare each build with the
same compiler and flags.

## Selecting the loop

GNU AArch64 objdump disassembly of Clang 23.1.5 at the flags in
`build.rs` gave these inner loops. Counts include the back edge.
Stack accesses count load/store instructions based on SP, including
deliberate scratch accesses. An instruction pair counts once.

| Loop | Instructions | Dot or matrix instructions | SP accesses |
|---|---:|---:|---:|
| Q4_K single-column ggml GEMV | 161 | 32 SDOT | 1 |
| Q4_K ggml GEMM | 295 | 64 SMMLA | 30 |
| Q4_K prefill, eight tokens | 72 | 32 SMMLA | 0 |
| Q8 attention dot, first 32-SMMLA loop | 98 | 32 SMMLA | 0 |
| Q4_K verify, 16 tokens, intrinsics | 202 | 64 SMMLA | 13 |
| Q4_K verify, 16 tokens, assembly | 182 | 64 SMMLA | 0 |

The ggml GEMM accumulates integers across sub-blocks. Verify needs the
single-column GEMV's ordered float updates. The verify loop repeated
stack traffic on every sub-block pair, including four Clang spill stores
and four matching reload instructions. Its remaining five stack loads
read scale products. GCC 14.3.1 went from 197 instructions with five
stack stores and eleven stack loads to the same 182 instructions with
none. SMMLA density rose from 31.68% (Clang) or 32.49% (GCC) to 35.16%.

The assembly issues 32 LDPs for activations and four weight loads per
iteration. Four ANDs and four USHRs unpack each set of weights once.
The existing guarded PLDL1STRM hints remain outside the loop. The
activation tile is reused, so its loads remain ordinary paired loads.
Each scale is applied in int32 before SCVTF and FMLA. For the minimum
correction, signed high bytes times 256 plus unsigned low bytes reproduce
the signed 16-bit sums. SMMLA and USMMLA compute the two terms exactly.

## QEMU checks

On QEMU 7.2.22 with `-cpu max`, compare the complete
`oxe_vl_q4k_run_wide_small<8>` call for 16 lanes, eight output rows,
K=2048. Count guest instructions with `-singlestep -d exec,nochain`
and `-dfilter START+SIZE` using the symbol address and size from
`nm -S` on a static executable. These counts include activation staging,
bias, prologue and stores.

| Compiler | Original | Assembly path | Fewer instructions | Throughput at equal IPC |
|---|---:|---:|---:|---:|
| Clang 23.1.5 | 49,373 | 40,258 | 18.46% | 1.226× |
| GCC 14.3.1 | 47,699 | 39,968 | 16.21% | 1.193× |

The equal-IPC model divides the original count by the new count. It
excludes memory stalls and differences in instruction latency or issue
rate. Oryon wall time requires a hardware run.

A direct comparison with the pre-change shim at `2ef6c15` matched all
32,240 float outputs per compiler for 15 and 16 lanes, 8/24/72 rows and
1/2/3/8/16/17/20/48/49/63 blocks. The Rust test below checks all lane
widths against single-column GEMV, including negative and subnormal
scales, signed zero, extreme codes, output canaries and both staging
boundaries.

## Live A/B

Run on a quiet Linux host with the same toolchain and governor throughout.
Use `nt=12` on X Elite X1E80100 or `nt=8` on X Plus X1P42100.
The switch is evaluated at build time. Compare the **vl** times for the
same width across runs. The **base** column always measures repeated
single-column GEMV. The dense case streams 90 matrices of 8192 × 2048
weights, rounding rows per thread down to a multiple of eight.

```sh
set -e
nt=12
for mode in off on; do
    export OXE_ASM_KERNELS="$mode"
    echo "OXE_ASM_KERNELS=$mode"
    cargo test --release --locked -p kernels-sys --lib vl_q4k_wide
    OXE_KBENCH_CASES=dense OXE_KBENCH_THREADS="$nt" OXE_KBENCH_REPS=5 \
        taskset -c "0-$((nt-1))" cargo test --release --locked -p kernels-sys \
        --test vl_kbench -- --ignored --nocapture
done
```
