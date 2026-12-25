#include "../../kernels-sys/csrc/oxe_asm_macros.h"
// Four rows of block_lut4_r4 x 1..8 activation pairs, little-endian AArch64.
// v0..15 are integer sums, v16..23 the eight decoded row-pair vectors,
// v24/25 signed scales, v26/27 dots, v28/29 X, v30 mask, v31 LUT.
// Each iteration consumes four 8-byte slices of K from every lane. Keep
// all sums live across the eight iterations, with only wide FP state on the stack
// between 256-weight blocks. Retain 8-np FP pairs in v8..15 where free. |sum| <= 256 * 128 * 128 * 128 < 2^31.

.text
.macro pair op, p, a, b, xp, prev, fa, fb
    .if \p < np
        .ifc \op,init
            .if \p == 0
                mov \xp, x1
            .else
                add \xp, \prev, x4, lsl #9
            .endif
            .if \p < (8 - np)
                movi \fa, #0
                movi \fb, #0
            .else
                stp q30, q30, [sp, #(32 * (\p - (8 - np)))]
            .endif
        .endif
        .ifc \op,clear
            movi v\a\().4s, #0
            movi v\b\().4s, #0
        .endif
        .ifc \op,dot
            ldp q28, q29, [\xp], #32
            movi v26.4s, #0
            movi v27.4s, #0
            smmla v26.4s, v16.16b, v28.16b
            smmla v27.4s, v20.16b, v28.16b
            smmla v26.4s, v17.16b, v29.16b
            smmla v27.4s, v21.16b, v29.16b
            ldp q28, q29, [\xp], #32
            smmla v26.4s, v18.16b, v28.16b
            smmla v27.4s, v22.16b, v28.16b
            smmla v26.4s, v19.16b, v29.16b
            smmla v27.4s, v23.16b, v29.16b
            mla v\a\().4s, v26.4s, v24.4s
            mla v\b\().4s, v27.4s, v25.4s
        .endif
        .ifc \op,fold
            .if \p >= (8 - np)
                ldp q26, q27, [sp, #(32 * (\p - (8 - np)))]
            .endif
            ld1r {v18.2d}, [x16], #8
            scvtf v\a\().4s, v\a\().4s
            scvtf v\b\().4s, v\b\().4s
            fmul v20.4s, v16.4s, v18.4s
            fmul v21.4s, v17.4s, v18.4s
            .if \p < (8 - np)
                fmla \fa, v20.4s, v\a\().4s
                fmla \fb, v21.4s, v\b\().4s
            .else
                fmla v26.4s, v20.4s, v\a\().4s
                fmla v27.4s, v21.4s, v\b\().4s
                stp q26, q27, [sp, #(32 * (\p - (8 - np)))]
            .endif
        .endif
        .ifc \op,store
            .if \p >= (8 - np)
                ldp q26, q27, [sp, #(32 * (\p - (8 - np)))]
            .endif
            ldr x19, [x3, #(16 * \p)]
            .if \p < (8 - np)
                uzp1 v28.4s, \fa, \fb
                uzp2 v29.4s, \fa, \fb
            .else
                uzp1 v28.4s, v26.4s, v27.4s
                uzp2 v29.4s, v26.4s, v27.4s
            .endif
            str q28, [x19, x7]
            .if \p == np - 1
                cmp w6, #(2 * np)
                b.ne 4f
            .endif
            ldr x20, [x3, #(16 * \p + 8)]
            str q29, [x20, x7]
        .endif
    .endif
.endm

.macro pairs op
    pair \op, 0, 0, 1, x8, x7, v14.4s, v15.4s
    pair \op, 1, 2, 3, x9, x8, v12.4s, v13.4s
    pair \op, 2, 4, 5, x10, x9, v10.4s, v11.4s
    pair \op, 3, 6, 7, x11, x10, v8.4s, v9.4s
    pair \op, 4, 8, 9, x12, x11, v16.4s, v17.4s
    pair \op, 5, 10, 11, x13, x12, v18.4s, v19.4s
    pair \op, 6, 12, 13, x14, x13, v20.4s, v21.4s
    pair \op, 7, 14, 15, x15, x14, v22.4s, v23.4s
.endm

// x0 weights, x1 packed X, x2 Q8_K pointers, x3 output pointers,
// x4 blocks, x5 row groups, w6 real lane count, v0 lookup table.
.macro kernel n
    .set np, \n
    .p2align 4
#ifndef __APPLE__
.hidden pf_lut4_\n
#endif
OXE_FUNC_BEGIN(pf_lut4_\n)
OXE_SYM(pf_lut4_\n):
    .cfi_startproc
    bti c
    cbz x4, 6f
    cbz x5, 6f
    cbz w6, 6f
    stp x19, x20, [sp, #-96]!
    .cfi_def_cfa_offset 96
    .cfi_offset x19, -96
    .cfi_offset x20, -88
    stp x21, x22, [sp, #80]
    .cfi_offset x21, -16
    .cfi_offset x22, -8
    mul x22, x4, x5
    stp d8, d9, [sp, #16]
    stp d10, d11, [sp, #32]
    stp d12, d13, [sp, #48]
    stp d14, d15, [sp, #64]
    .cfi_offset 72, -80  // d8
    .cfi_offset 73, -72  // d9
    .cfi_offset 74, -64  // d10
    .cfi_offset 75, -56  // d11
    .cfi_offset 76, -48  // d12
    .cfi_offset 77, -40  // d13
    .cfi_offset 78, -32  // d14
    .cfi_offset 79, -24  // d15
    .if np > 4
        sub sp, sp, #(32 * (2 * np - 8))
        .cfi_def_cfa_offset (96 + 32 * (2 * np - 8))
    .endif
    mov v31.16b, v0.16b
    mov x7, #0
    mov x17, #(8 * np)
    madd x21, x4, x17, x2
1:  // Row group
    .if np > 4
        movi v30.4s, #0
    .endif
    pairs init
    movi v30.16b, #15
    mov x16, x2
2:  // One K block. Stop prefetching at the end of the last group.
    sub x22, x22, #1
    cmp x22, #2
    b.lo 5f
    prfm pldl1strm, [x0, #1120]
    prfm pldl1strm, [x0, #1376]
    prfm pldl1strm, [x0, #1632]
5:
    add x19, x0, #16
    add x20, x0, #48
    mov w17, #8
    pairs clear
3:
    ldp q20, q21, [x20], #32
    ldp q22, q23, [x20], #32
    ldr s24, [x19], #4
    and v16.16b, v20.16b, v30.16b
    and v17.16b, v21.16b, v30.16b
    and v18.16b, v22.16b, v30.16b
    and v19.16b, v23.16b, v30.16b
    sshll v24.8h, v24.8b, #0
    .irp r,v20.16b,v21.16b,v22.16b,v23.16b
        ushr \r, \r, #4
    .endr
    sshll v24.4s, v24.4h, #0
    .irp r,v16.16b,v20.16b,v17.16b,v21.16b,v18.16b,v22.16b,v19.16b,v23.16b
        tbl \r, {v31.16b}, \r
    .endr
    zip2 v25.4s, v24.4s, v24.4s
    zip1 v24.4s, v24.4s, v24.4s
    pairs dot
    subs w17, w17, #1
    b.ne 3b

    ldr q16, [x0]
    add x0, x0, #560
    zip2 v17.4s, v16.4s, v16.4s
    zip1 v16.4s, v16.4s, v16.4s
    pairs fold
    cmp x16, x21
    b.lo 2b
    pairs store
4:
    add x7, x7, #16
    subs x5, x5, #1
    b.ne 1b
    .if np > 4
        add sp, sp, #(32 * (2 * np - 8))
        .cfi_def_cfa_offset 96
    .endif
    ldp d8, d9, [sp, #16]
    ldp d10, d11, [sp, #32]
    ldp d12, d13, [sp, #48]
    ldp d14, d15, [sp, #64]
    ldp x21, x22, [sp, #80]
    ldp x19, x20, [sp], #96
    .cfi_def_cfa_offset 0
6:
    ret
    .cfi_endproc
    OXE_FUNC_END(pf_lut4_\n)
.endm
.irp n,1,2,3,4,5,6,7,8
    kernel \n
.endr

// Decode directly from Q8_K. LD1R duplicates each 8-byte slice across
// two rows. Two adjacent sub-blocks share one signed scale expansion.
.macro decode32 scale
    ldp q20, q21, [x7], #32
    ldp q22, q23, [x7], #32
    ld1r {v24.2d}, [x6], #8
    ld1r {v25.2d}, [x6], #8
    and v16.16b, v20.16b, v1.16b
    and v17.16b, v21.16b, v1.16b
    and v18.16b, v22.16b, v1.16b
    and v19.16b, v23.16b, v1.16b
    ushr v20.16b, v20.16b, #4
    ushr v21.16b, v21.16b, #4
    ushr v22.16b, v22.16b, #4
    ushr v23.16b, v23.16b, #4
    tbl v16.16b, {v0.16b}, v16.16b
    tbl v20.16b, {v0.16b}, v20.16b
    ld1r {v26.2d}, [x6], #8
    ld1r {v27.2d}, [x6], #8
    movi v28.4s, #0
    movi v29.4s, #0
    tbl v17.16b, {v0.16b}, v17.16b
    tbl v21.16b, {v0.16b}, v21.16b
    sdot v28.4s, v16.16b, v24.16b
    sdot v29.4s, v20.16b, v24.16b
    tbl v18.16b, {v0.16b}, v18.16b
    tbl v22.16b, {v0.16b}, v22.16b
    sdot v28.4s, v17.16b, v25.16b
    sdot v29.4s, v21.16b, v25.16b
    tbl v19.16b, {v0.16b}, v19.16b
    tbl v23.16b, {v0.16b}, v23.16b
    sdot v28.4s, v18.16b, v26.16b
    sdot v29.4s, v22.16b, v26.16b
    sdot v28.4s, v19.16b, v27.16b
    sdot v29.4s, v23.16b, v27.16b
    addp v28.4s, v28.4s, v29.4s
    mla v3.4s, v28.4s, \scale
.endm

// x0 weights, x1 Q8_K, x2 destination, x3 blocks, x4 groups, v0 LUT.
.p2align 4
#ifndef __APPLE__
.hidden pf_lut4_decode
#endif
OXE_FUNC_BEGIN(pf_lut4_decode)
OXE_SYM(pf_lut4_decode):
    .cfi_startproc
    bti c
    cbz x3, 4f
    cbz x4, 4f
    mul x9, x3, x4
    movi v1.16b, #15
1:
    movi v2.4s, #0
    mov x5, x3
    mov x6, x1
2:
    sub x9, x9, #1
    cmp x9, #2
    b.lo 3f
    prfm pldl1strm, [x0, #1120]
    prfm pldl1strm, [x0, #1376]
    prfm pldl1strm, [x0, #1632]
3:
    ld1r {v4.4s}, [x6], #4
    ldr q5, [x0], #16
    add x7, x0, #32
    movi v3.4s, #0
    fmul v4.4s, v5.4s, v4.4s
    .rept 4
    ldr d6, [x0], #8
    sshll v6.8h, v6.8b, #0
    sshll2 v7.4s, v6.8h, #0
    sshll v6.4s, v6.4h, #0
    decode32 v6.4s
    decode32 v7.4s
    .endr
    scvtf v3.4s, v3.4s
    mov x0, x7
    add x6, x6, #32           // skip Q8_K bsums
    fmla v2.4s, v4.4s, v3.4s
    subs x5, x5, #1
    b.ne 2b
    str q2, [x2], #16
    subs x4, x4, #1
    b.ne 1b
4:
    ret
    .cfi_endproc
OXE_FUNC_END(pf_lut4_decode)
// Pack one 512-byte SMMLA block per Q8_K pair plus contiguous [d_a, d_b]
// float pairs in xd[block][pair]. ST2 interleaves [a0,a1] and [b0,b1].
// x0 xp scratch, x1 xd scratch, x2 input pointers, x3 blocks, w4 pairs.
.p2align 4
#ifndef __APPLE__
.hidden pf_lut4_pack
#endif
OXE_FUNC_BEGIN(pf_lut4_pack)
OXE_SYM(pf_lut4_pack):
    .cfi_startproc
    bti c
    cbz x3, 3f
    cbz w4, 3f
    mov w7, w4
    lsl x7, x7, #3
1:
    ldp x5, x6, [x2], #16
    mov x9, x1
    add x1, x1, #8
    mov x8, x3
2:
    ldr s0, [x5], #4
    ldr s1, [x6], #4
    stp s0, s1, [x9]
    add x9, x9, x7
    .rept 4
        ldp q0, q2, [x5], #32
        ldp q1, q3, [x6], #32
        ldp q4, q6, [x5], #32
        ldp q5, q7, [x6], #32
        st2 {v0.2d, v1.2d}, [x0], #32
        st2 {v2.2d, v3.2d}, [x0], #32
        st2 {v4.2d, v5.2d}, [x0], #32
        st2 {v6.2d, v7.2d}, [x0], #32
    .endr
    add x5, x5, #32
    add x6, x6, #32
    subs x8, x8, #1
    b.ne 2b
    subs w4, w4, #1
    b.ne 1b
3:
    ret
    .cfi_endproc
OXE_FUNC_END(pf_lut4_pack)
OXE_STACK_NOTE
