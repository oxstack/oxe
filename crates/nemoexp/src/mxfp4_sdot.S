#include "../../kernels-sys/csrc/oxe_asm_macros.h"

// Strict 0-ULP INT8 Q8 x MXFP4 W_up kernels (compact=true), 4 consecutive rows
// x M tokens (M = 1..=8), reading #[repr(C)] q8::Block (32 i8 + 1 f32 = 36B).
// Matches gemv_i8 / neon::batch_dot bit-for-bit across all exponents e=0..=255
// (including subnormals e=0,1 and e=255).
// Compiled with -march=armv8.2-a+dotprod; callers guard on runtime dotprod.
// Zero x18 references, zero hot-loop stack references.

.text
.p2align 4
1:
// Signed E2M1 doubled values (matches mxfp4::LUT).
.byte 0,1,2,3,4,6,8,12,0,255,254,253,252,250,248,244

// E8M0 divided by two, including the two subnormal encodings.
.p2align 6
90:
.word 0x200000, 0x400000
.set mx_exp, 1
.rept 254
.word mx_exp << 23
.set mx_exp, mx_exp + 1
.endr
.macro build_scales_v17
    ldr s17, [x14, x8, lsl #2]
    ldr s16, [x14, x9, lsl #2]
    ldr s18, [x14, x10, lsl #2]
    ldr s19, [x14, x11, lsl #2]
    ins v17.s[1], v16.s[0]
    ins v17.s[2], v18.s[0]
    ins v17.s[3], v19.s[0]
.endm

.macro sdot_unpack_4rows a=x0, b=x4, c=x5, d=x6, paired=0, off=0
.if \paired
// Paired rows point at the first payload byte. The first load advances
// two blocks, so the second block starts 18 bytes behind the pointer.
.if \off
    ldurb w8, [\a, #-18]
    ldurb w9, [\b, #-18]
    ldurb w10, [\c, #-18]
    ldurb w11, [\d, #-18]
    ldur q16, [\a, #-17]
    ldur q17, [\b, #-17]
    ldur q18, [\c, #-17]
    ldur q19, [\d, #-17]
.else
    ldurb w8, [\a, #-1]
    ldurb w9, [\b, #-1]
    ldurb w10, [\c, #-1]
    ldurb w11, [\d, #-1]
    ldr q16, [\a], #34
    ldr q17, [\b], #34
    ldr q18, [\c], #34
    ldr q19, [\d], #34
.endif
.else
#ifdef NEMO_MXFP4_LOAD_PAIR
    // One writeback per row. Both loads use the same block base.
    ldur q16, [\a, #1]
    ldur q17, [\b, #1]
    ldur q18, [\c, #1]
    ldur q19, [\d, #1]
    ldrb w8, [\a], #17
    ldrb w9, [\b], #17
    ldrb w10, [\c], #17
    ldrb w11, [\d], #17
#else
    ldrb w8, [\a], #1
    ldr q16, [\a], #16
    ldrb w9, [\b], #1
    ldr q17, [\b], #16
    ldrb w10, [\c], #1
    ldr q18, [\c], #16
    ldrb w11, [\d], #1
    ldr q19, [\d], #16
#endif
.endif
.if \paired
    zip1 v28.2d, v16.2d, v17.2d
    zip2 v17.2d, v16.2d, v17.2d
    zip1 v29.2d, v18.2d, v19.2d
    zip2 v19.2d, v18.2d, v19.2d
    and v20.16b, v28.16b, v31.16b
    ushr v21.16b, v28.16b, #4
    and v24.16b, v29.16b, v31.16b
    ushr v25.16b, v29.16b, #4
.else
    and v20.16b, v16.16b, v31.16b
    ushr v21.16b, v16.16b, #4
    and v24.16b, v18.16b, v31.16b
    ushr v25.16b, v18.16b, #4
.endif
    and v22.16b, v17.16b, v31.16b
    ushr v23.16b, v17.16b, #4
    and v26.16b, v19.16b, v31.16b
    ushr v27.16b, v19.16b, #4
.if \paired
    ldr s17, [x14, x8, lsl #2]
    ldr s16, [x14, x9, lsl #2]
    ldr s18, [x14, x10, lsl #2]
    ldr s19, [x14, x11, lsl #2]
.endif
    tbl v20.16b, {v30.16b}, v20.16b
    tbl v21.16b, {v30.16b}, v21.16b
    tbl v22.16b, {v30.16b}, v22.16b
    tbl v23.16b, {v30.16b}, v23.16b
    tbl v24.16b, {v30.16b}, v24.16b
    tbl v25.16b, {v30.16b}, v25.16b
    tbl v26.16b, {v30.16b}, v26.16b
    tbl v27.16b, {v30.16b}, v27.16b
.if \paired
    ins v17.s[1], v16.s[0]
    ins v18.s[1], v19.s[0]
    dup v17.2d, v17.d[0]
    dup v18.2d, v18.d[0]
.else
    build_scales_v17
.endif
.endm

// Accumulate one q8::Block (36 bytes: 32 i8 values + f32 scale at +32)
// into acc using unpacked weights v20..v27 and scales v17.
// Exact separate fmul (by weight scale), fmul (by input scale), fadd ordering.
.macro sdot_blk_low bptr, acc, planar=0
.if \planar == 2
    mov v16.16b, v3.16b
.else
    ldp q28, q29, [\bptr]
.if \planar
    ldr s16, [x7], #4
    add \bptr, \bptr, #32
.else
    ldr s16, [\bptr, #32]
    add \bptr, \bptr, #36
.endif
.endif
    movi v4.4s, #0
    movi v5.4s, #0
    movi v6.4s, #0
    movi v7.4s, #0
    sdot v4.4s, v20.16b, v28.16b
    sdot v4.4s, v21.16b, v29.16b
    sdot v5.4s, v22.16b, v28.16b
    sdot v5.4s, v23.16b, v29.16b
    sdot v6.4s, v24.16b, v28.16b
    sdot v6.4s, v25.16b, v29.16b
    sdot v7.4s, v26.16b, v28.16b
    sdot v7.4s, v27.16b, v29.16b
    addp v4.4s, v4.4s, v5.4s
    addp v6.4s, v6.4s, v7.4s
    addp v4.4s, v4.4s, v6.4s
    scvtf v4.4s, v4.4s
    fmul v4.4s, v4.4s, v17.4s
    fmul v4.4s, v4.4s, v16.s[0]
    fadd \acc\().4s, \acc\().4s, v4.4s
.endm

.macro sdot_blk_hi bptr, acc
    ldp q28, q29, [\bptr]
    ldr s16, [\bptr, #32]
    add \bptr, \bptr, #36
    movi v8.4s, #0
    movi v9.4s, #0
    movi v10.4s, #0
    movi v11.4s, #0
    sdot v8.4s, v20.16b, v28.16b
    sdot v8.4s, v21.16b, v29.16b
    sdot v9.4s, v22.16b, v28.16b
    sdot v9.4s, v23.16b, v29.16b
    sdot v10.4s, v24.16b, v28.16b
    sdot v10.4s, v25.16b, v29.16b
    sdot v11.4s, v26.16b, v28.16b
    sdot v11.4s, v27.16b, v29.16b
    addp v8.4s, v8.4s, v9.4s
    addp v10.4s, v10.4s, v11.4s
    addp v8.4s, v8.4s, v10.4s
    scvtf v8.4s, v8.4s
    fmul v8.4s, v8.4s, v17.4s
    fmul v8.4s, v8.4s, v16.s[0]
    fadd \acc\().4s, \acc\().4s, v8.4s
.endm

// Two four-row panels share one activation cursor. Decode the
// second panel while the first reduction is in flight.
.macro double_panel planar
    sdot_unpack_4rows
    ldp q28, q29, [x1]
.if \planar
    ldr s3, [x7], #4
    add x1, x1, #32
.else
    ldr s3, [x1, #32]
    add x1, x1, #36
.endif
    movi v4.4s, #0
    movi v5.4s, #0
    movi v6.4s, #0
    movi v7.4s, #0
    sdot v4.4s, v20.16b, v28.16b
    sdot v4.4s, v21.16b, v29.16b
    sdot v5.4s, v22.16b, v28.16b
    sdot v5.4s, v23.16b, v29.16b
    sdot v6.4s, v24.16b, v28.16b
    sdot v6.4s, v25.16b, v29.16b
    sdot v7.4s, v26.16b, v28.16b
    sdot v7.4s, v27.16b, v29.16b
    addp v4.4s, v4.4s, v5.4s
    addp v6.4s, v6.4s, v7.4s
    addp v4.4s, v4.4s, v6.4s
    scvtf v4.4s, v4.4s
    fmul v2.4s, v4.4s, v17.4s
    sdot_unpack_4rows x12, x13, x15, x16
    fmul v2.4s, v2.4s, v3.s[0]
    fadd v0.4s, v0.4s, v2.4s
    sdot_blk_low x1, v1, 2
.endm

.macro mx_eight name, planar
OXE_FUNC_BEGIN(\name)
OXE_SYM(\name):
    adr x12, 1b
    ldr q30, [x12]
    movi v31.16b, #15
    adr x14, 90b
    mov x7, x4
    add x4, x0, x2
    add x5, x4, x2
    add x6, x5, x2
    add x12, x6, x2
    add x13, x12, x2
    add x15, x13, x2
    add x16, x15, x2
    movi v0.4s, #0
    movi v1.4s, #0
    tbz x2, #0, 4f
    double_panel \planar
    subs x2, x2, #17
    b.eq 5f
4:
    double_panel \planar
    double_panel \planar
    subs x2, x2, #34
    b.ne 4b
5:
    stp q0, q1, [x3]
    ret
OXE_FUNC_END(\name)
.endm
mx_eight nemo_mx_i8_planar8, 1
mx_eight nemo_mx_up_i8_1_8r, 0

// Public GEMV takes separate byte and multiplier slices. Keep their
// cursors independent instead of repacking them into 36-byte blocks.
// x0 weights, x1 bytes, x2 stride, x3 sums, x4 scales, x5 row pitch
// (zero aliases the final single row without loading any padding).
OXE_FUNC_BEGIN(nemo_mx_i8_planar)
OXE_SYM(nemo_mx_i8_planar):
    adr x12, 1b
    ldr q30, [x12]
    movi v31.16b, #15
    adr x14, 90b
    mov x7, x4
    add x4, x0, x5
    add x6, x5, x5, lsl #1
    add x5, x4, x5
    add x6, x0, x6
    movi v0.4s, #0
.p2align 4
2:
    sdot_unpack_4rows
    sdot_blk_low x1, v0, 1
    subs x2, x2, #17
    b.ne 2b
    str q0, [x3]
    ret
OXE_FUNC_END(nemo_mx_i8_planar)

// x0..x3: independent rows, x4: input, x5: row bytes, x6: four sums.
// Join the contiguous kernel after cursor setup, including its exact reduction.
OXE_FUNC_BEGIN(mxfp4_up_rows_4ptr_q8)
OXE_SYM(mxfp4_up_rows_4ptr_q8):
    mov x7, x4
    mov x4, x1
    mov x1, x7
    mov x7, x5
    mov x5, x2
    mov x2, x7
    mov x7, x6
    mov x6, x3
    mov x3, x7
    movi v31.16b, #15
    adr x12, 1b
    ldr q30, [x12]
    adr x14, 90b
    b 79f
OXE_FUNC_END(mxfp4_up_rows_4ptr_q8)

// M=1: x0 w (4 rows), x1 blocks (*const q8::Block), x2 stride (>0, mult of 17), x3 dst (4 f32)
// A single trailing row aliases all four source cursors. Only lane zero
// is consumed. The reduction order and block bounds are identical.
OXE_FUNC_BEGIN(nemo_mx_up_i8_1_tail)
OXE_SYM(nemo_mx_up_i8_1_tail):
    adr x12, 1b
    ldr q30, [x12]
    movi v31.16b, #15
    adr x14, 90b
    mov x4, x0
    mov x5, x0
    mov x6, x0
    b 79f
OXE_FUNC_END(nemo_mx_up_i8_1_tail)

// x0: four row pointers, x1: matching Q8 blocks, x2: bytes per half,
// x3: four in/out accumulators. Tail calls resume the exact FP32 sum.
OXE_FUNC_BEGIN(nemo_mx_up_sigma_half)
OXE_SYM(nemo_mx_up_sigma_half):
    adr x12, 1b
    ldr q30, [x12]
    movi v31.16b, #15
    adr x14, 90b
    ldp x5, x6, [x0, #16]
    ldp x0, x4, [x0]
    ldr q0, [x3]
    b 78f
OXE_FUNC_END(nemo_mx_up_sigma_half)

OXE_FUNC_BEGIN(nemo_mx_up_i8_1)
OXE_SYM(nemo_mx_up_i8_1):
    adr x12, 1b
    ldr q30, [x12]
    movi v31.16b, #15
    adr x14, 90b
    add x4, x0, x2
    add x5, x4, x2
    add x6, x5, x2
79:
    movi v0.4s, #0
78:
.p2align 4
2:
    sdot_unpack_4rows
    sdot_blk_low x1, v0
    subs x2, x2, #17
    b.ne 2b
    str q0, [x3]
    ret
OXE_FUNC_END(nemo_mx_up_i8_1)

// M=2..=4: x0 w (4 rows), x1 block_ptrs (*const *const q8::Block),
//          x2 stride (>0, mult of 17), x3 dst (M * 4 f32)
.macro make_up_i8_small name, n
OXE_FUNC_BEGIN(\name)
OXE_SYM(\name):
    ldp x15, x16, [x1]
    movi v0.4s, #0
    movi v1.4s, #0
.if \n >= 3
    ldr x17, [x1, #16]
    movi v2.4s, #0
.endif
.if \n == 4
    stp x19, x20, [sp, #-16]!
    ldr x19, [x1, #24]
    movi v3.4s, #0
.endif
    adr x12, 1b
    ldr q30, [x12]
    movi v31.16b, #15
    adr x14, 90b
    add x4, x0, x2
    add x5, x4, x2
    add x6, x5, x2
.p2align 4
2:
    sdot_unpack_4rows
    sdot_blk_low x15, v0
    sdot_blk_low x16, v1
.if \n >= 3
    sdot_blk_low x17, v2
.endif
.if \n == 4
    sdot_blk_low x19, v3
.endif
    subs x2, x2, #17
    b.ne 2b
.if \n == 2
    stp q0, q1, [x3]
.elseif \n == 3
    stp q0, q1, [x3]
    str q2, [x3, #32]
.else
    stp q0, q1, [x3]
    stp q2, q3, [x3, #32]
    ldp x19, x20, [sp], #16
.endif
    ret
OXE_FUNC_END(\name)
.endm

make_up_i8_small nemo_mx_up_i8_2, 2
make_up_i8_small nemo_mx_up_i8_3, 3
make_up_i8_small nemo_mx_up_i8_4, 4

// M=5..=8: all 8 block pointers live directly in x15..x17, x19..x23 (0 stack spills!).
.macro make_up_i8_wide name, n
OXE_FUNC_BEGIN(\name)
OXE_SYM(\name):
    stp x19, x20, [sp, #-48]!
    stp x21, x22, [sp, #16]
    stp x23, x24, [sp, #32]
    stp d8, d9, [sp, #-32]!
    stp d10, d11, [sp, #16]
    ldp x15, x16, [x1]
    ldp x17, x19, [x1, #16]
    ldr x20, [x1, #32]
    movi v0.4s, #0
    movi v1.4s, #0
    movi v2.4s, #0
    movi v3.4s, #0
    movi v4.4s, #0
.if \n >= 6
    ldr x21, [x1, #40]
    movi v5.4s, #0
.endif
.if \n >= 7
    ldr x22, [x1, #48]
    movi v6.4s, #0
.endif
.if \n >= 8
    ldr x23, [x1, #56]
    movi v7.4s, #0
.endif
    adr x12, 1b
    ldr q30, [x12]
    movi v31.16b, #15
    adr x14, 90b
    add x4, x0, x2
    add x5, x4, x2
    add x6, x5, x2
.p2align 4
2:
    sdot_unpack_4rows
    sdot_blk_hi x15, v0
    sdot_blk_hi x16, v1
    sdot_blk_hi x17, v2
    sdot_blk_hi x19, v3
    sdot_blk_hi x20, v4
.if \n >= 6
    sdot_blk_hi x21, v5
.endif
.if \n >= 7
    sdot_blk_hi x22, v6
.endif
.if \n >= 8
    sdot_blk_hi x23, v7
.endif
    subs x2, x2, #17
    b.ne 2b
    stp q0, q1, [x3]
    stp q2, q3, [x3, #32]
.if \n == 5
    str q4, [x3, #64]
.elseif \n == 6
    stp q4, q5, [x3, #64]
.elseif \n == 7
    stp q4, q5, [x3, #64]
    str q6, [x3, #96]
.else
    stp q4, q5, [x3, #64]
    stp q6, q7, [x3, #96]
.endif
    ldp d10, d11, [sp, #16]
    ldp d8, d9, [sp], #32
    ldp x23, x24, [sp, #32]
    ldp x21, x22, [sp, #16]
    ldp x19, x20, [sp], #48
    ret
OXE_FUNC_END(\name)
.endm

make_up_i8_wide nemo_mx_up_i8_5, 5
make_up_i8_wide nemo_mx_up_i8_6, 6
make_up_i8_wide nemo_mx_up_i8_7, 7
make_up_i8_wide nemo_mx_up_i8_8, 8

// x1 points to K consecutive panels of P token pairs. Each pair holds
// four 2x8 activation tiles followed by two f32 scales. Row-pair dots
// stay independent until the 64-bit zip restores token-major order.
.arch armv8.2-a+i8mm
.macro mx_pair a, b
    ldp q8, q9, [x1]
    ldp q10, q11, [x1, #32]
    ldr d16, [x1, #64]
    add x1, x1, #72
    movi v12.4s, #0
    movi v13.4s, #0
    smmla v12.4s, v8.16b, v20.16b
    smmla v13.4s, v8.16b, v24.16b
    smmla v12.4s, v9.16b, v22.16b
    smmla v13.4s, v9.16b, v26.16b
    smmla v12.4s, v10.16b, v21.16b
    smmla v13.4s, v10.16b, v25.16b
    smmla v12.4s, v11.16b, v23.16b
    smmla v13.4s, v11.16b, v27.16b
    zip1 v16.4s, v16.4s, v16.4s
    scvtf v12.4s, v12.4s
    scvtf v13.4s, v13.4s
    fmul v12.4s, v12.4s, v17.4s
    fmul v13.4s, v13.4s, v18.4s
    fmul v12.4s, v12.4s, v16.4s
    fmul v13.4s, v13.4s, v16.4s
    fadd \a\().4s, \a\().4s, v12.4s
    fadd \b\().4s, \b\().4s, v13.4s
.endm

.macro mx_block pairs, off=0
    sdot_unpack_4rows x0, x4, x5, x6, 1, \off
    mx_pair v0, v1
.if \pairs >= 2
    mx_pair v2, v3
.endif
.if \pairs >= 3
    mx_pair v4, v5
.endif
.if \pairs >= 4
    mx_pair v6, v7
.endif
.endm

.macro mx_verify name, pairs
.p2align 5
OXE_FUNC_BEGIN(\name)
OXE_SYM(\name):
    stp d8, d9, [sp, #-48]!
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    adr x12, 1b
    ldr q30, [x12]
    movi v31.16b, #15
    adr x14, 90b
    add x0, x0, #1
    add x4, x0, x2
    add x5, x4, x2
    add x6, x5, x2
    movi v0.4s, #0
    movi v1.4s, #0
    movi v2.4s, #0
    movi v3.4s, #0
    movi v4.4s, #0
    movi v5.4s, #0
    movi v6.4s, #0
    movi v7.4s, #0
    cmp x2, #34
    b.lo 3f
.p2align 4
2:
    prfm pldl1keep, [x0, #136]
    prfm pldl1keep, [x4, #136]
    prfm pldl1keep, [x5, #136]
    prfm pldl1keep, [x6, #136]
    prfm pldl1keep, [x1, #576]
    mx_block \pairs
    mx_block \pairs, 17
    sub x2, x2, #34
    cmp x2, #34
    b.hs 2b
    cbz x2, 4f
3:
    mx_block \pairs
4:
    zip1 v8.2d, v0.2d, v1.2d
    zip2 v9.2d, v0.2d, v1.2d
    stp q8, q9, [x3]
.if \pairs >= 2
    zip1 v8.2d, v2.2d, v3.2d
    zip2 v9.2d, v2.2d, v3.2d
    stp q8, q9, [x3, #32]
.endif
.if \pairs >= 3
    zip1 v8.2d, v4.2d, v5.2d
    zip2 v9.2d, v4.2d, v5.2d
    stp q8, q9, [x3, #64]
.endif
.if \pairs >= 4
    zip1 v8.2d, v6.2d, v7.2d
    zip2 v9.2d, v6.2d, v7.2d
    stp q8, q9, [x3, #96]
.endif
    ldp d12, d13, [sp, #32]
    ldp d10, d11, [sp, #16]
    ldp d8, d9, [sp], #48
    ret
OXE_FUNC_END(\name)
.endm

mx_verify nemo_mx_up_i8mm_p1, 1
mx_verify nemo_mx_up_i8mm_p2, 2
mx_verify nemo_mx_up_i8mm_p3, 3
mx_verify nemo_mx_up_i8mm_p4, 4
OXE_STACK_NOTE
