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

.macro build_scales_v17
    sub w12, w8, #1
    lsl w12, w12, #23
    lsl w13, w14, w8
    cmp w8, #2
    csel w12, w13, w12, lo
    fmov s17, w12
    sub w12, w9, #1
    lsl w12, w12, #23
    lsl w13, w14, w9
    cmp w9, #2
    csel w12, w13, w12, lo
    ins v17.s[1], w12
    sub w12, w10, #1
    lsl w12, w12, #23
    lsl w13, w14, w10
    cmp w10, #2
    csel w12, w13, w12, lo
    ins v17.s[2], w12
    sub w12, w11, #1
    lsl w12, w12, #23
    lsl w13, w14, w11
    cmp w11, #2
    csel w12, w13, w12, lo
    ins v17.s[3], w12
.endm

.macro sdot_unpack_4rows
    ldrb w8, [x0], #1
    ldr q16, [x0], #16
    ldrb w9, [x4], #1
    ldr q17, [x4], #16
    ldrb w10, [x5], #1
    ldr q18, [x5], #16
    ldrb w11, [x6], #1
    ldr q19, [x6], #16
    and v20.16b, v16.16b, v31.16b
    ushr v21.16b, v16.16b, #4
    and v22.16b, v17.16b, v31.16b
    ushr v23.16b, v17.16b, #4
    and v24.16b, v18.16b, v31.16b
    ushr v25.16b, v18.16b, #4
    and v26.16b, v19.16b, v31.16b
    ushr v27.16b, v19.16b, #4
    tbl v20.16b, {v30.16b}, v20.16b
    tbl v21.16b, {v30.16b}, v21.16b
    tbl v22.16b, {v30.16b}, v22.16b
    tbl v23.16b, {v30.16b}, v23.16b
    tbl v24.16b, {v30.16b}, v24.16b
    tbl v25.16b, {v30.16b}, v25.16b
    tbl v26.16b, {v30.16b}, v26.16b
    tbl v27.16b, {v30.16b}, v27.16b
    build_scales_v17
.endm

// Accumulate one q8::Block (36 bytes: 32 i8 values + f32 scale at +32)
// into acc using unpacked weights v20..v27 and scales v17.
// Exact separate fmul (by weight scale), fmul (by input scale), fadd ordering.
.macro sdot_blk_low bptr, acc, planar=0
    ldp q28, q29, [\bptr]
.if \planar
    ldr s16, [x7], #4
    add \bptr, \bptr, #32
.else
    ldr s16, [\bptr, #32]
    add \bptr, \bptr, #36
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

// Public GEMV takes separate byte and multiplier slices. Keep their
// cursors independent instead of repacking them into 36-byte blocks.
// x0 weights, x1 bytes, x2 stride, x3 sums, x4 scales, x5 row pitch
// (zero aliases the final single row without loading any padding).
OXE_FUNC_BEGIN(nemo_mx_i8_planar)
OXE_SYM(nemo_mx_i8_planar):
    adr x12, 1b
    ldr q30, [x12]
    movi v31.16b, #15
    mov w14, #0x200000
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

// M=1: x0 w (4 rows), x1 blocks (*const q8::Block), x2 stride (>0, mult of 17), x3 dst (4 f32)
// A single trailing row aliases all four source cursors. Only lane zero
// is consumed. The reduction order and block bounds are identical.
OXE_FUNC_BEGIN(nemo_mx_up_i8_1_tail)
OXE_SYM(nemo_mx_up_i8_1_tail):
    adr x12, 1b
    ldr q30, [x12]
    movi v31.16b, #15
    mov w14, #0x200000
    mov x4, x0
    mov x5, x0
    mov x6, x0
    b 79f
OXE_FUNC_END(nemo_mx_up_i8_1_tail)

OXE_FUNC_BEGIN(nemo_mx_up_i8_1)
OXE_SYM(nemo_mx_up_i8_1):
    adr x12, 1b
    ldr q30, [x12]
    movi v31.16b, #15
    mov w14, #0x200000
    add x4, x0, x2
    add x5, x4, x2
    add x6, x5, x2
79:
    movi v0.4s, #0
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
    mov w14, #0x200000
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
    mov w14, #0x200000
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
OXE_STACK_NOTE
