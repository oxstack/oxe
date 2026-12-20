#include "../../kernels-sys/csrc/oxe_asm_macros.h"
// Raw Q6_K row x 2..8 Q8_K columns. x0 weights, x1 columns, x2 byte
// stride, x3 output row, x4 output byte stride, x5 blocks (>0), x6 T.
// v0..7 integer partials, s8..15 one-token FP32 folds. Each half-block
// stays in v16..21 for both nibbles. No decoded weight scratch.
.text
.macro decode dst, lo, hi, upper
    and v\dst\().16b, v\hi\().16b, v27.16b
    shl v\dst\().16b, v\dst\().16b, #4
    ushr v\hi\().16b, v\hi\().16b, #2
    .if \upper
        ushr v\lo\().16b, v\lo\().16b, #4
    .endif
    // Insert the low nibble, then center so the Q8_K bsum correction
    // is included exactly in each signed dot.
    bit v\dst\().16b, v\lo\().16b, v28.16b
    sub v\dst\().16b, v\dst\().16b, v29.16b
.endm

.macro dot64 ptr, acc
    ldr q31, [\ptr], #16
    movi v27.4s, #0
    movi v28.4s, #0
    sdot v27.4s, v22.16b, v31.16b
    ldr q31, [\ptr], #16
    movi v29.4s, #0
    sdot v28.4s, v23.16b, v31.16b
    ldr q31, [\ptr], #16
    movi v30.4s, #0
    sdot v29.4s, v24.16b, v31.16b
    ldr q31, [\ptr], #16
    addp v27.4s, v27.4s, v28.4s
    sdot v30.4s, v25.16b, v31.16b
    addp v29.4s, v29.4s, v30.4s
    addp v27.4s, v27.4s, v29.4s
    mla v\acc\().4s, v27.4s, v26.4s
.endm

.macro quarter upper
    movi v27.16b, #3
    movi v28.16b, #15
    movi v29.16b, #32
    ldr s26, [x15], #4
    decode 22,16,20,\upper
    decode 23,17,21,\upper
    sxtl v26.8h, v26.8b
    decode 24,18,20,\upper
    decode 25,19,21,\upper
    sxtl v26.4s, v26.4h
    dot64 x7,0
    dot64 x8,1
    cmp x6, #2
    b.eq 3f
    dot64 x9,2
    cmp x6, #3
    b.eq 3f
    dot64 x10,3
    cmp x6, #4
    b.eq 3f
    dot64 x11,4
    cmp x6, #5
    b.eq 3f
    dot64 x12,5
    cmp x6, #6
    b.eq 3f
    dot64 x13,6
    cmp x6, #7
    b.eq 3f
    dot64 x14,7
3:
.endm

.macro fold acc, sum
    ldr s17, [x16]
    add x16, x16, x2
    addv s\acc, v\acc\().4s
    fmul s17, s16, s17
    scvtf s\acc, s\acc
    fmadd s\sum, s17, s\acc, s\sum
.endm

.p2align 5
OXE_FUNC_BEGIN(fg_mtp_q6)
OXE_SYM(fg_mtp_q6):
    stp d8, d9, [sp, #-64]!
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
    movi v8.4s, #0
    movi v9.4s, #0
    movi v10.4s, #0
    movi v11.4s, #0
    movi v12.4s, #0
    movi v13.4s, #0
    movi v14.4s, #0
    movi v15.4s, #0
1:
    add x7, x1, #4
    add x8, x7, x2
    add x9, x8, x2
    add x10, x9, x2
    add x11, x10, x2
    add x12, x11, x2
    add x13, x12, x2
    add x14, x13, x2
    movi v0.4s, #0
    movi v1.4s, #0
    movi v2.4s, #0
    movi v3.4s, #0
    movi v4.4s, #0
    movi v5.4s, #0
    movi v6.4s, #0
    movi v7.4s, #0
    add x15, x0, #192
    add x16, x0, #128
    mov x17, #2
2:
    ldp q16, q17, [x0], #32
    ldp q18, q19, [x0], #32
    ldp q20, q21, [x16], #32
    quarter 0
    quarter 1
    subs x17, x17, #1
    b.ne 2b

    ldr h16, [x15]
    add x0, x15, #2
    fcvt s16, h16
    mov x16, x1
    add x1, x1, #292
    fold 0,8
    fold 1,9
    cmp x6, #2
    b.eq 4f
    fold 2,10
    cmp x6, #3
    b.eq 4f
    fold 3,11
    cmp x6, #4
    b.eq 4f
    fold 4,12
    cmp x6, #5
    b.eq 4f
    fold 5,13
    cmp x6, #6
    b.eq 4f
    fold 6,14
    cmp x6, #7
    b.eq 4f
    fold 7,15
4:
    subs x5, x5, #1
    b.ne 1b
    str s8, [x3]
    str s9, [x3, x4]
    cmp x6, #2
    b.eq 5f
    add x3, x3, x4, lsl #1
    str s10, [x3]
    cmp x6, #3
    b.eq 5f
    str s11, [x3, x4]
    cmp x6, #4
    b.eq 5f
    add x3, x3, x4, lsl #1
    str s12, [x3]
    cmp x6, #5
    b.eq 5f
    str s13, [x3, x4]
    cmp x6, #6
    b.eq 5f
    add x3, x3, x4, lsl #1
    str s14, [x3]
    cmp x6, #7
    b.eq 5f
    str s15, [x3, x4]
5:
    ldp d14, d15, [sp, #48]
    ldp d12, d13, [sp, #32]
    ldp d10, d11, [sp, #16]
    ldp d8, d9, [sp], #64
    ret
OXE_FUNC_END(fg_mtp_q6)
OXE_STACK_NOTE
