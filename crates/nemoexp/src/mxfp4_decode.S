#include "../../kernels-sys/csrc/oxe_asm_macros.h"

.text
.p2align 4
1:
// High FP16 bytes of doubled E2M1, including negative zero.
.byte 0,0x3c,0x40,0x42,0x44,0x46,0x48,0x4a,0x80,0xbc,0xc0,0xc2,0xc4,0xc6,0xc8,0xca

.macro constants
    adr x12, 1b
    ldr q30, [x12]
    movi v31.16b, #15
    movi v29.16b, #128
.endm

// Fifteen tables for the exponents whose doubled E2M1 values
// all fit in the high byte of a normal half. Preserve negative zero.
.p2align 4
7:
.irp d,56,52,48,44,40,36,32,28,24,20,16,12,8,4,0
.byte 0,0x3c-\d,0x40-\d,0x42-\d,0x44-\d,0x46-\d,0x48-\d,0x4a-\d
.byte 0x80,0xbc-\d,0xc0-\d,0xc2-\d,0xc4-\d,0xc6-\d,0xc8-\d,0xca-\d
.endr


// Cold exact FP32 decode + ordered accumulate for one row block at [ptr] (17 bytes).
// Clobbers w6, w10, w11, w12, v4..v7, v24..v28; leaves v0..v3 (other lanes), v29..v31 untouched.
.macro up1_cold_row ptr, xptr, acc, lut, two_m21
    ldrb w6, [\ptr], #1
    ldr q4, [\ptr], #16
    sub w10, w6, #1
    lsl w10, w10, #23
    lsl w11, \two_m21, w6
    cmp w6, #2
    csel w10, w11, w10, lo
    dup v29.4s, w10
    and v6.16b, v4.16b, v31.16b
    ushr v7.16b, v4.16b, #4
    tbl v6.16b, {\lut\().16b}, v6.16b
    tbl v7.16b, {\lut\().16b}, v7.16b
    shll v24.8h, v6.8b, #8
    ldp q26, q27, [\xptr]
    fcvtl v4.4s, v24.4h
    fmul v4.4s, v4.4s, v29.4s
    fmul v4.4s, v4.4s, v26.4s
    fadd \acc\().4s, \acc\().4s, v4.4s
    fcvtl2 v4.4s, v24.8h
    fmul v4.4s, v4.4s, v29.4s
    fmul v4.4s, v4.4s, v27.4s
    fadd \acc\().4s, \acc\().4s, v4.4s
    shll2 v24.8h, v6.16b, #8
    ldp q26, q27, [\xptr, #32]
    fcvtl v4.4s, v24.4h
    fmul v4.4s, v4.4s, v29.4s
    fmul v4.4s, v4.4s, v26.4s
    fadd \acc\().4s, \acc\().4s, v4.4s
    fcvtl2 v4.4s, v24.8h
    fmul v4.4s, v4.4s, v29.4s
    fmul v4.4s, v4.4s, v27.4s
    fadd \acc\().4s, \acc\().4s, v4.4s
    shll v24.8h, v7.8b, #8
    ldp q26, q27, [\xptr, #64]
    fcvtl v4.4s, v24.4h
    fmul v4.4s, v4.4s, v29.4s
    fmul v4.4s, v4.4s, v26.4s
    fadd \acc\().4s, \acc\().4s, v4.4s
    fcvtl2 v4.4s, v24.8h
    fmul v4.4s, v4.4s, v29.4s
    fmul v4.4s, v4.4s, v27.4s
    fadd \acc\().4s, \acc\().4s, v4.4s
    shll2 v24.8h, v7.16b, #8
    ldp q26, q27, [\xptr, #96]
    fcvtl v4.4s, v24.4h
    fmul v4.4s, v4.4s, v29.4s
    fmul v4.4s, v4.4s, v26.4s
    fadd \acc\().4s, \acc\().4s, v4.4s
    fcvtl2 v4.4s, v24.8h
    fmul v4.4s, v4.4s, v29.4s
    fmul v4.4s, v4.4s, v27.4s
    fadd \acc\().4s, \acc\().4s, v4.4s
.endm

// Build 4 FP32 scale(e) values into vreg from [ptr + off]. Clobbers w15..w17.
.macro load_f32_scale4_dec vreg, ptr, off, two_m21
    ldrb w15, [\ptr, #(\off)]
    sub w16, w15, #1
    lsl w16, w16, #23
    lsl w17, \two_m21, w15
    cmp w15, #2
    csel w16, w17, w16, lo
    ins \vreg\().s[0], w16
    ldrb w15, [\ptr, #(\off + 1)]
    sub w16, w15, #1
    lsl w16, w16, #23
    lsl w17, \two_m21, w15
    cmp w15, #2
    csel w16, w17, w16, lo
    ins \vreg\().s[1], w16
    ldrb w15, [\ptr, #(\off + 2)]
    sub w16, w15, #1
    lsl w16, w16, #23
    lsl w17, \two_m21, w15
    cmp w15, #2
    csel w16, w17, w16, lo
    ins \vreg\().s[2], w16
    ldrb w15, [\ptr, #(\off + 3)]
    sub w16, w15, #1
    lsl w16, w16, #23
    lsl w17, \two_m21, w15
    cmp w15, #2
    csel w16, w17, w16, lo
    ins \vreg\().s[3], w16
.endm

.macro step cvt, kind, input
    \cvt v4.4s, v24.\kind
    \cvt v5.4s, v25.\kind
    \cvt v6.4s, v26.\kind
    \cvt v7.4s, v27.\kind
    fmul v4.4s, v4.4s, \input\().4s
    fmul v5.4s, v5.4s, \input\().4s
    fmul v6.4s, v6.4s, \input\().4s
    fmul v7.4s, v7.4s, \input\().4s
    fadd v0.4s, v0.4s, v4.4s
    fadd v1.4s, v1.4s, v5.4s
    fadd v2.4s, v2.4s, v6.4s
    fadd v3.4s, v3.4s, v7.4s
.endm

.macro up_half a, b, c, d, op, kind
    \op v24.8h, \a\().\kind, #8
    \op v25.8h, \b\().\kind, #8
    \op v26.8h, \c\().\kind, #8
    \op v27.8h, \d\().\kind, #8
    ldp q28, q29, [x1], #32
    step fcvtl, 4h, v28
    step fcvtl2, 8h, v29
.endm

// x0..x3: independent rows, x4: input, x5: row bytes, x6: four sums.
// Join the contiguous kernel after cursor setup, including its exact reduction.
OXE_FUNC_BEGIN(mxfp4_up_rows_4ptr)
OXE_SYM(mxfp4_up_rows_4ptr):
    mov x7, x4
    mov x4, x1
    mov x1, x7
    mov x7, x5
    mov x5, x2
    mov x2, x7
    mov x7, x6
    mov x8, x3
    mov x3, x7
    movi v31.16b, #15
    adr x7, 7b
    b 79f
OXE_FUNC_END(mxfp4_up_rows_4ptr)

// Four rows share a single token. Handles all exponents e=0..=255 inline (always returns 1).
// A single trailing row aliases all four source cursors. Only lane zero
// is consumed. The reduction order and block bounds are identical.
OXE_FUNC_BEGIN(nemo_mx_up1_tail)
OXE_SYM(nemo_mx_up1_tail):
    movi v31.16b, #15
    adr x7, 7b
    mov x4, x0
    mov x5, x0
    mov x8, x0
    b 79f
OXE_FUNC_END(nemo_mx_up1_tail)

OXE_FUNC_BEGIN(nemo_mx_up1)
OXE_SYM(nemo_mx_up1):
    movi v31.16b, #15
    adr x7, 7b
    add x4, x0, x2
    add x5, x4, x2
    add x8, x5, x2
79:
    movi v0.4s, #0
    movi v1.4s, #0
    movi v2.4s, #0
    movi v3.4s, #0
2:
    ldrb w10, [x0]
    ldrb w11, [x4]
    ldrb w12, [x5]
    ldrb w13, [x8]
3:
    .macro decode_next ptr, exp, lo, hi, fail
    sub w6, \exp, #114
    ldr q4, [\ptr, #1]
    add \ptr, \ptr, #17
    cmp w6, #14
    b.hi \fail
    ldr q5, [x7, x6, lsl #4]
    and v6.16b, v4.16b, v31.16b
    ushr v7.16b, v4.16b, #4
    tbl \lo\().16b, {v5.16b}, v6.16b
    tbl \hi\().16b, {v5.16b}, v7.16b
    .endm
    decode_next x0, w10, v16, v17, 80f
    decode_next x4, w11, v18, v19, 81f
    decode_next x5, w12, v20, v21, 82f
    decode_next x8, w13, v22, v23, 83f
    subs x2, x2, #17
    b.eq 4f
    // Fetch the next exponent quartet before the current FP32 reduction.
    ldrb w10, [x0]
    ldrb w11, [x4]
    ldrb w12, [x5]
    ldrb w13, [x8]
4:
    up_half v16, v18, v20, v22, shll, 8b
    up_half v16, v18, v20, v22, shll2, 16b
    up_half v17, v19, v21, v23, shll, 8b
    up_half v17, v19, v21, v23, shll2, 16b
    b.ne 3b
6:
    faddp v0.4s, v0.4s, v1.4s
    faddp v2.4s, v2.4s, v3.4s
    faddp v0.4s, v0.4s, v2.4s
    str q0, [x3]
    mov w0, #1
    ret
80:
    sub x0, x0, #17
    b 84f
81:
    sub x0, x0, #17
    sub x4, x4, #17
    b 84f
82:
    sub x0, x0, #17
    sub x4, x4, #17
    sub x5, x5, #17
    b 84f
83:
    sub x0, x0, #17
    sub x4, x4, #17
    sub x5, x5, #17
    sub x8, x8, #17
84:
    adr x9, 1b
    ldr q30, [x9]
    mov w9, #0x200000
    up1_cold_row x0, x1, v0, v30, w9
    up1_cold_row x4, x1, v1, v30, w9
    up1_cold_row x5, x1, v2, v30, w9
    up1_cold_row x8, x1, v3, v30, w9
    add x1, x1, #128
    subs x2, x2, #17
    b.ne 2b
    b 6b
OXE_FUNC_END(nemo_mx_up1)

.macro expand_half src, op, kind, a, b, tmp=v7
    \op \tmp\().8h, \src\().\kind, #8
    fcvtl \a\().4s, \tmp\().4h
    fcvtl2 \b\().4s, \tmp\().8h
.endm

// x0 scales, x1 codes, x2 masks, x3 block count, x4 outputs,
// x5 activations, x6 destination.
OXE_FUNC_BEGIN(nemo_mx_down)
OXE_SYM(nemo_mx_down):
    constants
    lsr x8, x4, #1
    movi v16.4s, #0
    movi v17.4s, #0
    movi v18.4s, #0
    movi v19.4s, #0
    movi v20.4s, #0
    movi v21.4s, #0
    movi v22.4s, #0
    movi v23.4s, #0
    mov x9, #0
2:
    ldr w10, [x2], #4
    cbz w10, 6f
    ldp q0, q1, [x0]
    sub v0.16b, v29.16b, v0.16b
    sub v1.16b, v29.16b, v1.16b
    umax v2.16b, v0.16b, v1.16b
    umaxv b2, v2.16b
    umov w11, v2.b[0]
    cmp w11, #14
    b.hi 9f
    shl v0.16b, v0.16b, #2
    shl v1.16b, v1.16b, #2
3:
    rbit w11, w10
    sub w12, w10, #1
    clz w11, w11
    and w10, w10, w12
    add x11, x11, x9
    madd x12, x11, x8, x1
    ldr q2, [x12]
    and v3.16b, v2.16b, v31.16b
    ushr v4.16b, v2.16b, #4
    tbl v3.16b, {v30.16b}, v3.16b
    tbl v4.16b, {v30.16b}, v4.16b
    cmeq v5.16b, v3.16b, v29.16b
    cmeq v6.16b, v4.16b, v29.16b
    bic v5.16b, v0.16b, v5.16b
    bic v6.16b, v1.16b, v6.16b
    uqsub v3.16b, v3.16b, v5.16b
    uqsub v4.16b, v4.16b, v6.16b
    expand_half v3, shll, 8b, v24, v25
    expand_half v3, shll2, 16b, v26, v27
    expand_half v4, shll, 8b, v2, v3
    expand_half v4, shll2, 16b, v5, v6
    ldr s7, [x5, x11, lsl #2]
    // Separate roundings are required for strict decoding.
    fmul v28.4s, v24.4s, v7.s[0]
    fadd v16.4s, v16.4s, v28.4s
    fmul v28.4s, v25.4s, v7.s[0]
    fadd v17.4s, v17.4s, v28.4s
    fmul v28.4s, v26.4s, v7.s[0]
    fadd v18.4s, v18.4s, v28.4s
    fmul v28.4s, v27.4s, v7.s[0]
    fadd v19.4s, v19.4s, v28.4s
    fmul v28.4s, v2.4s, v7.s[0]
    fadd v20.4s, v20.4s, v28.4s
    fmul v28.4s, v3.4s, v7.s[0]
    fadd v21.4s, v21.4s, v28.4s
    fmul v28.4s, v5.4s, v7.s[0]
    fadd v22.4s, v22.4s, v28.4s
    fmul v28.4s, v6.4s, v7.s[0]
    fadd v23.4s, v23.4s, v28.4s
    cbnz w10, 3b
6:
    add x9, x9, #32
    add x0, x0, x4
    subs x3, x3, #1
    b.ne 2b
    stp q16, q17, [x6]
    stp q18, q19, [x6, #32]
    stp q20, q21, [x6, #64]
    stp q22, q23, [x6, #96]
    mov w0, #1
    ret
9:
    mov w14, #0x200000
90:
    rbit w11, w10
    sub w12, w10, #1
    clz w11, w11
    and w10, w10, w12
    add x11, x11, x9
    madd x12, x11, x8, x1
    ldr q2, [x12]
    ldr s7, [x5, x11, lsl #2]
    and v3.16b, v2.16b, v31.16b
    ushr v4.16b, v2.16b, #4
    tbl v3.16b, {v30.16b}, v3.16b
    tbl v4.16b, {v30.16b}, v4.16b
    shll v5.8h, v3.8b, #8
    fcvtl v0.4s, v5.4h
    load_f32_scale4_dec v6, x0, 0, w14
    fmul v0.4s, v0.4s, v6.4s
    fmul v0.4s, v0.4s, v7.s[0]
    fadd v16.4s, v16.4s, v0.4s
    fcvtl2 v0.4s, v5.8h
    load_f32_scale4_dec v6, x0, 4, w14
    fmul v0.4s, v0.4s, v6.4s
    fmul v0.4s, v0.4s, v7.s[0]
    fadd v17.4s, v17.4s, v0.4s
    shll2 v5.8h, v3.16b, #8
    fcvtl v0.4s, v5.4h
    load_f32_scale4_dec v6, x0, 8, w14
    fmul v0.4s, v0.4s, v6.4s
    fmul v0.4s, v0.4s, v7.s[0]
    fadd v18.4s, v18.4s, v0.4s
    fcvtl2 v0.4s, v5.8h
    load_f32_scale4_dec v6, x0, 12, w14
    fmul v0.4s, v0.4s, v6.4s
    fmul v0.4s, v0.4s, v7.s[0]
    fadd v19.4s, v19.4s, v0.4s
    shll v5.8h, v4.8b, #8
    fcvtl v0.4s, v5.4h
    load_f32_scale4_dec v6, x0, 16, w14
    fmul v0.4s, v0.4s, v6.4s
    fmul v0.4s, v0.4s, v7.s[0]
    fadd v20.4s, v20.4s, v0.4s
    fcvtl2 v0.4s, v5.8h
    load_f32_scale4_dec v6, x0, 20, w14
    fmul v0.4s, v0.4s, v6.4s
    fmul v0.4s, v0.4s, v7.s[0]
    fadd v21.4s, v21.4s, v0.4s
    shll2 v5.8h, v4.16b, #8
    fcvtl v0.4s, v5.4h
    load_f32_scale4_dec v6, x0, 24, w14
    fmul v0.4s, v0.4s, v6.4s
    fmul v0.4s, v0.4s, v7.s[0]
    fadd v22.4s, v22.4s, v0.4s
    fcvtl2 v0.4s, v5.8h
    load_f32_scale4_dec v6, x0, 28, w14
    fmul v0.4s, v0.4s, v6.4s
    fmul v0.4s, v0.4s, v7.s[0]
    fadd v23.4s, v23.4s, v0.4s
    cbnz w10, 90b
    b 6b
OXE_FUNC_END(nemo_mx_down)

// Decode one block for eight FP32 tokens. The common exponents use the
// up1 tables. Other blocks take the full FP32 scale path before joining
// the same ordered multiply/add sequence.
.macro weights8 table
    and v25.16b, v27.16b, v31.16b
    ushr v24.16b, v27.16b, #4
    tbl v25.16b, {\table\().16b}, v25.16b
    tbl v24.16b, {\table\().16b}, v24.16b
    expand_half v25, shll, 8b, v16, v17, v26
    expand_half v25, shll2, 16b, v18, v19, v26
    expand_half v24, shll, 8b, v20, v21, v26
    expand_half v24, shll2, 16b, v22, v23, v26
.endm

.macro eight_pair ptr, acc, lo, hi
    ldp q24, q25, [\ptr], #32
    fmul v24.4s, \lo\().4s, v24.4s
    fmul v25.4s, \hi\().4s, v25.4s
    fadd \acc\().4s, \acc\().4s, v24.4s
    fadd \acc\().4s, \acc\().4s, v25.4s
.endm

.macro tokens_n n, lo, hi
    eight_pair x4, v0, \lo, \hi
    eight_pair x5, v1, \lo, \hi
.if \n >= 3
    eight_pair x6, v2, \lo, \hi
.endif
.if \n >= 4
    eight_pair x7, v3, \lo, \hi
.endif
.if \n >= 5
    eight_pair x8, v4, \lo, \hi
.endif
.if \n >= 6
    eight_pair x9, v5, \lo, \hi
.endif
.if \n >= 7
    eight_pair x10, v6, \lo, \hi
.endif
.if \n >= 8
    eight_pair x11, v7, \lo, \hi
.endif
.endm

// x0 codes, x1 input pointer array, x2 positive block count, x3 sums
.macro make_up_n name, n
OXE_FUNC_BEGIN(\name)
OXE_SYM(\name):
    adr x16, 7b
    adr x12, 1b
    ldr q30, [x12]
    movi v31.16b, #15
    ldp x4, x5, [x1]
    movi v0.4s, #0
    movi v1.4s, #0
.if \n == 3
    ldr x6, [x1, #16]
    movi v2.4s, #0
.elseif \n >= 4
    ldp x6, x7, [x1, #16]
    movi v2.4s, #0
    movi v3.4s, #0
.endif
.if \n == 5
    ldr x8, [x1, #32]
    movi v4.4s, #0
.elseif \n >= 6
    ldp x8, x9, [x1, #32]
    movi v4.4s, #0
    movi v5.4s, #0
.endif
.if \n == 7
    ldr x10, [x1, #48]
    movi v6.4s, #0
.elseif \n == 8
    ldp x10, x11, [x1, #48]
    movi v6.4s, #0
    movi v7.4s, #0
.endif
    mov w14, #0x200000
#ifdef NEMO_MXFP4_LOAD_PAIR
    ldur q27, [x0, #1]
    ldrb w12, [x0], #17
#else
    ldrb w12, [x0], #1
    ldr q27, [x0], #16
#endif
.p2align 4
2:
    sub w13, w12, #114
    cmp w13, #14
    b.hi 3f
    ldr q28, [x16, x13, lsl #4]
    weights8 v28
4:
    // Stage the next exponent and codes while v16-v23 hold this block.
    // tokens_n leaves NZCV intact for the back edge. Never read past K.
    subs x2, x2, #1
    b.eq 5f
#ifdef NEMO_MXFP4_LOAD_PAIR
    ldur q27, [x0, #1]
    ldrb w12, [x0], #17
#else
    ldrb w12, [x0], #1
    ldr q27, [x0], #16
#endif
5:
    tokens_n \n, v16, v17
    tokens_n \n, v18, v19
    tokens_n \n, v20, v21
    tokens_n \n, v22, v23
    b.ne 2b
.if \n == 2
    faddp v0.4s, v0.4s, v1.4s
    faddp v0.4s, v0.4s, v0.4s
    str d0, [x3]
.elseif \n == 3
    faddp v0.4s, v0.4s, v1.4s
    faddp v2.4s, v2.4s, v2.4s
    faddp v0.4s, v0.4s, v2.4s
    str d0, [x3]
    umov w12, v0.s[2]
    str w12, [x3, #8]
.elseif \n == 4
    faddp v0.4s, v0.4s, v1.4s
    faddp v2.4s, v2.4s, v3.4s
    faddp v0.4s, v0.4s, v2.4s
    str q0, [x3]
.elseif \n == 5
    faddp v0.4s, v0.4s, v1.4s
    faddp v2.4s, v2.4s, v3.4s
    faddp v0.4s, v0.4s, v2.4s
    str q0, [x3]
    faddp v4.4s, v4.4s, v4.4s
    faddp v4.4s, v4.4s, v4.4s
    str s4, [x3, #16]
.elseif \n == 6
    faddp v0.4s, v0.4s, v1.4s
    faddp v2.4s, v2.4s, v3.4s
    faddp v0.4s, v0.4s, v2.4s
    str q0, [x3]
    faddp v4.4s, v4.4s, v5.4s
    faddp v4.4s, v4.4s, v4.4s
    str d4, [x3, #16]
.elseif \n == 7
    faddp v0.4s, v0.4s, v1.4s
    faddp v2.4s, v2.4s, v3.4s
    faddp v0.4s, v0.4s, v2.4s
    str q0, [x3]
    faddp v4.4s, v4.4s, v5.4s
    faddp v6.4s, v6.4s, v6.4s
    faddp v4.4s, v4.4s, v6.4s
    str d4, [x3, #16]
    umov w12, v4.s[2]
    str w12, [x3, #24]
.else
    faddp v0.4s, v0.4s, v1.4s
    faddp v2.4s, v2.4s, v3.4s
    faddp v0.4s, v0.4s, v2.4s
    str q0, [x3]
    faddp v4.4s, v4.4s, v5.4s
    faddp v6.4s, v6.4s, v7.4s
    faddp v4.4s, v4.4s, v6.4s
    str q4, [x3, #16]
.endif
    ret
3:
    weights8 v30
    // scale(e) uses subnormal powers for e=0,1.
    sub w13, w12, #1
    lsl w13, w13, #23
    lsl w15, w14, w12
    cmp w12, #2
    csel w13, w15, w13, lo
    dup v29.4s, w13
    fmul v16.4s, v16.4s, v29.4s
    fmul v17.4s, v17.4s, v29.4s
    fmul v18.4s, v18.4s, v29.4s
    fmul v19.4s, v19.4s, v29.4s
    fmul v20.4s, v20.4s, v29.4s
    fmul v21.4s, v21.4s, v29.4s
    fmul v22.4s, v22.4s, v29.4s
    fmul v23.4s, v23.4s, v29.4s
    b 4b
OXE_FUNC_END(\name)
.endm

make_up_n nemo_mxfp4_up2, 2
make_up_n nemo_mxfp4_up3, 3
make_up_n nemo_mxfp4_up4, 4
make_up_n nemo_mxfp4_up5, 5
make_up_n nemo_mxfp4_up6, 6
make_up_n nemo_mxfp4_up7, 7
make_up_n nemo_mxfp4_up8, 8

// Multi-row shared-token W_up kernels for M=2,3,4. Inline cold FP32 scale(e)
// path handles any exponent outside [114, 128] so every kernel always returns 1.
.macro up_row_dec lo, hi, regsc, regq, fail=9f
    sub w15, \regsc, #114
    cmp w15, #14
    b.hi \fail
    ldr q28, [x16, x15, lsl #4]
    and v24.16b, \regq\().16b, v31.16b
    ushr v25.16b, \regq\().16b, #4
    tbl \lo\().16b, {v28.16b}, v24.16b
    tbl \hi\().16b, {v28.16b}, v25.16b
.endm

.macro up_dec_load ptr, lo, hi, fail=9f
#ifdef NEMO_MXFP4_LOAD_PAIR
    ldur q26, [\ptr, #1]
    ldrb w12, [\ptr], #17
#else
    ldrb w12, [\ptr], #1
    ldr q26, [\ptr], #16
#endif
    up_row_dec \lo, \hi, w12, v26, \fail
.endm

// Cold exact FP32 decode + ordered accumulate for one row block at [rptr] (17 bytes)
// across 1 token (xptr, acc). Does NOT advance xptr. Clobbers w12..w15, v24..v30.
.macro cold_row_tok rptr, xptr, acc, lut, two_m21
    ldrb w12, [\rptr]
    ldr q24, [\rptr, #1]
    sub w13, w12, #1
    lsl w13, w13, #23
    lsl w14, \two_m21, w12
    cmp w12, #2
    csel w13, w14, w13, lo
    dup v29.4s, w13
    and v25.16b, v24.16b, v31.16b
    ushr v26.16b, v24.16b, #4
    tbl v25.16b, {\lut\().16b}, v25.16b
    tbl v26.16b, {\lut\().16b}, v26.16b
    shll v24.8h, v25.8b, #8
    ldp q27, q28, [\xptr]
    fcvtl v30.4s, v24.4h
    fmul v30.4s, v30.4s, v29.4s
    fmul v30.4s, v30.4s, v27.4s
    fadd \acc\().4s, \acc\().4s, v30.4s
    fcvtl2 v30.4s, v24.8h
    fmul v30.4s, v30.4s, v29.4s
    fmul v30.4s, v30.4s, v28.4s
    fadd \acc\().4s, \acc\().4s, v30.4s
    shll2 v24.8h, v25.16b, #8
    ldp q27, q28, [\xptr, #32]
    fcvtl v30.4s, v24.4h
    fmul v30.4s, v30.4s, v29.4s
    fmul v30.4s, v30.4s, v27.4s
    fadd \acc\().4s, \acc\().4s, v30.4s
    fcvtl2 v30.4s, v24.8h
    fmul v30.4s, v30.4s, v29.4s
    fmul v30.4s, v30.4s, v28.4s
    fadd \acc\().4s, \acc\().4s, v30.4s
    shll v24.8h, v26.8b, #8
    ldp q27, q28, [\xptr, #64]
    fcvtl v30.4s, v24.4h
    fmul v30.4s, v30.4s, v29.4s
    fmul v30.4s, v30.4s, v27.4s
    fadd \acc\().4s, \acc\().4s, v30.4s
    fcvtl2 v30.4s, v24.8h
    fmul v30.4s, v30.4s, v29.4s
    fmul v30.4s, v30.4s, v28.4s
    fadd \acc\().4s, \acc\().4s, v30.4s
    shll2 v24.8h, v26.16b, #8
    ldp q27, q28, [\xptr, #96]
    fcvtl v30.4s, v24.4h
    fmul v30.4s, v30.4s, v29.4s
    fmul v30.4s, v30.4s, v27.4s
    fadd \acc\().4s, \acc\().4s, v30.4s
    fcvtl2 v30.4s, v24.8h
    fmul v30.4s, v30.4s, v29.4s
    fmul v30.4s, v30.4s, v28.4s
    fadd \acc\().4s, \acc\().4s, v30.4s
.endm

.macro u24_half a, b, c, d, op, kind
    \op v24.8h, \a\().\kind, #8
    \op v25.8h, \b\().\kind, #8
    \op v26.8h, \c\().\kind, #8
    \op v27.8h, \d\().\kind, #8
    ldr q28, [x4], #16
    ldr q29, [x5], #16
    fcvtl v30.4s, v24.4h
    fmul v8.4s, v30.4s, v28.4s
    fmul v9.4s, v30.4s, v29.4s
    fadd v0.4s, v0.4s, v8.4s
    fadd v4.4s, v4.4s, v9.4s
    fcvtl v30.4s, v25.4h
    fmul v8.4s, v30.4s, v28.4s
    fmul v9.4s, v30.4s, v29.4s
    fadd v1.4s, v1.4s, v8.4s
    fadd v5.4s, v5.4s, v9.4s
    fcvtl v30.4s, v26.4h
    fmul v8.4s, v30.4s, v28.4s
    fmul v9.4s, v30.4s, v29.4s
    fadd v2.4s, v2.4s, v8.4s
    fadd v6.4s, v6.4s, v9.4s
    fcvtl v30.4s, v27.4h
    fmul v8.4s, v30.4s, v28.4s
    fmul v9.4s, v30.4s, v29.4s
    fadd v3.4s, v3.4s, v8.4s
    fadd v7.4s, v7.4s, v9.4s
    ldr q28, [x4], #16
    ldr q29, [x5], #16
    fcvtl2 v30.4s, v24.8h
    fmul v8.4s, v30.4s, v28.4s
    fmul v9.4s, v30.4s, v29.4s
    fadd v0.4s, v0.4s, v8.4s
    fadd v4.4s, v4.4s, v9.4s
    fcvtl2 v30.4s, v25.8h
    fmul v8.4s, v30.4s, v28.4s
    fmul v9.4s, v30.4s, v29.4s
    fadd v1.4s, v1.4s, v8.4s
    fadd v5.4s, v5.4s, v9.4s
    fcvtl2 v30.4s, v26.8h
    fmul v8.4s, v30.4s, v28.4s
    fmul v9.4s, v30.4s, v29.4s
    fadd v2.4s, v2.4s, v8.4s
    fadd v6.4s, v6.4s, v9.4s
    fcvtl2 v30.4s, v27.8h
    fmul v8.4s, v30.4s, v28.4s
    fmul v9.4s, v30.4s, v29.4s
    fadd v3.4s, v3.4s, v8.4s
    fadd v7.4s, v7.4s, v9.4s
.endm

.macro u32_half ra, rb, op, kind
    \op v20.8h, \ra\().\kind, #8
    \op v21.8h, \rb\().\kind, #8
    fcvtl v22.4s, v20.4h
    fcvtl v23.4s, v21.4h
    ldp q24, q25, [x4], #32
    fmul v28.4s, v22.4s, v24.4s
    fadd v0.4s, v0.4s, v28.4s
    fmul v29.4s, v23.4s, v24.4s
    fadd v3.4s, v3.4s, v29.4s
    ldp q24, q28, [x5], #32
    fmul v29.4s, v22.4s, v24.4s
    fadd v1.4s, v1.4s, v29.4s
    fmul v30.4s, v23.4s, v24.4s
    fadd v4.4s, v4.4s, v30.4s
    ldp q24, q29, [x6], #32
    fmul v22.4s, v22.4s, v24.4s
    fadd v2.4s, v2.4s, v22.4s
    fmul v23.4s, v23.4s, v24.4s
    fadd v5.4s, v5.4s, v23.4s
    fcvtl2 v22.4s, v20.8h
    fcvtl2 v23.4s, v21.8h
    fmul v24.4s, v22.4s, v25.4s
    fadd v0.4s, v0.4s, v24.4s
    fmul v25.4s, v23.4s, v25.4s
    fadd v3.4s, v3.4s, v25.4s
    fmul v24.4s, v22.4s, v28.4s
    fadd v1.4s, v1.4s, v24.4s
    fmul v25.4s, v23.4s, v28.4s
    fadd v4.4s, v4.4s, v25.4s
    fmul v24.4s, v22.4s, v29.4s
    fadd v2.4s, v2.4s, v24.4s
    fmul v25.4s, v23.4s, v29.4s
    fadd v5.4s, v5.4s, v25.4s
.endm

.macro u42_half ra, rb, op, kind
    \op v20.8h, \ra\().\kind, #8
    \op v21.8h, \rb\().\kind, #8
    fcvtl v22.4s, v20.4h
    fcvtl v23.4s, v21.4h
    ldp q24, q25, [x4], #32
    fmul v28.4s, v22.4s, v24.4s
    fadd v0.4s, v0.4s, v28.4s
    fmul v29.4s, v23.4s, v24.4s
    fadd v4.4s, v4.4s, v29.4s
    ldp q24, q28, [x5], #32
    fmul v29.4s, v22.4s, v24.4s
    fadd v1.4s, v1.4s, v29.4s
    fmul v30.4s, v23.4s, v24.4s
    fadd v5.4s, v5.4s, v30.4s
    ldp q24, q29, [x6], #32
    fmul v30.4s, v22.4s, v24.4s
    fadd v2.4s, v2.4s, v30.4s
    fmul v24.4s, v23.4s, v24.4s
    fadd v6.4s, v6.4s, v24.4s
    ldp q24, q30, [x7], #32
    fmul v22.4s, v22.4s, v24.4s
    fadd v3.4s, v3.4s, v22.4s
    fmul v23.4s, v23.4s, v24.4s
    fadd v7.4s, v7.4s, v23.4s
    fcvtl2 v22.4s, v20.8h
    fcvtl2 v23.4s, v21.8h
    fmul v24.4s, v22.4s, v25.4s
    fadd v0.4s, v0.4s, v24.4s
    fmul v25.4s, v23.4s, v25.4s
    fadd v4.4s, v4.4s, v25.4s
    fmul v24.4s, v22.4s, v28.4s
    fadd v1.4s, v1.4s, v24.4s
    fmul v25.4s, v23.4s, v28.4s
    fadd v5.4s, v5.4s, v25.4s
    fmul v24.4s, v22.4s, v29.4s
    fadd v2.4s, v2.4s, v24.4s
    fmul v25.4s, v23.4s, v29.4s
    fadd v6.4s, v6.4s, v25.4s
    fmul v24.4s, v22.4s, v30.4s
    fadd v3.4s, v3.4s, v24.4s
    fmul v25.4s, v23.4s, v30.4s
    fadd v7.4s, v7.4s, v25.4s
.endm

// x0 four consecutive rows, x1 two input pointers, x2 positive block count,
// x3 eight sums (y[0..4] = token 0 rows 0..3, y[4..8] = token 1 rows 0..3).
OXE_FUNC_BEGIN(nemo_mxfp4_up2_4r)
OXE_SYM(nemo_mxfp4_up2_4r):
    stp d8, d9, [sp, #-16]!
    adr x16, 7b
    movi v31.16b, #15
    mov x13, #17
    mul x13, x2, x13
    add x8, x0, x13
    add x9, x8, x13
    add x10, x9, x13
    ldp x4, x5, [x1]
    movi v0.4s, #0
    movi v1.4s, #0
    movi v2.4s, #0
    movi v3.4s, #0
    movi v4.4s, #0
    movi v5.4s, #0
    movi v6.4s, #0
    movi v7.4s, #0
.p2align 4
2:
    up_dec_load x0,  v16, v17, 80f
    up_dec_load x8,  v18, v19, 81f
    up_dec_load x9,  v20, v21, 82f
    up_dec_load x10, v22, v23, 83f
    u24_half v16, v18, v20, v22, shll, 8b
    u24_half v16, v18, v20, v22, shll2, 16b
    u24_half v17, v19, v21, v23, shll, 8b
    u24_half v17, v19, v21, v23, shll2, 16b
6:
    subs x2, x2, #1
    b.ne 2b
    faddp v0.4s, v0.4s, v1.4s
    faddp v2.4s, v2.4s, v3.4s
    faddp v0.4s, v0.4s, v2.4s
    faddp v4.4s, v4.4s, v5.4s
    faddp v6.4s, v6.4s, v7.4s
    faddp v4.4s, v4.4s, v6.4s
    stp q0, q4, [x3]
    mov w0, #1
    ldp d8, d9, [sp], #16
    ret
80:
    sub x0, x0, #17
    b 84f
81:
    sub x0, x0, #17
    sub x8, x8, #17
    b 84f
82:
    sub x0, x0, #17
    sub x8, x8, #17
    sub x9, x9, #17
    b 84f
83:
    sub x0, x0, #17
    sub x8, x8, #17
    sub x9, x9, #17
    sub x10, x10, #17
84:
    adr x11, 1b
    ldr q23, [x11]
    mov w11, #0x200000
    cold_row_tok x0, x4, v0, v23, w11
    cold_row_tok x0, x5, v4, v23, w11
    cold_row_tok x8, x4, v1, v23, w11
    cold_row_tok x8, x5, v5, v23, w11
    cold_row_tok x9, x4, v2, v23, w11
    cold_row_tok x9, x5, v6, v23, w11
    cold_row_tok x10, x4, v3, v23, w11
    cold_row_tok x10, x5, v7, v23, w11
    add x0, x0, #17
    add x8, x8, #17
    add x9, x9, #17
    add x10, x10, #17
    add x4, x4, #128
    add x5, x5, #128
    b 6b
OXE_FUNC_END(nemo_mxfp4_up2_4r)

// x0 two consecutive rows, x1 three input pointers, x2 positive block count,
// x3 eight floats (y[0..3] = row 0 tokens 0..2, y[4..7] = row 1 tokens 0..2).
OXE_FUNC_BEGIN(nemo_mxfp4_up3_2r)
OXE_SYM(nemo_mxfp4_up3_2r):
    adr x16, 7b
    movi v31.16b, #15
    mov x13, #17
    mul x13, x2, x13
    add x8, x0, x13
    ldp x4, x5, [x1]
    ldr x6, [x1, #16]
    movi v0.4s, #0
    movi v1.4s, #0
    movi v2.4s, #0
    movi v3.4s, #0
    movi v4.4s, #0
    movi v5.4s, #0
    ldrb w12, [x0], #1
    ldr q26, [x0], #16
    ldrb w13, [x8], #1
    ldr q27, [x8], #16
.p2align 4
2:
    up_row_dec v16, v17, w12, v26, 80f
    up_row_dec v18, v19, w13, v27, 80f
    subs x2, x2, #1
    b.eq 3f
    ldrb w12, [x0], #1
    ldr q26, [x0], #16
    ldrb w13, [x8], #1
    ldr q27, [x8], #16
3:
    u32_half v16, v18, shll, 8b
    u32_half v16, v18, shll2, 16b
    u32_half v17, v19, shll, 8b
    u32_half v17, v19, shll2, 16b
    b.ne 2b
4:
    faddp v0.4s, v0.4s, v1.4s
    faddp v2.4s, v2.4s, v2.4s
    faddp v0.4s, v0.4s, v2.4s
    faddp v3.4s, v3.4s, v4.4s
    faddp v5.4s, v5.4s, v5.4s
    faddp v3.4s, v3.4s, v5.4s
    str d0, [x3]
    umov w12, v0.s[2]
    str w12, [x3, #8]
    str d3, [x3, #16]
    umov w12, v3.s[2]
    str w12, [x3, #24]
    mov w0, #1
    ret
80:
    sub x9, x0, #17
    sub x10, x8, #17
    adr x11, 1b
    ldr q23, [x11]
    mov w11, #0x200000
    cold_row_tok x9, x4, v0, v23, w11
    cold_row_tok x9, x5, v1, v23, w11
    cold_row_tok x9, x6, v2, v23, w11
    cold_row_tok x10, x4, v3, v23, w11
    cold_row_tok x10, x5, v4, v23, w11
    cold_row_tok x10, x6, v5, v23, w11
    add x4, x4, #128
    add x5, x5, #128
    add x6, x6, #128
    subs x2, x2, #1
    b.eq 4b
    ldrb w12, [x0], #1
    ldr q26, [x0], #16
    ldrb w13, [x8], #1
    ldr q27, [x8], #16
    b 2b
OXE_FUNC_END(nemo_mxfp4_up3_2r)

// x0 four consecutive rows, x1 three input pointers, x2 positive block count,
// x3 twelve floats (y[0..4]=tok0 r0..3, y[4..8]=tok1 r0..3, y[8..12]=tok2 r0..3).
.macro u34_step a, b, c, d, op, kind
    \op v20.8h, \a\().\kind, #8
    \op v21.8h, \b\().\kind, #8
    \op v22.8h, \c\().\kind, #8
    \op v23.8h, \d\().\kind, #8
    ldr q28, [x4], #16
    ldr q29, [x5], #16
    ldr q30, [x6], #16
    fcvtl v24.4s, v20.4h
    fmul v25.4s, v24.4s, v28.4s
    fadd v0.4s, v0.4s, v25.4s
    fmul v26.4s, v24.4s, v29.4s
    fadd v4.4s, v4.4s, v26.4s
    fmul v27.4s, v24.4s, v30.4s
    fadd v8.4s, v8.4s, v27.4s
    fcvtl v24.4s, v21.4h
    fmul v25.4s, v24.4s, v28.4s
    fadd v1.4s, v1.4s, v25.4s
    fmul v26.4s, v24.4s, v29.4s
    fadd v5.4s, v5.4s, v26.4s
    fmul v27.4s, v24.4s, v30.4s
    fadd v9.4s, v9.4s, v27.4s
    fcvtl v24.4s, v22.4h
    fmul v25.4s, v24.4s, v28.4s
    fadd v2.4s, v2.4s, v25.4s
    fmul v26.4s, v24.4s, v29.4s
    fadd v6.4s, v6.4s, v26.4s
    fmul v27.4s, v24.4s, v30.4s
    fadd v10.4s, v10.4s, v27.4s
    fcvtl v24.4s, v23.4h
    fmul v25.4s, v24.4s, v28.4s
    fadd v3.4s, v3.4s, v25.4s
    fmul v26.4s, v24.4s, v29.4s
    fadd v7.4s, v7.4s, v26.4s
    fmul v27.4s, v24.4s, v30.4s
    fadd v11.4s, v11.4s, v27.4s
    ldr q28, [x4], #16
    ldr q29, [x5], #16
    ldr q30, [x6], #16
    fcvtl2 v24.4s, v20.8h
    fmul v25.4s, v24.4s, v28.4s
    fadd v0.4s, v0.4s, v25.4s
    fmul v26.4s, v24.4s, v29.4s
    fadd v4.4s, v4.4s, v26.4s
    fmul v27.4s, v24.4s, v30.4s
    fadd v8.4s, v8.4s, v27.4s
    fcvtl2 v24.4s, v21.8h
    fmul v25.4s, v24.4s, v28.4s
    fadd v1.4s, v1.4s, v25.4s
    fmul v26.4s, v24.4s, v29.4s
    fadd v5.4s, v5.4s, v26.4s
    fmul v27.4s, v24.4s, v30.4s
    fadd v9.4s, v9.4s, v27.4s
    fcvtl2 v24.4s, v22.8h
    fmul v25.4s, v24.4s, v28.4s
    fadd v2.4s, v2.4s, v25.4s
    fmul v26.4s, v24.4s, v29.4s
    fadd v6.4s, v6.4s, v26.4s
    fmul v27.4s, v24.4s, v30.4s
    fadd v10.4s, v10.4s, v27.4s
    fcvtl2 v24.4s, v23.8h
    fmul v25.4s, v24.4s, v28.4s
    fadd v3.4s, v3.4s, v25.4s
    fmul v26.4s, v24.4s, v29.4s
    fadd v7.4s, v7.4s, v26.4s
    fmul v27.4s, v24.4s, v30.4s
    fadd v11.4s, v11.4s, v27.4s
.endm

OXE_FUNC_BEGIN(nemo_mxfp4_up3_4r)
OXE_SYM(nemo_mxfp4_up3_4r):
    stp d8, d9, [sp, #-64]!
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
    adr x16, 7b
    movi v31.16b, #15
    mov x13, #17
    mul x13, x2, x13
    add x8, x0, x13
    add x9, x8, x13
    add x10, x9, x13
    ldp x4, x5, [x1]
    ldr x6, [x1, #16]
    movi v0.4s, #0
    movi v1.4s, #0
    movi v2.4s, #0
    movi v3.4s, #0
    movi v4.4s, #0
    movi v5.4s, #0
    movi v6.4s, #0
    movi v7.4s, #0
    movi v8.4s, #0
    movi v9.4s, #0
    movi v10.4s, #0
    movi v11.4s, #0
.p2align 4
2:
    up_dec_load x0,  v12, v13, 80f
    up_dec_load x8,  v14, v15, 81f
    up_dec_load x9,  v16, v17, 82f
    up_dec_load x10, v18, v19, 83f
    u34_step v12, v14, v16, v18, shll, 8b
    u34_step v12, v14, v16, v18, shll2, 16b
    u34_step v13, v15, v17, v19, shll, 8b
    u34_step v13, v15, v17, v19, shll2, 16b
6:
    subs x2, x2, #1
    b.ne 2b
    faddp v0.4s, v0.4s, v1.4s
    faddp v2.4s, v2.4s, v3.4s
    faddp v0.4s, v0.4s, v2.4s
    faddp v4.4s, v4.4s, v5.4s
    faddp v6.4s, v6.4s, v7.4s
    faddp v4.4s, v4.4s, v6.4s
    faddp v8.4s, v8.4s, v9.4s
    faddp v10.4s, v10.4s, v11.4s
    faddp v8.4s, v8.4s, v10.4s
    stp q0, q4, [x3]
    str q8, [x3, #32]
    mov w0, #1
    ldp d14, d15, [sp, #48]
    ldp d12, d13, [sp, #32]
    ldp d10, d11, [sp, #16]
    ldp d8, d9, [sp], #64
    ret
80:
    sub x0, x0, #17
    b 84f
81:
    sub x0, x0, #17
    sub x8, x8, #17
    b 84f
82:
    sub x0, x0, #17
    sub x8, x8, #17
    sub x9, x9, #17
    b 84f
83:
    sub x0, x0, #17
    sub x8, x8, #17
    sub x9, x9, #17
    sub x10, x10, #17
84:
    adr x11, 1b
    ldr q23, [x11]
    mov w11, #0x200000
    cold_row_tok x0, x4, v0, v23, w11
    cold_row_tok x0, x5, v4, v23, w11
    cold_row_tok x0, x6, v8, v23, w11
    cold_row_tok x8, x4, v1, v23, w11
    cold_row_tok x8, x5, v5, v23, w11
    cold_row_tok x8, x6, v9, v23, w11
    cold_row_tok x9, x4, v2, v23, w11
    cold_row_tok x9, x5, v6, v23, w11
    cold_row_tok x9, x6, v10, v23, w11
    cold_row_tok x10, x4, v3, v23, w11
    cold_row_tok x10, x5, v7, v23, w11
    cold_row_tok x10, x6, v11, v23, w11
    add x0, x0, #17
    add x8, x8, #17
    add x9, x9, #17
    add x10, x10, #17
    add x4, x4, #128
    add x5, x5, #128
    add x6, x6, #128
    b 6b
OXE_FUNC_END(nemo_mxfp4_up3_4r)

// x0 two consecutive rows, x1 four input pointers, x2 positive block count,
// x3 eight sums (y[0..4] = row 0 tokens 0..3, y[4..8] = row 1 tokens 0..3).
OXE_FUNC_BEGIN(nemo_mxfp4_up4_2r)
OXE_SYM(nemo_mxfp4_up4_2r):
    adr x16, 7b
    movi v31.16b, #15
    mov x13, #17
    mul x13, x2, x13
    add x8, x0, x13
    ldp x4, x5, [x1]
    ldp x6, x7, [x1, #16]
    movi v0.4s, #0
    movi v1.4s, #0
    movi v2.4s, #0
    movi v3.4s, #0
    movi v4.4s, #0
    movi v5.4s, #0
    movi v6.4s, #0
    movi v7.4s, #0
    ldrb w12, [x0], #1
    ldr q26, [x0], #16
    ldrb w13, [x8], #1
    ldr q27, [x8], #16
.p2align 4
2:
    up_row_dec v16, v17, w12, v26, 80f
    up_row_dec v18, v19, w13, v27, 80f
    subs x2, x2, #1
    b.eq 3f
    ldrb w12, [x0], #1
    ldr q26, [x0], #16
    ldrb w13, [x8], #1
    ldr q27, [x8], #16
3:
    u42_half v16, v18, shll, 8b
    u42_half v16, v18, shll2, 16b
    u42_half v17, v19, shll, 8b
    u42_half v17, v19, shll2, 16b
    b.ne 2b
4:
    faddp v0.4s, v0.4s, v1.4s
    faddp v2.4s, v2.4s, v3.4s
    faddp v0.4s, v0.4s, v2.4s
    faddp v4.4s, v4.4s, v5.4s
    faddp v6.4s, v6.4s, v7.4s
    faddp v4.4s, v4.4s, v6.4s
    stp q0, q4, [x3]
    mov w0, #1
    ret
80:
    sub x9, x0, #17
    sub x10, x8, #17
    adr x11, 1b
    ldr q23, [x11]
    mov w11, #0x200000
    cold_row_tok x9, x4, v0, v23, w11
    cold_row_tok x9, x5, v1, v23, w11
    cold_row_tok x9, x6, v2, v23, w11
    cold_row_tok x9, x7, v3, v23, w11
    cold_row_tok x10, x4, v4, v23, w11
    cold_row_tok x10, x5, v5, v23, w11
    cold_row_tok x10, x6, v6, v23, w11
    cold_row_tok x10, x7, v7, v23, w11
    add x4, x4, #128
    add x5, x5, #128
    add x6, x6, #128
    add x7, x7, #128
    subs x2, x2, #1
    b.eq 4b
    ldrb w12, [x0], #1
    ldr q26, [x0], #16
    ldrb w13, [x8], #1
    ldr q27, [x8], #16
    b 2b
OXE_FUNC_END(nemo_mxfp4_up4_2r)

// Two shared weight rows. Each token has two ordered FP32 accumulators.
// x4..7, x17 and x19..21 are independent input cursors.
.macro wide_lane ptr, a, b
    ldp q26, q27, [\ptr], #32
    fmul v28.4s, v22.4s, v26.4s
    fmul v29.4s, v23.4s, v26.4s
    fadd \a\().4s, \a\().4s, v28.4s
    fadd \b\().4s, \b\().4s, v29.4s
    fmul v28.4s, v24.4s, v27.4s
    fmul v29.4s, v25.4s, v27.4s
    fadd \a\().4s, \a\().4s, v28.4s
    fadd \b\().4s, \b\().4s, v29.4s
.endm
.macro wide_half a,b,op,kind,n
    \op v20.8h, \a\().\kind, #8
    \op v21.8h, \b\().\kind, #8
    fcvtl v22.4s, v20.4h
    fcvtl v23.4s, v21.4h
    fcvtl2 v24.4s, v20.8h
    fcvtl2 v25.4s, v21.8h
    wide_lane x4,v0,v8
    wide_lane x5,v1,v9
    wide_lane x6,v2,v10
    wide_lane x7,v3,v11
    wide_lane x17,v4,v12
.if \n >= 6
    wide_lane x19,v5,v13
.endif
.if \n >= 7
    wide_lane x20,v6,v14
.endif
.if \n >= 8
    wide_lane x21,v7,v15
.endif
.endm

.macro wide_pair name,n
OXE_FUNC_BEGIN(\name)
OXE_SYM(\name):
    stp d8,d9,[sp,#-96]!
    stp d10,d11,[sp,#16]
    stp d12,d13,[sp,#32]
    stp d14,d15,[sp,#48]
    stp x19,x20,[sp,#64]
    str x21,[sp,#80]
    adr x16,7b
    movi v31.16b,#15
    mov x13,#17
    madd x8,x2,x13,x0
    ldp x4,x5,[x1]
    ldp x6,x7,[x1,#16]
    ldp x17,x19,[x1,#32]
    ldp x20,x21,[x1,#48]
    movi v0.4s,#0
    movi v1.4s,#0
    movi v2.4s,#0
    movi v3.4s,#0
    movi v4.4s,#0
    movi v5.4s,#0
    movi v6.4s,#0
    movi v7.4s,#0
    movi v8.4s,#0
    movi v9.4s,#0
    movi v10.4s,#0
    movi v11.4s,#0
    movi v12.4s,#0
    movi v13.4s,#0
    movi v14.4s,#0
    movi v15.4s,#0
2:
    ldrb w12,[x0]
    ldr q26,[x0,#1]
    ldrb w13,[x8]
    ldr q27,[x8,#1]
    up_row_dec v16,v17,w12,v26,8f
    up_row_dec v18,v19,w13,v27,8f
    wide_half v16,v18,shll,8b,\n
    wide_half v16,v18,shll2,16b,\n
    wide_half v17,v19,shll,8b,\n
    wide_half v17,v19,shll2,16b,\n
3:
    add x0,x0,#17
    add x8,x8,#17
    subs x2,x2,#1
    b.ne 2b
    faddp v0.4s,v0.4s,v1.4s
    faddp v2.4s,v2.4s,v3.4s
    faddp v4.4s,v4.4s,v5.4s
    faddp v6.4s,v6.4s,v7.4s
    faddp v8.4s,v8.4s,v9.4s
    faddp v10.4s,v10.4s,v11.4s
    faddp v12.4s,v12.4s,v13.4s
    faddp v14.4s,v14.4s,v15.4s
    faddp v0.4s,v0.4s,v2.4s
    faddp v4.4s,v4.4s,v6.4s
    faddp v8.4s,v8.4s,v10.4s
    faddp v12.4s,v12.4s,v14.4s
    stp q0,q4,[x3]
    stp q8,q12,[x3,#32]
    ldp x19,x20,[sp,#64]
    ldr x21,[sp,#80]
    ldp d10,d11,[sp,#16]
    ldp d12,d13,[sp,#32]
    ldp d14,d15,[sp,#48]
    ldp d8,d9,[sp],#96
    ret
8:
    adr x11,1b
    ldr q23,[x11]
    mov w11,#0x200000
.if \n >= 1
    cold_row_tok x0,x4,v0,v23,w11
    cold_row_tok x8,x4,v8,v23,w11
    add x4,x4,#128
.endif
.if \n >= 2
    cold_row_tok x0,x5,v1,v23,w11
    cold_row_tok x8,x5,v9,v23,w11
    add x5,x5,#128
.endif
.if \n >= 3
    cold_row_tok x0,x6,v2,v23,w11
    cold_row_tok x8,x6,v10,v23,w11
    add x6,x6,#128
.endif
.if \n >= 4
    cold_row_tok x0,x7,v3,v23,w11
    cold_row_tok x8,x7,v11,v23,w11
    add x7,x7,#128
.endif
.if \n >= 5
    cold_row_tok x0,x17,v4,v23,w11
    cold_row_tok x8,x17,v12,v23,w11
    add x17,x17,#128
.endif
.if \n >= 6
    cold_row_tok x0,x19,v5,v23,w11
    cold_row_tok x8,x19,v13,v23,w11
    add x19,x19,#128
.endif
.if \n >= 7
    cold_row_tok x0,x20,v6,v23,w11
    cold_row_tok x8,x20,v14,v23,w11
    add x20,x20,#128
.endif
.if \n >= 8
    cold_row_tok x0,x21,v7,v23,w11
    cold_row_tok x8,x21,v15,v23,w11
    add x21,x21,#128
.endif
    b 3b
OXE_FUNC_END(\name)
.endm
wide_pair nemo_mxfp4_up5_2r,5
wide_pair nemo_mxfp4_up6_2r,6
wide_pair nemo_mxfp4_up7_2r,7
wide_pair nemo_mxfp4_up8_2r,8


// Shared-tile sparse W_down across N tokens (1..=16) for 1..=4 consecutive
// 32-output tiles. Scale deltas stay hoisted in v8..v15 across all active
// neurons in a block, and each lane's output strip is zeroed on entry and
// accumulated in ascending neuron order with separate fmul/fadd roundings.
.macro dg_tile_step t, da, db, lbl
    ldr q2, [x24, #(\t * 16)]
    and v3.16b, v2.16b, v31.16b
    ushr v4.16b, v2.16b, #4
    tbl v3.16b, {v30.16b}, v3.16b
    tbl v4.16b, {v30.16b}, v4.16b
    cmeq v5.16b, v3.16b, v29.16b
    cmeq v6.16b, v4.16b, v29.16b
    bic v5.16b, \da\().16b, v5.16b
    bic v6.16b, \db\().16b, v6.16b
    uqsub v3.16b, v3.16b, v5.16b
    uqsub v4.16b, v4.16b, v6.16b
    expand_half v3, shll, 8b, v16, v17
    expand_half v3, shll2, 16b, v18, v19
    expand_half v4, shll, 8b, v20, v21
    expand_half v4, shll2, 16b, v22, v23
    mov w25, w28
\lbl:
    rbit w26, w25
    sub w27, w25, #1
    clz w26, w26
    and w25, w25, w27
    ldr x27, [x6, x26, lsl #3]
    ldr s7, [x27, x23, lsl #2]
    ldr x27, [x7, x26, lsl #3]
    // The first lane owns a disjoint strip. Keep its first eight
    // outputs live for all selected neurons in this block.
    ldp q4, q5, [x27, #(\t * 128 + 32)]
    fmul v24.4s, v16.4s, v7.s[0]
    fmul v25.4s, v17.4s, v7.s[0]
.if \t == 0
    cbnz w26, 71f
    fadd v0.4s, v0.4s, v24.4s
    fadd v1.4s, v1.4s, v25.4s
    b 72f
71:
.endif
    ldp q2, q3, [x27, #(\t * 128)]
    fadd v2.4s, v2.4s, v24.4s
    fadd v3.4s, v3.4s, v25.4s
    stp q2, q3, [x27, #(\t * 128)]
72:
    fmul v26.4s, v18.4s, v7.s[0]
    fadd v4.4s, v4.4s, v26.4s
    fmul v27.4s, v19.4s, v7.s[0]
    fadd v5.4s, v5.4s, v27.4s
    stp q4, q5, [x27, #(\t * 128 + 32)]
    ldp q2, q3, [x27, #(\t * 128 + 64)]
    ldp q4, q5, [x27, #(\t * 128 + 96)]
    fmul v24.4s, v20.4s, v7.s[0]
    fadd v2.4s, v2.4s, v24.4s
    fmul v25.4s, v21.4s, v7.s[0]
    fadd v3.4s, v3.4s, v25.4s
    fmul v26.4s, v22.4s, v7.s[0]
    fadd v4.4s, v4.4s, v26.4s
    fmul v27.4s, v23.4s, v7.s[0]
    fadd v5.4s, v5.4s, v27.4s
    stp q2, q3, [x27, #(\t * 128 + 64)]
    stp q4, q5, [x27, #(\t * 128 + 96)]
    cbnz w25, \lbl\()b
.endm

.macro dg_cold_tile_dec t, lbl
    add x13, x0, #(\t * 32)
    ldr q2, [x24, #(\t * 16)]
    and v3.16b, v2.16b, v31.16b
    ushr v4.16b, v2.16b, #4
    tbl v3.16b, {v30.16b}, v3.16b
    tbl v4.16b, {v30.16b}, v4.16b
    shll v24.8h, v3.8b, #8
    fcvtl v16.4s, v24.4h
    load_f32_scale4_dec v6, x13, 0, w14
    fmul v16.4s, v16.4s, v6.4s
    fcvtl2 v17.4s, v24.8h
    load_f32_scale4_dec v6, x13, 4, w14
    fmul v17.4s, v17.4s, v6.4s
    shll2 v24.8h, v3.16b, #8
    fcvtl v18.4s, v24.4h
    load_f32_scale4_dec v6, x13, 8, w14
    fmul v18.4s, v18.4s, v6.4s
    fcvtl2 v19.4s, v24.8h
    load_f32_scale4_dec v6, x13, 12, w14
    fmul v19.4s, v19.4s, v6.4s
    shll v24.8h, v4.8b, #8
    fcvtl v20.4s, v24.4h
    load_f32_scale4_dec v6, x13, 16, w14
    fmul v20.4s, v20.4s, v6.4s
    fcvtl2 v21.4s, v24.8h
    load_f32_scale4_dec v6, x13, 20, w14
    fmul v21.4s, v21.4s, v6.4s
    shll2 v24.8h, v4.16b, #8
    fcvtl v22.4s, v24.4h
    load_f32_scale4_dec v6, x13, 24, w14
    fmul v22.4s, v22.4s, v6.4s
    fcvtl2 v23.4s, v24.8h
    load_f32_scale4_dec v6, x13, 28, w14
    fmul v23.4s, v23.4s, v6.4s
    mov w25, w28
\lbl:
    rbit w26, w25
    sub w27, w25, #1
    clz w26, w26
    and w25, w25, w27
    ldr x27, [x6, x26, lsl #3]
    ldr s7, [x27, x23, lsl #2]
    ldr x27, [x7, x26, lsl #3]
    ldp q2, q3, [x27, #(\t * 128)]
    ldp q4, q5, [x27, #(\t * 128 + 32)]
    fmul v24.4s, v16.4s, v7.s[0]
    fadd v2.4s, v2.4s, v24.4s
    fmul v25.4s, v17.4s, v7.s[0]
    fadd v3.4s, v3.4s, v25.4s
    fmul v26.4s, v18.4s, v7.s[0]
    fadd v4.4s, v4.4s, v26.4s
    fmul v27.4s, v19.4s, v7.s[0]
    fadd v5.4s, v5.4s, v27.4s
    stp q2, q3, [x27, #(\t * 128)]
    stp q4, q5, [x27, #(\t * 128 + 32)]
    ldp q2, q3, [x27, #(\t * 128 + 64)]
    ldp q4, q5, [x27, #(\t * 128 + 96)]
    fmul v24.4s, v20.4s, v7.s[0]
    fadd v2.4s, v2.4s, v24.4s
    fmul v25.4s, v21.4s, v7.s[0]
    fadd v3.4s, v3.4s, v25.4s
    fmul v26.4s, v22.4s, v7.s[0]
    fadd v4.4s, v4.4s, v26.4s
    fmul v27.4s, v23.4s, v7.s[0]
    fadd v5.4s, v5.4s, v27.4s
    stp q2, q3, [x27, #(\t * 128 + 64)]
    stp q4, q5, [x27, #(\t * 128 + 96)]
    cbnz w25, \lbl\()b
.endm

// x0 = *const DownGroupArgs:
//   0: scales, 8: codes, 16: masks, 24: lanes, 32: blocks, 40: outputs,
//   48: a_ptrs, 56: dst_ptrs, 64: n
.macro make_dg_hoist name, ntiles
OXE_FUNC_BEGIN(\name)
OXE_SYM(\name):
    stp x19, x20, [sp, #-80]!
    stp x21, x22, [sp, #16]
    stp x23, x24, [sp, #32]
    stp x25, x26, [sp, #48]
    stp x27, x28, [sp, #64]
.if \ntiles == 1
    stp d8, d9, [sp, #-16]!
.elseif \ntiles == 2
    stp d8, d9, [sp, #-32]!
    stp d10, d11, [sp, #16]
.elseif \ntiles == 3
    stp d8, d9, [sp, #-48]!
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
.else
    stp d8, d9, [sp, #-64]!
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
.endif
    ldr x19, [x0, #64]
    ldp x6, x7, [x0, #48]
    ldp x4, x5, [x0, #32]
    ldp x2, x3, [x0, #16]
    ldp x0, x1, [x0]
    cbz x19, 11f
    mov x20, x19
10:
    sub x20, x20, #1
    ldr x21, [x7, x20, lsl #3]
    stp xzr, xzr, [x21]
    stp xzr, xzr, [x21, #16]
    stp xzr, xzr, [x21, #32]
    stp xzr, xzr, [x21, #48]
    stp xzr, xzr, [x21, #64]
    stp xzr, xzr, [x21, #80]
    stp xzr, xzr, [x21, #96]
    stp xzr, xzr, [x21, #112]
.if \ntiles >= 2
    stp xzr, xzr, [x21, #128]
    stp xzr, xzr, [x21, #144]
    stp xzr, xzr, [x21, #160]
    stp xzr, xzr, [x21, #176]
    stp xzr, xzr, [x21, #192]
    stp xzr, xzr, [x21, #208]
    stp xzr, xzr, [x21, #224]
    stp xzr, xzr, [x21, #240]
.endif
.if \ntiles >= 3
    stp xzr, xzr, [x21, #256]
    stp xzr, xzr, [x21, #272]
    stp xzr, xzr, [x21, #288]
    stp xzr, xzr, [x21, #304]
    stp xzr, xzr, [x21, #320]
    stp xzr, xzr, [x21, #336]
    stp xzr, xzr, [x21, #352]
    stp xzr, xzr, [x21, #368]
.endif
.if \ntiles >= 4
    stp xzr, xzr, [x21, #384]
    stp xzr, xzr, [x21, #400]
    stp xzr, xzr, [x21, #416]
    stp xzr, xzr, [x21, #432]
    stp xzr, xzr, [x21, #448]
    stp xzr, xzr, [x21, #464]
    stp xzr, xzr, [x21, #480]
    stp xzr, xzr, [x21, #496]
.endif
    cbnz x20, 10b
    cbz x4, 11f
    adr x12, 1b
    ldr q30, [x12]
    movi v31.16b, #15
    movi v29.16b, #128
    lsr x20, x5, #1
    mov x21, #0
.p2align 4
2:
    ldr w22, [x2], #4
    cbz w22, 6f
    ldp q8, q9, [x0]
    sub v8.16b, v29.16b, v8.16b
    sub v9.16b, v29.16b, v9.16b
    umax v0.16b, v8.16b, v9.16b
.if \ntiles >= 2
    ldp q10, q11, [x0, #32]
    sub v10.16b, v29.16b, v10.16b
    sub v11.16b, v29.16b, v11.16b
    umax v1.16b, v10.16b, v11.16b
    umax v0.16b, v0.16b, v1.16b
.endif
.if \ntiles >= 3
    ldp q12, q13, [x0, #64]
    sub v12.16b, v29.16b, v12.16b
    sub v13.16b, v29.16b, v13.16b
    umax v1.16b, v12.16b, v13.16b
    umax v0.16b, v0.16b, v1.16b
.endif
.if \ntiles >= 4
    ldp q14, q15, [x0, #96]
    sub v14.16b, v29.16b, v14.16b
    sub v15.16b, v29.16b, v15.16b
    umax v1.16b, v14.16b, v15.16b
    umax v0.16b, v0.16b, v1.16b
.endif
    umaxv b0, v0.16b
    umov w25, v0.b[0]
    cmp w25, #14
    b.hi 8f
    shl v8.16b, v8.16b, #2
    shl v9.16b, v9.16b, #2
.if \ntiles >= 2
    shl v10.16b, v10.16b, #2
    shl v11.16b, v11.16b, #2
.endif
.if \ntiles >= 3
    shl v12.16b, v12.16b, #2
    shl v13.16b, v13.16b, #2
.endif
.if \ntiles >= 4
    shl v14.16b, v14.16b, #2
    shl v15.16b, v15.16b, #2
.endif
    ldr x8, [x7]
    ldp q0, q1, [x8]
.p2align 4
3:
    rbit w23, w22
    sub w24, w22, #1
    clz w23, w23
    and w22, w22, w24
    add x23, x23, x21
    ldrh w25, [x3, x23, lsl #1]
    cbz w25, 5f
    madd x24, x23, x20, x1
    prfm pldl1strm, [x24, #1024]
    mov w28, w25
    dg_tile_step 0, v8, v9, 40
.if \ntiles >= 2
    dg_tile_step 1, v10, v11, 41
.endif
.if \ntiles >= 3
    dg_tile_step 2, v12, v13, 42
.endif
.if \ntiles >= 4
    dg_tile_step 3, v14, v15, 43
.endif
5:
    cbnz w22, 3b
    stp q0, q1, [x8]
6:
    add x21, x21, #32
    add x0, x0, x5
    subs x4, x4, #1
    b.ne 2b
11:
    mov w0, #1
    b 9f
8:
    mov w14, #0x200000
80:
    rbit w23, w22
    sub w24, w22, #1
    clz w23, w23
    and w22, w22, w24
    add x23, x23, x21
    ldrh w25, [x3, x23, lsl #1]
    cbz w25, 81f
    madd x24, x23, x20, x1
    prfm pldl1strm, [x24, #1024]
    mov w28, w25
    dg_cold_tile_dec 0, 50
.if \ntiles >= 2
    dg_cold_tile_dec 1, 51
.endif
.if \ntiles >= 3
    dg_cold_tile_dec 2, 52
.endif
.if \ntiles >= 4
    dg_cold_tile_dec 3, 53
.endif
81:
    cbnz w22, 80b
    b 6b
9:
.if \ntiles == 1
    ldp d8, d9, [sp], #16
.elseif \ntiles == 2
    ldp d10, d11, [sp, #16]
    ldp d8, d9, [sp], #32
.elseif \ntiles == 3
    ldp d12, d13, [sp, #32]
    ldp d10, d11, [sp, #16]
    ldp d8, d9, [sp], #48
.else
    ldp d14, d15, [sp, #48]
    ldp d12, d13, [sp, #32]
    ldp d10, d11, [sp, #16]
    ldp d8, d9, [sp], #64
.endif
    ldp x27, x28, [sp, #64]
    ldp x25, x26, [sp, #48]
    ldp x23, x24, [sp, #32]
    ldp x21, x22, [sp, #16]
    ldp x19, x20, [sp], #80
    ret
OXE_FUNC_END(\name)
.endm

make_dg_hoist nemo_mx_down_group1, 1
make_dg_hoist nemo_mx_down_group2, 2
make_dg_hoist nemo_mx_down_group3, 3
make_dg_hoist nemo_mx_down_group4, 4
OXE_STACK_NOTE
