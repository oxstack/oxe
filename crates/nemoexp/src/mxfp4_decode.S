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

.macro up_row ptr, lo, hi
    ldrb w6, [\ptr], #1
    ldr q4, [\ptr], #16
    sub w6, w6, #114
    cmp w6, #14
    b.hi 9f
    ldr q5, [x7, x6, lsl #4]
    and v6.16b, v4.16b, v31.16b
    ushr v7.16b, v4.16b, #4
    tbl \lo\().16b, {v5.16b}, v6.16b
    tbl \hi\().16b, {v5.16b}, v7.16b
.endm

.macro step cvt, kind
    ldr q28, [x1], #16
    \cvt v4.4s, v24.\kind
    \cvt v5.4s, v25.\kind
    \cvt v6.4s, v26.\kind
    \cvt v7.4s, v27.\kind
    fmul v4.4s, v4.4s, v28.4s
    fmul v5.4s, v5.4s, v28.4s
    fmul v6.4s, v6.4s, v28.4s
    fmul v7.4s, v7.4s, v28.4s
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
    step fcvtl, 4h
    step fcvtl2, 8h
.endm

// Four rows share a single token. Do not publish any sums on failure.
OXE_FUNC_BEGIN(nemo_mx_up1)
OXE_SYM(nemo_mx_up1):
    movi v31.16b, #15
    adr x7, 7b
    add x4, x0, x2
    add x5, x4, x2
    add x8, x5, x2
    movi v0.4s, #0
    movi v1.4s, #0
    movi v2.4s, #0
    movi v3.4s, #0
2:
    up_row x0, v16, v17
    up_row x4, v18, v19
    up_row x5, v20, v21
    up_row x8, v22, v23
    up_half v16, v18, v20, v22, shll, 8b
    up_half v16, v18, v20, v22, shll2, 16b
    up_half v17, v19, v21, v23, shll, 8b
    up_half v17, v19, v21, v23, shll2, 16b
    subs x2, x2, #17
    b.ne 2b
    faddp v0.4s, v0.4s, v1.4s
    faddp v2.4s, v2.4s, v3.4s
    faddp v0.4s, v0.4s, v2.4s
    str q0, [x3]
    mov w0, #1
    ret
9:
    mov w0, #0
    ret
OXE_FUNC_END(nemo_mx_up1)

.macro expand_half src, op, kind, a, b
    \op v7.8h, \src\().\kind, #8
    fcvtl \a\().4s, v7.4h
    fcvtl2 \b\().4s, v7.8h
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
    mov w0, #0
    ret
OXE_FUNC_END(nemo_mx_down)
OXE_STACK_NOTE
