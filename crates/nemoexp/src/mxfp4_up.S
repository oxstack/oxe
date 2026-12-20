#include "../../kernels-sys/csrc/oxe_asm_macros.h"

// One FP32 W_up row shared by four tokens. Each accumulator
// follows shared_row's eight separate multiply/add steps per MX block.
.text
.p2align 4
// High bytes of the exact FP16 E2M1 values doubled, including -0.
1:
.byte 0,0x3c,0x40,0x42,0x44,0x46,0x48,0x4a,0x80,0xbc,0xc0,0xc2,0xc4,0xc6,0xc8,0xca

.macro stripe weight
    ldr q24, [x4], #16
    ldr q25, [x5], #16
    ldr q26, [x6], #16
    ldr q27, [x7], #16
    fmul v24.4s, \weight\().4s, v24.4s
    fmul v25.4s, \weight\().4s, v25.4s
    fmul v26.4s, \weight\().4s, v26.4s
    fmul v27.4s, \weight\().4s, v27.4s
    fadd v0.4s, v0.4s, v24.4s
    fadd v1.4s, v1.4s, v25.4s
    fadd v2.4s, v2.4s, v26.4s
    fadd v3.4s, v3.4s, v27.4s
.endm

.macro pair half
    fcvtl v16.4s, \half\().4h
    fcvtl2 v17.4s, \half\().8h
    fmul v16.4s, v16.4s, v29.4s
    fmul v17.4s, v17.4s, v29.4s
    stripe v16
    stripe v17
.endm

// x0 codes, x1 input pointer array, x2 positive block count, x3 sums
OXE_FUNC_BEGIN(nemo_mxfp4_up4)
OXE_SYM(nemo_mxfp4_up4):
    adr x12, 1b
    ldr q30, [x12]
    movi v31.16b, #15
    ldp x4, x5, [x1]
    ldp x6, x7, [x1, #16]
    movi v0.4s, #0
    movi v1.4s, #0
    movi v2.4s, #0
    movi v3.4s, #0
    mov w14, #0x200000
2:
    ldrb w12, [x0], #1
    ldr q16, [x0], #16
    // scale(e) uses subnormal powers for e=0,1.
    sub w13, w12, #1
    lsl w13, w13, #23
    lsl w15, w14, w12
    cmp w12, #2
    csel w13, w15, w13, lo
    dup v29.4s, w13
    and v17.16b, v16.16b, v31.16b
    ushr v18.16b, v16.16b, #4
    tbl v17.16b, {v30.16b}, v17.16b
    tbl v18.16b, {v30.16b}, v18.16b
    shll v20.8h, v17.8b, #8
    shll2 v21.8h, v17.16b, #8
    shll v22.8h, v18.8b, #8
    shll2 v23.8h, v18.16b, #8

    pair v20
    pair v21
    pair v22
    pair v23

    subs x2, x2, #1
    b.ne 2b
    faddp v0.4s, v0.4s, v1.4s
    faddp v2.4s, v2.4s, v3.4s
    faddp v0.4s, v0.4s, v2.4s
    str q0, [x3]
    ret
OXE_FUNC_END(nemo_mxfp4_up4)
OXE_STACK_NOTE
