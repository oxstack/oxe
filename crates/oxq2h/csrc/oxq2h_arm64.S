// One row. x0 packed bytes, x1 block-major M x 16 floats, x2 blocks,
// x3 M (1..8), x4 output. Only caller-saved registers are used.
#ifdef __APPLE__
#define Q4 _oxq2h_q4
#define SY _oxq2h_syav
#else
#define Q4 oxq2h_q4
#define SY oxq2h_syav
#endif
.text
.p2align 4
.globl Q4
Q4:
    mov w5, #0
    movi v6.16b, #15
    movi v7.16b, #8
    b 1f
.globl SY
SY:
    mov w5, #1
    mov w6, #0xc449
    movk w6, #0x8754, lsl #16
    mov w7, #0x87878787
1:
    .irp n,16,17,18,19,20,21,22,23
    movi v\n\().4s, #0
    .endr
2:
    cbnz w5, 3f
    prfm pldl1strm, [x0, #1024]
    ldr d0, [x0], #8
    ushr v1.8b, v0.8b, #4
    and v0.16b, v0.16b, v6.16b
    zip1 v0.16b, v0.16b, v1.16b
    sub v0.16b, v0.16b, v7.16b
    b 4f
3:
    // Read exactly 24 bits, including at the end of the last row.
    prfm pldl1strm, [x0, #1024]
    ldrh w8, [x0], #2
    ldrb w9, [x0], #1
    orr w8, w8, w9, lsl #16
    .irp lane,0,1,2,3
    ubfx w9, w8, #(6*\lane), #6
    mul w9, w9, w6
    and w10, w9, w7
    add w10, w10, w10, lsl #4
    add w10, w10, w9
    mov v0.s[\lane], w10
    .endr
4:
    sxtl2 v4.8h, v0.16b
    sxtl v0.8h, v0.8b
    sxtl2 v1.4s, v0.8h
    sxtl v0.4s, v0.4h
    sxtl v2.4s, v4.4h
    sxtl2 v3.4s, v4.8h
    scvtf v0.4s, v0.4s
    scvtf v1.4s, v1.4s
    scvtf v2.4s, v2.4s
    scvtf v3.4s, v3.4s
    mov x11, x3
    .irp n,16,17,18,19,20,21,22,23
    ldp q24, q25, [x1], #32
    ldp q26, q27, [x1], #32
    fmla v\n\().4s, v0.4s, v24.4s
    fmla v\n\().4s, v1.4s, v25.4s
    fmla v\n\().4s, v2.4s, v26.4s
    fmla v\n\().4s, v3.4s, v27.4s
    subs x11, x11, #1
    b.eq 5f
    .endr
5:
    subs x2, x2, #1
    b.ne 2b
    .irp n,16,17,18,19,20,21,22,23
    faddp v\n\().4s, v\n\().4s, v\n\().4s
    faddp s\n, v\n\().2s
    str s\n, [x4], #4
    subs x3, x3, #1
    b.eq 6f
    .endr
6:
    ret

#include "../../kernels-sys/csrc/oxe_asm_macros.h"
// One block, including zero-padded tails. Match the reference's four
// butterfly stages exactly, starting with even/odd lanes.
.p2align 4
OXE_FUNC_BEGIN(oxq2h_rotate16)
OXE_SYM(oxq2h_rotate16):
    adr x2, 1f
    ldp q0, q1, [x0]
    ldp q2, q3, [x0, #32]
    ldp q4, q5, [x2]
    ldp q6, q7, [x2, #32]
    fmul v0.4s, v0.4s, v4.4s
    fmul v1.4s, v1.4s, v5.4s
    fmul v2.4s, v2.4s, v6.4s
    fmul v3.4s, v3.4s, v7.4s
    uzp1 v4.4s, v0.4s, v1.4s
    uzp2 v5.4s, v0.4s, v1.4s
    uzp1 v6.4s, v2.4s, v3.4s
    uzp2 v7.4s, v2.4s, v3.4s
    fadd v0.4s, v4.4s, v5.4s
    fsub v1.4s, v4.4s, v5.4s
    fadd v2.4s, v6.4s, v7.4s
    fsub v3.4s, v6.4s, v7.4s
    trn1 v4.4s, v0.4s, v1.4s
    trn2 v5.4s, v0.4s, v1.4s
    trn1 v6.4s, v2.4s, v3.4s
    trn2 v7.4s, v2.4s, v3.4s
    fadd v0.4s, v4.4s, v5.4s
    fsub v1.4s, v4.4s, v5.4s
    fadd v2.4s, v6.4s, v7.4s
    fsub v3.4s, v6.4s, v7.4s
    zip1 v4.2d, v0.2d, v1.2d
    zip2 v5.2d, v0.2d, v1.2d
    zip1 v6.2d, v2.2d, v3.2d
    zip2 v7.2d, v2.2d, v3.2d
    fadd v0.4s, v4.4s, v5.4s
    fsub v1.4s, v4.4s, v5.4s
    fadd v2.4s, v6.4s, v7.4s
    fsub v3.4s, v6.4s, v7.4s
    fadd v4.4s, v0.4s, v2.4s
    fadd v5.4s, v1.4s, v3.4s
    fsub v6.4s, v0.4s, v2.4s
    fsub v7.4s, v1.4s, v3.4s
    stp q4, q5, [x1]
    stp q6, q7, [x1, #32]
    ret
.p2align 4
1:
    // Sign mask 0x96b5.
    .float -0.25, 0.25,-0.25, 0.25
    .float -0.25,-0.25, 0.25,-0.25
    .float  0.25,-0.25,-0.25, 0.25
    .float -0.25, 0.25, 0.25,-0.25
OXE_FUNC_END(oxq2h_rotate16)

// s0 is the rounded block or panel scale. FCVTAS matches Rust round(),
// including halfway away from zero. Saturate like the i8 cast.
.p2align 4
OXE_FUNC_BEGIN(oxq2h_quant16)
OXE_SYM(oxq2h_quant16):
    fcmp s0, #0.0
    b.eq 1f
    dup v0.4s, v0.s[0]
    ldp q1, q2, [x0]
    ldp q3, q4, [x0, #32]
    fdiv v1.4s, v1.4s, v0.4s
    fdiv v2.4s, v2.4s, v0.4s
    fdiv v3.4s, v3.4s, v0.4s
    fdiv v4.4s, v4.4s, v0.4s
    fcvtas v1.4s, v1.4s
    fcvtas v2.4s, v2.4s
    fcvtas v3.4s, v3.4s
    fcvtas v4.4s, v4.4s
    sqxtn v5.4h, v1.4s
    sqxtn v6.4h, v3.4s
    sqxtn2 v5.8h, v2.4s
    sqxtn2 v6.8h, v4.4s
    sqxtn v7.8b, v5.8h
    sqxtn2 v7.16b, v6.8h
    str q7, [x1]
    ret
1:
    stp xzr, xzr, [x1]
    ret
OXE_FUNC_END(oxq2h_quant16)
#ifndef __APPLE__
.section .note.GNU-stack,"",%progbits
#endif
