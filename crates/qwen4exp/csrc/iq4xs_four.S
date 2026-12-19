#include "../../kernels-sys/csrc/oxe_asm_macros.h"
// Raw IQ4_XS verification, four Q8_K tokens. Reduce the four
// independent integer dots into token order before applying each
// signed six-bit scale. No activation transposes or scratch storage.
.text
.p2align 4
1:
    .byte 4,4,5,5,6,6,7,7, 2,2,2,2,3,3,3,3
    .byte 0,-4,0,-4,0,-4,0,-4, 4,2,0,-2,4,2,0,-2

.macro group scale
    ldr q0, [x0], #16
    ldp q16, q17, [x6], #32
    ldp q18, q19, [x7], #32
    ldp q20, q21, [x8], #32
    ldp q22, q23, [x9], #32
    and v1.16b, v0.16b, v30.16b
    ushr v0.16b, v0.16b, #4
    tbl v1.16b, {v31.16b}, v1.16b
    tbl v0.16b, {v31.16b}, v0.16b
    movi v2.4s, #0
    movi v3.4s, #0
    movi v4.4s, #0
    movi v5.4s, #0
    sdot v2.4s, v16.16b, v1.16b
    sdot v3.4s, v18.16b, v1.16b
    sdot v4.4s, v20.16b, v1.16b
    sdot v5.4s, v22.16b, v1.16b
    sdot v2.4s, v17.16b, v0.16b
    sdot v3.4s, v19.16b, v0.16b
    sdot v4.4s, v21.16b, v0.16b
    sdot v5.4s, v23.16b, v0.16b
    addp v2.4s, v2.4s, v3.4s
    addp v4.4s, v4.4s, v5.4s
    addp v2.4s, v2.4s, v4.4s
    mla v24.4s, v2.4s, \scale
.endm

OXE_FUNC_BEGIN(oxe_iq4xs_four)
OXE_SYM(oxe_iq4xs_four):
    mov x14, x5
    adr x5, 1b
    ldp q28, q29, [x5]
    ldr q31, [x4]
    movi v30.16b, #15
    ldp x10, x11, [x3]
    ldp x12, x13, [x3, #16]
2:
    ldp x6, x7, [x2]
    ldp x8, x9, [x2, #16]
    mov x5, x1
    movi v25.4s, #0
3:
    ldr d0, [x0], #8
    ld1 {v26.s}[0], [x6], #4
    ld1 {v26.s}[1], [x7], #4
    ld1 {v26.s}[2], [x8], #4
    ld1 {v26.s}[3], [x9], #4
    tbl v1.16b, {v0.16b}, v28.16b
    fcvt s0, h0
    ushl v1.16b, v1.16b, v29.16b
    movi v2.8b, #48
    ext v3.16b, v1.16b, v1.16b, #8
    and v1.8b, v1.8b, v30.8b
    and v3.8b, v3.8b, v2.8b
    orr v1.8b, v1.8b, v3.8b
    movi v2.8b, #32
    sub v1.8b, v1.8b, v2.8b
    sshll v1.8h, v1.8b, #0
    sshll v6.4s, v1.4h, #0
    sshll2 v7.4s, v1.8h, #0
    fmul v26.4s, v26.4s, v0.s[0]
    movi v24.4s, #0
    group v6.s[0]
    group v6.s[1]
    group v6.s[2]
    group v6.s[3]
    group v7.s[0]
    group v7.s[1]
    group v7.s[2]
    group v7.s[3]
    add x6, x6, #32
    add x7, x7, #32
    add x8, x8, #32
    add x9, x9, #32
    scvtf v24.4s, v24.4s
    subs x5, x5, #1
    fmla v25.4s, v26.4s, v24.4s
    b.ne 3b
    st1 {v25.s}[0], [x10], #4
    st1 {v25.s}[1], [x11], #4
    st1 {v25.s}[2], [x12], #4
    st1 {v25.s}[3], [x13], #4
    subs x14, x14, #1
    b.ne 2b
    ret
OXE_FUNC_END(oxe_iq4xs_four)
OXE_STACK_NOTE
