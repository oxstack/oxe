#include "../../kernels-sys/csrc/oxe_asm_macros.h"

// Matrix::native_dot, one token. Widen in registers and preserve
// the eight FP32 chains, including the final left-to-right sum.
.text
.macro dot half
    movi v0.4s, #0
    movi v1.4s, #0
1:
    prfm pldl1strm, [x0, #1024]
    ldnp q2, q3, [x0]
    add x0, x0, #32
    ldp q4, q5, [x1], #32
    ldp q6, q7, [x1], #32
.if \half
    fcvtl v16.4s, v2.4h
    fcvtl2 v17.4s, v2.8h
    fcvtl v18.4s, v3.4h
    fcvtl2 v19.4s, v3.8h
.else
    shll v16.4s, v2.4h, #16
    shll2 v17.4s, v2.8h, #16
    shll v18.4s, v3.4h, #16
    shll2 v19.4s, v3.8h, #16
.endif
    fmul v16.4s, v16.4s, v4.4s
    fmul v17.4s, v17.4s, v5.4s
    fmul v18.4s, v18.4s, v6.4s
    fmul v19.4s, v19.4s, v7.4s
    fadd v0.4s, v0.4s, v16.4s
    fadd v1.4s, v1.4s, v17.4s
    fadd v0.4s, v0.4s, v18.4s
    fadd v1.4s, v1.4s, v19.4s
    subs x2, x2, #1
    b.ne 1b
    mov s2, v0.s[1]
    mov s3, v0.s[2]
    mov s4, v0.s[3]
    mov s5, v1.s[1]
    mov s6, v1.s[2]
    mov s7, v1.s[3]
    fadd s0, s0, s2
    fadd s0, s0, s3
    fadd s0, s0, s4
    fadd s0, s0, s1
    fadd s0, s0, s5
    fadd s0, s0, s6
    fadd s0, s0, s7
    ret
.endm

.p2align 5
OXE_FUNC_BEGIN(nemo_native_bf16)
OXE_SYM(nemo_native_bf16):
    dot 0
OXE_FUNC_END(nemo_native_bf16)

.p2align 5
OXE_FUNC_BEGIN(nemo_native_f16)
OXE_SYM(nemo_native_f16):
    dot 1
OXE_FUNC_END(nemo_native_f16)

// Four independent pairs of accumulators reuse each widened vector.
.macro token ptr, lo, hi
    ldp q20, q21, [\ptr], #32
    fmul v20.4s, v16.4s, v20.4s
    fmul v21.4s, v17.4s, v21.4s
    fadd \lo, \lo, v20.4s
    fadd \hi, \hi, v21.4s
.endm

// Transpose into token order for the strictly ordered horizontal sum.
.macro transpose a,b,c,d
    zip1 v16.4s, \a, \b
    zip2 v17.4s, \a, \b
    zip1 v18.4s, \c, \d
    zip2 v19.4s, \c, \d
    zip1 v20.2d, v16.2d, v18.2d
    zip2 v21.2d, v16.2d, v18.2d
    zip1 v22.2d, v17.2d, v19.2d
    zip2 v23.2d, v17.2d, v19.2d
.endm

.macro four half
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
1:
    ldr q18, [x0], #16
.if \half
    fcvtl v16.4s, v18.4h
    fcvtl2 v17.4s, v18.8h
.else
    shll v16.4s, v18.4h, #16
    shll2 v17.4s, v18.8h, #16
.endif
    token x4, v0.4s, v1.4s
    token x5, v2.4s, v3.4s
    token x6, v4.4s, v5.4s
    token x7, v6.4s, v7.4s
    subs x2, x2, #1
    b.ne 1b
    transpose v0.4s,v2.4s,v4.4s,v6.4s
    fadd v0.4s, v20.4s, v21.4s
    fadd v0.4s, v0.4s, v22.4s
    fadd v0.4s, v0.4s, v23.4s
    transpose v1.4s,v3.4s,v5.4s,v7.4s
    fadd v0.4s, v0.4s, v20.4s
    fadd v0.4s, v0.4s, v21.4s
    fadd v0.4s, v0.4s, v22.4s
    fadd v0.4s, v0.4s, v23.4s
    str q0, [x3]
    ret
.endm
.p2align 5
OXE_FUNC_BEGIN(nemo_native_bf16_four)
OXE_SYM(nemo_native_bf16_four):
    four 0
OXE_FUNC_END(nemo_native_bf16_four)
.p2align 5
OXE_FUNC_BEGIN(nemo_native_f16_four)
OXE_SYM(nemo_native_f16_four):
    four 1
OXE_FUNC_END(nemo_native_f16_four)
OXE_STACK_NOTE
