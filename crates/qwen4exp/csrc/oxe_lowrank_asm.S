#include "../../kernels-sys/csrc/oxe_asm_macros.h"
// void oxe_lr_mv(i8 *packed, float *x, float *out, size_t rows, size_t cols, float scale)
// 16 output rows per panel, consecutive columns. Four independent FP32 FMA
// chains preserve scalar input order. Apply the matrix scale once per output.
.text
.p2align 4
OXE_FUNC_BEGIN(oxe_lr_mv)
OXE_SYM(oxe_lr_mv):
    dup v0.4s, v0.s[0]
1:
    mov x5, x1
    movi v16.4s, #0
    movi v17.4s, #0
    movi v18.4s, #0
    movi v19.4s, #0
    // All signed bytes are exactly representable in binary16. Convert
    // eight at a time and widen before the original FP32 operations.
    mov x6, x4
2:
    ldr s2, [x5], #4
    ldr q1, [x0], #16
    sshll v3.8h, v1.8b, #0
    sshll2 v4.8h, v1.16b, #0
    scvtf v3.8h, v3.8h
    scvtf v4.8h, v4.8h
    fcvtl v5.4s, v3.4h
    fcvtl2 v6.4s, v3.8h
    fcvtl v7.4s, v4.4h
    fcvtl2 v1.4s, v4.8h
    fmla v16.4s, v5.4s, v2.s[0]
    fmla v17.4s, v6.4s, v2.s[0]
    fmla v18.4s, v7.4s, v2.s[0]
    fmla v19.4s, v1.4s, v2.s[0]
    subs x6, x6, #1
    b.ne 2b
    fmul v16.4s, v16.4s, v0.4s
    fmul v17.4s, v17.4s, v0.4s
    fmul v18.4s, v18.4s, v0.4s
    fmul v19.4s, v19.4s, v0.4s
    stp q16, q17, [x2], #32
    stp q18, q19, [x2], #32
    subs x3, x3, #16
    b.ne 1b
    ret
OXE_FUNC_END(oxe_lr_mv)
OXE_STACK_NOTE
