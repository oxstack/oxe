#include "../../kernels-sys/csrc/oxe_asm_macros.h"
// Four residual streams, eight features at a time. x0 output, x1 residual,
// x2 block (MoE for FFN), x3 tap output or shared expert input, x4 weights
// [inject0..3, shared gate], x5 stream stride in bytes, x6 positive tile count.
// Keep the same FMLA operands and tap reduction tree as flash_graph.cpp.
.text
.macro hc_post name, ffn
.p2align 5
OXE_FUNC_BEGIN(\name)
OXE_SYM(\name):
    ldr q0, [x4]
    .if \ffn
    ldr s1, [x4, #16]
    .else
    fmov v1.4s, #0.25
    .endif
    add x7, x1, x5
    add x8, x7, x5
    add x9, x8, x5
    add x10, x0, x5
    add x11, x10, x5
    add x12, x11, x5
1:
    ldp q2, q3, [x2], #32
    .if \ffn
    ldp q4, q5, [x3], #32
    fmla v2.4s, v4.4s, v1.s[0]
    fmla v3.4s, v5.4s, v1.s[0]
    .endif
    ldp q16, q17, [x1], #32
    ldp q18, q19, [x7], #32
    ldp q20, q21, [x8], #32
    ldp q22, q23, [x9], #32
    fmla v16.4s, v2.4s, v0.s[0]
    fmla v17.4s, v3.4s, v0.s[0]
    fmla v18.4s, v2.4s, v0.s[1]
    fmla v19.4s, v3.4s, v0.s[1]
    fmla v20.4s, v2.4s, v0.s[2]
    fmla v21.4s, v3.4s, v0.s[2]
    fmla v22.4s, v2.4s, v0.s[3]
    fmla v23.4s, v3.4s, v0.s[3]
    stp q16, q17, [x0], #32
    stp q18, q19, [x10], #32
    stp q20, q21, [x11], #32
    stp q22, q23, [x12], #32
    .if !\ffn
    fadd v16.4s, v16.4s, v18.4s
    fadd v17.4s, v17.4s, v19.4s
    fadd v20.4s, v20.4s, v22.4s
    fadd v21.4s, v21.4s, v23.4s
    fadd v16.4s, v16.4s, v20.4s
    fadd v17.4s, v17.4s, v21.4s
    fmul v16.4s, v16.4s, v1.4s
    fmul v17.4s, v17.4s, v1.4s
    stp q16, q17, [x3], #32
    .endif
    subs x6, x6, #1
    b.ne 1b
    ret
OXE_FUNC_END(\name)
.endm
hc_post fg_hc_tap4, 0
hc_post fg_hc_ffn4, 1
OXE_STACK_NOTE
