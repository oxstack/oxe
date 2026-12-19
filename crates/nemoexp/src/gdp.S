#include "../../kernels-sys/csrc/oxe_asm_macros.h"
.text
// Four-tap GDP convolution, eight channels per iteration. Keep the
// original left-to-right additions separate from each rounded product.
// The caller applies the same scalar SiLU after the entire stripe.
OXE_FUNC_BEGIN(nemo_conv)
OXE_SYM(nemo_conv):
1:
    ld4 {v0.4s-v3.4s}, [x4], #64
    ld4 {v4.4s-v7.4s}, [x4], #64

    ldp q16, q17, [x0], #32
    fmul v18.4s, v16.4s, v0.4s
    fmul v19.4s, v17.4s, v4.4s
    mov v20.16b, v18.16b
    mov v21.16b, v19.16b
    ldp q16, q17, [x1], #32
    fmul v18.4s, v16.4s, v1.4s
    fmul v19.4s, v17.4s, v5.4s
    fadd v20.4s, v20.4s, v18.4s
    fadd v21.4s, v21.4s, v19.4s
    ldp q16, q17, [x2], #32
    fmul v18.4s, v16.4s, v2.4s
    fmul v19.4s, v17.4s, v6.4s
    fadd v20.4s, v20.4s, v18.4s
    fadd v21.4s, v21.4s, v19.4s
    ldp q16, q17, [x3], #32
    fmul v18.4s, v16.4s, v3.4s
    fmul v19.4s, v17.4s, v7.4s
    fadd v20.4s, v20.4s, v18.4s
    fadd v21.4s, v21.4s, v19.4s
    stp q20, q21, [x5], #32
    subs x6, x6, #8
    b.ne 1b
    ret
OXE_FUNC_END(nemo_conv)
OXE_STACK_NOTE
