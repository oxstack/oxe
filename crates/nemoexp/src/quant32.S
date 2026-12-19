#include "../../kernels-sys/csrc/oxe_asm_macros.h"

// One [f32; 32] -> repr(C) Block. Return zero without writing on
// exceptional inputs so Rust handles non-finites and tiny reciprocals.
.text
.p2align 4
OXE_FUNC_BEGIN(nemo_quant32)
OXE_SYM(nemo_quant32):
    ldp q0, q1, [x0]
    ldp q2, q3, [x0, #32]
    ldp q4, q5, [x0, #64]
    ldp q6, q7, [x0, #96]
    fabs v16.4s, v0.4s
    fabs v17.4s, v1.4s
    fabs v18.4s, v2.4s
    fabs v19.4s, v3.4s
    fabs v20.4s, v4.4s
    fabs v21.4s, v5.4s
    fabs v22.4s, v6.4s
    fabs v23.4s, v7.4s
    fmax v16.4s, v16.4s, v17.4s
    fmax v18.4s, v18.4s, v19.4s
    fmax v20.4s, v20.4s, v21.4s
    fmax v22.4s, v22.4s, v23.4s
    fmax v16.4s, v16.4s, v18.4s
    fmax v20.4s, v20.4s, v22.4s
    fmax v16.4s, v16.4s, v20.4s
    fmaxv s16, v16.4s
    mov w2, #0x42fe0000
    fmov s17, w2
    fmov s18, #1.0
    fdiv s19, s16, s17
    fmov w3, s16
    mov w4, #0x04000000 // 2^-119
    sub w3, w3, w4
    mov w4, #0x7b800000
    cmp w3, w4
    b.hs 1f
    fdiv s20, s18, s19
    str s19, [x1, #32]
.irp i,0,1,2,3,4,5,6,7
    fmul v\i\().4s, v\i\().4s, v20.s[0]
.endr
.irp i,0,1,2,3,4,5,6,7
    fcvtns v\i\().4s, v\i\().4s
.endr
    xtn v16.4h, v0.4s
    xtn v17.4h, v2.4s
    xtn v18.4h, v4.4s
    xtn v19.4h, v6.4s
    xtn2 v16.8h, v1.4s
    xtn2 v17.8h, v3.4s
    xtn2 v18.8h, v5.4s
    xtn2 v19.8h, v7.4s
    xtn v0.8b, v16.8h
    xtn v1.8b, v18.8h
    xtn2 v0.16b, v17.8h
    xtn2 v1.16b, v19.8h
    stp q0, q1, [x1]
    mov w0, #1
    ret
1:
    mov w0, #0
    ret
OXE_FUNC_END(nemo_quant32)
OXE_STACK_NOTE
