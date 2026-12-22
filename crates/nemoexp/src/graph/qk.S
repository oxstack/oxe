#include "../../../kernels-sys/csrc/oxe_asm_macros.h"

// Four 256-channel heads x sixteen keys. Keep sixteen ordered reductions
// live, advancing one channel at a time. x3 is the score pitch in floats.
.text
OXE_FUNC_BEGIN(nemo_qk)
#ifdef __ELF__
.hidden nemo_qk
#endif
OXE_SYM(nemo_qk):
    mov w4, #64
.irp acc,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
    movi v\acc\().4s, #128, lsl #24 // -0.0
.endr
.macro head offset,a,b,c,d
    ldr s4, [x0, #\offset]
    fmul v5.4s, v0.4s, v4.s[0]
    fadd \a\().4s, \a\().4s, v5.4s
    fmul v5.4s, v1.4s, v4.s[0]
    fadd \b\().4s, \b\().4s, v5.4s
    fmul v5.4s, v2.4s, v4.s[0]
    fadd \c\().4s, \c\().4s, v5.4s
    fmul v5.4s, v3.4s, v4.s[0]
    fadd \d\().4s, \d\().4s, v5.4s
.endm
1:
.rept 4
    ldp q0, q1, [x1], #32
    ldp q2, q3, [x1], #32
    head 0,v16,v17,v18,v19
    head 1024,v20,v21,v22,v23
    head 2048,v24,v25,v26,v27
    head 3072,v28,v29,v30,v31
    add x0, x0, #4
.endr
    subs w4, w4, #1
    b.ne 1b
    stp q16, q17, [x2]
    stp q18, q19, [x2, #32]
    add x2, x2, x3, lsl #2
    stp q20, q21, [x2]
    stp q22, q23, [x2, #32]
    add x2, x2, x3, lsl #2
    stp q24, q25, [x2]
    stp q26, q27, [x2, #32]
    add x2, x2, x3, lsl #2
    stp q28, q29, [x2]
    stp q30, q31, [x2, #32]
    ret
OXE_FUNC_END(nemo_qk)
OXE_STACK_NOTE
