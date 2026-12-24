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
.macro head query,lane,a,b,c,d
    fmul v12.4s, v0.4s, \query\().s[\lane]
    fmul v13.4s, v1.4s, \query\().s[\lane]
    fmul v14.4s, v2.4s, \query\().s[\lane]
    fmul v15.4s, v3.4s, \query\().s[\lane]
    fadd \a\().4s, \a\().4s, v12.4s
    fadd \b\().4s, \b\().4s, v13.4s
    fadd \c\().4s, \c\().4s, v14.4s
    fadd \d\().4s, \d\().4s, v15.4s
.endm
    stp d12, d13, [sp, #-32]!
    stp d14, d15, [sp, #16]
1:
    prfm pldl1keep, [x1, #1024]
    prfm pldl1keep, [x1, #1152]
    ldr q4, [x0, #0]
    ldr q5, [x0, #1024]
    ldr q6, [x0, #2048]
    ldr q7, [x0, #3072]
    add x0, x0, #16
.irp lane,0,1,2,3
    ldp q0, q1, [x1], #32
    ldp q2, q3, [x1], #32
    head v4,\lane,v16,v17,v18,v19
    head v5,\lane,v20,v21,v22,v23
    head v6,\lane,v24,v25,v26,v27
    head v7,\lane,v28,v29,v30,v31
.endr
    subs w4, w4, #1
    b.ne 1b
    ldp d14, d15, [sp, #16]
    ldp d12, d13, [sp], #32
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
