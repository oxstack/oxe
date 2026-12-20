#include "../../kernels-sys/csrc/oxe_asm_macros.h"
.text
// Four contiguous pool keys by four query heads. Keep each lane's
// low/high FMA sequence and the two pairwise reductions of the graph.
.macro score k,a,b,c,d,half
.if \half
    fmlal \a\().4s, \k\().4h, v0.4h
    fmlal \b\().4s, \k\().4h, v1.4h
    fmlal \c\().4s, \k\().4h, v2.4h
    fmlal \d\().4s, \k\().4h, v3.4h
    fmlal2 \a\().4s, \k\().4h, v0.4h
    fmlal2 \b\().4s, \k\().4h, v1.4h
    fmlal2 \c\().4s, \k\().4h, v2.4h
    fmlal2 \d\().4s, \k\().4h, v3.4h
.else
    fcvtl \k\().4s, \k\().4h
    fmla \a\().4s, \k\().4s, v0.4s
    fmla \b\().4s, \k\().4s, v1.4s
    fmla \c\().4s, \k\().4s, v2.4s
    fmla \d\().4s, \k\().4s, v3.4s
.endif
.endm
.macro finish_key a,b,c,d
    faddp \a\().4s, \a\().4s, \b\().4s
    faddp \c\().4s, \c\().4s, \d\().4s
    faddp \a\().4s, \a\().4s, \c\().4s
    fmax \a\().4s, \a\().4s, v1.4s
    fmul \a\().4s, \a\().4s, v0.s[0]
.endm
.macro scan half
    fmov w6, s0
1:
.if \half
    prfm pldl1keep, [x0, #1024]
    prfm pldl1keep, [x0, #1280]
    prfm pldl1keep, [x0, #1536]
    prfm pldl1keep, [x0, #1792]
.endif
    mov x4, x1
    mov x5, x0
    movi v16.4s, #0
    movi v17.4s, #0
    movi v18.4s, #0
    movi v19.4s, #0
    movi v20.4s, #0
    movi v21.4s, #0
    movi v22.4s, #0
    movi v23.4s, #0
    movi v24.4s, #0
    movi v25.4s, #0
    movi v26.4s, #0
    movi v27.4s, #0
    movi v28.4s, #0
    movi v29.4s, #0
    movi v30.4s, #0
    movi v31.4s, #0
.if \half
    mov w7, #8
2:
    .irp st,0,1
    ldr q0, [x4, #(\st * 16)]
    ldr q1, [x4, #(256 + \st * 16)]
    ldr q2, [x4, #(512 + \st * 16)]
    ldr q3, [x4, #(768 + \st * 16)]
    ldr q4, [x5, #(\st * 16)]
    ldr q5, [x5, #(256 + \st * 16)]
    ldr q6, [x5, #(512 + \st * 16)]
    ldr q7, [x5, #(768 + \st * 16)]
    score v4,v16,v17,v18,v19,1
    score v5,v20,v21,v22,v23,1
    score v6,v24,v25,v26,v27,1
    score v7,v28,v29,v30,v31,1
    .endr
    add x4, x4, #32
    add x5, x5, #32
    subs w7, w7, #1
    b.ne 2b
.else
    mov w7, #32
2:
    ldr q0, [x4]
    ldr q1, [x4, #512]
    ldr q2, [x4, #1024]
    ldr q3, [x4, #1536]
    ldr d4, [x5]
    ldr d5, [x5, #256]
    ldr d6, [x5, #512]
    ldr d7, [x5, #768]
    score v4,v16,v17,v18,v19,0
    score v5,v20,v21,v22,v23,0
    score v6,v24,v25,v26,v27,0
    score v7,v28,v29,v30,v31,0
    add x4, x4, #16
    add x5, x5, #8
    subs w7, w7, #1
    b.ne 2b
.endif
    fmov s0, w6
    movi v1.4s, #0
    finish_key v16,v17,v18,v19
    finish_key v20,v21,v22,v23
    finish_key v24,v25,v26,v27
    finish_key v28,v29,v30,v31
    faddp v2.4s, v16.4s, v20.4s
    faddp v3.4s, v24.4s, v28.4s
    faddp v2.4s, v2.4s, v3.4s
    str q2, [x2], #16
    add x0, x0, #1024
    subs x3, x3, #4
    b.ne 1b
    ret
.endm
OXE_FUNC_BEGIN(fg_qsa_decode_f32)
OXE_SYM(fg_qsa_decode_f32):
    scan 0
OXE_FUNC_END(fg_qsa_decode_f32)
#ifdef __ARM_FEATURE_FP16_FML
OXE_FUNC_BEGIN(fg_qsa_decode_f16)
OXE_SYM(fg_qsa_decode_f16):
    scan 1
OXE_FUNC_END(fg_qsa_decode_f16)
#endif
OXE_STACK_NOTE
