#include "../../kernels-sys/csrc/oxe_asm_macros.h"

.text
// x0: values, x1: signs, x2: blocks, s0: normalization.
// Butterfly in lane order, preserving the scalar stage sequence.
.macro pair a, b
    fadd v4.4s, \a\().4s, \b\().4s
    fsub \b\().4s, \a\().4s, \b\().4s
    mov \a\().16b, v4.16b
.endm
.macro four a,b,c,d,inverse
    ld4 {v0.4s-v3.4s}, [x3], #64
.if !\inverse
    ld4 {v16.4s-v19.4s}, [x1], #64
    fmul v0.4s, v0.4s, v16.4s
    fmul v1.4s, v1.4s, v17.4s
    fmul v2.4s, v2.4s, v18.4s
    fmul v3.4s, v3.4s, v19.4s
.endif
    fadd v4.4s,v0.4s,v1.4s
    fsub v5.4s,v0.4s,v1.4s
    fadd v6.4s,v2.4s,v3.4s
    fsub v7.4s,v2.4s,v3.4s
    fadd v0.4s,v4.4s,v6.4s
    fadd v1.4s,v5.4s,v7.4s
    fsub v2.4s,v4.4s,v6.4s
    fsub v3.4s,v5.4s,v7.4s
    trn1 v4.4s, v0.4s, v1.4s
    trn2 v5.4s, v0.4s, v1.4s
    trn1 v6.4s, v2.4s, v3.4s
    trn2 v7.4s, v2.4s, v3.4s
    trn1 \a\().2d, v4.2d, v6.2d
    trn1 \b\().2d, v5.2d, v7.2d
    trn2 \c\().2d, v4.2d, v6.2d
    trn2 \d\().2d, v5.2d, v7.2d
    fadd v0.4s,\a\().4s,\b\().4s
    fsub v1.4s,\a\().4s,\b\().4s
    fadd v2.4s,\c\().4s,\d\().4s
    fsub v3.4s,\c\().4s,\d\().4s
    fadd \a\().4s,v0.4s,v2.4s
    fadd \b\().4s,v1.4s,v3.4s
    fsub \c\().4s,v0.4s,v2.4s
    fsub \d\().4s,v1.4s,v3.4s
.endm
.macro chunk inverse
    four v24,v25,v26,v27,\inverse
    four v20,v21,v22,v23,\inverse
    pair v24,v20
    pair v25,v21
    pair v26,v22
    pair v27,v23
.endm
.macro rotate n, name, inverse=0
OXE_FUNC_BEGIN(\name)
#ifdef __ELF__
.hidden \name
#endif
OXE_SYM(\name):
    dup v31.4s, v0.s[0]
    mov x3, x0
1:
.rept (\n / 32)
    chunk \inverse
.if \n == 32
    fmul v24.4s, v24.4s, v31.4s
    fmul v25.4s, v25.4s, v31.4s
    fmul v26.4s, v26.4s, v31.4s
    fmul v27.4s, v27.4s, v31.4s
    fmul v20.4s, v20.4s, v31.4s
    fmul v21.4s, v21.4s, v31.4s
    fmul v22.4s, v22.4s, v31.4s
    fmul v23.4s, v23.4s, v31.4s

.endif
    stp q24,q25,[x0],#32
    stp q26,q27,[x0],#32
    stp q20,q21,[x0],#32
    stp q22,q23,[x0],#32
.endr
.if \n >= 64
    sub x5,x0,#(\n * 4)
.rept 4
    ldp q0,q1,[x5]
    ldp q2,q3,[x5,#128]
    fadd v4.4s,v0.4s,v2.4s
    fadd v5.4s,v1.4s,v3.4s
    fsub v6.4s,v0.4s,v2.4s
    fsub v7.4s,v1.4s,v3.4s
.if \n == 128
    ldp q0,q1,[x5,#256]
    ldp q2,q3,[x5,#384]
    fadd v16.4s,v0.4s,v2.4s
    fadd v17.4s,v1.4s,v3.4s
    fsub v18.4s,v0.4s,v2.4s
    fsub v19.4s,v1.4s,v3.4s
    fsub v0.4s,v4.4s,v16.4s
    fsub v1.4s,v5.4s,v17.4s
    fsub v2.4s,v6.4s,v18.4s
    fsub v3.4s,v7.4s,v19.4s
    fadd v4.4s,v4.4s,v16.4s
    fadd v5.4s,v5.4s,v17.4s
    fadd v6.4s,v6.4s,v18.4s
    fadd v7.4s,v7.4s,v19.4s
    fmul v0.4s,v0.4s,v31.4s
    fmul v1.4s,v1.4s,v31.4s
    fmul v2.4s,v2.4s,v31.4s
    fmul v3.4s,v3.4s,v31.4s
.if \inverse
    ldp q16,q17,[x1,#256]
    ldp q18,q19,[x1,#384]
    fmul v0.4s,v0.4s,v16.4s
    fmul v1.4s,v1.4s,v17.4s
    fmul v2.4s,v2.4s,v18.4s
    fmul v3.4s,v3.4s,v19.4s
    ldp q16,q17,[x1]
    ldp q18,q19,[x1,#128]
    add x1,x1,#32
    fmul v4.4s,v4.4s,v16.4s
    fmul v5.4s,v5.4s,v17.4s
    fmul v6.4s,v6.4s,v18.4s
    fmul v7.4s,v7.4s,v19.4s
.endif
    stp q0,q1,[x5,#256]
    stp q2,q3,[x5,#384]
.endif
    fmul v4.4s,v4.4s,v31.4s
    fmul v5.4s,v5.4s,v31.4s
    fmul v6.4s,v6.4s,v31.4s
    fmul v7.4s,v7.4s,v31.4s
    stp q6,q7,[x5,#128]
    stp q4,q5,[x5],#32
.endr
.endif
.if \inverse
    add x1,x1,#384
.endif
    subs x2,x2,#1
    b.ne 1b
    ret
OXE_FUNC_END(\name)
.endm
rotate 32,nemo_rotate_32
rotate 64,nemo_rotate_64
rotate 128,nemo_rotate_128
rotate 128,nemo_inverse_128,1
OXE_STACK_NOTE
