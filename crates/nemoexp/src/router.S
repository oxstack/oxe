#include "../../kernels-sys/csrc/oxe_asm_macros.h"
// Four BF16 router rows, one shared FP32 input. x0 weights, x1 input,
// x2 four outputs, x3 positive number of eight-element chunks per row.
// Keep multiplication and addition separately rounded as in router_block.
.text
.macro pair ptr,a,b
    ldr q2,[\ptr],#16
    shll v3.4s,v2.4h,#16
    shll2 v4.4s,v2.8h,#16
    fmul v3.4s,v3.4s,v0.4s
    fmul v4.4s,v4.4s,v1.4s
    fadd \a\().4s,\a\().4s,v3.4s
    fadd \b\().4s,\b\().4s,v4.4s
.endm
// Transpose four partials per row so each lane can sum in column order.
.macro fold a,b,c,d
    trn1 v0.4s,\a\().4s,\b\().4s
    trn2 v1.4s,\a\().4s,\b\().4s
    trn1 v2.4s,\c\().4s,\d\().4s
    trn2 v3.4s,\c\().4s,\d\().4s
    zip1 v4.2d,v0.2d,v2.2d
    zip1 v5.2d,v1.2d,v3.2d
    zip2 v6.2d,v0.2d,v2.2d
    zip2 v7.2d,v1.2d,v3.2d
    fadd v24.4s,v24.4s,v4.4s
    fadd v24.4s,v24.4s,v5.4s
    fadd v24.4s,v24.4s,v6.4s
    fadd v24.4s,v24.4s,v7.4s
.endm
.p2align 5
OXE_FUNC_BEGIN(nemo_router4)
OXE_SYM(nemo_router4):
    add x4,x0,x3,lsl #4
    add x5,x4,x3,lsl #4
    add x6,x5,x3,lsl #4
    movi v16.4s,#0
    movi v17.4s,#0
    movi v18.4s,#0
    movi v19.4s,#0
    movi v20.4s,#0
    movi v21.4s,#0
    movi v22.4s,#0
    movi v23.4s,#0
1:
    ldp q0,q1,[x1],#32
    pair x0,v16,v17
    pair x4,v18,v19
    pair x5,v20,v21
    pair x6,v22,v23
    subs x3,x3,#1
    b.ne 1b
    movi v24.4s,#0
    fold v16,v18,v20,v22
    fold v17,v19,v21,v23
    str q24,[x2]
    ret
OXE_FUNC_END(nemo_router4)
OXE_STACK_NOTE
