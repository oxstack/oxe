// SPDX-License-Identifier: MIT
#include "../../../kernels-sys/csrc/oxe_asm_macros.h"
// Four FP32 queries (512 floats apart) by four transposed keys.
// Accumulate along K in source order. Integer dot products would round Q.
.text
.p2align 5
OXE_FUNC_BEGIN(fitq_qk4)
#ifndef __APPLE__
.hidden fitq_qk4
#endif
OXE_SYM(fitq_qk4):
    add x3, x0, #2048
    add x4, x3, #2048
    add x5, x4, #2048
    mov w6, #64
    movi v16.4s, #0
    movi v17.4s, #0
    movi v18.4s, #0
    movi v19.4s, #0
.macro qk key, lane
    fmul v20.4s, v\key\().4s, v0.s[\lane]
    fmul v21.4s, v\key\().4s, v1.s[\lane]
    fmul v22.4s, v\key\().4s, v2.s[\lane]
    fmul v23.4s, v\key\().4s, v3.s[\lane]
    fadd v16.4s, v16.4s, v20.4s
    fadd v17.4s, v17.4s, v21.4s
    fadd v18.4s, v18.4s, v22.4s
    fadd v19.4s, v19.4s, v23.4s
.endm
1:
    ldr q0, [x0], #16
    ldr q1, [x3], #16
    ldr q2, [x4], #16
    ldr q3, [x5], #16
    ldp q4, q5, [x1], #32
    ldp q6, q7, [x1], #32
    qk 4, 0
    qk 5, 1
    qk 6, 2
    qk 7, 3
    subs w6, w6, #1
    b.ne 1b
    stp q16, q17, [x2]
    stp q18, q19, [x2, #32]
    ret
OXE_FUNC_END(fitq_qk4)
.purgem qk

// x0 = state[128][128], x1 = K, x2 = Q, x3 = V, x4 = output
// s0 = decay, s1 = beta. Tile 32 independent value lanes in registers.
.p2align 5
OXE_FUNC_BEGIN(fitq_delta)
#ifndef __APPLE__
.hidden fitq_delta
#endif
OXE_SYM(fitq_delta):
    mov x5,x0
// x5 is a distinct read-only checkpoint on the first speculative row,
// or aliases the output state for all subsequent rows.
OXE_FUNC_BEGIN(fitq_delta_from)
#ifndef __APPLE__
.hidden fitq_delta_from
#endif
OXE_SYM(fitq_delta_from):
    mov x8,x5
    mov x5, #0
2:
    add x6, x8, x5
    mov x7, #0
.irp i,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
    movi v\i\().4s, #0
.endr
3:
    prfm pldl1keep,[x6,#512]
    ldr s2, [x1,x7]
.macro dot4 off, a,b,c,d
    ldp q4,q5,[x6,#\off]
    ldp q6,q7,[x6,#(\off+32)]
    fmul v4.4s,v4.4s,v2.s[0]
    fmul v5.4s,v5.4s,v2.s[0]
    fmul v6.4s,v6.4s,v2.s[0]
    fmul v7.4s,v7.4s,v2.s[0]
    fadd v\a\().4s,v\a\().4s,v4.4s
    fadd v\b\().4s,v\b\().4s,v5.4s
    fadd v\c\().4s,v\c\().4s,v6.4s
    fadd v\d\().4s,v\d\().4s,v7.4s
.endm
    dot4 0,16,17,18,19
    dot4 64,20,21,22,23
    add x6,x6,#512
    add x7,x7,#4
    cmp x7,#512
    b.ne 3b
    add x6,x3,x5
.irp i,16,17,18,19,20,21,22,23
    ldr q4,[x6],#16
    fmul v\i\().4s,v\i\().4s,v0.s[0]
    fsub v\i\().4s,v4.4s,v\i\().4s
    fmul v\i\().4s,v\i\().4s,v1.s[0]
.endr
    add x6,x8,x5
    add x9,x0,x5
    mov x7,#0
4:
    prfm pldl1keep,[x6,#512]
    ldr s2,[x1,x7]
    ldr s3,[x2,x7]
.macro update off,a,b,c,d
    ldp q4,q5,[x6,#\off]
    fmul v6.4s,v\a\().4s,v2.s[0]
    fmul v7.4s,v\b\().4s,v2.s[0]
    fmul v4.4s,v4.4s,v0.s[0]
    fmul v5.4s,v5.4s,v0.s[0]
    fadd v4.4s,v4.4s,v6.4s
    fadd v5.4s,v5.4s,v7.4s
    stp q4,q5,[x9,#\off]
    fmul v4.4s,v4.4s,v3.s[0]
    fmul v5.4s,v5.4s,v3.s[0]
    fadd v\c\().4s,v\c\().4s,v4.4s
    fadd v\d\().4s,v\d\().4s,v5.4s
.endm
    update 0,16,17,24,25
    update 32,18,19,26,27
    update 64,20,21,28,29
    update 96,22,23,30,31
    add x6,x6,#512
    add x9,x9,#512
    add x7,x7,#4
    cmp x7,#512
    b.ne 4b
    add x6,x4,x5
    stp q24,q25,[x6]
    stp q26,q27,[x6,#32]
    stp q28,q29,[x6,#64]
    stp q30,q31,[x6,#96]
    add x5,x5,#128
    cmp x5,#512
    b.ne 2b
    ret
OXE_FUNC_END(fitq_delta_from)
OXE_FUNC_END(fitq_delta)
.purgem update
.purgem dot4

// Ordered PV for four heads and four values. Load the output tile once
// per pool. x0 = Y[4][256], x1 = V[4][256], x2 = probabilities[4][4].
.p2align 5
OXE_FUNC_BEGIN(fitq_pv4)
#ifndef __APPLE__
.hidden fitq_pv4
#endif
OXE_SYM(fitq_pv4):
    ldp q0,q1,[x2]
    ldp q2,q3,[x2,#32]
    add x3,x0,#1024
    add x4,x3,#1024
    add x5,x4,#1024
    mov w6,#64
.macro pv lane
    ldr q4,[x1,#(1024*\lane)]
    fmul v20.4s,v4.4s,v0.s[\lane]
    fmul v21.4s,v4.4s,v1.s[\lane]
    fmul v22.4s,v4.4s,v2.s[\lane]
    fmul v23.4s,v4.4s,v3.s[\lane]
    fadd v16.4s,v16.4s,v20.4s
    fadd v17.4s,v17.4s,v21.4s
    fadd v18.4s,v18.4s,v22.4s
    fadd v19.4s,v19.4s,v23.4s
.endm
5:
    ldr q16,[x0]
    ldr q17,[x3]
    ldr q18,[x4]
    ldr q19,[x5]
    pv 0
    pv 1
    pv 2
    pv 3
    str q16,[x0],#16
    str q17,[x3],#16
    str q18,[x4],#16
    str q19,[x5],#16
    add x1,x1,#16
    subs w6,w6,#1
    b.ne 5b
    ret
OXE_FUNC_END(fitq_pv4)
.purgem pv

// One query by up to four keys. Maintain the exact K dependency chain.
.p2align 5
OXE_FUNC_BEGIN(fitq_qk1)
#ifndef __APPLE__
.hidden fitq_qk1
#endif
OXE_SYM(fitq_qk1):
    movi v16.4s,#0
    mov w3,#64
6:
    ldr q0,[x0],16
    ldp q1,q2,[x1],32
    ldp q3,q4,[x1],32
    fmul v1.4s,v1.4s,v0.s[0]
    fmul v2.4s,v2.4s,v0.s[1]
    fmul v3.4s,v3.4s,v0.s[2]
    fmul v4.4s,v4.4s,v0.s[3]
    fadd v16.4s,v16.4s,v1.4s
    fadd v16.4s,v16.4s,v2.4s
    fadd v16.4s,v16.4s,v3.4s
    fadd v16.4s,v16.4s,v4.4s
    subs w3,w3,#1
    b.ne 6b
    str q16,[x2]
    ret
OXE_FUNC_END(fitq_qk1)

// x3 is the number of valid rows. Never multiply stale tail values.
.p2align 5
OXE_FUNC_BEGIN(fitq_pv1)
#ifndef __APPLE__
.hidden fitq_pv1
#endif
OXE_SYM(fitq_pv1):
    ldr q0,[x2]
    mov w4,#32
7:
    ldp q1,q2,[x0]
    mov x5,x1
.macro row1 lane
    ldp q3,q4,[x5]
    add x5,x5,#1024
    fmul v3.4s,v3.4s,v0.s[\lane]
    fmul v4.4s,v4.4s,v0.s[\lane]
    fadd v1.4s,v1.4s,v3.4s
    fadd v2.4s,v2.4s,v4.4s
.endm
    row1 0
    cmp x3,#1
    b.eq 8f
    row1 1
    cmp x3,#2
    b.eq 8f
    row1 2
    cmp x3,#3
    b.eq 8f
    row1 3
8:
    stp q1,q2,[x0],32
    add x1,x1,#32
    subs w4,w4,#1
    b.ne 7b
    ret
OXE_FUNC_END(fitq_pv1)
.purgem row1


// x0 = [128,4] transposed FP32 queries, x1 = one FP16 key,
// x2 = four FP32 sums. Each lane follows the scalar multiply/add order.
.p2align 5
OXE_FUNC_BEGIN(fitq_pool4)
#ifndef __APPLE__
.hidden fitq_pool4
#endif
OXE_SYM(fitq_pool4):
    movi v0.4s, #0
    mov w3, #16
1:
    ldr q1, [x1], #16
    fcvtl2 v2.4s, v1.8h
    fcvtl v1.4s, v1.4h
.irp reg,1,2
    ldp q3,q4,[x0],#32
    ldp q5,q6,[x0],#32
    fmul v3.4s,v3.4s,v\reg\().s[0]
    fmul v4.4s,v4.4s,v\reg\().s[1]
    fmul v5.4s,v5.4s,v\reg\().s[2]
    fmul v6.4s,v6.4s,v\reg\().s[3]
    fadd v0.4s,v0.4s,v3.4s
    fadd v0.4s,v0.4s,v4.4s
    fadd v0.4s,v0.4s,v5.4s
    fadd v0.4s,v0.4s,v6.4s
.endr
    subs w3,w3,#1
    b.ne 1b
    str q0, [x2]
    ret
OXE_FUNC_END(fitq_pool4)
OXE_STACK_NOTE
