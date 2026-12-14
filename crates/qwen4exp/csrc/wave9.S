#include "../../kernels-sys/csrc/oxe_asm_macros.h"
// Two selected Q8_0 keys with the same lane mask. Keep both sets of
// eight FP16 dots live across each Q load. The half-rounding points and
// the upper + lower, pairwise, pairwise reduction are part of strict mode.
.text
.macro expand ptr,reg,a,b,c,d
    ldrh \reg,[\ptr],2
    ldp q24,q25,[\ptr],32
    sshll v\a\().8h,v24.8b,0
    sshll2 v\b\().8h,v24.16b,0
    sshll v\c\().8h,v25.8b,0
    sshll2 v\d\().8h,v25.16b,0
    scvtf v\a\().8h,v\a\().8h
    scvtf v\b\().8h,v\b\().8h
    scvtf v\c\().8h,v\c\().8h
    scvtf v\d\().8h,v\d\().8h
.endm
.macro step op,ka,kb,off
    ldr q24,[x6,#0+\off]
    ldr q25,[x6,#512+\off]
    ldr q26,[x6,#1024+\off]
    ldr q27,[x6,#1536+\off]
    ldr q28,[x6,#2048+\off]
    ldr q29,[x6,#2560+\off]
    ldr q30,[x6,#3072+\off]
    ldr q31,[x6,#3584+\off]
    \op v0.8h,v24.8h,v\ka\().8h
    \op v1.8h,v25.8h,v\ka\().8h
    \op v2.8h,v26.8h,v\ka\().8h
    \op v3.8h,v27.8h,v\ka\().8h
    \op v4.8h,v28.8h,v\ka\().8h
    \op v5.8h,v29.8h,v\ka\().8h
    \op v6.8h,v30.8h,v\ka\().8h
    \op v7.8h,v31.8h,v\ka\().8h
    \op v8.8h,v24.8h,v\kb\().8h
    \op v9.8h,v25.8h,v\kb\().8h
    \op v10.8h,v26.8h,v\kb\().8h
    \op v11.8h,v27.8h,v\kb\().8h
    \op v12.8h,v28.8h,v\kb\().8h
    \op v13.8h,v29.8h,v\kb\().8h
    \op v14.8h,v30.8h,v\kb\().8h
    \op v15.8h,v31.8h,v\kb\().8h
.endm
.macro widen i
    fcvtl2 v24.4s,v\i\().8h
    fcvtl v\i\().4s,v\i\().4h
    fadd v\i\().4s,v\i\().4s,v24.4s
.endm
.macro pair a,b
    faddp v\a\().4s,v\a\().4s,v\b\().4s
.endm

// x0,x1 keys, x2 Q, x3 Q scales, x4 acc[16][2][8], w5 nonzero mask.
.p2align 5
#ifndef __APPLE__
.hidden fg_w9_qk2
#endif
OXE_FUNC_BEGIN(fg_w9_qk2)
OXE_SYM(fg_w9_qk2):
    stp d8,d9,[sp,-64]!
    stp d10,d11,[sp,16]
    stp d12,d13,[sp,32]
    stp d14,d15,[sp,48]
    mov w7,8
1:
    expand x0,w12,16,17,18,19
    expand x1,w13,20,21,22,23
    mov w8,w5
2:
    rbit w9,w8
    clz w9,w9
    sub w10,w8,1
    and w8,w8,w10
    add x6,x2,x9,lsl 13
    add x10,x3,x9,lsl 8
    add x11,x4,x9,lsl 6
    step fmul,16,20,0
    step fmla,17,21,16
    step fmla,18,22,32
    step fmla,19,23,48
    fmov s25,w12
    fmov s26,w13
    fcvt s25,h25
    fcvt s26,h26
    ldp q27,q28,[x10]
    .irp i,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    widen \i
    .endr
    fmul v29.4s,v27.4s,v25.s[0]
    fmul v30.4s,v28.4s,v25.s[0]
    fmul v27.4s,v27.4s,v26.s[0]
    fmul v28.4s,v28.4s,v26.s[0]
    pair 0,1
    pair 2,3
    pair 4,5
    pair 6,7
    pair 8,9
    pair 10,11
    pair 12,13
    pair 14,15
    pair 0,2
    pair 4,6
    pair 8,10
    pair 12,14
    cmp w7,8
    bne 3f
    .irp i,1,5,9,13
    movi v\i\().4s,0
    .endr
    b 4f
3:
    ldp q1,q5,[x11]
    ldp q9,q13,[x11,32]
4:
    fmla v1.4s,v0.4s,v29.4s
    fmla v5.4s,v4.4s,v30.4s
    fmla v9.4s,v8.4s,v27.4s
    fmla v13.4s,v12.4s,v28.4s
    stp q1,q5,[x11]
    stp q9,q13,[x11,32]
    cbnz w8,2b
    add x2,x2,64
    add x3,x3,32
    subs w7,w7,1
    bne 1b
    ldp d10,d11,[sp,16]
    ldp d12,d13,[sp,32]
    ldp d14,d15,[sp,48]
    ldp d8,d9,[sp],64
    ret
OXE_FUNC_END(fg_w9_qk2)

// x0 dst, x1 optional shared expert, x2 slot pointers, x3 weights,
// x4 first byte, x5 positive 32-float tiles, x6 positive slot count.
// Keep slot order. Separate FMUL/FADD, including shared expert last.
.p2align 5
.macro add_tile
    fadd v0.4s,v0.4s,v16.4s
    fadd v1.4s,v1.4s,v17.4s
    fadd v2.4s,v2.4s,v18.4s
    fadd v3.4s,v3.4s,v19.4s
    fadd v4.4s,v4.4s,v20.4s
    fadd v5.4s,v5.4s,v21.4s
    fadd v6.4s,v6.4s,v22.4s
    fadd v7.4s,v7.4s,v23.4s
.endm
.macro weighted ptr,w,lane
    ldp q16,q17,[\ptr],32
    ldp q18,q19,[\ptr],32
    ldp q20,q21,[\ptr],32
    ldp q22,q23,[\ptr],32
    fmul v16.4s,v16.4s,v\w\().s[\lane]
    fmul v17.4s,v17.4s,v\w\().s[\lane]
    fmul v18.4s,v18.4s,v\w\().s[\lane]
    fmul v19.4s,v19.4s,v\w\().s[\lane]
    fmul v20.4s,v20.4s,v\w\().s[\lane]
    fmul v21.4s,v21.4s,v\w\().s[\lane]
    fmul v22.4s,v22.4s,v\w\().s[\lane]
    fmul v23.4s,v23.4s,v\w\().s[\lane]
    add_tile
.endm
#ifndef __APPLE__
.hidden fg_w9_combine
#endif
OXE_FUNC_BEGIN(fg_w9_combine)
OXE_SYM(fg_w9_combine):
    // Common top-8 case. Check all weights before loading any slot.
    cmp x6,8
    bne 1f
    ldp q24,q25,[x3]
    fcmeq v26.4s,v24.4s,0.0
    fcmeq v27.4s,v25.4s,0.0
    orr v26.16b,v26.16b,v27.16b
    umaxv s26,v26.4s
    fmov w7,s26
    cbnz w7,1f
    ldp x8,x9,[x2]
    ldp x10,x11,[x2,16]
    ldp x12,x13,[x2,32]
    ldp x14,x15,[x2,48]
    .irp i,8,9,10,11,12,13,14,15
    add x\i,x\i,x4
    .endr
6:
    ldp q0,q1,[x8],32
    ldp q2,q3,[x8],32
    ldp q4,q5,[x8],32
    ldp q6,q7,[x8],32
    .irp i,0,1,2,3,4,5,6,7
    fmul v\i\().4s,v\i\().4s,v24.s[0]
    .endr
    weighted x9,24,1
    weighted x10,24,2
    weighted x11,24,3
    weighted x12,25,0
    weighted x13,25,1
    weighted x14,25,2
    weighted x15,25,3
    cbz x1,7f
    add x7,x1,x4
    ldp q16,q17,[x7]
    ldp q18,q19,[x7,32]
    ldp q20,q21,[x7,64]
    ldp q22,q23,[x7,96]
    add_tile
7:
    add x7,x0,x4
    stp q0,q1,[x7]
    stp q2,q3,[x7,32]
    stp q4,q5,[x7,64]
    stp q6,q7,[x7,96]
    add x4,x4,128
    subs x5,x5,1
    bne 6b
    ret
1:
    ldr x7,[x2]
    add x7,x7,x4
    ldr s24,[x3]
    ldp q0,q1,[x7]
    ldp q2,q3,[x7,32]
    ldp q4,q5,[x7,64]
    ldp q6,q7,[x7,96]
    .irp i,0,1,2,3,4,5,6,7
    fmul v\i\().4s,v\i\().4s,v24.s[0]
    .endr
    mov x8,1
2:
    cmp x8,x6
    b.hs 4f
    ldr w9,[x3,x8,lsl 2]
    // Do not even read pruned slots (+0 or -0); they may hold stale NaNs.
    lsl w10,w9,1
    cbz w10,3f
    fmov s24,w9
    ldr x7,[x2,x8,lsl 3]
    add x7,x7,x4
    ldp q16,q17,[x7]
    ldp q18,q19,[x7,32]
    ldp q20,q21,[x7,64]
    ldp q22,q23,[x7,96]
    .irp i,16,17,18,19,20,21,22,23
    fmul v\i\().4s,v\i\().4s,v24.s[0]
    .endr

    add_tile
3:
    add x8,x8,1
    b 2b
4:
    cbz x1,5f
    add x7,x1,x4
    ldp q16,q17,[x7]
    ldp q18,q19,[x7,32]
    ldp q20,q21,[x7,64]
    ldp q22,q23,[x7,96]
    add_tile
5:
    add x7,x0,x4
    stp q0,q1,[x7]
    stp q2,q3,[x7,32]
    stp q4,q5,[x7,64]
    stp q6,q7,[x7,96]
    add x4,x4,128
    subs x5,x5,1
    bne 1b
    ret
OXE_FUNC_END(fg_w9_combine)
OXE_STACK_NOTE
