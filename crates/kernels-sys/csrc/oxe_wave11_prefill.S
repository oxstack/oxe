#include "oxe_asm_macros.h"
// One 256-wide block, 8 tokens x 4 columns. No stack frame.
// x0,x1 = activation quads, x2 = decoded weight block, x3 = dx,
// x4,x5 = accumulator quads, x6,x7 = Q4 low/high bsum bytes.
// v16..23 are the sub-block dots, v24..31 the scaled integer sums.
.text
.macro step next
    smmla v16.4s, v0.16b, v4.16b
    smmla v17.4s, v0.16b, v5.16b
    smmla v18.4s, v1.16b, v4.16b
    smmla v19.4s, v1.16b, v5.16b
.if \next
    ldp q0, q1, [x0], #32
.endif
    smmla v20.4s, v2.16b, v4.16b
    smmla v21.4s, v2.16b, v5.16b
    smmla v22.4s, v3.16b, v4.16b
    smmla v23.4s, v3.16b, v5.16b
.if \next
    ldp q2, q3, [x1], #32
    ldp q4, q5, [x2], #32
.endif
.endm

.macro fold a,b,da,ptr,off,q4
    scvtf v\a\().4s, v\a\().4s
    scvtf v\b\().4s, v\b\().4s
    ldp q16, q17, [\ptr, #\off]
.if \q4
    ldr q18, [x6], #16
    ldr q19, [x7], #16
    movi v20.4s, #0
    movi v21.4s, #0
    movi v22.4s, #0
    movi v23.4s, #0
    usmmla v20.4s, v18.16b, v6.16b
    usmmla v21.4s, v18.16b, v7.16b
    smmla v22.4s, v19.16b, v6.16b
    smmla v23.4s, v19.16b, v7.16b
    fmul v18.4s, v\da\().4s, v4.4s
    fmul v19.4s, v\da\().4s, v5.4s
    shl v22.4s, v22.4s, #8
    shl v23.4s, v23.4s, #8
    add v20.4s, v20.4s, v22.4s
    add v21.4s, v21.4s, v23.4s
    scvtf v20.4s, v20.4s
    scvtf v21.4s, v21.4s
    fmul v20.4s, v20.4s, v18.4s
    fmul v21.4s, v21.4s, v19.4s
    fsub v16.4s, v16.4s, v20.4s
    fsub v17.4s, v17.4s, v21.4s
.endif
    // vmla/vmls are separate rounded operations in the dense reference.
    fmul v18.4s, v\da\().4s, v2.4s
    fmul v19.4s, v\da\().4s, v3.4s
    fmul v18.4s, v\a\().4s, v18.4s
    fmul v19.4s, v\b\().4s, v19.4s
    fadd v16.4s, v16.4s, v18.4s
    fadd v17.4s, v17.4s, v19.4s
    stp q16, q17, [\ptr, #\off]
.endm

.macro dense name,q4,expanded=0
.p2align 5
OXE_FUNC_BEGIN(\name)
OXE_SYM(\name):
    add x8, x2, #1024
    mov w9, #(4 >> \q4)
    movi v24.4s, #0
    movi v25.4s, #0
    movi v26.4s, #0
    movi v27.4s, #0
    movi v28.4s, #0
    movi v29.4s, #0
    movi v30.4s, #0
    movi v31.4s, #0
1:
    .rept 4
    ldp q0, q1, [x0], #32
    ldp q2, q3, [x1], #32
    ldp q4, q5, [x2], #32
.if \expanded
    ldp q6, q7, [x6], #32
.else
    ldr d6, [x8], #8
.endif
    movi v16.4s, #0
    movi v17.4s, #0
    movi v18.4s, #0
    movi v19.4s, #0
    movi v20.4s, #0
    movi v21.4s, #0
    movi v22.4s, #0
    movi v23.4s, #0
    step 1
.if !\expanded
    sshll v6.4s, v6.4h, #0
.if \q4
    step 1
    step 1
.endif
    dup v7.2d, v6.d[1]
    dup v6.2d, v6.d[0]
.endif
    step 0
    mla v24.4s, v16.4s, v6.4s
    mla v25.4s, v17.4s, v7.4s
    mla v26.4s, v18.4s, v6.4s
    mla v27.4s, v19.4s, v7.4s
    mla v28.4s, v20.4s, v6.4s
    mla v29.4s, v21.4s, v7.4s
    mla v30.4s, v22.4s, v6.4s
    mla v31.4s, v23.4s, v7.4s
    .endr
    subs w9, w9, #1
    b.ne 1b
.if \q4
    ldp q6, q7, [x8], #32
    ldr q4, [x8,#16]
    dup v5.2d, v4.d[1]
    dup v4.2d, v4.d[0]
.endif
.if \expanded
    add x8, x8, #128
.endif
    ldr q2, [x8]
    dup v3.2d, v2.d[1]
    dup v2.2d, v2.d[0]
    ldr q1, [x3]
    zip1 v0.4s, v1.4s, v1.4s
    zip2 v1.4s, v1.4s, v1.4s
    fold 24,25,0,x4,0,\q4
    fold 26,27,1,x4,32,\q4
    ldr q1, [x3,#16]
    zip1 v0.4s, v1.4s, v1.4s
    zip2 v1.4s, v1.4s, v1.4s
    fold 28,29,0,x5,0,\q4
    fold 30,31,1,x5,32,\q4
    ret
OXE_FUNC_END(\name)
.endm
dense oxe_wave11_q4k,1
dense oxe_wave11_q6k,0
#ifdef __linux__
// Linux M2 dense Q6_K only. x6 streams pairs of replicated scales,
// one 32-byte pair per sub-block. The FP32 fold stays identical.
dense oxe_m2_q6k,0,1
#endif

// Q8_0: retain all 32 FP32 outputs over K. x0,x1,x2 point to
// 136-byte quads (4 half scales followed by 4 steps of 32 bytes).
.p2align 5
OXE_FUNC_BEGIN(oxe_wave11_q80)
OXE_SYM(oxe_wave11_q80):
    .irp i,24,25,26,27,28,29,30,31
        movi v\i\().4s, #0
    .endr
1:
    ldr d6, [x0], #8
    ldr d7, [x1], #8
    ldp q0, q1, [x0], #32
    ldp q2, q3, [x1], #32
    add x2, x2, #8
    fcvtl v6.4s, v6.4h
    fcvtl v7.4s, v7.4h
    ldp q4, q5, [x2], #32
    .irp i,16,17,18,19,20,21,22,23
        movi v\i\().4s, #0
    .endr
    step 1
    step 1
    step 1
    step 0
    ldur d4, [x2,#-136]
    fcvtl v4.4s, v4.4h
    subs w3, w3, #1
    .irp i,16,17,18,19,20,21,22,23
        scvtf v\i\().4s, v\i\().4s
    .endr
    zip1 v0.4s, v6.4s, v6.4s
    zip2 v1.4s, v6.4s, v6.4s
    zip1 v2.4s, v7.4s, v7.4s
    zip2 v3.4s, v7.4s, v7.4s
    dup v5.2d, v4.d[1]
    dup v4.2d, v4.d[0]
    .macro update x,a,b,i,j
        fmul v6.4s, v\x\().4s, v4.4s
        fmul v7.4s, v\x\().4s, v5.4s
        fmla v\a\().4s, v\i\().4s, v6.4s
        fmla v\b\().4s, v\j\().4s, v7.4s
    .endm
    update 0,24,25,16,17
    update 1,26,27,18,19
    update 2,28,29,20,21
    update 3,30,31,22,23
    b.ne 1b
    .macro put a,b
        zip1 v0.2d, v\a\().2d, v\b\().2d
        zip2 v1.2d, v\a\().2d, v\b\().2d
        st1 {v0.4s}, [x4], x5
        st1 {v1.4s}, [x4], x5
    .endm
    put 24,25
    put 26,27
    put 28,29
    put 30,31
    ret
OXE_FUNC_END(oxe_wave11_q80)

// mk=0 packed [k][8] / [k][16]. One vector load supplies all eight
// broadcasts. Alternate banks across steps and never read past the fold.
.text
.macro pgstep op,a,b,c,d,e,f
    \op v16.8h, v\a\().8h, v\c\().h[0]
    \op v17.8h, v\b\().8h, v\c\().h[0]
    \op v18.8h, v\a\().8h, v\c\().h[1]
    \op v19.8h, v\b\().8h, v\c\().h[1]
.if \d >= 0
    ldp q\d, q\e, [x2], #32
.endif
    \op v20.8h, v\a\().8h, v\c\().h[2]
    \op v21.8h, v\b\().8h, v\c\().h[2]
    \op v22.8h, v\a\().8h, v\c\().h[3]
    \op v23.8h, v\b\().8h, v\c\().h[3]
.if \d >= 0
    ldr q\f, [x1], #16
.endif
    \op v24.8h, v\a\().8h, v\c\().h[4]
    \op v25.8h, v\b\().8h, v\c\().h[4]
    \op v26.8h, v\a\().8h, v\c\().h[5]
    \op v27.8h, v\b\().8h, v\c\().h[5]
    \op v28.8h, v\a\().8h, v\c\().h[6]
    \op v29.8h, v\b\().8h, v\c\().h[6]
    \op v30.8h, v\a\().8h, v\c\().h[7]
    \op v31.8h, v\b\().8h, v\c\().h[7]
.endm

OXE_FUNC_BEGIN(oxe_wave11_pg)
OXE_SYM(oxe_wave11_pg):
    mov w5, #0
1:
    cmp w0, w4
    csel w6, w0, w4, lt
    sub w0, w0, w6
    ldp q0, q1, [x2], #32
    ldr q2, [x1], #16
    pgstep fmul,0,1,2,3,4,5
    sub w6, w6, #2
2:
    pgstep fmla,3,4,5,0,1,2
    pgstep fmla,0,1,2,3,4,5
    subs w6, w6, #2
    b.ne 2b
    pgstep fmla,3,4,5,-1,0,0
    mov x7, x3
    cbnz w5, 3f
    .irp r,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
        fcvtl v0.4s, v\r\().4h
        fcvtl2 v1.4s, v\r\().8h
        stp q0, q1, [x7], #32
    .endr
    mov w5, #1
    b 4f
3:
    .irp r,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
        ldp q0, q1, [x7]
        fcvtl v2.4s, v\r\().4h
        fcvtl2 v3.4s, v\r\().8h
        fadd v0.4s, v0.4s, v2.4s
        fadd v1.4s, v1.4s, v3.4s
        stp q0, q1, [x7], #32
    .endr
4:
    cbnz w0, 1b
    ret
OXE_FUNC_END(oxe_wave11_pg)

// Two quads per interleaved Q4_Kx8. Split each group of 64 weights
// into low and high steps without scattering the two row pairs.
.p2align 5
OXE_FUNC_BEGIN(oxe_wave11_unpack4)
OXE_SYM(oxe_wave11_unpack4):
    movi v7.16b, #15
    mov w3, #4
1:
    .rept 4
        ldp q0, q1, [x0], #32
        ldp q2, q3, [x0], #32
        ushr v16.16b, v0.16b, #4
        ushr v17.16b, v1.16b, #4
        and v0.16b, v0.16b, v7.16b
        and v1.16b, v1.16b, v7.16b
        ushr v18.16b, v2.16b, #4
        ushr v19.16b, v3.16b, #4
        and v2.16b, v2.16b, v7.16b
        and v3.16b, v3.16b, v7.16b
        stp q16, q17, [x1,#128]
        stp q0, q1, [x1], #32
        stp q18, q19, [x2,#128]
        stp q2, q3, [x2], #32
    .endr
    add x1, x1, #128
    add x2, x2, #128
    subs w3, w3, #1
    b.ne 1b
    ret
OXE_FUNC_END(oxe_wave11_unpack4)
OXE_STACK_NOTE
