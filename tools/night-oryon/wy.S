// 64x128 FP32 triangular solve. Two 64-column panels, 16 independent
// accumulation chains. x0 Delta, x1 V, x2 beta, x3 row-major A.
.text
.global lab_wy
.type lab_wy,%function
.p2align 5
lab_wy:
    mov x4,#0
1:
    ldr s0,[x2],#4
    mov x5,#0
2:
    add x6,x1,x5
    add x7,x0,x5
    add x8,x7,x4,lsl #9
    .macro initpair a,b,offset
    ldp q\a,q\b,[x6,#\offset]
    ldp q1,q2,[x8,#\offset]
    fmul v\a\().4s,v\a\().4s,v0.s[0]
    fmul v\b\().4s,v\b\().4s,v0.s[0]
    fsub v\a\().4s,v\a\().4s,v1.4s
    fsub v\b\().4s,v\b\().4s,v2.4s
    .endm
    initpair 16,17,0
    initpair 18,19,32
    initpair 20,21,64
    initpair 22,23,96
    initpair 24,25,128
    initpair 26,27,160
    initpair 28,29,192
    initpair 30,31,224
    cbz x4,4f
    mov x9,x3
3:
    ldr s1,[x9],#4
    .macro step a,b,c,d,off
    ldp q2,q3,[x7,#\off]
    ldp q4,q5,[x7,#32+\off]
    fmls v\a\().4s,v2.4s,v1.s[0]
    fmls v\b\().4s,v3.4s,v1.s[0]
    fmls v\c\().4s,v4.4s,v1.s[0]
    fmls v\d\().4s,v5.4s,v1.s[0]
    .endm
    step 16,17,18,19,0
    step 20,21,22,23,64
    step 24,25,26,27,128
    step 28,29,30,31,192
    add x7,x7,#512
    cmp x7,x8
    b.ne 3b
4:
    stp q16,q17,[x8]
    stp q18,q19,[x8,#32]
    stp q20,q21,[x8,#64]
    stp q22,q23,[x8,#96]
    stp q24,q25,[x8,#128]
    stp q26,q27,[x8,#160]
    stp q28,q29,[x8,#192]
    stp q30,q31,[x8,#224]
    add x5,x5,#256
    cmp x5,#512
    b.ne 2b
    add x1,x1,#512
    add x3,x3,#256
    add x4,x4,#1
    cmp x4,#64
    b.ne 1b
    ret
.size lab_wy,.-lab_wy
.section .note.GNU-stack,"",%progbits
