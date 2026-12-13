// Qwen's graph has its own exponential and f32 weights. This object is
// linked only into the graph. Coefficients match fg_neon_exp_f32x4.
.text
.p2align 4
.Lqwen_coeff:
    .float -88.0,88.0,1.4426950408889634,0.693145751953125
    .float 1.428606765330187e-6,0.008333333333333333,0.041666666666666666,0.16666666666666666

// x0: eight score rows, x1: maxima, x2: sums, x3: transposed weights,
// x4: positive number of cells, divisible by four.
.p2align 5
.global oxe_w6_qwen_soft8
.type oxe_w6_qwen_soft8,%function
oxe_w6_qwen_soft8:
    fmov x11,d8
    fmov x12,d9
    fmov x13,d10
    fmov x14,d11
    adr x5,.Lqwen_coeff
    ldp q0,q1,[x5]
    fmov v2.4s,#1.0
    movi v3.4s,#127
    lsl x4,x4,#2
    mov w5,#2
1:
    add x6,x0,x4
    add x7,x6,x4
    add x8,x7,x4
    mov x9,x3
    mov x10,x4
    .irp i,28,29,30,31
    ld1r {v\i\().4s},[x1],#4
    .endr
    .irp i,24,25,26,27
    movi v\i\().4s,#0
    .endr
2:
    ldr q16,[x0],#16
    ldr q17,[x6],#16
    ldr q18,[x7],#16
    ldr q19,[x8],#16
    dup v4.4s,v0.s[0]
    dup v5.4s,v0.s[1]
    fsub v16.4s,v16.4s,v28.4s
    fsub v17.4s,v17.4s,v29.4s
    fsub v18.4s,v18.4s,v30.4s
    fsub v19.4s,v19.4s,v31.4s
    .irp i,16,17,18,19
    fmax v\i\().4s,v\i\().4s,v4.4s
    fmin v\i\().4s,v\i\().4s,v5.4s
    .endr
.macro qwen_reduce a,b
    fmul v\b\().4s,v\a\().4s,v0.s[2]
    frintn v\b\().4s,v\b\().4s
    fmls v\a\().4s,v\b\().4s,v0.s[3]
    fmls v\a\().4s,v\b\().4s,v1.s[0]
    fcvtzs v\b\().4s,v\b\().4s
    add v\b\().4s,v\b\().4s,v3.4s
    shl v\b\().4s,v\b\().4s,#23
.endm
    qwen_reduce 16,20
    qwen_reduce 17,21
    qwen_reduce 18,22
    qwen_reduce 19,23
.macro qwen_poly a,b
    dup v\b\().4s,v1.s[2]
    fmla v\b\().4s,v\a\().4s,v1.s[1]
.endm
    qwen_poly 16,4
    qwen_poly 17,5
    qwen_poly 18,6
    qwen_poly 19,7
.macro qwen_eval a,b,c,d,e
    dup v\c\().4s,v1.s[3]
    fmla v\c\().4s,v\b\().4s,v\a\().4s
    fmov v\b\().4s,#0.5
    fmla v\b\().4s,v\c\().4s,v\a\().4s
    mov v\c\().16b,v2.16b
    fmla v\c\().4s,v\b\().4s,v\a\().4s
    mov v\b\().16b,v2.16b
    fmla v\b\().4s,v\c\().4s,v\a\().4s
    fmul v\a\().4s,v\b\().4s,v\d\().4s
    fadd v\e\().4s,v\e\().4s,v\a\().4s
.endm
    qwen_eval 16,4,8,20,24
    qwen_eval 17,5,9,21,25
    qwen_eval 18,6,10,22,26
    qwen_eval 19,7,11,23,27
    trn1 v4.4s,v16.4s,v17.4s
    trn2 v5.4s,v16.4s,v17.4s
    trn1 v6.4s,v18.4s,v19.4s
    trn2 v7.4s,v18.4s,v19.4s
    zip1 v16.2d,v4.2d,v6.2d
    zip1 v17.2d,v5.2d,v7.2d
    zip2 v18.2d,v4.2d,v6.2d
    zip2 v19.2d,v5.2d,v7.2d
    str q16,[x9]
    str q17,[x9,#32]
    str q18,[x9,#64]
    str q19,[x9,#96]
    add x9,x9,#128
    subs x10,x10,#16
    b.ne 2b
    faddp v24.4s,v24.4s,v25.4s
    faddp v26.4s,v26.4s,v27.4s
    faddp v24.4s,v24.4s,v26.4s
    str q24,[x2],#16
    mov x0,x8
    add x3,x3,#16
    subs w5,w5,#1
    b.ne 1b
    fmov d8,x11
    fmov d9,x12
    fmov d10,x13
    fmov d11,x14
    ret
.size oxe_w6_qwen_soft8,.-oxe_w6_qwen_soft8

// Mode 1 online step. Keep the separate rescale rounding before the
// V update. The graph computes the two factors with its original expf.
.p2align 5
.global oxe_w6_qwen_online
.type oxe_w6_qwen_online,%function
oxe_w6_qwen_online:
    fmov s2,#1.0
    fcmp s0,s2
    b.eq 2f
1:
    ldp q2,q3,[x0],#32
    ldp q16,q17,[x1]
    ldp q18,q19,[x1,#32]
    fcvtl v4.4s,v2.4h
    fcvtl2 v5.4s,v2.8h
    fcvtl v6.4s,v3.4h
    fcvtl2 v7.4s,v3.8h
    fmul v16.4s,v16.4s,v0.s[0]
    fmul v17.4s,v17.4s,v0.s[0]
    fmul v18.4s,v18.4s,v0.s[0]
    fmul v19.4s,v19.4s,v0.s[0]
    b 3f
2:
    ldp q2,q3,[x0],#32
    ldp q16,q17,[x1]
    ldp q18,q19,[x1,#32]
    fcvtl v4.4s,v2.4h
    fcvtl2 v5.4s,v2.8h
    fcvtl v6.4s,v3.4h
    fcvtl2 v7.4s,v3.8h
3:
    fmla v16.4s,v4.4s,v1.s[0]
    fmla v17.4s,v5.4s,v1.s[0]
    fmla v18.4s,v6.4s,v1.s[0]
    fmla v19.4s,v7.4s,v1.s[0]
    stp q16,q17,[x1]
    stp q18,q19,[x1,#32]
    add x1,x1,#64
    sub x2,x2,#16
    cbz x2,4f
    b.eq 2b
    b 1b
4:
    ret
.size oxe_w6_qwen_online,.-oxe_w6_qwen_online
.section .note.GNU-stack,"",%progbits
