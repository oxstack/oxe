.p2align 4
.Lds_exp_constants:
    .quad 0x40471547652b82fe,0x3ff0000000000000
    .quad 0x3ebc6af84b912394,0x3f2ebfce50fac4f3
    .quad 0x3f962e42ff0c52d6,0x4060000000000000
    .quad 0x3ff0000000000000,0x3fefd9b0d3158574
    .quad 0x3fefb5586cf9890f,0x3fef9301d0125b51
    .quad 0x3fef72b83c7d517b,0x3fef54873168b9aa
    .quad 0x3fef387a6e756238,0x3fef1e9df51fdee1
    .quad 0x3fef06fe0a31b715,0x3feef1a7373aa9cb
    .quad 0x3feedea64c123422,0x3feece086061892d
    .quad 0x3feebfdad5362a27,0x3feeb42b569d4f82
    .quad 0x3feeab07dd485429,0x3feea47eb03a5585
    .quad 0x3feea09e667f3bcd,0x3fee9f75e8ec5f74
    .quad 0x3feea11473eb0187,0x3feea589994cce13
    .quad 0x3feeace5422aa0db,0x3feeb737b0cdc5e5
    .quad 0x3feec49182a3f090,0x3feed503b23e255d
    .quad 0x3feee89f995ad3ad,0x3feeff76f2fb5e47
    .quad 0x3fef199bdd85529c,0x3fef3720dcef9069
    .quad 0x3fef5818dcfba487,0x3fef7c97337b9b5f
    .quad 0x3fefa4afa2a490da,0x3fefd0765b6e4540
// Double precision reduction to k/32 + r in base two, then a cubic
// for 2^r. The table stores bits(2^(j/32)) - (j << 47). Adding k << 47
// restores the index and scales by the integral power in one operation.
// Clamp infinities outside the float range. NaNs propagate through r.
.macro ds_exp_init
    adr x5,.Lds_exp_constants
    ldp q16,q17,[x5],#32
    ldr q18,[x5],#16
    dup v26.2d,v18.d[1]
    fneg v27.2d,v26.2d
    fmov v28.4s,#1.0
    dup v19.2d,v17.d[1]
    dup v20.2d,v16.d[1]
.endm
.macro ds_exp
    fcvtl2 v1.2d,v0.4s
    fcvtl v0.2d,v0.2s
    fmin v0.2d,v0.2d,v26.2d
    fmin v1.2d,v1.2d,v26.2d
    fmax v0.2d,v0.2d,v27.2d
    fmax v1.2d,v1.2d,v27.2d
    fmul v0.2d,v0.2d,v16.d[0]
    fmul v1.2d,v1.2d,v16.d[0]
    frintn v2.2d,v0.2d
    frintn v3.2d,v1.2d
    fsub v0.2d,v0.2d,v2.2d
    fsub v1.2d,v1.2d,v3.2d
    fcvtzs v2.2d,v2.2d
    fcvtzs v3.2d,v3.2d
    fmov x11,d2
    umov x12,v2.d[1]
    fmov x13,d3
    umov x14,v3.d[1]
    and x11,x11,#31
    and x12,x12,#31
    and x13,x13,#31
    and x14,x14,#31
    ldr d21,[x5,x11,lsl #3]
    ldr d22,[x5,x13,lsl #3]
    add x12,x5,x12,lsl #3
    add x14,x5,x14,lsl #3
    ld1 {v21.d}[1],[x12]
    ld1 {v22.d}[1],[x14]
    mov v4.16b,v19.16b
    mov v5.16b,v19.16b
    mov v6.16b,v20.16b
    mov v7.16b,v20.16b
    fmla v4.2d,v0.2d,v17.d[0]
    fmla v5.2d,v1.2d,v17.d[0]
    fmla v6.2d,v0.2d,v18.d[0]
    fmla v7.2d,v1.2d,v18.d[0]
    fmul v0.2d,v0.2d,v0.2d
    fmul v1.2d,v1.2d,v1.2d
    shl v2.2d,v2.2d,#47
    shl v3.2d,v3.2d,#47
    add v2.2d,v2.2d,v21.2d
    add v3.2d,v3.2d,v22.2d
    fmla v6.2d,v4.2d,v0.2d
    fmla v7.2d,v5.2d,v1.2d
    fmul v6.2d,v6.2d,v2.2d
    fmul v7.2d,v7.2d,v3.2d
    fcvtn v5.2s,v6.2d
    fcvtn2 v5.4s,v7.2d
.endm

// x0 contiguous context then draft scores (scratch), x1 context count,
// x2 total, x3 context half output, s0 scale. Tail probabilities remain
// float. Padded scores are -inf. Fold probabilities in original order.
entry oxe_dspark_bidir_softmax_f16
    ds_exp_init
    mov x9,x0
    mov x10,x2
    mov w11,#0xff800000
    dup v23.4s,w11
    dup v24.4s,v0.s[0]
1:
    ldr q1,[x9]
    fmul v1.4s,v1.4s,v24.4s
    fmaxnm v23.4s,v23.4s,v1.4s
    str q1,[x9],#16
    subs x10,x10,#4
    b.ne 1b
    fmaxnmv s23,v23.4s
    dup v23.4s,v23.s[0]
    mov x9,x0
    mov x10,x2
    movi v25.4s,#0
2:
    ldr q0,[x9]
    fsub v0.4s,v0.4s,v23.4s
    ds_exp
    str q5,[x9],#16
    fadd s25,s25,s5
    dup s1,v5.s[1]
    dup s2,v5.s[2]
    dup s3,v5.s[3]
    fadd s25,s25,s1
    fadd s25,s25,s2
    fadd s25,s25,s3
    subs x10,x10,#4
    b.ne 2b
    fdiv s25,s28,s25
    sub x2,x2,x1
    cbz x1,4f
3:
    ldr q0,[x0],#16
    fmul v0.4s,v0.4s,v25.s[0]
    fcvtn v0.4h,v0.4s
    str d0,[x3],#8
    subs x1,x1,#4
    b.ne 3b
4:
    cbz x2,6f
5:
    ldr q0,[x0]
    fmul v0.4s,v0.4s,v25.s[0]
    str q0,[x0],#16
    subs x2,x2,#4
    b.ne 5b
6:
finish oxe_dspark_bidir_softmax_f16
