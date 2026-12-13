// Included from oxe_wave2.S to share the exact rms_scale and exp4 folds.
// x0 in/out, x1 weights, x2 interleaved cos/sin, x3 width, s0 epsilon.
// Normalize directly into the rotation. Rust interleaved RoPE rounds both
// products. NeoX contracts only the second product as in oxe_w2_rope.
.macro norm_rope name,split
entry \name
    rms_scale
.if \split
    add x4,x0,x3,lsl #1
    add x5,x1,x3,lsl #1
.endif
1:
    ld2 {v1.4s,v2.4s},[x2],#32
.if \split
    ldr q3,[x0]
    ldr q4,[x4]
    ldr q5,[x1],#16
    ldr q6,[x5],#16
.else
    // Normalize adjacent pairs before separating even and odd lanes.
    ldp q3,q4,[x0]
    ldp q5,q6,[x1],#32
.endif
    fmul v3.4s,v3.4s,v0.s[0]
    fmul v4.4s,v4.4s,v0.s[0]
    fmul v3.4s,v3.4s,v5.4s
    fmul v4.4s,v4.4s,v6.4s
.if !\split
    uzp1 v20.4s,v3.4s,v4.4s
    uzp2 v4.4s,v3.4s,v4.4s
    mov v3.16b,v20.16b
.endif
    fmul v16.4s,v3.4s,v1.4s
    fmul v17.4s,v4.4s,v1.4s
.if \split
    fmls v16.4s,v2.4s,v4.4s
    fmla v17.4s,v3.4s,v2.4s
    str q16,[x0],#16
    str q17,[x4],#16
.else
    fmul v18.4s,v4.4s,v2.4s
    fmul v19.4s,v3.4s,v2.4s
    fsub v16.4s,v16.4s,v18.4s
    fadd v17.4s,v19.4s,v17.4s
    zip1 v18.4s,v16.4s,v17.4s
    zip2 v19.4s,v16.4s,v17.4s
    stp q18,q19,[x0],#32
.endif
    subs x3,x3,#8
    b.ne 1b
finish \name
.endm
norm_rope oxe_w3_neox,1
norm_rope oxe_w3_interleaved,0

// Eight gates per iteration. Overlap the first FDIV with the second
// polynomial, hoist both up loads and remove the optional-up branch.
entry oxe_w3_gate
    poly_init
    movi v31.4s,#0
1:
    ldp q30,q29,[x0],#32
    ldp q28,q27,[x1],#32
    fsub v0.4s,v31.4s,v30.4s
    exp4
    fadd v5.4s,v22.4s,v5.4s
    fsub v0.4s,v31.4s,v29.4s
    fdiv v26.4s,v30.4s,v5.4s
    exp4
    fadd v5.4s,v22.4s,v5.4s
    fmul v26.4s,v26.4s,v28.4s
    fdiv v5.4s,v29.4s,v5.4s
    subs x3,x3,#8
    fmul v5.4s,v5.4s,v27.4s
    stp q26,q5,[x2],#32
    b.ne 1b
finish oxe_w3_gate

// Four contiguous activation rows -> block_q8_Kx4. Unlike single-row
// Q8_K, this format rounds the product before nearest-even conversion.
// x2 = width, positive multiple of 256. No temporary interleave buffer.
entry oxe_w3_mat4
    mov w3,#-127
    scvtf s30,w3
    fmov s31,#1.0
    lsr x12,x2,#8
1:
    mov x3,#0
2:
    mul x4,x3,x2
    add x4,x0,x4,lsl #2
    mov x5,x4
    mov w6,#16
    movi v0.4s,#0
    movi v1.4s,#0
    movi v2.4s,#0
    movi v3.4s,#0
3:
    ldp q4,q5,[x5],#32
    ldp q6,q7,[x5],#32
    absmax16
    subs w6,w6,#1
    b.ne 3b
.macro pack_mat4 extrema=0
.if \extrema
    // Negative and positive extrema already reduced. Scan only for
    // opposite-sign ties, where the first occurrence selects the sign.
    fneg s2,s1
    fcmp s0,s2
    fcsel s0,s0,s1,ge
    b.ne 5f
.else
    fmax v0.4s,v0.4s,v1.4s
    fmax v2.4s,v2.4s,v3.4s
    fmax v0.4s,v0.4s,v2.4s
    fmaxv s0,v0.4s
.endif
    fcmp s0,#0.0
    movi v28.4s,#0
    b.eq 6f
    b.vs 5f
    dup v1.4s,v0.s[0]
    mov x6,x4
4:
    ldp q2,q3,[x6],#32
    fabs v2.4s,v2.4s
    fabs v3.4s,v3.4s
    fcmeq v2.4s,v2.4s,v1.4s
    fcmeq v3.4s,v3.4s,v1.4s
    uzp1 v2.8h,v2.8h,v3.8h
    xtn v2.8b,v2.8h
    fmov x7,d2
    cbnz x7,9f
    cmp x6,x5
    b.lo 4b
    b 5f
9:
    rbit x7,x7
    clz x7,x7
    sub x6,x6,#32
    lsr x7,x7,#3
    ldr s0,[x6,x7,lsl #2]
5:
    fdiv s28,s30,s0
    fdiv s0,s31,s28
6:
    str s0,[x1,x3,lsl #2]
    add x6,x1,x3,lsl #3
    add x7,x6,#1040
    add x6,x6,#16
    mov w8,#4
7:
    mov w9,#4
8:
    ldp q0,q1,[x4],#32
    ldp q2,q3,[x4],#32
    fmul v0.4s,v0.4s,v28.s[0]
    fmul v1.4s,v1.4s,v28.s[0]
    fmul v2.4s,v2.4s,v28.s[0]
    fmul v3.4s,v3.4s,v28.s[0]
    fcvtns v0.4s,v0.4s
    fcvtns v1.4s,v1.4s
    fcvtns v2.4s,v2.4s
    fcvtns v3.4s,v3.4s
    sqxtn v4.4h,v0.4s
    sqxtn v5.4h,v2.4s
    sqxtn2 v4.8h,v1.4s
    sqxtn2 v5.8h,v3.4s
    sqxtn v6.8b,v4.8h
    sqxtn2 v6.16b,v5.8h
    saddlv h7,v6.16b
    str d6,[x6],#32
    st1 {v6.d}[1],[x6]
    add x6,x6,#32
    str h7,[x7],#2
    subs w9,w9,#1
    b.ne 8b
    add x7,x7,#24
    subs w8,w8,#1
    b.ne 7b
.endm

    pack_mat4
    add x3,x3,#1
    cmp x3,#4
    b.lo 2b
    add x0,x0,#1024
    add x1,x1,#1168
    subs x12,x12,#1
    b.ne 1b
finish oxe_w3_mat4
