// Included by oxe_wave2.S. Four channels in parallel, preserving the
// reference's four separately rounded products and ordered +0 fold.
// x0 state[channels][3], x1 new, x2 weights[channels][4], x3 result,
// x4 width, x5 L2 flag, s0 eps. No intermediate conv vector in memory.
entry oxe_w5_conv
    mov x7,x5
    mov x8,x3
    mov x9,x4
    fmov s23,s0
    movi v24.2d,#0
    movi v31.4s,#0
    poly_init
.Lchannel:
    ld3 {v25.4s,v26.4s,v27.4s},[x0]
    ld4 {v0.4s,v1.4s,v2.4s,v3.4s},[x2],#64
    ldr q28,[x1],#16
    fmul v0.4s,v0.4s,v25.4s
    fmul v1.4s,v1.4s,v26.4s
    fmul v2.4s,v2.4s,v27.4s
    fmul v3.4s,v3.4s,v28.4s
    st3 {v26.4s,v27.4s,v28.4s},[x0],#48
    fadd v0.4s,v31.4s,v0.4s
    fadd v0.4s,v0.4s,v1.4s
    fadd v0.4s,v0.4s,v2.4s
    fadd v30.4s,v0.4s,v3.4s
    fsub v0.4s,v31.4s,v30.4s
    exp4
    fadd v5.4s,v22.4s,v5.4s
    fdiv v5.4s,v30.4s,v5.4s
    str q5,[x3],#16
    cbz x7,.Lnext_channel
    fmul v5.4s,v5.4s,v5.4s
    fcvtl v0.2d,v5.2s
    fcvtl2 v1.2d,v5.4s
    mov d2,v0.d[1]
    mov d3,v1.d[1]
    fadd d24,d24,d0
    fadd d24,d24,d2
    fadd d24,d24,d1
    fadd d24,d24,d3
.Lnext_channel:
    subs x4,x4,#4
    b.ne .Lchannel
    cbz x7,.Lconv_done
    scvtf d0,x9
    scvtf s1,x9
    fmov s2,#1.0
    fdiv d24,d24,d0
    fdiv s23,s23,s1
    fsqrt s1,s1
    fcvt s24,d24
    fdiv s1,s2,s1
    fadd s24,s24,s23
    fsqrt s24,s24
    fdiv s0,s2,s24
.Lunit:
    ldp q2,q3,[x8]
    fmul v2.4s,v2.4s,v0.s[0]
    fmul v3.4s,v3.4s,v0.s[0]
    fmul v2.4s,v2.4s,v1.s[0]
    fmul v3.4s,v3.4s,v1.s[0]
    stp q2,q3,[x8],#32
    subs x9,x9,#8
    b.ne .Lunit
.Lconv_done:
finish oxe_w5_conv

// x0 descriptors {xin, add, packed}, x1 norm, x2 tile, x3 width,
// x4 lanes (1..4), x5 projection pointers, s0 epsilon. Keep one
// independent ordered double chain per lane. Null add means QKV.
.macro w5_load lane,add
    ldp x6,x7,[x0,#(24*\lane)]
    ldr q\lane,[x6,x8]
.if \add
    ldr q4,[x7,x8]
    fadd v\lane\().4s,v4.4s,v\lane\().4s
    str q\lane,[x6,x8]
.endif
    fmul v\lane\().4s,v\lane\().4s,v\lane\().4s
.endm
.macro ordered src,acc
        fcvtl v4.2d,v\src\().2s
        fcvtl2 v5.2d,v\src\().4s
        mov d6,v4.d[1]
        mov d7,v5.d[1]
        fadd d\acc,d\acc,d4
        fadd d\acc,d\acc,d6
        fadd d\acc,d\acc,d5
        fadd d\acc,d\acc,d7
    .endm
.macro w5_fold count,add
    w5_load 0,\add
.if \count > 1
    w5_load 1,\add
.endif
.if \count > 2
    w5_load 2,\add
.endif
    ordered 0,24
.if \count > 1
    ordered 1,25
.endif
.if \count > 2
    ordered 2,26
.endif
    add x8,x8,#16
    cmp x8,x9
.endm
// Keep all four input pairs in registers. Zip independent rows so
// each f64 lane still accumulates its own squares in column order.
.macro w5_four add
    ldr q0,[x1,x8]
    ldr q1,[x3,x8]
    ldr q2,[x5,x8]
    ldr q3,[x7,x8]
.if \add
    ldr q4,[x2,x8]
    ldr q5,[x4,x8]
    ldr q6,[x6,x8]
    ldr q7,[x15,x8]
    fadd v0.4s,v4.4s,v0.4s
    fadd v1.4s,v5.4s,v1.4s
    fadd v2.4s,v6.4s,v2.4s
    fadd v3.4s,v7.4s,v3.4s
    str q0,[x1,x8]
    str q1,[x3,x8]
    str q2,[x5,x8]
    str q3,[x7,x8]
.endif
    fmul v0.4s,v0.4s,v0.4s
    fmul v1.4s,v1.4s,v1.4s
    fmul v2.4s,v2.4s,v2.4s
    fmul v3.4s,v3.4s,v3.4s
    zip1 v4.4s,v0.4s,v1.4s
    zip1 v5.4s,v2.4s,v3.4s
    zip2 v6.4s,v0.4s,v1.4s
    zip2 v7.4s,v2.4s,v3.4s
    fcvtl v16.2d,v4.2s
    fcvtl v17.2d,v5.2s
    fcvtl2 v18.2d,v4.4s
    fcvtl2 v19.2d,v5.4s
    fadd v24.2d,v24.2d,v16.2d
    fadd v26.2d,v26.2d,v17.2d
    fadd v24.2d,v24.2d,v18.2d
    fadd v26.2d,v26.2d,v19.2d
    fcvtl v16.2d,v6.2s
    fcvtl v17.2d,v7.2s
    fcvtl2 v18.2d,v6.4s
    fcvtl2 v19.2d,v7.4s
    fadd v24.2d,v24.2d,v16.2d
    fadd v26.2d,v26.2d,v17.2d
    fadd v24.2d,v24.2d,v18.2d
    fadd v26.2d,v26.2d,v19.2d
    add x8,x8,#16
    cmp x8,x9
.endm
entry oxe_w5_norm
    ldp x6,x7,[x5]
    ldr x8,[x5,#16]
    prfm pldl1keep,[x6]
    prfm pldl1keep,[x7]
    prfm pldl1keep,[x8]
    mov x10,x0
    mov x11,x1
    mov x12,x2
    mov x13,x3
    mov x14,x4
    mov x8,#0
    lsl x9,x3,#2
    fmov s23,s0
    movi v24.2d,#0
    movi v25.2d,#0
    movi v26.2d,#0
    movi v27.2d,#0
    ldr x5,[x0,#8]
    .irp n,1,2,3
    cmp x4,#\n
    b.ne 3f
    cbz x5,2f
1:
    w5_fold \n,1
    b.lo 1b
    b .Lw5_scale
2:
    w5_fold \n,0
    b.lo 2b
    b .Lw5_scale
3:
    .endr
    ldp x1,x2,[x0]
    ldp x3,x4,[x0,#24]
    ldp x5,x6,[x0,#48]
    ldp x7,x15,[x0,#72]
    cbz x2,2f
1:
    w5_four 1
    b.lo 1b
    b .Lw5_paired
2:
    w5_four 0
    b.lo 2b
    b .Lw5_paired
.Lw5_scale:
    ins v24.d[1],v25.d[0]
    ins v26.d[1],v27.d[0]
.Lw5_paired:
    scvtf d1,x13
    dup v1.2d,v1.d[0]
    fdiv v24.2d,v24.2d,v1.2d
    fdiv v26.2d,v26.2d,v1.2d
    fcvtn v0.2s,v24.2d
    fcvtn2 v0.4s,v26.2d
    dup v23.4s,v23.s[0]
    fadd v0.4s,v0.4s,v23.4s
    fsqrt v0.4s,v0.4s
    fmov v1.4s,#1.0
    fdiv v23.4s,v1.4s,v0.4s
    mov w6,#-127
    scvtf s30,w6
    fmov s31,#1.0
    movi v25.4s,#0x7f,msl #16
    movi v27.4s,#0x40,lsl #16
    movi v29.4s,#0x4b,lsl #24
    orr v29.4s,#0x40,lsl #16
.Lw5_row:
    ldr x15,[x10]
    ldr x1,[x10,#16]
    add x10,x10,#24
    mov x16,x11
    lsr x17,x13,#8
.Lw5_block:
    mov x3,x12
    movi v0.4s,#0
    movi v1.4s,#0
    mov w7,#16
.Lw5_weight:
    ldp q4,q5,[x15],#32
    ldp q6,q7,[x15],#32
    ldp q16,q17,[x16],#32
    ldp q18,q19,[x16],#32
    .irp i,4,5,6,7
    fmul v\i\().4s,v\i\().4s,v23.s[0]
    .endr
    fmul v4.4s,v4.4s,v16.4s
    fmul v5.4s,v5.4s,v17.4s
    fmul v6.4s,v6.4s,v18.4s
    fmul v7.4s,v7.4s,v19.4s
    stp q4,q5,[x3],#32
    stp q6,q7,[x3],#32
    fmax v16.4s,v4.4s,v5.4s
    fmin v17.4s,v4.4s,v5.4s
    fmax v18.4s,v6.4s,v7.4s
    fmin v19.4s,v6.4s,v7.4s
    fmax v16.4s,v16.4s,v18.4s
    fmin v17.4s,v17.4s,v19.4s
    fmax v0.4s,v0.4s,v16.4s
    fmin v1.4s,v1.4s,v17.4s
    subs w7,w7,#1
    b.ne .Lw5_weight
    fmaxv s0,v0.4s
    fminv s1,v1.4s
    mov x0,x12
    pack_q8k 1,1
8:
    add x1,x1,#292
    subs x17,x17,#1
    b.ne .Lw5_block
    ext v23.16b,v23.16b,v23.16b,#4
    subs x14,x14,#1
    b.ne .Lw5_row
finish oxe_w5_norm

// Select the low byte from all sixteen biased floats in a single TBL.
// The GEMV gate body shares Wave 4's exact exp and signed-extrema handling.
.p2align 4
.Lw5_bytes:
    .byte 0,4,8,12,16,20,24,28,32,36,40,44,48,52,56,60
gate_pack oxe_w5_gate,0,1
