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

// x15 input, x16 weights, x12 scratch, x1 destination, x17 blocks.
// Retain a full normalized row when a float projection needs it.
.macro weighted_q8_blocks retain
.Lw5_block\@:
    mov x3,x12
    movi v0.4s,#0
    movi v1.4s,#0
    mov w7,#16
.Lw5_weight\@:
    ldp q4,q5,[x15],#32
    ldp q6,q7,[x15],#32
    ldp q16,q17,[x16],#32
    ldp q18,q19,[x16],#32
    fmul v4.4s,v4.4s,v23.s[0]
    fmul v5.4s,v5.4s,v23.s[0]
    fmul v6.4s,v6.4s,v23.s[0]
    fmul v7.4s,v7.4s,v23.s[0]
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
    b.ne .Lw5_weight\@
    fmaxv s0,v0.4s
    fminv s1,v1.4s
    mov x0,x12
    pack_q8k 1,1
8:
    add x1,x1,#292
.if \retain
    add x12,x12,#1024
.endif
    subs x17,x17,#1
    b.ne .Lw5_block\@
.endm
// x0 descriptors {xin, add, packed}, x1 norm, x2 tile, x3 width,
// x4 lanes (1..4 or 8), x5 projection pointers, s0 epsilon. Keep one
// independent ordered double chain per lane. Null add means QKV.
// Load row descriptors once. Pair adjacent rows in each widening add
// so both lanes visit every squared element in the original order.
.macro w5_pair a,b,acc
    zip1 v4.4s,v\a\().4s,v\b\().4s
    zip2 v5.4s,v\a\().4s,v\b\().4s
    fcvtl v6.2d,v4.2s
    fcvtl2 v7.2d,v4.4s
    fcvtl v4.2d,v5.2s
    fcvtl2 v5.2d,v5.4s
    fadd v\acc\().2d,v\acc\().2d,v6.2d
    fadd v\acc\().2d,v\acc\().2d,v7.2d
    fadd v\acc\().2d,v\acc\().2d,v4.2d
    fadd v\acc\().2d,v\acc\().2d,v5.2d
.endm
.macro w5_load i,base,add
    ldr q\i,[x\i,x8]
.if \add
    ldr q4,[x\base,x8]
    fadd v\i\().4s,v4.4s,v\i\().4s
    str q\i,[x\i,x8]
.endif
    fmul v\i\().4s,v\i\().4s,v\i\().4s
.endm
.macro w5_fold count,add
    w5_load 0,4,\add
.if \count > 1
    w5_load 1,5,\add
.endif
.if \count > 2
    w5_load 2,6,\add
.endif
.if \count > 3
    w5_load 3,7,\add
.endif
    w5_pair 0,1,24
.if \count > 2
    w5_pair 2,3,26
.endif
    add x8,x8,#16
    cmp x8,x9
.endm
// Wave 7 overlaps four ordered double reductions. The upper four
// rows reuse v0..7 after each low quartet, with separate accumulators.
.macro w7_extra i,x,res,add
    ldr q\i,[x\x,x8]
.if \add
    ldr q4,[x\res,x8]
    fadd v\i\().4s,v4.4s,v\i\().4s
    str q\i,[x\x,x8]
.endif
    fmul v\i\().4s,v\i\().4s,v\i\().4s
.endm
.macro w7_fold add
    w7_extra 0,19,23,\add
    w7_extra 1,20,24,\add
    w7_extra 2,21,25,\add
    w7_extra 3,22,26,\add
    w5_pair 0,1,20
    w5_pair 2,3,22
    w5_fold 4,\add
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
    movi v26.2d,#0
    movi v1.4s,#0
    movi v3.4s,#0
    ldp x0,x4,[x10]
    .irp n,1,2,3,4
    .if \n == 2
    ldp x1,x5,[x10,#24]
    .elseif \n == 3
    ldp x2,x6,[x10,#48]
    .elseif \n == 4
    ldp x3,x7,[x10,#72]
    .endif
    cmp x14,#\n
    b.ne 3f
    cbz x4,2f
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
    // The checked caller uses eight for the only count above four.
    stp x19,x20,[sp,#-64]!
    stp x21,x22,[sp,#16]
    stp x23,x24,[sp,#32]
    stp x25,x26,[sp,#48]
    ldp x19,x23,[x10,#96]
    ldp x20,x24,[x10,#120]
    ldp x21,x25,[x10,#144]
    ldp x22,x26,[x10,#168]
    movi v20.2d,#0
    movi v22.2d,#0
    cbz x4,2f
1:
    w7_fold 1
    b.lo 1b
    b 3f
2:
    w7_fold 0
    b.lo 2b
3:
    ldp x25,x26,[sp,#48]
    ldp x23,x24,[sp,#32]
    ldp x21,x22,[sp,#16]
    ldp x19,x20,[sp],#64
    scvtf d1,x13
    dup v1.2d,v1.d[0]
    fdiv v20.2d,v20.2d,v1.2d
    fdiv v22.2d,v22.2d,v1.2d
    fcvtn v0.2s,v20.2d
    fcvtn2 v0.4s,v22.2d
    dup v23.4s,v23.s[0]
    fadd v0.4s,v0.4s,v23.4s
    fsqrt v0.4s,v0.4s
    fmov v1.4s,#1.0
    fdiv v20.4s,v1.4s,v0.4s
.Lw5_scale:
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
    weighted_q8_blocks 0
    ext v23.16b,v23.16b,v23.16b,#4
    subs x14,x14,#1
    b.eq .Lw7_done
    cmp x14,#4
    b.ne .Lw5_row
    mov v23.16b,v20.16b
    b .Lw5_row
.Lw7_done:
finish oxe_w5_norm

// Select the low byte from all sixteen biased floats in a single TBL.
// The GEMV gate body shares Wave 4's exact exp and signed-extrema handling.
.p2align 4
.Lw5_bytes:
    .byte 0,4,8,12,16,20,24,28,32,36,40,44,48,52,56,60
gate_pack oxe_w5_gate,0,1
