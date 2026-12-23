// Eight-row panel, four pairs per block. Each pair has d[2], min[2],
// interleaved scales[16][2], and codes[4][2][2][8]. No expansion.
// x0 weights, x1 contiguous Q8_K rows, x2 logits, x3 logit stride,
// x4 blocks, x5 panels, x6 active lanes. SMMLA lanes are row x slot.
.macro ds_sub shift
    ldrh w16,[x12],#2
    dup v4.8b,w16
    lsr w16,w16,#8
    dup v4.16b,v4.b[0]
    dup v5.8b,w16
    ins v4.d[1],v5.d[0]
    ushr v5.16b,v4.16b,#4
    and v4.16b,v4.16b,v28.16b
    // Expand two min coefficients and slot bsums for signed widening MAC.
    ext v7.16b,v5.16b,v5.16b,#8
    zip1 v6.2s,v5.2s,v7.2s
    ushr v6.4h,v6.4h,#8
    ldr h7,[x13],#2
    ld1 {v7.h}[1],[x14],#2
    dup v7.2s,v7.s[0]
    smlal v19.4s,v6.4h,v7.4h
.if \shift
    ushr v2.16b,v0.16b,#\shift
    ushr v3.16b,v1.16b,#\shift
.else
    mov v2.16b,v0.16b
    mov v3.16b,v1.16b
.endif
    and v2.16b,v2.16b,v29.16b
    and v3.16b,v3.16b,v29.16b
    mul v2.16b,v2.16b,v4.16b
    mul v3.16b,v3.16b,v4.16b
    ldr q5,[x10],#16
    ldr q6,[x11],#16
    zip1 v4.2d,v5.2d,v6.2d
    zip2 v5.2d,v5.2d,v6.2d
    smmla v18.4s,v2.16b,v4.16b
    smmla v18.4s,v3.16b,v5.16b
.endm

entry oxe_dspark_q2k_8x8_7lane
    movi v28.16b,#15
    movi v29.16b,#3
    lsl x3,x3,#2
    mov x7,#292
    mul x7,x7,x4
    cmp x6,#7
    b.eq .Lds_seven
1:
    mov x8,x0
    mov x9,x5
    add x17,x2,x3
    cmp x6,#1
    csel x17,x17,x2,hi
2:
    mov x15,#4
3:
    mov x10,x1
    add x11,x1,x7
    cmp x6,#1
    csel x11,x11,x1,hi
    mov x16,x4
    fmov d31,x16
    movi v16.4s,#0
4:
    ldr d17,[x8]
    fcvtl v17.4s,v17.4h
    ldr s20,[x10],#4
    ld1 {v20.s}[1],[x11],#4
    dup v20.2d,v20.d[0]
    add x13,x10,#256
    add x14,x11,#256
    add x12,x8,#8
    add x8,x8,#40
    movi v18.4s,#0
    movi v19.4s,#0
    .rept 4
    ldp q0,q1,[x8],#32
    ds_sub 0
    ds_sub 2
    ds_sub 4
    ds_sub 6
    .endr
    scvtf v18.4s,v18.4s
    scvtf v19.4s,v19.4s
    zip1 v21.4s,v17.4s,v17.4s
    zip2 v22.4s,v17.4s,v17.4s
    fmul v18.4s,v18.4s,v21.4s
    fmul v19.4s,v19.4s,v22.4s
    fsub v18.4s,v18.4s,v19.4s
    fmul v18.4s,v18.4s,v20.4s
    fadd v16.4s,v16.4s,v18.4s
    mov x10,x13
    mov x11,x14
    add x8,x8,#504
    fmov x16,d31
    subs x16,x16,#1
    fmov d31,x16
    b.ne 4b
    uzp1 v0.4s,v16.4s,v16.4s
    uzp2 v1.4s,v16.4s,v16.4s
    str d0,[x2],#8
    str d1,[x17],#8
    mov x16,#672
    msub x8,x4,x16,x8
    add x8,x8,#168
    subs x15,x15,#1
    b.ne 3b
    mov x16,#672
    madd x8,x4,x16,x8
    sub x8,x8,#672
    subs x9,x9,#1
    b.ne 2b
    sub x2,x2,x5,lsl #5
    add x2,x2,x3,lsl #1
    add x1,x1,x7,lsl #1
    subs x6,x6,#2
    b.gt 1b
    ret

// T=7 shares the entire unpack across the four activation pairs. The
// last pair duplicates lane six in registers and stores only its live column.
.macro ds_all shift
    tbl v4.16b,{v16.16b,v17.16b},v18.16b
    add v18.16b,v18.16b,v19.16b
    and v4.16b,v4.16b,v28.16b
.if \shift
    ushr v2.16b,v0.16b,#\shift
    ushr v3.16b,v1.16b,#\shift
.else
    mov v2.16b,v0.16b
    mov v3.16b,v1.16b
.endif
    and v2.16b,v2.16b,v29.16b
    and v3.16b,v3.16b,v29.16b
    mul v2.16b,v2.16b,v4.16b
    mul v3.16b,v3.16b,v4.16b
    ldr q5,[x10],#16
    ldr q6,[x11],#16
    zip1 v4.2d,v5.2d,v6.2d
    zip2 v5.2d,v5.2d,v6.2d
    ldr q6,[x12],#16
    ldr q7,[x13],#16
    smmla v20.4s,v2.16b,v4.16b
    zip1 v4.2d,v6.2d,v7.2d
    zip2 v6.2d,v6.2d,v7.2d
    smmla v20.4s,v3.16b,v5.16b
    ldr q5,[x14],#16
    ldr q7,[x15],#16
    smmla v21.4s,v2.16b,v4.16b
    zip1 v4.2d,v5.2d,v7.2d
    zip2 v5.2d,v5.2d,v7.2d
    smmla v21.4s,v3.16b,v6.16b
    ldr q6,[x16],#16
    smmla v22.4s,v2.16b,v4.16b
    zip1 v7.2d,v6.2d,v6.2d
    zip2 v6.2d,v6.2d,v6.2d
    smmla v22.4s,v3.16b,v5.16b
    smmla v23.4s,v2.16b,v7.16b
    smmla v23.4s,v3.16b,v6.16b
.endm
.macro ds_fold a,b,d,sum,last=0
    // bsums are signed halfwords. Multiply the signed high byte
    // and unsigned low byte separately to obtain the exact bias.
    ldp q0,q1,[\a],#32
.if \last
    // Duplicate lane six in registers, with only one Q8_K cursor.
    mov v2.16b,v0.16b
    mov v3.16b,v1.16b
.else
    ldp q2,q3,[\b],#32
.endif
    uzp2 v4.16b,v0.16b,v2.16b
    uzp2 v5.16b,v1.16b,v3.16b
    uzp1 v0.16b,v0.16b,v2.16b
    uzp1 v1.16b,v1.16b,v3.16b
    movi v6.4s,#0
    smmla v6.4s,v4.16b,v16.16b
    smmla v6.4s,v5.16b,v17.16b
    shl v6.4s,v6.4s,#8
    usmmla v6.4s,v0.16b,v16.16b
    usmmla v6.4s,v1.16b,v17.16b
    tbl v6.16b,{v6.16b},v30.16b
    // The activation scale precedes the codes by four bytes.
    sub \a,\a,#292
    ld1r {v0.4s},[\a]
    add \a,\a,#296
.if !\last
    sub \b,\b,#292
    ld1r {v1.4s},[\b]
    add \b,\b,#296
    zip1 v0.4s,v0.4s,v1.4s
.endif
    scvtf v6.4s,v6.4s
    scvtf v\d\().4s,v\d\().4s
    fmul v6.4s,v6.4s,v19.4s
    fmul v\d\().4s,v\d\().4s,v18.4s
    fsub v\d\().4s,v\d\().4s,v6.4s
    fmul v\d\().4s,v\d\().4s,v0.4s
    fadd v\sum\().4s,v\sum\().4s,v\d\().4s
.endm
.macro ds_out reg,odd
    uzp1 v0.4s,v\reg\().4s,v\reg\().4s
    str d0,[x9]
    add x9,x9,x3
.if \odd
    uzp2 v1.4s,v\reg\().4s,v\reg\().4s
    str d1,[x9]
    add x9,x9,x3
.endif
.endm
.p2align 4
.Lds_order:
    .byte 0,1,2,3,8,9,10,11,4,5,6,7,12,13,14,15
.Lds_seven:
    adr x6,.Lds_order
    ldr q30,[x6]
    movi v31.8b,#1
    movi v0.16b,#0
    zip1 v31.2d,v0.2d,v31.2d
1:
    mov x8,#4
2:
    add x10,x1,#4
    add x11,x10,x7
    add x12,x11,x7
    add x13,x12,x7
    add x14,x13,x7
    add x15,x14,x7
    add x16,x15,x7
    mov x6,x4
    movi v24.4s,#0
    movi v25.4s,#0
    movi v26.4s,#0
    movi v27.4s,#0
3:
    add x9,x0,#8
    ldp q16,q17,[x9],#32
    mov v18.16b,v31.16b
    movi v19.16b,#2
    movi v20.4s,#0
    movi v21.4s,#0
    movi v22.4s,#0
    movi v23.4s,#0
    .rept 4
    ldp q0,q1,[x9],#32
    ds_all 0
    ds_all 2
    ds_all 4
    ds_all 6
    .endr
    ldr d0,[x0]
    fcvtl v0.4s,v0.4h
    zip1 v18.4s,v0.4s,v0.4s
    zip2 v19.4s,v0.4s,v0.4s
    ushr v16.16b,v16.16b,#4
    ushr v17.16b,v17.16b,#4
    uzp2 v1.16b,v16.16b,v16.16b
    uzp1 v16.16b,v16.16b,v16.16b
    zip1 v16.2d,v16.2d,v1.2d
    uzp2 v1.16b,v17.16b,v17.16b
    uzp1 v17.16b,v17.16b,v17.16b
    zip1 v17.2d,v17.2d,v1.2d
    ds_fold x10,x11,20,24
    ds_fold x12,x13,21,25
    ds_fold x14,x15,22,26
    ds_fold x16,x16,23,27,1
    add x0,x0,#672
    subs x6,x6,#1
    b.ne 3b
    mov x9,x2
    ds_out 24,1
    ds_out 25,1
    ds_out 26,1
    ds_out 27,0
    add x2,x2,#8
    mov x9,#672
    msub x0,x4,x9,x0
    add x0,x0,#168
    subs x8,x8,#1
    b.ne 2b
    madd x0,x4,x9,x0
    sub x0,x0,#672
    subs x5,x5,#1
    b.ne 1b
finish oxe_dspark_q2k_8x8_7lane
.purgem ds_sub
