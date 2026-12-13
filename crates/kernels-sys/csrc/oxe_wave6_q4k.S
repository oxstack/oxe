.macro clear_w6 r
    movi v\r\().4s,#0
.endm
// Native Q4_Kx8. Each activation pair occupies 592 bytes per block:
// four scales, eight replicated sum pairs and 32 pairs of eight codes.
// x0 weights, x1 packed input, x2 output pointers, w4 positive even blocks (copied to w6).
// x11 is initialized from x3 (0 or 8, byte offset into d).
// The four-lane variant visits one four-row half panel at a time.
.macro w6_kstep four,i
    ldp q16,q17,[x7,#(64*\i)]
    ldr q24,[x8,#(16*\i)]
    ldr q25,[x8,#(16*\i+64)]
    and v20.16b,v16.16b,v26.16b
    and v21.16b,v17.16b,v26.16b
    ushr v16.16b,v16.16b,#4
    ushr v17.16b,v17.16b,#4
.if \four
    ldr q22,[x8,#(16*\i+592)]
    ldr q23,[x8,#(16*\i+656)]
    smmla v0.4s,v20.16b,v24.16b
    smmla v1.4s,v21.16b,v24.16b
    smmla v2.4s,v20.16b,v22.16b
    smmla v3.4s,v21.16b,v22.16b
    smmla v4.4s,v16.16b,v25.16b
    smmla v5.4s,v17.16b,v25.16b
    smmla v6.4s,v16.16b,v23.16b
    smmla v7.4s,v17.16b,v23.16b
.else
    ldp q18,q19,[x7,#(64*\i+32)]
    and v22.16b,v18.16b,v26.16b
    and v23.16b,v19.16b,v26.16b
    ushr v18.16b,v18.16b,#4
    ushr v19.16b,v19.16b,#4
    sdot v0.4s,v20.16b,v24.16b
    sdot v1.4s,v21.16b,v24.16b
    sdot v2.4s,v22.16b,v24.16b
    sdot v3.4s,v23.16b,v24.16b
    sdot v4.4s,v16.16b,v25.16b
    sdot v5.4s,v17.16b,v25.16b
    sdot v6.4s,v18.16b,v25.16b
    sdot v7.4s,v19.16b,v25.16b
.endif
.endm

.macro w6_kfold four,a,b,c,d
    ldr d16,[x9]
    ldr s17,[x9,#8]
    add x9,x9,#12
    // s0..3,m0..3 and the high-row shared nibbles.
    ushr v18.8b,v16.8b,#6
    ushr v19.8b,v17.8b,#4
    zip1 v17.2s,v17.2s,v19.2s
    and v16.8b,v16.8b,v27.8b
    sli v17.8b,v18.8b,#4
    ld1r {v20.4s},[x10]
.if \four
    ldr s21,[x10,#592]
    dup v21.4s,v21.s[0]
    cmp x11,#0
    b.eq 5f
    mov v16.8b,v17.8b
5:
    zip1 v16.16b,v16.16b,v16.16b
.else
    // Interleave the two scale words and then the two minimum words.
    zip1 v16.4s,v16.4s,v17.4s
    addp v\a\().4s,v\a\().4s,v\b\().4s
    addp v\b\().4s,v\c\().4s,v\d\().4s
.endif
    add x10,x10,#8
    uxtl2 v17.8h,v16.16b
    uxtl v16.8h,v16.8b
    smlal v8.4s,v17.4h,v20.4h
    smlal2 v9.4s,v17.8h,v20.8h
.if \four
    smlal v10.4s,v17.4h,v21.4h
    smlal2 v11.4s,v17.8h,v21.8h
.endif
    uxtl2 v17.4s,v16.8h
    uxtl v16.4s,v16.4h
    mul v\a\().4s,v\a\().4s,v16.4s
    mul v\b\().4s,v\b\().4s,v17.4s
.if \four
    mul v\c\().4s,v\c\().4s,v16.4s
    mul v\d\().4s,v\d\().4s,v17.4s
    scvtf v\c\().4s,v\c\().4s
    scvtf v\d\().4s,v\d\().4s
    fmla v30.4s,v14.4s,v\c\().4s
    fmla v31.4s,v15.4s,v\d\().4s
.endif
    scvtf v\a\().4s,v\a\().4s
    scvtf v\b\().4s,v\b\().4s
    fmla v28.4s,v12.4s,v\a\().4s
    fmla v29.4s,v13.4s,v\b\().4s
.endm

.macro w6_kfactor four,off
    ldr q18,[x1]
    add x7,x0,#\off
.if \four
    ldr d16,[x7,x11]
    ldr q19,[x1,#592]
    fcvtl v16.4s,v16.4h
    zip2 v17.4s,v16.4s,v16.4s
    zip1 v16.4s,v16.4s,v16.4s
    fmul v14.4s,v16.4s,v19.4s
    fmul v15.4s,v17.4s,v19.4s
.else
    ldp d16,d17,[x7]
    fcvtl v16.4s,v16.4h
    fcvtl v17.4s,v17.4h
.endif
    fmul v12.4s,v16.4s,v18.4s
    fmul v13.4s,v17.4s,v18.4s
.endm
.macro w6_kblock four
    w6_kfactor \four,0
    add x7,x0,#128
.if \four
    add x7,x7,x11,lsl #2
.endif
    add x8,x1,#80
    add x9,x0,#32
    add x10,x1,#16
    mov w12,#4
    .irp i,8,9,10,11
    clear_w6 \i
    .endr
3:
    .irp i,0,1,2,3,4,5,6,7
    clear_w6 \i
    .endr
    prfm pldl1strm,[x7,#768]
    w6_kstep \four,0
    w6_kstep \four,1
    prfm pldl1strm,[x7,#896]
    w6_kstep \four,2
    w6_kstep \four,3
    add x7,x7,#256
    add x8,x8,#128
    w6_kfold \four,0,1,2,3
    w6_kfold \four,4,5,6,7
    subs w12,w12,#1
    b.ne 3b
    w6_kfactor \four,16
    scvtf v8.4s,v8.4s
    scvtf v9.4s,v9.4s
    fmul v8.4s,v8.4s,v12.4s
    fmul v9.4s,v9.4s,v13.4s
    fsub v28.4s,v28.4s,v8.4s
    fsub v29.4s,v29.4s,v9.4s
.if \four
    scvtf v10.4s,v10.4s
    scvtf v11.4s,v11.4s
    fmul v10.4s,v10.4s,v14.4s
    fmul v11.4s,v11.4s,v15.4s
    fsub v30.4s,v30.4s,v10.4s
    fsub v31.4s,v31.4s,v11.4s
.endif
    add x0,x0,#1152
    add x1,x1,#(592*(1+\four))
.endm

.macro w6_kleaf four
entry oxe_w6_k\four
    mov w6,w4
    fmov x13,d8
    fmov x14,d9
    fmov x15,d10
    fmov x16,d11
    fmov x17,d12
    mov x11,x3
    fmov x3,d13
    fmov x4,d14
    fmov x5,d15
    movi v26.16b,#15
    movi v27.16b,#63
    .irp i,28,29,30,31
    clear_w6 \i
    .endr
2:
    w6_kblock \four
    w6_kblock \four
    subs w6,w6,#2
    b.ne 2b
.if \four
    uzp1 v0.4s,v28.4s,v29.4s
    uzp2 v1.4s,v28.4s,v29.4s
    uzp1 v2.4s,v30.4s,v31.4s
    uzp2 v3.4s,v30.4s,v31.4s
    ldp x7,x8,[x2]
    ldp x9,x10,[x2,#16]
    str q0,[x7]
    str q1,[x8]
    str q2,[x9]
    str q3,[x10]
.else
    ldr x7,[x2]
    stp q28,q29,[x7]
.endif
    fmov d8,x13
    fmov d9,x14
    fmov d10,x15
    fmov d11,x16
    fmov d12,x17
    fmov d13,x3
    fmov d14,x4
    fmov d15,x5
finish oxe_w6_k\four
.endm
w6_kleaf 0
w6_kleaf 1
.purgem w6_kleaf
.purgem w6_kblock
.purgem w6_kfactor
.purgem w6_kfold
.purgem w6_kstep
.purgem clear_w6
