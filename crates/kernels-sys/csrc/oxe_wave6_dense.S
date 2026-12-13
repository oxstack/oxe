// x0 = mapped panels, x1 = Q8_K, x2 = output, x3 = blocks/row,
// x4 = panels. Each lane owns a row. Keep GGML's group order.
.macro dense4_step a,b,i
    ldp q16,q17,[x0],#32
    and v18.16b,v16.16b,v31.16b
    and v19.16b,v17.16b,v31.16b
    ushr v16.16b,v16.16b,#4
    ushr v17.16b,v17.16b,#4
    sdot v20.4s,v18.16b,\a\().4b[\i]
    sdot v21.4s,v16.16b,\b\().4b[\i]
    sdot v20.4s,v19.16b,\a\().4b[(\i+1)]
    sdot v21.4s,v17.16b,\b\().4b[(\i+1)]
.endm
entry oxe_w6_dense4
    movi v31.16b,#15
1:
    movi v30.4s,#0
    mov x5,x1
    mov x6,x3
2:
    ld1r {v4.4s},[x5],#4
    ldp q5,q6,[x5,#256]
    addp v7.8h,v5.8h,v6.8h
    ldp d22,d23,[x0,#64]
    fcvtl v22.4s,v22.4h
    fcvtl v23.4s,v23.4h
    mov x7,x0
    add x0,x0,#80
    fmul v22.4s,v22.4s,v4.4s
    fmul v23.4s,v23.4s,v4.4s
    movi v24.4s,#0
.irp g,0,2,4,6
    ldp q0,q1,[x5,#(32*\g)]
    ldp q2,q3,[x5,#(32*\g+32)]
    ldr d25,[x7,#(4*\g)]
    ldr d26,[x7,#(32+4*\g)]
    movi v20.4s,#0
    movi v21.4s,#0
    prfm pldl1strm,[x0,#1024]
    uxtl v25.8h,v25.8b
    uxtl v26.8h,v26.8b
    dense4_step v0,v2,0
    smlal v24.4s,v26.4h,v7.h[\g]
    smlal2 v24.4s,v26.8h,v7.h[(\g+1)]
    dense4_step v0,v2,2
    uxtl v26.4s,v25.4h
    uxtl2 v25.4s,v25.8h
    dense4_step v1,v3,0
    dense4_step v1,v3,2
    mul v20.4s,v20.4s,v26.4s
    mul v21.4s,v21.4s,v25.4s
    scvtf v20.4s,v20.4s
    scvtf v21.4s,v21.4s
    fmla v30.4s,v22.4s,v20.4s
    fmla v30.4s,v22.4s,v21.4s
.endr
    scvtf v24.4s,v24.4s
    add x5,x5,#288
    fmul v24.4s,v24.4s,v23.4s
    subs x6,x6,#1
    fsub v30.4s,v30.4s,v24.4s
    b.ne 2b
    str q30,[x2],#16
    subs x4,x4,#1
    b.ne 1b
finish oxe_w6_dense4
.purgem dense4_step

entry oxe_w6_dense6
1:
    movi v30.4s,#0
    mov x5,x1
    mov x6,x3
2:
    ld1r {v4.4s},[x5],#4
    ldr d22,[x0,#64]
    mov x7,x0
    add x0,x0,#72
    fcvtl v22.4s,v22.4h
    movi v24.4s,#0
    fmul v22.4s,v22.4s,v4.4s
.irp g,0,2,4,6,8,10,12,14
    ldp q0,q1,[x5,#(16*\g)]
    ldp q16,q17,[x0]
    ldp q18,q19,[x0,#64]
    ldr d25,[x7,#(4*\g)]
    movi v20.4s,#0
    movi v21.4s,#0
    prfm pldl1strm,[x0,#1024]
    sdot v20.4s,v16.16b,v0.4b[0]
    sdot v21.4s,v18.16b,v1.4b[0]
    sxtl v25.8h,v25.8b
    ldp q16,q18,[x0,#32]
    sdot v20.4s,v17.16b,v0.4b[1]
    sdot v21.4s,v19.16b,v1.4b[1]
    ldp q17,q19,[x0,#96]
    add x0,x0,#128
    sxtl v26.4s,v25.4h
    sxtl2 v25.4s,v25.8h
    sdot v20.4s,v16.16b,v0.4b[2]
    sdot v21.4s,v17.16b,v1.4b[2]
    sdot v20.4s,v18.16b,v0.4b[3]
    sdot v21.4s,v19.16b,v1.4b[3]
    mla v24.4s,v20.4s,v26.4s
    mla v24.4s,v21.4s,v25.4s
.endr
    scvtf v24.4s,v24.4s
    add x5,x5,#288
    fmul v24.4s,v24.4s,v22.4s
    subs x6,x6,#1
    fadd v30.4s,v30.4s,v24.4s
    b.ne 2b
    str q30,[x2],#16
    subs x4,x4,#1
    b.ne 1b
finish oxe_w6_dense6
