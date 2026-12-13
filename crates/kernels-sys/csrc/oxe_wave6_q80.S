// Positive even block counts. x0 = Q8_0x4 panel, x1 = packed activation
// pairs (80 bytes each), x2 = result, w3 = blocks. Keep block FMAs ordered.
.macro w6_q80_block
    ldr d16, [x0], #8
    ldp q0, q1, [x0]
    ldp q2, q3, [x0, #32]
    ldp q4, q5, [x0, #64]
    ldp q6, q7, [x0, #96]
    ldp q18, q19, [x1]
    ldp q20, q21, [x1, #32]
    ldr q22, [x1, #64]
    fcvtl v16.4s, v16.4h
    movi v24.4s, #0
    movi v25.4s, #0
    prfm pldl1strm, [x0, #944]
    add x0, x0, #128
    sdot v24.4s, v0.16b, v18.16b
    sdot v25.4s, v1.16b, v18.16b
    fmul v16.4s, v22.4s, v16.4s
    sdot v24.4s, v2.16b, v19.16b
    sdot v25.4s, v3.16b, v19.16b
    add x1, x1, #80
    sdot v24.4s, v4.16b, v20.16b
    sdot v25.4s, v5.16b, v20.16b
    sdot v24.4s, v6.16b, v21.16b
    sdot v25.4s, v7.16b, v21.16b
    addp v24.4s, v24.4s, v25.4s
    scvtf v24.4s, v24.4s
    fmla v30.4s, v24.4s, v16.4s
.endm

entry oxe_w6_q80_one
    movi v30.4s, #0
1:
    w6_q80_block
    w6_q80_block
    subs w3, w3, #2
    b.ne 1b
    str q30, [x2]
finish oxe_w6_q80_one

.purgem w6_q80_block

// Read two 80-byte activation records with five paired loads. Keep
// all four accumulators live without borrowing callee-saved registers.
.macro w6_mm off,a,b
    ldp q0,q1,[x0,#\off]
    smmla v18.4s,v0.16b,v\a\().16b
    smmla v19.4s,v1.16b,v\a\().16b
    smmla v20.4s,v0.16b,v\b\().16b
    smmla v21.4s,v1.16b,v\b\().16b
.endm
.macro w6_q80_four_block
    ldur d16,[x0,#-8]
    ldp q4,q5,[x1]
    ldp q6,q7,[x1,#32]
    ldp q22,q2,[x1,#64]
    ldp q3,q24,[x1,#96]
    ldp q25,q23,[x1,#128]
    zip1 v16.8h,v16.8h,v16.8h
    fcvtl2 v17.4s,v16.8h
    fcvtl v16.4s,v16.4h
    movi v18.4s,#0
    movi v19.4s,#0
    movi v20.4s,#0
    movi v21.4s,#0
    w6_mm 0,4,2
    w6_mm 32,5,3
    w6_mm 64,6,24
    w6_mm 96,7,25
    fmul v24.4s,v22.4s,v16.4s
    fmul v25.4s,v22.4s,v17.4s
    fmul v26.4s,v23.4s,v16.4s
    fmul v27.4s,v23.4s,v17.4s
    add x0,x0,#136
    add x1,x1,#160
    scvtf v18.4s,v18.4s
    scvtf v19.4s,v19.4s
    scvtf v20.4s,v20.4s
    scvtf v21.4s,v21.4s
    fmla v28.4s,v18.4s,v24.4s
    fmla v29.4s,v19.4s,v25.4s
    fmla v30.4s,v20.4s,v26.4s
    fmla v31.4s,v21.4s,v27.4s
.endm
// x2 = four output pointers, w4 = positive panel count. Write
// directly to the lanes and reuse their pointers across the row scan.
entry oxe_w6_q80_four
    add x0,x0,#8
    ldp x5,x6,[x2]
    ldp x7,x8,[x2,#16]
    mov x9,x1
    mov w10,w3
2:
    mov x1,x9
    mov w3,w10
    movi v28.4s,#0
    movi v29.4s,#0
    movi v30.4s,#0
    movi v31.4s,#0
1:
    w6_q80_four_block
    w6_q80_four_block
    subs w3,w3,#2
    b.ne 1b
    uzp1 v0.4s,v28.4s,v29.4s
    uzp2 v1.4s,v28.4s,v29.4s
    uzp1 v2.4s,v30.4s,v31.4s
    uzp2 v3.4s,v30.4s,v31.4s
    str q0,[x5],#16
    str q1,[x6],#16
    str q2,[x7],#16
    str q3,[x8],#16
    subs w4,w4,#1
    b.ne 2b
finish oxe_w6_q80_four
.purgem w6_q80_four_block
.purgem w6_mm

// Two adjacent panels share one activation load. Independent weight
// streams avoid a dependency on the previous panel's accumulator.
.macro w6_q80_panels
    ldr d20,[x0],#8
    ldr d21,[x4],#8
    ldp q16,q17,[x1]
    ldp q18,q19,[x1,#32]
    ldr q22,[x1,#64]
    add x1,x1,#80
    fcvtl v20.4s,v20.4h
    fcvtl v21.4s,v21.4h
    movi v24.4s,#0
    movi v25.4s,#0
    movi v26.4s,#0
    movi v27.4s,#0
    prfm pldl1strm,[x0,#536]
    prfm pldl1strm,[x4,#536]
    ldp q0,q1,[x0]
    ldp q2,q3,[x4]
    ldp q4,q5,[x0,#32]
    ldp q6,q7,[x4,#32]
    fmul v20.4s,v22.4s,v20.4s
    fmul v21.4s,v22.4s,v21.4s
    sdot v24.4s,v0.16b,v16.16b
    sdot v25.4s,v1.16b,v16.16b
    sdot v26.4s,v2.16b,v16.16b
    sdot v27.4s,v3.16b,v16.16b
    ldp q0,q1,[x0,#64]
    ldp q2,q3,[x4,#64]
    sdot v24.4s,v4.16b,v17.16b
    sdot v25.4s,v5.16b,v17.16b
    sdot v26.4s,v6.16b,v17.16b
    sdot v27.4s,v7.16b,v17.16b
    ldp q4,q5,[x0,#96]
    ldp q6,q7,[x4,#96]
    sdot v24.4s,v0.16b,v18.16b
    sdot v25.4s,v1.16b,v18.16b
    sdot v26.4s,v2.16b,v18.16b
    sdot v27.4s,v3.16b,v18.16b
    add x0,x0,#128
    add x4,x4,#128
    sdot v24.4s,v4.16b,v19.16b
    sdot v25.4s,v5.16b,v19.16b
    sdot v26.4s,v6.16b,v19.16b
    sdot v27.4s,v7.16b,v19.16b
    addp v24.4s,v24.4s,v25.4s
    addp v26.4s,v26.4s,v27.4s
    scvtf v24.4s,v24.4s
    scvtf v26.4s,v26.4s
    fmla v30.4s,v24.4s,v20.4s
    fmla v31.4s,v26.4s,v21.4s
.endm
entry oxe_w6_q80_eight
    movi v30.4s,#0
    movi v31.4s,#0
1:
    w6_q80_panels
    w6_q80_panels
    subs w3,w3,#2
    b.ne 1b
    stp q30,q31,[x2]
finish oxe_w6_q80_eight
.purgem w6_q80_panels
