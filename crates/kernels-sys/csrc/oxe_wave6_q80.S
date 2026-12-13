// Positive even block counts. x0 = Q8_0x4 panel, x1 = packed activation
// pairs (80 bytes each), x2 = result, w3 = blocks. Keep block FMAs ordered.
.macro w6_q80_block four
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
.if \four
    zip2 v17.4s, v16.4s, v16.4s
    zip1 v16.4s, v16.4s, v16.4s
    movi v26.4s, #0
    movi v27.4s, #0
    ldp q23, q28, [x1, #80]
    ldp q29, q30, [x1, #112]
    ldr q31, [x1, #144]
    add x1, x1, #160
    smmla v24.4s, v0.16b, v18.16b
    smmla v25.4s, v1.16b, v18.16b
    smmla v26.4s, v0.16b, v23.16b
    smmla v27.4s, v1.16b, v23.16b
    fmul v0.4s, v22.4s, v16.4s
    fmul v1.4s, v22.4s, v17.4s
    smmla v24.4s, v2.16b, v19.16b
    smmla v25.4s, v3.16b, v19.16b
    smmla v26.4s, v2.16b, v28.16b
    smmla v27.4s, v3.16b, v28.16b
    fmul v2.4s, v31.4s, v16.4s
    fmul v3.4s, v31.4s, v17.4s
    smmla v24.4s, v4.16b, v20.16b
    smmla v25.4s, v5.16b, v20.16b
    smmla v26.4s, v4.16b, v29.16b
    smmla v27.4s, v5.16b, v29.16b
    smmla v24.4s, v6.16b, v21.16b
    smmla v25.4s, v7.16b, v21.16b
    smmla v26.4s, v6.16b, v30.16b
    smmla v27.4s, v7.16b, v30.16b
    scvtf v24.4s, v24.4s
    scvtf v25.4s, v25.4s
    scvtf v26.4s, v26.4s
    scvtf v27.4s, v27.4s
    fmla v8.4s, v24.4s, v0.4s
    fmla v9.4s, v25.4s, v1.4s
    fmla v10.4s, v26.4s, v2.4s
    fmla v11.4s, v27.4s, v3.4s
.else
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
.endif
.endm

entry oxe_w6_q80_one
    movi v30.4s, #0
1:
    w6_q80_block 0
    w6_q80_block 0
    subs w3, w3, #2
    b.ne 1b
    str q30, [x2]
finish oxe_w6_q80_one

entry oxe_w6_q80_four
    // Preserve AAPCS low halves in caller-saved GPRs.
    fmov x4, d8
    fmov x5, d9
    fmov x6, d10
    fmov x7, d11
    movi v8.4s, #0
    movi v9.4s, #0
    movi v10.4s, #0
    movi v11.4s, #0
1:
    w6_q80_block 1
    w6_q80_block 1
    subs w3, w3, #2
    b.ne 1b
    stp q8, q9, [x2]
    stp q10, q11, [x2, #32]
    fmov d8, x4
    fmov d9, x5
    fmov d10, x6
    fmov d11, x7
finish oxe_w6_q80_four
.purgem w6_q80_block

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
