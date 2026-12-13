// Included by oxe_wave2.S for the AAPCS leaf and ggml exponential macros.
// x0/x1 point to adjacent four-row panels, x2 to Q8_0, x3 to output.
// Each LD1R feeds four SDOTs. Rotate two weight banks so the next
// 64 bytes are in flight while the previous bank retires.
.macro row8 a,b,c,d,x
    sdot v24.4s, v\a\().16b, v\x\().16b
    sdot v25.4s, v\b\().16b, v\x\().16b
    sdot v26.4s, v\c\().16b, v\x\().16b
    sdot v27.4s, v\d\().16b, v\x\().16b
.endm
entry oxe_w4_decode8
    movi v30.4s, #0
    movi v31.4s, #0
1:
    ldr d20, [x0], #8
    ldr d21, [x1], #8
    ld1r {v22.4h}, [x2], #2
    ldp q0, q1, [x0]
    ldp q2, q3, [x1]
    ld1r {v16.2d}, [x2], #8
    movi v24.4s, #0
    movi v25.4s, #0
    movi v26.4s, #0
    movi v27.4s, #0
    ldp q4, q5, [x0, #32]
    ldp q6, q7, [x1, #32]
    ld1r {v17.2d}, [x2], #8
    fcvtl v20.4s, v20.4h
    fcvtl v21.4s, v21.4h
    fcvtl v22.4s, v22.4h
    row8 0,1,2,3,16
    ldp q0, q1, [x0, #64]
    ldp q2, q3, [x1, #64]
    ld1r {v18.2d}, [x2], #8
    fmul v20.4s, v22.4s, v20.4s
    fmul v21.4s, v22.4s, v21.4s
    row8 4,5,6,7,17
    ldp q4, q5, [x0, #96]
    ldp q6, q7, [x1, #96]
    ld1r {v19.2d}, [x2], #8
    prfm pldl1strm, [x0, #536]
    prfm pldl1strm, [x1, #536]
    row8 0,1,2,3,18
    add x0, x0, #128
    add x1, x1, #128
    row8 4,5,6,7,19
    addp v24.4s, v24.4s, v25.4s
    addp v26.4s, v26.4s, v27.4s
    subs w4, w4, #1
    scvtf v24.4s, v24.4s
    scvtf v26.4s, v26.4s
    fmla v30.4s, v24.4s, v20.4s
    fmla v31.4s, v26.4s, v21.4s
    b.ne 1b
    stp q30, q31, [x3]
finish oxe_w4_decode8

// exp(scale*x - max) for complete quartets only. Round through half
// before the lane-wise sum, then use ggml's pairwise horizontal fold.
.macro weights name, fused
entry \name
    dup v30.4s, v0.s[0]
    dup v29.4s, v1.s[0]
    .if \fused
    fneg v29.4s, v29.4s
    .endif
    poly_init
    movi v31.4s, #0
1:
    .if \fused
    ldr q23, [x0], #16
    mov v0.16b, v29.16b
    fmla v0.4s, v23.4s, v30.4s
    .else
    ldr q0, [x0], #16
    fmul v0.4s, v0.4s, v30.4s
    fsub v0.4s, v0.4s, v29.4s
    .endif
    exp4
    fcvtn v5.4h, v5.4s
    str d5, [x1], #8
    fcvtl v5.4s, v5.4h
    subs w2, w2, #1
    fadd v31.4s, v31.4s, v5.4s
    b.ne 1b
    faddp v31.4s, v31.4s, v31.4s
    faddp s0, v31.2s
finish \name
.endm
weights oxe_w4_weights,1
weights oxe_w4_weights_split,0

// F16 QK and transposed PV. x0/x1 are row/column pointer arrays,
// x2 the accumulator tile, x3 its byte pitch, x4 byte offset, w5 steps.
// Keep all four stripes for one query or two stripes for two queries.
// Load one pair of stripes from each row and reuse across both heads.
.macro halfrow ptr,a,b,c,d
    ldp q4, q5, [\ptr]
    ldp q6, q7, [\ptr, #32]
    add \ptr, \ptr, #64
    fmla v\a\().8h, v4.8h, v0.8h
    fmla v\b\().8h, v5.8h, v1.8h
    fmla v\c\().8h, v6.8h, v2.8h
    fmla v\d\().8h, v7.8h, v3.8h
.endm
.macro pairrow ptr,a,b,c,d
    ldp q4, q5, [\ptr], #64
    fmla v\a\().8h, v4.8h, v0.8h
    fmla v\b\().8h, v5.8h, v1.8h
    fmla v\c\().8h, v4.8h, v2.8h
    fmla v\d\().8h, v5.8h, v3.8h
.endm
.macro tile_io op,off
    \op q16,q17,[x2]
    \op q18,q19,[x2,#\off]
    \op q20,q21,[x6]
    \op q22,q23,[x6,#\off]
    \op q24,q25,[x7]
    \op q26,q27,[x7,#\off]
    \op q28,q29,[x8]
    \op q30,q31,[x8,#\off]
.endm
.macro f16_tile cols
entry oxe_w4_f16_\cols
    add x6,x2,x3
    add x7,x6,x3
    add x8,x7,x3
    mov w16,#\cols
1:
    ldp x9,x10,[x0]
    ldp x11,x12,[x0,#16]
    ldr x13,[x1]
    .if \cols == 2
    ldr x14,[x1,#8]
    add x14,x14,x4
    .endif
    .irp r,9,10,11,12,13
    add x\r,x\r,x4
    .endr
    tile_io ldp,(32*\cols)
    mov w15,w5
2:
    .if \cols == 1
    ldp q0,q1,[x13]
    ldp q2,q3,[x13,#32]
    add x13,x13,#64
    halfrow x9,16,17,18,19
    halfrow x10,20,21,22,23
    halfrow x11,24,25,26,27
    halfrow x12,28,29,30,31
    .else
    ldp q0,q1,[x13],#64
    ldp q2,q3,[x14],#64
    pairrow x9,16,17,18,19
    pairrow x10,20,21,22,23
    pairrow x11,24,25,26,27
    pairrow x12,28,29,30,31
    .endif
    subs w15,w15,#1
    b.ne 2b
    tile_io stp,(32*\cols)
    .if \cols == 2
    .irp r,2,6,7,8,4
    add x\r,x\r,#32
    .endr
    subs w16,w16,#1
    b.ne 1b
    .endif
finish oxe_w4_f16_\cols
.endm
f16_tile 1
f16_tile 2
