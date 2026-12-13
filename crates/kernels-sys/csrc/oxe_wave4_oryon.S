// Included by oxe_wave2.S for the AAPCS leaf and ggml exponential macros.
// x0 streams w5 four-row panels of w4 blocks. x1/x2 are the hoisted
// FP32 scales and 64-byte-aligned duplicated activation codes, x3 output.
// Consume pairs of 136-byte records. Independent loads for the first
// record, paired loads at 16-byte offsets for the second. The caller
// supplies an even, positive block count. Preserve FMLA order.
entry oxe_w4_decode8
2:
    movi v30.4s, #0
    mov w7, w4
    mov x6, x1
    mov x8, x2
1:
    ld1r {v22.4s}, [x6], #4
    ldur q0, [x0, #8]
    ldp q16, q17, [x8]
    ldur q1, [x0, #24]
    ldur q2, [x0, #40]
    prfm pldl1keep, [x0, #544]
    movi v24.4s, #0
    movi v25.4s, #0
    ldur q3, [x0, #56]
    ldr d20, [x0]
    sdot v24.4s, v0.16b, v16.16b
    ldur q4, [x0, #72]
    sdot v25.4s, v1.16b, v16.16b
    ldur q5, [x0, #88]
    ldp q18, q19, [x8, #32]
    fcvtl v20.4s, v20.4h
    sdot v24.4s, v2.16b, v17.16b
    ldur q6, [x0, #104]
    sdot v25.4s, v3.16b, v17.16b
    ldur q7, [x0, #120]
    sdot v24.4s, v4.16b, v18.16b
    sdot v25.4s, v5.16b, v18.16b
    fmul v20.4s, v22.4s, v20.4s
    sdot v24.4s, v6.16b, v19.16b
    sdot v25.4s, v7.16b, v19.16b
    addp v24.4s, v24.4s, v25.4s
    scvtf v24.4s, v24.4s
    fmla v30.4s, v24.4s, v20.4s

    ld1r {v22.4s}, [x6], #4
    ldp q0, q1, [x0, #144]
    ldp q16, q17, [x8, #64]
    ldp q2, q3, [x0, #176]
    prfm pldl1keep, [x0, #680]
    movi v24.4s, #0
    movi v25.4s, #0
    ldr d20, [x0, #136]
    sdot v24.4s, v0.16b, v16.16b
    ldp q4, q5, [x0, #208]
    sdot v25.4s, v1.16b, v16.16b
    ldp q18, q19, [x8, #96]
    fcvtl v20.4s, v20.4h
    sdot v24.4s, v2.16b, v17.16b
    ldp q6, q7, [x0, #240]
    sdot v25.4s, v3.16b, v17.16b
    sdot v24.4s, v4.16b, v18.16b
    sdot v25.4s, v5.16b, v18.16b
    fmul v20.4s, v22.4s, v20.4s
    sdot v24.4s, v6.16b, v19.16b
    sdot v25.4s, v7.16b, v19.16b
    add x0, x0, #272
    add x8, x8, #128
    subs w7, w7, #2
    addp v24.4s, v24.4s, v25.4s
    scvtf v24.4s, v24.4s
    fmla v30.4s, v24.4s, v20.4s
    b.ne 1b
    str q30, [x3], #16
    subs w5, w5, #1
    b.ne 2b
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
    movi v28.4s, #0
    dup v25.4s, v17.s[1]
    dup v31.4s, v17.s[3]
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
    exp4 1
    fcvtn v5.4h, v5.4s
    str d5, [x1], #8
    fcvtl v5.4s, v5.4h
    subs w2, w2, #1
    fadd v28.4s, v28.4s, v5.4s
    b.ne 1b
    faddp v28.4s, v28.4s, v28.4s
    faddp s0, v28.2s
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

// Two rows by two heads. Keep all four stripes per dot live until the
// final horizontal fold. The caller handles padded tails.
.macro stripe a,b,c,d,e,f,g,h,off
    ldp q0,q1,[x10,#\off]
    ldp q2,q3,[x11,#\off]
    ldp q4,q5,[x12,#\off]
    ldp q6,q7,[x13,#\off]
    fmla v\a\().8h,v0.8h,v4.8h
    fmla v\b\().8h,v1.8h,v5.8h
    fmla v\c\().8h,v2.8h,v4.8h
    fmla v\d\().8h,v3.8h,v5.8h
    fmla v\e\().8h,v0.8h,v6.8h
    fmla v\f\().8h,v1.8h,v7.8h
    fmla v\g\().8h,v2.8h,v6.8h
    fmla v\h\().8h,v3.8h,v7.8h
.endm
.macro fold2 a,b,c,d,e,f,g,h,ptr
    fadd v\a\().8h,v\a\().8h,v\c\().8h
    fadd v\b\().8h,v\b\().8h,v\d\().8h
    fadd v\e\().8h,v\e\().8h,v\g\().8h
    fadd v\f\().8h,v\f\().8h,v\h\().8h
    fadd v\a\().8h,v\a\().8h,v\b\().8h
    fadd v\e\().8h,v\e\().8h,v\f\().8h
    fcvtl v0.4s,v\a\().4h
    fcvtl2 v1.4s,v\a\().8h
    fcvtl v2.4s,v\e\().4h
    fcvtl2 v3.4s,v\e\().8h
    fadd v0.4s,v0.4s,v1.4s
    fadd v2.4s,v2.4s,v3.4s
    faddp v0.4s,v0.4s,v2.4s
    faddp v0.4s,v0.4s,v0.4s
    str d0,[\ptr],#8
.endm
entry oxe_w4_half2
    lsl x2,x2,#1
    add x7,x6,x7,lsl #2
1:
    mov x10,x1
    add x11,x1,x2
    mov x12,x4
    add x13,x4,x5,lsl #1
    mov w14,w0
    .irp i,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
    movi v\i\().4s,#0
    .endr
2:
    stripe 16,17,20,21,24,25,28,29,0
    stripe 18,19,22,23,26,27,30,31,32
    .irp i,10,11,12,13
    add x\i,x\i,#64
    .endr
    subs w14,w14,#32
    b.ne 2b
    fold2 16,17,18,19,20,21,22,23,x6
    fold2 24,25,26,27,28,29,30,31,x7
    add x1,x1,x2,lsl #1
    subs w3,w3,#2
    b.ne 1b
finish oxe_w4_half2
