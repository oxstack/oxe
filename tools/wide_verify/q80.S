// Linux AArch64 experiment. x0 weights, x1 packed pairs (4 vectors and
// scale per pair), x2 output pointers, w3 blocks, w4 groups of four rows.
// Positive counts only. Keep ABI-preserved halves in caller-saved GPRs.
.text
.macro pair lo, hi
    ldp q10, q11, [x5], #80
    movi v12.4s, #0
    movi v13.4s, #0
    ldp q14, q15, [x5, #-48]
    smmla v12.4s, v0.16b, v10.16b
    smmla v13.4s, v1.16b, v10.16b
    ldur q10, [x5, #-16]
    smmla v12.4s, v2.16b, v11.16b
    smmla v13.4s, v3.16b, v11.16b
    fmul v11.4s, v10.4s, v8.4s
    smmla v12.4s, v4.16b, v14.16b
    smmla v13.4s, v5.16b, v14.16b
    fmul v10.4s, v10.4s, v9.4s
    smmla v12.4s, v6.16b, v15.16b
    smmla v13.4s, v7.16b, v15.16b
    scvtf v12.4s, v12.4s
    scvtf v13.4s, v13.4s
    fmla \lo\().4s, v12.4s, v11.4s
    fmla \hi\().4s, v13.4s, v10.4s
.endm
.macro clear lo, hi
    movi \lo\().4s, #0
    movi \hi\().4s, #0
.endm
.macro emit lo, hi
    ldp x6, x7, [x5], #16
    uzp1 v0.4s, \lo\().4s, \hi\().4s
    uzp2 v1.4s, \lo\().4s, \hi\().4s
    str q0, [x6, x8]
    str q1, [x7, x8]
.endm
.macro lanes op, m
    \op v16, v17
    \op v18, v19
    \op v20, v21
    \op v22, v23
    .if \m == 16
    \op v24, v25
    \op v26, v27
    \op v28, v29
    \op v30, v31
    .endif
.endm
.macro kernel m
.global wide\m
.type wide\m, %function
wide\m:
    fmov x9, d8
    fmov x10, d9
    fmov x11, d10
    fmov x12, d11
    fmov x13, d12
    fmov x14, d13
    fmov x15, d14
    fmov x16, d15
    mov x8, #0
1:
    lanes clear, \m
    mov x5, x1
    mov w6, w3
2:
    ldr d8, [x0], #8
    ldp q0, q1, [x0]
    ldp q2, q3, [x0, #32]
    fcvtl v8.4s, v8.4h
    ldp q4, q5, [x0, #64]
    ldp q6, q7, [x0, #96]
    add x0, x0, #128
    zip2 v9.4s, v8.4s, v8.4s
    zip1 v8.4s, v8.4s, v8.4s
    lanes pair, \m
    subs w6, w6, #1
    b.ne 2b
    mov x5, x2
    lanes emit, \m
    add x8, x8, #16
    subs w4, w4, #1
    b.ne 1b
    fmov d8, x9
    fmov d9, x10
    fmov d10, x11
    fmov d11, x12
    fmov d12, x13
    fmov d13, x14
    fmov d14, x15
    fmov d15, x16
    ret
.size wide\m, .-wide\m
.endm
kernel 8
kernel 16
.section .note.GNU-stack,"",%progbits
