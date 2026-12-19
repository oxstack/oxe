// Included in oxe_w2_silu after poly_init. Use the same polynomial
// for four vectors, testing the combined range mask before any store.
// On an exceptional group, retry from this position with the split
// exponent path. The output may alias either input.
    cbz x1, 5f
    cmp w3, #4
    b.lt 5f
    dup v25.4s, v17.s[1]
    dup v31.4s, v17.s[3]
    movi v23.4s, #0
4:
    movi v21.4s, #0
    ldp q26, q27, [x0]
    ldp q28, q29, [x0, #32]
.irp reg,26,27,28,29
    fsub v0.4s, v23.4s, v\reg\().4s
    exp4 1,1
    fadd v5.4s, v22.4s, v5.4s
    fdiv v\reg\().4s, v\reg\().4s, v5.4s
.endr
    umaxv s7, v21.4s
    fmov w6, s7
    cbnz w6, 6f
    ldp q0, q1, [x1], #32
    ldp q2, q3, [x1], #32
    fmul v26.4s, v26.4s, v0.4s
    fmul v27.4s, v27.4s, v1.4s
    fmul v28.4s, v28.4s, v2.4s
    fmul v29.4s, v29.4s, v3.4s
    stp q26, q27, [x2], #32
    stp q28, q29, [x2], #32
    add x0, x0, #64
    sub w3, w3, #4
    cmp w3, #4
    b.ge 4b
    cbnz w3, 6f
    ret
6:
    dup v21.4s, v18.s[2]
5:
