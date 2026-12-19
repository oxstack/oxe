// Four independent rows, one FP32 lane each. Keep the original block order.
// x0 rows, x1 prepared query, w2 blocks (1..32), w3 rows (positive
// multiple of four), x4 output. Little-endian AArch64 with DOTPROD.
.text
.p2align 7
.global fg_mtp_screen4
.hidden fg_mtp_screen4
.type fg_mtp_screen4, %function
fg_mtp_screen4:
    mov     w5, #20
    umull   x5, w2, w5
    ldr     q28, .Lbytes
    ldr     q29, .Lbits
    movi    v30.16b, #3
    fmov    v31.4s, #0.5
.Lrows:
    add     x6, x0, x5
    add     x7, x6, x5
    add     x8, x7, x5
    mov     x9, x1
    mov     w10, w2
    movi    v27.4s, #0
.p2align 5
.Lblock:
    ldr     q0, [x0]
    ldr     q1, [x6]
    ldr     q2, [x7]
    ldr     q3, [x8]
    ldp     q4, q5, [x9]
    ldp     q6, q7, [x9, #32]
    ldr     s20, [x0, #16]
    ldr     s21, [x6, #16]
    ldr     s22, [x7, #16]
    ldr     s23, [x8, #16]
    .irp i,16,17,18,19
        movi v\i\().4s, #0
    .endr
    // Unsigned codes fit signed bytes. Correct the zero point once below.
    .macro code pair, acc, shift, query
        .if \shift
            ushr v24.16b, v\pair\().16b, #\shift
            .if \shift != 6
                and v24.16b, v24.16b, v30.16b
            .endif
        .else
            and v24.16b, v\pair\().16b, v30.16b
        .endif
        sdot v\acc\().4s, v24.16b, v\query\().16b
    .endm
    .macro plane shift, query
        code 0, 16, \shift, \query
        code 1, 17, \shift, \query
        code 2, 18, \shift, \query
        code 3, 19, \shift, \query
    .endm
    plane 0, 4
    plane 2, 5
    plane 4, 6
    plane 6, 7
    // Gather the four BF16 scales, clearing the residual bits.
    zip1    v5.4s, v20.4s, v21.4s
    zip1    v6.4s, v22.4s, v23.4s
    zip1    v5.2d, v5.2d, v6.2d
    bic     v5.4s, #255
    bic     v5.4s, #255, lsl #8
    ldr     s6, [x9, #64]
    ldp     w11, w12, [x9, #68]
    fmul    s6, s6, s31
    add     w11, w12, w11, lsl #1
    dup     v7.4s, w11
    fmul    v5.4s, v5.4s, v6.s[0]
    .macro refine reg, acc
        tbl v24.16b, {v\reg\().16b}, v28.16b
        shl v\acc\().4s, v\acc\().4s, #1
        cmtst v24.16b, v24.16b, v29.16b
        ushr v24.16b, v24.16b, #7
        sdot v\acc\().4s, v24.16b, v4.16b
    .endm
    refine 20, 16
    refine 21, 17
    refine 22, 18
    refine 23, 19
    add     x0, x0, #20
    add     x6, x6, #20
    add     x7, x7, #20
    add     x8, x8, #20
    addp    v16.4s, v16.4s, v17.4s
    addp    v18.4s, v18.4s, v19.4s
    add     x9, x9, #76
    addp    v16.4s, v16.4s, v18.4s
    // 4*dot(codes,x) + 2*dot(extra,x0) - (2*bias + first_sum).
    shl     v16.4s, v16.4s, #1
    sub     v16.4s, v16.4s, v7.4s
    scvtf   v16.4s, v16.4s
    subs    w10, w10, #1
    fmla    v27.4s, v16.4s, v5.4s
    b.ne    .Lblock
    str     q27, [x4], #16
    mov     x0, x8
    subs    w3, w3, #4
    b.ne    .Lrows
    ret
.size fg_mtp_screen4, .-fg_mtp_screen4
.p2align 4
.Lbytes:
    .quad 0, 0x0101010101010101
.Lbits:
    .quad 0x8040201008040201, 0x8040201008040201
.section .note.GNU-stack,"",%progbits
