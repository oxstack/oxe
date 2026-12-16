// Lab only. Same ABI as ggml_vec_dot_q2_0_q8_0 for one row, n a multiple of 64.
.text
.p2align 5
.global lab_q2
.type lab_q2,%function
lab_q2:
    movi v0.4s, #0
    lsr w0, w0, #6
    cbz w0, 2f
    adr x2, .Lindex
    ldp q1, q2, [x2]
    ldp q3, q4, [x2, #32]
    ldr q5, [x2, #64]
    movi v6.16b, #3
    movi v7.16b, #1
    add x3, x3, #2
    add x5, x5, #2
1:
    ldr q16, [x3]
    ldur h17, [x3, #-2]
    ldur h18, [x5, #-2]
    ldr h19, [x5, #32]
    ldp q20, q21, [x5]
    add x5, x5, #34
    ldp q22, q23, [x5]
    tbl v24.16b, {v16.16b}, v1.16b
    tbl v25.16b, {v16.16b}, v2.16b
    tbl v26.16b, {v16.16b}, v3.16b
    tbl v27.16b, {v16.16b}, v4.16b
    fcvt s17, h17
    fcvt s18, h18
    fcvt s19, h19
    .irp t,24,25,26,27
    ushl v\t\().16b, v\t\().16b, v5.16b
    .endr
    movi v28.4s, #0
    movi v29.4s, #0
    .irp t,24,25,26,27
    and v\t\().16b, v\t\().16b, v6.16b
    .endr
    fmul s18, s17, s18
    fmul s19, s17, s19
    .irp t,24,25,26,27
    sub v\t\().16b, v\t\().16b, v7.16b
    .endr
    sdot v28.4s, v24.16b, v20.16b
    sdot v29.4s, v26.16b, v22.16b
    add x3, x3, #18
    add x5, x5, #34
    sdot v28.4s, v25.16b, v21.16b
    sdot v29.4s, v27.16b, v23.16b
    subs w0, w0, #1
    scvtf v28.4s, v28.4s
    scvtf v29.4s, v29.4s
    // vmlaq_n_f32 with contraction disabled. Keep both roundings.
    fmul v28.4s, v28.4s, v18.s[0]
    fmul v29.4s, v29.4s, v19.s[0]
    fadd v0.4s, v0.4s, v28.4s
    fadd v0.4s, v0.4s, v29.4s
    b.ne 1b
2:
    faddp v0.4s, v0.4s, v0.4s
    faddp v0.4s, v0.4s, v0.4s
    str s0, [x1]
    ret
.size lab_q2, .-lab_q2
.p2align 4
.Lindex:
    .irp i,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    .byte \i,\i,\i,\i
    .endr
    .rept 4
    .byte 0,-2,-4,-6
    .endr
.section .note.GNU-stack,"",%progbits
