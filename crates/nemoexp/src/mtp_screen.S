// x0: four consecutive rows of 48 20-byte blocks, x1: 48 queries,
// x2: four results. Little endian. Only caller-saved registers.
.text
.p2align 4
#ifdef __APPLE__
.globl _nemo_screen4
_nemo_screen4:
#else
.globl nemo_screen4
nemo_screen4:
#endif
    add x4, x0, #960
    add x5, x4, #960
    add x6, x5, #960
    mov w3, #48
    movi v4.16b, #6
    ldr q5, 2f
    movi v6.16b, #1
    mov v6.d[0], xzr
    movi v7.4s, #0
    fmov v31.4s, #0.5
1:
    ldp q0, q1, [x1]
    ldp q2, q3, [x1, #32]
    add x1, x1, #64
    ld1r {v30.4s}, [x1], #4
    ld1r {v29.4s}, [x1], #4
    // Accumulate (2 * code + residual_bit) * query. The residual
    // contributes only on plane zero. Metadata holds residual | bf16<<16.
    ldr q16, [x0], #20
    ldr q17, [x4], #20
    ldr q18, [x5], #20
    ldr q19, [x6], #20
    ldur s20, [x0, #-4]
    ldur s21, [x4, #-4]
    ldur s22, [x5, #-4]
    ldur s23, [x6, #-4]
    mov v28.s[0], v20.s[0]
    mov v28.s[1], v21.s[0]
    mov v28.s[2], v22.s[0]
    mov v28.s[3], v23.s[0]
    tbl v20.16b, {v20.16b}, v6.16b
    tbl v21.16b, {v21.16b}, v6.16b
    tbl v22.16b, {v22.16b}, v6.16b
    tbl v23.16b, {v23.16b}, v6.16b
    movi v24.4s, #0
    movi v25.4s, #0
    movi v26.4s, #0
    movi v27.4s, #0
    cmtst v20.16b, v20.16b, v5.16b
    cmtst v21.16b, v21.16b, v5.16b
    cmtst v22.16b, v22.16b, v5.16b
    cmtst v23.16b, v23.16b, v5.16b
    ushr v20.16b, v20.16b, #7
    ushr v21.16b, v21.16b, #7
    ushr v22.16b, v22.16b, #7
    ushr v23.16b, v23.16b, #7
    sdot v24.4s, v20.16b, v0.16b
    sdot v25.4s, v21.16b, v0.16b
    sdot v26.4s, v22.16b, v0.16b
    sdot v27.4s, v23.16b, v0.16b
    shl v20.16b, v16.16b, #1
    shl v21.16b, v17.16b, #1
    shl v22.16b, v18.16b, #1
    shl v23.16b, v19.16b, #1
    and v20.16b, v20.16b, v4.16b
    and v21.16b, v21.16b, v4.16b
    and v22.16b, v22.16b, v4.16b
    and v23.16b, v23.16b, v4.16b
    sdot v24.4s, v20.16b, v0.16b
    sdot v25.4s, v21.16b, v0.16b
    sdot v26.4s, v22.16b, v0.16b
    sdot v27.4s, v23.16b, v0.16b
    ushr v20.16b, v16.16b, #1
    ushr v21.16b, v17.16b, #1
    ushr v22.16b, v18.16b, #1
    ushr v23.16b, v19.16b, #1
    and v20.16b, v20.16b, v4.16b
    and v21.16b, v21.16b, v4.16b
    and v22.16b, v22.16b, v4.16b
    and v23.16b, v23.16b, v4.16b
    sdot v24.4s, v20.16b, v1.16b
    sdot v25.4s, v21.16b, v1.16b
    sdot v26.4s, v22.16b, v1.16b
    sdot v27.4s, v23.16b, v1.16b
    ushr v20.16b, v16.16b, #3
    ushr v21.16b, v17.16b, #3
    ushr v22.16b, v18.16b, #3
    ushr v23.16b, v19.16b, #3
    and v20.16b, v20.16b, v4.16b
    and v21.16b, v21.16b, v4.16b
    and v22.16b, v22.16b, v4.16b
    and v23.16b, v23.16b, v4.16b
    sdot v24.4s, v20.16b, v2.16b
    sdot v25.4s, v21.16b, v2.16b
    sdot v26.4s, v22.16b, v2.16b
    sdot v27.4s, v23.16b, v2.16b
    ushr v20.16b, v16.16b, #5
    ushr v21.16b, v17.16b, #5
    ushr v22.16b, v18.16b, #5
    ushr v23.16b, v19.16b, #5
    and v20.16b, v20.16b, v4.16b
    and v21.16b, v21.16b, v4.16b
    and v22.16b, v22.16b, v4.16b
    and v23.16b, v23.16b, v4.16b
    sdot v24.4s, v20.16b, v3.16b
    sdot v25.4s, v21.16b, v3.16b
    sdot v26.4s, v22.16b, v3.16b
    sdot v27.4s, v23.16b, v3.16b
    addp v24.4s, v24.4s, v25.4s
    addp v26.4s, v26.4s, v27.4s
    bic v28.4s, #255
    bic v28.4s, #255, lsl #8
    fmul v30.4s, v30.4s, v31.4s
    addp v24.4s, v24.4s, v26.4s
    fmul v30.4s, v30.4s, v28.4s
    shl v24.4s, v24.4s, #1
    sub v24.4s, v24.4s, v29.4s
    scvtf v24.4s, v24.4s
    fmul v24.4s, v24.4s, v30.4s
    // Separate rounding and sequential block order match portable().
    fadd v7.4s, v7.4s, v24.4s
    subs w3, w3, #1
    b.ne 1b
    str q7, [x2]
    ret
.p2align 4
2:  .byte 1,2,4,8,16,32,64,128,1,2,4,8,16,32,64,128
#ifdef __ELF__
.section .note.GNU-stack,"",%progbits
#endif
