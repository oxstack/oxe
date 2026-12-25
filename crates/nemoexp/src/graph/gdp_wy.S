// Bare-metal ARM64 NEON Chunkwise WY GDP prefill kernels (Linux ELF & macOS Mach-O).
// Register-tiled contiguous vector K-walks with zero cross-lane shuffles inside hot loops.

.macro wy_func_begin name
.p2align 4
.ifdef OXE_DARWIN
.globl _\name
_\name:
.else
.global \name
.type \name, %function
\name:
.endif
.endm

.macro wy_func_end name
.ifndef OXE_DARWIN
.size \name, .-\name
.endif
.endm

// ============================================================================
// void nemo_gdp_wy_gemm_8x8(
//     const float* a,    // x0: [m, k] row-major (stride k * 4)
//     const float* b,    // x1: [k, n] row-major (stride n * 4)
//     float* c,          // x2: [m, n] row-major (stride n * 4)
//     size_t m,          // x3: positive multiple of 8
//     size_t k,          // x4: positive multiple of 4
//     size_t n,          // x5: positive multiple of 8
//     size_t mode        // x6: bit 0: 0 => C = A*B, 1 => C = C - A*B
//                        //     bit 1: 1 => lower-triangular A (k_eff = min(k, row+8))
//                        //     bit 2: 1 => C = C + A*B (when bit 0 == 0)
// )
// ============================================================================
.text
wy_func_begin nemo_gdp_wy_gemm_8x8
    stp x19, x20, [sp, #-128]!
    stp x21, x22, [sp, #16]
    stp x23, x24, [sp, #32]
    stp x25, x26, [sp, #48]
    stp q8,  q9,  [sp, #64]
    stp q10, q11, [sp, #96]

    mov x19, x1            // b base
    mov x20, x2            // c base
    lsl x21, x4, #2        // lda_bytes = k * 4
    lsl x22, x5, #2        // n_bytes = n * 4
    mov x23, #0            // row_idx
    mov x25, x0            // a_row_base

.macro wy_gemm_step b0, b1, j
    fmla v16.4s, \b0\().4s, v4.s[\j]
    fmla v17.4s, \b1\().4s, v4.s[\j]
    fmla v18.4s, \b0\().4s, v5.s[\j]
    fmla v19.4s, \b1\().4s, v5.s[\j]
    fmla v20.4s, \b0\().4s, v6.s[\j]
    fmla v21.4s, \b1\().4s, v6.s[\j]
    fmla v22.4s, \b0\().4s, v7.s[\j]
    fmla v23.4s, \b1\().4s, v7.s[\j]
    fmla v24.4s, \b0\().4s, v8.s[\j]
    fmla v25.4s, \b1\().4s, v8.s[\j]
    fmla v26.4s, \b0\().4s, v9.s[\j]
    fmla v27.4s, \b1\().4s, v9.s[\j]
    fmla v28.4s, \b0\().4s, v10.s[\j]
    fmla v29.4s, \b1\().4s, v10.s[\j]
    fmla v30.4s, \b0\().4s, v11.s[\j]
    fmla v31.4s, \b1\().4s, v11.s[\j]
.endm

1: // row_loop
    tst x6, #2
    add x26, x23, #8
    csel x26, x26, x4, ne
    cmp x26, x4
    csel x26, x26, x4, lo
    lsr x26, x26, #2       // k_eff / 4 (always >= 1)

    mov x24, #0            // col_idx
2: // col_loop
    mov x7, x25
    add x9,  x7,  x21
    add x10, x9,  x21
    add x11, x10, x21
    add x12, x11, x21
    add x13, x12, x21
    add x14, x13, x21
    add x15, x14, x21

    add x16, x19, x24, lsl #2
    mov x17, x26

    movi v16.4s, #0
    movi v17.4s, #0
    movi v18.4s, #0
    movi v19.4s, #0
    movi v20.4s, #0
    movi v21.4s, #0
    movi v22.4s, #0
    movi v23.4s, #0
    movi v24.4s, #0
    movi v25.4s, #0
    movi v26.4s, #0
    movi v27.4s, #0
    movi v28.4s, #0
    movi v29.4s, #0
    movi v30.4s, #0
    movi v31.4s, #0

3: // k_loop (4 k-steps per iteration)
    ldr q4,  [x7],  #16
    ldr q5,  [x9],  #16
    ldr q6,  [x10], #16
    ldr q7,  [x11], #16
    ldr q8,  [x12], #16
    ldr q9,  [x13], #16
    ldr q10, [x14], #16
    ldr q11, [x15], #16

    ldp q0, q1, [x16]
    add x16, x16, x22
    ldp q2, q3, [x16]
    add x16, x16, x22
    wy_gemm_step v0, v1, 0

    ldp q0, q1, [x16]
    add x16, x16, x22
    wy_gemm_step v2, v3, 1

    ldp q2, q3, [x16]
    add x16, x16, x22
    wy_gemm_step v0, v1, 2
    wy_gemm_step v2, v3, 3

    subs x17, x17, #1
    b.ne 3b

    madd x8, x23, x22, x20
    add x8, x8, x24, lsl #2
    tst x6, #1
    b.ne 4f
    tst x6, #4
    b.ne 6f

    stp q16, q17, [x8]
    add x8, x8, x22
    stp q18, q19, [x8]
    add x8, x8, x22
    stp q20, q21, [x8]
    add x8, x8, x22
    stp q22, q23, [x8]
    add x8, x8, x22
    stp q24, q25, [x8]
    add x8, x8, x22
    stp q26, q27, [x8]
    add x8, x8, x22
    stp q28, q29, [x8]
    add x8, x8, x22
    stp q30, q31, [x8]
    b 5f

4: // C = C - A*B
    ldp q0, q1, [x8]
    fsub v16.4s, v0.4s, v16.4s
    fsub v17.4s, v1.4s, v17.4s
    stp q16, q17, [x8]
    add x8, x8, x22
    ldp q0, q1, [x8]
    fsub v18.4s, v0.4s, v18.4s
    fsub v19.4s, v1.4s, v19.4s
    stp q18, q19, [x8]
    add x8, x8, x22
    ldp q0, q1, [x8]
    fsub v20.4s, v0.4s, v20.4s
    fsub v21.4s, v1.4s, v21.4s
    stp q20, q21, [x8]
    add x8, x8, x22
    ldp q0, q1, [x8]
    fsub v22.4s, v0.4s, v22.4s
    fsub v23.4s, v1.4s, v23.4s
    stp q22, q23, [x8]
    add x8, x8, x22
    ldp q0, q1, [x8]
    fsub v24.4s, v0.4s, v24.4s
    fsub v25.4s, v1.4s, v25.4s
    stp q24, q25, [x8]
    add x8, x8, x22
    ldp q0, q1, [x8]
    fsub v26.4s, v0.4s, v26.4s
    fsub v27.4s, v1.4s, v27.4s
    stp q26, q27, [x8]
    add x8, x8, x22
    ldp q0, q1, [x8]
    fsub v28.4s, v0.4s, v28.4s
    fsub v29.4s, v1.4s, v29.4s
    stp q28, q29, [x8]
    add x8, x8, x22
    ldp q0, q1, [x8]
    fsub v30.4s, v0.4s, v30.4s
    fsub v31.4s, v1.4s, v31.4s
    stp q30, q31, [x8]
    b 5f

6: // C = C + A*B
    ldp q0, q1, [x8]
    fadd v16.4s, v0.4s, v16.4s
    fadd v17.4s, v1.4s, v17.4s
    stp q16, q17, [x8]
    add x8, x8, x22
    ldp q0, q1, [x8]
    fadd v18.4s, v0.4s, v18.4s
    fadd v19.4s, v1.4s, v19.4s
    stp q18, q19, [x8]
    add x8, x8, x22
    ldp q0, q1, [x8]
    fadd v20.4s, v0.4s, v20.4s
    fadd v21.4s, v1.4s, v21.4s
    stp q20, q21, [x8]
    add x8, x8, x22
    ldp q0, q1, [x8]
    fadd v22.4s, v0.4s, v22.4s
    fadd v23.4s, v1.4s, v23.4s
    stp q22, q23, [x8]
    add x8, x8, x22
    ldp q0, q1, [x8]
    fadd v24.4s, v0.4s, v24.4s
    fadd v25.4s, v1.4s, v25.4s
    stp q24, q25, [x8]
    add x8, x8, x22
    ldp q0, q1, [x8]
    fadd v26.4s, v0.4s, v26.4s
    fadd v27.4s, v1.4s, v27.4s
    stp q26, q27, [x8]
    add x8, x8, x22
    ldp q0, q1, [x8]
    fadd v28.4s, v0.4s, v28.4s
    fadd v29.4s, v1.4s, v29.4s
    stp q28, q29, [x8]
    add x8, x8, x22
    ldp q0, q1, [x8]
    fadd v30.4s, v0.4s, v30.4s
    fadd v31.4s, v1.4s, v31.4s
    stp q30, q31, [x8]

5:
    add x24, x24, #8
    cmp x24, x5
    b.lo 2b

    add x25, x25, x21, lsl #3
    add x23, x23, #8
    cmp x23, x3
    b.lo 1b

    .purgem wy_gemm_step
    ldp q10, q11, [sp, #96]
    ldp q8,  q9,  [sp, #64]
    ldp x25, x26, [sp, #48]
    ldp x23, x24, [sp, #32]
    ldp x21, x22, [sp, #16]
    ldp x19, x20, [sp], #128
    ret
wy_func_end nemo_gdp_wy_gemm_8x8

// ============================================================================
// void nemo_gdp_wy_atb_8x8(
//     const float* a,    // x0: [k, m] row-major (e.g. K_tail [M_chunk, 128])
//     const float* b,    // x1: [k, n] row-major (e.g. D [M_chunk, 64])
//     float* c,          // x2: [m, n] row-major (e.g. S [128, 64])
//     size_t m,          // x3: positive multiple of 8
//     size_t k,          // x4: inner dim (>= 1)
//     size_t n,          // x5: positive multiple of 8
//     float alpha        // s0: scalar multiplier applied to existing C
// )
// Zero callee-saved SIMD registers touched.
// ============================================================================
wy_func_begin nemo_gdp_wy_atb_8x8
    stp x19, x20, [sp, #-48]!
    stp x21, x22, [sp, #16]
    stp x23, x24, [sp, #32]

    mov x19, x0            // a base
    mov x20, x1            // b base
    lsl x21, x3, #2        // m_bytes = m * 4
    lsl x22, x5, #2        // n_bytes = n * 4
    mov x23, #0            // row_idx

.macro wy_atb_step a0, a1, b0, b1
    fmla v16.4s, \b0\().4s, \a0\().s[0]
    fmla v17.4s, \b1\().4s, \a0\().s[0]
    fmla v18.4s, \b0\().4s, \a0\().s[1]
    fmla v19.4s, \b1\().4s, \a0\().s[1]
    fmla v20.4s, \b0\().4s, \a0\().s[2]
    fmla v21.4s, \b1\().4s, \a0\().s[2]
    fmla v22.4s, \b0\().4s, \a0\().s[3]
    fmla v23.4s, \b1\().4s, \a0\().s[3]
    fmla v24.4s, \b0\().4s, \a1\().s[0]
    fmla v25.4s, \b1\().4s, \a1\().s[0]
    fmla v26.4s, \b0\().4s, \a1\().s[1]
    fmla v27.4s, \b1\().4s, \a1\().s[1]
    fmla v28.4s, \b0\().4s, \a1\().s[2]
    fmla v29.4s, \b1\().4s, \a1\().s[2]
    fmla v30.4s, \b0\().4s, \a1\().s[3]
    fmla v31.4s, \b1\().4s, \a1\().s[3]
.endm

1: // row_loop
    mov x24, #0            // col_idx
2: // col_loop
    madd x8, x23, x22, x2
    add x8, x8, x24, lsl #2
    mov x9, x8

    ldp q16, q17, [x9]
    add x9, x9, x22
    ldp q18, q19, [x9]
    add x9, x9, x22
    ldp q20, q21, [x9]
    add x9, x9, x22
    ldp q22, q23, [x9]
    add x9, x9, x22
    ldp q24, q25, [x9]
    add x9, x9, x22
    ldp q26, q27, [x9]
    add x9, x9, x22
    ldp q28, q29, [x9]
    add x9, x9, x22
    ldp q30, q31, [x9]

    fmul v16.4s, v16.4s, v0.s[0]
    fmul v17.4s, v17.4s, v0.s[0]
    fmul v18.4s, v18.4s, v0.s[0]
    fmul v19.4s, v19.4s, v0.s[0]
    fmul v20.4s, v20.4s, v0.s[0]
    fmul v21.4s, v21.4s, v0.s[0]
    fmul v22.4s, v22.4s, v0.s[0]
    fmul v23.4s, v23.4s, v0.s[0]
    fmul v24.4s, v24.4s, v0.s[0]
    fmul v25.4s, v25.4s, v0.s[0]
    fmul v26.4s, v26.4s, v0.s[0]
    fmul v27.4s, v27.4s, v0.s[0]
    fmul v28.4s, v28.4s, v0.s[0]
    fmul v29.4s, v29.4s, v0.s[0]
    fmul v30.4s, v30.4s, v0.s[0]
    fmul v31.4s, v31.4s, v0.s[0]

    add x10, x19, x23, lsl #2
    add x11, x20, x24, lsl #2
    lsr x12, x4, #1        // k / 2
    cbz x12, 4f

3: // k_loop2 (2 k-steps double-buffered)
    ldp q2, q3, [x10]
    add x10, x10, x21
    ldp q4, q5, [x11]
    add x11, x11, x22
    ldp q6, q7, [x10]
    add x10, x10, x21
    wy_atb_step v2, v3, v4, v5
    ldp q2, q3, [x11]
    add x11, x11, x22
    wy_atb_step v6, v7, v2, v3
    subs x12, x12, #1
    b.ne 3b

4:
    tbz x4, #0, 5f
    ldp q2, q3, [x10]
    ldp q4, q5, [x11]
    wy_atb_step v2, v3, v4, v5

5:
    stp q16, q17, [x8]
    add x8, x8, x22
    stp q18, q19, [x8]
    add x8, x8, x22
    stp q20, q21, [x8]
    add x8, x8, x22
    stp q22, q23, [x8]
    add x8, x8, x22
    stp q24, q25, [x8]
    add x8, x8, x22
    stp q26, q27, [x8]
    add x8, x8, x22
    stp q28, q29, [x8]
    add x8, x8, x22
    stp q30, q31, [x8]

    add x24, x24, #8
    cmp x24, x5
    b.lo 2b

    add x23, x23, #8
    cmp x23, x3
    b.lo 1b

    .purgem wy_atb_step
    ldp x23, x24, [sp, #32]
    ldp x21, x22, [sp, #16]
    ldp x19, x20, [sp], #48
    ret
wy_func_end nemo_gdp_wy_atb_8x8

// ============================================================================
// void nemo_gdp_wy_nt_4x4(
//     const float* a,    // x0: [m_a, k] row-major
//     const float* b,    // x1: [m_b, k] row-major
//     float* c,          // x2: [m_a, m_b] row-major
//     size_t m_a,        // x3: positive multiple of 4
//     size_t m_b,        // x4: positive multiple of 4
//     size_t k,          // x5: positive multiple of 4
//     size_t tri         // x6: 0 => full, 1 => lower triangle only (col_idx <= row_idx)
// )
// Zero callee-saved SIMD registers touched.
// ============================================================================
wy_func_begin nemo_gdp_wy_nt_4x4
    stp x19, x20, [sp, #-48]!
    stp x21, x22, [sp, #16]
    stp x23, x24, [sp, #32]

    mov x19, x1            // b base
    lsl x20, x5, #2        // k_bytes = k * 4
    lsl x21, x4, #2        // ldc_bytes = m_b * 4
    mov x22, #0            // row_idx
    mov x24, x0            // a_row_base

1: // row_loop
    mov x23, #0            // col_idx
2: // col_loop
    cbz x6, 3f
    cmp x23, x22
    b.hi 5f
3:
    mov x7, x24
    add x9,  x7, x20
    add x10, x9, x20
    add x11, x10, x20

    madd x12, x23, x20, x19
    add x13, x12, x20
    add x14, x13, x20
    add x15, x14, x20

    lsr x16, x5, #2        // k / 4

    movi v16.4s, #0
    movi v17.4s, #0
    movi v18.4s, #0
    movi v19.4s, #0
    movi v20.4s, #0
    movi v21.4s, #0
    movi v22.4s, #0
    movi v23.4s, #0
    movi v24.4s, #0
    movi v25.4s, #0
    movi v26.4s, #0
    movi v27.4s, #0
    movi v28.4s, #0
    movi v29.4s, #0
    movi v30.4s, #0
    movi v31.4s, #0

4: // k_loop
    ldr q0, [x7],  #16
    ldr q1, [x9],  #16
    ldr q2, [x10], #16
    ldr q3, [x11], #16
    ldr q4, [x12], #16
    ldr q5, [x13], #16
    ldr q6, [x14], #16
    ldr q7, [x15], #16

    fmla v16.4s, v0.4s, v4.4s
    fmla v17.4s, v0.4s, v5.4s
    fmla v18.4s, v0.4s, v6.4s
    fmla v19.4s, v0.4s, v7.4s

    fmla v20.4s, v1.4s, v4.4s
    fmla v21.4s, v1.4s, v5.4s
    fmla v22.4s, v1.4s, v6.4s
    fmla v23.4s, v1.4s, v7.4s

    fmla v24.4s, v2.4s, v4.4s
    fmla v25.4s, v2.4s, v5.4s
    fmla v26.4s, v2.4s, v6.4s
    fmla v27.4s, v2.4s, v7.4s

    fmla v28.4s, v3.4s, v4.4s
    fmla v29.4s, v3.4s, v5.4s
    fmla v30.4s, v3.4s, v6.4s
    fmla v31.4s, v3.4s, v7.4s

    subs x16, x16, #1
    b.ne 4b

    madd x8, x22, x21, x2
    add x8, x8, x23, lsl #2

    faddp v0.4s, v16.4s, v17.4s
    faddp v1.4s, v18.4s, v19.4s
    faddp v2.4s, v0.4s,  v1.4s
    str q2, [x8]
    add x8, x8, x21

    faddp v0.4s, v20.4s, v21.4s
    faddp v1.4s, v22.4s, v23.4s
    faddp v2.4s, v0.4s,  v1.4s
    str q2, [x8]
    add x8, x8, x21

    faddp v0.4s, v24.4s, v25.4s
    faddp v1.4s, v26.4s, v27.4s
    faddp v2.4s, v0.4s,  v1.4s
    str q2, [x8]
    add x8, x8, x21

    faddp v0.4s, v28.4s, v29.4s
    faddp v1.4s, v30.4s, v31.4s
    faddp v2.4s, v0.4s,  v1.4s
    str q2, [x8]

    add x23, x23, #4
    cmp x23, x4
    b.lo 2b

5:
    add x24, x24, x20, lsl #2
    add x22, x22, #4
    cmp x22, x3
    b.lo 1b

    ldp x23, x24, [sp, #32]
    ldp x21, x22, [sp, #16]
    ldp x19, x20, [sp], #48
    ret
wy_func_end nemo_gdp_wy_nt_4x4

// ============================================================================
// void nemo_gdp_wy_solve64(
//     const float* a,    // x0: [m, m] strictly lower-triangular
//     const float* rhs,  // x1: [m, 64] right-hand side B * (V - G_col * K * S_0)
//     float* d,          // x2: [m, 64] output (may alias rhs for in-place solve)
//     size_t m           // x3: number of rows (>= 1)
// )
// Solves (I + A) D = rhs in 4 x 16 tiles, then whole-row tails.
// Zero callee-saved SIMD registers touched.
// ============================================================================
wy_func_begin nemo_gdp_wy_solve64
    lsl x4, x3, #2         // lda_bytes = m * 4
    mov x5, #0             // s = 0
    mov x6, x0             // a_row = a + s * lda_bytes
    mov x7, x1             // rhs_row = rhs + s * 256
    mov x8, x2             // d_row = d + s * 256

// Four independent rows share each preceding D strip. Handle the six
// dependencies inside the tile directly, in ascending column order.
.macro wy_update a,b,c,d,u,v,w,z,coef
    fmls \a\().4s, \u\().4s, \coef
    fmls \b\().4s, \v\().4s, \coef
    fmls \c\().4s, \w\().4s, \coef
    fmls \d\().4s, \z\().4s, \coef
.endm
6:
    sub x9, x3, x5
    cmp x9, #4
    b.lo 1f
    mov x12, #0
7:
    add x9, x7, x12
    ldp q16, q17, [x9]
    ldp q18, q19, [x9, #32]
    ldp q20, q21, [x9, #256]
    ldp q22, q23, [x9, #288]
    ldp q24, q25, [x9, #512]
    ldp q26, q27, [x9, #544]
    ldp q28, q29, [x9, #768]
    ldp q30, q31, [x9, #800]
    mov x9, x6
    add x13, x9, x4
    add x14, x13, x4
    add x15, x14, x4
    add x11, x2, x12
    mov x10, x5
    cbz x10, 9f
8:
    ldp q0, q1, [x11]
    ldp q2, q3, [x11, #32]
    add x11, x11, #256
    ldr s4, [x9], #4
    ldr s5, [x13], #4
    ldr s6, [x14], #4
    ldr s7, [x15], #4
    wy_update v16,v17,v18,v19,v0,v1,v2,v3,v4.s[0]
    wy_update v20,v21,v22,v23,v0,v1,v2,v3,v5.s[0]
    wy_update v24,v25,v26,v27,v0,v1,v2,v3,v6.s[0]
    wy_update v28,v29,v30,v31,v0,v1,v2,v3,v7.s[0]
    subs x10, x10, #1
    b.ne 8b
9:
    ldr s5, [x13]
    ldr d6, [x14]
    ldr d7, [x15]
    ldr s4, [x15, #8]
    wy_update v20,v21,v22,v23,v16,v17,v18,v19,v5.s[0]
    wy_update v24,v25,v26,v27,v16,v17,v18,v19,v6.s[0]
    wy_update v28,v29,v30,v31,v16,v17,v18,v19,v7.s[0]
    stp q16, q17, [x11]
    stp q18, q19, [x11, #32]
    wy_update v24,v25,v26,v27,v20,v21,v22,v23,v6.s[1]
    wy_update v28,v29,v30,v31,v20,v21,v22,v23,v7.s[1]
    stp q20, q21, [x11, #256]
    stp q22, q23, [x11, #288]
    wy_update v28,v29,v30,v31,v24,v25,v26,v27,v4.s[0]
    stp q24, q25, [x11, #512]
    stp q26, q27, [x11, #544]
    stp q28, q29, [x11, #768]
    stp q30, q31, [x11, #800]
    add x12, x12, #64
    cmp x12, #256
    b.lo 7b
    add x6, x6, x4, lsl #2
    add x7, x7, #1024
    add x8, x8, #1024
    add x5, x5, #4
    cmp x5, x3
    b.lo 6b
    ret
    .purgem wy_update

.macro wy_sub64 reg
    ldp q0, q1, [x11], #32
    fmls v16.4s, v0.4s, \reg
    fmls v17.4s, v1.4s, \reg
    ldp q2, q3, [x11], #32
    fmls v18.4s, v2.4s, \reg
    fmls v19.4s, v3.4s, \reg
    ldp q0, q1, [x11], #32
    fmls v20.4s, v0.4s, \reg
    fmls v21.4s, v1.4s, \reg
    ldp q2, q3, [x11], #32
    fmls v22.4s, v2.4s, \reg
    fmls v23.4s, v3.4s, \reg
    ldp q0, q1, [x11], #32
    fmls v24.4s, v0.4s, \reg
    fmls v25.4s, v1.4s, \reg
    ldp q2, q3, [x11], #32
    fmls v26.4s, v2.4s, \reg
    fmls v27.4s, v3.4s, \reg
    ldp q0, q1, [x11], #32
    fmls v28.4s, v0.4s, \reg
    fmls v29.4s, v1.4s, \reg
    ldp q2, q3, [x11], #32
    fmls v30.4s, v2.4s, \reg
    fmls v31.4s, v3.4s, \reg
.endm

1: // row_loop
    ldp q16, q17, [x7], #32
    ldp q18, q19, [x7], #32
    ldp q20, q21, [x7], #32
    ldp q22, q23, [x7], #32
    ldp q24, q25, [x7], #32
    ldp q26, q27, [x7], #32
    ldp q28, q29, [x7], #32
    ldp q30, q31, [x7], #32

    mov x9, x6             // a_ptr = a_row
    mov x11, x2            // d_r = d
    lsr x10, x5, #2        // s / 4
    cbz x10, 3f

2: // r_loop4
    ldr q4, [x9], #16
    wy_sub64 v4.s[0]
    wy_sub64 v4.s[1]
    wy_sub64 v4.s[2]
    wy_sub64 v4.s[3]
    subs x10, x10, #1
    b.ne 2b

3: // tail (s % 4)
    and x10, x5, #3
    cbz x10, 5f
4:
    ldr s4, [x9], #4
    wy_sub64 v4.s[0]
    subs x10, x10, #1
    b.ne 4b

5:
    stp q16, q17, [x8], #32
    stp q18, q19, [x8], #32
    stp q20, q21, [x8], #32
    stp q22, q23, [x8], #32
    stp q24, q25, [x8], #32
    stp q26, q27, [x8], #32
    stp q28, q29, [x8], #32
    stp q30, q31, [x8], #32

    add x6, x6, x4
    add x5, x5, #1
    cmp x5, x3
    b.lo 1b

    .purgem wy_sub64
    ret
wy_func_end nemo_gdp_wy_solve64

.ifndef OXE_DARWIN
.section .note.GNU-stack,"",%progbits
.endif
