// Baseline NEON. All lengths are positive multiples of 16.
#ifdef __APPLE__
#define SYM(x) _##x
#else
#define SYM(x) x
#endif
.text
.macro entry name
.p2align 5
.globl \name
#ifndef __APPLE__
.type \name, %function
#endif
\name:
.endm
.macro finish name
    ret
#ifndef __APPLE__
.size \name, .-\name
#endif
.endm

// Track the largest absolute half encoding, including NaNs.
.macro check a,b
    shl v6.8h, \a\().8h, #1
    shl v7.8h, \b\().8h, #1
    umax v31.8h, v31.8h, v6.8h
    umax v31.8h, v31.8h, v7.8h
.endm
.macro finite
    umaxv h31, v31.8h
    umov w0, v31.h[0]
    mov w9, #0xf800
    cmp w0, w9
    cset w0, lo
.endm
.macro narrow ptr,a,b
    prfm pldl1strm, [\ptr, #256]
    ldp q0, q1, [\ptr], #32
    ldp q2, q3, [\ptr], #32
    fcvtn \a\().4h, v0.4s
    fcvtn2 \a\().8h, v1.4s
    fcvtn \b\().4h, v2.4s
    fcvtn2 \b\().8h, v3.4s
    check \a,\b
.endm
entry SYM(oxe_half_row)
    movi v31.8h, #0
1:
    narrow x0,v4,v5
    stp q4, q5, [x1], #32
    subs x2, x2, #16
    b.ne 1b
    finite
finish SYM(oxe_half_row)

// Two gathered rows, interleaved in 32-column HMX tiles. Null means padding.
entry SYM(oxe_half_pair)
    movi v31.8h, #0
    movi v16.8h, #0
    movi v17.8h, #0
    movi v18.8h, #0
    movi v19.8h, #0
1:
    mov x4, x2
    mov w5, #2
2:
    cbz x0, 3f
    narrow x0,v16,v17
    cbz x1, 3f
    narrow x1,v18,v19
3:
    zip1 v0.8h, v16.8h, v18.8h
    zip2 v1.8h, v16.8h, v18.8h
    zip1 v2.8h, v17.8h, v19.8h
    zip2 v3.8h, v17.8h, v19.8h
    stp q0, q1, [x4], #32
    stp q2, q3, [x4], #32
    subs w5, w5, #1
    b.ne 2b
    add x2, x2, #2048
    subs x3, x3, #1
    b.ne 1b
    finite
finish SYM(oxe_half_pair)

// Read exactly one interleaved pair per tile. Multiplication rounds before addition.
.macro weighted odd,init
1:
    mov x7, x0
    add x0, x0, x5
    prfm pldl1strm, [x0]
    prfm pldl1strm, [x0, #64]
    mov w6, #2
2:
    ldp q1, q2, [x7], #32
    ldp q3, q4, [x7], #32
    .if \odd
    uzp2 v16.8h, v1.8h, v2.8h
    uzp2 v17.8h, v3.8h, v4.8h
    .else
    uzp1 v16.8h, v1.8h, v2.8h
    uzp1 v17.8h, v3.8h, v4.8h
    .endif
    fcvtl v1.4s, v16.4h
    fcvtl2 v2.4s, v16.8h
    fcvtl v3.4s, v17.4h
    fcvtl2 v4.4s, v17.8h
    check v16,v17
    .if !\init
    ldp q18, q19, [x1]
    ldp q20, q21, [x1, #32]
    .endif
    fmul v1.4s, v1.4s, v0.s[0]
    fmul v2.4s, v2.4s, v0.s[0]
    fmul v3.4s, v3.4s, v0.s[0]
    fmul v4.4s, v4.4s, v0.s[0]
    .if !\init
    fadd v1.4s, v18.4s, v1.4s
    fadd v2.4s, v19.4s, v2.4s
    fadd v3.4s, v20.4s, v3.4s
    fadd v4.4s, v21.4s, v4.4s
    .endif
    stp q1, q2, [x1], #32
    stp q3, q4, [x1], #32
    subs w6, w6, #1
    b.ne 2b
    subs x2, x2, #1
    b.ne 1b
    b 9f
.endm
// x5 is the byte stride between successive K tiles.
entry SYM(oxe_weighted)
    movi v31.8h, #0
    cbnz x3, 5f
    cbnz x4, 4f
    weighted 0,0
4:
    weighted 0,1
5:
    cbnz x4, 6f
    weighted 1,0
6:
    weighted 1,1
9:
    finite
finish SYM(oxe_weighted)

// CPU experts share the same two-rounding contract as HMX rows.
entry SYM(oxe_weighted_f32)
1:
    prfm pldl1strm, [x0, #256]
    ldp q1, q2, [x0], #32
    ldp q3, q4, [x0], #32
    fmul v1.4s, v1.4s, v0.s[0]
    fmul v2.4s, v2.4s, v0.s[0]
    fmul v3.4s, v3.4s, v0.s[0]
    fmul v4.4s, v4.4s, v0.s[0]
    cbnz x3, 2f
    ldp q16, q17, [x1]
    ldp q18, q19, [x1, #32]
    fadd v1.4s, v16.4s, v1.4s
    fadd v2.4s, v17.4s, v2.4s
    fadd v3.4s, v18.4s, v3.4s
    fadd v4.4s, v19.4s, v4.4s
2:
    stp q1, q2, [x1], #32
    stp q3, q4, [x1], #32
    subs x2, x2, #16
    b.ne 1b
finish SYM(oxe_weighted_f32)

entry SYM(oxe_stage)
1:
    prfm pldl1strm, [x0, #512]
    ldp q0, q1, [x0], #32
    ldp q2, q3, [x0], #32
    stp q0, q1, [x1], #32
    stp q2, q3, [x1], #32
    subs x2, x2, #64
    b.ne 1b
finish SYM(oxe_stage)

// Four outputs exhaust 16 vector accumulators with GGML's reduction.
// Reuse one weight row across four prompts, or one prompt across four experts.
.macro weights ptr,bf
    prfm pldl1strm, [\ptr, #256]
    .if \bf
    ldp q4, q5, [\ptr], #32
    shll2 v7.4s, v5.8h, #16
    shll v6.4s, v5.4h, #16
    shll2 v5.4s, v4.8h, #16
    shll v4.4s, v4.4h, #16
    .else
    ldp q4, q5, [\ptr], #32
    ldp q6, q7, [\ptr], #32
    .endif
.endm
.macro acts ptr
    prfm pldl1strm, [\ptr, #256]
    ldp q0, q1, [\ptr], #32
    ldp q2, q3, [\ptr], #32
.endm
.macro dot4 a,b,c,d
    fmla \a\().4s, v4.4s, v0.4s
    fmla \b\().4s, v5.4s, v1.4s
    fmla \c\().4s, v6.4s, v2.4s
    fmla \d\().4s, v7.4s, v3.4s
.endm
.macro fold a,b,c,d
    fadd \a\().4s, \a\().4s, \c\().4s
    fadd \b\().4s, \b\().4s, \d\().4s
    fadd \a\().4s, \a\().4s, \b\().4s
.endm
.macro router name,bf,many
entry \name
    .if \many
    // Four tokens by up to eight experts. Finish one expert at a time
    // to avoid spilling partial sums. x0 advances to the next weight row.
    mov x9, x1
    mov x10, x2
    mov x11, x5
    lsl x4, x4, #2
3:
    mov x1, x9
    mov x2, x10
    add x5, x1, x2, lsl #2
    add x6, x5, x2, lsl #2
    add x7, x6, x2, lsl #2
    .else
    .if \bf
    lsl x4, x2, #1
    .else
    lsl x4, x2, #2
    .endif
    add x5, x0, x4
    add x6, x5, x4
    add x7, x6, x4
    .endif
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
1:
    weights x0,\bf
    acts x1
    dot4 v16,v17,v18,v19
    .if \many
    acts x5
    .else
    weights x5,\bf
    .endif
    dot4 v20,v21,v22,v23
    .if \many
    acts x6
    .else
    weights x6,\bf
    .endif
    dot4 v24,v25,v26,v27
    .if \many
    acts x7
    .else
    weights x7,\bf
    .endif
    dot4 v28,v29,v30,v31
    subs x2, x2, #16
    b.ne 1b
    fold v16,v17,v18,v19
    fold v20,v21,v22,v23
    fold v24,v25,v26,v27
    fold v28,v29,v30,v31
    faddp v0.4s, v16.4s, v20.4s
    faddp v1.4s, v24.4s, v28.4s
    faddp v0.4s, v0.4s, v1.4s
    .if \many
    mov x12, x3
    st1 {v0.s}[0], [x12], x4
    st1 {v0.s}[1], [x12], x4
    st1 {v0.s}[2], [x12], x4
    st1 {v0.s}[3], [x12]
    add x3, x3, #4
    subs x11, x11, #1
    b.ne 3b
    .else
    str q0, [x3]
    .endif
finish \name
.endm
router SYM(oxe_bf48),1,1
router SYM(oxe_bf14),1,0
router SYM(oxe_fp48),0,1
router SYM(oxe_fp14),0,0
#ifndef __APPLE__
.section .note.GNU-stack,"",%progbits
#endif
