#ifdef __APPLE__
#define SYM(x) _##x
#else
#define SYM(x) x
#endif
.arch armv8.2-a+dotprod
.text
// x0 tiles, x1 activation, x2 bias, x3 positive block count, x4 output,
// x5 second activation (B2). Each 72-byte tile contributes four rows.
// Even accumulators start at -8*sum(x), odd at zero. Both partials
// fit i32 (absolute bound 32*8*128 + 16*15*128). Join before SCVTF
// and keep both multiplies and the sequential add separately rounded.

.p2align 4
.globl SYM(nemo_q4_b1)
SYM(nemo_q4_b1):
    movi v0.16b, #15
    movi v1.4s, #0
1:
    ldr d3, [x0], #8
    prfm pldl1strm, [x0, #1024]
    ldnp q16, q17, [x0]
    ldnp q18, q19, [x0, #32]
    add x0, x0, #64
    ldp q4, q5, [x1]
    ldr s28, [x1, #32]
    add x1, x1, #36
    ld1r {v24.4s}, [x2], #4
    movi v25.4s, #0
    shll v3.4s, v3.4h, #16
    and v20.16b, v16.16b, v0.16b
    ushr v16.16b, v16.16b, #4
    sdot v24.4s, v20.16b, v4.4b[0]
    sdot v25.4s, v16.16b, v5.4b[0]
    fmul v28.4s, v3.4s, v28.s[0]
    and v21.16b, v17.16b, v0.16b
    ushr v17.16b, v17.16b, #4
    sdot v24.4s, v21.16b, v4.4b[1]
    sdot v25.4s, v17.16b, v5.4b[1]
    and v22.16b, v18.16b, v0.16b
    ushr v18.16b, v18.16b, #4
    sdot v24.4s, v22.16b, v4.4b[2]
    sdot v25.4s, v18.16b, v5.4b[2]
    and v23.16b, v19.16b, v0.16b
    ushr v19.16b, v19.16b, #4
    sdot v24.4s, v23.16b, v4.4b[3]
    sdot v25.4s, v19.16b, v5.4b[3]
    subs x3, x3, #1
    add v24.4s, v24.4s, v25.4s
    scvtf v24.4s, v24.4s
    fmul v24.4s, v24.4s, v28.4s
    fadd v1.4s, v1.4s, v24.4s
    b.ne 1b
    str q1, [x4]
    ret
.p2align 4
.globl SYM(nemo_q4_b2)
SYM(nemo_q4_b2):
    movi v0.16b, #15
    movi v1.4s, #0
    movi v2.4s, #0
1:
    ldr d3, [x0], #8
    prfm pldl1strm, [x0, #1024]
    ldnp q16, q17, [x0]
    ldnp q18, q19, [x0, #32]
    add x0, x0, #64
    ldp q4, q5, [x1]
    ldr s28, [x1, #32]
    add x1, x1, #36
    ld1r {v24.4s}, [x2], #4
    movi v25.4s, #0
    ldp q6, q7, [x5]
    ldr s29, [x5, #32]
    add x5, x5, #36
    ld1r {v26.4s}, [x2], #4
    movi v27.4s, #0
    shll v3.4s, v3.4h, #16
    and v20.16b, v16.16b, v0.16b
    ushr v16.16b, v16.16b, #4
    sdot v24.4s, v20.16b, v4.4b[0]
    sdot v25.4s, v16.16b, v5.4b[0]
    sdot v26.4s, v20.16b, v6.4b[0]
    sdot v27.4s, v16.16b, v7.4b[0]
    fmul v28.4s, v3.4s, v28.s[0]
    and v21.16b, v17.16b, v0.16b
    ushr v17.16b, v17.16b, #4
    sdot v24.4s, v21.16b, v4.4b[1]
    sdot v25.4s, v17.16b, v5.4b[1]
    sdot v26.4s, v21.16b, v6.4b[1]
    sdot v27.4s, v17.16b, v7.4b[1]
    fmul v29.4s, v3.4s, v29.s[0]
    and v22.16b, v18.16b, v0.16b
    ushr v18.16b, v18.16b, #4
    sdot v24.4s, v22.16b, v4.4b[2]
    sdot v25.4s, v18.16b, v5.4b[2]
    sdot v26.4s, v22.16b, v6.4b[2]
    sdot v27.4s, v18.16b, v7.4b[2]
    and v23.16b, v19.16b, v0.16b
    ushr v19.16b, v19.16b, #4
    sdot v24.4s, v23.16b, v4.4b[3]
    sdot v25.4s, v19.16b, v5.4b[3]
    sdot v26.4s, v23.16b, v6.4b[3]
    sdot v27.4s, v19.16b, v7.4b[3]
    subs x3, x3, #1
    add v24.4s, v24.4s, v25.4s
    scvtf v24.4s, v24.4s
    fmul v24.4s, v24.4s, v28.4s
    fadd v1.4s, v1.4s, v24.4s
    add v26.4s, v26.4s, v27.4s
    scvtf v26.4s, v26.4s
    fmul v26.4s, v26.4s, v29.4s
    fadd v2.4s, v2.4s, v26.4s
    b.ne 1b
    st2 {v1.4s, v2.4s}, [x4]
    ret
#ifndef __APPLE__
.section .note.GNU-stack,"",%progbits
#endif
