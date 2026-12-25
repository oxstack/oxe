#include "../../kernels-sys/csrc/oxe_asm_macros.h"
// Dense Q8_0: x, w, chunks (>0), dx, dw, y, output stride in floats.
// v0..7 hold the 8x4 tile, v16..23 the corresponding signed integer dots.
.text
.macro step
    ldp q24, q25, [x0]
    ldnp q28, q29, [x1]
    add x1, x1, #32
    ldp q26, q27, [x0, #32]
    add x0, x0, #64
    smmla v16.4s, v24.16b, v28.16b
    smmla v17.4s, v24.16b, v29.16b
    smmla v18.4s, v25.16b, v28.16b
    smmla v19.4s, v25.16b, v29.16b
    smmla v20.4s, v26.16b, v28.16b
    smmla v21.4s, v26.16b, v29.16b
    smmla v22.4s, v27.16b, v28.16b
    smmla v23.4s, v27.16b, v29.16b
.endm

.macro fold a, b, i, j, scale, fused
    fmul v30.4s, v\scale\().4s, v28.4s
    fmul v31.4s, v\scale\().4s, v29.4s
    .if \fused
        fmla v\a\().4s, v\i\().4s, v30.4s
        fmla v\b\().4s, v\j\().4s, v31.4s
    .else
        fmul v30.4s, v\i\().4s, v30.4s
        fmul v31.4s, v\j\().4s, v31.4s
        fadd v\a\().4s, v\a\().4s, v30.4s
        fadd v\b\().4s, v\b\().4s, v31.4s
    .endif
.endm

.macro store a, b
    zip1 v16.2d, v\a\().2d, v\b\().2d
    zip2 v17.2d, v\a\().2d, v\b\().2d
    str q16, [x5]
    add x5, x5, x6
    str q17, [x5]
    add x5, x5, x6
.endm

.macro tile name, fused
.p2align 7
#ifdef __ELF__
.hidden \name
#endif
OXE_FUNC_BEGIN(\name)
OXE_SYM(\name):
    lsl x6, x6, #2
    movi v0.4s, #0
    movi v1.4s, #0
    movi v2.4s, #0
    movi v3.4s, #0
    movi v4.4s, #0
    movi v5.4s, #0
    movi v6.4s, #0
    movi v7.4s, #0

1:
    movi v16.4s, #0
    movi v17.4s, #0
    movi v18.4s, #0
    movi v19.4s, #0
    movi v20.4s, #0
    movi v21.4s, #0
    movi v22.4s, #0
    movi v23.4s, #0

    prfm pldl1strm, [x1, #1024]
    prfm pldl1strm, [x1, #1088]
    .rept 4
        step
    .endr
    ldp q30, q31, [x3], #32
    ldr q28, [x4], #16
    scvtf v16.4s, v16.4s
    scvtf v17.4s, v17.4s
    scvtf v18.4s, v18.4s
    scvtf v19.4s, v19.4s
    scvtf v20.4s, v20.4s
    scvtf v21.4s, v21.4s
    scvtf v22.4s, v22.4s
    scvtf v23.4s, v23.4s

    zip1 v24.4s, v30.4s, v30.4s
    zip2 v25.4s, v30.4s, v30.4s
    zip1 v26.4s, v31.4s, v31.4s
    zip2 v27.4s, v31.4s, v31.4s
    dup v29.2d, v28.d[1]
    dup v28.2d, v28.d[0]
    fold 0, 1, 16, 17, 24, \fused
    fold 2, 3, 18, 19, 25, \fused
    fold 4, 5, 20, 21, 26, \fused
    fold 6, 7, 22, 23, 27, \fused
    subs x2, x2, #1
    b.ne 1b
    store 0, 1
    store 2, 3
    store 4, 5
    store 6, 7
    ret
OXE_FUNC_END(\name)
.endm
tile pf_dense_q8, 0
tile pf_dense_q8_fma, 1

// Q6_K: blocks, count (>0), codes, scales, d. Both scale strides are 4.
// Move the two high bits into bits 7:6, insert four low bits, shift
// unsigned and subtract 32. Two independent halves per 210-byte block.
.macro half lo, hi, out
    ldp q0, q1, [x0, #\lo]
    ldp q2, q3, [x0, #(\lo+32)]
    ldp q4, q5, [x0, #\hi]
    shl v6.16b, v0.16b, #4
    shl v7.16b, v1.16b, #4
    shl v16.16b, v4.16b, #6
    shl v17.16b, v5.16b, #6
    shl v18.16b, v4.16b, #4
    shl v19.16b, v5.16b, #4
    shl v20.16b, v4.16b, #2
    shl v21.16b, v5.16b, #2
    sri v16.16b, v6.16b, #2
    sri v17.16b, v7.16b, #2
    shl v6.16b, v2.16b, #4
    shl v7.16b, v3.16b, #4
    sri v20.16b, v0.16b, #2
    sri v21.16b, v1.16b, #2
    sri v18.16b, v6.16b, #2
    sri v19.16b, v7.16b, #2
    sri v4.16b, v2.16b, #2
    sri v5.16b, v3.16b, #2
    ushr v16.16b, v16.16b, #2
    sub v16.16b, v16.16b, v31.16b
    ushr v17.16b, v17.16b, #2
    sub v17.16b, v17.16b, v31.16b
    ushr v18.16b, v18.16b, #2
    sub v18.16b, v18.16b, v31.16b
    ushr v19.16b, v19.16b, #2
    sub v19.16b, v19.16b, v31.16b
    ushr v20.16b, v20.16b, #2
    sub v20.16b, v20.16b, v31.16b
    ushr v21.16b, v21.16b, #2
    sub v21.16b, v21.16b, v31.16b
    ushr v4.16b, v4.16b, #2
    sub v4.16b, v4.16b, v31.16b
    ushr v5.16b, v5.16b, #2
    sub v5.16b, v5.16b, v31.16b

    stp q16, q17, [x2, #\out]
    stp q18, q19, [x2, #(\out+32)]
    stp q20, q21, [x2, #(\out+64)]
    stp q4, q5, [x2, #(\out+96)]
.endm
.p2align 7
#ifdef __ELF__
.hidden pf_dense_q6
#endif
OXE_FUNC_BEGIN(pf_dense_q6)
OXE_SYM(pf_dense_q6):
    mov x5, #8
    movi v31.16b, #32
1:
    prfm pldl1strm, [x0, #1680]
    prfm pldl1strm, [x0, #1808]
    ldr h24, [x0, #208]
    ldr q25, [x0, #192]
    fcvt s24, h24
    sxtl v26.8h, v25.8b
    sxtl2 v27.8h, v25.16b
    half 0, 128, 0
    str s24, [x4], #16
    .irp i,26,27
        .irp lane,0,1,2,3,4,5,6,7
            st1 {v\i\().h}[\lane], [x3], x5
        .endr
    .endr
    half 64, 160, 128
    add x0, x0, #210
    add x2, x2, #256
    subs x1, x1, #1
    b.ne 1b
    ret
OXE_FUNC_END(pf_dense_q6)
OXE_STACK_NOTE
