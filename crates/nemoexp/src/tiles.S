#include "../../kernels-sys/csrc/oxe_asm_macros.h"

// Four output rows per tile. x0 = weights, x1 = Q8 peaks, x2 = input
// pointers, x3 = positive block count, x4 = row-major f32 output.
// Caller has checked FEAT_DotProd. No callee-saved registers are used.
.text
.arch armv8.2-a+dotprod

.macro accumulate ptr, sum
    ldp q25, q26, [\ptr]
    ldr s27, [\ptr, #32]
    add \ptr, \ptr, #36
    fmul v27.4s, v24.4s, v27.s[0]
    movi v30.4s, #0
    sdot v30.4s, v16.16b, v25.4b[0]
    sdot v30.4s, v17.16b, v25.4b[1]
    sdot v30.4s, v18.16b, v25.4b[2]
    sdot v30.4s, v19.16b, v25.4b[3]
    // v25 is dead after its last dot. v28/v29 hold persistent
    // high-bit masks in the Q5 single-token caller.
    movi v25.4s, #0
    sdot v25.4s, v20.16b, v26.4b[0]
    sdot v25.4s, v21.16b, v26.4b[1]
    sdot v25.4s, v22.16b, v26.4b[2]
    sdot v25.4s, v23.16b, v26.4b[3]
    add v30.4s, v30.4s, v25.4s
    scvtf v30.4s, v30.4s
    // Two rounding points per block. FMLA would change logits.
    fmul v30.4s, v30.4s, v27.4s
    fadd \sum\().4s, \sum\().4s, v30.4s
.endm

.macro q8_tile width
.p2align 5
OXE_FUNC_BEGIN(nemo_q8_\width)
#ifdef __ELF__
.hidden nemo_q8_\width
#endif
OXE_SYM(nemo_q8_\width):
    ldr x6, [x2]
    movi v0.4s, #0
.if \width >= 2
    ldr x7, [x2, #8]
    movi v1.4s, #0
.endif
.if \width == 3
    ldr x8, [x2, #16]
    movi v2.4s, #0
.elseif \width >= 4
    ldp x8, x9, [x2, #16]
    movi v2.4s, #0
    movi v3.4s, #0
.endif
.if \width >= 5
    ldr x10, [x2, #32]
    movi v4.4s, #0
.endif
.if \width >= 6
    ldr x11, [x2, #40]
    movi v5.4s, #0
.endif
.if \width >= 7
    ldr x12, [x2, #48]
    movi v6.4s, #0
.endif
.if \width >= 8
    ldr x13, [x2, #56]
    movi v7.4s, #0
.endif
    // Exact 0-ULP replacement for fdiv by 127.0f across all 65,282 finite+inf BF16 values.
    movz x5, #0x0408
    movk x5, #0x8102, lsl #16
    movk x5, #0x2040, lsl #32
    movk x5, #0x3f80, lsl #48
    dup v31.2d, x5
1:
.if \width >= 2
    prfm pldl1strm, [x0, #1024]
.endif
    // Reconstruct four scale table entries directly from BF16 peaks.
    ldr d24, [x1], #8
    shll v24.4s, v24.4h, #16
    fcvtl v28.2d, v24.2s
    fcvtl2 v29.2d, v24.4s
    fmul v28.2d, v28.2d, v31.2d
    fmul v29.2d, v29.2d, v31.2d
    fcvtn v24.2s, v28.2d
    fcvtn2 v24.4s, v29.2d
.if \width >= 2
    ldnp q16, q17, [x0]
    ldnp q18, q19, [x0, #32]
    prfm pldl1strm, [x0, #1088]
    ldnp q20, q21, [x0, #64]
    ldnp q22, q23, [x0, #96]
.else
    ldp q16, q17, [x0]
    ldp q18, q19, [x0, #32]
    ldp q20, q21, [x0, #64]
    ldp q22, q23, [x0, #96]
.endif
    add x0, x0, #128
    accumulate x6, v0
.if \width >= 2
    accumulate x7, v1
.endif
.if \width >= 3
    accumulate x8, v2
.endif
.if \width >= 4
    accumulate x9, v3
.endif
.if \width >= 5
    accumulate x10, v4
.endif
.if \width >= 6
    accumulate x11, v5
.endif
.if \width >= 7
    accumulate x12, v6
.endif
.if \width >= 8
    accumulate x13, v7
.endif
    subs x3, x3, #1
    b.ne 1b
.if \width == 1
    str q0, [x4]
.elseif \width == 2
    st2 {v0.4s - v1.4s}, [x4]
.elseif \width == 3
    st3 {v0.4s - v2.4s}, [x4]
.elseif \width == 4
    st4 {v0.4s - v3.4s}, [x4]
.else
.irp lane, 0, 1, 2, 3
    st4 {v0.s - v3.s}[\lane], [x4], #16
.if \width == 5
    st1 {v4.s}[\lane], [x4], #4
.elseif \width == 6
    st2 {v4.s - v5.s}[\lane], [x4], #8
.elseif \width == 7
    st3 {v4.s - v6.s}[\lane], [x4], #12
.else
    st4 {v4.s - v7.s}[\lane], [x4], #16
.endif
.endr
.endif
    ret
OXE_FUNC_END(nemo_q8_\width)
.endm

q8_tile 1
q8_tile 2
q8_tile 3
q8_tile 4
q8_tile 5
q8_tile 6
q8_tile 7
q8_tile 8

// Expand the sign bit for each nibble into the upper four bits.
.p2align 5
OXE_FUNC_BEGIN(nemo_q5_1)
#ifdef __ELF__
.hidden nemo_q5_1
#endif
OXE_SYM(nemo_q5_1):
    ldr x6, [x2, #0]
    movi v0.4s, #0
    movi v31.16b, #15
    movi v4.16b, #1
    movi v5.16b, #2
    movi v6.16b, #4
    movi v7.16b, #8
    movi v28.16b, #16
    movi v29.16b, #32
    movi v2.16b, #64
1:
    ldr d24, [x0], #8
    ldr q25, [x0], #16
    fcvtl v24.4s, v24.4h
    ldp q16, q17, [x0], #32
    ldp q18, q19, [x0], #32
    // SRI inserts the high nibble into its sign mask before BIF overwrites the source.
    cmtst v26.16b, v25.16b, v4.16b
    cmtst v20.16b, v25.16b, v28.16b
    sri v20.16b, v16.16b, #4
    bif v16.16b, v26.16b, v31.16b
    cmtst v26.16b, v25.16b, v5.16b
    cmtst v21.16b, v25.16b, v29.16b
    sri v21.16b, v17.16b, #4
    bif v17.16b, v26.16b, v31.16b
    cmtst v26.16b, v25.16b, v6.16b
    cmtst v22.16b, v25.16b, v2.16b
    sri v22.16b, v18.16b, #4
    bif v18.16b, v26.16b, v31.16b
    cmtst v26.16b, v25.16b, v7.16b
    cmlt v23.16b, v25.16b, #0
    sri v23.16b, v19.16b, #4
    bif v19.16b, v26.16b, v31.16b
    accumulate x6, v0
    subs x3, x3, #1
    b.ne 1b
    str q0, [x4]
    ret
OXE_FUNC_END(nemo_q5_1)
OXE_STACK_NOTE
