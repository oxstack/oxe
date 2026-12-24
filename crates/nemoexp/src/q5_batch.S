#include "../../kernels-sys/csrc/oxe_asm_macros.h"
// Same ABI as nemo_q5_1. Expand each 88-byte tile once for all
// tokens. Hold the sign masks across K, saving d8..d14 in unused
// caller-saved GPRs. Integer partials are bounded by 32 * 16 * 128.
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
    movi v28.4s, #0
    sdot v28.4s, v20.16b, v26.4b[0]
    sdot v28.4s, v21.16b, v26.4b[1]
    sdot v28.4s, v22.16b, v26.4b[2]
    sdot v28.4s, v23.16b, v26.4b[3]
    add v30.4s, v30.4s, v28.4s
    scvtf v30.4s, v30.4s
    // Two rounding points per block. FMLA would change logits.
    fmul v30.4s, v30.4s, v27.4s
    fadd \sum\().4s, \sum\().4s, v30.4s
.endm


.macro tile width
    ldp x6, x7, [x2]
    ldp x8, x9, [x2, #16]
    movi v0.4s, #0
    movi v1.4s, #0
    movi v2.4s, #0
    movi v3.4s, #0
.if \width == 8
    ldp x10, x11, [x2, #32]
    ldp x12, x13, [x2, #48]
    movi v4.4s, #0
    movi v5.4s, #0
    movi v6.4s, #0
    movi v7.4s, #0
.endif
    movi v31.16b, #15
    fmov x1, d8
    movi v8.16b, #1
    fmov x2, d9
    movi v9.16b, #2
    fmov x5, d10
    movi v10.16b, #4
    fmov x14, d11
    movi v11.16b, #8
    fmov x15, d12
    movi v12.16b, #16
    fmov x16, d13
    movi v13.16b, #32
    fmov x17, d14
    movi v14.16b, #64
1:
    ldr d24, [x0], #8
    ldr q25, [x0], #16
    fcvtl v24.4s, v24.4h
    prfm pldl1strm, [x0, #1024]
    ldnp q16, q17, [x0]
    ldnp q18, q19, [x0, #32]
    add x0, x0, #64
    // SRI inserts the high nibble into its sign mask before BIF overwrites the source.
    cmtst v26.16b, v25.16b, v8.16b
    cmtst v20.16b, v25.16b, v12.16b
    sri v20.16b, v16.16b, #4
    bif v16.16b, v26.16b, v31.16b
    cmtst v26.16b, v25.16b, v9.16b
    cmtst v21.16b, v25.16b, v13.16b
    sri v21.16b, v17.16b, #4
    bif v17.16b, v26.16b, v31.16b
    cmtst v26.16b, v25.16b, v10.16b
    cmtst v22.16b, v25.16b, v14.16b
    sri v22.16b, v18.16b, #4
    bif v18.16b, v26.16b, v31.16b
    cmtst v26.16b, v25.16b, v11.16b
    cmlt v23.16b, v25.16b, #0
    sri v23.16b, v19.16b, #4
    bif v19.16b, v26.16b, v31.16b
    accumulate x6, v0
    accumulate x7, v1
    accumulate x8, v2
    accumulate x9, v3
.if \width == 8
    accumulate x10, v4
    accumulate x11, v5
    accumulate x12, v6
    accumulate x13, v7
.endif
    subs x3, x3, #1
    b.ne 1b
.if \width == 4
    st4 {v0.4s - v3.4s}, [x4]
.else
.irp lane, 0, 1, 2, 3
    st4 {v0.s - v3.s}[\lane], [x4], #16
    st4 {v4.s - v7.s}[\lane], [x4], #16
.endr
.endif
    fmov d8, x1
    fmov d9, x2
    fmov d10, x5
    fmov d11, x14
    fmov d12, x15
    fmov d13, x16
    fmov d14, x17
    ret
.endm

.p2align 5
OXE_FUNC_BEGIN(nemo_q5_4)
OXE_SYM(nemo_q5_4):
    tile 4
OXE_FUNC_END(nemo_q5_4)

.p2align 5
OXE_FUNC_BEGIN(nemo_q5_8)
OXE_SYM(nemo_q5_8):
    tile 8
OXE_FUNC_END(nemo_q5_8)
OXE_STACK_NOTE
