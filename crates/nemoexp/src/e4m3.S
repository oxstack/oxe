#include "../../kernels-sys/csrc/oxe_asm_macros.h"

// E4M3FN is exactly representable in binary16. For normal values
// add the bias difference (8 << 3) before shifting left seven bits.
// TBX replaces magnitudes 127 and 0..7 (indices 0..8) with NaN and
// multiples of 1/512. Indices 9..15 hold ordinary normals 8..14.
.text
.p2align 4
1:
    .byte 0,0,0,0,0,0,0,0,0,0,128,0,128,0,128,0
    .byte 126,0,24,28,30,32,33,34,35,36,36,37,37,38,38,39

.macro expand raw, lanes
    and v0.16b, \raw, v24.16b
    add v1.16b, v0.16b, v25.16b
    and v1.16b, v1.16b, v24.16b
    add v2.16b, v0.16b, v26.16b
    shl v3.16b, v0.16b, #7
    ushr v2.16b, v2.16b, #1
    tbx v3.16b, {v28.16b}, v1.16b
    tbx v2.16b, {v29.16b}, v1.16b
    bif v2.16b, \raw, v24.16b
    zip1 v4.16b, v3.16b, v2.16b
    zip2 v5.16b, v3.16b, v2.16b
    fcvtl v16.4s, v4.4h
    fcvtl2 v17.4s, v4.8h
    fcvtl v18.4s, v5.4h
    fcvtl2 v19.4s, v5.8h
    fmul v16.4s, v16.4s, v27.s[0]
    fmul v17.4s, v17.4s, v27.s[0]
    fmul v18.4s, v18.4s, v27.s[0]
    fmul v19.4s, v19.4s, v27.s[0]
.if \lanes
    ldp q20, q21, [x2], #32
    ldp q22, q23, [x2], #32
    fmul v16.4s, v16.4s, v20.4s
    fmul v17.4s, v17.4s, v21.4s
    fmul v18.4s, v18.4s, v22.4s
    fmul v19.4s, v19.4s, v23.4s
    fadd v30.4s, v30.4s, v16.4s
.if \lanes == 8
    fadd v31.4s, v31.4s, v17.4s
    fadd v30.4s, v30.4s, v18.4s
    fadd v31.4s, v31.4s, v19.4s
.else
    fadd v30.4s, v30.4s, v17.4s
    fadd v30.4s, v30.4s, v18.4s
    fadd v30.4s, v30.4s, v19.4s
.endif
.else
    stp q16, q17, [x2], #32
    stp q18, q19, [x2], #32
.endif
.endm

// The standalone GEMV has a four-lane pairwise reduction.
// Matrix::native_dot instead reduces eight lanes in sequence.
.macro blocks lanes
.if \lanes
    movi v30.4s, #0
    movi v31.4s, #0
.endif
    adr x4, 1b
    ldp q28, q29, [x4]
    movi v24.16b, #127
    movi v25.16b, #1
    movi v26.16b, #64
    mov w6, #0x00400000
    mov w7, #0x7fc00000
2:
    ldrb w4, [x1], #1
    prfm pldl1strm, [x0, #1024]
    ldnp q6, q7, [x0]
    add x0, x0, #32
    lsl w5, w4, #23
    cmp w4, #0
    csel w5, w6, w5, eq
    cmp w4, #255
    csel w5, w7, w5, eq
    fmov s27, w5
    expand v6.16b, \lanes
    expand v7.16b, \lanes
    subs x3, x3, #1
    b.ne 2b

.endm

OXE_FUNC_BEGIN(nemo_expand_e4m3)
OXE_SYM(nemo_expand_e4m3):
    blocks 0
    ret
OXE_FUNC_END(nemo_expand_e4m3)

.p2align 4
OXE_FUNC_BEGIN(nemo_gemv_e4m3)
OXE_SYM(nemo_gemv_e4m3):
    blocks 4
    faddp v0.4s, v30.4s, v30.4s
    faddp s0, v0.2s
    ret
OXE_FUNC_END(nemo_gemv_e4m3)

.p2align 4
OXE_FUNC_BEGIN(nemo_native_e4m3)
OXE_SYM(nemo_native_e4m3):
    blocks 8
    mov s2, v30.s[1]
    mov s3, v30.s[2]
    mov s4, v30.s[3]
    mov s5, v31.s[1]
    mov s6, v31.s[2]
    mov s7, v31.s[3]
    fadd s0, s30, s2
    fadd s0, s0, s3
    fadd s0, s0, s4
    fadd s0, s0, s31
    fadd s0, s0, s5
    fadd s0, s0, s6
    fadd s0, s0, s7
    ret
OXE_FUNC_END(nemo_native_e4m3)
OXE_STACK_NOTE
