#include "../../kernels-sys/csrc/oxe_asm_macros.h"
// Fused 8x4 expert tile. x0..6 = X, W, scales, chunks, dx, dw, Y.
// Keep v0..7 across all chunks. v8..15 accumulate scaled sub-blocks.
// Reload the first two token pairs during the last four dots.
.text
#ifndef FG_WAVE8
.macro dot more
    smmla v16.4s, v24.16b, v28.16b
    smmla v17.4s, v24.16b, v29.16b
    smmla v18.4s, v25.16b, v28.16b
    smmla v19.4s, v25.16b, v29.16b
.if \more
    ldp q24, q25, [x0], #32
.endif
    smmla v20.4s, v26.16b, v28.16b
    smmla v21.4s, v26.16b, v29.16b
    smmla v22.4s, v27.16b, v28.16b
    smmla v23.4s, v27.16b, v29.16b
.if \more
    ldp q26, q27, [x0], #32
    ldp q28, q29, [x1], #32
.endif
.endm

.macro subblock steps,op
    ldp q24, q25, [x0], #32
    ldp q26, q27, [x0], #32
    ldp q28, q29, [x1], #32
    ldr d30, [x2], #8
    movi v16.4s, #0
    movi v17.4s, #0
    movi v18.4s, #0
    movi v19.4s, #0
    movi v20.4s, #0
    movi v21.4s, #0
    movi v22.4s, #0
    movi v23.4s, #0
    dot 1
    sshll v30.4s, v30.4h, #0
.if \steps == 4
    dot 1
    dot 1
.endif
    dup v31.2d, v30.d[1]
    dup v30.2d, v30.d[0]
    dot 0
    \op v8.4s, v16.4s, v30.4s
    \op v9.4s, v17.4s, v31.4s
    \op v10.4s, v18.4s, v30.4s
    \op v11.4s, v19.4s, v31.4s
    \op v12.4s, v20.4s, v30.4s
    \op v13.4s, v21.4s, v31.4s
    \op v14.4s, v22.4s, v30.4s
    \op v15.4s, v23.4s, v31.4s
.endm

.macro accum a,b,c,d,x
    scvtf v\c\().4s, v\c\().4s
    scvtf v\d\().4s, v\d\().4s
    fmul v24.4s, v\x\().4s, v20.4s
    fmul v25.4s, v\x\().4s, v21.4s
    fmla v\a\().4s, v\c\().4s, v24.4s
    fmla v\b\().4s, v\d\().4s, v25.4s
.endm
.macro store a,b
    zip1 v24.2d, v\a\().2d, v\b\().2d
    zip2 v25.2d, v\a\().2d, v\b\().2d
    stp q24, q25, [x6], #32
.endm
.macro expert name,steps
.p2align 5
OXE_FUNC_BEGIN(\name)
OXE_SYM(\name):
    stp d8, d9, [sp,#-64]!
    stp d10, d11, [sp,#16]
    stp d12, d13, [sp,#32]
    stp d14, d15, [sp,#48]
    movi v0.4s, #0
    movi v1.4s, #0
    movi v2.4s, #0
    movi v3.4s, #0
    movi v4.4s, #0
    movi v5.4s, #0
    movi v6.4s, #0
    movi v7.4s, #0
    cbz x3, 3f
1:
    prfm pldl1keep, [x1,#512]
    subblock \steps,mul
.if \steps == 2
    // Sixteen subblocks. Peel the first pair, then issue seven pairs.
    subblock \steps,mla
.endif
    mov w7, #7
2:
.if \steps == 2
    subblock \steps,mla
.endif
    subblock \steps,mla
    subs w7, w7, #1
    b.ne 2b
    ldp q24, q25, [x4], #32
    ldr q20, [x5], #16
    zip1 v16.4s, v24.4s, v24.4s
    zip2 v17.4s, v24.4s, v24.4s
    zip1 v18.4s, v25.4s, v25.4s
    zip2 v19.4s, v25.4s, v25.4s
    dup v21.2d, v20.d[1]
    dup v20.2d, v20.d[0]
    subs x3, x3, #1
    accum 0,1,8,9,16
    accum 2,3,10,11,17
    accum 4,5,12,13,18
    accum 6,7,14,15,19
    b.ne 1b
3:
    ldp d14, d15, [sp,#48]
    ldp d12, d13, [sp,#32]
    ldp d10, d11, [sp,#16]
    ldp d8, d9, [sp],#64
    store 0,1
    store 2,3
    store 4,5
    store 6,7
    ret
OXE_FUNC_END(\name)
.endm
expert pf_wave11_s32,4
expert pf_wave11_s16,2

#else
// Expand one 256-element Q4_0 V row. Every half in [-8,7] has a zero
// low byte. Look up the high bytes and widen before multiplying by d.
.p2align 4
.Lhigh:
.byte 0xc8,0xc7,0xc6,0xc5,0xc4,0xc2,0xc0,0xbc,0,0x3c,0x40,0x42,0x44,0x45,0x46,0x47
OXE_FUNC_BEGIN(pf_wave11_v4)
OXE_SYM(pf_wave11_v4):
    ldr q6, .Lhigh
    movi v7.16b, #15
    .rept 8
        ldr h0, [x0]
        ldur q1, [x0,#2]
        add x0, x0, #18
        ushr v2.16b, v1.16b, #4
        and v1.16b, v1.16b, v7.16b
        fcvt s0, h0
        tbl v1.16b, {v6.16b}, v1.16b
        tbl v2.16b, {v6.16b}, v2.16b
        shll v16.8h, v1.8b, #8
        shll2 v17.8h, v1.16b, #8
        shll v18.8h, v2.8b, #8
        shll2 v19.8h, v2.16b, #8
        fcvtl v20.4s, v16.4h
        fcvtl2 v21.4s, v16.8h
        fcvtl v22.4s, v17.4h
        fcvtl2 v23.4s, v17.8h
        fcvtl v24.4s, v18.4h
        fcvtl2 v25.4s, v18.8h
        fcvtl v26.4s, v19.4h
        fcvtl2 v27.4s, v19.8h
        fmul v20.4s, v20.4s, v0.s[0]
        fmul v21.4s, v21.4s, v0.s[0]
        fmul v22.4s, v22.4s, v0.s[0]
        fmul v23.4s, v23.4s, v0.s[0]
        fmul v24.4s, v24.4s, v0.s[0]
        fmul v25.4s, v25.4s, v0.s[0]
        fmul v26.4s, v26.4s, v0.s[0]
        fmul v27.4s, v27.4s, v0.s[0]
        stp q20, q21, [x1]
        stp q22, q23, [x1,#32]
        stp q24, q25, [x1,#64]
        stp q26, q27, [x1,#96]
        add x1, x1, #128
    .endr
    ret
OXE_FUNC_END(pf_wave11_v4)
#endif
OXE_STACK_NOTE
