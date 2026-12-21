#include "oxe_asm_macros.h"
// AAPCS64 leaf kernels. Use only x0-x17, v0-v7 and v16-v31.
#if defined(KERNELS_SYS_WAVE2) && !defined(NO_ASM_KERNELS)
.text
.macro entry name
    .p2align 4
    OXE_FUNC_BEGIN(\name)
OXE_SYM(\name):
.endm
.macro finish name
    ret
    OXE_FUNC_END(\name)
.endm

// Q8_0 keeps all 32 inputs live. Two divisions and FCVTNS match the
// rounded product in quants_subset.c, including exact halfway cases.
entry quantize_row_q8_0
    asr x2, x2, #5
    cmp x2, #0
    b.le 3f
    mov w3, #127
    scvtf s30, w3
    fmov s31, #1.0
1:
    ldp q0, q1, [x0]
    ldp q2, q3, [x0, #32]
    ldp q4, q5, [x0, #64]
    ldp q6, q7, [x0, #96]
    add x0, x0, #128
.macro pack_q80
    fabs v24.4s, v0.4s
    fabs v25.4s, v1.4s
    fabs v26.4s, v2.4s
    fabs v27.4s, v3.4s
    fabs v28.4s, v4.4s
    fabs v29.4s, v5.4s
    fmax v24.4s, v24.4s, v25.4s
    fmax v26.4s, v26.4s, v27.4s
    fabs v25.4s, v6.4s
    fabs v27.4s, v7.4s
    fmax v28.4s, v28.4s, v29.4s
    fmax v24.4s, v24.4s, v26.4s
    fmax v25.4s, v25.4s, v27.4s
    fmax v28.4s, v28.4s, v25.4s
    fmax v24.4s, v24.4s, v28.4s
    fmaxv s24, v24.4s
    fdiv s24, s24, s30
    fcmp s24, #0.0
    b.eq 2f
    fdiv s25, s31, s24
2:
    fcsel s25, s24, s25, eq
    fcvt h24, s24
    str h24, [x1], #2
    fmul v0.4s, v0.4s, v25.s[0]
    fmul v1.4s, v1.4s, v25.s[0]
    fmul v2.4s, v2.4s, v25.s[0]
    fmul v3.4s, v3.4s, v25.s[0]
    fmul v4.4s, v4.4s, v25.s[0]
    fmul v5.4s, v5.4s, v25.s[0]
    fmul v6.4s, v6.4s, v25.s[0]
    fmul v7.4s, v7.4s, v25.s[0]
    fcvtns v0.4s, v0.4s
    fcvtns v1.4s, v1.4s
    fcvtns v2.4s, v2.4s
    fcvtns v3.4s, v3.4s
    fcvtns v4.4s, v4.4s
    fcvtns v5.4s, v5.4s
    fcvtns v6.4s, v6.4s
    fcvtns v7.4s, v7.4s
    uzp1 v0.8h, v0.8h, v1.8h
    uzp1 v2.8h, v2.8h, v3.8h
    uzp1 v4.8h, v4.8h, v5.8h
    uzp1 v6.8h, v6.8h, v7.8h
    uzp1 v0.16b, v0.16b, v2.16b
    uzp1 v4.16b, v4.16b, v6.16b
    stp q0, q4, [x1], #32
.endm

    pack_q80
    subs x2, x2, #1
    b.ne 1b
3:
finish quantize_row_q8_0

.macro absmax16
    fabs v4.4s, v4.4s
    fabs v5.4s, v5.4s
    fabs v6.4s, v6.4s
    fabs v7.4s, v7.4s
    fmax v0.4s, v0.4s, v4.4s
    fmax v1.4s, v1.4s, v5.4s
    fmax v2.4s, v2.4s, v6.4s
    fmax v3.4s, v3.4s, v7.4s
.endm

.macro rms_scale
    mov x4, x0
    lsr x5, x3, #2
    fmov d1, xzr
    cbz x5, 2f
1:
    ldr q2, [x4], #16
    fmul v2.4s, v2.4s, v2.4s
    fcvtl v3.2d, v2.2s
    fcvtl2 v4.2d, v2.4s
    fadd d1, d1, d3
    mov d3, v3.d[1]
    fadd d1, d1, d3
    fadd d1, d1, d4
    mov d4, v4.d[1]
    fadd d1, d1, d4
    subs x5, x5, #1
    b.ne 1b
2:
    ands x5, x3, #3
    b.eq 4f
3:
    ldr s2, [x4], #4
    fmul s2, s2, s2
    fcvt d2, s2
    fadd d1, d1, d2
    subs x5, x5, #1
    b.ne 3b
4:
    scvtf d2, x3
    fdiv d1, d1, d2
    fcvt s1, d1
    fadd s1, s1, s0
    fsqrt s1, s1
    fmov s2, #1.0
    fdiv s0, s2, s1
.endm

// Fused entry: x0 input, x1 weight, x2 output, x3 count, x4 scratch.
// Stage only one block, collecting maxima while applying the RMS scale.
entry oxe_w2_rms_q8k
    mov x8, x4
    rms_scale
    fmov s26, s0
    mov x6, x0
    mov x7, x1
    mov x1, x2
    mov x2, x3
    b .Lq8k
    OXE_FUNC_END(oxe_w2_rms_q8k)

entry oxe_w2_q8k
    mov x6, xzr
.Lq8k:
    asr x2, x2, #8
    cmp x2, #0
    b.le 9f
    mov w3, #-127
    movi v25.4s, #0x7f, msl #16
    movi v27.4s, #0x40, lsl #16
    scvtf s30, w3
    fmov s31, #1.0
    movi v29.4s, #0x4b, lsl #24
    orr v29.4s, #0x40, lsl #16
1:
    mov w4, #16
    .irp i,0,1,2,3
    movi v\i\().4s, #0
    .endr
    mov x3, x0
    cbz x6, 2f
    mov x0, x8
    mov x3, x8
6:
    ldp q4, q5, [x6]
    ldp q6, q7, [x6, #32]
    add x6, x6, #64
    ldp q16, q17, [x7]
    ldp q18, q19, [x7, #32]
    add x7, x7, #64
    .irp i,4,5,6,7
    fmul v\i\().4s, v\i\().4s, v26.s[0]
    .endr
    fmul v4.4s, v4.4s, v16.4s
    fmul v5.4s, v5.4s, v17.4s
    fmul v6.4s, v6.4s, v18.4s
    fmul v7.4s, v7.4s, v19.4s
    stp q4, q5, [x3]
    stp q6, q7, [x3, #32]
    add x3, x3, #64
    absmax16
    subs w4, w4, #1
    b.ne 6b
    b .Lreduce
2:
    ldp q4, q5, [x3]
    ldp q6, q7, [x3, #32]
    add x3, x3, #64
    absmax16
    subs w4, w4, #1
    b.ne 2b
.Lreduce:
// Pair output interleaves 8-byte stripes. Each 32 codes contribute one
// signed halfword per lane. x1 is 64-byte aligned plus 8 * lane.
.macro store_codes paired
    saddlv h1, v0.16b
.if \paired
    str d0,[x4],#16
    st1 {v0.d}[1],[x4]
    add x4,x4,#16
    tbnz x4,#5,.Lfirst_sum\@
    add v1.4h,v1.4h,v24.4h
    str h1,[x5],#4
.Lfirst_sum\@:
    mov v24.8b,v1.8b
.else
    str q0, [x4], #16
    str h1, [x5], #2
.endif
.endm

.macro pack_q8k extrema=0,table=0,paired=0
.if \extrema
    // Negative and positive extrema already reduced. Scan for
    // opposite-sign ties, where the first occurrence selects the sign.
    fneg s2,s1
    fcmp s0,s2
    fcsel s0,s0,s1,ge
    b.vs .Lunordered\@
    b.ne 4f
    b .Ltie\@
.Lunordered\@:
    // FABS clears the sign of a NaN. Match the reference's four
    // independent chains as well, since NaN payload order is observable.
    mov x4,x0
    movi v0.4s,0
    movi v1.4s,0
    movi v2.4s,0
    movi v3.4s,0
.Labs\@:
    ldp q4,q5,[x4],32
    ldp q6,q7,[x4],32
    absmax16
    cmp x4,x3
    b.ne .Labs\@
.endif
    fmax v0.4s, v0.4s, v1.4s
    fmax v2.4s, v2.4s, v3.4s
    fmax v0.4s, v0.4s, v2.4s
    fmaxv s0, v0.4s
.Ltie\@:
    fcmp s0, #0.0
    b.eq 7f
    b.vs 4f
    // Pack 8 equality masks into bytes. CTZ selects the first signed winner.
    dup v1.4s, v0.s[0]
    mov x4, x0
3:
    ldp q2, q3, [x4], #32
    fabs v2.4s, v2.4s
    fabs v3.4s, v3.4s
    fcmeq v2.4s, v2.4s, v1.4s
    fcmeq v3.4s, v3.4s, v1.4s
    uzp1 v2.8h, v2.8h, v3.8h
    xtn v2.8b, v2.8h
    fmov x5, d2
    cbnz x5, .Lfound\@
    cmp x4, x3
    b.lo 3b
    b 4f
.Lfound\@:
    rbit x5, x5
    clz x5, x5
    sub x4, x4, #32
    lsr x5, x5, #3
    ldr s0, [x4, x5, lsl #2]
4:
    fdiv s28, s30, s0
    fdiv s0, s31, s28
.if \paired
    mov x4,x1
    str s0,[x17]
    mov x5,x8
.else
    add x4, x1, #4
    add x5, x1, #260
    str s0, [x1]
.endif
.if \extrema
    // For finite reciprocal scales the largest magnitude rounds to 127.
    // The magic bias is a multiple of 256, so each low byte is the code.
    // Keep the original saturating conversion for exceptional scales.
    fmov w6, s28
    ubfx w6, w6, #23, #8
    cbz w6, 5f
    cmp w6, #255
    b.eq 5f
.if \table
    adr x6,.Lw5_bytes
    ldr q26,[x6]
.endif
.Lbytes\@:
    ldp q0, q1, [x0]
    ldp q2, q3, [x0, #32]
    add x0, x0, #64
    mov v4.16b, v29.16b
    mov v5.16b, v29.16b
    mov v6.16b, v29.16b
    mov v7.16b, v29.16b
    fmla v4.4s, v0.4s, v28.s[0]
    fmla v5.4s, v1.4s, v28.s[0]
    fmla v6.4s, v2.4s, v28.s[0]
    fmla v7.4s, v3.4s, v28.s[0]
.if \table
    tbl v0.16b,{v4.16b-v7.16b},v26.16b
.else
    uzp1 v0.8h, v4.8h, v5.8h
    uzp1 v1.8h, v6.8h, v7.8h
    uzp1 v0.16b, v0.16b, v1.16b
.endif
    store_codes \paired
    cmp x0, x3
    b.ne .Lbytes\@
    b 8f
.endif
5:
    ldp q0, q1, [x0]
    ldp q2, q3, [x0, #32]
    add x0, x0, #64
    mov v4.16b, v29.16b
    mov v5.16b, v29.16b
    mov v6.16b, v29.16b
    mov v7.16b, v29.16b
    fmla v4.4s, v0.4s, v28.s[0]
    fmla v5.4s, v1.4s, v28.s[0]
    fmla v6.4s, v2.4s, v28.s[0]
    fmla v7.4s, v3.4s, v28.s[0]
    // Extract mantissa minus 0x400000, then saturate to signed bytes.
    and v4.16b, v4.16b, v25.16b
    and v5.16b, v5.16b, v25.16b
    and v6.16b, v6.16b, v25.16b
    and v7.16b, v7.16b, v25.16b
    sub v4.4s, v4.4s, v27.4s
    sub v5.4s, v5.4s, v27.4s
    sub v6.4s, v6.4s, v27.4s
    sub v7.4s, v7.4s, v27.4s
    sqxtn v0.4h, v4.4s
    sqxtn2 v0.8h, v5.4s
    sqxtn v1.4h, v6.4s
    sqxtn2 v1.8h, v7.4s
    sqxtn v0.8b, v0.8h
    sqxtn2 v0.16b, v1.8h
    store_codes \paired
    cmp x0, x3
    b.ne 5b
    b 8f
7:
    mov x0, x3
    movi v0.4s, #0
.if \paired
    str wzr,[x17]
    mov x4,x1
    mov w6,#8
.Lpair_zero\@:
    str d0,[x4],#16
    str d0,[x4],#16
    str d0,[x4],#16
    str d0,[x4],#16
    str h0,[x8],#4
    subs w6,w6,#1
    b.ne .Lpair_zero\@
.else
    str wzr, [x1]
    add x4, x1, #4
    stp q0, q0, [x4, #0]
    stp q0, q0, [x4, #32]
    stp q0, q0, [x4, #64]
    stp q0, q0, [x4, #96]
    stp q0, q0, [x4, #128]
    stp q0, q0, [x4, #160]
    stp q0, q0, [x4, #192]
    stp q0, q0, [x4, #224]
    stp q0, q0, [x4, #256]
.endif
.endm

    pack_q8k
8:
    add x1, x1, #292
    subs x2, x2, #1
    b.ne 1b
9:
finish oxe_w2_q8k

.macro scatter4 i
    st1 {v\i\().s}[0], [x12], x6
    st1 {v\i\().s}[1], [x12], x6
    st1 {v\i\().s}[2], [x12], x6
    st1 {v\i\().s}[3], [x12], x6
.endm
.macro fold8 i
    mov s0, v\i\().s[0]
    fadd s30, s30, s0
    mov s0, v\i\().s[1]
    fadd s30, s30, s0
    mov s0, v\i\().s[2]
    fadd s30, s30, s0
    mov s0, v\i\().s[3]
    fadd s30, s30, s0
.endm

// Generic row-major dots use x3 for the weight row and x5 for activations.
// Q4/Q6 must retain eight separate integer groups and the serial FP fold.
// Each pair of 8 products fits int16 even at the largest Q6 code.
.macro group codes, scale
    ldr q0, [x6], #16
    smull v1.8h, v\codes\().8b, v0.8b
    smlal2 v1.8h, v\codes\().16b, v0.16b
    smlal v16.4s, v1.4h, v7.h[\scale]
    smlal2 v17.4s, v1.8h, v7.h[\scale]
.endm

.macro kdot kind
entry ggml_vec_dot_q\kind\()_K_q8_K_generic
    movi v28.4s, #0
    movi v29.4s, #0
    movi v30.4s, #0
    movi v31.16b, #15
    asr w0, w0, #8
    cmp w0, #0
    b.le 2f
1:
    prfm pldl1keep, [x3, #512]
    movi v16.4s, #0
    movi v17.4s, #0
    add x6, x5, #4
    ldr s26, [x5]
.if \kind == 4
    ldr h27, [x3]
    ldr h25, [x3, #2]
    fcvt s27, h27
    fcvt s25, h25
    // Four low 6-bit scales/mins, four split across bytes 0..11.
    ldur d2, [x3, #4]
    ldr s3, [x3, #12]
    movi v4.8b, #63
    ushr v5.8b, v2.8b, #6
    and v2.8b, v2.8b, v4.8b
    ushr v4.8b, v3.8b, #4
    and v3.8b, v3.8b, v31.8b
    zip1 v3.2s, v3.2s, v4.2s
    shl v5.8b, v5.8b, #4
    orr v3.8b, v3.8b, v5.8b
    zip1 v6.4s, v2.4s, v3.4s
    uxtl v7.8h, v6.8b
    uxtl2 v6.8h, v6.16b
    add x7, x5, #260
    ldp q2, q3, [x7]
    addp v2.8h, v2.8h, v3.8h
    smull v3.4s, v2.4h, v6.4h
    smlal2 v3.4s, v2.8h, v6.8h
    addv s3, v3.4s
    fmul s25, s25, s26
    scvtf s3, s3
    fmsub s30, s25, s3, s30
    add x3, x3, #16
    .irp i,0,2,4,6
    ldp q2, q3, [x3], #32
    and v4.16b, v2.16b, v31.16b
    and v5.16b, v3.16b, v31.16b
    ushr v2.16b, v2.16b, #4
    ushr v3.16b, v3.16b, #4
    group 4, \i
    group 5, \i
    group 2, (\i+1)
    group 3, (\i+1)
    .endr
.else
    ldr h27, [x3, #208]
    fcvt s27, h27
    add x7, x3, #128
    add x8, x3, #192
    movi v24.16b, #48
    movi v23.16b, #32
    .rept 2
    ldr d7, [x8], #8
    sxtl v7.8h, v7.8b
    ldp q18, q19, [x7], #32
    .irp i,0,2,4,6
    ldp q2, q3, [x3, #((\i % 4)*16)]
    .if \i < 4
    and v2.16b, v2.16b, v31.16b
    and v3.16b, v3.16b, v31.16b
    .else
    ushr v2.16b, v2.16b, #4
    ushr v3.16b, v3.16b, #4
    .endif
    shl v4.16b, v18.16b, #4
    shl v5.16b, v19.16b, #4
    ushr v18.16b, v18.16b, #2
    ushr v19.16b, v19.16b, #2
    bit v2.16b, v4.16b, v24.16b
    bit v3.16b, v5.16b, v24.16b
    sub v2.16b, v2.16b, v23.16b
    sub v3.16b, v3.16b, v23.16b
    group 2, \i
    group 3, (\i+1)
    .endr
    add x3, x3, #64
    .endr
    add x3, x3, #82
.endif
    fmul s27, s27, s26
    scvtf v16.4s, v16.4s
    scvtf v17.4s, v17.4s
    add x5, x5, #292
    fmla v28.4s, v16.4s, v27.s[0]
    fmla v29.4s, v17.4s, v27.s[0]
    subs w0, w0, #1
    b.ne 1b
2:
    .irp i,28,29
    fold8 \i
    .endr
    str s30, [x1]
finish ggml_vec_dot_q\kind\()_K_q8_K_generic
.endm
kdot 4
kdot 6

entry ggml_vec_dot_q8_0_q8_0_generic
    asr w0, w0, #5
    movi v0.4s, #0
    cmp w0, #0
    b.le 2f
1:
    ldr h1, [x3], #2
    ldr h2, [x5], #2
    ldp q3, q4, [x3], #32
    ldp q5, q6, [x5], #32
    movi v7.4s, #0
    fcvt s1, h1
    fcvt s2, h2
    sdot v7.4s, v3.16b, v5.16b
    sdot v7.4s, v4.16b, v6.16b
    fmul s1, s1, s2
    addv s7, v7.4s
    scvtf s7, s7
    fmadd s0, s7, s1, s0
    subs w0, w0, #1
    b.ne 1b
2:
    str s0, [x1]
finish ggml_vec_dot_q8_0_q8_0_generic

// Four K positions by 1..4 queries. Keep K live across columns.
// x0 blocks, x1 K, x2 K stride, x3 Q, x4 Q stride, x5 out, x6/x7 float strides.
.macro score acc, query
    ldr h26, [\query], #2
    ldp q0, q1, [\query], #32
    fcvt s26, h26
    movi v2.4s, #0
    movi v3.4s, #0
    movi v4.4s, #0
    movi v5.4s, #0

    sdot v2.4s, v16.16b, v0.16b
    sdot v3.4s, v18.16b, v0.16b
    sdot v4.4s, v20.16b, v0.16b
    sdot v5.4s, v22.16b, v0.16b
    fmul v25.4s, v24.4s, v26.s[0]
    sdot v2.4s, v17.16b, v1.16b
    sdot v3.4s, v19.16b, v1.16b
    sdot v4.4s, v21.16b, v1.16b
    sdot v5.4s, v23.16b, v1.16b
    addp v2.4s, v2.4s, v3.4s
    addp v4.4s, v4.4s, v5.4s
    addp v2.4s, v2.4s, v4.4s
    scvtf v2.4s, v2.4s
    fmla v\acc\().4s, v2.4s, v25.4s
.endm
.macro qk cols
entry oxe_w2_qk\cols
    lsl x6, x6, #2
    lsl x7, x7, #2
    add x9, x1, x2
    add x10, x9, x2
    add x11, x10, x2
    add x13, x3, x4
    add x14, x13, x4
    add x15, x14, x4
    prfm pldl1keep, [x1, x2, lsl #3]
    movi v28.4s, #0
    movi v29.4s, #0
    movi v30.4s, #0
    movi v31.4s, #0

1:
    ld1 {v24.h}[0], [x1], #2
    ld1 {v24.h}[1], [x9], #2
    ld1 {v24.h}[2], [x10], #2
    ld1 {v24.h}[3], [x11], #2
    ldp q16, q17, [x1], #32
    ldp q18, q19, [x9], #32
    ldp q20, q21, [x10], #32
    ldp q22, q23, [x11], #32
    fcvtl v24.4s, v24.4h
    score 28, x3
    .if \cols >= 2
    score 29, x13
    .endif
    .if \cols >= 3
    score 30, x14
    .endif
    .if \cols >= 4
    score 31, x15
    .endif
    subs w0, w0, #1
    b.ne 1b
    .irp i,28,29,30,31
    .if \i < 28 + \cols
    mov x12, x5
    add x5, x5, x7
    scatter4 \i
    .endif
    .endr
finish oxe_w2_qk\cols
.endm
qk 1
qk 2
qk 3
qk 4

// Dense PV. Weights are exact FP16 probability * FP16 scale in FP32.
// Four independent vectors per 16 dimensions, one FMA per position in order.
.macro pv16 a,b,c,d,lane
    fmla v\a\().4s, v0.4s, v6.s[\lane]
    fmla v\b\().4s, v1.4s, v6.s[\lane]
    fmla v\c\().4s, v2.4s, v6.s[\lane]
    fmla v\d\().4s, v3.4s, v6.s[\lane]
.endm
.macro pv8 a,b,w,lane
    fmla v\a\().4s, v0.4s, v\w\().s[\lane]
    fmla v\b\().4s, v1.4s, v\w\().s[\lane]
.endm
.macro storecol a,b,c=0,d=0
    stp q\a, q\b, [x5]
    .if \c
    stp q\c, q\d, [x5, #32]
    .endif
    add x5, x5, x6
    subs w7, w7, #1
    b.eq 2f
.endm
.p2align 4
.Lpv_extend:
    .word 0x00ffffff,0x01ffffff,0x02ffffff,0x03ffffff
    .word 0x04ffffff,0x05ffffff,0x06ffffff,0x07ffffff
.macro pv cols
entry oxe_w2_pv\cols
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
    lsl x4, x4, #2
    lsl x6, x6, #2
.if \cols == 8
    adr x8, .Lpv_extend
    ldp q2, q3, [x8]
.endif
1:
.if \cols == 4
    ldr q5, [x1]
    ldr q6, [x3]
    sxtl2 v4.8h, v5.16b
    sxtl v5.8h, v5.8b
    sxtl v0.4s, v5.4h
    sxtl2 v1.4s, v5.8h
    sxtl v2.4s, v4.4h
    sxtl2 v3.4s, v4.8h
    scvtf v0.4s, v0.4s
    scvtf v1.4s, v1.4s
    scvtf v2.4s, v2.4s
    scvtf v3.4s, v3.4s
.else
    ldr d5, [x1]
    ldp q6, q7, [x3]
    tbl v0.16b, {v5.16b}, v2.16b
    tbl v1.16b, {v5.16b}, v3.16b
    scvtf v0.4s, v0.4s, #24
    scvtf v1.4s, v1.4s, #24
.endif
    add x1, x1, x2
    add x3, x3, x4
.if \cols == 4
    pv16 16,17,18,19,0
    pv16 20,21,22,23,1
    pv16 24,25,26,27,2
    pv16 28,29,30,31,3
.else
    pv8 16,17,6,0
    pv8 18,19,6,1
    pv8 20,21,6,2
    pv8 22,23,6,3
    pv8 24,25,7,0
    pv8 26,27,7,1
    pv8 28,29,7,2
    pv8 30,31,7,3
.endif
    subs w0, w0, #1
    b.ne 1b
.if \cols == 4
    storecol 16,17,18,19
    storecol 20,21,22,23
    storecol 24,25,26,27
    storecol 28,29,30,31
.else
    storecol 16,17
    storecol 18,19
    storecol 20,21
    storecol 22,23
    storecol 24,25
    storecol 26,27
    storecol 28,29
    storecol 30,31
.endif
2:
finish oxe_w2_pv\cols
.endm
pv 4
pv 8

// RMSNorm: round each square in float before the ordered double sum.
// x0 input, x1 optional weight, x2 output, x3 count, s0 epsilon.
entry oxe_w2_rms
    rms_scale
    lsr x5, x3, #3
    cbz x5, 7f
5:
    ldp q1, q2, [x0], #32
    fmul v1.4s, v1.4s, v0.s[0]
    fmul v2.4s, v2.4s, v0.s[0]
    cbz x1, 6f
    ldp q3, q4, [x1], #32
    fmul v1.4s, v1.4s, v3.4s
    fmul v2.4s, v2.4s, v4.4s
6:
    stp q1, q2, [x2], #32
    subs x5, x5, #1
    b.ne 5b
7:
    ands x5, x3, #7
    b.eq 10f
8:
    ldr s1, [x0], #4
    fmul s1, s1, s0
    cbz x1, 9f
    ldr s2, [x1], #4
    fmul s1, s1, s2
9:
    str s1, [x2], #4
    subs x5, x5, #1
    b.ne 8b
10:
finish oxe_w2_rms

// Four pairs at a time. The caller retains the original scalar tail.
entry oxe_w2_rope
1:
    ld2 {v0.4s,v1.4s}, [x2], #32
    ldr q2, [x0]
    ldr q3, [x1]
    fmul v4.4s, v2.4s, v0.4s
    fmul v5.4s, v3.4s, v0.4s
    fmls v4.4s, v1.4s, v3.4s
    fmla v5.4s, v2.4s, v1.4s
    str q4, [x0], #16
    str q5, [x1], #16
    subs w3, w3, #1
    b.ne 1b
finish oxe_w2_rope

// Top-1 selection. Only inspect individual lanes of record-setting groups.
// Return -1 on a tied maximum or unordered comparison for std::sort fallback.
entry oxe_w2_top1
    mov w2, #0xff800000
    fmov s4, w2
    mov w2, #0
    mov w3, #-1
1:
    cmp w1, #16
    b.lt 3f
    ldp q0, q1, [x0]
    ldp q2, q3, [x0, #32]
    fmax v0.4s, v0.4s, v1.4s
    fmax v2.4s, v2.4s, v3.4s
    fmax v0.4s, v0.4s, v2.4s
    fmaxv s0, v0.4s
    fcmp s0, s4
    b.vs 7f
    b.ge 2f
    add x0, x0, #64
    add w2, w2, #16
    sub w1, w1, #16
    b 1b
2:
    mov w4, #16
    b 4f
3:
    cbz w1, 6f
    mov w4, w1
4:
    ldr s0, [x0], #4
    fcmp s0, s4
    b.vs 7f
    csel w3, w2, w3, gt
    csinv w3, w3, wzr, ne
    fcsel s4, s0, s4, gt
    add w2, w2, #1
    sub w1, w1, #1
    subs w4, w4, #1
    b.ne 4b
    b 1b
6:
    mov w0, w3
    ret
7:
    mov w0, #-1
finish oxe_w2_top1

// Same polynomial, constants, and large-exponent split as ggml_v_expf
// (vendored vec.h, MIT, adapted from Arm optimized routines).
.p2align 4
.Lpoly:
    .word 0x4b400000, 0x3fb8aa3b, 0x3f317200, 0x35bfbe8e
    .word 0x3f7ffff6, 0x3efffedb, 0x3e2aaf33, 0x3d2b9f17
    .word 0x3c072010, 0x42fc0000, 0x43400000, 0x3f800000
.macro poly_init
    adr x5, .Lpoly
    ldp q16, q17, [x5]
    ldr q18, [x5, #32]
    dup v19.4s, v16.s[0]
    dup v20.4s, v18.s[1]
    dup v21.4s, v18.s[2]
    dup v22.4s, v18.s[3]
.endm
// v0 input, v5 output. v23..31 preserved.
.macro exp4 cached=0,normal=0,prepared=0
.if !\prepared
    mov v1.16b, v19.16b
.endif
.if \cached
    mov v2.16b, v25.16b
    mov v3.16b, v31.16b
.else
    dup v2.4s, v17.s[1]
    dup v3.4s, v17.s[3]
.endif
.if \prepared
    mov v0.16b,v10.16b
    mov v1.16b,v11.16b
    mov v4.16b,v14.16b
.else
    fmla v1.4s, v0.4s, v16.s[1]
    fsub v4.4s, v1.4s, v19.4s
.endif
    shl v1.4s, v1.4s, #23
    fmls v0.4s, v4.4s, v16.s[2]
    facgt v6.4s, v4.4s, v20.4s
.if \normal
    orr v21.16b,v21.16b,v6.16b
.endif
    add v5.4s, v1.4s, v22.4s
    fmls v0.4s, v4.4s, v16.s[3]
.if !\normal
    umaxv s7, v6.4s
    fmov w6, s7
.endif
    fmla v2.4s, v0.4s, v17.s[2]
    fmla v3.4s, v0.4s, v18.s[0]
    fmul v7.4s, v0.4s, v0.4s
    fmul v0.4s, v0.4s, v17.s[0]
    fmla v2.4s, v3.4s, v7.4s
    fmla v0.4s, v2.4s, v7.4s
    fmla v5.4s, v0.4s, v5.4s
.if !\normal
    cbz w6, 8f
    fcmle v2.4s, v4.4s, #0.0
    movi v3.4s, #0x82, lsl #24
    movi v7.4s, #0x7f, lsl #24
    and v2.16b, v2.16b, v3.16b
    facgt v4.4s, v4.4s, v21.4s
    sub v1.4s, v1.4s, v2.4s
    add v7.4s, v7.4s, v2.4s
    fmla v1.4s, v1.4s, v0.4s
    fmul v3.4s, v7.4s, v7.4s
    fmul v1.4s, v1.4s, v7.4s
    bit v5.16b, v1.16b, v6.16b
    bit v5.16b, v3.16b, v4.16b
8:
.endif
.endm

#include "oxe_dspark_bidir_softmax_f16.S"
#include "oxe_dspark_q2k_8x8_7lane.S"
entry oxe_w2_half_row
    cmp x2,#16
    b.lo 2f
1:
    ldp q0,q1,[x0],#32
    ldp q2,q3,[x0],#32
    fcvtn v0.4h,v0.4s
    fcvtn v2.4h,v2.4s
    fcvtn2 v0.8h,v1.4s
    fcvtn2 v2.8h,v3.4s
    stp q0,q2,[x1],#32
    sub x2,x2,#16
    cmp x2,#16
    b.hs 1b
2:
    mov x3,#1
    b 3f
entry oxe_w2_half_strided
3:
    lsl x3,x3,#1
    cmp x2,#8
    b.lo 5f
4:
    ldp q0,q1,[x0],#32
    fcvtn v0.4h,v0.4s
    fcvtn2 v0.8h,v1.4s
    .irp i,0,1,2,3,4,5,6,7
    st1 {v0.h}[\i],[x1],x3
    .endr
    sub x2,x2,#8
    cmp x2,#8
    b.hs 4b
5:
    cbz x2,7f
6:
    ldr s0,[x0],#4
    fcvt h0,s0
    str h0,[x1]
    add x1,x1,x3
    subs x2,x2,#1
    b.ne 6b
7:
finish oxe_w2_half_strided
    OXE_FUNC_END(oxe_w2_half_row)

// Strict glibc attention. Other libm implementations may round differently.
entry oxe_w2_sigmoid_f32
    ds_exp_init
1:
    ldp q0,q23,[x0],#32
    fneg v0.4s,v0.4s
    ds_exp
    fadd v24.4s,v28.4s,v5.4s
    fneg v0.4s,v23.4s
    ds_exp
    fadd v5.4s,v28.4s,v5.4s
    fdiv v24.4s,v28.4s,v24.4s
    fdiv v5.4s,v28.4s,v5.4s
    stp q24,q5,[x1],#32
    subs x2,x2,#1
    b.ne 1b
finish oxe_w2_sigmoid_f32

entry oxe_w2_silu
    poly_init
#include "oxe_swiglu16.S"
    movi v31.4s, #0
1:
    ldr q30, [x0], #16
    fsub v0.4s, v31.4s, v30.4s
    exp4
    fadd v5.4s, v22.4s, v5.4s
    fdiv v5.4s, v30.4s, v5.4s
    cbz x1, 2f
    ldr q29, [x1], #16
    fmul v5.4s, v5.4s, v29.4s
2:
    str q5, [x2], #16
    subs w3, w3, #1
    b.ne 1b
finish oxe_w2_silu

entry oxe_w2_soft_exp
    poly_init
    dup v30.4s, v0.s[0]
    fmov d31, xzr
1:
    ldr q0, [x0], #16
    fsub v0.4s, v0.4s, v30.4s
    exp4
    str q5, [x1], #16
    faddp v5.4s, v5.4s, v5.4s
    faddp s5, v5.2s
    fcvt d5, s5
    fadd d31, d31, d5
    subs w2, w2, #1
    b.ne 1b
    fmov d0, d31
finish oxe_w2_soft_exp
#include "oxe_wave3_loops.S"
#ifdef KERNELS_SYS_WAVE4
#include "oxe_wave4_fused.S"
#include "oxe_wave5_megakernel.S"
#include "oxe_minicpm5_norm.S"
#endif
#include "oxe_wave4_oryon.S"
#include "oxe_wave6_q80.S"
#include "oxe_wave6_q4k.S"
#include "oxe_wave6_dense.S"
#include "oxe_wave7.S"
#include "oxe_wave9.S"
#endif
OXE_STACK_NOTE
