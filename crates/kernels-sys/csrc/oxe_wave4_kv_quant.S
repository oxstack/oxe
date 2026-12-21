#include "oxe_asm_macros.h"
// Linux AAPCS64. PV4 preserves d8/d9 in caller-saved GPRs.
#if defined(KERNELS_SYS_WAVE4_KV) && !defined(NO_ASM_KERNELS)
.text
.macro entry name
    .p2align 5
    OXE_FUNC_BEGIN(\name)
OXE_SYM(\name):
.endm
.macro finish name
    ret
    OXE_FUNC_END(\name)
.endm

// One K row (or transposed V channel), four Q (or probability) rows.
// Four independent half accumulators per dot, matching ggml's 32-wide step.
.macro hdot ptr,a,b,c,d
    ldp q4,q5,[\ptr]
    ldp q6,q7,[\ptr,#32]
    add \ptr,\ptr,#64
    fmla v\a\().8h,v0.8h,v4.8h
    fmla v\b\().8h,v1.8h,v5.8h
    fmla v\c\().8h,v2.8h,v6.8h
    fmla v\d\().8h,v3.8h,v7.8h
.endm
.macro reduce a,b,c,d,ptr
    fadd v\a\().8h,v\a\().8h,v\c\().8h
    fadd v\b\().8h,v\b\().8h,v\d\().8h
    fadd v\a\().8h,v\a\().8h,v\b\().8h
    fcvtl v\b\().4s,v\a\().4h
    fcvtl2 v\a\().4s,v\a\().8h
    fadd v\a\().4s,v\b\().4s,v\a\().4s
    faddp v\a\().4s,v\a\().4s,v\a\().4s
    faddp s\a,v\a\().2s
    str s\a,[\ptr],#4
.endm
entry oxe_w4_half4
    lsl x2,x2,#1
    lsl x5,x5,#1
    lsl x7,x7,#2
    add x12,x6,x7
    add x13,x12,x7
    add x14,x13,x7
1:
    mov x8,x4
    add x9,x8,x5
    add x10,x9,x5
    add x11,x10,x5
    mov x15,x1
    mov w16,w0
    .irp i,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
    movi v\i\().4s,#0
    .endr
2:
    ldp q0,q1,[x15]
    ldp q2,q3,[x15,#32]
    add x15,x15,#64
    hdot x8,16,17,18,19
    hdot x9,20,21,22,23
    hdot x10,24,25,26,27
    hdot x11,28,29,30,31
    subs w16,w16,#32
    b.ne 2b
    reduce 16,17,18,19,x6
    reduce 20,21,22,23,x12
    reduce 24,25,26,27,x13
    reduce 28,29,30,31,x14
    add x1,x1,x2
    subs w3,w3,#1
    b.ne 1b
finish oxe_w4_half4

// MiniCPM5 without QK normalization needs f32 products and accumulation.
// Widening FMA uses the low four lanes then the high four, exactly as
// the explicit FCVTL + FMLA sequence. Four K positions by four queries.
.macro wide op,q,a,b,c,d
    \op v\a\().4s,v0.4h,v\q\().4h
    \op v\b\().4s,v1.4h,v\q\().4h
    \op v\c\().4s,v2.4h,v\q\().4h
    \op v\d\().4s,v3.4h,v\q\().4h
.endm
.macro fold a,b,c,d
    faddp v\a\().4s,v\a\().4s,v\b\().4s
    faddp v\c\().4s,v\c\().4s,v\d\().4s
    faddp v\a\().4s,v\a\().4s,v\c\().4s
    cmp w3,#4
    b.lo 5f
    str q\a,[x16]
    b 7f
5:
    tbz w3,#1,6f
    str d\a,[x16]
    tbz w3,#0,7f
    add x8,x16,#8
    st1 {v\a\().s}[2],[x8]
    b 7f
6:
    str s\a,[x16]
7:
    add x16,x16,x7
.endm
.macro wide_cols cols
entry oxe_w4_wide\cols
    lsl x2,x2,#1
    lsl x5,x5,#1
    lsl x7,x7,#2
1:
    mov x8,x1
    add x9,x8,x2
    add x10,x9,x2
    add x11,x10,x2
    // Only the final incomplete group aliases missing rows to row zero.
    cmp w3,#4
    b.hs 3f
    mov x11,x8
    cmp w3,#3
    csel x10,x10,x8,hs
    cmp w3,#2
    csel x9,x9,x8,hs
3:
    mov x12,x4
    add x13,x12,x5
    add x14,x13,x5
    add x15,x14,x5
    mov w17,w0
    movi v16.4s,#0
    movi v17.4s,#0
    movi v18.4s,#0
    movi v19.4s,#0
    movi v20.4s,#0
    movi v21.4s,#0
    movi v22.4s,#0
    movi v23.4s,#0
    movi v24.4s,#0
    movi v25.4s,#0
    movi v26.4s,#0
    movi v27.4s,#0
    movi v28.4s,#0
    movi v29.4s,#0
    movi v30.4s,#0
    movi v31.4s,#0
2:
    ldr q0,[x8],#16
    ldr q1,[x9],#16
    ldr q2,[x10],#16
    ldr q3,[x11],#16
    ldr q4,[x12],#16
.if \cols > 1
    ldr q5,[x13],#16
.endif
.if \cols > 2
    ldr q6,[x14],#16
.endif
.if \cols > 3
    ldr q7,[x15],#16
.endif
    wide fmlal,4,16,17,18,19
.if \cols > 1
    wide fmlal,5,20,21,22,23
.endif
.if \cols > 2
    wide fmlal,6,24,25,26,27
.endif
.if \cols > 3
    wide fmlal,7,28,29,30,31
.endif
    wide fmlal2,4,16,17,18,19
.if \cols > 1
    wide fmlal2,5,20,21,22,23
.endif
.if \cols > 2
    wide fmlal2,6,24,25,26,27
.endif
.if \cols > 3
    wide fmlal2,7,28,29,30,31
.endif
    subs w17,w17,#8
    b.ne 2b
    mov x16,x6
    fold 16,17,18,19
.if \cols > 1
    fold 20,21,22,23
.endif
.if \cols > 2
    fold 24,25,26,27
.endif
.if \cols > 3
    fold 28,29,30,31
.endif
    add x6,x6,#16
    add x1,x1,x2,lsl #2
    subs w3,w3,#4
    b.gt 1b
finish oxe_w4_wide\cols
.endm
wide_cols 1
wide_cols 2
wide_cols 3
wide_cols 4

// Four K rows by eight queries. Q is already packed in pairs by the
// hoist path. SMMLA(Q,K) yields two adjacent positions per query.
.macro pair a,b,off
    ldur q0,[\a,#\off]
    ldur q1,[\b,#\off]
    zip1 v2.2d,v0.2d,v1.2d
    zip2 v3.2d,v0.2d,v1.2d
.endm
.macro product a,b,c,d,off
    ldp q4,q5,[x10,#\off]
    ldp q6,q7,[x11,#\off]
    smmla v\a\().4s,v4.16b,v2.16b
    smmla v\c\().4s,v6.16b,v2.16b
    smmla v\a\().4s,v5.16b,v3.16b
    smmla v\c\().4s,v7.16b,v3.16b
    ldp q4,q5,[x10,#(\off+64)]
    ldp q6,q7,[x11,#(\off+64)]
    smmla v\b\().4s,v4.16b,v2.16b
    smmla v\d\().4s,v6.16b,v2.16b
    smmla v\b\().4s,v5.16b,v3.16b
    smmla v\d\().4s,v7.16b,v3.16b
.endm
.macro score a,b,c,d,dy,l,h
    zip1 v4.2d,v\a\().2d,v\b\().2d
    zip2 v5.2d,v\a\().2d,v\b\().2d
    fmul v6.4s,v0.4s,v\dy\().s[\l]
    fmul v7.4s,v0.4s,v\dy\().s[\h]
    scvtf v4.4s,v4.4s
    scvtf v5.4s,v5.4s
    fmla v\c\().4s,v4.4s,v6.4s
    fmla v\d\().4s,v5.4s,v7.4s
.endm
entry oxe_w4_qk8
    add x7,x1,x2
    add x8,x7,x2
    add x9,x8,x2
    mov x10,x3
    add x11,x3,x0,lsl #7
    add x12,x4,x0,lsl #4
    lsl x6,x6,#2
    .irp i,16,17,18,19,20,21,22,23
    movi v\i\().4s,#0
    .endr
1:
    .irp i,24,25,26,27,28,29,30,31
    movi v\i\().4s,#0
    .endr
    pair x1,x7,2
    product 24,25,26,27,0
    pair x8,x9,2
    product 28,29,30,31,0
    pair x1,x7,18
    product 24,25,26,27,32
    pair x8,x9,18
    product 28,29,30,31,32
    ld1 {v0.h}[0],[x1]
    ld1 {v0.h}[1],[x7]
    ld1 {v0.h}[2],[x8]
    ld1 {v0.h}[3],[x9]
    ldr q1,[x4],#16
    ldr q2,[x12],#16
    fcvtl v0.4s,v0.4h
    add x1,x1,#34
    add x7,x7,#34
    add x8,x8,#34
    add x9,x9,#34
    add x10,x10,#128
    add x11,x11,#128
    score 24,28,16,17,1,0,1
    score 25,29,18,19,1,2,3
    score 26,30,20,21,2,0,1
    score 27,31,22,23,2,2,3
    subs w0,w0,#1
    b.ne 1b
    .irp i,16,17,18,19,20,21,22,23
    str q\i,[x5]
    add x5,x5,x6
    .endr
finish oxe_w4_qk8

// Transpose four half probability rows directly into the existing
// position-major scratch. np is a positive multiple of four.
entry oxe_w4_probs
    lsl x1,x1,#1
    lsl x3,x3,#2
    add x5,x0,x1
    add x6,x5,x1
    add x7,x6,x1
1:
    ldr d0,[x0],#8
    ldr d1,[x5],#8
    ldr d2,[x6],#8
    ldr d3,[x7],#8
    zip1 v4.8h,v0.8h,v1.8h
    zip1 v5.8h,v2.8h,v3.8h
    zip1 v6.4s,v4.4s,v5.4s
    zip2 v7.4s,v4.4s,v5.4s
    fcvtl v0.4s,v6.4h
    fcvtl2 v1.4s,v6.8h
    fcvtl v2.4s,v7.4h
    fcvtl2 v3.4s,v7.8h
    str q0,[x2]
    add x2,x2,x3
    str q1,[x2]
    add x2,x2,x3
    str q2,[x2]
    add x2,x2,x3
    str q3,[x2]
    add x2,x2,x3
    subs w4,w4,#4
    b.ne 1b
finish oxe_w4_probs

// 8 channels x 8 heads or 16 channels x 4 heads. Weights include
// the Q8 scale. Consume positions in order, without reassociating FMAs.
.macro pv8step a,b,w,i
    fmla v\a\().4s,v0.4s,v\w\().s[\i]
    fmla v\b\().4s,v1.4s,v\w\().s[\i]
.endm
.macro pv4step a,b,c,d,i
    pv8step \a,\b,4,\i
    fmla v\c\().4s,v2.4s,v4.s[\i]
    fmla v\d\().4s,v3.4s,v4.s[\i]
.endm
.macro clearvec i
    movi v\i\().4s,#0
.endm
.p2align 4
.Lextend:
    .word 0x00ffffff,0x01ffffff,0x02ffffff,0x03ffffff
    .word 0x04ffffff,0x05ffffff,0x06ffffff,0x07ffffff
    .word 0x08ffffff,0x09ffffff,0x0affffff,0x0bffffff
    .word 0x0cffffff,0x0dffffff,0x0effffff,0x0fffffff
.macro pv heads
entry oxe_w4_pv\heads
    lsl x4,x4,#2
    lsl x6,x6,#2
    .irp i,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
    clearvec \i
    .endr
.if \heads == 8
    adr x7,.Lextend
    ldp q2,q3,[x7]
.else
    // Four lookup masks sign-extend 16 channels via SCVTF #24.
    fmov x8,d8
    fmov x9,d9
    adr x7,.Lextend
    ldp q5,q7,[x7]
    ldp q8,q9,[x7,#32]
.endif
1:
.if \heads == 8
    ldr d6,[x1]
    ldp q4,q5,[x3]
    tbl v0.16b,{v6.16b},v2.16b
    tbl v1.16b,{v6.16b},v3.16b
    scvtf v0.4s,v0.4s,#24
    scvtf v1.4s,v1.4s,#24
.else
    ldr q6,[x1]
    ldr q4,[x3]
    tbl v0.16b,{v6.16b},v5.16b
    tbl v1.16b,{v6.16b},v7.16b
    tbl v2.16b,{v6.16b},v8.16b
    tbl v3.16b,{v6.16b},v9.16b
    scvtf v0.4s,v0.4s,#24
    scvtf v1.4s,v1.4s,#24
.endif
    add x1,x1,x2
    add x3,x3,x4
.if \heads == 8
    pv8step 16,17,4,0
    pv8step 18,19,4,1
    pv8step 20,21,4,2
    pv8step 22,23,4,3
    pv8step 24,25,5,0
    pv8step 26,27,5,1
    pv8step 28,29,5,2
    pv8step 30,31,5,3
.else
    scvtf v2.4s,v2.4s,#24
    scvtf v3.4s,v3.4s,#24
    pv4step 16,17,18,19,0
    pv4step 20,21,22,23,1
    pv4step 24,25,26,27,2
    pv4step 28,29,30,31,3
.endif
    subs w0,w0,#1
    b.ne 1b
.if \heads == 8
    stp q16,q17,[x5]
    add x5,x5,x6
    stp q18,q19,[x5]
    add x5,x5,x6
    stp q20,q21,[x5]
    add x5,x5,x6
    stp q22,q23,[x5]
    add x5,x5,x6
    stp q24,q25,[x5]
    add x5,x5,x6
    stp q26,q27,[x5]
    add x5,x5,x6
    stp q28,q29,[x5]
    add x5,x5,x6
    stp q30,q31,[x5]
    add x5,x5,x6
.else
    stp q16,q17,[x5]
    fmov d8,x8
    fmov d9,x9
    stp q18,q19,[x5,#32]
    add x5,x5,x6
    stp q20,q21,[x5]
    stp q22,q23,[x5,#32]
    add x5,x5,x6
    stp q24,q25,[x5]
    stp q26,q27,[x5,#32]
    add x5,x5,x6
    stp q28,q29,[x5]
    stp q30,q31,[x5,#32]
.endif
finish oxe_w4_pv\heads
.endm
pv 8
pv 4

// Four-row quantization. Row pointers advance together. The signed
// winner must be the FIRST maximum in memory, including opposite ties.
.macro peak r,a,b,m,n,op
    ldp q\a,q\b,[x\r],#32
    fabs v\a\().4s,v\a\().4s
    fabs v\b\().4s,v\b\().4s
    \op v\m\().4s,v\m\().4s,v\a\().4s
    \op v\n\().4s,v\n\().4s,v\b\().4s
.endm
.macro signed_peak r,l
    dup v0.4s,v31.s[\l]
    mov x9,x\r
1:
    ldp q1,q2,[x9],#32
    // Nothing exceeds the peak, so absolute >= is exactly a tie.
    facge v1.4s,v1.4s,v0.4s
    facge v2.4s,v2.4s,v0.4s
    uzp1 v1.8h,v1.8h,v2.8h
    shrn v1.8b,v1.8h,#8
    fmov x10,d1
    cbnz x10,2f
    sub x11,x9,x\r
    cmp x11,#BLOCK_BYTES
    b.lo 1b
    b 3f // NaN maximum
2:
    rbit x10,x10
    clz x10,x10
    sub x9,x9,#32
    add x9,x9,x10,lsr #1
    ld1 {v31.s}[\l],[x9]
3:
.endm
.macro scale_pair a,b,l
    fmul v\a\().4s,v\a\().4s,v31.s[\l]
    fmul v\b\().4s,v\b\().4s,v31.s[\l]
.endm
.macro convert a,kind
.if \kind == 4
    fadd v\a\().4s,v\a\().4s,v29.4s
    fcvtzu v\a\().4s,v\a\().4s
.else
    fcvtns v\a\().4s,v\a\().4s
.endif
.endm
.macro pack a,b,kind
.if \kind == 4
    uqxtn v\a\().4h,v\a\().4s
    uqxtn2 v\a\().8h,v\b\().4s
    uqxtn v\a\().8b,v\a\().8h
    umin v\a\().8b,v\a\().8b,v28.8b
.elseif \kind == 256
    sqxtn v\a\().4h,v\a\().4s
    sqxtn2 v\a\().8h,v\b\().4s
    sqxtn v\a\().8b,v\a\().8h
.else
    uzp1 v\a\().8h,v\a\().8h,v\b\().8h
    xtn v\a\().8b,v\a\().8h
.endif
.endm
.macro group kind
    ldp q0,q1,[x0],#32
    ldp q2,q3,[x3],#32
    ldp q4,q5,[x4],#32
    ldp q6,q7,[x5],#32
    scale_pair 0,1,0
    scale_pair 2,3,1
    scale_pair 4,5,2
    scale_pair 6,7,3
    .irp i,0,1,2,3,4,5,6,7
    convert \i,\kind
    .endr
    pack 0,1,\kind
    pack 2,3,\kind
    pack 4,5,\kind
    pack 6,7,\kind
    zip1 v0.2d,v0.2d,v2.2d
    zip1 v4.2d,v4.2d,v6.2d
.endm
.macro quant name,kind,size
entry \name
    cmp x2,#\size
    b.lt 9f
    add x3,x0,x2,lsl #2
    add x4,x3,x2,lsl #2
    add x5,x4,x2,lsl #2
    fmov v30.4s,#1.0
    mov w6,#127
    dup v27.4s,w6
    scvtf v27.4s,v27.4s
.if \kind == 256
    fneg v27.4s,v27.4s
.elseif \kind == 4
    fmov v27.4s,#-0.125
    fmov v29.4s,#8.5
    movi v28.8b,#15
.endif
4:
    .irp i,16,17,18,19,20,21,22,23
    clearvec \i
    .endr
    mov w6,#(\size/8)
5:
.if \kind == 4
    peak 0,0,1,16,17,fmaxnm
    peak 3,2,3,18,19,fmaxnm
    peak 4,4,5,20,21,fmaxnm
    peak 5,6,7,22,23,fmaxnm
.else
    peak 0,0,1,16,17,fmax
    peak 3,2,3,18,19,fmax
    peak 4,4,5,20,21,fmax
    peak 5,6,7,22,23,fmax
.endif
    subs w6,w6,#1
    b.ne 5b
    fmax v16.4s,v16.4s,v17.4s
    fmax v18.4s,v18.4s,v19.4s
    fmax v20.4s,v20.4s,v21.4s
    fmax v22.4s,v22.4s,v23.4s
    fmaxp v16.4s,v16.4s,v18.4s
    fmaxp v20.4s,v20.4s,v22.4s
    fmaxp v31.4s,v16.4s,v20.4s
    .irp i,0,3,4,5
    sub x\i,x\i,#(\size*4)
    .endr
.if \kind != 8
    .set BLOCK_BYTES,(\size*4)
    signed_peak 0,0
    signed_peak 3,1
    signed_peak 4,2
    signed_peak 5,3
.endif
.if \kind == 256
    fcmeq v26.4s,v31.4s,#0
    bit v31.16b,v30.16b,v26.16b
    fdiv v31.4s,v27.4s,v31.4s
    fdiv v25.4s,v30.4s,v31.4s
    bic v31.16b,v31.16b,v26.16b
    bic v25.16b,v25.16b,v26.16b
    str q25,[x1],#16
    add x7,x1,#1024
    mov w6,#16
6:
    group 256
    stp q0,q4,[x1],#32
    saddlp v16.8h,v0.16b
    saddlp v17.8h,v4.16b
    group 256
    stp q0,q4,[x1],#32
    sadalp v16.8h,v0.16b
    sadalp v17.8h,v4.16b
    addp v16.8h,v16.8h,v17.8h
    addp v16.8h,v16.8h,v16.8h
    add x8,x7,#8
    st1 {v16.h}[0],[x7]
    st1 {v16.h}[1],[x8]
    add x8,x8,#8
    st1 {v16.h}[2],[x8]
    add x8,x8,#8
    st1 {v16.h}[3],[x8]
    add x7,x7,#2
    sub w6,w6,#1
    tst w6,#3
    add x8,x7,#24
    csel x7,x8,x7,eq
    cbnz w6,6b
    add x1,x1,#128
.else
.if \kind == 4
    fcmeq v26.4s,v31.4s,#0
    bic v31.16b,v31.16b,v26.16b
    fmul v31.4s,v31.4s,v27.4s
.else
    fdiv v31.4s,v31.4s,v27.4s
.endif
    fcvtn v25.4h,v31.4s
    str d25,[x1],#8
    fcmeq v26.4s,v31.4s,#0
    bit v31.16b,v30.16b,v26.16b
    fdiv v31.4s,v30.4s,v31.4s
    bic v31.16b,v31.16b,v26.16b
.if \kind == 8
    .rept 4
    group 8
    stp q0,q4,[x1],#32
    .endr
.else
    group 4
    mov v16.16b,v0.16b
    mov v17.16b,v4.16b
    group 4
    mov v18.16b,v0.16b
    mov v19.16b,v4.16b
    group 4
    sli v16.16b,v0.16b,#4
    sli v17.16b,v4.16b,#4
    group 4
    sli v18.16b,v0.16b,#4
    sli v19.16b,v4.16b,#4
    stp q16,q17,[x1],#32
    stp q18,q19,[x1],#32
.endif
.endif
    sub x2,x2,#\size
    cmp x2,#\size
    b.ge 4b
9:
finish \name
.endm
quant oxe_w4_q8k,256,256
quant oxe_w4_q80,8,32
quant oxe_w4_q40,4,32

// Four equal-length chunk prefixes. Keep the same four sum chains per
// head, rounding to half BEFORE summing. Constants and evaluation order
// follow ggml_v_expf in the pinned ggml-cpu/vec.h.
.p2align 4
.Lpoly:
    .word 0x4b400000,0x3fb8aa3b,0x3f317200,0x35bfbe8e
    .word 0x3f7ffff6,0x3efffedb,0x3e2aaf33,0x3d2b9f17
    .word 0x3c072010,0x3f800000,0x42fc0000,0
.macro peak4 ptr,m
    ldr q1,[\ptr],#16
    fmul v1.4s,v1.4s,v0.s[0]
    fmax v\m\().4s,v\m\().4s,v1.4s
.endm
.macro exp4 src,dst,m,acc,reg=0
    // GCC contracts scale*x - max in the NEON reference. Rounding
    // before the subtraction changes half weights at non-power-of-two scales.
.if \reg
    mov v7.16b,\src\().16b
.else
    ldr q7,[\src],#16
.endif
    mov v2.16b,v19.16b
    mov v1.16b,v\m\().16b
    fmla v1.4s,v7.4s,v0.s[0]
    fmla v2.4s,v1.4s,v16.s[1]
    fsub v3.4s,v2.4s,v19.4s
    shl v2.4s,v2.4s,#23
    fmls v1.4s,v3.4s,v16.s[2]
    add v2.4s,v2.4s,v28.4s
    dup v4.4s,v17.s[1]
    dup v5.4s,v17.s[3]
    fmls v1.4s,v3.4s,v16.s[3]
    // At x <= 0 every exceptional exponent |n| > 126 underflows
    // to +0 in half, including a masked -inf score.
    facgt v3.4s,v3.4s,v29.4s
    fmla v4.4s,v1.4s,v17.s[2]
    fmla v5.4s,v1.4s,v18.s[0]
    fmul v6.4s,v1.4s,v1.4s
    fmul v1.4s,v1.4s,v17.s[0]
    fmla v4.4s,v5.4s,v6.4s
    fmla v1.4s,v4.4s,v6.4s
    fmla v2.4s,v1.4s,v2.4s
    bic v2.16b,v2.16b,v3.16b
    fcvtn v2.4h,v2.4s
    str d2,[\dst],#8
    fcvtl v2.4s,v2.4h
    fadd v\acc\().4s,v\acc\().4s,v2.4s
.endm
entry oxe_w4_chunk4
    lsl x1,x1,#2
    lsl x3,x3,#1
    mov x7,x0
    add x8,x7,x1
    add x9,x8,x1
    add x10,x9,x1
    mov w11,w4
    movi v20.4s,#0xff,lsl #24
    movi v1.4s,#0x80,lsl #16
    orr v20.16b,v20.16b,v1.16b
    mov v21.16b,v20.16b
    mov v22.16b,v20.16b
    mov v23.16b,v20.16b
1:
    peak4 x7,20
    peak4 x8,21
    peak4 x9,22
    peak4 x10,23
    subs w11,w11,#4
    b.ne 1b
    .irp i,20,21,22,23
    fmaxv s\i,v\i\().4s
    str s\i,[x5],#4
    fneg s\i,s\i
    dup v\i\().4s,v\i\().s[0]
    .endr
    mov x7,x0
    add x8,x7,x1
    add x9,x8,x1
    add x10,x9,x1
    add x12,x2,x3
    add x13,x12,x3
    add x14,x13,x3
    adr x15,.Lpoly
    ld1 {v16.4s,v17.4s,v18.4s},[x15]
    dup v19.4s,v16.s[0]
    dup v28.4s,v18.s[1]
    dup v29.4s,v18.s[2]
    movi v24.4s,#0
    movi v25.4s,#0
    movi v26.4s,#0
    movi v27.4s,#0
2:
    exp4 x7,x2,20,24
    exp4 x8,x12,21,25
    exp4 x9,x13,22,26
    exp4 x10,x14,23,27
    subs w4,w4,#4
    b.ne 2b
    faddp v24.4s,v24.4s,v25.4s
    faddp v26.4s,v26.4s,v27.4s
    faddp v24.4s,v24.4s,v26.4s
    str q24,[x6]
finish oxe_w4_chunk4
#include "oxe_wave6_attention.S"

// Final online-softmax merge. Keep 16 output channels live across
// chunks, skipping empty/underflowed chunks before reading their parts.
entry oxe_w4_merge
    lsl x2,x2,#2
1:
    mov w7,w0
    mov x8,x1
    mov x9,x3
    movi v16.4s,#0
    movi v17.4s,#0
    movi v18.4s,#0
    movi v19.4s,#0
2:
    ldr s1,[x9],#4
    fcmp s1,#0.0
    b.eq 3f
    ldp q2,q3,[x8]
    ldp q4,q5,[x8,#32]
    fmla v16.4s,v2.4s,v1.s[0]
    fmla v17.4s,v3.4s,v1.s[0]
    fmla v18.4s,v4.4s,v1.s[0]
    fmla v19.4s,v5.4s,v1.s[0]
3:
    add x8,x8,x2
    subs w7,w7,#1
    b.ne 2b
    ldp q2,q3,[x4]
    ldp q4,q5,[x4,#32]
    fmul v16.4s,v16.4s,v0.s[0]
    fmul v17.4s,v17.4s,v0.s[0]
    fmul v18.4s,v18.4s,v0.s[0]
    fmul v19.4s,v19.4s,v0.s[0]
    fmul v16.4s,v16.4s,v2.4s
    fmul v17.4s,v17.4s,v3.4s
    fmul v18.4s,v18.4s,v4.4s
    fmul v19.4s,v19.4s,v5.4s
    stp q16,q17,[x5]
    stp q18,q19,[x5,#32]
    add x1,x1,#64
    add x4,x4,#64
    add x5,x5,#64
    subs w6,w6,#16
    b.ne 1b
finish oxe_w4_merge

// Sampling. Retain the ordered Rust f64 sum and scalar libm expf.
entry oxe_w4_scaled_max
    mov w2,#0xff800000
    dup v1.4s,w2
    mov v2.16b,v1.16b
    cmp x1,#8
    b.lo 2f
1:
    ldp q3,q4,[x0],#32
    fmul v3.4s,v3.4s,v0.s[0]
    fmul v4.4s,v4.4s,v0.s[0]
    fmaxnm v1.4s,v1.4s,v3.4s
    fmaxnm v2.4s,v2.4s,v4.4s
    sub x1,x1,#8
    cmp x1,#8
    b.hs 1b
2:
    fmaxnm v1.4s,v1.4s,v2.4s
    fmaxnmv s1,v1.4s
    cbz x1,4f
3:
    ldr s2,[x0],#4
    fmul s2,s2,s0
    fmaxnm s1,s1,s2
    subs x1,x1,#1
    b.ne 3b
4:
    fmov s0,s1
finish oxe_w4_scaled_max

entry oxe_w4_normalize
    cmp x1,#8
    b.lo 2f
1:
    ldp q1,q2,[x0]
    fmul v1.4s,v1.4s,v0.s[0]
    fmul v2.4s,v2.4s,v0.s[0]
    stp q1,q2,[x0],#32
    sub x1,x1,#8
    cmp x1,#8
    b.hs 1b
2:
    cbz x1,4f
3:
    ldr s1,[x0]
    fmul s1,s1,s0
    str s1,[x0],#4
    subs x1,x1,#1
    b.ne 3b
4:
finish oxe_w4_normalize

// Return the first element above the current top-k floor. The caller
// updates the floor and preserves the original minimum-slot tie rule.
entry oxe_w4_above
    mov x2,#0
    dup v0.4s,v0.s[0]
    cmp x1,#8
    b.lo 2f
1:
    ldp q1,q2,[x0],#32
    fcmgt v1.4s,v1.4s,v0.4s
    fcmgt v2.4s,v2.4s,v0.4s
    uzp1 v1.8h,v1.8h,v2.8h
    xtn v1.8b,v1.8h
    fmov x3,d1
    cbnz x3,5f
    add x2,x2,#8
    sub x1,x1,#8
    cmp x1,#8
    b.hs 1b
2:
    cbz x1,4f
3:
    ldr s1,[x0],#4
    fcmp s1,s0
    b.gt 4f
    add x2,x2,#1
    subs x1,x1,#1
    b.ne 3b
4:
    mov x0,x2
    ret
5:
    rbit x3,x3
    clz x3,x3
    add x0,x2,x3,lsr #3
finish oxe_w4_above

// DFlash2's common k=16. The two caller-owned arrays persist across
// ranges. Recompute the first minimum slot after every replacement.
// Skip a group of eight only when NO lane beats the current floor.
#include "oxe_w4_top64.S"

entry oxe_w4_top16
    mov x5,#0
1:
    ldp q1,q2,[x3]
    ldp q3,q4,[x3,#32]
    fmin v5.4s,v1.4s,v2.4s
    fmin v6.4s,v3.4s,v4.4s
    fmin v5.4s,v5.4s,v6.4s
    fminv s0,v5.4s
    dup v0.4s,v0.s[0]
    fcmeq v1.4s,v1.4s,v0.4s
    fcmeq v2.4s,v2.4s,v0.4s
    fcmeq v3.4s,v3.4s,v0.4s
    fcmeq v4.4s,v4.4s,v0.4s
    uzp1 v1.8h,v1.8h,v2.8h
    uzp1 v3.8h,v3.8h,v4.8h
    uzp1 v1.16b,v1.16b,v3.16b
    shrn v1.8b,v1.8h,#4
    fmov x6,d1
    rbit x6,x6
    clz x6,x6
2:
    sub x7,x1,x5
    cmp x7,#8
    b.lo 4f
    add x8,x0,x5,lsl #2
    ldp q1,q2,[x8]
    fcmgt v1.4s,v1.4s,v0.4s
    fcmgt v2.4s,v2.4s,v0.4s
    uzp1 v1.8h,v1.8h,v2.8h
    xtn v1.8b,v1.8h
    fmov x8,d1
    cbnz x8,3f
    add x5,x5,#8
    b 2b
3:
    rbit x8,x8
    clz x8,x8
    add x5,x5,x8,lsr #3
4:
    cmp x5,x1
    b.hs 6f
    ldr s1,[x0,x5,lsl #2]
    add x8,x2,x5
    add x5,x5,#1
    fcmp s1,s0
    b.le 4b
    str s1,[x3,x6]
    str w8,[x4,x6]
    b 1b
6:
finish oxe_w4_top16

// Ordered prefix sums. Never insert an extra rounding at the exclusion.
entry oxe_w4_cdf
    mov x3,#0
    movi v1.4s,#0
    dup v0.4s,v0.s[0]
    mov x4,x1
    cmp x2,x1
    csel x1,x2,x1,lo
    mov x5,#0
1:
    sub x6,x1,x3
    cmp x6,#4
    b.lo 3f
2:
    // In one positive normal binade, a nonnegative addend advances the
    // significand by a fixed number of ULPs, except at half-ULP ties.
    // Probe both parities at the binade floor. A tie makes the rounded
    // results equal or two ULPs apart instead of one. Reject the entire
    // group on a tie, a negative or large input, an exponent change, or
    // crossing the target. Monotonicity then proves every skipped prefix
    // stayed in this binade and below or equal to the target.
    cmp x6,#64
    b.lo .Lordered
    fmov w8,s1
    and w9,w8,#0xff800000
    cbz w9,.Lordered
    // Restrict the accelerated scan to ordinary probabilities (sum < 1).
    mov w10,#0x3f800000
    cmp w9,w10
    b.hs .Lordered
    dup v16.4s,w9
    add w10,w9,#1
    dup v17.4s,w10
    movi v18.4s,#0
    movi v19.4s,#0
    movi v20.4s,#0
    movi v21.4s,#1
    .irp off,0,32,64,96,128,160,192,224
    ldp q2,q3,[x0,#\off]
    fadd v4.4s,v16.4s,v2.4s
    fadd v5.4s,v16.4s,v3.4s
    fadd v6.4s,v17.4s,v2.4s
    fadd v7.4s,v17.4s,v3.4s
    umax v2.4s,v2.4s,v3.4s
    sub v6.4s,v6.4s,v4.4s
    sub v7.4s,v7.4s,v5.4s
    add v4.4s,v4.4s,v5.4s
    umax v18.4s,v18.4s,v2.4s
    sub v6.4s,v6.4s,v21.4s
    sub v7.4s,v7.4s,v21.4s
    add v19.4s,v19.4s,v4.4s
    orr v6.16b,v6.16b,v7.16b
    orr v20.16b,v20.16b,v6.16b
    .endr
    cmhs v18.4s,v18.4s,v16.4s
    orr v20.16b,v20.16b,v18.16b
    umaxv s20,v20.4s
    addv s19,v19.4s
    fmov w10,s20
    fmov w11,s19
    cbnz w10,.Lordered
    // Subtract the 64 copies of the floor modulo 2^32. The remaining
    // increments sum to at most 64 * 2^23, so the delta cannot wrap.
    sub w11,w11,w9,lsl #6
    add w11,w11,w8
    eor w10,w11,w9
    lsr w10,w10,#23
    cbnz w10,.Lordered
    fmov s2,w11
    fcmp s2,s0
    b.hi .Lordered
    fmov s1,s2
    add x0,x0,#256
    add x3,x3,#64
    sub x5,x3,#1
    b 1b
.Lordered:
    ldp s2,s3,[x0]
    ldp s4,s5,[x0,#8]
    add x0,x0,#16
    fadd s2,s1,s2
    fadd s3,s2,s3
    fadd s4,s3,s4
    zip1 v2.4s,v2.4s,v3.4s
    fadd s1,s4,s5
    zip1 v4.4s,v4.4s,v1.4s
    zip1 v2.2d,v2.2d,v4.2d
    fcmgt v2.4s,v2.4s,v0.4s
    xtn v2.4h,v2.4s
    fmov x7,d2
    cbnz x7,6f
    add x3,x3,#4
    sub x5,x3,#1
    sub x6,x1,x3
    cmp x6,#4
    b.hs 2b
3:
    cbz x6,4f
    ldr s2,[x0],#4
    fadd s1,s1,s2
    mov x5,x3
    fcmp s1,s0
    b.gt 5f
    add x3,x3,#1
    sub x6,x6,#1
    b 3b
4:
    cmp x1,x4
    b.eq 5f
    add x0,x0,#4
    add x3,x3,#1
    mov x1,x4
    b 1b
5:
    mov x0,x5
    ret
6:
    rbit x7,x7
    clz x7,x7
    add x0,x3,x7,lsr #4
finish oxe_w4_cdf
#endif
OXE_STACK_NOTE
