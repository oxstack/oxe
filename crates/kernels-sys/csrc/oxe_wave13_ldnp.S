#include "oxe_asm_macros.h"
// Wave 13, adapted from Wave 12 (21724c6) Q4_K/Q6_K panel arithmetic.
// AAPCS64 leaf kernels. Same arguments as oxe_vl_*_1lane.
// Fixed K=512 specializations save d12..d15 for activation metadata.
.text
.macro start name,fixed
.p2align 6
OXE_FUNC_BEGIN(\name)
OXE_SYM(\name):
.if \fixed
    // Fixed down ABI: panels, activation, output, groups.
    mov w4,w3
    mov x3,x1
    mov x1,x2
    mov x2,x0
    stp d12,d13,[sp,#-32]!
    stp d14,d15,[sp,#16]
    ldr s14,[x3]
    ldr s15,[x3,#292]
.else
    cmp w0,#0
    b.lt 9f
    asr w0,w0,#8
    asr w4,w4,#3
    cmp w4,#0
    b.le 9f
.endif
.endm
.macro finish13 name,fixed
9:
.if \fixed
    ldp d14,d15,[sp,#16]
    ldp d12,d13,[sp],#32
.endif
    ret
OXE_FUNC_END(\name)
.endm

// The x8 packing places 8 bytes per row in each stripe. Compare
// two-row D pairs (join before SDOT) with four-row Q pairs.
// Linux production kernels keep expert panels temporal for reuse across tokens.
#if !defined(WAVE13_TEST) && defined(__linux__) && defined(__ARM_FEATURE_MATMUL_INT8) && !defined(KERNELS_SYS_APPLE_LINUX)
#define OXE_W13_PAIR ldp
#define OXE_W13_PREFETCH pldl1keep
#else
#define OXE_W13_PAIR ldnp
#define OXE_W13_PREFETCH pldl1strm
#endif
.macro cold a,b,base,off,tmp=23
.if rows == 2
    OXE_W13_PAIR d\a,d\tmp,[\base,#\off]
    ins v\a\().d[1],v\tmp\().d[0]
    OXE_W13_PAIR d\b,d\tmp,[\base,#(\off+16)]
    ins v\b\().d[1],v\tmp\().d[0]
.elseif rows == 0 || rows == 1
    ldp q\a,q\b,[\base,#\off]
.else
    OXE_W13_PAIR q\a,q\b,[\base,#\off]
.endif
.endm

// Four independent row pairs, with separate chains for the two nibbles.
.macro nibble r,a,b
    and v23.16b,v\r\().16b,v30.16b
    ushr v\r\().16b,v\r\().16b,#4
    sdot v\a\().4s,v23.16b,v21.16b
    sdot v\b\().4s,v\r\().16b,v22.16b
.endm
.macro stripe off
    cold 17,18,x8,\off
    ld1r {v21.2d},[x6],#8
    cold 19,20,x8,(\off+32)
    ld1r {v22.2d},[x7],#8
    nibble 17,1,5
    nibble 18,2,6
    nibble 19,3,7
    nibble 20,4,16
.endm

// Q5_K reuses its 256-byte high plane four times. Keep those loads
// temporal. Immediate shift selects bits (0,1), (2,3), (4,5), (6,7) in turn.
.macro five r,h,a,b
.if step13 != 0
    ushr v\h\().16b,v\h\().16b,#(2*step13)
.endif
    and v23.16b,v\h\().16b,v30.16b
    and v\h\().16b,v\h\().16b,v31.16b
    shl v\h\().16b,v\h\().16b,#3
    sri v\h\().16b,v\r\().16b,#4
    sli v\r\().16b,v23.16b,#4
    sdot v\a\().4s,v\r\().16b,v21.16b
    sdot v\b\().4s,v\h\().16b,v22.16b
.endm
.macro stripe5 off
    ld1r {v21.2d},[x6],#8
    ld1r {v22.2d},[x7],#8
    cold 17,18,x8,\off
    ldp q19,q20,[x13,#\off]
    five 17,19,1,5
    five 18,20,2,6
    cold 17,18,x8,(\off+32)
    ldp q19,q20,[x13,#(\off+32)]
    five 17,19,3,7
    five 18,20,4,16
.endm

.macro asymmetric name,bits,fixed=0
start \name,\fixed
.if \bits == 5
    movi v30.16b,#1
    movi v31.16b,#2
.else
    movi v30.16b,#15
.endif
    adr x11,.Ltables
.if \fixed
    add x6,x3,#260
    ldp q12,q0,[x6]
    addp v12.8h,v12.8h,v0.8h
    add x6,x6,#292
    ldp q13,q0,[x6]
    addp v13.8h,v13.8h,v0.8h
.endif
1:  mov x5,x3
.if !\fixed
    mov w10,w0
.endif
    movi v26.4s,#0
    movi v27.4s,#0
.if !\fixed
    cbz w10,4f
.endif
.set block13,0
.rept (1+\fixed)
2:  ldr q17,[x2]
.if \fixed
    .if block13
    fmov s18,s15
    .else
    fmov s18,s14
    .endif
.else
    ldr s18,[x5]
.endif
    add x6,x5,#4
    add x7,x6,#32
.if \fixed
    .if rows != 1
    prfm OXE_W13_PREFETCH,[x2,#2304]
    .endif
    .if block13
    mov v0.16b,v13.16b
    .else
    mov v0.16b,v12.16b
    .endif
.else
    ldp q0,q19,[x6,#256]
    addp v0.8h,v0.8h,v19.8h
.endif
    fcvtl v28.4s,v17.4h
    fcvtl2 v29.4s,v17.8h
    fmul v28.4s,v28.4s,v18.s[0]
    fmul v29.4s,v29.4s,v18.s[0]
.if \bits == 5
    ldr q17,[x2,#16]
    fcvtl v24.4s,v17.4h
    fcvtl2 v25.4s,v17.8h
    fmul v24.4s,v24.4s,v18.s[0]
    fmul v25.4s,v25.4s,v18.s[0]
.else
    movi v24.4s,#0
    movi v25.4s,#0
.endif
    add x8,x2,#128
.if \bits == 5
    mov x13,x8
    add x8,x8,#256
.endif
    add x9,x2,#32
.if \bits == 4
    mov w12,#4
3:
.endif
.set step13,0
// Q5 unrolls all four steps to use immediate shifts and keep dmin
// live in v24/v25. Q4 uses those registers for the block bias.
.rept (1 + 3*(\bits-4))
    .irp reg,v1.4s,v2.4s,v3.4s,v4.4s,v5.4s,v6.4s,v7.4s,v16.4s
    movi \reg,#0
    .endr
.if \bits == 5
    stripe5 0
    stripe5 64
    stripe5 128
    stripe5 192
.else
.if rows == 0
    prfm OXE_W13_PREFETCH,[x8,#1152]
.endif
.if \fixed && (rows != 1)
    prfm OXE_W13_PREFETCH,[x8,#2304]
.endif
    stripe 0
    stripe 64
.if \fixed && (rows != 1)
    prfm OXE_W13_PREFETCH,[x8,#2432]
.endif
    stripe 128
    stripe 192
.endif
    // Gather two 12-byte scale records. Each final byte supplies
    // two low nibbles, with bits 4..5 from the first eight bytes.
    ldr q17,[x9],#16
    ldr d18,[x9],#8
    ldp q19,q20,[x11]
    ldr q21,[x11,#32]
    addp v1.4s,v1.4s,v2.4s
    addp v3.4s,v3.4s,v4.4s
    addp v5.4s,v5.4s,v6.4s
    addp v7.4s,v7.4s,v16.4s
    tbl v19.16b,{v17.16b,v18.16b},v19.16b
    tbl v20.16b,{v17.16b,v18.16b},v20.16b
    movi v22.16b,#63
    ushr v23.16b,v19.16b,#6
    ushl v20.16b,v20.16b,v21.16b
    and v19.16b,v19.16b,v22.16b
    sli v20.16b,v23.16b,#4
    trn1 v17.4s,v19.4s,v20.4s
    trn2 v18.4s,v19.4s,v20.4s
    ushll v19.8h,v17.8b,#0
    ushll2 v20.8h,v17.16b,#0
    ushll v21.8h,v18.8b,#0
    ushll2 v22.8h,v18.16b,#0
    ushll v2.4s,v19.4h,#0
    ushll2 v4.4s,v19.8h,#0
    ushll v6.4s,v20.4h,#0
    ushll2 v16.4s,v20.8h,#0
    mul v1.4s,v1.4s,v2.4s
    mul v3.4s,v3.4s,v4.4s
    mul v5.4s,v5.4s,v6.4s
    mul v7.4s,v7.4s,v16.4s
.if \bits == 5
    smull v2.4s,v21.4h,v0.h[0]
    smull2 v4.4s,v21.8h,v0.h[0]
    smlal v2.4s,v22.4h,v0.h[1]
    smlal2 v4.4s,v22.8h,v0.h[1]
.else
    smlal v24.4s,v21.4h,v0.h[0]
    smlal2 v25.4s,v21.8h,v0.h[0]
    smlal v24.4s,v22.4h,v0.h[1]
    smlal2 v25.4s,v22.8h,v0.h[1]
.endif
    ext v0.16b,v0.16b,v0.16b,#4
    scvtf v1.4s,v1.4s
    scvtf v3.4s,v3.4s
    scvtf v5.4s,v5.4s
    scvtf v7.4s,v7.4s
    add x6,x6,#32
    add x7,x7,#32
    add x8,x8,#256
    fmla v26.4s,v28.4s,v1.4s
    fmla v27.4s,v29.4s,v3.4s
    fmla v26.4s,v28.4s,v5.4s
    fmla v27.4s,v29.4s,v7.4s
.if \bits == 5
    // Q5 minimum correction rounds after each pair of sub-blocks.
    scvtf v2.4s,v2.4s
    scvtf v4.4s,v4.4s
    fmul v2.4s,v24.4s,v2.4s
    fmul v4.4s,v25.4s,v4.4s
    fsub v26.4s,v26.4s,v2.4s
    fsub v27.4s,v27.4s,v4.4s
.endif
.set step13,step13+1
.endr
.if \bits == 4
    subs w12,w12,#1
    b.ne 3b
    ldr q17,[x2,#16]
.if \fixed
    .if block13
    fmov s18,s15
    .else
    fmov s18,s14
    .endif
.else
    ldr s18,[x5]
.endif
    scvtf v24.4s,v24.4s
    scvtf v25.4s,v25.4s
    fcvtl v28.4s,v17.4h
    fcvtl2 v29.4s,v17.8h
    fmul v28.4s,v28.4s,v18.s[0]
    fmul v29.4s,v29.4s,v18.s[0]
    fmul v24.4s,v24.4s,v28.4s
    fmul v25.4s,v25.4s,v29.4s
    fsub v26.4s,v26.4s,v24.4s
    fsub v27.4s,v27.4s,v25.4s
.endif
    add x5,x5,#292
    mov x2,x8
.if !\fixed
    subs w10,w10,#1
    b.ne 2b
.endif
.set block13,block13+1
.endr
4:  stp q26,q27,[x1],#32
    subs w4,w4,#1
    b.ne 1b
finish13 \name,\fixed
.endm
.p2align 4
.Ltables:
.byte 0,1,2,3,4,5,6,7,12,13,14,15,16,17,18,19
.byte 8,9,10,11,8,9,10,11,20,21,22,23,20,21,22,23
.byte 0,0,0,0,-4,-4,-4,-4,0,0,0,0,-4,-4,-4,-4

// Carry 4*(code-32) in int8. The top two bits come from the
// sign-flipped high plane. This avoids per-byte sign extension.
// 256 * 128 * 128 * 128 = 2^29 bounds the scaled int32 sum.
// SCVTF #2 cancels the exact factor before the original FP fold.
.macro sixpair off,shift,a,b,c,d,lo,hi,paired=0
    cold 16,17,x6,(\lo+\off),28
    ldp q18,q19,[x7,#(\hi+\off)]
    eor v18.16b,v18.16b,v31.16b
    eor v19.16b,v19.16b,v31.16b
    shl v20.16b,v16.16b,#2
    shl v21.16b,v17.16b,#2
.if \shift == 0
    sli v20.16b,v18.16b,#6
    sli v21.16b,v19.16b,#6
    shl v18.16b,v18.16b,#2
    shl v19.16b,v19.16b,#2
.else
    ushr v28.16b,v18.16b,#2
    ushr v29.16b,v19.16b,#2
    sli v20.16b,v28.16b,#6
    sli v21.16b,v29.16b,#6
.endif
    sri v18.16b,v16.16b,#2
    sri v19.16b,v17.16b,#2
    and v18.16b,v18.16b,v30.16b
    and v19.16b,v19.16b,v30.16b
.if \paired
    smmla v\c\().4s,v18.16b,v23.16b
    smmla v\d\().4s,v19.16b,v23.16b
    smmla v\a\().4s,v20.16b,v22.16b
    smmla v\b\().4s,v21.16b,v22.16b
.else
    sdot v\c\().4s,v18.16b,v23.16b
    sdot v\d\().4s,v19.16b,v23.16b
    sdot v\a\().4s,v20.16b,v22.16b
    sdot v\b\().4s,v21.16b,v22.16b
.endif
.endm
.macro sixgroup shift,lo=0,hi=0
    ld1r {v22.2d},[x8],#8
    ld1r {v23.2d},[x9],#8
    .irp reg,v0.4s,v1.4s,v2.4s,v3.4s,v4.4s,v5.4s,v6.4s,v7.4s
    movi \reg,#0
    .endr
    sixpair 0,\shift,0,1,4,5,\lo,\hi
    sixpair 32,\shift,2,3,6,7,\lo,\hi
    ld1r {v22.2d},[x8],#8
    ld1r {v23.2d},[x9],#8
    sixpair 64,\shift,0,1,4,5,\lo,\hi
    sixpair 96,\shift,2,3,6,7,\lo,\hi
    ldr d16,[x11,#32]
    ldr d17,[x11],#8
    addp v0.4s,v0.4s,v1.4s
    addp v2.4s,v2.4s,v3.4s
    addp v4.4s,v4.4s,v5.4s
    addp v6.4s,v6.4s,v7.4s
    sshll v16.8h,v16.8b,#0
    sshll v17.8h,v17.8b,#0
    sshll v1.4s,v17.4h,#0
    sshll2 v3.4s,v17.8h,#0
    sshll v5.4s,v16.4h,#0
    sshll2 v7.4s,v16.8h,#0
    mla v24.4s,v0.4s,v1.4s
    mla v25.4s,v2.4s,v3.4s
    mla v24.4s,v4.4s,v5.4s
    mla v25.4s,v6.4s,v7.4s
.if rows == 0
    prfm pldl1keep,[x6,#1680]
    add x6,x6,#128
    add x7,x7,#128
.endif
.endm
.macro six name,fixed=0
start \name,\fixed
    movi v31.16b,#170
    movi v30.16b,#252
1:  mov x5,x3
.if !\fixed
    mov w10,w0
.endif
    movi v26.4s,#0
    movi v27.4s,#0
.if !\fixed
    cbz w10,4f
.endif
.set block13,0
.rept (1+\fixed)
2:
.if \fixed && (rows != 1)
    prfm OXE_W13_PREFETCH,[x2,#3360]
    prfm OXE_W13_PREFETCH,[x2,#3488]
.endif
    add x6,x2,#144
    add x7,x2,#1168
    add x8,x5,#4
    add x9,x8,#64
    add x11,x2,#16
    movi v24.4s,#0
    movi v25.4s,#0
.if rows == 0
    mov w12,#2
3:
    sixgroup 0
    sixgroup 0
    sub x7,x7,#256
    sixgroup 2
    sixgroup 2
    add x8,x8,#64
    add x9,x9,#64
    add x11,x11,#32
    subs w12,w12,#1
    b.ne 3b
.else
    // One 512-byte low half shares 256 high bytes. Encode all four
    // displacements in the paired loads and advance only between halves.
    .irp half,0,1
.if \fixed && (rows != 1)
    prfm OXE_W13_PREFETCH,[x2,#(3616+768*\half)]
.endif
    sixgroup 0,0,0
.if \fixed && (rows != 1)
    prfm OXE_W13_PREFETCH,[x2,#(3744+768*\half)]
    prfm OXE_W13_PREFETCH,[x2,#(3872+768*\half)]
.endif
    sixgroup 0,128,128
.if \fixed && (rows != 1)
    prfm OXE_W13_PREFETCH,[x2,#(4000+768*\half)]
.endif
    sixgroup 2,256,0
.if \fixed && (rows != 1)
    prfm OXE_W13_PREFETCH,[x2,#(4128+768*\half)]
    prfm OXE_W13_PREFETCH,[x2,#(4256+768*\half)]
.endif
    sixgroup 2,384,128
    .if \half == 0
    add x6,x6,#512
    add x7,x7,#256
    add x8,x8,#64
    add x9,x9,#64
    add x11,x11,#32
    .endif
    .endr
.endif
    ldr q17,[x2]
.if \fixed
    .if block13
    fmov s18,s15
    .else
    fmov s18,s14
    .endif
.else
    ldr s18,[x5]
.endif
    add x5,x5,#292
    scvtf v24.4s,v24.4s,#2
    scvtf v25.4s,v25.4s,#2
    fcvtl v28.4s,v17.4h
    fcvtl2 v29.4s,v17.8h
    fmul v28.4s,v28.4s,v18.s[0]
    fmul v29.4s,v29.4s,v18.s[0]
    fmul v24.4s,v24.4s,v28.4s
    fmul v25.4s,v25.4s,v29.4s
    fadd v26.4s,v26.4s,v24.4s
    fadd v27.4s,v27.4s,v25.4s
    add x2,x2,#1680
.if !\fixed
    subs w10,w10,#1
    b.ne 2b
.endif
.set block13,block13+1
.endr
4:  stp q26,q27,[x1],#32
    subs w4,w4,#1
    b.ne 1b
finish13 \name,\fixed
.endm

#ifndef CPM5_FIXED
// Width 0 restores the Wave 12 prefetch schedule for Q4/Q6.
// Q5 has no Wave 12 leaf, so its control changes only LDNP to LDP.
#ifdef WAVE13_TEST
.irp width,0,2,4
#else
.irp width,4
#endif
.set rows,\width
    asymmetric oxe_w13_q4_\width,4
    asymmetric oxe_w13_q5_\width,5
    six oxe_w13_q6_\width
.endr
#ifdef __linux__
.set rows,1
    asymmetric oxe_w13_q4_keep,4
asymmetric oxe_w13_q5_keep,5
    six oxe_w13_q6_keep
#endif

OXE_STACK_NOTE
#endif

#undef OXE_W13_PAIR
#undef OXE_W13_PREFETCH
