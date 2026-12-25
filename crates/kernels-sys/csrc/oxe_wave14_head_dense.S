#if defined(__linux__) && defined(__ARM_FEATURE_MATMUL_INT8) && !defined(KERNELS_SYS_APPLE_LINUX) && !defined(WAVE14_TRIAL) && !defined(WAVE14_VERIFY)
#define OXE_DECODE_PAIR ldp
#define OXE_DECODE_PREFETCH pldl1keep
#else
#define OXE_DECODE_PAIR ldnp
#define OXE_DECODE_PREFETCH pldl1strm
#endif
#include "oxe_asm_macros.h"
// Wave 14. Decode ABI matches oxe_vl_*_1lane (K, out, weights, act, N).
// Verify trials take output and activation pointer arrays and a sixth M argument.
// Asymmetric arithmetic adapted from Waves 12 and 13 (e827973).
// Walk panels outside lanes so a repeated panel fits in L1. Only touch
// complete panels. x14 = lane index, x15 = output byte offset.
.text
.macro start name,kshift,rshift
.p2align 6
OXE_FUNC_BEGIN(\name)
OXE_SYM(\name):
    cmp w0,#0
    b.lt 9f
    lsr w0,w0,#\kshift
    asr w4,w4,#\rshift
    cmp w4,#0
    b.le 9f
#ifdef WAVE14_VERIFY
    cmp w5,#1
    b.lt 9f
    mov x16,x1
    uxtw x17,w5
    mov x15,#0
1:  mov x14,#0
    mov x12,x2
5:  mov x2,x12
    ldr x5,[x3,x14,lsl #3]
    ldr x1,[x16,x14,lsl #3]
    add x1,x1,x15
#else
1:  mov x5,x3
#endif
.endm
.macro finish14 name,bytes=32
#ifdef WAVE14_VERIFY
    add x14,x14,#1
    cmp x14,x17
    b.lo 5b
    add x15,x15,#\bytes
#else
    add x1,x1,#\bytes
#endif
    subs w4,w4,#1
    b.ne 1b
9:  ret
OXE_FUNC_END(\name)
.endm

// Four independent row pairs, with separate chains for the two nibbles.
.macro nibble r,a,b
    and v23.16b,v\r\().16b,v30.16b
    ushr v\r\().16b,v\r\().16b,#4
    sdot v\a\().4s,v23.16b,v21.16b
    sdot v\b\().4s,v\r\().16b,v22.16b
.endm
.macro stripe off
.if q4_temporal
    ldp q17,q18,[x8,#\off]
    ld1r {v21.2d},[x6],#8
    ldp q19,q20,[x8,#(\off+32)]
.else
    OXE_DECODE_PAIR q17,q18,[x8,#\off]
    ld1r {v21.2d},[x6],#8
    OXE_DECODE_PAIR q19,q20,[x8,#(\off+32)]
.endif
    ld1r {v22.2d},[x7],#8
    nibble 17,1,5
    nibble 18,2,6
    nibble 19,3,7
    nibble 20,4,16
.endm

// Q5_K reuses its 256-byte high plane four times. Keep those loads
// temporal. Immediate shift selects bits (0,1), (2,3), (4,5), (6,7) in turn.
.macro five r,h,a,b
.if step14 == 0
    and v23.16b,v\h\().16b,v30.16b
.else
    ushr v23.16b,v\h\().16b,#(2*step14)
    and v23.16b,v23.16b,v30.16b
.endif
.if step14 < 2
    shl v\h\().16b,v\h\().16b,#(3-2*step14)
.else
    ushr v\h\().16b,v\h\().16b,#(2*step14-3)
.endif
    and v\h\().16b,v\h\().16b,v31.16b
    sri v\h\().16b,v\r\().16b,#4
    sli v\r\().16b,v23.16b,#4
    sdot v\a\().4s,v\r\().16b,v21.16b
    sdot v\b\().4s,v\h\().16b,v22.16b
.endm
.macro stripe5 off
    ld1r {v21.2d},[x6],#8
    ld1r {v22.2d},[x7],#8
    OXE_DECODE_PAIR q17,q18,[x8,#\off]
    ldp q19,q20,[x13,#\off]
    five 17,19,1,5
    five 18,20,2,6
    OXE_DECODE_PAIR q17,q18,[x8,#(\off+32)]
    ldp q19,q20,[x13,#(\off+32)]
    five 17,19,3,7
    five 18,20,4,16
.endm

.macro asymmetric name,bits,stream=1,fused_min=0,temporal=0
.set q4_temporal,\temporal
start \name,8,3
.if \bits == 5
    movi v30.16b,#1
    movi v31.16b,#16
.else
    movi v30.16b,#15
.endif
    adr x11,.Ltables
    mov w10,w0
    movi v26.4s,#0
    movi v27.4s,#0
    cbz w10,4f
2:  ldr q17,[x2]
#ifdef __linux__
    .if (\bits == 4) && \stream
    .set hint,1152
    .rept 9
    prfm OXE_DECODE_PREFETCH,[x2,#hint]
    .set hint,hint+128
    .endr
    .endif
#endif
    ldr s18,[x5]
    add x6,x5,#4
    add x7,x6,#32
    ldp q0,q19,[x6,#256]
    fcvtl v28.4s,v17.4h
    fcvtl2 v29.4s,v17.8h
    addp v0.8h,v0.8h,v19.8h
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
.set step14,0
// Q5 unrolls all four steps to use immediate shifts and keep dmin
// live in v24/v25. Q4 uses those registers for the block bias.
.rept 4
    .irp reg,v1.4s,v2.4s,v3.4s,v4.4s,v5.4s,v6.4s,v7.4s,v16.4s
    movi \reg,#0
    .endr
.if \bits == 5
    stripe5 0
    stripe5 64
    stripe5 128
    stripe5 192
.else
    stripe 0
    stripe 64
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
.if \fused_min
    fmls v26.4s,v24.4s,v2.4s
    fmls v27.4s,v25.4s,v4.4s
.else
    fmul v2.4s,v24.4s,v2.4s
    fmul v4.4s,v25.4s,v4.4s
    fsub v26.4s,v26.4s,v2.4s
    fsub v27.4s,v27.4s,v4.4s
.endif
.endif
.set step14,step14+1
.endr
.if \bits == 4
    ldr q17,[x2,#16]
    ldr s18,[x5]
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
    subs w10,w10,#1
    b.ne 2b
4:  stp q26,q27,[x1]
finish14 \name
.endm
.p2align 4
.Ltables:
.byte 0,1,2,3,4,5,6,7,12,13,14,15,16,17,18,19
.byte 8,9,10,11,8,9,10,11,20,21,22,23,20,21,22,23
.byte 0,0,0,0,-4,-4,-4,-4,0,0,0,0,-4,-4,-4,-4

asymmetric oxe_w14_q4,4
asymmetric oxe_w14_q5,5

// Carry 4*(code-32) in int8. The top two bits come from the
// sign-flipped high plane. This avoids per-byte sign extension.
// 256 * 128 * 128 * 128 = 2^29 bounds the scaled int32 sum.
// SCVTF #2 cancels the exact factor before the original FP fold.
.macro sixpair off,shift,a,b,c,d,lo,hi
    .if apple_q6 || q6_temporal
    ldp q16,q17,[x6,#(\lo+\off)]
    .else
    OXE_DECODE_PAIR q16,q17,[x6,#(\lo+\off)]
    .endif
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
    sdot v\c\().4s,v18.16b,v23.16b
    sdot v\d\().4s,v19.16b,v23.16b
    sdot v\a\().4s,v20.16b,v22.16b
    sdot v\b\().4s,v21.16b,v22.16b
.endm
.macro sixgroup shift,lo,hi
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

.endm
.macro sixkernel name,apple,stream=1,temporal=0
.set apple_q6,\apple
.set q6_temporal,\temporal
start \name,8,3
    movi v31.16b,#170
    movi v30.16b,#252
    mov w10,w0
    movi v26.4s,#0
    movi v27.4s,#0
    cbz w10,4f
2:  add x6,x2,#144
#ifndef __APPLE__
    .if \stream
    // One packed record ahead, covering both planes.
    .set hint,1680
    .rept 14
    prfm OXE_DECODE_PREFETCH,[x2,#hint]
    .set hint,hint+128
    .endr
    .elseif apple_q6
    .set hint,1680
    .rept 27
    prfm OXE_DECODE_PREFETCH,[x2,#hint]
    .set hint,hint+64
    .endr
    .endif
#endif
    add x7,x2,#1168
    add x8,x5,#4
    add x9,x8,#64
    add x11,x2,#16
    movi v24.4s,#0
    movi v25.4s,#0
    .rept 2
    sixgroup 0,0,0
    sixgroup 0,128,128
    sixgroup 2,256,0
    sixgroup 2,384,128
    add x6,x6,#512
    add x7,x7,#256
    add x8,x8,#64
    add x9,x9,#64
    add x11,x11,#32
    .endr
    ldr q17,[x2]
    ldr s18,[x5]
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
    subs w10,w10,#1
    b.ne 2b
4:  stp q26,q27,[x1]
finish14 \name
.endm
sixkernel oxe_w14_q6,0

#if defined(WAVE14_TRIAL) && !defined(WAVE14_VERIFY)
start oxe_w14_q80,5,2
    mov w10,w0
    movi v30.4s,#0
    cbz w10,4f
2:  ldr d16,[x2],#8
    ld1r {v17.4h},[x5],#2
    fcvtl v16.4s,v16.4h
    fcvtl v17.4s,v17.4h
    movi v24.4s,#0
    movi v25.4s,#0
    .irp off,0,32,64,96
    OXE_DECODE_PAIR q0,q1,[x2,#\off]
    ld1r {v2.2d},[x5],#8
    sdot v24.4s,v0.16b,v2.16b
    sdot v25.4s,v1.16b,v2.16b
    .endr
    fmul v16.4s,v17.4s,v16.4s
    addp v24.4s,v24.4s,v25.4s
    scvtf v24.4s,v24.4s
    fmla v30.4s,v24.4s,v16.4s
    add x2,x2,#128
    subs w10,w10,#1
    b.ne 2b
4:  str q30,[x1]
finish14 oxe_w14_q80,16
#else
.macro q80_accumulate
    fcvtl2 v18.4s,v16.8h
    fcvtl v16.4s,v16.4h
    smmla v28.4s,v0.16b,v24.16b
    smmla v29.4s,v1.16b,v24.16b
    smmla v28.4s,v2.16b,v25.16b
    smmla v29.4s,v3.16b,v25.16b
    fmul v16.4s,v17.4s,v16.4s
    fmul v18.4s,v17.4s,v18.4s
    smmla v28.4s,v4.16b,v26.16b
    smmla v29.4s,v5.16b,v26.16b
    smmla v28.4s,v6.16b,v27.16b
    smmla v29.4s,v7.16b,v27.16b
    add x2,x2,#128
    scvtf v28.4s,v28.4s
    scvtf v29.4s,v29.4s
    fmla v30.4s,v28.4s,v16.4s
    fmla v31.4s,v29.4s,v18.4s
.endm

// x5 points to 128 bounded records of 64 signed bytes and two floats.
// Pack the two activation lanes once, then reuse them across all panels.
.p2align 6
OXE_FUNC_BEGIN(oxe_w14_q80_packed)
OXE_SYM(oxe_w14_q80_packed):
    lsr w0,w0,#5
    asr w4,w4,#2
    cbz w0,9f
    cmp w0,#128
    b.hi 9f
    cmp w4,#0
    b.le 9f
    mov x13,x5
    ldp x9,x11,[x3]
    mov w12,w0
1:  ld1r {v17.4h},[x9],#2
    ld1r {v18.4h},[x11],#2
    ldp q20,q21,[x9],#32
    ldp q22,q23,[x11],#32
    zip1 v17.4h,v17.4h,v18.4h
    zip1 v24.2d,v20.2d,v22.2d
    zip2 v25.2d,v20.2d,v22.2d
    zip1 v26.2d,v21.2d,v23.2d
    zip2 v27.2d,v21.2d,v23.2d
    fcvtl v17.4s,v17.4h
    stp q24,q25,[x13]
    stp q26,q27,[x13,#32]
    str d17,[x13,#64]
    add x13,x13,#72
    subs w12,w12,#1
    b.ne 1b

    ldp x9,x11,[x1]
2:  mov x13,x5
    movi v30.4s,#0
    movi v31.4s,#0
    mov w12,w0
3:  ldr d16,[x2],#8
    ldp q24,q25,[x13]
    ldp q26,q27,[x13,#32]
    ldr d17,[x13,#64]
    add x13,x13,#72
    OXE_DECODE_PAIR q0,q1,[x2]
    OXE_DECODE_PAIR q2,q3,[x2,#32]
    OXE_DECODE_PAIR q4,q5,[x2,#64]
    OXE_DECODE_PAIR q6,q7,[x2,#96]
    zip1 v16.8h,v16.8h,v16.8h
    dup v17.2d,v17.d[0]
    movi v28.4s,#0
    movi v29.4s,#0
    q80_accumulate
    subs w12,w12,#1
    b.ne 3b
    uzp1 v0.4s,v30.4s,v31.4s
    uzp2 v1.4s,v30.4s,v31.4s
    str q0,[x9],#16
    str q1,[x11],#16
    subs w4,w4,#1
    b.ne 2b
9:  ret
OXE_FUNC_END(oxe_w14_q80_packed)

#ifdef WAVE14_VERIFY
// Q8_0 verify. Keep both lanes live across all K blocks (including
// the old 64-block tile boundary). Duplicate the last input for odd M.
.p2align 6
OXE_FUNC_BEGIN(oxe_w14_q80_pairs)
OXE_SYM(oxe_w14_q80_pairs):
    cmp w0,#32
    b.lt 9f
    cmp w5,#1
    b.lt 9f
    lsr w0,w0,#5
    asr w4,w4,#2
    cmp w4,#0
    b.le 9f
    mov x6,#0
1:  mov x7,#0
    mov x8,x2
2:  mov x2,x8
    ldr x9,[x3,x7,lsl #3]
    add x10,x7,#1
    cmp w10,w5
    csel x10,x10,x7,lo
    ldr x11,[x3,x10,lsl #3]
    movi v30.4s,#0
    movi v31.4s,#0
    mov w12,w0
3:  ldr d16,[x2],#8
    ld1r {v17.4h},[x9],#2
    ld1r {v18.4h},[x11],#2
    OXE_DECODE_PAIR q0,q1,[x2]
    OXE_DECODE_PAIR q2,q3,[x2,#32]
    zip1 v17.4h,v17.4h,v18.4h
    zip1 v16.8h,v16.8h,v16.8h
    ldp q20,q21,[x9],#32
    ldp q22,q23,[x11],#32
    OXE_DECODE_PAIR q4,q5,[x2,#64]
    OXE_DECODE_PAIR q6,q7,[x2,#96]
    zip1 v24.2d,v20.2d,v22.2d
    zip2 v25.2d,v20.2d,v22.2d
    zip1 v26.2d,v21.2d,v23.2d
    zip2 v27.2d,v21.2d,v23.2d
    movi v28.4s,#0
    movi v29.4s,#0
    fcvtl v17.4s,v17.4h
    q80_accumulate
    subs w12,w12,#1
    b.ne 3b
    ldr x9,[x1,x7,lsl #3]
    uzp1 v0.4s,v30.4s,v31.4s
    uzp2 v1.4s,v30.4s,v31.4s
    str q0,[x9,x6]
    cmp x10,x7
    b.eq 4f
    ldr x11,[x1,x10,lsl #3]
    str q1,[x11,x6]
    add x7,x7,#2
    cmp w7,w5
    b.lo 2b
4:  add x6,x6,#16
    subs w4,w4,#1
    b.ne 1b
9:  ret
OXE_FUNC_END(oxe_w14_q80_pairs)
#endif
.purgem q80_accumulate
#endif

// Append so every Oryon leaf keeps its original offset.
#if !defined(WAVE14_VERIFY) && !defined(WAVE14_TRIAL)
sixkernel oxe_apple_q6,1,0
#ifdef __linux__
asymmetric oxe_w14_q4_base,4,0
sixkernel oxe_w14_q6_base,0,0
#endif

// Two activation pairs share each set of eight weight vectors. Accumulate
// all blocks before deinterleaving the four-row outputs.
.macro q80_two off,a,b,c,d
    ldp q18,q19,[x5,#\off]
    movi v20.4s,#0
    movi v21.4s,#0
    movi v22.4s,#0
    movi v23.4s,#0
    smmla v20.4s,v0.16b,v18.16b
    smmla v21.4s,v1.16b,v18.16b
    smmla v20.4s,v2.16b,v19.16b
    smmla v21.4s,v3.16b,v19.16b
    ldp q18,q19,[x5,#(\off+80)]
    smmla v22.4s,v0.16b,v18.16b
    smmla v23.4s,v1.16b,v18.16b
    smmla v22.4s,v2.16b,v19.16b
    smmla v23.4s,v3.16b,v19.16b
    ldp q18,q19,[x5,#(\off+32)]
    smmla v20.4s,v4.16b,v18.16b
    smmla v21.4s,v5.16b,v18.16b
    smmla v20.4s,v6.16b,v19.16b
    smmla v21.4s,v7.16b,v19.16b
    ldp q18,q19,[x5,#(\off+112)]
    smmla v22.4s,v4.16b,v18.16b
    smmla v23.4s,v5.16b,v18.16b
    smmla v22.4s,v6.16b,v19.16b
    smmla v23.4s,v7.16b,v19.16b
    ldr q18,[x5,#(\off+64)]
    scvtf v20.4s,v20.4s
    scvtf v21.4s,v21.4s
    fmul v19.4s,v18.4s,v17.4s
    fmul v18.4s,v18.4s,v16.4s
    fmla v\a\().4s,v20.4s,v18.4s
    fmla v\b\().4s,v21.4s,v19.4s
    ldr q18,[x5,#(\off+144)]
    scvtf v22.4s,v22.4s
    scvtf v23.4s,v23.4s
    fmul v19.4s,v18.4s,v17.4s
    fmul v18.4s,v18.4s,v16.4s
    fmla v\c\().4s,v22.4s,v18.4s
    fmla v\d\().4s,v23.4s,v19.4s
.endm
.macro q80_write off,a,b
    ldp x8,x9,[x1,#\off]
    uzp1 v0.4s,v\a\().4s,v\b\().4s
    uzp2 v1.4s,v\a\().4s,v\b\().4s
    str q0,[x8,x7]
    str q1,[x9,x7]
.endm
// w0 blocks (1..128), x1 output pointers, x2 weights, x3 packed
// Pair[blocks][np], w4 complete four-row panels.
.macro q80_wide name,np
.p2align 7
OXE_FUNC_BEGIN(\name)
OXE_SYM(\name):
    cbz w0,9f
    cbz w4,9f
    mov x7,#0
1:  mov x5,x3
    mov w6,w0
    movi v24.4s,#0
    movi v25.4s,#0
    movi v26.4s,#0
    movi v27.4s,#0
.if \np == 4
    movi v28.4s,#0
    movi v29.4s,#0
    movi v30.4s,#0
    movi v31.4s,#0
.endif
2:  ldr d16,[x2],#8
    OXE_DECODE_PAIR q0,q1,[x2]
    OXE_DECODE_PAIR q2,q3,[x2,#32]
    OXE_DECODE_PAIR q4,q5,[x2,#64]
    OXE_DECODE_PAIR q6,q7,[x2,#96]
    zip1 v16.8h,v16.8h,v16.8h
    fcvtl2 v17.4s,v16.8h
    fcvtl v16.4s,v16.4h
    q80_two 0,24,25,26,27
.if \np == 4
    q80_two 160,28,29,30,31
.endif
    add x2,x2,#128
    add x5,x5,#(80*\np)
    subs w6,w6,#1
    b.ne 2b
    q80_write 0,24,25
    q80_write 16,26,27
.if \np == 4
    q80_write 32,28,29
    q80_write 48,30,31
.endif
    add x7,x7,#16
    subs w4,w4,#1
    b.ne 1b
9:  ret
OXE_FUNC_END(\name)
.endm
q80_wide oxe_w14_q80_four,2
q80_wide oxe_w14_q80_eight,4

// Stream unbounded K directly from Q8_0 lanes, one weight load per
// panel. Odd final lanes duplicate the input pointer, never the store.
.macro stream_pair a,b,lo,hi
    ld1r {v18.4h},[\lo],#2
    ld1r {v19.4h},[\hi],#2
    ldp q20,q21,[\lo],#32
    ldp q22,q23,[\hi],#32
    zip1 v18.4h,v18.4h,v19.4h
    fcvtl v18.4s,v18.4h
    zip1 v19.2d,v20.2d,v22.2d
    zip2 v20.2d,v20.2d,v22.2d
    zip1 v22.2d,v21.2d,v23.2d
    zip2 v23.2d,v21.2d,v23.2d
    movi v21.4s,#0
    movi v8.4s,#0
    smmla v21.4s,v0.16b,v19.16b
    smmla v8.4s,v1.16b,v19.16b
    smmla v21.4s,v2.16b,v20.16b
    smmla v8.4s,v3.16b,v20.16b
    smmla v21.4s,v4.16b,v22.16b
    smmla v8.4s,v5.16b,v22.16b
    smmla v21.4s,v6.16b,v23.16b
    smmla v8.4s,v7.16b,v23.16b
    fmul v19.4s,v18.4s,v16.4s
    fmul v18.4s,v18.4s,v17.4s
    scvtf v21.4s,v21.4s
    scvtf v8.4s,v8.4s
    fmla v\a\().4s,v21.4s,v19.4s
    fmla v\b\().4s,v8.4s,v18.4s
.endm

.macro stream_q80 name,lanes
OXE_FUNC_BEGIN(\name)
OXE_SYM(\name):
    fmov x17,d8
    mov x7,#0
1:
    mov w6,w0
    movi v24.4s,#0
    movi v25.4s,#0
    movi v26.4s,#0
    movi v27.4s,#0
    movi v28.4s,#0
    movi v29.4s,#0
    movi v30.4s,#0
    movi v31.4s,#0
    ldp x8,x9,[x3]
.if \lanes > 2
    ldp x10,x11,[x3,#16]
.endif
.if \lanes > 4
    ldp x12,x13,[x3,#32]
.endif
.if \lanes > 6
    ldp x14,x15,[x3,#48]
.endif
2:
    ldr d16,[x2],#8
    ldp q0,q1,[x2]
    ldp q2,q3,[x2,#32]
    ldp q4,q5,[x2,#64]
    ldp q6,q7,[x2,#96]
    prfm OXE_DECODE_PREFETCH,[x2,#544]
    add x2,x2,#128
    zip1 v16.8h,v16.8h,v16.8h
    fcvtl2 v17.4s,v16.8h
    fcvtl v16.4s,v16.4h
    stream_pair 24,25,x8,x9
.if \lanes > 2
    stream_pair 26,27,x10,x11
.endif
.if \lanes > 4
    stream_pair 28,29,x12,x13
.endif
.if \lanes > 6
    stream_pair 30,31,x14,x15
.endif
    subs w6,w6,#1
    b.ne 2b
    .irp i,0,1,2,3,4,5,6,7
    .if \i < \lanes
        ldr x8,[x1,#(8*\i)]
        .if \i == 0
        uzp1 v0.4s,v24.4s,v25.4s
        .elseif \i == 1
        uzp2 v0.4s,v24.4s,v25.4s
        .elseif \i == 2
        uzp1 v0.4s,v26.4s,v27.4s
        .elseif \i == 3
        uzp2 v0.4s,v26.4s,v27.4s
        .elseif \i == 4
        uzp1 v0.4s,v28.4s,v29.4s
        .elseif \i == 5
        uzp2 v0.4s,v28.4s,v29.4s
        .elseif \i == 6
        uzp1 v0.4s,v30.4s,v31.4s
        .else
        uzp2 v0.4s,v30.4s,v31.4s
        .endif
        str q0,[x8,x7]
    .endif
    .endr
    add x7,x7,#16
    subs w4,w4,#1
    b.ne 1b
    fmov d8,x17
    ret
OXE_FUNC_END(\name)
.endm
.irp n,1,2,3,4,5,6,7,8
stream_q80 oxe_w14_q80_\n\()lane,\n
.endr

#endif
OXE_STACK_NOTE

#if !defined(WAVE14_VERIFY) && !defined(WAVE14_TRIAL)
// K4/V6 on mixed MiniCPM5 layers. Use the same packed activation for
// both short runs, bypassing the dense slice threshold for each.
// x0 K, x1 V, x2 Q8_K, x3 K dst, x4 V dst, w5 rows.
.text
.p2align 4
OXE_FUNC_BEGIN(oxe_k4_v6)
OXE_SYM(oxe_k4_v6):
    stp x29,x30,[sp,#-48]!
    mov x29,sp
    stp x1,x2,[sp,#16]
    stp x4,x5,[sp,#32]
    mov x1,x3
    mov x3,x2
    mov x2,x0
    mov w0,#2048
    mov w4,w5
    bl OXE_SYM(oxe_w14_q4)
    ldp x2,x3,[sp,#16]
    ldp x1,x4,[sp,#32]
    mov w0,#2048
    ldp x29,x30,[sp],#48
    b OXE_SYM(oxe_w14_q6)
OXE_FUNC_END(oxe_k4_v6)

#ifdef __linux__
asymmetric oxe_w14_q5_fused,5,1,1
asymmetric oxe_w14_q4_keep,4,0,0,1
sixkernel oxe_w14_q6_keep,0,0,1
.p2align 4
OXE_FUNC_BEGIN(oxe_k4_v6_keep)
OXE_SYM(oxe_k4_v6_keep):
    stp x29,x30,[sp,#-48]!
    mov x29,sp
    stp x1,x2,[sp,#16]
    stp x4,x5,[sp,#32]
    mov x1,x3
    mov x3,x2
    mov x2,x0
    mov w0,#2048
    mov w4,w5
    bl OXE_SYM(oxe_w14_q4_keep)
    ldp x2,x3,[sp,#16]
    ldp x1,x4,[sp,#32]
    mov w0,#2048
    ldp x29,x30,[sp],#48
    b OXE_SYM(oxe_w14_q6_keep)
OXE_FUNC_END(oxe_k4_v6_keep)
#endif

#ifdef __APPLE__
// Append the temporal variants without moving existing Mach-O entry points.
asymmetric oxe_w14_q4_base,4,0
sixkernel oxe_w14_q6_base,0,0
#endif
#endif

#undef OXE_DECODE_PAIR
#undef OXE_DECODE_PREFETCH
