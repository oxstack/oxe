#include "oxe_asm_macros.h"
// AAPCS64 like oxe_w12_q6. Save the low halves of v8..15 once per
// call so the high-bit plane stays resident across paired subgroups.
.text
// Carry 4*(code-32) in int8. The top two bits come from the
// sign-flipped high plane. This avoids per-byte sign extension.
// 256 * 128 * 128 * 128 = 2^29 bounds the scaled int32 sum.
// SCVTF #2 cancels the exact factor before the original FP fold.
.macro sixpair off,shift,a,b,c,d,r,t
    ldp q16,q17,[x6,#(\off+128*\shift)]
.if \shift == 0
    ldp q\r,q\t,[x7,#\off]
    eor v\r\().16b,v\r\().16b,v31.16b
    eor v\t\().16b,v\t\().16b,v31.16b
.endif
    shl v20.16b,v16.16b,#2
    shl v21.16b,v17.16b,#2
.if \shift == 0
    sli v20.16b,v\r\().16b,#6
    sli v21.16b,v\t\().16b,#6
    shl v18.16b,v\r\().16b,#2
    shl v19.16b,v\t\().16b,#2
    sri v18.16b,v16.16b,#2
    sri v19.16b,v17.16b,#2
    and v18.16b,v18.16b,v30.16b
    and v19.16b,v19.16b,v30.16b
.else
    ushr v28.16b,v\r\().16b,#2
    ushr v29.16b,v\t\().16b,#2
    sli v20.16b,v28.16b,#6
    sli v21.16b,v29.16b,#6
    sri v\r\().16b,v16.16b,#2
    sri v\t\().16b,v17.16b,#2
    and v18.16b,v\r\().16b,v30.16b
    and v19.16b,v\t\().16b,v30.16b
.endif
    sdot v\c\().4s,v18.16b,v23.16b
    sdot v\d\().4s,v19.16b,v23.16b
    sdot v\a\().4s,v20.16b,v22.16b
    sdot v\b\().4s,v21.16b,v22.16b
.endm
.macro sixgroup shift
    ld1r {v22.2d},[x8],#8
    ld1r {v23.2d},[x9],#8
    .irp reg,v0.4s,v1.4s,v2.4s,v3.4s,v4.4s,v5.4s,v6.4s,v7.4s
    movi \reg,#0
    .endr
    sixpair 0,\shift,0,1,4,5,8,9
    sixpair 32,\shift,2,3,6,7,10,11
    ld1r {v22.2d},[x8],#8
    ld1r {v23.2d},[x9],#8
    sixpair 64,\shift,0,1,4,5,12,13
    sixpair 96,\shift,2,3,6,7,14,15
    ldr d16,[x11,#(32+8*\shift)]
    ldr d17,[x11,#(8*\shift)]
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
    prfm pldl1keep,[x6,#(1680+128*\shift)]
.endm
.p2align 6
OXE_FUNC_BEGIN(oxe_apple_q6_panel)
OXE_SYM(oxe_apple_q6_panel):
    // Caller supplies 1..10 complete blocks and at least one row group.
    asr w0,w0,#8
    asr w4,w4,#3
    stp d8,d9,[sp,#-64]!
    stp d10,d11,[sp,#16]
    stp d12,d13,[sp,#32]
    stp d14,d15,[sp,#48]
    movi v31.16b,#170
    movi v30.16b,#252
1:  mov x5,x3
    mov w10,w0
    movi v26.4s,#0
    movi v27.4s,#0
2:  add x6,x2,#144
    add x7,x2,#1168
    add x8,x5,#4
    add x9,x8,#64
    add x11,x2,#16
    movi v24.4s,#0
    movi v25.4s,#0
    mov w12,#2
// Order 0,2,1,3 within a half. Each pair shares its 128 high bytes
// (v8..15). Only integer sums change order. The activation cursors
// advance 16 bytes per group, skip 16, then rewind to the next pair.
3:
.rept 2
    sixgroup 0
    add x8,x8,#16
    add x9,x9,#16
    sixgroup 2
    sub x8,x8,#32
    sub x9,x9,#32
    add x6,x6,#128
    add x7,x7,#128
    add x11,x11,#8
.endr
    // Advance to the next half (128 activation bytes, 512 low, 64 scales).
    add x8,x8,#96
    add x9,x9,#96
    add x6,x6,#256
    add x11,x11,#48
    subs w12,w12,#1
    b.ne 3b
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
    stp q26,q27,[x1],#32
    subs w4,w4,#1
    b.ne 1b
    ldp d14,d15,[sp,#48]
    ldp d12,d13,[sp,#32]
    ldp d10,d11,[sp,#16]
    ldp d8,d9,[sp],#64
    ret
OXE_FUNC_END(oxe_apple_q6_panel)
OXE_STACK_NOTE
