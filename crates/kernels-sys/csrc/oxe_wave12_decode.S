#include "oxe_asm_macros.h"
// AAPCS64 leaf kernels. Same arguments as oxe_vl_*_1lane.
// Process complete packed panels only. No activation scratch or saved registers.
.text
.macro start name, kshift, rshift
.p2align 6
OXE_FUNC_BEGIN(\name)
OXE_SYM(\name):
    cmp w0,#0
    b.lt 9f
    asr w0,w0,#\kshift
    asr w4,w4,#\rshift
    cmp w4,#0
    b.le 9f
.endm
.macro finish12 name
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
    ldnp q17,q18,[x8,#\off]
    ld1r {v21.2d},[x6],#8
    ldnp q19,q20,[x8,#(\off+32)]
    ld1r {v22.2d},[x7],#8
    nibble 17,1,5
    nibble 18,2,6
    nibble 19,3,7
    nibble 20,4,16
.endm
start oxe_w12_q4,8,3
    movi v30.16b,#15
    adr x11,.Ltables
1:  mov x5,x3
    mov w10,w0
    movi v26.4s,#0
    movi v27.4s,#0
    cbz w10,4f
2:  ldr q17,[x2]
    ldr s18,[x5]
    add x6,x5,#4
    add x7,x6,#32
    ldp q0,q19,[x6,#256]
    fcvtl v28.4s,v17.4h
    fcvtl2 v29.4s,v17.8h
    addp v0.8h,v0.8h,v19.8h
    fmul v28.4s,v28.4s,v18.s[0]
    fmul v29.4s,v29.4s,v18.s[0]
    movi v24.4s,#0
    movi v25.4s,#0
    add x8,x2,#128
    add x9,x2,#32
    mov w12,#4
3:
    .irp r,1,2,3,4,5,6,7,16
    movi v\r\().4s,#0
    .endr
    prfm pldl1strm,[x8,#1152]
    stripe 0
    stripe 64
    stripe 128
    stripe 192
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
    smlal v24.4s,v21.4h,v0.h[0]
    smlal2 v25.4s,v21.8h,v0.h[0]
    smlal v24.4s,v22.4h,v0.h[1]
    smlal2 v25.4s,v22.8h,v0.h[1]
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
    subs w12,w12,#1
    b.ne 3b
    ldr q17,[x2,#16]
    ldr s18,[x5]
    add x5,x5,#292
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
    mov x2,x8
    subs w10,w10,#1
    b.ne 2b
4:  stp q26,q27,[x1],#32
    subs w4,w4,#1
    b.ne 1b
finish12 oxe_w12_q4
.p2align 4
.Ltables:
.byte 0,1,2,3,4,5,6,7,12,13,14,15,16,17,18,19
.byte 8,9,10,11,8,9,10,11,20,21,22,23,20,21,22,23
.byte 0,0,0,0,-4,-4,-4,-4,0,0,0,0,-4,-4,-4,-4

// Carry 4*(code-32) in int8. The top two bits come from the
// sign-flipped high plane. This avoids per-byte sign extension.
// 256 * 128 * 128 * 128 = 2^29 bounds the scaled int32 sum.
// SCVTF #2 cancels the exact factor before the original FP fold.
.macro sixpair off,shift,a,b,c,d
    ldp q16,q17,[x6,#\off]
    ldp q18,q19,[x7,#\off]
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
.macro sixgroup shift
    ld1r {v22.2d},[x8],#8
    ld1r {v23.2d},[x9],#8
    .irp reg,v0.4s,v1.4s,v2.4s,v3.4s,v4.4s,v5.4s,v6.4s,v7.4s
    movi \reg,#0
    .endr
    sixpair 0,\shift,0,1,4,5
    sixpair 32,\shift,2,3,6,7
    ld1r {v22.2d},[x8],#8
    ld1r {v23.2d},[x9],#8
    sixpair 64,\shift,0,1,4,5
    sixpair 96,\shift,2,3,6,7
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
    prfm pldl1strm,[x6,#1680]
    prfm pldl1strm,[x6,#1936]
    add x6,x6,#128
    add x7,x7,#128
.endm
start oxe_w12_q6,8,3
    movi v31.16b,#170
    movi v30.16b,#252
1:  mov x5,x3
    mov w10,w0
    movi v26.4s,#0
    movi v27.4s,#0
    cbz w10,4f
2:  add x6,x2,#144
    add x7,x2,#1168
    add x8,x5,#4
    add x9,x8,#64
    add x11,x2,#16
    movi v24.4s,#0
    movi v25.4s,#0
    mov w12,#2
3:  sixgroup 0
    sixgroup 0
    sub x7,x7,#256
    sixgroup 2
    sixgroup 2
    add x8,x8,#64
    add x9,x9,#64
    add x11,x11,#32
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
4:  stp q26,q27,[x1],#32
    subs w4,w4,#1
    b.ne 1b
finish12 oxe_w12_q6

OXE_STACK_NOTE
