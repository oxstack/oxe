#include "oxe_asm_macros.h"
.text
.p2align 5
OXE_FUNC_BEGIN(oxe_w8_down2)
#ifndef __APPLE__
.hidden oxe_w8_down2
#endif
// x0 panels, x1 activation pairs [block][8][4][16],
// x2 {float d[2],int16 sums[8][2]}[2], x3/x4 destination, w5 groups.
.macro dots off
    ldp q20,q21,[x6,#\off]
    ldp q22,q23,[x6,#\off+32]
    ldr q30,[x7,#(\off/4)]
    ldr q31,[x7,#(\off/4+64)]
    and v24.16b,v20.16b,v28.16b
    and v25.16b,v21.16b,v28.16b
    and v26.16b,v22.16b,v28.16b
    and v27.16b,v23.16b,v28.16b
    ushr v20.16b,v20.16b,4
    ushr v21.16b,v21.16b,4
    ushr v22.16b,v22.16b,4
    ushr v23.16b,v23.16b,4
    smmla v0.4s,v24.16b,v30.16b
    smmla v1.4s,v25.16b,v30.16b
    smmla v2.4s,v26.16b,v30.16b
    smmla v3.4s,v27.16b,v30.16b
    smmla v4.4s,v20.16b,v31.16b
    smmla v5.4s,v21.16b,v31.16b
    smmla v6.4s,v22.16b,v31.16b
    smmla v7.4s,v23.16b,v31.16b
.endm
.macro scales off
    ldr q20,[x0,#\off]
    ld1r {v21.2d},[x8]
    fcvtl2 v22.4s,v20.8h
    fcvtl v20.4s,v20.4h
    zip1 v16.4s,v20.4s,v20.4s
    zip2 v17.4s,v20.4s,v20.4s
    zip1 v18.4s,v22.4s,v22.4s
    zip2 v19.4s,v22.4s,v22.4s
    fmul v16.4s,v16.4s,v21.4s
    fmul v17.4s,v17.4s,v21.4s
    fmul v18.4s,v18.4s,v21.4s
    fmul v19.4s,v19.4s,v21.4s
.endm
.macro fold a,b,c,d
    // 12-byte scale record. First 8 bytes hold 6-bit scale and min
    // plus the high bits for rows 4..7. Last 4 bytes hold two nibbles.
    ldr d20,[x9],8
    ldr s21,[x9],4
    ushr v22.8b,v20.8b,6
    ushr v23.8b,v21.8b,4
    zip1 v21.2s,v21.2s,v23.2s
    sli v21.8b,v22.8b,4
    and v20.8b,v20.8b,v29.8b
    zip1 v22.2s,v20.2s,v21.2s
    zip2 v23.2s,v20.2s,v21.2s
    zip1 v20.16b,v22.16b,v22.16b
    zip1 v21.16b,v23.16b,v23.16b
    ushll v22.8h,v20.8b,0
    ushll2 v23.8h,v20.16b,0
    ushll v24.8h,v21.8b,0
    ushll2 v25.8h,v21.16b,0
    ld1r {v26.4s},[x10],4
    ushll v20.4s,v22.4h,0
    ushll2 v21.4s,v22.8h,0
    ushll v27.4s,v23.4h,0
    ushll2 v23.4s,v23.8h,0
    smlal v12.4s,v24.4h,v26.4h
    smlal2 v13.4s,v24.8h,v26.8h
    smlal v14.4s,v25.4h,v26.4h
    smlal2 v15.4s,v25.8h,v26.8h
    mul v\a\().4s,v\a\().4s,v20.4s
    mul v\b\().4s,v\b\().4s,v21.4s
    mul v\c\().4s,v\c\().4s,v27.4s
    mul v\d\().4s,v\d\().4s,v23.4s
    scvtf v\a\().4s,v\a\().4s
    scvtf v\b\().4s,v\b\().4s
    scvtf v\c\().4s,v\c\().4s
    scvtf v\d\().4s,v\d\().4s
    fmla v8.4s,v16.4s,v\a\().4s
    fmla v9.4s,v17.4s,v\b\().4s
    fmla v10.4s,v18.4s,v\c\().4s
    fmla v11.4s,v19.4s,v\d\().4s
.endm
OXE_SYM(oxe_w8_down2):
    mov w13,2
    b .Lpair_body
.Ldspark_pair:
    mov w13,8
.Lpair_body:
    stp d8,d9,[sp,-64]!
    stp d10,d11,[sp,16]
    stp d12,d13,[sp,32]
    stp d14,d15,[sp,48]
    movi v28.16b,15
    movi v29.16b,63
1:
    mov x7,x1
    mov x8,x2
    mov w11,w13
    .irp r,8,9,10,11
    movi v\r\().4s,0
    .endr
2:
    scales 0
    add x9,x0,32
    add x6,x0,128
    add x10,x8,8
    mov w12,4
    .irp r,12,13,14,15
    movi v\r\().4s,0
    .endr
3:
    .irp r,0,1,2,3,4,5,6,7
    movi v\r\().4s,0
    .endr
    dots 0
    dots 64
    dots 128
    dots 192
    fold 0,1,2,3
    fold 4,5,6,7
    add x6,x6,256
    add x7,x7,128
    subs w12,w12,1
    bne 3b
    scales 16
    .irp r,12,13,14,15
    scvtf v\r\().4s,v\r\().4s
    .endr
    fmul v12.4s,v12.4s,v16.4s
    fmul v13.4s,v13.4s,v17.4s
    fmul v14.4s,v14.4s,v18.4s
    fmul v15.4s,v15.4s,v19.4s
    fsub v8.4s,v8.4s,v12.4s
    fsub v9.4s,v9.4s,v13.4s
    fsub v10.4s,v10.4s,v14.4s
    fsub v11.4s,v11.4s,v15.4s
    add x0,x0,1152
    add x8,x8,40
    subs w11,w11,1
    bne 2b
    uzp1 v0.4s,v8.4s,v9.4s
    uzp1 v1.4s,v10.4s,v11.4s
    uzp2 v2.4s,v8.4s,v9.4s
    uzp2 v3.4s,v10.4s,v11.4s
    stp q0,q1,[x3],32
    stp q2,q3,[x4],32
    subs w5,w5,1
    bne 1b
    ldp d10,d11,[sp,16]
    ldp d12,d13,[sp,32]
    ldp d14,d15,[sp,48]
    ldp d8,d9,[sp],64
    ret
OXE_FUNC_END(oxe_w8_down2)
#include "oxe_dspark_gu4_q8k_7lane.S"
OXE_STACK_NOTE
