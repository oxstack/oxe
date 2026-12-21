#include "oxe_asm_macros.h"
// x0 packed weights, x1/x2 Q8_K, x3/x4 outputs, x5 row groups, x6 blocks.
// Each 816-byte panel starts with 8 half scales and four sets of 8 signed
// multipliers. A 192-byte group holds 64 sign bytes then two low planes.
.text
.macro stripe bit, pair
    movi v28.16b,#(1 << \bit)
    cmtst v8.16b,v20.16b,v28.16b
    cmtst v9.16b,v21.16b,v28.16b
    cmtst v10.16b,v22.16b,v28.16b
    cmtst v11.16b,v23.16b,v28.16b
.if \pair
    ldr d30,[x7],8
    ld1 {v30.d}[1],[x8],8
.else
    ld1r {v30.2d},[x7],8
.endif
    // Insert sign extension above the two low bits (q2 - 4*sign).
.if (\bit % 4) == 3
    sri v8.16b,v12.16b,6
    sri v9.16b,v13.16b,6
    sri v10.16b,v14.16b,6
    sri v11.16b,v15.16b,6
    dot \pair,8,9,10,11
.else
    .if (\bit % 4) == 0
    mov v24.16b,v12.16b
    mov v25.16b,v13.16b
    mov v26.16b,v14.16b
    mov v27.16b,v15.16b
    .else
    ushr v24.16b,v12.16b,#(2*(\bit % 4))
    ushr v25.16b,v13.16b,#(2*(\bit % 4))
    ushr v26.16b,v14.16b,#(2*(\bit % 4))
    ushr v27.16b,v15.16b,#(2*(\bit % 4))
    .endif
    sli v24.16b,v8.16b,2
    sli v25.16b,v9.16b,2
    sli v26.16b,v10.16b,2
    sli v27.16b,v11.16b,2
    dot \pair,24,25,26,27
.endif
.endm
.macro dot pair,a,b,c,d
.if \pair
    smmla v16.4s,v\a\().16b,v30.16b
    smmla v17.4s,v\b\().16b,v30.16b
    smmla v18.4s,v\c\().16b,v30.16b
    smmla v19.4s,v\d\().16b,v30.16b
.else
    sdot v16.4s,v\a\().16b,v30.16b
    sdot v17.4s,v\b\().16b,v30.16b
    sdot v18.4s,v\c\().16b,v30.16b
    sdot v19.4s,v\d\().16b,v30.16b
.endif
.endm

.macro kernel name,pair
.p2align 6
OXE_FUNC_BEGIN(\name)
OXE_SYM(\name):
    stp d8,d9,[sp,-64]!
    stp d10,d11,[sp,16]
    stp d12,d13,[sp,32]
    stp d14,d15,[sp,48]
1:
    mov x7,x1
    mov x8,x2
    mov x9,x6
    movi v0.4s,0
    movi v1.4s,0
    movi v2.4s,0
    movi v3.4s,0
2:
    mov x10,x0
    add x11,x0,16
    add x0,x0,48
    ldr s31,[x7],4
.if \pair
    ldr s29,[x8],4
.endif
    movi v4.4s,0
    movi v5.4s,0
    movi v6.4s,0
    movi v7.4s,0
    mov w12,4
3:
    prfm pldl1strm,[x0,768]
    ldnp q20,q21,[x0]
    ldnp q22,q23,[x0,32]
.if \pair
    movi v16.4s,0
.else
    mov v16.16b,v3.16b
.endif
    mov v17.16b,v16.16b
    mov v18.16b,v16.16b
    mov v19.16b,v16.16b
    ldnp q12,q13,[x0,64]
    ldnp q14,q15,[x0,96]
    stripe 0,\pair
    stripe 1,\pair
    stripe 2,\pair
    stripe 3,\pair
    ldnp q12,q13,[x0,128]
    ldnp q14,q15,[x0,160]
    stripe 4,\pair
    stripe 5,\pair
    stripe 6,\pair
    stripe 7,\pair
    ldr d20,[x11],8
    sshll v20.8h,v20.8b,0
    sshll v21.4s,v20.4h,0
    sshll2 v22.4s,v20.8h,0
.if \pair
    uzp1 v23.4s,v16.4s,v17.4s
    uzp1 v24.4s,v18.4s,v19.4s
    uzp2 v25.4s,v16.4s,v17.4s
    uzp2 v26.4s,v18.4s,v19.4s
    mla v6.4s,v25.4s,v21.4s
    mla v7.4s,v26.4s,v22.4s
.else
    addp v23.4s,v16.4s,v17.4s
    addp v24.4s,v18.4s,v19.4s
.endif
    mla v4.4s,v23.4s,v21.4s
    mla v5.4s,v24.4s,v22.4s
    add x0,x0,192
    subs w12,w12,1
    bne 3b
    ldr q20,[x10]
    fcvtl v21.4s,v20.4h
    fcvtl2 v22.4s,v20.8h
    scvtf v4.4s,v4.4s
    scvtf v5.4s,v5.4s
    fmul v23.4s,v21.4s,v31.s[0]
    fmul v24.4s,v22.4s,v31.s[0]
    fmla v0.4s,v4.4s,v23.4s
    fmla v1.4s,v5.4s,v24.4s
    add x7,x7,32
.if \pair
    scvtf v6.4s,v6.4s
    scvtf v7.4s,v7.4s
    fmul v25.4s,v21.4s,v29.s[0]
    fmul v26.4s,v22.4s,v29.s[0]
    fmla v2.4s,v6.4s,v25.4s
    fmla v3.4s,v7.4s,v26.4s
    add x8,x8,32
.endif
    subs x9,x9,1
    bne 2b
    stp q0,q1,[x3],32
.if \pair
    stp q2,q3,[x4],32
.endif
    subs x5,x5,1
    bne 1b
    ldp d10,d11,[sp,16]
    ldp d12,d13,[sp,32]
    ldp d14,d15,[sp,48]
    ldp d8,d9,[sp],64
    ret
OXE_FUNC_END(\name)
.endm
kernel oxe_oxq3p_sdot,0
kernel oxe_oxq3p_smmla,1

// Wider leaves keep all pair dots live until the 64-column scale boundary.
// Stack scratch holds the scaled integer sums and FP32 block sums separately.
.macro wide_dot lo,hi,a,b,c,d
    ldr d28,[\lo],8
    ld1 {v28.d}[1],[\hi],8
    smmla v\a\().4s,v24.16b,v28.16b
    smmla v\b\().4s,v25.16b,v28.16b
    smmla v\c\().4s,v26.16b,v28.16b
    smmla v\d\().4s,v27.16b,v28.16b
.endm
.macro unpack dst,sign,low,shift
.if \shift == 6
    cmtst v\dst\().16b,v\sign\().16b,v31.16b
    sri v\dst\().16b,v\low\().16b,6
.else
.if \shift == 0
    mov v\dst\().16b,v\low\().16b
.else
    ushr v\dst\().16b,v\low\().16b,\shift
.endif
    cmtst v30.16b,v\sign\().16b,v31.16b
    sli v\dst\().16b,v30.16b,2
.endif
.endm
.macro wide_stripe bit,n
    movi v31.16b,#(1 << \bit)
    unpack 24,16,20,(2*(\bit%4))
    unpack 25,17,21,(2*(\bit%4))
    unpack 26,18,22,(2*(\bit%4))
    unpack 27,19,23,(2*(\bit%4))
    wide_dot x5,x6,0,1,2,3
    wide_dot x7,x8,4,5,6,7
.if \n == 8
    wide_dot x9,x10,8,9,10,11
    wide_dot x11,x12,12,13,14,15
.endif
.endm

.macro fold a,b,c,d,off
    ldp q24,q25,[sp,\off]
    ldp q26,q27,[sp,\off+32]
    uzp1 v20.4s,v\a\().4s,v\b\().4s
    uzp1 v21.4s,v\c\().4s,v\d\().4s
    uzp2 v22.4s,v\a\().4s,v\b\().4s
    uzp2 v23.4s,v\c\().4s,v\d\().4s
    mla v24.4s,v20.4s,v18.4s
    mla v25.4s,v21.4s,v19.4s
    mla v26.4s,v22.4s,v18.4s
    mla v27.4s,v23.4s,v19.4s
    stp q24,q25,[sp,\off]
    stp q26,q27,[sp,\off+32]
.endm
.macro finish_lane ptr,i
    sub x15,\ptr,260
    ldr s24,[x15]
    ldp q0,q1,[sp,32*\i]
    ldp q2,q3,[sp,256+32*\i]
    scvtf v0.4s,v0.4s
    scvtf v1.4s,v1.4s
    fmul v4.4s,v18.4s,v24.s[0]
    fmul v5.4s,v19.4s,v24.s[0]
    fmla v2.4s,v0.4s,v4.4s
    fmla v3.4s,v1.4s,v5.4s
    stp q2,q3,[sp,256+32*\i]
    add \ptr,\ptr,32
.endm
.macro wide name,n
.p2align 6
OXE_FUNC_BEGIN(\name)
OXE_SYM(\name):
    sub sp,sp,576
    add x15,sp,512
    stp d8,d9,[x15]
    stp d10,d11,[x15,16]
    stp d12,d13,[x15,32]
    stp d14,d15,[x15,48]
    mov x13,0
1:
    ldp x5,x6,[x1]
    ldp x7,x8,[x1,16]
.if \n == 8
    ldp x9,x10,[x1,32]
    ldp x11,x12,[x1,48]
.endif
    mov x14,x4
    movi v31.4s,0
    .irp i,0,1,2,3
    stp q31,q31,[sp,256+32*\i]
    .endr
.if \n == 8
    .irp i,4,5,6,7
    stp q31,q31,[sp,256+32*\i]
    .endr
.endif
2:
    mov x16,x0
    add x17,x0,16
    add x0,x0,48
    mov w15,4
    movi v31.4s,0
    .irp p,x5,x6,x7,x8
    add \p,\p,4
    .endr
    .irp i,0,1,2,3
    stp q31,q31,[sp,32*\i]
    .endr
.if \n == 8
    .irp p,x9,x10,x11,x12
    add \p,\p,4
    .endr
    .irp i,4,5,6,7
    stp q31,q31,[sp,32*\i]
    .endr
.endif
3:
    prfm pldl1strm,[x0,768]
    ldnp q16,q17,[x0]
    ldnp q18,q19,[x0,32]
    movi v0.4s,0
    movi v1.4s,0
    movi v2.4s,0
    movi v3.4s,0
    movi v4.4s,0
    movi v5.4s,0
    movi v6.4s,0
    movi v7.4s,0
.if \n == 8
    movi v8.4s,0
    movi v9.4s,0
    movi v10.4s,0
    movi v11.4s,0
    movi v12.4s,0
    movi v13.4s,0
    movi v14.4s,0
    movi v15.4s,0
.endif
    ldnp q20,q21,[x0,64]
    ldnp q22,q23,[x0,96]
    wide_stripe 0,\n
    wide_stripe 1,\n
    wide_stripe 2,\n
    wide_stripe 3,\n
    ldnp q20,q21,[x0,128]
    ldnp q22,q23,[x0,160]
    wide_stripe 4,\n
    wide_stripe 5,\n
    wide_stripe 6,\n
    wide_stripe 7,\n
    ldr d16,[x17],8
    sshll v16.8h,v16.8b,0
    sshll v18.4s,v16.4h,0
    sshll2 v19.4s,v16.8h,0
    fold 0,1,2,3,0
    fold 4,5,6,7,64
.if \n == 8
    fold 8,9,10,11,128
    fold 12,13,14,15,192
.endif
    add x0,x0,192
    subs w15,w15,1
    bne 3b
    ldr q16,[x16]
    fcvtl v18.4s,v16.4h
    fcvtl2 v19.4s,v16.8h
    finish_lane x5,0
    finish_lane x6,1
    finish_lane x7,2
    finish_lane x8,3
.if \n == 8
    finish_lane x9,4
    finish_lane x10,5
    finish_lane x11,6
    finish_lane x12,7
.endif
    subs x14,x14,1
    bne 2b
    .irp i,0,1,2,3,4,5,6,7
    .if \i < \n
    ldr x5,[x2,8*\i]
    ldp q0,q1,[sp,256+32*\i]
    add x5,x5,x13
    stp q0,q1,[x5]
    .endif
    .endr
    add x13,x13,32
    subs x3,x3,1
    bne 1b
    add x15,sp,512
    ldp d8,d9,[x15]
    ldp d10,d11,[x15,16]
    ldp d12,d13,[x15,32]
    ldp d14,d15,[x15,48]
    add sp,sp,576
    ret
OXE_FUNC_END(\name)
.endm
wide oxe_oxq3p_four,4
wide oxe_oxq3p_eight,8
OXE_STACK_NOTE
