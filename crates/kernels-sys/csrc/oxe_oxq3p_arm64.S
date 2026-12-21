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

// OXQ3P002. Eight 3-bit stripes in big-endian bit order across three
// 64-byte planes. Leave the sign in bit 7 throughout integer accumulation.
// Even with -128 activations and scales, 256 * 128^3 fits in int32.
#define F2_DISTANCE 1632
.macro f2_zero reg,zero=30
    mov v\reg\().16b,v\zero\().16b
.endm
.macro f2_save
    stp d8,d9,[sp,-64]!
    stp d10,d11,[sp,16]
    stp d12,d13,[sp,32]
    stp d14,d15,[sp,48]
    movi v31.16b,0xe0
.endm
.macro f2_return
    ldp d10,d11,[sp,16]
    ldp d12,d13,[sp,32]
    ldp d14,d15,[sp,48]
    ldp d8,d9,[sp],64
    ret
.endm

.macro f2_bits d,b,shift,next=0,right=0
.if \shift == 0
    and v\d\().16b,v\b\().16b,v31.16b
.else
    shl v\d\().16b,v\b\().16b,\shift
.if \right
    sri v\d\().16b,v\next\().16b,\right
.endif
.if \shift != 5
    and v\d\().16b,v\d\().16b,v31.16b
.endif
.endif
.endm

.macro f2_dot a,b,c,d,shift,i,j,k,l,m=0,n=0,o=0,p=0,right=0
    ld1r {v30.2d},[x7],8
    f2_bits 24,\i,\shift,\m,\right
    f2_bits 25,\j,\shift,\n,\right
    f2_bits 26,\k,\shift,\o,\right
    f2_bits 27,\l,\shift,\p,\right
    sdot v\a\().4s,v24.16b,v30.16b
    sdot v\b\().4s,v25.16b,v30.16b
    sdot v\c\().4s,v26.16b,v30.16b
    sdot v\d\().4s,v27.16b,v30.16b
.endm

.macro f2_fold a,b,c,d
    ldr d6,[x11],8
    addp v\a\().4s,v\a\().4s,v\b\().4s
    addp v\c\().4s,v\c\().4s,v\d\().4s
    sshll v6.8h,v6.8b,0
    sshll v7.4s,v6.4h,0
    sshll2 v6.4s,v6.8h,0
    mla v4.4s,v\a\().4s,v7.4s
    mla v5.4s,v\c\().4s,v6.4s
.endm

.macro f2_group g,idx
    prfm pldl1strm,[x0,F2_DISTANCE+64*(\idx%2)]
    fmov d30,xzr
    .irp i,16,17,18,19,20,21,22,23
    f2_zero \i
    .endr
    f2_dot 16,17,18,19,0,8,9,10,11
    ldnp q28,q29,[x0,128]
    ldnp q2,q3,[x0,160]
.if \g == 32
    f2_dot 16,17,18,19,3,8,9,10,11
.else
    f2_dot 20,21,22,23,3,8,9,10,11
.endif
    f2_dot 16,17,18,19,6,8,9,10,11,12,13,14,15,2
.if \idx < 3
    ldnp q8,q9,[x0,192]
    ldnp q10,q11,[x0,224]
.endif
.if (\idx%2) == 0
    prfm pldl1strm,[x0,F2_DISTANCE+128]
.endif
.if \g == 32
    f2_dot 16,17,18,19,1,12,13,14,15
    f2_dot 20,21,22,23,4,12,13,14,15
    f2_fold 16,17,18,19
.else
    f2_dot 20,21,22,23,1,12,13,14,15
    f2_dot 16,17,18,19,4,12,13,14,15
.endif
    f2_dot 20,21,22,23,7,12,13,14,15,28,29,2,3,1
.if \idx < 3
    ldnp q12,q13,[x0,256]
    ldnp q14,q15,[x0,288]
.endif
.if \g == 32
    f2_dot 20,21,22,23,2,28,29,2,3
.else
    f2_dot 16,17,18,19,2,28,29,2,3
.endif
    f2_dot 20,21,22,23,5,28,29,2,3
.if \g == 64
    add v20.4s,v20.4s,v16.4s
    add v21.4s,v21.4s,v17.4s
    add v22.4s,v22.4s,v18.4s
    add v23.4s,v23.4s,v19.4s
.endif
    f2_fold 20,21,22,23
    add x0,x0,192
.endm

.macro f2_single name,g
.p2align 6
OXE_FUNC_BEGIN(\name)
OXE_SYM(\name):
    f2_save
1:
    mov x7,x1
    mov x9,x6
    fmov d0,xzr
    fmov d1,xzr
2:
    .rept 2
    mov x10,x0
    add x11,x0,16
    add x0,x0,(16+2048/\g)
    add x7,x7,4
    ldnp q8,q9,[x0]
    ldnp q10,q11,[x0,32]
    ldnp q12,q13,[x0,64]
    ldnp q14,q15,[x0,96]
    fmov d4,xzr
    fmov d5,xzr
    .irp idx,0,1,2,3
    f2_group \g,\idx
    .endr
    sub x8,x7,260
    ldr s28,[x8]
    ldr q20,[x10]
    fcvtl v21.4s,v20.4h
    fcvtl2 v22.4s,v20.8h
    scvtf v4.4s,v4.4s,5
    scvtf v5.4s,v5.4s,5
    fmul v23.4s,v21.4s,v28.s[0]
    fmul v24.4s,v22.4s,v28.s[0]
    fmla v0.4s,v4.4s,v23.4s
    fmla v1.4s,v5.4s,v24.4s
    add x7,x7,32
    .endr
    subs x9,x9,2
    bne 2b
    stp q0,q1,[x3],32
    subs x5,x5,1
    bne 1b
    f2_return
OXE_FUNC_END(\name)
.endm
f2_single oxe_oxq3p_v2_g32_sdot,32
f2_single oxe_oxq3p_v2_g64_sdot,64

// Four output rows at a time. v0..7 hold FP32 sums, v8..15 hold scaled
// integer sums in SMMLA order, v16..23 hold dots. Revisit the other half
// panel with the same activations. No accumulator spills even at T=8.
// x1 points to one packed stream per lane pair. Each block contains
// 32 interleaved 8+8 byte stripes, two f32 scales and eight pad bytes.
.macro f2_pair lo,a,b
    ldr q30,[\lo],16
    smmla v\a\().4s,v28.16b,v30.16b
    smmla v\b\().4s,v29.16b,v30.16b
.endm
.macro f2_stripe n,shift,a,b,c=0,d=0,right=0
    f2_bits 28,\a,\shift,\c,\right
    f2_bits 29,\b,\shift,\d,\right
    f2_pair x5,16,17
.if \n >= 4
    f2_pair x7,18,19
.endif
.if \n == 8
    f2_pair x9,20,21
    f2_pair x11,22,23
.endif
.endm

.macro f2_clear n
    fmov d30,xzr
    .irp i,16,17,18,19,20,21,22,23
    .if \i < 16+\n
    f2_zero \i
    .endif
    .endr
.endm
.macro f2_scale n
    ldr s30,[x17],8
    sshll v30.8h,v30.8b,0
    sshll v30.4s,v30.4h,0
    zip1 v28.4s,v30.4s,v30.4s
    zip2 v29.4s,v30.4s,v30.4s
    mla v8.4s,v16.4s,v28.4s
    mla v9.4s,v17.4s,v29.4s
.if \n >= 4
    mla v10.4s,v18.4s,v28.4s
    mla v11.4s,v19.4s,v29.4s
.endif
.if \n == 8
    mla v12.4s,v20.4s,v28.4s
    mla v13.4s,v21.4s,v29.4s
    mla v14.4s,v22.4s,v28.4s
    mla v15.4s,v23.4s,v29.4s
.endif
.endm
.macro f2_finish lo,a,b,c,d
    ldp s25,s26,[\lo],16
    uzp1 v16.4s,v\a\().4s,v\b\().4s
    uzp2 v17.4s,v\a\().4s,v\b\().4s
    scvtf v16.4s,v16.4s,5
    scvtf v17.4s,v17.4s,5
    fmul v25.4s,v24.4s,v25.s[0]
    fmul v26.4s,v24.4s,v26.s[0]
    fmla v\c\().4s,v16.4s,v25.4s
    fmla v\d\().4s,v17.4s,v26.4s
.endm

.macro f2_wide name,g,n
.p2align 6
OXE_FUNC_BEGIN(\name)
OXE_SYM(\name):
    f2_save
    mov x13,0
1:
    and x16,x13,16
    ldr x5,[x1]
.if \n >= 4
    ldr x7,[x1,8]
.endif
.if \n == 8
    ldp x9,x11,[x1,16]
.endif
    mov x14,x4
    fmov d30,xzr
    .irp i,0,1,2,3,4,5,6,7
    .if \i < \n
    f2_zero \i
    .endif
    .endr
2:
    add x17,x0,x16,lsr 2
    add x17,x17,16
    add x0,x0,x16,lsl 1
    add x0,x0,(16+2048/\g)
    mov w15,4
    fmov d30,xzr
    .irp i,8,9,10,11,12,13,14,15
    .if \i < 8+\n
    f2_zero \i
    .endif
    .endr
3:
    prfm pldl1strm,[x0,F2_DISTANCE]
    ldnp q24,q25,[x0]
    ldnp q26,q27,[x0,64]
    f2_clear \n
    f2_stripe \n,0,24,25
    f2_stripe \n,3,24,25
    f2_stripe \n,6,24,25,26,27,2
    ldnp q24,q25,[x0,128]
    f2_stripe \n,1,26,27
.if \g == 32
    f2_scale \n
    f2_clear \n
.endif
    f2_stripe \n,4,26,27
    f2_stripe \n,7,26,27,24,25,1
    f2_stripe \n,2,24,25
    f2_stripe \n,5,24,25
    f2_scale \n
    add x0,x0,192
    subs w15,w15,1
    bne 3b
    sub x0,x0,x16,lsl 1
    sub x17,x0,(784+2048/\g)
    add x17,x17,x16,lsr 1
    ldr d24,[x17]
    fcvtl v24.4s,v24.4h
    f2_finish x5,8,9,0,1
.if \n >= 4
    f2_finish x7,10,11,2,3
.endif
.if \n == 8
    f2_finish x9,12,13,4,5
    f2_finish x11,14,15,6,7
.endif
    subs x14,x14,1
    bne 2b
    .irp i,0,1,2,3,4,5,6,7
    .if \i < \n
    ldr x5,[x2,8*\i]
    str q\i,[x5,x13]
    .endif
    .endr
    add x13,x13,16
    cbnz x16,4f
    mov x15,(784+2048/\g)
    msub x0,x15,x4,x0
    b 1b
4:
    subs x3,x3,1
    bne 1b
    f2_return
OXE_FUNC_END(\name)
.endm
f2_wide oxe_oxq3p_v2_g32_smmla,32,2
f2_wide oxe_oxq3p_v2_g32_four,32,4
f2_wide oxe_oxq3p_v2_g32_eight,32,8
f2_wide oxe_oxq3p_v2_g64_smmla,64,2
f2_wide oxe_oxq3p_v2_g64_four,64,4
f2_wide oxe_oxq3p_v2_g64_eight,64,8
OXE_STACK_NOTE
