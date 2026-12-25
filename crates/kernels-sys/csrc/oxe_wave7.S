#include "oxe_asm_macros.h"
// Direct v2 panels. x0 weights, x1 activation pointers, x2 destinations,
// x3 blocks, x4 panels, x5 paired Q8 bytes (i8mm only). Each panel owns
// four rows. v16..23 keep ordered FP results across all blocks. Save the
// low halves of v8..15 as required by AAPCS64.
.macro w7_lane i,p,a,b,s
    ldr x\p,[x1,#(8*\i)]
    movi v\s\().4s,#0
.endm
.macro w7_clear i,p,a,b,s
    movi v\a\().4s,#0
    movi v\b\().4s,#0
.endm
.macro w7_each op,m
    \op 0,8,0,8,16
.if \m >= 2
    \op 1,9,1,9,17
.endif
.if \m >= 3
    \op 2,10,2,10,18
.endif
.if \m >= 4
    \op 3,11,3,11,19
.endif
.if \m >= 5
    \op 4,12,4,12,20
.endif
.if \m >= 6
    \op 5,13,5,13,21
.endif
.if \m >= 7
    \op 6,14,6,14,22
.endif
.if \m == 8
    \op 7,15,7,15,23
.endif
.endm

// Four indexed SDOTs per 16 values. Q4 uses both nibbles before
// discarding the weight registers. Q6 uses the second bank for integer sums.
.macro w7_dot i,p,a,b,s
    add x6,x\p,#(4+G*W7STEP+H*16)
    ldr q23,[x6]
    sdot v\a\().4s,v24.16b,v23.4b[0]
    sdot v\a\().4s,v25.16b,v23.4b[1]
    sdot v\a\().4s,v26.16b,v23.4b[2]
    sdot v\a\().4s,v27.16b,v23.4b[3]
.if W7Q == 4
    ldr q23,[x6,#32]
    sdot v\b\().4s,v28.16b,v23.4b[0]
    sdot v\b\().4s,v29.16b,v23.4b[1]
    sdot v\b\().4s,v30.16b,v23.4b[2]
    sdot v\b\().4s,v31.16b,v23.4b[3]
.endif
.endm

// SMMLA produces [r0a,r1a,r0b,r1b] and [r2a,r3a,r2b,r3b].
// Pack the two halves of each activation pair together outside the row loop.
// Four groups consume twelve vectors. Collect the low two bits
// of each signed byte in v28..31 while the top six feed the dots.
// On the fourth group sign-extend the assembled six-bit codes.
.macro w7_codes a,b
.if (G%4) == 0
    mov v\b\().16b,v\a\().16b
.elseif (G%4) == 1
    sli v\b\().16b,v\a\().16b,#2
.elseif (G%4) == 2
    sli v\b\().16b,v\a\().16b,#4
.else
    shl v\a\().16b,v\b\().16b,#2
.endif
    sshr v\a\().16b,v\a\().16b,#2
.endm
// Decode two weight rows at a time so the other pair can hold the
// transposed weights. v22/v23 remain live even for eight activations.
.macro w7_q6mm a,b,x,lo,hi
    ldr q\x,[x6],#16
    smmla v\a\().4s,v\x\().16b,v\lo\().16b
    smmla v\b\().4s,v\x\().16b,v\hi\().16b
.endm
.macro w7_pairmm a,b,lo,hi,m
    zip1 v\lo\().4s,v\a\().4s,v\b\().4s
    zip2 v\hi\().4s,v\a\().4s,v\b\().4s
    w7_q6mm 0,1,\a,\lo,\hi
.if \m >= 4
    w7_q6mm 2,3,\a,\lo,\hi
.endif
.if \m == 8
    w7_q6mm 4,5,\a,\lo,\hi
    w7_q6mm 6,7,\a,\lo,\hi
.endif
.endm
.macro w7_mm a,b,c,d
.if W7Q == 4
    ldp q24,q25,[x6],#32
    smmla v\c\().4s,v25.16b,v28.16b
    smmla v\d\().4s,v25.16b,v29.16b
.else
    ldr q24,[x6],#16
.endif
    smmla v\a\().4s,v24.16b,v26.16b
    smmla v\b\().4s,v24.16b,v27.16b
.endm
.macro w7_unzip a,b
    zip1 v24.2d,v\a\().2d,v\b\().2d
    zip2 v\b\().2d,v\a\().2d,v\b\().2d
    mov v\a\().16b,v24.16b
.endm
.macro w7_rows m
    w7_unzip 0,1
.if \m >= 4
    w7_unzip 2,3
.endif
.if \m == 8
    w7_unzip 4,5
    w7_unzip 6,7
.endif
.if W7Q == 4
    w7_unzip 8,9
.if \m >= 4
    w7_unzip 10,11
.endif
.if \m == 8
    w7_unzip 12,13
    w7_unzip 14,15
.endif
.endif
.endm

.macro w7_scale i,p,a,b,s
.if W7Q == 4
    ld1r {v24.4s},[x\p]
    mul v\a\().4s,v\a\().4s,v25.4s
    mul v\b\().4s,v\b\().4s,v26.4s
    fmul v24.4s,v27.4s,v24.4s
    scvtf v\a\().4s,v\a\().4s
    scvtf v\b\().4s,v\b\().4s
    fmla v\s\().4s,v24.4s,v\a\().4s
    fmla v\s\().4s,v24.4s,v\b\().4s
.else
.if W7MM && (\i % 2)
    mla v\b\().4s,v\a\().4s,v26.4s
.else
    mla v\b\().4s,v\a\().4s,v25.4s
.endif
.endif
.if W7Q == 6
    movi v\a\().4s,#0
.endif
.endm
.macro w7_end i,p,a,b,s
    ld1r {v24.4s},[x\p]
    fmul v24.4s,v29.4s,v24.4s
.if W7Q == 4
    add x17,x\p,#260
    ldp q30,q31,[x17]
    addp v7.8h,v30.8h,v31.8h
    movi v\b\().4s,#0
    smlal v\b\().4s,v25.4h,v7.h[0]
    smlal2 v\b\().4s,v25.8h,v7.h[1]
    smlal v\b\().4s,v26.4h,v7.h[2]
    smlal2 v\b\().4s,v26.8h,v7.h[3]
    smlal v\b\().4s,v27.4h,v7.h[4]
    smlal2 v\b\().4s,v27.8h,v7.h[5]
    smlal v\b\().4s,v28.4h,v7.h[6]
    smlal2 v\b\().4s,v28.8h,v7.h[7]
.endif
    scvtf v\b\().4s,v\b\().4s
    fmul v24.4s,v24.4s,v\b\().4s
.if W7Q == 4
    fsub v\s\().4s,v\s\().4s,v24.4s
.else
    fadd v\s\().4s,v\s\().4s,v24.4s
.endif
    add x\p,x\p,#292
.endm
.macro w7_store i,p,a,b,s
    ldr x7,[x2,#(8*\i)]
    str q\s,[x7,x16]
.endm
.macro w7_kernel name,q,m,mm
.set W7MM,\mm
.set W7Q,\q
.set W7STEP,16
.if \q == 4
.set W7STEP,64
.endif
entry \name
    stp d8,d9,[sp,#-64]!
    stp d10,d11,[sp,#16]
    stp d12,d13,[sp,#32]
    stp d14,d15,[sp,#48]
    mov x16,#0
1:
    w7_each w7_lane,\m
    mov x6,x5
    mov x7,x3
2:
    mov x17,x0
.if \q == 4
    add x0,x0,#80
    .set W7GROUPS,4
.else
    add x0,x0,#72
    .set W7GROUPS,16
.endif
.if \q == 6
    w7_each w7_clear,\m
.endif
.set G,0
.rept W7GROUPS
.if \q == 4
    w7_each w7_clear,\m
.endif
    prfm pldl1strm,[x0,#1024]
.if \q == 6
.if (G%4) != 3
    ldp q24,q25,[x0],#32
.endif
    w7_codes 24,28
    w7_codes 25,29
.if \mm
    w7_pairmm 24,25,26,27,\m
.endif
.if (G%4) != 3
    ldp q26,q27,[x0],#32
.endif
    w7_codes 26,30
    w7_codes 27,31
.if \mm
    w7_pairmm 26,27,24,25,\m
.else
    .set H,0
    w7_each w7_dot,\m
.endif
.elseif \mm
.rept 4
    ldp q24,q25,[x0],#32
    zip1 v26.4s,v24.4s,v25.4s
    zip2 v27.4s,v24.4s,v25.4s
.if \q == 4
    movi v31.16b,#15
    ushr v28.16b,v26.16b,#4
    ushr v29.16b,v27.16b,#4
    and v26.16b,v26.16b,v31.16b
    and v27.16b,v27.16b,v31.16b
.endif
    w7_mm 0,1,8,9
.if \m >= 4
    w7_mm 2,3,10,11
.endif
.if \m == 8
    w7_mm 4,5,12,13
    w7_mm 6,7,14,15
.endif
.endr
.if \q == 4
    w7_rows \m
.endif
.else
.set H,0
.rept ((8-\q)/2)
    ldp q24,q25,[x0],#32
    ldp q26,q27,[x0],#32
.if \q == 4
    movi v23.16b,#15
    ushr v28.16b,v24.16b,#4
    ushr v29.16b,v25.16b,#4
    ushr v30.16b,v26.16b,#4
    ushr v31.16b,v27.16b,#4
    and v24.16b,v24.16b,v23.16b
    and v25.16b,v25.16b,v23.16b
    and v26.16b,v26.16b,v23.16b
    and v27.16b,v27.16b,v23.16b
.endif
    w7_each w7_dot,\m
.set H,H+1
.endr
.endif
.if \q == 4
    ldr d25,[x17,#(8*G)]
    ldr d27,[x17,#64]
    uxtl v25.8h,v25.8b
    fcvtl v27.4s,v27.4h
    uxtl2 v26.4s,v25.8h
    uxtl v25.4s,v25.4h
.else
    ldr s25,[x17,#(4*G)]
    sxtl v25.8h,v25.8b
    sxtl v25.4s,v25.4h
.if \mm
    dup v26.2d,v25.d[1]
    dup v25.2d,v25.d[0]
.endif
.endif
    w7_each w7_scale,\m
.set G,G+1
.endr
.if \q == 4
    ldp q25,q27,[x17,#32]
    ldr d29,[x17,#72]
    uxtl2 v26.8h,v25.16b
    uxtl v25.8h,v25.8b
    uxtl2 v28.8h,v27.16b
    uxtl v27.8h,v27.8b
.else
.if \mm
    w7_unzip 8,9
.if \m >= 4
    w7_unzip 10,11
.endif
.if \m == 8
    w7_unzip 12,13
    w7_unzip 14,15
.endif
.endif
    ldr d29,[x17,#64]
.endif
    fcvtl v29.4s,v29.4h
    w7_each w7_end,\m
    subs x7,x7,#1
    b.ne 2b
    w7_each w7_store,\m
    add x16,x16,#16
    subs x4,x4,#1
    b.ne 1b
    ldp d14,d15,[sp,#48]
    ldp d12,d13,[sp,#32]
    ldp d10,d11,[sp,#16]
    ldp d8,d9,[sp],#64
finish \name
.endm
w7_kernel oxe_w7_q4_m2_dot,4,2,0
w7_kernel oxe_w7_q4_m2_mm,4,2,1
w7_kernel oxe_w7_q4_m3_dot,4,3,0
w7_kernel oxe_w7_q4_m4_dot,4,4,0
w7_kernel oxe_w7_q4_m4_mm,4,4,1
w7_kernel oxe_w7_q6_m2_dot,6,2,0
w7_kernel oxe_w7_q6_m2_mm,6,2,1
w7_kernel oxe_w7_q6_m3_dot,6,3,0
w7_kernel oxe_w7_q6_m4_dot,6,4,0
w7_kernel oxe_w7_q6_m4_mm,6,4,1
w7_kernel oxe_w7_q6_m8_mm,6,8,1

// Single-lane decode uses the same packed weight traversal. Set up the
// pointer tables on the stack, then tail through the shared body.
entry oxe_w7_dense6
    stp x1,x2,[sp,#-32]!
    str x30,[sp,#16]
    mov x1,sp
    add x2,sp,#8
    bl OXE_SYM(oxe_w7_single)
    ldr x30,[sp,#16]
    add sp,sp,#32
finish oxe_w7_dense6
w7_kernel oxe_w7_single,6,1,0

// Sixteen tokens, one pass over each packed panel. Keep all sixteen
// activation pointers live. Q6 accumulates in v0..15 and spills FP sums
// only at block boundaries. Q4 keeps all 64 codes for four rows live
// instead, updating the FP tile after each ordered pair of groups.
.macro wide_each op
.if W7M > 0
    \op 0,8
.endif
.if W7M > 1
    \op 1,9
.endif
.if W7M > 2
    \op 2,10
.endif
.if W7M > 3
    \op 3,11
.endif
.if W7M > 4
    \op 4,12
.endif
.if W7M > 5
    \op 5,13
.endif
.if W7M > 6
    \op 6,14
.endif
.if W7M > 7
    \op 7,15
.endif
.if W7M > 8
    \op 8,19
.endif
.if W7M > 9
    \op 9,20
.endif
.if W7M > 10
    \op 10,21
.endif
.if W7M > 11
    \op 11,22
.endif
.if W7M > 12
    \op 12,23
.endif
.if W7M > 13
    \op 13,24
.endif
.if W7M > 14
    \op 14,25
.endif
.if W7M > 15
    \op 15,26
.endif
.endm
.macro wide_init i,p
    ldr x\p,[x1,#(8*\i)]
    str q31,[sp,#(128+16*\i)]
.endm
.macro wide_save i,p
    ldr x6,[x2,#(8*\i)]
    ldr q16,[sp,#(128+16*\i)]
    str q16,[x6,x16]
.endm
.macro wide_clear i,p
    movi v\i\().4s,#0
    add x\p,x\p,#4
.endm
// For up to eight lanes v0..7 hold integer sums and v16..23 stay live
// across K. Use v8..10 for inputs, dots and scales in this layout.
.macro wide_q6 i,p
.if W7REG
    ldr q8,[x\p],#16
    movi v9.4s,#0
    sdot v9.4s,v24.16b,v8.4b[0]
    sdot v9.4s,v25.16b,v8.4b[1]
    sdot v9.4s,v26.16b,v8.4b[2]
    sdot v9.4s,v27.16b,v8.4b[3]
    mla v\i\().4s,v9.4s,v10.4s
.else
    ldr q16,[x\p],#16
    movi v17.4s,#0
    sdot v17.4s,v24.16b,v16.4b[0]
    sdot v17.4s,v25.16b,v16.4b[1]
    sdot v17.4s,v26.16b,v16.4b[2]
    sdot v17.4s,v27.16b,v16.4b[3]
    mla v\i\().4s,v17.4s,v18.4s
.endif
.endm
.macro wide_q6_end i,p,a=0,b=0,s=16
    sub x6,x\p,#260
    ld1r {v24.4s},[x6]
.if !W7REG
    ldr q16,[sp,#(128+16*\i)]
.endif
    scvtf v\i\().4s,v\i\().4s
    fmul v24.4s,v29.4s,v24.4s
    fmul v24.4s,v24.4s,v\i\().4s
    fadd v\s\().4s,v\s\().4s,v24.4s
.if !W7REG
    str q16,[sp,#(128+16*\i)]
.endif
    add x\p,x\p,#32
.endm
// Reuse the same per-token scale for all four group pairs and the
// minimum subtraction. Only the weight scale differs in the latter.
.macro wide_product i,dst,w
.if \i < 4
    fmul v\dst\().4s,v\w\().4s,v24.s[\i]
.elseif \i < 8
    fmul v\dst\().4s,v\w\().4s,v28.s[\i-4]
.elseif \i < 12
    fmul v\dst\().4s,v\w\().4s,v29.s[\i-8]
.else
    fmul v\dst\().4s,v\w\().4s,v30.s[\i-12]
.endif
.endm
// Keep six or eight ordered sums in v16..23. Reuse v31 for each
// quarter of the activation, then for the scale product.
.macro wide_reg_q4 i,p,a,b,s
    add x6,x\p,x5
    movi v29.4s,#0
    movi v30.4s,#0
    ldr q31,[x6,#0]
    sdot v29.4s,v0.16b,v31.4b[0]
    sdot v29.4s,v1.16b,v31.4b[1]
    sdot v29.4s,v2.16b,v31.4b[2]
    sdot v29.4s,v3.16b,v31.4b[3]
    ldr q31,[x6,#32]
    sdot v30.4s,v8.16b,v31.4b[0]
    sdot v30.4s,v9.16b,v31.4b[1]
    sdot v30.4s,v10.16b,v31.4b[2]
    sdot v30.4s,v11.16b,v31.4b[3]
    ldr q31,[x6,#16]
    sdot v29.4s,v4.16b,v31.4b[0]
    sdot v29.4s,v5.16b,v31.4b[1]
    sdot v29.4s,v6.16b,v31.4b[2]
    sdot v29.4s,v7.16b,v31.4b[3]
    ldr q31,[x6,#48]
    sdot v30.4s,v12.16b,v31.4b[0]
    sdot v30.4s,v13.16b,v31.4b[1]
    sdot v30.4s,v14.16b,v31.4b[2]
    sdot v30.4s,v15.16b,v31.4b[3]
    wide_product \i,31,27
    mul v29.4s,v29.4s,v25.4s
    mul v30.4s,v30.4s,v26.4s
    scvtf v29.4s,v29.4s
    scvtf v30.4s,v30.4s
    fmla v\s\().4s,v31.4s,v29.4s
    fmla v\s\().4s,v31.4s,v30.4s
.endm
.macro wide_q4 i,p
    add x6,x\p,x5
    ldp q16,q17,[x6]
    ldp q18,q19,[x6,#32]
    movi v20.4s,#0
    movi v21.4s,#0
    ldr q23,[sp,#(128+16*\i)]
    sdot v20.4s,v0.16b,v16.4b[0]
    sdot v21.4s,v8.16b,v18.4b[0]
    sdot v20.4s,v1.16b,v16.4b[1]
    sdot v21.4s,v9.16b,v18.4b[1]
    sdot v20.4s,v2.16b,v16.4b[2]
    sdot v21.4s,v10.16b,v18.4b[2]
    sdot v20.4s,v3.16b,v16.4b[3]
    sdot v21.4s,v11.16b,v18.4b[3]
    sdot v20.4s,v4.16b,v17.4b[0]
    sdot v21.4s,v12.16b,v19.4b[0]
    sdot v20.4s,v5.16b,v17.4b[1]
    sdot v21.4s,v13.16b,v19.4b[1]
    sdot v20.4s,v6.16b,v17.4b[2]
    sdot v21.4s,v14.16b,v19.4b[2]
    sdot v20.4s,v7.16b,v17.4b[3]
    sdot v21.4s,v15.16b,v19.4b[3]
    wide_product \i,22,27
    mul v20.4s,v20.4s,v25.4s
    mul v21.4s,v21.4s,v26.4s
    scvtf v20.4s,v20.4s
    scvtf v21.4s,v21.4s
    fmla v23.4s,v22.4s,v20.4s
    fmla v23.4s,v22.4s,v21.4s
    str q23,[sp,#(128+16*\i)]
.endm
.macro wide_q4_end i,p
    ldr q16,[sp,#(128+16*\i)]
    w7_end \i,\p,0,8,16
    str q16,[sp,#(128+16*\i)]
.endm
// Q8_K paired sums split into signed high and unsigned low bytes.
// Each matrix product handles two tokens and two rows. Shift the high
// product before adding the low product, preserving the full signed sum.
.macro wide_min i,p,a=0,b=0,s=6
.if (\i%2)==0
    ldp q0,q1,[x27],#32
    movi v2.4s,#0
    movi v3.4s,#0
    smmla v2.4s,v1.16b,v25.16b
    smmla v3.4s,v1.16b,v26.16b
    shl v2.4s,v2.4s,#8
    shl v3.4s,v3.4s,#8
    usmmla v2.4s,v0.16b,v25.16b
    usmmla v3.4s,v0.16b,v26.16b
    zip1 v4.2d,v2.2d,v3.2d
.else
    zip2 v4.2d,v2.2d,v3.2d
.endif
.if !W7REG
    ldr q6,[sp,#(128+16*\i)]
.endif
    scvtf v4.4s,v4.4s
    wide_product \i,5,27
    fmul v4.4s,v5.4s,v4.4s
    fsub v\s\().4s,v\s\().4s,v4.4s
.if !W7REG
    str q6,[sp,#(128+16*\i)]
.endif
    add x\p,x\p,#292
.endm
.p2align 4
.Lw7_transpose:
    .byte 0,4,8,12,16,20,24,28,1,5,9,13,17,21,25,29
.macro wide16 name,q,m,reg=0,mixed=0
.set W7REG,\reg
.set W7M,\m
.set W7Q,\q
entry \name
.if W7REG
    stp x27,x28,[sp,#-128]!
.if \m == 8 && !\mixed
    mov x28,#0
.else
    mov x28,x5
.endif
.else
    stp x19,x20,[sp,#-400]!
    stp x27,x28,[sp,#384]
    mov x28,x5
    stp x21,x22,[sp,#16]
    stp x23,x24,[sp,#32]
    stp x25,x26,[sp,#48]
.endif
    stp d8,d9,[sp,#64]
    stp d10,d11,[sp,#80]
    stp d12,d13,[sp,#96]
    stp d14,d15,[sp,#112]
    mov x16,#0
1:
    movi v31.4s,#0
    mov x27,x28
.if W7REG
    w7_each w7_lane,\m
.else
    wide_each wide_init
.endif
    mov x7,x3
2:
    mov x17,x0
.set G,0
.if \q == 6
    add x0,x0,#72
    wide_each wide_clear
    mov x5,#4
3:
.rept 4
.if G%4 != 3
    ldp q24,q25,[x0],#32
    ldp q26,q27,[x0],#32
.endif
    w7_codes 24,28
    w7_codes 25,29
    w7_codes 26,30
    w7_codes 27,31
.if W7REG
    ldr s10,[x17,#(4*G)]
    sxtl v10.8h,v10.8b
    sxtl v10.4s,v10.4h
.else
    ldr s18,[x17,#(4*G)]
    sxtl v18.8h,v18.8b
    sxtl v18.4s,v18.4h
.endif
    wide_each wide_q6
.set G,G+1
.endr
    add x17,x17,#16
    subs x5,x5,#1
    b.ne 3b
    ldr d29,[x17]
    fcvtl v29.4s,v29.4h
.if W7REG
    w7_each wide_q6_end,\m
.else
    wide_each wide_q6_end
.endif
.else
    add x0,x0,#80
.if !W7REG
    movi v31.16b,#15
.endif
    ldr d27,[x17,#64]
    fcvtl v27.4s,v27.4h
    ld1 {v24.s}[0],[x8]
    ld1 {v24.s}[1],[x9]
    ld1 {v24.s}[2],[x10]
    ld1 {v24.s}[3],[x11]
    ld1 {v28.s}[0],[x12]
.if \m >= 6
    ld1 {v28.s}[1],[x13]
.endif
.if \m > 6
    ld1 {v28.s}[2],[x14]
.endif
.if \m >= 8
    ld1 {v28.s}[3],[x15]
.endif
.if \m > 8
    ld1 {v29.s}[0],[x19]
    ld1 {v29.s}[1],[x20]
.endif
.if \m > 10
    ld1 {v29.s}[2],[x21]
    ld1 {v29.s}[3],[x22]
.endif
.if \m > 12
    ld1 {v30.s}[0],[x23]
    ld1 {v30.s}[1],[x24]
.endif
.if \m > 14
    ld1 {v30.s}[2],[x25]
    ld1 {v30.s}[3],[x26]
.endif
    mov x5,#4
3:
.if W7REG
    movi v31.16b,#15
.endif
    ldp q0,q1,[x0],#32
    ldp q2,q3,[x0],#32
    ldp q4,q5,[x0],#32
    ldp q6,q7,[x0],#32
    ushr v8.16b,v0.16b,#4
    ushr v9.16b,v1.16b,#4
    ushr v10.16b,v2.16b,#4
    ushr v11.16b,v3.16b,#4
    ushr v12.16b,v4.16b,#4
    ushr v13.16b,v5.16b,#4
    ushr v14.16b,v6.16b,#4
    ushr v15.16b,v7.16b,#4
    and v0.16b,v0.16b,v31.16b
    and v1.16b,v1.16b,v31.16b
    and v2.16b,v2.16b,v31.16b
    and v3.16b,v3.16b,v31.16b
    and v4.16b,v4.16b,v31.16b
    and v5.16b,v5.16b,v31.16b
    and v6.16b,v6.16b,v31.16b
    and v7.16b,v7.16b,v31.16b
    ldr d25,[x17,#(8*G)]
    uxtl v25.8h,v25.8b
    uxtl2 v26.4s,v25.8h
    uxtl v25.4s,v25.4h
.if W7REG
    w7_each wide_reg_q4,\m
.else
    wide_each wide_q4
.endif
    add x5,x5,#64
    add x17,x17,#8
    cmp x5,#260
    b.ne 3b
    ldr d27,[x17,#40]
    fcvtl v27.4s,v27.4h
.if !W7REG || \m == 6 || \mixed
    cbz x27,4f
    ldp q0,q1,[x17]
    adr x6,.Lw7_transpose
    ldr q2,[x6]
    movi v3.16b,#2
    add v3.16b,v2.16b,v3.16b
    tbl v25.16b,{v0.16b,v1.16b},v2.16b
    tbl v26.16b,{v0.16b,v1.16b},v3.16b
.if W7REG
    w7_each wide_min,\m
.else
    wide_each wide_min
.endif
    b 5f
.endif
4:
    mov v29.16b,v27.16b
    ldp q25,q27,[x17]
    uxtl2 v26.8h,v25.16b
    uxtl v25.8h,v25.8b
    uxtl2 v28.8h,v27.16b
    uxtl v27.8h,v27.8b
.if W7REG
    w7_each w7_end,\m
.else
    wide_each wide_q4_end
.endif
5:
.endif
    subs x7,x7,#1
    b.ne 2b
.if W7REG
    w7_each w7_store,\m
.else
    wide_each wide_save
.endif
    add x16,x16,#16
    subs x4,x4,#1
    b.ne 1b
    ldp d14,d15,[sp,#112]
    ldp d12,d13,[sp,#96]
    ldp d10,d11,[sp,#80]
    ldp d8,d9,[sp,#64]
.if W7REG
    ldp x27,x28,[sp],#128
.else
    ldp x25,x26,[sp,#48]
    ldp x23,x24,[sp,#32]
    ldp x27,x28,[sp,#384]
    ldp x21,x22,[sp,#16]
    ldp x19,x20,[sp],#400
.endif
finish \name
.endm
wide16 oxe_w7_q4_m5_dot,4,5,1
wide16 oxe_w7_q4_m7_dot,4,7,1
wide16 oxe_w7_q4_m6_dot,4,6,1
wide16 oxe_w7_q4_m10_dot,4,10
wide16 oxe_w7_q4_m12_dot,4,12
wide16 oxe_w7_q4_m14_dot,4,14
wide16 oxe_w7_q4_m16_dot,4,16
wide16 oxe_w7_q6_m5_dot,6,5,1
wide16 oxe_w7_q6_m7_dot,6,7,1
wide16 oxe_w7_q6_m8_dot,6,8,1
wide16 oxe_w7_q6_m6_dot,6,6,1
wide16 oxe_w7_q6_m10_dot,6,10
wide16 oxe_w7_q6_m12_dot,6,12
wide16 oxe_w7_q6_m14_dot,6,14
wide16 oxe_w7_q6_m16_dot,6,16
// Mixed M8 receives packed minima in x5. wide_min uses v0..6 after
// the last SDOT, leaving all eight ordered sums live in v16..23.
wide16 oxe_w7_q4_m8_mix,4,8,1,1
wide16 oxe_w7_q4_m8_dot,4,8,1
