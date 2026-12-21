#include "oxe_wide.h"
.text
// Four rows at a time. v0..7 hold FP32 across K, v8..15 hold signed
// integer sums across 16 groups of 16 weights. v16..23 hold four
// planes of two adjacent row pairs, v24..27 are the dot products.
.macro q6pair p,a,b
.if \p < pairs
    ldp q26,q27,[x11],#32
    movi v24.4s,#0
    movi v25.4s,#0
.if odd && (\p == pairs-1)
    sdot v24.4s,v16.16b,v26.16b
    sdot v25.4s,v17.16b,v26.16b
    sdot v24.4s,v18.16b,v27.16b
    sdot v25.4s,v19.16b,v27.16b
.else
    smmla v24.4s,v16.16b,v26.16b
    smmla v25.4s,v17.16b,v26.16b
    smmla v24.4s,v18.16b,v27.16b
    smmla v25.4s,v19.16b,v27.16b
.endif
    mla v\a\().4s,v24.4s,v30.4s
    mla v\b\().4s,v25.4s,v31.4s
    ldp q26,q27,[x11],#32
    movi v24.4s,#0
    movi v25.4s,#0
.if odd && (\p == pairs-1)
    sdot v24.4s,v20.16b,v26.16b
    sdot v25.4s,v21.16b,v26.16b
    sdot v24.4s,v22.16b,v27.16b
    sdot v25.4s,v23.16b,v27.16b
.else
    smmla v24.4s,v20.16b,v26.16b
    smmla v25.4s,v21.16b,v26.16b
    smmla v24.4s,v22.16b,v27.16b
    smmla v25.4s,v23.16b,v27.16b
.endif
    mla v\a\().4s,v24.4s,v28.4s
    mla v\b\().4s,v25.4s,v29.4s
.endif
.endm

.macro code6 l,h
    shl v28.16b,v\h\().16b,#2
    sri v28.16b,v\l\().16b,#2
    shl v\l\().16b,v\l\().16b,#2
    sli v\l\().16b,v\h\().16b,#6
    and v\h\().16b,v28.16b,v31.16b
.endm

.macro step6 sb
    ldnp q16,q17,[x9,#(128*\sb)]
    ldnp q18,q19,[x9,#(128*\sb+64)]
    ldnp q20,q21,[x10,#(128*(\sb%2))]
    ldnp q22,q23,[x10,#(128*(\sb%2)+64)]
    movi v30.16b,#170
    movi v31.16b,#252
    eor v20.16b,v20.16b,v30.16b
    eor v21.16b,v21.16b,v30.16b
    eor v22.16b,v22.16b,v30.16b
    eor v23.16b,v23.16b,v30.16b
.if \sb >= 2
    ushr v20.16b,v20.16b,#2
    ushr v21.16b,v21.16b,#2
    ushr v22.16b,v22.16b,#2
    ushr v23.16b,v23.16b,#2
.endif
    code6 16,20
    code6 17,21
    code6 18,22
    code6 19,23
    ldr s24,[x13,#(8*\sb)]
    ldr s25,[x13,#(8*\sb+32)]
    zip1 v24.8b,v24.8b,v24.8b
    zip1 v25.8b,v25.8b,v25.8b
    sshll v24.8h,v24.8b,#0
    sshll v25.8h,v25.8b,#0
    sshll v30.4s,v24.4h,#0
    sshll2 v31.4s,v24.8h,#0
    sshll v28.4s,v25.4h,#0
    sshll2 v29.4s,v25.8h,#0
    prfm pldl1strm,[x9,#(3360+128*\sb)]
    prfm pldl1strm,[x10,#(3360+128*\sb)]
    q6pair 0,8,9
    q6pair 1,10,11
    q6pair 2,12,13
    q6pair 3,14,15
.endm

.macro fold6 p,a,b,c,d
.if \p < pairs
    ldr q18,[x12,#(16*\p)]
.if odd && (\p == pairs-1)
    addp v\a\().4s,v\a\().4s,v\b\().4s
    zip2 v\b\().4s,v\a\().4s,v\a\().4s
    zip1 v\a\().4s,v\a\().4s,v\a\().4s
.endif
    scvtf v19.4s,v\a\().4s,#2
    scvtf v20.4s,v\b\().4s,#2
    fmul v21.4s,v16.4s,v18.4s
    fmul v22.4s,v17.4s,v18.4s
    fmul v19.4s,v19.4s,v21.4s
    fmul v20.4s,v20.4s,v22.4s
    fadd v\c\().4s,v\c\().4s,v19.4s
    fadd v\d\().4s,v\d\().4s,v20.4s
.endif
.endm

.macro wide6 name,np,tail
    wide_begin \name,\np,\tail
1:  mov x17,#0
2:  mov x11,x1
    mov x12,x2
    mov x14,x0
    mov w3,w4
    movi v0.4s,#0
    movi v1.4s,#0
    movi v2.4s,#0
    movi v3.4s,#0
    movi v4.4s,#0
    movi v5.4s,#0
    movi v6.4s,#0
    movi v7.4s,#0
3:  add x9,x14,#144
    add x9,x9,x17,lsl #5
    add x10,x9,#1024
    add x13,x14,#16
    add x13,x13,x17,lsl #2
    prfm pldl1strm,[x14,#3360]
    prfm pldl1strm,[x14,#3488]
    mov w7,#2
    movi v8.4s,#0
    movi v9.4s,#0
    movi v10.4s,#0
    movi v11.4s,#0
    movi v12.4s,#0
    movi v13.4s,#0
    movi v14.4s,#0
    movi v15.4s,#0
4:  step6 0
    step6 1
    step6 2
    step6 3
    add x9,x9,#512
    add x10,x10,#256
    add x13,x13,#64
    subs w7,w7,#1
    b.ne 4b
    ldr d16,[x14,x17,lsl #3]
    zip2 v17.4h,v16.4h,v16.4h
    zip1 v16.4h,v16.4h,v16.4h
    fcvtl v17.4s,v17.4h
    fcvtl v16.4s,v16.4h
    fold6 0,8,9,0,1
    fold6 1,10,11,2,3
    fold6 2,12,13,4,5
    fold6 3,14,15,6,7
    add x12,x12,#(16*pairs)
    add x14,x14,#1680
    subs w3,w3,#1
    b.ne 3b
    emit4 0,0,1
    emit4 1,2,3
    emit4 2,4,5
    emit4 3,6,7
    add x8,x8,#16
    cbnz x17,5f
    mov x17,#1
    b 2b
5:  mov x0,x14
    subs w5,w5,#1
    b.ne 1b
    wide_finish \name
.endm

wide6 oxe_wide6_2,1,0
wide6 oxe_wide6_3,2,1
wide6 oxe_wide6_4,2,0
wide6 oxe_wide6_5,3,1
wide6 oxe_wide6_6,3,0
wide6 oxe_wide6_7,4,1
wide6 oxe_wide6_8,4,0

// At five or more pairs, trade row parallelism for a single weight pass.
// v0..7 are integer sums, v8..15 are the FP32 output and v24..25
// carry high bits from steps 0,1 into 2,3 respectively.
.macro lane6 ptr,p
.if pairs > \p
    ld1 {v16.16b-v19.16b},[\ptr],#64
    movi v30.4s,#0
    movi v31.4s,#0
.if odd && (\p == pairs-1)
    sdot v30.4s,v20.16b,v16.16b
    sdot v31.4s,v22.16b,v18.16b
    sdot v30.4s,v21.16b,v17.16b
    sdot v31.4s,v23.16b,v19.16b
.else
    smmla v30.4s,v20.16b,v16.16b
    smmla v31.4s,v22.16b,v18.16b
    smmla v30.4s,v21.16b,v17.16b
    smmla v31.4s,v23.16b,v19.16b
.endif
    mla v\p\().4s,v30.4s,v26.4s
    mla v\p\().4s,v31.4s,v27.4s
.endif
.endm

.macro subblock sb, ptr
    .if \sb < 2
    movi v30.16b,#170
    ldr q24, [x10, #(\sb*128)]
    ldr q25, [x10, #(\sb*128 + 64)]
    // Flip bit 5 in all four codes. Keep this plane for sb+2.
    eor v24.16b, v24.16b, v30.16b
    eor v25.16b, v25.16b, v30.16b
    .endif
    prfm pldl1strm,[x9,#(3360+128*\sb)]
    ldr q16, [x9, #(\sb*128)]
    ldr q17, [x9, #(\sb*128 + 64)]
    ldr h26, [x13, #(\sb*8)]
    ldr h27, [x13, #(\sb*8 + 32)]
    tbl v26.16b, {v26.16b}, v29.16b
    tbl v27.16b, {v27.16b}, v29.16b
    // Signed byte = 4*(code-32). SRI supplies the upper nibble
    // in bits 5:2, then AND clears the two stray low bits.
    shl v20.16b, v16.16b, #2
    shl v21.16b, v17.16b, #2
    .if \sb < 2
    shl v22.16b, v24.16b, #2
    shl v23.16b, v25.16b, #2
    sli v20.16b, v24.16b, #6
    sli v21.16b, v25.16b, #6
    .else
    ushr v22.16b, v24.16b, #2
    ushr v23.16b, v25.16b, #2
    sli v20.16b, v22.16b, #6
    sli v21.16b, v23.16b, #6
    .endif
    sshr v26.4s, v26.4s, #24
    sshr v27.4s, v27.4s, #24
    .if \sb < 2
    sri v22.16b, v16.16b, #2
    sri v23.16b, v17.16b, #2
    and v22.16b, v22.16b, v28.16b
    and v23.16b, v23.16b, v28.16b
    .else
    sri v24.16b, v16.16b, #2
    sri v25.16b, v17.16b, #2
    and v22.16b, v24.16b, v28.16b
    and v23.16b, v25.16b, v28.16b
    .endif

    lane6 \ptr, 0
    lane6 \ptr, 1
    lane6 \ptr, 2
    lane6 \ptr, 3
    lane6 \ptr, 4
    lane6 \ptr, 5
    lane6 \ptr, 6
    lane6 \ptr, 7

.if (\sb & 1)
    add \ptr,\ptr,#(pairs*128)
.endif
.endm

.macro finish6 p,f
.if pairs > \p
    ldr q17,[x12,#(16*\p)]
.if odd && (\p == pairs-1)
    addp v\p\().4s,v\p\().4s,v\p\().4s
    zip1 v\p\().4s,v\p\().4s,v\p\().4s
.endif
    scvtf v18.4s,v\p\().4s,#2
    fmul v17.4s,v17.4s,v16.4s
    fmul v18.4s,v18.4s,v17.4s
    fadd v\f\().4s,v\f\().4s,v18.4s
.endif
.endm

.macro out6 p,f
.if pairs > \p
    ldr x11,[x6,#(16*\p)]
    uzp1 v16.4s,v\f\().4s,v\f\().4s
    str d16,[x11,x8]
.if !odd || (\p != pairs-1)
    ldr x11,[x6,#(16*\p+8)]
    uzp2 v17.4s,v\f\().4s,v\f\().4s
    str d17,[x11,x8]
.endif
.endif
.endm

.macro panel6 name,np,tail
    wide_begin \name,\np,\tail
    movi v28.16b,#252
    movi v29.16b,#1
    mov v29.d[0],xzr
1:  mov x17,#0
2:  mov x11,x1
    add x15,x1,#(pairs*128)
    mov x12,x2
    mov x14,x0
    mov w3,w4
    movi v8.4s,#0
    movi v9.4s,#0
    movi v10.4s,#0
    movi v11.4s,#0
    movi v12.4s,#0
    movi v13.4s,#0
    movi v14.4s,#0
    movi v15.4s,#0

3:  add x9,x14,#144
    add x9,x9,x17,lsl #4
    add x10,x9,#1024
    add x13,x14,#16
    add x13,x13,x17,lsl #1
    mov w7,#2
    prfm pldl1strm,[x14,#3360]
    movi v0.4s,#0
    movi v1.4s,#0
    movi v2.4s,#0
    movi v3.4s,#0
    movi v4.4s,#0
    movi v5.4s,#0
    movi v6.4s,#0
    movi v7.4s,#0

4:  prfm pldl1strm,[x10,#3360]
    subblock 0,x11
    subblock 2,x15
    prfm pldl1strm,[x10,#3488]
    subblock 1,x11
    subblock 3,x15
    add x9,x9,#512
    add x10,x10,#256
    add x13,x13,#64
    subs w7,w7,#1
    b.ne 4b
    ldr s16,[x14,x17,lsl #2]
    zip1 v16.4h,v16.4h,v16.4h
    fcvtl v16.4s,v16.4h
    finish6 0,8
    finish6 1,9
    finish6 2,10
    finish6 3,11
    finish6 4,12
    finish6 5,13
    finish6 6,14
    finish6 7,15
    add x12,x12,#(16*pairs)
    add x14,x14,#1680
    subs w3,w3,#1
    b.ne 3b
    out6 0,8
    out6 1,9
    out6 2,10
    out6 3,11
    out6 4,12
    out6 5,13
    out6 6,14
    out6 7,15
    add x8,x8,#8
    add x17,x17,#1
    cmp x17,#4
    b.ne 2b
    mov x0,x14
    subs w5,w5,#1
    b.ne 1b
    wide_finish \name
.endm
panel6 oxe_wide6_9,5,1
panel6 oxe_wide6_10,5,0
panel6 oxe_wide6_11,6,1
panel6 oxe_wide6_12,6,0
panel6 oxe_wide6_13,7,1
panel6 oxe_wide6_14,7,0
panel6 oxe_wide6_15,8,1
panel6 oxe_wide6_16,8,0
OXE_STACK_NOTE
