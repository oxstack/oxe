#include "oxe_wide.h"
.text
// Finish all eight rows before moving to the next 1680-byte K block.
// Keep integer sums in registers. The FP32 fold needs 64 bytes per
// activation pair (512 bytes maximum) plus the 64-byte ABI save area.
// Separate multiply and add preserve the split-rounding reference.
// Each half visits 0,2,1,3 to reuse the high plane. MUL seeds the first
// scaled dot, so later MLAs need no explicit zeroing of the sums.
.macro clear6
    movi v0.4s,#0
    .set slot,0
    .rept (2*pairs)
    stp q0,q0,[sp,#slot]
    .set slot,slot+32
    .endr
.endm

// Stream four blocks ahead, once per block across all row pairs.
.macro prefetch6
    prfm pldl1strm,[x14,#6720]
    prfm pldl1strm,[x14,#6976]
    prfm pldl1strm,[x14,#7232]
    prfm pldl1strm,[x14,#7488]
    prfm pldl1strm,[x14,#7744]
    prfm pldl1strm,[x14,#8000]
    prfm pldl1strm,[x14,#8256]
.endm

// T2..4 share each activation across four rows. v4..7 retain the high
// plane, v8..11 hold integer sums and v12..13 are the sign and bit masks.
.macro q6pair p,a,b,ptr
.if \p < pairs
    ldp q26,q27,[\ptr,#(64*\p)]
    ldp q2,q3,[\ptr,#(64*\p+32)]
    movi v24.4s,#0
    movi v25.4s,#0
    movi v0.4s,#0
    movi v1.4s,#0
.if odd && (\p == pairs-1)
    q6dot sdot
.else
    q6dot smmla
.endif
.if first
    mul v\a\().4s,v24.4s,v30.4s
    mul v\b\().4s,v25.4s,v31.4s
.else
    mla v\a\().4s,v24.4s,v30.4s
    mla v\b\().4s,v25.4s,v31.4s
.endif
    mla v\a\().4s,v0.4s,v28.4s
    mla v\b\().4s,v1.4s,v29.4s
.endif
.endm
.macro q6dot op
    \op v24.4s,v16.16b,v26.16b
    \op v25.4s,v17.16b,v26.16b
    \op v0.4s,v20.16b,v2.16b
    \op v1.4s,v21.16b,v2.16b
    \op v24.4s,v18.16b,v27.16b
    \op v25.4s,v19.16b,v27.16b
    \op v0.4s,v22.16b,v3.16b
    \op v1.4s,v23.16b,v3.16b
.endm

.macro unpack6 sb,lo,hi,out
.if \sb < 2
    shl v\out\().16b,v\hi\().16b,#2
    sri v\out\().16b,v\lo\().16b,#2
    shl v\lo\().16b,v\lo\().16b,#2
    sli v\lo\().16b,v\hi\().16b,#6
    and v\out\().16b,v\out\().16b,v13.16b
.else
    ushr v\out\().16b,v\hi\().16b,#2
    sri v\hi\().16b,v\lo\().16b,#2
    shl v\lo\().16b,v\lo\().16b,#2
    sli v\lo\().16b,v\out\().16b,#6
    and v\out\().16b,v\hi\().16b,v13.16b
.endif
.endm

.macro step6 sb,ptr
    ldp q16,q17,[x9,#(half6*512+128*\sb)]
    ldp q18,q19,[x9,#(half6*512+128*\sb+64)]

.if \sb < 2
    ldp q4,q5,[x10,#(half6*256+128*\sb)]
    ldp q6,q7,[x10,#(half6*256+128*\sb+64)]

    eor v4.16b,v4.16b,v12.16b
    eor v5.16b,v5.16b,v12.16b
    eor v6.16b,v6.16b,v12.16b
    eor v7.16b,v7.16b,v12.16b
.endif
    unpack6 \sb,16,4,20
    unpack6 \sb,17,5,21
    unpack6 \sb,18,6,22
    unpack6 \sb,19,7,23
    ldr s24,[x13,#(half6*64+8*\sb)]
    ldr s25,[x13,#(half6*64+8*\sb+32)]
    // Broadcast each signed scale into the high byte of two lanes.
    tbl v30.16b,{v24.16b},v14.16b
    tbl v31.16b,{v24.16b},v15.16b
    tbl v28.16b,{v25.16b},v14.16b
    tbl v29.16b,{v25.16b},v15.16b
    sshr v30.4s,v30.4s,#24
    sshr v31.4s,v31.4s,#24
    sshr v28.4s,v28.4s,#24
    sshr v29.4s,v29.4s,#24
    q6pair 0,8,9,\ptr
    q6pair 1,10,11,\ptr

    add \ptr,\ptr,#(256*pairs)
.endm

.macro fold6 p,a,b
.if \p < pairs
    ldp q23,q24,[x16,#(32*\p)]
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
    fadd v23.4s,v23.4s,v19.4s
    fadd v24.4s,v24.4s,v20.4s
    stp q23,q24,[x16,#(32*\p)]
.endif
.endm

.macro wide6 name,np,tail
    wide_begin \name,\np,\tail
    movi v14.16b,#1
    movi v15.16b,#2
    mov v14.d[0],xzr
    add v15.16b,v15.16b,v14.16b
    sub sp,sp,#(64*pairs)
1:  clear6

    movi v12.16b,#170
    movi v13.16b,#252
    mov x7,x1
    mov x12,x2
    mov x14,x0
    mov w3,w4
    mov x17,#0
3:  prefetch6

6:  mov x11,x7
    add x9,x14,#144
    add x9,x9,x17,lsl #5
    add x10,x9,#1024
    add x13,x14,#16
    add x13,x13,x17,lsl #2

    .set first,1
    // Four independent activation streams. Interleave 0/2 and 1/3
    // so the upper plane stays live until its second use.
    add x15,x7,#(128*pairs)
    add x0,x7,#(64*pairs)
    add x16,x7,#(192*pairs)
    .set half6,0
    .rept 2
    step6 0,x11
    .set first,0
    step6 2,x15
    step6 1,x0
    step6 3,x16
    .set half6,1
    .endr
    ldr d16,[x14,x17,lsl #3]
    zip2 v17.4h,v16.4h,v16.4h
    zip1 v16.4h,v16.4h,v16.4h
    fcvtl v17.4s,v17.4h
    fcvtl v16.4s,v16.4h
    mov x16,sp
    add x16,x16,x17,lsl #(4+pairs)
    fold6 0,8,9
    fold6 1,10,11

    eor x17,x17,#1
    cbnz x17,6b
    mov x7,x11
    add x12,x12,#(16*pairs)
    add x14,x14,#1680
    subs w3,w3,#1
    b.ne 3b
    mov x16,sp
    mov w3,#2
8:
.if pairs > 0
    ldp q0,q1,[x16],#32
    emit4 0,0,1
.endif
.if pairs > 1
    ldp q0,q1,[x16],#32
    emit4 1,0,1
.endif
    add x8,x8,#16
    subs w3,w3,#1
    b.ne 8b
    mov x0,x14
    subs w5,w5,#1
    b.ne 1b
    add sp,sp,#(64*pairs)
    wide_finish \name
.endm

wide6 oxe_wide6_2,1,0
wide6 oxe_wide6_3,2,1
wide6 oxe_wide6_4,2,0

// T5..16 use two rows. Interleave four independent dot chains across
// two activation pairs, keeping v0..7 live until the FP32 fold.
.macro dot6 op,a,b,l,h
    \op v\a\().4s,v20.16b,v\l\().16b
    \op v\b\().4s,v22.16b,v\h\().16b
.endm
.macro dot6b op,a,b,l,h
    \op v\a\().4s,v21.16b,v\l\().16b
    \op v\b\().4s,v23.16b,v\h\().16b
.endm
.macro lane6 ptr,p,q
.if pairs > \p
    ld1 {v12.16b-v15.16b},[\ptr],#64
    movi v8.4s,#0
    movi v9.4s,#0
.if pairs > \q
    ld1 {v16.16b-v19.16b},[\ptr],#64
    movi v10.4s,#0
    movi v11.4s,#0
.endif
.if odd && (\p == pairs-1)
    dot6 sdot,8,9,12,14
.else
    dot6 smmla,8,9,12,14
.endif
.if pairs > \q
.if odd && (\q == pairs-1)
    dot6 sdot,10,11,16,18
.else
    dot6 smmla,10,11,16,18
.endif
.endif
.if odd && (\p == pairs-1)
    dot6b sdot,8,9,13,15
.else
    dot6b smmla,8,9,13,15
.endif
.if pairs > \q
.if odd && (\q == pairs-1)
    dot6b sdot,10,11,17,19
.else
    dot6b smmla,10,11,17,19
.endif
.endif
.if first
    mul v\p\().4s,v8.4s,v26.4s
.if pairs > \q
    mul v\q\().4s,v10.4s,v26.4s
.endif
.else
    mla v\p\().4s,v8.4s,v26.4s
.if pairs > \q
    mla v\q\().4s,v10.4s,v26.4s
.endif
.endif
    mla v\p\().4s,v9.4s,v27.4s
.if pairs > \q
    mla v\q\().4s,v11.4s,v27.4s
.endif
.endif
.endm

.macro subblock sb, ptr
    .if \sb < 2
    ldr q24, [x10, #(half6*256+\sb*128)]
    ldr q25, [x10, #(half6*256+\sb*128 + 64)]
    // Flip bit 5 in all four codes. Keep this plane for sb+2.
    eor v24.16b, v24.16b, v30.16b
    eor v25.16b, v25.16b, v30.16b
    .endif
    ldr q16, [x9, #(half6*512+\sb*128)]
    ldr q17, [x9, #(half6*512+\sb*128 + 64)]
    ldr h26, [x13, #(half6*64+\sb*8)]
    ldr h27, [x13, #(half6*64+\sb*8 + 32)]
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

    lane6 \ptr,0,1
    lane6 \ptr,2,3
    lane6 \ptr,4,5
    lane6 \ptr,6,7

.if (\sb & 1)
    add \ptr,\ptr,#(pairs*128)
.endif
.endm

// Load and store adjacent accumulators together, with a single for an odd count.
.macro finish6 p
.if pairs > \p
.if (\p & 1) == 0
.if pairs > (\p+1)
    ldp q17,q19,[x12,#(16*\p)]
    ldp q20,q21,[x16,#(16*\p)]
.else
    ldr q17,[x12,#(16*\p)]
    ldr q20,[x16,#(16*\p)]
.endif
.endif
.if odd && (\p == pairs-1)
    addp v\p\().4s,v\p\().4s,v\p\().4s
    zip1 v\p\().4s,v\p\().4s,v\p\().4s
.endif
    scvtf v18.4s,v\p\().4s,#2
.if (\p & 1) == 0
    fmul v17.4s,v17.4s,v16.4s
    fmul v18.4s,v18.4s,v17.4s
    fadd v20.4s,v20.4s,v18.4s
.if pairs == (\p+1)
    str q20,[x16,#(16*\p)]
.endif
.else
    fmul v19.4s,v19.4s,v16.4s
    fmul v18.4s,v18.4s,v19.4s
    fadd v21.4s,v21.4s,v18.4s
    stp q20,q21,[x16,#(16*(\p-1))]
.endif
.endif
.endm

.macro out6 p
.if pairs > \p
    ldr q0,[x16,#(16*\p)]
    ldr q1,[x16,#(16*(pairs+\p))]
    emit4 \p,0,1
.endif
.endm

.macro panel6 name,np,tail
    wide_begin \name,\np,\tail
    movi v30.16b,#170
    movi v28.16b,#252
    movi v29.16b,#1
    mov v29.d[0],xzr
    sub sp,sp,#(64*pairs)
1:  clear6

    mov x12,x2
    mov x14,x0
    mov w3,w4
    mov x7,x1
3:  mov x16,sp
    mov x17,#0

    prefetch6
2:  mov x11,x7
    add x15,x7,#(pairs*128)
    add x9,x14,#144
    add x9,x9,x17,lsl #4
    add x10,x9,#1024
    add x13,x14,#16
    add x13,x13,x17,lsl #1
    .set first,1
    .set half6,0
    .rept 2
    subblock 0,x11
    .set first,0
    subblock 2,x15
    subblock 1,x11
    subblock 3,x15
    .set half6,1
    .endr
    ldr s16,[x14,x17,lsl #2]
    zip1 v16.4h,v16.4h,v16.4h
    fcvtl v16.4s,v16.4h
    finish6 0
    finish6 1
    finish6 2
    finish6 3
    finish6 4
    finish6 5
    finish6 6
    finish6 7
    add x16,x16,#(16*pairs)
    add x17,x17,#1
    cmp x17,#4
    b.ne 2b
    mov x7,x11
    add x12,x12,#(16*pairs)
    add x14,x14,#1680
    subs w3,w3,#1
    b.ne 3b
    mov x16,sp
    mov w3,#2
8:
    out6 0
    out6 1
    out6 2
    out6 3
    out6 4
    out6 5
    out6 6
    out6 7
    add x16,x16,#(32*pairs)
    add x8,x8,#16
    subs w3,w3,#1
    b.ne 8b
    mov x0,x14
    subs w5,w5,#1
    b.ne 1b
    add sp,sp,#(64*pairs)
    wide_finish \name
.endm
panel6 oxe_wide6_5,3,1
panel6 oxe_wide6_6,3,0
panel6 oxe_wide6_7,4,1
panel6 oxe_wide6_8,4,0
panel6 oxe_wide6_9,5,1
panel6 oxe_wide6_10,5,0
panel6 oxe_wide6_11,6,1
panel6 oxe_wide6_12,6,0
panel6 oxe_wide6_13,7,1
panel6 oxe_wide6_14,7,0
panel6 oxe_wide6_15,8,1
panel6 oxe_wide6_16,8,0
OXE_STACK_NOTE
