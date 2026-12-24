#include "oxe_wide.h"
.text
// Four row pairs per group, two at a time. v0..7 survive the entire K fold.
// The final unpaired activation is broadcast into both halves for SDOT.
.macro narrow_dot p,a,b,c,d
.if \p < pairs
    ldp q12,q14,[x11,#(32*(kstep*pairs+\p))]
.if odd && (\p == pairs-1)
    sdot v\a\().4s,v8.16b,v12.16b
    sdot v\b\().4s,v9.16b,v14.16b
    sdot v\c\().4s,v10.16b,v12.16b
    sdot v\d\().4s,v11.16b,v14.16b
.else
    smmla v\a\().4s,v8.16b,v12.16b
    smmla v\b\().4s,v9.16b,v14.16b
    smmla v\c\().4s,v10.16b,v12.16b
    smmla v\d\().4s,v11.16b,v14.16b
.endif
.endif
.endm

.macro narrow_fold p,a,b,acc,scale
.if \p < pairs
.if \scale == 12
    ldr q12,[x12,#(16*\p)]
    fmul v12.4s,v12.4s,v10.4s
.endif
    mul v\a\().4s,v\a\().4s,v8.4s
    mul v\b\().4s,v\b\().4s,v9.4s
    scvtf v\a\().4s,v\a\().4s
    scvtf v\b\().4s,v\b\().4s
    fmla v\acc\().4s,v\scale\().4s,v\a\().4s
    fmla v\acc\().4s,v\scale\().4s,v\b\().4s
.endif
.endm

.macro reduce_tail a,b,c,d
    addp v\a\().4s,v\a\().4s,v\b\().4s
    addp v\c\().4s,v\c\().4s,v\d\().4s
    zip2 v\b\().4s,v\a\().4s,v\a\().4s
    zip1 v\a\().4s,v\a\().4s,v\a\().4s
    zip2 v\d\().4s,v\c\().4s,v\c\().4s
    zip1 v\c\().4s,v\c\().4s,v\c\().4s
.endm

.macro correction p,a,b
.if \p < pairs
    ldp q16,q17,[x13,#(32*\p)]
    ldr q18,[x12,#(16*\p)]
    movi v19.4s,#0
    movi v20.4s,#0
    smmla v19.4s,v17.16b,v8.16b
    smmla v20.4s,v17.16b,v9.16b
    shl v19.4s,v19.4s,#8
    shl v20.4s,v20.4s,#8
    usmmla v19.4s,v16.16b,v8.16b
    usmmla v20.4s,v16.16b,v9.16b
    fmul v21.4s,v10.4s,v18.4s
    fmul v22.4s,v11.4s,v18.4s
    tbl v19.16b,{v19.16b},v14.16b
    tbl v20.16b,{v20.16b},v14.16b
    scvtf v19.4s,v19.4s
    scvtf v20.4s,v20.4s
    fmul v19.4s,v19.4s,v21.4s
    fmul v20.4s,v20.4s,v22.4s
    fsub v\a\().4s,v\a\().4s,v19.4s
    fsub v\b\().4s,v\b\().4s,v20.4s
.endif
.endm

.macro wide4 name,np,tail
    wide_begin \name,\np,\tail
    adr x17,Lq4_tables
    // Two pairs leave v4..7 and v24..27 free across the four subblocks.
    // Keep scale indices and the nibble mask out of the dot chains.
.if pairs <= 2
    ldp q4,q5,[x17,#48]
    ldp q6,q7,[x17,#80]
    ldr q24,[x17]
    ldp q25,q26,[x17,#16]
    movi v27.16b,#15
.endif
1:  mov x10,#0
2:  mov x11,x1
    mov x12,x2
    mov x13,x3
    mov x14,x0
    mov w15,w4
    movi v0.4s,#0
    movi v1.4s,#0
    movi v2.4s,#0
    movi v3.4s,#0
.if pairs > 2
    movi v4.4s,#0
    movi v5.4s,#0
    movi v6.4s,#0
    movi v7.4s,#0
.endif
3:  add x0,x14,#32
    add x9,x14,#128
    add x9,x9,x10,lsl #5
    add x16,x14,x10,lsl #3
    prfm pldl1keep,[x14,#2304]
    prfm pldl1keep,[x14,#2560]
    prfm pldl1keep,[x14,#2816]
    prfm pldl1keep,[x14,#3072]
    // v28..31 are free through three pairs. Hoist both row
    // products for the first two pairs across the four steps.
.if pairs <= 3
    ldr d10,[x16]
    zip2 v11.4h,v10.4h,v10.4h
    zip1 v10.4h,v10.4h,v10.4h
    fcvtl v11.4s,v11.4h
    fcvtl v10.4s,v10.4h
    ldr q12,[x12]
    fmul v28.4s,v10.4s,v12.4s
    fmul v29.4s,v11.4s,v12.4s
.if pairs >= 2
    ldr q12,[x12,#16]
    fmul v30.4s,v10.4s,v12.4s
    fmul v31.4s,v11.4s,v12.4s
.endif
.endif
    mov w7,#4
4:
.if pairs >= 1
    movi v16.4s,#0
    movi v17.4s,#0
    movi v18.4s,#0
    movi v19.4s,#0
.endif
.if pairs >= 2
    movi v20.4s,#0
    movi v21.4s,#0
    movi v22.4s,#0
    movi v23.4s,#0
.endif
.if pairs >= 3
    movi v24.4s,#0
    movi v25.4s,#0
    movi v26.4s,#0
    movi v27.4s,#0
.endif
.if pairs >= 4
    movi v28.4s,#0
    movi v29.4s,#0
    movi v30.4s,#0
    movi v31.4s,#0
.endif
    // Independent load addresses for all four K steps.
    .set kstep,0
    .rept 4
    ldp q9,q11,[x9,#(64*kstep)]
.if pairs <= 2
    and v8.16b,v9.16b,v27.16b
    and v10.16b,v11.16b,v27.16b
.else
    movi v14.16b,#15
    and v8.16b,v9.16b,v14.16b
    and v10.16b,v11.16b,v14.16b
.endif
    ushr v9.16b,v9.16b,#4
    ushr v11.16b,v11.16b,#4
    narrow_dot 0,16,17,18,19
    narrow_dot 1,20,21,22,23
    narrow_dot 2,24,25,26,27
    narrow_dot 3,28,29,30,31
    .set kstep,kstep+1
    .endr
    add x9,x9,#256
    add x11,x11,#(128*pairs)

.if odd
.if pairs == 1
    reduce_tail 16,17,18,19
.elseif pairs == 2
    reduce_tail 20,21,22,23
.elseif pairs == 3
    reduce_tail 24,25,26,27
.else
    reduce_tail 28,29,30,31
.endif
.endif
    // Two scale records. Gather four scales and four minima from each.
    ldr q8,[x0],#16
    ldr d9,[x0],#8
.if pairs <= 2
    tbl v10.16b,{v8.16b,v9.16b},v24.16b
.else
    ldr q10,[x17]
    tbl v10.16b,{v8.16b,v9.16b},v10.16b
.endif
    cbnz x10,5f
    movi v11.16b,#63
    and v11.16b,v10.16b,v11.16b
    b 6f
5:
.if pairs <= 2
    tbl v11.16b,{v8.16b,v9.16b},v25.16b
    mov v12.16b,v26.16b
.else
    ldp q11,q12,[x17,#16]
    tbl v11.16b,{v8.16b,v9.16b},v11.16b
.endif
    ushr v10.16b,v10.16b,#6
    ushl v11.16b,v11.16b,v12.16b
    sli v11.16b,v10.16b,#4
6:  // Collect the four pairs of minima for the block correction.
    ext v15.16b,v15.16b,v15.16b,#8
    mov v15.d[1],v11.d[1]
    cmp w7,#3
    b.ne 8f
    mov v13.16b,v15.16b
8:
.if pairs >= 3
    ldr d10,[x16]
    zip1 v10.4h,v10.4h,v10.4h
    fcvtl v10.4s,v10.4h
.endif
.if pairs <= 2
    tbl v8.16b,{v11.16b},v4.16b
.else
    ldr q14,[x17,#48]
    tbl v8.16b,{v11.16b},v14.16b
.endif
.if pairs <= 2
    tbl v9.16b,{v11.16b},v5.16b
.else
    ldr q14,[x17,#64]
    tbl v9.16b,{v11.16b},v14.16b
.endif
.if pairs <= 3
    narrow_fold 0,16,17,0,28
    narrow_fold 1,20,21,2,30
.else
    narrow_fold 0,16,17,0,12
    narrow_fold 1,20,21,2,12
.endif
    narrow_fold 2,24,25,4,12
    narrow_fold 3,28,29,6,12

.if pairs >= 3
    ldr d10,[x16]
    zip2 v10.4h,v10.4h,v10.4h
    fcvtl v10.4s,v10.4h
.endif
.if pairs <= 2
    tbl v8.16b,{v11.16b},v6.16b
.else
    ldr q14,[x17,#80]
    tbl v8.16b,{v11.16b},v14.16b
.endif
.if pairs <= 2
    tbl v9.16b,{v11.16b},v7.16b
.else
    ldr q14,[x17,#96]
    tbl v9.16b,{v11.16b},v14.16b
.endif
.if pairs <= 3
    narrow_fold 0,18,19,1,29
    narrow_fold 1,22,23,3,31
.else
    narrow_fold 0,18,19,1,12
    narrow_fold 1,22,23,3,12
.endif
    narrow_fold 2,26,27,5,12
    narrow_fold 3,30,31,7,12

    subs w7,w7,#1
    b.ne 4b
    ldp q8,q9,[x17,#112]
    mov v14.16b,v15.16b
    tbl v8.16b,{v13.16b,v14.16b},v8.16b
    tbl v9.16b,{v13.16b,v14.16b},v9.16b
    ldr q14,[x17,#144]
    ldr d10,[x16,#16]
    zip2 v11.4h,v10.4h,v10.4h
    zip1 v10.4h,v10.4h,v10.4h
    fcvtl v11.4s,v11.4h
    fcvtl v10.4s,v10.4h
    correction 0,0,1
    correction 1,2,3
    correction 2,4,5
    correction 3,6,7
    add x12,x12,#(16*pairs)
    add x13,x13,#(32*pairs)
    add x14,x14,#1152
    subs w15,w15,#1
    b.ne 3b
    emit4 0,0,1
    emit4 1,2,3
    emit4 2,4,5
    emit4 3,6,7
    add x8,x8,#16
    mov x0,x14
    cbnz x10,7f
    mov x10,#1
    mov w9,#1152
    umsubl x0,w4,w9,x14
    b 2b
7:  subs w5,w5,#1
    b.ne 1b
    wide_finish \name
.endm

.p2align 4
Lq4_tables:
.byte 0,1,2,3,12,13,14,15,4,5,6,7,16,17,18,19
.byte 8,9,10,11,20,21,22,23,8,9,10,11,20,21,22,23
.byte 0,0,0,0,0,0,0,0,252,252,252,252,252,252,252,252
.byte 0,255,255,255,0,255,255,255,1,255,255,255,1,255,255,255
.byte 4,255,255,255,4,255,255,255,5,255,255,255,5,255,255,255
.byte 2,255,255,255,2,255,255,255,3,255,255,255,3,255,255,255
.byte 6,255,255,255,6,255,255,255,7,255,255,255,7,255,255,255
.byte 0,4,8,12,16,20,24,28,1,5,9,13,17,21,25,29
.byte 2,6,10,14,18,22,26,30,3,7,11,15,19,23,27,31
.byte 0,1,2,3,8,9,10,11,4,5,6,7,12,13,14,15
wide4 oxe_wide4_2,1,0
wide4 oxe_wide4_3,2,1
wide4 oxe_wide4_4,2,0
wide4 oxe_wide4_5,3,1
wide4 oxe_wide4_6,3,0
wide4 oxe_wide4_7,4,1
wide4 oxe_wide4_8,4,0
OXE_STACK_NOTE
