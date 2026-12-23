// SPDX-License-Identifier: MIT
// x0 = [panels,K,8] BF16, x1 = [T,K] float, x2 = output,
// x3 = K, x4 = output stride in bytes, x5 = T (1..8).
// Keep each FP32 lane ordered. A horizontal FMLA reduction changes router bits.
.text
.p2align 5
.ifdef FITQ_DARWIN
.globl _fitq_bf16_ordered
_fitq_bf16_ordered:
.else
.global fitq_bf16_ordered
.hidden fitq_bf16_ordered
fitq_bf16_ordered:
.endif
    lsl x6, x3, #2
    add x7, x1, x6
    add x8, x7, x6
    add x9, x8, x6
    add x10, x9, x6
    add x11, x10, x6
    add x12, x11, x6
    add x13, x12, x6
    adr x14, .Ltable
    ldrsw x15, [x14,x5,lsl #2]
    add x14,x14,x15
    br x14
.Ltable:
    .word 0
.irp t,1,2,3,4,5,6,7,8
    .word .Lt\t - .Ltable
.endr

.macro update ptr,lo,hi
    ldr s2,[\ptr],#4
    fmul v3.4s,v0.4s,v2.s[0]
    fmul v4.4s,v1.4s,v2.s[0]
    fadd \lo\().4s,\lo\().4s,v3.4s
    fadd \hi\().4s,\hi\().4s,v4.4s
.endm

.macro update_lane src,lane,lo,hi
    fmul v3.4s,v0.4s,\src\().s[\lane]
    fmul v4.4s,v1.4s,\src\().s[\lane]
    fadd \lo\().4s,\lo\().4s,v3.4s
    fadd \hi\().4s,\hi\().4s,v4.4s
.endm

.macro tile t
.p2align 5
.Lt\t:
    .if \t >= 1
        movi v16.4s,#0
        movi v17.4s,#0
    .endif
    .if \t >= 2
        movi v18.4s,#0
        movi v19.4s,#0
    .endif
    .if \t >= 3
        movi v20.4s,#0
        movi v21.4s,#0
    .endif
    .if \t >= 4
        movi v22.4s,#0
        movi v23.4s,#0
    .endif
    .if \t >= 5
        movi v24.4s,#0
        movi v25.4s,#0
    .endif
    .if \t >= 6
        movi v26.4s,#0
        movi v27.4s,#0
    .endif
    .if \t >= 7
        movi v28.4s,#0
        movi v29.4s,#0
    .endif
    .if \t >= 8
        movi v30.4s,#0
        movi v31.4s,#0
    .endif
    // Load four K values per q register or replicate individual scalars.
    cmp x3,#8
    b.lo 2f
    stp d8,d9,[sp,#-48]!
    stp d10,d11,[sp,#16]
    stp d12,d13,[sp,#32]
1:
    prfm pldl1keep,[x0,#256]
    .rept 2
    .if \t >= 1
        ldr q6,[x1],#16
    .endif
    .if \t >= 2
        ldr q7,[x7],#16
    .endif
    .if \t >= 3
        ldr q8,[x8],#16
    .endif
    .if \t >= 4
        ldr q9,[x9],#16
    .endif
    .if \t >= 5
        ldr q10,[x10],#16
    .endif
    .if \t >= 6
        ldr q11,[x11],#16
    .endif
    .if \t >= 7
        ldr q12,[x12],#16
    .endif
    .if \t >= 8
        ldr q13,[x13],#16
    .endif
    .irp lane,0,1,2,3
    ldr q5,[x0],#16
    shll v0.4s,v5.4h,#16
    shll2 v1.4s,v5.8h,#16
    .if \t >= 1
        update_lane v6,\lane,v16,v17
    .endif
    .if \t >= 2
        update_lane v7,\lane,v18,v19
    .endif
    .if \t >= 3
        update_lane v8,\lane,v20,v21
    .endif
    .if \t >= 4
        update_lane v9,\lane,v22,v23
    .endif
    .if \t >= 5
        update_lane v10,\lane,v24,v25
    .endif
    .if \t >= 6
        update_lane v11,\lane,v26,v27
    .endif
    .if \t >= 7
        update_lane v12,\lane,v28,v29
    .endif
    .if \t >= 8
        update_lane v13,\lane,v30,v31
    .endif
    .endr
    .endr
    sub x3,x3,#8
    cmp x3,#8
    b.hs 1b
    ldp d12,d13,[sp,#32]
    ldp d10,d11,[sp,#16]
    ldp d8,d9,[sp],#48
    cbz x3,3f
2:
    ldr q5,[x0],#16
    shll v0.4s,v5.4h,#16
    shll2 v1.4s,v5.8h,#16
    update x1,v16,v17
    .if \t >= 2
        update x7,v18,v19
    .endif
    .if \t >= 3
        update x8,v20,v21
    .endif
    .if \t >= 4
        update x9,v22,v23
    .endif
    .if \t >= 5
        update x10,v24,v25
    .endif
    .if \t >= 6
        update x11,v26,v27
    .endif
    .if \t >= 7
        update x12,v28,v29
    .endif
    .if \t >= 8
        update x13,v30,v31
    .endif
    subs x3,x3,#1
    b.ne 2b
3:
    .if \t >= 1
        stp q16,q17,[x2]
        add x2,x2,x4
    .endif
    .if \t >= 2
        stp q18,q19,[x2]
        add x2,x2,x4
    .endif
    .if \t >= 3
        stp q20,q21,[x2]
        add x2,x2,x4
    .endif
    .if \t >= 4
        stp q22,q23,[x2]
        add x2,x2,x4
    .endif
    .if \t >= 5
        stp q24,q25,[x2]
        add x2,x2,x4
    .endif
    .if \t >= 6
        stp q26,q27,[x2]
        add x2,x2,x4
    .endif
    .if \t >= 7
        stp q28,q29,[x2]
        add x2,x2,x4
    .endif
    .if \t >= 8
        stp q30,q31,[x2]
        add x2,x2,x4
    .endif
    ret
.endm
.irp t,1,2,3,4,5,6,7,8
    tile \t
.endr

// Decode four adjacent panels in parallel, sharing each activation.
.p2align 5
.ifdef FITQ_DARWIN
.globl _fitq_bf16_decode
_fitq_bf16_decode:
.else
.global fitq_bf16_decode
.hidden fitq_bf16_decode
fitq_bf16_decode:
.endif
    add x4,x0,x3,lsl #4
    add x5,x4,x3,lsl #4
    add x6,x5,x3,lsl #4
.irp reg,16,17,18,19,20,21,22,23
    movi v\reg\().4s,#0
.endr
// Pair reads on each of the four independent weight streams. Carry
// the odd K panel in caller-saved registers. Never read past a scalar tail.
.macro panel_k ptr,next,lo,hi,lane,paired
    .if !\paired
        ldr q5,[\ptr],#16
    .elseif (\lane % 2) == 0
        ldp q5,q\next,[\ptr]
        add \ptr,\ptr,#32
    .else
        shll v0.4s,v\next\().4h,#16
        shll2 v1.4s,v\next\().8h,#16
    .endif
    .if !\paired || (\lane % 2) == 0
        shll v0.4s,v5.4h,#16
        shll2 v1.4s,v5.8h,#16
    .endif
    update_lane v2,\lane,\lo,\hi
.endm
.macro decode_k lane,paired
    panel_k x0,24,v16,v17,\lane,\paired
    panel_k x4,25,v18,v19,\lane,\paired
    panel_k x5,26,v20,v21,\lane,\paired
    panel_k x6,27,v22,v23,\lane,\paired
.endm
    cmp x3,#4
    b.lo 2f
1:
    ldr q2,[x1],#16
    prfm pldl1keep,[x0,#256]
    prfm pldl1keep,[x4,#256]
    prfm pldl1keep,[x5,#256]
    prfm pldl1keep,[x6,#256]
    decode_k 0,1
    decode_k 1,1
    decode_k 2,1
    decode_k 3,1
    sub x3,x3,#4
    cmp x3,#4
    b.hs 1b
    cbz x3,3f
2:
    ldr s2,[x1],#4
    decode_k 0,0
    subs x3,x3,#1
    b.ne 2b
3:
    stp q16,q17,[x2]
    stp q18,q19,[x2,#32]
    stp q20,q21,[x2,#64]
    stp q22,q23,[x2,#96]
    ret
