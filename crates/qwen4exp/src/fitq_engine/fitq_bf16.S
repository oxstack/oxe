// SPDX-License-Identifier: MIT
// x0 = [panels,K,8] BF16, x1 = [T,K] float, x2 = output,
// x3 = K, x4 = output stride in bytes, x5 = T (1..8).
// Keep each FP32 lane ordered. A horizontal FMLA reduction changes router bits.
.text
.p2align 5
.global fitq_bf16_ordered
.hidden fitq_bf16_ordered
fitq_bf16_ordered:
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
1:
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
    b.ne 1b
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
.global fitq_bf16_decode
.hidden fitq_bf16_decode
.p2align 5
fitq_bf16_decode:
    add x4,x0,x3,lsl #4
    add x5,x4,x3,lsl #4
    add x6,x5,x3,lsl #4
.irp reg,16,17,18,19,20,21,22,23
    movi v\reg\().4s,#0
.endr
1:
    ldr s2,[x1],#4
    ldr q5,[x0],#16
    shll v0.4s,v5.4h,#16
    shll2 v1.4s,v5.8h,#16
    fmul v3.4s,v0.4s,v2.s[0]
    fmul v4.4s,v1.4s,v2.s[0]
    fadd v16.4s,v16.4s,v3.4s
    fadd v17.4s,v17.4s,v4.4s
    ldr q5,[x4],#16
    shll v0.4s,v5.4h,#16
    shll2 v1.4s,v5.8h,#16
    fmul v3.4s,v0.4s,v2.s[0]
    fmul v4.4s,v1.4s,v2.s[0]
    fadd v18.4s,v18.4s,v3.4s
    fadd v19.4s,v19.4s,v4.4s
    ldr q5,[x5],#16
    shll v0.4s,v5.4h,#16
    shll2 v1.4s,v5.8h,#16
    fmul v3.4s,v0.4s,v2.s[0]
    fmul v4.4s,v1.4s,v2.s[0]
    fadd v20.4s,v20.4s,v3.4s
    fadd v21.4s,v21.4s,v4.4s
    ldr q5,[x6],#16
    shll v0.4s,v5.4h,#16
    shll2 v1.4s,v5.8h,#16
    fmul v3.4s,v0.4s,v2.s[0]
    fmul v4.4s,v1.4s,v2.s[0]
    fadd v22.4s,v22.4s,v3.4s
    fadd v23.4s,v23.4s,v4.4s
    subs x3,x3,#1
    b.ne 1b
    stp q16,q17,[x2]
    stp q18,q19,[x2,#32]
    stp q20,q21,[x2,#64]
    stp q22,q23,[x2,#96]
    ret
