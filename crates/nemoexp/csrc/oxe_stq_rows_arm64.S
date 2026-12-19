// One four-row group. x0 tiles, x1 inputs, x2 output, x3 levels,
// x4 activation scales, x5 positive tile count, x6 output stride in bytes.
// Keep partials across 32-column blocks. Only M8 needs preserved registers.
.macro reduce_dot dot, factor, sum
    scvtf \dot\().4s,\dot\().4s
    fmul \dot\().4s,\dot\().4s,v25.4s
    fmul \dot\().4s,\dot\().4s,\factor
    fadd \sum\().4s,\sum\().4s,\dot\().4s
.endm
.macro rows m, rate
.p2align 4
.global oxe_stq_rows_\m\()_\rate
oxe_stq_rows_\m\()_\rate:
    ldr q24,[x3]
.if \m == 8
.irp i,8,9,10,11,12,13,14,15
    fmov x\i,d\i
.endr
.irp reg,v8.4s,v9.4s,v10.4s,v11.4s,v12.4s,v13.4s,v14.4s,v15.4s
    movi \reg,#0
.endr
.else
    movi v4.4s,#0
.if \m == 4
    movi v5.4s,#0
    movi v6.4s,#0
    movi v7.4s,#0
.endif
.endif
1:
    ldr x3,[x0],#8
    mov w7,#4
2:
    block \m,\rate
    fmov d25,x3
    fcvtl v25.4s,v25.4h
.if \m == 1
    ldr s26,[x4],#4
.elseif \m == 4
    ldr q26,[x4],#16
.else
    ldp q26,q27,[x4],#32
.endif
    // (dot * weight_scale) * input_scale, then add. No contraction.
.if \m == 8
    reduce_dot v16,v26.s[0],v8
    reduce_dot v17,v26.s[1],v9
    reduce_dot v18,v26.s[2],v10
    reduce_dot v19,v26.s[3],v11
    reduce_dot v20,v27.s[0],v12
    reduce_dot v21,v27.s[1],v13
    reduce_dot v22,v27.s[2],v14
    reduce_dot v23,v27.s[3],v15
.else
    reduce_dot v16,v26.s[0],v4
.if \m == 4
    reduce_dot v17,v26.s[1],v5
    reduce_dot v18,v26.s[2],v6
    reduce_dot v19,v26.s[3],v7
.endif
.endif
    add x0,x0,#(8*\rate)
    add x1,x1,#(32*\m)
    subs w7,w7,#1
    b.ne 2b
    subs x5,x5,#1
    b.ne 1b
.if \m == 8
.irp i,8,9,10,11,12,13,14,15
    str q\i,[x2]
    add x2,x2,x6
    fmov d\i,x\i
.endr
.else
    str q4,[x2]
    add x2,x2,x6
.if \m == 4
    str q5,[x2]
    add x2,x2,x6
    str q6,[x2]
    add x2,x2,x6
    str q7,[x2]
.endif
.endif
    ret
.endm
.irp width,1,4,8
    rows \width,4
    rows \width,5
    rows \width,6
.endr
