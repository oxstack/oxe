// Same parameters as fg_q2_rows. Fixed positive rows and k,
// Q2_0 only, exactly T lanes. Each lane consumes two consecutive Q8_0
// blocks. Preserve the two scalar FMADDs in order, including their rounding.
.text
.macro lane acc, ptr
    ldur h28,[\ptr,#-2]
    ldr h29,[\ptr,#32]
    ldp q30,q31,[\ptr]
    add \ptr,\ptr,#34
    movi v8.4s,#0
    movi v9.4s,#0
    fcvt s28,h28
    fcvt s29,h29
    sdot v8.4s,v24.16b,v30.16b
    sdot v8.4s,v25.16b,v31.16b
    ldp q30,q31,[\ptr]
    add \ptr,\ptr,#34
    fmul s28,s23,s28
    fmul s29,s23,s29
    sdot v9.4s,v26.16b,v30.16b
    sdot v9.4s,v27.16b,v31.16b
    addp v8.4s,v8.4s,v9.4s
    addp v8.4s,v8.4s,v8.4s
    scvtf v8.2s,v8.2s
    dup s9,v8.s[1]
    fmadd s\acc,s28,s8,s\acc
    fmadd s\acc,s29,s9,s\acc
.endm

// One vector accumulator per pair, with lanes ordered by token.
.macro pair acc,lo,hi
    ldur h28,[\lo,#-2]
    ldur h29,[\hi,#-2]
    ldr h1,[\lo,#32]
    ldr h3,[\hi,#32]
    zip1 v28.4h,v28.4h,v29.4h
    zip1 v29.4h,v1.4h,v3.4h
    ldp q30,q31,[\lo]
    movi v8.4s,#0
    movi v9.4s,#0
    movi v1.4s,#0
    movi v3.4s,#0
    fcvtl v28.4s,v28.4h
    fcvtl v29.4s,v29.4h
    sdot v8.4s,v24.16b,v30.16b
    sdot v8.4s,v25.16b,v31.16b
    ldp q30,q31,[\hi]
    fmul v28.2s,v23.2s,v28.2s
    fmul v29.2s,v23.2s,v29.2s
    sdot v9.4s,v24.16b,v30.16b
    sdot v9.4s,v25.16b,v31.16b
    ldur q30,[\lo,#34]
    ldur q31,[\lo,#50]
    add \lo,\lo,#68
    sdot v1.4s,v26.16b,v30.16b
    sdot v1.4s,v27.16b,v31.16b
    ldur q30,[\hi,#34]
    ldur q31,[\hi,#50]
    add \hi,\hi,#68
    sdot v3.4s,v26.16b,v30.16b
    sdot v3.4s,v27.16b,v31.16b
    addp v8.4s,v8.4s,v9.4s
    addp v1.4s,v1.4s,v3.4s
    addp v8.4s,v8.4s,v1.4s
    scvtf v8.4s,v8.4s
    dup v9.2d,v8.d[1]
    fmla v\acc\().2s,v28.2s,v8.2s
    fmla v\acc\().2s,v29.2s,v9.2s
.endm

.macro each_pair op,n
    \op 0,1,\n
    .if \n > 2
    \op 2,3,\n
    .endif
    .if \n > 4
    \op 4,5,\n
    .endif
    .if \n > 6
    \op 6,7,\n
    .endif
.endm
.macro compute i,j,n
    .if \j < \n
    pair \i,x1\i,x1\j
    .else
    lane \i,x1\i
    .endif
.endm
.macro store i,j,n
    ldr x7,[x5,#8*\i]
    str s\i,[x7,x0,lsl #2]
    .if \j < \n
    ldr x7,[x5,#8*\j]
    add x7,x7,x0,lsl #2
    st1 {v\i\().s}[1],[x7]
    .endif
.endm

.macro clear i
    movi v\i\().4s,#0
.endm
.macro unpack
    ushl v24.16b,v24.16b,v20.16b
    ushl v25.16b,v25.16b,v20.16b
    ushl v26.16b,v26.16b,v20.16b
    ushl v27.16b,v27.16b,v20.16b
    and v24.16b,v24.16b,v21.16b
    and v25.16b,v25.16b,v21.16b
    and v26.16b,v26.16b,v21.16b
    and v27.16b,v27.16b,v21.16b
    sub v24.16b,v24.16b,v22.16b
    sub v25.16b,v25.16b,v22.16b
    sub v26.16b,v26.16b,v22.16b
    sub v27.16b,v27.16b,v22.16b
.endm
.macro routed n
.p2align 5
.global fg_q2_0_\n
.hidden fg_q2_0_\n
.type fg_q2_0_\n,%function
fg_q2_0_\n:
    fmov x8,d8
    fmov x9,d9
    adr x0,.Lindices
    ldp q16,q17,[x0]
    ldp q18,q19,[x0,#32]
    ldr q20,[x0,#64]
    movi v21.16b,#3
    movi v22.16b,#1
    mov x0,#0
    add x2,x2,#2
1:
    .irp i,0,1,2,3,4,5,6,7
    .if \i < \n
    ldr x1\i,[x4,#8*\i]
    add x1\i,x1\i,#2
    .if (\i % 2) == 0
    clear \i
    .endif
    .endif
    .endr
    lsr x6,x1,#6
2:
    ldr q24,[x2]
    ldur h23,[x2,#-2]
    add x2,x2,#18
    tbl v25.16b,{v24.16b},v17.16b
    tbl v26.16b,{v24.16b},v18.16b
    tbl v27.16b,{v24.16b},v19.16b
    tbl v24.16b,{v24.16b},v16.16b
    fcvt s23,h23
    unpack
    .if \n > 1
    dup v23.2s,v23.s[0]
    .endif
    each_pair compute,\n
    subs x6,x6,#1
    b.ne 2b
    each_pair store,\n
    add x0,x0,#1
    cmp x0,x3
    b.lo 1b
    fmov d9,x9
    fmov d8,x8
    ret
.size fg_q2_0_\n,.-fg_q2_0_\n
.endm
.irp count,1,2,3,4,5,6,7,8
routed \count
.endr
.p2align 4
.Lindices:
    .irp i,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    .byte \i,\i,\i,\i
    .endr
    .rept 4
    .byte 0,-2,-4,-6
    .endr
.section .note.GNU-stack,"",%progbits
