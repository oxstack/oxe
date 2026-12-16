// fg_q2_rows, Q2_K, T=1. Four integer chains over the four bit planes.
// Fold signed minima with widening products, keeping the graph's FP order.
.text
.macro group a,b,byte,shift,dst,offset
    .if \shift
    ushr v16.16b,v\a\().16b,#\shift
    ushr v17.16b,v\b\().16b,#\shift
    .else
    mov v16.16b,v\a\().16b
    mov v17.16b,v\b\().16b
    .endif
    ldp q20,q21,[x9,#\offset]
    dup v18.16b,v2.b[\byte]
    dup v19.16b,v2.b[\byte+1]
    and v16.16b,v16.16b,v1.16b
    and v17.16b,v17.16b,v1.16b
    mul v16.16b,v16.16b,v18.16b
    mul v17.16b,v17.16b,v19.16b
    sdot v\dst\().4s,v16.16b,v20.16b
    sdot v\dst\().4s,v17.16b,v21.16b
.endm
.p2align 5
.global lab_q2k
.type lab_q2k,%function
lab_q2k:
    ldr x4,[x4]
    ldr x5,[x5]
    lsr x1,x1,#8
    movi v1.16b,#3
    movi v31.16b,#15
1:
    movi v0.4s,#0
    mov x6,x1
    add x9,x4,#4
2:
    ldr q2,[x2]
    ldp q3,q4,[x2,#16]
    ldp q5,q6,[x2,#48]
    ldp q22,q23,[x9,#256]
    ushr v7.16b,v2.16b,#4
    and v2.16b,v2.16b,v31.16b
    uxtl v28.8h,v7.8b
    uxtl2 v29.8h,v7.16b
    smull v30.4s,v22.4h,v28.4h
    smlal2 v30.4s,v22.8h,v28.8h
    smlal v30.4s,v23.4h,v29.4h
    smlal2 v30.4s,v23.8h,v29.8h
    movi v24.4s,#0
    movi v25.4s,#0
    movi v26.4s,#0
    movi v27.4s,#0
    group 3,4,0,0,24,0
    group 3,4,2,2,25,32
    group 3,4,4,4,26,64
    group 3,4,6,6,27,96
    addv s30,v30.4s
    ldr h28,[x2,#80]
    ldr h29,[x2,#82]
    scvtf s30,s30
    fcvt s28,h28
    fcvt s29,h29
    group 5,6,8,0,24,128
    group 5,6,10,2,25,160
    group 5,6,12,4,26,192
    group 5,6,14,6,27,224
    fmul s30,s30,s29
    add v24.4s,v24.4s,v25.4s
    add v26.4s,v26.4s,v27.4s
    ldur s29,[x9,#-4]
    add v24.4s,v24.4s,v26.4s
    add x9,x9,#292
    add x2,x2,#84
    addv s24,v24.4s
    scvtf s24,s24
    fnmsub s24,s24,s28,s30
    fmadd s0,s24,s29,s0
    subs x6,x6,#1
    b.ne 2b
    str s0,[x5],#4
    subs x3,x3,#1
    b.ne 1b
    ret
.size lab_q2k,.-lab_q2k
.section .note.GNU-stack,"",%progbits
