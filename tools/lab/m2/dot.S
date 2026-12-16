// One Q2_K block. Return the integer term before the minimum correction.
// x0 = weights, x1 = first signed Q8_K code. Four independent accumulators.
.text
.global dot_asm
.type dot_asm,%function
dot_asm:
    movi v0.4s,0
    movi v1.4s,0
    movi v2.4s,0
    movi v3.4s,0
    movi v4.16b,3
    movi v5.16b,15
    ldr q6,[x0]
    and v6.16b,v6.16b,v5.16b
.macro group i,src,shift,acc
    .if \shift
    ushr v16.16b,v\src\().16b,#\shift
    and v16.16b,v16.16b,v4.16b
    .else
    and v16.16b,v\src\().16b,v4.16b
    .endif
    dup v17.16b,v6.b[\i]
    ldr q18,[x1,#(16*\i)]
    mul v16.16b,v16.16b,v17.16b
    sdot v\acc\().4s,v16.16b,v18.16b
.endm
    ldp q19,q20,[x0,#16]
    ldp q21,q22,[x0,#48]
    group 0,19,0,0
    group 1,20,0,1
    group 2,19,2,2
    group 3,20,2,3
    group 4,19,4,0
    group 5,20,4,1
    group 6,19,6,2
    group 7,20,6,3
    group 8,21,0,0
    group 9,22,0,1
    group 10,21,2,2
    group 11,22,2,3
    group 12,21,4,0
    group 13,22,4,1
    group 14,21,6,2
    group 15,22,6,3
    add v0.4s,v0.4s,v1.4s
    add v2.4s,v2.4s,v3.4s
    add v0.4s,v0.4s,v2.4s
    addv s0,v0.4s
    fmov w0,s0
    ret
.size dot_asm,.-dot_asm

// d[0:128] += sum_r c[r]*x[r,0:128]. Preserve increasing r.
.global fold_asm
.type fold_asm,%function
fold_asm:
    mov x4,#0
1:
    add x5,x1,x4
    add x6,x0,x4
    ldp q0,q1,[x6]
    ldp q2,q3,[x6,#32]
    ldp q4,q5,[x6,#64]
    ldp q6,q7,[x6,#96]
    mov w7,#0
2:
    ldr s16,[x2,w7,uxtw #2]
    ldp q17,q18,[x5]
    ldp q19,q20,[x5,#32]
    ldp q21,q22,[x5,#64]
    ldp q23,q24,[x5,#96]
    add x5,x5,#512
    add w7,w7,#1
    fmla v0.4s,v17.4s,v16.s[0]
    fmla v1.4s,v18.4s,v16.s[0]
    fmla v2.4s,v19.4s,v16.s[0]
    fmla v3.4s,v20.4s,v16.s[0]
    fmla v4.4s,v21.4s,v16.s[0]
    fmla v5.4s,v22.4s,v16.s[0]
    fmla v6.4s,v23.4s,v16.s[0]
    fmla v7.4s,v24.4s,v16.s[0]
    cmp w7,w3
    b.lo 2b
    stp q0,q1,[x6]
    stp q2,q3,[x6,#32]
    stp q4,q5,[x6,#64]
    stp q6,q7,[x6,#96]
    add x4,x4,#128
    cmp x4,#512
    b.lo 1b
    ret
.size fold_asm,.-fold_asm
.section .note.GNU-stack,"",%progbits

.text
.global small_asm
.type small_asm,%function
small_asm:
    ldp q4,q5,[x1]
    movi v6.4s,0
    cbnz w2,1f
    ldr d0,[x0]
    ushr v1.8b,v0.8b,#2
    ushr v2.8b,v0.8b,#4
    ushr v3.8b,v0.8b,#6
    zip1 v16.16b,v0.16b,v1.16b
    zip1 v17.16b,v2.16b,v3.16b
    zip1 v0.8h,v16.8h,v17.8h
    zip2 v1.8h,v16.8h,v17.8h
    movi v2.16b,3
    movi v3.16b,1
    and v0.16b,v0.16b,v2.16b
    and v1.16b,v1.16b,v2.16b
    sub v0.16b,v0.16b,v3.16b
    sub v1.16b,v1.16b,v3.16b
    b 2f
1:
    ldr q0,[x0]
    ldr q2,3f
    movi v3.16b,15
    ushr v1.16b,v0.16b,#4
    and v0.16b,v0.16b,v3.16b
    tbl v0.16b,{v2.16b},v0.16b
    tbl v1.16b,{v2.16b},v1.16b
2:
    sdot v6.4s,v0.16b,v4.16b
    sdot v6.4s,v1.16b,v5.16b
    addv s6,v6.4s
    fmov w0,s6
    ret
.size small_asm,.-small_asm
.balign 16
3:  .byte -127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113
