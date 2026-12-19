// PFG by-element 8x16 panel. K > 0, multiple of 8. x1 is B[panel][8][8],
// x2 is A[K][16], x3 is T[8][16], w4 is the absolute fold length (16/32).
// Lane operands must be in v0..15. Preserve d8/d9 in caller-saved GPRs.
.text
.macro row op, lane, b, left, right
    \op v\left\().8h, v8.8h, v\b\().h[\lane]
    \op v\right\().8h, v9.8h, v\b\().h[\lane]
.endm

.macro column op, lane
    ldp q8, q9, [x2], #32
    row \op, \lane, 0, 16, 17
    row \op, \lane, 1, 18, 19
    row \op, \lane, 2, 20, 21
    row \op, \lane, 3, 22, 23
    row \op, \lane, 4, 24, 25
    row \op, \lane, 5, 26, 27
    row \op, \lane, 6, 28, 29
    row \op, \lane, 7, 30, 31
.endm

.macro panel
    ldp q0, q1, [x1]
    ldp q2, q3, [x1, #32]
    ldp q4, q5, [x1, #64]
    ldp q6, q7, [x1, #96]
    add x1, x1, #128
.endm

.macro widen reg, offset, first
    .if \first
        fcvtl v0.4s, v\reg\().4h
        fcvtl2 v1.4s, v\reg\().8h
    .else
        ldp q0, q1, [x3, #\offset]
        fmlal v0.4s, v\reg\().4h, v2.4h
        fmlal2 v1.4s, v\reg\().4h, v2.4h
    .endif
    stp q0, q1, [x3, #\offset]
.endm

.p2align 7
.global oxe_pfg_elem
.hidden oxe_pfg_elem
.type oxe_pfg_elem, %function
oxe_pfg_elem:
    fmov x5, d8
    fmov x6, d9
    mov w7, #0
.Lfold:
    mov w8, w4
    panel
    column fmul, 0
    b .Lremaining
.Lmore:
    panel
    column fmla, 0
.Lremaining:
    .irp i,1,2,3,4,5,6,7
        column fmla, \i
    .endr
    sub w8, w8, #8
    sub w0, w0, #8
    cbz w0, .Lstore
    cbnz w8, .Lmore
.Lstore:
    cmp w7, #0
    b.gt .Ladd
    .irp i,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
        widen \i, ((\i-16)*32), 1
    .endr
    mov w7, #1
    b .Lnext
.Ladd:
    fmov v2.8h, #1.0
    .irp i,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
        widen \i, ((\i-16)*32), 0
    .endr
.Lnext:
    cbnz w0, .Lfold
    fmov d8, x5
    fmov d9, x6
    ret
.size oxe_pfg_elem, .-oxe_pfg_elem
.section .note.GNU-stack,"",%progbits
