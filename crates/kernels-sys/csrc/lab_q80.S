// Standalone Darwin lab only. Caller owns ZA. SVL=512.
// x0 activation panels, x1 weights, x2 output, x3 K/32, x4 N/16,
// x5 real tokens (1..16), x6 output byte stride. Each block contains
// 16 half scales followed by eight vectors of 16 signed four-byte words.
.text
.macro fold4 base, a, b, c, d, i, j, k, l
    mov w12, #\base
    mova {z4.s-z7.s}, za0h.s[w12, 0:3]
    dup z8.s, z1.s[\i]
    dup z9.s, z1.s[\j]
    dup z10.s, z1.s[\k]
    dup z11.s, z1.s[\l]
    scvtf z4.s, p0/m, z4.s
    scvtf z5.s, p0/m, z5.s
    scvtf z6.s, p0/m, z6.s
    scvtf z7.s, p0/m, z7.s
    fmul z8.s, z8.s, z0.s
    fmul z9.s, z9.s, z0.s
    fmul z10.s, z10.s, z0.s
    fmul z11.s, z11.s, z0.s
    fmla \a\().s, p0/m, z4.s, z8.s
    fmla \b\().s, p0/m, z5.s, z9.s
    fmla \c\().s, p0/m, z6.s, z10.s
    fmla \d\().s, p0/m, z7.s, z11.s
.endm

.globl _lab_svl
_lab_svl:
    rdsvl x0, #1
    ret

.p2align 5
.globl _lab_panel_za
_lab_panel_za:
    stp d8, d9, [sp, #-64]!
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
    smstart sm
    ptrue p0.s
    ptrue p1.b
    ptrue pn8.s
1:
    mov x7, x0
    mov x9, x3
    .irp r,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
        mov z\r\().s, #0
    .endr
2:
    add x10, x7, #32
    add x11, x1, #32
    zero {za}
    ld1w {z0.s-z3.s}, pn8/z, [x10]
    ld1w {z4.s-z7.s}, pn8/z, [x11]
    ld1w {z8.s-z11.s}, pn8/z, [x10, #4, mul vl]
    ld1w {z12.s-z15.s}, pn8/z, [x11, #4, mul vl]
    smopa za0.s, p1/m, p1/m, z0.b, z4.b
    smopa za0.s, p1/m, p1/m, z1.b, z5.b
    smopa za0.s, p1/m, p1/m, z2.b, z6.b
    smopa za0.s, p1/m, p1/m, z3.b, z7.b
    smopa za0.s, p1/m, p1/m, z8.b, z12.b
    smopa za0.s, p1/m, p1/m, z9.b, z13.b
    smopa za0.s, p1/m, p1/m, z10.b, z14.b
    smopa za0.s, p1/m, p1/m, z11.b, z15.b
    ld1h {z0.s}, p0/z, [x1]
    fcvt z0.s, p0/m, z0.h
    ld1h {z1.s}, p0/z, [x7]
    fcvt z1.s, p0/m, z1.h
    fold4 0, z16, z17, z18, z19, 0, 1, 2, 3
    cmp x5, #4
    b.ls 3f
    fold4 4, z20, z21, z22, z23, 4, 5, 6, 7
    cmp x5, #8
    b.ls 3f
    fold4 8, z24, z25, z26, z27, 8, 9, 10, 11
    cmp x5, #12
    b.ls 3f
    fold4 12, z28, z29, z30, z31, 12, 13, 14, 15
3:
    add x1, x1, #544
    add x7, x7, #544
    subs x9, x9, #1
    b.ne 2b
    mov x10, x2
    mov x11, x5
    .irp r,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
        st1w {z\r\().s}, p0, [x10]
        add x10, x10, x6
        subs x11, x11, #1
        b.eq 4f
    .endr
4:
    add x2, x2, #64
    subs x4, x4, #1
    b.ne 1b
    smstop sm
    ldp d14, d15, [sp, #48]
    ldp d12, d13, [sp, #32]
    ldp d10, d11, [sp, #16]
    ldp d8, d9, [sp], #64
    ret
