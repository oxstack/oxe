// Private ABI. A and B are consecutive 16-lane panels of packed
// 32-bit words, C is row-major. x3 = K words, x4 = N/16, x5 = M (1..16).
// Keep streaming mode across all output panels. Only caller-saved Z/P used.
.text
.macro enter_streaming
    stp d8, d9, [sp, #-64]!
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
    smstart sm
.endm
.macro leave_streaming
    smstop sm
    ldp d14, d15, [sp, #48]
    ldp d12, d13, [sp, #32]
    ldp d10, d11, [sp, #16]
    ldp d8, d9, [sp], #64
    ret
.endm
.macro project name, op, type
.p2align 5
.globl _\name
_\name:
    // Changing SM clears the SIMD register file, including callee saves.
    enter_streaming
    cntw x6
    cmp x6, #16
    b.ne 4f
    ptrue p0.s
    ptrue p1.\type
    lsl x6, x4, #6
1:
    mov x7, x0
    mov x9, x3
    zero {za}
2:
    ld1w {z0.s}, p0/z, [x7]
    ld1w {z1.s}, p0/z, [x1]
    add x7, x7, #64
    add x1, x1, #64
    \op za0.s, p1/m, p1/m, z0.\type, z1.\type
    subs x9, x9, #1
    b.ne 2b
    mov x10, x2
    mov w12, #0
3:
    st1w {za0h.s[w12,0]}, p0, [x10]
    add x10, x10, x6
    add x12, x12, #1
    cmp x12, x5
    b.lo 3b
    add x2, x2, #64
    subs x4, x4, #1
    b.ne 1b
    mov w0, #1
    b 5f
4:
    mov w0, #0
5:
    leave_streaming
.endm
project oxe_za_bfloat, bfmopa, h

// Match the four NEON accumulators and pairwise horizontal fold.
// x6 supplies one 16x16 FP32 scratch tile, K is a multiple of 16.
.p2align 5
.globl _oxe_za_exact
_oxe_za_exact:
    enter_streaming
    cntw x13
    cmp x13, #16
    b.ne 9f
    ptrue p0.s
    ptrue pn8.s
    lsl x13, x4, #6
1:
    mov x7, x0
    mov x14, #0
2:
    lsr x9, x3, #4
    zero {za}
    cmp x5, #1
    b.ne 3f
    // For M=1 read the original row. Four broadcasts select the four
    // accumulators at this lane index. Avoid a padded 16xK transpose.
    add x7, x0, x14, lsl #2
10:
    ld1rw {z0.s}, p0/z, [x7]
    ld1rw {z1.s}, p0/z, [x7, #16]
    ld1rw {z2.s}, p0/z, [x7, #32]
    ld1rw {z3.s}, p0/z, [x7, #48]
    ld1w {z4.s-z7.s}, pn8/z, [x1]
    add x7, x7, #64
    add x1, x1, #256
    fmopa za0.s, p0/m, p0/m, z0.s, z4.s
    fmopa za1.s, p0/m, p0/m, z1.s, z5.s
    fmopa za2.s, p0/m, p0/m, z2.s, z6.s
    fmopa za3.s, p0/m, p0/m, z3.s, z7.s
    subs x9, x9, #1
    b.ne 10b
    b 11f
3:
    ld1w {z0.s-z3.s}, pn8/z, [x7]
    ld1w {z4.s-z7.s}, pn8/z, [x1]
    add x7, x7, #256
    add x1, x1, #256
    fmopa za0.s, p0/m, p0/m, z0.s, z4.s
    fmopa za1.s, p0/m, p0/m, z1.s, z5.s
    fmopa za2.s, p0/m, p0/m, z2.s, z6.s
    fmopa za3.s, p0/m, p0/m, z3.s, z7.s
    subs x9, x9, #1
    b.ne 3b
11:
    mov x10, x2
    mov x11, x6
    mov w12, #0
4:
    mova z0.s, p0/m, za0h.s[w12,0]
    mova z1.s, p0/m, za1h.s[w12,0]
    mova z2.s, p0/m, za2h.s[w12,0]
    mova z3.s, p0/m, za3h.s[w12,0]
    fadd z0.s, z0.s, z2.s
    fadd z1.s, z1.s, z3.s
    fadd z0.s, z0.s, z1.s
    tbnz x14, #0, 5f
    st1w {z0.s}, p0, [x11]
    b 7f
5:
    ld1w {z1.s}, p0/z, [x11]
    fadd z0.s, z1.s, z0.s
    tbz x14, #1, 6f
    ld1w {z1.s}, p0/z, [x10]
    fadd z0.s, z1.s, z0.s
6:
    st1w {z0.s}, p0, [x10]
7:
    add x10, x10, x13
    add x11, x11, #64
    add x12, x12, #1
    cmp x12, x5
    b.lo 4b
    add x14, x14, #1
    cmp x14, #4
    b.lo 2b
    add x2, x2, #64
    subs x4, x4, #1
    b.ne 1b
    mov w0, #1
    b 8f
9:
    mov w0, #0
8:
    leave_streaming
