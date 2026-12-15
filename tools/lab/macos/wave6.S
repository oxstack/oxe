// Private lab ABI. A and B are consecutive 16-lane panels of packed
// 32-bit words, C is row-major. x3 = K words, x4 = N/16, x5 = M (1..16).
// Keep streaming mode across all output panels. Only caller-saved Z/P used.
.text
.macro enter_streaming
    stp d8, d9, [sp, #-64]!
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
    smstart
.endm
.macro leave_streaming
    smstop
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
project wave6_float, fmopa, s
project wave6_int, smopa, b
project wave6_bfloat, bfmopa, h

// Match the four NEON accumulators and pairwise horizontal fold.
// x6 supplies one 16x16 FP32 scratch tile, K is a multiple of 16.
.p2align 5
.globl _wave6_exact
_wave6_exact:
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

// Twelve Q6_K blocks. One ZA tile holds 16 signed sub-dots per
// activation row. Fold the subgroup scale before moving to the next
// 16 codes, preserving one int32 sum per (block, token, channel).
// x0 = packed A, x1 = packed W, x2 = signed scales, x3 = output, x4 = M.
.p2align 5
.globl _wave6_q6
_wave6_q6:
    enter_streaming
    cntw x6
    cmp x6, #16
    b.ne 5f
    ptrue p0.b
    ptrue pn8.s
    mov x5, #12
1:
    .irp reg,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
    mov z\reg\().s, #0
    .endr
    mov x6, #16
2:
    zero {za}
    // Consume whole 16-code activation stripes, transposing in the load.
    ld4w {z0.s-z3.s}, p0/z, [x0]
    ld1w {z4.s-z7.s}, pn8/z, [x1]
    add x0, x0, #256
    add x1, x1, #256
    smopa za0.s, p0/m, p0/m, z0.b, z4.b
    smopa za0.s, p0/m, p0/m, z1.b, z5.b
    smopa za0.s, p0/m, p0/m, z2.b, z6.b
    smopa za0.s, p0/m, p0/m, z3.b, z7.b
    ld1sb {z4.s}, p0/z, [x2]
    add x2, x2, #16
    // Keep the running block in Z16..31. The inactive rows of
    // the padded A panel are zero and never reach the output.
    mov w12, #0
    .irp reg,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
    mova z0.s, p0/m, za0h.s[w12,0]
    mla z\reg\().s, p0/m, z0.s, z4.s
    add w12, w12, #1
    .endr
    subs x6, x6, #1
    b.ne 2b
    mov x7, x4
    .irp reg,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
    st1w {z\reg\().s}, p0, [x3]
    add x3, x3, #64
    subs x7, x7, #1
    b.eq 4f
    .endr
4:
    subs x5, x5, #1
    b.ne 1b
    mov w0, #1
    b 6f
5:
    mov w0, #0
6:
    leave_streaming
