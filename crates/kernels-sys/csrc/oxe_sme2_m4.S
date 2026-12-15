// Apple M4, SVL=512. Streaming leaves share the caller's ZA and never
// change SM. ACLE owns the streaming boundary across pack, dot and store.
.text
// Query streaming vector length without changing SM or ZA. The baseline
// caller checks the Darwin SME and SME2 feature bits before entering.
.p2align 2
.globl _oxe_streaming_bytes
_oxe_streaming_bytes:
    rdsvl x0, #1
    ret

.p2align 5
.globl _oxe_m4_router_lane
_oxe_m4_router_lane:
    ptrue pn8.s
    ptrue p0.s
    zero {za}
1:
    ld1w {z0.s-z3.s}, pn8/z, [x0]
    ld1w {z4.s-z7.s}, pn8/z, [x1]
    add x0, x0, #256
    add x1, x1, #256
    fmopa za0.s, p0/m, p0/m, z0.s, z4.s
    fmopa za1.s, p0/m, p0/m, z1.s, z5.s
    fmopa za2.s, p0/m, p0/m, z2.s, z6.s
    fmopa za3.s, p0/m, p0/m, z3.s, z7.s
    subs x2, x2, #1
    b.ne 1b
    ret

// 32x32, two groups of 16 rows per operand. Each SMMLA row has eight
// contiguous bytes. Split even and odd words into separate SMOPA steps.
.macro split ptr, lo, hi
    ld1b {z16.b}, p0/z, [\ptr]
    add x6, \ptr, x2
    ld1b {z17.b}, p0/z, [x6]
    uzp1 \lo\().s, z16.s, z17.s
    uzp2 \hi\().s, z16.s, z17.s
.endm

.p2align 5
.globl _oxe_m4_i8
_oxe_m4_i8:
    ptrue p0.b
    zero {za}
    add x4, x0, x2, lsl #1
    add x5, x1, x2, lsl #1
1:
    split x0, z0, z1
    split x1, z2, z3
    split x4, z4, z5
    split x5, z6, z7
    smopa za0.s, p0/m, p0/m, z0.b, z2.b
    smopa za1.s, p0/m, p0/m, z0.b, z6.b
    smopa za2.s, p0/m, p0/m, z4.b, z2.b
    smopa za3.s, p0/m, p0/m, z4.b, z6.b
    add x0, x0, #64
    add x1, x1, #64
    add x4, x4, #64
    add x5, x5, #64
    smopa za0.s, p0/m, p0/m, z1.b, z3.b
    smopa za1.s, p0/m, p0/m, z1.b, z7.b
    smopa za2.s, p0/m, p0/m, z5.b, z3.b
    smopa za3.s, p0/m, p0/m, z5.b, z7.b
    subs x3, x3, #1
    b.ne 1b
    ret

// Four separate 16x16 integer dots. The caller owns ZA, but is in
// nonstreaming mode. Save the ABI-preserved low halves across SM changes.
// Inputs [batch][word][4 subblocks][16 rows][4 bytes], output
// [batch][16 tokens][4 subblocks][16 channels].
.p2align 5
.globl _oxe_m4_blocks
_oxe_m4_blocks:
    stp d8, d9, [sp, #-64]!
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
    smstart sm
    cntw x5
    cmp x5, #16
    b.ne 4f
    ptrue pn8.s
    ptrue p0.b
1:
    zero {za}
    mov x5, x3
2:
    ld1w {z0.s-z3.s}, pn8/z, [x0]
    ld1w {z4.s-z7.s}, pn8/z, [x1]
    add x0, x0, #256
    add x1, x1, #256
    smopa za0.s, p0/m, p0/m, z0.b, z4.b
    smopa za1.s, p0/m, p0/m, z1.b, z5.b
    smopa za2.s, p0/m, p0/m, z2.b, z6.b
    smopa za3.s, p0/m, p0/m, z3.b, z7.b
    subs x5, x5, #1
    b.ne 2b
    mov w12, #0
3:
    mova z0.s, p0/m, za0h.s[w12, 0]
    mova z1.s, p0/m, za1h.s[w12, 0]
    mova z2.s, p0/m, za2h.s[w12, 0]
    mova z3.s, p0/m, za3h.s[w12, 0]
    st1w {z0.s-z3.s}, pn8, [x2]
    add x2, x2, #256
    add w12, w12, #1
    cmp w12, #16
    b.ne 3b
    subs x4, x4, #1
    b.ne 1b
    mov w0, #1
    b 5f
4:
    mov w0, #0
5:
    smstop sm
    ldp d14, d15, [sp, #48]
    ldp d12, d13, [sp, #32]
    ldp d10, d11, [sp, #16]
    ldp d8, d9, [sp], #64
    ret
