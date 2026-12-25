#include "oxe_asm_macros.h"
// One decoded 256-weight block, up to four Q8_K vectors. The two
// adjacent groups of eight always share their integer scale.
// x0 weights, x1 scales, x2 minima, x3 activation pointers, x4 sums,
// x5 byte stride between groups, x6 active lanes.
.text
.arch armv8.2-a+dotprod
.macro mixed_lane id,ptr,min
    ldr d16, [\ptr]
    add \ptr, \ptr, x5
    ld1 {v16.d}[1], [\ptr], x5
    movi v17.4s, #0
    sdot v17.4s, v18.16b, v16.16b
    sdot v\min\().4s, v19.16b, v16.16b
    mla v\id\().4s, v17.4s, v20.4s
.endm
.macro mixed_block lanes
    movi v0.4s, #0
    movi v1.4s, #0
    movi v2.4s, #0
    movi v3.4s, #0
    movi v4.4s, #0
    movi v5.4s, #0
    movi v6.4s, #0
    movi v7.4s, #0
    mov w11, #16
1:
    ldr q18, [x0], #16
    ld1r {v19.16b}, [x2], #1
    ld1r {v20.4s}, [x1], #4
    mixed_lane 0,x7,4
.if \lanes >= 2
    mixed_lane 1,x8,5
.endif
.if \lanes >= 3
    mixed_lane 2,x9,6
.endif
.if \lanes >= 4
    mixed_lane 3,x10,7
.endif
    subs w11, w11, #1
    b.ne 1b
    addp v0.4s, v0.4s, v1.4s
    addp v2.4s, v2.4s, v3.4s
    addp v0.4s, v0.4s, v2.4s
    addp v4.4s, v4.4s, v5.4s
    addp v6.4s, v6.4s, v7.4s
    addp v4.4s, v4.4s, v6.4s
    stp q0,q4,[x4]
    ret
.endm

OXE_FUNC_BEGIN(oxe_mixed_dot)
OXE_SYM(oxe_mixed_dot):
    cbz x6, 5f
    ldp x7,x8,[x3]
    ldp x9,x10,[x3,#16]
    cmp x6,#4
    b.eq 4f
    cmp x6,#3
    b.eq 3f
    cmp x6,#2
    b.eq 2f
    mixed_block 1
2:  mixed_block 2
3:  mixed_block 3
4:  mixed_block 4
5:  ret
OXE_FUNC_END(oxe_mixed_dot)

// Decode IQ2_XS directly into SDOT for a single contiguous activation.
// x0 packed weights, x1 activation values, x2 grid, x3 sign table.
.text
OXE_FUNC_BEGIN(oxe_mixed_iq2xs_one)
OXE_SYM(oxe_mixed_iq2xs_one):
    mov x4, #0x0201
    movk x4, #0x0804, lsl #16
    movk x4, #0x2010, lsl #32
    movk x4, #0x8040, lsl #48
    dup v0.2d, x4
    movi v1.4s, #0
    add x4, x0, #66
    add x0, x0, #2
    mov w5, #8
1:
    ldrb w6, [x4], #1
.rept 2
    ldr w7, [x0], #4
    and w9, w7, #511
    ubfx w10, w7, #16, #9
    ubfx w11, w7, #9, #7
    lsr w12, w7, #25
    ldr d2, [x2, x9, lsl #3]
    add x10, x2, x10, lsl #3
    ld1 {v2.d}[1], [x10]
    ldrb w11, [x3, x11]
    ldrb w12, [x3, x12]
    dup v3.8b, w11
    dup v4.8b, w12
    ins v3.d[1], v4.d[0]
    cmtst v3.16b, v3.16b, v0.16b
    eor v2.16b, v2.16b, v3.16b
    sub v2.16b, v2.16b, v3.16b
    ldr q4, [x1], #16
    and w9, w6, #15
    lsr w6, w6, #4
    mov w10, #1
    add w9, w10, w9, lsl #1
    movi v5.4s, #0
    dup v6.4s, w9
    sdot v5.4s, v2.16b, v4.16b
    mla v1.4s, v5.4s, v6.4s
.endr
    subs w5, w5, #1
    b.ne 1b
    addv s1, v1.4s
    fmov w0, s1
    ret
OXE_FUNC_END(oxe_mixed_iq2xs_one)
OXE_STACK_NOTE
