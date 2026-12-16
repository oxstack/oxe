// Darwin arm64, SVL 512. Preserve the low halves of v8-v15 across SM changes.
.text
.globl _svl
_svl:
    rdsvl x0, #1
    ret

.macro enter
    stp d8, d9, [sp, #-64]!
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
    smstart
.endm
.macro leave
    smstop
    ldp d14, d15, [sp, #48]
    ldp d12, d13, [sp, #32]
    ldp d10, d11, [sp, #16]
    ldp d8, d9, [sp], #64
    ret
.endm

.globl _transition
_transition:
    enter
1:  smstop
    smstart
    subs w0, w0, #1
    b.ne 1b
    leave

// Prepacked 16 output channels by T activations, one 32-element Q8 group.
// Inputs grouped by k/4, then lane, then k%4. Include padded lane stores.
.globl _tile
_tile:
    enter
    mov w5, w4               // number of weight panels
    mov x6, x1
    mov w7, w3               // one or two token panels
    ptrue p0.b
3:  mov x1, x6
    mov w3, w7
1:  zero {za}
    mov x4, x0
    .rept 8
    ld1b {z0.b}, p0/z, [x4]
    ld1b {z1.b}, p0/z, [x1]
    add x4, x4, #64
    add x1, x1, #64
    smopa za0.s, p0/m, p0/m, z1.b, z0.b
    .endr
    mov w12, #0
2:  st1w {za0h.s[w12, 0]}, p0, [x2]
    add x2, x2, #64
    add w12, w12, #1
    cmp w12, #16
    b.ne 2b
    subs w3, w3, #1
    b.ne 1b
    add x0, x0, #512
    subs w5, w5, #1
    b.ne 3b
    leave
