#include "../../kernels-sys/csrc/oxe_asm_macros.h"

.text
.p2align 4
// Each live lane contributes 16 plus its bit. One horizontal sum gives
// both the number of survivors and the index into the compaction table.
1:
.word 17, 18, 20, 24
2:
.byte 0,0,0,0, 0,0,0,0, 1,0,0,0, 0,1,0,0
.byte 2,0,0,0, 0,2,0,0, 1,2,0,0, 0,1,2,0
.byte 3,0,0,0, 0,3,0,0, 1,3,0,0, 0,1,3,0
.byte 2,3,0,0, 0,2,3,0, 1,2,3,0, 0,1,2,3

// One signed nibble per row. Keep the scalar pair grouping and order.
// In particular, no FMLA or reassociation near the decision boundary.
.macro spectral_pair codes, shift, z, lo, hi
    shl v23.4s, \codes\().4s, #\shift
    shl v24.4s, \codes\().4s, #(\shift - 4)
    sshr v23.4s, v23.4s, #28
    sshr v24.4s, v24.4s, #28
    scvtf v23.4s, v23.4s
    scvtf v24.4s, v24.4s
    fmul v23.4s, v23.4s, \z\().s[\lo]
    fmul v24.4s, v24.4s, \z\().s[\hi]
    fadd v23.4s, v23.4s, v24.4s
    fadd v22.4s, v22.4s, v23.4s
.endm

// x0: repr(C) rows, x1: groups of four (1..64), x2: z, x3: u8 indices,
// w4: all-ones iff dead rows may be skipped. s0..s3: c, tau, abs_z, perp.
.macro spectral_screen name, rank
OXE_FUNC_BEGIN(\name)
OXE_SYM(\name):
    ldp q4, q5, [x2]
.if \rank == 16
    ldp q6, q7, [x2, #32]
.endif
    dup v1.4s, v1.s[0]
    dup v28.4s, w4
    fmov v31.4s, #0.5
    movi v29.8b, #0
    movi v30.8b, #4
    adr x5, 1b
    ldr q27, [x5]
    adr x5, 2b
    mov x6, x3
.p2align 4
3:
.if \rank == 8
    ld3 {v16.4s, v17.4s, v18.4s}, [x0], #48
.else
    ld4 {v16.4s, v17.4s, v18.4s, v19.4s}, [x0], #64
.endif
    uzp1 v20.8h, v17.8h, v17.8h
    uzp2 v21.8h, v17.8h, v17.8h
    fcvtl v20.4s, v20.4h
    fcvtl v21.4s, v21.4h
    fmul v16.4s, v16.4s, v4.s[0]
    fcmlt v25.4s, v20.4s, #0.0
    fmul v20.4s, v20.4s, v0.s[0]
    fmul v26.4s, v21.4s, v31.4s
    fmul v20.4s, v20.4s, v3.s[0]
    fmul v26.4s, v26.4s, v2.s[0]
    movi v22.4s, #0
    spectral_pair v18, 28, v4, 0, 1
    spectral_pair v18, 20, v4, 2, 3
    spectral_pair v18, 12, v5, 0, 1
    spectral_pair v18,  4, v5, 2, 3
.if \rank == 16
    spectral_pair v19, 28, v6, 0, 1
    spectral_pair v19, 20, v6, 2, 3
    spectral_pair v19, 12, v7, 0, 1
    spectral_pair v19,  4, v7, 2, 3
.endif
    fmul v22.4s, v21.4s, v22.4s
    fadd v16.4s, v16.4s, v22.4s
    fadd v16.4s, v16.4s, v26.4s
    fadd v16.4s, v16.4s, v20.4s
    fcmge v16.4s, v1.4s, v16.4s
    bsl v25.16b, v28.16b, v16.16b
    bic v16.16b, v27.16b, v25.16b
    addv s16, v16.4s
    fmov w7, s16
    and w8, w7, #15
    ldr s17, [x5, x8, lsl #2]
    add v17.8b, v17.8b, v29.8b
    // At most four bytes per group. The next group overwrites padding.
    str s17, [x6]
    add x6, x6, x7, lsr #4
    add v29.8b, v29.8b, v30.8b
    subs x1, x1, #1
    b.ne 3b
    sub x0, x6, x3
    ret
OXE_FUNC_END(\name)
.endm

spectral_screen nemo_spectral_screen8, 8
spectral_screen nemo_spectral_screen16, 16
OXE_STACK_NOTE
