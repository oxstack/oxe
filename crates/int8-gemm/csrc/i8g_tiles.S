#include "../../kernels-sys/csrc/oxe_asm_macros.h"
.text
// Pair order [t0r0,t0r1,t1r0,t1r1]. Inputs advance 64 bytes per step.
.macro dots x,a,b,c,d
    smmla v\a\().4s, \x\().16b, v4.16b
    smmla v\b\().4s, \x\().16b, v5.16b
    smmla v\c\().4s, \x\().16b, v6.16b
    smmla v\d\().4s, \x\().16b, v7.16b
.endm
.macro write_pair a,b,c,d,ptr,stride
    zip1 v0.2d, v\a\().2d, v\b\().2d
    zip1 v1.2d, v\c\().2d, v\d\().2d
    zip2 v2.2d, v\a\().2d, v\b\().2d
    zip2 v3.2d, v\c\().2d, v\d\().2d
    stp q0, q1, [\ptr]
    add \ptr, \ptr, \stride
    stp q2, q3, [\ptr]
    add \ptr, \ptr, \stride
.endm
.p2align 5
OXE_FUNC_BEGIN(i8g_dot8x8)
OXE_SYM(i8g_dot8x8):
    .irp i,v16.4s,v17.4s,v18.4s,v19.4s,v20.4s,v21.4s,v22.4s,v23.4s,v24.4s,v25.4s,v26.4s,v27.4s,v28.4s,v29.4s,v30.4s,v31.4s
    movi \i, #0
    .endr
    cbz x2, 2f
1:
    ldp q0, q1, [x0], #32
    ldp q4, q5, [x1], #32
    ldp q2, q3, [x0], #32
    ldp q6, q7, [x1], #32
    dots v0,16,17,18,19
    dots v1,20,21,22,23
    dots v2,24,25,26,27
    dots v3,28,29,30,31
    subs x2, x2, #1
    b.ne 1b
2:
    mov x4, #32
    write_pair 16,17,18,19,x3,x4
    write_pair 20,21,22,23,x3,x4
    write_pair 24,25,26,27,x3,x4
    write_pair 28,29,30,31,x3,x4
    ret
OXE_FUNC_END(i8g_dot8x8)

.macro read_pair a,b,c,d
    ldp q0, q1, [x14]
    add x14, x14, x7
    ldp q2, q3, [x14]
    add x14, x14, x7
    zip1 v\a\().2d, v0.2d, v2.2d
    zip2 v\b\().2d, v0.2d, v2.2d
    zip1 v\c\().2d, v1.2d, v3.2d
    zip2 v\d\().2d, v1.2d, v3.2d
.endm

.macro fold order,a,i,x,w
.if \order == 2
    fmul v\i\().4s, v\i\().4s, \w\().4s
    fmul v\i\().4s, v\i\().4s, \x\().4s
.else
    fmul v2.4s, \x\().4s, \w\().4s
.if \order == 1
    fmla v\a\().4s, v\i\().4s, v2.4s
.else
    fmul v\i\().4s, v\i\().4s, v2.4s
.endif
.endif
.if \order != 1
    fadd v\a\().4s, v\a\().4s, v\i\().4s
.endif
.endm
.macro fixup order
    fold \order,16,24,v0,v4
    fold \order,17,25,v0,v5
    fold \order,18,26,v0,v6
    fold \order,19,27,v0,v7
    fold \order,20,28,v1,v4
    fold \order,21,29,v1,v5
    fold \order,22,30,v1,v6
    fold \order,23,31,v1,v7
.endm

// Two 4x8 passes. v16..23 survive across chunks, v24..31 across
// steps. Only the sub-scaled entry needs the ABI saves for v8..15.
.macro scaled name,sub
.p2align 5
OXE_FUNC_BEGIN(\name)
OXE_SYM(\name):
    ldr w8, [sp]
#ifdef __APPLE__
    ldr w9, [sp, #4]
#else
    ldr w9, [sp, #8]
#endif
.if \sub
#ifdef __APPLE__
    ldr x16, [sp, #16]
#else
    ldr x16, [sp, #24]
#endif
    stp d8, d9, [sp, #-64]!
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
.endif
    lsl x7, x7, #2
    mov x10, #0
1:
    cbnz w8, 2f
    .irp i,v16.4s,v17.4s,v18.4s,v19.4s,v20.4s,v21.4s,v22.4s,v23.4s
    movi \i, #0
    .endr
    b 3f
2:
    mov x14, x6
    read_pair 16,17,18,19
    read_pair 20,21,22,23
3:
    add x11, x0, x10
    mov x12, x1
    mov x13, #0
.if \sub
#ifdef __APPLE__
    ldr x17, [sp, #72]
#else
    ldr x17, [sp, #80]
#endif
.endif
    cbz x3, 9f
4:
    .irp i,v24.4s,v25.4s,v26.4s,v27.4s,v28.4s,v29.4s,v30.4s,v31.4s
    movi \i, #0
    .endr
    mov x14, x2
    cbz x14, 7f
.if \sub
5:
    .irp i,v8.4s,v9.4s,v10.4s,v11.4s,v12.4s,v13.4s,v14.4s,v15.4s
    movi \i, #0
    .endr
    sub x14, x14, x16
    mov x15, x16
.endif
6:
    ldp q0, q1, [x11], #64
    ldp q4, q5, [x12], #32
    ldp q6, q7, [x12], #32
.if \sub
    dots v0,8,9,10,11
    dots v1,12,13,14,15
    subs x15, x15, #1
    b.ne 6b
    ldr q0, [x17], #16
    sshll v1.4s, v0.4h, #0
    sshll2 v2.4s, v0.8h, #0
    dup v4.2d, v1.d[0]
    dup v5.2d, v1.d[1]
    dup v6.2d, v2.d[0]
    dup v7.2d, v2.d[1]
    mla v24.4s, v8.4s, v4.4s
    mla v25.4s, v9.4s, v5.4s
    mla v26.4s, v10.4s, v6.4s
    mla v27.4s, v11.4s, v7.4s
    mla v28.4s, v12.4s, v4.4s
    mla v29.4s, v13.4s, v5.4s
    mla v30.4s, v14.4s, v6.4s
    mla v31.4s, v15.4s, v7.4s
    cbnz x14, 5b
.else
    dots v0,24,25,26,27
    dots v1,28,29,30,31
    subs x14, x14, #1
    b.ne 6b
.endif
7:
    add x14, x5, x13, lsl #5
    ldp q2, q3, [x14]
    add x14, x4, x13, lsl #5
    add x14, x14, x10, lsr #1
    ldr q0, [x14]
    .irp i,v24.4s,v25.4s,v26.4s,v27.4s,v28.4s,v29.4s,v30.4s,v31.4s
    scvtf \i, \i
    .endr
    zip2 v1.4s, v0.4s, v0.4s
    zip1 v0.4s, v0.4s, v0.4s
    dup v4.2d, v2.d[0]
    dup v5.2d, v2.d[1]
    dup v6.2d, v3.d[0]
    dup v7.2d, v3.d[1]
    cmp w9, #1
    b.eq 10f
    cmp w9, #2
    b.eq 11f
    fixup 0
    b 8f
10:
    fixup 1
    b 8f
11:
    fixup 2
8:
    add x13, x13, #1
    cmp x13, x3
    b.lo 4b
9:
    write_pair 16,17,18,19,x6,x7
    write_pair 20,21,22,23,x6,x7
    eor x10, x10, #32
    cbnz x10, 1b
.if \sub
    ldp d14, d15, [sp, #48]
    ldp d12, d13, [sp, #32]
    ldp d10, d11, [sp, #16]
    ldp d8, d9, [sp], #64
.endif
    ret
OXE_FUNC_END(\name)
.endm
scaled i8g_tile8x8,0
scaled i8g_sub8x8,1
OXE_STACK_NOTE
