#include "../../../kernels-sys/csrc/oxe_asm_macros.h"

// x0 state [rows,64], x1 key, x2 diff [64], x3 next, x4 output [64],
// x5 rows (positive). Keep all 16 projection accumulators live across
// rows. Share each quarter of diff across eight consecutive rows.
.text
.p2align 4
#ifdef __ELF__
.hidden nemo_reflect64
#endif
OXE_FUNC_BEGIN(nemo_reflect64)
OXE_SYM(nemo_reflect64):
    stp d8, d9, [sp, #-64]!
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
    .irp r,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
    movi v\r\().4s, #0x80, lsl #24 // -0.0
    .endr

    // Both products round before addition, including the state update.
    .macro reflect_row off,key,next,a,b,c,d
    ldp q4, q5, [x6, #\off]
    ldp q6, q7, [x6, #(\off + 32)]
    fmul v0.4s, v10.4s, \key
    fmul v1.4s, v11.4s, \key
    fmul v2.4s, v12.4s, \key
    fmul v3.4s, v13.4s, \key
    fadd v4.4s, v4.4s, v0.4s
    fadd v5.4s, v5.4s, v1.4s
    fadd v6.4s, v6.4s, v2.4s
    fadd v7.4s, v7.4s, v3.4s
    stp q4, q5, [x6, #\off]
    stp q6, q7, [x6, #(\off + 32)]
    fmul v0.4s, v4.4s, \next
    fmul v1.4s, v5.4s, \next
    fmul v2.4s, v6.4s, \next
    fmul v3.4s, v7.4s, \next
    fadd \a, \a, v0.4s
    fadd \b, \b, v1.4s
    fadd \c, \c, v2.4s
    fadd \d, \d, v3.4s
    add x6, x6, #256
    .endm
    .macro reflect_strip off,a,b,c,d
    mov x6, x0
    ldp q10, q11, [x2, #\off]
    ldp q12, q13, [x2, #(\off + 32)]
    reflect_row \off,v8.s[0],v14.s[0],\a,\b,\c,\d
    cbnz x7, 1f
    reflect_row \off,v8.s[1],v14.s[1],\a,\b,\c,\d
    reflect_row \off,v8.s[2],v14.s[2],\a,\b,\c,\d
    reflect_row \off,v8.s[3],v14.s[3],\a,\b,\c,\d
    reflect_row \off,v9.s[0],v15.s[0],\a,\b,\c,\d
    reflect_row \off,v9.s[1],v15.s[1],\a,\b,\c,\d
    reflect_row \off,v9.s[2],v15.s[2],\a,\b,\c,\d
    reflect_row \off,v9.s[3],v15.s[3],\a,\b,\c,\d
1:
    .endm
2:
    cmp x5, #8
    cset x7, lo
    b.lo 3f
    ldp q8, q9, [x1], #32
    ldp q14, q15, [x3], #32
    sub x5, x5, #8
    b 4f
3:
    ldr s8, [x1], #4
    ldr s14, [x3], #4
    sub x5, x5, #1
4:
    reflect_strip   0, v16.4s, v17.4s, v18.4s, v19.4s
    reflect_strip  64, v20.4s, v21.4s, v22.4s, v23.4s
    reflect_strip 128, v24.4s, v25.4s, v26.4s, v27.4s
    reflect_strip 192, v28.4s, v29.4s, v30.4s, v31.4s
    mov x0, x6
    cbnz x5, 2b
    .purgem reflect_strip
    .purgem reflect_row
    stp q16, q17, [x4]
    stp q18, q19, [x4, #32]
    stp q20, q21, [x4, #64]
    stp q22, q23, [x4, #96]
    stp q24, q25, [x4, #128]
    stp q26, q27, [x4, #160]
    stp q28, q29, [x4, #192]
    stp q30, q31, [x4, #224]
    ldp d14, d15, [sp, #48]
    ldp d12, d13, [sp, #32]
    ldp d10, d11, [sp, #16]
    ldp d8, d9, [sp], #64
    ret
OXE_FUNC_END(nemo_reflect64)
OXE_STACK_NOTE
