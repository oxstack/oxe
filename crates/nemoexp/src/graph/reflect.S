#include "../../../kernels-sys/csrc/oxe_asm_macros.h"

// x0 state [rows,64], x1 key, x2 diff [64], x3 next, x4 output [64],
// x5 rows (positive). Keep all 16 projection accumulators live across
// rows. Reuse each quarter of diff for four consecutive rows.
.text
.p2align 4
#ifdef __ELF__
.hidden nemo_reflect64
#endif
OXE_FUNC_BEGIN(nemo_reflect64)
OXE_SYM(nemo_reflect64):
    stp d8, d9, [sp, #-48]!
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    .irp r,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
    movi v\r\().4s, #0x80, lsl #24 // -0.0
    .endr

    // Both products round before addition, including the state update.
    .macro nemo_quarter off, a, b, c, d, rows
    ldp q10, q11, [x2, #\off]
    ldp q12, q13, [x2, #(\off + 32)]
    mov x6, x0
    .set row_idx, 0
    .rept \rows
    ldp q4, q5, [x6, #\off]
    ldp q6, q7, [x6, #(\off + 32)]
    fmul v0.4s, v10.4s, v8.s[row_idx]
    fmul v1.4s, v11.4s, v8.s[row_idx]
    fmul v2.4s, v12.4s, v8.s[row_idx]
    fmul v3.4s, v13.4s, v8.s[row_idx]
    fadd v4.4s, v4.4s, v0.4s
    fadd v5.4s, v5.4s, v1.4s
    fadd v6.4s, v6.4s, v2.4s
    fadd v7.4s, v7.4s, v3.4s
    stp q4, q5, [x6, #\off]
    stp q6, q7, [x6, #(\off + 32)]
    fmul v0.4s, v4.4s, v9.s[row_idx]
    fmul v1.4s, v5.4s, v9.s[row_idx]
    fmul v2.4s, v6.4s, v9.s[row_idx]
    fmul v3.4s, v7.4s, v9.s[row_idx]
    fadd \a, \a, v0.4s
    fadd \b, \b, v1.4s
    fadd \c, \c, v2.4s
    fadd \d, \d, v3.4s
    add x6, x6, #256
    .set row_idx, row_idx+1
    .endr
    .endm
    .macro nemo_rows rows
    nemo_quarter   0, v16.4s, v17.4s, v18.4s, v19.4s, \rows
    nemo_quarter  64, v20.4s, v21.4s, v22.4s, v23.4s, \rows
    nemo_quarter 128, v24.4s, v25.4s, v26.4s, v27.4s, \rows
    nemo_quarter 192, v28.4s, v29.4s, v30.4s, v31.4s, \rows
    mov x0, x6
    .endm
1:
    cmp x5, #4
    b.lo 2f
    ldr q8, [x1], #16
    ldr q9, [x3], #16
    nemo_rows 4
    sub x5, x5, #4
    b 1b
2:
    cbz x5, 3f
    ldr s8, [x1], #4
    ldr s9, [x3], #4
    nemo_rows 1
    sub x5, x5, #1
    b 2b
3:
    .purgem nemo_rows
    .purgem nemo_quarter
    stp q16, q17, [x4]
    stp q18, q19, [x4, #32]
    stp q20, q21, [x4, #64]
    stp q22, q23, [x4, #96]
    stp q24, q25, [x4, #128]
    stp q26, q27, [x4, #160]
    stp q28, q29, [x4, #192]
    stp q30, q31, [x4, #224]
    ldp d12, d13, [sp, #32]
    ldp d10, d11, [sp, #16]
    ldp d8, d9, [sp], #48
    ret
OXE_FUNC_END(nemo_reflect64)
OXE_STACK_NOTE
