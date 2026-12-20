#include "../../kernels-sys/csrc/oxe_asm_macros.h"

// Whole-row signed Walsh-Hadamard. x2 is a power of two >= 16.
// Multiply by signed norm before any additions, as in stq::rotate_ref.
.text
.p2align 4
OXE_FUNC_BEGIN(oxe_qwen4_rotate)
OXE_SYM(oxe_qwen4_rotate):
    mov x3, x0
    add x4, x0, x2, lsl #2
1:
    ld4 {v0.4s-v3.4s}, [x3]
    ld4 {v4.4s-v7.4s}, [x1], #64
    fmul v0.4s, v0.4s, v4.4s
    fmul v1.4s, v1.4s, v5.4s
    fmul v2.4s, v2.4s, v6.4s
    fmul v3.4s, v3.4s, v7.4s
    fadd v4.4s, v0.4s, v1.4s
    fsub v5.4s, v0.4s, v1.4s
    fadd v6.4s, v2.4s, v3.4s
    fsub v7.4s, v2.4s, v3.4s
    fadd v0.4s, v4.4s, v6.4s
    fadd v1.4s, v5.4s, v7.4s
    fsub v2.4s, v4.4s, v6.4s
    fsub v3.4s, v5.4s, v7.4s
    st4 {v0.4s-v3.4s}, [x3], #64
    cmp x3, x4
    b.lo 1b

    // Remaining stages, one vector from each half per butterfly.
    mov x5, #16
2:
    mov x3, x0
3:
    add x6, x3, x5
    mov x7, x6
4:
    ldr q0, [x3]
    ldr q1, [x6]
    fadd v2.4s, v0.4s, v1.4s
    fsub v3.4s, v0.4s, v1.4s
    str q2, [x3], #16
    str q3, [x6], #16
    cmp x3, x7
    b.lo 4b
    mov x3, x6
    cmp x3, x4
    b.lo 3b
    lsl x5, x5, #1
    cmp x5, x2, lsl #2
    b.lo 2b
    ret
OXE_FUNC_END(oxe_qwen4_rotate)
OXE_STACK_NOTE
