#include "../../kernels-sys/csrc/oxe_asm_macros.h"

.text
// x0 points to three streams, two coefficient triples, two outputs and
// two RMS weights, in that order. x1 = channel count, s0 = epsilon.
// Keep positive zero for the initial read and negative zero for dot().
OXE_FUNC_BEGIN(nemo_hc_read)
#ifdef __ELF__
.hidden nemo_hc_read
#endif
OXE_SYM(nemo_hc_read):
    ldp x2,x3,[x0]
    ldp x4,x5,[x0,#16]
    ldp x6,x7,[x0,#32]
    ldp x8,x9,[x0,#48]
    ldr x10,[x0,#64]
    ld3r {v1.4s-v3.4s},[x5]
    ld3r {v4.4s-v6.4s},[x6]
    movi v7.4s,#0
    movi v16.4s,#0
    fneg v16.4s,v16.4s
    mov x11,x1
    mov x12,x7
    mov x13,x8
1:
    ldr q17,[x2],#16
    ldr q18,[x3],#16
    ldr q19,[x4],#16
    fmul v20.4s,v1.4s,v17.4s
    fmul v21.4s,v4.4s,v17.4s
    fmul v22.4s,v2.4s,v18.4s
    fmul v23.4s,v5.4s,v18.4s
    fmul v24.4s,v3.4s,v19.4s
    fmul v25.4s,v6.4s,v19.4s
    fadd v20.4s,v7.4s,v20.4s
    fadd v21.4s,v7.4s,v21.4s
    fadd v20.4s,v20.4s,v22.4s
    fadd v21.4s,v21.4s,v23.4s
    fadd v20.4s,v20.4s,v24.4s
    fadd v21.4s,v21.4s,v25.4s
    str q20,[x12],#16
    str q21,[x13],#16
    fmul v20.4s,v20.4s,v20.4s
    fmul v21.4s,v21.4s,v21.4s
    // Pair attention and routed squares without reassociating either sum.
    zip1 v22.4s,v20.4s,v21.4s
    zip2 v23.4s,v20.4s,v21.4s
    ext v24.16b,v22.16b,v22.16b,#8
    ext v25.16b,v23.16b,v23.16b,#8
    fadd v16.2s,v16.2s,v22.2s
    fadd v16.2s,v16.2s,v24.2s
    fadd v16.2s,v16.2s,v23.2s
    fadd v16.2s,v16.2s,v25.2s
    subs x11,x11,#4
    b.ne 1b
    // Both scalar RMS factors in parallel.
    dup v0.2s,v0.s[0]
    ucvtf s1,x1
    dup v1.2s,v1.s[0]
    fdiv v16.2s,v16.2s,v1.2s
    fadd v16.2s,v16.2s,v0.2s
    fsqrt v16.2s,v16.2s
    fmov v2.2s,#1.0
    fdiv v16.2s,v2.2s,v16.2s
2:
    ldr q3,[x7]
    ldr q4,[x8]
    ldr q5,[x9],#16
    ldr q6,[x10],#16
    fmul v3.4s,v3.4s,v16.s[0]
    fmul v4.4s,v4.4s,v16.s[1]
    fmul v3.4s,v3.4s,v5.4s
    fmul v4.4s,v4.4s,v6.4s
    fadd v3.4s,v3.4s,v7.4s
    fadd v4.4s,v4.4s,v7.4s
    str q3,[x7],#16
    str q4,[x8],#16
    subs x1,x1,#4
    b.ne 2b
    ret
OXE_FUNC_END(nemo_hc_read)

// x0-x2 are updated in place from x3. x4 and x5 hold mix and write
// coefficients. x6 is a positive multiple of four.
OXE_FUNC_BEGIN(nemo_hc_write)
#ifdef __ELF__
.hidden nemo_hc_write
#endif
OXE_SYM(nemo_hc_write):
    ld3r {v0.4s-v2.4s},[x4]
    ld3r {v3.4s-v5.4s},[x5]
1:
    ldr q6,[x3],#16
    ldr q16,[x0]
    ldr q17,[x1]
    ldr q18,[x2]
    fmul v19.4s,v3.4s,v6.4s
    fmul v20.4s,v4.4s,v6.4s
    fmul v21.4s,v5.4s,v6.4s
    fmul v16.4s,v0.4s,v16.4s
    fmul v17.4s,v1.4s,v17.4s
    fmul v18.4s,v2.4s,v18.4s
    fadd v16.4s,v16.4s,v19.4s
    fadd v17.4s,v17.4s,v20.4s
    fadd v18.4s,v18.4s,v21.4s
    str q16,[x0],#16
    str q17,[x1],#16
    str q18,[x2],#16
    subs x6,x6,#4
    b.ne 1b
    ret
OXE_FUNC_END(nemo_hc_write)
OXE_STACK_NOTE
