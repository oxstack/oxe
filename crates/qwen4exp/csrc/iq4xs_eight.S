#include "../../kernels-sys/csrc/oxe_asm_macros.h"
// Two raw rows x0,x1, interleaved Q8 codes x2 and scales x3,
// positive block count x4, IQ4_NL table x5, 8x2 result x6.
// Fuse unpack and SMMLA for a single group of eight tokens.
.text
.p2align 4
1:
    .byte 4,4,5,5,6,6,7,7,12,12,13,13,14,14,15,15
    .byte 2,2,2,2,3,3,3,3,10,10,10,10,11,11,11,11
    .byte 0,-4,0,-4,0,-4,0,-4,0,-4,0,-4,0,-4,0,-4
    .byte 4,2,0,-2,4,2,0,-2,4,2,0,-2,4,2,0,-2

.macro step w
    ldp q16,q17,[x2],#32
    ldp q18,q19,[x2],#32
    smmla v20.4s,v16.16b,\w
    smmla v21.4s,v17.16b,\w
    smmla v22.4s,v18.16b,\w
    smmla v23.4s,v19.16b,\w
.endm
.macro subdot pair,lane,op
    ldr q16,[x0],#16
    ldr q17,[x1],#16
    movi v20.4s,#0
    movi v21.4s,#0
    movi v22.4s,#0
    movi v23.4s,#0
    zip1 v24.2d,v16.2d,v17.2d
    zip2 v25.2d,v16.2d,v17.2d
    ushr v26.16b,v24.16b,#4
    ushr v27.16b,v25.16b,#4
    and v24.16b,v24.16b,v30.16b
    and v25.16b,v25.16b,v30.16b
    tbl v24.16b,{v31.16b},v24.16b
    tbl v25.16b,{v31.16b},v25.16b
    tbl v26.16b,{v31.16b},v26.16b
    tbl v27.16b,{v31.16b},v27.16b
    dup v28.2d,\pair\().d[\lane]
    step v24.16b
    step v25.16b
    step v26.16b
    step v27.16b
    \op v4.4s,v20.4s,v28.4s
    \op v5.4s,v21.4s,v28.4s
    \op v6.4s,v22.4s,v28.4s
    \op v7.4s,v23.4s,v28.4s
.endm
.p2align 5
OXE_FUNC_BEGIN(oxe_iq4xs_eight)
OXE_SYM(oxe_iq4xs_eight):
    stp d8,d9,[sp,#-64]!
    stp d10,d11,[sp,#16]
    stp d12,d13,[sp,#32]
    stp d14,d15,[sp,#48]
    adr x7,1b
    ldp q8,q9,[x7]
    ldp q10,q11,[x7,#32]
    ldr q31,[x5]
    movi v30.16b,#15
    movi v0.4s,#0
    movi v1.4s,#0
    movi v2.4s,#0
    movi v3.4s,#0
2:
    ldr d16,[x0],#8
    ld1 {v16.d}[1],[x1],#8
    tbl v17.16b,{v16.16b},v8.16b
    tbl v18.16b,{v16.16b},v9.16b
    uzp1 v29.8h,v16.8h,v16.8h
    uzp1 v29.8h,v29.8h,v29.8h
    fcvtl v29.4s,v29.4h
    ushl v17.16b,v17.16b,v10.16b
    ushl v18.16b,v18.16b,v11.16b
    movi v19.16b,#48
    and v17.16b,v17.16b,v30.16b
    and v18.16b,v18.16b,v19.16b
    orr v17.16b,v17.16b,v18.16b
    movi v19.16b,#32
    sub v17.16b,v17.16b,v19.16b
    ext v18.16b,v17.16b,v17.16b,#8
    zip1 v17.16b,v17.16b,v18.16b
    sshll v18.8h,v17.8b,#0
    sshll2 v19.8h,v17.16b,#0
    sshll v12.4s,v18.4h,#0
    sshll2 v13.4s,v18.8h,#0
    sshll v14.4s,v19.4h,#0
    sshll2 v15.4s,v19.8h,#0
    subdot v12,0,mul
    subdot v12,1,mla
    subdot v13,0,mla
    subdot v13,1,mla
    subdot v14,0,mla
    subdot v14,1,mla
    subdot v15,0,mla
    subdot v15,1,mla
    ldp q16,q17,[x3],#32
    zip1 v20.4s,v16.4s,v16.4s
    zip2 v21.4s,v16.4s,v16.4s
    zip1 v22.4s,v17.4s,v17.4s
    zip2 v23.4s,v17.4s,v17.4s
    scvtf v4.4s,v4.4s
    scvtf v5.4s,v5.4s
    scvtf v6.4s,v6.4s
    scvtf v7.4s,v7.4s
    fmul v20.4s,v20.4s,v29.4s
    fmul v21.4s,v21.4s,v29.4s
    fmul v22.4s,v22.4s,v29.4s
    fmul v23.4s,v23.4s,v29.4s
    fmla v0.4s,v4.4s,v20.4s
    fmla v1.4s,v5.4s,v21.4s
    fmla v2.4s,v6.4s,v22.4s
    fmla v3.4s,v7.4s,v23.4s
    subs x4,x4,#1
    b.ne 2b
    stp q0,q1,[x6]
    stp q2,q3,[x6,#32]
    ldp d14,d15,[sp,#48]
    ldp d12,d13,[sp,#32]
    ldp d10,d11,[sp,#16]
    ldp d8,d9,[sp],#64
    ret
OXE_FUNC_END(oxe_iq4xs_eight)
OXE_STACK_NOTE
