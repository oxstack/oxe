#include "../../kernels-sys/csrc/oxe_asm_macros.h"
// Four raw IQ4_XS rows (x0..3), Q8_K (x4), block count (x5), codebook
// (x6), four float outputs (x7). Keep the callee-saved low halves in
// unused caller-saved GPRs across the entire row group.
.text
.p2align 4
.Lscale:
    .byte 4,4,5,5,6,6,7,7, 12,12,13,13,14,14,15,15
    .byte 2,2,2,2,3,3,3,3, 10,10,10,10,11,11,11,11
    .byte 0,-4,0,-4,0,-4,0,-4, 0,-4,0,-4,0,-4,0,-4
    .byte 4,2,0,-2,4,2,0,-2, 4,2,0,-2,4,2,0,-2

// Two 8-byte headers contain all sixteen signed scales. Expand the
// alternating low nibbles and the consecutive two-bit high fields.
.macro scales src,a,b,c,d
    tbl v24.16b,{\src},v9.16b
    tbl v25.16b,{\src},v10.16b
    ushl v24.16b,v24.16b,v11.16b
    ushl v25.16b,v25.16b,v12.16b
    and v24.16b,v24.16b,v30.16b
    and v25.16b,v25.16b,v13.16b
    orr v24.16b,v24.16b,v25.16b
    sub v24.16b,v24.16b,v14.16b
    sshll v25.8h,v24.8b,#0
    sshll2 v26.8h,v24.16b,#0
    sshll v\a\().4s,v25.4h,#0
    sshll2 v\b\().4s,v25.8h,#0
    sshll v\c\().4s,v26.4h,#0
    sshll2 v\d\().4s,v26.8h,#0
.endm

.macro iqdot ptr,acc,s,i,j
    ldp q24,q25,[\ptr],#32
    movi v28.4s,#0
    movi v29.4s,#0
    and v26.16b,v24.16b,v30.16b
    and v27.16b,v25.16b,v30.16b
    ushr v24.16b,v24.16b,#4
    ushr v25.16b,v25.16b,#4
    tbl v26.16b,{v31.16b},v26.16b
    tbl v27.16b,{v31.16b},v27.16b
    tbl v24.16b,{v31.16b},v24.16b
    tbl v25.16b,{v31.16b},v25.16b
    sdot v28.4s,v26.16b,v20.16b
    sdot v29.4s,v27.16b,v22.16b
    sdot v28.4s,v24.16b,v21.16b
    sdot v29.4s,v25.16b,v23.16b
    mla \acc,v28.4s,v\s\().s[\i]
    mla \acc,v29.4s,v\s\().s[\j]
.endm

.macro four a,b,c,d,i,j
    ld1 {v20.16b-v23.16b},[x4],#64
    iqdot x0,v16.4s,\a,\i,\j
    iqdot x1,v17.4s,\b,\i,\j
    iqdot x2,v18.4s,\c,\i,\j
    iqdot x3,v19.4s,\d,\i,\j
.endm

#ifndef __APPLE__
.hidden oxe_w4_iq4xs
#endif
OXE_FUNC_BEGIN(oxe_w4_iq4xs)
OXE_SYM(oxe_w4_iq4xs):
    fmov x9,d8
    fmov x10,d9
    fmov x11,d10
    fmov x12,d11
    fmov x13,d12
    fmov x14,d13
    fmov x15,d14
    fmov x16,d15
    adr x8,.Lscale
    ldr q31,[x6]
    ldp q9,q10,[x8]
    ldp q11,q12,[x8,#32]
    movi v13.16b,#48
    movi v14.16b,#32
    movi v30.16b,#15
    movi v8.4s,#0
1:
    ldr d20,[x0],#8
    ldr d21,[x2],#8
    ld1 {v20.d}[1],[x1],#8
    ld1 {v21.d}[1],[x3],#8
    ldr s22,[x4],#4
    uzp1 v15.8h,v20.8h,v21.8h
    uzp1 v15.8h,v15.8h,v15.8h
    fcvtl v15.4s,v15.4h
    scales v20.16b,0,1,2,3
    fmul v15.4s,v15.4s,v22.s[0]
    scales v21.16b,4,5,6,7
    movi v16.4s,#0
    movi v17.4s,#0
    movi v18.4s,#0
    movi v19.4s,#0
    // Keep the four streams three 136-byte blocks ahead, past the scale headers.
    prfm pldl1keep,[x0,#400]
    prfm pldl1keep,[x1,#400]
    prfm pldl1keep,[x2,#400]
    prfm pldl1keep,[x3,#400]
    four 0,2,4,6,0,1
    four 0,2,4,6,2,3
    four 1,3,5,7,0,1
    four 1,3,5,7,2,3
    addp v16.4s,v16.4s,v17.4s
    addp v18.4s,v18.4s,v19.4s
    add x4,x4,#32
    addp v16.4s,v16.4s,v18.4s
    subs x5,x5,#1
    scvtf v16.4s,v16.4s
    fmla v8.4s,v15.4s,v16.4s
    b.ne 1b
    str q8,[x7]
    fmov d8,x9
    fmov d9,x10
    fmov d10,x11
    fmov d11,x12
    fmov d12,x13
    fmov d13,x14
    fmov d14,x15
    fmov d15,x16
    ret
OXE_FUNC_END(oxe_w4_iq4xs)
OXE_STACK_NOTE
