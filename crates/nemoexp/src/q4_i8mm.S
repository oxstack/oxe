#include "../../kernels-sys/csrc/oxe_asm_macros.h"
// Hand-scheduled bare-metal ARM64 I8MM (SMMLA) kernel for Q4_HAD P=4 (M=7/8 tokens).
// Only P=4 is kept because on physical Oryon it avoids LLVM register spills (+3.5%
// consistently on 3072x3072 and 9216x3072), whereas P=1..3 matched/trailed LLVM.
//
// Pair layout (80 bytes, repr(C)):
//   [0..64)  x: [[i8; 16]; 4]
//   [64..72) scales: [f32; 2]
//   [72..80) bias: [i32; 2]
// Weight tile layout (72 bytes per K=32 block, 4 interleaved output rows).
// Exact 0-ULP equivalence to `q4/i8mm.rs` `kernel::<false, 4>`.
//
// Args: x0=w (k*72 B), x1=a (k*4*80 B), x2=k (>0), x3=sums (32 f32).
.text
.arch armv8.2-a+i8mm

.macro unpack_q4_pair u, v
    and v22.16b, \u\().16b, v31.16b
    and v23.16b, \v\().16b, v31.16b
    zip1 v18.4s, v22.4s, v23.4s
    zip2 v19.4s, v22.4s, v23.4s
    ushr v22.16b, \u\().16b, #4
    ushr v23.16b, \v\().16b, #4
    zip1 v20.4s, v22.4s, v23.4s
    zip2 v21.4s, v22.4s, v23.4s
.endm

.macro pair_epilogue off, d0, d1, s0, s1
    ldr d16, [x1, #\off]
    zip1 v18.2d, \d0\().2d, \d1\().2d
    zip2 v19.2d, \d0\().2d, \d1\().2d
    scvtf v18.4s, v18.4s
    scvtf v19.4s, v19.4s
    fmul v20.4s, v30.4s, v16.s[0]
    fmul v21.4s, v30.4s, v16.s[1]
    fmul v18.4s, v18.4s, v20.4s
    fmul v19.4s, v19.4s, v21.4s
    fadd \s0\().4s, \s0\().4s, v18.4s
    fadd \s1\().4s, \s1\().4s, v19.4s
.endm

.p2align 5
OXE_FUNC_BEGIN(nemo_q4_i8mm_p4)
OXE_SYM(nemo_q4_i8mm_p4):
    stp d8, d9, [sp, #-64]!
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
    movi v0.4s, #0
    movi v1.4s, #0
    movi v2.4s, #0
    movi v3.4s, #0
    movi v4.4s, #0
    movi v5.4s, #0
    movi v6.4s, #0
    movi v7.4s, #0
    movi v31.16b, #15
1:
    prfm pldl1strm, [x0, #1024]
    ldr d30, [x0], #8
    ldp q16, q17, [x0], #32
    ldp q24, q25, [x0], #32
    shll v30.4s, v30.4h, #16

    ldr d8,  [x1, #72]
    zip1 v8.4s, v8.4s, v8.4s
    mov v9.16b, v8.16b
    ldr d10, [x1, #152]
    zip1 v10.4s, v10.4s, v10.4s
    mov v11.16b, v10.16b
    ldr d12, [x1, #232]
    zip1 v12.4s, v12.4s, v12.4s
    mov v13.16b, v12.16b
    ldr d14, [x1, #312]
    zip1 v14.4s, v14.4s, v14.4s
    mov v15.16b, v14.16b

    unpack_q4_pair v16, v17
    ldr q26, [x1, #0]
    ldr q27, [x1, #32]
    smmla v8.4s,  v26.16b, v18.16b
    smmla v8.4s,  v27.16b, v20.16b
    smmla v9.4s,  v26.16b, v19.16b
    smmla v9.4s,  v27.16b, v21.16b
    ldr q26, [x1, #80]
    ldr q27, [x1, #112]
    smmla v10.4s, v26.16b, v18.16b
    smmla v10.4s, v27.16b, v20.16b
    smmla v11.4s, v26.16b, v19.16b
    smmla v11.4s, v27.16b, v21.16b
    ldr q26, [x1, #160]
    ldr q27, [x1, #192]
    smmla v12.4s, v26.16b, v18.16b
    smmla v12.4s, v27.16b, v20.16b
    smmla v13.4s, v26.16b, v19.16b
    smmla v13.4s, v27.16b, v21.16b
    ldr q26, [x1, #240]
    ldr q27, [x1, #272]
    smmla v14.4s, v26.16b, v18.16b
    smmla v14.4s, v27.16b, v20.16b
    smmla v15.4s, v26.16b, v19.16b
    smmla v15.4s, v27.16b, v21.16b

    unpack_q4_pair v24, v25
    ldr q26, [x1, #16]
    ldr q27, [x1, #48]
    smmla v8.4s,  v26.16b, v18.16b
    smmla v8.4s,  v27.16b, v20.16b
    smmla v9.4s,  v26.16b, v19.16b
    smmla v9.4s,  v27.16b, v21.16b
    ldr q26, [x1, #96]
    ldr q27, [x1, #128]
    smmla v10.4s, v26.16b, v18.16b
    smmla v10.4s, v27.16b, v20.16b
    smmla v11.4s, v26.16b, v19.16b
    smmla v11.4s, v27.16b, v21.16b
    ldr q26, [x1, #176]
    ldr q27, [x1, #208]
    smmla v12.4s, v26.16b, v18.16b
    smmla v12.4s, v27.16b, v20.16b
    smmla v13.4s, v26.16b, v19.16b
    smmla v13.4s, v27.16b, v21.16b
    ldr q26, [x1, #256]
    ldr q27, [x1, #288]
    smmla v14.4s, v26.16b, v18.16b
    smmla v14.4s, v27.16b, v20.16b
    smmla v15.4s, v26.16b, v19.16b
    smmla v15.4s, v27.16b, v21.16b

    pair_epilogue 64,  v8,  v9,  v0, v1
    pair_epilogue 144, v10, v11, v2, v3
    pair_epilogue 224, v12, v13, v4, v5
    pair_epilogue 304, v14, v15, v6, v7
    add x1, x1, #320
    subs x2, x2, #1
    b.ne 1b
    stp q0, q1, [x3]
    stp q2, q3, [x3, #32]
    stp q4, q5, [x3, #64]
    stp q6, q7, [x3, #96]
    ldp d14, d15, [sp, #48]
    ldp d12, d13, [sp, #32]
    ldp d10, d11, [sp, #16]
    ldp d8, d9, [sp], #64
    ret
OXE_FUNC_END(nemo_q4_i8mm_p4)

OXE_STACK_NOTE
