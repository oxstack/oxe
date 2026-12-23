#include "../../kernels-sys/csrc/oxe_asm_macros.h"
// One to four token pairs per tile. Progressive Q5 uses four.
// Pair layout (80 bytes, repr(C)):
//   [0..64)  x: [[i8; 16]; 4]
//   [64..72) scales: [f32; 2]
//   [72..80) bias: [i32; 2]
// Each four-row K=32 tile uses 72 B for Q4, 88 B for Q5, or 72+16 B for planes.
// Exact 0-ULP equivalence to `q4/i8mm.rs` `kernel_rust`.
//
// Args: x0=w (k tiles), x1=a (k*p*80 B), x2=k (>0), x3=sums (8*p f32).
// P=1 writes four interleaved rows directly. P=2..4 write lane vectors.
.text
.arch armv8.2-a+i8mm

.macro unpack_q4_pair u, v
    zip1 v22.4s, \u\().4s, \v\().4s
    zip2 v23.4s, \u\().4s, \v\().4s
    and v18.16b, v22.16b, v31.16b
    and v19.16b, v23.16b, v31.16b
    ushr v20.16b, v22.16b, #4
    ushr v21.16b, v23.16b, #4
.endm

.macro pair_epilogue off, d0, d1, s0, s1, scale
    ldr d16, [x1, #\off]
    zip1 v18.2d, \d0\().2d, \d1\().2d
    zip2 v19.2d, \d0\().2d, \d1\().2d
    scvtf v18.4s, v18.4s
    scvtf v19.4s, v19.4s
    fmul v20.4s, \scale\().4s, v16.s[0]
    fmul v21.4s, \scale\().4s, v16.s[1]
    fmul v18.4s, v18.4s, v20.4s
    fmul v19.4s, v19.4s, v21.4s
    fadd \s0\().4s, \s0\().4s, v18.4s
    fadd \s1\().4s, \s1\().4s, v19.4s
.endm

// Q5 has FP16 scales and one sign byte per lane. Bits 0..3
// extend low nibbles, bits 4..7 extend high nibbles. BIT replaces
// the low four bits. SRI fills them from the upper nibbles.
.macro unpack_q5_pair
    cmtst v22.16b, v28.16b, v24.16b
    cmtst v23.16b, v28.16b, v25.16b
    cmtst v26.16b, v28.16b, v29.16b
    cmtst v27.16b, v28.16b, v30.16b
    bit v22.16b, v16.16b, v31.16b
    bit v23.16b, v17.16b, v31.16b
    sri v26.16b, v16.16b, #4
    sri v27.16b, v17.16b, #4
    zip1 v18.4s, v22.4s, v23.4s
    zip2 v19.4s, v22.4s, v23.4s
    zip1 v20.4s, v26.4s, v27.4s
    zip2 v21.4s, v26.4s, v27.4s
.endm

// Progressive head: rebuild 2*u + bit0 and seed SMMLA with -16*sum(x).
// x4 is the first low-bit row. The other three are k*4 bytes apart.
.macro unpack_planes u, v, shift
    and v18.16b, \u\().16b, v31.16b
    and v19.16b, \v\().16b, v31.16b
.if \shift
    ushr v22.16b, v28.16b, #2
    ushr v23.16b, v28.16b, #3
.else
    mov v22.16b, v28.16b
    ushr v23.16b, v28.16b, #1
.endif
    sli v22.16b, v18.16b, #1
    sli v23.16b, v19.16b, #1
    zip1 v18.4s, v22.4s, v23.4s
    zip2 v19.4s, v22.4s, v23.4s
    ushr v20.16b, \u\().16b, #4
    ushr v21.16b, \v\().16b, #4
    ushr v22.16b, v28.16b, #(4 + \shift)
    ushr v23.16b, v28.16b, #(5 + \shift)
    sli v22.16b, v20.16b, #1
    sli v23.16b, v21.16b, #1
    zip1 v20.4s, v22.4s, v23.4s
    zip2 v21.4s, v22.4s, v23.4s
.endm

.macro head_tile name, q5, p
.p2align 5
OXE_FUNC_BEGIN(\name)
OXE_SYM(\name):
    stp d8, d9, [sp, #-64]!
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
    movi v0.4s, #0
    movi v1.4s, #0
.if \p > 1
    movi v2.4s, #0
    movi v3.4s, #0
.endif
.if \p > 2
    movi v4.4s, #0
    movi v5.4s, #0
.endif
.if \p > 3
    movi v6.4s, #0
    movi v7.4s, #0
.endif
    movi v31.16b, #15
.if \q5 == 1
    movi v24.16b, #1
    movi v25.16b, #2
    movi v29.16b, #16
    movi v30.16b, #32
.endif
.if \q5 == 2
    add x5, x4, x2, lsl #2
    add x6, x5, x2, lsl #2
    add x7, x6, x2, lsl #2
.endif
1:
    prfm pldl1strm, [x0, #1024]
.if \q5 == 1
    ldr q28, [x0, #8]
    ldur q16, [x0, #24]
    ldur q17, [x0, #40]
    movi v8.4s, #0
    movi v9.4s, #0
.if \p > 1
    movi v10.4s, #0
    movi v11.4s, #0
.endif
.if \p > 2
    movi v12.4s, #0
    movi v13.4s, #0
.endif
.if \p > 3
    movi v14.4s, #0
    movi v15.4s, #0
.endif
    unpack_q5_pair
    ushr v28.16b, v28.16b, #2
.else
    ldr d30, [x0], #8
.if \q5 == 2
    fcvtl v30.4s, v30.4h
    ldr s28, [x4], #4
    ld1 {v28.s}[1], [x5], #4
    ld1 {v28.s}[2], [x6], #4
    ld1 {v28.s}[3], [x7], #4
.else
    shll v30.4s, v30.4h, #16
.endif
    ldp q16, q17, [x0], #32
    ldp q24, q25, [x0], #32
    ldr d8,  [x1, #72]
    zip1 v8.4s, v8.4s, v8.4s
    mov v9.16b, v8.16b
.if \p > 1
    ldr d10, [x1, #152]
    zip1 v10.4s, v10.4s, v10.4s
    mov v11.16b, v10.16b
.endif
.if \p > 2
    ldr d12, [x1, #232]
    zip1 v12.4s, v12.4s, v12.4s
    mov v13.16b, v12.16b
.endif
.if \p > 3
    ldr d14, [x1, #312]
    zip1 v14.4s, v14.4s, v14.4s
    mov v15.16b, v14.16b
.endif

.if \q5 == 2
    unpack_planes v16, v17, 0
.else
    unpack_q4_pair v16, v17
.endif
.endif
    ldr q26, [x1, #0]
    ldr q27, [x1, #32]
    smmla v8.4s,  v26.16b, v18.16b
    smmla v8.4s,  v27.16b, v20.16b
    smmla v9.4s,  v26.16b, v19.16b
    smmla v9.4s,  v27.16b, v21.16b
.if \p > 1
    ldr q26, [x1, #80]
    ldr q27, [x1, #112]
    smmla v10.4s, v26.16b, v18.16b
    smmla v10.4s, v27.16b, v20.16b
    smmla v11.4s, v26.16b, v19.16b
    smmla v11.4s, v27.16b, v21.16b
.endif
.if \p > 2
    ldr q26, [x1, #160]
    ldr q27, [x1, #192]
    smmla v12.4s, v26.16b, v18.16b
    smmla v12.4s, v27.16b, v20.16b
    smmla v13.4s, v26.16b, v19.16b
    smmla v13.4s, v27.16b, v21.16b
.endif
.if \p > 3
    ldr q26, [x1, #240]
    ldr q27, [x1, #272]
    smmla v14.4s, v26.16b, v18.16b
    smmla v14.4s, v27.16b, v20.16b
    smmla v15.4s, v26.16b, v19.16b
    smmla v15.4s, v27.16b, v21.16b
.endif

.if \q5 == 2
    unpack_planes v24, v25, 2
.elseif \q5 == 1
    ldur q16, [x0, #56]
    ldur q17, [x0, #72]
    unpack_q5_pair
    ldr d28, [x0], #88
    fcvtl v28.4s, v28.4h
.else
    unpack_q4_pair v24, v25
.endif
    ldr q26, [x1, #16]
    ldr q27, [x1, #48]
    smmla v8.4s,  v26.16b, v18.16b
    smmla v8.4s,  v27.16b, v20.16b
    smmla v9.4s,  v26.16b, v19.16b
    smmla v9.4s,  v27.16b, v21.16b
.if \p > 1
    ldr q26, [x1, #96]
    ldr q27, [x1, #128]
    smmla v10.4s, v26.16b, v18.16b
    smmla v10.4s, v27.16b, v20.16b
    smmla v11.4s, v26.16b, v19.16b
    smmla v11.4s, v27.16b, v21.16b
.endif
.if \p > 2
    ldr q26, [x1, #176]
    ldr q27, [x1, #208]
    smmla v12.4s, v26.16b, v18.16b
    smmla v12.4s, v27.16b, v20.16b
    smmla v13.4s, v26.16b, v19.16b
    smmla v13.4s, v27.16b, v21.16b
.endif
.if \p > 3
    ldr q26, [x1, #256]
    ldr q27, [x1, #288]
    smmla v14.4s, v26.16b, v18.16b
    smmla v14.4s, v27.16b, v20.16b
    smmla v15.4s, v26.16b, v19.16b
    smmla v15.4s, v27.16b, v21.16b
.endif

.if \q5 == 1
    pair_epilogue 64,  v8,  v9,  v0, v1, v28
.if \p > 1
    pair_epilogue 144, v10, v11, v2, v3, v28
.endif
.if \p > 2
    pair_epilogue 224, v12, v13, v4, v5, v28
.endif
.if \p > 3
    pair_epilogue 304, v14, v15, v6, v7, v28
.endif
.else
    pair_epilogue 64,  v8,  v9,  v0, v1, v30
.if \p > 1
    pair_epilogue 144, v10, v11, v2, v3, v30
.endif
.if \p > 2
    pair_epilogue 224, v12, v13, v4, v5, v30
.endif
.if \p > 3
    pair_epilogue 304, v14, v15, v6, v7, v30
.endif
.endif
    add x1, x1, #(80 * \p)
    subs x2, x2, #1
    b.ne 1b
    stp q0, q1, [x3]
.if \p > 1
    stp q2, q3, [x3, #32]
.endif
.if \p > 2
    stp q4, q5, [x3, #64]
.endif
.if \p > 3
    stp q6, q7, [x3, #96]
.endif
    ldp d14, d15, [sp, #48]
    ldp d12, d13, [sp, #32]
    ldp d10, d11, [sp, #16]
    ldp d8, d9, [sp], #64
    ret
OXE_FUNC_END(\name)

.endm

// Single pair follows the original compiler schedule. Keep all scratch
// registers caller-saved and address the pair relative to its tail.
.p2align 5
OXE_FUNC_BEGIN(nemo_q4_i8mm_p1)
OXE_SYM(nemo_q4_i8mm_p1):
    movi v1.2d, #0
    movi v2.16b, #15
    movi v0.2d, #0
    add x9, x1, #72
    add x10, x0, #40
1:
    ldr d4, [x9]
    ldp q5, q6, [x10, #-32]
    ldur q17, [x9, #-72]
    ldur q18, [x9, #-40]
    zip1 v4.4s, v4.4s, v4.4s
    zip1 v7.4s, v5.4s, v6.4s
    zip2 v5.4s, v5.4s, v6.4s
    ldur d3, [x10, #-40]
    shll v3.4s, v3.4h, #16
    and v6.16b, v7.16b, v2.16b
    and v16.16b, v5.16b, v2.16b
    ushr v5.16b, v5.16b, #4
    mov v19.16b, v4.16b
    smmla v19.4s, v17.16b, v6.16b
    smmla v4.4s, v17.16b, v16.16b
    smmla v4.4s, v18.16b, v5.16b
    ldp q5, q6, [x10]
    ushr v7.16b, v7.16b, #4
    smmla v19.4s, v18.16b, v7.16b
    ldur q17, [x9, #-56]
    ldur q18, [x9, #-24]
    add x10, x10, #72
    zip1 v7.4s, v5.4s, v6.4s
    zip2 v5.4s, v5.4s, v6.4s
    and v6.16b, v7.16b, v2.16b
    ushr v7.16b, v7.16b, #4
    smmla v19.4s, v17.16b, v6.16b
    smmla v19.4s, v18.16b, v7.16b
    ldur d6, [x9, #-8]
    and v16.16b, v5.16b, v2.16b
    ushr v5.16b, v5.16b, #4
    smmla v4.4s, v17.16b, v16.16b
    smmla v4.4s, v18.16b, v5.16b
    zip2 v5.2d, v19.2d, v4.2d
    mov v19.d[1], v4.d[0]
    subs x2, x2, #1
    add x9, x9, #80
    scvtf v4.4s, v19.4s
    fmul v7.4s, v3.4s, v6.s[0]
    fmul v3.4s, v3.4s, v6.s[1]
    fmul v4.4s, v7.4s, v4.4s
    fadd v0.4s, v0.4s, v4.4s
    scvtf v4.4s, v5.4s
    fmul v3.4s, v3.4s, v4.4s
    fadd v1.4s, v1.4s, v3.4s
    b.ne 1b
    st2 {v0.4s, v1.4s}, [x3]
    ret
OXE_FUNC_END(nemo_q4_i8mm_p1)

head_tile nemo_q4_i8mm_p2, 0, 2
head_tile nemo_q4_i8mm_p3, 0, 3
head_tile nemo_q4_i8mm_p4, 0, 4
// Single pair follows the original compiler schedule. Keep all scratch
// registers caller-saved and load both activation pairs with LDP.
.p2align 5
OXE_FUNC_BEGIN(nemo_q5_i8mm_p1)
OXE_SYM(nemo_q5_i8mm_p1):
    movi v2.16b, #1
    movi v3.16b, #15
    movi v4.16b, #240
    movi v5.16b, #2
    add x9, x1, #48
    add x10, x0, #40
    movi v6.16b, #4
    movi v7.16b, #16
    movi v16.16b, #32
    movi v17.16b, #8
    movi v18.16b, #64
    movi v1.2d, #0
    movi v0.2d, #0
1:
    ldp q19, q20, [x10, #-32]
    ldp q23, q24, [x10]
    ldp q26, q27, [x9, #-48]
    cmtst v21.16b, v19.16b, v2.16b
    cmtst v22.16b, v19.16b, v5.16b
    bif v21.16b, v20.16b, v4.16b
    bit v22.16b, v23.16b, v3.16b
    zip1 v25.4s, v21.4s, v22.4s
    zip2 v21.4s, v21.4s, v22.4s
    cmtst v22.16b, v19.16b, v7.16b
    sri v22.16b, v20.16b, #4
    cmtst v20.16b, v19.16b, v16.16b
    sri v20.16b, v23.16b, #4
    zip1 v23.4s, v22.4s, v20.4s
    zip2 v20.4s, v22.4s, v20.4s
    movi v22.2d, #0
    smmla v22.4s, v26.16b, v25.16b
    ldp q25, q28, [x9, #-16]
    smmla v22.4s, v25.16b, v23.16b
    movi v23.2d, #0
    smmla v23.4s, v26.16b, v21.16b
    smmla v23.4s, v25.16b, v20.16b
    ldr q20, [x10, #32]
    cmtst v21.16b, v19.16b, v6.16b
    cmtst v25.16b, v19.16b, v17.16b
    bit v21.16b, v24.16b, v3.16b
    bit v25.16b, v20.16b, v3.16b
    zip1 v26.4s, v21.4s, v25.4s
    zip2 v21.4s, v21.4s, v25.4s
    cmtst v25.16b, v19.16b, v18.16b
    cmlt v19.16b, v19.16b, #0
    smmla v22.4s, v27.16b, v26.16b
    smmla v23.4s, v27.16b, v21.16b
    sri v25.16b, v24.16b, #4
    ldur d24, [x10, #-40]
    add x10, x10, #88
    sri v19.16b, v20.16b, #4
    zip1 v20.4s, v25.4s, v19.4s
    zip2 v19.4s, v25.4s, v19.4s
    smmla v22.4s, v28.16b, v20.16b
    smmla v23.4s, v28.16b, v19.16b
    zip2 v20.2d, v22.2d, v23.2d
    mov v22.d[1], v23.d[0]
    subs x2, x2, #1
    fcvtl v19.4s, v24.4h
    scvtf v21.4s, v22.4s
    ldr d23, [x9, #16]
    scvtf v20.4s, v20.4s
    add x9, x9, #80
    fmul v22.4s, v19.4s, v23.s[0]
    fmul v19.4s, v19.4s, v23.s[1]
    fmul v21.4s, v22.4s, v21.4s
    fmul v19.4s, v19.4s, v20.4s
    fadd v0.4s, v0.4s, v21.4s
    fadd v1.4s, v1.4s, v19.4s
    b.ne 1b
    st2 {v0.4s, v1.4s}, [x3]
    ret
OXE_FUNC_END(nemo_q5_i8mm_p1)

head_tile nemo_q5_i8mm_p2, 1, 2
head_tile nemo_q5_i8mm_p3, 1, 3
head_tile nemo_q5_i8mm_p4, 1, 4
head_tile nemo_q5_planes_i8mm_p4, 2, 4
OXE_STACK_NOTE
