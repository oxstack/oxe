#include "../../../kernels-sys/csrc/oxe_asm_macros.h"
.text
// Convert sixteen rows of half keys into channel-major floats. Four
// adjacent positions per pass, eight channels per load.
OXE_FUNC_BEGIN(nemo_stage)
OXE_SYM(nemo_stage):
    mov w4, #4
1:
    mov x5, x0
    add x6, x5, x2
    add x7, x6, x2
    add x8, x7, x2
    mov x9, x1
    mov x10, x3
2:
    ldr q0, [x5], #16
    ldr q1, [x6], #16
    ldr q2, [x7], #16
    ldr q3, [x8], #16
    trn1 v4.8h, v0.8h, v1.8h
    trn2 v5.8h, v0.8h, v1.8h
    trn1 v6.8h, v2.8h, v3.8h
    trn2 v7.8h, v2.8h, v3.8h
    trn1 v0.4s, v4.4s, v6.4s
    trn1 v1.4s, v5.4s, v7.4s
    trn2 v2.4s, v4.4s, v6.4s
    trn2 v3.4s, v5.4s, v7.4s
.irp i,0,1,2,3
    fcvtl v4.4s, v\i\().4h
    fcvtl2 v5.4s, v\i\().8h
    str q4, [x9, #64*\i]
    str q5, [x9, #256+64*\i]
.endr
    add x9, x9, #512
    subs x10, x10, #8
    b.ne 2b
    add x0, x0, x2, lsl #2
    add x1, x1, #16
    subs w4, w4, #1
    b.ne 1b
    ret
OXE_FUNC_END(nemo_stage)

// Four index heads share each 16-position key load. Preserve ordered
// products, including the -0.0 seed. Scales are pre-divided in Rust.
.macro dot4 query,lane,a,b,c,d
    fmul v12.4s, v0.4s, \query\().s[\lane]
    fmul v13.4s, v1.4s, \query\().s[\lane]
    fmul v14.4s, v2.4s, \query\().s[\lane]
    fmul v15.4s, v3.4s, \query\().s[\lane]
    fadd \a\().4s, \a\().4s, v12.4s
    fadd \b\().4s, \b\().4s, v13.4s
    fadd \c\().4s, \c\().4s, v14.4s
    fadd \d\().4s, \d\().4s, v15.4s
.endm
OXE_FUNC_BEGIN(nemo_index)
OXE_SYM(nemo_index):
.irp i,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
    movi v\i\().4s, #128, lsl #24
.endr
    mov w4, #32
    stp d12, d13, [sp, #-32]!
    stp d14, d15, [sp, #16]
1:
    prfm pldl1keep, [x1, #1024]
    prfm pldl1keep, [x1, #1152]
    ldr q4, [x0, #0]
    ldr q5, [x0, #512]
    ldr q6, [x0, #1024]
    ldr q7, [x0, #1536]
    add x0, x0, #16
.irp lane,0,1,2,3
    ldp q0, q1, [x1], #32
    ldp q2, q3, [x1], #32
    dot4 v4,\lane,v16,v17,v18,v19
    dot4 v5,\lane,v20,v21,v22,v23
    dot4 v6,\lane,v24,v25,v26,v27
    dot4 v7,\lane,v28,v29,v30,v31
.endr
    subs w4, w4, #1
    b.ne 1b
    ldp d14, d15, [sp, #16]
    ldp d12, d13, [sp], #32
    ldr q4, [x2]
    movi v5.4s, #0
    movi v0.4s, #128, lsl #24
.macro reduce acc,src,lane
    fmaxnm \src\().4s, \src\().4s, v5.4s
    fmul \src\().4s, \src\().4s, v4.s[\lane]
    fadd \acc\().4s, \acc\().4s, \src\().4s
.endm
    mov v1.16b, v0.16b
    mov v2.16b, v0.16b
    mov v3.16b, v0.16b
    reduce v0,v16,0
    reduce v1,v17,0
    reduce v2,v18,0
    reduce v3,v19,0
    reduce v0,v20,1
    reduce v1,v21,1
    reduce v2,v22,1
    reduce v3,v23,1
    reduce v0,v24,2
    reduce v1,v25,2
    reduce v2,v26,2
    reduce v3,v27,2
    reduce v0,v28,3
    reduce v1,v29,3
    reduce v2,v30,3
    reduce v3,v31,3
    stp q0, q1, [x3]
    stp q2, q3, [x3, #32]
    ret
OXE_FUNC_END(nemo_index)

// Contiguous FP16 values or selected K/V pairs, 32 elements per step.
OXE_FUNC_BEGIN(nemo_widen)
OXE_SYM(nemo_widen):
1:
    ldp q0, q1, [x0], #32
    ldp q2, q3, [x0], #32
.irp i,0,1,2,3
    fcvtl v4.4s, v\i\().4h
    fcvtl2 v5.4s, v\i\().8h
    stp q4, q5, [x1], #32
.endr
    subs x2, x2, #32
    b.ne 1b
    ret
OXE_FUNC_END(nemo_widen)

// Decode PV. Work on up to 32 selected positions while their values
// are hot. Four strips of 64 channels per block, one add per position.
OXE_FUNC_BEGIN(nemo_pv)
OXE_SYM(nemo_pv):
    add x1, x1, #1024
1:
    mov x4, #32
    cmp x3, x4
    csel x4, x3, x4, lo
    mov x5, #0
2:
    add x6, x1, x5
    add x7, x0, x5
    mov x8, x2
    mov x9, x4
    ldp q16, q17, [x7]
    ldp q18, q19, [x7, #32]
    ldp q20, q21, [x7, #64]
    ldp q22, q23, [x7, #96]
    ldp q24, q25, [x7, #128]
    ldp q26, q27, [x7, #160]
    ldp q28, q29, [x7, #192]
    ldp q30, q31, [x7, #224]
3:
    ldr s4, [x8], #4
.macro pair off,a,b
    ldp q0, q1, [x6, #\off]
    fmul v0.4s, v0.4s, v4.s[0]
    fmul v1.4s, v1.4s, v4.s[0]
    fadd \a\().4s, \a\().4s, v0.4s
    fadd \b\().4s, \b\().4s, v1.4s
.endm
    pair 0,v16,v17
    pair 32,v18,v19
    pair 64,v20,v21
    pair 96,v22,v23
    pair 128,v24,v25
    pair 160,v26,v27
    pair 192,v28,v29
    pair 224,v30,v31
    add x6, x6, #2048
    subs x9, x9, #1
    b.ne 3b
    stp q16, q17, [x7]
    stp q18, q19, [x7, #32]
    stp q20, q21, [x7, #64]
    stp q22, q23, [x7, #96]
    stp q24, q25, [x7, #128]
    stp q26, q27, [x7, #160]
    stp q28, q29, [x7, #192]
    stp q30, q31, [x7, #224]
    add x5, x5, #256
    cmp x5, #1024
    b.ne 2b
    add x1, x1, x4, lsl #11
    add x2, x2, x4, lsl #2
    subs x3, x3, x4
    b.ne 1b
    ret
OXE_FUNC_END(nemo_pv)
OXE_STACK_NOTE
