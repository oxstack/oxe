#include "../../kernels-sys/csrc/oxe_asm_macros.h"

// Strict 0-ULP FP16-scaled sparse W_down kernels for ARMv8.2-A+fp16.
// Fast path handles exponents e in [114, 140] via exact FP16 multiply:
//   doubled E2M1 in {0, +-1, +-2, +-3, +-4, +-6, +-8, +-12} * 2^(e-128)
//   is exact in IEEE FP16 (2^-14 .. 2^+12, max magnitude 12*4096 = 49152 <= 65504)
//   and preserves -0.0.
// Outlier blocks (any e outside [114, 140]) execute an inline cold exact FP32
// scale(e) path (handles ALL e in 0..=255 including subnormals e=0,1 and e=255)
// and continue accumulating in ascending neuron order. Zero bailouts, ALWAYS returns 1.
// Separate fmul/fadd roundings guarantee 0-ULP parity with strict FP32 decoding.
// Zero x18 references, zero hot-loop stack references.

.text
.p2align 4
1:
// High FP16 bytes of doubled E2M1, including negative zero.
.byte 0,0x3c,0x40,0x42,0x44,0x46,0x48,0x4a,0x80,0xbc,0xc0,0xc2,0xc4,0xc6,0xc8,0xca

// Build 4 FP32 scale(e) values into \vreg from 4 consecutive exponent bytes at [\ptr + \off].
// Clobbers w15, w16, w17 (caller ensures safe).
.macro load_f32_scale4 vreg, ptr, off, two_m21
    ldrb w15, [\ptr, #(\off)]
    sub w16, w15, #1
    lsl w16, w16, #23
    lsl w17, \two_m21, w15
    cmp w15, #2
    csel w16, w17, w16, lo
    ins \vreg\().s[0], w16
    ldrb w15, [\ptr, #(\off + 1)]
    sub w16, w15, #1
    lsl w16, w16, #23
    lsl w17, \two_m21, w15
    cmp w15, #2
    csel w16, w17, w16, lo
    ins \vreg\().s[1], w16
    ldrb w15, [\ptr, #(\off + 2)]
    sub w16, w15, #1
    lsl w16, w16, #23
    lsl w17, \two_m21, w15
    cmp w15, #2
    csel w16, w17, w16, lo
    ins \vreg\().s[2], w16
    ldrb w15, [\ptr, #(\off + 3)]
    sub w16, w15, #1
    lsl w16, w16, #23
    lsl w17, \two_m21, w15
    cmp w15, #2
    csel w16, w17, w16, lo
    ins \vreg\().s[3], w16
.endm

// Accumulate one cold outlier 32-output tile for one active neuron into v16..v23.
// Inputs: x_sc = scale ptr (32 bytes), x12 = codes ptr (16 bytes), s7 = a[j],
//         v_lut = 1b, v_mask = 15, w14 = 0x200000. Clobbers v0..v6, w15..w17.
.macro cold_accum_tile1 x_sc, x_code, v_lut, v_mask, a0, a1, a2, a3, a4, a5, a6, a7
    ldr q2, [\x_code]
    and v3.16b, v2.16b, \v_mask\().16b
    ushr v4.16b, v2.16b, #4
    tbl v3.16b, {\v_lut\().16b}, v3.16b
    tbl v4.16b, {\v_lut\().16b}, v4.16b
    shll v5.8h, v3.8b, #8
    fcvtl v0.4s, v5.4h
    load_f32_scale4 v6, \x_sc, 0, w14
    fmul v0.4s, v0.4s, v6.4s
    fmul v0.4s, v0.4s, v7.s[0]
    fadd \a0\().4s, \a0\().4s, v0.4s
    fcvtl2 v0.4s, v5.8h
    load_f32_scale4 v6, \x_sc, 4, w14
    fmul v0.4s, v0.4s, v6.4s
    fmul v0.4s, v0.4s, v7.s[0]
    fadd \a1\().4s, \a1\().4s, v0.4s
    shll2 v5.8h, v3.16b, #8
    fcvtl v0.4s, v5.4h
    load_f32_scale4 v6, \x_sc, 8, w14
    fmul v0.4s, v0.4s, v6.4s
    fmul v0.4s, v0.4s, v7.s[0]
    fadd \a2\().4s, \a2\().4s, v0.4s
    fcvtl2 v0.4s, v5.8h
    load_f32_scale4 v6, \x_sc, 12, w14
    fmul v0.4s, v0.4s, v6.4s
    fmul v0.4s, v0.4s, v7.s[0]
    fadd \a3\().4s, \a3\().4s, v0.4s
    shll v5.8h, v4.8b, #8
    fcvtl v0.4s, v5.4h
    load_f32_scale4 v6, \x_sc, 16, w14
    fmul v0.4s, v0.4s, v6.4s
    fmul v0.4s, v0.4s, v7.s[0]
    fadd \a4\().4s, \a4\().4s, v0.4s
    fcvtl2 v0.4s, v5.8h
    load_f32_scale4 v6, \x_sc, 20, w14
    fmul v0.4s, v0.4s, v6.4s
    fmul v0.4s, v0.4s, v7.s[0]
    fadd \a5\().4s, \a5\().4s, v0.4s
    shll2 v5.8h, v4.16b, #8
    fcvtl v0.4s, v5.4h
    load_f32_scale4 v6, \x_sc, 24, w14
    fmul v0.4s, v0.4s, v6.4s
    fmul v0.4s, v0.4s, v7.s[0]
    fadd \a6\().4s, \a6\().4s, v0.4s
    fcvtl2 v0.4s, v5.8h
    load_f32_scale4 v6, \x_sc, 28, w14
    fmul v0.4s, v0.4s, v6.4s
    fmul v0.4s, v0.4s, v7.s[0]
    fadd \a7\().4s, \a7\().4s, v0.4s
.endm

// =========================================================================
// 1-tile single-lane W_down (pipelined next-neuron load + inline cold path)
// x0 scales, x1 codes, x2 masks, x3 blocks, x4 outputs, x5 activations, x6 dst
// =========================================================================
OXE_FUNC_BEGIN(nemo_mx_down_1t_fp16)
OXE_SYM(nemo_mx_down_1t_fp16):
    stp d8, d9, [sp, #-64]!
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
    adr x13, 1b
    ldr q12, [x13]
    movi v13.16b, #15
    movi v14.16b, #113
    movi v15.16b, #114
    lsr x8, x4, #1
    movi v16.4s, #0
    movi v17.4s, #0
    movi v18.4s, #0
    movi v19.4s, #0
    movi v20.4s, #0
    movi v21.4s, #0
    movi v22.4s, #0
    movi v23.4s, #0
    mov x9, #0
    cbz x3, 7f
.p2align 4
2:
    ldr w10, [x2], #4
    cbz w10, 6f
    ldp q0, q1, [x0]
    sub v2.16b, v0.16b, v15.16b
    sub v3.16b, v1.16b, v15.16b
    umax v2.16b, v2.16b, v3.16b
    umaxv b2, v2.16b
    umov w11, v2.b[0]
    cmp w11, #26
    b.hi 8f
    sub v0.16b, v0.16b, v14.16b
    sub v1.16b, v1.16b, v14.16b
    shll v8.8h, v0.8b, #8
    shll2 v9.8h, v0.16b, #8
    shll v10.8h, v1.8b, #8
    shll2 v11.8h, v1.16b, #8
    shl v8.8h, v8.8h, #2
    shl v9.8h, v9.8h, #2
    shl v10.8h, v10.8h, #2
    shl v11.8h, v11.8h, #2
    rbit w11, w10
    sub w12, w10, #1
    clz w11, w11
    and w10, w10, w12
    add x11, x11, x9
    madd x12, x11, x8, x1
    ldr q2, [x12]
    ldr s7, [x5, x11, lsl #2]
.p2align 4
3:
    and v3.16b, v2.16b, v13.16b
    ushr v4.16b, v2.16b, #4
    tbl v3.16b, {v12.16b}, v3.16b
    tbl v4.16b, {v12.16b}, v4.16b
    shll v24.8h, v3.8b, #8
    shll2 v25.8h, v3.16b, #8
    shll v26.8h, v4.8b, #8
    shll2 v27.8h, v4.16b, #8
    fmul v24.8h, v24.8h, v8.8h
    fmul v25.8h, v25.8h, v9.8h
    fmul v26.8h, v26.8h, v10.8h
    fmul v27.8h, v27.8h, v11.8h
    mov w14, w10
    cbz w10, 4f
    rbit w11, w10
    sub w12, w10, #1
    clz w11, w11
    and w10, w10, w12
    add x11, x11, x9
    madd x12, x11, x8, x1
    ldr q2, [x12]
    ldr s6, [x5, x11, lsl #2]
4:
    fcvtl v0.4s, v24.4h
    fcvtl2 v1.4s, v24.8h
    fcvtl v28.4s, v25.4h
    fcvtl2 v29.4s, v25.8h
    fmul v0.4s, v0.4s, v7.s[0]
    fmul v1.4s, v1.4s, v7.s[0]
    fmul v28.4s, v28.4s, v7.s[0]
    fmul v29.4s, v29.4s, v7.s[0]
    fadd v16.4s, v16.4s, v0.4s
    fadd v17.4s, v17.4s, v1.4s
    fadd v18.4s, v18.4s, v28.4s
    fadd v19.4s, v19.4s, v29.4s
    fcvtl v0.4s, v26.4h
    fcvtl2 v1.4s, v26.8h
    fcvtl v28.4s, v27.4h
    fcvtl2 v29.4s, v27.8h
    fmul v0.4s, v0.4s, v7.s[0]
    fmul v1.4s, v1.4s, v7.s[0]
    fmul v28.4s, v28.4s, v7.s[0]
    fmul v29.4s, v29.4s, v7.s[0]
    fadd v20.4s, v20.4s, v0.4s
    fadd v21.4s, v21.4s, v1.4s
    fadd v22.4s, v22.4s, v28.4s
    fadd v23.4s, v23.4s, v29.4s
    mov v7.16b, v6.16b
    cbnz w14, 3b
6:
    add x9, x9, #32
    add x0, x0, x4
    subs x3, x3, #1
    b.ne 2b
7:
    stp q16, q17, [x6]
    stp q18, q19, [x6, #32]
    stp q20, q21, [x6, #64]
    stp q22, q23, [x6, #96]
    mov w0, #1
    ldp d14, d15, [sp, #48]
    ldp d12, d13, [sp, #32]
    ldp d10, d11, [sp, #16]
    ldp d8, d9, [sp], #64
    ret
8:
    mov w14, #0x200000
80:
    rbit w11, w10
    sub w12, w10, #1
    clz w11, w11
    and w10, w10, w12
    add x11, x11, x9
    madd x12, x11, x8, x1
    ldr s7, [x5, x11, lsl #2]
    cold_accum_tile1 x0, x12, v12, v13, v16, v17, v18, v19, v20, v21, v22, v23
    cbnz w10, 80b
    b 6b
OXE_FUNC_END(nemo_mx_down_1t_fp16)

// =========================================================================
// 2-tile single-lane W_down (16 acc regs v16..v31, 8 FP16 scales v8..v15,
// shares rbit/clz/madd/a[j] and 64B cache line across both tiles + inline cold path)
// x0 scales, x1 codes, x2 masks, x3 blocks, x4 outputs, x5 activations, x6 dst (64 f32)
// =========================================================================
OXE_FUNC_BEGIN(nemo_mx_down_2t_fp16)
OXE_SYM(nemo_mx_down_2t_fp16):
    stp d8, d9, [sp, #-64]!
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
    adr x13, 1b
    ldr q6, [x13]
    movi v7.16b, #15
    lsr x8, x4, #1
    movi v16.4s, #0
    movi v17.4s, #0
    movi v18.4s, #0
    movi v19.4s, #0
    movi v20.4s, #0
    movi v21.4s, #0
    movi v22.4s, #0
    movi v23.4s, #0
    movi v24.4s, #0
    movi v25.4s, #0
    movi v26.4s, #0
    movi v27.4s, #0
    movi v28.4s, #0
    movi v29.4s, #0
    movi v30.4s, #0
    movi v31.4s, #0
    mov x9, #0
    cbz x3, 7f
.p2align 4
2:
    ldr w10, [x2], #4
    cbz w10, 6f
    movi v4.16b, #114
    movi v5.16b, #113
    ldp q0, q1, [x0]
    ldp q2, q3, [x0, #32]
    sub v8.16b, v0.16b, v4.16b
    sub v9.16b, v1.16b, v4.16b
    sub v10.16b, v2.16b, v4.16b
    sub v11.16b, v3.16b, v4.16b
    umax v8.16b, v8.16b, v9.16b
    umax v10.16b, v10.16b, v11.16b
    umax v8.16b, v8.16b, v10.16b
    umaxv b8, v8.16b
    umov w11, v8.b[0]
    cmp w11, #26
    b.hi 8f
    sub v0.16b, v0.16b, v5.16b
    sub v1.16b, v1.16b, v5.16b
    sub v2.16b, v2.16b, v5.16b
    sub v3.16b, v3.16b, v5.16b
    shll v8.8h, v0.8b, #8
    shll2 v9.8h, v0.16b, #8
    shll v10.8h, v1.8b, #8
    shll2 v11.8h, v1.16b, #8
    shll v12.8h, v2.8b, #8
    shll2 v13.8h, v2.16b, #8
    shll v14.8h, v3.8b, #8
    shll2 v15.8h, v3.16b, #8
    shl v8.8h, v8.8h, #2
    shl v9.8h, v9.8h, #2
    shl v10.8h, v10.8h, #2
    shl v11.8h, v11.8h, #2
    shl v12.8h, v12.8h, #2
    shl v13.8h, v13.8h, #2
    shl v14.8h, v14.8h, #2
    shl v15.8h, v15.8h, #2
.p2align 4
3:
    rbit w11, w10
    sub w12, w10, #1
    clz w11, w11
    and w10, w10, w12
    add x11, x11, x9
    madd x12, x11, x8, x1
    ldr q0, [x12]
    ldr s5, [x5, x11, lsl #2]
    and v1.16b, v0.16b, v7.16b
    ushr v2.16b, v0.16b, #4
    tbl v1.16b, {v6.16b}, v1.16b
    tbl v2.16b, {v6.16b}, v2.16b
    shll v3.8h, v1.8b, #8
    shll2 v4.8h, v1.16b, #8
    fmul v3.8h, v3.8h, v8.8h
    fmul v4.8h, v4.8h, v9.8h
    fcvtl v0.4s, v3.4h
    fcvtl2 v1.4s, v3.8h
    fmul v0.4s, v0.4s, v5.s[0]
    fmul v1.4s, v1.4s, v5.s[0]
    fadd v16.4s, v16.4s, v0.4s
    fadd v17.4s, v17.4s, v1.4s
    fcvtl v0.4s, v4.4h
    fcvtl2 v1.4s, v4.8h
    fmul v0.4s, v0.4s, v5.s[0]
    fmul v1.4s, v1.4s, v5.s[0]
    fadd v18.4s, v18.4s, v0.4s
    fadd v19.4s, v19.4s, v1.4s
    shll v3.8h, v2.8b, #8
    shll2 v4.8h, v2.16b, #8
    fmul v3.8h, v3.8h, v10.8h
    fmul v4.8h, v4.8h, v11.8h
    ldr q2, [x12, #16]
    fcvtl v0.4s, v3.4h
    fcvtl2 v1.4s, v3.8h
    fmul v0.4s, v0.4s, v5.s[0]
    fmul v1.4s, v1.4s, v5.s[0]
    fadd v20.4s, v20.4s, v0.4s
    fadd v21.4s, v21.4s, v1.4s
    fcvtl v0.4s, v4.4h
    fcvtl2 v1.4s, v4.8h
    fmul v0.4s, v0.4s, v5.s[0]
    fmul v1.4s, v1.4s, v5.s[0]
    fadd v22.4s, v22.4s, v0.4s
    fadd v23.4s, v23.4s, v1.4s
    and v1.16b, v2.16b, v7.16b
    ushr v2.16b, v2.16b, #4
    tbl v1.16b, {v6.16b}, v1.16b
    tbl v2.16b, {v6.16b}, v2.16b
    shll v3.8h, v1.8b, #8
    shll2 v4.8h, v1.16b, #8
    fmul v3.8h, v3.8h, v12.8h
    fmul v4.8h, v4.8h, v13.8h
    fcvtl v0.4s, v3.4h
    fcvtl2 v1.4s, v3.8h
    fmul v0.4s, v0.4s, v5.s[0]
    fmul v1.4s, v1.4s, v5.s[0]
    fadd v24.4s, v24.4s, v0.4s
    fadd v25.4s, v25.4s, v1.4s
    fcvtl v0.4s, v4.4h
    fcvtl2 v1.4s, v4.8h
    fmul v0.4s, v0.4s, v5.s[0]
    fmul v1.4s, v1.4s, v5.s[0]
    fadd v26.4s, v26.4s, v0.4s
    fadd v27.4s, v27.4s, v1.4s
    shll v3.8h, v2.8b, #8
    shll2 v4.8h, v2.16b, #8
    fmul v3.8h, v3.8h, v14.8h
    fmul v4.8h, v4.8h, v15.8h
    fcvtl v0.4s, v3.4h
    fcvtl2 v1.4s, v3.8h
    fmul v0.4s, v0.4s, v5.s[0]
    fmul v1.4s, v1.4s, v5.s[0]
    fadd v28.4s, v28.4s, v0.4s
    fadd v29.4s, v29.4s, v1.4s
    fcvtl v0.4s, v4.4h
    fcvtl2 v1.4s, v4.8h
    fmul v0.4s, v0.4s, v5.s[0]
    fmul v1.4s, v1.4s, v5.s[0]
    fadd v30.4s, v30.4s, v0.4s
    fadd v31.4s, v31.4s, v1.4s
    cbnz w10, 3b
6:
    add x9, x9, #32
    add x0, x0, x4
    subs x3, x3, #1
    b.ne 2b
7:
    stp q16, q17, [x6]
    stp q18, q19, [x6, #32]
    stp q20, q21, [x6, #64]
    stp q22, q23, [x6, #96]
    stp q24, q25, [x6, #128]
    stp q26, q27, [x6, #160]
    stp q28, q29, [x6, #192]
    stp q30, q31, [x6, #224]
    mov w0, #1
    ldp d14, d15, [sp, #48]
    ldp d12, d13, [sp, #32]
    ldp d10, d11, [sp, #16]
    ldp d8, d9, [sp], #64
    ret
8:
    // Inline cold exact FP32 path for both tiles (preserves v6=LUT, v7=15).
    mov w14, #0x200000
    add x13, x0, #32
80:
    rbit w11, w10
    sub w12, w10, #1
    clz w11, w11
    and w10, w10, w12
    add x11, x11, x9
    madd x12, x11, x8, x1
    // Tile 0 (clobbers v0..v6? Save v6/v7 by putting LUT/mask in v12/v13!)
    adr x15, 1b
    ldr q12, [x15]
    movi v13.16b, #15
    ldr s7, [x5, x11, lsl #2]
    cold_accum_tile1 x0, x12, v12, v13, v16, v17, v18, v19, v20, v21, v22, v23
    add x12, x12, #16
    cold_accum_tile1 x13, x12, v12, v13, v24, v25, v26, v27, v28, v29, v30, v31
    cbnz w10, 80b
    adr x13, 1b
    ldr q6, [x13]
    movi v7.16b, #15
    b 6b
OXE_FUNC_END(nemo_mx_down_2t_fp16)

// =========================================================================
// Register-resident 2-lane 1-tile W_down (v16..v23 lane 0, v24..v31 lane 1).
// ZERO dst load/store inside hot loop + inline cold path!
// x0 scales, x1 codes, x2 masks, x3 lanes, x4 blocks, x5 outputs, x6 a_ptrs, x7 dst_ptrs
// =========================================================================
OXE_FUNC_BEGIN(nemo_mx_down_group_2l_fp16)
OXE_SYM(nemo_mx_down_group_2l_fp16):
    stp d8, d9, [sp, #-64]!
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
    ldp x10, x11, [x6]
    ldp x12, x13, [x7]
    adr x14, 1b
    ldr q12, [x14]
    movi v13.16b, #15
    movi v14.16b, #113
    movi v15.16b, #114
    lsr x8, x5, #1
    movi v16.4s, #0
    movi v17.4s, #0
    movi v18.4s, #0
    movi v19.4s, #0
    movi v20.4s, #0
    movi v21.4s, #0
    movi v22.4s, #0
    movi v23.4s, #0
    movi v24.4s, #0
    movi v25.4s, #0
    movi v26.4s, #0
    movi v27.4s, #0
    movi v28.4s, #0
    movi v29.4s, #0
    movi v30.4s, #0
    movi v31.4s, #0
    mov x9, #0
    cbz x4, 7f
.p2align 4
2:
    ldr w14, [x2], #4
    cbz w14, 6f
    ldp q0, q1, [x0]
    sub v2.16b, v0.16b, v15.16b
    sub v3.16b, v1.16b, v15.16b
    umax v2.16b, v2.16b, v3.16b
    umaxv b2, v2.16b
    umov w15, v2.b[0]
    cmp w15, #26
    b.hi 8f
    sub v0.16b, v0.16b, v14.16b
    sub v1.16b, v1.16b, v14.16b
    shll v8.8h, v0.8b, #8
    shll2 v9.8h, v0.16b, #8
    shll v10.8h, v1.8b, #8
    shll2 v11.8h, v1.16b, #8
    shl v8.8h, v8.8h, #2
    shl v9.8h, v9.8h, #2
    shl v10.8h, v10.8h, #2
    shl v11.8h, v11.8h, #2
.p2align 4
3:
    rbit w15, w14
    sub w16, w14, #1
    clz w15, w15
    and w14, w14, w16
    add x15, x15, x9
    ldrh w16, [x3, x15, lsl #1]
    cbz w16, 5f
    madd x17, x15, x8, x1
    ldr q0, [x17]
    and v1.16b, v0.16b, v13.16b
    ushr v2.16b, v0.16b, #4
    tbl v1.16b, {v12.16b}, v1.16b
    tbl v2.16b, {v12.16b}, v2.16b
    shll v3.8h, v1.8b, #8
    shll2 v4.8h, v1.16b, #8
    shll v5.8h, v2.8b, #8
    shll2 v6.8h, v2.16b, #8
    fmul v3.8h, v3.8h, v8.8h
    fmul v4.8h, v4.8h, v9.8h
    fmul v5.8h, v5.8h, v10.8h
    fmul v6.8h, v6.8h, v11.8h
    tbz w16, #0, 4f
    ldr s7, [x10, x15, lsl #2]
    fcvtl v0.4s, v3.4h
    fcvtl2 v1.4s, v3.8h
    fmul v0.4s, v0.4s, v7.s[0]
    fmul v1.4s, v1.4s, v7.s[0]
    fadd v16.4s, v16.4s, v0.4s
    fadd v17.4s, v17.4s, v1.4s
    fcvtl v0.4s, v4.4h
    fcvtl2 v1.4s, v4.8h
    fmul v0.4s, v0.4s, v7.s[0]
    fmul v1.4s, v1.4s, v7.s[0]
    fadd v18.4s, v18.4s, v0.4s
    fadd v19.4s, v19.4s, v1.4s
    fcvtl v0.4s, v5.4h
    fcvtl2 v1.4s, v5.8h
    fmul v0.4s, v0.4s, v7.s[0]
    fmul v1.4s, v1.4s, v7.s[0]
    fadd v20.4s, v20.4s, v0.4s
    fadd v21.4s, v21.4s, v1.4s
    fcvtl v0.4s, v6.4h
    fcvtl2 v1.4s, v6.8h
    fmul v0.4s, v0.4s, v7.s[0]
    fmul v1.4s, v1.4s, v7.s[0]
    fadd v22.4s, v22.4s, v0.4s
    fadd v23.4s, v23.4s, v1.4s
4:
    tbz w16, #1, 5f
    ldr s7, [x11, x15, lsl #2]
    fcvtl v0.4s, v3.4h
    fcvtl2 v1.4s, v3.8h
    fmul v0.4s, v0.4s, v7.s[0]
    fmul v1.4s, v1.4s, v7.s[0]
    fadd v24.4s, v24.4s, v0.4s
    fadd v25.4s, v25.4s, v1.4s
    fcvtl v0.4s, v4.4h
    fcvtl2 v1.4s, v4.8h
    fmul v0.4s, v0.4s, v7.s[0]
    fmul v1.4s, v1.4s, v7.s[0]
    fadd v26.4s, v26.4s, v0.4s
    fadd v27.4s, v27.4s, v1.4s
    fcvtl v0.4s, v5.4h
    fcvtl2 v1.4s, v5.8h
    fmul v0.4s, v0.4s, v7.s[0]
    fmul v1.4s, v1.4s, v7.s[0]
    fadd v28.4s, v28.4s, v0.4s
    fadd v29.4s, v29.4s, v1.4s
    fcvtl v0.4s, v6.4h
    fcvtl2 v1.4s, v6.8h
    fmul v0.4s, v0.4s, v7.s[0]
    fmul v1.4s, v1.4s, v7.s[0]
    fadd v30.4s, v30.4s, v0.4s
    fadd v31.4s, v31.4s, v1.4s
5:
    cbnz w14, 3b
6:
    add x9, x9, #32
    add x0, x0, x5
    subs x4, x4, #1
    b.ne 2b
7:
    stp q16, q17, [x12]
    stp q18, q19, [x12, #32]
    stp q20, q21, [x12, #64]
    stp q22, q23, [x12, #96]
    stp q24, q25, [x13]
    stp q26, q27, [x13, #32]
    stp q28, q29, [x13, #64]
    stp q30, q31, [x13, #96]
    mov w0, #1
    ldp d14, d15, [sp, #48]
    ldp d12, d13, [sp, #32]
    ldp d10, d11, [sp, #16]
    ldp d8, d9, [sp], #64
    ret
8:
    // Cold exact FP32 path for 2 lanes. Save x19..x20 on stack? No, preserve x10..x14!
    // Use x15,x16,x17 in load_f32_scale4, so push x14..x17? No, keep hot loop 0 stack;
    // cold path saves x19..x22 only when actually hit!
    stp x19, x20, [sp, #-32]!
    stp x21, x22, [sp, #16]
    mov w19, w14
    mov w20, #0x200000
80:
    rbit w21, w19
    sub w22, w19, #1
    clz w21, w21
    and w19, w19, w22
    add x21, x21, x9
    ldrh w22, [x3, x21, lsl #1]
    cbz w22, 82f
    madd x14, x21, x8, x1
    tbz w22, #0, 81f
    ldr s7, [x10, x21, lsl #2]
    mov w15, w20
    ldr q2, [x14]
    and v3.16b, v2.16b, v13.16b
    ushr v4.16b, v2.16b, #4
    tbl v3.16b, {v12.16b}, v3.16b
    tbl v4.16b, {v12.16b}, v4.16b
    shll v5.8h, v3.8b, #8
    fcvtl v0.4s, v5.4h
    load_f32_scale4 v6, x0, 0, w20
    fmul v0.4s, v0.4s, v6.4s
    fmul v0.4s, v0.4s, v7.s[0]
    fadd v16.4s, v16.4s, v0.4s
    fcvtl2 v0.4s, v5.8h
    load_f32_scale4 v6, x0, 4, w20
    fmul v0.4s, v0.4s, v6.4s
    fmul v0.4s, v0.4s, v7.s[0]
    fadd v17.4s, v17.4s, v0.4s
    shll2 v5.8h, v3.16b, #8
    fcvtl v0.4s, v5.4h
    load_f32_scale4 v6, x0, 8, w20
    fmul v0.4s, v0.4s, v6.4s
    fmul v0.4s, v0.4s, v7.s[0]
    fadd v18.4s, v18.4s, v0.4s
    fcvtl2 v0.4s, v5.8h
    load_f32_scale4 v6, x0, 12, w20
    fmul v0.4s, v0.4s, v6.4s
    fmul v0.4s, v0.4s, v7.s[0]
    fadd v19.4s, v19.4s, v0.4s
    shll v5.8h, v4.8b, #8
    fcvtl v0.4s, v5.4h
    load_f32_scale4 v6, x0, 16, w20
    fmul v0.4s, v0.4s, v6.4s
    fmul v0.4s, v0.4s, v7.s[0]
    fadd v20.4s, v20.4s, v0.4s
    fcvtl2 v0.4s, v5.8h
    load_f32_scale4 v6, x0, 20, w20
    fmul v0.4s, v0.4s, v6.4s
    fmul v0.4s, v0.4s, v7.s[0]
    fadd v21.4s, v21.4s, v0.4s
    shll2 v5.8h, v4.16b, #8
    fcvtl v0.4s, v5.4h
    load_f32_scale4 v6, x0, 24, w20
    fmul v0.4s, v0.4s, v6.4s
    fmul v0.4s, v0.4s, v7.s[0]
    fadd v22.4s, v22.4s, v0.4s
    fcvtl2 v0.4s, v5.8h
    load_f32_scale4 v6, x0, 28, w20
    fmul v0.4s, v0.4s, v6.4s
    fmul v0.4s, v0.4s, v7.s[0]
    fadd v23.4s, v23.4s, v0.4s
81:
    tbz w22, #1, 82f
    ldr s7, [x11, x21, lsl #2]
    ldr q2, [x14]
    and v3.16b, v2.16b, v13.16b
    ushr v4.16b, v2.16b, #4
    tbl v3.16b, {v12.16b}, v3.16b
    tbl v4.16b, {v12.16b}, v4.16b
    shll v5.8h, v3.8b, #8
    fcvtl v0.4s, v5.4h
    load_f32_scale4 v6, x0, 0, w20
    fmul v0.4s, v0.4s, v6.4s
    fmul v0.4s, v0.4s, v7.s[0]
    fadd v24.4s, v24.4s, v0.4s
    fcvtl2 v0.4s, v5.8h
    load_f32_scale4 v6, x0, 4, w20
    fmul v0.4s, v0.4s, v6.4s
    fmul v0.4s, v0.4s, v7.s[0]
    fadd v25.4s, v25.4s, v0.4s
    shll2 v5.8h, v3.16b, #8
    fcvtl v0.4s, v5.4h
    load_f32_scale4 v6, x0, 8, w20
    fmul v0.4s, v0.4s, v6.4s
    fmul v0.4s, v0.4s, v7.s[0]
    fadd v26.4s, v26.4s, v0.4s
    fcvtl2 v0.4s, v5.8h
    load_f32_scale4 v6, x0, 12, w20
    fmul v0.4s, v0.4s, v6.4s
    fmul v0.4s, v0.4s, v7.s[0]
    fadd v27.4s, v27.4s, v0.4s
    shll v5.8h, v4.8b, #8
    fcvtl v0.4s, v5.4h
    load_f32_scale4 v6, x0, 16, w20
    fmul v0.4s, v0.4s, v6.4s
    fmul v0.4s, v0.4s, v7.s[0]
    fadd v28.4s, v28.4s, v0.4s
    fcvtl2 v0.4s, v5.8h
    load_f32_scale4 v6, x0, 20, w20
    fmul v0.4s, v0.4s, v6.4s
    fmul v0.4s, v0.4s, v7.s[0]
    fadd v29.4s, v29.4s, v0.4s
    shll2 v5.8h, v4.16b, #8
    fcvtl v0.4s, v5.4h
    load_f32_scale4 v6, x0, 24, w20
    fmul v0.4s, v0.4s, v6.4s
    fmul v0.4s, v0.4s, v7.s[0]
    fadd v30.4s, v30.4s, v0.4s
    fcvtl2 v0.4s, v5.8h
    load_f32_scale4 v6, x0, 28, w20
    fmul v0.4s, v0.4s, v6.4s
    fmul v0.4s, v0.4s, v7.s[0]
    fadd v31.4s, v31.4s, v0.4s
82:
    cbnz w19, 80b
    ldp x21, x22, [sp, #16]
    ldp x19, x20, [sp], #32
    b 6b
OXE_FUNC_END(nemo_mx_down_group_2l_fp16)

// =========================================================================
// Shared-tile sparse W_down across N tokens (1..=16) for 1..=4 consecutive tiles
// using exact FP16 fmul.8h (e in [114, 140]) + inline cold exact FP32 path!
// Always returns 1 (never bails out to Rust grouped_tile).
// =========================================================================
.macro dg_h_tile_step t, s0, s1, s2, s3, lbl
    ldr q2, [x24, #(\t * 16)]
    and v3.16b, v2.16b, v31.16b
    ushr v4.16b, v2.16b, #4
    tbl v3.16b, {v30.16b}, v3.16b
    tbl v4.16b, {v30.16b}, v4.16b
    shll v24.8h, v3.8b, #8
    shll2 v25.8h, v3.16b, #8
    shll v26.8h, v4.8b, #8
    shll2 v27.8h, v4.16b, #8
    fmul v24.8h, v24.8h, \s0\().8h
    fmul v25.8h, v25.8h, \s1\().8h
    fmul v26.8h, v26.8h, \s2\().8h
    fmul v27.8h, v27.8h, \s3\().8h
    fcvtl v16.4s, v24.4h
    fcvtl2 v17.4s, v24.8h
    fcvtl v18.4s, v25.4h
    fcvtl2 v19.4s, v25.8h
    fcvtl v20.4s, v26.4h
    fcvtl2 v21.4s, v26.8h
    fcvtl v22.4s, v27.4h
    fcvtl2 v23.4s, v27.8h
    mov w25, w28
\lbl:
    rbit w26, w25
    sub w27, w25, #1
    clz w26, w26
    and w25, w25, w27
    ldr x27, [x6, x26, lsl #3]
    ldr s7, [x27, x23, lsl #2]
    ldr x27, [x7, x26, lsl #3]
    // The first lane owns a disjoint strip. Keep its first eight
    // outputs live for all selected neurons in this block.
    ldp q4, q5, [x27, #(\t * 128 + 32)]
    fmul v24.4s, v16.4s, v7.s[0]
    fmul v25.4s, v17.4s, v7.s[0]
.if \t == 0
    cbnz w26, 71f
    fadd v0.4s, v0.4s, v24.4s
    fadd v1.4s, v1.4s, v25.4s
    b 72f
71:
.endif
    ldp q2, q3, [x27, #(\t * 128)]
    fadd v2.4s, v2.4s, v24.4s
    fadd v3.4s, v3.4s, v25.4s
    stp q2, q3, [x27, #(\t * 128)]
72:
    fmul v26.4s, v18.4s, v7.s[0]
    fadd v4.4s, v4.4s, v26.4s
    fmul v27.4s, v19.4s, v7.s[0]
    fadd v5.4s, v5.4s, v27.4s
    stp q4, q5, [x27, #(\t * 128 + 32)]
    ldp q2, q3, [x27, #(\t * 128 + 64)]
    ldp q4, q5, [x27, #(\t * 128 + 96)]
    fmul v24.4s, v20.4s, v7.s[0]
    fadd v2.4s, v2.4s, v24.4s
    fmul v25.4s, v21.4s, v7.s[0]
    fadd v3.4s, v3.4s, v25.4s
    fmul v26.4s, v22.4s, v7.s[0]
    fadd v4.4s, v4.4s, v26.4s
    fmul v27.4s, v23.4s, v7.s[0]
    fadd v5.4s, v5.4s, v27.4s
    stp q2, q3, [x27, #(\t * 128 + 64)]
    stp q4, q5, [x27, #(\t * 128 + 96)]
    cbnz w25, \lbl\()b
.endm

// Build FP16 scale vectors for one tile into v8..v11 from [x0 + t*32].
.macro dg_h_load_tile_scales t
    ldp q24, q25, [x0, #(\t * 32)]
    sub v24.16b, v24.16b, v29.16b
    sub v25.16b, v25.16b, v29.16b
    shll v8.8h, v24.8b, #8
    shll2 v9.8h, v24.16b, #8
    shll v10.8h, v25.8b, #8
    shll2 v11.8h, v25.16b, #8
    shl v8.8h, v8.8h, #2
    shl v9.8h, v9.8h, #2
    shl v10.8h, v10.8h, #2
    shl v11.8h, v11.8h, #2
.endm

// Cold exact FP32 decode + lane accumulation for one tile t.
// Uses x14=0x200000, x13 = x0 + t*32, x24 = codes row, x28 = live lanes, x23 = neuron idx.
.macro dg_cold_tile t, lbl
    add x13, x0, #(\t * 32)
    ldr q2, [x24, #(\t * 16)]
    and v3.16b, v2.16b, v31.16b
    ushr v4.16b, v2.16b, #4
    tbl v3.16b, {v30.16b}, v3.16b
    tbl v4.16b, {v30.16b}, v4.16b
    shll v24.8h, v3.8b, #8
    fcvtl v16.4s, v24.4h
    load_f32_scale4 v6, x13, 0, w14
    fmul v16.4s, v16.4s, v6.4s
    fcvtl2 v17.4s, v24.8h
    load_f32_scale4 v6, x13, 4, w14
    fmul v17.4s, v17.4s, v6.4s
    shll2 v24.8h, v3.16b, #8
    fcvtl v18.4s, v24.4h
    load_f32_scale4 v6, x13, 8, w14
    fmul v18.4s, v18.4s, v6.4s
    fcvtl2 v19.4s, v24.8h
    load_f32_scale4 v6, x13, 12, w14
    fmul v19.4s, v19.4s, v6.4s
    shll v24.8h, v4.8b, #8
    fcvtl v20.4s, v24.4h
    load_f32_scale4 v6, x13, 16, w14
    fmul v20.4s, v20.4s, v6.4s
    fcvtl2 v21.4s, v24.8h
    load_f32_scale4 v6, x13, 20, w14
    fmul v21.4s, v21.4s, v6.4s
    shll2 v24.8h, v4.16b, #8
    fcvtl v22.4s, v24.4h
    load_f32_scale4 v6, x13, 24, w14
    fmul v22.4s, v22.4s, v6.4s
    fcvtl2 v23.4s, v24.8h
    load_f32_scale4 v6, x13, 28, w14
    fmul v23.4s, v23.4s, v6.4s
    mov w25, w28
\lbl:
    rbit w26, w25
    sub w27, w25, #1
    clz w26, w26
    and w25, w25, w27
    ldr x27, [x6, x26, lsl #3]
    ldr s7, [x27, x23, lsl #2]
    ldr x27, [x7, x26, lsl #3]
    ldp q2, q3, [x27, #(\t * 128)]
    ldp q4, q5, [x27, #(\t * 128 + 32)]
    fmul v24.4s, v16.4s, v7.s[0]
    fadd v2.4s, v2.4s, v24.4s
    fmul v25.4s, v17.4s, v7.s[0]
    fadd v3.4s, v3.4s, v25.4s
    fmul v26.4s, v18.4s, v7.s[0]
    fadd v4.4s, v4.4s, v26.4s
    fmul v27.4s, v19.4s, v7.s[0]
    fadd v5.4s, v5.4s, v27.4s
    stp q2, q3, [x27, #(\t * 128)]
    stp q4, q5, [x27, #(\t * 128 + 32)]
    ldp q2, q3, [x27, #(\t * 128 + 64)]
    ldp q4, q5, [x27, #(\t * 128 + 96)]
    fmul v24.4s, v20.4s, v7.s[0]
    fadd v2.4s, v2.4s, v24.4s
    fmul v25.4s, v21.4s, v7.s[0]
    fadd v3.4s, v3.4s, v25.4s
    fmul v26.4s, v22.4s, v7.s[0]
    fadd v4.4s, v4.4s, v26.4s
    fmul v27.4s, v23.4s, v7.s[0]
    fadd v5.4s, v5.4s, v27.4s
    stp q2, q3, [x27, #(\t * 128 + 64)]
    stp q4, q5, [x27, #(\t * 128 + 96)]
    cbnz w25, \lbl\()b
.endm

.macro make_dg_h name, ntiles
OXE_FUNC_BEGIN(\name)
OXE_SYM(\name):
    stp x19, x20, [sp, #-80]!
    stp x21, x22, [sp, #16]
    stp x23, x24, [sp, #32]
    stp x25, x26, [sp, #48]
    stp x27, x28, [sp, #64]
    stp d8, d9, [sp, #-64]!
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
    ldr x19, [x0, #64]
    ldp x6, x7, [x0, #48]
    ldp x4, x5, [x0, #32]
    ldp x2, x3, [x0, #16]
    ldp x0, x1, [x0]
    cbz x19, 11f
    mov x20, x19
10:
    sub x20, x20, #1
    ldr x21, [x7, x20, lsl #3]
    stp xzr, xzr, [x21]
    stp xzr, xzr, [x21, #16]
    stp xzr, xzr, [x21, #32]
    stp xzr, xzr, [x21, #48]
    stp xzr, xzr, [x21, #64]
    stp xzr, xzr, [x21, #80]
    stp xzr, xzr, [x21, #96]
    stp xzr, xzr, [x21, #112]
.if \ntiles >= 2
    stp xzr, xzr, [x21, #128]
    stp xzr, xzr, [x21, #144]
    stp xzr, xzr, [x21, #160]
    stp xzr, xzr, [x21, #176]
    stp xzr, xzr, [x21, #192]
    stp xzr, xzr, [x21, #208]
    stp xzr, xzr, [x21, #224]
    stp xzr, xzr, [x21, #240]
.endif
.if \ntiles >= 3
    stp xzr, xzr, [x21, #256]
    stp xzr, xzr, [x21, #272]
    stp xzr, xzr, [x21, #288]
    stp xzr, xzr, [x21, #304]
    stp xzr, xzr, [x21, #320]
    stp xzr, xzr, [x21, #336]
    stp xzr, xzr, [x21, #352]
    stp xzr, xzr, [x21, #368]
.endif
.if \ntiles >= 4
    stp xzr, xzr, [x21, #384]
    stp xzr, xzr, [x21, #400]
    stp xzr, xzr, [x21, #416]
    stp xzr, xzr, [x21, #432]
    stp xzr, xzr, [x21, #448]
    stp xzr, xzr, [x21, #464]
    stp xzr, xzr, [x21, #480]
    stp xzr, xzr, [x21, #496]
.endif
    cbnz x20, 10b
    cbz x4, 11f
    adr x12, 1b
    ldr q30, [x12]
    movi v31.16b, #15
    movi v29.16b, #113
    movi v28.16b, #114
    lsr x20, x5, #1
    mov x21, #0
.p2align 4
2:
    ldr w22, [x2], #4
    cbz w22, 6f
    ldp q0, q1, [x0]
    sub v4.16b, v0.16b, v28.16b
    sub v5.16b, v1.16b, v28.16b
    umax v4.16b, v4.16b, v5.16b
.if \ntiles >= 2
    ldp q2, q3, [x0, #32]
    sub v5.16b, v2.16b, v28.16b
    sub v6.16b, v3.16b, v28.16b
    umax v5.16b, v5.16b, v6.16b
    umax v4.16b, v4.16b, v5.16b
.endif
.if \ntiles >= 3
    ldp q5, q6, [x0, #64]
    sub v7.16b, v5.16b, v28.16b
    sub v5.16b, v6.16b, v28.16b
    umax v5.16b, v5.16b, v7.16b
    umax v4.16b, v4.16b, v5.16b
.endif
.if \ntiles >= 4
    ldp q5, q6, [x0, #96]
    sub v7.16b, v5.16b, v28.16b
    sub v5.16b, v6.16b, v28.16b
    umax v5.16b, v5.16b, v7.16b
    umax v4.16b, v4.16b, v5.16b
.endif
    umaxv b4, v4.16b
    umov w25, v4.b[0]
    cmp w25, #26
    b.hi 8f
    sub v0.16b, v0.16b, v29.16b
    sub v1.16b, v1.16b, v29.16b
    shll v8.8h, v0.8b, #8
    shll2 v9.8h, v0.16b, #8
    shll v10.8h, v1.8b, #8
    shll2 v11.8h, v1.16b, #8
    shl v8.8h, v8.8h, #2
    shl v9.8h, v9.8h, #2
    shl v10.8h, v10.8h, #2
    shl v11.8h, v11.8h, #2
.if \ntiles >= 2
    sub v2.16b, v2.16b, v29.16b
    sub v3.16b, v3.16b, v29.16b
    shll v12.8h, v2.8b, #8
    shll2 v13.8h, v2.16b, #8
    shll v14.8h, v3.8b, #8
    shll2 v15.8h, v3.16b, #8
    shl v12.8h, v12.8h, #2
    shl v13.8h, v13.8h, #2
    shl v14.8h, v14.8h, #2
    shl v15.8h, v15.8h, #2
.endif
    ldr x8, [x7]
    ldp q0, q1, [x8]
.p2align 4
3:
    rbit w23, w22
    sub w24, w22, #1
    clz w23, w23
    and w22, w22, w24
    add x23, x23, x21
    ldrh w25, [x3, x23, lsl #1]
    cbz w25, 5f
    madd x24, x23, x20, x1
    prfm pldl1strm, [x24, #1024]
    mov w28, w25
.if \ntiles >= 3
    dg_h_load_tile_scales 0
.endif
    dg_h_tile_step 0, v8, v9, v10, v11, 40
.if \ntiles >= 2
    dg_h_tile_step 1, v12, v13, v14, v15, 41
.endif
.if \ntiles >= 3
    dg_h_load_tile_scales 2
    dg_h_tile_step 2, v8, v9, v10, v11, 42
.endif
.if \ntiles >= 4
    dg_h_load_tile_scales 3
    dg_h_tile_step 3, v8, v9, v10, v11, 43
.endif
5:
    cbnz w22, 3b
    stp q0, q1, [x8]
6:
    add x21, x21, #32
    add x0, x0, x5
    subs x4, x4, #1
    b.ne 2b
11:
    mov w0, #1
    ldp d14, d15, [sp, #48]
    ldp d12, d13, [sp, #32]
    ldp d10, d11, [sp, #16]
    ldp d8, d9, [sp], #64
    ldp x27, x28, [sp, #64]
    ldp x25, x26, [sp, #48]
    ldp x23, x24, [sp, #32]
    ldp x21, x22, [sp, #16]
    ldp x19, x20, [sp], #80
    ret
8:
    mov w14, #0x200000
80:
    rbit w23, w22
    sub w24, w22, #1
    clz w23, w23
    and w22, w22, w24
    add x23, x23, x21
    ldrh w25, [x3, x23, lsl #1]
    cbz w25, 81f
    madd x24, x23, x20, x1
    prfm pldl1strm, [x24, #1024]
    mov w28, w25
    dg_cold_tile 0, 50
.if \ntiles >= 2
    dg_cold_tile 1, 51
.endif
.if \ntiles >= 3
    dg_cold_tile 2, 52
.endif
.if \ntiles >= 4
    dg_cold_tile 3, 53
.endif
81:
    cbnz w22, 80b
    b 6b
OXE_FUNC_END(\name)
.endm

make_dg_h nemo_mx_down_group1_fp16, 1
make_dg_h nemo_mx_down_group2_fp16, 2
make_dg_h nemo_mx_down_group3_fp16, 3
make_dg_h nemo_mx_down_group4_fp16, 4
OXE_STACK_NOTE
