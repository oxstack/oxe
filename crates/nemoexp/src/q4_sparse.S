#include "../../kernels-sys/csrc/oxe_asm_macros.h"
// Column-major ReLU^2-sparse Q4_HAD W2 accumulation.
// Each column stores `groups` BF16 scales followed by `groups * 16` nibble bytes.
// For 3072 outputs (groups=96), one column = 192 + 1536 = 1728 B = 27x64 B cache lines.
// Uses exact 16-byte f16 high-byte LUT for [-8.0 .. +7.0] (all low bytes are 0x00).
//
// Primary fast path: `nemo_q4_sparse_cols_fhm_m1` uses ARMv8.2-A FMLAL/FMLAL2
// (fp16 x fp16 -> f32, eliminating all fcvtl ops!). Exact f32 fallback:
// `nemo_q4_sparse_cols_m1` for extreme activations or CPUs without FEAT_FHM.
.text
.arch armv8.2-a+fp16+fp16fml

.macro decode_fmlal32 nib, sh, a0, a1, a2, a3, a4, a5, a6, a7
    and v6.16b, \nib\().16b, v2.16b
    ushr v7.16b, \nib\().16b, #4
    tbl v6.16b, {v0.16b}, v6.16b
    tbl v7.16b, {v0.16b}, v7.16b
    zip1 v8.16b, v1.16b, v6.16b
    zip2 v9.16b, v1.16b, v6.16b
    zip1 v10.16b, v1.16b, v7.16b
    zip2 v11.16b, v1.16b, v7.16b
    fmlal  \a0\().4s, v8.4h,  \sh
    fmlal2 \a1\().4s, v8.4h,  \sh
    fmlal  \a2\().4s, v9.4h,  \sh
    fmlal2 \a3\().4s, v9.4h,  \sh
    fmlal  \a4\().4s, v10.4h, \sh
    fmlal2 \a5\().4s, v10.4h, \sh
    fmlal  \a6\().4s, v11.4h, \sh
    fmlal2 \a7\().4s, v11.4h, \sh
.endm

.macro decode_fmla32 nib, slane, a0, a1, a2, a3, a4, a5, a6, a7
    and v6.16b, \nib\().16b, v2.16b
    ushr v7.16b, \nib\().16b, #4
    tbl v6.16b, {v0.16b}, v6.16b
    tbl v7.16b, {v0.16b}, v7.16b
    zip1 v8.16b, v1.16b, v6.16b
    zip2 v9.16b, v1.16b, v6.16b
    zip1 v10.16b, v1.16b, v7.16b
    zip2 v11.16b, v1.16b, v7.16b
    fcvtl v12.4s, v8.4h
    fcvtl2 v13.4s, v8.8h
    fcvtl v14.4s, v9.4h
    fcvtl2 v15.4s, v9.8h
    fmla \a0\().4s, v12.4s, \slane
    fmla \a1\().4s, v13.4s, \slane
    fmla \a2\().4s, v14.4s, \slane
    fmla \a3\().4s, v15.4s, \slane
    fcvtl v12.4s, v10.4h
    fcvtl2 v13.4s, v10.8h
    fcvtl v14.4s, v11.4h
    fcvtl2 v15.4s, v11.8h
    fmla \a4\().4s, v12.4s, \slane
    fmla \a5\().4s, v13.4s, \slane
    fmla \a6\().4s, v14.4s, \slane
    fmla \a7\().4s, v15.4s, \slane
.endm

// Args: x0=col_ptrs, x1=h_vals, x2=count (positive), x3=acc (*mut f32), x4=groups (even, >0).
// Tiles 16 active columns at a time (27.6 KB in L1D at D=3072), keeping 64 output accumulators
// (v16..v31) live in registers across the entire 16-column tile (16x fewer acc ldp/stp ops!).
// Exact 0-ULP addition order: every output receives col 0, col 1, ..., col count-1 in order.
.p2align 5
OXE_FUNC_BEGIN(nemo_q4_sparse_cols_fhm_m1)
OXE_SYM(nemo_q4_sparse_cols_fhm_m1):
    stp d8, d9, [sp, #-64]!
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
    ldr q0, 2f
    movi v1.16b, #0
    movi v2.16b, #15
    lsl x10, x4, #1          // nib base offset = groups * 2
    lsr x11, x4, #1          // num 64-output blocks = groups / 2
1:
    cmp x2, #16
    mov x14, #16
    csel x14, x2, x14, lo    // batch = min(count, 16)
    mov x12, x3              // acc cursor
    mov x13, #0              // scale_off = b * 4
    mov x8, x10              // nib_off = groups * 2 + b * 32
    mov x17, x11             // b_rem = groups / 2
5:
    ldp q16, q17, [x12]
    ldp q18, q19, [x12, #32]
    ldp q20, q21, [x12, #64]
    ldp q22, q23, [x12, #96]
    ldp q24, q25, [x12, #128]
    ldp q26, q27, [x12, #160]
    ldp q28, q29, [x12, #192]
    ldp q30, q31, [x12, #224]
    mov x15, x0              // col_ptrs cursor
    mov x16, x1              // h_vals cursor
    mov x7, x14              // j_rem = batch
6:
    ldr x6, [x15], #8
    ldr s5, [x16], #4
    ldr s12, [x6, x13]
    add x9, x6, x8
    ldp q3, q4, [x9]
    prfm pldl1keep, [x9, #64]
    shll v12.4s, v12.4h, #16
    fmul v12.2s, v12.2s, v5.s[0]
    fcvtn v12.4h, v12.4s
    decode_fmlal32 v3, v12.h[0], v16, v17, v18, v19, v20, v21, v22, v23
    decode_fmlal32 v4, v12.h[1], v24, v25, v26, v27, v28, v29, v30, v31
    subs x7, x7, #1
    b.ne 6b

    stp q16, q17, [x12]
    stp q18, q19, [x12, #32]
    stp q20, q21, [x12, #64]
    stp q22, q23, [x12, #96]
    stp q24, q25, [x12, #128]
    stp q26, q27, [x12, #160]
    stp q28, q29, [x12, #192]
    stp q30, q31, [x12, #224]
    add x12, x12, #256
    add x13, x13, #4
    add x8, x8, #32
    subs x17, x17, #1
    b.ne 5b

    add x0, x0, x14, lsl #3
    add x1, x1, x14, lsl #2
    subs x2, x2, x14
    b.ne 1b
    ldp d14, d15, [sp, #48]
    ldp d12, d13, [sp, #32]
    ldp d10, d11, [sp, #16]
    ldp d8, d9, [sp], #64
    ret
OXE_FUNC_END(nemo_q4_sparse_cols_fhm_m1)

.p2align 5
OXE_FUNC_BEGIN(nemo_q4_sparse_cols_m1)
OXE_SYM(nemo_q4_sparse_cols_m1):
    stp d8, d9, [sp, #-64]!
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
    ldr q0, 2f
    movi v1.16b, #0
    movi v2.16b, #15
    lsl x10, x4, #1
    lsr x11, x4, #1
1:
    ldr x6, [x0], #8
    ldr s5, [x1], #4
    cmp x2, #2
    b.lo 4f
    ldr x7, [x0]
    prfm pldl1strm, [x7]
    prfm pldl1strm, [x7, #192]
    prfm pldl1strm, [x7, #448]
    prfm pldl1strm, [x7, #960]
    prfm pldl1strm, [x7, #1472]
4:
    add x9, x6, x10
    mov x12, x3
    mov x13, x11
5:
    ldr s24, [x6], #4
    ldp q3, q4, [x9], #32
    shll v24.4s, v24.4h, #16
    fmul v24.2s, v24.2s, v5.s[0]

    ldp q16, q17, [x12]
    ldp q18, q19, [x12, #32]
    ldp q20, q21, [x12, #64]
    ldp q22, q23, [x12, #96]
    decode_fmla32 v3, v24.s[0], v16, v17, v18, v19, v20, v21, v22, v23
    stp q16, q17, [x12]
    stp q18, q19, [x12, #32]
    stp q20, q21, [x12, #64]
    stp q22, q23, [x12, #96]

    ldp q16, q17, [x12, #128]
    ldp q18, q19, [x12, #160]
    ldp q20, q21, [x12, #192]
    ldp q22, q23, [x12, #224]
    decode_fmla32 v4, v24.s[1], v16, v17, v18, v19, v20, v21, v22, v23
    stp q16, q17, [x12, #128]
    stp q18, q19, [x12, #160]
    stp q20, q21, [x12, #192]
    stp q22, q23, [x12, #224]

    add x12, x12, #256
    subs x13, x13, #1
    b.ne 5b
    subs x2, x2, #1
    b.ne 1b
    ldp d14, d15, [sp, #48]
    ldp d12, d13, [sp, #32]
    ldp d10, d11, [sp, #16]
    ldp d8, d9, [sp], #64
    ret
OXE_FUNC_END(nemo_q4_sparse_cols_m1)

// Multi-lane (B=4 tokens) column-major sparse Q4_HAD W2 kernels.
// Processes union-active columns in L1D-resident 16-column tiles, decoding each nibble half
// ONCE across all 4 tokens and keeping 4x16 output accumulators live in v16..v31 (16x fewer
// acc ldp/stp ops). Branchless: `fcmeq #0.0` + `bic` zeroes inactive lanes (+0.0 / -0.0)
// with zero branch mispredicts.
//
// Args: x0=col_ptrs, x1=h_vals (*const [f32; 4]), x2=count (>0),
//       x3=accs (*const *mut f32, 4 disjoint rows-float slices), x4=groups (>0).
.macro fhm_b4_lane sh, a0, a1, a2, a3
    fmlal  \a0\().4s, v8.4h, \sh
    fmlal2 \a1\().4s, v8.4h, \sh
    fmlal  \a2\().4s, v9.4h, \sh
    fmlal2 \a3\().4s, v9.4h, \sh
.endm

.macro f32_b4_lane slane, a0, a1, a2, a3
    fmla \a0\().4s, v13.4s, \slane
    fmla \a1\().4s, v14.4s, \slane
    fmla \a2\().4s, v15.4s, \slane
    fmla \a3\().4s, v4.4s,  \slane
.endm

.macro load_b4_accs
    ldp q16, q17, [x19]
    ldp q18, q19, [x19, #32]
    ldp q20, q21, [x20]
    ldp q22, q23, [x20, #32]
    ldp q24, q25, [x21]
    ldp q26, q27, [x21, #32]
    ldp q28, q29, [x22]
    ldp q30, q31, [x22, #32]
.endm

.macro store_b4_accs
    stp q16, q17, [x19], #64
    stp q18, q19, [x19, #-32]
    stp q20, q21, [x20], #64
    stp q22, q23, [x20, #-32]
    stp q24, q25, [x21], #64
    stp q26, q27, [x21, #-32]
    stp q28, q29, [x22], #64
    stp q30, q31, [x22, #-32]
.endm

.macro unpack_half_f16 is_hi
.if \is_hi == 0
    and v6.16b, v3.16b, v2.16b
.else
    ushr v6.16b, v3.16b, #4
.endif
    tbl v6.16b, {v0.16b}, v6.16b
    zip1 v8.16b, v1.16b, v6.16b
    zip2 v9.16b, v1.16b, v6.16b
.endm

.macro body_fhm_b4 is_hi
    load_b4_accs
    mov x11, x0
    mov x12, x1
    mov x7, x10
60:
    ldr x6, [x11], #8
    ldr q5, [x12], #16
    ldrh w16, [x6, x8]
    ldr q3, [x6, x5]
.if \is_hi == 0
    add x13, x6, x5
    prfm pldl1strm, [x13, #1024]
.endif
    lsl w16, w16, #16
    fmov s12, w16
    fmul v12.4s, v5.4s, v12.s[0]
    fcmeq v10.4s, v5.4s, #0.0
    bic v12.16b, v12.16b, v10.16b
    fcvtn v12.4h, v12.4s
    unpack_half_f16 \is_hi
    fhm_b4_lane v12.h[0], v16, v17, v18, v19
    fhm_b4_lane v12.h[1], v20, v21, v22, v23
    fhm_b4_lane v12.h[2], v24, v25, v26, v27
    fhm_b4_lane v12.h[3], v28, v29, v30, v31
    subs x7, x7, #1
    b.ne 60b
    store_b4_accs
.endm

.p2align 5
OXE_FUNC_BEGIN(nemo_q4_sparse_cols_fhm_b4)
OXE_SYM(nemo_q4_sparse_cols_fhm_b4):
    stp d8, d9, [sp, #-96]!
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
    stp x19, x20, [sp, #64]
    stp x21, x22, [sp, #80]
    ldr q0, 2f
    movi v1.16b, #0
    movi v2.16b, #15
    lsl x9, x4, #1           // nib base offset = groups * 2
1:
    cmp x2, #16
    mov x10, #16
    csel x10, x2, x10, lo    // batch = min(count, 16)
    ldp x19, x20, [x3]
    ldp x21, x22, [x3, #16]
    mov x8, #0               // scale_off = b * 2
    mov x5, x9               // nib_off = groups * 2 + b * 16
    mov x17, x4              // b_rem = groups
5:
    body_fhm_b4 0
    body_fhm_b4 1
    add x8, x8, #2
    add x5, x5, #16
    subs x17, x17, #1
    b.ne 5b

    add x0, x0, x10, lsl #3
    add x1, x1, x10, lsl #4
    subs x2, x2, x10
    b.ne 1b
    ldp x21, x22, [sp, #80]
    ldp x19, x20, [sp, #64]
    ldp d14, d15, [sp, #48]
    ldp d12, d13, [sp, #32]
    ldp d10, d11, [sp, #16]
    ldp d8, d9, [sp], #96
    ret
OXE_FUNC_END(nemo_q4_sparse_cols_fhm_b4)

.macro body_f32_b4 is_hi
    load_b4_accs
    mov x11, x0
    mov x12, x1
    mov x7, x10
70:
    ldr x6, [x11], #8
    ldr q5, [x12], #16
    ldrh w16, [x6, x8]
    ldr q3, [x6, x5]
    lsl w16, w16, #16
    fmov s12, w16
    fmul v12.4s, v5.4s, v12.s[0]
    fcmeq v10.4s, v5.4s, #0.0
    bic v12.16b, v12.16b, v10.16b
    unpack_half_f16 \is_hi
    fcvtl  v13.4s, v8.4h
    fcvtl2 v14.4s, v8.8h
    fcvtl  v15.4s, v9.4h
    fcvtl2 v4.4s,  v9.8h
    f32_b4_lane v12.s[0], v16, v17, v18, v19
    f32_b4_lane v12.s[1], v20, v21, v22, v23
    f32_b4_lane v12.s[2], v24, v25, v26, v27
    f32_b4_lane v12.s[3], v28, v29, v30, v31
    subs x7, x7, #1
    b.ne 70b
    store_b4_accs
.endm

.p2align 5
OXE_FUNC_BEGIN(nemo_q4_sparse_cols_f32_b4)
OXE_SYM(nemo_q4_sparse_cols_f32_b4):
    stp d8, d9, [sp, #-96]!
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
    stp x19, x20, [sp, #64]
    stp x21, x22, [sp, #80]
    ldr q0, 2f
    movi v1.16b, #0
    movi v2.16b, #15
    lsl x9, x4, #1
1:
    cmp x2, #16
    mov x10, #16
    csel x10, x2, x10, lo
    ldp x19, x20, [x3]
    ldp x21, x22, [x3, #16]
    mov x8, #0
    mov x5, x9
    mov x17, x4
5:
    body_f32_b4 0
    body_f32_b4 1
    add x8, x8, #2
    add x5, x5, #16
    subs x17, x17, #1
    b.ne 5b

    add x0, x0, x10, lsl #3
    add x1, x1, x10, lsl #4
    subs x2, x2, x10
    b.ne 1b
    ldp x21, x22, [sp, #80]
    ldp x19, x20, [sp, #64]
    ldp d14, d15, [sp, #48]
    ldp d12, d13, [sp, #32]
    ldp d10, d11, [sp, #16]
    ldp d8, d9, [sp], #96
    ret
OXE_FUNC_END(nemo_q4_sparse_cols_f32_b4)

.p2align 4
2:  .byte 0xc8,0xc7,0xc6,0xc5,0xc4,0xc2,0xc0,0xbc,0x00,0x3c,0x40,0x42,0x44,0x45,0x46,0x47
OXE_STACK_NOTE
