// Bare-metal ARM64 NEON TurboQuant TQ4 (Block-H64 FWHT + 16-level N(0,1) Lloyd-Max).
// Zero x18 references, zero hot-loop stack spills, cross-platform ELF/Mach-O macros.
#include "../../kernels-sys/csrc/oxe_asm_macros.h"

#ifdef __APPLE__
.macro OXE_LOAD_ADDR reg, sym
    adrp \reg, \sym@PAGE
    add \reg, \reg, \sym@PAGEOFF
.endm
.section __TEXT,__const
#else
.macro OXE_LOAD_ADDR reg, sym
    adrp \reg, \sym
    add \reg, \reg, :lo12:\sym
.endm
.section .rodata
#endif

.p2align 4
// Exact 16-level N(0,1) Lloyd-Max centroids split across 4 little-endian byte planes
// (MSE = 0.009501, SNR = 20.222 dB) for single-register NEON tbl lookup.
OXE_SYM(oxe_tq4_centroid_planes):
    // plane 0
    .byte 0xbf, 0xc7, 0x25, 0x2f, 0x3a, 0x5d, 0x44, 0xfb, 0xfb, 0x44, 0x5d, 0x3a, 0x2f, 0x25, 0xc7, 0xbf
    // plane 1
    .byte 0xe2, 0x6a, 0x1c, 0xcc, 0x3d, 0x21, 0xae, 0x79, 0x79, 0xae, 0x21, 0x3d, 0xcc, 0x1c, 0x6a, 0xe2
    // plane 2
    .byte 0x2e, 0x04, 0xcf, 0xa0, 0x71, 0x28, 0xc6, 0x03, 0x03, 0xc6, 0x28, 0x71, 0xa0, 0xcf, 0x04, 0x2e
    // plane 3
    .byte 0xc0, 0xc0, 0xbf, 0xbf, 0xbf, 0xbf, 0xbe, 0xbe, 0x3e, 0x3e, 0x3f, 0x3f, 0x3f, 0x3f, 0x40, 0x40

.p2align 4
// Exact symmetric thresholds for 16-level N(0,1) Lloyd-Max quantization (padded to 32 B).
OXE_SYM(oxe_tq4_thresholds):
    .long 0x3e8435a2, 0x3f05bc40, 0x3f4caf4c, 0x3f8cb566
    .long 0x3fb7f42a, 0x3febf8da, 0x4019a6c3, 0x00000000

.p2align 4
OXE_SYM(oxe_tq4_signs1):
    .long 0x3f800000, 0xbf800000, 0x3f800000, 0xbf800000
OXE_SYM(oxe_tq4_signs2):
    .long 0x3f800000, 0x3f800000, 0xbf800000, 0xbf800000
OXE_SYM(oxe_tq4_bitmasks):
    .long 1, 2, 4, 8

.text

// Butterfly pair on two 4-lane f32 registers, clobbering v24.
.macro TQ4_BF a, b
    fadd v24.4s, \a\().4s, \b\().4s
    fsub \b\().4s, \a\().4s, \b\().4s
    mov \a\().16b, v24.16b
.endm

// Stage 1 (stride 1) and Stage 2 (stride 2) on one 4-lane f32 register.
// Expects v26 = [+1,-1,+1,-1], v27 = [+1,+1,-1,-1]; clobbers v24, v25.
.macro TQ4_ST12 r
    trn1 v24.4s, \r\().4s, \r\().4s
    trn2 v25.4s, \r\().4s, \r\().4s
    fmul v25.4s, v25.4s, v26.4s
    fadd \r\().4s, v24.4s, v25.4s
    trn1 v24.2d, \r\().2d, \r\().2d
    trn2 v25.2d, \r\().2d, \r\().2d
    fmul v25.4s, v25.4s, v27.4s
    fadd \r\().4s, v24.4s, v25.4s
.endm

// Register-resident 6-stage orthonormal FWHT-64 across v0..v7, v16..v23 (16 q regs).
// Clobbers v24..v28 and x9. Zero stack accesses, zero callee-saved regs touched.
.macro TQ4_FWHT64_REGS
    OXE_LOAD_ADDR x9, OXE_SYM(oxe_tq4_signs1)
    ldp q26, q27, [x9]
    // Stages 1 & 2 (strides 1, 2)
.irp r, v0, v1, v2, v3, v4, v5, v6, v7, v16, v17, v18, v19, v20, v21, v22, v23
    TQ4_ST12 \r
.endr
    // Stage 3 (stride 4)
    TQ4_BF v0, v1
    TQ4_BF v2, v3
    TQ4_BF v4, v5
    TQ4_BF v6, v7
    TQ4_BF v16, v17
    TQ4_BF v18, v19
    TQ4_BF v20, v21
    TQ4_BF v22, v23
    // Stage 4 (stride 8)
    TQ4_BF v0, v2
    TQ4_BF v1, v3
    TQ4_BF v4, v6
    TQ4_BF v5, v7
    TQ4_BF v16, v18
    TQ4_BF v17, v19
    TQ4_BF v20, v22
    TQ4_BF v21, v23
    // Stage 5 (stride 16)
    TQ4_BF v0, v4
    TQ4_BF v1, v5
    TQ4_BF v2, v6
    TQ4_BF v3, v7
    TQ4_BF v16, v20
    TQ4_BF v17, v21
    TQ4_BF v18, v22
    TQ4_BF v19, v23
    // Stage 6 (stride 32)
    TQ4_BF v0, v16
    TQ4_BF v1, v17
    TQ4_BF v2, v18
    TQ4_BF v3, v19
    TQ4_BF v4, v20
    TQ4_BF v5, v21
    TQ4_BF v6, v22
    TQ4_BF v7, v23
    // Normalize by 1/8 = 0.125f
    mov w9, #0x3e000000
    dup v28.4s, w9
    fmul v0.4s, v0.4s, v28.4s
    fmul v1.4s, v1.4s, v28.4s
    fmul v2.4s, v2.4s, v28.4s
    fmul v3.4s, v3.4s, v28.4s
    fmul v4.4s, v4.4s, v28.4s
    fmul v5.4s, v5.4s, v28.4s
    fmul v6.4s, v6.4s, v28.4s
    fmul v7.4s, v7.4s, v28.4s
    fmul v16.4s, v16.4s, v28.4s
    fmul v17.4s, v17.4s, v28.4s
    fmul v18.4s, v18.4s, v28.4s
    fmul v19.4s, v19.4s, v28.4s
    fmul v20.4s, v20.4s, v28.4s
    fmul v21.4s, v21.4s, v28.4s
    fmul v22.4s, v22.4s, v28.4s
    fmul v23.4s, v23.4s, v28.4s
.endm

// void oxe_tq4_fwht64_f32(float *x)
.p2align 4
OXE_FUNC_BEGIN(oxe_tq4_fwht64_f32)
OXE_SYM(oxe_tq4_fwht64_f32):
    ldp q0, q1, [x0]
    ldp q2, q3, [x0, #32]
    ldp q4, q5, [x0, #64]
    ldp q6, q7, [x0, #96]
    ldp q16, q17, [x0, #128]
    ldp q18, q19, [x0, #160]
    ldp q20, q21, [x0, #192]
    ldp q22, q23, [x0, #224]
    TQ4_FWHT64_REGS
    stp q0, q1, [x0]
    stp q2, q3, [x0, #32]
    stp q4, q5, [x0, #64]
    stp q6, q7, [x0, #96]
    stp q16, q17, [x0, #128]
    stp q18, q19, [x0, #160]
    stp q20, q21, [x0, #192]
    stp q22, q23, [x0, #224]
    ret
OXE_FUNC_END(oxe_tq4_fwht64_f32)

// XOR sign bits of one 4-lane register using low 4 bits of x2, then shift x2 right by 4.
// Expects v24 = [1, 2, 4, 8], v25 = [0x80000000; 4]; clobbers v26.
.macro TQ4_SIGN4 r
    dup v26.4s, w2
    cmtst v26.4s, v26.4s, v24.4s
    and v26.16b, v26.16b, v25.16b
    eor \r\().16b, \r\().16b, v26.16b
    lsr x2, x2, #4
.endm

// Quantize one 4-lane register to u32 Lloyd-Max codes 0..15 in-place.
// Expects v24 = inv_scale, v29 = [t0..t3], v30 = [t4..t6, 0]; clobbers v25..v28.
.macro TQ4_QUANT4 r
    fmul \r\().4s, \r\().4s, v24.4s
    fabs v25.4s, \r\().4s
    movi v26.4s, #0
.irp k, 0, 1, 2, 3
    dup v28.4s, v29.s[\k]
    fcmge v27.4s, v25.4s, v28.4s
    sub v26.4s, v26.4s, v27.4s
.endr
.irp k, 0, 1, 2
    dup v28.4s, v30.s[\k]
    fcmge v27.4s, v25.4s, v28.4s
    sub v26.4s, v26.4s, v27.4s
.endr
    fcmlt v27.4s, \r\().4s, #0.0
    movi v28.4s, #8
    add v25.4s, v28.4s, v26.4s
    movi v28.4s, #7
    sub v26.4s, v28.4s, v26.4s
    bsl v27.16b, v26.16b, v25.16b
    mov \r\().16b, v27.16b
.endm

// Pack 4 registers of u32 codes into 16 bytes in dst. Clobbers v24, v25.
.macro TQ4_PACK16 dst, r0, r1, r2, r3
    uzp1 v24.8h, \r0\().8h, \r1\().8h
    uzp1 v25.8h, \r2\().8h, \r3\().8h
    uzp1 \dst\().16b, v24.16b, v25.16b
.endm

// void oxe_tq4_pack64_f32(const float *x, uint8_t *dst, uint64_t sign_mask)
// Output layout: [f16 scale (2 B), packed nibbles (32 B)] where byte[j] = code[j] | (code[j+32] << 4).
.p2align 4
OXE_FUNC_BEGIN(oxe_tq4_pack64_f32)
OXE_SYM(oxe_tq4_pack64_f32):
    ldp q0, q1, [x0]
    ldp q2, q3, [x0, #32]
    ldp q4, q5, [x0, #64]
    ldp q6, q7, [x0, #96]
    ldp q16, q17, [x0, #128]
    ldp q18, q19, [x0, #160]
    ldp q20, q21, [x0, #192]
    ldp q22, q23, [x0, #224]
    // Random sign flip from 64-bit mask in x2.
    OXE_LOAD_ADDR x9, OXE_SYM(oxe_tq4_bitmasks)
    ldr q24, [x9]
    mov w9, #0x80000000
    dup v25.4s, w9
.irp r, v0, v1, v2, v3, v4, v5, v6, v7, v16, v17, v18, v19, v20, v21, v22, v23
    TQ4_SIGN4 \r
.endr
    // Orthonormal FWHT-64 in registers.
    TQ4_FWHT64_REGS
    // Exact ordered 4-lane sum-of-squares -> RMS -> f16 scale.
    movi v24.4s, #0
.irp r, v0, v1, v2, v3, v4, v5, v6, v7, v16, v17, v18, v19, v20, v21, v22, v23
    fmul v25.4s, \r\().4s, \r\().4s
    fadd v24.4s, v24.4s, v25.4s
.endr
    faddp v24.4s, v24.4s, v24.4s
    faddp s24, v24.2s
    mov w9, #0x3c800000 // 1.0 / 64.0
    fmov s25, w9
    fmul s24, s24, s25
    fsqrt s24, s24
    fcvt h24, s24
    fmov w3, s24
    and w4, w3, #0x7fff
    cbz w4, 1f
    ubfx w5, w3, #10, #5
    cmp w5, #31
    b.eq 1f
    strh w3, [x1]
    fcvt s24, h24
    fmov s25, #1.0
    fdiv s24, s25, s24
    dup v24.4s, v24.s[0]
    OXE_LOAD_ADDR x9, OXE_SYM(oxe_tq4_thresholds)
    ldp q29, q30, [x9]
.irp r, v0, v1, v2, v3, v4, v5, v6, v7, v16, v17, v18, v19, v20, v21, v22, v23
    TQ4_QUANT4 \r
.endr
    TQ4_PACK16 v28, v0, v1, v2, v3
    TQ4_PACK16 v29, v4, v5, v6, v7
    TQ4_PACK16 v30, v16, v17, v18, v19
    TQ4_PACK16 v31, v20, v21, v22, v23
    sli v28.16b, v30.16b, #4
    sli v29.16b, v31.16b, #4
    add x10, x1, #2
    stp q28, q29, [x10]
    ret
1:
    strh wzr, [x1]
    add x10, x1, #2
    stp xzr, xzr, [x10]
    stp xzr, xzr, [x10, #16]
    ret
OXE_FUNC_END(oxe_tq4_pack64_f32)

// Unpack 16 4-bit codes in \idx into 4 exact f32 vectors v0..v3 using byte planes v28..v31.
// \idx must be v4 (read before being overwritten by zip1). Clobbers v0..v7.
.macro TQ4_LUT16 idx
    tbl v0.16b, {v28.16b}, \idx\().16b
    tbl v1.16b, {v29.16b}, \idx\().16b
    tbl v2.16b, {v30.16b}, \idx\().16b
    tbl v3.16b, {v31.16b}, \idx\().16b
    zip1 v4.16b, v0.16b, v1.16b
    zip2 v5.16b, v0.16b, v1.16b
    zip1 v6.16b, v2.16b, v3.16b
    zip2 v7.16b, v2.16b, v3.16b
    zip1 v0.8h, v4.8h, v6.8h
    zip2 v1.8h, v4.8h, v6.8h
    zip1 v2.8h, v5.8h, v7.8h
    zip2 v3.8h, v5.8h, v7.8h
.endm

// Dot 16 unpacked centroids in v0..v3 against q_rot at [qptr + qoff] into \acc (4-lane).
// Uses non-fused fmul + fadd to match scalar Rust 0-ULP bit-for-bit. Clobbers v0..v7.
.macro TQ4_DOT16 qptr, qoff, acc
    ldp q4, q5, [\qptr, #\qoff]
    ldp q6, q7, [\qptr, #(\qoff + 32)]
    fmul v0.4s, v4.4s, v0.4s
    fadd \acc\().4s, \acc\().4s, v0.4s
    fmul v1.4s, v5.4s, v1.4s
    fadd \acc\().4s, \acc\().4s, v1.4s
    fmul v2.4s, v6.4s, v2.4s
    fadd \acc\().4s, \acc\().4s, v2.4s
    fmul v3.4s, v7.4s, v3.4s
    fadd \acc\().4s, \acc\().4s, v3.4s
.endm

// void oxe_tq4_qk_dots_f32(
//     const float *q_rot,       // x0: n_blocks * 64 floats
//     const uint8_t *k_tq4,     // x1: packed TQ4 keys
//     size_t n_keys,            // x2
//     size_t n_blocks,          // x3
//     size_t key_stride_bytes,  // x4
//     float *out_dots           // x5: n_keys floats
// )
// 2-way unrolled over keys with prfm pldl1keep. Zero x18, zero stack accesses, zero v8..v15.
.p2align 4
OXE_FUNC_BEGIN(oxe_tq4_qk_dots_f32)
OXE_SYM(oxe_tq4_qk_dots_f32):
    cbz x2, 5f
    cbnz x3, 0f
    // n_blocks == 0: write zeros
4:
    str wzr, [x5], #4
    subs x2, x2, #1
    b.ne 4b
5:
    ret
0:
    OXE_LOAD_ADDR x6, OXE_SYM(oxe_tq4_centroid_planes)
    ldp q28, q29, [x6]
    ldp q30, q31, [x6, #32]
    movi v27.16b, #0x0f
    lsl x15, x4, #1 // 2 * key_stride_bytes

    // 2-way unrolled loop
1:
    cmp x2, #2
    b.lo 3f
    add x7, x1, x4
    prfm pldl1keep, [x1, #512]
    prfm pldl1keep, [x7, #512]
    movi d24, #0
    movi d25, #0
    mov x8, x0  // q_rot cursor
    mov x9, x1  // k0 cursor
    mov x10, x7 // k1 cursor
    mov x11, x3 // remaining blocks
2:
    movi v16.4s, #0
    movi v17.4s, #0
    ldrh w12, [x9]
    ldrh w13, [x10]
    add x14, x9, #2
    ldp q20, q21, [x14]
    add x14, x10, #2
    ldp q22, q23, [x14]
    // Chunk 0: low nibbles of bytes 0..16
    and v4.16b, v20.16b, v27.16b
    TQ4_LUT16 v4
    TQ4_DOT16 x8, 0, v16
    and v4.16b, v22.16b, v27.16b
    TQ4_LUT16 v4
    TQ4_DOT16 x8, 0, v17
    // Chunk 1: low nibbles of bytes 16..32
    and v4.16b, v21.16b, v27.16b
    TQ4_LUT16 v4
    TQ4_DOT16 x8, 64, v16
    and v4.16b, v23.16b, v27.16b
    TQ4_LUT16 v4
    TQ4_DOT16 x8, 64, v17
    // Chunk 2: high nibbles of bytes 0..16
    ushr v4.16b, v20.16b, #4
    TQ4_LUT16 v4
    TQ4_DOT16 x8, 128, v16
    ushr v4.16b, v22.16b, #4
    TQ4_LUT16 v4
    TQ4_DOT16 x8, 128, v17
    // Chunk 3: high nibbles of bytes 16..32
    ushr v4.16b, v21.16b, #4
    TQ4_LUT16 v4
    TQ4_DOT16 x8, 192, v16
    ushr v4.16b, v23.16b, #4
    TQ4_LUT16 v4
    TQ4_DOT16 x8, 192, v17
    // Ordered horizontal sum: (a0+a1)+(a2+a3) * scale -> total
    faddp v0.4s, v16.4s, v16.4s
    faddp s0, v0.2s
    fmov s1, w12
    fcvt s1, h1
    fmul s0, s0, s1
    fadd s24, s24, s0
    faddp v2.4s, v17.4s, v17.4s
    faddp s2, v2.2s
    fmov s3, w13
    fcvt s3, h3
    fmul s2, s2, s3
    fadd s25, s25, s2
    add x8, x8, #256
    add x9, x9, #34
    add x10, x10, #34
    subs x11, x11, #1
    b.ne 2b
    stp s24, s25, [x5], #8
    add x1, x1, x15
    sub x2, x2, #2
    b 1b

    // Odd trailing key
3:
    cbz x2, 5f
    movi d24, #0
    mov x8, x0
    mov x9, x1
    mov x11, x3
6:
    movi v16.4s, #0
    ldrh w12, [x9]
    add x14, x9, #2
    ldp q20, q21, [x14]
    and v4.16b, v20.16b, v27.16b
    TQ4_LUT16 v4
    TQ4_DOT16 x8, 0, v16
    and v4.16b, v21.16b, v27.16b
    TQ4_LUT16 v4
    TQ4_DOT16 x8, 64, v16
    ushr v4.16b, v20.16b, #4
    TQ4_LUT16 v4
    TQ4_DOT16 x8, 128, v16
    ushr v4.16b, v21.16b, #4
    TQ4_LUT16 v4
    TQ4_DOT16 x8, 192, v16
    faddp v0.4s, v16.4s, v16.4s
    faddp s0, v0.2s
    fmov s1, w12
    fcvt s1, h1
    fmul s0, s0, s1
    fadd s24, s24, s0
    add x8, x8, #256
    add x9, x9, #34
    subs x11, x11, #1
    b.ne 6b
    str s24, [x5]
    ret
OXE_FUNC_END(oxe_tq4_qk_dots_f32)

// Accumulate 4 weighted f32 vectors v0..v3 * v26 into a0..a3 (non-fused fmul + fadd).
.macro TQ4_ACC4 a0, a1, a2, a3
    fmul v0.4s, v0.4s, v26.4s
    fadd \a0\().4s, \a0\().4s, v0.4s
    fmul v1.4s, v1.4s, v26.4s
    fadd \a1\().4s, \a1\().4s, v1.4s
    fmul v2.4s, v2.4s, v26.4s
    fadd \a2\().4s, \a2\().4s, v2.4s
    fmul v3.4s, v3.4s, v26.4s
    fadd \a3\().4s, \a3\().4s, v3.4s
.endm

// void oxe_tq4_pv_accum_f32(
//     const float *probs,       // x0: n_keys weights
//     const uint8_t *v_tq4,     // x1: packed TQ4 values
//     size_t n_keys,            // x2
//     size_t n_blocks,          // x3
//     size_t val_stride_bytes,  // x4
//     const uint64_t *masks,    // x5: n_blocks sign masks (64 bits per block)
//     float *out_vec            // x6: n_blocks * 64 floats
// )
// Single pass per 64-dim block in rotated space (64 floats resident in v8..v15, v16..v23),
// followed by ONE inverse FWHT-64 + sign-flip per block. Zero hot-loop stack spills.
.p2align 4
OXE_FUNC_BEGIN(oxe_tq4_pv_accum_f32)
OXE_SYM(oxe_tq4_pv_accum_f32):
    cbz x3, 5f
    cbnz x2, 0f
    // n_keys == 0: zero out_vec
    lsl x7, x3, #8
4:
    stp xzr, xzr, [x6], #16
    subs x7, x7, #16
    b.ne 4b
5:
    ret
0:
    // Save callee-saved GPRs and lower 64 bits of v8..v15 once in prologue.
    stp x29, x30, [sp, #-160]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    stp x23, x24, [sp, #48]
    stp x25, x26, [sp, #64]
    stp x27, x28, [sp, #80]
    stp d8, d9, [sp, #96]
    stp d10, d11, [sp, #112]
    stp d12, d13, [sp, #128]
    stp d14, d15, [sp, #144]

    mov x19, x0 // probs cursor
    mov x20, x1 // v_tq4 tile base
    mov x21, x2 // remaining n_keys
    mov x22, x3 // n_blocks
    mov x23, x4 // val_stride_bytes
    mov x24, x5 // sign_masks
    mov x25, x6 // out_vec base

    // Zero running rotated accumulator out_vec[0..n_blocks*64].
    mov x7, x25
    lsl x8, x22, #8
6:
    stp xzr, xzr, [x7], #16
    subs x8, x8, #16
    b.ne 6b

    OXE_LOAD_ADDR x9, OXE_SYM(oxe_tq4_centroid_planes)
    ldp q28, q29, [x9]
    ldp q30, q31, [x9, #32]
    movi v27.16b, #0x0f

    // Tile across keys (TILE = 256 -> ~68 KiB for D=256) so all n_blocks
    // reuse hot L1/L2 cache lines instead of re-streaming DRAM n_blocks times.
    // Preserves 0-ULP identical sequential accumulation order.
7:
    mov x27, #256
    cmp x21, x27
    csel x27, x21, x27, lo
    mov x26, #0  // block index
    mov x28, x25 // out_vec block cursor
    mov x12, x20 // v_tq4 block cursor within tile

1:
    ldp q8, q9, [x28]
    ldp q10, q11, [x28, #32]
    ldp q12, q13, [x28, #64]
    ldp q14, q15, [x28, #96]
    ldp q16, q17, [x28, #128]
    ldp q18, q19, [x28, #160]
    ldp q20, q21, [x28, #192]
    ldp q22, q23, [x28, #224]

    mov x7, x19  // probs cursor for tile
    mov x8, x12  // v_tq4 cursor for current block within tile
    mov x10, x27 // keys in tile
2:
    prfm pldl1keep, [x8, #512]
    ldr s26, [x7], #4
    ldrh w9, [x8]
    add x11, x8, #2
    ldp q24, q25, [x11]
    fmov s0, w9
    fcvt s0, h0
    fmul s26, s26, s0
    dup v26.4s, v26.s[0]
    and v4.16b, v24.16b, v27.16b
    TQ4_LUT16 v4
    TQ4_ACC4 v8, v9, v10, v11
    and v4.16b, v25.16b, v27.16b
    TQ4_LUT16 v4
    TQ4_ACC4 v12, v13, v14, v15
    ushr v4.16b, v24.16b, #4
    TQ4_LUT16 v4
    TQ4_ACC4 v16, v17, v18, v19
    ushr v4.16b, v25.16b, #4
    TQ4_LUT16 v4
    TQ4_ACC4 v20, v21, v22, v23
    add x8, x8, x23
    subs x10, x10, #1
    b.ne 2b

    stp q8, q9, [x28]
    stp q10, q11, [x28, #32]
    stp q12, q13, [x28, #64]
    stp q14, q15, [x28, #96]
    stp q16, q17, [x28, #128]
    stp q18, q19, [x28, #160]
    stp q20, q21, [x28, #192]
    stp q22, q23, [x28, #224]

    add x12, x12, #34
    add x28, x28, #256
    add x26, x26, #1
    cmp x26, x22
    b.ne 1b

    add x19, x19, x27, lsl #2
    madd x20, x27, x23, x20
    subs x21, x21, x27
    b.ne 7b

    // ONE inverse FWHT-64 + sign-flip per block after summing all keys in rotated space.
    mov x26, #0
    mov x28, x25
8:
    mov x0, x28
    bl OXE_SYM(oxe_tq4_fwht64_f32)

    ldr x2, [x24, x26, lsl #3]
    OXE_LOAD_ADDR x9, OXE_SYM(oxe_tq4_bitmasks)
    ldr q24, [x9]
    mov w9, #0x80000000
    dup v25.4s, w9
    ldp q0, q1, [x28]
    ldp q2, q3, [x28, #32]
    ldp q4, q5, [x28, #64]
    ldp q6, q7, [x28, #96]
    ldp q16, q17, [x28, #128]
    ldp q18, q19, [x28, #160]
    ldp q20, q21, [x28, #192]
    ldp q22, q23, [x28, #224]
.irp r, v0, v1, v2, v3, v4, v5, v6, v7, v16, v17, v18, v19, v20, v21, v22, v23
    TQ4_SIGN4 \r
.endr
    stp q0, q1, [x28]
    stp q2, q3, [x28, #32]
    stp q4, q5, [x28, #64]
    stp q6, q7, [x28, #96]
    stp q16, q17, [x28, #128]
    stp q18, q19, [x28, #160]
    stp q20, q21, [x28, #192]
    stp q22, q23, [x28, #224]

    add x28, x28, #256
    add x26, x26, #1
    cmp x26, x22
    b.ne 8b

    ldp d14, d15, [sp, #144]
    ldp d12, d13, [sp, #128]
    ldp d10, d11, [sp, #112]
    ldp d8, d9, [sp, #96]
    ldp x27, x28, [sp, #80]
    ldp x25, x26, [sp, #64]
    ldp x23, x24, [sp, #48]
    ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #160
    ret
OXE_FUNC_END(oxe_tq4_pv_accum_f32)

OXE_STACK_NOTE
