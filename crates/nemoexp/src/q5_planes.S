#include "../../kernels-sys/csrc/oxe_asm_macros.h"
// Progressive 4+1 Q5Had exact 0-ULP screen kernels (4 output rows per 72-byte hi tile).
//
// Decomposition of signed 5-bit q in [-15, 15]:
//   u  = (q + 16) >> 1   in [0, 15]   (4-bit unsigned nibble, same layout as q4.S!)
//   b0 = (q + 16) & 1    in {0, 1}    (1-bit residual, row-major 4 B/block = 6x64 B/row at D=3072)
//   q  = 2 * u - 16 + b0              (exact identity)
//
// Weight savings: 453.0 MB hi + 100.6 MB b0 = 553.6 MB total (ZERO extra weight bytes!).
// High-plane unpack is just `and #15` + `ushr #4` (8 ops, vs 23 ops for 3-bit planes),
// matching q4.S throughput while skipping 100.6 MB of b0 with L2 bound ~0.0806!
//
// Act41 layout (40 bytes, repr(C)):
//   [0..32)  i8 x[32]
//   [32..36) f32 half_scale (0.5 * x.scale)
//   [36..40) i32 bias       (-31 * sum(x))
.text
.arch armv8.2-a+dotprod

// M=1 high-plane scan over `tiles` consecutive 4-row tiles.
// Zero callee-saved registers, zero stack usage!
// Args: x0=hi_tiles, x1=act41, x2=k (positive), x3=out_mid (*mut f32, 4*tiles), x4=tiles (>0).
.p2align 5
OXE_FUNC_BEGIN(nemo_q5_41_hi_m1_tiles)
OXE_SYM(nemo_q5_41_hi_m1_tiles):
    movi v0.16b, #15
2:
    mov x5, x1
    mov x6, x2
    movi v1.4s, #0
1:
    ldr d3, [x0], #8
    ldp q16, q17, [x0], #32
    ldp q18, q19, [x0], #32
    ldp q4, q5, [x5], #32
    ld1r {v28.4s}, [x5], #4  // half_scale
    ld1r {v24.4s}, [x5], #4  // bias = -31 * sum(x)
    fcvtl v3.4s, v3.4h
    movi v25.4s, #0
    and v20.16b, v16.16b, v0.16b
    ushr v16.16b, v16.16b, #4
    sdot v25.4s, v20.16b, v4.4b[0]
    sdot v25.4s, v16.16b, v5.4b[0]
    fmul v28.4s, v3.4s, v28.4s
    and v21.16b, v17.16b, v0.16b
    ushr v17.16b, v17.16b, #4
    sdot v25.4s, v21.16b, v4.4b[1]
    sdot v25.4s, v17.16b, v5.4b[1]
    and v22.16b, v18.16b, v0.16b
    ushr v18.16b, v18.16b, #4
    sdot v25.4s, v22.16b, v4.4b[2]
    sdot v25.4s, v18.16b, v5.4b[2]
    and v23.16b, v19.16b, v0.16b
    ushr v19.16b, v19.16b, #4
    sdot v25.4s, v23.16b, v4.4b[3]
    sdot v25.4s, v19.16b, v5.4b[3]
    // mid_j = (4 * dot_u - 31 * sum(x)) * (d * 0.5 * x.scale)
    shl v25.4s, v25.4s, #2
    add v24.4s, v24.4s, v25.4s
    scvtf v24.4s, v24.4s
    fmul v24.4s, v24.4s, v28.4s
    fadd v1.4s, v1.4s, v24.4s
    subs x6, x6, #1
    b.ne 1b
    str q1, [x3], #16
    subs x4, x4, #1
    b.ne 2b
    ret
OXE_FUNC_END(nemo_q5_41_hi_m1_tiles)

// Exact 4-row tile evaluation (reads hi 72 B/blk + b0[4] 16 B/blk), 0-ULP identical to q5::scalar.
// Args: x0=hi_tiles, x1=b0_rows (4*k*4 B row-major), x2=x_blocks (k*36 B), x3=k, x4=out4.
.p2align 5
OXE_FUNC_BEGIN(nemo_q5_41_exact_tile_m1)
OXE_SYM(nemo_q5_41_exact_tile_m1):
    stp d8, d9, [sp, #-64]!
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
    movi v8.16b, #1
    movi v9.16b, #2
    movi v10.16b, #4
    movi v11.16b, #8
    movi v12.16b, #16
    movi v13.16b, #32
    movi v14.16b, #64
    movi v15.16b, #15
    movi v0.4s, #0
    lsl x6, x3, #2          // b0 row stride = k * 4
    add x7, x6, x6
    add x9, x7, x6
1:
    ldr d3, [x0], #8
    ldp q16, q17, [x0], #32
    ldp q18, q19, [x0], #32
    fcvtl v3.4s, v3.4h

    ldr s27, [x1]
    ldr s25, [x1, x6]
    ldr s26, [x1, x7]
    ldr s31, [x1, x9]
    add x1, x1, #4
    ins v27.s[1], v25.s[0]
    ins v27.s[2], v26.s[0]
    ins v27.s[3], v31.s[0]

    ldp q4, q5, [x2]
    ldr s31, [x2, #32]
    add x2, x2, #36
    fmul v3.4s, v3.4s, v31.s[0]

    // -16 * sum(x) computed from q4, q5 via saddlv? Faster: accumulate u-8 directly!
    movi v24.16b, #8
    and v20.16b, v16.16b, v15.16b
    ushr v16.16b, v16.16b, #4
    sub v20.16b, v20.16b, v24.16b
    sub v16.16b, v16.16b, v24.16b
    and v21.16b, v17.16b, v15.16b
    ushr v17.16b, v17.16b, #4
    sub v21.16b, v21.16b, v24.16b
    sub v17.16b, v17.16b, v24.16b
    and v22.16b, v18.16b, v15.16b
    ushr v18.16b, v18.16b, #4
    sub v22.16b, v22.16b, v24.16b
    sub v18.16b, v18.16b, v24.16b
    and v23.16b, v19.16b, v15.16b
    ushr v19.16b, v19.16b, #4
    sub v23.16b, v23.16b, v24.16b
    sub v19.16b, v19.16b, v24.16b

    movi v25.4s, #0
    sdot v25.4s, v20.16b, v4.4b[0]
    sdot v25.4s, v16.16b, v5.4b[0]
    sdot v25.4s, v21.16b, v4.4b[1]
    sdot v25.4s, v17.16b, v5.4b[1]
    sdot v25.4s, v22.16b, v4.4b[2]
    sdot v25.4s, v18.16b, v5.4b[2]
    sdot v25.4s, v23.16b, v4.4b[3]
    sdot v25.4s, v19.16b, v5.4b[3]

    movi v28.16b, #1
    movi v29.4s, #0
    .macro acc_b0 m, xvec, xlane
        cmtst v16.16b, v27.16b, \m\().16b
        and v16.16b, v16.16b, v28.16b
        sdot v29.4s, v16.16b, \xvec\().4b[\xlane]
    .endm
    acc_b0 v8,  v4, 0
    acc_b0 v9,  v4, 1
    acc_b0 v10, v4, 2
    acc_b0 v11, v4, 3
    acc_b0 v12, v5, 0
    acc_b0 v13, v5, 1
    acc_b0 v14, v5, 2
    cmlt v16.16b, v27.16b, #0
    and v16.16b, v16.16b, v28.16b
    sdot v29.4s, v16.16b, v5.4b[3]

    shl v25.4s, v25.4s, #1
    add v25.4s, v25.4s, v29.4s
    scvtf v25.4s, v25.4s
    fmul v25.4s, v25.4s, v3.4s
    fadd v0.4s, v0.4s, v25.4s

    subs x3, x3, #1
    b.ne 1b
    str q0, [x4]
    ldp d14, d15, [sp, #48]
    ldp d12, d13, [sp, #32]
    ldp d10, d11, [sp, #16]
    ldp d8, d9, [sp], #64
    ret
OXE_FUNC_END(nemo_q5_41_exact_tile_m1)

// Exact vectorized multi-token (width = 4 or 8) 4+1 Q5Had projection (0-ULP identical to
// `nemo_q5_4` / `nemo_q5_8` / `q5::scalar`). Unpacks each 4-row tile once for all tokens.
// Args: x0=hi_tiles (k*72 B), x1=b0_rows (4*k*4 B row-major), x2=x_ptrs (*const *const Block),
//       x3=k (>0), x4=dst ([row 0..4][lane 0..width]).
.macro acc_41 ptr, sum
    ldp q25, q26, [\ptr]
    ldr s27, [\ptr, #32]
    add \ptr, \ptr, #36
    fmul v27.4s, v24.4s, v27.s[0]
    movi v30.4s, #0
    sdot v30.4s, v16.16b, v25.4b[0]
    sdot v30.4s, v17.16b, v25.4b[1]
    sdot v30.4s, v18.16b, v25.4b[2]
    sdot v30.4s, v19.16b, v25.4b[3]
    sdot v30.4s, v20.16b, v26.4b[0]
    sdot v30.4s, v21.16b, v26.4b[1]
    sdot v30.4s, v22.16b, v26.4b[2]
    sdot v30.4s, v23.16b, v26.4b[3]
    scvtf v30.4s, v30.4s
    fmul v30.4s, v30.4s, v27.4s
    fadd \sum\().4s, \sum\().4s, v30.4s
.endm

.macro unpack_41_pair qlo, qhi, mlo, mhi
    ushr \qhi\().16b, \qlo\().16b, #4
    and  \qlo\().16b, \qlo\().16b, v15.16b
    shl  \qhi\().16b, \qhi\().16b, #1
    shl  \qlo\().16b, \qlo\().16b, #1
    cmtst v28.16b, v27.16b, \mlo
    sub  \qlo\().16b, \qlo\().16b, v28.16b
    sub  \qlo\().16b, \qlo\().16b, v29.16b
.ifnc \mhi, cmlt0
    cmtst v28.16b, v27.16b, \mhi
.else
    cmlt v28.16b, v27.16b, #0
.endif
    sub  \qhi\().16b, \qhi\().16b, v28.16b
    sub  \qhi\().16b, \qhi\().16b, v29.16b
.endm

.macro tile_41 width
    stp d8, d9, [sp, #-64]!
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
    ldp x6, x7, [x2]
    ldp x8, x9, [x2, #16]
    movi v0.4s, #0
    movi v1.4s, #0
    movi v2.4s, #0
    movi v3.4s, #0
.if \width == 8
    ldp x10, x11, [x2, #32]
    ldp x12, x13, [x2, #48]
    movi v4.4s, #0
    movi v5.4s, #0
    movi v6.4s, #0
    movi v7.4s, #0
.endif
    movi v8.16b, #1
    movi v9.16b, #2
    movi v10.16b, #4
    movi v11.16b, #8
    movi v12.16b, #16
    movi v13.16b, #32
    movi v14.16b, #64
    movi v15.16b, #15
    movi v29.16b, #16
    lsl x5, x3, #2          // b0 row stride = k * 4
    add x14, x5, x5
    add x15, x14, x5
1:
    ldr d24, [x0], #8
    fcvtl v24.4s, v24.4h
    ldp q16, q17, [x0], #32
    ldp q18, q19, [x0], #32
    ldr s27, [x1]
    ldr s25, [x1, x5]
    ldr s26, [x1, x14]
    ldr s31, [x1, x15]
    add x1, x1, #4
    ins v27.s[1], v25.s[0]
    ins v27.s[2], v26.s[0]
    ins v27.s[3], v31.s[0]
    unpack_41_pair v16, v20, v8.16b,  v12.16b
    unpack_41_pair v17, v21, v9.16b,  v13.16b
    unpack_41_pair v18, v22, v10.16b, v14.16b
    unpack_41_pair v19, v23, v11.16b, cmlt0
    acc_41 x6, v0
    acc_41 x7, v1
    acc_41 x8, v2
    acc_41 x9, v3
.if \width == 8
    acc_41 x10, v4
    acc_41 x11, v5
    acc_41 x12, v6
    acc_41 x13, v7
.endif
    subs x3, x3, #1
    b.ne 1b
.if \width == 4
    st4 {v0.4s - v3.4s}, [x4]
.else
.irp lane, 0, 1, 2, 3
    st4 {v0.s - v3.s}[\lane], [x4], #16
    st4 {v4.s - v7.s}[\lane], [x4], #16
.endr
.endif
    ldp d14, d15, [sp, #48]
    ldp d12, d13, [sp, #32]
    ldp d10, d11, [sp, #16]
    ldp d8, d9, [sp], #64
    ret
.endm

.p2align 5
OXE_FUNC_BEGIN(nemo_q5_41_4)
OXE_SYM(nemo_q5_41_4):
    tile_41 4
OXE_FUNC_END(nemo_q5_41_4)

.p2align 5
OXE_FUNC_BEGIN(nemo_q5_41_8)
OXE_SYM(nemo_q5_41_8):
    tile_41 8
OXE_FUNC_END(nemo_q5_41_8)

OXE_STACK_NOTE
