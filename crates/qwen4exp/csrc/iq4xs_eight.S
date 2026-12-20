#include "../../kernels-sys/csrc/oxe_asm_macros.h"
// Raw IQ4_XS ARMv8.6 i8mm (SMMLA) verify & prefill kernels.
// Compiled only on +i8mm targets (Linux Snapdragon X & Apple M2+).
// Apple M1 (dotprod-only) uses iq4xs_decode.S and iq4xs_four.S.
// Every hot loop uses zero stack references and zero x18 references.
.text
.p2align 4
.Liq4xs_sc:
    .byte 4,4,5,5,6,6,7,7, 12,12,13,13,14,14,15,15
    .byte 2,2,2,2,3,3,3,3, 10,10,10,10,11,11,11,11
    .byte 0,-4,0,-4,0,-4,0,-4, 0,-4,0,-4,0,-4,0,-4
    .byte 4,2,0,-2,4,2,0,-2, 4,2,0,-2,4,2,0,-2

// -----------------------------------------------------------------------------
// Activation packers: transpose raw block_q8_K (292B: f32 d + i8 qs[256] + i16 bsums[16])
// into sequential 16B SMMLA pair layout for zero-zip inner loops.
// -----------------------------------------------------------------------------

// oxe_iq4xs_pack_x2(y0, y1, nb, xc, xd)
// xc: [nb][8 sub-blocks][4 steps][16B] (512B/block), xd: [nb][2 f32] (8B/block)
.p2align 5
#ifndef __APPLE__
.hidden oxe_iq4xs_pack_x2
#endif
OXE_FUNC_BEGIN(oxe_iq4xs_pack_x2)
OXE_SYM(oxe_iq4xs_pack_x2):
1:
    ldr s0, [x0], #4
    ldr s1, [x1], #4
    ins v0.s[1], v1.s[0]
    str d0, [x4], #8
    .rept 8
        ldp q0, q1, [x0], #32
        ldp q2, q3, [x1], #32
        zip1 v4.2d, v0.2d, v2.2d
        zip2 v5.2d, v0.2d, v2.2d
        zip1 v6.2d, v1.2d, v3.2d
        zip2 v7.2d, v1.2d, v3.2d
        stp q4, q5, [x3], #32
        stp q6, q7, [x3], #32
    .endr
    add x0, x0, #32
    add x1, x1, #32
    subs x2, x2, #1
    b.ne 1b
    ret
OXE_FUNC_END(oxe_iq4xs_pack_x2)

// oxe_iq4xs_pack_x4(vy[4], nb, xc, xd)
// xc: [nb][8 sub-blocks][4 steps][2 pairs][16B] (1024B/block), xd: [nb][4 f32] (16B/block)
.p2align 5
#ifndef __APPLE__
.hidden oxe_iq4xs_pack_x4
#endif
OXE_FUNC_BEGIN(oxe_iq4xs_pack_x4)
OXE_SYM(oxe_iq4xs_pack_x4):
    ldp x4, x5, [x0]
    ldp x6, x7, [x0, #16]
1:
    ld1 {v0.s}[0], [x4], #4
    ld1 {v0.s}[1], [x5], #4
    ld1 {v0.s}[2], [x6], #4
    ld1 {v0.s}[3], [x7], #4
    str q0, [x3], #16
    .rept 8
        ldp q0, q1, [x4], #32
        ldp q2, q3, [x5], #32
        ldp q4, q5, [x6], #32
        ldp q6, q7, [x7], #32
        zip1 v16.2d, v0.2d, v2.2d
        zip2 v17.2d, v0.2d, v2.2d
        zip1 v18.2d, v1.2d, v3.2d
        zip2 v19.2d, v1.2d, v3.2d
        zip1 v20.2d, v4.2d, v6.2d
        zip2 v21.2d, v4.2d, v6.2d
        zip1 v22.2d, v5.2d, v7.2d
        zip2 v23.2d, v5.2d, v7.2d
        stp q16, q20, [x2], #32
        stp q17, q21, [x2], #32
        stp q18, q22, [x2], #32
        stp q19, q23, [x2], #32
    .endr
    add x4, x4, #32
    add x5, x5, #32
    add x6, x6, #32
    add x7, x7, #32
    subs x1, x1, #1
    b.ne 1b
    ret
OXE_FUNC_END(oxe_iq4xs_pack_x4)

// -----------------------------------------------------------------------------
// Shared IQ4_XS unpack helpers
// -----------------------------------------------------------------------------
.macro unpack_sc_2r out0, out1
    tbl v24.16b, {v16.16b}, v8.16b
    tbl v25.16b, {v16.16b}, v9.16b
    ushl v24.16b, v24.16b, v10.16b
    ushl v25.16b, v25.16b, v11.16b
    movi v26.16b, #48
    and v24.16b, v24.16b, v30.16b
    and v25.16b, v25.16b, v26.16b
    orr v24.16b, v24.16b, v25.16b
    movi v26.16b, #32
    sub v24.16b, v24.16b, v26.16b
    ext v25.16b, v24.16b, v24.16b, #8
    zip1 v24.16b, v24.16b, v25.16b
    sshll \out0\().8h, v24.8b, #0
    sshll2 \out1\().8h, v24.16b, #0
.endm

.macro unpack_wp pa, pb, o0, o1, o2, o3
    ldr q24, [\pa], #16
    ldr q25, [\pb], #16
    zip1 v26.2d, v24.2d, v25.2d
    zip2 v27.2d, v24.2d, v25.2d
    and \o0\().16b, v26.16b, v30.16b
    and \o1\().16b, v27.16b, v30.16b
    ushr \o2\().16b, v26.16b, #4
    ushr \o3\().16b, v27.16b, #4
    tbl \o0\().16b, {v31.16b}, \o0\().16b
    tbl \o1\().16b, {v31.16b}, \o1\().16b
    tbl \o2\().16b, {v31.16b}, \o2\().16b
    tbl \o3\().16b, {v31.16b}, \o3\().16b
.endm

.macro sc_dup dst, src, lane
.if \lane == 0
    sshll v24.4s, \src\().4h, #0
    dup \dst\().2d, v24.d[0]
.elseif \lane == 1
    sshll v24.4s, \src\().4h, #0
    dup \dst\().2d, v24.d[1]
.elseif \lane == 2
    sshll2 v24.4s, \src\().8h, #0
    dup \dst\().2d, v24.d[0]
.else
    sshll2 v24.4s, \src\().8h, #0
    dup \dst\().2d, v24.d[1]
.endif
.endm

.macro save_d8_15
    stp d8, d9, [sp, #-64]!
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
.endm

.macro restore_d8_15
    ldp d14, d15, [sp, #48]
    ldp d12, d13, [sp, #32]
    ldp d10, d11, [sp, #16]
    ldp d8, d9, [sp], #64
.endm

// Load 2-row header into v16, save fp16 d0,d1 into bits [shift..shift+31] of dreg, unpack scales to out0/out1
.macro load_hdr_2r pa, pb, dreg, tmp, shift, out0, out1
    ldr d16, [\pa], #8
    ld1 {v16.d}[1], [\pb], #8
.if \shift == 0
    fmov \dreg, d16
    mov \tmp, v16.d[1]
    bfi \dreg, \tmp, #16, #16
.else
    fmov \tmp, d16
    bfi \dreg, \tmp, #32, #16
    mov \tmp, v16.d[1]
    bfi \dreg, \tmp, #48, #16
.endif
    unpack_sc_2r \out0, \out1
.endm

// Load 2-row header and pack 16 signed int8 scales into GPR pair (glo, ghi).
// Clobbers v16..v19, v24..v26, v28. Uses v30=#15 and x14=&.Liq4xs_sc.
.macro load_hdr_2r_gpr pa, pb, dreg, glo, ghi, tmp
    ldp q16, q17, [x14]
    ldp q18, q19, [x14, #32]
    ldr d28, [\pa], #8
    ld1 {v28.d}[1], [\pb], #8
    fmov \dreg, d28
    mov \tmp, v28.d[1]
    bfi \dreg, \tmp, #16, #16
    tbl v24.16b, {v28.16b}, v16.16b
    tbl v25.16b, {v28.16b}, v17.16b
    ushl v24.16b, v24.16b, v18.16b
    ushl v25.16b, v25.16b, v19.16b
    movi v28.16b, #48
    and v24.16b, v24.16b, v30.16b
    and v25.16b, v25.16b, v28.16b
    orr v24.16b, v24.16b, v25.16b
    movi v28.16b, #32
    sub v24.16b, v24.16b, v28.16b
    ext v25.16b, v24.16b, v24.16b, #8
    zip1 v24.16b, v24.16b, v25.16b
    fmov \glo, d24
    mov \ghi, v24.d[1]
.endm

// -----------------------------------------------------------------------------
// 1. oxe_iq4xs_two(r0, r1, r2, r3, xc, xd, nb, lut, out0, out1)
//    4 rows x 2 tokens on packed xc (512B/block).
// -----------------------------------------------------------------------------
.macro sub4x2 src01, src23, lane, op
    ldp q16, q17, [x4], #32
    ldp q18, q19, [x4], #32
    unpack_wp x0, x1, v24, v25, v26, v27
    movi v20.4s, #0
    smmla v20.4s, v16.16b, v24.16b
    smmla v20.4s, v17.16b, v25.16b
    smmla v20.4s, v18.16b, v26.16b
    smmla v20.4s, v19.16b, v27.16b
    unpack_wp x2, x3, v24, v25, v26, v27
    movi v21.4s, #0
    smmla v21.4s, v16.16b, v24.16b
    smmla v21.4s, v17.16b, v25.16b
    smmla v21.4s, v18.16b, v26.16b
    smmla v21.4s, v19.16b, v27.16b
    sc_dup v22, \src01, \lane
    sc_dup v23, \src23, \lane
    \op v2.4s, v20.4s, v22.4s
    \op v3.4s, v21.4s, v23.4s
.endm

.p2align 5
#ifndef __APPLE__
.hidden oxe_iq4xs_two
#endif
OXE_FUNC_BEGIN(oxe_iq4xs_two)
OXE_SYM(oxe_iq4xs_two):
    ldp x8, x9, [sp]
    save_d8_15
    adr x10, .Liq4xs_sc
    ldp q8, q9, [x10]
    ldp q10, q11, [x10, #32]
    ldr q31, [x7]
    movi v30.16b, #15
    movi v0.4s, #0
    movi v1.4s, #0
1:
    prfm pldl1keep, [x0, #408]
    prfm pldl1keep, [x1, #408]
    prfm pldl1keep, [x2, #408]
    prfm pldl1keep, [x3, #408]
    load_hdr_2r x0, x1, x11, x12, 0, v12, v13
    load_hdr_2r x2, x3, x11, x12, 32, v14, v15
    sub4x2 v12, v14, 0, mul
    sub4x2 v12, v14, 1, mla
    sub4x2 v12, v14, 2, mla
    sub4x2 v12, v14, 3, mla
    sub4x2 v13, v15, 0, mla
    sub4x2 v13, v15, 1, mla
    sub4x2 v13, v15, 2, mla
    sub4x2 v13, v15, 3, mla
    ldr d20, [x5], #8
    fmov d28, x11
    fcvtl v28.4s, v28.4h
    dup v29.2d, v28.d[1]
    dup v28.2d, v28.d[0]
    zip1 v20.4s, v20.4s, v20.4s
    scvtf v2.4s, v2.4s
    scvtf v3.4s, v3.4s
    fmul v24.4s, v20.4s, v28.4s
    fmul v25.4s, v20.4s, v29.4s
    fmla v0.4s, v2.4s, v24.4s
    fmla v1.4s, v3.4s, v25.4s
    subs x6, x6, #1
    b.ne 1b
    uzp1 v16.2d, v0.2d, v1.2d
    uzp2 v17.2d, v0.2d, v1.2d
    str q16, [x8]
    str q17, [x9]
    restore_d8_15
    ret
OXE_FUNC_END(oxe_iq4xs_two)

// -----------------------------------------------------------------------------
// 2. oxe_iq4xs_four_i8mm(r0, r1, r2, r3, xc, xd, nb, lut, [sp]=s[4])
//    4 rows x 4 tokens on packed xc (1024B/block). Also serves nl == 3 using
//    a caller-provided sink pointer for slot 3.
// -----------------------------------------------------------------------------
.macro sub4x4 src01, src23, lane, op
    ldp q16, q17, [x4], #32
    ldp q18, q19, [x4], #32
    ldp q20, q21, [x4], #32
    ldp q22, q23, [x4], #32
    unpack_wp x0, x1, v24, v25, v26, v27
    movi v28.4s, #0
    movi v29.4s, #0
    smmla v28.4s, v16.16b, v24.16b
    smmla v29.4s, v17.16b, v24.16b
    smmla v28.4s, v18.16b, v25.16b
    smmla v29.4s, v19.16b, v25.16b
    smmla v28.4s, v20.16b, v26.16b
    smmla v29.4s, v21.16b, v26.16b
    smmla v28.4s, v22.16b, v27.16b
    smmla v29.4s, v23.16b, v27.16b
    sc_dup v24, \src01, \lane
    \op v4.4s, v28.4s, v24.4s
    \op v5.4s, v29.4s, v24.4s
    unpack_wp x2, x3, v24, v25, v26, v27
    movi v28.4s, #0
    movi v29.4s, #0
    smmla v28.4s, v16.16b, v24.16b
    smmla v29.4s, v17.16b, v24.16b
    smmla v28.4s, v18.16b, v25.16b
    smmla v29.4s, v19.16b, v25.16b
    smmla v28.4s, v20.16b, v26.16b
    smmla v29.4s, v21.16b, v26.16b
    smmla v28.4s, v22.16b, v27.16b
    smmla v29.4s, v23.16b, v27.16b
    sc_dup v24, \src23, \lane
    \op v6.4s, v28.4s, v24.4s
    \op v7.4s, v29.4s, v24.4s
.endm

.p2align 5
#ifndef __APPLE__
.hidden oxe_iq4xs_four_i8mm
#endif
OXE_FUNC_BEGIN(oxe_iq4xs_four_i8mm)
OXE_SYM(oxe_iq4xs_four_i8mm):
    ldr x8, [sp]
    save_d8_15
    adr x9, .Liq4xs_sc
    ldp q8, q9, [x9]
    ldp q10, q11, [x9, #32]
    ldr q31, [x7]
    movi v30.16b, #15
    movi v0.4s, #0
    movi v1.4s, #0
    movi v2.4s, #0
    movi v3.4s, #0
1:
    prfm pldl1keep, [x0, #408]
    prfm pldl1keep, [x1, #408]
    prfm pldl1keep, [x2, #408]
    prfm pldl1keep, [x3, #408]
    load_hdr_2r x0, x1, x11, x12, 0, v12, v13
    load_hdr_2r x2, x3, x11, x12, 32, v14, v15
    sub4x4 v12, v14, 0, mul
    sub4x4 v12, v14, 1, mla
    sub4x4 v12, v14, 2, mla
    sub4x4 v12, v14, 3, mla
    sub4x4 v13, v15, 0, mla
    sub4x4 v13, v15, 1, mla
    sub4x4 v13, v15, 2, mla
    sub4x4 v13, v15, 3, mla
    ldr q24, [x5], #16
    fmov d28, x11
    fcvtl v28.4s, v28.4h
    dup v29.2d, v28.d[1]
    dup v28.2d, v28.d[0]
    zip1 v20.4s, v24.4s, v24.4s
    zip2 v21.4s, v24.4s, v24.4s
    scvtf v4.4s, v4.4s
    scvtf v5.4s, v5.4s
    scvtf v6.4s, v6.4s
    scvtf v7.4s, v7.4s
    fmul v24.4s, v20.4s, v28.4s
    fmul v25.4s, v21.4s, v28.4s
    fmul v26.4s, v20.4s, v29.4s
    fmul v27.4s, v21.4s, v29.4s
    fmla v0.4s, v4.4s, v24.4s
    fmla v1.4s, v5.4s, v25.4s
    fmla v2.4s, v6.4s, v26.4s
    fmla v3.4s, v7.4s, v27.4s
    subs x6, x6, #1
    b.ne 1b
    ldp x9, x10, [x8]
    ldp x11, x12, [x8, #16]
    uzp1 v16.2d, v0.2d, v2.2d
    uzp2 v17.2d, v0.2d, v2.2d
    uzp1 v18.2d, v1.2d, v3.2d
    uzp2 v19.2d, v1.2d, v3.2d
    str q16, [x9]
    str q17, [x10]
    str q18, [x11]
    str q19, [x12]
    restore_d8_15
    ret
OXE_FUNC_END(oxe_iq4xs_four_i8mm)

// -----------------------------------------------------------------------------
// 4. oxe_iq4xs_six(r0, r1, xc, xd, nb, lut, out[12])
//    2 rows x 6 tokens reading first 3 pairs of pf_expert_pack_x8's xc layout.
// -----------------------------------------------------------------------------
.macro step2x6 w
    ldp q16, q17, [x2]
    ldr q18, [x2, #32]
    add x2, x2, #64
    smmla v20.4s, v16.16b, \w
    smmla v21.4s, v17.16b, \w
    smmla v22.4s, v18.16b, \w
.endm
.macro sub2x6 pair, lane, op
    ldr q16, [x0], #16
    ldr q17, [x1], #16
    movi v20.4s, #0
    movi v21.4s, #0
    movi v22.4s, #0
    zip1 v24.2d, v16.2d, v17.2d
    zip2 v25.2d, v16.2d, v17.2d
    ushr v26.16b, v24.16b, #4
    ushr v27.16b, v25.16b, #4
    and v24.16b, v24.16b, v30.16b
    and v25.16b, v25.16b, v30.16b
    tbl v24.16b, {v31.16b}, v24.16b
    tbl v25.16b, {v31.16b}, v25.16b
    tbl v26.16b, {v31.16b}, v26.16b
    tbl v27.16b, {v31.16b}, v27.16b
    dup v28.2d, \pair\().d[\lane]
    step2x6 v24.16b
    step2x6 v25.16b
    step2x6 v26.16b
    step2x6 v27.16b
    \op v4.4s, v20.4s, v28.4s
    \op v5.4s, v21.4s, v28.4s
    \op v6.4s, v22.4s, v28.4s
.endm

.p2align 5
#ifndef __APPLE__
.hidden oxe_iq4xs_six
#endif
OXE_FUNC_BEGIN(oxe_iq4xs_six)
OXE_SYM(oxe_iq4xs_six):
    save_d8_15
    adr x7, .Liq4xs_sc
    ldp q8, q9, [x7]
    ldp q10, q11, [x7, #32]
    ldr q31, [x5]
    movi v30.16b, #15
    movi v0.4s, #0
    movi v1.4s, #0
    movi v2.4s, #0
2:
    prfm pldl1keep, [x0, #408]
    prfm pldl1keep, [x1, #408]
    ldr d16, [x0], #8
    ld1 {v16.d}[1], [x1], #8
    tbl v17.16b, {v16.16b}, v8.16b
    tbl v18.16b, {v16.16b}, v9.16b
    uzp1 v29.8h, v16.8h, v16.8h
    uzp1 v29.8h, v29.8h, v29.8h
    fcvtl v29.4s, v29.4h
    ushl v17.16b, v17.16b, v10.16b
    ushl v18.16b, v18.16b, v11.16b
    movi v19.16b, #48
    and v17.16b, v17.16b, v30.16b
    and v18.16b, v18.16b, v19.16b
    orr v17.16b, v17.16b, v18.16b
    movi v19.16b, #32
    sub v17.16b, v17.16b, v19.16b
    ext v18.16b, v17.16b, v17.16b, #8
    zip1 v17.16b, v17.16b, v18.16b
    sshll v18.8h, v17.8b, #0
    sshll2 v19.8h, v17.16b, #0
    sshll v12.4s, v18.4h, #0
    sshll2 v13.4s, v18.8h, #0
    sshll v14.4s, v19.4h, #0
    sshll2 v15.4s, v19.8h, #0
    sub2x6 v12, 0, mul
    sub2x6 v12, 1, mla
    sub2x6 v13, 0, mla
    sub2x6 v13, 1, mla
    sub2x6 v14, 0, mla
    sub2x6 v14, 1, mla
    sub2x6 v15, 0, mla
    sub2x6 v15, 1, mla
    ldr q16, [x3]
    ldr d17, [x3, #16]
    add x3, x3, #32
    zip1 v20.4s, v16.4s, v16.4s
    zip2 v21.4s, v16.4s, v16.4s
    zip1 v22.4s, v17.4s, v17.4s
    scvtf v4.4s, v4.4s
    scvtf v5.4s, v5.4s
    scvtf v6.4s, v6.4s
    fmul v20.4s, v20.4s, v29.4s
    fmul v21.4s, v21.4s, v29.4s
    fmul v22.4s, v22.4s, v29.4s
    fmla v0.4s, v4.4s, v20.4s
    fmla v1.4s, v5.4s, v21.4s
    fmla v2.4s, v6.4s, v22.4s
    subs x4, x4, #1
    b.ne 2b
    stp q0, q1, [x6]
    str q2, [x6, #32]
    restore_d8_15
    ret
OXE_FUNC_END(oxe_iq4xs_six)

// -----------------------------------------------------------------------------
// 5. oxe_iq4xs_eight(r0, r1, xc, xd, nb, lut, out[16])
//    2 rows x 8 tokens with prfm pldl1keep (3 blocks ahead).
// -----------------------------------------------------------------------------
.macro step w
    ldp q16, q17, [x2], #32
    ldp q18, q19, [x2], #32
    smmla v20.4s, v16.16b, \w
    smmla v21.4s, v17.16b, \w
    smmla v22.4s, v18.16b, \w
    smmla v23.4s, v19.16b, \w
.endm
.macro subdot pair, lane, op
    ldr q16, [x0], #16
    ldr q17, [x1], #16
    movi v20.4s, #0
    movi v21.4s, #0
    movi v22.4s, #0
    movi v23.4s, #0
    zip1 v24.2d, v16.2d, v17.2d
    zip2 v25.2d, v16.2d, v17.2d
    ushr v26.16b, v24.16b, #4
    ushr v27.16b, v25.16b, #4
    and v24.16b, v24.16b, v30.16b
    and v25.16b, v25.16b, v30.16b
    tbl v24.16b, {v31.16b}, v24.16b
    tbl v25.16b, {v31.16b}, v25.16b
    tbl v26.16b, {v31.16b}, v26.16b
    tbl v27.16b, {v31.16b}, v27.16b
    dup v28.2d, \pair\().d[\lane]
    step v24.16b
    step v25.16b
    step v26.16b
    step v27.16b
    \op v4.4s, v20.4s, v28.4s
    \op v5.4s, v21.4s, v28.4s
    \op v6.4s, v22.4s, v28.4s
    \op v7.4s, v23.4s, v28.4s
.endm

.p2align 5
OXE_FUNC_BEGIN(oxe_iq4xs_eight)
OXE_SYM(oxe_iq4xs_eight):
    save_d8_15
    adr x7, .Liq4xs_sc
    ldp q8, q9, [x7]
    ldp q10, q11, [x7, #32]
    ldr q31, [x5]
    movi v30.16b, #15
    movi v0.4s, #0
    movi v1.4s, #0
    movi v2.4s, #0
    movi v3.4s, #0
2:
    prfm pldl1keep, [x0, #408]
    prfm pldl1keep, [x1, #408]
    ldr d16, [x0], #8
    ld1 {v16.d}[1], [x1], #8
    tbl v17.16b, {v16.16b}, v8.16b
    tbl v18.16b, {v16.16b}, v9.16b
    uzp1 v29.8h, v16.8h, v16.8h
    uzp1 v29.8h, v29.8h, v29.8h
    fcvtl v29.4s, v29.4h
    ushl v17.16b, v17.16b, v10.16b
    ushl v18.16b, v18.16b, v11.16b
    movi v19.16b, #48
    and v17.16b, v17.16b, v30.16b
    and v18.16b, v18.16b, v19.16b
    orr v17.16b, v17.16b, v18.16b
    movi v19.16b, #32
    sub v17.16b, v17.16b, v19.16b
    ext v18.16b, v17.16b, v17.16b, #8
    zip1 v17.16b, v17.16b, v18.16b
    sshll v18.8h, v17.8b, #0
    sshll2 v19.8h, v17.16b, #0
    sshll v12.4s, v18.4h, #0
    sshll2 v13.4s, v18.8h, #0
    sshll v14.4s, v19.4h, #0
    sshll2 v15.4s, v19.8h, #0
    subdot v12, 0, mul
    subdot v12, 1, mla
    subdot v13, 0, mla
    subdot v13, 1, mla
    subdot v14, 0, mla
    subdot v14, 1, mla
    subdot v15, 0, mla
    subdot v15, 1, mla
    ldp q16, q17, [x3], #32
    zip1 v20.4s, v16.4s, v16.4s
    zip2 v21.4s, v16.4s, v16.4s
    zip1 v22.4s, v17.4s, v17.4s
    zip2 v23.4s, v17.4s, v17.4s
    scvtf v4.4s, v4.4s
    scvtf v5.4s, v5.4s
    scvtf v6.4s, v6.4s
    scvtf v7.4s, v7.4s
    fmul v20.4s, v20.4s, v29.4s
    fmul v21.4s, v21.4s, v29.4s
    fmul v22.4s, v22.4s, v29.4s
    fmul v23.4s, v23.4s, v29.4s
    fmla v0.4s, v4.4s, v20.4s
    fmla v1.4s, v5.4s, v21.4s
    fmla v2.4s, v6.4s, v22.4s
    fmla v3.4s, v7.4s, v23.4s
    subs x4, x4, #1
    b.ne 2b
    stp q0, q1, [x6]
    stp q2, q3, [x6, #32]
    restore_d8_15
    ret
OXE_FUNC_END(oxe_iq4xs_eight)

// -----------------------------------------------------------------------------
// 6. oxe_iq4xs_twelve(r0, r1, xc0, xd0, xc1, xd1, nb, lut, [sp]=out[24])
//    2 rows x 12 tokens in registers (8 from g0 + 4 from g1). Zero scratch!
//    Keeps #15 (v30) and LUT (v31) resident across the entire call.
// -----------------------------------------------------------------------------
.macro step2x12 w
    ldp q16, q17, [x2], #32
    ldp q18, q19, [x2], #32
    smmla v20.4s, v16.16b, \w
    smmla v21.4s, v17.16b, \w
    smmla v22.4s, v18.16b, \w
    smmla v23.4s, v19.16b, \w
    ldp q16, q17, [x4]
    add x4, x4, #64
    smmla v28.4s, v16.16b, \w
    smmla v29.4s, v17.16b, \w
.endm

.macro sub2x12 gpr, sh, op
    ldr q16, [x0], #16
    ldr q17, [x1], #16
    zip1 v24.2d, v16.2d, v17.2d
    zip2 v25.2d, v16.2d, v17.2d
    movi v20.4s, #0
    movi v21.4s, #0
    movi v22.4s, #0
    movi v23.4s, #0
    ushr v26.16b, v24.16b, #4
    ushr v27.16b, v25.16b, #4
    and v24.16b, v24.16b, v30.16b
    and v25.16b, v25.16b, v30.16b
    movi v28.4s, #0
    movi v29.4s, #0
    tbl v24.16b, {v31.16b}, v24.16b
    tbl v25.16b, {v31.16b}, v25.16b
    tbl v26.16b, {v31.16b}, v26.16b
    tbl v27.16b, {v31.16b}, v27.16b
    step2x12 v24.16b
    step2x12 v25.16b
    step2x12 v26.16b
    step2x12 v27.16b
    sbfx x15, \gpr, #\sh, #8
    sbfx x16, \gpr, #(\sh+8), #8
    dup v24.4s, w15
    ins v24.s[1], w16
    ins v24.s[3], w16
    \op v6.4s, v20.4s, v24.4s
    \op v7.4s, v21.4s, v24.4s
    \op v8.4s, v22.4s, v24.4s
    \op v9.4s, v23.4s, v24.4s
    \op v10.4s, v28.4s, v24.4s
    \op v11.4s, v29.4s, v24.4s
.endm

.p2align 5
#ifndef __APPLE__
.hidden oxe_iq4xs_twelve
#endif
OXE_FUNC_BEGIN(oxe_iq4xs_twelve)
OXE_SYM(oxe_iq4xs_twelve):
    ldr x8, [sp]
    save_d8_15
    adr x14, .Liq4xs_sc
    ldr q31, [x7]
    movi v30.16b, #15
    movi v0.4s, #0
    movi v1.4s, #0
    movi v2.4s, #0
    movi v3.4s, #0
    movi v4.4s, #0
    movi v5.4s, #0
1:
    prfm pldl1keep, [x0, #408]
    prfm pldl1keep, [x1, #408]
    load_hdr_2r_gpr x0, x1, x13, x11, x12, x15
    sub2x12 x11, 0, mul
    sub2x12 x11, 16, mla
    sub2x12 x11, 32, mla
    sub2x12 x11, 48, mla
    sub2x12 x12, 0, mla
    sub2x12 x12, 16, mla
    sub2x12 x12, 32, mla
    sub2x12 x12, 48, mla
    ldp q16, q17, [x3], #32
    ldr q18, [x5], #32
    fmov d29, x13
    fcvtl v29.4s, v29.4h
    dup v29.2d, v29.d[0]
    zip1 v20.4s, v16.4s, v16.4s
    zip2 v21.4s, v16.4s, v16.4s
    zip1 v22.4s, v17.4s, v17.4s
    zip2 v23.4s, v17.4s, v17.4s
    zip1 v24.4s, v18.4s, v18.4s
    zip2 v25.4s, v18.4s, v18.4s
    scvtf v6.4s, v6.4s
    scvtf v7.4s, v7.4s
    scvtf v8.4s, v8.4s
    scvtf v9.4s, v9.4s
    scvtf v10.4s, v10.4s
    scvtf v11.4s, v11.4s
    fmul v20.4s, v20.4s, v29.4s
    fmul v21.4s, v21.4s, v29.4s
    fmul v22.4s, v22.4s, v29.4s
    fmul v23.4s, v23.4s, v29.4s
    fmul v24.4s, v24.4s, v29.4s
    fmul v25.4s, v25.4s, v29.4s
    fmla v0.4s, v6.4s, v20.4s
    fmla v1.4s, v7.4s, v21.4s
    fmla v2.4s, v8.4s, v22.4s
    fmla v3.4s, v9.4s, v23.4s
    fmla v4.4s, v10.4s, v24.4s
    fmla v5.4s, v11.4s, v25.4s
    subs x6, x6, #1
    b.ne 1b
    stp q0, q1, [x8]
    stp q2, q3, [x8, #32]
    stp q4, q5, [x8, #64]
    restore_d8_15
    ret
OXE_FUNC_END(oxe_iq4xs_twelve)

// -----------------------------------------------------------------------------
// 7. oxe_iq4xs_sixteen(r0, r1, xc0, xd0, xc1, xd1, nb, lut, [sp]=out[32])
//    2 rows x 16 tokens in registers (2 groups of 8). Zero scratch!
// -----------------------------------------------------------------------------
.macro step2x16 w
    ldp q16, q17, [x2], #32
    ldp q18, q19, [x2], #32
    smmla v20.4s, v16.16b, \w
    smmla v21.4s, v17.16b, \w
    smmla v22.4s, v18.16b, \w
    smmla v23.4s, v19.16b, \w
    ldp q16, q17, [x4], #32
    ldp q18, q19, [x4], #32
    smmla v28.4s, v16.16b, \w
    smmla v29.4s, v17.16b, \w
    smmla v30.4s, v18.16b, \w
    smmla v31.4s, v19.16b, \w
.endm

.macro sub2x16 gpr, sh, op
    ldr q16, [x0], #16
    ldr q17, [x1], #16
    movi v18.16b, #15
    ldr q19, [x7]
    zip1 v24.2d, v16.2d, v17.2d
    zip2 v25.2d, v16.2d, v17.2d
    movi v20.4s, #0
    movi v21.4s, #0
    movi v22.4s, #0
    movi v23.4s, #0
    ushr v26.16b, v24.16b, #4
    ushr v27.16b, v25.16b, #4
    and v24.16b, v24.16b, v18.16b
    and v25.16b, v25.16b, v18.16b
    movi v28.4s, #0
    movi v29.4s, #0
    movi v30.4s, #0
    movi v31.4s, #0
    tbl v24.16b, {v19.16b}, v24.16b
    tbl v25.16b, {v19.16b}, v25.16b
    tbl v26.16b, {v19.16b}, v26.16b
    tbl v27.16b, {v19.16b}, v27.16b
    step2x16 v24.16b
    step2x16 v25.16b
    step2x16 v26.16b
    step2x16 v27.16b
    sbfx x15, \gpr, #\sh, #8
    sbfx x16, \gpr, #(\sh+8), #8
    dup v24.4s, w15
    ins v24.s[1], w16
    ins v24.s[3], w16
    \op v8.4s, v20.4s, v24.4s
    \op v9.4s, v21.4s, v24.4s
    \op v10.4s, v22.4s, v24.4s
    \op v11.4s, v23.4s, v24.4s
    \op v12.4s, v28.4s, v24.4s
    \op v13.4s, v29.4s, v24.4s
    \op v14.4s, v30.4s, v24.4s
    \op v15.4s, v31.4s, v24.4s
.endm

.p2align 5
#ifndef __APPLE__
.hidden oxe_iq4xs_sixteen
#endif
OXE_FUNC_BEGIN(oxe_iq4xs_sixteen)
OXE_SYM(oxe_iq4xs_sixteen):
    ldr x8, [sp]
    save_d8_15
    adr x14, .Liq4xs_sc
    movi v0.4s, #0
    movi v1.4s, #0
    movi v2.4s, #0
    movi v3.4s, #0
    movi v4.4s, #0
    movi v5.4s, #0
    movi v6.4s, #0
    movi v7.4s, #0
1:
    prfm pldl1keep, [x0, #408]
    prfm pldl1keep, [x1, #408]
    movi v30.16b, #15
    load_hdr_2r_gpr x0, x1, x13, x11, x12, x15
    sub2x16 x11, 0, mul
    sub2x16 x11, 16, mla
    sub2x16 x11, 32, mla
    sub2x16 x11, 48, mla
    sub2x16 x12, 0, mla
    sub2x16 x12, 16, mla
    sub2x16 x12, 32, mla
    sub2x16 x12, 48, mla
    ldp q16, q17, [x3], #32
    ldp q18, q19, [x5], #32
    fmov d29, x13
    fcvtl v29.4s, v29.4h
    dup v29.2d, v29.d[0]
    zip1 v20.4s, v16.4s, v16.4s
    zip2 v21.4s, v16.4s, v16.4s
    zip1 v22.4s, v17.4s, v17.4s
    zip2 v23.4s, v17.4s, v17.4s
    scvtf v8.4s, v8.4s
    scvtf v9.4s, v9.4s
    scvtf v10.4s, v10.4s
    scvtf v11.4s, v11.4s
    scvtf v12.4s, v12.4s
    scvtf v13.4s, v13.4s
    scvtf v14.4s, v14.4s
    scvtf v15.4s, v15.4s
    fmul v20.4s, v20.4s, v29.4s
    fmul v21.4s, v21.4s, v29.4s
    fmul v22.4s, v22.4s, v29.4s
    fmul v23.4s, v23.4s, v29.4s
    fmla v0.4s, v8.4s, v20.4s
    fmla v1.4s, v9.4s, v21.4s
    fmla v2.4s, v10.4s, v22.4s
    fmla v3.4s, v11.4s, v23.4s
    zip1 v20.4s, v18.4s, v18.4s
    zip2 v21.4s, v18.4s, v18.4s
    zip1 v22.4s, v19.4s, v19.4s
    zip2 v23.4s, v19.4s, v19.4s
    fmul v20.4s, v20.4s, v29.4s
    fmul v21.4s, v21.4s, v29.4s
    fmul v22.4s, v22.4s, v29.4s
    fmul v23.4s, v23.4s, v29.4s
    fmla v4.4s, v12.4s, v20.4s
    fmla v5.4s, v13.4s, v21.4s
    fmla v6.4s, v14.4s, v22.4s
    fmla v7.4s, v15.4s, v23.4s
    subs x6, x6, #1
    b.ne 1b
    stp q0, q1, [x8]
    stp q2, q3, [x8, #32]
    stp q4, q5, [x8, #64]
    stp q6, q7, [x8, #96]
    restore_d8_15
    ret
OXE_FUNC_END(oxe_iq4xs_sixteen)
OXE_STACK_NOTE
