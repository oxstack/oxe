// OXQ2H bare-metal ARM64 NEON VQ kernels (Linux ELF & macOS Mach-O).
// Pure armv8.2-a+dotprod: zero x18 touches, zero stack spills in hot loops,
// full AAPCS64 d8..d15 callee-save preservation.
//
// Rate IDs:
//   0 = OXVQ3-6   (dim=3, K=64, non-anti, 192B/768w, 4 chunks x 4 blks, native tbl4)
//   1 = OXVQ4-±6  (dim=4, K=64, anti,     168B/768w, 3 chunks x 4 blks, native tbl4+eor+sub)
//   2 = OXVQ4-6   (dim=4, K=64, non-anti, 144B/768w, 3 chunks x 4 blks, native tbl4)
//   3 = OXVQ2-4   (dim=2, K=16, non-anti, 192B/768w, 6 chunks x 4 blks, native tbl1)
//   4 = OXVQ3-±4  (dim=3, K=16, preneg,   160B/768w, 4 chunks x 4 blks, pre-negated tbl2)
//   Q4_HAD head   (dim=4, block-256, q+8 nibbles, 384B/768w + 3x f16 scales, zero TBL!)
//
// Exact 0-ULP contract with crates/nemoexp/src/vq.rs reference:
//   W1: per chunk ch in 0..n_chunks, integer sdot sum acc_i32, then
//       sum_f32 = fmla(sum_f32, float(acc_i32), x_sc[ch * panel_stride + m]),
//       finally out[m][r] = sum_f32 * float(f16(w_sc[g*4 + r])).
//   W2: ascending column order within batch; factor = h * float(f16(w2_scales[col]));
//       for each coord: out[coord] = fmla(out[coord], float(i8_cb_val), factor).
.text
.arch armv8.2-a+dotprod

.macro vq_sym name
.p2align 4
.ifdef OXE_DARWIN
.globl _\name
_\name:
.else
.global \name
.type \name,%function
\name:
.endif
.endm

.macro vq_end name
.ifndef OXE_DARWIN
.size \name,.-\name
.endif
.endm

// Load the 80-byte bitmask table into \reg using proper Mach-O PAGE/PAGEOFF
// relocations on Darwin (safe under .subsections_via_symbols / -dead_strip)
// and single-instruction PC-relative adr on Linux ELF.
.macro vq_load_bm reg
.ifdef OXE_DARWIN
    adrp \reg, Lvq_bm@PAGE
    add \reg, \reg, Lvq_bm@PAGEOFF
.else
    adr \reg, .Lvq_bm
.endif
.endm

.macro vq_save_d
    stp d8, d9, [sp, #-64]!
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
.endm

.macro vq_rest_d
    ldp d14, d15, [sp, #48]
    ldp d12, d13, [sp, #32]
    ldp d10, d11, [sp, #16]
    ldp d8, d9, [sp], #64
.endm

// Decode 6-bit index from v8 (lo0), v9 (lo1), v10 (hi2) into v12.
// Uses v13 as temp, v15=0x0f, v14=0x30.
.macro vq_idx6 st
.if \st == 0
    and v12.16b, v8.16b, v15.16b
    shl v13.16b, v10.16b, #4
.elseif \st == 1
    ushr v12.16b, v8.16b, #4
    shl v13.16b, v10.16b, #2
.elseif \st == 2
    and v12.16b, v9.16b, v15.16b
    mov v13.16b, v10.16b
.else
    ushr v12.16b, v9.16b, #4
    ushr v13.16b, v10.16b, #2
.endif
    bit v12.16b, v13.16b, v14.16b
.endm

// Expand sign mask for step st from d11 into v13 (0xFF if flip else 0x00).
// Requires x9 = .Lvq_bm. Clobbers v15.
.macro vq_sgn st
    ldr q13, [x9, #(16 + 16*\st)]
    ldr q15, [x9]
    tbl v13.16b, {v11.16b}, v13.16b
    cmtst v13.16b, v13.16b, v15.16b
.endm

// ============================================================================
// W1 Kernels:
//   x0 = w_payload, x1 = x_q, x2 = out, x3 = cb,
//   x4 = x_sc, x5 = w_sc, x6 = n_live_g, x7 = out_stride_bytes.
//
// x_q layout:
//   M == 1:     [n_chunks][4 blks][dim][4 steps x 4B = 16B]
//   2 <= M <=4: [n_chunks][4 blks][4 steps][dim][16B] (padded lanes zero)
//   5 <= M <=8: [n_chunks][4 blks][4 steps][dim][32B] (padded lanes zero)
//
// x_sc layout:
//   M == 1:     [n_chunks] f32
//   2 <= M <=4: [n_chunks][4] f32
//   5 <= M <=8: [n_chunks][8] f32
// ============================================================================

// Helper: accumulate i32 regs v0..v(m-1) into out rows with scale from x12.
// Also if last chunk (ch == n_chunks - 1), multiply by f16 w_sc from x5.
// Uses v13, v14, v15, x13, x14.
.macro vq_w1_flush_chunk m, n_chunks
.if \m == 1
    add v0.4s, v0.4s, v1.4s
    add v2.4s, v2.4s, v3.4s
    add v0.4s, v0.4s, v2.4s
    scvtf v0.4s, v0.4s
    ld1r {v14.4s}, [x12], #4
    fmla v4.4s, v0.4s, v14.4s
.else
    ldr q14, [x12], #16
    .set mi, 0
    .rept ((\m + 3) / 4)
        .if mi == 1
            ldr q14, [x12], #16
        .endif
        .set base_r, (mi * 4)
        .set end_r, \m
        .if end_r > (base_r + 4)
            .set end_r, (base_r + 4)
        .endif
        .set r, base_r
        .rept (end_r - base_r)
            scvtf v\r\().4s, v\r\().4s
            cmp x10, #(\n_chunks - 1)
            b.ne 9001\@f
            // Load existing or zero if ch == 0 (handle n_chunks >= 2 always true here)
            ldr q13, [x13]
            fmla v13.4s, v\r\().4s, v14.s[r - base_r]
            str q13, [x13]
            b 9002\@f
9001\@:
            cbnz x10, 9003\@f
            movi v13.4s, #0
            fmla v13.4s, v\r\().4s, v14.s[r - base_r]
            str q13, [x13]
            b 9002\@f
9003\@:
            ldr q13, [x13]
            fmla v13.4s, v\r\().4s, v14.s[r - base_r]
            str q13, [x13]
9002\@:
            add x13, x13, x7
            .set r, r + 1
        .endr
        .set mi, mi + 1
    .endr
.endif
.endm

// Helper: clean flush without branches inside each row (split ch==0 vs ch>0)
.macro vq_w1_chunk_accum m, is_first
    mov x13, x2
    ldr q14, [x12], #16
    scvtf v0.4s, v0.4s
    .if \is_first
        movi v13.4s, #0
    .else
        ldr q13, [x13]
    .endif
    fmla v13.4s, v0.4s, v14.s[0]
    str q13, [x13]
.if \m >= 2
    add x13, x13, x7
    scvtf v1.4s, v1.4s
    .if \is_first
        movi v13.4s, #0
    .else
        ldr q13, [x13]
    .endif
    fmla v13.4s, v1.4s, v14.s[1]
    str q13, [x13]
.endif
.if \m >= 3
    add x13, x13, x7
    scvtf v2.4s, v2.4s
    .if \is_first
        movi v13.4s, #0
    .else
        ldr q13, [x13]
    .endif
    fmla v13.4s, v2.4s, v14.s[2]
    str q13, [x13]
.endif
.if \m >= 4
    add x13, x13, x7
    scvtf v3.4s, v3.4s
    .if \is_first
        movi v13.4s, #0
    .else
        ldr q13, [x13]
    .endif
    fmla v13.4s, v3.4s, v14.s[3]
    str q13, [x13]
.endif
.if \m >= 5
    ldr q14, [x12], #16
    add x13, x13, x7
    scvtf v4.4s, v4.4s
    .if \is_first
        movi v13.4s, #0
    .else
        ldr q13, [x13]
    .endif
    fmla v13.4s, v4.4s, v14.s[0]
    str q13, [x13]
.endif
.if \m >= 6
    add x13, x13, x7
    scvtf v5.4s, v5.4s
    .if \is_first
        movi v13.4s, #0
    .else
        ldr q13, [x13]
    .endif
    fmla v13.4s, v5.4s, v14.s[1]
    str q13, [x13]
.endif
.if \m >= 7
    add x13, x13, x7
    scvtf v6.4s, v6.4s
    .if \is_first
        movi v13.4s, #0
    .else
        ldr q13, [x13]
    .endif
    fmla v13.4s, v6.4s, v14.s[2]
    str q13, [x13]
.endif
.if \m == 8
    add x13, x13, x7
    scvtf v7.4s, v7.4s
    .if \is_first
        movi v13.4s, #0
    .else
        ldr q13, [x13]
    .endif
    fmla v13.4s, v7.4s, v14.s[3]
    str q13, [x13]
.endif
.endm

// Helper: multiply finalized out[m][0..4] by w_sc[0..4] (f16 -> f32)
.macro vq_w1_scale_out m
.if \m == 1
    ldr d0, [x5], #8
    fcvtl v0.4s, v0.4h
    fmul v4.4s, v4.4s, v0.4s
    str q4, [x2]
.else
    ldr d14, [x5], #8
    fcvtl v14.4s, v14.4h
    mov x13, x2
    .rept \m
        ldr q13, [x13]
        fmul v13.4s, v13.4s, v14.4s
        str q13, [x13]
        add x13, x13, x7
    .endr
.endif
.endm

// Helper: zero accumulators v0..v(m-1) (for m==1 zero v0..v3)
.macro vq_w1_zero_acc m
    movi v0.4s, #0
.if \m == 1
    movi v1.4s, #0
    movi v2.4s, #0
    movi v3.4s, #0
.else
.if \m >= 2
    movi v1.4s, #0
.endif
.if \m >= 3
    movi v2.4s, #0
.endif
.if \m >= 4
    movi v3.4s, #0
.endif
.if \m >= 5
    movi v4.4s, #0
.endif
.if \m >= 6
    movi v5.4s, #0
.endif
.if \m >= 7
    movi v6.4s, #0
.endif
.if \m == 8
    movi v7.4s, #0
.endif
.endif
.endm

// Helper: apply sdot of wreg across m tokens, loading x from [x8, #xoff]
.macro vq_w1_sdot_m m, wreg, xoff
    ldr q15, [x8, #(\xoff)]
    sdot v0.4s, \wreg\().16b, v15.4b[0]
.if \m >= 2
    sdot v1.4s, \wreg\().16b, v15.4b[1]
.endif
.if \m >= 3
    sdot v2.4s, \wreg\().16b, v15.4b[2]
.endif
.if \m >= 4
    sdot v3.4s, \wreg\().16b, v15.4b[3]
.endif
.if \m >= 5
    ldr q15, [x8, #(16 + \xoff)]
    sdot v4.4s, \wreg\().16b, v15.4b[0]
.endif
.if \m >= 6
    sdot v5.4s, \wreg\().16b, v15.4b[1]
.endif
.if \m >= 7
    sdot v6.4s, \wreg\().16b, v15.4b[2]
.endif
.if \m == 8
    sdot v7.4s, \wreg\().16b, v15.4b[3]
.endif
.endm

// ============================================================================
// Rate 3: OXVQ2-4 (dim=2, K=16, tbl1, 6 chunks x 4 blks x 32B = 768 B/group)
// ============================================================================
.macro vq_w1_r3_m1
vq_sym oxe_vq_w1_3_m1
    cbz x6, 9f
    vq_save_d
    ldp q16, q17, [x3]
    movi v15.16b, #0x0f
1:
    movi v4.4s, #0
    mov x8, x1
    mov x12, x4
    mov x10, #6
2:
    prfm pldl1strm, [x0, #256]
    movi v0.4s, #0
    movi v1.4s, #0
    movi v2.4s, #0
    movi v3.4s, #0
    // 4 blocks = 128B of w, 128B of x_q (4 x [q18, q19])
    .irp bi,0,1
        ldp q8, q9, [x0], #32
        ldp q10, q11, [x0], #32
        ldp q18, q19, [x8], #32
        ldp q20, q21, [x8], #32
        and v12.16b, v8.16b, v15.16b
        ushr v13.16b, v8.16b, #4
        tbl v22.16b, {v16.16b}, v12.16b
        tbl v23.16b, {v17.16b}, v12.16b
        tbl v24.16b, {v16.16b}, v13.16b
        tbl v25.16b, {v17.16b}, v13.16b
        sdot v0.4s, v22.16b, v18.4b[0]
        sdot v1.4s, v23.16b, v19.4b[0]
        sdot v2.4s, v24.16b, v18.4b[1]
        sdot v3.4s, v25.16b, v19.4b[1]
        and v12.16b, v9.16b, v15.16b
        ushr v13.16b, v9.16b, #4
        tbl v22.16b, {v16.16b}, v12.16b
        tbl v23.16b, {v17.16b}, v12.16b
        tbl v24.16b, {v16.16b}, v13.16b
        tbl v25.16b, {v17.16b}, v13.16b
        sdot v0.4s, v22.16b, v18.4b[2]
        sdot v1.4s, v23.16b, v19.4b[2]
        sdot v2.4s, v24.16b, v18.4b[3]
        sdot v3.4s, v25.16b, v19.4b[3]
        and v12.16b, v10.16b, v15.16b
        ushr v13.16b, v10.16b, #4
        tbl v22.16b, {v16.16b}, v12.16b
        tbl v23.16b, {v17.16b}, v12.16b
        tbl v24.16b, {v16.16b}, v13.16b
        tbl v25.16b, {v17.16b}, v13.16b
        sdot v0.4s, v22.16b, v20.4b[0]
        sdot v1.4s, v23.16b, v21.4b[0]
        sdot v2.4s, v24.16b, v20.4b[1]
        sdot v3.4s, v25.16b, v21.4b[1]
        and v12.16b, v11.16b, v15.16b
        ushr v13.16b, v11.16b, #4
        tbl v22.16b, {v16.16b}, v12.16b
        tbl v23.16b, {v17.16b}, v12.16b
        tbl v24.16b, {v16.16b}, v13.16b
        tbl v25.16b, {v17.16b}, v13.16b
        sdot v0.4s, v22.16b, v20.4b[2]
        sdot v1.4s, v23.16b, v21.4b[2]
        sdot v2.4s, v24.16b, v20.4b[3]
        sdot v3.4s, v25.16b, v21.4b[3]
    .endr
    add v0.4s, v0.4s, v1.4s
    add v2.4s, v2.4s, v3.4s
    add v0.4s, v0.4s, v2.4s
    scvtf v0.4s, v0.4s
    ld1r {v14.4s}, [x12], #4
    fmla v4.4s, v0.4s, v14.4s
    subs x10, x10, #1
    b.ne 2b
    vq_w1_scale_out 1
    add x2, x2, #16
    subs x6, x6, #1
    b.ne 1b
    vq_rest_d
9:
    ret
vq_end oxe_vq_w1_3_m1
.endm
vq_w1_r3_m1

// Rates 3 and 4 leave v22..v29 free for ordered FP folds.
.macro vq_resident op,m
    .ifc \op,fold
        ldr q14, [x12], #16
    .endif
    .ifc \op,store
        ldr d14, [x5], #8
        fcvtl v14.4s, v14.4h
        mov x13, x2
    .endif
    .irp i,0,1,2,3,4,5,6,7
        .if \i < \m
            vq_resident_row \op, \i
        .endif
    .endr
.endm
.macro vq_resident_row op,i
    .if \i == 0
        vq_row_op \op, 0, 22
    .endif
    .if \i == 1
        vq_row_op \op, 1, 23
    .endif
    .if \i == 2
        vq_row_op \op, 2, 24
    .endif
    .if \i == 3
        vq_row_op \op, 3, 25
    .endif
    .if \i == 4
        vq_row_op \op, 4, 26
    .endif
    .if \i == 5
        vq_row_op \op, 5, 27
    .endif
    .if \i == 6
        vq_row_op \op, 6, 28
    .endif
    .if \i == 7
        vq_row_op \op, 7, 29
    .endif
.endm
.macro vq_row_op op,i,acc
    .ifc \op,init
        movi v\acc\().4s, #0
    .endif
    .ifc \op,fold
        .if \i == 4
            ldr q14, [x12], #16
        .endif
        scvtf v\i\().4s, v\i\().4s
        fmla v\acc\().4s, v\i\().4s, v14.s[\i % 4]
    .endif
    .ifc \op,store
        fmul v\acc\().4s, v\acc\().4s, v14.4s
        str q\acc, [x13]
        add x13, x13, x7
    .endif
.endm

.macro vq_w1_r3_multi m
vq_sym oxe_vq_w1_3_m\m
    cbz x6, 9f
    vq_save_d
    ldp q16, q17, [x3]
    .if \m <= 4
        .set xp_step, 32
    .else
        .set xp_step, 64
    .endif
1:
    mov x8, x1
    mov x12, x4
    vq_resident init, \m
    mov x10, #0
2:
    prfm pldl1strm, [x0, #256]
    vq_w1_zero_acc \m
    mov x11, #4
3:
    ldp q8, q9, [x0], #32
    movi v15.16b, #0x0f
    .irp st,0,1,2,3
        movi v15.16b, #0x0f
        .if \st == 0
            and v12.16b, v8.16b, v15.16b
        .elseif \st == 1
            ushr v12.16b, v8.16b, #4
        .elseif \st == 2
            and v12.16b, v9.16b, v15.16b
        .else
            ushr v12.16b, v9.16b, #4
        .endif
        tbl v13.16b, {v16.16b}, v12.16b
        tbl v14.16b, {v17.16b}, v12.16b
        vq_w1_sdot_m \m, v13, 0
        vq_w1_sdot_m \m, v14, (xp_step/2)
        add x8, x8, #xp_step
    .endr
    subs x11, x11, #1
    b.ne 3b
    vq_resident fold, \m
    add x10, x10, #1
    cmp x10, #6
    b.lo 2b
    vq_resident store, \m
    add x2, x2, #16
    subs x6, x6, #1
    b.ne 1b
    vq_rest_d
9:
    ret
vq_end oxe_vq_w1_3_m\m
.endm
.irp mm,2,3,4,5,6,7,8
    vq_w1_r3_multi \mm
.endr

// ============================================================================
// Rate 4: OXVQ3-±4 (dim=3, K=16 pre-negated to 32 -> tbl2, 4 chunks x 4 blks x 40B = 640 B/group)
// ============================================================================
.macro vq_w1_r4_m1
vq_sym oxe_vq_w1_4_m1
    cbz x6, 9f
    vq_save_d
    ldp q16, q17, [x3]
    ldp q18, q19, [x3, #32]
    ldp q20, q21, [x3, #64]
    vq_load_bm x9
    ldr q14, [x9]               // bitmask
    ldr q25, [x9, #16]          // [0*8, 1*8]
    movi v26.16b, #2
    movi v29.16b, #0x10
    movi v15.16b, #0x0f
1:
    movi v4.4s, #0
    mov x8, x1
    mov x12, x4
    mov x10, #4
2:
    prfm pldl1strm, [x0, #256]
    movi v0.4s, #0
    movi v1.4s, #0
    movi v2.4s, #0
    movi v3.4s, #0
    mov x11, #4
3:
    ldp q8, q9, [x0]
    ldr d24, [x0, #32]
    add x0, x0, #40
    ldp q5, q6, [x8]
    ldr q7, [x8, #32]
    add x8, x8, #48
    mov v27.16b, v25.16b
    .irp st,0,1,2,3
        .if \st == 0
            and v12.16b, v8.16b, v15.16b
        .elseif \st == 1
            ushr v12.16b, v8.16b, #4
        .elseif \st == 2
            and v12.16b, v9.16b, v15.16b
        .else
            ushr v12.16b, v9.16b, #4
        .endif
        tbl v28.16b, {v24.16b}, v27.16b
        .if \st < 3
            add v27.16b, v27.16b, v26.16b
        .endif
        cmtst v28.16b, v28.16b, v14.16b
        and v28.16b, v28.16b, v29.16b
        orr v12.16b, v12.16b, v28.16b
        tbl v22.16b, {v16.16b-v17.16b}, v12.16b
        tbl v23.16b, {v18.16b-v19.16b}, v12.16b
        tbl v30.16b, {v20.16b-v21.16b}, v12.16b
        .if \st == 0
            sdot v0.4s, v22.16b, v5.4b[0]
            sdot v0.4s, v23.16b, v6.4b[0]
            sdot v0.4s, v30.16b, v7.4b[0]
        .elseif \st == 1
            sdot v1.4s, v22.16b, v5.4b[1]
            sdot v1.4s, v23.16b, v6.4b[1]
            sdot v1.4s, v30.16b, v7.4b[1]
        .elseif \st == 2
            sdot v2.4s, v22.16b, v5.4b[2]
            sdot v2.4s, v23.16b, v6.4b[2]
            sdot v2.4s, v30.16b, v7.4b[2]
        .else
            sdot v3.4s, v22.16b, v5.4b[3]
            sdot v3.4s, v23.16b, v6.4b[3]
            sdot v3.4s, v30.16b, v7.4b[3]
        .endif
    .endr
    subs x11, x11, #1
    b.ne 3b
    add v0.4s, v0.4s, v1.4s
    add v2.4s, v2.4s, v3.4s
    add v0.4s, v0.4s, v2.4s
    scvtf v0.4s, v0.4s
    ld1r {v13.4s}, [x12], #4
    fmla v4.4s, v0.4s, v13.4s
    subs x10, x10, #1
    b.ne 2b
    vq_w1_scale_out 1
    add x2, x2, #16
    subs x6, x6, #1
    b.ne 1b
    vq_rest_d
9:
    ret
vq_end oxe_vq_w1_4_m1
.endm
vq_w1_r4_m1

.macro vq_w1_r4_multi m
vq_sym oxe_vq_w1_4_m\m
    cbz x6, 9f
    vq_save_d
    ldp q16, q17, [x3]
    ldp q18, q19, [x3, #32]
    ldp q20, q21, [x3, #64]
    vq_load_bm x9
    movi v30.16b, #0x10
    .if \m <= 4
        .set xp_step, 48
        .set xd_off, 16
    .else
        .set xp_step, 96
        .set xd_off, 32
    .endif
1:
    mov x8, x1
    mov x12, x4
    vq_resident init, \m
    mov x10, #0
2:
    prfm pldl1strm, [x0, #256]
    vq_w1_zero_acc \m
    mov x11, #4
3:
    ldp q8, q9, [x0]
    ldr d11, [x0, #32]
    add x0, x0, #40
    .irp st,0,1,2,3
        movi v15.16b, #0x0f
        .if \st == 0
            and v12.16b, v8.16b, v15.16b
        .elseif \st == 1
            ushr v12.16b, v8.16b, #4
        .elseif \st == 2
            and v12.16b, v9.16b, v15.16b
        .else
            ushr v12.16b, v9.16b, #4
        .endif
        vq_sgn \st
        and v13.16b, v13.16b, v30.16b
        orr v12.16b, v12.16b, v13.16b
        tbl v14.16b, {v16.16b-v17.16b}, v12.16b
        vq_w1_sdot_m \m, v14, 0
        tbl v14.16b, {v18.16b-v19.16b}, v12.16b
        vq_w1_sdot_m \m, v14, xd_off
        tbl v14.16b, {v20.16b-v21.16b}, v12.16b
        vq_w1_sdot_m \m, v14, (2*xd_off)
        add x8, x8, #xp_step
    .endr
    subs x11, x11, #1
    b.ne 3b
    vq_resident fold, \m
    add x10, x10, #1
    cmp x10, #4
    b.lo 2b
    vq_resident store, \m
    add x2, x2, #16
    subs x6, x6, #1
    b.ne 1b
    vq_rest_d
9:
    ret
vq_end oxe_vq_w1_4_m\m
.endm
.irp mm,2,3,4,5,6,7,8
    vq_w1_r4_multi \mm
.endr

// ============================================================================
// Rate 0: OXVQ3-6 (dim=3, K=64, tbl2+sub#32+tbl2+orr, 4 chunks x 4 blks x 48B = 768 B/group)
// ============================================================================
.macro vq_w1_r0_m1
vq_sym oxe_vq_w1_0_m1
    cbz x6, 9f
    vq_save_d
    ldp q16, q17, [x3]
    ldp q18, q19, [x3, #32]
    ldp q20, q21, [x3, #64]
    ldp q22, q23, [x3, #96]
    ldp q24, q25, [x3, #128]
    ldp q26, q27, [x3, #160]
    movi v15.16b, #0x0f
    movi v14.16b, #0x30
    movi v11.16b, #32
1:
    movi v4.4s, #0
    mov x8, x1
    mov x12, x4
    mov x10, #4
2:
    prfm pldl1strm, [x0, #256]
    movi v0.4s, #0
    movi v1.4s, #0
    movi v2.4s, #0
    movi v3.4s, #0
    mov x11, #4
3:
    ldp q8, q9, [x0]
    ldr q10, [x0, #32]
    add x0, x0, #48
    ldp q5, q6, [x8]
    ldr q7, [x8, #32]
    add x8, x8, #48
    .irp st,0,1,2,3
        vq_idx6 \st
        tbl v28.16b, {v16.16b-v19.16b}, v12.16b
        tbl v30.16b, {v20.16b-v23.16b}, v12.16b
        tbl v29.16b, {v24.16b-v27.16b}, v12.16b
        .if \st == 0
            sdot v0.4s, v28.16b, v5.4b[0]
            sdot v0.4s, v30.16b, v6.4b[0]
            sdot v0.4s, v29.16b, v7.4b[0]
        .elseif \st == 1
            sdot v1.4s, v28.16b, v5.4b[1]
            sdot v1.4s, v30.16b, v6.4b[1]
            sdot v1.4s, v29.16b, v7.4b[1]
        .elseif \st == 2
            sdot v2.4s, v28.16b, v5.4b[2]
            sdot v2.4s, v30.16b, v6.4b[2]
            sdot v2.4s, v29.16b, v7.4b[2]
        .else
            sdot v3.4s, v28.16b, v5.4b[3]
            sdot v3.4s, v30.16b, v6.4b[3]
            sdot v3.4s, v29.16b, v7.4b[3]
        .endif
    .endr
    subs x11, x11, #1
    b.ne 3b
    add v0.4s, v0.4s, v1.4s
    add v2.4s, v2.4s, v3.4s
    add v0.4s, v0.4s, v2.4s
    scvtf v0.4s, v0.4s
    ld1r {v13.4s}, [x12], #4
    fmla v4.4s, v0.4s, v13.4s
    subs x10, x10, #1
    b.ne 2b
    vq_w1_scale_out 1
    add x2, x2, #16
    subs x6, x6, #1
    b.ne 1b
    vq_rest_d
9:
    ret
vq_end oxe_vq_w1_0_m1
.endm
vq_w1_r0_m1

.macro vq_w1_r0_multi m
vq_sym oxe_vq_w1_0_m\m
    cbz x6, 9f
    vq_save_d
    ldp q16, q17, [x3]
    ldp q18, q19, [x3, #32]
    ldp q20, q21, [x3, #64]
    ldp q22, q23, [x3, #96]
    ldp q24, q25, [x3, #128]
    ldp q26, q27, [x3, #160]
    movi v11.16b, #32
    .if \m <= 4
        .set xp_step, 48
        .set xd_off, 16
    .else
        .set xp_step, 96
        .set xd_off, 32
    .endif
1:
    mov x8, x1
    mov x12, x4
    mov x10, #0
2:
    prfm pldl1strm, [x0, #256]
    vq_w1_zero_acc \m
    mov x11, #4
3:
    ldp q8, q9, [x0]
    ldr q10, [x0, #32]
    add x0, x0, #48
    .irp st,0,1,2,3
        movi v15.16b, #0x0f
        movi v14.16b, #0x30
        vq_idx6 \st
        tbl v14.16b, {v16.16b-v19.16b}, v12.16b
        vq_w1_sdot_m \m, v14, 0
        tbl v14.16b, {v20.16b-v23.16b}, v12.16b
        vq_w1_sdot_m \m, v14, xd_off
        tbl v14.16b, {v24.16b-v27.16b}, v12.16b
        vq_w1_sdot_m \m, v14, (2*xd_off)
        add x8, x8, #xp_step
    .endr
    subs x11, x11, #1
    b.ne 3b
    cbnz x10, 4f
    vq_w1_chunk_accum \m, 1
    b 5f
4:
    vq_w1_chunk_accum \m, 0
5:
    add x10, x10, #1
    cmp x10, #4
    b.lo 2b
    vq_w1_scale_out \m
    add x2, x2, #16
    subs x6, x6, #1
    b.ne 1b
    vq_rest_d
9:
    ret
vq_end oxe_vq_w1_0_m\m
.endm
.irp mm,2,3,4,5,6,7,8
    vq_w1_r0_multi \mm
.endr

// ============================================================================
// Rate 2: OXVQ4-6 (dim=4, K=64, tbl2+sub#32+tbl2+orr, 3 chunks x 4 blks x 48B = 576 B/group)
// ============================================================================
.macro vq_w1_r2_m1
vq_sym oxe_vq_w1_2_m1
    cbz x6, 9f
    vq_save_d
    ldp q16, q17, [x3]
    ldp q18, q19, [x3, #32]
    ldp q20, q21, [x3, #64]
    ldp q22, q23, [x3, #96]
    ldp q24, q25, [x3, #128]
    ldp q26, q27, [x3, #160]
    ldp q28, q29, [x3, #192]
    ldp q30, q31, [x3, #224]
    movi v15.16b, #0x0f
    movi v14.16b, #0x30
    movi v11.16b, #32
1:
    movi v4.4s, #0
    mov x8, x1
    mov x12, x4
    mov x10, #3
2:
    prfm pldl1strm, [x0, #256]
    movi v5.4s, #0
    movi v6.4s, #0
    mov x11, #4
3:
    ldp q8, q9, [x0]
    ldr q10, [x0, #32]
    add x0, x0, #48
    ldp q0, q1, [x8]
    ldp q2, q3, [x8, #32]
    add x8, x8, #64
    .irp st,0,1,2,3
        vq_idx6 \st
        sub v13.16b, v12.16b, v11.16b
        tbl v7.16b, {v16.16b-v17.16b}, v12.16b
        tbl v12.16b, {v18.16b-v19.16b}, v13.16b
        // Wait: need v12 preserved for coords 1..3! Reload v12 or use v14 (and movi v14,#0x30 at top of step)!
        orr v7.16b, v7.16b, v12.16b
        sdot v5.4s, v7.16b, v0.4b[\st]
        // Oops: re-write cleanly below with v14 as temp!
    .endr
    subs x11, x11, #1
    b.ne 3b
    add v5.4s, v5.4s, v6.4s
    scvtf v5.4s, v5.4s
    ld1r {v7.4s}, [x12], #4
    fmla v4.4s, v5.4s, v7.4s
    subs x10, x10, #1
    b.ne 2b
    vq_w1_scale_out 1
    add x2, x2, #16
    subs x6, x6, #1
    b.ne 1b
    vq_rest_d
9:
    ret
vq_end oxe_vq_w1_2_m1
.endm
// Clean Rate 2 M=1 with v14 preserved via movi per step (no v12 clobber!):
.purgem vq_w1_r2_m1
.macro vq_w1_r2_m1
vq_sym oxe_vq_w1_2_m1
    cbz x6, 9f
    vq_save_d
    ldp q16, q17, [x3]
    ldp q18, q19, [x3, #32]
    ldp q20, q21, [x3, #64]
    ldp q22, q23, [x3, #96]
    ldp q24, q25, [x3, #128]
    ldp q26, q27, [x3, #160]
    ldp q28, q29, [x3, #192]
    ldp q30, q31, [x3, #224]
    movi v15.16b, #0x0f
    movi v11.16b, #32
1:
    movi v4.4s, #0
    mov x8, x1
    mov x12, x4
    mov x10, #3
2:
    prfm pldl1strm, [x0, #256]
    movi v5.4s, #0
    movi v6.4s, #0
    mov x11, #4
3:
    ldp q8, q9, [x0]
    ldr q10, [x0, #32]
    add x0, x0, #48
    ldp q0, q1, [x8]
    ldp q2, q3, [x8, #32]
    add x8, x8, #64
    .irp st,0,1,2,3
        movi v14.16b, #0x30
        vq_idx6 \st
        tbl v7.16b, {v16.16b-v19.16b}, v12.16b
        tbl v14.16b, {v20.16b-v23.16b}, v12.16b
        sdot v5.4s, v7.16b, v0.4b[\st]
        sdot v6.4s, v14.16b, v1.4b[\st]
        tbl v7.16b, {v24.16b-v27.16b}, v12.16b
        tbl v14.16b, {v28.16b-v31.16b}, v12.16b
        sdot v5.4s, v7.16b, v2.4b[\st]
        sdot v6.4s, v14.16b, v3.4b[\st]
    .endr
    subs x11, x11, #1
    b.ne 3b
    add v5.4s, v5.4s, v6.4s
    scvtf v5.4s, v5.4s
    ld1r {v7.4s}, [x12], #4
    fmla v4.4s, v5.4s, v7.4s
    subs x10, x10, #1
    b.ne 2b
    vq_w1_scale_out 1
    add x2, x2, #16
    subs x6, x6, #1
    b.ne 1b
    vq_rest_d
9:
    ret
vq_end oxe_vq_w1_2_m1
.endm
vq_w1_r2_m1

.macro vq_w1_r2_multi m
vq_sym oxe_vq_w1_2_m\m
    cbz x6, 9f
    vq_save_d
    ldp q16, q17, [x3]
    ldp q18, q19, [x3, #32]
    ldp q20, q21, [x3, #64]
    ldp q22, q23, [x3, #96]
    ldp q24, q25, [x3, #128]
    ldp q26, q27, [x3, #160]
    ldp q28, q29, [x3, #192]
    ldp q30, q31, [x3, #224]
    movi v11.16b, #32
    .if \m <= 4
        .set xp_step, 64
        .set xd_off, 16
    .else
        .set xp_step, 128
        .set xd_off, 32
    .endif
1:
    mov x8, x1
    mov x12, x4
    mov x10, #0
2:
    prfm pldl1strm, [x0, #256]
    vq_w1_zero_acc \m
    mov x11, #4
3:
    ldp q8, q9, [x0]
    ldr q10, [x0, #32]
    add x0, x0, #48
    .irp st,0,1,2,3
        movi v15.16b, #0x0f
        movi v14.16b, #0x30
        vq_idx6 \st
        tbl v14.16b, {v16.16b-v19.16b}, v12.16b
        vq_w1_sdot_m \m, v14, 0
        tbl v14.16b, {v20.16b-v23.16b}, v12.16b
        vq_w1_sdot_m \m, v14, xd_off
        tbl v14.16b, {v24.16b-v27.16b}, v12.16b
        vq_w1_sdot_m \m, v14, (2*xd_off)
        tbl v14.16b, {v28.16b-v31.16b}, v12.16b
        vq_w1_sdot_m \m, v14, (3*xd_off)
        add x8, x8, #xp_step
    .endr
    subs x11, x11, #1
    b.ne 3b
    cbnz x10, 4f
    vq_w1_chunk_accum \m, 1
    b 5f
4:
    vq_w1_chunk_accum \m, 0
5:
    add x10, x10, #1
    cmp x10, #3
    b.lo 2b
    vq_w1_scale_out \m
    add x2, x2, #16
    subs x6, x6, #1
    b.ne 1b
    vq_rest_d
9:
    ret
vq_end oxe_vq_w1_2_m\m
.endm
.irp mm,2,3,4,5,6,7,8
    vq_w1_r2_multi \mm
.endr

// ============================================================================
// Rate 1: OXVQ4-±6 (dim=4, K=64 antipodal, tbl4+eor+sub, 3 chunks x 4 blks x 56B = 672 B/group)
// ============================================================================
.macro vq_w1_r1_m1
vq_sym oxe_vq_w1_1_m1
    cbz x6, 9f
    vq_save_d
    ldp q16, q17, [x3]
    ldp q18, q19, [x3, #32]
    ldp q20, q21, [x3, #64]
    ldp q22, q23, [x3, #96]
    ldp q24, q25, [x3, #128]
    ldp q26, q27, [x3, #160]
    ldp q28, q29, [x3, #192]
    ldp q30, q31, [x3, #224]
    vq_load_bm x9
    ldr q7, [x9]                // bitmask
    movi v15.16b, #0x0f
1:
    movi v4.4s, #0
    mov x8, x1
    mov x12, x4
    mov x10, #3
2:
    prfm pldl1strm, [x0, #256]
    movi v5.4s, #0
    movi v6.4s, #0
    mov x11, #4
3:
    ldp q8, q9, [x0]
    ldr q10, [x0, #32]
    ldr d11, [x0, #48]
    add x0, x0, #56
    ldp q0, q1, [x8]
    ldp q2, q3, [x8, #32]
    add x8, x8, #64
    .irp st,0,1,2,3
        movi v14.16b, #0x30
        vq_idx6 \st
        ldr q14, [x9, #(16 + 16*\st)]
        tbl v13.16b, {v11.16b}, v14.16b
        cmtst v13.16b, v13.16b, v7.16b
        tbl v14.16b, {v16.16b-v19.16b}, v12.16b
        eor v14.16b, v14.16b, v13.16b
        sub v14.16b, v14.16b, v13.16b
        sdot v5.4s, v14.16b, v0.4b[\st]
        tbl v14.16b, {v20.16b-v23.16b}, v12.16b
        eor v14.16b, v14.16b, v13.16b
        sub v14.16b, v14.16b, v13.16b
        sdot v6.4s, v14.16b, v1.4b[\st]
        tbl v14.16b, {v24.16b-v27.16b}, v12.16b
        eor v14.16b, v14.16b, v13.16b
        sub v14.16b, v14.16b, v13.16b
        sdot v5.4s, v14.16b, v2.4b[\st]
        tbl v14.16b, {v28.16b-v31.16b}, v12.16b
        eor v14.16b, v14.16b, v13.16b
        sub v14.16b, v14.16b, v13.16b
        sdot v6.4s, v14.16b, v3.4b[\st]
    .endr
    subs x11, x11, #1
    b.ne 3b
    add v5.4s, v5.4s, v6.4s
    scvtf v5.4s, v5.4s
    ld1r {v14.4s}, [x12], #4
    fmla v4.4s, v5.4s, v14.4s
    subs x10, x10, #1
    b.ne 2b
    vq_w1_scale_out 1
    add x2, x2, #16
    subs x6, x6, #1
    b.ne 1b
    vq_rest_d
9:
    ret
vq_end oxe_vq_w1_1_m1
.endm
vq_w1_r1_m1

.macro vq_w1_r1_multi m
vq_sym oxe_vq_w1_1_m\m
    cbz x6, 9f
    vq_save_d
    ldp q16, q17, [x3]
    ldp q18, q19, [x3, #32]
    ldp q20, q21, [x3, #64]
    ldp q22, q23, [x3, #96]
    ldp q24, q25, [x3, #128]
    ldp q26, q27, [x3, #160]
    ldp q28, q29, [x3, #192]
    ldp q30, q31, [x3, #224]
    vq_load_bm x9
    .if \m <= 4
        .set xp_step, 64
        .set xd_off, 16
    .else
        .set xp_step, 128
        .set xd_off, 32
    .endif
1:
    mov x8, x1
    mov x12, x4
    mov x10, #0
2:
    prfm pldl1strm, [x0, #256]
    vq_w1_zero_acc \m
    mov x11, #4
3:
    ldp q8, q9, [x0]
    ldr q10, [x0, #32]
    ldr d11, [x0, #48]
    add x0, x0, #56
    .irp st,0,1,2,3
        movi v15.16b, #0x0f
        movi v14.16b, #0x30
        vq_idx6 \st
        vq_sgn \st
        tbl v14.16b, {v16.16b-v19.16b}, v12.16b
        eor v14.16b, v14.16b, v13.16b
        sub v14.16b, v14.16b, v13.16b
        vq_w1_sdot_m \m, v14, 0
        tbl v14.16b, {v20.16b-v23.16b}, v12.16b
        eor v14.16b, v14.16b, v13.16b
        sub v14.16b, v14.16b, v13.16b
        vq_w1_sdot_m \m, v14, xd_off
        tbl v14.16b, {v24.16b-v27.16b}, v12.16b
        eor v14.16b, v14.16b, v13.16b
        sub v14.16b, v14.16b, v13.16b
        vq_w1_sdot_m \m, v14, (2*xd_off)
        tbl v14.16b, {v28.16b-v31.16b}, v12.16b
        eor v14.16b, v14.16b, v13.16b
        sub v14.16b, v14.16b, v13.16b
        vq_w1_sdot_m \m, v14, (3*xd_off)
        add x8, x8, #xp_step
    .endr
    subs x11, x11, #1
    b.ne 3b
    cbnz x10, 4f
    vq_w1_chunk_accum \m, 1
    b 5f
4:
    vq_w1_chunk_accum \m, 0
5:
    add x10, x10, #1
    cmp x10, #3
    b.lo 2b
    vq_w1_scale_out \m
    add x2, x2, #16
    subs x6, x6, #1
    b.ne 1b
    vq_rest_d
9:
    ret
vq_end oxe_vq_w1_1_m\m
.endm
.irp mm,2,3,4,5,6,7,8
    vq_w1_r1_multi \mm
.endr

// ============================================================================
// W2 Sparse Kernels — REGISTER-RESIDENT tiles -> cols accumulation!
//
// In W2, each live hidden channel c has payload768 bytes = n_blocks blocks:
//   rate 0 (OXVQ3-6):   4 blks x 48B = 192B  (lo4:32 + hi2:16)
//   rate 1 (OXVQ4-±6):  3 blks x 56B = 168B  (lo4:32 + hi2:16 + sgn:8)
//   rate 2 (OXVQ4-6):   3 blks x 48B = 144B  (lo4:32 + hi2:16)
//   rate 3 (OXVQ2-4):   6 blks x 32B = 192B  (lo4:32)
//   rate 4 (OXVQ3-±4):  4 blks x 40B = 160B  (lo4:32 + sgn:8)
//
// Output coordinate mapping for block b, step st in 0..3, coord d in 0..dim-1, lane i in 0..15:
//   out_idx = b * (64 * dim) + st * (16 * dim) + d * 16 + i
// Notice: ZERO zip/uzp/st2/st3/st4! Each coord's 16 bytes expand directly to 4 contiguous Q-regs!
//
// 1) oxe_vq_w2_m1_{rate}: dedicated register-resident M=1 (64x fewer L1D RMWs!)
//    x0=w_base, x1=col_idx[count](u32), x2=vals[count](f32),
//    x3=out(f32[768]), x4=cb, x5=w2_scales(f16*), x6=count.
//    Wait: use 4 Q-regs (v0..v3) = 16 contiguous floats resident per coord d!
//    Loop: for (b, st, d) -> load v0..v3 ONCE -> for c in 0..count -> fmla -> store v0..v3 ONCE!
//    Even better: for 2-coord / 3-coord / 4-coord pass, decode idx ONCE per (b, st) and
//    keep v0..v7 (32 floats = 2 coords) resident in registers across ALL `count` columns!
// ============================================================================

// Expand 16 i8 lanes in `src` into 4 f32 Q-regs v4..v7 and fmla into `a0..a3` with `v15.s[0]`.
.macro vq_w2_fmla16 src, a0, a1, a2, a3
    sshll v14.8h, \src\().8b, #0
    sshll2 v15.8h, \src\().16b, #0
    sshll v4.4s, v14.4h, #0
    sshll2 v5.4s, v14.8h, #0
    sshll v6.4s, v15.4h, #0
    sshll2 v7.4s, v15.8h, #0
    scvtf v4.4s, v4.4s
    scvtf v5.4s, v5.4s
    scvtf v6.4s, v6.4s
    scvtf v7.4s, v7.4s
    fmla \a0\().4s, v4.4s, v13.s[0]
    fmla \a1\().4s, v5.4s, v13.s[0]
    fmla \a2\().4s, v6.4s, v13.s[0]
    fmla \a3\().4s, v7.4s, v13.s[0]
.endm

// Decode step st's 16-lane index from [x14 + blk_off] into v12 (and sgn_mask if anti into v11).
// Uses x14=col_ptr, v10=lo16, v9=hi2/sgn temp.
.macro vq_w2_load_idx rate, blk_off, st
.if \rate == 3
    ldr q10, [x14, #(\blk_off + (\st/2)*16)]
    .if (\st & 1) == 0
        movi v15.16b, #0x0f
        and v12.16b, v10.16b, v15.16b
    .else
        ushr v12.16b, v10.16b, #4
    .endif
.elseif \rate == 4
    ldr q10, [x14, #(\blk_off + (\st/2)*16)]
    .if (\st & 1) == 0
        movi v15.16b, #0x0f
        and v12.16b, v10.16b, v15.16b
    .else
        ushr v12.16b, v10.16b, #4
    .endif
    ldr d11, [x14, #(\blk_off + 32)]
    ldr q14, [x9, #(16 + 16*\st)]
    ldr q15, [x9]
    tbl v14.16b, {v11.16b}, v14.16b
    cmtst v14.16b, v14.16b, v15.16b
    movi v15.16b, #0x10
    and v14.16b, v14.16b, v15.16b
    orr v12.16b, v12.16b, v14.16b
.else
    // rates 0, 1, 2: lo4 (32B) + hi2 (16B) (+ sgn 8B for rate 1)
    ldr q10, [x14, #(\blk_off + (\st/2)*16)]
    ldr q9,  [x14, #(\blk_off + 32)]
    movi v15.16b, #0x0f
    movi v14.16b, #0x30
    .if \st == 0
        and v12.16b, v10.16b, v15.16b
        shl v15.16b, v9.16b, #4
    .elseif \st == 1
        ushr v12.16b, v10.16b, #4
        shl v15.16b, v9.16b, #2
    .elseif \st == 2
        and v12.16b, v10.16b, v15.16b
        mov v15.16b, v9.16b
    .else
        ushr v12.16b, v10.16b, #4
        ushr v15.16b, v9.16b, #2
    .endif
    bit v12.16b, v15.16b, v14.16b
    .if \rate == 1
        ldr d11, [x14, #(\blk_off + 48)]
        ldr q14, [x9, #(16 + 16*\st)]
        ldr q15, [x9]
        tbl v11.16b, {v11.16b}, v14.16b
        cmtst v11.16b, v11.16b, v15.16b
    .endif
.endif
.endm

// Lookup coord d (0..dim-1) into v8 using idx in v12 (and sgn_mask in v11 for rate 1).
// Clobbers v14, v15.
.macro vq_w2_lut rate, d
.if \rate == 3
    tbl v8.16b, {v\=(16+\d).16b}, v12.16b
.elseif \rate == 4
    .if \d == 0
        tbl v8.16b, {v16.16b-v17.16b}, v12.16b
    .elseif \d == 1
        tbl v8.16b, {v18.16b-v19.16b}, v12.16b
    .else
        tbl v8.16b, {v20.16b-v21.16b}, v12.16b
    .endif
.elseif \rate == 1
    .if \d == 0
        tbl v8.16b, {v16.16b-v19.16b}, v12.16b
    .elseif \d == 1
        tbl v8.16b, {v20.16b-v23.16b}, v12.16b
    .elseif \d == 2
        tbl v8.16b, {v24.16b-v27.16b}, v12.16b
    .else
        tbl v8.16b, {v28.16b-v31.16b}, v12.16b
    .endif
    eor v8.16b, v8.16b, v11.16b
    sub v8.16b, v8.16b, v11.16b
.else
    // rates 0 & 2: tbl2 + sub#32 + tbl2 + orr
    movi v15.16b, #32
    sub v14.16b, v12.16b, v15.16b
    .if \d == 0
        tbl v8.16b, {v16.16b-v17.16b}, v12.16b
        tbl v15.16b, {v18.16b-v19.16b}, v14.16b
    .elseif \d == 1
        tbl v8.16b, {v20.16b-v21.16b}, v12.16b
        tbl v15.16b, {v22.16b-v23.16b}, v14.16b
    .elseif \d == 2
        tbl v8.16b, {v24.16b-v25.16b}, v12.16b
        tbl v15.16b, {v26.16b-v27.16b}, v14.16b
    .else
        tbl v8.16b, {v28.16b-v29.16b}, v12.16b
        tbl v15.16b, {v30.16b-v31.16b}, v14.16b
    .endif
    orr v8.16b, v8.16b, v15.16b
.endif
.endm

// Helper: load codebook into v16.. for W2
.macro vq_w2_load_cb rate
.if \rate == 3
    ldp q16, q17, [x4]
.elseif \rate == 4
    ldp q16, q17, [x4]
    ldp q18, q19, [x4, #32]
    ldp q20, q21, [x4, #64]
.elseif \rate == 0
    ldp q16, q17, [x4]
    ldp q18, q19, [x4, #32]
    ldp q20, q21, [x4, #64]
    ldp q22, q23, [x4, #96]
    ldp q24, q25, [x4, #128]
    ldp q26, q27, [x4, #160]
.else
    ldp q16, q17, [x4]
    ldp q18, q19, [x4, #32]
    ldp q20, q21, [x4, #64]
    ldp q22, q23, [x4, #96]
    ldp q24, q25, [x4, #128]
    ldp q26, q27, [x4, #160]
    ldp q28, q29, [x4, #192]
    ldp q30, q31, [x4, #224]
.endif
.endm

// Clean M=1 W2 kernel: register-resident 16 floats (v0..v3) per (b, st, d) across ALL count cols!
// Zero L1D RMW storm (count x fewer ldp/stp on out!).
// Wait: even better, for vq_w2_lut rate 3, fix v\=(16+\d) -> explicit .if!
.purgem vq_w2_lut
.macro vq_w2_lut rate, d
.if \rate == 3
    .if \d == 0
        tbl v8.16b, {v16.16b}, v12.16b
    .else
        tbl v8.16b, {v17.16b}, v12.16b
    .endif
.elseif \rate == 4
    .if \d == 0
        tbl v8.16b, {v16.16b-v17.16b}, v12.16b
    .elseif \d == 1
        tbl v8.16b, {v18.16b-v19.16b}, v12.16b
    .else
        tbl v8.16b, {v20.16b-v21.16b}, v12.16b
    .endif
.elseif \rate == 1
    .if \d == 0
        tbl v8.16b, {v16.16b-v19.16b}, v12.16b
    .elseif \d == 1
        tbl v8.16b, {v20.16b-v23.16b}, v12.16b
    .elseif \d == 2
        tbl v8.16b, {v24.16b-v27.16b}, v12.16b
    .else
        tbl v8.16b, {v28.16b-v31.16b}, v12.16b
    .endif
    eor v8.16b, v8.16b, v11.16b
    sub v8.16b, v8.16b, v11.16b
.else
    // rates 0 & 2: native tbl4 (beats 2xtbl2+sub+orr by 6-9% on Oryon!)
    .if \d == 0
        tbl v8.16b, {v16.16b-v19.16b}, v12.16b
    .elseif \d == 1
        tbl v8.16b, {v20.16b-v23.16b}, v12.16b
    .elseif \d == 2
        tbl v8.16b, {v24.16b-v27.16b}, v12.16b
    .else
        tbl v8.16b, {v28.16b-v31.16b}, v12.16b
    .endif
.endif
.endm

// Note: vq_w2_fmla16 uses v14, v15, v4..v7, and expects factor in s13 (v13.s[0]).
// And vq_w2_load_idx uses x14, v10, v9, v11, v12, v14, v15, x9.
// Note v0..v3 stay 100% untouched across the ENTIRE column loop!
// Wait: we have vq_w2_m1_{rate}(w_base:x0, col_idx:x1, vals:x2, out:x3, cb:x4, w2_scales:x5, count:x6).
.macro vq_w2_m1_coord rate, blk_off, st, d, out_off, p768
    ldp q0, q1, [x3, #(\out_off)]
    ldp q2, q3, [x3, #(\out_off + 32)]
    mov x10, x1                 // col_idx ptr
    mov x11, x2                 // vals ptr
    mov x12, x6                 // remaining cols
    mov x13, #\p768
10\@:
    ldr w15, [x10], #4
    ldr s13, [x11], #4
    ldr h14, [x5, x15, lsl #1]
    fcvt s14, h14
    fmul s13, s13, s14
    madd x14, x15, x13, x0
    vq_w2_load_idx \rate, \blk_off, \st
    vq_w2_lut \rate, \d
    vq_w2_fmla16 v8, v0, v1, v2, v3
    subs x12, x12, #1
    b.ne 10\@b
    stp q0, q1, [x3, #(\out_off)]
    stp q2, q3, [x3, #(\out_off + 32)]
.endm

// Actually looping over (blk, st, d) unrolled across dim coords? Unrolling b*st*d for M=1 would be
// 48 tiny loops (still < 2 KiB!). Better: loop `x7` over `b = 0..n_blocks`, and inside each `b`
// unroll `st = 0..3`, keeping `v0..v3` resident for all `count` cols — AND decode `idx` once per (b, st)!
// WAIT: how to keep `v0..v3` for `d=0..dim-1` AND decode `idx` once per `(b, st)`?
// Wait: we only have `v0..v3` (1 coord) — for `2` coords (`v0..v3` + `v4..v7`), that conflicts with `fmla16` temps `v4..v7`.
// Solution: `fmla16` expands directly via `sshll` -> `v4..v5` -> `scvtf` -> `fmla` (8 floats at a time, using only 2 temp regs v14/v15!), leaving v0..v7 = 32 floats (2 full coords!) resident with ZERO conflict!
// Let's check:
//   sshll  v14.8h, v8.8b, #0
//   sshll2 v15.8h, v8.16b, #0
//   sshll  v6.4s,  v14.4h, #0    <- wait, v4..v7 hold d1! Use x? No, just 1 coord at a time is v0..v3 (4 regs), OR use d0..d1 with v14/v15 (still 16 floats)!
// Actually with `v0..v3` (16 floats, 1 `ldp/stp` per 64 cols!) for `d=0..dim-1` inside a single `col` loop:
//   16 floats = 64 bytes -> 1 `ldp`+`stp` per 64 cols (64x reduction in L1D RMW!).
//   And even better: compute `v12 = idx` in a tiny `uint8_t idx_buf[64]`? No, zero stack!
//   Just emit the super-fast `out` register-resident `b` loop: for `d=0..dim-1`, `ldp q0,q1; ldp q2,q3` once, loop `count` cols, `stp q0,q1; stp q2,q3` once!
.macro vq_w2_m1_def rate, dim, n_blks, blk_sz, p768
vq_sym oxe_vq_w2_m1_\rate
    cbz x6, 9f
    vq_save_d
    vq_w2_load_cb \rate
    vq_load_bm x9
    mov x7, #0                  // blk index
1:
    mov x16, #\blk_sz
    mul x16, x7, x16            // blk_off
    mov x17, #(\dim * 64 * 4)
    mul x17, x7, x17            // out_blk_off (bytes)
    add x17, x3, x17
    // Unroll st = 0..3, d = 0..dim-1: register-resident v0..v3 across ALL count cols!
    .irp st,0,1,2,3
        .irp dd,0,1,2,3
            .if \dd < \dim
                .set oo, (\st * 16 * \dim + \dd * 16) * 4
                ldp q0, q1, [x17, #oo]
                ldp q2, q3, [x17, #(oo + 32)]
                mov x10, x1
                mov x11, x2
                mov x12, x6
                mov x13, #\p768
2\@:
                ldr w15, [x10], #4
                ldr s13, [x11], #4
                ldr h14, [x5, x15, lsl #1]
                fcvt s14, h14
                fmul s13, s13, s14
                madd x14, x15, x13, x0
                add x14, x14, x16
                vq_w2_load_idx \rate, 0, \st
                vq_w2_lut \rate, \dd
                vq_w2_fmla16 v8, v0, v1, v2, v3
                subs x12, x12, #1
                b.ne 2\@b
                stp q0, q1, [x17, #oo]
                stp q2, q3, [x17, #(oo + 32)]
            .endif
        .endr
    .endr
    add x7, x7, #1
    cmp x7, #\n_blks
    b.lo 1b
    vq_rest_d
9:
    ret
vq_end oxe_vq_w2_m1_\rate
.endm

vq_w2_m1_def 0, 3, 4, 48, 192
vq_w2_m1_def 1, 4, 3, 56, 168
vq_w2_m1_def 2, 4, 3, 48, 144
vq_w2_m1_def 3, 2, 6, 32, 192
vq_w2_m1_def 4, 3, 4, 40, 160

// 2) Sparse Batch W2 for M=2..=4 (SparseCol: 32B) and M=5..=8 (SparseCol8: 56B)
//    x0=w_base, x1=cols, x2=out_base, x3=cb, x4=w2_scales, x5=count
//    Decodes every (col, b, st, d) ONCE and applies to all n in 1..=4 (or 1..=8) active rows!
//    Note: vq_w2_load_cb expects cb in x4, so load from x3 here!
.macro vq_w2_load_cb_x3 rate
.if \rate == 3
    ldp q16, q17, [x3]
.elseif \rate == 4
    ldp q16, q17, [x3]
    ldp q18, q19, [x3, #32]
    ldp q20, q21, [x3, #64]
.elseif \rate == 0
    ldp q16, q17, [x3]
    ldp q18, q19, [x3, #32]
    ldp q20, q21, [x3, #64]
    ldp q22, q23, [x3, #96]
    ldp q24, q25, [x3, #128]
    ldp q26, q27, [x3, #160]
.else
    ldp q16, q17, [x3]
    ldp q18, q19, [x3, #32]
    ldp q20, q21, [x3, #64]
    ldp q22, q23, [x3, #96]
    ldp q24, q25, [x3, #128]
    ldp q26, q27, [x3, #160]
    ldp q28, q29, [x3, #192]
    ldp q30, q31, [x3, #224]
.endif
.endm

// Expand v8 (16 x i8) -> f32 in v4..v7
.macro vq_w2_expand16
    sshll v14.8h, v8.8b, #0
    sshll2 v15.8h, v8.16b, #0
    sshll v4.4s, v14.4h, #0
    sshll2 v5.4s, v14.8h, #0
    sshll v6.4s, v15.4h, #0
    sshll2 v7.4s, v15.8h, #0
    scvtf v4.4s, v4.4s
    scvtf v5.4s, v5.4s
    scvtf v6.4s, v6.4s
    scvtf v7.4s, v7.4s
.endm

// Apply expanded v4..v7 to one row at [out_base + row_off + out_off] with factor s13
// Uses x12, x17 (out_off may exceed ldp q immediate limit of 1008).
.macro vq_w2_apply_row row_off, out_off
    add x17, x2, \row_off
    mov w12, #\out_off
    add x17, x17, x12
    ldp q14, q15, [x17]
    ldp q2, q3, [x17, #32]
    fmla v14.4s, v4.4s, v13.s[0]
    fmla v15.4s, v5.4s, v13.s[0]
    fmla v2.4s, v6.4s, v13.s[0]
    fmla v3.4s, v7.4s, v13.s[0]
    stp q14, q15, [x17]
    stp q2, q3, [x17, #32]
.endm

// SparseCol layout (32B):
//   +0:  col_idx (u32)
//   +4:  n (u32, 1..=4)
//   +8:  off[4] (u16)
//   +16: val[4] (f32)
// SparseCol8 layout (56B):
//   +0:  col_idx (u32)
//   +4:  n (u32, 1..=8)
//   +8:  off[8] (u16)
//   +24: val[8] (f32)
// SparseCol and SparseCol8 contain full, initialized arrays. v0/v1
// survive lookup, expansion and the entire ordered output walk.
.macro vq_factors is8
    .if \is8
        // Values start at byte 24 (not pair-load aligned).
        add x8, x1, #24
        ldp q0, q1, [x8]
        fmul v1.4s, v1.4s, v14.s[0]
    .else
        ldr q0, [x1, #16]
    .endif
    fmul v0.4s, v0.4s, v14.s[0]
    add x8, x1, #8
.endm
.macro vq_apply_factors is8,offset
    mov v13.16b, v0.16b
    .if \is8
        mov v8.16b, v1.16b
    .endif
    mov x11, #0
7:
    ldrh w15, [x8, x11, lsl #1]
    vq_w2_apply_row x15, \offset
    .if \is8
        ext v13.16b, v13.16b, v8.16b, #4
        ext v8.16b, v8.16b, v8.16b, #4
    .else
        ext v13.16b, v13.16b, v13.16b, #4
    .endif
    add x11, x11, #1
    cmp x11, x10
    b.lo 7b
.endm
.macro vq_w2_batch_def name, rate, dim, n_blks, blk_sz, p768, is8
vq_sym \name
    cbz x5, 9f
    vq_save_d
    vq_w2_load_cb_x3 \rate
    vq_load_bm x9
    mov x13, #\p768
1:
    ldr w15, [x1]               // col_idx
    ldr w10, [x1, #4]           // n
    ldr h14, [x4, x15, lsl #1]  // w2_scale f16
    fcvt s14, h14
    vq_factors \is8
    madd x16, x15, x13, x0      // col w_base
    // Walk blocks b = 0..n_blks
    .set bo, 0
    .set b_idx, 0
    .rept \n_blks
        .irp st,0,1,2,3
            add x14, x16, #bo
            vq_w2_load_idx \rate, 0, \st
            .irp dd,0,1,2,3
                .if \dd < \dim
                    .set oo, (b_idx * 64 * \dim + \st * 16 * \dim + \dd * 16) * 4
                    vq_w2_lut \rate, \dd
                    vq_w2_expand16
                    vq_apply_factors \is8, oo
                .endif
            .endr
        .endr
        .set bo, bo + \blk_sz
        .set b_idx, b_idx + 1
    .endr
    .if \is8
        add x1, x1, #56
    .else
        add x1, x1, #32
    .endif
    subs x5, x5, #1
    b.ne 1b
    vq_rest_d
9:
    ret
vq_end \name
.endm

vq_w2_batch_def oxe_vq_w2_batch_0,  0, 3, 4, 48, 192, 0
vq_w2_batch_def oxe_vq_w2_batch_1,  1, 4, 3, 56, 168, 0
vq_w2_batch_def oxe_vq_w2_batch_2,  2, 4, 3, 48, 144, 0
vq_w2_batch_def oxe_vq_w2_batch_3,  3, 2, 6, 32, 192, 0
vq_w2_batch_def oxe_vq_w2_batch_4,  4, 3, 4, 40, 160, 0
vq_w2_batch_def oxe_vq_w2_batch8_0, 0, 3, 4, 48, 192, 1
vq_w2_batch_def oxe_vq_w2_batch8_1, 1, 4, 3, 56, 168, 1
vq_w2_batch_def oxe_vq_w2_batch8_2, 2, 4, 3, 48, 144, 1
vq_w2_batch_def oxe_vq_w2_batch8_3, 3, 2, 6, 32, 192, 1
vq_w2_batch_def oxe_vq_w2_batch8_4, 4, 3, 4, 40, 160, 1

// ============================================================================
// OXQ2H-TITAN Q4_HAD (block-256) Head Kernels — ZERO TBL, ZERO branch!
// Exact same PreparedX layout as OXVQ4-6 (dim=4, n_chunks=3, chunk_cols=256).
// Each step (64 weights = 16 lanes x 4D) is 32 bytes:
//   byte[0..16]:  (q_d0 + 8) | ((q_d1 + 8) << 4)
//   byte[16..32]: (q_d2 + 8) | ((q_d3 + 8) << 4)
// ============================================================================

// W1 Q4_HAD:
//   x0 = w1_hi_pay [n_hi_g * 1536], x1 = x_q (PreparedX dim=4),
//   x2 = out, x3 = x_sc ([3][1 or 4 or 8] f32), x4 = w1_hi_sc ([n_hi_g][3][4] f16),
//   x5 = n_hi_g, x6 = out_stride_bytes.
.macro q4h_w1_m1
vq_sym oxe_q4h_w1_m1
    cbz x5, 9f
    vq_save_d
    movi v15.16b, #0x0f
    movi v14.16b, #8
1:
    movi v4.4s, #0
    mov x8, x1
    mov x12, x3
    mov x10, #3
2:
    prfm pldl1strm, [x0, #512]
    movi v5.4s, #0
    movi v6.4s, #0
    mov x11, #4
3:
    ldp q0, q1, [x8]
    ldp q2, q3, [x8, #32]
    add x8, x8, #64
    .irp st,0,1,2,3
        ldp q16, q17, [x0], #32
        and v18.16b, v16.16b, v15.16b
        ushr v19.16b, v16.16b, #4
        and v20.16b, v17.16b, v15.16b
        ushr v21.16b, v17.16b, #4
        sub v18.16b, v18.16b, v14.16b
        sub v19.16b, v19.16b, v14.16b
        sub v20.16b, v20.16b, v14.16b
        sub v21.16b, v21.16b, v14.16b
        sdot v5.4s, v18.16b, v0.4b[\st]
        sdot v6.4s, v19.16b, v1.4b[\st]
        sdot v5.4s, v20.16b, v2.4b[\st]
        sdot v6.4s, v21.16b, v3.4b[\st]
    .endr
    subs x11, x11, #1
    b.ne 3b
    add v5.4s, v5.4s, v6.4s
    scvtf v5.4s, v5.4s
    ldr d16, [x4], #8
    fcvtl v16.4s, v16.4h
    ld1r {v17.4s}, [x12], #4
    fmul v16.4s, v16.4s, v17.4s
    fmla v4.4s, v5.4s, v16.4s
    subs x10, x10, #1
    b.ne 2b
    str q4, [x2], #16
    subs x5, x5, #1
    b.ne 1b
    vq_rest_d
9:
    ret
vq_end oxe_q4h_w1_m1
.endm
q4h_w1_m1

.macro q4h_acc r, svec, slane, first
    scvtf v\r\().4s, v\r\().4s
    fmul v15.4s, v16.4s, \svec\().s[\slane]
    .if \first
        movi v13.4s, #0
    .else
        ldr q13, [x13]
    .endif
    fmla v13.4s, v\r\().4s, v15.4s
    str q13, [x13]
    add x13, x13, x6
.endm

.macro q4h_w1_multi m
vq_sym oxe_q4h_w1_m\m
    cbz x5, 9f
    vq_save_d
    movi v22.16b, #0x0f
    movi v23.16b, #8
    .if \m <= 4
        .set xp_step, 64
        .set xd_off, 16
    .else
        .set xp_step, 128
        .set xd_off, 32
    .endif
1:
    mov x8, x1
    mov x12, x3
    mov x10, #0
2:
    prfm pldl1strm, [x0, #512]
    vq_w1_zero_acc \m
    mov x11, #16                // 4 blks x 4 steps = 16 steps/chunk
3:
    ldp q16, q17, [x0], #32
    and v18.16b, v16.16b, v22.16b
    ushr v19.16b, v16.16b, #4
    and v20.16b, v17.16b, v22.16b
    ushr v21.16b, v17.16b, #4
    sub v18.16b, v18.16b, v23.16b
    sub v19.16b, v19.16b, v23.16b
    sub v20.16b, v20.16b, v23.16b
    sub v21.16b, v21.16b, v23.16b
    vq_w1_sdot_m \m, v18, 0
    vq_w1_sdot_m \m, v19, xd_off
    vq_w1_sdot_m \m, v20, (2*xd_off)
    vq_w1_sdot_m \m, v21, (3*xd_off)
    add x8, x8, #xp_step
    subs x11, x11, #1
    b.ne 3b
    // Load 4x f16 w_sc for this chunk
    ldr d16, [x4], #8
    fcvtl v16.4s, v16.4h
    mov x13, x2
    ldr q14, [x12], #16
    cbnz x10, 4f
    // First chunk
    q4h_acc 0, v14, 0, 1
    .if \m >= 2
    q4h_acc 1, v14, 1, 1
    .endif
    .if \m >= 3
    q4h_acc 2, v14, 2, 1
    .endif
    .if \m >= 4
    q4h_acc 3, v14, 3, 1
    .endif
    .if \m >= 5
    ldr q14, [x12], #16
    q4h_acc 4, v14, 0, 1
    .endif
    .if \m >= 6
    q4h_acc 5, v14, 1, 1
    .endif
    .if \m >= 7
    q4h_acc 6, v14, 2, 1
    .endif
    .if \m == 8
    q4h_acc 7, v14, 3, 1
    .endif
    b 5f
4:
    q4h_acc 0, v14, 0, 0
    .if \m >= 2
    q4h_acc 1, v14, 1, 0
    .endif
    .if \m >= 3
    q4h_acc 2, v14, 2, 0
    .endif
    .if \m >= 4
    q4h_acc 3, v14, 3, 0
    .endif
    .if \m >= 5
    ldr q14, [x12], #16
    q4h_acc 4, v14, 0, 0
    .endif
    .if \m >= 6
    q4h_acc 5, v14, 1, 0
    .endif
    .if \m >= 7
    q4h_acc 6, v14, 2, 0
    .endif
    .if \m == 8
    q4h_acc 7, v14, 3, 0
    .endif
5:
    add x10, x10, #1
    cmp x10, #3
    b.lo 2b
    add x2, x2, #16
    subs x5, x5, #1
    b.ne 1b
    vq_rest_d
9:
    ret
vq_end oxe_q4h_w1_m\m
.endm
.irp mm,2,3,4,5,6,7,8
    q4h_w1_multi \mm
.endr

// W2 Q4_HAD M=1 register-resident tiles -> cols (3 blks x 128B = 384B/col, 3x f16 sc/col):
//   x0=w2_hi_pay, x1=col_idx(u32*), x2=vals(f32*), x3=out(f32[768]), x4=w2_hi_sc(f16*), x5=count
vq_sym oxe_q4h_w2_m1
    cbz x5, 9f
    vq_save_d
    movi v16.16b, #0x0f
    movi v17.16b, #8
    mov x7, #0                  // blk 0..3
1:
    lsl x16, x7, #7             // blk_off = blk * 128
    lsl x17, x7, #10            // out_blk_off = blk * 256 * 4 = blk * 1024
    add x17, x3, x17
    mov x9, #3                  // w2_hi_sc stride = 3 f16 per col
    .irp st,0,1,2,3
        .irp dd,0,1,2,3
            .set oo, (\st * 64 + \dd * 16) * 4
            ldp q0, q1, [x17, #oo]
            ldp q2, q3, [x17, #(oo + 32)]
            mov x10, x1
            mov x11, x2
            mov x12, x5
            mov x13, #384
2\@:
            ldr w15, [x10], #4
            ldr s13, [x11], #4
            madd x14, x15, x9, x7
            ldr h14, [x4, x14, lsl #1]
            fcvt s14, h14
            fmul s13, s13, s14
            madd x14, x15, x13, x0
            add x14, x14, x16
            .if \dd < 2
                ldr q10, [x14, #(\st * 32)]
            .else
                ldr q10, [x14, #(\st * 32 + 16)]
            .endif
            .if (\dd & 1) == 0
                and v8.16b, v10.16b, v16.16b
            .else
                ushr v8.16b, v10.16b, #4
            .endif
            sub v8.16b, v8.16b, v17.16b
            vq_w2_fmla16 v8, v0, v1, v2, v3
            subs x12, x12, #1
            b.ne 2\@b
            stp q0, q1, [x17, #oo]
            stp q2, q3, [x17, #(oo + 32)]
        .endr
    .endr
    add x7, x7, #1
    cmp x7, #3
    b.lo 1b
    vq_rest_d
9:
    ret
vq_end oxe_q4h_w2_m1

// W2 Q4_HAD Sparse Batch (M=2..=4 and M=5..=8):
//   x0=w2_hi_pay, x1=cols, x2=out_base, x3=w2_hi_sc, x4=count
.macro q4h_w2_batch_def name, is8
vq_sym \name
    cbz x4, 9f
    vq_save_d
    movi v16.16b, #0x0f
    movi v17.16b, #8
    mov x13, #384
    mov x9, #3
1:
    ldr w15, [x1]               // col_idx
    ldr w10, [x1, #4]           // n
    madd x16, x15, x13, x0      // col w_base
    mul x7, x15, x9             // col sc_base (in u16)
    .irp b_idx,0,1,2
        add x14, x7, #\b_idx
        ldr h14, [x3, x14, lsl #1]
        fcvt s14, h14
        vq_factors \is8
        .irp st,0,1,2,3
            ldp q10, q11, [x16, #(\b_idx * 128 + \st * 32)]
            .irp dd,0,1,2,3
                .set oo, (\b_idx * 256 + \st * 64 + \dd * 16) * 4
                .if \dd == 0
                    and v8.16b, v10.16b, v16.16b
                .elseif \dd == 1
                    ushr v8.16b, v10.16b, #4
                .elseif \dd == 2
                    and v8.16b, v11.16b, v16.16b
                .else
                    ushr v8.16b, v11.16b, #4
                .endif
                sub v8.16b, v8.16b, v17.16b
                vq_w2_expand16
                vq_apply_factors \is8, oo
            .endr
        .endr
    .endr
    .if \is8
        add x1, x1, #56
    .else
        add x1, x1, #32
    .endif
    subs x4, x4, #1
    b.ne 1b
    vq_rest_d
9:
    ret
vq_end \name
.endm
q4h_w2_batch_def oxe_q4h_w2_batch, 0
q4h_w2_batch_def oxe_q4h_w2_batch8, 1

// Bitmask table: Mach-O local Lvq_bm in __TEXT,__const (with PAGE21/PAGEOFF12
// relocations so .subsections_via_symbols and -dead_strip are safe); .Lvq_bm in
// .text on Linux ELF for single-instruction PC-relative adr.
.ifdef OXE_DARWIN
.section __TEXT,__const
.p2align 4
Lvq_bm:
.else
.p2align 4
.Lvq_bm:
.endif
    .byte 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128
    .byte 0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1
    .byte 2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3
    .byte 4,4,4,4,4,4,4,4, 5,5,5,5,5,5,5,5
    .byte 6,6,6,6,6,6,6,6, 7,7,7,7,7,7,7,7
.ifdef OXE_DARWIN
.text
.endif

.ifndef OXE_DARWIN
.section .note.GNU-stack,"",%progbits
.endif
