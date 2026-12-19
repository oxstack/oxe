#include "oxe_vl_pairs_asm.inc"

namespace {
// The intrinsic contracts on some compilers. This exact binary32 product
// is 1-2^-26, which rounds to 1 before subtraction in the unfused case.
// Both GCC and Clang fold the test, including with -ffp-contract=off.
static inline bool oxe_q5_fused_min() {
    return vgetq_lane_f32(vmlsq_f32(vdupq_n_f32(1), vdupq_n_f32(1+0x1p-13f),
                                     vdupq_n_f32(1-0x1p-13f)), 0) != 0;
}

template<bool Fused>
struct OxeQ5 {
    using Block = block_q5_Kx8;
    static constexpr bool bias = true;
    template<int NP> static constexpr int passes = NP <= 2 ? 2 : 4;
    static_assert(sizeof(Block) == 1408);

    // v0..3 hold high bits for four successive steps. v4..11 hold the
    // current decoded low/high weights, shared by every activation pair.
    // Each pair updates its own v24..31 in low, high, minimum order.
    // Up to two pairs fit a second set of outputs (q+2) in v26..27.
    // Visit those rows before advancing the block, using the same
    // scale indices. Up to three pairs can hoist d and dmin products
    // out of the four-step loop (v16..17, v28..29, v30..31).
    // With four pairs, cache the first two products in v28..31 and
    // keep v16..17 unscaled for the remaining two pairs.
    template<int NP>
    static inline __attribute__((always_inline)) void run(const Block *w, const OxeKTile<NP,true> &pre,
                                                         int count, int q, float32x4_t *acc) {
        const auto *a = pre.x;
        const auto *d = pre.d;
        const auto *sums = pre.sums;
        const auto *weights = w->qs + 16*q;
        const auto *high = w->qh + 16*q;
        const auto *sc = w->scales;
        const auto *wd = w->d + 2*q;
        // TBL expands the two scales and two minima to lane order.
        // For rows 4..7 the low nibbles come from bytes 8..11 and
        // 20..23. Their high two bits share the rows 0..3 fields.
        alignas(16) static constexpr uint8_t index[2][3][16] = {
            {{0,0,1,1,12,12,13,13,4,4,5,5,16,16,17,17},
             {8,8,9,9,20,20,21,21,8,8,9,9,20,20,21,21},
             {0,0,0,0,0,0,0,0,252,252,252,252,252,252,252,252}},
            {{2,2,3,3,14,14,15,15,6,6,7,7,18,18,19,19},
             {10,10,11,11,22,22,23,23,10,10,11,11,22,22,23,23},
             {0,0,0,0,0,0,0,0,252,252,252,252,252,252,252,252}}
        };
        asm volatile(OXE_VL_PAIRS_ASM R"(
            .macro restore p, f, i
            ldr q\f, [%[acc], #(64*\p)]
            .endm
            .macro save p, f, i
            str q\f, [%[acc], #(64*\p)]
            .endm
            .macro unpack h, l, u, off
            ldr q\l, [%[w], #\off]
            and v18.16b, v\h\().16b, v22.16b
            and v\u\().16b, v\h\().16b, v23.16b
            ushr v\h\().16b, v\h\().16b, #2
            shl v\u\().16b, v\u\().16b, #3
            sri v\u\().16b, v\l\().16b, #4
            sli v\l\().16b, v18.16b, #4
            .endm
            .macro dot p, f, i
            movi v18.4s, #0
            movi v19.4s, #0
            ldp q20, q21, [%[a], #(128*\p)]
            ldp q22, q23, [%[a], #(128*\p+64)]
            smmla v18.4s, v4.16b, v20.16b
            smmla v19.4s, v8.16b, v22.16b
            smmla v18.4s, v5.16b, v21.16b
            smmla v19.4s, v9.16b, v23.16b
            ldp q20, q21, [%[a], #(128*\p+32)]
            ldp q22, q23, [%[a], #(128*\p+96)]
            smmla v18.4s, v6.16b, v20.16b
            smmla v19.4s, v10.16b, v22.16b
            smmla v18.4s, v7.16b, v21.16b
            smmla v19.4s, v11.16b, v23.16b
            ldr d20, [%[bs], #(8*\p)]
            mul v18.4s, v18.4s, v14.4s
            mul v19.4s, v19.4s, v15.4s
            zip1 v20.4s, v20.4s, v20.4s
            .if %c[np] > 4 || (%c[np] == 4 && \p >= 2)
            ldr q22, [%[d], #(16*\p)]
            fmul v23.4s, v16.4s, v22.4s
            fmul v22.4s, v17.4s, v22.4s
            .endif
            smull v21.4s, v12.4h, v20.4h
            scvtf v18.4s, v18.4s
            scvtf v19.4s, v19.4s
            smlal2 v21.4s, v12.8h, v20.8h
            scvtf v21.4s, v21.4s
            .if %c[np] == 4 && \p == 0
            apply \f,28,29
            .elseif %c[np] == 4 && \p == 1
            apply \f,30,31
            .elseif %c[np] > 3
            apply \f,23,22
            .elseif \p == 0
            apply \f,16,17
            .elseif \p == 1
            apply \f,28,29
            .else
            apply \f,30,31
            .endif
            .endm
            .macro apply f, d, m
            fmla v\f\().4s, v\d\().4s, v18.4s
            fmla v\f\().4s, v\d\().4s, v19.4s
            .if %c[fused]
            fmls v\f\().4s, v21.4s, v\m\().4s
            .else
            fmul v21.4s, v\m\().4s, v21.4s
            fsub v\f\().4s, v\f\().4s, v21.4s
            .endif
            .endm
            .macro group second
            ldr s16, [%[wd], #(8*\second)]
            ldr s17, [%[wd], #(16+8*\second)]
            ldr q0, [%[high], #(32*\second)]
            ldr q1, [%[high], #(64+32*\second)]
            ldr q2, [%[high], #(128+32*\second)]
            ldr q3, [%[high], #(192+32*\second)]
            zip1 v16.4h, v16.4h, v16.4h
            zip1 v17.4h, v17.4h, v17.4h
            fcvtl v16.4s, v16.4h
            fcvtl v17.4s, v17.4h
            .if %c[np] == 4
            ldp q18, q19, [%[d]]
            fmul v28.4s, v16.4s, v18.4s
            fmul v29.4s, v17.4s, v18.4s
            fmul v30.4s, v16.4s, v19.4s
            fmul v31.4s, v17.4s, v19.4s
            .elseif %c[np] <= 3
            ldr q18, [%[d]]
            .if %c[np] >= 2
            ldr q19, [%[d], #16]
            fmul v28.4s, v16.4s, v19.4s
            fmul v29.4s, v17.4s, v19.4s
            .endif
            .if %c[np] == 3
            ldr q20, [%[d], #32]
            fmul v30.4s, v16.4s, v20.4s
            fmul v31.4s, v17.4s, v20.4s
            .endif
            fmul v16.4s, v16.4s, v18.4s
            fmul v17.4s, v17.4s, v18.4s
            .endif
            mov w9, #4
        2:
            ldr q12, [%[sc]]
            ldr d13, [%[sc], #16]
            movi v22.16b, #1
            movi v23.16b, #2
            .if %c[np] <= 2
            tbl v14.16b, {v12.16b,v13.16b}, v30.16b
            .elseif %c[np] == 3
            tbl v14.16b, {v12.16b,v13.16b}, v27.16b
            .else
            ldr q14, [%[idx]]
            tbl v14.16b, {v12.16b,v13.16b}, v14.16b
            .endif
            .if %c[np] > 2
            tbz %w[q], #1, 3f
            .endif
            .if \second || %c[np] > 2
            ldp q15, q20, [%[idx], #16]
            ushr v14.16b, v14.16b, #6
            tbl v15.16b, {v12.16b,v13.16b}, v15.16b
            ushl v15.16b, v15.16b, v20.16b
            sli v15.16b, v14.16b, #4
            .if %c[np] > 2
            b 4f
            .endif
            .endif
            .if !\second || %c[np] > 2
        3:
            movi v15.16b, #63
            and v15.16b, v14.16b, v15.16b
            .endif
        4:
            unpack 0, 4, 8, 0
            ushll v13.8h, v15.8b, #0
            ushll2 v12.8h, v15.16b, #0
            unpack 1, 5, 9, 64
            ushll v14.4s, v13.4h, #0
            ushll2 v15.4s, v13.8h, #0
            unpack 2, 6, 10, 128
            prfm pldl1strm, [%[w], #2816]
            prfm pldl1strm, [%[w], #2944]
            unpack 3, 7, 11, 192
            .if \second
            dot 0,26,0
            .if %c[np] == 2
            dot 1,27,0
            .endif
            .else
            pairs dot
            .endif
            add %[a], %[a], #(128*%c[np])
            add %[bs], %[bs], #(8*%c[np])
            add %[w], %[w], #256
            add %[sc], %[sc], #24
            subs w9, w9, #1
            b.ne 2b
            .endm
            pairs restore
            .if %c[np] <= 2
            ldr q26, [%[acc], #32]
            .if %c[np] == 2
            ldr q27, [%[acc], #96]
            .endif
            ldr q30, [%[idx]]
            .elseif %c[np] == 3
            ldr q27, [%[idx]]
            .endif
        1:
            prfm pldl1strm, [%[wd], #2816]
            prfm pldl1strm, [%[high], #2816]
            prfm pldl1strm, [%[high], #2944]
            group 0
            .if %c[np] <= 2
            // Revisit the same four steps for rows q+2.
            sub %[w], %[w], #(1024-32)
            sub %[sc], %[sc], #96
            sub %[a], %[a], #(512*%c[np])
            sub %[bs], %[bs], #(32*%c[np])
            group 1
            sub %[w], %[w], #32
            .endif
            add %[d], %[d], #(16*%c[np])
            add %[w], %[w], #384
            add %[sc], %[sc], #1312
            add %[wd], %[wd], #1408
            add %[high], %[high], #1408
            subs %w[count], %w[count], #1
            b.ne 1b
            .if %c[np] <= 2
            str q26, [%[acc], #32]
            .if %c[np] == 2
            str q27, [%[acc], #96]
            .endif
            .endif
            pairs save
            .purgem group
            .purgem pairs
            .purgem restore
            .purgem save
            .purgem apply
            .purgem unpack
            .purgem dot
        )" : [w] "+&r"(weights), [high] "+&r"(high), [sc] "+&r"(sc), [wd] "+&r"(wd),
             [a] "+&r"(a), [d] "+&r"(d), [bs] "+&r"(sums), [count] "+&r"(count)
           : [np] "i"(NP), [idx] "r"(index[q&1]), [acc] "r"(acc), [q] "r"(q), [fused] "i"(Fused)
           : OXE_VL_ALL_VREGS, "x9","cc","memory");
    }
};
// One activation and eight rows. The shift vector selects the next two
// high bits per step. SLI/SRI insert nibbles without a separate low mask.
template<bool Fused>
static void oxe_vl_q5_decode(int n, float *s, const void *vx, const void *vy, int nc) {
#ifdef KERNELS_SYS_WAVE14
    // Preserve the compiler's minimum correction contract.
    if constexpr (!Fused) {
        if (oxe_w14_dense(n, nc)) return oxe_w14_q5(n, s, vx, vy, nc);
    }
#endif
    const uint8x16_t gather[] = {
        {0,1,2,3,4,5,6,7,12,13,14,15,16,17,18,19},
        {8,9,10,11,8,9,10,11,20,21,22,23,20,21,22,23},
        {0,0,0,0,252,252,252,252,0,0,0,0,252,252,252,252}
    };
    const int nb = n/QK_K;
    static_assert(sizeof(block_q8_K) == 292);
    for (int x = 0; x < nc/8; ++x) {
        const auto *w = (const block_q5_Kx8 *)vx + size_t(x)*nb;
        const auto *a = (const block_q8_K *)vy;
        int count = nb;
        asm volatile(R"(
            .macro code r, h, l, u
            ushl v\h\().16b, v\h\().16b, v15.16b
            and v26.16b, v\h\().16b, v28.16b
            and v27.16b, v\h\().16b, v29.16b
            shl v27.16b, v27.16b, #3
            sri v27.16b, v\r\().16b, #4
            sli v\r\().16b, v26.16b, #4
            sdot v\l\().4s, v\r\().16b, v24.16b
            sdot v\u\().4s, v27.16b, v25.16b
            .endm
            .macro step off
            ldp q20, q21, [x10, #\off]
            ldp q22, q23, [x10, #(\off+32)]
            ldp q16, q17, [x11, #\off]
            ldp q18, q19, [x11, #(\off+32)]
            ld1r {v24.2d}, [x12], #8
            ld1r {v25.2d}, [x13], #8
            code 16,20,0,4
            code 17,21,1,5
            code 18,22,2,6
            code 19,23,3,7
            .endm
            movi v12.4s, #0
            movi v13.4s, #0
            movi v28.16b, #1
            movi v29.16b, #2
            movi v30.16b, #254
            movi v31.16b, #63
        1:
            ldp q8, q10, [%[w]]
            ld1r {v16.4s}, [%[a]], #4
            ldp q14, q17, [%[a], #256]
            fcvtl2 v9.4s, v8.8h
            fcvtl2 v11.4s, v10.8h
            fcvtl v8.4s, v8.4h
            fcvtl v10.4s, v10.4h
            addp v14.8h, v14.8h, v17.8h
            add x10, %[w], #128
            add x11, %[w], #384
            mov x12, %[a]
            add x13, %[a], #32
            add x14, %[w], #32
            fmul v8.4s, v8.4s, v16.4s
            fmul v9.4s, v9.4s, v16.4s
            fmul v10.4s, v10.4s, v16.4s
            fmul v11.4s, v11.4s, v16.4s
            movi v15.16b, #0
            mov w9, #4
        2:
            .irp r,0,1,2,3,4,5,6,7
            movi v\r\().4s, #0
            .endr
            step 0
            prfm pldl1strm, [x11, #1408]
            step 64
            prfm pldl1strm, [x11, #1536]
            step 128
            step 192
            ldr q16, [x14]
            ldr d17, [x14, #16]
            ldp q18, q19, [%[g]]
            ldr q20, [%[g], #32]
            addp v0.4s, v0.4s, v1.4s
            addp v2.4s, v2.4s, v3.4s
            addp v4.4s, v4.4s, v5.4s
            addp v6.4s, v6.4s, v7.4s
            tbl v18.16b, {v16.16b,v17.16b}, v18.16b
            tbl v19.16b, {v16.16b,v17.16b}, v19.16b
            ushr v21.16b, v18.16b, #6
            ushl v19.16b, v19.16b, v20.16b
            and v18.16b, v18.16b, v31.16b
            sli v19.16b, v21.16b, #4
            trn1 v16.4s, v18.4s, v19.4s
            trn2 v17.4s, v18.4s, v19.4s
            ushll v18.8h, v16.8b, #0
            ushll2 v19.8h, v16.16b, #0
            ushll v20.8h, v17.8b, #0
            ushll2 v21.8h, v17.16b, #0
            ushll v1.4s, v18.4h, #0
            ushll2 v3.4s, v18.8h, #0
            ushll v5.4s, v19.4h, #0
            ushll2 v7.4s, v19.8h, #0
            smull v22.4s, v20.4h, v14.h[0]
            smull2 v23.4s, v20.8h, v14.h[0]
            mul v0.4s, v0.4s, v1.4s
            mul v2.4s, v2.4s, v3.4s
            mul v4.4s, v4.4s, v5.4s
            mul v6.4s, v6.4s, v7.4s
            smlal v22.4s, v21.4h, v14.h[1]
            smlal2 v23.4s, v21.8h, v14.h[1]
            .irp r,0,2,4,6,22,23
            scvtf v\r\().4s, v\r\().4s
            .endr
            fmla v12.4s, v8.4s, v0.4s
            fmla v13.4s, v9.4s, v2.4s
            ext v14.16b, v14.16b, v14.16b, #4
            add v15.16b, v15.16b, v30.16b
            fmla v12.4s, v8.4s, v4.4s
            fmla v13.4s, v9.4s, v6.4s
            .if %c[fused]
            fmls v12.4s, v22.4s, v10.4s
            fmls v13.4s, v23.4s, v11.4s
            .else
            fmul v22.4s, v10.4s, v22.4s
            fmul v23.4s, v11.4s, v23.4s
            fsub v12.4s, v12.4s, v22.4s
            fsub v13.4s, v13.4s, v23.4s
            .endif
            add x11, x11, #256
            add x12, x12, #32
            add x13, x13, #32
            add x14, x14, #24
            subs w9, w9, #1
            b.ne 2b
            add %[w], %[w], #1408
            add %[a], %[a], #288
            subs %w[count], %w[count], #1
            b.ne 1b
            stp q12, q13, [%[out]]
            .purgem code
            .purgem step
        )" : [w] "+&r"(w), [a] "+&r"(a), [count] "+&r"(count)
           : [g] "r"(gather), [out] "r"(s+8*x), [fused] "i"(Fused)
           : OXE_VL_ALL_VREGS, "x9","x10","x11","x12","x13","x14","cc","memory");
    }
}
} // namespace

#ifdef KERNELS_SYS_WAVE13
extern "C" void oxe_w13_q5_4(int, float *, const void *, const void *, int);
#endif

static void oxe_vl_q5k_1lane_impl(int n, float *s, const void *vx, const void *vy, int nc) {
    if (n < QK_K) return oxe_vl_zero(&s, 1, nc/8*8);
#ifdef KERNELS_SYS_WAVE13
    // The leaf rounds the minimum through FMUL before FSUB. Keep the
    // existing fused implementation on compilers contracting vmlsq_f32.
    if (!oxe_q5_fused_min() && (n == 2048 || n == 2560 || n == 3072 || n == 4096)
        && (nc == 64 || nc == 256 || nc == 2048))
        return oxe_w13_q5_4(n, s, vx, vy, nc);
#endif
    if (oxe_q5_fused_min()) oxe_vl_q5_decode<true>(n, s, vx, vy, nc);
    else oxe_vl_q5_decode<false>(n, s, vx, vy, nc);
}

static void oxe_vl_gemv_q5_K(int n, float *const *s, const void *vx, const void *const *vy, int nl, int nc) {
    if (nl == 1) oxe_vl_q5k_1lane_impl(n, s[0], vx, vy[0], nc);
    else if (oxe_q5_fused_min()) oxe_vl_k_dispatch<OxeQ5<true>>(n, s, vx, vy, nl, nc);
    else oxe_vl_k_dispatch<OxeQ5<false>>(n, s, vx, vy, nl, nc);
}
