// oxe_vl_q5k.inc: lane GEMV for Q5_K 8x8 (see oxe_vl.inc for the contract and the lane layout).
// Reference: ggml_gemv_q5_K_8x8_q8_K, the only NEON branch of that function, guarded by
// __aarch64__ && __ARM_NEON && __ARM_FEATURE_DOTPROD (repack_subset.cpp, the #if at line 1283; this
// build defines DOTPROD, and the reference has no i8mm-specific branch). The 5-bit code of a weight is
// its 4 bits from qs plus bit 0 (lo sub-block) or bit 1 (hi sub-block) of qh, shifted by 2 per step.
// Per (lane, row), per 256-block, per 64-weight step sb = 0..3, with I_lo / I_hi the int32 dots of
// the two 32-weight sub-blocks, the reference does, in this order:
//     acc = vfmaq_f32(acc, d_w * d_x, f32(scale_lo * I_lo))
//     acc = vfmaq_f32(acc, d_w * d_x, f32(scale_hi * I_hi))
//     acc = vmlsq_f32(acc, dmin_w * d_x, f32(min_lo * bsum_lo + min_hi * bsum_hi))
// The min term is applied per sub-block step (not once per block as in Q4_K). acc starts at +0 for
// every output column group.
//
// Register-pressure discipline: decode 6-bit scales/mins once per block b into L1, load qh once
// per row-pair q (shifted right by 2 per sub-block), split lo/hi across p = 0..NP, and for NP == 4
// keep accf_mem in L1 stack (loaded/stored once per block b) so inner loops stay <= 28 live Q-regs.

#ifdef KERNELS_SYS_Q4K_ASM
#include "oxe_vl_q5k_asm.inc"
#else
namespace {

OXE_VL_INLINE void oxe_q5k_decode_scales_reg(const uint8_t * scales_in, int16x8_t & out_mins, int16x8_t & out_scales) {
    uint32_t sm[3];
    memcpy(sm, scales_in, 12);
    const uint32_t mins_0_3   = sm[1] & 0x3f3f3f3fu;
    const uint32_t mins_4_7   = ((sm[2] >> 4) & 0x0f0f0f0fu) | (((sm[1] >> 6) & 0x03030303u) << 4);
    const uint32_t scales_0_3 = sm[0] & 0x3f3f3f3fu;
    const uint32_t scales_4_7 = (sm[2] & 0x0f0f0f0fu) | (((sm[0] >> 6) & 0x03030303u) << 4);
    const uint32x2_t m_u32    = { mins_0_3, mins_4_7 };
    const uint32x2_t s_u32    = { scales_0_3, scales_4_7 };
    out_mins   = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(m_u32)));
    out_scales = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(s_u32)));
}

template <int SB>
OXE_VL_INLINE void oxe_vl_q5k_1lane_sb(const block_q5_Kx8 & wb,
                                       const int8_t (*q8_pre_sb)[16],
                                       const int8_t * q8_qs_base,
                                       const uint8x16_t m4b,
                                       const uint8x16_t mone,
                                       const uint8x16_t mtwo,
                                       const int32x4_t vz,
                                       const float32x4_t sb_scale_0,
                                       const float32x4_t sb_scale_1,
                                       const float32x4_t sb_min_0,
                                       const float32x4_t sb_min_1,
                                       const int16x8_t bsums,
                                       float32x4_t & acc0,
                                       float32x4_t & acc1) {
    int8x16_t q8_0, q8_1, q8_2, q8_3, q8_4, q8_5, q8_6, q8_7;
    if (q8_pre_sb) {
        q8_0 = vld1q_s8(q8_pre_sb[0]);
        q8_1 = vld1q_s8(q8_pre_sb[1]);
        q8_2 = vld1q_s8(q8_pre_sb[2]);
        q8_3 = vld1q_s8(q8_pre_sb[3]);
        q8_4 = vld1q_s8(q8_pre_sb[4]);
        q8_5 = vld1q_s8(q8_pre_sb[5]);
        q8_6 = vld1q_s8(q8_pre_sb[6]);
        q8_7 = vld1q_s8(q8_pre_sb[7]);
    } else {
        const int8_t * qb = q8_qs_base + SB * 64;
        q8_0 = vreinterpretq_s8_s64(vld1q_dup_s64((const int64_t *) (qb +  0)));
        q8_1 = vreinterpretq_s8_s64(vld1q_dup_s64((const int64_t *) (qb +  8)));
        q8_2 = vreinterpretq_s8_s64(vld1q_dup_s64((const int64_t *) (qb + 16)));
        q8_3 = vreinterpretq_s8_s64(vld1q_dup_s64((const int64_t *) (qb + 24)));
        q8_4 = vreinterpretq_s8_s64(vld1q_dup_s64((const int64_t *) (qb + 32)));
        q8_5 = vreinterpretq_s8_s64(vld1q_dup_s64((const int64_t *) (qb + 40)));
        q8_6 = vreinterpretq_s8_s64(vld1q_dup_s64((const int64_t *) (qb + 48)));
        q8_7 = vreinterpretq_s8_s64(vld1q_dup_s64((const int64_t *) (qb + 56)));
    }

    int16x8_t mins0, sc0, mins1, sc1;
    oxe_q5k_decode_scales_reg(&wb.scales[SB * 24 +  0], mins0, sc0);
    oxe_q5k_decode_scales_reg(&wb.scales[SB * 24 + 12], mins1, sc1);

    const uint8_t * q5 = wb.qs + SB * QK_K;
    const uint8_t * qh = wb.qh;
    auto dot_cp = [&](int cp, int32x4_t & lo, int32x4_t & hi) {
        const uint8x16_t v0 = vld1q_u8(q5 + 16 * cp +   0);
        const uint8x16_t v1 = vld1q_u8(q5 + 16 * cp +  64);
        const uint8x16_t v2 = vld1q_u8(q5 + 16 * cp + 128);
        const uint8x16_t v3 = vld1q_u8(q5 + 16 * cp + 192);

        uint8x16_t h0 = vld1q_u8(qh + 16 * cp +   0);
        uint8x16_t h1 = vld1q_u8(qh + 16 * cp +  64);
        uint8x16_t h2 = vld1q_u8(qh + 16 * cp + 128);
        uint8x16_t h3 = vld1q_u8(qh + 16 * cp + 192);
        if constexpr (SB > 0) {
            h0 = vshrq_n_u8(h0, 2 * SB);
            h1 = vshrq_n_u8(h1, 2 * SB);
            h2 = vshrq_n_u8(h2, 2 * SB);
            h3 = vshrq_n_u8(h3, 2 * SB);
        }

        lo = vdotq_s32(vz, vreinterpretq_s8_u8(vsliq_n_u8(vandq_u8(v0, m4b), vandq_u8(h0, mone), 4)), q8_0);
        lo = vdotq_s32(lo, vreinterpretq_s8_u8(vsliq_n_u8(vandq_u8(v1, m4b), vandq_u8(h1, mone), 4)), q8_1);
        lo = vdotq_s32(lo, vreinterpretq_s8_u8(vsliq_n_u8(vandq_u8(v2, m4b), vandq_u8(h2, mone), 4)), q8_2);
        lo = vdotq_s32(lo, vreinterpretq_s8_u8(vsliq_n_u8(vandq_u8(v3, m4b), vandq_u8(h3, mone), 4)), q8_3);

        hi = vdotq_s32(vz, vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(v0, 4), vshlq_n_u8(vandq_u8(h0, mtwo), 3))), q8_4);
        hi = vdotq_s32(hi, vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(v1, 4), vshlq_n_u8(vandq_u8(h1, mtwo), 3))), q8_5);
        hi = vdotq_s32(hi, vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(v2, 4), vshlq_n_u8(vandq_u8(h2, mtwo), 3))), q8_6);
        hi = vdotq_s32(hi, vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(v3, 4), vshlq_n_u8(vandq_u8(h3, mtwo), 3))), q8_7);
    };

    int32x4_t lo0, hi0, lo1, hi1;
    dot_cp(0, lo0, hi0);
    dot_cp(1, lo1, hi1);
    acc0 = vfmaq_f32(acc0, sb_scale_0, vcvtq_f32_s32(vmulq_s32(vmovl_s16(vget_low_s16(sc0)), vpaddq_s32(lo0, lo1))));
    acc0 = vfmaq_f32(acc0, sb_scale_0, vcvtq_f32_s32(vmulq_s32(vmovl_s16(vget_low_s16(sc1)), vpaddq_s32(hi0, hi1))));
    int32x4_t bias0 = vmull_laneq_s16(vget_low_s16(mins0), bsums, 2 * SB + 0);
    bias0           = vmlal_laneq_s16(bias0, vget_low_s16(mins1), bsums, 2 * SB + 1);
    acc0            = vmlsq_f32(acc0, sb_min_0, vcvtq_f32_s32(bias0));

    int32x4_t lo2, hi2, lo3, hi3;
    dot_cp(2, lo2, hi2);
    dot_cp(3, lo3, hi3);
    acc1 = vfmaq_f32(acc1, sb_scale_1, vcvtq_f32_s32(vmulq_s32(vmovl_s16(vget_high_s16(sc0)), vpaddq_s32(lo2, lo3))));
    acc1 = vfmaq_f32(acc1, sb_scale_1, vcvtq_f32_s32(vmulq_s32(vmovl_s16(vget_high_s16(sc1)), vpaddq_s32(hi2, hi3))));
    int32x4_t bias1 = vmull_laneq_s16(vget_high_s16(mins0), bsums, 2 * SB + 0);
    bias1           = vmlal_laneq_s16(bias1, vget_high_s16(mins1), bsums, 2 * SB + 1);
    acc1            = vmlsq_f32(acc1, sb_min_1, vcvtq_f32_s32(bias1));
}

// Dedicated 1-lane Q5_K 8x8 GEMV: hoists bsums pairwise-add and duplicated q8 pairs once per
// call (<= 16.5 KiB in L1 for K <= 8192), keeps mins/scales/bsums in NEON registers (no stack
// bounce), avoids keeping 16 qh vectors live across sub-blocks, prefetches next super-block /
// row-group, and is bit-identical to ggml_gemv_q5_K_8x8_q8_K.
static void oxe_vl_q5k_1lane_impl(int n, float * s0, const void * vx, const void * vy0, int nc) {
    const int          nb   = n / QK_K;
    const uint8x16_t   m4b  = vdupq_n_u8(0x0f);
    const uint8x16_t   mone = vdupq_n_u8(1);
    const uint8x16_t   mtwo = vdupq_n_u8(2);
    const int32x4_t    vz   = vdupq_n_s32(0);
    const block_q8_K * y0   = (const block_q8_K *) vy0;

    constexpr int MAX_PRE_NB = 32;
    alignas(64) int16_t bsums_pre[MAX_PRE_NB][8];
    alignas(64) int8_t  q8_pre[MAX_PRE_NB][4][8][16];
    const bool use_pre = (nb <= MAX_PRE_NB);
    if (nb > 48) {
        oxe_vl_forbid_fallback("oxe_vl_q5k_1lane_fallback");
    }
    if (use_pre) {
        for (int b = 0; b < nb; b++) {
            const int16x8_t bs = vpaddq_s16(vld1q_s16(y0[b].bsums), vld1q_s16(y0[b].bsums + 8));
            vst1q_s16(bsums_pre[b], bs);
            for (int sb = 0; sb < 4; sb++) {
                const int8_t * qb = y0[b].qs + sb * 64;
                for (int i = 0; i < 8; i++) {
                    vst1q_s8(q8_pre[b][sb][i], vreinterpretq_s8_s64(vld1q_dup_s64((const int64_t *) (qb + i * 8))));
                }
            }
        }
    }

    const int ng = nc / 8;
    const block_q5_Kx8 * w_base = (const block_q5_Kx8 *) vx;
    const size_t total_blocks = (size_t) ng * nb;
    if (total_blocks > 1) {
        oxe_vl_prfm_block_strm<sizeof(block_q5_Kx8), 256>(w_base + 1);
    }
    if (nb <= 2 && total_blocks > 2) {
        oxe_vl_prfm_block_strm<sizeof(block_q5_Kx8), 256>(w_base + 2);
    }
    for (int x = 0; x < ng; x++) {
        const block_q5_Kx8 * w = w_base + (size_t) x * nb;
        float32x4_t acc0 = vdupq_n_f32(0);
        float32x4_t acc1 = vdupq_n_f32(0);

        for (int b = 0; b < nb; b++) {
            const size_t idx = (size_t) x * nb + b;
            if (idx + 2 < total_blocks) {
                oxe_vl_prfm_block_strm<sizeof(block_q5_Kx8), 256>(w_base + idx + 2);
            }
            if (nb <= 2 && b == 0 && (size_t) (x + 2) * nb < total_blocks) {
                oxe_vl_prfm_block_strm<sizeof(block_q5_Kx8), 256>(w_base + (size_t) (x + 2) * nb);
            }
            const float32x4_t q8_d       = vdupq_n_f32(y0[b].d);
            const float32x4_t sb_scale_0 = vmulq_f32(vcvt_f32_f16(vld1_f16((const __fp16 *) w[b].d)),        q8_d);
            const float32x4_t sb_scale_1 = vmulq_f32(vcvt_f32_f16(vld1_f16((const __fp16 *) w[b].d + 4)),    q8_d);
            const float32x4_t sb_min_0   = vmulq_f32(vcvt_f32_f16(vld1_f16((const __fp16 *) w[b].dmin)),     q8_d);
            const float32x4_t sb_min_1   = vmulq_f32(vcvt_f32_f16(vld1_f16((const __fp16 *) w[b].dmin + 4)), q8_d);
            const int16x8_t   bsums      = use_pre
                ? vld1q_s16(bsums_pre[b])
                : vpaddq_s16(vld1q_s16(y0[b].bsums), vld1q_s16(y0[b].bsums + 8));

            const int8_t * qs_b = y0[b].qs;
            oxe_vl_q5k_1lane_sb<0>(w[b], use_pre ? q8_pre[b][0] : nullptr, qs_b, m4b, mone, mtwo, vz, sb_scale_0, sb_scale_1, sb_min_0, sb_min_1, bsums, acc0, acc1);
            oxe_vl_q5k_1lane_sb<1>(w[b], use_pre ? q8_pre[b][1] : nullptr, qs_b, m4b, mone, mtwo, vz, sb_scale_0, sb_scale_1, sb_min_0, sb_min_1, bsums, acc0, acc1);
            oxe_vl_q5k_1lane_sb<2>(w[b], use_pre ? q8_pre[b][2] : nullptr, qs_b, m4b, mone, mtwo, vz, sb_scale_0, sb_scale_1, sb_min_0, sb_min_1, bsums, acc0, acc1);
            oxe_vl_q5k_1lane_sb<3>(w[b], use_pre ? q8_pre[b][3] : nullptr, qs_b, m4b, mone, mtwo, vz, sb_scale_0, sb_scale_1, sb_min_0, sb_min_1, bsums, acc0, acc1);
        }
        vst1q_f32(s0 + x * 8,     acc0);
        vst1q_f32(s0 + x * 8 + 4, acc1);
    }
}

template <int NP, int MAX_PRE_NB, bool USE_PRE>
OXE_VL_INLINE void oxe_vl_q5k_run_body(int n, float * const * s, const void * vx, const void * const * vy, int nl, int nc) {
    const int        nb   = n / QK_K;
    const uint8x16_t m4b  = vdupq_n_u8(0x0f);
    const uint8x16_t mone = vdupq_n_u8(1);
    const uint8x16_t mtwo = vdupq_n_u8(2);
    const block_q8_K * ya[NP];
    const block_q8_K * yb[NP];
    float *            oa[NP];
    float *            ob[NP];
    for (int p = 0; p < NP; p++) {
        const int la = 2 * p, lb = 2 * p + 1;
        ya[p] = (const block_q8_K *) vy[la];
        yb[p] = (const block_q8_K *) vy[lb < nl ? lb : la];
        oa[p] = s[la];
        ob[p] = lb < nl ? s[lb] : nullptr;
    }
    // Hoist activation-pair interleaving + bsum reduction + scale zips out of the nc/8 row-group loop:
    // small-K (`nb <= 16`) keeps a compact L1 stack frame; large-K (`16 < nb <= 48`) runs in a separate
    // noinline frame (`MAX_PRE_NB = 48`, <= 217 KiB at NP=8).
    struct EmptyPre {};
    struct HoistedPre {
        alignas(64) int8_t      x[MAX_PRE_NB][4][NP][8][16];
        alignas(64) int32_t     bsz[MAX_PRE_NB][NP][8];
        alignas(64) float32x4_t xd[MAX_PRE_NB][NP];
    };
    typename std::conditional<USE_PRE, HoistedPre, EmptyPre>::type pre;
    if constexpr (USE_PRE) {
        for (int b = 0; b < nb; b++) {
            for (int p = 0; p < NP; p++) {
                const float32x2_t dab = vset_lane_f32(yb[p][b].d, vdup_n_f32(ya[p][b].d), 1);
                pre.xd[b][p]          = vcombine_f32(dab, dab);
                const int16x8_t ba = vpaddq_s16(vld1q_s16(ya[p][b].bsums), vld1q_s16(ya[p][b].bsums + 8));
                const int16x8_t bb = vpaddq_s16(vld1q_s16(yb[p][b].bsums), vld1q_s16(yb[p][b].bsums + 8));
                vst1q_s32(pre.bsz[b][p],     vreinterpretq_s32_s16(vzip1q_s16(ba, bb)));
                vst1q_s32(pre.bsz[b][p] + 4, vreinterpretq_s32_s16(vzip2q_s16(ba, bb)));
                for (int sb = 0; sb < 4; sb++) {
                    const int8_t * qa = ya[p][b].qs + sb * 64;
                    const int8_t * qb = yb[p][b].qs + sb * 64;
                    for (int k = 0; k < 8; k++) {
                        vst1q_s8(pre.x[b][sb][p][k], oxe_vl_x(qa + 8 * k, qb + 8 * k));
                    }
                }
            }
        }
    }
    const int ng = nc / 8;
    const block_q5_Kx8 * w_base = (const block_q5_Kx8 *) vx;
    const size_t total_blocks = (size_t) ng * nb;
    if (total_blocks > 1) {
        oxe_vl_prfm_block_strm<sizeof(block_q5_Kx8), 256>(w_base + 1);
    }
    if (nb <= 2 && total_blocks > 2) {
        oxe_vl_prfm_block_strm<sizeof(block_q5_Kx8), 256>(w_base + 2);
    }
    constexpr bool ACCF_IN_MEM = (NP >= 4);
    for (int x = 0; x < ng; x++) {
        const block_q5_Kx8 * w = w_base + (size_t) x * nb;
        float32x4_t accf[!ACCF_IN_MEM ? NP : 1][4];
        alignas(64) float accf_mem[ACCF_IN_MEM ? NP : 1][4][4];
        if constexpr (ACCF_IN_MEM) {
            for (int p = 0; p < NP; p++) {
                for (int q = 0; q < 4; q++) {
                    vst1q_f32(accf_mem[p][q], vdupq_n_f32(0));
                }
            }
        } else {
            for (int p = 0; p < NP; p++) {
                for (int q = 0; q < 4; q++) {
                    accf[p][q] = vdupq_n_f32(0);
                }
            }
        }
        for (int b = 0; b < nb; b++) {
            const size_t idx = (size_t) x * nb + b;
            if (idx + 2 < total_blocks) {
                oxe_vl_prfm_block_strm<sizeof(block_q5_Kx8), 256>(w_base + idx + 2);
            }
            if (nb <= 2 && b == 0 && (size_t) (x + 2) * nb < total_blocks) {
                oxe_vl_prfm_block_strm<sizeof(block_q5_Kx8), 256>(w_base + (size_t) (x + 2) * nb);
            }
            if constexpr (ACCF_IN_MEM) {
                asm volatile("" : "+m"(accf_mem));
            }
            const float32x4_t wd0 = vcvt_f32_f16(vld1_f16((const __fp16 *) w[b].d));         // d of rows 0..3
            const float32x4_t wd1 = vcvt_f32_f16(vld1_f16((const __fp16 *) w[b].d + 4));     // rows 4..7
            const float32x4_t wm0 = vcvt_f32_f16(vld1_f16((const __fp16 *) w[b].dmin));
            const float32x4_t wm1 = vcvt_f32_f16(vld1_f16((const __fp16 *) w[b].dmin + 4));
            const float32x4_t wdq[4] = { oxe_vl_rr_lo(wd0), oxe_vl_rr_hi(wd0), oxe_vl_rr_lo(wd1), oxe_vl_rr_hi(wd1) };
            const float32x4_t wmq[4] = { oxe_vl_rr_lo(wm0), oxe_vl_rr_hi(wm0), oxe_vl_rr_lo(wm1), oxe_vl_rr_hi(wm1) };

            struct LocalStage {
                alignas(16) float32x4_t xd[NP];
                alignas(16) int32_t     bsz[NP][8];
                alignas(16) int8_t      xp[4][NP][8][16];
            };
            typename std::conditional<USE_PRE, EmptyPre, LocalStage>::type loc;
            const float32x4_t * xd;
            const int32_t (*bsz)[8];
            const int8_t (*xp_blk)[NP][8][16];
            if constexpr (USE_PRE) {
                xd     = pre.xd[b];
                bsz    = pre.bsz[b];
                xp_blk = pre.x[b];
            } else {
                for (int p = 0; p < NP; p++) {
                    const float32x2_t dab = vset_lane_f32(yb[p][b].d, vdup_n_f32(ya[p][b].d), 1);
                    loc.xd[p]             = vcombine_f32(dab, dab);
                    const int16x8_t ba    = vpaddq_s16(vld1q_s16(ya[p][b].bsums), vld1q_s16(ya[p][b].bsums + 8));
                    const int16x8_t bb    = vpaddq_s16(vld1q_s16(yb[p][b].bsums), vld1q_s16(yb[p][b].bsums + 8));
                    vst1q_s32(loc.bsz[p],     vreinterpretq_s32_s16(vzip1q_s16(ba, bb)));
                    vst1q_s32(loc.bsz[p] + 4, vreinterpretq_s32_s16(vzip2q_s16(ba, bb)));
                }
                for (int sb = 0; sb < 4; sb++) {
                    for (int p = 0; p < NP; p++) {
                        const int8_t * qa = ya[p][b].qs + sb * 64;
                        const int8_t * qb = yb[p][b].qs + sb * 64;
                        for (int k = 0; k < 8; k++) {
                            vst1q_s8(loc.xp[sb][p][k], oxe_vl_x(qa + 8 * k, qb + 8 * k));
                        }
                    }
                }
                xd     = loc.xd;
                bsz    = loc.bsz;
                xp_blk = loc.xp;
            }

            alignas(16) int16_t sc_q[4][8][4];
            alignas(16) int16_t mn_q[4][8][4];
            for (int j = 0; j < 8; j++) {
                int16x8_t mv, sv;
                oxe_q5k_decode_scales_reg(&w[b].scales[j * 12], mv, sv);
                const int16x8_t m0 = vzip1q_s16(mv, mv), m1 = vzip2q_s16(mv, mv);
                const int16x8_t s0 = vzip1q_s16(sv, sv), s1 = vzip2q_s16(sv, sv);
                vst1_s16(mn_q[0][j], vget_low_s16(m0));
                vst1_s16(mn_q[1][j], vget_high_s16(m0));
                vst1_s16(mn_q[2][j], vget_low_s16(m1));
                vst1_s16(mn_q[3][j], vget_high_s16(m1));
                vst1_s16(sc_q[0][j], vget_low_s16(s0));
                vst1_s16(sc_q[1][j], vget_high_s16(s0));
                vst1_s16(sc_q[2][j], vget_low_s16(s1));
                vst1_s16(sc_q[3][j], vget_high_s16(s1));
            }

            alignas(16) float sbs_mem[NP][4];
            alignas(16) float sbm_mem[NP][4];
            for (int q = 0; q < 4; q++) {
                float32x4_t acc_q[NP];
                const float32x4_t wdq_q = wdq[q];
                const float32x4_t wmq_q = wmq[q];
                for (int p = 0; p < NP; p++) {
                    if constexpr (ACCF_IN_MEM) {
                        acc_q[p] = vld1q_f32(accf_mem[p][q]);
                    } else {
                        acc_q[p] = accf[p][q];
                    }
                    vst1q_f32(sbs_mem[p], vmulq_f32(wdq_q, xd[p]));
                    vst1q_f32(sbm_mem[p], vmulq_f32(wmq_q, xd[p]));
                }
                if constexpr (ACCF_IN_MEM) {
                    asm volatile("" : "+m"(sbs_mem), "+m"(sbm_mem));
                }
                uint8x16_t qh[4];
                for (int j = 0; j < 4; j++) {
                    qh[j] = vld1q_u8(w[b].qh + 16 * q + 64 * j);
                }
#pragma GCC unroll 0
                for (int sb = 0; sb < 4; sb++) {
                    const uint8_t * qs = w[b].qs + sb * QK_K + 16 * q;
                    uint8x16_t      v[4];
                    int8x16_t       Wl[4];
                    for (int j = 0; j < 4; j++) {
                        v[j]  = vld1q_u8(qs + 64 * j);
                        Wl[j] = vreinterpretq_s8_u8(vsliq_n_u8(vandq_u8(v[j], m4b), vandq_u8(qh[j], mone), 4));
                    }
                    const int32x4_t sc_lo_q = vmovl_s16(vld1_s16(sc_q[q][2 * sb]));
                    for (int p = 0; p < NP; p++) {
                        int32x4_t lo = vmmlaq_s32(vdupq_n_s32(0), Wl[0], vld1q_s8(xp_blk[sb][p][0]));
                        lo           = vmmlaq_s32(lo, Wl[1], vld1q_s8(xp_blk[sb][p][1]));
                        lo           = vmmlaq_s32(lo, Wl[2], vld1q_s8(xp_blk[sb][p][2]));
                        lo           = vmmlaq_s32(lo, Wl[3], vld1q_s8(xp_blk[sb][p][3]));
                        const float32x4_t f_lo = vcvtq_f32_s32(vmulq_s32(sc_lo_q, lo));
                        acc_q[p]               = vfmaq_f32(acc_q[p], vld1q_f32(sbs_mem[p]), f_lo);
                    }
                    asm volatile("" : "+w"(acc_q[0]));
                    int8x16_t Wh[4];
                    for (int j = 0; j < 4; j++) {
                        const uint8x16_t hbit_hi = vshlq_n_u8(vandq_u8(qh[j], mtwo), 3);
                        Wh[j] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(v[j], 4), hbit_hi));
                        qh[j] = vshrq_n_u8(qh[j], 2);
                    }
                    const int32x4_t sc_hi_q = vmovl_s16(vld1_s16(sc_q[q][2 * sb + 1]));
                    for (int p = 0; p < NP; p++) {
                        int32x4_t hi = vmmlaq_s32(vdupq_n_s32(0), Wh[0], vld1q_s8(xp_blk[sb][p][4]));
                        hi           = vmmlaq_s32(hi, Wh[1], vld1q_s8(xp_blk[sb][p][5]));
                        hi           = vmmlaq_s32(hi, Wh[2], vld1q_s8(xp_blk[sb][p][6]));
                        hi           = vmmlaq_s32(hi, Wh[3], vld1q_s8(xp_blk[sb][p][7]));
                        const float32x4_t f_hi = vcvtq_f32_s32(vmulq_s32(sc_hi_q, hi));
                        acc_q[p]               = vfmaq_f32(acc_q[p], vld1q_f32(sbs_mem[p]), f_hi);
                    }
                    const int16x4_t mn_lo_q = vld1_s16(mn_q[q][2 * sb]);
                    const int16x4_t mn_hi_q = vld1_s16(mn_q[q][2 * sb + 1]);
                    for (int p = 0; p < NP; p++) {
                        const int16x4_t bs_lo = vreinterpret_s16_s32(vdup_n_s32(bsz[p][2 * sb]));
                        const int16x4_t bs_hi = vreinterpret_s16_s32(vdup_n_s32(bsz[p][2 * sb + 1]));
                        int32x4_t       bias  = vmull_s16(bs_lo, mn_lo_q);
                        bias                  = vmlal_s16(bias, bs_hi, mn_hi_q);
                        acc_q[p]              = vmlsq_f32(acc_q[p], vld1q_f32(sbm_mem[p]), vcvtq_f32_s32(bias));
                    }
                }
                for (int p = 0; p < NP; p++) {
                    if constexpr (ACCF_IN_MEM) {
                        vst1q_f32(accf_mem[p][q], acc_q[p]);
                    } else {
                        accf[p][q] = acc_q[p];
                    }
                }
            }
        }
        for (int p = 0; p < NP; p++) {
            if constexpr (ACCF_IN_MEM) {
                float32x4_t af[4] = { vld1q_f32(accf_mem[p][0]), vld1q_f32(accf_mem[p][1]),
                                      vld1q_f32(accf_mem[p][2]), vld1q_f32(accf_mem[p][3]) };
                oxe_vl_store8(af, oa[p] + x * 8, ob[p] ? ob[p] + x * 8 : nullptr);
            } else {
                oxe_vl_store8(accf[p], oa[p] + x * 8, ob[p] ? ob[p] + x * 8 : nullptr);
            }
        }
    }
}

template <int NP>
static __attribute__((noinline)) void oxe_vl_q5k_run_small(int n, float * const * s, const void * vx, const void * const * vy, int nl, int nc) {
    oxe_vl_q5k_run_body<NP, 16, true>(n, s, vx, vy, nl, nc);
}

template <int NP>
static __attribute__((noinline)) void oxe_vl_q5k_run_large_k(int n, float * const * s, const void * vx, const void * const * vy, int nl, int nc) {
    oxe_vl_q5k_run_body<NP, 48, true>(n, s, vx, vy, nl, nc);
}

template <int NP>
static __attribute__((noinline)) void oxe_vl_q5k_run_fallback(int n, float * const * s, const void * vx, const void * const * vy, int nl, int nc) {
    oxe_vl_q5k_run_body<NP, 1, false>(n, s, vx, vy, nl, nc);
}

template <int NP>
static void oxe_vl_q5k_run(int n, float * const * s, const void * vx, const void * const * vy, int nl, int nc) {
    const int nb = n / QK_K;
    if (nb <= 16) {
        oxe_vl_q5k_run_small<NP>(n, s, vx, vy, nl, nc);
    } else if (nb <= 48) {
        oxe_vl_q5k_run_large_k<NP>(n, s, vx, vy, nl, nc);
    } else {
        oxe_vl_forbid_fallback("oxe_vl_q5k_run_fallback");
        oxe_vl_q5k_run_fallback<NP>(n, s, vx, vy, nl, nc);
    }
}

}  // namespace

static void oxe_vl_gemv_q5_K(int n, float * const * s, const void * vx, const void * const * vy, int nl, int nc) {
    if (nl == 1) {
        oxe_vl_q5k_1lane_impl(n, s[0], vx, vy[0], nc);
    } else if (nl <= 2) {
        oxe_vl_q5k_run<1>(n, s, vx, vy, nl, nc);
    } else if (nl <= 4) {
        oxe_vl_q5k_run<2>(n, s, vx, vy, nl, nc);
    } else if (nl <= 6) {
        oxe_vl_q5k_run<3>(n, s, vx, vy, nl, nc);
    } else if (nl <= 8) {
        oxe_vl_q5k_run<4>(n, s, vx, vy, nl, nc);
    } else if (nl <= 10) {
        oxe_vl_q5k_run<5>(n, s, vx, vy, nl, nc);
    } else if (nl <= 12) {
        oxe_vl_q5k_run<6>(n, s, vx, vy, nl, nc);
    } else if (nl <= 14) {
        oxe_vl_q5k_run<7>(n, s, vx, vy, nl, nc);
    } else {
        oxe_vl_q5k_run<8>(n, s, vx, vy, nl, nc);
    }
}
#endif  // KERNELS_SYS_Q4K_ASM
