// oxe_vl_q4k.inc: lane GEMV for Q4_K 8x8 (see oxe_vl.inc for the contract and the lane layout).
// Reference: ggml_gemv_q4_K_8x8_q8_K (dotprod branch). Per (lane, row), per 256-block, per 64-weight
// step sb = 0..3 the reference does, with I_lo / I_hi the int32 dots of the two 32-weight sub-blocks:
//     acc = vfmaq_f32(acc, d_w * d_x, f32(scale_lo * I_lo))
//     acc = vfmaq_f32(acc, d_w * d_x, f32(scale_hi * I_hi))
// and once per block, with B = sum over the 8 sub-blocks of min * bsum:
//     acc = vmlsq_f32(acc, f32(B), dmin_w * d_x)
//
// Register-pressure discipline: keep live Q-registers <= 32 even at NP=3 (6 lanes) by staging
// pre-interleaved activation pairs in an L1 stack tile (128 B/pair), computing d_w*d_x on the fly
// per row pair, and deferring the per-block min-bias accumulation out of the inner dot loop.

namespace {

OXE_VL_INLINE void oxe_q4k_decode_scales_reg(const uint8_t * scales_in, int16x8_t & out_mins, int16x8_t & out_scales) {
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
OXE_VL_INLINE void oxe_vl_q4k_1lane_sb(const block_q4_Kx8 & wb,
                                       const int8_t (*q8_pre_sb)[16],
                                       const int8_t * q8_qs_base,
                                       const uint8x16_t m4b,
                                       const int32x4_t vz,
                                       const float32x4_t sb_scale_0,
                                       const float32x4_t sb_scale_1,
                                       const int16x8_t bsums,
                                       float32x4_t & acc0,
                                       float32x4_t & acc1,
                                       int32x4_t & bias_acc0,
                                       int32x4_t & bias_acc1) {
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
    oxe_q4k_decode_scales_reg(&wb.scales[SB * 24 +  0], mins0, sc0);
    oxe_q4k_decode_scales_reg(&wb.scales[SB * 24 + 12], mins1, sc1);

    const uint8_t * q4 = wb.qs + SB * QK_K;
    int32x4_t acc_lo[4];
    int32x4_t acc_hi[4];
    for (int cp = 0; cp < 4; cp++) {
        const uint8x16_t v0 = vld1q_u8(q4 + 16 * cp);
        const uint8x16_t v1 = vld1q_u8(q4 + 16 * cp + 64);
        const uint8x16_t v2 = vld1q_u8(q4 + 16 * cp + 128);
        const uint8x16_t v3 = vld1q_u8(q4 + 16 * cp + 192);

        int32x4_t lo = vdotq_s32(vz, vreinterpretq_s8_u8(vandq_u8(v0, m4b)), q8_0);
        int32x4_t hi = vdotq_s32(vz, vreinterpretq_s8_u8(vshrq_n_u8(v0, 4)), q8_4);
        lo           = vdotq_s32(lo, vreinterpretq_s8_u8(vandq_u8(v1, m4b)), q8_1);
        hi           = vdotq_s32(hi, vreinterpretq_s8_u8(vshrq_n_u8(v1, 4)), q8_5);
        lo           = vdotq_s32(lo, vreinterpretq_s8_u8(vandq_u8(v2, m4b)), q8_2);
        hi           = vdotq_s32(hi, vreinterpretq_s8_u8(vshrq_n_u8(v2, 4)), q8_6);
        lo           = vdotq_s32(lo, vreinterpretq_s8_u8(vandq_u8(v3, m4b)), q8_3);
        hi           = vdotq_s32(hi, vreinterpretq_s8_u8(vshrq_n_u8(v3, 4)), q8_7);
        acc_lo[cp]   = lo;
        acc_hi[cp]   = hi;
    }

    acc0 = vfmaq_f32(acc0, sb_scale_0, vcvtq_f32_s32(vmulq_s32(vmovl_s16(vget_low_s16(sc0)),  vpaddq_s32(acc_lo[0], acc_lo[1]))));
    acc0 = vfmaq_f32(acc0, sb_scale_0, vcvtq_f32_s32(vmulq_s32(vmovl_s16(vget_low_s16(sc1)),  vpaddq_s32(acc_hi[0], acc_hi[1]))));
    acc1 = vfmaq_f32(acc1, sb_scale_1, vcvtq_f32_s32(vmulq_s32(vmovl_s16(vget_high_s16(sc0)), vpaddq_s32(acc_lo[2], acc_lo[3]))));
    acc1 = vfmaq_f32(acc1, sb_scale_1, vcvtq_f32_s32(vmulq_s32(vmovl_s16(vget_high_s16(sc1)), vpaddq_s32(acc_hi[2], acc_hi[3]))));

    bias_acc0 = vmlal_laneq_s16(bias_acc0, vget_low_s16(mins0),  bsums, 2 * SB + 0);
    bias_acc0 = vmlal_laneq_s16(bias_acc0, vget_low_s16(mins1),  bsums, 2 * SB + 1);
    bias_acc1 = vmlal_laneq_s16(bias_acc1, vget_high_s16(mins0), bsums, 2 * SB + 0);
    bias_acc1 = vmlal_laneq_s16(bias_acc1, vget_high_s16(mins1), bsums, 2 * SB + 1);
}

// Dedicated 1-lane Q4_K 8x8 GEMV: hoists bsums pairwise-add and duplicated q8 pairs once per
// call (<= 16.5 KiB in L1 for K <= 8192), keeps mins/scales/bsums in NEON registers (no stack
// bounce), prefetches next super-block / row-group, and is bit-identical to ggml_gemv_q4_K_8x8_q8_K.
static void oxe_vl_q4k_1lane_impl(int n, float * s0, const void * vx, const void * vy0, int nc) {
    const int          nb  = n / QK_K;
    const uint8x16_t   m4b = vdupq_n_u8(0x0f);
    const int32x4_t    vz  = vdupq_n_s32(0);
    const block_q8_K * y0  = (const block_q8_K *) vy0;

    constexpr int MAX_PRE_NB = 32;
    alignas(64) int16_t bsums_pre[MAX_PRE_NB][8];
    alignas(64) int8_t  q8_pre[MAX_PRE_NB][4][8][16];
    const bool use_pre = (nb <= MAX_PRE_NB);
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
    for (int x = 0; x < ng; x++) {
        const block_q4_Kx8 * w = (const block_q4_Kx8 *) vx + (size_t) x * nb;
        float32x4_t acc0 = vdupq_n_f32(0);
        float32x4_t acc1 = vdupq_n_f32(0);

        for (int b = 0; b < nb; b++) {
            if (b + 1 < nb) {
                __builtin_prefetch(&w[b + 1], 0, 1);
                __builtin_prefetch((const uint8_t *) &w[b + 1] + 512, 0, 1);
            } else if (x + 1 < ng) {
                const block_q4_Kx8 * wn = (const block_q4_Kx8 *) vx + (size_t) (x + 1) * nb;
                __builtin_prefetch(wn, 0, 1);
                __builtin_prefetch((const uint8_t *) wn + 512, 0, 1);
            }
            const float32x4_t q8_d       = vdupq_n_f32(y0[b].d);
            const float32x4_t sb_scale_0 = vmulq_f32(vcvt_f32_f16(vld1_f16((const __fp16 *) w[b].d)),     q8_d);
            const float32x4_t sb_scale_1 = vmulq_f32(vcvt_f32_f16(vld1_f16((const __fp16 *) w[b].d + 4)), q8_d);
            const int16x8_t   bsums      = use_pre
                ? vld1q_s16(bsums_pre[b])
                : vpaddq_s16(vld1q_s16(y0[b].bsums), vld1q_s16(y0[b].bsums + 8));

            int32x4_t bias_acc0 = vz;
            int32x4_t bias_acc1 = vz;
            const int8_t * qs_b = y0[b].qs;

            oxe_vl_q4k_1lane_sb<0>(w[b], use_pre ? q8_pre[b][0] : nullptr, qs_b, m4b, vz, sb_scale_0, sb_scale_1, bsums, acc0, acc1, bias_acc0, bias_acc1);
            oxe_vl_q4k_1lane_sb<1>(w[b], use_pre ? q8_pre[b][1] : nullptr, qs_b, m4b, vz, sb_scale_0, sb_scale_1, bsums, acc0, acc1, bias_acc0, bias_acc1);
            oxe_vl_q4k_1lane_sb<2>(w[b], use_pre ? q8_pre[b][2] : nullptr, qs_b, m4b, vz, sb_scale_0, sb_scale_1, bsums, acc0, acc1, bias_acc0, bias_acc1);
            oxe_vl_q4k_1lane_sb<3>(w[b], use_pre ? q8_pre[b][3] : nullptr, qs_b, m4b, vz, sb_scale_0, sb_scale_1, bsums, acc0, acc1, bias_acc0, bias_acc1);

            const float32x4_t sb_min_0 = vmulq_f32(vcvt_f32_f16(vld1_f16((const __fp16 *) w[b].dmin)),     q8_d);
            const float32x4_t sb_min_1 = vmulq_f32(vcvt_f32_f16(vld1_f16((const __fp16 *) w[b].dmin + 4)), q8_d);
            acc0 = vmlsq_f32(acc0, vcvtq_f32_s32(bias_acc0), sb_min_0);
            acc1 = vmlsq_f32(acc1, vcvtq_f32_s32(bias_acc1), sb_min_1);
        }
        vst1q_f32(s0 + x * 8,     acc0);
        vst1q_f32(s0 + x * 8 + 4, acc1);
    }
}

template <int NP>
static void oxe_vl_q4k_run(int n, float * const * s, const void * vx, const void * const * vy, int nl, int nc) {
    const int        nb  = n / QK_K;
    const uint8x16_t m4b = vdupq_n_u8(0x0f);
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
    // Hoist activation-pair interleaving + bsum reduction out of the nc/8 row-group loop
    // (<= 24 KiB L1D for nb <= 16): eliminates per-row-group oxe_vl_x zips & vpaddq_s16.
    alignas(64) int8_t  x_pre[16][4][NP][8][16];
    alignas(64) int32_t bsz_pre[16][NP][8];
    const bool use_pre = (nb <= 16);
    if (use_pre) {
        for (int b = 0; b < nb; b++) {
            for (int p = 0; p < NP; p++) {
                const int16x8_t ba = vpaddq_s16(vld1q_s16(ya[p][b].bsums), vld1q_s16(ya[p][b].bsums + 8));
                const int16x8_t bb = vpaddq_s16(vld1q_s16(yb[p][b].bsums), vld1q_s16(yb[p][b].bsums + 8));
                vst1q_s32(bsz_pre[b][p],     vreinterpretq_s32_s16(vzip1q_s16(ba, bb)));
                vst1q_s32(bsz_pre[b][p] + 4, vreinterpretq_s32_s16(vzip2q_s16(ba, bb)));
                for (int sb = 0; sb < QK_K / 64; sb++) {
                    const int8_t * qa = ya[p][b].qs + sb * 64;
                    const int8_t * qb = yb[p][b].qs + sb * 64;
                    for (int k = 0; k < 8; k++) {
                        vst1q_s8(x_pre[b][sb][p][k], oxe_vl_x(qa + 8 * k, qb + 8 * k));
                    }
                }
            }
        }
    }
    for (int x = 0; x < nc / 8; x++) {
        const block_q4_Kx8 * w = (const block_q4_Kx8 *) vx + (size_t) x * nb;
        float32x4_t accf[NP][4];
        for (int p = 0; p < NP; p++) {
            for (int q = 0; q < 4; q++) {
                accf[p][q] = vdupq_n_f32(0);
            }
        }
        for (int b = 0; b < nb; b++) {
            if (b + 1 < nb) {
                __builtin_prefetch(&w[b + 1], 0, 1);
            } else if (x + 1 < nc / 8) {
                __builtin_prefetch((const block_q4_Kx8 *) vx + (size_t) (x + 1) * nb, 0, 1);
            }
            const float32x4_t wd0 = vcvt_f32_f16(vld1_f16((const __fp16 *) w[b].d));         // d of rows 0..3
            const float32x4_t wd1 = vcvt_f32_f16(vld1_f16((const __fp16 *) w[b].d + 4));     // rows 4..7
            const float32x4_t wdq[4] = { oxe_vl_rr_lo(wd0), oxe_vl_rr_hi(wd0), oxe_vl_rr_lo(wd1), oxe_vl_rr_hi(wd1) };
            float32x4_t xd[NP];
            for (int p = 0; p < NP; p++) {
                const float32x2_t dab = vset_lane_f32(yb[p][b].d, vdup_n_f32(ya[p][b].d), 1);
                xd[p] = vcombine_f32(dab, dab);   // [d_a, d_b, d_a, d_b]
            }

            // Stage decoded 6-bit mins (8 sub-blocks x 8 rows = 128 B in L1) so bias stays out of
            // the hot SMMLA loop without re-decoding w[b].scales.
            int16_t mins_blk[8][8];

            for (int sb = 0; sb < QK_K / 64; sb++) {
                // 6-bit scales and mins of the two 32-weight sub-blocks of this step, rows 0..7
                int16x8_t mins[2];
                int16x8_t scales[2];
                for (int i = 0; i < 2; i++) {
                    int8_t aux[8];
                    decode_q_Kx8_6bit_scales(&w[b].scales[sb * 24 + i * 12], &mins[i], aux);
                    vst1q_s16(mins_blk[2 * sb + i], mins[i]);
                    scales[i] = vmovl_s8(vld1_s8(aux));
                }
                const int16x8_t sl0 = vzip1q_s16(scales[0], scales[0]), sl1 = vzip2q_s16(scales[0], scales[0]);
                const int16x8_t sh0 = vzip1q_s16(scales[1], scales[1]), sh1 = vzip2q_s16(scales[1], scales[1]);
                const int32x4_t sc_lo[4] = { vmovl_s16(vget_low_s16(sl0)), vmovl_high_s16(sl0), vmovl_s16(vget_low_s16(sl1)), vmovl_high_s16(sl1) };
                const int32x4_t sc_hi[4] = { vmovl_s16(vget_low_s16(sh0)), vmovl_high_s16(sh0), vmovl_s16(vget_low_s16(sh1)), vmovl_high_s16(sh1) };

                // Reuse hoisted activation pairs when nb <= 16, else stage into L1 stack tile.
                alignas(16) int8_t xp_local[NP][8][16];
                if (!use_pre) {
                    for (int p = 0; p < NP; p++) {
                        const int8_t * qa = ya[p][b].qs + sb * 64;
                        const int8_t * qb = yb[p][b].qs + sb * 64;
                        for (int k = 0; k < 8; k++) {
                            vst1q_s8(xp_local[p][k], oxe_vl_x(qa + 8 * k, qb + 8 * k));
                        }
                    }
                }
                const int8_t (*xp)[8][16] = use_pre ? x_pre[b][sb] : xp_local;

                const uint8_t * q4 = w[b].qs + sb * QK_K;
                for (int q = 0; q < 4; q++) {
                    const uint8x16_t v0 = vld1q_u8(q4 + 16 * q);
                    const uint8x16_t v1 = vld1q_u8(q4 + 16 * q + 64);
                    const uint8x16_t v2 = vld1q_u8(q4 + 16 * q + 128);
                    const uint8x16_t v3 = vld1q_u8(q4 + 16 * q + 192);

                    const int8x16_t l0 = vreinterpretq_s8_u8(vandq_u8(v0, m4b));
                    const int8x16_t l1 = vreinterpretq_s8_u8(vandq_u8(v1, m4b));
                    const int8x16_t l2 = vreinterpretq_s8_u8(vandq_u8(v2, m4b));
                    const int8x16_t l3 = vreinterpretq_s8_u8(vandq_u8(v3, m4b));
                    const int8x16_t h0 = vreinterpretq_s8_u8(vshrq_n_u8(v0, 4));
                    const int8x16_t h1 = vreinterpretq_s8_u8(vshrq_n_u8(v1, 4));
                    const int8x16_t h2 = vreinterpretq_s8_u8(vshrq_n_u8(v2, 4));
                    const int8x16_t h3 = vreinterpretq_s8_u8(vshrq_n_u8(v3, 4));

                    for (int p = 0; p < NP; p++) {
                        int32x4_t lo = vmmlaq_s32(vdupq_n_s32(0), l0, vld1q_s8(xp[p][0]));
                        int32x4_t hi = vmmlaq_s32(vdupq_n_s32(0), h0, vld1q_s8(xp[p][4]));
                        lo           = vmmlaq_s32(lo, l1, vld1q_s8(xp[p][1]));
                        hi           = vmmlaq_s32(hi, h1, vld1q_s8(xp[p][5]));
                        lo           = vmmlaq_s32(lo, l2, vld1q_s8(xp[p][2]));
                        hi           = vmmlaq_s32(hi, h2, vld1q_s8(xp[p][6]));
                        lo           = vmmlaq_s32(lo, l3, vld1q_s8(xp[p][3]));
                        hi           = vmmlaq_s32(hi, h3, vld1q_s8(xp[p][7]));
                        const float32x4_t sbs  = vmulq_f32(wdq[q], xd[p]);
                        const float32x4_t f_lo = vcvtq_f32_s32(vmulq_s32(sc_lo[q], lo));
                        accf[p][q]             = vfmaq_f32(accf[p][q], sbs, f_lo);
                        const float32x4_t f_hi = vcvtq_f32_s32(vmulq_s32(sc_hi[q], hi));
                        accf[p][q]             = vfmaq_f32(accf[p][q], sbs, f_hi);
                    }
                }
            }

            // Per-block min-bias term, applied once per block after all 4 sub-block pairs (bitwise exact).
            const float32x4_t wm0 = vcvt_f32_f16(vld1_f16((const __fp16 *) w[b].dmin));
            const float32x4_t wm1 = vcvt_f32_f16(vld1_f16((const __fp16 *) w[b].dmin + 4));
            const float32x4_t wmq[4] = { oxe_vl_rr_lo(wm0), oxe_vl_rr_hi(wm0), oxe_vl_rr_lo(wm1), oxe_vl_rr_hi(wm1) };
            for (int p = 0; p < NP; p++) {
                int32_t bsz_local[8];
                const int32_t * bsz;
                if (use_pre) {
                    bsz = bsz_pre[b][p];
                } else {
                    const int16x8_t ba = vpaddq_s16(vld1q_s16(ya[p][b].bsums), vld1q_s16(ya[p][b].bsums + 8));
                    const int16x8_t bb = vpaddq_s16(vld1q_s16(yb[p][b].bsums), vld1q_s16(yb[p][b].bsums + 8));
                    vst1q_s32(bsz_local,     vreinterpretq_s32_s16(vzip1q_s16(ba, bb)));
                    vst1q_s32(bsz_local + 4, vreinterpretq_s32_s16(vzip2q_s16(ba, bb)));
                    bsz = bsz_local;
                }
                int32x4_t bias0 = vdupq_n_s32(0), bias1 = vdupq_n_s32(0);
                int32x4_t bias2 = vdupq_n_s32(0), bias3 = vdupq_n_s32(0);
                for (int j = 0; j < 8; j++) {
                    const int16x8_t mv = vld1q_s16(mins_blk[j]);
                    const int16x8_t m0 = vzip1q_s16(mv, mv), m1 = vzip2q_s16(mv, mv);
                    const int16x4_t bs = vreinterpret_s16_s32(vdup_n_s32(bsz[j]));
                    bias0 = vmlal_s16(bias0, bs, vget_low_s16(m0));
                    bias1 = vmlal_s16(bias1, bs, vget_high_s16(m0));
                    bias2 = vmlal_s16(bias2, bs, vget_low_s16(m1));
                    bias3 = vmlal_s16(bias3, bs, vget_high_s16(m1));
                }
                accf[p][0] = vmlsq_f32(accf[p][0], vcvtq_f32_s32(bias0), vmulq_f32(wmq[0], xd[p]));
                accf[p][1] = vmlsq_f32(accf[p][1], vcvtq_f32_s32(bias1), vmulq_f32(wmq[1], xd[p]));
                accf[p][2] = vmlsq_f32(accf[p][2], vcvtq_f32_s32(bias2), vmulq_f32(wmq[2], xd[p]));
                accf[p][3] = vmlsq_f32(accf[p][3], vcvtq_f32_s32(bias3), vmulq_f32(wmq[3], xd[p]));
            }
        }
        for (int p = 0; p < NP; p++) {
            oxe_vl_store8(accf[p], oa[p] + x * 8, ob[p] ? ob[p] + x * 8 : nullptr);
        }
    }
}

}  // namespace

static void oxe_vl_gemv_q4_K(int n, float * const * s, const void * vx, const void * const * vy, int nl, int nc) {
    if (nl == 1) {
        oxe_vl_q4k_1lane_impl(n, s[0], vx, vy[0], nc);
    } else if (nl <= 2) {
        oxe_vl_q4k_run<1>(n, s, vx, vy, nl, nc);
    } else if (nl <= 4) {
        oxe_vl_q4k_run<2>(n, s, vx, vy, nl, nc);
    } else if (nl <= 6) {
        oxe_vl_q4k_run<3>(n, s, vx, vy, nl, nc);
    } else {
        oxe_vl_q4k_run<4>(n, s, vx, vy, nl, nc);
    }
}
