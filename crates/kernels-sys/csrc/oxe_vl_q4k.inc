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
                                       const uint8x16_t m4b,
                                       const int32x4_t vz,
                                       const float32x4_t sb_scale_0,
                                       const float32x4_t sb_scale_1,
                                       const int16x8_t bsums,
                                       float32x4_t & acc0,
                                       float32x4_t & acc1,
                                       int32x4_t & bias_acc0,
                                       int32x4_t & bias_acc1) {
    const int8x16_t q8_0 = vld1q_s8(q8_pre_sb[0]);
    const int8x16_t q8_1 = vld1q_s8(q8_pre_sb[1]);
    const int8x16_t q8_2 = vld1q_s8(q8_pre_sb[2]);
    const int8x16_t q8_3 = vld1q_s8(q8_pre_sb[3]);
    const int8x16_t q8_4 = vld1q_s8(q8_pre_sb[4]);
    const int8x16_t q8_5 = vld1q_s8(q8_pre_sb[5]);
    const int8x16_t q8_6 = vld1q_s8(q8_pre_sb[6]);
    const int8x16_t q8_7 = vld1q_s8(q8_pre_sb[7]);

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

// Dedicated 1-lane Q4_K 8x8 GEMV: K-tiles hoisted bsums pairwise-add and duplicated q8 pairs in
// strips of MAX_PRE_NB blocks (<= 16.5 KiB in L1), keeps mins/scales/bsums in NEON registers (no
// stack bounce), prefetches next super-block / row-group, and is bit-identical to
// ggml_gemv_q4_K_8x8_q8_K for all K.
static void oxe_vl_q4k_1lane_impl(int n, float * s0, const void * vx, const void * vy0, int nc) {
    const int          nb = n / QK_K;
    const int          ng = nc / 8;
    if (ng <= 0 || nb <= 0) {
        return;
    }
    const uint8x16_t     m4b    = vdupq_n_u8(0x0f);
    const int32x4_t      vz     = vdupq_n_s32(0);
    const block_q8_K *   y0     = (const block_q8_K *) vy0;
    const block_q4_Kx8 * w_base = (const block_q4_Kx8 *) vx;

    constexpr int MAX_PRE_NB = 32;
    alignas(64) int16_t bsums_pre[MAX_PRE_NB][8];
    alignas(64) int8_t  q8_pre[MAX_PRE_NB][4][8][16];

    for (int b0 = 0; b0 < nb; b0 += MAX_PRE_NB) {
        const int tile_nb = (b0 + MAX_PRE_NB <= nb) ? MAX_PRE_NB : (nb - b0);
        for (int bt = 0; bt < tile_nb; bt++) {
            const int b = b0 + bt;
            const int16x8_t bs = vpaddq_s16(vld1q_s16(y0[b].bsums), vld1q_s16(y0[b].bsums + 8));
            vst1q_s16(bsums_pre[bt], bs);
            for (int sb = 0; sb < 4; sb++) {
                const int8_t * qb = y0[b].qs + sb * 64;
                for (int i = 0; i < 8; i++) {
                    vst1q_s8(q8_pre[bt][sb][i], vreinterpretq_s8_s64(vld1q_dup_s64((const int64_t *) (qb + i * 8))));
                }
            }
        }
        if (tile_nb > 1) {
            oxe_vl_prfm_block_strm<sizeof(block_q4_Kx8), 256>(w_base + b0 + 1);
        } else if (ng > 1) {
            oxe_vl_prfm_block_strm<sizeof(block_q4_Kx8), 256>(w_base + (size_t) nb + b0);
        }
        if (tile_nb <= 2 && ng > 2) {
            oxe_vl_prfm_block_strm<sizeof(block_q4_Kx8), 256>(w_base + (size_t) 2 * nb + b0);
        }
        for (int x = 0; x < ng; x++) {
            const block_q4_Kx8 * w = w_base + (size_t) x * nb + b0;
            float32x4_t acc0 = (b0 == 0) ? vdupq_n_f32(0) : vld1q_f32(s0 + x * 8);
            float32x4_t acc1 = (b0 == 0) ? vdupq_n_f32(0) : vld1q_f32(s0 + x * 8 + 4);

            for (int bt = 0; bt < tile_nb; bt++) {
                const int b = b0 + bt;
                if (bt + 2 < tile_nb) {
                    oxe_vl_prfm_block_strm<sizeof(block_q4_Kx8), 256>(w + bt + 2);
                } else if (x + 1 < ng) {
                    const int spill = bt + 2 - tile_nb;
                    if (spill < tile_nb) {
                        oxe_vl_prfm_block_strm<sizeof(block_q4_Kx8), 256>(w_base + (size_t) (x + 1) * nb + b0 + spill);
                    }
                }
                if (tile_nb <= 2 && bt == 0 && x + 2 < ng) {
                    oxe_vl_prfm_block_strm<sizeof(block_q4_Kx8), 256>(w_base + (size_t) (x + 2) * nb + b0);
                }
                const float32x4_t q8_d       = vdupq_n_f32(y0[b].d);
                const float32x4_t sb_scale_0 = vmulq_f32(vcvt_f32_f16(vld1_f16((const __fp16 *) w[bt].d)),     q8_d);
                const float32x4_t sb_scale_1 = vmulq_f32(vcvt_f32_f16(vld1_f16((const __fp16 *) w[bt].d + 4)), q8_d);
                const int16x8_t   bsums      = vld1q_s16(bsums_pre[bt]);

                int32x4_t bias_acc0 = vz;
                int32x4_t bias_acc1 = vz;

                oxe_vl_q4k_1lane_sb<0>(w[bt], q8_pre[bt][0], m4b, vz, sb_scale_0, sb_scale_1, bsums, acc0, acc1, bias_acc0, bias_acc1);
                oxe_vl_q4k_1lane_sb<1>(w[bt], q8_pre[bt][1], m4b, vz, sb_scale_0, sb_scale_1, bsums, acc0, acc1, bias_acc0, bias_acc1);
                oxe_vl_q4k_1lane_sb<2>(w[bt], q8_pre[bt][2], m4b, vz, sb_scale_0, sb_scale_1, bsums, acc0, acc1, bias_acc0, bias_acc1);
                oxe_vl_q4k_1lane_sb<3>(w[bt], q8_pre[bt][3], m4b, vz, sb_scale_0, sb_scale_1, bsums, acc0, acc1, bias_acc0, bias_acc1);

                const float32x4_t sb_min_0 = vmulq_f32(vcvt_f32_f16(vld1_f16((const __fp16 *) w[bt].dmin)),     q8_d);
                const float32x4_t sb_min_1 = vmulq_f32(vcvt_f32_f16(vld1_f16((const __fp16 *) w[bt].dmin + 4)), q8_d);
                acc0 = vmlsq_f32(acc0, vcvtq_f32_s32(bias_acc0), sb_min_0);
                acc1 = vmlsq_f32(acc1, vcvtq_f32_s32(bias_acc1), sb_min_1);
            }
            vst1q_f32(s0 + x * 8,     acc0);
            vst1q_f32(s0 + x * 8 + 4, acc1);
        }
    }
}

template <int NP>
static void oxe_vl_q4k_run(int n, float * const * s, const void * vx, const void * const * vy, int nl, int nc) {
    const int        nb  = n / QK_K;
    const int        ng  = nc / 8;
    if (ng <= 0 || nb <= 0) {
        return;
    }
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
    // K-tile activation-pair interleaving + bsum reduction + scale zips in strips of MAX_PRE_NB
    // blocks (<= 35 KiB L1D-resident at NP=4), eliminating redundant per-row-group packing for
    // K > 4096 while preserving exact sequential FP32 accumulation order across blocks b = 0..nb-1.
    constexpr int MAX_PRE_NB = 16;
    alignas(64) int8_t      x_pre[MAX_PRE_NB][4][NP][8][16];
    alignas(64) int32_t     bsz_pre[MAX_PRE_NB][NP][8];
    alignas(64) float32x4_t xd_pre[MAX_PRE_NB][NP];
    const block_q4_Kx8 * w_base = (const block_q4_Kx8 *) vx;

    for (int b0 = 0; b0 < nb; b0 += MAX_PRE_NB) {
        const int tile_nb = (b0 + MAX_PRE_NB <= nb) ? MAX_PRE_NB : (nb - b0);
        for (int bt = 0; bt < tile_nb; bt++) {
            const int b = b0 + bt;
            for (int p = 0; p < NP; p++) {
                const float32x2_t dab = vset_lane_f32(yb[p][b].d, vdup_n_f32(ya[p][b].d), 1);
                xd_pre[bt][p]         = vcombine_f32(dab, dab);
                const int16x8_t ba = vpaddq_s16(vld1q_s16(ya[p][b].bsums), vld1q_s16(ya[p][b].bsums + 8));
                const int16x8_t bb = vpaddq_s16(vld1q_s16(yb[p][b].bsums), vld1q_s16(yb[p][b].bsums + 8));
                vst1q_s32(bsz_pre[bt][p],     vreinterpretq_s32_s16(vzip1q_s16(ba, bb)));
                vst1q_s32(bsz_pre[bt][p] + 4, vreinterpretq_s32_s16(vzip2q_s16(ba, bb)));
                for (int sb = 0; sb < QK_K / 64; sb++) {
                    const int8_t * qa = ya[p][b].qs + sb * 64;
                    const int8_t * qb = yb[p][b].qs + sb * 64;
                    for (int k = 0; k < 8; k++) {
                        vst1q_s8(x_pre[bt][sb][p][k], oxe_vl_x(qa + 8 * k, qb + 8 * k));
                    }
                }
            }
        }
        if (tile_nb > 1) {
            oxe_vl_prfm_block_strm<sizeof(block_q4_Kx8), 256>(w_base + b0 + 1);
        } else if (ng > 1) {
            oxe_vl_prfm_block_strm<sizeof(block_q4_Kx8), 256>(w_base + (size_t) nb + b0);
        }
        if (tile_nb <= 2 && ng > 2) {
            oxe_vl_prfm_block_strm<sizeof(block_q4_Kx8), 256>(w_base + (size_t) 2 * nb + b0);
        }
        for (int x = 0; x < ng; x++) {
            const block_q4_Kx8 * w = w_base + (size_t) x * nb + b0;
            float32x4_t accf[NP < 4 ? NP : 1][4];
            alignas(64) float accf_mem[NP == 4 ? NP : 1][4][4];
            if (b0 == 0) {
                if constexpr (NP == 4) {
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
            } else {
                for (int p = 0; p < NP; p++) {
                    const float32x4_t a0  = vld1q_f32(oa[p] + x * 8);
                    const float32x4_t a1  = vld1q_f32(oa[p] + x * 8 + 4);
                    const float32x4_t b0v = ob[p] ? vld1q_f32(ob[p] + x * 8)     : a0;
                    const float32x4_t b1v = ob[p] ? vld1q_f32(ob[p] + x * 8 + 4) : a1;
                    if constexpr (NP == 4) {
                        vst1q_f32(accf_mem[p][0], vzip1q_f32(a0, b0v));
                        vst1q_f32(accf_mem[p][1], vzip2q_f32(a0, b0v));
                        vst1q_f32(accf_mem[p][2], vzip1q_f32(a1, b1v));
                        vst1q_f32(accf_mem[p][3], vzip2q_f32(a1, b1v));
                    } else {
                        accf[p][0] = vzip1q_f32(a0, b0v);
                        accf[p][1] = vzip2q_f32(a0, b0v);
                        accf[p][2] = vzip1q_f32(a1, b1v);
                        accf[p][3] = vzip2q_f32(a1, b1v);
                    }
                }
            }
            for (int bt = 0; bt < tile_nb; bt++) {
                if (bt + 2 < tile_nb) {
                    oxe_vl_prfm_block_strm<sizeof(block_q4_Kx8), 256>(w + bt + 2);
                } else if (x + 1 < ng) {
                    const int spill = bt + 2 - tile_nb;
                    if (spill < tile_nb) {
                        oxe_vl_prfm_block_strm<sizeof(block_q4_Kx8), 256>(w_base + (size_t) (x + 1) * nb + b0 + spill);
                    }
                }
                if (tile_nb <= 2 && bt == 0 && x + 2 < ng) {
                    oxe_vl_prfm_block_strm<sizeof(block_q4_Kx8), 256>(w_base + (size_t) (x + 2) * nb + b0);
                }
                if constexpr (NP == 4) {
                    // Keep accf_mem in L1 stack across the per-q sub-block loops (loaded/stored once per block b).
                    asm volatile("" : "+m"(accf_mem));
                }
                const float32x4_t wd0 = vcvt_f32_f16(vld1_f16((const __fp16 *) w[bt].d));         // d of rows 0..3
                const float32x4_t wd1 = vcvt_f32_f16(vld1_f16((const __fp16 *) w[bt].d + 4));     // rows 4..7
                const float32x4_t wdq[4] = { oxe_vl_rr_lo(wd0), oxe_vl_rr_hi(wd0), oxe_vl_rr_lo(wd1), oxe_vl_rr_hi(wd1) };
                const float32x4_t wm0 = vcvt_f32_f16(vld1_f16((const __fp16 *) w[bt].dmin));
                const float32x4_t wm1 = vcvt_f32_f16(vld1_f16((const __fp16 *) w[bt].dmin + 4));
                const float32x4_t wmq[4] = { oxe_vl_rr_lo(wm0), oxe_vl_rr_hi(wm0), oxe_vl_rr_lo(wm1), oxe_vl_rr_hi(wm1) };

                const float32x4_t * xd  = xd_pre[bt];
                const int32_t (*bsz)[8] = bsz_pre[bt];

                // Decode all 8 sub-blocks' 6-bit scales & mins once per block b into L1 (512 B total),
                // pre-zipped per row pair q so inner SMMLA loops keep zero scale/min registers live.
                alignas(16) int16_t sc_q[4][8][4];
                alignas(16) int16_t mn_q[4][8][4];
                for (int j = 0; j < 8; j++) {
                    int16x8_t mv, sv;
                    oxe_q4k_decode_scales_reg(&w[bt].scales[j * 12], mv, sv);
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

                const int8_t (*xp_blk)[NP][8][16] = x_pre[bt];

                // Row-pair q outer, sub-block sb inner: loads/stores accf_mem ONCE per block b (4 Q-regs
                // live instead of 16), splits lo/hi nibbles across p=0..NP (peak <= 24 Q-regs, 0 spills).
                for (int q = 0; q < 4; q++) {
                    float32x4_t acc_q[NP];
                    float32x4_t sbs_q[NP];
                    const float32x4_t wdq_q = wdq[q];
                    for (int p = 0; p < NP; p++) {
                        if constexpr (NP == 4) {
                            acc_q[p] = vld1q_f32(accf_mem[p][q]);
                        } else {
                            acc_q[p] = accf[p][q];
                        }
                        sbs_q[p] = vmulq_f32(wdq_q, xd[p]);
                    }
                    for (int sb = 0; sb < 4; sb++) {
                        const uint8_t *  q4 = w[bt].qs + sb * QK_K + 16 * q;
                        const uint8x16_t v0 = vld1q_u8(q4 +   0);
                        const uint8x16_t v1 = vld1q_u8(q4 +  64);
                        const uint8x16_t v2 = vld1q_u8(q4 + 128);
                        const uint8x16_t v3 = vld1q_u8(q4 + 192);

                        const int8x16_t l0      = vreinterpretq_s8_u8(vandq_u8(v0, m4b));
                        const int8x16_t l1      = vreinterpretq_s8_u8(vandq_u8(v1, m4b));
                        const int8x16_t l2      = vreinterpretq_s8_u8(vandq_u8(v2, m4b));
                        const int8x16_t l3      = vreinterpretq_s8_u8(vandq_u8(v3, m4b));
                        const int32x4_t sc_lo_q = vmovl_s16(vld1_s16(sc_q[q][2 * sb]));
                        for (int p = 0; p < NP; p++) {
                            int32x4_t lo = vmmlaq_s32(vdupq_n_s32(0), l0, vld1q_s8(xp_blk[sb][p][0]));
                            lo           = vmmlaq_s32(lo, l1, vld1q_s8(xp_blk[sb][p][1]));
                            lo           = vmmlaq_s32(lo, l2, vld1q_s8(xp_blk[sb][p][2]));
                            lo           = vmmlaq_s32(lo, l3, vld1q_s8(xp_blk[sb][p][3]));
                            const float32x4_t f_lo = vcvtq_f32_s32(vmulq_s32(sc_lo_q, lo));
                            acc_q[p]               = vfmaq_f32(acc_q[p], sbs_q[p], f_lo);
                        }

                        const int8x16_t h0      = vreinterpretq_s8_u8(vshrq_n_u8(v0, 4));
                        const int8x16_t h1      = vreinterpretq_s8_u8(vshrq_n_u8(v1, 4));
                        const int8x16_t h2      = vreinterpretq_s8_u8(vshrq_n_u8(v2, 4));
                        const int8x16_t h3      = vreinterpretq_s8_u8(vshrq_n_u8(v3, 4));
                        const int32x4_t sc_hi_q = vmovl_s16(vld1_s16(sc_q[q][2 * sb + 1]));
                        for (int p = 0; p < NP; p++) {
                            int32x4_t hi = vmmlaq_s32(vdupq_n_s32(0), h0, vld1q_s8(xp_blk[sb][p][4]));
                            hi           = vmmlaq_s32(hi, h1, vld1q_s8(xp_blk[sb][p][5]));
                            hi           = vmmlaq_s32(hi, h2, vld1q_s8(xp_blk[sb][p][6]));
                            hi           = vmmlaq_s32(hi, h3, vld1q_s8(xp_blk[sb][p][7]));
                            const float32x4_t f_hi = vcvtq_f32_s32(vmulq_s32(sc_hi_q, hi));
                            acc_q[p]               = vfmaq_f32(acc_q[p], sbs_q[p], f_hi);
                        }
                    }
                    // Per-block min-bias term, applied once per block after all 4 sub-block pairs (bitwise exact).
                    const float32x4_t wmq_q = wmq[q];
                    for (int p = 0; p < NP; p++) {
                        int32x4_t bias = vdupq_n_s32(0);
                        for (int j = 0; j < 8; j++) {
                            const int16x4_t bs = vreinterpret_s16_s32(vdup_n_s32(bsz[p][j]));
                            bias               = vmlal_s16(bias, bs, vld1_s16(mn_q[q][j]));
                        }
                        acc_q[p] = vmlsq_f32(acc_q[p], vcvtq_f32_s32(bias), vmulq_f32(wmq_q, xd[p]));
                        if constexpr (NP == 4) {
                            vst1q_f32(accf_mem[p][q], acc_q[p]);
                        } else {
                            accf[p][q] = acc_q[p];
                        }
                    }
                }
            }
            for (int p = 0; p < NP; p++) {
                if constexpr (NP == 4) {
                    float32x4_t af[4] = { vld1q_f32(accf_mem[p][0]), vld1q_f32(accf_mem[p][1]),
                                          vld1q_f32(accf_mem[p][2]), vld1q_f32(accf_mem[p][3]) };
                    oxe_vl_store8(af, oa[p] + x * 8, ob[p] ? ob[p] + x * 8 : nullptr);
                } else {
                    oxe_vl_store8(accf[p], oa[p] + x * 8, ob[p] ? ob[p] + x * 8 : nullptr);
                }
            }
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
