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

template <int NP>
static void oxe_vl_q5k_run(int n, float * const * s, const void * vx, const void * const * vy, int nl, int nc) {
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
    // Hoist activation-pair interleaving + bsum reduction + scale zips out of the nc/8 row-group loop.
    alignas(64) int8_t      x_pre[16][4][NP][8][16];
    alignas(64) int32_t     bsz_pre[16][NP][8];
    alignas(64) float32x4_t xd_pre[16][NP];
    const bool use_pre = (nb <= 16);
    if (use_pre) {
        for (int b = 0; b < nb; b++) {
            for (int p = 0; p < NP; p++) {
                const float32x2_t dab = vset_lane_f32(yb[p][b].d, vdup_n_f32(ya[p][b].d), 1);
                xd_pre[b][p]          = vcombine_f32(dab, dab);
                const int16x8_t ba = vpaddq_s16(vld1q_s16(ya[p][b].bsums), vld1q_s16(ya[p][b].bsums + 8));
                const int16x8_t bb = vpaddq_s16(vld1q_s16(yb[p][b].bsums), vld1q_s16(yb[p][b].bsums + 8));
                vst1q_s32(bsz_pre[b][p],     vreinterpretq_s32_s16(vzip1q_s16(ba, bb)));
                vst1q_s32(bsz_pre[b][p] + 4, vreinterpretq_s32_s16(vzip2q_s16(ba, bb)));
                for (int sb = 0; sb < 4; sb++) {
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
        const block_q5_Kx8 * w = (const block_q5_Kx8 *) vx + (size_t) x * nb;
        float32x4_t accf[NP < 4 ? NP : 1][4];
        alignas(64) float accf_mem[NP == 4 ? NP : 1][4][4];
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
        for (int b = 0; b < nb; b++) {
            if (b + 1 < nb) {
                oxe_vl_prfm_block_strm<sizeof(block_q5_Kx8), 256>(&w[b + 1]);
            } else if (x + 1 < nc / 8) {
                oxe_vl_prfm_block_strm<sizeof(block_q5_Kx8), 256>((const block_q5_Kx8 *) vx + (size_t) (x + 1) * nb);
            }
            if constexpr (NP == 4) {
                asm volatile("" : "+m"(accf_mem));
            }
            const float32x4_t wd0 = vcvt_f32_f16(vld1_f16((const __fp16 *) w[b].d));         // d of rows 0..3
            const float32x4_t wd1 = vcvt_f32_f16(vld1_f16((const __fp16 *) w[b].d + 4));     // rows 4..7
            const float32x4_t wm0 = vcvt_f32_f16(vld1_f16((const __fp16 *) w[b].dmin));
            const float32x4_t wm1 = vcvt_f32_f16(vld1_f16((const __fp16 *) w[b].dmin + 4));
            const float32x4_t wdq[4] = { oxe_vl_rr_lo(wd0), oxe_vl_rr_hi(wd0), oxe_vl_rr_lo(wd1), oxe_vl_rr_hi(wd1) };
            const float32x4_t wmq[4] = { oxe_vl_rr_lo(wm0), oxe_vl_rr_hi(wm0), oxe_vl_rr_lo(wm1), oxe_vl_rr_hi(wm1) };
            float32x4_t xd_local[NP];
            int32_t     bsz_local[NP][8];
            if (!use_pre) {
                for (int p = 0; p < NP; p++) {
                    const float32x2_t dab = vset_lane_f32(yb[p][b].d, vdup_n_f32(ya[p][b].d), 1);
                    xd_local[p]           = vcombine_f32(dab, dab);
                    const int16x8_t ba    = vpaddq_s16(vld1q_s16(ya[p][b].bsums), vld1q_s16(ya[p][b].bsums + 8));
                    const int16x8_t bb    = vpaddq_s16(vld1q_s16(yb[p][b].bsums), vld1q_s16(yb[p][b].bsums + 8));
                    vst1q_s32(bsz_local[p], vreinterpretq_s32_s16(vzip1q_s16(ba, bb)));
                    vst1q_s32(bsz_local[p] + 4, vreinterpretq_s32_s16(vzip2q_s16(ba, bb)));
                }
            }
            const float32x4_t * xd  = use_pre ? xd_pre[b] : xd_local;
            const int32_t (*bsz)[8] = use_pre ? bsz_pre[b] : bsz_local;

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

            alignas(16) int8_t xp_local[4][NP][8][16];
            if (!use_pre) {
                for (int sb = 0; sb < 4; sb++) {
                    for (int p = 0; p < NP; p++) {
                        const int8_t * qa = ya[p][b].qs + sb * 64;
                        const int8_t * qb = yb[p][b].qs + sb * 64;
                        for (int k = 0; k < 8; k++) {
                            vst1q_s8(xp_local[sb][p][k], oxe_vl_x(qa + 8 * k, qb + 8 * k));
                        }
                    }
                }
            }
            const int8_t (*xp_blk)[NP][8][16] = use_pre ? x_pre[b] : xp_local;

            alignas(16) float sbs_mem[NP][4];
            alignas(16) float sbm_mem[NP][4];
            for (int q = 0; q < 4; q++) {
                float32x4_t acc_q[NP];
                const float32x4_t wdq_q = wdq[q];
                const float32x4_t wmq_q = wmq[q];
                for (int p = 0; p < NP; p++) {
                    if constexpr (NP == 4) {
                        acc_q[p] = vld1q_f32(accf_mem[p][q]);
                    } else {
                        acc_q[p] = accf[p][q];
                    }
                    vst1q_f32(sbs_mem[p], vmulq_f32(wdq_q, xd[p]));
                    vst1q_f32(sbm_mem[p], vmulq_f32(wmq_q, xd[p]));
                }
                if constexpr (NP == 4) {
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

}  // namespace

static void oxe_vl_gemv_q5_K(int n, float * const * s, const void * vx, const void * const * vy, int nl, int nc) {
    if (nl <= 2) {
        oxe_vl_q5k_run<1>(n, s, vx, vy, nl, nc);
    } else if (nl <= 4) {
        oxe_vl_q5k_run<2>(n, s, vx, vy, nl, nc);
    } else if (nl <= 6) {
        oxe_vl_q5k_run<3>(n, s, vx, vy, nl, nc);
    } else {
        oxe_vl_q5k_run<4>(n, s, vx, vy, nl, nc);
    }
}
