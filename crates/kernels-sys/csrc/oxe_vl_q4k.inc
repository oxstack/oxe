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

#ifdef KERNELS_SYS_WAVE12
static_assert(sizeof(block_q4_Kx8) == 1152 && sizeof(block_q8_K) == 292);
extern "C" void oxe_w12_q4(int, float *, const void *, const void *, int);
OXE_VL_INLINE void oxe_vl_q4k_1lane_impl(int n, float * s, const void * w, const void * x, int nc) {
#ifdef KERNELS_SYS_WAVE14
#ifdef KERNELS_SYS_REQUIRE_WIDE
    if (!oxe_w6_split_quant()) __builtin_trap();
#endif
    if (!oxe_w6_split_quant()) {
        oxe_vl_forbid_fallback("oxe_vl_q4k_1lane split-quant fallback");
        return ggml_gemv_q4_K_8x8_q8_K(n, s, 0, w, x, 1, nc);
    }
    if (oxe_w14_slice(4, n, s, w, x, nc)) return;
    if ((oxe_w14_dense(n, nc) && !(n == 4096 && nc == 2048)) ||
        (n == 2048 && nc == 151936))
#ifdef __linux__
        return oxe_w14_q4_base(n, s, w, x, nc);
#else
        return oxe_w14_q4(n, s, w, x, nc);
#endif
#endif
    oxe_w12_q4(n, s, w, x, nc);
}
#else
#ifdef KERNELS_SYS_Q4K_ASM
#include "oxe_vl_q4k_decode_asm.inc"
#endif

// Dedicated 1-lane Q4_K 8x8 GEMV: hoists bsums pairwise-add and duplicated q8 pairs once per
// call (<= 16.5 KiB in L1 for K <= 8192; noinline large-K split up to K <= 16384 / nb <= 64 with
// zero stack bloat on nb <= 32), keeps mins/scales/bsums in NEON registers, prefetches next
// super-block / row-group, and is bit-identical to ggml_gemv_q4_K_8x8_q8_K.
template <int MAX_PRE_NB, bool USE_PRE>
OXE_VL_INLINE void oxe_vl_q4k_1lane_body(int n, float * s0, const void * vx, const void * vy0, int nc) {
    const int          nb  = n / QK_K;
    const uint8x16_t   m4b = vdupq_n_u8(0x0f);
    const int32x4_t    vz  = vdupq_n_s32(0);
    const block_q8_K * y0  = (const block_q8_K *) vy0;

    struct EmptyPre {};
    struct HoistedPre {
        alignas(64) int16_t bsums[MAX_PRE_NB][8];
        alignas(64) int8_t  q8[MAX_PRE_NB][4][8][16];
    };
    typename std::conditional<USE_PRE, HoistedPre, EmptyPre>::type pre;
    if constexpr (USE_PRE) {
        for (int b = 0; b < nb; b++) {
            const int16x8_t bs = vpaddq_s16(vld1q_s16(y0[b].bsums), vld1q_s16(y0[b].bsums + 8));
            vst1q_s16(pre.bsums[b], bs);
            for (int sb = 0; sb < 4; sb++) {
                const int8_t * qb = y0[b].qs + sb * 64;
                for (int i = 0; i < 8; i++) {
                    vst1q_s8(pre.q8[b][sb][i], vreinterpretq_s8_s64(vld1q_dup_s64((const int64_t *) (qb + i * 8))));
                }
            }
        }
    }

    const int ng = nc / 8;
    const block_q4_Kx8 * w_base = (const block_q4_Kx8 *) vx;
    const size_t total_blocks = (size_t) ng * nb;
    if (total_blocks > 1) {
        oxe_vl_prfm_block_strm<sizeof(block_q4_Kx8), 256>(w_base + 1);
    }
    if (nb <= 2 && total_blocks > 2) {
        oxe_vl_prfm_block_strm<sizeof(block_q4_Kx8), 256>(w_base + 2);
    }
    for (int x = 0; x < ng; x++) {
        const block_q4_Kx8 * w = w_base + (size_t) x * nb;
        float32x4_t acc0 = vdupq_n_f32(0);
        float32x4_t acc1 = vdupq_n_f32(0);

        for (int b = 0; b < nb; b++) {
            const size_t idx = (size_t) x * nb + b;
            if (idx + 2 < total_blocks) {
                oxe_vl_prfm_block_strm<sizeof(block_q4_Kx8), 256>(w_base + idx + 2);
            }
            if (nb <= 2 && b == 0 && (size_t) (x + 2) * nb < total_blocks) {
                oxe_vl_prfm_block_strm<sizeof(block_q4_Kx8), 256>(w_base + (size_t) (x + 2) * nb);
            }
            const float32x4_t q8_d       = vdupq_n_f32(y0[b].d);
            const float32x4_t sb_scale_0 = vmulq_f32(vcvt_f32_f16(vld1_f16((const __fp16 *) w[b].d)),     q8_d);
            const float32x4_t sb_scale_1 = vmulq_f32(vcvt_f32_f16(vld1_f16((const __fp16 *) w[b].d + 4)), q8_d);
            int16x8_t bsums;
            if constexpr (USE_PRE) {
                bsums = vld1q_s16(pre.bsums[b]);
            } else {
                bsums = vpaddq_s16(vld1q_s16(y0[b].bsums), vld1q_s16(y0[b].bsums + 8));
            }

            int32x4_t bias_acc0 = vz;
            int32x4_t bias_acc1 = vz;
            const int8_t * qs_b = y0[b].qs;

#ifdef KERNELS_SYS_Q4K_ASM
            oxe_q4k_decode_block(w[b], qs_b, bsums, sb_scale_0, sb_scale_1, acc0, acc1, bias_acc0, bias_acc1);
#else
            if constexpr (USE_PRE) {
                oxe_vl_q4k_1lane_sb<0>(w[b], pre.q8[b][0], qs_b, m4b, vz, sb_scale_0, sb_scale_1, bsums, acc0, acc1, bias_acc0, bias_acc1);
                oxe_vl_q4k_1lane_sb<1>(w[b], pre.q8[b][1], qs_b, m4b, vz, sb_scale_0, sb_scale_1, bsums, acc0, acc1, bias_acc0, bias_acc1);
                oxe_vl_q4k_1lane_sb<2>(w[b], pre.q8[b][2], qs_b, m4b, vz, sb_scale_0, sb_scale_1, bsums, acc0, acc1, bias_acc0, bias_acc1);
                oxe_vl_q4k_1lane_sb<3>(w[b], pre.q8[b][3], qs_b, m4b, vz, sb_scale_0, sb_scale_1, bsums, acc0, acc1, bias_acc0, bias_acc1);
            } else {
                oxe_vl_q4k_1lane_sb<0>(w[b], nullptr, qs_b, m4b, vz, sb_scale_0, sb_scale_1, bsums, acc0, acc1, bias_acc0, bias_acc1);
                oxe_vl_q4k_1lane_sb<1>(w[b], nullptr, qs_b, m4b, vz, sb_scale_0, sb_scale_1, bsums, acc0, acc1, bias_acc0, bias_acc1);
                oxe_vl_q4k_1lane_sb<2>(w[b], nullptr, qs_b, m4b, vz, sb_scale_0, sb_scale_1, bsums, acc0, acc1, bias_acc0, bias_acc1);
                oxe_vl_q4k_1lane_sb<3>(w[b], nullptr, qs_b, m4b, vz, sb_scale_0, sb_scale_1, bsums, acc0, acc1, bias_acc0, bias_acc1);
            }

#endif
            const float32x4_t sb_min_0 = vmulq_f32(vcvt_f32_f16(vld1_f16((const __fp16 *) w[b].dmin)),     q8_d);
            const float32x4_t sb_min_1 = vmulq_f32(vcvt_f32_f16(vld1_f16((const __fp16 *) w[b].dmin + 4)), q8_d);
            acc0 = vmlsq_f32(acc0, vcvtq_f32_s32(bias_acc0), sb_min_0);
            acc1 = vmlsq_f32(acc1, vcvtq_f32_s32(bias_acc1), sb_min_1);
        }
        vst1q_f32(s0 + x * 8,     acc0);
        vst1q_f32(s0 + x * 8 + 4, acc1);
    }
}

static __attribute__((noinline)) void oxe_vl_q4k_1lane_small(int n, float * s0, const void * vx, const void * vy0, int nc) {
    oxe_vl_q4k_1lane_body<32, true>(n, s0, vx, vy0, nc);
}

static __attribute__((noinline)) void oxe_vl_q4k_1lane_large_k(int n, float * s0, const void * vx, const void * vy0, int nc) {
    oxe_vl_q4k_1lane_body<64, true>(n, s0, vx, vy0, nc);
}

static __attribute__((noinline)) void oxe_vl_q4k_1lane_fallback(int n, float * s0, const void * vx, const void * vy0, int nc) {
    oxe_vl_q4k_1lane_body<1, false>(n, s0, vx, vy0, nc);
}

static void oxe_vl_q4k_1lane_impl(int n, float * s0, const void * vx, const void * vy0, int nc) {
#ifdef KERNELS_SYS_Q4K_ASM
    // LD1R consumes Q8_K directly at every K. Skip the duplicated Q8 tile.
    oxe_vl_q4k_1lane_fallback(n, s0, vx, vy0, nc);
#else
    const int nb = n / QK_K;
    if (nb <= 32) {
        oxe_vl_q4k_1lane_small(n, s0, vx, vy0, nc);
    } else if (nb <= 64) {
        oxe_vl_q4k_1lane_large_k(n, s0, vx, vy0, nc);
    } else {
        oxe_vl_forbid_fallback("oxe_vl_q4k_1lane_fallback");
        oxe_vl_q4k_1lane_fallback(n, s0, vx, vy0, nc);
    }
#endif
}
#endif // KERNELS_SYS_WAVE12

#ifndef KERNELS_SYS_Q4K_ASM
template <int NP, int MAX_PRE_NB, bool USE_PRE>
OXE_VL_INLINE void oxe_vl_q4k_run_body(int n, float * const * s, const void * vx, const void * const * vy, int nl, int nc) {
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
    // Hoist activation-pair interleaving + bsum reduction + scale zips out of the nc/8 row-group loop:
    // small-K (`nb <= 16`) keeps its tiny L1 stack frame; large-K (`16 < nb <= 64`) runs in a separate
    // noinline frame (`MAX_PRE_NB = 64`), covering Nanbeige-DFlash2 fc/ffn_down/attn_out & MiniCPM5 fc/ffn_down.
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
                for (int sb = 0; sb < QK_K / 64; sb++) {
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
    const block_q4_Kx8 * w_base = (const block_q4_Kx8 *) vx;
    const size_t total_blocks = (size_t) ng * nb;
    if (total_blocks > 1) {
        oxe_vl_prfm_block_strm<sizeof(block_q4_Kx8), 256>(w_base + 1);
    }
    if (nb <= 2 && total_blocks > 2) {
        oxe_vl_prfm_block_strm<sizeof(block_q4_Kx8), 256>(w_base + 2);
    }
    for (int x = 0; x < ng; x++) {
        const block_q4_Kx8 * w = w_base + (size_t) x * nb;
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
            const size_t idx = (size_t) x * nb + b;
            if (idx + 2 < total_blocks) {
                oxe_vl_prfm_block_strm<sizeof(block_q4_Kx8), 256>(w_base + idx + 2);
            }
            if (nb <= 2 && b == 0 && (size_t) (x + 2) * nb < total_blocks) {
                oxe_vl_prfm_block_strm<sizeof(block_q4_Kx8), 256>(w_base + (size_t) (x + 2) * nb);
            }
            if constexpr (NP == 4) {
                // Keep accf_mem in L1 stack across the per-q sub-block loops (loaded/stored once per block b).
                asm volatile("" : "+m"(accf_mem));
            }
            const float32x4_t wd0 = vcvt_f32_f16(vld1_f16((const __fp16 *) w[b].d));         // d of rows 0..3
            const float32x4_t wd1 = vcvt_f32_f16(vld1_f16((const __fp16 *) w[b].d + 4));     // rows 4..7
            const float32x4_t wdq[4] = { oxe_vl_rr_lo(wd0), oxe_vl_rr_hi(wd0), oxe_vl_rr_lo(wd1), oxe_vl_rr_hi(wd1) };
            const float32x4_t wm0 = vcvt_f32_f16(vld1_f16((const __fp16 *) w[b].dmin));
            const float32x4_t wm1 = vcvt_f32_f16(vld1_f16((const __fp16 *) w[b].dmin + 4));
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
                    loc.xd[p]             = vcombine_f32(dab, dab);   // [d_a, d_b, d_a, d_b]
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

            // Decode all 8 sub-blocks' 6-bit scales & mins once per block b into L1 (512 B total),
            // pre-zipped per row pair q so inner SMMLA loops keep zero scale/min registers live.
            alignas(16) int16_t sc_q[4][8][4];
            alignas(16) int16_t mn_q[4][8][4];
            for (int j = 0; j < 8; j++) {
                int16x8_t mv, sv;
                oxe_q4k_decode_scales_reg(&w[b].scales[j * 12], mv, sv);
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
                    const uint8_t *  q4 = w[b].qs + sb * QK_K + 16 * q;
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

template <int NP>
static __attribute__((noinline)) void oxe_vl_q4k_run_small(int n, float * const * s, const void * vx, const void * const * vy, int nl, int nc) {
    oxe_vl_q4k_run_body<NP, 16, true>(n, s, vx, vy, nl, nc);
}

template <int NP>
static __attribute__((noinline)) void oxe_vl_q4k_run_large_k(int n, float * const * s, const void * vx, const void * const * vy, int nl, int nc) {
    oxe_vl_q4k_run_body<NP, 64, true>(n, s, vx, vy, nl, nc);
}

template <int NP>
static __attribute__((noinline)) void oxe_vl_q4k_run_fallback(int n, float * const * s, const void * vx, const void * const * vy, int nl, int nc) {
    oxe_vl_q4k_run_body<NP, 1, false>(n, s, vx, vy, nl, nc);
}

template <int NP>
static void oxe_vl_q4k_run(int n, float * const * s, const void * vx, const void * const * vy, int nl, int nc) {
    const int nb = n / QK_K;
    if (nb <= 16) {
        oxe_vl_q4k_run_small<NP>(n, s, vx, vy, nl, nc);
    } else if (nb <= 64) {
        oxe_vl_q4k_run_large_k<NP>(n, s, vx, vy, nl, nc);
    } else {
        oxe_vl_forbid_fallback("oxe_vl_q4k_run_fallback");
        oxe_vl_q4k_run_fallback<NP>(n, s, vx, vy, nl, nc);
    }
}

#else
#include "oxe_vl_q4k_asm.inc"
#endif

// Shared staging for assembly (2..16 lanes) and wide intrinsics (9..16 lanes):
// Unpacks Q4_K nibbles, 6-bit scales, and mins ONCE per (b, q, sb) and executes SMMLA against
// all NP lane pairs, keeping acc_q[NP] in registers and sbs_mem/accf_mem in L1 stack
// (the assembly specialization keeps all scale products in registers).
template <int NP, int MAX_PRE_NB, bool USE_PRE, bool Fused = false>
OXE_VL_INLINE void oxe_vl_q4k_run_wide_body(int n, float * const * s, const void * vx, const void * const * vy, int nl, int nc, const OxeGateUp *gu = nullptr) {
    static_assert(NP >= 1 && NP <= 8);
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
#ifdef KERNELS_SYS_Q4K_ASM
    constexpr bool use_asm = true;
#else
    constexpr bool use_asm = false;
#endif
    // The assembly tile also computes the min correction as two matrix
    // products. Store the unsigned low and signed high bytes of each
    // pair's eight sums separately, without increasing the staging area.
    auto pack_sums = [](int32_t *dst, int16x8_t ba, int16x8_t bb) {
        if constexpr (use_asm) {
            const int8x16_t a = vreinterpretq_s8_s16(ba), b = vreinterpretq_s8_s16(bb);
            vst1q_s32(dst,     vreinterpretq_s32_s8(vuzp1q_s8(a, b)));
            vst1q_s32(dst + 4, vreinterpretq_s32_s8(vuzp2q_s8(a, b)));
        } else {
            vst1q_s32(dst,     vreinterpretq_s32_s16(vzip1q_s16(ba, bb)));
            vst1q_s32(dst + 4, vreinterpretq_s32_s16(vzip2q_s16(ba, bb)));
        }
    };
    // Narrow assembly pairs low/high activations for two independent
    // chains per token pair. Wider tiles pair adjacent tokens at each k.
    // Each LDP then feeds two independent SMMLA destinations.
#ifdef KERNELS_SYS_Q4K_ASM
    using Tile = int8_t[NP * 8][16];
    constexpr auto slot = [](Tile &tile, int p, int k) {
        const int i = NP <= 4 ? ((k % 4) * NP + p) * 2 + k / 4 : k * NP + p;
        return tile[i];
    };
#else
    using Tile = int8_t[NP][8][16];
    constexpr auto slot = [](Tile &tile, int p, int k) { return tile[p][k]; };
#endif
    struct EmptyPre {};
    struct HoistedPre {
        alignas(64) Tile        x[MAX_PRE_NB][4];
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
                pack_sums(pre.bsz[b][p], ba, bb);
                for (int sb = 0; sb < QK_K / 64; sb++) {
                    const int8_t * qa = ya[p][b].qs + sb * 64;
                    const int8_t * qb = yb[p][b].qs + sb * 64;
                    for (int k = 0; k < 8; k++) {
                        vst1q_s8(slot(pre.x[b][sb], p, k), oxe_vl_x(qa + 8 * k, qb + 8 * k));
                    }
                }
            }
        }
    }
#if defined(KERNELS_SYS_WIDE) && defined(KERNELS_SYS_Q4K_PAIR)
    if constexpr (USE_PRE && NP <= 4) {
        if (nb > 0 && nc >= 8 && oxe_w6_split_quant()) {
            return oxe_wide_panel<block_q4_Kx8>(oxe_wide4[nl-2], vx, pre.x, pre.xd,
                                                pre.bsz, nb, nc, s, nl, gu);
        }
    }
#ifdef KERNELS_SYS_REQUIRE_WIDE
    // Differential builds must reach the native leaf for every lane tile.
    // Five to eight pairs use oxe_q4k_dot_wide below.
    if constexpr (NP <= 4 || !use_asm || !USE_PRE || Fused) __builtin_trap();
#endif
#endif
    const int ng = nc / 8;
    const block_q4_Kx8 * w_base = (const block_q4_Kx8 *) vx;
    const size_t total_blocks = (size_t) ng * nb;
    if (!Fused && total_blocks > 1) {
        oxe_vl_prfm_block_strm<sizeof(block_q4_Kx8), 256>(w_base + 1);
    }
    if (nb <= 2 && total_blocks > 2) {
        oxe_vl_prfm_block_strm<sizeof(block_q4_Kx8), 256>(w_base + 2);
    }
    const int groups = Fused ? gu->blocks * 64 : ng;
    for (int group = 0; group < groups; ++group) {
        const int x = Fused ? group % 32 : group;
        const block_q4_Kx8 * w = Fused ? oxe_gu_group(w_base, *gu, group) : w_base + (size_t) x * nb;
        alignas(64) float accf_mem[NP][4][4];
        for (int p = 0; p < NP; p++) {
            for (int q = 0; q < 4; q++) {
                vst1q_f32(accf_mem[p][q], vdupq_n_f32(0));
            }
        }
        for (int b = 0; b < nb; b++) {
            const size_t idx = (size_t) x * nb + b;
            if (!Fused && idx + 2 < total_blocks) {
                oxe_vl_prfm_block_strm<sizeof(block_q4_Kx8), 256>(w_base + idx + 2);
            }
            if (nb <= 2 && b == 0 && (size_t) (x + 2) * nb < total_blocks) {
                oxe_vl_prfm_block_strm<sizeof(block_q4_Kx8), 256>(w_base + (size_t) (x + 2) * nb);
            }
            asm volatile("" : "+m"(accf_mem));
            const float32x4_t wd0 = vcvt_f32_f16(vld1_f16((const __fp16 *) w[b].d));
            const float32x4_t wd1 = vcvt_f32_f16(vld1_f16((const __fp16 *) w[b].d + 4));
            const float32x4_t wdq[4] = { oxe_vl_rr_lo(wd0), oxe_vl_rr_hi(wd0), oxe_vl_rr_lo(wd1), oxe_vl_rr_hi(wd1) };
            const float32x4_t wm0 = vcvt_f32_f16(vld1_f16((const __fp16 *) w[b].dmin));
            const float32x4_t wm1 = vcvt_f32_f16(vld1_f16((const __fp16 *) w[b].dmin + 4));
            const float32x4_t wmq[4] = { oxe_vl_rr_lo(wm0), oxe_vl_rr_hi(wm0), oxe_vl_rr_lo(wm1), oxe_vl_rr_hi(wm1) };

            struct LocalStage {
                alignas(16) float32x4_t xd[NP];
                alignas(16) int32_t     bsz[NP][8];
                alignas(16) Tile        xp[4];
            };
            typename std::conditional<USE_PRE, EmptyPre, LocalStage>::type loc;
            const float32x4_t * xd;
            const int32_t (*bsz)[8];
            const Tile *xp_blk;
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
                    pack_sums(loc.bsz[p], ba, bb);
                }
                for (int sb = 0; sb < 4; sb++) {
                    for (int p = 0; p < NP; p++) {
                        const int8_t * qa = ya[p][b].qs + sb * 64;
                        const int8_t * qb = yb[p][b].qs + sb * 64;
                        for (int k = 0; k < 8; k++) {
                            vst1q_s8(slot(loc.xp[sb], p, k), oxe_vl_x(qa + 8 * k, qb + 8 * k));
                        }
                    }
                }
                xd     = loc.xd;
                bsz    = loc.bsz;
                xp_blk = loc.xp;
            }

            alignas(16) int16_t sc_q[4][8][4];
            alignas(16) int16_t mn_q[4][8][4];
            alignas(16) int8_t mins[64];
            if constexpr (Fused) {
                // Decode two 12-byte scale records together. Each half of
                // a table result holds eight rows of one sub-block.
                const uint8x16_t low = {0,1,2,3,4,5,6,7,12,13,14,15,16,17,18,19};
                const uint8x16_t high = {8,9,10,11,8,9,10,11,20,21,22,23,20,21,22,23};
                const int8x16_t shift = {0,0,0,0,-4,-4,-4,-4,0,0,0,0,-4,-4,-4,-4};
                for (int j = 0; j < 8; j += 2) {
                    const auto *src = w[b].scales + j*12;
                    const uint8x16x2_t src24 = {vld1q_u8(src), vcombine_u8(vld1_u8(src+16), vdup_n_u8(0))};
                    auto a = vqtbl2q_u8(src24, low);
                    auto c = vsliq_n_u8(vshlq_u8(vqtbl2q_u8(src24, high), shift), vshrq_n_u8(a, 6), 4);
                    a = vandq_u8(a, vdupq_n_u8(63));
                    auto sc = vreinterpretq_u8_u32(vtrn1q_u32(vreinterpretq_u32_u8(a), vreinterpretq_u32_u8(c)));
                    auto mn = vtrn2q_u32(vreinterpretq_u32_u8(a), vreinterpretq_u32_u8(c));
                    vst1q_s8(mins + 8*j, vreinterpretq_s8_u32(mn));
                    for (int q = 0; q < 4; ++q) {
                        const uint8x16_t idx = {0,0,1,1,8,8,9,9};
                        auto bytes = vqtbl1q_u8(sc, vaddq_u8(idx, vdupq_n_u8(2*q)));
                        const auto pair = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(bytes)));
                        vst1_s16(sc_q[q][j], vget_low_s16(pair));
                        vst1_s16(sc_q[q][j+1], vget_high_s16(pair));
                    }
                }
            } else {
                for (int j = 0; j < 8; j++) {
                    int16x8_t mv, sv;
                    oxe_q4k_decode_scales_reg(&w[b].scales[j * 12], mv, sv);
                    const int16x8_t s0 = vzip1q_s16(sv, sv), s1 = vzip2q_s16(sv, sv);
                    if constexpr (use_asm) {
                        vst1_s8(mins + 8 * j, vmovn_s16(mv));
                    } else {
                        const int16x8_t m0 = vzip1q_s16(mv, mv), m1 = vzip2q_s16(mv, mv);
                        vst1_s16(mn_q[0][j], vget_low_s16(m0));
                        vst1_s16(mn_q[1][j], vget_high_s16(m0));
                        vst1_s16(mn_q[2][j], vget_low_s16(m1));
                        vst1_s16(mn_q[3][j], vget_high_s16(m1));
                    }
                    vst1_s16(sc_q[0][j], vget_low_s16(s0));
                    vst1_s16(sc_q[1][j], vget_high_s16(s0));
                    vst1_s16(sc_q[2][j], vget_low_s16(s1));
                    vst1_s16(sc_q[3][j], vget_high_s16(s1));
                }
            }

            int8x16_t min_pairs[4];
            if constexpr (use_asm) {
                // Each sub-block stores eight rows. LD4 pairs rows r and r+4,
                // then UZP groups all eight sub-blocks for each adjacent row.
                const int8x16x4_t m = vld4q_s8(mins);
                min_pairs[0] = vuzp1q_s8(m.val[0], m.val[1]);
                min_pairs[1] = vuzp1q_s8(m.val[2], m.val[3]);
                min_pairs[2] = vuzp2q_s8(m.val[0], m.val[1]);
                min_pairs[3] = vuzp2q_s8(m.val[2], m.val[3]);
            }

#ifdef KERNELS_SYS_Q4K_PAIR
            if constexpr (NP <= 4)
                oxe_q4k_dot_narrow<NP>(w[b].qs, xp_blk, sc_q, accf_mem, wdq, xd);
#endif
            for (int q = 0; q < 4; q++) {
                float32x4_t acc_q[NP];
                alignas(64) float sbs_mem[NP][4];
                const float32x4_t wdq_q = wdq[q];
                for (int p = 0; p < NP; p++) {
                    acc_q[p] = vld1q_f32(accf_mem[p][q]);
                    vst1q_f32(sbs_mem[p], vmulq_f32(wdq_q, xd[p]));
                }
#ifdef KERNELS_SYS_Q4K_ASM
                if constexpr (NP > 4)
                    oxe_q4k_dot_wide(w[b].qs + 16 * q, xp_blk[0][0], sc_q[q][0], acc_q, sbs_mem);
#ifndef KERNELS_SYS_Q4K_PAIR
                else
                    oxe_q4k_dot_narrow(w[b].qs + 16 * q, xp_blk[0][0], sc_q[q][0], acc_q, sbs_mem);
#endif
#else
                for (int sb = 0; sb < 4; sb++) {
                    const uint8_t *  q4 = w[b].qs + sb * QK_K + 16 * q;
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
                        acc_q[p]               = vfmaq_f32(acc_q[p], vld1q_f32(sbs_mem[p]), f_lo);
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
                        acc_q[p]               = vfmaq_f32(acc_q[p], vld1q_f32(sbs_mem[p]), f_hi);
                    }
                }
#endif
                const float32x4_t wmq_q = wmq[q];
                for (int p = 0; p < NP; p++) {
                    int32x4_t bias = vdupq_n_s32(0);
                    if constexpr (use_asm) {
                        const int8x16_t mn = min_pairs[q];
                        const uint8x16_t lo = vreinterpretq_u8_s32(vld1q_s32(bsz[p]));
                        const int8x16_t hi = vreinterpretq_s8_s32(vld1q_s32(bsz[p] + 4));
                        bias = vshlq_n_s32(vmmlaq_s32(bias, hi, mn), 8);
                        bias = vusmmlaq_s32(bias, lo, mn);
                        // X * W gives [a.r, a.r', b.r, b.r']. Swap the middle words.
                        const uint8x16_t order = {0,1,2,3, 8,9,10,11, 4,5,6,7, 12,13,14,15};
                        bias = vreinterpretq_s32_s8(vqtbl1q_s8(vreinterpretq_s8_s32(bias), order));
                    } else {
                        for (int j = 0; j < 8; j++) {
                            const int16x4_t bs = vreinterpret_s16_s32(vdup_n_s32(bsz[p][j]));
                            bias               = vmlal_s16(bias, bs, vld1_s16(mn_q[q][j]));
                        }
                    }
                    acc_q[p] = vmlsq_f32(acc_q[p], vcvtq_f32_s32(bias), vmulq_f32(wmq_q, xd[p]));
                    vst1q_f32(accf_mem[p][q], acc_q[p]);
                }
            }
        }
        for (int p = 0; p < NP; p++) {
            float32x4_t af[4] = { vld1q_f32(accf_mem[p][0]), vld1q_f32(accf_mem[p][1]),
                                  vld1q_f32(accf_mem[p][2]), vld1q_f32(accf_mem[p][3]) };
            if (Fused && (group & 32)) {
                float *odd = 2*p+1 < nl ? gu->tmp[2*p+1] + x*8 : nullptr;
                oxe_vl_store8(af, gu->tmp[2*p] + x*8, odd);
            } else {
                oxe_vl_store8(af, oa[p] + x * 8, ob[p] ? ob[p] + x * 8 : nullptr);
            }
        }
        if (Fused && group % 64 == 63)
            oxe_gu_finish(*gu, group / 64, s, nl);
    }
}

template <int NP>
static __attribute__((noinline)) void oxe_vl_q4k_run_wide_small(int n, float * const * s, const void * vx, const void * const * vy, int nl, int nc) {
    oxe_vl_q4k_run_wide_body<NP, 16, true>(n, s, vx, vy, nl, nc);
}

template <int NP>
static __attribute__((noinline)) void oxe_vl_q4k_run_wide_large_k(int n, float * const * s, const void * vx, const void * const * vy, int nl, int nc) {
    oxe_vl_q4k_run_wide_body<NP, (NP <= 4 ? 64 : 48), true>(n, s, vx, vy, nl, nc);
}

template <int NP>
static __attribute__((noinline)) void oxe_vl_q4k_run_wide_fallback(int n, float * const * s, const void * vx, const void * const * vy, int nl, int nc) {
    oxe_vl_q4k_run_wide_body<NP, 1, false>(n, s, vx, vy, nl, nc);
}

template <int NP>
static void oxe_vl_q4k_run_wide(int n, float * const * s, const void * vx, const void * const * vy, int nl, int nc) {
    const int nb = n / QK_K;
    if (nb <= 16) {
        oxe_vl_q4k_run_wide_small<NP>(n, s, vx, vy, nl, nc);
    } else if (nb <= (NP <= 4 ? 64 : 48)) {
        oxe_vl_q4k_run_wide_large_k<NP>(n, s, vx, vy, nl, nc);
    } else {
        oxe_vl_forbid_fallback("oxe_vl_q4k_run_wide_fallback");
        oxe_vl_q4k_run_wide_fallback<NP>(n, s, vx, vy, nl, nc);
    }
}

#ifdef KERNELS_SYS_Q4K_ASM
template <int NP>
static void oxe_vl_q4k_run(int n, float * const * s, const void * vx, const void * const * vy, int nl, int nc) {
    oxe_vl_q4k_run_wide<NP>(n, s, vx, vy, nl, nc);
}
#endif

}  // namespace

#if defined(KERNELS_SYS_WAVE8_DOWN)
// Both compilers build the quantized reference with contraction off.
// Only admit the assembly if its separately rounded correction matches.
struct OxeDownPair {
    float d[2];
    int16_t sums[16];
};
static_assert(sizeof(OxeDownPair) == 40 && sizeof(block_q4_Kx8) == 1152);
extern "C" void oxe_w8_down2(const void *, const int8_t *, const OxeDownPair *, float *, float *, int);

static __attribute__((noinline)) void oxe_down_pair_512(float * const *out, const void *w, const void * const *acts) {
    OxeDownPair p[2];
    alignas(64) int8_t x[1024];
    for (int b = 0; b < 2; ++b) {
        const auto &a = ((const block_q8_K *) acts[0])[b];
        const auto &c = ((const block_q8_K *) acts[1])[b];
        p[b].d[0] = a.d;
        p[b].d[1] = c.d;
        const auto sa = vpaddq_s16(vld1q_s16(a.bsums), vld1q_s16(a.bsums + 8));
        const auto sc = vpaddq_s16(vld1q_s16(c.bsums), vld1q_s16(c.bsums + 8));
        vst1q_s16(p[b].sums, vzip1q_s16(sa, sc));
        vst1q_s16(p[b].sums + 8, vzip2q_s16(sa, sc));
        for (int i = 0; i < 32; ++i) {
            const auto pair = vcombine_s8(vld1_s8(a.qs + i * 8), vld1_s8(c.qs + i * 8));
            vst1q_s8(x + b * 512 + i * 16, pair);
        }
    }
    oxe_w8_down2(w, x, p, out[0], out[1], 256);
}
#endif

static void oxe_vl_gemv_q4_K(int n, float * const * s, const void * vx, const void * const * vy, int nl, int nc) {
#if defined(KERNELS_SYS_WIDE) && defined(KERNELS_SYS_Q4K_PAIR)
    // Keep the whole tile on Oryon. M2 benefits from two narrower
    // passes on short worker slices.
#if defined(__linux__) && defined(KERNELS_SYS_Q4K_ASM)
    const bool single = nl > 8 && (oxe_snapdragon() || (n >= 512 && n <= 4096 && nc >= 256 && oxe_m2_linux()));
#else
    constexpr bool single = false;
#endif
    if (nl > 8 && !single && n >= QK_K && n <= 48*QK_K) {
        // Leave at least two lanes in the second tile. Bound the distance
        // to the second read of each weight panel to 256 KiB per worker.
        const int first = nl == 9 ? 6 : 8;
        const size_t nb = n / QK_K;
        const int step = int((256 * 1024) / (nb * sizeof(block_q4_Kx8))) * 8;
        for (int row = 0; row < nc; ) {
            const int rows = nc - row < step ? nc - row : step;
            const auto *w = static_cast<const block_q4_Kx8 *>(vx) + (row/8) * nb;
            float *out[OXE_VL_TILE];
            for (int i = 0; i < nl; ++i) out[i] = s[i] + row;
            oxe_vl_gemv_q4_K(n, out, w, vy, first, rows);
            oxe_vl_gemv_q4_K(n, out+first, w, vy+first, nl-first, rows);
            row += rows;
        }
        return;
    }
#endif
#if defined(KERNELS_SYS_WAVE8_DOWN)
    if (n == 512 && nl == 2 && nc == 2048 && oxe_w6_split_quant()) {
        oxe_down_pair_512(s, vx, vy);
        return;
    }
#endif
    if (nl == 1) {
        oxe_vl_q4k_1lane_impl(n, s[0], vx, vy[0], nc);
    } else if (nl <= 2) {
        oxe_vl_q4k_run<1>(n, s, vx, vy, nl, nc);
    } else if (nl <= 4) {
        oxe_vl_q4k_run<2>(n, s, vx, vy, nl, nc);
    } else if (nl <= 6) {
        oxe_vl_q4k_run<3>(n, s, vx, vy, nl, nc);
    } else if (nl <= 8) {
        oxe_vl_q4k_run<4>(n, s, vx, vy, nl, nc);
    } else if (nl <= 10) {
        oxe_vl_q4k_run_wide<5>(n, s, vx, vy, nl, nc);
    } else if (nl <= 12) {
        oxe_vl_q4k_run_wide<6>(n, s, vx, vy, nl, nc);
    } else if (nl <= 14) {
        oxe_vl_q4k_run_wide<7>(n, s, vx, vy, nl, nc);
    } else {
        oxe_vl_q4k_run_wide<8>(n, s, vx, vy, nl, nc);
    }
}

// Streaming exact_delta for the native 8x8 packing. Keep just one 8-row
// integer checkpoint, never unpack a matrix or retain request state. A child
// may change one code per 256-block. Preflight before writing any output.
extern "C" int oxe_delta_q4k(int n, float * const * out, const block_q4_Kx8 * weights,
                            const block_q8_K * const * lanes, int nl, int nc) {
    const int nb = n / 256;
    if (nb < 1 || nb > 32 || nl < 2 || nl > 8) return 0;
    struct Change { int16_t index, diff; };
    Change changes[8][32];
    for (int l = 1; l < nl; ++l) {
        for (int b = 0; b < nb; ++b) {
            Change change = {-1, 0};
            const auto * a = lanes[0][b].qs;
            const auto * x = lanes[l][b].qs;
            for (int i = 0; i < 256; i += 16) {
                if (vminvq_u8(vceqq_s8(vld1q_s8(a+i), vld1q_s8(x+i))) == 255) continue;
                for (int j = i; j < i+16; ++j) {
                    if (a[j] == x[j]) continue;
                    if (change.index >= 0) return 0;
                    change.index = j;
                    change.diff = int(x[j]) - int(a[j]);
                }
            }
            changes[l][b] = change;
        }
    }
    for (int row = 0; row < nc; row += 8) {
        float32x4_t acc[8][2] = {};
        for (int b = 0; b < nb; ++b) {
            const auto & w = weights[size_t(row / 8) * nb + b];
            int32x4_t bias[8][2] = {};
            for (int g = 0; g < 8; ++g) {
                int16x8_t mins, scales;
                oxe_q4k_decode_scales_reg(w.scales + g*12, mins, scales);
                const auto * q = w.qs + (g / 2)*256;
                const auto * a = lanes[0][b].qs + g*32;
                int32_t dots[8];
                for (int r = 0; r < 8; ++r) {
                    int32x2_t dot = vdup_n_s32(0);
                    for (int i = 0; i < 4; ++i) {
                        const uint8x8_t bytes = vld1_u8(q + i*64 + r*8);
                        const uint8x8_t codes = g%2 ? vshr_n_u8(bytes, 4) : vand_u8(bytes, vdup_n_u8(15));
                        dot = vdot_s32(dot, vreinterpret_s8_u8(codes), vld1_s8(a + i*8));
                    }
                    dots[r] = vaddv_s32(dot);
                }
                for (int l = 0; l < nl; ++l) {
                    const auto & x = lanes[l][b];
                    int32_t patched[8];
                    const int32_t * current = dots;
                    if (l && changes[l][b].diff && changes[l][b].index / 32 == g) {
                        const auto change = changes[l][b];
                        const int i = change.index % 32;
                        for (int r = 0; r < 8; ++r) {
                            const int code = (q[(i/8)*64 + r*8 + i%8] >> (4*(g%2))) & 15;
                            patched[r] = dots[r] + change.diff * code;
                        }
                        current = patched;
                    }
                    // Same operation order as oxe_vl_q4k_1lane_sb. Even an
                    // unchanged integer dot can have a different scale.
                    const int16_t sum = x.bsums[2*g] + x.bsums[2*g+1];
                    for (int h = 0; h < 2; ++h) {
                        const auto sc = h ? vget_high_s16(scales) : vget_low_s16(scales);
                        const auto mn = h ? vget_high_s16(mins) : vget_low_s16(mins);
                        const auto dw = vcvt_f32_f16(vld1_f16((const __fp16 *)w.d + h*4));
                        const auto term = vmulq_s32(vmovl_s16(sc), vld1q_s32(current+h*4));
                        acc[l][h] = vfmaq_f32(acc[l][h], vmulq_n_f32(dw, x.d), vcvtq_f32_s32(term));
                        bias[l][h] = vmlal_n_s16(bias[l][h], mn, sum);
                    }
                }
            }
            for (int l = 0; l < nl; ++l) {
                for (int h = 0; h < 2; ++h) {
                    const auto dm = vcvt_f32_f16(vld1_f16((const __fp16 *)w.dmin + h*4));
                    acc[l][h] = vmlsq_f32(acc[l][h], vcvtq_f32_s32(bias[l][h]), vmulq_n_f32(dm, lanes[l][b].d));
                }
            }
        }
        for (int l = 0; l < nl; ++l) {
            vst1q_f32(out[l]+row, acc[l][0]);
            vst1q_f32(out[l]+row+4, acc[l][1]);
        }
    }
    return 1;
}

#if defined(M1_PACKED_TILES) || defined(KERNELS_SYS_WAVE2) && defined(KERNELS_SYS_Q4K_ASM)
extern "C" {
// The leaves use separate multiply and add/subtract for the final
// correction. Check the actual intrinsic lowering in this translation unit.
bool oxe_w6_split_quant() {
    static const bool split = [] {
        volatile float one = 0x1.000002p0f;
        const auto x = vdupq_n_f32(one);
        const auto m = vdupq_n_f32(0x1.000004p0f);
        return vgetq_lane_f32(vmlsq_f32(m, x, x), 0) == 0 &&
               vgetq_lane_f32(vmlaq_f32(vnegq_f32(m), x, x), 0) == 0;
    }();
    return split;
}
#ifdef M1_PACKED_TILES
}
#else
using W6K = void(const void *, const void *, float *const *, size_t, int);
W6K oxe_w6_k0, oxe_w6_k1;
}
// Candidate limited to eight blocks. Bound the activation tile to 9472 bytes.
extern "C" bool oxe_w6_q4k(int n, float *const *s, const void *vx, const void *const *vy, int nl, int nc) {
    if (!oxe_w6_split_quant() || n <= 0 || n % 512 || n > 2048 || nc <= 0 || nc % 8 || (nl != 1 && nl != 4)) return false;
    struct Pair {
        float32x4_t d;
        int16_t sums[8][4];
        int8x16_t q[32];
    };
    static_assert(sizeof(Pair) == 592 && sizeof(block_q4_Kx8) == 1152);
    Pair tile[16];
    const int pairs = nl == 4 ? 2 : 1;
    const int nb = n/256;
    for (int b = 0; b < nb; ++b) {
        for (int p = 0; p < pairs; ++p) {
            auto &t = tile[b*pairs+p];
            const auto &a = ((const block_q8_K *)vy[2*p])[b];
            const auto &c = ((const block_q8_K *)vy[2*p+(nl == 4)])[b];
            t.d = float32x4_t{a.d, c.d, a.d, c.d};
            const auto sums = [](const block_q8_K &r) {
                return vpaddq_s16(vld1q_s16(r.bsums), vld1q_s16(r.bsums+8));
            };
            const auto sa = sums(a), sc = sums(c);
            vst4q_s16(&t.sums[0][0], (int16x8x4_t{sa, sc, sa, sc}));
            for (int i = 0; i < 32; i += 2) {
                const auto x = vld1q_s8(a.qs+8*i), y = vld1q_s8(c.qs+8*i);
                t.q[i] = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(x),vreinterpretq_s64_s8(y)));
                t.q[i+1] = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(x),vreinterpretq_s64_s8(y)));
            }
        }
    }
    for (int i = 0; i < nc; i += 8) {
        const auto *w = (const block_q4_Kx8 *)vx + size_t(i/8)*nb;
        for (int j = 0; j < pairs; ++j) {
            float *dst[4];
            for (int l = 0; l < nl; ++l) dst[l] = s[l]+i+4*j;
            (nl == 4 ? oxe_w6_k1 : oxe_w6_k0)(w, tile, dst, 8*j, nb);
        }
    }
    return true;
}
#endif
#endif
