// oxe_vl_q6k.inc: lane GEMV for Q6_K 8x8 (see oxe_vl.inc for the contract and the lane layout).
// Reference: ggml_gemv_q6_K_8x8_q8_K (dotprod branch). Per (lane, row), per 256-block the reference
// forms the exact int32 I = sum over the 16 sub-blocks i of scale_i[row] * (sum of 16 codes * q8),
// where the codes are the raw 6-bit values minus 32, and then does, per block:
//     acc = acc + f32(I) * (d_w * d_x)      (multiply, then add: NOT fused; see the note at the update)
// starting from acc = +0. There is no min term for Q6_K.
//
// Specializations:
// - nl == 1: dedicated 8-row SDOT kernel (half the MACs of self-paired SMMLA, 2 Q-regs for accf,
//   2 Q-regs for I, zero spills, bitwise equal to ggml_gemv_q6_K_8x8_q8_K).
// - Assembly uses the wide loop for 2..16. Each row pair rereads the L1
//   activation tile so the integer sums never need to spill.
// - Intrinsics nl == 2..8: (b, half, sb) outer, q = 0..4 inner so x_pre[b][half][sb][p] is loaded ONCE
//   instead of 4x per block, with zero artificial asm scheduler barriers.
// - Intrinsics nl == 9..16: single-unpack wide kernel (NP = 5..8) that unpacks ql/qh/scales ONCE per
//   (b, half, sb, q) and executes SMMLA against both lane halves [0..7] and [8..15], keeping
//   I_q[NP] in registers and accf_mem in L1 stack with zero spills.

namespace {

#ifdef KERNELS_SYS_WAVE12
static_assert(sizeof(block_q6_Kx8) == 1680 && sizeof(block_q8_K) == 292);
extern "C" void oxe_w12_q6(int, float *, const void *, const void *, int);
#ifdef KERNELS_SYS_WAVE14
extern "C" void oxe_apple_q6(int, float *, const void *, const void *, int);
extern "C" void oxe_apple_q6_panel(int, float *, const void *, const void *, int);
// Resolve once for native callers too (including the standalone VL harness).
static const bool apple_q6 = [] {
#if defined(__APPLE__) && defined(__aarch64__)
    return true;
#else
    auto *info = std::fopen("/proc/cpuinfo", "r");
    if (!info) return false;
    char line[256];
    unsigned id;
    bool found = false;
    while (std::fgets(line, sizeof line, info)) {
        if (std::sscanf(line, "CPU implementer : %x", &id) != 1) continue;
        found = id == 0x61;
        if (!found) break;
    }
    std::fclose(info);
    return found;
#endif
}();
#endif
OXE_VL_INLINE void oxe_vl_q6k_1lane_impl(int n, float * s, const void * w, const void * x, int nc) {
#ifdef KERNELS_SYS_WAVE14
#ifdef KERNELS_SYS_REQUIRE_WIDE
    if (!oxe_w6_split_quant()) __builtin_trap();
#endif
    if (!oxe_w6_split_quant()) return ggml_gemv_q6_K_8x8_q8_K(n, s, 0, w, x, 1, nc);
    if (oxe_w14_slice(6, n, s, w, x, nc)) return;
    if (oxe_w14_dense(n, nc) || (n == 2048 && (nc == 151936 || nc == 248320)))
    {
        if (apple_q6 && n == 2048) return oxe_apple_q6(n, s, w, x, nc);
#ifdef __linux__
        return oxe_w14_q6_base(n, s, w, x, nc);
#else
        return oxe_w14_q6(n, s, w, x, nc);
#endif
    }
    // Keep the dense dispatch above and streaming panels on their existing
    // kernels. The paired high-plane loop wins on cache-resident M2 slices.
    if (apple_q6 && n >= 256 && n <= 2560 && nc >= 8 && nc <= 2048)
        return oxe_apple_q6_panel(n, s, w, x, nc);
#endif
    oxe_w12_q6(n, s, w, x, nc);
}
#else
#ifdef KERNELS_SYS_Q6K_ASM
#include "oxe_vl_q6k_decode_asm.inc"
#endif

static void oxe_vl_q6k_1lane_impl(int n, float * s0, const void * vx, const void * vy0, int nc) {
    const int          nb      = n / QK_K;
    const uint8x16_t   m4b     = vdupq_n_u8(0x0f);
    const uint8x16_t   mask_lo = vdupq_n_u8(0x03);
    const uint8x16_t   mask_hi = vdupq_n_u8(0x30);
    const int8x16_t    m32s    = vdupq_n_s8(32);
    const int32x4_t    vz      = vdupq_n_s32(0);
    const block_q8_K * y0      = (const block_q8_K *) vy0;

#ifndef KERNELS_SYS_Q6K_ASM
    // Hoist duplicated 8-byte activation pairs out of the nc/8 row-group loop (<= 24 KiB in L1D
    // for K <= 12288; covers Nanbeige ffn_down K = 10752, nb = 42). Each (half, sb) loads one 64B line.
    constexpr int MAX_PRE_NB = 48;
    alignas(64) int8_t q8_pre[MAX_PRE_NB][2][4][64];
    const bool use_pre = (nb <= MAX_PRE_NB);
    if (use_pre) {
        for (int b = 0; b < nb; b++) {
            const int8_t * qa = y0[b].qs;
            for (int half = 0; half < 2; half++) {
                for (int sb = 0; sb < 4; sb++) {
                    const int st0 = half * 16 + sb * 2;
                    int8_t *  dst = q8_pre[b][half][sb];
                    vst1q_s8(dst +  0, vreinterpretq_s8_s64(vld1q_dup_s64((const int64_t *) (qa + 8 * st0))));
                    vst1q_s8(dst + 16, vreinterpretq_s8_s64(vld1q_dup_s64((const int64_t *) (qa + 8 * (st0 + 1)))));
                    vst1q_s8(dst + 32, vreinterpretq_s8_s64(vld1q_dup_s64((const int64_t *) (qa + 8 * (st0 + 8)))));
                    vst1q_s8(dst + 48, vreinterpretq_s8_s64(vld1q_dup_s64((const int64_t *) (qa + 8 * (st0 + 9)))));
                }
            }
        }
    }

#endif
    const int ng = nc / 8;
    const block_q6_Kx8 * w_base = (const block_q6_Kx8 *) vx;
    const size_t total_blocks = (size_t) ng * nb;
    if (total_blocks > 1) {
        oxe_vl_prfm_block_strm<sizeof(block_q6_Kx8), 256>(w_base + 1);
    }
    if (nb <= 2 && total_blocks > 2) {
        oxe_vl_prfm_block_strm<sizeof(block_q6_Kx8), 256>(w_base + 2);
    }
    for (int x = 0; x < ng; x++) {
        const block_q6_Kx8 * w = w_base + (size_t) x * nb;
        float32x4_t acc03 = vdupq_n_f32(0);
        float32x4_t acc47 = vdupq_n_f32(0);
        for (int b = 0; b < nb; b++) {
            const size_t idx = (size_t) x * nb + b;
            if (idx + 2 < total_blocks) {
                oxe_vl_prfm_block_strm<sizeof(block_q6_Kx8), 256>(w_base + idx + 2);
            }
            if (nb <= 2 && b == 0 && (size_t) (x + 2) * nb < total_blocks) {
                oxe_vl_prfm_block_strm<sizeof(block_q6_Kx8), 256>(w_base + (size_t) (x + 2) * nb);
            }
            int32x4_t I03 = vz;
            int32x4_t I47 = vz;
#ifdef KERNELS_SYS_Q6K_ASM
            oxe_q6_decode(w[b], y0[b].qs, I03, I47);
#else
            const int8_t * qa = y0[b].qs;
            for (int half = 0; half < 2; half++) {
                const uint8_t * ql_base = w[b].ql + half * 512;
                const uint8_t * qh_base = w[b].qh + half * 256;
                const int8_t *  sc_base = w[b].scales + half * 64;

                // Pair (sb=0, sb=2) and (sb=1, sb=3) so each 128-byte qh slice is loaded ONCE
                // instead of twice per half (exact int32 associativity -> bit-identical I03/I47).
                const auto do_pair = [&](int sb_a, int qh_off) {
                    const int sb_b = sb_a + 2;

                    int8x16_t xa0, xa1, xa2, xa3, xb0, xb1, xb2, xb3;
                    if (use_pre) {
                        const int8_t * pa = q8_pre[b][half][sb_a];
                        const int8_t * pb = q8_pre[b][half][sb_b];
                        xa0 = vld1q_s8(pa +  0); xa1 = vld1q_s8(pa + 16);
                        xa2 = vld1q_s8(pa + 32); xa3 = vld1q_s8(pa + 48);
                        xb0 = vld1q_s8(pb +  0); xb1 = vld1q_s8(pb + 16);
                        xb2 = vld1q_s8(pb + 32); xb3 = vld1q_s8(pb + 48);
                    } else {
                        const int sta = half * 16 + sb_a * 2;
                        const int stb = half * 16 + sb_b * 2;
                        xa0 = vreinterpretq_s8_s64(vld1q_dup_s64((const int64_t *) (qa + 8 * sta)));
                        xa1 = vreinterpretq_s8_s64(vld1q_dup_s64((const int64_t *) (qa + 8 * (sta + 1))));
                        xa2 = vreinterpretq_s8_s64(vld1q_dup_s64((const int64_t *) (qa + 8 * (sta + 8))));
                        xa3 = vreinterpretq_s8_s64(vld1q_dup_s64((const int64_t *) (qa + 8 * (sta + 9))));
                        xb0 = vreinterpretq_s8_s64(vld1q_dup_s64((const int64_t *) (qa + 8 * stb)));
                        xb1 = vreinterpretq_s8_s64(vld1q_dup_s64((const int64_t *) (qa + 8 * (stb + 1))));
                        xb2 = vreinterpretq_s8_s64(vld1q_dup_s64((const int64_t *) (qa + 8 * (stb + 8))));
                        xb3 = vreinterpretq_s8_s64(vld1q_dup_s64((const int64_t *) (qa + 8 * (stb + 9))));
                    }

                    const int16x8_t sca_lo = vmovl_s8(vld1_s8(sc_base + sb_a * 8));
                    const int16x8_t sca_hi = vmovl_s8(vld1_s8(sc_base + (sb_a + 4) * 8));
                    const int16x8_t scb_lo = vmovl_s8(vld1_s8(sc_base + sb_b * 8));
                    const int16x8_t scb_hi = vmovl_s8(vld1_s8(sc_base + (sb_b + 4) * 8));

                    const uint8_t * qla = ql_base + sb_a * (QK_K / 2);
                    const uint8_t * qlb = ql_base + sb_b * (QK_K / 2);
                    const uint8_t * qhp = qh_base + qh_off;

                    int32x4_t da_lo[4], da_hi[4], db_lo[4], db_hi[4];
                    for (int q = 0; q < 4; q++) {
                        const uint8x16_t hq0 = vld1q_u8(qhp + 16 * q);
                        const uint8x16_t hq1 = vld1q_u8(qhp + 64 + 16 * q);

                        const uint8x16_t la0 = vld1q_u8(qla + 16 * q);
                        const uint8x16_t la1 = vld1q_u8(qla + 64 + 16 * q);
                        const int8x16_t wa0 = vsubq_s8(vreinterpretq_s8_u8(vsliq_n_u8(vandq_u8(la0, m4b), vandq_u8(hq0, mask_lo), 4)), m32s);
                        const int8x16_t wa1 = vsubq_s8(vreinterpretq_s8_u8(vsliq_n_u8(vandq_u8(la1, m4b), vandq_u8(hq1, mask_lo), 4)), m32s);
                        const int8x16_t wa2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(la0, 4), vandq_u8(hq0, mask_hi))), m32s);
                        const int8x16_t wa3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(la1, 4), vandq_u8(hq1, mask_hi))), m32s);
                        da_lo[q] = vdotq_s32(vdotq_s32(vz, wa0, xa0), wa1, xa1);
                        da_hi[q] = vdotq_s32(vdotq_s32(vz, wa2, xa2), wa3, xa3);

                        const uint8x16_t hq0s = vshrq_n_u8(hq0, 2);
                        const uint8x16_t hq1s = vshrq_n_u8(hq1, 2);
                        const uint8x16_t lb0  = vld1q_u8(qlb + 16 * q);
                        const uint8x16_t lb1  = vld1q_u8(qlb + 64 + 16 * q);
                        const int8x16_t wb0 = vsubq_s8(vreinterpretq_s8_u8(vsliq_n_u8(vandq_u8(lb0, m4b), vandq_u8(hq0s, mask_lo), 4)), m32s);
                        const int8x16_t wb1 = vsubq_s8(vreinterpretq_s8_u8(vsliq_n_u8(vandq_u8(lb1, m4b), vandq_u8(hq1s, mask_lo), 4)), m32s);
                        const int8x16_t wb2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(lb0, 4), vandq_u8(hq0s, mask_hi))), m32s);
                        const int8x16_t wb3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(lb1, 4), vandq_u8(hq1s, mask_hi))), m32s);
                        db_lo[q] = vdotq_s32(vdotq_s32(vz, wb0, xb0), wb1, xb1);
                        db_hi[q] = vdotq_s32(vdotq_s32(vz, wb2, xb2), wb3, xb3);
                    }
                    I03 = vmlaq_s32(I03, vmovl_s16(vget_low_s16(sca_lo)),  vpaddq_s32(da_lo[0], da_lo[1]));
                    I47 = vmlaq_s32(I47, vmovl_s16(vget_high_s16(sca_lo)), vpaddq_s32(da_lo[2], da_lo[3]));
                    I03 = vmlaq_s32(I03, vmovl_s16(vget_low_s16(sca_hi)),  vpaddq_s32(da_hi[0], da_hi[1]));
                    I47 = vmlaq_s32(I47, vmovl_s16(vget_high_s16(sca_hi)), vpaddq_s32(da_hi[2], da_hi[3]));
                    I03 = vmlaq_s32(I03, vmovl_s16(vget_low_s16(scb_lo)),  vpaddq_s32(db_lo[0], db_lo[1]));
                    I47 = vmlaq_s32(I47, vmovl_s16(vget_high_s16(scb_lo)), vpaddq_s32(db_lo[2], db_lo[3]));
                    I03 = vmlaq_s32(I03, vmovl_s16(vget_low_s16(scb_hi)),  vpaddq_s32(db_hi[0], db_hi[1]));
                    I47 = vmlaq_s32(I47, vmovl_s16(vget_high_s16(scb_hi)), vpaddq_s32(db_hi[2], db_hi[3]));
                };
                do_pair(0, 0);
                do_pair(1, 128);
            }
#endif
            const float32x4_t xd  = vdupq_n_f32(y0[b].d);
            const float32x4_t wd0 = vcvt_f32_f16(vld1_f16((const __fp16 *) w[b].d));
            const float32x4_t wd1 = vcvt_f32_f16(vld1_f16((const __fp16 *) w[b].d + 4));
            acc03 = vmlaq_f32(acc03, vcvtq_f32_s32(I03), vmulq_f32(wd0, xd));
            acc47 = vmlaq_f32(acc47, vcvtq_f32_s32(I47), vmulq_f32(wd1, xd));
        }
        vst1q_f32(s0 + x * 8,     acc03);
        vst1q_f32(s0 + x * 8 + 4, acc47);
    }
}
#endif // KERNELS_SYS_WAVE12

// Helper for (b, half, sb) outer, q = 0..4 inner on NP = 1..4 (2..8 lanes):
// loads x_pre[b][half][sb][p] ONCE across all 4 row-pairs q = 0..4 with zero asm barriers.
template <int NP, int SB>
OXE_VL_INLINE void oxe_vl_q6k_do_sb(
    const uint8_t * ql_half,
    const uint8_t * qh_half,
    const int8_t *  sc_half,
    const int8_t    xp_sb[NP][64],
    uint8x16_t      m4b,
    uint8x16_t      mask_lo,
    uint8x16_t      mask_hi,
    int8x16_t       m32s,
    int32x4_t       I[NP][4]
) {
    constexpr int qh_off   = (SB & 1) * 128;
    constexpr bool shift2  = (SB >= 2);
    const uint8_t * ql_sb  = ql_half + SB * (QK_K / 2);
    const uint8_t * qh_sb  = qh_half + qh_off;
    const int8_t *  sc_sb  = sc_half + SB * 8;

    if constexpr (NP <= 2) {
        // NP = 1..2: all 4 activation vectors per pair fit in 4..8 Q-regs alongside I[NP][4] (4..8 Q-regs).
        // Both lo and hi run in one q=0..4 pass so ql/qh are ALSO loaded once!
        int8x16_t x0[NP], x1[NP], x2[NP], x3[NP];
        for (int p = 0; p < NP; p++) {
            x0[p] = vld1q_s8(xp_sb[p] +  0);
            x1[p] = vld1q_s8(xp_sb[p] + 16);
            x2[p] = vld1q_s8(xp_sb[p] + 32);
            x3[p] = vld1q_s8(xp_sb[p] + 48);
        }
        for (int q = 0; q < 4; q++) {
            const uint8x16_t l0 = vld1q_u8(ql_sb + 16 * q);
            const uint8x16_t l1 = vld1q_u8(ql_sb + 64 + 16 * q);
            uint8x16_t hq0 = vld1q_u8(qh_sb + 16 * q);
            uint8x16_t hq1 = vld1q_u8(qh_sb + 64 + 16 * q);
            if constexpr (shift2) {
                hq0 = vshrq_n_u8(hq0, 2);
                hq1 = vshrq_n_u8(hq1, 2);
            }
            const int8x16_t w0 = vsubq_s8(vreinterpretq_s8_u8(vsliq_n_u8(vandq_u8(l0, m4b), vandq_u8(hq0, mask_lo), 4)), m32s);
            const int8x16_t w1 = vsubq_s8(vreinterpretq_s8_u8(vsliq_n_u8(vandq_u8(l1, m4b), vandq_u8(hq1, mask_lo), 4)), m32s);
            const int8_t * sp = sc_sb + 2 * q;
            const int32x4_t sc_lo = vcombine_s32(vdup_n_s32((int32_t) sp[0]), vdup_n_s32((int32_t) sp[1]));
            for (int p = 0; p < NP; p++) {
                int32x4_t d0 = vmmlaq_s32(vdupq_n_s32(0), w0, x0[p]);
                d0           = vmmlaq_s32(d0, w1, x1[p]);
                I[p][q]      = vmlaq_s32(I[p][q], sc_lo, d0);
            }
            const int8x16_t w2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l0, 4), vandq_u8(hq0, mask_hi))), m32s);
            const int8x16_t w3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l1, 4), vandq_u8(hq1, mask_hi))), m32s);
            const int32x4_t sc_hi = vcombine_s32(vdup_n_s32((int32_t) sp[32]), vdup_n_s32((int32_t) sp[33]));
            for (int p = 0; p < NP; p++) {
                int32x4_t d1 = vmmlaq_s32(vdupq_n_s32(0), w2, x2[p]);
                d1           = vmmlaq_s32(d1, w3, x3[p]);
                I[p][q]      = vmlaq_s32(I[p][q], sc_hi, d1);
            }
        }
    } else {
        // NP = 3..4: split lo and hi so only 2*NP activation regs (6..8) live alongside I[NP][4]
        // (12..16 regs) -> peak <= 31 Q-regs with zero spills while loading each x_pre line ONCE!
        {
            int8x16_t x0[NP], x1[NP];
            for (int p = 0; p < NP; p++) {
                x0[p] = vld1q_s8(xp_sb[p] +  0);
                x1[p] = vld1q_s8(xp_sb[p] + 16);
            }
            for (int q = 0; q < 4; q++) {
                const uint8x16_t l0 = vld1q_u8(ql_sb + 16 * q);
                const uint8x16_t l1 = vld1q_u8(ql_sb + 64 + 16 * q);
                uint8x16_t hq0 = vld1q_u8(qh_sb + 16 * q);
                uint8x16_t hq1 = vld1q_u8(qh_sb + 64 + 16 * q);
                if constexpr (shift2) {
                    hq0 = vshrq_n_u8(hq0, 2);
                    hq1 = vshrq_n_u8(hq1, 2);
                }
                const int8x16_t w0 = vsubq_s8(vreinterpretq_s8_u8(vsliq_n_u8(vandq_u8(l0, m4b), vandq_u8(hq0, mask_lo), 4)), m32s);
                const int8x16_t w1 = vsubq_s8(vreinterpretq_s8_u8(vsliq_n_u8(vandq_u8(l1, m4b), vandq_u8(hq1, mask_lo), 4)), m32s);
                const int8_t * sp = sc_sb + 2 * q;
                const int32x4_t sc_lo = vcombine_s32(vdup_n_s32((int32_t) sp[0]), vdup_n_s32((int32_t) sp[1]));
                for (int p = 0; p < NP; p++) {
                    int32x4_t d0 = vmmlaq_s32(vdupq_n_s32(0), w0, x0[p]);
                    d0           = vmmlaq_s32(d0, w1, x1[p]);
                    I[p][q]      = vmlaq_s32(I[p][q], sc_lo, d0);
                }
            }
        }
        {
            int8x16_t x2[NP], x3[NP];
            for (int p = 0; p < NP; p++) {
                x2[p] = vld1q_s8(xp_sb[p] + 32);
                x3[p] = vld1q_s8(xp_sb[p] + 48);
            }
            for (int q = 0; q < 4; q++) {
                const uint8x16_t l0 = vld1q_u8(ql_sb + 16 * q);
                const uint8x16_t l1 = vld1q_u8(ql_sb + 64 + 16 * q);
                uint8x16_t hq0 = vld1q_u8(qh_sb + 16 * q);
                uint8x16_t hq1 = vld1q_u8(qh_sb + 64 + 16 * q);
                if constexpr (shift2) {
                    hq0 = vshrq_n_u8(hq0, 2);
                    hq1 = vshrq_n_u8(hq1, 2);
                }
                const int8x16_t w2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l0, 4), vandq_u8(hq0, mask_hi))), m32s);
                const int8x16_t w3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l1, 4), vandq_u8(hq1, mask_hi))), m32s);
                const int8_t * sp = sc_sb + 2 * q;
                const int32x4_t sc_hi = vcombine_s32(vdup_n_s32((int32_t) sp[32]), vdup_n_s32((int32_t) sp[33]));
                for (int p = 0; p < NP; p++) {
                    int32x4_t d1 = vmmlaq_s32(vdupq_n_s32(0), w2, x2[p]);
                    d1           = vmmlaq_s32(d1, w3, x3[p]);
                    I[p][q]      = vmlaq_s32(I[p][q], sc_hi, d1);
                }
            }
        }
    }
}

template <int NP>
static __attribute__((noinline)) void oxe_vl_q6k_run(
    int n, float * const * s, const void * vx, const void * const * vy, int nl, int nc
) {
    const int        nb      = n / QK_K;
    const uint8x16_t m4b     = vdupq_n_u8(0x0f);
    const uint8x16_t mask_lo = vdupq_n_u8(0x03);
    const uint8x16_t mask_hi = vdupq_n_u8(0x30);
    const int8x16_t  m32s    = vdupq_n_s8(32);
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
    // Hoist activation-pair interleaving + scale zips out of the nc/8 row-group loop (<= 99 KiB
    // L2-resident at NP=4 for nb <= 48; covers Nanbeige attn_output nb=24 & ffn_down nb=42).
    constexpr int MAX_PRE_NB = 48;
    alignas(64) int8_t      x_pre[MAX_PRE_NB][2][4][NP][64];
    alignas(64) float32x4_t xd_pre[MAX_PRE_NB][NP];
    const bool use_pre = (nb <= MAX_PRE_NB);
    if (use_pre) {
        for (int b = 0; b < nb; b++) {
            for (int p = 0; p < NP; p++) {
                const float32x2_t dab = vset_lane_f32(yb[p][b].d, vdup_n_f32(ya[p][b].d), 1);
                xd_pre[b][p]          = vcombine_f32(dab, dab);
            }
            for (int half = 0; half < 2; half++) {
                for (int sb = 0; sb < QK_K / 64; sb++) {
                    const int st0 = half * 16 + sb * 2;
                    for (int p = 0; p < NP; p++) {
                        const int8_t * qa = ya[p][b].qs;
                        const int8_t * qb = yb[p][b].qs;
                        int8_t * dst = x_pre[b][half][sb][p];
                        vst1q_s8(dst +  0, oxe_vl_x(qa + 8 * st0,       qb + 8 * st0));
                        vst1q_s8(dst + 16, oxe_vl_x(qa + 8 * (st0 + 1), qb + 8 * (st0 + 1)));
                        vst1q_s8(dst + 32, oxe_vl_x(qa + 8 * (st0 + 8), qb + 8 * (st0 + 8)));
                        vst1q_s8(dst + 48, oxe_vl_x(qa + 8 * (st0 + 9), qb + 8 * (st0 + 9)));
                    }
                }
            }
        }
    }
    const int ng = nc / 8;
    const block_q6_Kx8 * w_base = (const block_q6_Kx8 *) vx;
    const size_t total_blocks = (size_t) ng * nb;
    if (total_blocks > 1) {
        oxe_vl_prfm_block_strm<sizeof(block_q6_Kx8), 256>(w_base + 1);
    }
    if (nb <= 2 && total_blocks > 2) {
        oxe_vl_prfm_block_strm<sizeof(block_q6_Kx8), 256>(w_base + 2);
    }
    constexpr bool ACCF_IN_MEM = (NP >= 2);
    for (int x = 0; x < ng; x++) {
        const block_q6_Kx8 * w = w_base + (size_t) x * nb;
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
                oxe_vl_prfm_block_strm<sizeof(block_q6_Kx8), 256>(w_base + idx + 2);
            }
            if (nb <= 2 && b == 0 && (size_t) (x + 2) * nb < total_blocks) {
                oxe_vl_prfm_block_strm<sizeof(block_q6_Kx8), 256>(w_base + (size_t) (x + 2) * nb);
            }
            if constexpr (ACCF_IN_MEM) {
                // Keep accf_mem in L1 stack across the inner (half, sb, q) loop (frees 4*NP Q-regs).
                asm volatile("" : "+m"(accf_mem));
            }

            alignas(16) int8_t X_mem[2][4][NP][64];
            if (!use_pre) {
                for (int half = 0; half < 2; half++) {
                    for (int sb = 0; sb < QK_K / 64; sb++) {
                        const int st0 = half * 16 + sb * 2;
                        for (int p = 0; p < NP; p++) {
                            const int8_t * qa = ya[p][b].qs;
                            const int8_t * qb = yb[p][b].qs;
                            int8_t * dst = X_mem[half][sb][p];
                            vst1q_s8(dst +  0, oxe_vl_x(qa + 8 * st0,       qb + 8 * st0));
                            vst1q_s8(dst + 16, oxe_vl_x(qa + 8 * (st0 + 1), qb + 8 * (st0 + 1)));
                            vst1q_s8(dst + 32, oxe_vl_x(qa + 8 * (st0 + 8), qb + 8 * (st0 + 8)));
                            vst1q_s8(dst + 48, oxe_vl_x(qa + 8 * (st0 + 9), qb + 8 * (st0 + 9)));
                        }
                    }
                }
            }
            const int8_t (*xp_blk)[4][NP][64] = use_pre ? x_pre[b] : X_mem;

            int32x4_t I[NP][4];
            for (int p = 0; p < NP; p++) {
                for (int q = 0; q < 4; q++) {
                    I[p][q] = vdupq_n_s32(0);
                }
            }
            // (b, half, sb) outer, q = 0..4 inner: each x_pre[b][half][sb][p] loads ONCE instead of 4x!
            for (int half = 0; half < 2; half++) {
                const uint8_t * ql_half = w[b].ql + half * 512;
                const uint8_t * qh_half = w[b].qh + half * 256;
                const int8_t *  sc_half = w[b].scales + half * 64;
                oxe_vl_q6k_do_sb<NP, 0>(ql_half, qh_half, sc_half, xp_blk[half][0], m4b, mask_lo, mask_hi, m32s, I);
                oxe_vl_q6k_do_sb<NP, 1>(ql_half, qh_half, sc_half, xp_blk[half][1], m4b, mask_lo, mask_hi, m32s, I);
                oxe_vl_q6k_do_sb<NP, 2>(ql_half, qh_half, sc_half, xp_blk[half][2], m4b, mask_lo, mask_hi, m32s, I);
                oxe_vl_q6k_do_sb<NP, 3>(ql_half, qh_half, sc_half, xp_blk[half][3], m4b, mask_lo, mask_hi, m32s, I);
            }

            const float32x4_t wd0 = vcvt_f32_f16(vld1_f16((const __fp16 *) w[b].d));
            const float32x4_t wd1 = vcvt_f32_f16(vld1_f16((const __fp16 *) w[b].d + 4));
            const float32x4_t wdq[4] = { oxe_vl_rr_lo(wd0), oxe_vl_rr_hi(wd0), oxe_vl_rr_lo(wd1), oxe_vl_rr_hi(wd1) };

            for (int p = 0; p < NP; p++) {
                float32x4_t xd;
                if (use_pre) {
                    xd = xd_pre[b][p];
                } else {
                    const float32x2_t dab = vset_lane_f32(yb[p][b].d, vdup_n_f32(ya[p][b].d), 1);
                    xd                    = vcombine_f32(dab, dab);
                }
                for (int q = 0; q < 4; q++) {
                    // Unfused multiply-then-add matching reference ggml_gemv_q6_K_8x8_q8_K.
                    const float32x4_t sc = vmulq_f32(wdq[q], xd);
                    if constexpr (ACCF_IN_MEM) {
                        float32x4_t a = vld1q_f32(accf_mem[p][q]);
                        a             = vmlaq_f32(a, vcvtq_f32_s32(I[p][q]), sc);
                        vst1q_f32(accf_mem[p][q], a);
                    } else {
                        accf[p][q] = vmlaq_f32(accf[p][q], vcvtq_f32_s32(I[p][q]), sc);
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

#ifdef KERNELS_SYS_Q6K_ASM
#include "oxe_vl_q6k_asm.inc"
#endif

// Single-unpack wide fused kernel for nl = 9..16 (NP = 5..8):
// Unpacks ql/qh/scales ONCE per (b, half, sb, q) and executes SMMLA against BOTH lane halves
// [0..7] (p = 0..4) and [8..15] (p = 4..NP). Eliminates double Q6_K weight unpack at T = 9..16!
// Split into noinline small-K (MAX_PRE_NB = 16, ~66 KiB stack), large-K (MAX_PRE_NB = 48, ~203 KiB),
// and fallback (USE_PRE = false) so small-K calls never touch a 200 KiB stack frame.
template <int NP, int MAX_PRE_NB, bool USE_PRE, bool Fused = false>
OXE_VL_INLINE void oxe_vl_q6k_run_wide_body(
    int n, float * const * s, const void * vx, const void * const * vy, int nl, int nc, const OxeGateUp *gu = nullptr
) {
    const int        nb      = n / QK_K;
#ifndef KERNELS_SYS_Q6K_ASM
    static_assert(NP >= 5 && NP <= 8, "wide kernel is for 9..16 lanes");
    const uint8x16_t m4b     = vdupq_n_u8(0x0f);
    const uint8x16_t mask_lo = vdupq_n_u8(0x03);
    const uint8x16_t mask_hi = vdupq_n_u8(0x30);
    const int8x16_t  m32s    = vdupq_n_s8(32);
#endif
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
    struct EmptyPre {};
    struct HoistedPre {
        alignas(64) int8_t      x[MAX_PRE_NB][2][4][NP][64];
        alignas(64) float32x4_t xd[MAX_PRE_NB][NP];
    };
    typename std::conditional<USE_PRE, HoistedPre, EmptyPre>::type pre;
    if constexpr (USE_PRE) {
        for (int b = 0; b < nb; b++) {
            for (int p = 0; p < NP; p++) {
                const float32x2_t dab = vset_lane_f32(yb[p][b].d, vdup_n_f32(ya[p][b].d), 1);
                pre.xd[b][p]          = vcombine_f32(dab, dab);
            }
            for (int half = 0; half < 2; half++) {
                for (int sb = 0; sb < QK_K / 64; sb++) {
                    const int st0 = half * 16 + sb * 2;
                    for (int p = 0; p < NP; p++) {
                        const int8_t * qa = ya[p][b].qs;
                        const int8_t * qb = yb[p][b].qs;
                        int8_t * dst = pre.x[b][half][sb][p];
                        vst1q_s8(dst +  0, oxe_vl_x(qa + 8 * st0,       qb + 8 * st0));
                        vst1q_s8(dst + 16, oxe_vl_x(qa + 8 * (st0 + 1), qb + 8 * (st0 + 1)));
                        vst1q_s8(dst + 32, oxe_vl_x(qa + 8 * (st0 + 8), qb + 8 * (st0 + 8)));
                        vst1q_s8(dst + 48, oxe_vl_x(qa + 8 * (st0 + 9), qb + 8 * (st0 + 9)));
                    }
                }
            }
        }
    }
#ifdef KERNELS_SYS_WIDE
    if constexpr (USE_PRE) {
        if (nb > 0 && nc >= 8 && oxe_w6_split_quant()) {
            return oxe_wide_panel<block_q6_Kx8>(oxe_wide6[nl-2], vx, pre.x, pre.xd,
                                                nullptr, nb, nc, s, nl, gu);
        }
    }
#ifdef KERNELS_SYS_REQUIRE_WIDE
    // Differential builds must reach the native leaf for every lane tile.
    __builtin_trap();
#endif
#endif
    const int ng = nc / 8;
    const block_q6_Kx8 * w_base = (const block_q6_Kx8 *) vx;
    const size_t total_blocks = (size_t) ng * nb;
    if (!Fused && total_blocks > 1) {
        oxe_vl_prfm_block_strm<sizeof(block_q6_Kx8), 256>(w_base + 1);
    }
    const int groups = Fused ? gu->blocks * 64 : ng;
    for (int group = 0; group < groups; ++group) {
        const int x = Fused ? group % 32 : group;
        const block_q6_Kx8 * w = Fused ? oxe_gu_group(w_base, *gu, group) : w_base + (size_t) x * nb;
        alignas(64) float accf_mem[NP][4][4];
        for (int p = 0; p < NP; p++) {
            for (int q = 0; q < 4; q++) {
                vst1q_f32(accf_mem[p][q], vdupq_n_f32(0));
            }
        }
        for (int b = 0; b < nb; b++) {
            const size_t idx = (size_t) x * nb + b;
            if (!Fused && idx + 2 < total_blocks) {
                oxe_vl_prfm_block_strm<sizeof(block_q6_Kx8), 256>(w_base + idx + 2);
            }
            asm volatile("" : "+m"(accf_mem));

            struct LocalStage {
                alignas(16) int8_t X_mem[2][4][NP][64];
            };
            typename std::conditional<USE_PRE, EmptyPre, LocalStage>::type loc;
            const int8_t (*xp_blk)[4][NP][64];
            if constexpr (USE_PRE) {
                xp_blk = pre.x[b];
            } else {
                for (int half = 0; half < 2; half++) {
                    for (int sb = 0; sb < QK_K / 64; sb++) {
                        const int st0 = half * 16 + sb * 2;
                        for (int p = 0; p < NP; p++) {
                            const int8_t * qa = ya[p][b].qs;
                            const int8_t * qb = yb[p][b].qs;
                            int8_t * dst = loc.X_mem[half][sb][p];
                            vst1q_s8(dst +  0, oxe_vl_x(qa + 8 * st0,       qb + 8 * st0));
                            vst1q_s8(dst + 16, oxe_vl_x(qa + 8 * (st0 + 1), qb + 8 * (st0 + 1)));
                            vst1q_s8(dst + 32, oxe_vl_x(qa + 8 * (st0 + 8), qb + 8 * (st0 + 8)));
                            vst1q_s8(dst + 48, oxe_vl_x(qa + 8 * (st0 + 9), qb + 8 * (st0 + 9)));
                        }
                    }
                }
                xp_blk = loc.X_mem;
            }

            const float32x4_t wd0 = vcvt_f32_f16(vld1_f16((const __fp16 *) w[b].d));
            const float32x4_t wd1 = vcvt_f32_f16(vld1_f16((const __fp16 *) w[b].d + 4));
            const float32x4_t wdq[4] = { oxe_vl_rr_lo(wd0), oxe_vl_rr_hi(wd0), oxe_vl_rr_lo(wd1), oxe_vl_rr_hi(wd1) };

#if defined(KERNELS_SYS_Q6K_ASM) && defined(__clang__)
#pragma clang loop unroll(disable)
#endif
            for (int q = 0; q < 4; q++) {
                int32x4_t I_q[NP];
#ifdef KERNELS_SYS_Q6K_ASM
                oxe_q6k_dots<NP, Fused>(w[b].ql + 16 * q, w[b].qh + 16 * q, w[b].scales + 2 * q,
                                 xp_blk, I_q);
#else
                for (int p = 0; p < NP; p++) {
                    I_q[p] = vdupq_n_s32(0);
                }
                for (int half = 0; half < 2; half++) {
                    const uint8_t * ql_base = w[b].ql + half * 512 + 16 * q;
                    const uint8_t * qh_base = w[b].qh + half * 256 + 16 * q;
                    const int8_t *  sc_base = w[b].scales + half * 64 + 2 * q;

                    const auto do_sb_with_qh = [&](int sb, uint8x16_t hq0, uint8x16_t hq1) {
                        const uint8x16_t l0 = vld1q_u8(ql_base + sb * (QK_K / 2));
                        const uint8x16_t l1 = vld1q_u8(ql_base + sb * (QK_K / 2) + 64);
                        const int8x16_t w0 = vsubq_s8(vreinterpretq_s8_u8(vsliq_n_u8(vandq_u8(l0, m4b), vandq_u8(hq0, mask_lo), 4)), m32s);
                        const int8x16_t w1 = vsubq_s8(vreinterpretq_s8_u8(vsliq_n_u8(vandq_u8(l1, m4b), vandq_u8(hq1, mask_lo), 4)), m32s);
                        const int8_t *  sp = sc_base + sb * 8;
                        const int32x4_t sc_lo_q = vcombine_s32(vdup_n_s32((int32_t) sp[0]), vdup_n_s32((int32_t) sp[1]));
                        // Lane half 0: lanes [0..7] (p = 0..4)
                        for (int p = 0; p < 4; p++) {
                            const int8_t * xp = xp_blk[half][sb][p];
                            int32x4_t d0 = vmmlaq_s32(vdupq_n_s32(0), w0, vld1q_s8(xp +  0));
                            d0           = vmmlaq_s32(d0, w1, vld1q_s8(xp + 16));
                            I_q[p]       = vmlaq_s32(I_q[p], sc_lo_q, d0);
                        }
                        // Lane half 1: lanes [8..15] (p = 4..NP) — reuses unpacked w0/w1/sc_lo_q!
                        for (int p = 4; p < NP; p++) {
                            const int8_t * xp = xp_blk[half][sb][p];
                            int32x4_t d0 = vmmlaq_s32(vdupq_n_s32(0), w0, vld1q_s8(xp +  0));
                            d0           = vmmlaq_s32(d0, w1, vld1q_s8(xp + 16));
                            I_q[p]       = vmlaq_s32(I_q[p], sc_lo_q, d0);
                        }
                        const int8x16_t w2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l0, 4), vandq_u8(hq0, mask_hi))), m32s);
                        const int8x16_t w3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l1, 4), vandq_u8(hq1, mask_hi))), m32s);
                        const int32x4_t sc_hi_q = vcombine_s32(vdup_n_s32((int32_t) sp[32]), vdup_n_s32((int32_t) sp[33]));
                        // Lane half 0: lanes [0..7]
                        for (int p = 0; p < 4; p++) {
                            const int8_t * xp = xp_blk[half][sb][p];
                            int32x4_t d1 = vmmlaq_s32(vdupq_n_s32(0), w2, vld1q_s8(xp + 32));
                            d1           = vmmlaq_s32(d1, w3, vld1q_s8(xp + 48));
                            I_q[p]       = vmlaq_s32(I_q[p], sc_hi_q, d1);
                        }
                        // Lane half 1: lanes [8..15] — reuses unpacked w2/w3/sc_hi_q!
                        for (int p = 4; p < NP; p++) {
                            const int8_t * xp = xp_blk[half][sb][p];
                            int32x4_t d1 = vmmlaq_s32(vdupq_n_s32(0), w2, vld1q_s8(xp + 32));
                            d1           = vmmlaq_s32(d1, w3, vld1q_s8(xp + 48));
                            I_q[p]       = vmlaq_s32(I_q[p], sc_hi_q, d1);
                        }
                    };
                    const auto do_pair = [&](int sb_a, int qh_off) {
                        uint8x16_t hq0 = vld1q_u8(qh_base + qh_off);
                        uint8x16_t hq1 = vld1q_u8(qh_base + qh_off + 64);
                        do_sb_with_qh(sb_a, hq0, hq1);
                        hq0 = vshrq_n_u8(hq0, 2);
                        hq1 = vshrq_n_u8(hq1, 2);
                        do_sb_with_qh(sb_a + 2, hq0, hq1);
                    };
                    do_pair(0,   0);
                    do_pair(1, 128);
                }
#endif
                for (int p = 0; p < NP; p++) {
                    float32x4_t xd;
                    if constexpr (USE_PRE) {
                        xd = pre.xd[b][p];
                    } else {
                        const float32x2_t dab = vset_lane_f32(yb[p][b].d, vdup_n_f32(ya[p][b].d), 1);
                        xd                    = vcombine_f32(dab, dab);
                    }
                    const float32x4_t sc = vmulq_f32(wdq[q], xd);
                    float32x4_t a = vld1q_f32(accf_mem[p][q]);
#ifdef KERNELS_SYS_Q6K_ASM
                    // |4I| <= 256*128*128*128 = 2^29. Cancel the exact
                    // factor in SCVTF before the unchanged floating fold.
                    a = vmlaq_f32(a, vcvtq_n_f32_s32(I_q[p], 2), sc);
#else
                    a = vmlaq_f32(a, vcvtq_f32_s32(I_q[p]), sc);
#endif
                    vst1q_f32(accf_mem[p][q], a);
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
static __attribute__((noinline)) void oxe_vl_q6k_run_wide_small(
    int n, float * const * s, const void * vx, const void * const * vy, int nl, int nc
) {
    oxe_vl_q6k_run_wide_body<NP, 16, true>(n, s, vx, vy, nl, nc);
}

template <int NP>
static __attribute__((noinline)) void oxe_vl_q6k_run_wide_large_k(
    int n, float * const * s, const void * vx, const void * const * vy, int nl, int nc
) {
    oxe_vl_q6k_run_wide_body<NP, 48, true>(n, s, vx, vy, nl, nc);
}

template <int NP>
static __attribute__((noinline)) void oxe_vl_q6k_run_wide_fallback(
    int n, float * const * s, const void * vx, const void * const * vy, int nl, int nc
) {
    oxe_vl_q6k_run_wide_body<NP, 1, false>(n, s, vx, vy, nl, nc);
}

template <int NP>
static void oxe_vl_q6k_run_wide(
    int n, float * const * s, const void * vx, const void * const * vy, int nl, int nc
) {
    const int nb = n / QK_K;
    if (nb <= 16) {
        oxe_vl_q6k_run_wide_small<NP>(n, s, vx, vy, nl, nc);
    } else if (nb <= 48) {
        oxe_vl_q6k_run_wide_large_k<NP>(n, s, vx, vy, nl, nc);
    } else {
        oxe_vl_q6k_run_wide_fallback<NP>(n, s, vx, vy, nl, nc);
    }
}

}  // namespace

static void oxe_vl_gemv_q6_K(int n, float * const * s, const void * vx, const void * const * vy, int nl, int nc) {
    if (nl == 1) {
        oxe_vl_q6k_1lane_impl(n, s[0], vx, vy[0], nc);
#ifdef KERNELS_SYS_Q6K_ASM
    } else if (nl <= 2) {
        oxe_vl_q6k_run_wide<1>(n, s, vx, vy, nl, nc);
    } else if (nl <= 4) {
        oxe_vl_q6k_run_wide<2>(n, s, vx, vy, nl, nc);
    } else if (nl <= 6) {
        oxe_vl_q6k_run_wide<3>(n, s, vx, vy, nl, nc);
    } else if (nl <= 8) {
        oxe_vl_q6k_run_wide<4>(n, s, vx, vy, nl, nc);
#else
    } else if (nl <= 2) {
        oxe_vl_q6k_run<1>(n, s, vx, vy, nl, nc);
    } else if (nl <= 4) {
        oxe_vl_q6k_run<2>(n, s, vx, vy, nl, nc);
    } else if (nl <= 6) {
        oxe_vl_q6k_run<3>(n, s, vx, vy, nl, nc);
    } else if (nl <= 8) {
        oxe_vl_q6k_run<4>(n, s, vx, vy, nl, nc);
#endif
    } else if (nl <= 10) {
        oxe_vl_q6k_run_wide<5>(n, s, vx, vy, nl, nc);
    } else if (nl <= 12) {
        oxe_vl_q6k_run_wide<6>(n, s, vx, vy, nl, nc);
    } else if (nl <= 14) {
        oxe_vl_q6k_run_wide<7>(n, s, vx, vy, nl, nc);
    } else {
        oxe_vl_q6k_run_wide<8>(n, s, vx, vy, nl, nc);
    }
}
