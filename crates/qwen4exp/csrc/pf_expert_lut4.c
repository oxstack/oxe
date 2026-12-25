// pf_expert_lut4: Lossless 4-bit signed-LUT transcoder (4-row pre-interleaved SMMLA layout
// `block_lut4_r4`) + ARMv8.6 i8mm/NEON kernels unifying IQ4_XS (kind=0), IQ3_S (kind=1), and
// IQ3_XXS (kind=2) into a single 560-byte 4-row block (140 B/row, identical footprint to row-major).
//
// Pre-interleaved layout eliminates ALL runtime weight vzip transposes:
//   Each 16 B byte-vector in `qs[ib32][k*16 .. +15]` holds 4 rows x 8 weights:
//     lo nibble [0..7]  = row 0, weights 8k..8k+7
//     lo nibble [8..15] = row 1, weights 8k..8k+7
//     hi nibble [0..7]  = row 2, weights 8k..8k+7
//     hi nibble [8..15] = row 3, weights 8k..8k+7
//   So one 16 B load + two vqtbl1q_s8 directly produce SMMLA operands A01 = [r0|r1] and A23 = [r2|r3].
//
// Exactness:
// - IQ4_XS : lut = kvalues_iq4nl[16], d = fp16(x.d), sc[ib] = ls_ib - 32
// - IQ3_S  : iq3s_grid contains exactly 8 magnitudes {1,3,5,7,9,11,13,15} + sign -> 16 int8 LUT
//            d = fp16(x.d), sc[ib] = 1 + 2 * scale_nib
// - IQ3_XXS: iq3xxs_grid contains exactly 8 magnitudes {4,12,20,28,36,44,52,62} + sign -> 16 int8 LUT
//            d = 0.25f * fp16(x.d) (exact IEEE-754 exponent -2), sc[ib] = 1 + 2 * (aux32 >> 28)
//
// Every 256-weight block evaluates:
//   sumi = sum_{ib=0..7} dot32(lut[nibble], q8) * sc[ib]   (exact int32)
//   sumf = fma(d_w * d_x, (float) sumi, sumf)              (one fma per block)
// Compiled with -ffp-contract=off; matches ggml_vec_dot_{iq4_xs,iq3_s,iq3_xxs}_q8_K.
#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "ggml-common.h"

#include "pf_kernels.h"
#include "pf_expert_lut4.h"

#include <arm_neon.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    float   d[4];        // 16 B: exact block scale for rows 0..3
    int8_t  sc[8][4];    // 32 B: signed sub-block scale sc[ib32][r]
    uint8_t qs[8][64];   // 512 B: 8 sub-blocks x 4 chunks of 16 B (lo=[r0|r1], hi=[r2|r3])
} block_lut4_r4;         // 560 bytes total (= 4 x 140 B/row)

_Static_assert(sizeof(block_lut4_r4) == 560, "block_lut4_r4 must be 560 bytes");

enum {
    LUT4_IQ4_XS  = 0,
    LUT4_IQ3_S   = 1,
    LUT4_IQ3_XXS = 2,
};

static const int8_t LUT_IQ3_S[16] = {
     1,  3,  5,  7,  9, 11, 13, 15,
    -1, -3, -5, -7, -9,-11,-13,-15,
};

static const int8_t LUT_IQ3_XXS[16] = {
     4, 12, 20, 28, 36, 44, 52, 62,
    -4,-12,-20,-28,-36,-44,-52,-62,
};

static inline float lut4_f16_to_f32(ggml_half h) {
    __fp16 f;
    memcpy(&f, &h, sizeof(f));
    return (float) f;
}

static inline int8x16_t lut4_load_lut(int kind) {
    switch (kind) {
        case LUT4_IQ4_XS:  return vld1q_s8(kvalues_iq4nl);
        case LUT4_IQ3_S:   return vld1q_s8(LUT_IQ3_S);
        case LUT4_IQ3_XXS: return vld1q_s8(LUT_IQ3_XXS);
        default:           abort();
    }
}

static inline uint8_t iq3s_mag_to_nib(uint8_t mag, int neg) {
    if ((mag & 1u) == 0u || mag > 15u) abort();
    return (uint8_t) (((mag - 1u) >> 1) | (neg ? 8u : 0u));
}

static inline uint8_t iq3xxs_mag_to_nib(uint8_t mag, int neg) {
    uint8_t idx;
    switch (mag) {
        case  4: idx = 0; break;
        case 12: idx = 1; break;
        case 20: idx = 2; break;
        case 28: idx = 3; break;
        case 36: idx = 4; break;
        case 44: idx = 5; break;
        case 52: idx = 6; break;
        case 62: idx = 7; break;
        default: abort();
    }
    return (uint8_t) (idx | (neg ? 8u : 0u));
}

static void lut4_extract_raw_block(int kind, const void * src, int64_t b,
                                   float * d_out, int8_t sc_out[8], uint8_t nib_out[8][32]) {
    if (kind == LUT4_IQ4_XS) {
        const block_iq4_xs * in = ((const block_iq4_xs *) src) + b;
        *d_out = lut4_f16_to_f32(in->d);
        uint16_t h = in->scales_h;
        for (int ib = 0; ib < 4; ++ib) {
            const int ls1 = ((in->scales_l[ib] & 0x0f) | ((h << 4) & 0x30)) - 32;
            const int ls2 = ((in->scales_l[ib] >> 4) | ((h << 2) & 0x30)) - 32;
            h >>= 4;
            sc_out[2 * ib + 0] = (int8_t) ls1;
            sc_out[2 * ib + 1] = (int8_t) ls2;
        }
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint8_t * q = in->qs + ib32 * 16;
            for (int j = 0; j < 16; ++j) {
                nib_out[ib32][j]      = (uint8_t) (q[j] & 0x0fu);
                nib_out[ib32][j + 16] = (uint8_t) (q[j] >> 4);
            }
        }
        return;
    }

    if (kind == LUT4_IQ3_S) {
        const block_iq3_s * in = ((const block_iq3_s *) src) + b;
        *d_out = lut4_f16_to_f32(in->d);
        const uint8_t * qs = in->qs;
        const uint8_t * qh = in->qh;
        const uint8_t * signs = in->signs;
        for (int ib = 0; ib < 4; ++ib) {
            sc_out[2 * ib + 0] = (int8_t) (1 + 2 * (in->scales[ib] & 0x0f));
            sc_out[2 * ib + 1] = (int8_t) (1 + 2 * (in->scales[ib] >> 4));
        }
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint8_t hbyte = qh[ib32];
            for (int l = 0; l < 4; ++l) {
                const uint16_t idx1 = (uint16_t) qs[ib32 * 8 + 2 * l + 0]
                                    | (((uint16_t) ((hbyte >> (2 * l + 0)) & 1u)) << 8);
                const uint16_t idx2 = (uint16_t) qs[ib32 * 8 + 2 * l + 1]
                                    | (((uint16_t) ((hbyte >> (2 * l + 1)) & 1u)) << 8);
                const uint8_t * g1 = (const uint8_t *) (iq3s_grid + idx1);
                const uint8_t * g2 = (const uint8_t *) (iq3s_grid + idx2);
                const uint8_t sb = signs[ib32 * 4 + l];
                for (int j = 0; j < 4; ++j) {
                    nib_out[ib32][l * 8 + j + 0] = iq3s_mag_to_nib(g1[j], (sb >> (j + 0)) & 1);
                    nib_out[ib32][l * 8 + j + 4] = iq3s_mag_to_nib(g2[j], (sb >> (j + 4)) & 1);
                }
            }
        }
        return;
    }

    if (kind == LUT4_IQ3_XXS) {
        const block_iq3_xxs * in = ((const block_iq3_xxs *) src) + b;
        *d_out = 0.25f * lut4_f16_to_f32(in->d);
        const uint8_t * q3 = in->qs;
        const uint8_t * gas = in->qs + QK_K / 4;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            uint32_t aux32;
            memcpy(&aux32, gas + ib32 * 4, sizeof(uint32_t));
            sc_out[ib32] = (int8_t) (2 * (aux32 >> 28) + 1);
            for (int l = 0; l < 4; ++l) {
                const uint8_t * g1 = (const uint8_t *) (iq3xxs_grid + q3[ib32 * 8 + 2 * l + 0]);
                const uint8_t * g2 = (const uint8_t *) (iq3xxs_grid + q3[ib32 * 8 + 2 * l + 1]);
                const uint8_t sb = ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
                for (int j = 0; j < 4; ++j) {
                    nib_out[ib32][l * 8 + j + 0] = iq3xxs_mag_to_nib(g1[j], (sb & kmask_iq2xs[j + 0]) != 0);
                    nib_out[ib32][l * 8 + j + 4] = iq3xxs_mag_to_nib(g2[j], (sb & kmask_iq2xs[j + 4]) != 0);
                }
            }
        }
        return;
    }

    abort();
}

// Losslessly transcode `nrows` (multiple of 4) raw GGUF rows (`ne00` cols, multiple of 256)
// into 4-row pre-interleaved `block_lut4_r4`. Returns 0 on success, -1 on invalid args.
int pf_lut4_transcode_rows(int kind, int64_t ne00, int64_t nrows, const void * src, void * dst) {
    if (ne00 <= 0 || (ne00 % QK_K) != 0 || nrows <= 0 || (nrows % 4) != 0 || !src || !dst) return -1;
    if (kind != LUT4_IQ4_XS && kind != LUT4_IQ3_S && kind != LUT4_IQ3_XXS) return -1;

    const int64_t nb = ne00 / QK_K;
    const int64_t ng = nrows / 4;
    block_lut4_r4 * out = (block_lut4_r4 *) dst;

    for (int64_t g = 0; g < ng; ++g) {
        for (int64_t ibl = 0; ibl < nb; ++ibl) {
            block_lut4_r4 * dst_b = out + g * nb + ibl;
            int8_t  sc_r[4][8];
            uint8_t nib_r[4][8][32];
            for (int r = 0; r < 4; ++r) {
                lut4_extract_raw_block(kind, src, (4 * g + r) * nb + ibl,
                                       &dst_b->d[r], sc_r[r], nib_r[r]);
            }
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                for (int r = 0; r < 4; ++r) {
                    dst_b->sc[ib32][r] = sc_r[r][ib32];
                }
                for (int k = 0; k < 4; ++k) {
                    uint8_t * dst16 = dst_b->qs[ib32] + k * 16;
                    for (int j = 0; j < 8; ++j) {
                        const int idx = 8 * k + j;
                        dst16[j]     = (uint8_t) (nib_r[0][ib32][idx] | (nib_r[2][ib32][idx] << 4));
                        dst16[j + 8] = (uint8_t) (nib_r[1][ib32][idx] | (nib_r[3][ib32][idx] << 4));
                    }
                }
            }
        }
    }
    return 0;
}

// Decode 4 pre-interleaved block_lut4_r4 rows into pf_tile8x4_two operands (prefill SMMLA tiles).
// Zero scatter stores: straight 128-bit sequential vst1q_s8 directly into wc.
static void pf_lut4_r4_decode4(int8x16_t lut, const block_lut4_r4 * grp, int64_t nb,
                               int8_t * wc, int16_t * wsc, float * wd) {
    const uint8x16_t m4 = vdupq_n_u8(0x0f);
    for (int64_t i = 0; i < nb; ++i) {
        const block_lut4_r4 * blk = grp + i;
        vst1q_f32(wd + i * 4, vld1q_f32(blk->d));
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            int32_t sc_raw;
            memcpy(&sc_raw, blk->sc[ib32], sizeof(sc_raw));
            const int8x8_t sc8 = vreinterpret_s8_s32(vdup_n_s32(sc_raw));
            vst1_s16(wsc + (i * 8 + ib32) * 4, vget_low_s16(vmovl_s8(sc8)));

            int8_t * dst_w = wc + (size_t) (i * 32 + ib32 * 4) * 32;
            const uint8_t * q = blk->qs[ib32];
            for (int k = 0; k < 4; ++k) {
                const uint8x16_t v = vld1q_u8(q + k * 16);
                vst1q_s8(dst_w + k * 32 +  0, vqtbl1q_s8(lut, vandq_u8(v, m4)));
                vst1q_s8(dst_w + k * 32 + 16, vqtbl1q_s8(lut, vshrq_n_u8(v, 4)));
            }
        }
    }
}

size_t pf_expert_lut4_scratch(int64_t ne00, int64_t nrows) {
    const size_t g = (size_t) nrows / 4, nb = (size_t) ne00 / QK_K;
    return g * ((size_t) ne00 * 4 + nb * 8 * 4 * sizeof(int16_t) + nb * 4 * sizeof(float)) + 64;
}

void pf_expert_lut4_rows(int kind, int64_t ne00, const void * vx, int64_t nrows,
                         const int8_t * xc, const float * xd, int64_t ngroups,
                         float * const * s, void * scratch) {
    const int8x16_t lut = lut4_load_lut(kind);
    const int64_t nb = ne00 / QK_K, ng = nrows / 4;
    float * wd = (float *) scratch;
    int16_t * wsc = (int16_t *) (wd + (size_t) ng * nb * 4);
    int8_t * wc = (int8_t *) (wsc + (size_t) ng * nb * 8 * 4);
    const block_lut4_r4 * bx = (const block_lut4_r4 *) vx;
    for (int64_t x = 0; x < ng; ++x) {
        pf_lut4_r4_decode4(lut, bx + x * nb, nb, wc + (size_t) x * ne00 * 4,
                           wsc + (size_t) x * nb * 32, wd + (size_t) x * nb * 4);
    }
    for (int64_t g = 0; g < ngroups; ++g) {
        const int8_t * gx = xc + (size_t) g * ne00 * 8;
        const float * gd = xd + (size_t) g * nb * 8;
        float * const * gs = s + g * 8;
        for (int64_t x = 0; x < ng; ++x) {
            float tile[32];
            pf_tile8x4_two(gx, wc + (size_t) x * ne00 * 4, wsc + (size_t) x * nb * 32,
                           (size_t) nb, 8, 4, gd, wd + (size_t) x * nb * 4, tile, 4, 1);
            for (int t = 0; t < 8; ++t) {
                if (gs[t]) vst1q_f32(gs[t] + 4 * x, vld1q_f32(tile + 4 * t));
            }
        }
    }
}

static inline int32x4_t lut4_load_sc4(const int8_t sc[4]) {
    int32_t raw;
    memcpy(&raw, sc, sizeof(raw));
    return vmovl_s16(vget_low_s16(vmovl_s8(vreinterpret_s8_s32(vdup_n_s32(raw)))));
}

static inline void lut4_prefetch_blk(const block_lut4_r4 * p) {
    const char * cp = (const char *) p;
    __builtin_prefetch(cp +   0, 0, 0);
    __builtin_prefetch(cp + 256, 0, 0);
    __builtin_prefetch(cp + 512, 0, 0);
}

#if defined(__ARM_FEATURE_MATMUL_INT8)
static inline void lut4_r4_build_xp_buf(int64_t nb,
                                        const block_q8_K * const y[8],
                                        int n_pairs,
                                        int8_t xp_buf[4][8][8][64]) {
    for (int p = 0; p < n_pairs; ++p) {
        for (int64_t ibl = 0; ibl < nb; ++ibl) {
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const int8_t * qa = y[2 * p + 0][ibl].qs + ib32 * 32;
                const int8_t * qb = y[2 * p + 1][ibl].qs + ib32 * 32;
                const int64x2_t ta0 = vreinterpretq_s64_s8(vld1q_s8(qa +  0));
                const int64x2_t tb0 = vreinterpretq_s64_s8(vld1q_s8(qb +  0));
                const int64x2_t ta1 = vreinterpretq_s64_s8(vld1q_s8(qa + 16));
                const int64x2_t tb1 = vreinterpretq_s64_s8(vld1q_s8(qb + 16));
                int8_t * dst = xp_buf[p][ibl][ib32];
                vst1q_s8(dst +  0, vreinterpretq_s8_s64(vzip1q_s64(ta0, tb0)));
                vst1q_s8(dst + 16, vreinterpretq_s8_s64(vzip2q_s64(ta0, tb0)));
                vst1q_s8(dst + 32, vreinterpretq_s8_s64(vzip1q_s64(ta1, tb1)));
                vst1q_s8(dst + 48, vreinterpretq_s8_s64(vzip2q_s64(ta1, tb1)));
            }
        }
    }
}

static inline void lut4_r4_vl_smmla_run(int8x16_t lut, int64_t nb, int64_t ng,
                                        const block_lut4_r4 * bx,
                                        const block_q8_K * const y[8],
                                        const int8_t xp_buf[4][8][8][64],
                                        int use_pre,
                                        float * const * s,
                                        int n_pairs, int has_odd) {
    const uint8x16_t m4 = vdupq_n_u8(0x0f);
    const int32x4_t vz = vdupq_n_s32(0);
    const int odd_l = n_pairs * 2;
    const int64_t total_blks = ng * nb;

    for (int64_t g = 0; g < ng; ++g) {
        const block_lut4_r4 * grp = bx + g * nb;
        float32x4_t sf01[4] = { vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f) };
        float32x4_t sf23[4] = { vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f) };
        float32x4_t sf_odd  = vdupq_n_f32(0.0f);

        for (int64_t ibl = 0; ibl < nb; ++ibl) {
            const int64_t lin = g * nb + ibl;
            const block_lut4_r4 * blk = grp + ibl;
            if (lin + 2 < total_blks) {
                lut4_prefetch_blk(blk + 2);
            }
            int32x4_t sum01[4] = { vz, vz, vz, vz };
            int32x4_t sum23[4] = { vz, vz, vz, vz };
            int32x4_t sum_odd  = vz;

            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const uint8_t * q = blk->qs[ib32];
                const uint8x16_t v0 = vld1q_u8(q +  0);
                const uint8x16_t v1 = vld1q_u8(q + 16);
                const uint8x16_t v2 = vld1q_u8(q + 32);
                const uint8x16_t v3 = vld1q_u8(q + 48);

                const int8x16_t A01_0 = vqtbl1q_s8(lut, vandq_u8(v0, m4));
                const int8x16_t A23_0 = vqtbl1q_s8(lut, vshrq_n_u8(v0, 4));
                const int8x16_t A01_1 = vqtbl1q_s8(lut, vandq_u8(v1, m4));
                const int8x16_t A23_1 = vqtbl1q_s8(lut, vshrq_n_u8(v1, 4));
                const int8x16_t A01_2 = vqtbl1q_s8(lut, vandq_u8(v2, m4));
                const int8x16_t A23_2 = vqtbl1q_s8(lut, vshrq_n_u8(v2, 4));
                const int8x16_t A01_3 = vqtbl1q_s8(lut, vandq_u8(v3, m4));
                const int8x16_t A23_3 = vqtbl1q_s8(lut, vshrq_n_u8(v3, 4));

                const int32x4_t sc4  = lut4_load_sc4(blk->sc[ib32]);
                const int32x4_t vs01 = vzip1q_s32(sc4, sc4);
                const int32x4_t vs23 = vzip2q_s32(sc4, sc4);

                for (int p = 0; p < n_pairs; ++p) {
                    int8x16_t X0, X1, X2, X3;
                    if (use_pre) {
                        const int8_t * xp = xp_buf[p][ibl][ib32];
                        X0 = vld1q_s8(xp +  0);
                        X1 = vld1q_s8(xp + 16);
                        X2 = vld1q_s8(xp + 32);
                        X3 = vld1q_s8(xp + 48);
                    } else {
                        const int8_t * qa = y[2 * p + 0][ibl].qs + ib32 * 32;
                        const int8_t * qb = y[2 * p + 1][ibl].qs + ib32 * 32;
                        const int64x2_t ta0 = vreinterpretq_s64_s8(vld1q_s8(qa +  0));
                        const int64x2_t tb0 = vreinterpretq_s64_s8(vld1q_s8(qb +  0));
                        const int64x2_t ta1 = vreinterpretq_s64_s8(vld1q_s8(qa + 16));
                        const int64x2_t tb1 = vreinterpretq_s64_s8(vld1q_s8(qb + 16));
                        X0 = vreinterpretq_s8_s64(vzip1q_s64(ta0, tb0));
                        X1 = vreinterpretq_s8_s64(vzip2q_s64(ta0, tb0));
                        X2 = vreinterpretq_s8_s64(vzip1q_s64(ta1, tb1));
                        X3 = vreinterpretq_s8_s64(vzip2q_s64(ta1, tb1));
                    }

                    int32x4_t p01 = vmmlaq_s32(vz,  A01_0, X0);
                    int32x4_t p23 = vmmlaq_s32(vz,  A23_0, X0);
                    p01           = vmmlaq_s32(p01, A01_1, X1);
                    p23           = vmmlaq_s32(p23, A23_1, X1);
                    p01           = vmmlaq_s32(p01, A01_2, X2);
                    p23           = vmmlaq_s32(p23, A23_2, X2);
                    p01           = vmmlaq_s32(p01, A01_3, X3);
                    p23           = vmmlaq_s32(p23, A23_3, X3);

                    sum01[p] = vmlaq_s32(sum01[p], p01, vs01);
                    sum23[p] = vmlaq_s32(sum23[p], p23, vs23);
                }

                if (has_odd) {
                    const int8_t * qo = y[odd_l][ibl].qs + ib32 * 32;
                    const int8x16_t xo0 = vreinterpretq_s8_s64(vld1q_dup_s64((const int64_t *) (qo +  0)));
                    const int8x16_t xo1 = vreinterpretq_s8_s64(vld1q_dup_s64((const int64_t *) (qo +  8)));
                    const int8x16_t xo2 = vreinterpretq_s8_s64(vld1q_dup_s64((const int64_t *) (qo + 16)));
                    const int8x16_t xo3 = vreinterpretq_s8_s64(vld1q_dup_s64((const int64_t *) (qo + 24)));

                    int32x4_t d01 = vdotq_s32(vz,  A01_0, xo0);
                    int32x4_t d23 = vdotq_s32(vz,  A23_0, xo0);
                    d01           = vdotq_s32(d01, A01_1, xo1);
                    d23           = vdotq_s32(d23, A23_1, xo1);
                    d01           = vdotq_s32(d01, A01_2, xo2);
                    d23           = vdotq_s32(d23, A23_2, xo2);
                    d01           = vdotq_s32(d01, A01_3, xo3);
                    d23           = vdotq_s32(d23, A23_3, xo3);

                    sum_odd = vmlaq_s32(sum_odd, vpaddq_s32(d01, d23), sc4);
                }
            }

            const float32x4_t wd4  = vld1q_f32(blk->d);
            const float32x4_t wd01 = vzip1q_f32(wd4, wd4);
            const float32x4_t wd23 = vzip2q_f32(wd4, wd4);
            for (int p = 0; p < n_pairs; ++p) {
                const float32x2_t dxy = vset_lane_f32(y[2 * p + 1][ibl].d, vdup_n_f32(y[2 * p + 0][ibl].d), 1);
                const float32x4_t xd  = vcombine_f32(dxy, dxy);
                sf01[p] = vfmaq_f32(sf01[p], vmulq_f32(wd01, xd), vcvtq_f32_s32(sum01[p]));
                sf23[p] = vfmaq_f32(sf23[p], vmulq_f32(wd23, xd), vcvtq_f32_s32(sum23[p]));
            }
            if (has_odd) {
                const float32x4_t vdo = vmulq_f32(wd4, vdupq_n_f32(y[odd_l][ibl].d));
                sf_odd = vfmaq_f32(sf_odd, vdo, vcvtq_f32_s32(sum_odd));
            }
        }

        for (int p = 0; p < n_pairs; ++p) {
            vst1q_f32(s[2 * p + 0] + 4 * g, vuzp1q_f32(sf01[p], sf23[p]));
            vst1q_f32(s[2 * p + 1] + 4 * g, vuzp2q_f32(sf01[p], sf23[p]));
        }
        if (has_odd) {
            vst1q_f32(s[odd_l] + 4 * g, sf_odd);
        }
    }
}

// Keep Clang from reserving the fallback's 16 KiB activation buffer in
// the public entry points on top of the assembly path's own scratch.
#ifdef QWEN4_LUT4_ASM
#define LUT4_CORE static __attribute__((noinline))
#else
#define LUT4_CORE static inline
#endif
LUT4_CORE void lut4_r4_vl_smmla_core(int8x16_t lut, int64_t nb, int64_t ng,
                                         const block_lut4_r4 * bx,
                                         const block_q8_K * const y[8],
                                         float * const * s,
                                         int n_pairs, int has_odd) {
    // Hoist activation-pair interleaving out of the row-group loop (<= 16 KiB in L1D for nb <= 8):
    // eliminates ng * nb * 8 * n_pairs redundant vzip1/vzip2 ops across gate/up/down matmuls.
    _Alignas(64) int8_t xp_buf[4][8][8][64];
    const int use_pre = (nb <= 8);
    if (use_pre) {
        lut4_r4_build_xp_buf(nb, y, n_pairs, xp_buf);
    }
    lut4_r4_vl_smmla_run(lut, nb, ng, bx, y, xp_buf, use_pre, s, n_pairs, has_odd);
}

LUT4_CORE void lut4_r4_vl_gate_up_smmla_core(int8x16_t lut, int64_t nb, int64_t ng,
                                                 const block_lut4_r4 * bx_gate,
                                                 const block_lut4_r4 * bx_up,
                                                 const block_q8_K * const y[8],
                                                 float * const * s_gate,
                                                 float * const * s_up,
                                                 int n_pairs, int has_odd) {
    // Build the 16 KiB L1D-resident activation interleave ONCE and evaluate BOTH gate and up against it!
    _Alignas(64) int8_t xp_buf[4][8][8][64];
    const int use_pre = (nb <= 8);
    if (use_pre) {
        lut4_r4_build_xp_buf(nb, y, n_pairs, xp_buf);
    }
    lut4_r4_vl_smmla_run(lut, nb, ng, bx_gate, y, xp_buf, use_pre, s_gate, n_pairs, has_odd);
    lut4_r4_vl_smmla_run(lut, nb, ng, bx_up,   y, xp_buf, use_pre, s_up,   n_pairs, has_odd);
}

#undef LUT4_CORE

// Wide single-unpack SMMLA path for nl in 9..=16 (n_pairs = 5..8, optional odd lane):
// Unpacks block_lut4_r4 nibbles & LUT ONCE per (ibl, ib32) across all 9..16 lanes, keeping
// sf01_mem/sf23_mem in L1 stack and splitting A01 / A23 passes so peak Q-regs <= 24 (0 spills).
static inline void lut4_r4_build_xp_buf_wide(int64_t nb,
                                             const block_q8_K * const y[16],
                                             int n_pairs,
                                             int8_t xp_buf[8][16][8][64]) {
    for (int p = 0; p < n_pairs; ++p) {
        for (int64_t ibl = 0; ibl < nb; ++ibl) {
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const int8_t * qa = y[2 * p + 0][ibl].qs + ib32 * 32;
                const int8_t * qb = y[2 * p + 1][ibl].qs + ib32 * 32;
                const int64x2_t ta0 = vreinterpretq_s64_s8(vld1q_s8(qa +  0));
                const int64x2_t tb0 = vreinterpretq_s64_s8(vld1q_s8(qb +  0));
                const int64x2_t ta1 = vreinterpretq_s64_s8(vld1q_s8(qa + 16));
                const int64x2_t tb1 = vreinterpretq_s64_s8(vld1q_s8(qb + 16));
                int8_t * dst = xp_buf[p][ibl][ib32];
                vst1q_s8(dst +  0, vreinterpretq_s8_s64(vzip1q_s64(ta0, tb0)));
                vst1q_s8(dst + 16, vreinterpretq_s8_s64(vzip2q_s64(ta0, tb0)));
                vst1q_s8(dst + 32, vreinterpretq_s8_s64(vzip1q_s64(ta1, tb1)));
                vst1q_s8(dst + 48, vreinterpretq_s8_s64(vzip2q_s64(ta1, tb1)));
            }
        }
    }
}

static inline void lut4_r4_vl_smmla_wide_run(int8x16_t lut, int64_t nb, int64_t ng,
                                             const block_lut4_r4 * bx,
                                             const block_q8_K * const y[16],
                                             const int8_t xp_buf[8][16][8][64],
                                             int use_pre,
                                             float * const * s,
                                             int n_pairs, int has_odd) {
    const uint8x16_t m4 = vdupq_n_u8(0x0f);
    const int32x4_t vz = vdupq_n_s32(0);
    const int odd_l = n_pairs * 2;
    const int64_t total_blks = ng * nb;

    for (int64_t g = 0; g < ng; ++g) {
        const block_lut4_r4 * grp = bx + g * nb;
        _Alignas(64) float sf01_mem[8][4];
        _Alignas(64) float sf23_mem[8][4];
        for (int p = 0; p < n_pairs; ++p) {
            vst1q_f32(sf01_mem[p], vdupq_n_f32(0.0f));
            vst1q_f32(sf23_mem[p], vdupq_n_f32(0.0f));
        }
        float32x4_t sf_odd = vdupq_n_f32(0.0f);

        for (int64_t ibl = 0; ibl < nb; ++ibl) {
            const int64_t lin = g * nb + ibl;
            const block_lut4_r4 * blk = grp + ibl;
            if (lin + 2 < total_blks) {
                lut4_prefetch_blk(blk + 2);
            }
            _Alignas(64) int32_t sum01_mem[8][4];
            _Alignas(64) int32_t sum23_mem[8][4];
            for (int p = 0; p < n_pairs; ++p) {
                vst1q_s32(sum01_mem[p], vz);
                vst1q_s32(sum23_mem[p], vz);
            }
            int32x4_t sum_odd = vz;

            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const uint8_t * q = blk->qs[ib32];
                const uint8x16_t v0 = vld1q_u8(q +  0);
                const uint8x16_t v1 = vld1q_u8(q + 16);
                const uint8x16_t v2 = vld1q_u8(q + 32);
                const uint8x16_t v3 = vld1q_u8(q + 48);

                const int8x16_t A01_0 = vqtbl1q_s8(lut, vandq_u8(v0, m4));
                const int8x16_t A23_0 = vqtbl1q_s8(lut, vshrq_n_u8(v0, 4));
                const int8x16_t A01_1 = vqtbl1q_s8(lut, vandq_u8(v1, m4));
                const int8x16_t A23_1 = vqtbl1q_s8(lut, vshrq_n_u8(v1, 4));
                const int8x16_t A01_2 = vqtbl1q_s8(lut, vandq_u8(v2, m4));
                const int8x16_t A23_2 = vqtbl1q_s8(lut, vshrq_n_u8(v2, 4));
                const int8x16_t A01_3 = vqtbl1q_s8(lut, vandq_u8(v3, m4));
                const int8x16_t A23_3 = vqtbl1q_s8(lut, vshrq_n_u8(v3, 4));

                const int32x4_t sc4  = lut4_load_sc4(blk->sc[ib32]);
                const int32x4_t vs01 = vzip1q_s32(sc4, sc4);
                const int32x4_t vs23 = vzip2q_s32(sc4, sc4);

                for (int p = 0; p < n_pairs; ++p) {
                    int8x16_t X0, X1, X2, X3;
                    if (use_pre) {
                        const int8_t * xp = xp_buf[p][ibl][ib32];
                        X0 = vld1q_s8(xp +  0);
                        X1 = vld1q_s8(xp + 16);
                        X2 = vld1q_s8(xp + 32);
                        X3 = vld1q_s8(xp + 48);
                    } else {
                        const int8_t * qa = y[2 * p + 0][ibl].qs + ib32 * 32;
                        const int8_t * qb = y[2 * p + 1][ibl].qs + ib32 * 32;
                        const int64x2_t ta0 = vreinterpretq_s64_s8(vld1q_s8(qa +  0));
                        const int64x2_t tb0 = vreinterpretq_s64_s8(vld1q_s8(qb +  0));
                        const int64x2_t ta1 = vreinterpretq_s64_s8(vld1q_s8(qa + 16));
                        const int64x2_t tb1 = vreinterpretq_s64_s8(vld1q_s8(qb + 16));
                        X0 = vreinterpretq_s8_s64(vzip1q_s64(ta0, tb0));
                        X1 = vreinterpretq_s8_s64(vzip2q_s64(ta0, tb0));
                        X2 = vreinterpretq_s8_s64(vzip1q_s64(ta1, tb1));
                        X3 = vreinterpretq_s8_s64(vzip2q_s64(ta1, tb1));
                    }

                    int32x4_t p01 = vmmlaq_s32(vz,  A01_0, X0);
                    int32x4_t p23 = vmmlaq_s32(vz,  A23_0, X0);
                    p01           = vmmlaq_s32(p01, A01_1, X1);
                    p23           = vmmlaq_s32(p23, A23_1, X1);
                    p01           = vmmlaq_s32(p01, A01_2, X2);
                    p23           = vmmlaq_s32(p23, A23_2, X2);
                    p01           = vmmlaq_s32(p01, A01_3, X3);
                    p23           = vmmlaq_s32(p23, A23_3, X3);

                    vst1q_s32(sum01_mem[p], vmlaq_s32(vld1q_s32(sum01_mem[p]), p01, vs01));
                    vst1q_s32(sum23_mem[p], vmlaq_s32(vld1q_s32(sum23_mem[p]), p23, vs23));
                }

                if (has_odd) {
                    const int8_t * qo = y[odd_l][ibl].qs + ib32 * 32;
                    const int8x16_t xo0 = vreinterpretq_s8_s64(vld1q_dup_s64((const int64_t *) (qo +  0)));
                    const int8x16_t xo1 = vreinterpretq_s8_s64(vld1q_dup_s64((const int64_t *) (qo +  8)));
                    const int8x16_t xo2 = vreinterpretq_s8_s64(vld1q_dup_s64((const int64_t *) (qo + 16)));
                    const int8x16_t xo3 = vreinterpretq_s8_s64(vld1q_dup_s64((const int64_t *) (qo + 24)));

                    int32x4_t d01 = vdotq_s32(vz,  A01_0, xo0);
                    int32x4_t d23 = vdotq_s32(vz,  A23_0, xo0);
                    d01           = vdotq_s32(d01, A01_1, xo1);
                    d23           = vdotq_s32(d23, A23_1, xo1);
                    d01           = vdotq_s32(d01, A01_2, xo2);
                    d23           = vdotq_s32(d23, A23_2, xo2);
                    d01           = vdotq_s32(d01, A01_3, xo3);
                    d23           = vdotq_s32(d23, A23_3, xo3);

                    sum_odd = vmlaq_s32(sum_odd, vpaddq_s32(d01, d23), sc4);
                }
            }

            const float32x4_t wd4  = vld1q_f32(blk->d);
            const float32x4_t wd01 = vzip1q_f32(wd4, wd4);
            const float32x4_t wd23 = vzip2q_f32(wd4, wd4);
            for (int p = 0; p < n_pairs; ++p) {
                const float32x2_t dxy = vset_lane_f32(y[2 * p + 1][ibl].d, vdup_n_f32(y[2 * p + 0][ibl].d), 1);
                const float32x4_t xd  = vcombine_f32(dxy, dxy);
                vst1q_f32(sf01_mem[p], vfmaq_f32(vld1q_f32(sf01_mem[p]), vmulq_f32(wd01, xd), vcvtq_f32_s32(vld1q_s32(sum01_mem[p]))));
                vst1q_f32(sf23_mem[p], vfmaq_f32(vld1q_f32(sf23_mem[p]), vmulq_f32(wd23, xd), vcvtq_f32_s32(vld1q_s32(sum23_mem[p]))));
            }
            if (has_odd) {
                const float32x4_t vdo = vmulq_f32(wd4, vdupq_n_f32(y[odd_l][ibl].d));
                sf_odd = vfmaq_f32(sf_odd, vdo, vcvtq_f32_s32(sum_odd));
            }
        }

        for (int p = 0; p < n_pairs; ++p) {
            const float32x4_t a01 = vld1q_f32(sf01_mem[p]);
            const float32x4_t a23 = vld1q_f32(sf23_mem[p]);
            vst1q_f32(s[2 * p + 0] + 4 * g, vuzp1q_f32(a01, a23));
            vst1q_f32(s[2 * p + 1] + 4 * g, vuzp2q_f32(a01, a23));
        }
        if (has_odd) {
            vst1q_f32(s[odd_l] + 4 * g, sf_odd);
        }
    }
}

static __attribute__((noinline)) void lut4_r4_vl_smmla_wide_core(int8x16_t lut, int64_t nb, int64_t ng,
                                                                 const block_lut4_r4 * bx,
                                                                 const block_q8_K * const y[16],
                                                                 float * const * s,
                                                                 int n_pairs, int has_odd) {
    _Alignas(64) int8_t xp_buf[8][16][8][64];
    const int use_pre = (nb <= 16);
    if (use_pre) {
        lut4_r4_build_xp_buf_wide(nb, y, n_pairs, xp_buf);
    }
    lut4_r4_vl_smmla_wide_run(lut, nb, ng, bx, y, xp_buf, use_pre, s, n_pairs, has_odd);
}

static __attribute__((noinline)) void lut4_r4_vl_gate_up_smmla_wide_core(int8x16_t lut, int64_t nb, int64_t ng,
                                                                         const block_lut4_r4 * bx_gate,
                                                                         const block_lut4_r4 * bx_up,
                                                                         const block_q8_K * const y[16],
                                                                         float * const * s_gate,
                                                                         float * const * s_up,
                                                                         int n_pairs, int has_odd) {
    _Alignas(64) int8_t xp_buf[8][16][8][64];
    const int use_pre = (nb <= 16);
    if (use_pre) {
        lut4_r4_build_xp_buf_wide(nb, y, n_pairs, xp_buf);
    }
    lut4_r4_vl_smmla_wide_run(lut, nb, ng, bx_gate, y, xp_buf, use_pre, s_gate, n_pairs, has_odd);
    lut4_r4_vl_smmla_wide_run(lut, nb, ng, bx_up,   y, xp_buf, use_pre, s_up,   n_pairs, has_odd);
}

#ifdef QWEN4_LUT4_ASM
_Static_assert(sizeof(block_q8_K) == 292 && offsetof(block_q8_K, d) == 0 &&
               offsetof(block_q8_K, qs) == 4, "pf_lut4.S Q8_K layout");
_Static_assert(offsetof(block_lut4_r4, sc) == 16 && offsetof(block_lut4_r4, qs) == 48,
               "pf_lut4.S weight layout");

typedef void lut4_kernel(const block_lut4_r4 *, const void *, const block_q8_K * const *,
                         float * const *, int64_t, int64_t, int, int8x16_t);
extern void pf_lut4_pack(void *, const block_q8_K * const *, int64_t, int);
extern void pf_lut4_decode(const block_lut4_r4 *, const block_q8_K *, float *, int64_t, int64_t, int8x16_t);
extern lut4_kernel pf_lut4_1, pf_lut4_2, pf_lut4_3, pf_lut4_4;

// Keep the existing staging bounds and share the packed activation across gate and up.
// A duplicate last input supplies the unused SMMLA column. Only nl destinations exist.
static __attribute__((noinline)) void lut4_asm_run(int8x16_t lut, int64_t nb, int64_t ng,
        const block_lut4_r4 * bx, const block_lut4_r4 * up, const block_q8_K ** y,
        float * const * s, float * const * s_up, int nl) {
    static lut4_kernel * const kernels[] = {
        pf_lut4_1, pf_lut4_2, pf_lut4_3, pf_lut4_4
    };
    const int pairs = (nl + 1) / 2;
    if (nl & 1) y[nl] = y[nl - 1];
    // Bounded by the dispatch guard (8 pairs x 16 blocks x 512 B).
    // Pack only the active blocks so short K does not stride by 8 KiB.
    _Alignas(64) int8_t xp[pairs][nb][512];
    pf_lut4_pack(xp, y, nb, pairs);
    // Four pairs leave eight registers for the FP folds. Revisit weights
    // for the remaining lanes while sharing the original packed inputs.
    for (int i = 0; i < pairs; i += 4) {
        const int n = nl - 2 * i > 8 ? 8 : nl - 2 * i;
        lut4_kernel * kernel = kernels[(n - 1) / 2];
        kernel(bx, xp + i, y + 2 * i, s + 2 * i, nb, ng, n, lut);
        if (up) kernel(up, xp + i, y + 2 * i, s_up + 2 * i, nb, ng, n, lut);
    }
}
#endif
#endif

// Multi-lane GEMV/GEMM for 4-row pre-interleaved block_lut4_r4 (nl in 1..=16, nrows % 4 == 0):
// Assembly uses padded pairs for nl >= 2 within the staging limits.
// Intrinsics fallback:
// - nl == 1: single-stream 4-row SDOT with 2-block streaming lookahead (`PRFM PLDL1STRM`).
// - nl in 2..=8: 4-row x floor(nl/2) ARMv8.6 i8mm SMMLA tiles + exact 4-row SDOT tail for odd nl.
// - nl in 9..=16: single-unpack wide SMMLA across all 5..8 lane pairs (+ odd SDOT tail).
void pf_expert_lut4_vl(int kind, int64_t ne00, const void * vx, int64_t nrows,
                       const void * const * vy, float * const * s, int nl) {
    if (nl <= 0 || nl > 16 || (nrows % 4) != 0) abort();
    const int64_t nb = ne00 / QK_K;
    const int64_t ng = nrows / 4;
    const block_lut4_r4 * bx = (const block_lut4_r4 *) vx;
    const int8x16_t lut = lut4_load_lut(kind);

    if (nl == 1) {
#if defined(QWEN4_LUT4_ASM) && defined(__ARM_FEATURE_MATMUL_INT8)
        if (nb > 0 && ng > 0) {
            pf_lut4_decode(bx, vy[0], s[0], nb, ng, lut);
            return;
        }
#endif
        const uint8x16_t m4 = vdupq_n_u8(0x0f);
        const int32x4_t vz = vdupq_n_s32(0);
        const block_q8_K * y0 = (const block_q8_K *) vy[0];
        float * dst = s[0];
        const int64_t total_blks = ng * nb;
        if (total_blks > 0) lut4_prefetch_blk(bx);
        if (total_blks > 1) lut4_prefetch_blk(bx + 1);
        for (int64_t g = 0; g < ng; ++g) {
            const block_lut4_r4 * grp = bx + g * nb;
            float32x4_t sf = vdupq_n_f32(0.0f);
            for (int64_t ibl = 0; ibl < nb; ++ibl) {
                const int64_t lin = g * nb + ibl;
                const block_lut4_r4 * blk = grp + ibl;
                if (lin + 2 < total_blks) {
                    lut4_prefetch_blk(blk + 2);
                }
                int32x4_t sumi = vz;
                const int8_t * q8_blk = y0[ibl].qs;
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    const uint8_t * q = blk->qs[ib32];
                    const int8_t * q8 = q8_blk + ib32 * 32;
                    const int8x16_t x0 = vreinterpretq_s8_s64(vld1q_dup_s64((const int64_t *) (q8 +  0)));
                    const int8x16_t x1 = vreinterpretq_s8_s64(vld1q_dup_s64((const int64_t *) (q8 +  8)));
                    const int8x16_t x2 = vreinterpretq_s8_s64(vld1q_dup_s64((const int64_t *) (q8 + 16)));
                    const int8x16_t x3 = vreinterpretq_s8_s64(vld1q_dup_s64((const int64_t *) (q8 + 24)));

                    const uint8x16_t v0 = vld1q_u8(q +  0);
                    const uint8x16_t v1 = vld1q_u8(q + 16);
                    const uint8x16_t v2 = vld1q_u8(q + 32);
                    const uint8x16_t v3 = vld1q_u8(q + 48);

                    int32x4_t d01 = vdotq_s32(vz,  vqtbl1q_s8(lut, vandq_u8(v0, m4)), x0);
                    int32x4_t d23 = vdotq_s32(vz,  vqtbl1q_s8(lut, vshrq_n_u8(v0, 4)), x0);
                    d01           = vdotq_s32(d01, vqtbl1q_s8(lut, vandq_u8(v1, m4)), x1);
                    d23           = vdotq_s32(d23, vqtbl1q_s8(lut, vshrq_n_u8(v1, 4)), x1);
                    d01           = vdotq_s32(d01, vqtbl1q_s8(lut, vandq_u8(v2, m4)), x2);
                    d23           = vdotq_s32(d23, vqtbl1q_s8(lut, vshrq_n_u8(v2, 4)), x2);
                    d01           = vdotq_s32(d01, vqtbl1q_s8(lut, vandq_u8(v3, m4)), x3);
                    d23           = vdotq_s32(d23, vqtbl1q_s8(lut, vshrq_n_u8(v3, 4)), x3);

                    sumi = vmlaq_s32(sumi, vpaddq_s32(d01, d23), lut4_load_sc4(blk->sc[ib32]));
                }
                const float32x4_t vd = vmulq_f32(vld1q_f32(blk->d), vdupq_n_f32(y0[ibl].d));
                sf = vfmaq_f32(sf, vd, vcvtq_f32_s32(sumi));
            }
            vst1q_f32(dst + 4 * g, sf);
        }
        return;
    }

    const block_q8_K * y[16];
    for (int l = 0; l < nl; ++l) y[l] = (const block_q8_K *) vy[l];

#if defined(__ARM_FEATURE_MATMUL_INT8)
#ifdef QWEN4_LUT4_ASM
    if (ng > 0 && nb > 0 && nb <= (nl <= 8 ? 8 : 16)) {
        lut4_asm_run(lut, nb, ng, bx, NULL, y, s, NULL, nl);
        return;
    }
#endif
    switch (nl) {
        case  2: lut4_r4_vl_smmla_core(lut, nb, ng, bx, y, s, 1, 0); return;
        case  3: lut4_r4_vl_smmla_core(lut, nb, ng, bx, y, s, 1, 1); return;
        case  4: lut4_r4_vl_smmla_core(lut, nb, ng, bx, y, s, 2, 0); return;
        case  5: lut4_r4_vl_smmla_core(lut, nb, ng, bx, y, s, 2, 1); return;
        case  6: lut4_r4_vl_smmla_core(lut, nb, ng, bx, y, s, 3, 0); return;
        case  7: lut4_r4_vl_smmla_core(lut, nb, ng, bx, y, s, 3, 1); return;
        case  8: lut4_r4_vl_smmla_core(lut, nb, ng, bx, y, s, 4, 0); return;
        case  9: lut4_r4_vl_smmla_wide_core(lut, nb, ng, bx, y, s, 4, 1); return;
        case 10: lut4_r4_vl_smmla_wide_core(lut, nb, ng, bx, y, s, 5, 0); return;
        case 11: lut4_r4_vl_smmla_wide_core(lut, nb, ng, bx, y, s, 5, 1); return;
        case 12: lut4_r4_vl_smmla_wide_core(lut, nb, ng, bx, y, s, 6, 0); return;
        case 13: lut4_r4_vl_smmla_wide_core(lut, nb, ng, bx, y, s, 6, 1); return;
        case 14: lut4_r4_vl_smmla_wide_core(lut, nb, ng, bx, y, s, 7, 0); return;
        case 15: lut4_r4_vl_smmla_wide_core(lut, nb, ng, bx, y, s, 7, 1); return;
        case 16: lut4_r4_vl_smmla_wide_core(lut, nb, ng, bx, y, s, 8, 0); return;
        default: break;
    }
#endif
    // Fallback for non-i8mm builds: run 1-lane 4-row SDOT per lane.
    for (int l = 0; l < nl; ++l) {
        pf_expert_lut4_vl(kind, ne00, vx, nrows, &vy[l], &s[l], 1);
    }
}

// Paired gate+up multi-lane GEMV/GEMM sharing ONE L1D-resident `xp_buf` interleave (`nl` in 1..=16).
// Bitwise identical to calling `pf_expert_lut4_vl` separately for gate and up.
void pf_expert_lut4_vl_gate_up(int kind, int64_t ne00,
                               const void * vx_gate, const void * vx_up,
                               int64_t nrows,
                               const void * const * vy,
                               float * const * s_gate, float * const * s_up,
                               int nl) {
    if (nl <= 0 || nl > 16 || (nrows % 4) != 0) abort();
    if (nl == 1) {
        pf_expert_lut4_vl(kind, ne00, vx_gate, nrows, vy, s_gate, 1);
        pf_expert_lut4_vl(kind, ne00, vx_up,   nrows, vy, s_up,   1);
        return;
    }
#if defined(__ARM_FEATURE_MATMUL_INT8)
    const int64_t nb = ne00 / QK_K;
    const int64_t ng = nrows / 4;
    const block_lut4_r4 * bx_gate = (const block_lut4_r4 *) vx_gate;
    const block_lut4_r4 * bx_up   = (const block_lut4_r4 *) vx_up;
    const int8x16_t lut = lut4_load_lut(kind);
    const block_q8_K * y[16];
    for (int l = 0; l < nl; ++l) y[l] = (const block_q8_K *) vy[l];
#ifdef QWEN4_LUT4_ASM
    if (ng > 0 && nb > 0 && nb <= (nl <= 8 ? 8 : 16)) {
        lut4_asm_run(lut, nb, ng, bx_gate, bx_up, y, s_gate, s_up, nl);
        return;
    }
#endif
    switch (nl) {
        case  2: lut4_r4_vl_gate_up_smmla_core(lut, nb, ng, bx_gate, bx_up, y, s_gate, s_up, 1, 0); return;
        case  3: lut4_r4_vl_gate_up_smmla_core(lut, nb, ng, bx_gate, bx_up, y, s_gate, s_up, 1, 1); return;
        case  4: lut4_r4_vl_gate_up_smmla_core(lut, nb, ng, bx_gate, bx_up, y, s_gate, s_up, 2, 0); return;
        case  5: lut4_r4_vl_gate_up_smmla_core(lut, nb, ng, bx_gate, bx_up, y, s_gate, s_up, 2, 1); return;
        case  6: lut4_r4_vl_gate_up_smmla_core(lut, nb, ng, bx_gate, bx_up, y, s_gate, s_up, 3, 0); return;
        case  7: lut4_r4_vl_gate_up_smmla_core(lut, nb, ng, bx_gate, bx_up, y, s_gate, s_up, 3, 1); return;
        case  8: lut4_r4_vl_gate_up_smmla_core(lut, nb, ng, bx_gate, bx_up, y, s_gate, s_up, 4, 0); return;
        case  9: lut4_r4_vl_gate_up_smmla_wide_core(lut, nb, ng, bx_gate, bx_up, y, s_gate, s_up, 4, 1); return;
        case 10: lut4_r4_vl_gate_up_smmla_wide_core(lut, nb, ng, bx_gate, bx_up, y, s_gate, s_up, 5, 0); return;
        case 11: lut4_r4_vl_gate_up_smmla_wide_core(lut, nb, ng, bx_gate, bx_up, y, s_gate, s_up, 5, 1); return;
        case 12: lut4_r4_vl_gate_up_smmla_wide_core(lut, nb, ng, bx_gate, bx_up, y, s_gate, s_up, 6, 0); return;
        case 13: lut4_r4_vl_gate_up_smmla_wide_core(lut, nb, ng, bx_gate, bx_up, y, s_gate, s_up, 6, 1); return;
        case 14: lut4_r4_vl_gate_up_smmla_wide_core(lut, nb, ng, bx_gate, bx_up, y, s_gate, s_up, 7, 0); return;
        case 15: lut4_r4_vl_gate_up_smmla_wide_core(lut, nb, ng, bx_gate, bx_up, y, s_gate, s_up, 7, 1); return;
        case 16: lut4_r4_vl_gate_up_smmla_wide_core(lut, nb, ng, bx_gate, bx_up, y, s_gate, s_up, 8, 0); return;
        default: break;
    }
#endif
    pf_expert_lut4_vl(kind, ne00, vx_gate, nrows, vy, s_gate, nl);
    pf_expert_lut4_vl(kind, ne00, vx_up,   nrows, vy, s_up,   nl);
}
