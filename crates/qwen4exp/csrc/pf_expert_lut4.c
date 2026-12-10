// pf_expert_lut4: Lossless 4-bit signed-LUT transcoder + ARMv8.6 i8mm/NEON kernels
// unifying IQ4_XS (kind=0), IQ3_S (kind=1), and IQ3_XXS (kind=2) into a single
// 140-byte block_lut4 layout decoded via single-cycle vqtbl1q_s8 (zero scalar grid gathers).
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

#include <arm_neon.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    float   d;       // 4 B: exact block scale
    int8_t  sc[8];   // 8 B: signed sub-block scale per 32 weights
    uint8_t qs[128]; // 128 B: 4 sub-pairs x 32 B; per 16 B chunk: lo nib = [0..15], hi nib = [16..31]
} block_lut4;        // 140 bytes total

_Static_assert(sizeof(block_lut4) == 140, "block_lut4 must be 140 bytes");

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
    // mag in {1, 3, 5, 7, 9, 11, 13, 15} -> idx = (mag - 1) >> 1
    if ((mag & 1u) == 0u || mag > 15u) abort();
    return (uint8_t) (((mag - 1u) >> 1) | (neg ? 8u : 0u));
}

static inline uint8_t iq3xxs_mag_to_nib(uint8_t mag, int neg) {
    // mag in {4, 12, 20, 28, 36, 44, 52, 62}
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

// Losslessly transcode `nrows` raw GGUF rows (`ne00` cols, multiple of 256) into `block_lut4`.
// Returns 0 on success, -1 on unsupported kind / misaligned shape.
int pf_lut4_transcode_rows(int kind, int64_t ne00, int64_t nrows, const void * src, void * dst) {
    if (ne00 <= 0 || (ne00 % QK_K) != 0 || nrows <= 0 || !src || !dst) return -1;
    const int64_t nb = ne00 / QK_K;
    const int64_t total_blks = nrows * nb;
    block_lut4 * out = (block_lut4 *) dst;

    if (kind == LUT4_IQ4_XS) {
        const block_iq4_xs * in = (const block_iq4_xs *) src;
        for (int64_t b = 0; b < total_blks; ++b) {
            out[b].d = lut4_f16_to_f32(in[b].d);
            uint16_t h = in[b].scales_h;
            for (int ib = 0; ib < 4; ++ib) {
                const int ls1 = ((in[b].scales_l[ib] & 0x0f) | ((h << 4) & 0x30)) - 32;
                const int ls2 = ((in[b].scales_l[ib] >> 4) | ((h << 2) & 0x30)) - 32;
                h >>= 4;
                out[b].sc[2 * ib + 0] = (int8_t) ls1;
                out[b].sc[2 * ib + 1] = (int8_t) ls2;
            }
            memcpy(out[b].qs, in[b].qs, 128);
        }
        return 0;
    }

    if (kind == LUT4_IQ3_S) {
        const block_iq3_s * in = (const block_iq3_s *) src;
        for (int64_t b = 0; b < total_blks; ++b) {
            out[b].d = lut4_f16_to_f32(in[b].d);
            const uint8_t * qs = in[b].qs;
            const uint8_t * qh = in[b].qh;
            const uint8_t * signs = in[b].signs;
            for (int ib = 0; ib < 4; ++ib) {
                out[b].sc[2 * ib + 0] = (int8_t) (1 + 2 * (in[b].scales[ib] & 0x0f));
                out[b].sc[2 * ib + 1] = (int8_t) (1 + 2 * (in[b].scales[ib] >> 4));
            }
            // 8 sub-blocks of 32 weights; each sub-block has 8 grid indices (4 weights each) and 4 sign bytes.
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                uint8_t nib[32];
                const uint8_t hbyte = qh[ib32];
                for (int l = 0; l < 4; ++l) {
                    const uint16_t idx1 = (uint16_t) qs[ib32 * 8 + 2 * l + 0] | (((uint16_t) ((hbyte >> (2 * l + 0)) & 1u)) << 8);
                    const uint16_t idx2 = (uint16_t) qs[ib32 * 8 + 2 * l + 1] | (((uint16_t) ((hbyte >> (2 * l + 1)) & 1u)) << 8);
                    const uint8_t * g1 = (const uint8_t *) (iq3s_grid + idx1);
                    const uint8_t * g2 = (const uint8_t *) (iq3s_grid + idx2);
                    const uint8_t sb = signs[ib32 * 4 + l];
                    for (int j = 0; j < 4; ++j) {
                        nib[l * 8 + j + 0] = iq3s_mag_to_nib(g1[j], (sb >> (j + 0)) & 1);
                        nib[l * 8 + j + 4] = iq3s_mag_to_nib(g2[j], (sb >> (j + 4)) & 1);
                    }
                }
                uint8_t * dst_q = out[b].qs + ib32 * 16;
                for (int k = 0; k < 16; ++k) {
                    dst_q[k] = (uint8_t) (nib[k] | (nib[k + 16] << 4));
                }
            }
        }
        return 0;
    }

    if (kind == LUT4_IQ3_XXS) {
        const block_iq3_xxs * in = (const block_iq3_xxs *) src;
        for (int64_t b = 0; b < total_blks; ++b) {
            out[b].d = 0.25f * lut4_f16_to_f32(in[b].d);
            const uint8_t * q3 = in[b].qs;
            const uint8_t * gas = in[b].qs + QK_K / 4;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                uint32_t aux32;
                memcpy(&aux32, gas + ib32 * 4, sizeof(uint32_t));
                out[b].sc[ib32] = (int8_t) (2 * (aux32 >> 28) + 1);
                uint8_t nib[32];
                for (int l = 0; l < 4; ++l) {
                    const uint8_t * g1 = (const uint8_t *) (iq3xxs_grid + q3[ib32 * 8 + 2 * l + 0]);
                    const uint8_t * g2 = (const uint8_t *) (iq3xxs_grid + q3[ib32 * 8 + 2 * l + 1]);
                    const uint8_t sb = ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
                    for (int j = 0; j < 4; ++j) {
                        nib[l * 8 + j + 0] = iq3xxs_mag_to_nib(g1[j], (sb & kmask_iq2xs[j + 0]) != 0);
                        nib[l * 8 + j + 4] = iq3xxs_mag_to_nib(g2[j], (sb & kmask_iq2xs[j + 4]) != 0);
                    }
                }
                uint8_t * dst_q = out[b].qs + ib32 * 16;
                for (int k = 0; k < 16; ++k) {
                    dst_q[k] = (uint8_t) (nib[k] | (nib[k + 16] << 4));
                }
            }
        }
        return 0;
    }

    return -1;
}

// Decode 4 row-major block_lut4 rows into pf_tile8x4_two operands (prefill SMMLA tiles).
static void pf_lut4_decode4(int8x16_t lut, const block_lut4 * rows, int64_t nb, int8_t * wc, int16_t * wsc, float * wd) {
    const uint8x16_t m4 = vdupq_n_u8(0x0f);
    for (int64_t i = 0; i < nb; ++i) {
        const size_t ibase = (size_t) (i * 32);
        for (int r = 0; r < 4; ++r) {
            const block_lut4 * blk = rows + r * nb + i;
            wd[i * 4 + r] = blk->d;
            const uint8_t * q4 = blk->qs;
            for (int ib = 0; ib < 4; ++ib) {
                wsc[(i * 8 + 2 * ib + 0) * 4 + r] = (int16_t) blk->sc[2 * ib + 0];
                wsc[(i * 8 + 2 * ib + 1) * 4 + r] = (int16_t) blk->sc[2 * ib + 1];

                const uint8x16_t b0 = vld1q_u8(q4);
                const uint8x16_t b1 = vld1q_u8(q4 + 16);
                q4 += 32;
                const int8x16_t v0 = vqtbl1q_s8(lut, vandq_u8(b0, m4));
                const int8x16_t v1 = vqtbl1q_s8(lut, vshrq_n_u8(b0, 4));
                const int8x16_t v2 = vqtbl1q_s8(lut, vandq_u8(b1, m4));
                const int8x16_t v3 = vqtbl1q_s8(lut, vshrq_n_u8(b1, 4));

                const size_t base = ibase + (size_t) (ib * 8);
                vst1_s8(wc + (base + 0) * 32 + r * 8, vget_low_s8(v0));
                vst1_s8(wc + (base + 1) * 32 + r * 8, vget_high_s8(v0));
                vst1_s8(wc + (base + 2) * 32 + r * 8, vget_low_s8(v1));
                vst1_s8(wc + (base + 3) * 32 + r * 8, vget_high_s8(v1));
                vst1_s8(wc + (base + 4) * 32 + r * 8, vget_low_s8(v2));
                vst1_s8(wc + (base + 5) * 32 + r * 8, vget_high_s8(v2));
                vst1_s8(wc + (base + 6) * 32 + r * 8, vget_low_s8(v3));
                vst1_s8(wc + (base + 7) * 32 + r * 8, vget_high_s8(v3));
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
    const block_lut4 * bx = (const block_lut4 *) vx;
    for (int64_t x = 0; x < ng; ++x) {
        pf_lut4_decode4(lut, bx + x * 4 * nb, nb, wc + (size_t) x * ne00 * 4,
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

// Multi-lane GEMV/GEMM for block_lut4 (nl in 1..=6):
// - nl == 1: 4-row unrolled SDOT sharing each Q8_K activation block across 4 rows.
// - nl in 2..=6: 2-row x floor(nl/2) ARMv8.6 i8mm SMMLA pairs + exact SDOT tail for odd nl (3, 5).
// Reads weights ONCE for all 1..=6 lanes, zero dead-lane padding, zero scalar grid gathers.
void pf_expert_lut4_vl(int kind, int64_t ne00, const void * vx, int64_t nrows,
                       const void * const * vy, float * const * s, int nl) {
    const int64_t nb = ne00 / QK_K;
    const block_lut4 * bx = (const block_lut4 *) vx;
    const int8x16_t lut = lut4_load_lut(kind);
    const uint8x16_t m4 = vdupq_n_u8(0x0f);
    const int32x4_t vz = vdupq_n_s32(0);

    if (nl == 1) {
        const block_q8_K * y0 = (const block_q8_K *) vy[0];
        float * dst = s[0];
        int64_t r = 0;
        for (; r + 4 <= nrows; r += 4) {
            const block_lut4 * r0 = bx + (r + 0) * nb;
            const block_lut4 * r1 = bx + (r + 1) * nb;
            const block_lut4 * r2 = bx + (r + 2) * nb;
            const block_lut4 * r3 = bx + (r + 3) * nb;
            float sf0 = 0.0f, sf1 = 0.0f, sf2 = 0.0f, sf3 = 0.0f;
            for (int64_t ibl = 0; ibl < nb; ++ibl) {
                const uint8_t * q4_0 = r0[ibl].qs;
                const uint8_t * q4_1 = r1[ibl].qs;
                const uint8_t * q4_2 = r2[ibl].qs;
                const uint8_t * q4_3 = r3[ibl].qs;
                const int8_t * sc0 = r0[ibl].sc;
                const int8_t * sc1 = r1[ibl].sc;
                const int8_t * sc2 = r2[ibl].sc;
                const int8_t * sc3 = r3[ibl].sc;
                const int8_t * q8_base = y0[ibl].qs;
                int32x4_t acc0 = vz, acc1 = vz, acc2 = vz, acc3 = vz;
                for (int ib = 0; ib < 4; ++ib) {
                    const int8x16_t x0 = vld1q_s8(q8_base + ib * 64 + 0);
                    const int8x16_t x1 = vld1q_s8(q8_base + ib * 64 + 16);
                    const int8x16_t x2 = vld1q_s8(q8_base + ib * 64 + 32);
                    const int8x16_t x3 = vld1q_s8(q8_base + ib * 64 + 48);

                    const uint8x16_t b0_0 = vld1q_u8(q4_0), b1_0 = vld1q_u8(q4_0 + 16); q4_0 += 32;
                    acc0 = vmlaq_n_s32(acc0, vdotq_s32(vdotq_s32(vz, vqtbl1q_s8(lut, vandq_u8(b0_0, m4)), x0),
                                                       vqtbl1q_s8(lut, vshrq_n_u8(b0_0, 4)), x1), sc0[2 * ib + 0]);
                    acc0 = vmlaq_n_s32(acc0, vdotq_s32(vdotq_s32(vz, vqtbl1q_s8(lut, vandq_u8(b1_0, m4)), x2),
                                                       vqtbl1q_s8(lut, vshrq_n_u8(b1_0, 4)), x3), sc0[2 * ib + 1]);

                    const uint8x16_t b0_1 = vld1q_u8(q4_1), b1_1 = vld1q_u8(q4_1 + 16); q4_1 += 32;
                    acc1 = vmlaq_n_s32(acc1, vdotq_s32(vdotq_s32(vz, vqtbl1q_s8(lut, vandq_u8(b0_1, m4)), x0),
                                                       vqtbl1q_s8(lut, vshrq_n_u8(b0_1, 4)), x1), sc1[2 * ib + 0]);
                    acc1 = vmlaq_n_s32(acc1, vdotq_s32(vdotq_s32(vz, vqtbl1q_s8(lut, vandq_u8(b1_1, m4)), x2),
                                                       vqtbl1q_s8(lut, vshrq_n_u8(b1_1, 4)), x3), sc1[2 * ib + 1]);

                    const uint8x16_t b0_2 = vld1q_u8(q4_2), b1_2 = vld1q_u8(q4_2 + 16); q4_2 += 32;
                    acc2 = vmlaq_n_s32(acc2, vdotq_s32(vdotq_s32(vz, vqtbl1q_s8(lut, vandq_u8(b0_2, m4)), x0),
                                                       vqtbl1q_s8(lut, vshrq_n_u8(b0_2, 4)), x1), sc2[2 * ib + 0]);
                    acc2 = vmlaq_n_s32(acc2, vdotq_s32(vdotq_s32(vz, vqtbl1q_s8(lut, vandq_u8(b1_2, m4)), x2),
                                                       vqtbl1q_s8(lut, vshrq_n_u8(b1_2, 4)), x3), sc2[2 * ib + 1]);

                    const uint8x16_t b0_3 = vld1q_u8(q4_3), b1_3 = vld1q_u8(q4_3 + 16); q4_3 += 32;
                    acc3 = vmlaq_n_s32(acc3, vdotq_s32(vdotq_s32(vz, vqtbl1q_s8(lut, vandq_u8(b0_3, m4)), x0),
                                                       vqtbl1q_s8(lut, vshrq_n_u8(b0_3, 4)), x1), sc3[2 * ib + 0]);
                    acc3 = vmlaq_n_s32(acc3, vdotq_s32(vdotq_s32(vz, vqtbl1q_s8(lut, vandq_u8(b1_3, m4)), x2),
                                                       vqtbl1q_s8(lut, vshrq_n_u8(b1_3, 4)), x3), sc3[2 * ib + 1]);
                }
                const int32x4_t sum4 = vpaddq_s32(vpaddq_s32(acc0, acc1), vpaddq_s32(acc2, acc3));
                const float dy = y0[ibl].d;
                sf0 = fmaf(r0[ibl].d * dy, (float) vgetq_lane_s32(sum4, 0), sf0);
                sf1 = fmaf(r1[ibl].d * dy, (float) vgetq_lane_s32(sum4, 1), sf1);
                sf2 = fmaf(r2[ibl].d * dy, (float) vgetq_lane_s32(sum4, 2), sf2);
                sf3 = fmaf(r3[ibl].d * dy, (float) vgetq_lane_s32(sum4, 3), sf3);
            }
            dst[r + 0] = sf0;
            dst[r + 1] = sf1;
            dst[r + 2] = sf2;
            dst[r + 3] = sf3;
        }
        for (; r < nrows; ++r) {
            const block_lut4 * row = bx + r * nb;
            float sumf = 0.0f;
            for (int64_t ibl = 0; ibl < nb; ++ibl) {
                const uint8_t * q4 = row[ibl].qs;
                const int8_t * q8 = y0[ibl].qs;
                int32x4_t acc = vz;
                for (int ib = 0; ib < 4; ++ib) {
                    const uint8x16_t b0 = vld1q_u8(q4), b1 = vld1q_u8(q4 + 16); q4 += 32;
                    acc = vmlaq_n_s32(acc, vdotq_s32(vdotq_s32(vz, vqtbl1q_s8(lut, vandq_u8(b0, m4)), vld1q_s8(q8 + ib * 64 + 0)),
                                                     vqtbl1q_s8(lut, vshrq_n_u8(b0, 4)), vld1q_s8(q8 + ib * 64 + 16)), row[ibl].sc[2 * ib + 0]);
                    acc = vmlaq_n_s32(acc, vdotq_s32(vdotq_s32(vz, vqtbl1q_s8(lut, vandq_u8(b1, m4)), vld1q_s8(q8 + ib * 64 + 32)),
                                                     vqtbl1q_s8(lut, vshrq_n_u8(b1, 4)), vld1q_s8(q8 + ib * 64 + 48)), row[ibl].sc[2 * ib + 1]);
                }
                sumf = fmaf(row[ibl].d * y0[ibl].d, (float) vaddvq_s32(acc), sumf);
            }
            dst[r] = sumf;
        }
        return;
    }

    const block_q8_K * y[6];
    for (int l = 0; l < nl; ++l) y[l] = (const block_q8_K *) vy[l];
    const int n_pairs = nl / 2;
    const int has_odd = nl & 1;
    const int odd_l = n_pairs * 2;

    int64_t r = 0;
#if defined(__ARM_FEATURE_MATMUL_INT8)
    for (; r + 2 <= nrows; r += 2) {
        const block_lut4 * r0 = bx + (r + 0) * nb;
        const block_lut4 * r1 = bx + (r + 1) * nb;
        float32x4_t sf_p[3] = { vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f) };
        float sf_odd0 = 0.0f, sf_odd1 = 0.0f;

        for (int64_t ibl = 0; ibl < nb; ++ibl) {
            const uint8_t * q4_0 = r0[ibl].qs;
            const uint8_t * q4_1 = r1[ibl].qs;
            const int8_t * sc0 = r0[ibl].sc;
            const int8_t * sc1 = r1[ibl].sc;
            int32x4_t sum_p[3] = { vz, vz, vz };
            int32x4_t acc_o0 = vz, acc_o1 = vz;

            for (int ib = 0; ib < 4; ++ib) {
                const uint8x16_t b0_0 = vld1q_u8(q4_0), b1_0 = vld1q_u8(q4_0 + 16); q4_0 += 32;
                const uint8x16_t b0_1 = vld1q_u8(q4_1), b1_1 = vld1q_u8(q4_1 + 16); q4_1 += 32;

                const int8x16_t w00 = vqtbl1q_s8(lut, vandq_u8(b0_0, m4));
                const int8x16_t w01 = vqtbl1q_s8(lut, vshrq_n_u8(b0_0, 4));
                const int8x16_t w02 = vqtbl1q_s8(lut, vandq_u8(b1_0, m4));
                const int8x16_t w03 = vqtbl1q_s8(lut, vshrq_n_u8(b1_0, 4));

                const int8x16_t w10 = vqtbl1q_s8(lut, vandq_u8(b0_1, m4));
                const int8x16_t w11 = vqtbl1q_s8(lut, vshrq_n_u8(b0_1, 4));
                const int8x16_t w12 = vqtbl1q_s8(lut, vandq_u8(b1_1, m4));
                const int8x16_t w13 = vqtbl1q_s8(lut, vshrq_n_u8(b1_1, 4));

                const int8x16_t A0 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(w00), vreinterpretq_s64_s8(w10)));
                const int8x16_t A1 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(w00), vreinterpretq_s64_s8(w10)));
                const int8x16_t A2 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(w01), vreinterpretq_s64_s8(w11)));
                const int8x16_t A3 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(w01), vreinterpretq_s64_s8(w11)));
                const int8x16_t A4 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(w02), vreinterpretq_s64_s8(w12)));
                const int8x16_t A5 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(w02), vreinterpretq_s64_s8(w12)));
                const int8x16_t A6 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(w03), vreinterpretq_s64_s8(w13)));
                const int8x16_t A7 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(w03), vreinterpretq_s64_s8(w13)));

                const int32_t s0_1 = sc0[2 * ib + 0], s0_2 = sc0[2 * ib + 1];
                const int32_t s1_1 = sc1[2 * ib + 0], s1_2 = sc1[2 * ib + 1];
                const int32x4_t vs1 = vcombine_s32(vdup_n_s32(s0_1), vdup_n_s32(s1_1));
                const int32x4_t vs2 = vcombine_s32(vdup_n_s32(s0_2), vdup_n_s32(s1_2));

                for (int p = 0; p < n_pairs; ++p) {
                    const int8_t * qa = y[2 * p + 0][ibl].qs + ib * 64;
                    const int8_t * qb = y[2 * p + 1][ibl].qs + ib * 64;
                    const int64x2_t ta0 = vreinterpretq_s64_s8(vld1q_s8(qa + 0)),  tb0 = vreinterpretq_s64_s8(vld1q_s8(qb + 0));
                    const int64x2_t ta1 = vreinterpretq_s64_s8(vld1q_s8(qa + 16)), tb1 = vreinterpretq_s64_s8(vld1q_s8(qb + 16));
                    int32x4_t p1 = vmmlaq_s32(vz, A0, vreinterpretq_s8_s64(vzip1q_s64(ta0, tb0)));
                    p1 = vmmlaq_s32(p1, A1, vreinterpretq_s8_s64(vzip2q_s64(ta0, tb0)));
                    p1 = vmmlaq_s32(p1, A2, vreinterpretq_s8_s64(vzip1q_s64(ta1, tb1)));
                    p1 = vmmlaq_s32(p1, A3, vreinterpretq_s8_s64(vzip2q_s64(ta1, tb1)));
                    sum_p[p] = vmlaq_s32(sum_p[p], p1, vs1);

                    const int64x2_t ta2 = vreinterpretq_s64_s8(vld1q_s8(qa + 32)), tb2 = vreinterpretq_s64_s8(vld1q_s8(qb + 32));
                    const int64x2_t ta3 = vreinterpretq_s64_s8(vld1q_s8(qa + 48)), tb3 = vreinterpretq_s64_s8(vld1q_s8(qb + 48));
                    int32x4_t p2 = vmmlaq_s32(vz, A4, vreinterpretq_s8_s64(vzip1q_s64(ta2, tb2)));
                    p2 = vmmlaq_s32(p2, A5, vreinterpretq_s8_s64(vzip2q_s64(ta2, tb2)));
                    p2 = vmmlaq_s32(p2, A6, vreinterpretq_s8_s64(vzip1q_s64(ta3, tb3)));
                    p2 = vmmlaq_s32(p2, A7, vreinterpretq_s8_s64(vzip2q_s64(ta3, tb3)));
                    sum_p[p] = vmlaq_s32(sum_p[p], p2, vs2);
                }

                if (has_odd) {
                    const int8_t * qo = y[odd_l][ibl].qs + ib * 64;
                    const int8x16_t xo0 = vld1q_s8(qo + 0),  xo1 = vld1q_s8(qo + 16);
                    const int8x16_t xo2 = vld1q_s8(qo + 32), xo3 = vld1q_s8(qo + 48);
                    acc_o0 = vmlaq_n_s32(acc_o0, vdotq_s32(vdotq_s32(vz, w00, xo0), w01, xo1), s0_1);
                    acc_o0 = vmlaq_n_s32(acc_o0, vdotq_s32(vdotq_s32(vz, w02, xo2), w03, xo3), s0_2);
                    acc_o1 = vmlaq_n_s32(acc_o1, vdotq_s32(vdotq_s32(vz, w10, xo0), w11, xo1), s1_1);
                    acc_o1 = vmlaq_n_s32(acc_o1, vdotq_s32(vdotq_s32(vz, w12, xo2), w13, xo3), s1_2);
                }
            }

            const float dw0 = r0[ibl].d;
            const float dw1 = r1[ibl].d;
            const float32x4_t vdw = vcombine_f32(vdup_n_f32(dw0), vdup_n_f32(dw1));
            for (int p = 0; p < n_pairs; ++p) {
                const float32x2_t dxy = vset_lane_f32(y[2 * p + 1][ibl].d, vdup_n_f32(y[2 * p + 0][ibl].d), 1);
                const float32x4_t vd = vmulq_f32(vdw, vcombine_f32(dxy, dxy));
                sf_p[p] = vfmaq_f32(sf_p[p], vcvtq_f32_s32(sum_p[p]), vd);
            }
            if (has_odd) {
                const float dyo = y[odd_l][ibl].d;
                sf_odd0 = fmaf(dw0 * dyo, (float) vaddvq_s32(acc_o0), sf_odd0);
                sf_odd1 = fmaf(dw1 * dyo, (float) vaddvq_s32(acc_o1), sf_odd1);
            }
        }
        for (int p = 0; p < n_pairs; ++p) {
            float op[4];
            vst1q_f32(op, sf_p[p]);
            s[2 * p + 0][r + 0] = op[0];
            s[2 * p + 1][r + 0] = op[1];
            s[2 * p + 0][r + 1] = op[2];
            s[2 * p + 1][r + 1] = op[3];
        }
        if (has_odd) {
            s[odd_l][r + 0] = sf_odd0;
            s[odd_l][r + 1] = sf_odd1;
        }
    }
#endif

    for (; r < nrows; ++r) {
        const block_lut4 * row = bx + r * nb;
        float sumf[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int64_t ibl = 0; ibl < nb; ++ibl) {
            const uint8_t * q4 = row[ibl].qs;
            int32x4_t acc[6] = { vz, vz, vz, vz, vz, vz };
            for (int ib = 0; ib < 4; ++ib) {
                const uint8x16_t b0 = vld1q_u8(q4), b1 = vld1q_u8(q4 + 16); q4 += 32;
                const int8x16_t w0 = vqtbl1q_s8(lut, vandq_u8(b0, m4));
                const int8x16_t w1 = vqtbl1q_s8(lut, vshrq_n_u8(b0, 4));
                const int8x16_t w2 = vqtbl1q_s8(lut, vandq_u8(b1, m4));
                const int8x16_t w3 = vqtbl1q_s8(lut, vshrq_n_u8(b1, 4));
                const int32_t ls1 = row[ibl].sc[2 * ib + 0];
                const int32_t ls2 = row[ibl].sc[2 * ib + 1];
                for (int l = 0; l < nl; ++l) {
                    const int8_t * ql = y[l][ibl].qs + ib * 64;
                    acc[l] = vmlaq_n_s32(acc[l], vdotq_s32(vdotq_s32(vz, w0, vld1q_s8(ql + 0)), w1, vld1q_s8(ql + 16)), ls1);
                    acc[l] = vmlaq_n_s32(acc[l], vdotq_s32(vdotq_s32(vz, w2, vld1q_s8(ql + 32)), w3, vld1q_s8(ql + 48)), ls2);
                }
            }
            const float dw = row[ibl].d;
            for (int l = 0; l < nl; ++l) {
                sumf[l] = fmaf(dw * y[l][ibl].d, (float) vaddvq_s32(acc[l]), sumf[l]);
            }
        }
        for (int l = 0; l < nl; ++l) s[l][r] = sumf[l];
    }
}
