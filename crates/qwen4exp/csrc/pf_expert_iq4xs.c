// pf_expert_iq4xs: 8-token SMMLA prefill tiles and 2..=4-lane verify GEMV for raw IQ4_XS experts.
//
// Exactness: ggml_vec_dot_iq4_xs_q8_K computes per (row, token):
//   per 256-block: sumi = sum_{ib=0..7} dot32(kvalues_iq4nl[nibble], q8) * (ls_ib - 32)  (exact int32)
//                  sumf = fma(f32(sumi), f32(d_w) * d_x, sumf)                            (one fmadd per block)
// = pf_tile8x4_two with nsub = 8, sub_steps = 4, fused = 1. Bitwise equal to ggml_vec_dot_iq4_xs_q8_K.
// Compiled with -ffp-contract=off; the one fma is explicit in pf_tile8x4_two / fmaf.
#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "ggml-common.h"

#include "pf_kernels.h"

#include <arm_neon.h>
#include <math.h>
#include <string.h>

static inline float iq4xs_f16_to_f32(ggml_half h) {
    __fp16 f;
    memcpy(&f, &h, sizeof(f));
    return (float) f;
}

// Decode one group of 4 row-major IQ4_XS rows (each nb block_iq4_xs) ->
//   wc  [ne00 / 8 steps][4 rows][8]  (interleaved for pf_tile8x4_two)
//   wsc [nb][8][4]                   (int16 signed sub-block scales ls - 32)
//   wd  [nb][4]                      (f32 block scales)
static void pf_iq4xs_decode4(const block_iq4_xs * rows, int64_t nb, int8_t * wc, int16_t * wsc, float * wd) {
    const int8x16_t lut = vld1q_s8(kvalues_iq4nl);
    const uint8x16_t m4 = vdupq_n_u8(0x0f);
    for (int r = 0; r < 4; ++r) {
        const block_iq4_xs * row = rows + r * nb;
        for (int64_t i = 0; i < nb; ++i) {
            wd[i * 4 + r] = iq4xs_f16_to_f32(row[i].d);
            uint16_t h = row[i].scales_h;
            const uint8_t * q4 = row[i].qs;
            for (int ib = 0; ib < 4; ++ib) {
                const int ls1 = ((row[i].scales_l[ib] & 0x0f) | ((h << 4) & 0x30)) - 32;
                const int ls2 = ((row[i].scales_l[ib] >> 4) | ((h << 2) & 0x30)) - 32;
                h >>= 4;
                wsc[(i * 8 + 2 * ib) * 4 + r] = (int16_t) ls1;
                wsc[(i * 8 + 2 * ib + 1) * 4 + r] = (int16_t) ls2;

                const uint8x16_t b0 = vld1q_u8(q4);
                const uint8x16_t b1 = vld1q_u8(q4 + 16);
                q4 += 32;
                const int8x16_t v0 = vqtbl1q_s8(lut, vandq_u8(b0, m4));
                const int8x16_t v1 = vqtbl1q_s8(lut, vshrq_n_u8(b0, 4));
                const int8x16_t v2 = vqtbl1q_s8(lut, vandq_u8(b1, m4));
                const int8x16_t v3 = vqtbl1q_s8(lut, vshrq_n_u8(b1, 4));

                const size_t base = (size_t) (i * 32 + ib * 8);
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

size_t pf_expert_iq4xs_scratch(int64_t ne00, int64_t nrows) {
    const size_t g = (size_t) nrows / 4, nb = (size_t) ne00 / QK_K;
    return g * ((size_t) ne00 * 4 + nb * 8 * 4 * sizeof(int16_t) + nb * 4 * sizeof(float)) + 64;
}

void pf_expert_iq4xs_rows(int64_t ne00, const void * vx, int64_t nrows, const int8_t * xc, const float * xd, int64_t ngroups,
                          float * const * s, void * scratch) {
    const int64_t nb = ne00 / QK_K, ng = nrows / 4;
    float * wd = (float *) scratch;
    int16_t * wsc = (int16_t *) (wd + (size_t) ng * nb * 4);
    int8_t * wc = (int8_t *) (wsc + (size_t) ng * nb * 8 * 4);
    const block_iq4_xs * bx = (const block_iq4_xs *) vx;
    for (int64_t x = 0; x < ng; ++x) {
        pf_iq4xs_decode4(bx + x * 4 * nb, nb, wc + (size_t) x * ne00 * 4, wsc + (size_t) x * nb * 32, wd + (size_t) x * nb * 4);
    }
    for (int64_t g = 0; g < ngroups; ++g) {
        const int8_t * gx = xc + (size_t) g * ne00 * 8;
        const float * gd = xd + (size_t) g * nb * 8;
        float * const * gs = s + g * 8;
        for (int64_t x = 0; x < ng; ++x) {
            float tile[32];
            pf_tile8x4_two(gx, wc + (size_t) x * ne00 * 4, wsc + (size_t) x * nb * 32, (size_t) nb, 8, 4, gd, wd + (size_t) x * nb * 4, tile, 4, 1);
            for (int t = 0; t < 8; ++t) {
                if (gs[t]) vst1q_f32(gs[t] + 4 * x, vld1q_f32(tile + 4 * t));
            }
        }
    }
}

// Multi-lane GEMV for raw IQ4_XS (nl in 1..=4): unpacks each block_iq4_xs once and dots with all nl Q8_K lanes.
// Bitwise identical to calling ggml_vec_dot_iq4_xs_q8_K per lane.
void pf_expert_iq4xs_vl(int64_t ne00, const void * vx, int64_t nrows, const void * const * vy, float * const * s, int nl) {
    const int64_t nb = ne00 / QK_K;
    const block_iq4_xs * bx = (const block_iq4_xs *) vx;
    const int8x16_t lut = vld1q_s8(kvalues_iq4nl);
    const uint8x16_t m4 = vdupq_n_u8(0x0f);
    const block_q8_K * y[4];
    for (int l = 0; l < nl; ++l) y[l] = (const block_q8_K *) vy[l];

    for (int64_t r = 0; r < nrows; ++r) {
        const block_iq4_xs * row = bx + r * nb;
        float sumf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int64_t ibl = 0; ibl < nb; ++ibl) {
            const uint8_t * q4 = row[ibl].qs;
            uint16_t h = row[ibl].scales_h;
            int sumi1[4] = {0, 0, 0, 0};
            int sumi2[4] = {0, 0, 0, 0};
            for (int ib = 0; ib < 4; ++ib) {
                const uint8x16_t b0 = vld1q_u8(q4);
                const uint8x16_t b1 = vld1q_u8(q4 + 16);
                q4 += 32;
                const int8x16_t w0 = vqtbl1q_s8(lut, vandq_u8(b0, m4));
                const int8x16_t w1 = vqtbl1q_s8(lut, vshrq_n_u8(b0, 4));
                const int8x16_t w2 = vqtbl1q_s8(lut, vandq_u8(b1, m4));
                const int8x16_t w3 = vqtbl1q_s8(lut, vshrq_n_u8(b1, 4));

                const int ls1 = ((row[ibl].scales_l[ib] & 0x0f) | ((h << 4) & 0x30)) - 32;
                const int ls2 = ((row[ibl].scales_l[ib] >> 4) | ((h << 2) & 0x30)) - 32;
                h >>= 4;

                for (int l = 0; l < nl; ++l) {
                    const int8_t * q8 = y[l][ibl].qs + ib * 64;
                    const int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(q8 + 0)), w1, vld1q_s8(q8 + 16));
                    const int32x4_t p2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w2, vld1q_s8(q8 + 32)), w3, vld1q_s8(q8 + 48));
                    sumi1[l] += vaddvq_s32(p1) * ls1;
                    sumi2[l] += vaddvq_s32(p2) * ls2;
                }
            }
            const float dw = iq4xs_f16_to_f32(row[ibl].d);
            for (int l = 0; l < nl; ++l) {
                sumf[l] = fmaf(dw * y[l][ibl].d, (float) (sumi1[l] + sumi2[l]), sumf[l]);
            }
        }
        for (int l = 0; l < nl; ++l) s[l][r] = sumf[l];
    }
}
