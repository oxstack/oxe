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

#ifdef PF_UNPACK_ASM
_Static_assert(sizeof(block_iq4_xs) == 136, "pf_unpack.S block stride");
extern void pf_unpack_xs(const block_iq4_xs *, int64_t, int8_t *, int16_t *, float *, const int8_t *);
#endif

// Decode one group of 4 row-major IQ4_XS rows (each nb block_iq4_xs) ->
//   wc  [ne00 / 8 steps][4 rows][8]  (interleaved for pf_tile8x4_two)
//   wsc [nb][8][4]                   (int16 signed sub-block scales ls - 32)
//   wd  [nb][4]                      (f32 block scales)
static void pf_iq4xs_decode4(const block_iq4_xs * rows, int64_t nb, int8_t * wc, int16_t * wsc, float * wd) {
#ifdef PF_UNPACK_ASM
    pf_unpack_xs(rows, nb, wc, wsc, wd, kvalues_iq4nl);
#else
    const int8x16_t lut = vld1q_s8(kvalues_iq4nl);
    const uint8x16_t m4 = vdupq_n_u8(0x0f);
    // Block-major outer loop keeps wc writes sequential (one 1 KiB block at a time instead of
    // striding across all nb blocks 4 times).
    for (int64_t i = 0; i < nb; ++i) {
        const size_t ibase = (size_t) (i * 32);
        for (int r = 0; r < 4; ++r) {
            const block_iq4_xs * blk = rows + r * nb + i;
            wd[i * 4 + r] = iq4xs_f16_to_f32(blk->d);
            uint16_t h = blk->scales_h;
            const uint8_t * q4 = blk->qs;
            for (int ib = 0; ib < 4; ++ib) {
                const int ls1 = ((blk->scales_l[ib] & 0x0f) | ((h << 4) & 0x30)) - 32;
                const int ls2 = ((blk->scales_l[ib] >> 4) | ((h << 2) & 0x30)) - 32;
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
#endif
}

size_t pf_expert_iq4xs_scratch(int64_t ne00, int64_t nrows) {
    const size_t g = (size_t) nrows / 4, nb = (size_t) ne00 / QK_K;
    return g * ((size_t) ne00 * 4 + nb * 8 * 4 * sizeof(int16_t) + nb * 4 * sizeof(float)) + 64;
}

void pf_expert_iq4xs_rows(int64_t ne00, const void * vx, int64_t nrows, const int8_t * xc, const float * xd, int64_t ngroups,
                          float * const * s, void * scratch) {
    const int64_t nb = ne00 / QK_K, ng = nrows / 4;
#if defined(QWEN4_LUT4_ASM) && defined(__ARM_FEATURE_MATMUL_INT8)
    // Skip the unpacked weight scratch when only 1 or 2 token groups (M <= 16) run.
    if ((ngroups == 1 || ngroups == 2) && nb > 0 && (ng * 4) > 0) {
        extern void oxe_iq4xs_six(const block_iq4_xs *, const block_iq4_xs *, const int8_t *,
                                  const float *, int64_t, const int8_t *, float *);
        extern void oxe_iq4xs_eight(const block_iq4_xs *, const block_iq4_xs *, const int8_t *,
                                    const float *, int64_t, const int8_t *, float *);
        extern void oxe_iq4xs_twelve(const block_iq4_xs *, const block_iq4_xs *,
                                     const int8_t *, const float *, const int8_t *, const float *,
                                     int64_t, const int8_t *, float *);
        extern void oxe_iq4xs_sixteen(const block_iq4_xs *, const block_iq4_xs *,
                                      const int8_t *, const float *, const int8_t *, const float *,
                                      int64_t, const int8_t *, float *);
        const block_iq4_xs * rows = vx;
        int nmax = 0;
        for (int t = 0; t < ngroups * 8; ++t) {
            if (s[t]) nmax = t + 1;
        }
        if (ngroups == 1) {
            if (nmax <= 6) {
                for (int64_t r = 0; r < ng * 4; r += 2) {
                    float tile[12];
                    oxe_iq4xs_six(rows, rows + nb, xc, xd, nb, kvalues_iq4nl, tile);
                    for (int t = 0; t < nmax; ++t) {
                        if (s[t]) vst1_f32(s[t] + r, vld1_f32(tile + 2 * t));
                    }
                    rows += 2 * nb;
                }
            } else {
                for (int64_t r = 0; r < ng * 4; r += 2) {
                    float tile[16];
                    oxe_iq4xs_eight(rows, rows + nb, xc, xd, nb, kvalues_iq4nl, tile);
                    for (int t = 0; t < nmax; ++t) {
                        if (s[t]) vst1_f32(s[t] + r, vld1_f32(tile + 2 * t));
                    }
                    rows += 2 * nb;
                }
            }
            return;
        }
        const int8_t * xc1 = xc + (size_t) ne00 * 8;
        const float * xd1 = xd + (size_t) nb * 8;
        if (nmax <= 12) {
            for (int64_t r = 0; r < ng * 4; r += 2) {
                float tile[24];
                oxe_iq4xs_twelve(rows, rows + nb, xc, xd, xc1, xd1, nb, kvalues_iq4nl, tile);
                for (int t = 0; t < nmax; ++t) {
                    if (s[t]) vst1_f32(s[t] + r, vld1_f32(tile + 2 * t));
                }
                rows += 2 * nb;
            }
        } else {
            for (int64_t r = 0; r < ng * 4; r += 2) {
                float tile[32];
                oxe_iq4xs_sixteen(rows, rows + nb, xc, xd, xc1, xd1, nb, kvalues_iq4nl, tile);
                for (int t = 0; t < nmax; ++t) {
                    if (s[t]) vst1_f32(s[t] + r, vld1_f32(tile + 2 * t));
                }
                rows += 2 * nb;
            }
        }
        return;
    }
#endif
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

#ifdef FG_WAVE4
_Static_assert(sizeof(block_iq4_xs) == 136 && sizeof(block_q8_K) == 292, "IQ4_XS decode strides");
extern void oxe_iq4xs_four(const block_iq4_xs *, int64_t, const void * const *, float * const *, const int8_t *, int64_t);
extern void oxe_w4_iq4xs(const block_iq4_xs *, const block_iq4_xs *, const block_iq4_xs *,
                         const block_iq4_xs *, const block_q8_K *, int64_t, const int8_t *, float *);
#endif

// Multi-lane GEMV for raw IQ4_XS (nl in 1..=4):
// - nl == 1: 4-row unrolled GEMV sharing each Q8_K activation block across 4 independent rows (4x fewer
//   activation loads and higher IPC on wide OoO ARM64 cores).
// - nl in 2..=4: unpacks each block_iq4_xs once and dots with all nl Q8_K lanes.
// Bitwise identical to calling ggml_vec_dot_iq4_xs_q8_K per (row, lane).
void pf_expert_iq4xs_vl(int64_t ne00, const void * vx, int64_t nrows, const void * const * vy, float * const * s, int nl) {
    const int64_t nb = ne00 / QK_K;
    const block_iq4_xs * bx = (const block_iq4_xs *) vx;
    const int8x16_t lut = vld1q_s8(kvalues_iq4nl);
    const uint8x16_t m4 = vdupq_n_u8(0x0f);

#if defined(QWEN4_LUT4_ASM) && defined(__ARM_FEATURE_MATMUL_INT8)
    if (nl >= 2 && nl <= 4 && nb > 0 && nb <= 16 && nrows >= 4) {
        extern void oxe_iq4xs_pack_x2(const void *, const void *, int64_t, int8_t *, float *);
        extern void oxe_iq4xs_pack_x4(const void * const *, int64_t, int8_t *, float *);
        extern void oxe_iq4xs_two(const block_iq4_xs *, const block_iq4_xs *,
                                  const block_iq4_xs *, const block_iq4_xs *,
                                  const int8_t *, const float *, int64_t, const int8_t *,
                                  float *, float *);
        extern void oxe_iq4xs_four_i8mm(const block_iq4_xs *, const block_iq4_xs *,
                                        const block_iq4_xs *, const block_iq4_xs *,
                                        const int8_t *, const float *, int64_t, const int8_t *,
                                        float * const *);
        int64_t r = 0;
        if (nl == 2) {
            _Alignas(64) int8_t xc[16 * 512];
            _Alignas(16) float xd[16 * 2];
            oxe_iq4xs_pack_x2(vy[0], vy[1], nb, xc, xd);
            for (; r + 4 <= nrows; r += 4) {
                const block_iq4_xs * b = bx + r * nb;
                oxe_iq4xs_two(b, b + nb, b + 2 * nb, b + 3 * nb, xc, xd, nb, kvalues_iq4nl,
                              s[0] + r, s[1] + r);
            }
        } else {
            _Alignas(64) int8_t xc[16 * 1024];
            _Alignas(16) float xd[16 * 4];
            const void * vy4[4] = { vy[0], vy[1], vy[2], (nl == 4) ? vy[3] : vy[2] };
            float sink[4];
            oxe_iq4xs_pack_x4(vy4, nb, xc, xd);
            for (; r + 4 <= nrows; r += 4) {
                const block_iq4_xs * b = bx + r * nb;
                float * ps[4] = { s[0] + r, s[1] + r, s[2] + r, (nl == 4) ? (s[3] + r) : sink };
                oxe_iq4xs_four_i8mm(b, b + nb, b + 2 * nb, b + 3 * nb, xc, xd, nb,
                                    kvalues_iq4nl, ps);
            }
        }
        if (r == nrows) return;
        const block_q8_K * y[4];
        for (int l = 0; l < nl; ++l) y[l] = (const block_q8_K *) vy[l];
        const int32x4_t vz = vdupq_n_s32(0);
        for (; r < nrows; ++r) {
            const block_iq4_xs * row = bx + r * nb;
            float sumf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int64_t ibl = 0; ibl < nb; ++ibl) {
                const uint8_t * q4 = row[ibl].qs;
                uint16_t h = row[ibl].scales_h;
                int32x4_t acc0 = vz, acc1 = vz, acc2 = vz, acc3 = vz;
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
                    const int8_t * q8_0 = y[0][ibl].qs + ib * 64;
                    acc0 = vmlaq_n_s32(acc0, vdotq_s32(vdotq_s32(vz, w0, vld1q_s8(q8_0 + 0)), w1, vld1q_s8(q8_0 + 16)), ls1);
                    acc0 = vmlaq_n_s32(acc0, vdotq_s32(vdotq_s32(vz, w2, vld1q_s8(q8_0 + 32)), w3, vld1q_s8(q8_0 + 48)), ls2);
                    const int8_t * q8_1 = y[1][ibl].qs + ib * 64;
                    acc1 = vmlaq_n_s32(acc1, vdotq_s32(vdotq_s32(vz, w0, vld1q_s8(q8_1 + 0)), w1, vld1q_s8(q8_1 + 16)), ls1);
                    acc1 = vmlaq_n_s32(acc1, vdotq_s32(vdotq_s32(vz, w2, vld1q_s8(q8_1 + 32)), w3, vld1q_s8(q8_1 + 48)), ls2);
                    if (nl >= 3) {
                        const int8_t * q8_2 = y[2][ibl].qs + ib * 64;
                        acc2 = vmlaq_n_s32(acc2, vdotq_s32(vdotq_s32(vz, w0, vld1q_s8(q8_2 + 0)), w1, vld1q_s8(q8_2 + 16)), ls1);
                        acc2 = vmlaq_n_s32(acc2, vdotq_s32(vdotq_s32(vz, w2, vld1q_s8(q8_2 + 32)), w3, vld1q_s8(q8_2 + 48)), ls2);
                    }
                    if (nl == 4) {
                        const int8_t * q8_3 = y[3][ibl].qs + ib * 64;
                        acc3 = vmlaq_n_s32(acc3, vdotq_s32(vdotq_s32(vz, w0, vld1q_s8(q8_3 + 0)), w1, vld1q_s8(q8_3 + 16)), ls1);
                        acc3 = vmlaq_n_s32(acc3, vdotq_s32(vdotq_s32(vz, w2, vld1q_s8(q8_3 + 32)), w3, vld1q_s8(q8_3 + 48)), ls2);
                    }
                }
                const int32x4_t sum4 = vpaddq_s32(vpaddq_s32(acc0, acc1), vpaddq_s32(acc2, acc3));
                const float dw = iq4xs_f16_to_f32(row[ibl].d);
                sumf[0] = fmaf(dw * y[0][ibl].d, (float) vgetq_lane_s32(sum4, 0), sumf[0]);
                sumf[1] = fmaf(dw * y[1][ibl].d, (float) vgetq_lane_s32(sum4, 1), sumf[1]);
                if (nl >= 3) sumf[2] = fmaf(dw * y[2][ibl].d, (float) vgetq_lane_s32(sum4, 2), sumf[2]);
                if (nl == 4) sumf[3] = fmaf(dw * y[3][ibl].d, (float) vgetq_lane_s32(sum4, 3), sumf[3]);
            }
            for (int l = 0; l < nl; ++l) s[l][r] = sumf[l];
        }
        return;
    }
#endif
#ifdef FG_WAVE4
    // Same dotprod requirement as the single-token decode below.
    if (nl == 4 && nb > 0 && nrows > 0) {
        oxe_iq4xs_four(bx, nb, vy, s, kvalues_iq4nl, nrows);
        return;
    }
#endif
    if (nl == 1) {
        const block_q8_K * y0 = (const block_q8_K *) vy[0];
        float * dst = s[0];
        int64_t r = 0;
        for (; r + 4 <= nrows; r += 4) {
            const block_iq4_xs * r0 = bx + (r + 0) * nb;
            const block_iq4_xs * r1 = bx + (r + 1) * nb;
            const block_iq4_xs * r2 = bx + (r + 2) * nb;
            const block_iq4_xs * r3 = bx + (r + 3) * nb;
#ifdef FG_WAVE4
            if (nb > 0) {
                oxe_w4_iq4xs(r0, r1, r2, r3, y0, nb, kvalues_iq4nl, dst + r);
                continue;
            }
#endif
            float sf0 = 0.0f, sf1 = 0.0f, sf2 = 0.0f, sf3 = 0.0f;
            for (int64_t ibl = 0; ibl < nb; ++ibl) {
                if (ibl + 1 < nb) {
                    __builtin_prefetch(&r0[ibl + 1], 0, 0);
                    __builtin_prefetch(&r1[ibl + 1], 0, 0);
                    __builtin_prefetch(&r2[ibl + 1], 0, 0);
                    __builtin_prefetch(&r3[ibl + 1], 0, 0);
                }
                const uint8_t * q4_0 = r0[ibl].qs;
                const uint8_t * q4_1 = r1[ibl].qs;
                const uint8_t * q4_2 = r2[ibl].qs;
                const uint8_t * q4_3 = r3[ibl].qs;
                uint16_t h0 = r0[ibl].scales_h;
                uint16_t h1 = r1[ibl].scales_h;
                uint16_t h2 = r2[ibl].scales_h;
                uint16_t h3 = r3[ibl].scales_h;
                const int8_t * q8_base = y0[ibl].qs;
                int32x4_t acc0 = vdupq_n_s32(0), acc1 = vdupq_n_s32(0);
                int32x4_t acc2 = vdupq_n_s32(0), acc3 = vdupq_n_s32(0);
                const int32x4_t vz = vdupq_n_s32(0);
                for (int ib = 0; ib < 4; ++ib) {
                    const int8x16_t x0 = vld1q_s8(q8_base + ib * 64 + 0);
                    const int8x16_t x1 = vld1q_s8(q8_base + ib * 64 + 16);
                    const int8x16_t x2 = vld1q_s8(q8_base + ib * 64 + 32);
                    const int8x16_t x3 = vld1q_s8(q8_base + ib * 64 + 48);

                    const uint8x16_t b0_0 = vld1q_u8(q4_0), b1_0 = vld1q_u8(q4_0 + 16); q4_0 += 32;
                    const int32x4_t p0_1 = vdotq_s32(vdotq_s32(vz, vqtbl1q_s8(lut, vandq_u8(b0_0, m4)), x0),
                                                     vqtbl1q_s8(lut, vshrq_n_u8(b0_0, 4)), x1);
                    const int32x4_t p0_2 = vdotq_s32(vdotq_s32(vz, vqtbl1q_s8(lut, vandq_u8(b1_0, m4)), x2),
                                                     vqtbl1q_s8(lut, vshrq_n_u8(b1_0, 4)), x3);
                    const int ls0_1 = ((r0[ibl].scales_l[ib] & 0x0f) | ((h0 << 4) & 0x30)) - 32;
                    const int ls0_2 = ((r0[ibl].scales_l[ib] >> 4) | ((h0 << 2) & 0x30)) - 32;
                    h0 >>= 4;
                    acc0 = vmlaq_n_s32(acc0, p0_1, ls0_1);
                    acc0 = vmlaq_n_s32(acc0, p0_2, ls0_2);

                    const uint8x16_t b0_1 = vld1q_u8(q4_1), b1_1 = vld1q_u8(q4_1 + 16); q4_1 += 32;
                    const int32x4_t p1_1 = vdotq_s32(vdotq_s32(vz, vqtbl1q_s8(lut, vandq_u8(b0_1, m4)), x0),
                                                     vqtbl1q_s8(lut, vshrq_n_u8(b0_1, 4)), x1);
                    const int32x4_t p1_2 = vdotq_s32(vdotq_s32(vz, vqtbl1q_s8(lut, vandq_u8(b1_1, m4)), x2),
                                                     vqtbl1q_s8(lut, vshrq_n_u8(b1_1, 4)), x3);
                    const int ls1_1 = ((r1[ibl].scales_l[ib] & 0x0f) | ((h1 << 4) & 0x30)) - 32;
                    const int ls1_2 = ((r1[ibl].scales_l[ib] >> 4) | ((h1 << 2) & 0x30)) - 32;
                    h1 >>= 4;
                    acc1 = vmlaq_n_s32(acc1, p1_1, ls1_1);
                    acc1 = vmlaq_n_s32(acc1, p1_2, ls1_2);

                    const uint8x16_t b0_2 = vld1q_u8(q4_2), b1_2 = vld1q_u8(q4_2 + 16); q4_2 += 32;
                    const int32x4_t p2_1 = vdotq_s32(vdotq_s32(vz, vqtbl1q_s8(lut, vandq_u8(b0_2, m4)), x0),
                                                     vqtbl1q_s8(lut, vshrq_n_u8(b0_2, 4)), x1);
                    const int32x4_t p2_2 = vdotq_s32(vdotq_s32(vz, vqtbl1q_s8(lut, vandq_u8(b1_2, m4)), x2),
                                                     vqtbl1q_s8(lut, vshrq_n_u8(b1_2, 4)), x3);
                    const int ls2_1 = ((r2[ibl].scales_l[ib] & 0x0f) | ((h2 << 4) & 0x30)) - 32;
                    const int ls2_2 = ((r2[ibl].scales_l[ib] >> 4) | ((h2 << 2) & 0x30)) - 32;
                    h2 >>= 4;
                    acc2 = vmlaq_n_s32(acc2, p2_1, ls2_1);
                    acc2 = vmlaq_n_s32(acc2, p2_2, ls2_2);

                    const uint8x16_t b0_3 = vld1q_u8(q4_3), b1_3 = vld1q_u8(q4_3 + 16); q4_3 += 32;
                    const int32x4_t p3_1 = vdotq_s32(vdotq_s32(vz, vqtbl1q_s8(lut, vandq_u8(b0_3, m4)), x0),
                                                     vqtbl1q_s8(lut, vshrq_n_u8(b0_3, 4)), x1);
                    const int32x4_t p3_2 = vdotq_s32(vdotq_s32(vz, vqtbl1q_s8(lut, vandq_u8(b1_3, m4)), x2),
                                                     vqtbl1q_s8(lut, vshrq_n_u8(b1_3, 4)), x3);
                    const int ls3_1 = ((r3[ibl].scales_l[ib] & 0x0f) | ((h3 << 4) & 0x30)) - 32;
                    const int ls3_2 = ((r3[ibl].scales_l[ib] >> 4) | ((h3 << 2) & 0x30)) - 32;
                    h3 >>= 4;
                    acc3 = vmlaq_n_s32(acc3, p3_1, ls3_1);
                    acc3 = vmlaq_n_s32(acc3, p3_2, ls3_2);
                }
                const int32x4_t sum4 = vpaddq_s32(vpaddq_s32(acc0, acc1), vpaddq_s32(acc2, acc3));
                const float dy = y0[ibl].d;
                sf0 = fmaf(iq4xs_f16_to_f32(r0[ibl].d) * dy, (float) vgetq_lane_s32(sum4, 0), sf0);
                sf1 = fmaf(iq4xs_f16_to_f32(r1[ibl].d) * dy, (float) vgetq_lane_s32(sum4, 1), sf1);
                sf2 = fmaf(iq4xs_f16_to_f32(r2[ibl].d) * dy, (float) vgetq_lane_s32(sum4, 2), sf2);
                sf3 = fmaf(iq4xs_f16_to_f32(r3[ibl].d) * dy, (float) vgetq_lane_s32(sum4, 3), sf3);
            }
            dst[r + 0] = sf0;
            dst[r + 1] = sf1;
            dst[r + 2] = sf2;
            dst[r + 3] = sf3;
        }
        for (; r < nrows; ++r) {
            const block_iq4_xs * row = bx + r * nb;
            float sumf = 0.0f;
            for (int64_t ibl = 0; ibl < nb; ++ibl) {
                const uint8_t * q4 = row[ibl].qs;
                uint16_t h = row[ibl].scales_h;
                int sumi1 = 0, sumi2 = 0;
                const int8_t * q8_base = y0[ibl].qs;
                for (int ib = 0; ib < 4; ++ib) {
                    const uint8x16_t b0 = vld1q_u8(q4);
                    const uint8x16_t b1 = vld1q_u8(q4 + 16);
                    q4 += 32;
                    const int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(lut, vandq_u8(b0, m4)), vld1q_s8(q8_base + ib * 64 + 0)),
                                                   vqtbl1q_s8(lut, vshrq_n_u8(b0, 4)), vld1q_s8(q8_base + ib * 64 + 16));
                    const int32x4_t p2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(lut, vandq_u8(b1, m4)), vld1q_s8(q8_base + ib * 64 + 32)),
                                                   vqtbl1q_s8(lut, vshrq_n_u8(b1, 4)), vld1q_s8(q8_base + ib * 64 + 48));
                    const int ls1 = ((row[ibl].scales_l[ib] & 0x0f) | ((h << 4) & 0x30)) - 32;
                    const int ls2 = ((row[ibl].scales_l[ib] >> 4) | ((h << 2) & 0x30)) - 32;
                    h >>= 4;
                    sumi1 += vaddvq_s32(p1) * ls1;
                    sumi2 += vaddvq_s32(p2) * ls2;
                }
                sumf = fmaf(iq4xs_f16_to_f32(row[ibl].d) * y0[ibl].d, (float) (sumi1 + sumi2), sumf);
            }
            dst[r] = sumf;
        }
        return;
    }

    const block_q8_K * y[4];
    for (int l = 0; l < nl; ++l) y[l] = (const block_q8_K *) vy[l];
    const int32x4_t vz = vdupq_n_s32(0);

    int64_t r = 0;
#if defined(__ARM_FEATURE_MATMUL_INT8)
    // 2-row x nl-lane ARMv8.6 i8mm SMMLA path (nl in 2..=4): computes 2 rows x 2 tokens per
    // vmmlaq_s32 instruction, doubling throughput over 1-row vdotq_s32 while staying bitwise
    // identical to ggml_vec_dot_iq4_xs_q8_K.
    for (; r + 2 <= nrows; r += 2) {
        const block_iq4_xs * r0 = bx + (r + 0) * nb;
        const block_iq4_xs * r1 = bx + (r + 1) * nb;
        float32x4_t sf01 = vdupq_n_f32(0.0f); // [r0t0, r0t1, r1t0, r1t1]
        float32x4_t sf23 = vdupq_n_f32(0.0f); // [r0t2, r0t3, r1t2, r1t3]
        const block_q8_K * y2 = (nl >= 3) ? y[2] : y[0];
        const block_q8_K * y3 = (nl == 4) ? y[3] : y[0];
        for (int64_t ibl = 0; ibl < nb; ++ibl) {
            if (ibl + 1 < nb) {
                __builtin_prefetch(&r0[ibl + 1], 0, 0);
                __builtin_prefetch(&r1[ibl + 1], 0, 0);
            }
            const uint8_t * q4_0 = r0[ibl].qs;
            const uint8_t * q4_1 = r1[ibl].qs;
            uint16_t h0 = r0[ibl].scales_h;
            uint16_t h1 = r1[ibl].scales_h;
            int32x4_t sum01 = vz;
            int32x4_t sum23 = vz;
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

                // Pack 2 rows into SMMLA A operands: [r0[0..7], r1[0..7]]
                const int8x16_t A0 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(w00), vreinterpretq_s64_s8(w10)));
                const int8x16_t A1 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(w00), vreinterpretq_s64_s8(w10)));
                const int8x16_t A2 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(w01), vreinterpretq_s64_s8(w11)));
                const int8x16_t A3 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(w01), vreinterpretq_s64_s8(w11)));

                const int8x16_t A4 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(w02), vreinterpretq_s64_s8(w12)));
                const int8x16_t A5 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(w02), vreinterpretq_s64_s8(w12)));
                const int8x16_t A6 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(w03), vreinterpretq_s64_s8(w13)));
                const int8x16_t A7 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(w03), vreinterpretq_s64_s8(w13)));

                const int ls0_1 = ((r0[ibl].scales_l[ib] & 0x0f) | ((h0 << 4) & 0x30)) - 32;
                const int ls0_2 = ((r0[ibl].scales_l[ib] >> 4) | ((h0 << 2) & 0x30)) - 32;
                h0 >>= 4;
                const int ls1_1 = ((r1[ibl].scales_l[ib] & 0x0f) | ((h1 << 4) & 0x30)) - 32;
                const int ls1_2 = ((r1[ibl].scales_l[ib] >> 4) | ((h1 << 2) & 0x30)) - 32;
                h1 >>= 4;
                const int32_t s1_arr[4] = { ls0_1, ls0_1, ls1_1, ls1_1 };
                const int32_t s2_arr[4] = { ls0_2, ls0_2, ls1_2, ls1_2 };
                const int32x4_t vs1 = vld1q_s32(s1_arr);
                const int32x4_t vs2 = vld1q_s32(s2_arr);

                // Tokens 0 & 1
                const int8_t * q0 = y[0][ibl].qs + ib * 64;
                const int8_t * q1 = y[1][ibl].qs + ib * 64;
                const int64x2_t t0_0 = vreinterpretq_s64_s8(vld1q_s8(q0 + 0)),  t1_0 = vreinterpretq_s64_s8(vld1q_s8(q1 + 0));
                const int64x2_t t0_1 = vreinterpretq_s64_s8(vld1q_s8(q0 + 16)), t1_1 = vreinterpretq_s64_s8(vld1q_s8(q1 + 16));
                int32x4_t p1 = vmmlaq_s32(vz, A0, vreinterpretq_s8_s64(vzip1q_s64(t0_0, t1_0)));
                p1 = vmmlaq_s32(p1, A1, vreinterpretq_s8_s64(vzip2q_s64(t0_0, t1_0)));
                p1 = vmmlaq_s32(p1, A2, vreinterpretq_s8_s64(vzip1q_s64(t0_1, t1_1)));
                p1 = vmmlaq_s32(p1, A3, vreinterpretq_s8_s64(vzip2q_s64(t0_1, t1_1)));
                sum01 = vmlaq_s32(sum01, p1, vs1);

                const int64x2_t t0_2 = vreinterpretq_s64_s8(vld1q_s8(q0 + 32)), t1_2 = vreinterpretq_s64_s8(vld1q_s8(q1 + 32));
                const int64x2_t t0_3 = vreinterpretq_s64_s8(vld1q_s8(q0 + 48)), t1_3 = vreinterpretq_s64_s8(vld1q_s8(q1 + 48));
                int32x4_t p2 = vmmlaq_s32(vz, A4, vreinterpretq_s8_s64(vzip1q_s64(t0_2, t1_2)));
                p2 = vmmlaq_s32(p2, A5, vreinterpretq_s8_s64(vzip2q_s64(t0_2, t1_2)));
                p2 = vmmlaq_s32(p2, A6, vreinterpretq_s8_s64(vzip1q_s64(t0_3, t1_3)));
                p2 = vmmlaq_s32(p2, A7, vreinterpretq_s8_s64(vzip2q_s64(t0_3, t1_3)));
                sum01 = vmlaq_s32(sum01, p2, vs2);

                if (nl >= 3) {
                    const int8_t * q2 = y2[ibl].qs + ib * 64;
                    const int8_t * q3 = y3[ibl].qs + ib * 64;
                    const int64x2_t t2_0 = vreinterpretq_s64_s8(vld1q_s8(q2 + 0)),  t3_0 = vreinterpretq_s64_s8(vld1q_s8(q3 + 0));
                    const int64x2_t t2_1 = vreinterpretq_s64_s8(vld1q_s8(q2 + 16)), t3_1 = vreinterpretq_s64_s8(vld1q_s8(q3 + 16));
                    int32x4_t p3 = vmmlaq_s32(vz, A0, vreinterpretq_s8_s64(vzip1q_s64(t2_0, t3_0)));
                    p3 = vmmlaq_s32(p3, A1, vreinterpretq_s8_s64(vzip2q_s64(t2_0, t3_0)));
                    p3 = vmmlaq_s32(p3, A2, vreinterpretq_s8_s64(vzip1q_s64(t2_1, t3_1)));
                    p3 = vmmlaq_s32(p3, A3, vreinterpretq_s8_s64(vzip2q_s64(t2_1, t3_1)));
                    sum23 = vmlaq_s32(sum23, p3, vs1);

                    const int64x2_t t2_2 = vreinterpretq_s64_s8(vld1q_s8(q2 + 32)), t3_2 = vreinterpretq_s64_s8(vld1q_s8(q3 + 32));
                    const int64x2_t t2_3 = vreinterpretq_s64_s8(vld1q_s8(q2 + 48)), t3_3 = vreinterpretq_s64_s8(vld1q_s8(q3 + 48));
                    int32x4_t p4 = vmmlaq_s32(vz, A4, vreinterpretq_s8_s64(vzip1q_s64(t2_2, t3_2)));
                    p4 = vmmlaq_s32(p4, A5, vreinterpretq_s8_s64(vzip2q_s64(t2_2, t3_2)));
                    p4 = vmmlaq_s32(p4, A6, vreinterpretq_s8_s64(vzip1q_s64(t2_3, t3_3)));
                    p4 = vmmlaq_s32(p4, A7, vreinterpretq_s8_s64(vzip2q_s64(t2_3, t3_3)));
                    sum23 = vmlaq_s32(sum23, p4, vs2);
                }
            }
            const float dw0 = iq4xs_f16_to_f32(r0[ibl].d);
            const float dw1 = iq4xs_f16_to_f32(r1[ibl].d);
            const float d01_arr[4] = { dw0 * y[0][ibl].d, dw0 * y[1][ibl].d, dw1 * y[0][ibl].d, dw1 * y[1][ibl].d };
            sf01 = vfmaq_f32(sf01, vcvtq_f32_s32(sum01), vld1q_f32(d01_arr));
            if (nl >= 3) {
                const float d23_arr[4] = { dw0 * y2[ibl].d, dw0 * y3[ibl].d, dw1 * y2[ibl].d, dw1 * y3[ibl].d };
                sf23 = vfmaq_f32(sf23, vcvtq_f32_s32(sum23), vld1q_f32(d23_arr));
            }
        }
        float o01[4];
        vst1q_f32(o01, sf01);
        s[0][r + 0] = o01[0];
        s[1][r + 0] = o01[1];
        s[0][r + 1] = o01[2];
        s[1][r + 1] = o01[3];
        if (nl >= 3) {
            float o23[4];
            vst1q_f32(o23, sf23);
            s[2][r + 0] = o23[0];
            s[2][r + 1] = o23[2];
            if (nl == 4) {
                s[3][r + 0] = o23[1];
                s[3][r + 1] = o23[3];
            }
        }
    }
#endif

    for (; r < nrows; ++r) {
        const block_iq4_xs * row = bx + r * nb;
        float sumf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int64_t ibl = 0; ibl < nb; ++ibl) {
            const uint8_t * q4 = row[ibl].qs;
            uint16_t h = row[ibl].scales_h;
            int32x4_t acc0 = vz, acc1 = vz, acc2 = vz, acc3 = vz;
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

                const int8_t * q8_0 = y[0][ibl].qs + ib * 64;
                acc0 = vmlaq_n_s32(acc0, vdotq_s32(vdotq_s32(vz, w0, vld1q_s8(q8_0 + 0)), w1, vld1q_s8(q8_0 + 16)), ls1);
                acc0 = vmlaq_n_s32(acc0, vdotq_s32(vdotq_s32(vz, w2, vld1q_s8(q8_0 + 32)), w3, vld1q_s8(q8_0 + 48)), ls2);

                const int8_t * q8_1 = y[1][ibl].qs + ib * 64;
                acc1 = vmlaq_n_s32(acc1, vdotq_s32(vdotq_s32(vz, w0, vld1q_s8(q8_1 + 0)), w1, vld1q_s8(q8_1 + 16)), ls1);
                acc1 = vmlaq_n_s32(acc1, vdotq_s32(vdotq_s32(vz, w2, vld1q_s8(q8_1 + 32)), w3, vld1q_s8(q8_1 + 48)), ls2);

                if (nl >= 3) {
                    const int8_t * q8_2 = y[2][ibl].qs + ib * 64;
                    acc2 = vmlaq_n_s32(acc2, vdotq_s32(vdotq_s32(vz, w0, vld1q_s8(q8_2 + 0)), w1, vld1q_s8(q8_2 + 16)), ls1);
                    acc2 = vmlaq_n_s32(acc2, vdotq_s32(vdotq_s32(vz, w2, vld1q_s8(q8_2 + 32)), w3, vld1q_s8(q8_2 + 48)), ls2);
                }
                if (nl == 4) {
                    const int8_t * q8_3 = y[3][ibl].qs + ib * 64;
                    acc3 = vmlaq_n_s32(acc3, vdotq_s32(vdotq_s32(vz, w0, vld1q_s8(q8_3 + 0)), w1, vld1q_s8(q8_3 + 16)), ls1);
                    acc3 = vmlaq_n_s32(acc3, vdotq_s32(vdotq_s32(vz, w2, vld1q_s8(q8_3 + 32)), w3, vld1q_s8(q8_3 + 48)), ls2);
                }
            }
            const int32x4_t sum4 = vpaddq_s32(vpaddq_s32(acc0, acc1), vpaddq_s32(acc2, acc3));
            const float dw = iq4xs_f16_to_f32(row[ibl].d);
            sumf[0] = fmaf(dw * y[0][ibl].d, (float) vgetq_lane_s32(sum4, 0), sumf[0]);
            sumf[1] = fmaf(dw * y[1][ibl].d, (float) vgetq_lane_s32(sum4, 1), sumf[1]);
            if (nl >= 3) sumf[2] = fmaf(dw * y[2][ibl].d, (float) vgetq_lane_s32(sum4, 2), sumf[2]);
            if (nl == 4) sumf[3] = fmaf(dw * y[3][ibl].d, (float) vgetq_lane_s32(sum4, 3), sumf[3]);
        }
        for (int l = 0; l < nl; ++l) s[l][r] = sumf[l];
    }
}
