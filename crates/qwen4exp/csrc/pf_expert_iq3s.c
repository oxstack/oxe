// pf_expert_iq3s: 8-token SMMLA tiles for IQ3_S R4 expert matrices (gate/up/down).
//
// Exactness: ggml_vec_dot_iq3_s_q8_K / gemv_iq3_s_r4 / gemm4_iq3_s_r4 compute per (row, token):
//   per 256-block: sumi = sum_{ib=0..7} dot32(signed_grid, q8) * (1 + 2 * nibble_scale)   (exact int32)
//                  sumf = fma(f32(sumi), f32(d_w) * d_x, sumf)                             (one fmadd per block)
// = pf_tile8x4_two with nsub = 8, sub_steps = 4, fused = 1. Bitwise equal to ggml_vec_dot_iq3_s_q8_K.
// Compiled with -ffp-contract=off; the one fma is explicit in pf_tile8x4_two.
#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "ggml-common.h"

#include "expert-r4.h"
#include "pf_kernels.h"

#include <arm_neon.h>
#include <string.h>

// one group of 4 IQ3_S R4 rows (nb block_iq3_s_r4) -> wc [ne00 / 8 steps][4 rows][8], wsc [nb][8][4], wd [nb][4]
static void pf_iq3s_r4_decode(const block_iq3_s_r4 * b, int64_t nb, int8_t * wc, int16_t * wsc, float * wd) {
    const uint32_t * grid = iq3s_grid;
    for (int64_t i = 0; i < nb; ++i) {
        vst1q_f32(wd + i * 4, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(b[i].d))));
        for (int p = 0; p < 4; ++p) {
            for (int r = 0; r < 4; ++r) {
                const int sc = b[i].scales[4 * p + r];
                wsc[(i * 8 + 2 * p) * 4 + r]     = (int16_t) (1 + 2 * (sc & 15));
                wsc[(i * 8 + 2 * p + 1) * 4 + r] = (int16_t) (1 + 2 * (sc >> 4));
            }
        }
        for (int ib = 0; ib < 8; ++ib) {
            const block_iq3_s_r4_sub * s = &b[i].sub[ib];
            for (int r = 0; r < 4; ++r) {
                const uint8_t * qr = s->qs + 8 * r;
                const uint32_t qh = s->qh[r];
                for (int l = 0; l < 4; ++l) {
                    const uint32_t i0 = (uint32_t) qr[2 * l]     | (((qh >> (2 * l))     & 1u) << 8);
                    const uint32_t i1 = (uint32_t) qr[2 * l + 1] | (((qh >> (2 * l + 1)) & 1u) << 8);
                    const uint64_t g64 = (uint64_t) grid[i0] | ((uint64_t) grid[i1] << 32);
                    const uint8x8_t g = vcreate_u8(g64);
                    const uint8x8_t m = vtst_u8(vdup_n_u8(s->sg[4 * r + l]), vcreate_u8(0x8040201008040201ull));
                    vst1_u8((uint8_t *) wc + ((size_t) (i * 32 + ib * 4 + l) * 32 + r * 8), vsub_u8(veor_u8(g, m), m));
                }
            }
        }
    }
}

size_t pf_expert_iq3s_scratch(int64_t ne00, int64_t nrows) {
    const size_t g = (size_t) nrows / 4, nb = (size_t) ne00 / QK_K;
    return g * ((size_t) ne00 * 4 + nb * 8 * 4 * sizeof(int16_t) + nb * 4 * sizeof(float)) + 64;
}

void pf_expert_iq3s_rows(int64_t ne00, const void * vx, int64_t nrows, const int8_t * xc, const float * xd, int64_t ngroups,
                         float * const * s, void * scratch) {
    const int64_t nb = ne00 / QK_K, ng = nrows / 4;
    float * wd = (float *) scratch;
    int16_t * wsc = (int16_t *) (wd + (size_t) ng * nb * 4);
    int8_t * wc = (int8_t *) (wsc + (size_t) ng * nb * 8 * 4);
    for (int64_t x = 0; x < ng; ++x) {
        pf_iq3s_r4_decode((const block_iq3_s_r4 *) vx + x * nb, nb, wc + (size_t) x * ne00 * 4, wsc + (size_t) x * nb * 32, wd + (size_t) x * nb * 4);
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

#if defined(__ARM_FEATURE_MATMUL_INT8)
static const uint8_t iq3s_k_bit[16] = { 1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128 };
static const uint8_t iq3s_k_pat[4][2][16] = {
    { { 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1 }, { 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3 } },
    { { 4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5 }, { 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7 } },
    { { 8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9 }, { 10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11 } },
    { { 12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 13 }, { 14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15 } },
};

// Dedicated 4-row x 2-token SMMLA kernel for IQ3_S R4: avoids the 50% wasted SMMLA lanes of
// padding np == 2 into gemm4 (which dominates MTP verify batches on UD-IQ3_S).
// Bitwise identical to ggml_vec_dot_iq3_s_q8_K.
void pf_expert_iq3s_vl2(int64_t ne00, const void * vx, int64_t nrows, const void * vy0, const void * vy1, float * s0, float * s1) {
    const int64_t nb = ne00 / QK_K;
    const block_q8_K * y0 = (const block_q8_K *) vy0;
    const block_q8_K * y1 = (const block_q8_K *) vy1;
    const uint32_t * grid = iq3s_grid;
    const uint8x16_t bitm = vld1q_u8(iq3s_k_bit);
    const uint32x4_t one = vdupq_n_u32(1);
    const int32x4_t vz = vdupq_n_s32(0);

    for (int64_t x = 0; x < nrows / 4; ++x) {
        const block_iq3_s_r4 * b = (const block_iq3_s_r4 *) vx + x * nb;
        float32x4_t sumf0 = vdupq_n_f32(0.0f); // [r0t0, r0t1, r1t0, r1t1]
        float32x4_t sumf1 = vdupq_n_f32(0.0f); // [r2t0, r2t1, r3t0, r3t1]
        for (int64_t i = 0; i < nb; ++i) {
            if (i + 1 < nb) __builtin_prefetch(&b[i + 1], 0, 0);
            const float32x4_t dx = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(b[i].d)));
            const float dy_arr[4] = { y0[i].d, y1[i].d, y0[i].d, y1[i].d };
            const float32x4_t dy = vld1q_f32(dy_arr);
            const float32x4_t d0 = vmulq_f32(vzip1q_f32(dx, dx), dy);
            const float32x4_t d1 = vmulq_f32(vzip2q_f32(dx, dx), dy);
            int32x4_t sumi0 = vz, sumi1 = vz;
            for (int p = 0; p < 4; ++p) {
                uint32_t sc4;
                memcpy(&sc4, b[i].scales + 4 * p, 4);
                const uint32x4_t sc = vmovl_u16(vget_low_u16(vmovl_u8(vcreate_u8((uint64_t) sc4))));
                const int32x4_t ls[2] = {
                    vreinterpretq_s32_u32(vorrq_u32(vshlq_n_u32(vandq_u32(sc, vdupq_n_u32(15)), 1), one)),
                    vreinterpretq_s32_u32(vorrq_u32(vshlq_n_u32(vshrq_n_u32(sc, 4), 1), one)),
                };
                for (int h = 0; h < 2; ++h) {
                    const int ib = 2 * p + h;
                    const block_iq3_s_r4_sub * sub = &b[i].sub[ib];
                    const uint8x16_t sg = vld1q_u8(sub->sg);
                    int8x16_t w[4][2];
                    for (int r = 0; r < 4; ++r) {
                        uint64_t ix;
                        memcpy(&ix, sub->qs + 8 * r, 8);
                        const uint32_t qh = sub->qh[r];
                        const uint32x4_t g0 = {
                            grid[(ix & 255)         | ((qh & 0x01u) << 8)],
                            grid[((ix >> 8) & 255)  | ((qh & 0x02u) << 7)],
                            grid[((ix >> 16) & 255) | ((qh & 0x04u) << 6)],
                            grid[((ix >> 24) & 255) | ((qh & 0x08u) << 5)],
                        };
                        const uint32x4_t g1 = {
                            grid[((ix >> 32) & 255) | ((qh & 0x10u) << 4)],
                            grid[((ix >> 40) & 255) | ((qh & 0x20u) << 3)],
                            grid[((ix >> 48) & 255) | ((qh & 0x40u) << 2)],
                            grid[(ix >> 56)         | ((qh & 0x80u) << 1)],
                        };
                        const uint8x16_t m0 = vtstq_u8(vqtbl1q_u8(sg, vld1q_u8(iq3s_k_pat[r][0])), bitm);
                        const uint8x16_t m1 = vtstq_u8(vqtbl1q_u8(sg, vld1q_u8(iq3s_k_pat[r][1])), bitm);
                        w[r][0] = vreinterpretq_s8_u8(vsubq_u8(veorq_u8(vreinterpretq_u8_u32(g0), m0), m0));
                        w[r][1] = vreinterpretq_s8_u8(vsubq_u8(veorq_u8(vreinterpretq_u8_u32(g1), m1), m1));
                    }
                    // Pack only tokens 0 & 1 (half the B-packing & SMMLA work of gemm4!)
                    const int64x2_t c00 = vreinterpretq_s64_s8(vld1q_s8(y0[i].qs + ib * 32 + 0));
                    const int64x2_t c10 = vreinterpretq_s64_s8(vld1q_s8(y1[i].qs + ib * 32 + 0));
                    const int64x2_t c01 = vreinterpretq_s64_s8(vld1q_s8(y0[i].qs + ib * 32 + 16));
                    const int64x2_t c11 = vreinterpretq_s64_s8(vld1q_s8(y1[i].qs + ib * 32 + 16));
                    const int8x16_t B0 = vreinterpretq_s8_s64(vzip1q_s64(c00, c10));
                    const int8x16_t B1 = vreinterpretq_s8_s64(vzip2q_s64(c00, c10));
                    const int8x16_t B2 = vreinterpretq_s8_s64(vzip1q_s64(c01, c11));
                    const int8x16_t B3 = vreinterpretq_s8_s64(vzip2q_s64(c01, c11));

                    // Rows 0 & 1
                    const int64x2_t a00 = vreinterpretq_s64_s8(w[0][0]), a10 = vreinterpretq_s64_s8(w[1][0]);
                    const int64x2_t a01 = vreinterpretq_s64_s8(w[0][1]), a11 = vreinterpretq_s64_s8(w[1][1]);
                    int32x4_t acc0 = vmmlaq_s32(vz, vreinterpretq_s8_s64(vzip1q_s64(a00, a10)), B0);
                    acc0 = vmmlaq_s32(acc0, vreinterpretq_s8_s64(vzip2q_s64(a00, a10)), B1);
                    acc0 = vmmlaq_s32(acc0, vreinterpretq_s8_s64(vzip1q_s64(a01, a11)), B2);
                    acc0 = vmmlaq_s32(acc0, vreinterpretq_s8_s64(vzip2q_s64(a01, a11)), B3);
                    sumi0 = vmlaq_s32(sumi0, acc0, vzip1q_s32(ls[h], ls[h]));

                    // Rows 2 & 3
                    const int64x2_t a20 = vreinterpretq_s64_s8(w[2][0]), a30 = vreinterpretq_s64_s8(w[3][0]);
                    const int64x2_t a21 = vreinterpretq_s64_s8(w[2][1]), a31 = vreinterpretq_s64_s8(w[3][1]);
                    int32x4_t acc1 = vmmlaq_s32(vz, vreinterpretq_s8_s64(vzip1q_s64(a20, a30)), B0);
                    acc1 = vmmlaq_s32(acc1, vreinterpretq_s8_s64(vzip2q_s64(a20, a30)), B1);
                    acc1 = vmmlaq_s32(acc1, vreinterpretq_s8_s64(vzip1q_s64(a21, a31)), B2);
                    acc1 = vmmlaq_s32(acc1, vreinterpretq_s8_s64(vzip2q_s64(a21, a31)), B3);
                    sumi1 = vmlaq_s32(sumi1, acc1, vzip2q_s32(ls[h], ls[h]));
                }
            }
            sumf0 = vfmaq_f32(sumf0, vcvtq_f32_s32(sumi0), d0);
            sumf1 = vfmaq_f32(sumf1, vcvtq_f32_s32(sumi1), d1);
        }
        float o0[4], o1[4];
        vst1q_f32(o0, sumf0);
        vst1q_f32(o1, sumf1);
        s0[4 * x + 0] = o0[0]; s1[4 * x + 0] = o0[1];
        s0[4 * x + 1] = o0[2]; s1[4 * x + 1] = o0[3];
        s0[4 * x + 2] = o1[0]; s1[4 * x + 2] = o1[1];
        s0[4 * x + 3] = o1[2]; s1[4 * x + 3] = o1[3];
    }
}

// Prefetched, row-interleaved 4-row x 1-token SDOT kernel for IQ3_S R4 decode (nl == 1):
// overlaps independent grid-table loads across rows with sign application and SDOT, and prefetches
// the next block_iq3_s_r4. Bitwise identical to ggml_vec_dot_iq3_s_q8_K.
void pf_expert_iq3s_vl1(int64_t ne00, const void * vx, int64_t nrows, const void * vy0, float * s0) {
    const int64_t nb = ne00 / QK_K;
    const block_q8_K * y0 = (const block_q8_K *) vy0;
    const uint32_t * grid = iq3s_grid;
    const uint8x16_t bitm = vld1q_u8(iq3s_k_bit);
    const uint32x4_t one = vdupq_n_u32(1);
    const int32x4_t vz = vdupq_n_s32(0);

    for (int64_t x = 0; x < nrows / 4; ++x) {
        const block_iq3_s_r4 * b = (const block_iq3_s_r4 *) vx + x * nb;
        float32x4_t sumf = vdupq_n_f32(0.0f);
        for (int64_t i = 0; i < nb; ++i) {
            if (i + 1 < nb) __builtin_prefetch(&b[i + 1], 0, 0);
            const float32x4_t d = vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(b[i].d))), y0[i].d);
            const int8_t * q8 = y0[i].qs;
            int32x4_t sumi = vz;
            for (int p = 0; p < 4; ++p) {
                uint32_t sc4;
                memcpy(&sc4, b[i].scales + 4 * p, 4);
                const uint32x4_t sc = vmovl_u16(vget_low_u16(vmovl_u8(vcreate_u8((uint64_t) sc4))));
                const int32x4_t ls[2] = {
                    vreinterpretq_s32_u32(vorrq_u32(vshlq_n_u32(vandq_u32(sc, vdupq_n_u32(15)), 1), one)),
                    vreinterpretq_s32_u32(vorrq_u32(vshlq_n_u32(vshrq_n_u32(sc, 4), 1), one)),
                };
                for (int h = 0; h < 2; ++h) {
                    const int ib = 2 * p + h;
                    const block_iq3_s_r4_sub * sub = &b[i].sub[ib];
                    const int8x16_t qa = vld1q_s8(q8 + ib * 32 + 0);
                    const int8x16_t qb = vld1q_s8(q8 + ib * 32 + 16);
                    const uint8x16_t sg = vld1q_u8(sub->sg);
                    int32x4_t acc[4];
                    for (int r = 0; r < 4; ++r) {
                        uint64_t ix;
                        memcpy(&ix, sub->qs + 8 * r, 8);
                        const uint32_t qh = sub->qh[r];
                        const uint32x4_t g0 = {
                            grid[(ix & 255)         | ((qh & 0x01u) << 8)],
                            grid[((ix >> 8) & 255)  | ((qh & 0x02u) << 7)],
                            grid[((ix >> 16) & 255) | ((qh & 0x04u) << 6)],
                            grid[((ix >> 24) & 255) | ((qh & 0x08u) << 5)],
                        };
                        const uint32x4_t g1 = {
                            grid[((ix >> 32) & 255) | ((qh & 0x10u) << 4)],
                            grid[((ix >> 40) & 255) | ((qh & 0x20u) << 3)],
                            grid[((ix >> 48) & 255) | ((qh & 0x40u) << 2)],
                            grid[(ix >> 56)         | ((qh & 0x80u) << 1)],
                        };
                        const uint8x16_t m0 = vtstq_u8(vqtbl1q_u8(sg, vld1q_u8(iq3s_k_pat[r][0])), bitm);
                        const uint8x16_t m1 = vtstq_u8(vqtbl1q_u8(sg, vld1q_u8(iq3s_k_pat[r][1])), bitm);
                        const int8x16_t w0 = vreinterpretq_s8_u8(vsubq_u8(veorq_u8(vreinterpretq_u8_u32(g0), m0), m0));
                        const int8x16_t w1 = vreinterpretq_s8_u8(vsubq_u8(veorq_u8(vreinterpretq_u8_u32(g1), m1), m1));
                        acc[r] = vdotq_s32(vdotq_s32(vz, w0, qa), w1, qb);
                    }
                    const int32x4_t pv = vpaddq_s32(vpaddq_s32(acc[0], acc[1]), vpaddq_s32(acc[2], acc[3]));
                    sumi = vmlaq_s32(sumi, pv, ls[h]);
                }
            }
            sumf = vfmaq_f32(sumf, vcvtq_f32_s32(sumi), d);
        }
        vst1q_f32(s0 + 4 * x, sumf);
    }
}

// Dedicated 4-row x 3-token SMMLA+SDOT kernel for IQ3_S R4 (nl == 3): avoids the 25% wasted
// padding of gemm4 while decoding each IQ3_S block only once across all 3 tokens.
// Bitwise identical to ggml_vec_dot_iq3_s_q8_K.
void pf_expert_iq3s_vl3(int64_t ne00, const void * vx, int64_t nrows,
                        const void * vy0, const void * vy1, const void * vy2,
                        float * s0, float * s1, float * s2) {
    const int64_t nb = ne00 / QK_K;
    const block_q8_K * y0 = (const block_q8_K *) vy0;
    const block_q8_K * y1 = (const block_q8_K *) vy1;
    const block_q8_K * y2 = (const block_q8_K *) vy2;
    const uint32_t * grid = iq3s_grid;
    const uint8x16_t bitm = vld1q_u8(iq3s_k_bit);
    const uint32x4_t one = vdupq_n_u32(1);
    const int32x4_t vz = vdupq_n_s32(0);

    for (int64_t x = 0; x < nrows / 4; ++x) {
        const block_iq3_s_r4 * b = (const block_iq3_s_r4 *) vx + x * nb;
        float32x4_t sumf0 = vdupq_n_f32(0.0f); // [r0t0, r0t1, r1t0, r1t1]
        float32x4_t sumf1 = vdupq_n_f32(0.0f); // [r2t0, r2t1, r3t0, r3t1]
        float32x4_t sumf2 = vdupq_n_f32(0.0f); // [r0t2, r1t2, r2t2, r3t2]
        for (int64_t i = 0; i < nb; ++i) {
            if (i + 1 < nb) __builtin_prefetch(&b[i + 1], 0, 0);
            const float32x4_t dx = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(b[i].d)));
            const float dy_arr[4] = { y0[i].d, y1[i].d, y0[i].d, y1[i].d };
            const float32x4_t dy = vld1q_f32(dy_arr);
            const float32x4_t d0 = vmulq_f32(vzip1q_f32(dx, dx), dy);
            const float32x4_t d1 = vmulq_f32(vzip2q_f32(dx, dx), dy);
            const float32x4_t d2 = vmulq_n_f32(dx, y2[i].d);
            int32x4_t sumi0 = vz, sumi1 = vz, sumi2 = vz;
            for (int p = 0; p < 4; ++p) {
                uint32_t sc4;
                memcpy(&sc4, b[i].scales + 4 * p, 4);
                const uint32x4_t sc = vmovl_u16(vget_low_u16(vmovl_u8(vcreate_u8((uint64_t) sc4))));
                const int32x4_t ls[2] = {
                    vreinterpretq_s32_u32(vorrq_u32(vshlq_n_u32(vandq_u32(sc, vdupq_n_u32(15)), 1), one)),
                    vreinterpretq_s32_u32(vorrq_u32(vshlq_n_u32(vshrq_n_u32(sc, 4), 1), one)),
                };
                for (int h = 0; h < 2; ++h) {
                    const int ib = 2 * p + h;
                    const block_iq3_s_r4_sub * sub = &b[i].sub[ib];
                    const uint8x16_t sg = vld1q_u8(sub->sg);
                    const int8x16_t q2a = vld1q_s8(y2[i].qs + ib * 32 + 0);
                    const int8x16_t q2b = vld1q_s8(y2[i].qs + ib * 32 + 16);
                    int8x16_t w[4][2];
                    int32x4_t t2[4];
                    for (int r = 0; r < 4; ++r) {
                        uint64_t ix;
                        memcpy(&ix, sub->qs + 8 * r, 8);
                        const uint32_t qh = sub->qh[r];
                        const uint32x4_t g0 = {
                            grid[(ix & 255)         | ((qh & 0x01u) << 8)],
                            grid[((ix >> 8) & 255)  | ((qh & 0x02u) << 7)],
                            grid[((ix >> 16) & 255) | ((qh & 0x04u) << 6)],
                            grid[((ix >> 24) & 255) | ((qh & 0x08u) << 5)],
                        };
                        const uint32x4_t g1 = {
                            grid[((ix >> 32) & 255) | ((qh & 0x10u) << 4)],
                            grid[((ix >> 40) & 255) | ((qh & 0x20u) << 3)],
                            grid[((ix >> 48) & 255) | ((qh & 0x40u) << 2)],
                            grid[(ix >> 56)         | ((qh & 0x80u) << 1)],
                        };
                        const uint8x16_t m0 = vtstq_u8(vqtbl1q_u8(sg, vld1q_u8(iq3s_k_pat[r][0])), bitm);
                        const uint8x16_t m1 = vtstq_u8(vqtbl1q_u8(sg, vld1q_u8(iq3s_k_pat[r][1])), bitm);
                        w[r][0] = vreinterpretq_s8_u8(vsubq_u8(veorq_u8(vreinterpretq_u8_u32(g0), m0), m0));
                        w[r][1] = vreinterpretq_s8_u8(vsubq_u8(veorq_u8(vreinterpretq_u8_u32(g1), m1), m1));
                        t2[r] = vdotq_s32(vdotq_s32(vz, w[r][0], q2a), w[r][1], q2b);
                    }
                    const int32x4_t p2 = vpaddq_s32(vpaddq_s32(t2[0], t2[1]), vpaddq_s32(t2[2], t2[3]));
                    sumi2 = vmlaq_s32(sumi2, p2, ls[h]);

                    const int64x2_t c00 = vreinterpretq_s64_s8(vld1q_s8(y0[i].qs + ib * 32 + 0));
                    const int64x2_t c10 = vreinterpretq_s64_s8(vld1q_s8(y1[i].qs + ib * 32 + 0));
                    const int64x2_t c01 = vreinterpretq_s64_s8(vld1q_s8(y0[i].qs + ib * 32 + 16));
                    const int64x2_t c11 = vreinterpretq_s64_s8(vld1q_s8(y1[i].qs + ib * 32 + 16));
                    const int8x16_t B0 = vreinterpretq_s8_s64(vzip1q_s64(c00, c10));
                    const int8x16_t B1 = vreinterpretq_s8_s64(vzip2q_s64(c00, c10));
                    const int8x16_t B2 = vreinterpretq_s8_s64(vzip1q_s64(c01, c11));
                    const int8x16_t B3 = vreinterpretq_s8_s64(vzip2q_s64(c01, c11));

                    const int64x2_t a00 = vreinterpretq_s64_s8(w[0][0]), a10 = vreinterpretq_s64_s8(w[1][0]);
                    const int64x2_t a01 = vreinterpretq_s64_s8(w[0][1]), a11 = vreinterpretq_s64_s8(w[1][1]);
                    int32x4_t acc0 = vmmlaq_s32(vz, vreinterpretq_s8_s64(vzip1q_s64(a00, a10)), B0);
                    acc0 = vmmlaq_s32(acc0, vreinterpretq_s8_s64(vzip2q_s64(a00, a10)), B1);
                    acc0 = vmmlaq_s32(acc0, vreinterpretq_s8_s64(vzip1q_s64(a01, a11)), B2);
                    acc0 = vmmlaq_s32(acc0, vreinterpretq_s8_s64(vzip2q_s64(a01, a11)), B3);
                    sumi0 = vmlaq_s32(sumi0, acc0, vzip1q_s32(ls[h], ls[h]));

                    const int64x2_t a20 = vreinterpretq_s64_s8(w[2][0]), a30 = vreinterpretq_s64_s8(w[3][0]);
                    const int64x2_t a21 = vreinterpretq_s64_s8(w[2][1]), a31 = vreinterpretq_s64_s8(w[3][1]);
                    int32x4_t acc1 = vmmlaq_s32(vz, vreinterpretq_s8_s64(vzip1q_s64(a20, a30)), B0);
                    acc1 = vmmlaq_s32(acc1, vreinterpretq_s8_s64(vzip2q_s64(a20, a30)), B1);
                    acc1 = vmmlaq_s32(acc1, vreinterpretq_s8_s64(vzip1q_s64(a21, a31)), B2);
                    acc1 = vmmlaq_s32(acc1, vreinterpretq_s8_s64(vzip2q_s64(a21, a31)), B3);
                    sumi1 = vmlaq_s32(sumi1, acc1, vzip2q_s32(ls[h], ls[h]));
                }
            }
            sumf0 = vfmaq_f32(sumf0, vcvtq_f32_s32(sumi0), d0);
            sumf1 = vfmaq_f32(sumf1, vcvtq_f32_s32(sumi1), d1);
            sumf2 = vfmaq_f32(sumf2, vcvtq_f32_s32(sumi2), d2);
        }
        float o0[4], o1[4];
        vst1q_f32(o0, sumf0);
        vst1q_f32(o1, sumf1);
        vst1q_f32(s2 + 4 * x, sumf2);
        s0[4 * x + 0] = o0[0]; s1[4 * x + 0] = o0[1];
        s0[4 * x + 1] = o0[2]; s1[4 * x + 1] = o0[3];
        s0[4 * x + 2] = o1[0]; s1[4 * x + 2] = o1[1];
        s0[4 * x + 3] = o1[2]; s1[4 * x + 3] = o1[3];
    }
}
#else
void pf_expert_iq3s_vl1(int64_t ne00, const void * vx, int64_t nrows, const void * vy0, float * s0) {
    ggml_cpu_expert_r4_gemv(GGML_TYPE_IQ3_S, ne00, s0, vx, vy0, nrows);
}
void pf_expert_iq3s_vl2(int64_t ne00, const void * vx, int64_t nrows, const void * vy0, const void * vy1, float * s0, float * s1) {
    ggml_cpu_expert_r4_gemv(GGML_TYPE_IQ3_S, ne00, s0, vx, vy0, nrows);
    ggml_cpu_expert_r4_gemv(GGML_TYPE_IQ3_S, ne00, s1, vx, vy1, nrows);
}
void pf_expert_iq3s_vl3(int64_t ne00, const void * vx, int64_t nrows,
                        const void * vy0, const void * vy1, const void * vy2,
                        float * s0, float * s1, float * s2) {
    ggml_cpu_expert_r4_gemv(GGML_TYPE_IQ3_S, ne00, s0, vx, vy0, nrows);
    ggml_cpu_expert_r4_gemv(GGML_TYPE_IQ3_S, ne00, s1, vx, vy1, nrows);
    ggml_cpu_expert_r4_gemv(GGML_TYPE_IQ3_S, ne00, s2, vx, vy2, nrows);
}
#endif
