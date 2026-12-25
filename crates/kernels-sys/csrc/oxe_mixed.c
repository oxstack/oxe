// SPDX-License-Identifier: MIT
// Native row-major GGUF panels. Read unaligned fields with memcpy. The
// 8-value group is shared by embeddings, GEMV and x4 activation GEMM.
#include "ggml_subset.h"
#define GGML_COMMON_IMPL_C
#include "ggml-common.h"
#include <arm_neon.h>

static inline uint16_t read16(const uint8_t *p) {
    uint16_t x;
    memcpy(&x, p, sizeof x);
    return x;
}
static inline uint32_t read32(const uint8_t *p) {
    uint32_t x;
    memcpy(&x, p, sizeof x);
    return x;
}
static inline float fp16(const uint8_t *p) {
    __fp16 x;
    memcpy(&x, p, sizeof x);
    return x;
}
// Return eight signed grid values and their integer multiplier. IQ1's
// fractional offset is folded into the grid (in eighths).
static inline int8x8_t group(unsigned type, const uint8_t *w, int i, int *scale) {
    int b = i / 4, l = i % 4;
    uint8_t signs = 0;
    uint64_t grid;
    switch (type) {
    case 10: {
        const int shift = (i / 4 % 4) * 2;
        *scale = w[i / 2] & 15;
        uint8x8_t q = vld1_u8(w + 16 + i / 16 * 32 + l * 8);
        return vreinterpret_s8_u8(vand_u8(vshl_u8(q, vdup_n_s8(-shift)), vdup_n_u8(3)));
    }
    case 19: {
        unsigned h = read16(w + 34 + 2 * b);
        grid = iq1s_grid[w[2 + i] | (((h >> (3 * l)) & 7) << 8)];
        *scale = 1 + 2 * ((h >> 12) & 7);
        return vadd_s8(vshl_n_s8(vcreate_s8(grid), 3), vdup_n_s8(h & 32768 ? -1 : 1));
    }
    case 16: {
        unsigned h = read32(w + 6 + 8 * b);
        grid = iq2xxs_grid[w[2 + 8 * b + l]];
        signs = ksigns_iq2xs[(h >> (7 * l)) & 127];
        *scale = 1 + 2 * (h >> 28);
        break;
    }
    case 17: {
        unsigned q = read16(w + 2 + 2 * i);
        grid = iq2xs_grid[q & 511];
        signs = ksigns_iq2xs[q >> 9];
        *scale = 1 + 2 * ((w[66 + b] >> (4 * (l / 2))) & 15);
        break;
    }
    case 22:
        grid = iq2s_grid[w[2 + i] | (((w[66 + b] >> (2 * l)) & 3) << 8)];
        signs = w[34 + i];
        *scale = 1 + 2 * ((w[74 + b] >> (4 * (l / 2))) & 15);
        break;
    case 18: {
        unsigned h = read32(w + 66 + 4 * b);
        grid = iq3xxs_grid[w[2 + 2 * i]] | ((uint64_t)iq3xxs_grid[w[3 + 2 * i]] << 32);
        signs = ksigns_iq2xs[(h >> (7 * l)) & 127];
        *scale = 1 + 2 * (h >> 28);
        break;
    }
    default: { // IQ3_S
        unsigned h = w[66 + b] >> (2 * l);
        grid = iq3s_grid[w[2 + 2 * i] | ((h & 1) << 8)] |
               ((uint64_t)iq3s_grid[w[3 + 2 * i] | ((h & 2) << 7)] << 32);
        signs = w[74 + i];
        *scale = 1 + 2 * ((w[106 + b / 2] >> (4 * (b % 2))) & 15);
        break;
    }
    }
    uint8x8_t mask = vtst_u8(vdup_n_u8(signs), vcreate_u8(UINT64_C(0x8040201008040201)));
    int8x8_t q = vcreate_s8(grid);
    return vbsl_s8(mask, vneg_s8(q), q);
}
static inline float unit(unsigned type, const uint8_t *w) {
    if (type == 10)
        return fp16(w + 80);
    return fp16(w) * (type == 21 ? 1.f : type == 18 ? 0.25f : 0.125f);
}
#ifdef KERNELS_SYS_WAVE2
extern int oxe_mixed_iq2xs_one(const uint8_t *, const uint8_t *, const uint64_t *, const uint8_t *);
extern void oxe_mixed_dot(const int8_t *, const int *, const uint8_t *, const uint8_t *const *, int *, size_t,
                          size_t);
#endif

// Both separate verify rows and interleaved prefill panels are already packed.
// Decode each weight block once, keeping the original FP32 fold over blocks.
static void mixed_panel(unsigned type, size_t bytes, size_t blocks, float *const *out, const uint8_t *weights,
                        const uint8_t *const *a, size_t lanes, size_t rows, size_t inter) {
    for (size_t r = 0; r < rows; ++r) {
        float sum[128] = {0};
        for (size_t b = 0; b < blocks; ++b) {
            const uint8_t *w = weights + (r * blocks + b) * bytes;
            float d = unit(type, w), m = type == 10 ? fp16(w + 82) : 0;
#ifdef KERNELS_SYS_WAVE2
            if (lanes == 1 && type == 17) {
                const uint8_t *x = a[0] + b * 292;
                float da;
                memcpy(&da, x, 4);
                int dot = oxe_mixed_iq2xs_one(w, x + 4, iq2xs_grid, ksigns_iq2xs);
                float product = (d * da) * dot;
                // Keep the block rounding separate from the FP32 fold.
                __asm__("" : "+w"(product));
                sum[0] += product;
                continue;
            }
#endif
            int8_t values[256];
            int scales[16];
            uint8_t mins[16];
            for (int i = 0; i < 16; ++i) {
                int unused;
                vst1_s8(values + 16 * i, group(type, w, 2 * i, &scales[i]));
                vst1_s8(values + 16 * i + 8, group(type, w, 2 * i + 1, &unused));
                mins[i] = type == 10 ? w[i] >> 4 : 0;
            }
            for (size_t t = 0; t < lanes; t += 4) {
                size_t n = lanes - t < 4 ? lanes - t : 4;
                const uint8_t *x[4] = {0};
                float da[4];
                int dots[8];
                for (size_t l = 0; l < n; ++l) {
                    const uint8_t *block = a[t + l] + b * 292 * inter;
                    memcpy(&da[l], block + 4 * (l % inter), 4);
                    x[l] = block + 4 * inter + 8 * (l % inter);
                }
#ifdef KERNELS_SYS_WAVE2
                oxe_mixed_dot(values, scales, mins, x, dots, 8 * inter, n);
#else
                for (size_t l = 0; l < n; ++l) {
                    dots[l] = dots[l + 4] = 0;
                    for (int i = 0; i < 256; ++i) {
                        int y = (int8_t)x[l][i / 8 * 8 * inter + i % 8];
                        dots[l] += scales[i / 16] * values[i] * y;
                        dots[l + 4] += mins[i / 16] * y;
                    }
                }
#endif
                // Preserve GCC's original fused positive product even when
                // vectorization changes which term the compiler contracts.
                for (size_t l = 0; l < n; ++l)
#if defined(__GNUC__) && !defined(__clang__)
                    sum[t + l] += __builtin_fmaf(d * da[l], dots[l], -((m * da[l]) * dots[l + 4]));
#else
                    sum[t + l] += (d * da[l]) * dots[l] - (m * da[l]) * dots[l + 4];
#endif
            }
        }
        for (size_t t = 0; t < lanes; ++t)
            out[t][r] = sum[t];
    }
}

void oxe_mixed_lanes(unsigned type, size_t bytes, size_t k, float *const *out, const uint8_t *w,
                     const uint8_t *const *a, size_t lanes, size_t rows) {
    for (size_t t = 0; t < lanes; t += 128) {
        size_t n = lanes - t < 128 ? lanes - t : 128;
        mixed_panel(type, bytes, k / 256, out + t, w, a + t, n, rows, 1);
    }
}

void oxe_mixed(unsigned type, size_t bytes, size_t k, float *out, size_t stride, const uint8_t *weights,
               const uint8_t *a, size_t lanes, size_t rows) {
    const size_t blocks = k / 256;
    if (!a) {
        for (size_t b = 0; b < blocks; ++b) {
            const uint8_t *w = weights + b * bytes;
            float d = unit(type, w), m = type == 10 ? fp16(w + 82) : 0;
            for (int i = 0; i < 32; ++i) {
                int scale;
                int8_t values[8];
                vst1_s8(values, group(type, w, i, &scale));
                float offset = type == 10 ? m * (w[i / 2] >> 4) : 0;
                for (int j = 0; j < 8; ++j)
                    out[256 * b + 8 * i + j] = d * scale * values[j] - offset;
            }
        }
        return;
    }
    const size_t inter = lanes == 1 ? 1 : 4;
    for (size_t t = 0; t < lanes; t += 128) {
        float *outputs[128];
        const uint8_t *inputs[128];
        size_t n = lanes - t < 128 ? lanes - t : 128;
        for (size_t i = 0; i < n; ++i) {
            outputs[i] = out + (t + i) * stride;
            inputs[i] = a + ((t + i) / inter) * blocks * 292 * inter;
        }
        mixed_panel(type, bytes, blocks, outputs, weights, inputs, n, rows, inter);
    }
}
