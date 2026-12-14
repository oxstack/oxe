// Four 16x16 ZA tiles. ACLE owns streaming entry, ZA preservation and exit.
// The packed SMMLA layout has eight consecutive bytes per vector. Unzip
// 32-bit halves to form two consecutive four-byte SMOPA operands.
#include <arm_sme.h>
#include <stddef.h>

#define PAIR(name, base)                                                                               \
    svint32_t name##a = svreinterpret_s32(svld1_s8(all, base));                                        \
    svint32_t name##b = svreinterpret_s32(svld1_s8(all, (base) + group));                              \
    svint8_t name##lo = svreinterpret_s8(svuzp1_s32(name##a, name##b));                                \
    svint8_t name##hi = svreinterpret_s8(svuzp2_s32(name##a, name##b))
#define DOT(tile, a, b)                                                                                \
    svmopa_za32_s8_m(tile, all, all, a##lo, b##lo);                                                    \
    svmopa_za32_s8_m(tile, all, all, a##hi, b##hi)
#define STORE(tile, dest, weights)                                                                     \
    do {                                                                                               \
        svfloat32_t f = svcvt_f32_s32_x(p, svread_hor_za32_s32_m(svdup_s32(0), p, tile, i));           \
        svfloat32_t scale = svmul_n_f32_x(p, weights, xs);                                             \
        svfloat32_t acc = c ? svld1_f32(p, dest) : svdup_f32(0);                                       \
        svst1_f32(p, dest,                                                                             \
                  fused ? svmla_f32_x(p, acc, f, scale)                                                \
                        : svadd_f32_x(p, acc, svmul_f32_x(p, f, scale)));                              \
    } while (0)

__arm_locally_streaming __arm_new("za") int i8g_sme(const int8_t *x, const int8_t *w, const float *sx,
                                                    const float *sw, float *y, size_t stride, size_t m,
                                                    size_t n, size_t chunk, size_t count, int fused) {
    if (svcntw() != 16)
        return 0;
    const size_t group = chunk * count * 8;
    svbool_t all = svptrue_b8(), p = svptrue_b32(), halfp = svwhilelt_b32_u64(0, 8);
    for (size_t t = 0; t < m; t += 32) {
        for (size_t r = 0; r < n; r += 32) {
            for (size_t c = 0; c < count; ++c) {
                svzero_za();
                for (size_t k = 0; k < chunk; k += 8) {
                    const int8_t *a = x + t / 8 * group + (c * chunk + k) * 8;
                    const int8_t *b = w + r / 8 * group + (c * chunk + k) * 8;
                    PAIR(x0, a);
                    PAIR(x1, a + 2 * group);
                    PAIR(w0, b);
                    PAIR(w1, b + 2 * group);
                    DOT(0, x0, w0);
                    DOT(1, x0, w1);
                    DOT(2, x1, w0);
                    DOT(3, x1, w1);
                }
                const float *s = sw + r * count + c * 8;
                svfloat32_t left =
                    svsplice_f32(halfp, svld1_f32(halfp, s), svld1_f32(halfp, s + 8 * count));
                svfloat32_t right = svsplice_f32(halfp, svld1_f32(halfp, s + 16 * count),
                                                 svld1_f32(halfp, s + 24 * count));
                for (unsigned i = 0; i < 16; ++i) {
                    float *out = y + (t + i) * stride + r;
                    const float *v = sx + (t + (i & 8)) * count + c * 8 + i % 8;
                    float xs = *v;
                    STORE(0, out, left);
                    STORE(1, out + 16, right);
                    out += 16 * stride;
                    xs = v[16 * count];
                    STORE(2, out, left);
                    STORE(3, out + 16, right);
                }
            }
        }
    }
    return 1;
}

// Transpose a 16-row slab in ZA. Place the four horizontal reduction
// lanes in separate streams, then order the four vector accumulators
// within a stream by K. A dot sees the same operands in the same order
// as the 16-lane NEON reference, including its final pairwise reduction.
static inline __attribute__((always_inline)) void pack16(const float *src, float *dst,
                                                         size_t k) __arm_streaming __arm_inout("za") {
    svbool_t p = svptrue_b32();
    for (size_t j = 0; j < k; j += 16) {
        for (unsigned i = 0; i < 16; ++i)
            svld1_hor_za32(0, i, p, src + i * k + j);
        for (unsigned lane = 0; lane < 4; ++lane)
            for (unsigned v = 0; v < 4; ++v)
                svst1_ver_za32(0, v * 4 + lane, p, dst + (lane * k / 4 + j / 4 + v) * 16);
    }
}

#define OUTER(v) svmopa_za32_f32_m(v, p, p, svld1_f32(p, a + v * 16), svld1_f32(p, b + v * 16))
#define READ(v) svread_hor_za32_f32_m(svdup_f32(0), p, v, i)
__arm_locally_streaming __arm_new("za") int oxe_sme_router(const float *x, const float *w, float *y,
                                                           size_t stride, size_t m, size_t n, size_t k,
                                                           float *work) {
    if (svcntw() != 16)
        return 0;
    svbool_t p = svptrue_b32();
    float *px = work + n * k;
    float *pairs = px + 16 * k;
    for (size_t r = 0; r < n; r += 16)
        pack16(w + r * k, work + r * k, k);
    for (size_t t = 0; t < m; t += 16) {
        pack16(x + t * k, px, k);
        for (size_t r = 0; r < n; r += 16) {
            const float *a = px, *b = work + r * k;
            for (unsigned lane = 0; lane < 4; ++lane) {
                svzero_za();
                for (size_t j = 0; j < k; j += 16, a += 64, b += 64) {
                    OUTER(0);
                    OUTER(1);
                    OUTER(2);
                    OUTER(3);
                }
                for (unsigned i = 0; i < 16; ++i) {
                    svfloat32_t sum = svadd_f32_x(p, svadd_f32_x(p, READ(0), READ(2)),
                                                  svadd_f32_x(p, READ(1), READ(3)));
                    float *tmp = pairs + 16 * i;
                    if (lane & 1)
                        sum = svadd_f32_x(p, svld1_f32(p, tmp), sum);
                    if (lane == 3) {
                        float *dest = y + (t + i) * stride + r;
                        svst1_f32(p, dest, svadd_f32_x(p, svld1_f32(p, tmp + 256), sum));
                    } else {
                        svst1_f32(p, tmp + (lane == 1 ? 256 : 0), sum);
                    }
                }
            }
        }
    }
    return 1;
}
