// Four 16x16 ZA tiles. ACLE owns streaming entry, ZA preservation and exit.
// The packed SMMLA layout has eight consecutive bytes per vector. Unzip
// 32-bit halves to form two consecutive four-byte SMOPA operands.
#include <arm_sme.h>
#include <stddef.h>

extern void oxe_m4_i8(const int8_t *, const int8_t *, size_t, size_t) __arm_streaming __arm_out("za");
extern void oxe_m4_router_lane(const float *, const float *, size_t) __arm_streaming __arm_out("za");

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
    svbool_t p = svptrue_b32(), halfp = svwhilelt_b32_u64(0, 8);
    for (size_t t = 0; t < m; t += 32) {
        for (size_t r = 0; r < n; r += 32) {
            for (size_t c = 0; c < count; ++c) {
                oxe_m4_i8(x + t / 8 * group + c * chunk * 8, w + r / 8 * group + c * chunk * 8,
                          group, chunk / 8);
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
                oxe_m4_router_lane(a, b, k / 16);
                a += 4 * k;
                b += 4 * k;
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

// Each token group has a padded 4096-byte activation panel. The
// assembly writes exactly batch * 4 tiles of 16 by 16 partial sums.
extern int oxe_m4_blocks(const int8_t *, const int8_t *, int32_t *, size_t, size_t)
    __arm_streaming __arm_out("za");
__arm_locally_streaming __arm_new("za") int oxe_sme_blocks(
    const int8_t *x, const int8_t *w, int32_t *y, size_t words, size_t batch, size_t groups) {
    if (svcntw() != 16)
        return 0;
    for (size_t i = 0; i < groups; ++i)
        oxe_m4_blocks(x + i * 4096, w, y + i * batch * 1024, words, batch);
    return 1;
}
