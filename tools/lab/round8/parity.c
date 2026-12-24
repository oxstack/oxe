// Build with -ffp-contract=off. Compare object representations, including signed zero.
#include <assert.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

void nemo_gdp_wy_solve64(const float *, const float *, float *, size_t);
void nemo_reflect64(float *, const float *, const float *, const float *, float *, size_t);
struct block {
    int8_t q[32];
    float scale;
};
int nemo_quant32(const float *, struct block *);
void i8g_dot8x8(const int8_t *, const int8_t *, size_t, int32_t *);
void i8g_tile8x8(const int8_t *, const int8_t *, size_t, size_t, const float *, const float *, float *,
                 ptrdiff_t, int, int);
void i8g_sub8x8(const int8_t *, const int8_t *, size_t, size_t, const float *, const float *, float *,
                ptrdiff_t, int, int, const int16_t *, size_t);

static uint32_t seed = 317;
static uint32_t next(void) {
    seed = seed * 1664525u + 1013904223u;
    return seed;
}
static float sample(void) { return ((int)(next() % 65536) - 32768) / 37791.f; }

static void graph(void) {
    static float a[64 * 64], rhs[256 * 64], ref[256 * 64], out[256 * 64];
    float key[256], diff[64], query[256], sum[64], projection[64];
    for (int i = 0; i < 64 * 64; ++i)
        a[i] = sample() / 8;
    for (int i = 0; i < 256 * 64; ++i)
        rhs[i] = sample();
    for (int i = 0; i < 256; ++i)
        key[i] = sample(), query[i] = sample();
    for (int i = 0; i < 64; ++i)
        diff[i] = sample();
    for (int m = 1; m <= 64; ++m) {
        size_t bytes = m * 64 * sizeof(float);
        memcpy(ref, rhs, bytes);
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < i; ++j)
                for (int k = 0; k < 64; ++k)
                    ref[i * 64 + k] = fmaf(-a[i * m + j], ref[j * 64 + k], ref[i * 64 + k]);
        nemo_gdp_wy_solve64(a, rhs, out, m);
        assert(!memcmp(ref, out, bytes));
        memcpy(out, rhs, bytes);
        nemo_gdp_wy_solve64(a, out, out, m);
        assert(!memcmp(ref, out, bytes));
    }
    for (int m = 1; m <= 256; ++m) {
        size_t bytes = m * 64 * sizeof(float);
        memcpy(out, rhs, bytes);
        for (int k = 0; k < 64; ++k)
            sum[k] = -0.f;
        for (int i = 0; i < m; ++i)
            for (int k = 0; k < 64; ++k) {
                ref[i * 64 + k] = rhs[i * 64 + k] + diff[k] * key[i];
                sum[k] += ref[i * 64 + k] * query[i];
            }
        nemo_reflect64(out, key, diff, query, projection, m);
        assert(!memcmp(ref, out, bytes) && !memcmp(sum, projection, sizeof(sum)));
    }
}

static void quant(void) {
    for (int i = 0; i < 65536; ++i) {
        float x[32], peak = 0;
        for (int j = 0; j < 32; ++j) {
            x[j] = i ? ldexpf(sample(), i % 277 - 149) : -0.f;
            peak = fmaxf(peak, fabsf(x[j]));
        }
        struct block got, ref;
        ref.scale = peak / 127.f;
        float inv = ref.scale ? 1.f / ref.scale : 0;
        for (int j = 0; j < 32; ++j)
            ref.q[j] = nearbyintf(isfinite(inv) ? x[j] * inv : (x[j] / peak) * 127.f);
        assert(nemo_quant32(x, &got) && !memcmp(&ref, &got, sizeof(ref)));
    }
}

typedef void tile(const int8_t *, const uint16_t *, const struct block **, size_t, float *);
extern tile nemo_q8_1, nemo_q8_2, nemo_q8_4, nemo_q8_5, nemo_q8_6, nemo_q8_7, nemo_q8_8;

// Unit integer dots expose the reconstructed scale without overflow.
// Check both signs of every finite BF16 peak and both infinities.
static void peaks(void) {
    tile *tiles[] = {nemo_q8_1, nemo_q8_2, NULL, nemo_q8_4, nemo_q8_5, nemo_q8_6, nemo_q8_7, nemo_q8_8};
    struct block one = {{1}, 1.f};
    const struct block *x[8];
    for (int j = 0; j < 8; ++j)
        x[j] = &one;
    int8_t codes[128];
    memset(codes, 1, sizeof(codes));
    for (int sign = 0; sign < 2; ++sign)
        for (int i = 0; i <= 0x7f80; ++i) {
            uint16_t peak = (sign << 15) | i;
            uint16_t full[4] = {peak, peak, peak, peak};
            uint32_t bits = (uint32_t)peak << 16;
            float value, out[32];
            memcpy(&value, &bits, sizeof(bits));
            float want = 0.f + value / 127.f;
            for (int m = 1; m <= 8; ++m) {
                if (m == 3)
                    continue;
                tiles[m - 1](codes, full, x, 1, out);
                for (int j = 0; j < m * 4; ++j)
                    assert(!memcmp(&out[j], &want, sizeof(want)));
            }
        }
}

extern tile nemo_q5_1;

// Multi-block calls must preserve the high-bit masks across consecutive dots.
static void q5(void) {
    int8_t packed[88 * 32];
    struct block x[32];
    const struct block *input = x;
    float ref[4] = {0}, got[4];
    for (int b = 0; b < 32; ++b) {
        uint8_t *p = (uint8_t *)(packed + b * 88);
        uint16_t scale[4] = {0x3c00, 0x3800, 0x3400, 0x3000};
        memcpy(p, scale, sizeof(scale));
        for (int i = 8; i < 88; ++i)
            p[i] = next() >> 24;
        x[b].scale = sample();
        for (int i = 0; i < 32; ++i)
            x[b].q[i] = next() >> 24;
        for (int r = 0; r < 4; ++r) {
            int dot = 0;
            for (int i = 0; i < 32; ++i) {
                int lane = 4 * r + i % 4, group = i / 4;
                int code = (p[24 + 16 * (group % 4) + lane] >> (4 * (group / 4))) & 15;
                dot += (code - 16 * ((p[8 + lane] >> group) & 1)) * x[b].q[i];
            }
            ref[r] += dot * (x[b].scale / (1 << r));
        }
        nemo_q5_1(packed, NULL, &input, b + 1, got);
        assert(!memcmp(ref, got, sizeof(ref)));
    }
}

static void gemm(void) {
    enum { chunks = 5, steps = 8, stride = 13 };
    int8_t x[chunks * steps * 64], w[sizeof(x)];
    int16_t sub[chunks * steps * 8];
    float sx[chunks * 8], sw[chunks * 8], ref[8 * stride], got[8 * stride];
    int32_t dot[64];
    for (size_t i = 0; i < sizeof(x); ++i)
        x[i] = next() >> 24, w[i] = next() >> 24;
    for (int i = 0; i < chunks * steps * 8; ++i)
        sub[i] = (int)(next() % 255) - 127;
    for (int i = 0; i < chunks * 8; ++i)
        sx[i] = sample(), sw[i] = sample();
    i8g_dot8x8(x, w, chunks * steps, dot);
    for (int width = 0; width <= steps; width = width ? width * 2 : 1)
        for (int mode = 0; mode <= 2; ++mode)
            for (int acc = 0; acc <= 1; ++acc) {
                for (int i = 0; i < 8 * stride; ++i)
                    ref[i] = got[i] = sample();
                for (int t = 0; t < 8; ++t)
                    for (int r = 0; r < 8; ++r) {
                        int total = 0;
                        float v = acc ? ref[t * stride + r] : 0;
                        for (int c = 0; c < chunks; ++c) {
                            int sum = 0;
                            for (int j = c * steps; j < (c + 1) * steps; ++j)
                                for (int k = 0; k < 8; ++k)
                                    sum += x[j * 64 + t * 8 + k] * w[j * 64 + r * 8 + k] *
                                           (width ? sub[j / width * 8 + r] : 1);
                            total += sum;
                            float a = sx[c * 8 + t], b = sw[c * 8 + r];
                            if (mode == 1)
                                v = fmaf(sum, a * b, v);
                            else
                                v += mode == 2 ? (sum * b) * a : sum * (a * b);
                        }
                        if (!width)
                            assert(total == dot[t * 8 + r]);
                        ref[t * stride + r] = v;
                    }
                if (width)
                    i8g_sub8x8(x, w, steps, chunks, sx, sw, got, stride, acc, mode, sub, width);
                else
                    i8g_tile8x8(x, w, steps, chunks, sx, sw, got, stride, acc, mode);
                assert(!memcmp(ref, got, sizeof(ref)));
            }
}
typedef void scan(const void *, const void *, float *, int64_t, float);
extern scan fg_qsa_decode_f32, fg_qsa_decode_f16;

static float pair_sum(const float x[4]) { return (x[0] + x[1]) + (x[2] + x[3]); }

static void qsa(void) {
    static _Float16 keys[2048][128], half[4][128];
    float query[4][128], scores[2049];
    const float scale = 1.f / sqrtf(128.f);
    for (int h = 0; h < 4; ++h)
        for (int i = 0; i < 128; ++i)
            half[h][i] = query[h][i] = sample();
    for (int k = 0; k < 2048; ++k)
        for (int i = 0; i < 128; ++i)
            keys[k][i] = sample();
    for (int fp16 = 0; fp16 <= 1; ++fp16)
        for (int n = 4; n <= 2048; n *= 2) {
            scores[n] = -1.f;
            if (fp16)
                fg_qsa_decode_f16(keys, half, scores, n, scale);
            else
                fg_qsa_decode_f32(keys, query, scores, n, scale);
            assert(scores[n] == -1.f);
            for (int k = 0; k < n; ++k) {
                float heads[4];
                for (int h = 0; h < 4; ++h) {
                    float lanes[4] = {0};
                    for (int i = 0; i < 128; ++i) {
                        float x = fp16 ? half[h][i] : query[h][i];
                        lanes[i % 4] = fmaf(keys[k][i], x, lanes[i % 4]);
                    }
                    heads[h] = fmaxf(pair_sum(lanes), 0.f) * scale;
                }
                float want = pair_sum(heads);
                assert(!memcmp(scores + k, &want, sizeof(want)));
            }
        }
}

int main(void) {
    graph();
    quant();
    peaks();
    gemm();
    q5();
    qsa();
    puts("128 solves, 256 reflections, 65536 quant blocks, 65282 BF16 peaks x 7 widths, 1 integer and 30 "
         "scaled tiles, 32 Q5 prefixes, 20 QSA scans passed");
}
