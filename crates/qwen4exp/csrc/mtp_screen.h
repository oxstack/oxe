#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace mtp_screen {
// Four planes of 16 values, with signed levels {-3,-1,1,3}.
// Quantize the query once per worker. Integer block dots are exact.
struct Block {
    uint8_t bits[16];
    float scale;
};
static_assert(sizeof(Block) == 20);
struct Query {
    int8_t x[64];
    float scale;
};

inline Block pack(const float *w) {
    Block b{};
    for (int i = 0; i < 64; ++i)
        b.scale += std::abs(w[i]);
    // For a Gaussian block, mean absolute weight is about 0.8 sigma.
    // Map the inner levels to roughly half a standard deviation.
    b.scale *= 0.62f / 64;
    for (int i = 0; i < 64; ++i) {
        int code = w[i] < 0 ? (w[i] < -2 * b.scale ? 0 : 1) : (w[i] > 2 * b.scale ? 3 : 2);
        b.bits[i % 16] |= code << (2 * (i / 16));
    }
    return b;
}

inline Query prepare(const float *x) {
    Query q{};
    float peak = 0;
    for (int i = 0; i < 64; ++i)
        peak = std::max(peak, std::abs(x[i]));
    q.scale = peak / 127;
    if (q.scale > 0 && std::isfinite(q.scale)) {
        for (int i = 0; i < 64; ++i)
            q.x[i] = std::isfinite(x[i]) ? (int8_t)std::clamp(std::round(x[i] / q.scale), -127.f, 127.f) : 0;
    }
    return q;
}

inline int scalar(const Block &b, const Query &q) {
    int s = 0;
    for (int i = 0; i < 64; ++i)
        s += (2 * ((b.bits[i % 16] >> (2 * (i / 16))) & 3) - 3) * q.x[i];
    return s;
}

inline int dot(const Block &b, const Query &q) {
#if defined(__AVX2__)
    __m128i p = _mm_loadu_si128((const __m128i *)b.bits);
    __m256i bits = _mm256_set_m128i(_mm_srli_epi16(p, 2), p);
    __m256i sum = _mm256_setzero_si256();
    for (int j = 0; j < 2; ++j) {
        __m256i w = _mm256_sub_epi8(_mm256_and_si256(_mm256_slli_epi16(bits, 1), _mm256_set1_epi8(6)),
                                    _mm256_set1_epi8(3));
        __m256i x = _mm256_loadu_si256((const __m256i *)(q.x + 32 * j));
        sum = _mm256_add_epi16(sum, _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(x, w)));
        bits = _mm256_srli_epi16(bits, 4);
    }
    __m128i s = _mm_add_epi16(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
    s = _mm_madd_epi16(s, _mm_set1_epi16(1));
    s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(_mm_hadd_epi32(s, s));
#elif defined(__aarch64__)
    uint8x16_t p = vld1q_u8(b.bits);
    int32x4_t s = vdupq_n_s32(0);
    for (int j = 0; j < 4; ++j) {
        int8x16_t w = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshlq_n_u8(p, 1), vdupq_n_u8(6))), vdupq_n_s8(3));
        int8x16_t x = vld1q_s8(q.x + 16 * j);
#ifdef __ARM_FEATURE_DOTPROD
        s = vdotq_s32(s, w, x);
#else
        s = vpadalq_s16(s, vmull_s8(vget_low_s8(w), vget_low_s8(x)));
        s = vpadalq_s16(s, vmull_high_s8(w, x));
#endif
        p = vshrq_n_u8(p, 2);
    }
    return vaddvq_s32(s);
#else
    return scalar(b, q);
#endif
}

inline void score(const Block *rows, const float *x, int blocks, int first, int end, float *y) {
    Query q[32];
    for (int i = 0; i < blocks; ++i)
        q[i] = prepare(x + 64 * i);
    for (int r = first; r < end; ++r) {
        float s = 0;
        for (int i = 0; i < blocks; ++i) {
            const auto &b = rows[r * blocks + i];
            s += dot(b, q[i]) * (q[i].scale * b.scale);
        }
        y[r] = s;
    }
}

// Stable row order for ties. No heap storage even at maximum K.
template <class Exact> inline void rescore(const float *scores, int n, int k, float *logits, Exact exact) {
    int ids[128], count = 0;
    std::fill_n(logits, n, -INFINITY);
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(scores[i]) || (count == k && scores[i] <= scores[ids[k - 1]]))
            continue;
        int j = std::min(count, k - 1);
        while (j && scores[ids[j - 1]] < scores[i]) {
            ids[j] = ids[j - 1];
            --j;
        }
        ids[j] = i;
        count = std::min(k, count + 1);
    }
    for (int j = 0; j < count; ++j)
        logits[ids[j]] = exact(ids[j]);
}
} // namespace mtp_screen
