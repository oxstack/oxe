#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace mtp_screen {
// Four planes of 16 values, with signed levels {-3,-1,1,3}.
// Quantize each query block once. Integer block dots are exact.
struct Block {
    uint8_t bits[16];
    // Spend the low half of the FP32 scale on a third bit for lanes 0..15.
    uint16_t residual;
    uint16_t bf16;

    float scale() const {
        uint32_t raw = uint32_t(bf16) << 16;
        float v;
        std::memcpy(&v, &raw, sizeof(v));
        return v;
    }
};
static_assert(sizeof(Block) == 20);
struct Query {
    int8_t x[64];
    float scale;
    int bias, first_sum;
};

// Six butterfly stages. H/8 is orthogonal, so rotate both sides of the dot.
inline void rotate(const float *src, float *v, bool signs = true) {
    // The sign at index 8*a+b is (-1)^popcount(a&b). This Walsh sign
    // pattern has a flat transform, so even a constant input spreads evenly.
    constexpr uint64_t negative = 0x963c5af066ccaa00ULL;
    for (int i = 0; i < 64; ++i)
        v[i] = signs && ((negative >> i) & 1) ? -src[i] : src[i];
    for (int step = 1; step < 64; step *= 2) {
        for (int i = 0; i < 64; i += 2 * step) {
            for (int j = i; j < i + step; ++j) {
                float a = v[j], b = v[j + step];
                v[j] = a + b;
                v[j + step] = a - b;
            }
        }
    }
    for (int i = 0; i < 64; ++i)
        v[i] *= 0.125f;
}

inline int code(float w, float scale) {
    return w < 0 ? (w < -2 * scale ? 0 : 1) : (w > 2 * scale ? 3 : 2);
}

inline Block pack(const float *src) {
    float w[64];
    rotate(src, w);
    float energy = 0;
    for (float v : w)
        energy += v * v;
    // Integer-ratio Gaussian Lloyd-Max approximation, then fit the shared
    // scale to the assigned levels by least squares. Only done at load.
    float scale = 0.498f * std::sqrt(energy / 64);
    for (int pass = 0; pass < 2; ++pass) {
        float xy = 0, yy = 0;
        for (int i = 0; i < 64; ++i) {
            float level = 2 * code(w[i], scale) - 3;
            if (i < 16)
                level += w[i] > level * scale ? 0.5f : -0.5f;
            xy += w[i] * level;
            yy += level * level;
        }
        scale = xy / yy;
    }
    Block b{};
    uint32_t raw;
    std::memcpy(&raw, &scale, sizeof(raw));
    b.bf16 = (raw + 0x8000u) >> 16;
    scale = b.scale();
    for (int i = 0; i < 64; ++i) {
        int c = code(w[i], scale);
        b.bits[i % 16] |= c << (2 * (i / 16));
        if (i < 16 && w[i] > (2 * c - 3) * scale)
            b.residual |= 1u << i;
    }
    return b;
}

inline Query prepare(const float *src, bool rotated = true, bool signs = true) {
    float v[64];
    if (rotated)
        rotate(src, v, signs);
    const float *x = rotated ? v : src;
    Query q{};
    float peak = 0;
    for (int i = 0; i < 64; ++i)
        peak = std::max(peak, std::abs(x[i]));
    q.scale = peak / 127;
    if (q.scale > 0 && std::isfinite(q.scale)) {
        for (int i = 0; i < 64; ++i)
            q.x[i] = std::isfinite(x[i]) ? (int8_t)std::clamp(std::round(x[i] / q.scale), -127.f, 127.f) : 0;
    }
    for (int8_t z : q.x)
        q.bias += 3 * z;
    for (int i = 0; i < 16; ++i)
        q.first_sum += q.x[i];
    return q;
}

// In half-scale units the first plane has levels -7,-5,...,7.
// The other planes use -6,-2,2,6. Maximum absolute dot is 50800.
template <bool refined = false>
inline int scalar2(const uint8_t *codes, const Query &q, uint16_t residual = 0) {
    int s = 0;
    for (int i = 0; i < 64; ++i)
        s += (2 * ((codes[i % 16] >> (2 * (i / 16))) & 3) - 3) * q.x[i];
    if constexpr (refined) {
        s *= 2;
        for (int i = 0; i < 16; ++i)
            s += ((residual >> i) & 1 ? 1 : -1) * q.x[i];
    }
    return s;
}

template <bool refined = false>
inline int dot2(const uint8_t *codes, const Query &q, uint16_t residual = 0) {
#if defined(__AVX2__) || defined(__aarch64__)
    static constexpr uint8_t mask[] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
#endif
#if defined(__AVX2__)
    __m128i p = _mm_loadu_si128((const __m128i *)codes);
    __m256i bits = _mm256_set_m128i(_mm_srli_epi16(p, 2), p);
    __m256i sum = _mm256_setzero_si256();
    for (int j = 0; j < 2; ++j) {
        // Codes are unsigned. Subtract the zero point once per dot.
        __m256i w = _mm256_and_si256(bits, _mm256_set1_epi8(3));
        __m256i x = _mm256_loadu_si256((const __m256i *)(q.x + 32 * j));
        sum = _mm256_add_epi16(sum, _mm256_maddubs_epi16(w, x));
        bits = _mm256_srli_epi16(bits, 4);
    }
    __m128i s = _mm_add_epi16(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
    if constexpr (refined) {
        // Expand the extra bits, then merge before horizontal reduction.
        __m128i bytes = _mm_shuffle_epi8(_mm_cvtsi32_si128(residual), _mm_set_epi64x(0x0101010101010101LL, 0));
        __m128i masks = _mm_loadu_si128((const __m128i *)mask);
        __m128i pos = _mm_cmpeq_epi8(_mm_and_si128(bytes, masks), masks);
        __m128i extra = _mm_maddubs_epi16(_mm_and_si128(pos, _mm_set1_epi8(1)), _mm_loadu_si128((const __m128i *)q.x));
        s = _mm_add_epi16(_mm_add_epi16(s, s), extra);
    }
    s = _mm_madd_epi16(s, _mm_set1_epi16(1));
    s = _mm_hadd_epi32(s, s);
    return 2 * _mm_cvtsi128_si32(_mm_hadd_epi32(s, s)) - (refined ? 2 * q.bias + q.first_sum : q.bias);
#elif defined(__aarch64__)
    uint8x16_t p = vld1q_u8(codes);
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
    if constexpr (refined) {
        uint8x16_t bytes = vcombine_u8(vdup_n_u8(residual), vdup_n_u8(residual >> 8));
        uint8x16_t pos = vtstq_u8(bytes, vld1q_u8(mask));
        int8x16_t x = vld1q_s8(q.x);
        return 2 * vaddvq_s32(s) + vaddlvq_s8(vbslq_s8(pos, x, vnegq_s8(x)));
    }
    return vaddvq_s32(s);
#else
    return scalar2<refined>(codes, q, residual);
#endif
}

inline int scalar(const Block &b, const Query &q) {
    return scalar2<true>(b.bits, q, b.residual);
}

inline int dot(const Block &b, const Query &q) {
    return dot2<true>(b.bits, q, b.residual);
}

#ifdef FG_MTP_SCREEN_ASM
static_assert(offsetof(Block, residual) == 16 && offsetof(Block, bf16) == 18);
static_assert(sizeof(Query) == 76 && offsetof(Query, scale) == 64 &&
              offsetof(Query, bias) == 68 && offsetof(Query, first_sum) == 72);
extern "C" void fg_mtp_screen4(const Block *, const Query *, int, int, float *);
#endif

inline void score_prepared(const Block *rows, const Query *q, int blocks, int first, int end, float *y) {
#ifdef FG_MTP_SCREEN_ASM
    if (blocks > 0 && end - first >= 4) {
        const int count = (end - first) & ~3;
        fg_mtp_screen4(rows + size_t(first) * blocks, q, blocks, count, y + first);
        first += count;
    }
#endif
    for (int r = first; r < end; ++r) {
        float s = 0;
        for (int i = 0; i < blocks; ++i) {
            const auto &b = rows[r * blocks + i];
            s += dot(b, q[i]) * (q[i].scale * 0.5f * b.scale());
        }
        y[r] = s;
    }
}

inline void score(const Block *rows, const float *x, int blocks, int first, int end, float *y) {
    Query q[32];
    for (int i = 0; i < blocks; ++i)
        q[i] = prepare(x + 64 * i);
    score_prepared(rows, q, blocks, first, end, y);
}

struct alignas(64) Top {
    int ids[128], count;

    void select(const float *scores, int first, int end, int k) {
        count = 0;
        // Scan ascending IDs. Insert after equal scores, including at the cutoff.
        for (int i = first; i < end; ++i) {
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
    }
};

// Per draft context. Each parallel phase finishes before ggml starts the next.
struct ShortBatch {
    static constexpr int workers = 32;
    Query queries[3][32];
    Top local[3][workers], best[3];

    template<class Wait>
    void scan(const Block *rows, const float *x, int blocks, int n, int batch,
              int ith, int nth, float *scores, Wait wait) {
        for (int j = ith; j < batch * blocks; j += nth)
            queries[j / blocks][j % blocks] = prepare(x + 64*j);
        wait();
        for (int i = 0; i < batch; ++i)
            score_prepared(rows, queries[i], blocks, n*ith/nth, n*(ith+1)/nth, scores+i*n);
    }

    void merge(const float *scores, int i, int nth, int k) {
        int pos[workers]{};
        auto &out = best[i];
        out.count = 0;
        while (out.count < k) {
            int winner = -1, id = -1;
            for (int t = 0; t < nth; ++t) {
                const auto &list = local[i][t];
                if (pos[t] == list.count) continue;
                int r = list.ids[pos[t]];
                // Earlier shards have smaller IDs, so keep the first tie.
                if (winner < 0 || scores[r] > scores[id]) {
                    winner = t;
                    id = r;
                }
            }
            if (winner < 0) break;
            out.ids[out.count++] = id;
            ++pos[winner];
        }
    }

    template<class Wait>
    void select(const float *scores, float *logits, int n, int batch, int k, int ith, int nth, Wait wait) {
        for (int i = 0; i < batch; ++i) {
            int first = n*ith/nth, end = n*(ith+1)/nth;
            local[i][ith].select(scores+i*n, first, end, k);
            std::fill(logits+i*n+first, logits+i*n+end, -INFINITY);
        }
        wait();
        for (int i = ith; i < batch; i += nth)
            merge(scores+i*n, i, nth, k);
        wait();
    }
};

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
