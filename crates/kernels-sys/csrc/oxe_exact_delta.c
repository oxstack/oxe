// One signed weight byte per element, group-major [group][row][32].
// Input is packed ggml Q8_K or Q8_0. Scales and sums are deliberately skipped.
#include <stddef.h>
#include <stdint.h>
#if defined(__ARM_FEATURE_DOTPROD)
#include <arm_neon.h>
#endif

static inline int32_t full(const int8_t *w, const int8_t *x) {
#if defined(__ARM_FEATURE_DOTPROD)
    int32x4_t a = vdotq_s32(vdupq_n_s32(0), vld1q_s8(w), vld1q_s8(x));
    return vaddvq_s32(vdotq_s32(a, vld1q_s8(w+16), vld1q_s8(x+16)));
#else
    int32_t sum = 0;
    for (int i = 0; i < 32; ++i) sum += w[i] * x[i];
    return sum;
#endif
}

// old == NULL forces the full baseline. stats: nnz, touched, sparse, full.
void oxe_exact_delta(const int8_t *w, size_t rows, size_t groups, int q8k,
                     const int8_t *old, const int8_t *next, size_t threshold,
                     int32_t *partial, size_t *stats) {
    for (int i = 0; i < 4; ++i) stats[i] = 0;
    for (size_t g = 0; g < groups; ++g, w += rows*32, partial += rows) {
        const size_t off = q8k ? (g/8)*292 + 4 + (g%8)*32 : g*34 + 2;
        const int8_t *x = next + off;
        if (old) {
            uint8_t index[32];
            int16_t delta[32];
            size_t count = 0;
            for (int i = 0; i < 32; ++i) {
                int diff = x[i] - old[off+i];
                if (diff) {
                    index[count] = i;
                    delta[count++] = diff;
                }
            }
            if (!count) continue;
            stats[0] += count;
            stats[1]++;
            if (count <= threshold) {
                stats[2]++;
                for (size_t r = 0; r < rows; ++r) {
                    int32_t a = partial[r];
                    for (size_t j = 0; j < count; ++j)
                        a += w[r*32 + index[j]] * delta[j];
                    partial[r] = a;
                }
                continue;
            }
        }
        stats[3]++;
        for (size_t r = 0; r < rows; ++r) partial[r] = full(w + r*32, x);
    }
}
