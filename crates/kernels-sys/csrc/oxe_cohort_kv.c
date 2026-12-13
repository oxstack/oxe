// Eight strided query rows, one key. Also used with probability rows and V^T.
// Preserve oxe_dot_f16_tile's 32 independent half chains per dot. Process
// stripes 0+2 then 1+3 so only 16 vector accumulators are live in the loop.
#include <arm_neon.h>
#include <stdint.h>

void oxe_cohort_dot8_strided(const uint16_t *x, const uint16_t *y, int n, int64_t stride, float *out) {
    float16x8_t even[8];
    for (int stripe = 0; stripe <= 8; stripe += 8) {
        float16x8_t a[8] = {0}, b[8] = {0};
        for (int i = stripe; i < n; i += 32) {
            float16x8_t u = vreinterpretq_f16_u16(vld1q_u16(x + i));
            float16x8_t v = vreinterpretq_f16_u16(vld1q_u16(x + i + 16));
            #pragma GCC unroll 8
            for (int j = 0; j < 8; ++j) {
                const uint16_t *q = y + j*stride + i;
                a[j] = vfmaq_f16(a[j], u, vreinterpretq_f16_u16(vld1q_u16(q)));
                b[j] = vfmaq_f16(b[j], v, vreinterpretq_f16_u16(vld1q_u16(q + 16)));
            }
        }
        for (int j = 0; j < 8; ++j) {
            float16x8_t t = vaddq_f16(a[j], b[j]);
            if (!stripe) {
                even[j] = t;
            } else {
                t = vaddq_f16(even[j], t);
                out[j] = vaddvq_f32(vaddq_f32(vcvt_f32_f16(vget_low_f16(t)),
                                               vcvt_f32_f16(vget_high_f16(t))));
            }
        }
    }
}

void oxe_cohort_dot8(const uint16_t *x, const uint16_t *y, int n, float *out) {
    oxe_cohort_dot8_strided(x, y, n, n, out);
}
