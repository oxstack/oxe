#include <arm_neon.h>
#include "slab.inc"

extern "C" void REF(float *out, float *tmp, const float *in, const float *q,
                    const float *k, const float *v, float *y, float *delta,
                    float decay, float beta, float scale) {
    fg_gdn_slab4_step(out, out+128, out+256, out+384,
                      tmp, tmp+128, tmp+256, tmp+384,
                      in, in+128, in+256, in+384,
                      q, k, v, vdupq_n_f32(decay), beta, scale, 0, 128, y, delta);
}

extern "C" void WY(float *Delta, const float *values, const float *beta_c, const float *A_mat) {
    constexpr int64_t cl = 64, C_MAX = 64;
#include "wy.inc"
}

// Four widened pool keys by four query heads, in fg_w3_scores order.
extern "C" void SCORE(const float *keys, const float *query, float *out, float scale) {
    float32x4_t sums[4][4] = {};
    for (int col = 0; col < 128; col += 4)
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                sums[i][j] = vfmaq_f32(sums[i][j], vld1q_f32(keys + 128*i + col),
                                       vld1q_f32(query + 128*j + col));
    for (int i = 0; i < 4; ++i) {
        auto a = vpaddq_f32(sums[i][0], sums[i][1]);
        auto b = vpaddq_f32(sums[i][2], sums[i][3]);
        out[i] = vaddvq_f32(vmulq_n_f32(vmaxq_f32(vpaddq_f32(a,b), vdupq_n_f32(0)), scale));
    }
}
