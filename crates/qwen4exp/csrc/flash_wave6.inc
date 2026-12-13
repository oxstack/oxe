// Shared with the native graph parity harness. The graph exponential
// differs from ggml_v_expf and mode 1 requires the scalar libm result.
#ifdef FG_WAVE6
extern "C" void oxe_w6_qwen_online(const ggml_fp16_t *, float *, int64_t, float, float);
extern "C" void oxe_w6_qwen_soft8(const float *, const float *, float *, float *, int64_t);
#endif
static inline void attn_online_step(float s, const ggml_fp16_t * vd, float * vf, float * acc, int64_t DV, float & M, float & S) {
    const float Mold = M;
    float ms = 1.0f, vs = 1.0f;
    if (s > M) {
        M = s;
        ms = expf(Mold - M);
    } else {
        vs = expf(s - M);
    }
#if defined(FG_WAVE6) && !defined(__clang__)
    // FMLA matches the original update only with contraction enabled.
    // Probe once so a custom -ffp-contract=off keeps the reference loop.
    static const bool contracts = [] {
        volatile float input = 0x1.000002p0f;
        float x = input;
        return x*x - 0x1.000004p0f != 0.0f;
    }();
    if (contracts && (DV == 128 || DV == 256)) {
        oxe_w6_qwen_online(vd, acc, DV, ms, vs);
    } else
#endif
    {
        ggml_fp16_to_fp32_row(vd, vf, DV);
        if (ms != 1.0f) for (int64_t i = 0; i < DV; ++i) acc[i] *= ms;
        for (int64_t i = 0; i < DV; ++i) acc[i] += vf[i] * vs;
    }
    S = S * ms + vs;
}
#if defined(__ARM_NEON)
// 4-wide NEON vectorized exp(x) via Cody-Waite range reduction and degree-5 minimax polynomial (< 3e-7 rel error).
static inline float32x4_t fg_neon_exp_f32x4(float32x4_t x) {
    const float32x4_t one = vdupq_n_f32(1.0f);
    float32x4_t z = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-88.0f)), vdupq_n_f32(88.0f));
    const float32x4_t log2e  = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693145751953125f);
    const float32x4_t ln2_lo = vdupq_n_f32(1.428606765330187e-6f);
    float32x4_t n = vrndnq_f32(vmulq_f32(z, log2e));
    float32x4_t r = vfmsq_f32(vfmsq_f32(z, n, ln2_hi), n, ln2_lo);
    float32x4_t p = vdupq_n_f32(1.0f / 120.0f);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f),  p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f),         p, r);
    p = vfmaq_f32(one,                       p, r);
    p = vfmaq_f32(one,                       p, r);
    int32x4_t ni = vcvtq_s32_f32(n);
    float32x4_t pow2n = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(ni, vdupq_n_s32(127)), 23));
    return vmulq_f32(p, pow2n);
}
#endif

#if defined(__ARM_NEON)
static inline void fg_soft8(float *sco, const float *M, int64_t nc, float *out_M, float *out_S, float *sco_t) {
#ifdef FG_WAVE6
    if (nc == 32 || nc == 128 || nc == 256) {
        for (int q = 0; q < 8; ++q) out_M[q] = M[q];
        oxe_w6_qwen_soft8(sco, M, out_S, sco_t, nc);
        return;
    }
#endif
    for (int q = 0; q < 8; ++q) {
        float * sq = sco + q * nc;
        const float mq = M[q];
        const float32x4_t vmq = vdupq_n_f32(mq);
        float32x4_t vsum = vdupq_n_f32(0.0f);
        int64_t j = 0;
        for (; j + 4 <= nc; j += 4) {
            const float32x4_t w = fg_neon_exp_f32x4(vsubq_f32(vld1q_f32(sq + j), vmq));
            vst1q_f32(sq + j, w);
            vsum = vaddq_f32(vsum, w);
        }
        float S = vaddvq_f32(vsum);
        for (; j < nc; ++j) {
            const float w = expf(sq[j] - mq);
            sq[j] = w;
            S += w;
        }
        out_M[q] = mq;
        out_S[q] = S;
    }
    // PV consumes eight adjacent head weights per position.
    for (int64_t j = 0; j < nc; ++j) {
        float * st = sco_t + j * 8;
        for (int q = 0; q < 8; ++q) st[q] = sco[q * nc + j];
    }
}
#endif
