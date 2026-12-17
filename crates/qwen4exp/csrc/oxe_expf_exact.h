#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cerrno>
#include <cfenv>

#if defined(__aarch64__) && defined(__linux__) && defined(__GLIBC__)
#include <arm_neon.h>
#endif

namespace oxe_exp {
#if defined(__aarch64__) && defined(__linux__) && defined(__GLIBC__)
// Match the AArch64 glibc expf evaluation, including intermediate roundings.
// Not a correctly rounded mathematical exp: replacing this by float(exp(x))
// changes results near midpoints. Table = bits(2^(i/32)) - (i << 47).
inline float64x2_t pair(float64x2_t x) {
    static constexpr uint64_t tab[] = {
        0x3ff0000000000000ULL, 0x3fefd9b0d3158574ULL, 0x3fefb5586cf9890fULL, 0x3fef9301d0125b51ULL,
        0x3fef72b83c7d517bULL, 0x3fef54873168b9aaULL, 0x3fef387a6e756238ULL, 0x3fef1e9df51fdee1ULL,
        0x3fef06fe0a31b715ULL, 0x3feef1a7373aa9cbULL, 0x3feedea64c123422ULL, 0x3feece086061892dULL,
        0x3feebfdad5362a27ULL, 0x3feeb42b569d4f82ULL, 0x3feeab07dd485429ULL, 0x3feea47eb03a5585ULL,
        0x3feea09e667f3bcdULL, 0x3fee9f75e8ec5f74ULL, 0x3feea11473eb0187ULL, 0x3feea589994cce13ULL,
        0x3feeace5422aa0dbULL, 0x3feeb737b0cdc5e5ULL, 0x3feec49182a3f090ULL, 0x3feed503b23e255dULL,
        0x3feee89f995ad3adULL, 0x3feeff76f2fb5e47ULL, 0x3fef199bdd85529cULL, 0x3fef3720dcef9069ULL,
        0x3fef5818dcfba487ULL, 0x3fef7c97337b9b5fULL, 0x3fefa4afa2a490daULL, 0x3fefd0765b6e4540ULL,
    };
    const auto z = vmulq_n_f64(x, 0x1.71547652b82fep+5);
    const auto k = vreinterpretq_u64_s64(vcvtaq_s64_f64(z));
    const auto r = vsubq_f64(z, vrndaq_f64(z));
    const uint64x2_t base = {tab[vgetq_lane_u64(k, 0) & 31], tab[vgetq_lane_u64(k, 1) & 31]};
    const auto scale = vreinterpretq_f64_u64(vaddq_u64(base, vshlq_n_u64(k, 47)));
    const auto a = vfmaq_n_f64(vdupq_n_f64(0x1.ebfce50fac4f3p-13), r, 0x1.c6af84b912394p-20);
    const auto b = vfmaq_n_f64(vdupq_n_f64(1), r, 0x1.62e42ff0c52d6p-6);
    return vmulq_f64(scale, vfmaq_f64(b, a, vmulq_f64(r, r)));
}

inline void neon(float *p, int64_t n) {
    for (; n >= 4; n -= 4, p += 4) {
        const auto x = vld1q_f32(p);
        // Preserve libm special cases (including NaN payloads) and avoid
        // out-of-range conversions. Positive inputs occur in the gate.
        if (vminvq_u32(vandq_u32(vcgeq_f32(x, vdupq_n_f32(-104)),
                                  vcleq_f32(x, vdupq_n_f32(80))))) {
            const auto lo = pair(vcvt_f64_f32(vget_low_f32(x)));
            const auto hi = pair(vcvt_high_f64_f32(x));
            vst1q_f32(p, vcvt_high_f32_f64(vcvt_f32_f64(lo), hi));
        } else {
            for (int i = 0; i < 4; ++i) p[i] = expf(p[i]);
        }
    }
    for (; n > 0; --n, ++p) *p = expf(*p);
}

inline bool compatible() {
    // FPCR is per-thread and can change after initialization.
    uint64_t fpcr;
    asm volatile("mrs %0, fpcr" : "=r"(fpcr));
    if (fpcr != 0) return false;
    static const bool ok = [] {
        // Midpoint-sensitive cases, signed zero and the subnormal tail.
        float x[] = {-0x1.497c66p-7f, -0x1.4b8c32p-7f, -0x1.7b7108p-3f, -0x1.9da93p+3f,
                     -0.f, -0x1p-25f, -87.33655f, -90.f, -103.f, -103.97208f, -103.97209f, 1.f};
        float ref[12];
        float (*volatile host)(float) = expf;
        const int saved = errno;
        fenv_t env;
        if (fegetenv(&env)) return false;
        for (int i = 0; i < 12; ++i) ref[i] = host(x[i]);
        neon(x, 12);
        const bool restored = fesetenv(&env) == 0;
        errno = saved;
        return restored && !std::memcmp(x, ref, sizeof(x));
    }();
    return ok;
}
#endif

inline void batch(float *p, int64_t n) {
#if defined(__aarch64__) && defined(__linux__) && defined(__GLIBC__)
    if (n >= 4 && compatible()) return neon(p, n);
#endif
    for (int64_t i = 0; i < n; ++i) p[i] = expf(p[i]);
}

inline float weights(float *p, int64_t n, float m) {
    for (int64_t i = 0; i < n; ++i) p[i] -= m;
    batch(p, n);
    float sum = 0;
    for (int64_t i = 0; i < n; ++i) sum += p[i];
    return sum;
}
} // namespace oxe_exp
