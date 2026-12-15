// M1 implementation of the packed 2x8 by 8x2 integer tile. Keep the
// existing layout and float epilogue, including the order of all folds.
#pragma once
#ifndef __ASSEMBLER__
#include <arm_neon.h>
#if !defined(__ARM_FEATURE_DOTPROD) || defined(__ARM_FEATURE_MATMUL_INT8) || defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)
#error "expected the Apple M1 baseline"
#endif

static inline int32x4_t m1_mmla(int32x4_t acc, int8x16_t a, int8x16_t b) {
    const int32x4_t zero = vdupq_n_s32(0);
    const int32x4_t lo = vdotq_s32(zero, vcombine_s8(vget_low_s8(a), vget_low_s8(a)), b);
    const int32x4_t hi = vdotq_s32(zero, vcombine_s8(vget_high_s8(a), vget_high_s8(a)), b);
    return vaddq_s32(acc, vpaddq_s32(lo, hi));
}

static inline int32x4_t m1_usmmla(int32x4_t acc, uint8x16_t a, int8x16_t b) {
    // Recenter unsigned bytes at 128 and restore 128 * sum(b) per column.
    const int8x16_t centered = vreinterpretq_s8_u8(veorq_u8(a, vdupq_n_u8(128)));
    const int32x4_t sums = vdotq_s32(vdupq_n_s32(0), vdupq_n_s8(1), b);
    return vaddq_s32(m1_mmla(acc, centered, b), vshlq_n_s32(vpaddq_s32(sums, sums), 7));
}
#define vmmlaq_s32 m1_mmla
#define vusmmlaq_s32 m1_usmmla
#endif
