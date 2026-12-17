// Eight 256-element superblocks per row, in make_block_q5_Kx8 order.
// Borrow the existing packed head. No second mapping or per-vocab scratch.
#pragma once
#include "plane_head.inc"
#if defined(__aarch64__)
extern "C" void ggml_gemv_q5_K_8x8_q8_K(int, float *, size_t, const void *, const void *, int, int);
#endif

namespace plane_head {
constexpr size_t q5_panel = 8 * 176;

static float q5_bias(float acc, float scale, int bias) {
#if defined(__aarch64__)
    // Use the identical intrinsic as both the packed kernel and VL's
    // fused-min probe. Compilers differ in whether this contracts.
    return vgetq_lane_f32(vmlsq_f32(vdupq_n_f32(acc), vdupq_n_f32(scale), vdupq_n_f32(float(bias))), 0);
#else
    return step(acc, -bias, scale);
#endif
}

// A pair shares 32 low-nibble bytes. For an unknown nibble q in
// [0,15], q*x is bounded by min/max(0,15*x). Keep the actual high bit.
// The largest scaled integer dot is 32*31*128*63 < 2^23. The rounded
// FMA is monotone (reverse the endpoints for a negative multiplier).
// Subtracting the same exact integer bias preserves that ordering.
template <bool Bound>
static float q5_pair(const uint8_t *p, int r, const Activation &x, int pair, float acc) {
    const float d = multiplier(p[2 * r] | (p[2 * r + 1] << 8), x.d);
    const float dm = multiplier(p[16 + 2 * r] | (p[17 + 2 * r] << 8), x.d);
    int bias = 0;
    for (int h = 0; h < 2; ++h) {
        const int g = pair * 2 + h;
        const auto *s = p + 32 + g * 12 + r % 4;
        const int sc = r < 4 ? s[0] & 63 : (s[8] & 15) | ((s[0] >> 6) << 4);
        const int mn = r < 4 ? s[4] & 63 : (s[8] >> 4) | ((s[4] >> 6) << 4);
        bias += mn * (x.bsums[2 * g] + x.bsums[2 * g + 1]);
        int dot = 0;
        for (int j = 0; j < 32; ++j) {
            const int i = j / 8 * 64 + r * 8 + j % 8;
            const int a = x.qs[32 * g + j];
            const int hi = ((p[128 + i] >> g) & 1) * 16;
            const int lo = Bound ? ((a < 0) == (d < 0) ? 15 : 0) : (p[384 + pair * 256 + i] >> (4 * h)) & 15;
            dot += (hi + lo) * a;
        }
        acc = std::fma(d, float(sc * dot), acc);
    }
    return q5_bias(acc, dm, bias);
}

struct Q5Traffic {
    uint64_t skipped_blocks = 0;
    uint64_t skipped_tails = 0;
};

static bool select_q5(const uint8_t *packed, int rows, int begin, int end, Lane *lanes, int nl,
                      Q5Traffic &traffic) {
    if (!supported() || !packed || !lanes || nl < 1 || nl > 8 || rows > 248320 || begin < 0 || begin >= end ||
        end > rows || begin % 8 || end % 8)
        return false;
    for (int l = 0; l < nl; ++l) {
        auto &lane = lanes[l];
        if (!lane.x || !lane.best || lane.count < 0 || (lane.count && !lane.requested))
            return false;
        for (int i = 0; i < lane.count; ++i)
            if (lane.requested[i].id < begin || lane.requested[i].id >= end)
                return false;
        // Even with maximum finite half scales the absolute sum of all
        // contributions stays below 2^110. Never prune a hidden overflow.
        for (int b = 0; b < 8; ++b)
            if (!(std::abs(lane.x[b].d) <= 0x1p60f))
                return false;
        std::fill_n(lane.best, 2, Hit{-INFINITY, INT32_MAX});
        for (int base = begin; base < end; base += 8) {
            const auto *panel = packed + size_t(base) * q5_panel;
            float prefix[8] = {};
#if defined(__aarch64__)
            ggml_gemv_q5_K_8x8_q8_K(7 * 256, prefix, 0, panel, lane.x, 1, 8);
#else
            for (int b = 0; b < 7; ++b)
                for (int r = 0; r < 8; ++r)
                    for (int j = 0; j < 4; ++j)
                        prefix[r] = q5_pair<false>(panel + b * q5_panel, r, lane.x[b], j, prefix[r]);
#endif
            const auto *last = panel + 7 * q5_panel;
            for (int r = 0; r < 8; ++r) {
                const int id = base + r;
                bool watched = false;
                for (int i = 0; i < lane.count; ++i)
                    watched |= lane.requested[i].id == id;
                const float floor = lane.best[1].score;
                // First bound the entire final superblock using only qh.
                // A survivor gets a tighter bound after three exact pairs.
                if (!watched && floor != -INFINITY) {
                    float upper = prefix[r];
                    for (int j = 0; j < 4; ++j)
                        upper = q5_pair<true>(last, r, lane.x[7], j, upper);
                    if (!std::isfinite(upper))
                        return false;
                    if (upper < floor) {
                        ++traffic.skipped_blocks;
                        ++traffic.skipped_tails;
                        continue;
                    }
                }
                float acc = prefix[r];
                for (int j = 0; j < 3; ++j)
                    acc = q5_pair<false>(last, r, lane.x[7], j, acc);
                const float upper = q5_pair<true>(last, r, lane.x[7], 3, acc);
                if (!std::isfinite(upper))
                    return false;
                if (!watched && upper < floor) {
                    ++traffic.skipped_tails;
                    continue;
                }
                const float score = q5_pair<false>(last, r, lane.x[7], 3, acc);
                if (!std::isfinite(score))
                    return false;
                insert(lane.best, 2, {score, id});
                for (int i = 0; i < lane.count; ++i)
                    if (lane.requested[i].id == id)
                        lane.requested[i].score = score;
            }
        }
    }
    return true;
}
} // namespace plane_head
