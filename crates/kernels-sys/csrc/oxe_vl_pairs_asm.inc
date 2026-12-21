// Expand a register schedule at assembly time. Arguments are pair index,
// accumulator, second accumulator (Q8_0) or integer sum (Q3_K).
#ifndef OXE_VL_PAIRS_ASM
#define OXE_VL_PAIRS_ASM \
    "        .macro pairs op\n" \
    "        \\op 0, 24, 16\n" \
    "        .if %c[np] > 1\n" \
    "        \\op 1, 25, 17\n" \
    "        .endif\n" \
    "        .if %c[np] > 2\n" \
    "        \\op 2, 26, 18\n" \
    "        .endif\n" \
    "        .if %c[np] > 3\n" \
    "        \\op 3, 27, 19\n" \
    "        .endif\n" \
    "        .if %c[np] > 4\n" \
    "        \\op 4, 28, 20\n" \
    "        .endif\n" \
    "        .if %c[np] > 5\n" \
    "        \\op 5, 29, 21\n" \
    "        .endif\n" \
    "        .if %c[np] > 6\n" \
    "        \\op 6, 30, 22\n" \
    "        .endif\n" \
    "        .if %c[np] > 7\n" \
    "        \\op 7, 31, 23\n" \
    "        .endif\n" \
    "        .endm\n"
#define OXE_VL_ALL_VREGS \
    "v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13","v14","v15", \
    "v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26","v27","v28","v29","v30","v31"

namespace {
// Two independent 16-byte reads supply both adjacent SMMLA operands.
OXE_VL_INLINE void oxe_vl_pack2(int8x16_t *dst, const int8_t *a, const int8_t *b) {
    auto u = vreinterpretq_s64_s8(vld1q_s8(a));
    auto v = vreinterpretq_s64_s8(vld1q_s8(b));
    dst[0] = vreinterpretq_s8_s64(vzip1q_s64(u, v));
    dst[1] = vreinterpretq_s8_s64(vzip2q_s64(u, v));
}

OXE_VL_INLINE void oxe_vl_zero(float *const *s, int nl, int rows) {
    for (int l = 0; l < nl; ++l)
        for (int r = 0; r < rows; r += 4)
            vst1q_f32(s[l]+r, vdupq_n_f32(0));
}

// Pack one K tile, reused by every row group. The four 64-code segments
// each have NP consecutive 128-byte activation pairs. Only Q5 needs sums.
template<int NP, bool Bias>
struct OxeKTile {
    static constexpr int capacity = NP <= 4 ? 16 : 8;
    int8x16_t x[capacity][4][NP][8];
    float32x4_t d[capacity][NP];
    int32_t sums[Bias ? capacity : 1][4][NP][2];
};

template<int NP, class Kernel>
static __attribute__((noinline)) void oxe_vl_k_tile(int n, float *const *s, const void *vx,
                                                   const void *const *vy, int nl, int nc) {
    OxeKTile<NP, Kernel::bias> pre;
    const int nb = n / QK_K;
    for (int start = 0; start < nb; start += pre.capacity) {
        const int len = nb-start < pre.capacity ? nb-start : pre.capacity;
        for (int b = 0; b < len; ++b) {
            for (int p = 0; p < NP; ++p) {
                const auto &a = ((const block_q8_K *)vy[2*p])[start+b];
                const auto &c = ((const block_q8_K *)vy[2*p+1 < nl ? 2*p+1 : 2*p])[start+b];
                float32x2_t d = {a.d, c.d};
                pre.d[b][p] = vcombine_f32(d, d);
                if constexpr (Kernel::bias) {
                    const auto sa = vpaddq_s16(vld1q_s16(a.bsums), vld1q_s16(a.bsums+8));
                    const auto sc = vpaddq_s16(vld1q_s16(c.bsums), vld1q_s16(c.bsums+8));
                    const auto lo = vreinterpretq_s32_s16(vzip1q_s16(sa, sc));
                    const auto hi = vreinterpretq_s32_s16(vzip2q_s16(sa, sc));
                    vst1_s32(pre.sums[b][0][p], vget_low_s32(lo));
                    vst1_s32(pre.sums[b][1][p], vget_high_s32(lo));
                    vst1_s32(pre.sums[b][2][p], vget_low_s32(hi));
                    vst1_s32(pre.sums[b][3][p], vget_high_s32(hi));
                }
                for (int t = 0; t < 4; ++t)
                    for (int i = 0; i < 8; i += 2)
                        oxe_vl_pack2(pre.x[b][t][p]+i, a.qs+64*t+8*i, c.qs+64*t+8*i);
            }
        }
        for (int row = 0; row < nc/8*8; row += 8) {
            const auto *w = (const typename Kernel::Block *)vx + size_t(row/8)*nb + start;
            float32x4_t acc[NP][4] = {};
            if (start) {
                for (int p = 0; p < NP; ++p) {
                    for (int i = 0; i < 2; ++i) {
                        auto a = vld1q_f32(s[2*p]+row+4*i);
                        auto c = 2*p+1 < nl ? vld1q_f32(s[2*p+1]+row+4*i) : a;
                        acc[p][2*i]   = vzip1q_f32(a, c);
                        acc[p][2*i+1] = vzip2q_f32(a, c);
                    }
                }
            }
            // Narrow kernels cover multiple row pairs in one pass.
            for (int q = 0; q < Kernel::template passes<NP>; ++q)
                if constexpr (Kernel::bias) Kernel::run(w, pre, len, q, &acc[0][q], nl);
                else Kernel::run(w, pre, len, q, &acc[0][q]);
            for (int p = 0; p < NP; ++p)
                oxe_vl_store8(acc[p], s[2*p]+row, 2*p+1 < nl ? s[2*p+1]+row : nullptr);
        }
    }
}

template<class Kernel>
static void oxe_vl_k_dispatch(int n, float *const *s, const void *vx, const void *const *vy, int nl, int nc) {
    if (n < QK_K) return oxe_vl_zero(s, nl, nc/8*8);
    switch ((nl+1)/2) {
#define OXE_PAIR_CASE(N) case N: oxe_vl_k_tile<N, Kernel>(n, s, vx, vy, nl, nc); break
        OXE_PAIR_CASE(1);
        OXE_PAIR_CASE(2);
        OXE_PAIR_CASE(3);
        OXE_PAIR_CASE(4);
        OXE_PAIR_CASE(5);
        OXE_PAIR_CASE(6);
        OXE_PAIR_CASE(7);
        OXE_PAIR_CASE(8);
#undef OXE_PAIR_CASE
    }
}
} // namespace
#endif
