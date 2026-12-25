#include "oxe_vl_pairs_asm.inc"

using OxeWide5 = void(const void *, const void *, const void *, const void *, int, int, float32x4_t *, const void *);
extern "C" void oxe_wide5_1(const void *, const void *, const void *, float *, int, int, int);
extern "C" OxeWide5 oxe_wide5_2, oxe_wide5_3, oxe_wide5_4, oxe_wide5_5, oxe_wide5_6,
    oxe_wide5_7, oxe_wide5_8, oxe_wide5_9, oxe_wide5_10, oxe_wide5_11,
    oxe_wide5_12, oxe_wide5_13, oxe_wide5_14, oxe_wide5_15, oxe_wide5_16;
namespace {
constexpr OxeWide5 *wide5[] = {oxe_wide5_2, oxe_wide5_3, oxe_wide5_4, oxe_wide5_5, oxe_wide5_6,
    oxe_wide5_7, oxe_wide5_8, oxe_wide5_9, oxe_wide5_10, oxe_wide5_11,
    oxe_wide5_12, oxe_wide5_13, oxe_wide5_14, oxe_wide5_15, oxe_wide5_16};
// The intrinsic contracts on some compilers. This exact binary32 product
// is 1-2^-26, which rounds to 1 before subtraction in the unfused case.
// Both GCC and Clang fold the test, including with -ffp-contract=off.
static inline bool oxe_q5_fused_min() {
    return vgetq_lane_f32(vmlsq_f32(vdupq_n_f32(1), vdupq_n_f32(1+0x1p-13f),
                                     vdupq_n_f32(1-0x1p-13f)), 0) != 0;
}

template<bool Fused>
struct OxeQ5 {
    using Block = block_q5_Kx8;
    static constexpr bool bias = true;
    template<int NP> static constexpr int passes = NP <= 2 ? 2 : 4;
    static_assert(sizeof(Block) == 1408);

    // v0..3 hold high bits for four successive steps. v4..11 hold the
    // current decoded low/high weights, shared by every activation pair.
    // Each pair updates its own v24..31 in low, high, minimum order.
    // Up to two pairs fit a second set of outputs (q+2) in v26..27.
    // Visit those rows before advancing the block, using the same
    // scale indices. Up to three pairs can hoist d and dmin products
    // out of the four-step loop (v16..17, v28..29, v30..31).
    // With four pairs, cache the first two products in v28..31 and
    // keep v16..17 unscaled for the remaining two pairs.
    template<int NP>
    static inline __attribute__((always_inline)) void run(const Block *w, const OxeKTile<NP,true> &pre,
                                                         int count, int q, float32x4_t *acc, int nl) {
        // TBL expands the two scales and two minima to lane order.
        // For rows 4..7 the low nibbles come from bytes 8..11 and
        // 20..23. Their high two bits share the rows 0..3 fields.
        alignas(16) static constexpr uint8_t index[2][3][16] = {
            {{0,0,1,1,12,12,13,13,4,4,5,5,16,16,17,17},
             {8,8,9,9,20,20,21,21,8,8,9,9,20,20,21,21},
             {0,0,0,0,0,0,0,0,252,252,252,252,252,252,252,252}},
            {{2,2,3,3,14,14,15,15,6,6,7,7,18,18,19,19},
             {10,10,11,11,22,22,23,23,10,10,11,11,22,22,23,23},
             {0,0,0,0,0,0,0,0,252,252,252,252,252,252,252,252}}
        };
        wide5[nl-2](w, pre.x, pre.d, pre.sums, count, q | (Fused ? 256 : 0), acc, index[q&1]);
    }
};
// One activation and eight rows. The shift vector selects the next two
// high bits per step. SLI/SRI insert nibbles without a separate low mask.
template<bool Fused>
static void oxe_vl_q5_decode(int n, float *s, const void *vx, const void *vy, int nc) {
#ifdef KERNELS_SYS_WAVE14
    // Preserve the compiler's minimum correction contract.
    if constexpr (!Fused) {
        if (oxe_w14_dense(n, nc)) return oxe_w14_q5(n, s, vx, vy, nc);
    }
#ifdef __linux__
    if constexpr (Fused) {
        if (nc >= 256 && nc % 8 == 0 && n >= 512 && n <= 4096 && oxe_m2_linux())
            return oxe_w14_q5_fused(n, s, vx, vy, nc);
    }
#endif
#endif
    const uint8x16_t gather[] = {
        {0,1,2,3,4,5,6,7,12,13,14,15,16,17,18,19},
        {8,9,10,11,8,9,10,11,20,21,22,23,20,21,22,23},
        {0,0,0,0,252,252,252,252,0,0,0,0,252,252,252,252}
    };
    const int nb = n/QK_K;
    static_assert(sizeof(block_q8_K) == 292);
    if (nc >= 8) oxe_wide5_1(vx, vy, gather, s, nb, nc/8, Fused);
}
} // namespace

#ifdef KERNELS_SYS_WAVE13
extern "C" void oxe_w13_q5_4(int, float *, const void *, const void *, int);
#ifdef __linux__
extern "C" void oxe_w13_q5_keep(int, float *, const void *, const void *, int);
#endif
#endif

static void oxe_vl_q5k_1lane_impl(int n, float *s, const void *vx, const void *vy, int nc) {
    if (n < QK_K) return oxe_vl_zero(&s, 1, nc/8*8);
#ifdef KERNELS_SYS_WAVE13
    // The leaf rounds the minimum through FMUL before FSUB. Keep the
    // existing fused implementation on compilers contracting vmlsq_f32.
    if (!oxe_q5_fused_min() && (n == 2048 || n == 2560 || n == 3072 || n == 4096)
        && (nc == 64 || nc == 256 || nc == 2048)) {
#ifdef __linux__
        if (oxe_snapdragon_oryon()) return oxe_w13_q5_keep(n, s, vx, vy, nc);
#endif
        return oxe_w13_q5_4(n, s, vx, vy, nc);
    }
#endif
    if (oxe_q5_fused_min()) oxe_vl_q5_decode<true>(n, s, vx, vy, nc);
    else oxe_vl_q5_decode<false>(n, s, vx, vy, nc);
}

static void oxe_vl_gemv_q5_K(int n, float *const *s, const void *vx, const void *const *vy, int nl, int nc) {
    if (nl == 1) oxe_vl_q5k_1lane_impl(n, s[0], vx, vy[0], nc);
    else if (oxe_q5_fused_min()) oxe_vl_k_dispatch<OxeQ5<true>>(n, s, vx, vy, nl, nc);
    else oxe_vl_k_dispatch<OxeQ5<false>>(n, s, vx, vy, nl, nc);
}
