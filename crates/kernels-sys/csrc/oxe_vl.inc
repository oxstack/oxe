// oxe_vl.inc: verify-lane GEMVs (hand-written, not upstream). OD-6b.
// Included at the end of oxe_shim.cpp, i.e. in the translation unit and with the flags of the
// vendored repack kernels, so every float intrinsic is compiled like the same intrinsic in the
// reference GEMV it mirrors.
//
// Why. A speculative verify runs 2-4 lanes (tokens) through the same weight rows. Today every lane
// calls the one-column GEMV on a cache-warm chunk, so the weight block is loaded, unpacked (nibbles,
// 6-bit scales, mins) and dotted once per lane. Here the weight rows are read and unpacked ONCE and
// dotted with a PAIR of lanes per instruction: the interleaved formats hold [row r: 8 codes | row
// r+1: 8 codes] per 16 bytes, and with X = [lane a: 8 codes | lane b: 8 codes]
//     vmmlaq_s32(acc, W, X)  adds  [r.a, r.b, r'.a, r'.b]
// i.e. one SMMLA does for two lanes what one SDOT does for one lane in the reference. The float
// work (scale products, one or two fma per sub-block or block) stays per lane.
//
// Exactness contract: per (lane, weight row) the integers formed are the same integers as in the
// reference GEMV (exact arithmetic, so their grouping is free) and the float updates are the same
// intrinsics with the same operand values in the same order, from acc = +0. => bitwise equal to
// `ggml_gemv_<type>` called once per lane. Checked by tools/vl_check and the kernels-sys test
// `vl_gemv_bitwise`.
//
// Lane layout of every 4-lane vector below, for lane pair (a, b) and row pair (r, r') = (2q, 2q+1):
//     [r.a, r.b, r'.a, r'.b]
// An odd lane count pairs the last lane with itself and drops the copy.
//
// One file per weight type. OXE_VL_ONLY=<type> (3, 4, 5, 6, 80 for Q8_0) compiles one of them alone
// (tools/vl_check while the others are being written).

#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_MATMUL_INT8)

#define OXE_VL_INLINE static inline __attribute__((always_inline))
#define OXE_VL_MAX_LANES 128
#define OXE_VL_TILE 16

namespace {
[[maybe_unused]] static bool oxe_vl_forbid_fallback_enabled() {
    static const bool forbid = [] {
        const char * v = std::getenv("OXE_FORBID_FALLBACK");
        if (!v) return false;
        while (*v == ' ' || *v == '\t' || *v == '\r' || *v == '\n') ++v;
        if (*v != '1') return false;
        ++v;
        while (*v == ' ' || *v == '\t' || *v == '\r' || *v == '\n') ++v;
        return *v == '\0';
    }();
    return forbid;
}

[[maybe_unused]] static __attribute__((cold, noinline)) void oxe_vl_forbid_fallback(const char * site) {
    if (oxe_vl_forbid_fallback_enabled()) {
        std::fprintf(stderr, "OXE_FORBID_FALLBACK=1: %s\n", site);
        std::abort();
    }
}

// Prefetch cold weights ahead of the active block. Use temporal L1 keep on
// Snapdragon Oryon (where pldl1strm degrades cache-line throughput) and keep
// non-temporal streaming prefetch on other platforms.
template <int BYTES, int STEP>
OXE_VL_INLINE void oxe_vl_prfm_block_strm(const void * p) {
    const uint8_t * b = (const uint8_t *) p;
#ifdef __linux__
    if (oxe_snapdragon()) {
        for (int off = 0; off < BYTES; off += STEP) {
            __builtin_prefetch(b + off, 0, 3);
        }
        return;
    }
#endif
    for (int off = 0; off < BYTES; off += STEP) {
        __builtin_prefetch(b + off, 0, 0);
    }
}
// X operand of lane pair (a, b) for one 8-weight step: [a: 8 codes | b: 8 codes]
OXE_VL_INLINE int8x16_t oxe_vl_x(const int8_t * a, const int8_t * b) { return vcombine_s8(vld1_s8(a), vld1_s8(b)); }
// [v0, v0, v1, v1] and [v2, v2, v3, v3] of a 4-float vector (per-row values in the lane layout)
OXE_VL_INLINE float32x4_t oxe_vl_rr_lo(float32x4_t v) { return vzip1q_f32(v, v); }
OXE_VL_INLINE float32x4_t oxe_vl_rr_hi(float32x4_t v) { return vzip2q_f32(v, v); }
// store the 8 rows of one row group for lane pair p: f[q] = [r(2q).a, r(2q).b, r(2q+1).a, r(2q+1).b]
OXE_VL_INLINE void oxe_vl_store8(const float32x4_t * f, float * oa, float * ob) {
    vst1q_f32(oa, vuzp1q_f32(f[0], f[1]));
    vst1q_f32(oa + 4, vuzp1q_f32(f[2], f[3]));
    if (ob) {
        vst1q_f32(ob, vuzp2q_f32(f[0], f[1]));
        vst1q_f32(ob + 4, vuzp2q_f32(f[2], f[3]));
    }
}
}  // namespace

// Wave 10 reuses the caller's two 256-row scratch panels across both
// halves of the expert. One activation interleave serves all four panels.
struct OxeGateUp {
    int blocks;
    const void *up;
    float *const *tmp;
    void *const *dst;
    bool paired = false;
};
extern "C" void oxe_w5_gate(const float *, const float *, void *, size_t, float *);

// Process 32 groups of eight gate rows, then their matching up rows.
// Only the activation interleave lives across Q8_K block boundaries.
template<class W>
OXE_VL_INLINE const W *oxe_gu_group(const W *gate, const OxeGateUp &gu, int group) {
    const W *panel = group & 32 ? static_cast<const W *>(gu.up) : gate;
    return panel + ((group >> 6)*32 + group%32)*8;
}

#ifdef __linux__
extern "C" void oxe_cpm5_gate_pair(const float *, const float *, void *, size_t, float *, void *, void *);
#endif
static inline void oxe_gu_finish(const OxeGateUp &gu, int half, float *const *g, int m) {
    alignas(64) float tile[256];
#ifdef __linux__
    if (gu.paired) {
        auto *base = static_cast<uint8_t *>(gu.dst[0]);
        auto *meta = base + 1024 + half * 40;
        for (int i = 0; i < 2; ++i)
            oxe_cpm5_gate_pair(g[i], gu.tmp[i], base + half * 512 + i * 8, 256, tile,
                               meta + i * 4, meta + 8 + i * 2);
        return;
    }
#endif
    for (int i = 0; i < m; ++i)
        oxe_w5_gate(g[i], gu.tmp[i], (uint8_t *)gu.dst[i] + half * 292, 256, tile);
}

#ifdef KERNELS_SYS_WAVE14
// Qwen4 and MiniCPM5 share these packed decode paths. nc counts rows
// in this worker's slice (including 2048-row fused head strips).
extern "C" void oxe_w14_q4(int, float *, const void *, const void *, int);
extern "C" void oxe_w14_q5(int, float *, const void *, const void *, int);
extern "C" void oxe_w14_q6(int, float *, const void *, const void *, int);
#ifdef __linux__
extern "C" void oxe_w14_q5_fused(int, float *, const void *, const void *, int);
extern "C" void oxe_w14_q4_base(int, float *, const void *, const void *, int);
extern "C" void oxe_w14_q6_base(int, float *, const void *, const void *, int);
extern "C" void oxe_w14_q4_oryon(int, float *, const void *, const void *, int);
extern "C" void oxe_w14_q6_oryon(int, float *, const void *, const void *, int);
#endif
extern "C" bool oxe_w6_split_quant();
// Resolve once for native callers too (including the standalone VL harness).
static bool oxe_apple_silicon() {
    static const bool apple = [] {
#if defined(__APPLE__) && defined(__aarch64__)
        return true;
#elif defined(__linux__) && defined(__aarch64__)
        auto *info = std::fopen("/proc/cpuinfo", "r");
        if (!info) return false;
        char line[256];
        unsigned id;
        bool found = false;
        while (std::fgets(line, sizeof line, info)) {
            if (std::sscanf(line, "CPU implementer : %x", &id) != 1) continue;
            found = id == 0x61;
            if (!found) break;
        }
        std::fclose(info);
        return found;
#else
        return false;
#endif
    }();
    return apple;
}
extern "C" bool oxe_w14_range() {
#ifdef __APPLE__
    // Preserve the tuned Apple decode and resident head selection.
    return false;
#else
    static const bool enabled = [] {
        const char *value = std::getenv("OXE_W14_RANGE");
        if (oxe_apple_silicon()) return value && std::strcmp(value, "on") == 0;
        return !value || std::strcmp(value, "off") != 0;
    }();
    return enabled;
#endif
}
// Shared by production dispatch and the slice coverage test. Leave Q5 unchanged.
extern "C" bool oxe_w14_slice(int type, int k, float *out, const void *w, const void *x, int nc) {
    if (nc < 8 || nc % 8 || (k != 2048 && k != 2560 && k != 3072 && k != 4096) ||
        !oxe_w14_range() || !oxe_w6_split_quant()) return false;
#ifdef __linux__
    // Oryon loses 1-2% (Q4_K) and 25-32% (Q6_K) with streaming prefetch hints
    // and non-temporal ldnp loads; dispatch temporal ldp _oryon on Snapdragon
    // and keep _base on non-Snapdragon Linux.
    if (oxe_snapdragon()) {
        if (type == 4) oxe_w14_q4_oryon(k, out, w, x, nc);
        else if (type == 6) oxe_w14_q6_oryon(k, out, w, x, nc);
        else return false;
        return true;
    }
    if (type == 4) oxe_w14_q4_base(k, out, w, x, nc);
    else if (type == 6) oxe_w14_q6_base(k, out, w, x, nc);
#else
    if (type == 4) oxe_w14_q4(k, out, w, x, nc);
    else if (type == 6) oxe_w14_q6(k, out, w, x, nc);
#endif
    else return false;
    return true;
}
OXE_VL_INLINE bool oxe_w14_dense(int k, int nc) {
    return (k == 2048 || k == 2560 || k == 3072 || k == 4096) &&
           (nc == 256 || nc == 512 || nc == 2048 || nc == 4096 || nc == 6144 || nc == 1024 || nc == 8192 || nc == 10240 || nc == 10752);
}
#endif

#define OXE_VL_HAVE 1
#if defined(KERNELS_SYS_REQUIRE_WIDE) && (!defined(KERNELS_SYS_WIDE) || !defined(KERNELS_SYS_Q4K_PAIR) || !defined(KERNELS_SYS_WAVE12) || !defined(KERNELS_SYS_Q4K_ASM) || !defined(KERNELS_SYS_Q6K_ASM))
#error Missing native lane kernels
#endif
#ifdef KERNELS_SYS_WIDE
using OxeWide = void(const void *, const void *, const void *, const void *, int, int, float *const *, int);
extern "C" OxeWide oxe_wide4_2, oxe_wide4_3, oxe_wide4_4, oxe_wide4_5, oxe_wide4_6,
    oxe_wide4_7, oxe_wide4_8;
static constexpr OxeWide *oxe_wide4[] = {oxe_wide4_2, oxe_wide4_3, oxe_wide4_4, oxe_wide4_5, oxe_wide4_6,
    oxe_wide4_7, oxe_wide4_8};
extern "C" OxeWide oxe_wide6_2, oxe_wide6_3, oxe_wide6_4, oxe_wide6_5, oxe_wide6_6,
    oxe_wide6_7, oxe_wide6_8, oxe_wide6_9, oxe_wide6_10, oxe_wide6_11,
    oxe_wide6_12, oxe_wide6_13, oxe_wide6_14, oxe_wide6_15, oxe_wide6_16;
static constexpr OxeWide *oxe_wide6[] = {oxe_wide6_2, oxe_wide6_3, oxe_wide6_4, oxe_wide6_5, oxe_wide6_6,
    oxe_wide6_7, oxe_wide6_8, oxe_wide6_9, oxe_wide6_10, oxe_wide6_11,
    oxe_wide6_12, oxe_wide6_13, oxe_wide6_14, oxe_wide6_15, oxe_wide6_16};

// Reuse the same activation tile for both gate and up. The caller
// provides two 256-row scratch panels per lane, reused after each fold.
template<class Block>
OXE_VL_INLINE void oxe_wide_panel(OxeWide *leaf, const void *vx, const void *x,
                                  const void *d, const void *sums, int nb, int nc,
                                  float *const *out, int nl, const OxeGateUp *gu) {
    if (!gu) return leaf(vx, x, d, sums, nb, nc/8, out, nl);
    for (int half = 0; half < gu->blocks; ++half) {
        const size_t offset = size_t(half) * 32 * nb;
        leaf(static_cast<const Block *>(vx) + offset, x, d, sums, nb, 32, out, nl);
        leaf(static_cast<const Block *>(gu->up) + offset, x, d, sums, nb, 32, gu->tmp, nl);
        oxe_gu_finish(*gu, half, out, nl);
    }
}
#endif

#if !defined(OXE_VL_ONLY) || OXE_VL_ONLY == 4
#include "oxe_vl_q4k.inc"
#define OXE_VL_HAVE_Q4K 1
#endif
#if (!defined(OXE_VL_ONLY) || OXE_VL_ONLY == 6) && __has_include("oxe_vl_q6k.inc")
#include "oxe_vl_q6k.inc"
#define OXE_VL_HAVE_Q6K 1
#endif
#if defined(KERNELS_SYS_WAVE2) && defined(OXE_VL_HAVE_Q4K) && defined(OXE_VL_HAVE_Q6K)
template<int Pairs>
static __attribute__((noinline)) void oxe_gu_panel(int type, const void *gate, const void *const *a,
                                                   float *const *g, int m, const OxeGateUp &gu) {
    if (type == 4)
        oxe_vl_q4k_run_wide_body<Pairs, 8, true, true>(2048, g, gate, a, m, 256, &gu);
    else
        oxe_vl_q6k_run_wide_body<Pairs, 8, true, true>(2048, g, gate, a, m, 256, &gu);
}
#ifdef __linux__
// Two Q4_K inputs, two 256-row halves and one aligned 1104-byte pair.
extern "C" void oxe_cpm5_pair(const void *gate, const void *up, const void *const *a,
                               float *const *g, float *const *u, void *const *dst) {
    oxe_gu_panel<1>(4, gate, a, g, 2, {2, up, u, dst, true});
}
#endif
extern "C" void oxe_w10_lanes(int type, const void *gate, const void *up, const void *const *a,
                               float *const *g, float *const *u, void *const *dst, int m, int blocks) {
    if (m < 1 || m > OXE_VL_TILE) return;
#ifdef KERNELS_SYS_WIDE
    if (m == 1) {
        const OxeGateUp gu{blocks, up, u, dst};
        const auto project = type == 4 ? oxe_vl_q4k_1lane_impl : oxe_vl_q6k_1lane_impl;
        const size_t stride = 32 * 8 * (type == 4 ? sizeof(block_q4_Kx8) : sizeof(block_q6_Kx8));
        for (int i = 0; i < blocks; ++i) {
            project(2048, g[0], static_cast<const uint8_t *>(gate) + i * stride, a[0], 256);
            project(2048, u[0], static_cast<const uint8_t *>(up) + i * stride, a[0], 256);
            oxe_gu_finish(gu, i, g, m);
        }
        return;
    }
#endif
    static constexpr decltype(&oxe_gu_panel<1>) panels[] = {
        oxe_gu_panel<1>, oxe_gu_panel<2>, oxe_gu_panel<3>, oxe_gu_panel<4>,
        oxe_gu_panel<5>, oxe_gu_panel<6>, oxe_gu_panel<7>, oxe_gu_panel<8>
    };
#if defined(KERNELS_SYS_WIDE) && defined(KERNELS_SYS_Q4K_PAIR)
    if (type == 4 && m > 8) {
        const int first = m == 9 ? 6 : 8;
        panels[first/2-1](type, gate, a, g, first, {blocks, up, u, dst});
        panels[(m-first-1)/2](type, gate, a+first, g+first, m-first,
                              {blocks, up, u+first, dst+first});
        return;
    }
#endif
    panels[(m-1)/2](type, gate, a, g, m, {blocks, up, u, dst});
}
#endif
#if (!defined(OXE_VL_ONLY) || OXE_VL_ONLY == 3) && __has_include("oxe_vl_q3k.inc")
#include "oxe_vl_q3k.inc"
#define OXE_VL_HAVE_Q3K 1
#endif
#if (!defined(OXE_VL_ONLY) || OXE_VL_ONLY == 5) && __has_include("oxe_vl_q5k.inc")
#include "oxe_vl_q5k.inc"
#define OXE_VL_HAVE_Q5K 1
#endif
#if (!defined(OXE_VL_ONLY) || OXE_VL_ONLY == 80) && __has_include("oxe_vl_q80.inc")
#include "oxe_vl_q80.inc"
#define OXE_VL_HAVE_Q80 1
#endif

// Outer loop bounds the live weight panel to roughly 512 KiB per core so
// large-K Q6_K projections (e.g. K=10752) amortize activation interleaving
// across multiple row groups while staying well inside shared L2.
// Every tile traverses complete K rows in the original reduction order.
// Keep the larger frame out of the narrow entry points.
template<class Block, int Group, int K, void (*Leaf)(int, float * const *, const void *, const void * const *, int, int)>
static __attribute__((noinline)) int oxe_vl_panel(int n, float * const * s, const void * vx,
                                                 const void * const * y, int nl, int nc) {
    if (nl <= OXE_VL_TILE || nl > OXE_VL_MAX_LANES || n <= 0 || n % K || nc <= 0 || nc % Group)
        return 0;
    const size_t nb = n / K;
    const size_t groups = (512 * 1024) / (nb * sizeof(Block));
    const int step = int(groups ? groups : 1) * Group;
    for (int r = 0; r < nc; ) {
        const int rows = nc - r < step ? nc - r : step;
        const Block *w = static_cast<const Block *>(vx) + (r / Group) * nb;
        for (int l = 0; l < nl; l += OXE_VL_TILE) {
            const int m = nl - l < OXE_VL_TILE ? nl - l : OXE_VL_TILE;
            float *out[OXE_VL_TILE];
            for (int j = 0; j < m; ++j) out[j] = s[l + j] + r;
            Leaf(n, out, w, y + l, m, rows);
        }
        r += rows;
    }
    return 1;
}

#if defined(__linux__) && defined(KERNELS_SYS_WIDE) && defined(KERNELS_SYS_Q4K_PAIR) && defined(OXE_VL_HAVE_Q4K)
// Pre-pack up to 4 x 8-lane Q4_K activation tiles ONCE before walking the 512 KiB
// weight panels across r = 0..nc (eliminates 46-92x redundant B-panel repacks at nl=17..32
// on Oryon while keeping each 8-lane tile <= 16 KiB inside Oryon's 64 KiB L1D).
static __attribute__((noinline)) int oxe_vl_panel_q4k_oryon(
    int n, float * const * s, const void * vx, const void * const * y, int nl, int nc
) {
    const int nb = n / 256;
    if (nl <= OXE_VL_TILE || nl > 32 || nb <= 0 || nb > 8 || (n % 256) || nc <= 0 || (nc % 8))
        return 0;
    if (!oxe_w6_split_quant()) return 0;
    constexpr int MAX_TILES = 4;
    constexpr int TILE_LANES = 8;
    constexpr int NP = 4;
    struct Q4Tile {
        alignas(64) int8_t      x[8 * 4 * NP * 8 * 16];
        alignas(64) int32_t     bsz[8 * NP * 8];
        alignas(64) float32x4_t xd[8 * NP];
        int m;
    };
    Q4Tile tiles[MAX_TILES];
    const int ntiles = (nl + TILE_LANES - 1) / TILE_LANES;
    for (int t = 0; t < ntiles; ++t) {
        const int l0 = t * TILE_LANES;
        const int m = nl - l0 < TILE_LANES ? nl - l0 : TILE_LANES;
        tiles[t].m = m;
        if (m == 1) continue;
        const int np = (m + 1) / 2;
        for (int b = 0; b < nb; ++b) {
            for (int p = 0; p < np; ++p) {
                const int la = l0 + 2 * p;
                const int lb = l0 + 2 * p + 1;
                const auto * ya = (const block_q8_K *) y[la];
                const auto * yb = (const block_q8_K *) y[lb < nl ? lb : la];
                const float32x2_t dab = vset_lane_f32(yb[b].d, vdup_n_f32(ya[b].d), 1);
                tiles[t].xd[b * np + p] = vcombine_f32(dab, dab);
                const int16x8_t ba = vpaddq_s16(vld1q_s16(ya[b].bsums), vld1q_s16(ya[b].bsums + 8));
                const int16x8_t bb = vpaddq_s16(vld1q_s16(yb[b].bsums), vld1q_s16(yb[b].bsums + 8));
                const int8x16_t a8 = vreinterpretq_s8_s16(ba), b8 = vreinterpretq_s8_s16(bb);
                int32_t * bsz_dst = tiles[t].bsz + (b * np + p) * 8;
                vst1q_s32(bsz_dst,     vreinterpretq_s32_s8(vuzp1q_s8(a8, b8)));
                vst1q_s32(bsz_dst + 4, vreinterpretq_s32_s8(vuzp2q_s8(a8, b8)));
                for (int sb = 0; sb < 4; ++sb) {
                    const int8_t * qa = ya[b].qs + sb * 64;
                    const int8_t * qb = yb[b].qs + sb * 64;
                    int8_t * x_sb = tiles[t].x + (size_t) (b * 4 + sb) * (np * 8 * 16);
                    for (int k = 0; k < 8; ++k) {
                        const int idx = ((k % 4) * np + p) * 2 + k / 4;
                        vst1q_s8(x_sb + idx * 16, oxe_vl_x(qa + 8 * k, qb + 8 * k));
                    }
                }
            }
        }
    }
    const size_t groups = (512 * 1024) / ((size_t) nb * sizeof(block_q4_Kx8));
    const int step = int(groups ? groups : 1) * 8;
    for (int r = 0; r < nc; ) {
        const int rows = nc - r < step ? nc - r : step;
        const auto * w = static_cast<const block_q4_Kx8 *>(vx) + (size_t) (r / 8) * nb;
        for (int t = 0; t < ntiles; ++t) {
            const int l0 = t * TILE_LANES;
            const int m = tiles[t].m;
            if (m == 1) {
                oxe_vl_q4k_1lane_impl(n, s[l0] + r, w, y[l0], rows);
                continue;
            }
            float * out[TILE_LANES];
            for (int j = 0; j < m; ++j) out[j] = s[l0 + j] + r;
            oxe_wide4[m - 2](w, tiles[t].x, tiles[t].xd, tiles[t].bsz, nb, rows / 8, out, m);
        }
        r += rows;
    }
    return 1;
}
#endif

#if defined(__linux__) && defined(KERNELS_SYS_WIDE) && defined(OXE_VL_HAVE_Q6K)
// Pre-pack up to 2 x 16-lane Q6_K activation tiles ONCE before walking the 512 KiB
// weight panels across r = 0..nc (eliminates redundant B-panel repacks at nl=17..32).
static __attribute__((noinline)) int oxe_vl_panel_q6k_oryon(
    int n, float * const * s, const void * vx, const void * const * y, int nl, int nc
) {
    const int nb = n / 256;
    if (nl <= OXE_VL_TILE || nl > 32 || nb <= 0 || nb > 8 || (n % 256) || nc <= 0 || (nc % 8))
        return 0;
    if (!oxe_w6_split_quant()) return 0;
    constexpr int MAX_TILES = 2;
    constexpr int NP = 8;
    struct Q6Tile {
        alignas(64) int8_t      x[8 * 2 * 4 * NP * 64];
        alignas(64) float32x4_t xd[8 * NP];
        int m;
    };
    Q6Tile tiles[MAX_TILES];
    const int ntiles = (nl + OXE_VL_TILE - 1) / OXE_VL_TILE;
    for (int t = 0; t < ntiles; ++t) {
        const int l0 = t * OXE_VL_TILE;
        const int m = nl - l0 < OXE_VL_TILE ? nl - l0 : OXE_VL_TILE;
        tiles[t].m = m;
        if (m == 1) continue;
        const int np = (m + 1) / 2;
        for (int b = 0; b < nb; ++b) {
            for (int p = 0; p < np; ++p) {
                const int la = l0 + 2 * p;
                const int lb = l0 + 2 * p + 1;
                const auto * ya = (const block_q8_K *) y[la];
                const auto * yb = (const block_q8_K *) y[lb < nl ? lb : la];
                const float32x2_t dab = vset_lane_f32(yb[b].d, vdup_n_f32(ya[b].d), 1);
                tiles[t].xd[b * np + p] = vcombine_f32(dab, dab);
            }
            for (int half = 0; half < 2; ++half) {
                for (int sb = 0; sb < 4; ++sb) {
                    const int st0 = half * 16 + sb * 2;
                    for (int p = 0; p < np; ++p) {
                        const int la = l0 + 2 * p;
                        const int lb = l0 + 2 * p + 1;
                        const int8_t * qa = ((const block_q8_K *) y[la])[b].qs;
                        const int8_t * qb = ((const block_q8_K *) y[lb < nl ? lb : la])[b].qs;
                        int8_t * dst = tiles[t].x + (size_t) (((b * 2 + half) * 4 + sb) * np + p) * 64;
                        vst1q_s8(dst +  0, oxe_vl_x(qa + 8 * st0,       qb + 8 * st0));
                        vst1q_s8(dst + 16, oxe_vl_x(qa + 8 * (st0 + 1), qb + 8 * (st0 + 1)));
                        vst1q_s8(dst + 32, oxe_vl_x(qa + 8 * (st0 + 8), qb + 8 * (st0 + 8)));
                        vst1q_s8(dst + 48, oxe_vl_x(qa + 8 * (st0 + 9), qb + 8 * (st0 + 9)));
                    }
                }
            }
        }
    }
    const size_t groups = (512 * 1024) / ((size_t) nb * sizeof(block_q6_Kx8));
    const int step = int(groups ? groups : 1) * 8;
    for (int r = 0; r < nc; ) {
        const int rows = nc - r < step ? nc - r : step;
        const auto * w = static_cast<const block_q6_Kx8 *>(vx) + (size_t) (r / 8) * nb;
        for (int t = 0; t < ntiles; ++t) {
            const int l0 = t * OXE_VL_TILE;
            const int m = tiles[t].m;
            if (m == 1) {
                oxe_vl_q6k_1lane_impl(n, s[l0] + r, w, y[l0], rows);
                continue;
            }
            float * out[OXE_VL_TILE];
            for (int j = 0; j < m; ++j) out[j] = s[l0 + j] + r;
            oxe_wide6[m - 2](w, tiles[t].x, tiles[t].xd, nullptr, nb, rows / 8, out, m);
        }
        r += rows;
    }
    return 1;
}
#endif

static int oxe_vl_wide(int type, int n, float * const * s, const void * vx, const void * const * y, int nl, int nc) {
    switch (type) {
#ifdef OXE_VL_HAVE_Q4K
        case 4:
#if defined(__linux__) && defined(KERNELS_SYS_WIDE) && defined(KERNELS_SYS_Q4K_PAIR)
            if (oxe_snapdragon() && oxe_vl_panel_q4k_oryon(n, s, vx, y, nl, nc)) return 1;
#endif
            return oxe_vl_panel<block_q4_Kx8, 8, 256, oxe_vl_gemv_q4_K>(n, s, vx, y, nl, nc);
#endif
#ifdef OXE_VL_HAVE_Q5K
        case 5: return oxe_vl_panel<block_q5_Kx8, 8, 256, oxe_vl_gemv_q5_K>(n, s, vx, y, nl, nc);
#endif
#ifdef OXE_VL_HAVE_Q6K
        case 6:
#if defined(__linux__) && defined(KERNELS_SYS_WIDE)
            if (oxe_snapdragon() && oxe_vl_panel_q6k_oryon(n, s, vx, y, nl, nc)) return 1;
#endif
            return oxe_vl_panel<block_q6_Kx8, 8, 256, oxe_vl_gemv_q6_K>(n, s, vx, y, nl, nc);
#endif
#ifdef OXE_VL_HAVE_Q80
        case 80: return oxe_vl_panel<block_q8_0x4, 4, 32, oxe_vl_gemv_q8_0>(n, s, vx, y, nl, nc);
#endif
        default: return 0;
    }
}

#endif  // aarch64 + NEON + i8mm

extern "C" {
// Lane GEMV: s[l][c] = W[c] . y[l] for l < nl (1..128; one lane is paired with itself, which only pays
// for Q6_K, whose reference GEMV is slow), c < nc (multiple of the row group); vx as for
// ggml_gemv_<type>, y[l] the lane's activation blocks (from_float q8_K, or q8_0 for type 80).
// type: 3 = Q3_K, 4 = Q4_K, 5 = Q5_K, 6 = Q6_K, 80 = Q8_0. Returns 0 (nothing written) if this build
// has no lane kernel for the type or nl is out of range; the caller then runs the GEMV per lane.
int oxe_vl_gemv(int type, int n, float * const * s, const void * vx, const void * const * y, int nl, int nc) {
#ifdef OXE_VL_HAVE
    if (nl < 1 || nl > OXE_VL_TILE || nc <= 0) {
        return oxe_vl_wide(type, n, s, vx, y, nl, nc);
    }
    switch (type) {
#ifdef OXE_VL_HAVE_Q4K
        case 4: oxe_vl_gemv_q4_K(n, s, vx, y, nl, nc); return 1;
#endif
#ifdef OXE_VL_HAVE_Q6K
        case 6: oxe_vl_gemv_q6_K(n, s, vx, y, nl, nc); return 1;
#endif
#ifdef OXE_VL_HAVE_Q3K
        case 3: oxe_vl_gemv_q3_K(n, s, vx, y, nl, nc); return 1;
#endif
#ifdef OXE_VL_HAVE_Q5K
        case 5: oxe_vl_gemv_q5_K(n, s, vx, y, nl, nc); return 1;
#endif
#ifdef OXE_VL_HAVE_Q80
        case 80: oxe_vl_gemv_q8_0(n, s, vx, y, nl, nc); return 1;
#endif
        default: return 0;
    }
#else
    return 0;
#endif
}

void oxe_vl_q4k_1lane(int n, float * s, const void * vx, const void * vy, int nc) {
#ifdef OXE_VL_HAVE_Q4K
    oxe_vl_q4k_1lane_impl(n, s, vx, vy, nc);
#else
    ggml_gemv_q4_K_8x8_q8_K(n, s, 0, vx, vy, 1, nc);
#endif
}

void oxe_vl_q5k_1lane(int n, float * s, const void * vx, const void * vy, int nc) {
#ifdef OXE_VL_HAVE_Q5K
    oxe_vl_q5k_1lane_impl(n, s, vx, vy, nc);
#else
    ggml_gemv_q5_K_8x8_q8_K(n, s, 0, vx, vy, 1, nc);
#endif
}

void oxe_vl_q6k_1lane(int n, float * s, const void * vx, const void * vy, int nc) {
#ifdef OXE_VL_HAVE_Q6K
    oxe_vl_q6k_1lane_impl(n, s, vx, vy, nc);
#else
    ggml_gemv_q6_K_8x8_q8_K(n, s, 0, vx, vy, 1, nc);
#endif
}

void oxe_vl_q80_1lane(int n, float * s, const void * vx, const void * vy, int nc) {
#ifdef OXE_VL_HAVE_Q80
    if (n > 4096) return oxe_vl_gemv_q8_0(n, &s, vx, &vy, 1, nc);
    oxe_vl_q80_1lane_impl(n, s, vx, vy, nc);
#else
    ggml_gemv_q8_0_4x8_q8_0(n, s, 0, vx, vy, 1, nc);
#endif
}

int oxe_vl_q4k_nlanes(int n, float * const * s, const void * vx, const void * const * y, int nl, int nc) {
#ifdef OXE_VL_HAVE_Q4K
    if (nl < 1 || nl > OXE_VL_TILE || nc <= 0) {
        return oxe_vl_wide(4, n, s, vx, y, nl, nc);
    }
    oxe_vl_gemv_q4_K(n, s, vx, y, nl, nc);
    return 1;
#else
    (void) n; (void) s; (void) vx; (void) y; (void) nl; (void) nc;
    return 0;
#endif
}

int oxe_vl_q5k_nlanes(int n, float * const * s, const void * vx, const void * const * y, int nl, int nc) {
#ifdef OXE_VL_HAVE_Q5K
    if (nl < 1 || nl > OXE_VL_TILE || nc <= 0) {
        return oxe_vl_wide(5, n, s, vx, y, nl, nc);
    }
    oxe_vl_gemv_q5_K(n, s, vx, y, nl, nc);
    return 1;
#else
    (void) n; (void) s; (void) vx; (void) y; (void) nl; (void) nc;
    return 0;
#endif
}

int oxe_vl_q80_nlanes(int n, float * const * s, const void * vx, const void * const * y, int nl, int nc) {
#ifdef OXE_VL_HAVE_Q80
    if (nl < 1 || nl > OXE_VL_TILE || nc <= 0) {
        return oxe_vl_wide(80, n, s, vx, y, nl, nc);
    }
    oxe_vl_gemv_q8_0(n, s, vx, y, nl, nc);
    return 1;
#else
    (void) n; (void) s; (void) vx; (void) y; (void) nl; (void) nc;
    return 0;
#endif
}

int oxe_vl_q6k_nlanes(int n, float * const * s, const void * vx, const void * const * y, int nl, int nc) {
#ifdef OXE_VL_HAVE_Q6K
    if (nl < 1 || nl > OXE_VL_TILE || nc <= 0) {
        return oxe_vl_wide(6, n, s, vx, y, nl, nc);
    }
    oxe_vl_gemv_q6_K(n, s, vx, y, nl, nc);
    return 1;
#else
    (void) n; (void) s; (void) vx; (void) y; (void) nl; (void) nc;
    return 0;
#endif
}
}  // extern "C"
