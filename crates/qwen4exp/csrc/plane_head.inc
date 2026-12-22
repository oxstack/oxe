// Q6_K output repack. Only for untransformed greedy/top-k requests.
// No graph registration here. The caller supplies disjoint planes instead of the
// 8x8 repack, one scratch per worker, and its original contiguous row partition.
// A false return invalidates ALL outputs: run the ordinary exhaustive dispatch
// (repack from the mapped GGUF if necessary). Never materialize skipped logits.
#pragma once
#include <algorithm>
#include <atomic>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <limits>
#if defined(__ARM_FEATURE_DOTPROD)
#include <arm_neon.h>
#elif defined(__SSE2__)
#include <immintrin.h>
#endif

namespace plane_head {
struct High {
    uint8_t h[8][16]; // adjacent groups share a byte, earlier group in low nibble
    int8_t scale[16];
    uint16_t d;
};
struct alignas(64) Low {
    uint8_t r[4][16];
};
struct Activation {
    float d;
    int8_t qs[256];
    int16_t bsums[16];
};
static_assert(sizeof(High) == 146 && sizeof(Low) == 64 && sizeof(Activation) == 292);
static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == 4);

// GGUF type 14, little endian. Within a 128-weight half, ql pairs
// columns 64 apart and qh packs the four columns 32 apart.
template <bool Inverse> static void transpose(const uint8_t *src, High &hi, Low &lo, uint8_t *dst) {
    if constexpr (Inverse) {
        std::memset(dst, 0, 192);
        std::memcpy(dst + 192, hi.scale, 16);
        dst[208] = uint8_t(hi.d);
        dst[209] = hi.d >> 8;
    } else {
        hi = {};
        lo = {};
        std::memcpy(hi.scale, src + 192, 16);
        hi.d = src[208] | (src[209] << 8);
    }
    for (int i = 0; i < 256; i++) {
        const int a = i / 128 * 64 + i % 64, b = 128 + i / 128 * 32 + i % 32;
        const int s = (i / 64 % 2) * 4, t = (i / 32 % 4) * 2;
        auto &h = hi.h[i / 32][i % 16];
        auto &r = lo.r[i / 64][i % 16];
        const int u = i / 16 % 2 * 4, v = i / 16 % 4 * 2;
        if constexpr (Inverse) {
            const int q = (((h >> u) & 15) << 2) | ((r >> v) & 3);
            dst[a] |= (q & 15) << s;
            dst[b] |= (q >> 4) << t;
        } else {
            const int q = ((src[a] >> s) & 15) | (((src[b] >> t) & 3) << 4);
            h |= (q >> 2) << u;
            r |= (q & 3) << v;
        }
    }
}

constexpr int max_blocks = 48, max_lanes = 25;
struct Head {
    const High *high;
    const Low *low;
    int rows, blocks;
};
static bool pack(Head &out, const uint8_t *src, size_t bytes, int rows, int blocks, High *high, Low *low,
                 size_t capacity) {
    if (!src || !high || !low || rows <= 0 || blocks <= 0 || blocks > max_blocks ||
        size_t(rows) > SIZE_MAX / 210 / blocks)
        return false;
    const size_t n = size_t(rows) * blocks;
    if (n > capacity || bytes != n * 210) return false;
    for (size_t i = 0; i < n; i++)
        transpose<false>(src + i * 210, high[i], low[i], nullptr);
    out = {high, low, rows, blocks};
    return true;
}

struct Hit {
    float score;
    int id;
};
// Optional, fresh per query lane and k, shared only by disjoint partitions
// of that lane. Each published value has k distinct exact witnesses in one
// partition. Thus it never exceeds the global kth score. A stale load costs
// extra low lines but cannot change the answer. No associated data is read.
class Threshold {
    std::atomic<float> floor{-INFINITY};

  public:
    // Only between batches, with no active readers.
    void reset() { floor.store(-INFINITY, std::memory_order_relaxed); }
    float exchange_max(float local) {
        float old = floor.load(std::memory_order_relaxed);
        while (old < local && !floor.compare_exchange_weak(old, local, std::memory_order_relaxed)) {
        }
        return std::max(old, local);
    }
};

struct Lane {
    const Activation *x;      // blocks in reference Q8_K order
    Hit *best;                // caller supplies k slots
    Hit *requested = nullptr; // worker-local IDs on entry, exact scores on return
    int count = 0;
    Threshold *shared = nullptr;
};
struct Scratch {
    struct Bounds {
#ifdef KERNELS_SYS_PLANE_ASM
        // Twice the residual interval midpoint and radius. Each magnitude
        // fits in 16 bits (3 * 16 * 128), including signed -128 inputs.
        int16_t center[16], radius[16];
#else
        int minus[16], plus[16];
#endif
    };
    Bounds sums[max_lanes][max_blocks];
    int partial[max_lanes][max_blocks];
    // Only used for rows with multiple surviving lanes.
    Low shared_low[max_blocks];
};
struct Traffic {
    uint64_t high_blocks = 0, low_blocks = 0;
    uint64_t bytes() const { return high_blocks * sizeof(High) + low_blocks * sizeof(Low); }
};

static bool supported() {
#if defined(__FAST_MATH__) || __FINITE_MATH_ONLY__ || __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
    return false;
#elif defined(__aarch64__)
    uint64_t fpcr;
    asm volatile("mrs %0, fpcr" : "=r"(fpcr));
    return fpcr == 0;
#elif defined(__SSE2__)
    return (_mm_getcsr() & 0xffc0) == 0x1f80 && std::fegetround() == FE_TONEAREST;
#else
    return false;
#endif
}

// The repacked SDOT (4 products, pairwise add) and SMMLA (8 products)
// end at the same signed 16-element group. Even 16*32*128=65536 fits
// int32, as do *128 and the 16-group sum (<= 2^27). No saturating ops.
template <bool Residual> static inline int dot(const High &h, const Low *low, const Activation &x) {
#if defined(__AVX2__)
    // Native replay: PMADDUBSW cannot saturate (2*60*128 <= 15360).
    __m256i acc = _mm256_setzero_si256();
    for (int pair = 0; pair < 8; pair++) {
        const uint8_t *p = Residual ? low->r[pair / 2] : h.h[pair];
        auto packed = _mm_loadu_si128((const __m128i *)p);
        if (Residual && (pair & 1)) packed = _mm_srli_epi16(packed, 4);
        auto next = Residual ? _mm_srli_epi16(packed, 2) : _mm_srli_epi16(packed, 4);
        auto q = _mm256_set_m128i(next, packed);
        q = _mm256_and_si256(q, _mm256_set1_epi8(Residual ? 3 : 15));
        auto a = _mm256_loadu_si256((const __m256i *)(x.qs + pair * 32));
        auto prod = _mm256_maddubs_epi16(q, a);
        if constexpr (!Residual)
            prod = _mm256_slli_epi16(_mm256_sub_epi16(prod, _mm256_maddubs_epi16(_mm256_set1_epi8(8), a)), 2);
        auto sc = _mm256_set_m128i(_mm_set1_epi16(h.scale[2 * pair + 1]), _mm_set1_epi16(h.scale[2 * pair]));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(prod, sc));
    }
    auto v = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
    v = _mm_hadd_epi32(v, v);
    return _mm_cvtsi128_si32(_mm_hadd_epi32(v, v));
#else
    int total = 0;
    for (int g = 0; g < 16; g++) {
        const int shift = Residual ? (g % 4) * 2 : (g % 2) * 4;
        const uint8_t *p = Residual ? low->r[g / 4] : h.h[g / 2];
        const int8_t *a = x.qs + 16 * g;
        int sum = 0;
#if defined(__ARM_FEATURE_DOTPROD)
        auto codes = vshlq_u8(vld1q_u8(p), vdupq_n_s8(-shift));
        if constexpr (Residual)
            codes = vandq_u8(codes, vdupq_n_u8(3));
        else
            codes = vsubq_u8(vandq_u8(vshlq_n_u8(codes, 2), vdupq_n_u8(60)), vdupq_n_u8(32));
        sum = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(codes), vld1q_s8(a)));
#else
        for (int j = 0; j < 16; j++) {
            const int q = p[j] >> shift;
            sum += (Residual ? q & 3 : (q & 15) * 4 - 32) * a[j];
        }
#endif
        total += sum * h.scale[g];
    }
    return total;
#endif
}

// Match oxe_vl_q6k.inc: one rounded multiplier, SCVTF, FMUL, FADD
// from +0, in increasing block order. A volatile product forbids FMA.
static inline float multiplier(uint16_t bits, float d) {
    _Float16 half;
    std::memcpy(&half, &bits, 2);
    return float(half) * d;
}
static inline float step(float acc, int dot, float scale) {
    volatile float product = float(dot) * scale;
    return acc + product;
}

#ifdef KERNELS_SYS_PLANE_ASM
struct ScanLane {
    const Activation *x;
    Hit *best, *requested;
    int count;
    const Scratch::Bounds *sums;
    int *partial;
};
static_assert(sizeof(ScanLane) == 48 && offsetof(ScanLane, sums) == 32);
extern "C" int oxe_plane_scan(const High *, const Low *, const ScanLane *, int, int, int, int, int);
struct Endpoints { float lower, upper; };
static_assert(sizeof(Scratch::Bounds) == 64 && sizeof(Hit) == 8);
extern "C" Endpoints oxe_plane_interval(const High *, int, const Activation *, const Scratch::Bounds *, int *);
extern "C" float oxe_plane_refine(const High *, int, const Activation *, const int *, const Low *);
extern "C" void oxe_plane_insert(Hit *, int, float, int);
#endif

static bool interval(const High *row, int blocks, const Lane &lane, const Scratch::Bounds *sums, int *partial,
                     float &upper) {
#ifdef KERNELS_SYS_PLANE_ASM
    // Once an endpoint overflows, it remains nonfinite under every subsequent add.
    auto [l, u] = oxe_plane_interval(row, blocks, lane.x, sums, partial);
    if (!std::isfinite(l) || !std::isfinite(u)) return false;
#else
    float l = 0, u = 0;
    for (int b = 0; b < blocks; b++) {
        const High &h = row[b];
        const auto &x = lane.x[b];
        int left = 0, right = 0;
        for (int g = 0; g < 16; g++) {
            // 0 <= residual <= 3, so its dot lies in [3*A-,3*A+].
            const int m = h.scale[g] * sums[b].minus[g], p = h.scale[g] * sums[b].plus[g];
            left += std::min(m, p);
            right += std::max(m, p);
        }
        partial[b] = dot<false>(h, nullptr, x);
        const float d = multiplier(h.d, x.d);
        if (d < 0) std::swap(left, right);
        // Each rounded operation is monotone in its ordered operands.
        // Induction encloses the *rounded kernel*, even at cancellation
        // and gradual underflow. Expand the final endpoints out one ULP.
        l = step(l, partial[b] + left, d);
        u = step(u, partial[b] + right, d);
        if (!std::isfinite(l) || !std::isfinite(u)) return false;
    }
#endif
    upper = std::nextafter(u, INFINITY);
    return std::isfinite(upper) && std::isfinite(std::nextafter(l, -INFINITY));
}

static void insert(Hit *best, int k, Hit hit) {
#ifdef KERNELS_SYS_PLANE_ASM
    oxe_plane_insert(best, k, hit.score, hit.id);
#else
    int pos = k;
    while (pos && (hit.score > best[pos - 1].score ||
                   (hit.score == best[pos - 1].score && hit.id < best[pos - 1].id))) {
        if (pos < k) best[pos] = best[pos - 1];
        --pos;
    }
    if (pos < k) best[pos] = hit;
#endif
}

// Seeds are optional draft/recent IDs. Exact ties still use earliest row,
// independent of seed order. Merge workers with insert in partition order.
// A watched row is evaluated even when every lane would otherwise skip it.
static bool select(const Head &w, int begin, int end, Lane *lanes, int nl, int k, Scratch &scratch,
                   Traffic &traffic, int draft = -1, int recent = -1) {
    if (!supported() || !w.high || !w.low || !lanes || w.blocks < 1 || w.blocks > max_blocks || nl < 1 ||
        nl > max_lanes || begin < 0 || end > w.rows || begin >= end || k < 1 || k > end - begin)
        return false;
    traffic = {};
    for (int i = 0; i < nl; i++) {
        auto &lane = lanes[i];
        if (!lane.x || !lane.best || lane.count < 0 || (lane.count && !lane.requested)) return false;
        for (int j = 0; j < lane.count; j++) {
            const int id = lane.requested[j].id;
            if (id < begin || id >= end) return false;
        }
        std::fill_n(lane.best, k, Hit{-INFINITY, -1});
        for (int b = 0; b < w.blocks; b++) {
            auto &s = scratch.sums[i][b];
            s = {};
            for (int j = 0; j < 256; j++) {
                const int a = lane.x[b].qs[j];
#ifdef KERNELS_SYS_PLANE_ASM
                s.center[j / 16] += 3 * a;
                s.radius[j / 16] += 3 * std::abs(a);
#else
                (a < 0 ? s.minus : s.plus)[j / 16] += 3 * a;
#endif
            }
            // The standard ARM 8x8 kernel uses bsums for its -32 bias.
            // quantize_row_q8_K_ref leaves bsums unset on all-zero blocks.
            if (lane.x[b].d != 0)
                for (int g = 0; g < 16; g++)
#ifdef KERNELS_SYS_PLANE_ASM
                    if (s.center[g] != 3 * lane.x[b].bsums[g]) return false;
#else
                    if (s.minus[g] + s.plus[g] != 3 * lane.x[b].bsums[g]) return false;
#endif
        }
    }
#ifdef KERNELS_SYS_PLANE_ASM
    // Hide random low-line latency behind the following high rows. With
    // one unseeded lane the other partial slots are free. A stale kth
    // score can only admit extra rows. Fill k locally before sharing.
    if (nl == 1 && !lanes[0].count && draft < 0 && recent < 0 && k <= 2) {
        auto &lane = lanes[0];
        int ids[max_lanes], pending = 0;
        auto drain = [&]() {
            for (int i = 0; i < pending; ++i) {
                const size_t off = size_t(ids[i]) * w.blocks;
                float score = oxe_plane_refine(w.high + off, w.blocks, lane.x, scratch.partial[i], w.low + off);
                if (!std::isfinite(score)) return false;
                insert(lane.best, k, {score, ids[i]});
            }
            traffic.low_blocks += uint64_t(pending) * w.blocks;
            pending = 0;
            return true;
        };
        traffic.high_blocks = uint64_t(end - begin) * w.blocks;
        constexpr float limit = std::numeric_limits<float>::max();
        float shared_floor = -INFINITY;
        int next_exchange = begin;
        for (int base = begin; base < end;) {
            float floor = lane.best[k - 1].score;
            const bool seed = floor == -INFINITY;
            if (!seed && lane.shared && base >= next_exchange) {
                shared_floor = lane.shared->exchange_max(floor);
                next_exchange = base + std::min(256, end - base);
            }
            floor = std::max(floor, shared_floor);
            // nextafter(upper,+inf) >= floor iff upper >= predecessor(floor).
            const float cutoff = std::nextafter(floor, -INFINITY);
            const int stop = base + std::min(seed ? k : 32, end - base);
            for (int id = base; id < stop; ++id) {
                const size_t off = size_t(id) * w.blocks;
                auto [l, u] = oxe_plane_interval(w.high + off, w.blocks, lane.x, scratch.sums[0],
                                                 scratch.partial[pending]);
                if (!(l > -limit && u < limit)) return false;
                if (u < cutoff) continue;
                for (int b = 0; b < w.blocks; ++b)
                    __builtin_prefetch(w.low + off + b, 0, 3);
                ids[pending++] = id;
                if (pending == 16 && !drain()) return false;
            }
            if (!drain()) return false;
            base = stop;
        }
        return true;
    }
    // Unshared multi-lane or watched partitions can use the assembly scan.
    if (nl <= 16 && draft < 0 && recent < 0 &&
        std::none_of(lanes, lanes + nl, [](const Lane &l) { return l.shared; })) {
        ScanLane scan[max_lanes];
        for (int i = 0; i < nl; ++i) {
            auto &l = lanes[i];
            scan[i] = {l.x, l.best, l.requested, l.count, scratch.sums[i], scratch.partial[i]};
        }
        size_t off = size_t(begin) * w.blocks;
        int refined = oxe_plane_scan(w.high + off, w.low + off, scan, nl, w.blocks, k, begin, end);
        if (refined < 0) return false;
        traffic = {uint64_t(end - begin) * w.blocks, uint64_t(refined) * w.blocks};
        return true;
    }
#endif
    // With sharing, only the ordered merge of all workers is top-k.
    // Keep at least k local results to make the merge unconditional.
    float floor[max_lanes];
    std::fill_n(floor, nl, -INFINITY);
    auto visit = [&](int id, bool seed) {
        const size_t off = size_t(id) * w.blocks;
        const High *h = w.high + off;
        traffic.high_blocks += w.blocks;
        uint32_t survivors = 0;
        for (int i = 0; i < nl; i++) {
            float upper;
            if (!interval(h, w.blocks, lanes[i], scratch.sums[i], scratch.partial[i], upper)) return false;
            const float local = lanes[i].best[k - 1].score;
            bool fetch = seed || local == -INFINITY || upper >= std::max(local, floor[i]);
            for (int j = 0; !fetch && j < lanes[i].count; j++)
                fetch = id == lanes[i].requested[j].id;
            if (fetch) survivors |= 1u << i;
        }
        if (!survivors) return true;
        traffic.low_blocks += w.blocks;
        // Read shared residuals once from the mapped plane. Each refinement
        // uses the same aligned, bounded L1 tile and its own high partials.
        const Low *low = w.low + off;
        if (survivors & (survivors - 1)) {
            std::memcpy(scratch.shared_low, low, w.blocks * sizeof(Low));
            low = scratch.shared_low;
        }
        while (survivors) {
            const int i = __builtin_ctz(survivors);
            survivors &= survivors - 1;
            auto &lane = lanes[i];
#ifdef KERNELS_SYS_PLANE_ASM
            float score = oxe_plane_refine(h, w.blocks, lane.x, scratch.partial[i], low);
#else
            float score = 0;
            for (int b = 0; b < w.blocks; b++) {
                const auto &x = lane.x[b];
                int full = scratch.partial[i][b] + dot<true>(h[b], low + b, x);
                score = step(score, full, multiplier(h[b].d, x.d));
            }
#endif
            if (!std::isfinite(score)) return false;
            for (int j = 0; j < lane.count; j++)
                if (id == lane.requested[j].id) lane.requested[j].score = score;
            insert(lane.best, k, {score, id});
        }
        return true;
    };
    if (draft >= begin && draft < end && !visit(draft, true)) return false;
    if (recent != draft && recent >= begin && recent < end && !visit(recent, true)) return false;
    for (int base = begin; base < end;) {
        for (int i = 0; i < nl; i++)
            if (lanes[i].shared) floor[i] = lanes[i].shared->exchange_max(lanes[i].best[k - 1].score);
        const int stop = base + std::min(256, end - base);
        for (int id = base; id < stop; id++)
            if (id != draft && id != recent && !visit(id, false)) return false;
        base = stop;
    }
    return true;
}
} // namespace plane_head
