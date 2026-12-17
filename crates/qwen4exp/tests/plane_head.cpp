// Run with tools/tsunami4/plane_survival.py. This binary alone retains both
// layouts to shadow every selection. No graph or GGUF loader dependencies.
#include <cstdint>
#include <sys/syscall.h>
constexpr uint64_t trace_tag = 0x54354136;

#ifdef PLANE_QEMU_PLUGIN
// Host side of --trace-lines. Compile separately from the ARM test. The
// single-vCPU guest announces regions through unused getpid arguments.
// Record guest loads, including unaligned vector loads crossing a line.
// No load instrumentation in the target dot or selection loops.
#include <qemu-plugin.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

int qemu_plugin_version = QEMU_PLUGIN_VERSION;
struct Region {
    uint64_t base = 0, size = 0;
    std::vector<uint8_t> seen;
    void reset(uint64_t address, uint64_t bytes) {
        base = address;
        size = bytes;
        seen.assign(((base % 64) + bytes + 63) / 64, 0);
    }
    void load(uint64_t address, unsigned bytes) {
        if (address - base >= size) return;
        if (bytes > size - (address - base)) std::abort();
        seen[address / 64 - base / 64] = 1;
        seen[(address + bytes - 1) / 64 - base / 64] = 1;
    }
    size_t lines() const { return std::count(seen.begin(), seen.end(), 1); }
};
static Region full, high, low;
static bool tracing;
static uint64_t instructions;
static void count_instruction(unsigned, void *) {
    if (tracing) ++instructions;
}
static void on_read(unsigned, qemu_plugin_meminfo_t info, uint64_t addr, void *) {
    if (!tracing) return;
    unsigned bytes = 1u << qemu_plugin_mem_size_shift(info);
    if (bytes > 64) std::abort();
    full.load(addr, bytes);
    high.load(addr, bytes);
    low.load(addr, bytes);
}
static void translate(qemu_plugin_tb *tb, void *) {
    for (size_t i = 0; i < qemu_plugin_tb_n_insns(tb); i++) {
        qemu_plugin_register_vcpu_insn_exec_cb(qemu_plugin_tb_get_insn(tb, i), count_instruction,
                                               QEMU_PLUGIN_CB_NO_REGS, nullptr);
        qemu_plugin_register_vcpu_mem_cb(qemu_plugin_tb_get_insn(tb, i), on_read,
                                         QEMU_PLUGIN_CB_NO_REGS, QEMU_PLUGIN_MEM_R, nullptr);
    }
}
static void marker(unsigned, int64_t, uint64_t tag, uint64_t a, uint64_t b, uint64_t c,
                   uint64_t blocks, uint64_t expected, uint64_t, uint64_t, void *) {
    if (tag != trace_tag) return;
    if (tracing && a) {
        std::fprintf(stderr, "%s instructions %llu\n", a == 1 ? "GEMV" : "planes",
                     (unsigned long long)instructions);
        instructions = 0;
    } else if (blocks) {
        if (tracing || blocks > (512u << 20) / 210 || c % 64) std::abort();
        full.reset(a, blocks * 210);
        high.reset(b, blocks * 146);
        low.reset(c, blocks * 64);
        instructions = 0;
        tracing = true;
    } else {
        if (!tracing) std::abort();
        tracing = false;
        const size_t f = full.lines(), h = high.lines(), l = low.lines();
        std::fprintf(stderr, "weight-lines %zu %zu %zu\n", f, h, l);
        if (f != full.seen.size() || h != high.seen.size() || l != expected) std::abort();
    }
}
int qemu_plugin_install(qemu_plugin_id_t id, const qemu_info_t *, int, char **) {
    qemu_plugin_register_vcpu_tb_trans_cb(id, translate, nullptr);
    qemu_plugin_register_vcpu_syscall_cb(id, marker, nullptr);
    return 0;
}
#else
#include "../csrc/q5_screen.inc"
#include "../csrc/async_plane.h"
#include <future>
#include "../../kernels-sys/csrc/oxe_plane_head.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <numeric>
#include <random>
#include <thread>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>
#ifdef __aarch64__
#define KERNELS_SYS_Q4K_ASM
#define KERNELS_SYS_Q6K_ASM
#include "oxe_shim.cpp"
#endif
using namespace plane_head;
using std::vector;
#define CHECK(c)                                                                                             \
    do {                                                                                                     \
        if (!(c)) {                                                                                          \
            fprintf(stderr, "failed line %d: %s\n", __LINE__, #c);                                           \
            std::abort();                                                                                    \
        }                                                                                                    \
    } while (0)

static bool same(float a, float b) { return std::memcmp(&a, &b, 4) == 0; }
static void sums(Activation &a) {
    for (int g = 0; g < 16; g++)
        a.bsums[g] = std::accumulate(a.qs + 16 * g, a.qs + 16 * g + 16, 0);
}

// Independent GGUF decode (four columns of 32) with the ARM block schedule.
static float reference(const uint8_t *raw, const Activation *x, int blocks) {
    float result = 0;
    for (int b = 0; b < blocks; b++, raw += 210) {
        int total = 0;
        for (int half = 0; half < 2; half++)
            for (int col = 0; col < 4; col++) {
                const int offset = half * 128 + col * 32;
#if defined(__SSSE3__)
                // Independent full GGUF dot, including the reference -32 bias.
                // At most 2*63*128 per PMADDUBSW pair.
                for (int j = 0; j < 32; j += 16) {
                    auto l = _mm_loadu_si128((const __m128i *)(raw + half * 64 + (col % 2) * 32 + j));
                    auto h = _mm_loadu_si128((const __m128i *)(raw + 128 + half * 32 + j));
                    l = _mm_and_si128(_mm_srli_epi16(l, col / 2 * 4), _mm_set1_epi8(15));
                    h = _mm_and_si128(_mm_srli_epi16(h, col * 2), _mm_set1_epi8(3));
                    auto q = _mm_or_si128(l, _mm_slli_epi16(h, 4));
                    auto a = _mm_loadu_si128((const __m128i *)(x[b].qs + offset + j));
                    auto v = _mm_madd_epi16(_mm_maddubs_epi16(q, a), _mm_set1_epi16(1));
                    v = _mm_hadd_epi32(v, v);
                    int g = (offset + j) / 16;
                    total +=
                        (_mm_cvtsi128_si32(_mm_hadd_epi32(v, v)) - 32 * x[b].bsums[g]) * int8_t(raw[192 + g]);
                }
#else
                for (int j = 0; j < 32; j++) {
                    const int l = raw[half * 64 + (col % 2) * 32 + j] >> (col / 2 * 4);
                    const int h = raw[128 + half * 32 + j] >> (col * 2);
                    const int q = (l & 15) + 16 * (h & 3) - 32;
                    total += q * x[b].qs[offset + j] * int8_t(raw[192 + (offset + j) / 16]);
                }
#endif
            }
        _Float16 d;
        std::memcpy(&d, raw + 208, 2);
        volatile float prod = float(total) * (float(d) * x[b].d);
        result += prod;
    }
    return result;
}

struct Fixture {
    int rows, nb;
    vector<uint8_t> raw;
    vector<High> hi;
    vector<Low> lo;
    Head w{};
#ifdef __aarch64__
    vector<block_q6_Kx8> repack;
#endif
    Fixture(int n, int b) : rows(n), nb(b), raw(size_t(n) * b * 210), hi(size_t(n) * b), lo(hi.size()) {}
    void prepare() {
        CHECK(pack(w, raw.data(), raw.size(), rows, nb, hi.data(), lo.data(), hi.size()));
        for (size_t j = 0; j < hi.size(); j++) {
            uint8_t back[210];
            transpose<true>(nullptr, hi[j], lo[j], back);
            CHECK(!std::memcmp(back, raw.data() + 210 * j, 210));
        }
#ifdef __aarch64__
        repack.resize(hi.size() / 8);
        CHECK(!oxe_repack_q6_K_8x8(raw.data(), repack.data(), rows, nb * 256));
#endif
    }
    void exhaustive(const Activation *x, float *out, int begin, int end) const {
#ifdef __aarch64__
        ggml_gemv_q6_K_8x8_q8_K(nb * 256, out + begin, 0, repack.data() + begin / 8 * nb, x, 1, end - begin);
#else
        for (int j = begin; j < end; j++)
            out[j] = reference(raw.data() + size_t(j) * nb * 210, x, nb);
#endif
    }
};

static void verify(const float *scores, int n, const Hit *best, int k) {
    for (int i = 0; i < k; i++) {
        CHECK(best[i].id >= 0 && best[i].id < n && same(scores[best[i].id], best[i].score));
        if (i)
            CHECK(best[i - 1].score > best[i].score ||
                  (best[i - 1].score == best[i].score && best[i - 1].id < best[i].id));
    }
    int ahead = 0;
    for (int j = 0; j < n; j++) {
        CHECK(std::isfinite(scores[j]));
        ahead += scores[j] > best[k - 1].score || (scores[j] == best[k - 1].score && j < best[k - 1].id);
    }
    CHECK(ahead == k - 1);
}

// The bottom bit of a single weight moves the winner by exactly one ULP.
// Seed winners in reverse ID order, and request an otherwise prunable score.
static void boundary(Scratch &scratch) {
    Fixture f(8, 2);
    for (int id = 0; id < 8; id++)
        for (int b = 0; b < 2; b++) {
            auto p = f.raw.data() + 210 * (2 * id + b);
            p[128] = 2;
            p[0] = b == 0 ? (id < 3) : (id == 1 || id == 2);
            p[192] = 1;
            p[209] = 0x3c;
        }
    f.prepare();
    Activation x[2]{};
    x[0].d = 1;
    x[1].d = 0x1p-23f;
    for (auto &a : x) {
        a.qs[0] = 1;
        sums(a);
    }
    float scores[8];
    f.exhaustive(x, scores, 0, 8);
    CHECK(scores[0] == 1 && scores[1] == std::nextafter(1.0f, 2.0f) && scores[2] == scores[1]);
    Hit best[2];
    Hit requested[] = {{NAN, 6}, {NAN, 5}};
    Lane lane{x, best, requested, 2};
    Traffic traffic;
    CHECK(plane_head::select(f.w, 0, 8, &lane, 1, 2, scratch, traffic, 2, 1));
    verify(scores, 8, best, 2);
    CHECK(best[0].id == 1 && best[1].id == 2 && same(requested[0].score, scores[6]) &&
          same(requested[1].score, scores[5]));

    // Validate every binary16 payload, including signed zeros and NaN bits.
    uint8_t src[210]{}, dst[210];
    High h;
    Low l;
    for (int d = 0; d < 65536; d++) {
        src[208] = d;
        src[209] = d >> 8;
        transpose<false>(src, h, l, nullptr);
        transpose<true>(nullptr, h, l, dst);
        CHECK(!std::memcmp(src, dst, 210));
    }
}

// Make an entire page of pruned low lines inaccessible. Any eager low load
// faults, even if software accounting would have reported a perfect skip.
static void guarded(Scratch &scratch) {
    long page = sysconf(_SC_PAGESIZE);
    CHECK(page >= 4096 && page <= 65536 && page % 64 == 0);
    int n = page / 64;
    vector<Low> storage(3 * n);
    uintptr_t base = reinterpret_cast<uintptr_t>(storage.data());
    Low *lo = storage.data() + ((page - base % page) % page) / 64;
    vector<High> hi(2 * n);
    hi[0].d = 0x3c00;
    hi[0].h[0][0] = 9;
    hi[0].scale[0] = 1;
    Activation x{};
    x.d = 1;
    x.qs[0] = 1;
    sums(x);
    Hit best;
    Lane lane{&x, &best};
    Head head{hi.data(), lo, 2 * n, 1};
    Traffic t;
    CHECK(!mprotect(lo + n, page, PROT_NONE));
    CHECK(plane_head::select(head, 0, 2 * n, &lane, 1, 1, scratch, t));
    CHECK(!mprotect(lo + n, page, PROT_READ | PROT_WRITE));
    CHECK(best.id == 0 && best.score == 4 && t.low_blocks == 1);
}

static void test() {
    auto scratch = std::make_unique<Scratch>();
    boundary(*scratch);
    guarded(*scratch);
    std::mt19937 rng(8473);
    for (int q = -32; q < 32; q++)
        for (int a = -128; a < 128; a++) {
            int p = ((q + 32) / 4 * 4 - 32) * a;
            CHECK(p + 3 * std::min(0, a) <= q * a && q * a <= p + 3 * std::max(0, a));
        }
    uint64_t skipped = 0, checked = 0;
    int near = 0;
    for (int trial = 0; trial < 10048; trial++) {
        const int mode = trial % 8, n = trial % 97 == 0 ? 48 : 8, nb = trial < 80 || trial % 61 == 0 ? 8 : 1 + trial % 3;
        const int nl = trial < 80 ? 1 + trial / 5 : trial % 101 == 0 ? 16 : trial % 73 == 0 ? 8 : trial % 57 == 0 ? 3 : 1;
        const int k = 1 + trial % 5;
        Fixture f(n, nb);
        for (auto &c : f.raw)
            c = rng();
        for (size_t i = 0; i < f.hi.size(); i++) {
            auto p = f.raw.data() + 210 * i;
            p[209] = (p[209] & 128) | (rng() % 124);
            if (mode == 1 || mode == 2) std::memset(p, (i / nb == 0 ? 0 : 255), 192);
            if (mode == 3) p[209] = 0;
            if (mode == 4) std::fill_n(p + 192, 16, 128);
            if (mode == 5) p[209] = 0x3c;
        }
        if (mode == 6 || mode == 7) {
            for (int j = 1; j < n; j++)
                std::memcpy(f.raw.data() + j * nb * 210, f.raw.data(), nb * 210);
            if (mode == 7) f.raw[0] ^= 1;
        }
        f.prepare();
        vector<Activation> x(nl * nb);
        for (auto &a : x) {
            for (auto &c : a.qs)
                c = mode == 1 ? -128 : mode == 2 ? 127 : int8_t(rng());
            a.d = std::ldexp(float(int(rng() % 255) - 127), mode == 3 ? -140 : mode == 4 ? 65 : -12);
            if (mode == 5) a.d = -0.0f;
            sums(a);
        }
        vector<Lane> lanes(nl);
        vector<Hit> requests(nl);
        vector<Hit> hits(k * nl);
        vector<float> scores(n * nl);
#ifdef __aarch64__
        vector<float> vl(n * nl);
        vector<float *> out(nl);
        vector<const void *> acts(nl);
        for (int i = 0; i < nl; i++) {
            out[i] = vl.data() + n * i;
            acts[i] = x.data() + nb * i;
        }
        CHECK(oxe_vl_gemv(6, nb * 256, out.data(), f.repack.data(), acts.data(), nl, n));
#endif
        for (int i = 0; i < nl; i++) {
            requests[i] = {NAN, int(rng() % n)};
            lanes[i] = {x.data() + i * nb, hits.data() + i * k, &requests[i], 1};
            f.exhaustive(lanes[i].x, scores.data() + n * i, 0, n);
#ifdef __aarch64__
            CHECK(!std::memcmp(out[i], scores.data() + n * i, n * 4));
#endif
        }
        Traffic t;
        CHECK(plane_head::select(f.w, 0, n, lanes.data(), nl, k, *scratch, t, n - 1, trial % 2 ? n - 1 : 2));
        for (int i = 0; i < nl; ++i) {
            verify(scores.data() + n * i, n, lanes[i].best, k);
            CHECK(same(scores[n*i + requests[i].id], requests[i].score));
            requests[i].score = NAN;
        }
        CHECK(plane_head::select(f.w, 0, n, lanes.data(), nl, k, *scratch, t));
        CHECK(t.high_blocks == f.hi.size() && t.low_blocks <= t.high_blocks);
        skipped += (t.high_blocks - t.low_blocks) / nb;
        for (int i = 0; i < nl; i++) {
            auto &lane = lanes[i];
            auto s = scores.data() + n * i;
            verify(s, n, lane.best, k);
            CHECK(same(s[requests[i].id], requests[i].score));
            for (int j = 0; j < n; j++) {
                float u;
                CHECK(interval(f.hi.data() + j * nb, nb, lane, scratch->sums[i], scratch->partial[i], u));
                CHECK(u >= s[j]);
                checked++;
            }
            if (mode == 7) near += s[0] != s[1];
            // Reorder partitions; test exact ties and the non-tile tail
            // against the same global scores, including shared thresholds.
            if (n == 48) {
                Threshold floor;
                Hit local[5], merged[5];
                std::fill_n(merged, k, Hit{-INFINITY, -1});
                for (int begin : {8, 0}) {
                    Lane part{lane.x, local, nullptr, 0, &floor};
                    CHECK(plane_head::select(f.w, begin, begin ? 48 : 8, &part, 1, k, *scratch, t));
                    for (int rank = 0; rank < k; rank++)
                        insert(merged, k, local[rank]);
                }
                verify(s, n, merged, k);
            }
        }
    }
    CHECK(skipped && near);
    Fixture f(8, 1);
    f.prepare();
    Activation a{};
    Hit best;
    Lane lane{&a, &best};
    Traffic t;
    auto run = [&] { return plane_head::select(f.w, 0, 8, &lane, 1, 1, *scratch, t); };
    CHECK(run() && best.id == 0 && t.low_blocks == 8);
    for (float bad : {NAN, INFINITY, -INFINITY}) {
        a.d = bad;
        CHECK(!run());
    }
    a.d = std::numeric_limits<float>::max();
    f.hi[7].d = 0x7bff;
    CHECK(!run());
    a.d = 1;
    f.hi[7].d = 0;
    a.bsums[0] = 1;
    CHECK(!run());
    a.bsums[0] = 0;
    f.hi[7].d = 0x7e01;
    CHECK(!run());
    f.hi[7].d = 0;
    CHECK(std::fesetround(FE_DOWNWARD) == 0 && !run());
    CHECK(std::fesetround(FE_TONEAREST) == 0 && run());
    CHECK(!pack(f.w, f.raw.data(), 1, 8, 1, f.hi.data(), f.lo.data(), 8));
    printf("10048 cases, %llu upper bounds, %llu rows skipped, %d low-bit perturbations changed scores, zero "
           "false prunes or ID/bit mismatches\n",
           (unsigned long long)checked, (unsigned long long)skipped, near);
}
static Activation quant(const float *x) {
    Activation a{};
    float peak = 0;
    for (int j = 0; j < 256; j++) {
        CHECK(std::isfinite(x[j]));
        if (std::abs(x[j]) > std::abs(peak)) peak = x[j];
    }
    if (peak != 0) {
        const float scale = -127.0f / peak;
        CHECK(std::isfinite(scale));
        for (int j = 0; j < 256; j++)
            a.qs[j] = int8_t(std::nearbyint(x[j] * scale));
        a.d = 1.0f / scale;
        sums(a);
    }
    return a;
}

#include "verify_head.inc"

struct Result {
    uint64_t bytes;
    double full_ms, split_ms, bounds_ms;
    Hit exhaustive[2], selected[2];
};
template <class F> static double timed(F fn) {
    using clock = std::chrono::steady_clock;
    auto start = clock::now();
    fn();
    return std::chrono::duration<double, std::milli>(clock::now() - start).count();
}
template <class F> static void parallel(int count, F fn) {
    vector<std::thread> workers;
    for (int i = 0; i < count - 1; i++)
        workers.emplace_back(fn, i);
    fn(count - 1);
    for (auto &t : workers)
        t.join();
}

static Result replay(const Fixture &f, const Activation *x, int k, int workers, bool reverse, bool local_only) {
    vector<float> scores(f.rows);
    vector<Hit> best(k, Hit{-INFINITY, -1}), local(k * workers);
    vector<Scratch> scratch(workers);
    vector<Traffic> traffic(workers);
    auto range = [&](int i) { return (f.rows / 8 * i / workers) * 8; };
    auto full = [&] {
        parallel(workers, [&](int i) { f.exhaustive(x, scores.data(), range(i), range(i + 1)); });
#ifdef PLANE_TRACE
        syscall(SYS_getpid, trace_tag, 1UL, 0UL, 0UL, 0UL, 0UL);
#endif
    };
    auto split = [&] {
        Threshold threshold;
        parallel(workers, [&](int i) {
            Lane lane{x, local.data() + k * i};
            if (workers > 1 && !local_only) lane.shared = &threshold;
            CHECK(plane_head::select(f.w, range(i), range(i + 1), &lane, 1, k, scratch[i], traffic[i]));
        });
        for (auto h : local)
            insert(best.data(), k, h);
#ifdef PLANE_TRACE
        syscall(SYS_getpid, trace_tag, 2UL, 0UL, 0UL, 0UL, 0UL);
#endif
    };
    Result r{};
#ifdef PLANE_TRACE
    // Count the two disjoint layouts over exactly one paired pass. Exclude
    // repacking, the shadow bounds sweep and any reads by the checker.
    syscall(SYS_getpid, trace_tag, f.repack.data(), f.hi.data(), f.lo.data(), f.hi.size(), 0UL);
#endif
    if (reverse) {
        r.split_ms = timed(split);
        r.full_ms = timed(full);
    } else {
        r.full_ms = timed(full);
        r.split_ms = timed(split);
    }
#ifdef PLANE_TRACE
    syscall(SYS_getpid, trace_tag, 0UL, 0UL, 0UL, 0UL, traffic[0].low_blocks);
#endif
    verify(scores.data(), f.rows, best.data(), k);
    if (k == 2) {
        std::copy_n(best.data(), 2, r.selected);
        std::fill_n(r.exhaustive, 2, Hit{-INFINITY, -1});
        for (int id = 0; id < f.rows; ++id) {
            Hit h{scores[id], id};
            for (auto &slot : r.exhaustive)
                if (h.score > slot.score || (h.score == slot.score && h.id < slot.id))
                    std::swap(slot, h);
        }
        CHECK(!std::memcmp(r.exhaustive, r.selected, sizeof(r.selected)));
    }
    // Independent timed pass with the same activation summaries. Write
    // one bound per row, like the exhaustive kernel writes one score.
    vector<float> upper(f.rows);
    r.bounds_ms = timed([&] {
        parallel(workers, [&](int i) {
            Lane lane{x, nullptr};
            for (int id = range(i); id < range(i + 1); id++)
                CHECK(interval(f.w.high + size_t(id) * f.nb, f.nb, lane, scratch[i].sums[0],
                               scratch[i].partial[0], upper[id]));
        });
    });
    for (int id = 0; id < f.rows; id++)
        CHECK(upper[id] >= scores[id]);
    for (auto t : traffic)
        r.bytes += t.bytes();
    return r;
}

// Exercise the actual immutable mapping, including the last two packing
// tiles. Prefix pages stay demand-zero to keep the fixture small.
static void production() {
    constexpr int n = 128, nb = 8;
    Fixture f(n, nb);
    std::mt19937 rng(43);
    for (auto &b : f.raw) b = rng();
    for (size_t j = 0; j < f.hi.size(); ++j) f.raw[j * 210 + 209] = 0x14;
    f.prepare();
    vector<Activation> x(25 * nb);
    const void *acts[25];
    vector<float> scores(25 * n);
    for (auto &a : x) {
        for (auto &v : a.qs) v = int8_t(rng());
        sums(a);
        a.d = -0.003f;
    }
    for (int i = 0; i < 25; ++i) {
        acts[i] = &x[i * nb];
        f.exhaustive(&x[i * nb], scores.data() + i * n, 0, n);
    }
    for (int rows : {130560, 248320}) {
        size_t bytes = size_t(rows) * 1680;
        auto *src = static_cast<uint8_t *>(mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                                                MAP_ANONYMOUS | MAP_PRIVATE, -1, 0));
        CHECK(src != MAP_FAILED);
        int first = rows - n;
        auto *tail = src + first * 1680;
#ifdef __aarch64__
        std::memcpy(tail, f.repack.data(), n * 1680);
#else
        // Same 8-row interleave as ggml. ARM above uses the real packer.
        for (int i = 0; i < n; ++i)
            for (int b = 0; b < nb; ++b) {
                auto *raw = f.raw.data() + (i * nb + b) * 210;
                auto *p = tail + (i / 8 * nb + b) * 1680;
                int lane = i % 8;
                std::memcpy(p + 2 * lane, raw + 208, 2);
                for (int g = 0; g < 16; ++g) p[16 + 8*g + lane] = raw[192 + g];
                for (int j = 0; j < 192; ++j)
                    p[144 + j / 8 * 64 + 8 * lane + j % 8] = raw[j];
            }
#endif
        CHECK(!oxe_plane_open(src, bytes - 1, rows));
        AsyncPlane plane;
        plane.start(src, bytes, rows, oxe_plane_open, oxe_plane_close);
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(60);
        while (!plane.get() && std::chrono::steady_clock::now() < until)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        auto *head = plane.get();
        CHECK(head);
        CHECK(!munmap(src, bytes));
        OxeHit best[16 * 32];
        for (int nl = 1; nl <= 16; ++nl)
            for (int k : {1, 2, 32}) {
                OxeHit watch[] = {{NAN, first}, {NAN, rows - 1}, {NAN, first + 1}};
                int parents[] = {nl - 1, 0, nl - 1};
                CHECK(oxe_plane_topk(head, first, rows, acts, nl, k, best, watch, parents, 3));
                for (int j = 0; j < 3; ++j)
                    CHECK(same(watch[j].score, scores[parents[j] * n + watch[j].id - first]));
                for (int i = 0; i < nl; ++i) {
                    Hit local[32];
                    for (int j = 0; j < k; ++j) {
                        auto h = best[i*k+j];
                        local[j] = {h.score, h.id - first};
                    }
                    verify(scores.data() + i*n, n, local, k);
                }
            }
        CHECK(oxe_plane_topk(head, 0, rows, acts, 1, 2, best, nullptr, nullptr, 0));
        Hit full[2] = {{0, 0}, {0, 1}};
        for (int i = 0; i < n; ++i) insert(full, 2, {scores[i], first+i});
        for (int i = 0; i < 2; ++i)
            CHECK(best[i].id == full[i].id && same(best[i].score, full[i].score));
        CHECK(!oxe_plane_topk(head, 0, rows, acts, 26, 1, best, nullptr, nullptr, 0));
        // Exercise real concurrent partitions, including ties in the
        // zero prefix and watched rows below a published cutoff. Alternate
        // the query order to catch stale floors between batches.
        for (auto [nl, rank] : {std::pair{1,2}, {8,8}, {16,16}, {2,32}, {25,64}, {1,2}}) {
            const void *queries[25];
            std::copy_n(acts, 25, queries);
            if (nl != 2) std::reverse(queries, queries + 25);
            vector<OxeHit> parts(8 * nl * rank);
            parallel(8, [&](int i) {
                int begin = rows / 8 * i, end = begin + rows / 8;
                OxeHit watched{NAN, begin};
                int parent = nl - 1;
                int count = i == 0 ? 1 : 0;
                CHECK(oxe_plane_topk_global(head, begin, end, queries, nl, rank,
                                             parts.data() + i * nl * rank, &watched, &parent, count));
                if (count) CHECK(watched.score == 0);
            });
            for (int j = 0; j < nl; ++j) {
                vector<Hit> expected(rank), merged(rank, Hit{-INFINITY, -1});
                for (int k = 0; k < rank; ++k) expected[k] = {0, k};
                int lane = (static_cast<const Activation *>(queries[j]) - x.data()) / nb;
                for (int i = 0; i < n; ++i) insert(expected.data(), rank, {scores[lane * n + i], first + i});
                for (int i = 0; i < 8; ++i)
                    for (int k = 0; k < rank; ++k) {
                        auto h = parts[(i * nl + j) * rank + k];
                        insert(merged.data(), rank, {h.score, h.id});
                    }
                CHECK(!std::memcmp(merged.data(), expected.data(), rank * sizeof(Hit)));
            }
        }
        plane.finish();
        printf("%d x 2048 production mapping, local and partitioned top-k through rank 64, lanes 1..25 passed\n", rows);
    }
}

// Explicitly hold conversion open while the caller polls. Also exercise
// destruction while a conversion is still pending and failed opens.
static void async_test() {
    static std::promise<void> gate;
    static int closed = 0;
    static int sentinel;
    auto open = [](const void *, size_t, int) {
        gate.get_future().wait();
        return reinterpret_cast<OxePlane *>(&sentinel);
    };
    auto close = [](OxePlane *p) {
        CHECK(p == reinterpret_cast<OxePlane *>(&sentinel));
        ++closed;
    };
    {
        AsyncPlane plane;
        plane.start(nullptr, 0, 0, open, close);
        plane.start(nullptr, 0, 0, open, close);
        CHECK(!plane.get());
        gate.set_value();
        plane.finish();
        CHECK(!plane.get() && closed == 1);
    }
    {
        AsyncPlane plane;
        plane.start(nullptr, 0, 0, [](const void *, size_t, int) -> OxePlane * {
            return nullptr;
        }, close);
    }
    CHECK(closed == 1);
}

// Args provided by plane_survival.py. Raw post-norm hidden states are read
// in bounded batches. Shape and memory caps also apply to direct invocation.
int main(int argc, char **argv) {
    if (argc == 4 && !std::strcmp(argv[1], "verify")) {
        verify_heads(argv[2], argv[3]);
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "production")) {
        production();
        return 0;
    }
    if (argc == 1) {
        async_test();
        verify_heads();
        test();
        return 0;
    }
    CHECK(argc == 10 || argc == 12);
    const bool packed = argc == 12 && !std::strcmp(argv[10], "q8");
    const bool local_only = argc == 12 && !std::strcmp(argv[11], "local");
    auto number = [](const char *s, long long limit) {
        char *end = nullptr;
        auto v = std::strtoll(s, &end, 10);
        CHECK(end != s && !*end && v >= 0 && v <= limit);
        return v;
    };
    const int rows = number(argv[1], 524288), nb = number(argv[2], max_blocks);
    const int count = number(argv[3], 100000), k = number(argv[4], 256);
    const int workers = number(argv[5], 64), jobs = number(argv[6], 32);
    const auto offset = number(argv[8], 1LL << 44);
    CHECK(nb && rows && rows % 8 == 0 && count && workers && k && jobs && workers * jobs <= 64);
    CHECK(rows / 8 / workers * 8 >= k && size_t(rows) * nb * 210 <= (512u << 20));
#ifdef PLANE_TRACE
    CHECK(workers == 1 && jobs == 1);
#endif
    Fixture f(rows, nb);
    const bool synthetic = std::strcmp(argv[7], "-") == 0;
    std::ifstream vectors;
    std::mt19937 rng(42);
    if (synthetic) {
        for (auto &c : f.raw)
            c = rng();
        for (size_t j = 0; j < f.hi.size(); j++) {
            f.raw[j * 210 + 208] = 0;
            f.raw[j * 210 + 209] = 0x14;
        }
    } else {
        std::ifstream model(argv[7], std::ios::binary);
        CHECK(model.seekg(offset).read((char *)f.raw.data(), f.raw.size()));
        vectors.open(argv[9], std::ios::binary);
        CHECK(vectors);
    }
    f.prepare();
    vector<Activation> acts(nb * jobs);
    vector<float> hidden(nb * 256);
    vector<Result> results(count);
    for (int base = 0; base < count; base += jobs) {
        int width = std::min(jobs, count - base);
        for (int i = 0; i < width; i++) {
            if (packed) {
                CHECK(vectors.read((char *)(acts.data() + i * nb), nb * sizeof(Activation)));
                continue;
            }
            if (synthetic) {
                std::normal_distribution<float> normal;
                for (auto &v : hidden)
                    v = normal(rng);
            } else
                CHECK(vectors.read((char *)hidden.data(), hidden.size() * 4));
            for (int b = 0; b < nb; b++)
                acts[i * nb + b] = quant(hidden.data() + 256 * b);
        }
        parallel(width, [&](int i) {
            results[base + i] = replay(f, acts.data() + i * nb, k, workers, (base + i) % 2, local_only);
        });
        if ((base + width) % 128 == 0) fprintf(stderr, "verified %d/%d\n", base + width, count);
    }
    puts("full_bytes,plane_bytes,full_ms,plane_ms,bounds_ms,full_top2,plane_top2");
    for (auto r : results) {
        printf("%zu,%llu,%.6f,%.6f,%.6f", f.raw.size(), (unsigned long long)r.bytes, r.full_ms, r.split_ms,
               r.bounds_ms);
        for (auto hits : {r.exhaustive, r.selected}) {
            putchar(',');
            if (k == 2)
                for (size_t i = 0; i < sizeof(r.selected); ++i)
                    printf("%02x", reinterpret_cast<const unsigned char *>(hits)[i]);
        }
        putchar('\n');
    }
}
#endif // PLANE_QEMU_PLUGIN
