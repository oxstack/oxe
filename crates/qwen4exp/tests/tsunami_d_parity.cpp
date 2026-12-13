// Built by tsunami_d_ab.sh. Use the same graph loop bodies on both sides.
#include <arm_neon.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "tsunami_d_asm.inc"
#include "sigmoid.h"
#include "pv.h"

constexpr int SSM_D = 128, SSM_CONV = 4, GDN_NS = 3, GDN_MAX_TOK = 16;
constexpr int QSA_DBLK = 32, QSA_CH = 64;
struct Panel {
    float16_t vp[QSA_DBLK][64][8], p[1][64][16];
    float alpha[1][16], o[1][256][16];
};
struct Head {
    float st[384], y[128], qk[128];
};
static float x[128], w[512];
static Head a, b;
static Panel pa, pb;
static uint16_t masks[8];
static unsigned seed = 7877;
static unsigned rnd() {
    seed ^= seed << 13;
    seed ^= seed >> 17;
    return seed ^= seed << 5;
}
static float sample(int trial) {
    if (trial < 2) return trial ? -0.f : 0.f;
    if (trial % 4 == 0) {
        constexpr float edge[] = {0.f, -0.f, 0x1p-149f, -0x1p-149f, 0x1p-24f, -0x1p-24f,
                                  0x1p-126f, -0x1p-126f, -80.f, 80.f, 1.f, -1.f};
        return edge[rnd() % 12];
    }
    return (int(rnd() % 65537) - 32768) * (trial % 4 == 1 ? 0x1p-10f : 0x1p-15f);
}

template<bool decode_asm>
__attribute__((noinline)) void head(Head & h, int64_t nt, bool is_qk) {
    constexpr int ch_base = 0, hi_l = 0, ldo = 128, conv_ch = 128;
    constexpr bool save_cin = false, is_tree = false;
    constexpr int ncs = 4;
    struct { int conv = 0; } L;
    struct Tree { int32_t tree_conv_tap[16][4]; } * bar = nullptr;
    float * st = h.st, * out = h.y, * hbuf = h.qk, * cin_buf = nullptr;
    const float * cwf = w, * qkv_loc = x;
#include "gdn.h"
}

template<bool use_asm>
__attribute__((noinline)) void panel(Panel & sc, int64_t n_rb, int c0) {
    const int cb = 0, pbits = 3;
    const uint16_t * blk8_mask = masks;
#define fg_tsunami_d_enabled() use_asm
#include "panel.h"
#undef fg_tsunami_d_enabled
}

static void compare(const void * lhs, const void * rhs, size_t bytes, const char * name, int trial) {
    if (!memcmp(lhs, rhs, bytes)) return;
    auto l = static_cast<const unsigned char *>(lhs), r = static_cast<const unsigned char *>(rhs);
    size_t i = 0;
    while (l[i] == r[i]) ++i;
    std::fprintf(stderr, "%s trial %d byte %zu: %02x != %02x\n", name, trial, i, l[i], r[i]);
    std::exit(1);
}

static void init(int t, int keys, unsigned bits) {
    for (float & v : a.st) v = sample(t);
    for (float & v : w) v = sample(t);
    for (float & v : x) v = sample(t);
    std::memset(a.y, 0x5a, sizeof a.y);
    std::memset(a.qk, 0xa5, sizeof a.qk);
    b = a;
    for (int i = 0; i < 8; ++i) masks[i] = bits & (1u << i) ? 3 : 4;
    for (int i = 0; i < 64; ++i) {
        for (auto & v : pa.p[0][i]) v = i < keys ? sample(t) * (t % 4 == 0 ? 1.f : .01f) : 0;
        for (auto & db : pa.vp) for (auto & v : db[i]) v = i < keys ? sample(t) : 0;
    }
    for (auto & v : pa.alpha[0]) v = sample(t) * .01f;
    for (auto & row : pa.o[0]) for (auto & v : row) v = sample(t);
    pb = pa;
}

template<typename Fn>
static double time_ns(int n, Fn fn) {
    using clock = std::chrono::steady_clock;
    auto start = clock::now();
    for (int i = 0; i < n; ++i) {
        fn();
        asm volatile("" ::: "memory");
    }
    return std::chrono::duration<double, std::nano>(clock::now() - start).count() / n;
}

int main(int argc, char ** argv) {
    if (argc > 1 && !strcmp(argv[1], "off")) return fg_tsunami_d_enabled() ? 1 : 0;
    if (!fg_tsunami_d_enabled()) return 2;
    if (argc > 1) {
        init(3, 64, 255);
        if (!strcmp(argv[1], "trace")) {
            head<false>(a, 1, true);
            head<true>(b, 1, true);
            panel<false>(pa, 8, 1);
            panel<true>(pb, 8, 1);
            return 0;
        }
        for (int i = 0; i < 8; ++i) {
            double g[2], p[2];
            for (int j : {i & 1, 1 - (i & 1)}) {
                g[j] = time_ns(100000, [=] { if (j) head<true>(b, 1, true); else head<false>(a, 1, true); });
                p[j] = time_ns(2000, [=] { if (j) panel<true>(pb, 8, 1); else panel<false>(pa, 8, 1); });
            }
            printf("ns (intrinsics / asm) head %.1f / %.1f   panel %.1f / %.1f\n", g[0], g[1], p[0], p[1]);
        }
        return 0;
    }
    for (int t = 0; t < 640; ++t) {
        int keys = t < 512 ? 64 : 1 + (t % 64);
        init(t, keys, t < 512 ? 255 - t / 2 : 255);
        head<false>(a, 1, t & 1);
        head<true>(b, 1, t & 1);
        compare(&a, &b, sizeof a, "GDN", t);
        panel<false>(pa, (keys + 7) / 8, t & 1);
        panel<true>(pb, (keys + 7) / 8, t & 1);
        compare(&pa, &pb, sizeof pa, "PV", t);
    }
    puts("640 GDN heads and 640 PV panels bit-identical");
}
