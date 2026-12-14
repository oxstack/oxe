// Native A/B microbench. Compile via bench.sh so the includes below use
// the original attention implementation and the original Q4 V expansion.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "oxe_pfg.cpp"
#include "pf_kernels.h"
#define FG_WAVE4
#include "flash_v_row.inc"

extern "C" {
using Gemm = void(int, float *, size_t, const void *, const void *, int, int);
Gemm ref_oxe_pf_gemm_q4_K, ref_oxe_pf_gemm_q6_K, ref_oxe_pf_gemm_q8_0;
Gemm oxe_pf_gemm_q4_K, oxe_pf_gemm_q6_K, oxe_pf_gemm_q8_0;
using Mmid = int(int, int, float *const *, const void *, const void *, int, int);
Mmid ref_oxe_pf_mmid_tile, oxe_pf_mmid_tile;
decltype(pf_tile8x4_two) ref_pf_tile8x4_two;
void oxe_wave11_pg(int, const __fp16 *, const __fp16 *, float *, int);
void pf_wave11_v4(const uint8_t *, float *);
}

static constexpr int sizes[] = {64, 256, 512, 1024, 2048};
static void exact(const float *a, const float *b, int n) {
    if (std::memcmp(a, b, n * sizeof(float))) {
        std::fprintf(stderr, "byte parity failed\n");
        std::abort();
    }
}

template<class F>
static void measure(const char *name, int m, bool stream, int loops, int size, F run) {
    std::vector<float> a(size), b(size);
    run(0, a.data());
    run(1, b.data());
    exact(a.data(), b.data(), size);
    double times[2][7];
    for (int i = 0; i < 7; ++i) {
        for (int j = 0; j < 2; ++j) {
            const int t = j ^ (i & 1);
            const auto start = std::chrono::steady_clock::now();
            for (int n = 0; n < loops; ++n) run(t, t ? b.data() : a.data());
            const auto elapsed = std::chrono::steady_clock::now() - start;
            times[t][i] = std::chrono::duration<double, std::micro>(elapsed).count() / loops;
        }
        exact(a.data(), b.data(), size);
    }
    for (auto &r : times) std::sort(r, r + 7);
    std::printf("%s %d %s %.3f %.3f %.4f\n", name, m, stream ? "DRAM" : "L2",
                times[0][3], times[1][3], times[0][3] / times[1][3]);
    std::fflush(stdout);
}

// Random packed codes with finite scales. The Rust tests separately
// exercise real quantization, extreme codes and strided output.
template<class T>
static void scales(uint8_t *p, size_t bytes, int stride, int count) {
    for (size_t i = 0; i + stride <= bytes; i += stride) {
        for (int j = 0; j < count; ++j) {
            T d = (rand() % 201 - 100) * .00071f;
            std::memcpy(p + i + j * sizeof(T), &d, sizeof(T));
        }
    }
}

static void gemms(std::vector<uint8_t> &x) {
    constexpr int N = 64, K = 1024;
    std::vector<uint8_t> w(N * K * 2);
    for (int q : {4, 6, 8}) {
        for (auto &v : w) v = rand();
        scales<__fp16>(w.data(), w.size(), q == 4 ? 1152 : q == 6 ? 1680 : 136, q == 4 ? 16 : q == 6 ? 8 : 4);
        Gemm *fn[] = {q == 4 ? ref_oxe_pf_gemm_q4_K : q == 6 ? ref_oxe_pf_gemm_q6_K : ref_oxe_pf_gemm_q8_0,
                      q == 4 ? oxe_pf_gemm_q4_K : q == 6 ? oxe_pf_gemm_q6_K : oxe_pf_gemm_q8_0};
        if (q == 8) scales<__fp16>(x.data(), x.size(), 136, 4);
        else scales<float>(x.data(), x.size(), 1168, 4);
        for (int m : sizes) for (bool stream : {false, true}) {
            const int rows = stream ? 49152 : m;
            measure(q == 4 ? "Q4" : q == 6 ? "Q6" : "Q8", m, stream, stream ? 1 : 8192/m, rows*N,
                    [&](int t, float *y) {
                for (int i = 0; i < rows; i += m)
                    fn[t](K, y+i*N, N, w.data(), x.data()+i*(q == 8 ? 1088 : 1168), m, N);
            });
        }
        if (q == 8) continue;
        scales<float>(x.data()+512, x.size()-512, 688, 2);
        Mmid *moe[] = {ref_oxe_pf_mmid_tile, oxe_pf_mmid_tile};
        for (int m : sizes) for (bool stream : {false, true}) {
            const int rows = stream ? 49152 : m;
            std::vector<float *> out(m);
            measure(q == 4 ? "MoE4" : "MoE6", m, stream, stream ? 1 : 8192/m, rows*N, [&](int t, float *y) {
                for (int i = 0; i < rows; i += m) {
                    for (int j = 0; j < m; ++j) out[j] = y+(i+j)*N;
                    if (!moe[t](q, K, out.data(), w.data(), x.data()+i*1376, m, N)) std::abort();
                }
            });
        }
    }
}

static void experts(std::vector<uint8_t> &x) {
    int8_t w[4096];
    int16_t sc[256];
    float dx[32], dw[16];
    for (auto &v : w) v = rand();
    for (auto &v : sc) v = rand()%255-127;
    for (auto &v : dx) v = (rand()%201-100)*.00071f;
    for (auto &v : dw) v = (rand()%201-100)*.00031f;
    auto fn = {ref_pf_tile8x4_two, pf_tile8x4_two};
    for (int n : {8, 16}) for (int m : sizes) for (bool stream : {false, true}) {
        const int rows = stream ? 65536 : m;
        measure(n == 8 ? "S32" : "S16", m, stream, stream ? 1 : 65536/m, rows*4, [&](int t, float *y) {
            for (int g = 0; g < rows; g += m) for (int i = g; i < g+m; i += 8)
                fn.begin()[t](reinterpret_cast<int8_t *>(x.data())+i*1024, w, sc, 4, n, 32/n, dx, dw, y+i*4, 4, 1);
        });
    }
}

static void attention(std::vector<uint8_t> &x) {
    scales<__fp16>(x.data(), x.size(), 18, 1);
    // Real attention reuses a 16-row buffer. Check every row before
    // timing so the circular output cannot hide a mismatch.
    alignas(64) float a[256], b[256];
    for (int i = 0; i < 393216; ++i) {
        fg_expand_v<true>(x.data()+i*144, a, 8);
        pf_wave11_v4(x.data()+i*144, b);
        exact(a, b, 256);
    }
    for (int m : sizes) for (bool stream : {false, true}) {
        const int rows = stream ? 393216 : m;
        measure("V4", m, stream, stream ? 1 : 65536/m, 16*256, [&](int t, float *y) {
            for (int g = 0; g < rows; g += m) for (int i = g; i < g+m; ++i) {
                auto dst = y+(i%16)*256;
                if (t) pf_wave11_v4(x.data()+i*144, dst);
                else fg_expand_v<true>(x.data()+i*144, dst, 8);
            }
        });
    }
    std::vector<__fp16> k(32<<20), q(4096);
    for (auto p : {&k, &q}) for (auto &v : *p) v = (rand()%2001-1000)*.0007f;
    for (int fold : {16, 32}) {
        auto ref = pg_pick(fold, 0);
        for (int len = 8; len <= 256; len += 8) {
            ref(len, k.data(), q.data(), a);
            oxe_wave11_pg(len, k.data(), q.data(), b, fold);
            exact(a, b, 128);
        }
        for (int m : sizes) for (bool stream : {false, true}) {
            const int rows = stream ? 131072 : m;
            measure(fold == 16 ? "PG16" : "PG32", m, stream, stream ? 1 : 32768/m, rows*16, [&](int t, float *y) {
                for (int g = 0; g < rows; g += m) for (int i = g; i < g+m; i += 8) {
                    if (t) oxe_wave11_pg(256, k.data()+i*256, q.data(), y+i*16, fold);
                    else ref(256, k.data()+i*256, q.data(), y+i*16);
                }
            });
        }
    }
}

int main() {
    std::vector<uint8_t> x(72<<20);
    for (auto &v : x) v = rand();
    gemms(x);
    experts(x);
    attention(x);
}
