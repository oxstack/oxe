// Compile the original templates here so the same binary can time both paths.
#include "crates/kernels-sys/csrc/oxe_pfg.cpp"
#include "crates/qwen4exp/csrc/pf_kernels.h"
#include <chrono>
#include <random>
#include <cstdio>
#include <cstring>
#include <cassert>

extern "C" {
void pf_dense_q6(const void *, size_t, int8_t *, int16_t *, float *);
void pf_dense_q8(const int8_t *, const int8_t *, size_t, const float *, const float *, float *, ptrdiff_t);
decltype(pf_dense_q8) pf_dense_q8_fma;
}

template <class F> void measure(int seed, const char *name, int reps, F run) {
    for (int i = -2; i < 153; i++) {
        double t[2];
        for (int j = 0; j < 2; j++) {
            int k = (i & 1) ^ j;
            auto s = std::chrono::steady_clock::now();
            for (int l = 0; l < reps; l++)
                run(k);
            t[k] = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - s).count() / reps;
        }
        if (i >= 0)
            printf("%s %d %d %.3f %.3f\n", name, seed, i, t[0], t[1]);
    }
}

void dense() {
    for (int seed : {13, 37, 73}) {
        std::mt19937 rng(seed);
        int8_t x[64 * 256], w[64 * 128];
        float dx[512], dw[256];
        for (auto &v : x)
            v = rng();
        for (auto &v : w)
            v = rng();
        for (auto &v : dx)
            v = float(int(rng())) / 123456789;
        for (auto &v : dw)
            v = float(int(rng())) / 123456789;
        struct Q6 {
            int8_t c[2048];
            int16_t s[512];
            float d[32];
        } o[2]{};
        auto q6 = [&](int k) {
            auto &v = o[k];
            if (k)
                pf_dense_q6(w, 8, v.c, v.s, v.d);
            else
                pf_q6k_decode_row(w, 8, v.c, v.s, 4, v.d, 4);
        };
        measure(seed, "q6", 2048, q6);
        assert(!memcmp(o, o + 1, sizeof(Q6)));
        // Exhaust all half scale encodings and check the untouched stride gaps.
        for (int raw = 0; raw < 65536; raw += 8) {
            for (int j = 0; j < 8; j++) {
                uint16_t h = raw + j;
                memcpy(w + j * 210 + 208, &h, 2);
            }
            q6(0);
            q6(1);
            assert(!memcmp(o, o + 1, sizeof(Q6)));
        }
        for (int f : {0, 1}) {
            float y[2][64]{};
            auto q8 = [&](int k) {
                if (k)
                    (f ? pf_dense_q8_fma : pf_dense_q8)(x, w, 64, dx, dw, y[k], 8);
                else
                    pf_tile8x4_one(x, w, 64, 4, dx, dw, y[k], 8, f);
            };
            measure(seed, f ? "fma" : "q8", 256, q8);
            assert(!memcmp(y, y + 1, sizeof(y[0])));
            const float edge[] = {0.f,      -0.f,      0x1p-149f, -0x1p-126f, 1.f, -1.f, 0x1.fffffep127f,
                                  INFINITY, -INFINITY, NAN};
            for (float e : edge) {
                for (int n : {1, 2, 3, 63, 64}) {
                    float d[512];
                    std::fill_n(d, 512, e);
                    pf_tile8x4_one(x, w, n, 4, d, dw, y[0], 5, f);
                    (f ? pf_dense_q8_fma : pf_dense_q8)(x, w, n, d, dw, y[1], 5);
                    assert(!memcmp(y, y + 1, sizeof(y[0])));
                }
            }
        }
    }
}

extern "C" void oxe_pfg_elem(int, const __fp16 *, const __fp16 *, float *, int);
void attention() {
    for (int seed : {13, 37, 73}) {
        std::mt19937 rng(seed);
        __fp16 a[256 * 16], b[256 * 8];
        for (auto &v : a)
            v = float(int(rng())) / 2147483648.f;
        for (auto &v : b)
            v = float(int(rng())) / 2147483648.f;
        for (int fold : {16, 32}) {
            auto ref = pg_pick(fold, 1);
            float y[2][128];
            auto pg = [&](int k) {
                if (k)
                    oxe_pfg_elem(256, b, a, y[k], fold);
                else
                    ref(256, b, a, y[k]);
            };
            measure(seed, fold == 16 ? "pg16" : "pg32", 128, pg);
            assert(!memcmp(y, y + 1, sizeof(y[0])));
            for (int K = 8; K <= 256; K += 8) {
                for (int edge = 0; edge < 2; edge++) {
                    __fp16 panel[256 * 8];
                    memcpy(panel, b, sizeof panel);
                    if (edge) {
                        constexpr uint16_t bits[] = {0,      0x8000, 1,      0x3ff,  0x400,
                                                     0x7bff, 0xfbff, 0x7c00, 0xfc00, 0x7e00};
                        for (int j = 0; j < K * 8; j += 9)
                            memcpy(panel + j, &bits[(j / 9) % 10], 2);
                    }
                    ref(K, panel, a, y[0]);
                    oxe_pfg_elem(K, panel, a, y[1], fold);
                    assert(!memcmp(y, y + 1, sizeof(y[0])));
                }
            }
        }
    }
}

int main() {
    dense();
    attention();
}
