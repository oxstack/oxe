// Standalone Linux AArch64 lab. All data is synthetic.
#include <algorithm>
#include <arm_neon.h>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
using byte = unsigned char;
extern "C" {
using Dot = int(const byte *, const signed char *);
using Fold = void(float *, const float *, const float *, int);
Dot dot_f, dot_gcc, dot_clang, dot_asm;
Fold fold_f, fold_gcc, fold_clang, fold_asm;
void oxe_gated_delta_net_step_f32_x4_from(float *, const float *, const float *, const float *, const float *,
                                          float, float, int64_t, float *, float *);
using Rows = void(int, size_t, const byte *, size_t, const byte *const *, float *const *, size_t);
Rows fg_q2_rows, baseline;
using Gemv = void(int, float *, size_t, const void *, const void *, int, int);
Gemv ggml_gemv_q3_K_8x8_q8_K, ggml_gemv_q4_K_8x8_q8_K, ggml_gemv_q6_K_8x8_q8_K;
int oxe_vl_gemv(int, int, float *const *, const void *, const void *const *, int, int);
void oxf_vec_dot_iq4_nl_q8_0(int, float *, size_t, const void *, size_t, const void *, size_t, int);
void ggml_vec_dot_f32(int, float *, size_t, const float *, size_t, const float *, size_t, int);
void oxe_gated_delta_net_step_f32(float *, const float *, const float *, const float *, float, float, int64_t,
                                  float *, float *);
}
using Clock = std::chrono::steady_clock;
std::mt19937 gen(171);
template <class F> void measure(const char *name, int lanes, size_t bytes, int repeats, F run) {
    run();
    printf("%s %d %zu", name, lanes, bytes);
    for (int i = 0; i < 5; i++) {
        auto t = Clock::now();
        for (int j = 0; j < repeats; j++)
            run();
        printf(" %.6f", std::chrono::duration<double, std::micro>(Clock::now() - t).count() / repeats);
    }
    puts("");
    fflush(stdout);
}

void check(const float *a, const float *b, int n) {
    for (int i = 0; i < n; i++)
        if (!std::isfinite(a[i]) || memcmp(a + i, b + i, 4)) {
            fprintf(stderr, "mismatch %d %a %a\n", i, a[i], b[i]);
            exit(1);
        }
}
// Signed coefficients, same 32-column register blocking as the graph solve.
void fold_neon(float *d, const float *x, const float *c, int n) {
    for (int i = 0; i < 128; i += 32) {
        float32x4_t acc[8];
        for (int j = 0; j < 8; j++)
            acc[j] = vld1q_f32(d + i + 4 * j);
        for (int r = 0; r < n; r++)
            for (int j = 0; j < 8; j++)
                acc[j] = vfmaq_n_f32(acc[j], vld1q_f32(x + 128 * r + i + 4 * j), c[r]);
        for (int j = 0; j < 8; j++)
            vst1q_f32(d + i + 4 * j, acc[j]);
    }
}

void floating() {
    constexpr int N = 128 * 128;
    float s[N], ref[N], a[N], c[N], q[128], k[128], v[128], d[128], o[128], dr[128], ore[128];
    for (auto p : {s, c, q, k, v})
        for (int i = 0; i < ((p == s || p == c) ? N : 128); i++)
            p[i] = (int(gen() % 2001) - 1000) * 0.000031f;
    auto gdn = [&](Fold *fold) {
        for (int i = 0; i < N; i++)
            a[i] = s[i] * expf(-0.031f);
        for (int r = 0; r < 128; r++) {
            float u;
            auto row = a + 128 * r;
            ggml_vec_dot_f32(128, &u, 0, row, 0, k, 0, 1);
            d[r] = (v[r] - u) * 0.7f;
            fold(row, k, d + r, 1);
            ggml_vec_dot_f32(128, &u, 0, row, 0, q, 0, 1);
            o[r] = u * (1.f / sqrtf(128.f));
        }
    };
    auto prod = [&] {
        memcpy(ref, s, sizeof(s));
        oxe_gated_delta_net_step_f32(ref, q, k, v, -0.031f, 0.7f, 128, dr, ore);
    };
    measure("gdn_prod_copy", 1, 0, 1000, prod);
    measure("gdn_prod_x4", 1, 0, 1000,
            [&] { oxe_gated_delta_net_step_f32_x4_from(a, s, q, k, v, -0.031f, 0.7f, 128, d, o); });
    check(a, ref, N);
    check(d, dr, 128);
    check(o, ore, 128);
    Fold *fn[] = {fold_gcc, fold_clang, fold_f, fold_asm, fold_neon};
    const char *names[] = {"gcc", "clang", "fortran", "asm", "neon32"};
    for (int j = 0; j < 4; j++) {
        gdn(fn[j]);
        check(a, ref, N);
        check(d, dr, 128);
        check(o, ore, 128);
        measure(("gdn_" + std::string(names[j])).c_str(), 1, 0, 1000, [&] { gdn(fn[j]); });
    }
    // Unit lower triangular system with signed coefficients and preformed RHS.
    memcpy(ref, s, sizeof(s));
    for (int r = 1; r < 128; r++)
        for (int t = 0; t < r; t++)
            for (int i = 0; i < 128; i++)
                ref[128 * r + i] = std::fma(c[128 * r + t], ref[128 * t + i], ref[128 * r + i]);
    for (int j = 0; j < 5; j++) {
        measure(("wy_" + std::string(names[j])).c_str(), 128, 0, 100, [&] {
            memcpy(a, s, sizeof(s));
            for (int r = 1; r < 128; r++)
                fn[j](a + 128 * r, a, c + 128 * r, r);
        });
        check(a, ref, N);
    }
}

extern "C" {
using Small = int(const byte *, const byte *, int);
Small small_f, small_asm;
void packed_f(int, const byte *, const byte *, int, int *);
}

template <class T> T read_value(const byte *p) {
    T x;
    memcpy(&x, p, sizeof(x));
    return x;
}
float half(const byte *p) { return read_value<__fp16>(p); }

// Keep the final FP reduction in C++ for all integer-kernel variants.
float alternative(int type, const byte *w, const byte *y, int row, bool use_asm) {
    float sum = 0;
    if (type == 42 || type == 20) {
        auto fn = use_asm ? small_asm : small_f;
        for (int b = 0; b < 64; b += 2) {
            float pair = 0;
            for (int j = 0; j < 2; j++) {
                int h = type == 20 ? 1 - j : j;
                auto p = w + 18 * (type == 42 ? b / 2 : b + h);
                auto a = y + 34 * (b + h);
                int dot = fn(p + 2 + (type == 42 ? 8 * h : 0), a + 2, type == 20);
                float scale = half(p) * half(a);
                if (type == 42)
                    sum = std::fma(scale, float(dot), sum);
                else
                    pair = std::fma(scale, float(dot), pair);
            }
            if (type == 20)
                sum += pair;
        }
        return sum;
    }
    for (int b = 0; b < 8; b++, y += 292) {
        float scale = read_value<float>(y);
        if (type == 10) {
            int dot = (use_asm ? dot_asm : dot_f)(w, (const signed char *)y + 4);
            int m = 0;
            for (int j = 0; j < 16; j++)
                m += (w[j] >> 4) * read_value<int16_t>(y + 260 + 2 * j);
            sum = std::fma(scale, std::fma(half(w + 80), float(dot), -half(w + 82) * m), sum);
            w += 84;
        } else {
            int terms[9];
            packed_f(type, w, y + 4, row, terms);
            float factor = scale * half(w + 2 * row);
            if (type == 6)
                sum += factor * terms[0];
            else
                for (int j = 0; j < (type == 4 ? 8 : 1); j++)
                    sum = std::fma(factor, float(terms[j]), sum);
            if (type == 4)
                sum -= scale * half(w + 16 + 2 * row) * terms[8];
            w += 8 * (type == 3 ? 110 : type == 4 ? 144 : 210);
        }
    }
    return sum;
}

int main() {
    floating();
    constexpr int K = 2048, R = 98304;
    std::vector<float> result(4 * R), ref(4 * R);
    byte acts[4][292 * 8];
    const byte *y[4];
    const void *yp[4];
    float *out[4], *expected[4];
    for (int type : {10, 42, 3, 4, 6, 20}) {
        int block = type == 10 ? 84 : type == 42 || type == 20 ? 18 : type == 3 ? 110 : type == 4 ? 144 : 210;
        int stride = block * K / (type == 42 ? 64 : type == 20 ? 32 : 256);
        std::vector<byte> w(R * stride);
        for (auto &b : w)
            b = gen();
        bool packed = type < 10, small = block == 18;
        for (size_t i = 0; i < w.size(); i += block * (packed ? 8 : 1)) {
            int offset = type == 10 ? 80 : 0;
            for (int j = 0; j < (packed ? 8 : 1) * (type == 10 || type == 4 ? 2 : 1); j++)
                w[i + offset + 2 * j + 1] = 44 + gen() % 10;
        }
        for (int l = 0; l < 4; l++) {
            yp[l] = y[l] = acts[l];
            out[l] = result.data() + l * R;
            expected[l] = ref.data() + l * R;
            for (auto &b : acts[l])
                b = gen();
            for (int b = 0; b < (small ? 64 : 8); b++) {
                auto p = acts[l] + b * (small ? 34 : 292);
                if (small) {
                    p[1] = 43 + gen() % 10;
                    continue;
                }
                float f = (gen() % 1000 + 1) * 0.00017f;
                memcpy(p, &f, 4);
                for (int j = 0; j < 16; j++) {
                    int16_t sum = 0;
                    for (int i = 0; i < 16; i++)
                        sum += int8_t(p[4 + 16 * j + i]);
                    memcpy(p + 260 + 2 * j, &sum, 2);
                }
            }
        }
        if (type == 10) {
            auto y0 = (const signed char *)y[0] + 4;
            for (size_t i = 0; i < w.size(); i += 84) {
                int x = dot_gcc(&w[i], y0);
                assert(x == dot_clang(&w[i], y0) && x == dot_f(&w[i], y0) && x == dot_asm(&w[i], y0));
            }
            Dot *dots[] = {dot_gcc, dot_clang, dot_f, dot_asm};
            const char *names[] = {"dot_gcc", "dot_clang", "dot_f", "dot_asm"};
            for (int j = 0; j < 4; j++)
                measure(names[j], 1, w.size(), 1, [&] {
                    for (size_t i = 0; i < w.size(); i += 84)
                        dots[j](&w[i], y0);
                });
        }
        auto gemv = type == 3   ? ggml_gemv_q3_K_8x8_q8_K
                    : type == 4 ? ggml_gemv_q4_K_8x8_q8_K
                                : ggml_gemv_q6_K_8x8_q8_K;
        for (int n : {1, 4}) {
            std::string name = type == 10   ? "q2k"
                               : type == 42 ? "q20"
                               : type == 20 ? "iq4nl"
                                            : "q" + std::to_string(type) + "k";
            if (packed) {
                measure((name + "_single").c_str(), n, w.size(), 1, [&] {
                    for (int l = 0; l < n; l++)
                        gemv(K, expected[l], 0, w.data(), y[l], 1, R);
                });
                measure((name + "_vl").c_str(), n, w.size(), 1, [&] {
                    if (!oxe_vl_gemv(type, K, out, w.data(), yp, n, R))
                        exit(2);
                });
            } else if (type == 20) {
                measure(name.c_str(), n, w.size(), 1, [&] {
                    for (int r = 0; r < R; r++)
                        for (int l = 0; l < n; l++)
                            oxf_vec_dot_iq4_nl_q8_0(K, out[l] + r, 0, &w[r * stride], 0, y[l], 0, 1);
                });
                assert(std::all_of(result.begin(), result.begin() + n * R,
                                   [](float x) { return std::isfinite(x); }));
                memcpy(ref.data(), result.data(), n * R * sizeof(float));
            } else {
                measure((name + "_base").c_str(), n, w.size(), 1,
                        [&] { baseline(type, K, w.data(), R, y, expected, n); });
                measure((name + "_fixed").c_str(), n, w.size(), 1,
                        [&] { fg_q2_rows(type, K, w.data(), R, y, out, n); });
            }
            check(result.data(), ref.data(), n * R);
#ifdef ALTERNATIVES
            for (int mode = 0; mode < (packed ? 1 : 2); mode++) {
                measure((name + (mode ? "_asm" : "_f")).c_str(), n, w.size(), 1, [&] {
                    for (int r = 0; r < R; r++)
                        for (int l = 0; l < n; l++)
                            out[l][r] =
                                alternative(type, &w[(packed ? r / 8 * 8 : r) * stride], y[l], r % 8, mode);
                });
                check(result.data(), ref.data(), n * R);
            }
#endif
        }
    }
}
