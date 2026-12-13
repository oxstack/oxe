// Emit a deterministic transcript. Only time native runs (see companion script).
#include "ggml_subset.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace std;
extern "C" {
void oxe_rms_norm_mul_f32(const float *, const float *, float *, int64_t, float);
void oxe_swiglu_f32(int, float *, const float *, const float *);
void oxe_quantize_row_q8_K(const float *, void *, int64_t);
void oxe_quantize_mat_q8_K_4x8(const float *, void *, int64_t);
void oxe_rope_neox_inplace(float *, int, const float *);
void oxe_f32_to_f16(const float *, uint16_t *, int64_t);
void oxe_soft_max_f32(int, float *, const float *, float, const float *, float *);
void oxe_argsort_top_k_f32(const float *, int, int, int32_t *, int32_t *);
float oxe_vec_sum_f32(int, const float *);
void oxe_silu_f32(int, float *, const float *);
void oxe_w4_gdn_gate(const float *, const float *, float *, size_t, const float *, float);
void oxe_w4_lanes(const float **, const float *, void **, size_t, float *, float);
void oxe_w4_rms4(float *, const float *, void *, size_t, float *, const float *, float);
void oxe_w4_gate(const float *, const float *, void *, size_t, float *);
void oxe_w4_gate4(const float *, const float *, void *, size_t, float *);
#define ROPE(name) void oxe_w4_##name(const float *, void *, const float *, size_t, float *)
ROPE(neox_f16);
ROPE(pair_f16);
ROPE(neox_q80);
ROPE(pair_q80);
int oxe_w4_router(const float *, float *, int *, float *, size_t, size_t);
}
static uint32_t seed = 27;
static float wave_sample() {
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    return int32_t(seed) * 0x1p-28f;
}
template <class T> void emit(const vector<T> &v) {
    if (fwrite(v.data(), sizeof(T), v.size(), stdout) != v.size())
        abort();
}
#ifdef KERNELS_SYS_WAVE4
constexpr bool fused = true;
#else
constexpr bool fused = false;
#endif
static int reps;
template <class F> void run(const char *name, bool time, F f) {
    f();
    if (!time || !reps)
        return;
    auto start = chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i)
        f();
    double ns = chrono::duration<double, nano>(chrono::steady_clock::now() - start).count();
    fprintf(stderr, "%-20s %9.1f ns/call\n", name, ns / reps);
}
int main(int argc, char **argv) {
    reps = argc > 1 ? atoi(argv[1]) : 0;
    int hits = 0;
    for (int trial = 1; trial <= 16; ++trial) {
        for (int k : {256, 768, 2048, 4096}) {
            vector<float> x(4 * k), up(4 * k), w(k), tmp(4 * k), tile(256);
            for (auto v : {&x, &up, &w})
                generate(v->begin(), v->end(), wave_sample);
            if (trial == 2)
                fill(x.begin(), x.end(), 0);
            if (trial == 3)
                for (int i = 0; i < 4 * k; ++i)
                    x[i] = i % 2 ? -100.f : 100.f;
            if (trial == 4)
                fill(w.begin(), w.end(), 0);
            if (trial == 5) {
                fill(x.begin(), x.end(), 1.f);
                fill(w.begin(), w.end(), 1.f);
                for (int i = 1; i < k; i += 2)
                    w[i] = -1.f;
            }
            const bool time = trial == 1 && k == 4096;
            vector<uint8_t> out(4 * k / 256 * 292);
            for (bool add : {false, true}) {
                auto src = x;
                auto residual = add ? up.data() : nullptr;
                run(add ? "residual+rms4 4096" : "rms4 4096", time, [&] {
                    if constexpr (fused) {
                        oxe_w4_rms4(src.data(), w.data(), out.data(), k, tile.data(), residual, 1e-6f);
                    } else {
                        if (add)
                            for (int i = 0; i < 4 * k; ++i)
                                src[i] += residual[i];
                        for (int i = 0; i < 4; ++i)
                            oxe_rms_norm_mul_f32(src.data() + i * k, w.data(), tmp.data() + i * k, k, 1e-6f);
                        oxe_quantize_mat_q8_K_4x8(tmp.data(), out.data(), k);
                    }
                });
                emit(src);
                emit(out);
            }
            vector<float> gdn(128);
            run("GDN gate 128", time, [&] {
                if constexpr (fused) {
                    oxe_w4_gdn_gate(up.data(), w.data(), gdn.data(), 128, x.data(), 1e-6f);
                } else {
                    oxe_rms_norm_mul_f32(up.data(), w.data(), tmp.data(), 128, 1e-6f);
                    oxe_silu_f32(128, tile.data(), x.data());
                    for (int i = 0; i < 128; ++i)
                        gdn[i] = tmp[i] * tile[i];
                }
            });
            emit(gdn);
            const float *src[4];
            void *dst[4];
            for (int i = 0; i < 4; ++i) {
                src[i] = x.data() + ((i + 1) % 4) * k;
                dst[i] = out.data() + (3 - i) * k / 256 * 292;
            }
            run("verify RMS 4x4096", time, [&] {
                if constexpr (fused) {
                    oxe_w4_lanes(src, w.data(), dst, k, tile.data(), 1e-6f);
                } else {
                    for (int i = 0; i < 4; ++i) {
                        oxe_rms_norm_mul_f32(src[i], w.data(), tmp.data(), k, 1e-6f);
                        oxe_quantize_row_q8_K(tmp.data(), dst[i], k);
                    }
                }
            });
            emit(out);
            // Force opposite-sign maxima in both orders. The first one
            // selects the signed Q8_K scale in each 256-element block.
            if (trial == 6) {
                fill(x.begin(), x.end(), 1.f);
                for (int i = 0; i < 4 * k; ++i)
                    up[i] = ((i / 256 + i) & 1) ? 1.f : -1.f;
            }
            for (int rows : {4, 1}) {
                out.assign(rows * k / 256 * 292, 0x55);
                run(rows == 4 ? "gate4 4096" : "gate 4096", time, [&] {
                    if constexpr (fused) {
                        (rows == 4 ? oxe_w4_gate4 : oxe_w4_gate)(x.data(), up.data(), out.data(), k,
                                                                 tile.data());
                    } else {
                        oxe_swiglu_f32(rows * k, tmp.data(), x.data(), up.data());
                        (rows == 4 ? oxe_quantize_mat_q8_K_4x8 : oxe_quantize_row_q8_K)(tmp.data(),
                                                                                        out.data(), k);
                    }
                });
                emit(out);
            }
        }
        for (int n : {64, 128, 256})
            for (bool split : {true, false})
                for (bool q : {false, true}) {
                    vector<float> x(n), cs(n), mirror(n);
                    vector<uint16_t> out(q ? n / 32 * 17 : n);
                    generate(x.begin(), x.end(), wave_sample);
                    generate(cs.begin(), cs.end(), wave_sample);
                    if (trial == 2)
                        fill(x.begin(), x.end(), 0);
                    run(split ? (q ? "neox Q8_0 128" : "neox F16 128")
                              : (q ? "pair Q8_0 128" : "pair F16 128"),
                        trial == 1 && n == 128, [&] {
                            if constexpr (fused) {
                                auto fn = q ? (split ? oxe_w4_neox_q80 : oxe_w4_pair_q80)
                                            : (split ? oxe_w4_neox_f16 : oxe_w4_pair_f16);
                                fn(x.data(), out.data(), cs.data(), n, q ? nullptr : mirror.data());
                            } else {
                                mirror = x;
                                if (split)
                                    oxe_rope_neox_inplace(mirror.data(), n, cs.data());
                                else
                                    for (int i = 0; i < n; i += 2) {
                                        mirror[i] = x[i] * cs[i] - x[i + 1] * cs[i + 1];
                                        mirror[i + 1] = x[i] * cs[i + 1] + x[i + 1] * cs[i];
                                    }
                                if (q)
                                    quantize_row_q8_0(mirror.data(), out.data(), n);
                                else
                                    oxe_f32_to_f16(mirror.data(), out.data(), n);
                            }
                        });
                    emit(out);
                    if (!q)
                        emit(mirror);
                }
        for (int n : {16, 64, 256})
            for (int k : {1, 2, 6, 8, 16}) {
                vector<float> x(n), tmp(n), p(n), w(k);
                vector<int> ids(k), scratch(n);
                generate(x.begin(), x.end(), wave_sample);
                if (trial == 2)
                    fill(x.begin(), x.end(), 0);
                if (trial == 3)
                    x[1] = x[3] = 12;
                run("router 256/8", trial == 1 && n == 256 && k == 8, [&] {
                    if constexpr (fused) {
                        if (oxe_w4_router(x.data(), tmp.data(), ids.data(), w.data(), n, k)) {
                            if (trial == 2 || trial == 3)
                                abort();
                            ++hits;
                            return;
                        }
                    }
                    oxe_soft_max_f32(n, p.data(), x.data(), 1, nullptr, tmp.data());
                    oxe_argsort_top_k_f32(p.data(), n, k, ids.data(), scratch.data());
                    for (int j = 0; j < k; ++j)
                        w[j] = p[ids[j]];
                    float sum = max(oxe_vec_sum_f32(k, w.data()), 0x1p-14f);
                    for (float &v : w)
                        v /= sum;
                });
                emit(ids);
                emit(w);
            }
    }
    if constexpr (fused) {
        if (hits < 190)
            abort();
    }
}
