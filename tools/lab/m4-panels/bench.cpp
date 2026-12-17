// Standalone M4 projection lab. Only fixed shapes below reach the kernels.
#include <dispatch/dispatch.h>
#include <sys/sysctl.h>
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace std;
using Clock = chrono::steady_clock;
using Byte = unsigned char;
extern "C" {
size_t lab_svl();
void lab_panel(const void *, const void *, float *, size_t, size_t, size_t, size_t);
int oxe_sme_exact(const float *, const float *, float *, size_t, size_t, size_t, float *);
float oxe_ggml_ops_v86_oxe_vec_dot_f32(int, const float *, const float *);
int oxe_ggml_cpp_v86_oxe_repack_q8_0_4x8(const void *, void *, int64_t, int64_t);
int oxe_ggml_cpp_v86_oxe_vl_q80_nlanes(int, float *const *, const void *,
                                       const void *const *, int, int);
void quantize_row_q8_0(const float *, void *, int64_t);
}

static bool feature(const char *name) {
    int flag = 0;
    size_t size = sizeof(flag);
    return !sysctlbyname(name, &flag, &size, nullptr, 0) && flag;
}

template<class F> static void parallel(int n, F f) {
    if (n == 1) return f(0);
    dispatch_apply_f(n, DISPATCH_APPLY_AUTO, &f, [](void *p, size_t i) {
        (*static_cast<F *>(p))(int(i));
    });
}

// Same bytes as the original Q8_0 matrix. No expanded weight copy at inference.
static void pack(const Byte *src, Byte *dst, int rows, int blocks) {
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < blocks; ++b, src += 34) {
            Byte *panel = dst + (r / 16 * blocks + b) * 544;
            memcpy(panel + r % 16 * 2, src, 2);
            for (int i = 0; i < 8; ++i)
                memcpy(panel + 32 + i * 64 + r % 16 * 4, src + 2 + 4 * i, 4);
        }
    }
}

// Match ordered::Router's sixteen NEON accumulation chains.
static void transpose(const float *src, float *dst, int rows, int k) {
    for (int r = 0; r < rows; ++r)
        for (int i = 0; i < k; ++i)
            dst[(r / 16 * k + i % 4 * (k / 4) + i / 4) * 16 + r % 16] = *src++;
}

static void bench(int k, int n) {
    const bool router = n == 256;
    const int rb = k / 32 * 34;
    mt19937 rng(712);
    auto randomize = [&](float &x) { x = float(int(rng() % 65536) - 32768) / 32768; };
    vector<float> x(25 * k), w(router ? n * k : k), wt(w.size()), xt(32 * k);
    for_each(x.begin(), x.end(), randomize);
    vector<Byte> raw(router ? 0 : n * rb), neon(raw.size()), sme(raw.size());
    vector<Byte> a(25 * rb), ap(32 * rb);
    if (router) {
        for_each(w.begin(), w.end(), randomize);
    } else {
        for (int i = 0; i < n; ++i) {
            for_each(w.begin(), w.end(), randomize);
            quantize_row_q8_0(w.data(), raw.data() + i * rb, k);
        }
        int rc = oxe_ggml_cpp_v86_oxe_repack_q8_0_4x8(raw.data(), neon.data(), n, k);
        assert(rc == 0);
    }
    auto start = Clock::now();
    if (router) transpose(w.data(), wt.data(), n, k);
    else pack(raw.data(), sme.data(), n, k / 32);
    double setup = chrono::duration<double, micro>(Clock::now() - start).count();
    for (int t = 1; t <= 25; ++t) {
        if (t == 2 || t == 3) continue;
        for (int threads : {1, 2, 4, 8}) {
            vector<float> ref(t * n, NAN), out(t * n, NAN);
            vector<float> scratch(threads * (16 * n / threads + 256));
            auto run = [&](bool use_sme) {
                float *y = use_sme ? out.data() : ref.data();
                if (!router) {
                    for (int i = 0; i < t; ++i)
                        quantize_row_q8_0(x.data() + i * k, a.data() + i * rb, k);
                    if (use_sme) pack(a.data(), ap.data(), t, k / 32);
                } else if (use_sme && t > 1) {
                    transpose(x.data(), xt.data(), t, k);
                }
                parallel(threads, [&](int worker) {
                    int rows = n / threads, first = worker * rows;
                    if (router && !use_sme) {
                        for (int i = 0; i < t; ++i)
                            for (int r = first; r < first + rows; ++r)
                                y[i * n + r] = oxe_ggml_ops_v86_oxe_vec_dot_f32(
                                    k, w.data() + r * k, x.data() + i * k);
                    } else if (!use_sme) {
                        float *dst[25];
                        const void *src[25];
                        for (int i = 0; i < t; ++i) {
                            dst[i] = y + i * n + first;
                            src[i] = a.data() + i * rb;
                        }
                        int ok = oxe_ggml_cpp_v86_oxe_vl_q80_nlanes(
                            k, dst, neon.data() + first * rb, src, t, rows);
                        assert(ok);
                    } else {
                        for (int i = 0; i < t; i += 16) {
                            int m = min(16, t - i);
                            if (router) {
                                float *tmp = scratch.data() + worker * (16 * rows + 256);
                                int ok = oxe_sme_exact((m == 1 ? x : xt).data() + i * k,
                                    wt.data() + first * k, tmp, k, rows / 16, m, tmp + 16 * rows);
                                assert(ok);
                                for (int j = 0; j < m; ++j)
                                    copy_n(tmp + j * rows, rows, y + (i + j) * n + first);
                            } else {
                                lab_panel(ap.data() + i * rb, sme.data() + first * rb, y + i * n + first,
                                          k / 32, rows / 16, m, n * sizeof(float));
                            }
                        }
                    }
                });
            };
            vector<double> us[2];
            for (int r = 0; r < 23; ++r) {
                for (int arm : {r % 2, 1 - r % 2}) {
                    auto begin = Clock::now();
                    run(arm);
                    if (r >= 2) us[arm].push_back(chrono::duration<double, micro>(
                        Clock::now() - begin).count());
                }
                assert(all_of(ref.begin(), ref.end(), [](float v) { return isfinite(v); }));
                assert(!memcmp(ref.data(), out.data(), ref.size() * sizeof(float)));
            }
            for (auto &v : us) sort(v.begin(), v.end());
            printf("%d,%d,%d,%d,%.3f,%.3f,%.3f\n", k, n, t, threads, us[0][10], us[1][10], setup);
            fflush(stdout);
        }
    }
}

int main() {
    if (!feature("hw.optional.arm.FEAT_SME") || !feature("hw.optional.arm.FEAT_SME2") ||
        !feature("hw.optional.arm.FEAT_I8MM") || !feature("hw.optional.arm.SME_F32F32") ||
        !feature("hw.optional.arm.SME_I8I32") || lab_svl() != 64) return 77;
    puts("k,n,t,threads,neon_us,sme_us,sme_weight_setup_us");
    bench(2048, 8192);
    bench(2048, 12288);
    bench(4096, 2048);
    bench(2048, 2048);
    bench(2048, 256);
}
