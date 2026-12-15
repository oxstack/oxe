#include <algorithm>
#include <arm_neon.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

struct Act {
    __fp16 d;
    int8_t q[32];
};
struct Weight {
    __fp16 d[4];
    int8_t q[128];
};
struct Pair {
    int8x16_t x[4];
    float32x4_t d;
};
static_assert(sizeof(Act) == 34 && sizeof(Weight) == 136 && sizeof(Pair) == 80);
extern "C" {
using Leaf = void(const Weight *, const Pair *, float *const *, int, int);
Leaf wide8, wide16;
using Run = int(int, float *const *, const void *, const void *const *, int, int);
Run oxe_vl_q80_nlanes, old_dot, new_dot;
void ggml_gemv_q8_0_4x8_q8_0(int, float *, size_t, const void *, const void *, int, int);
}

template <int M>
static void candidate(int nb, const Weight *w, const void *const *y, float *const *s, int nc) {
    Pair pre[64][M / 2];
    if (nb < 1 || nb > 64 || nc < 4 || nc % 4)
        std::abort();
    for (int b = 0; b < nb; b++)
        for (int p = 0; p < M / 2; p++) {
            const auto &a = static_cast<const Act *>(y[2 * p])[b];
            const auto &c = static_cast<const Act *>(y[2 * p + 1])[b];
            auto &v = pre[b][p];
            for (int i = 0; i < 4; i++)
                v.x[i] = vcombine_s8(vld1_s8(a.q + 8 * i), vld1_s8(c.q + 8 * i));
            v.d = vcvt_f32_f16(vzip1_f16(vld1_dup_f16(&a.d), vld1_dup_f16(&c.d)));
        }
    (M == 8 ? wide8 : wide16)(w, pre[0], s, nb, nc / 4);
}

int main() {
    std::mt19937 rng(72);
    for (int nb : {1, 31, 64}) {
        constexpr int nc = 2048;
        std::vector<Weight> w(nb * nc / 4);
        std::vector<Act> a(nb * 16);
        std::vector<float> ref(16 * nc), out(16 * nc);
        const void *y[16];
        float *s[16];
        auto scale = [&] { return (int(rng() % 2049) - 1024) / 32768.f; };
        for (auto &v : w) {
            for (auto &d : v.d)
                d = scale();
            for (auto &q : v.q)
                q = int8_t(rng());
        }
        for (auto &v : a) {
            v.d = scale();
            for (auto &q : v.q)
                q = int8_t(rng());
        }
        for (int i = 0; i < 16; i++) {
            y[i] = a.data() + nb * i;
            s[i] = out.data() + nc * i;
            ggml_gemv_q8_0_4x8_q8_0(nb * 32, ref.data() + nc * i, 0, w.data(), y[i], 1, nc);
        }
        for (int m = 1; m <= 16; ++m)
            for (bool dot : {false, true}) {
                const bool timed = nb == 64 && (m == 1 || m == 4 || m == 8 || m == 16);
                if (!dot && !timed && m != 8 && m != 16)
                    continue;
                auto run = [&](int alt) {
                    if (dot)
                        (alt ? new_dot : old_dot)(nb * 32, s, w.data(), y, m, nc);
                    else if (!alt || m < 8)
                        oxe_vl_q80_nlanes(nb * 32, s, w.data(), y, m, nc);
                    else if (m == 8)
                        candidate<8>(nb, w.data(), y, s, nc);
                    else
                        candidate<16>(nb, w.data(), y, s, nc);
                };
                double t[2][9];
                for (int i = 0; i < 9; i++)
                    for (int j = 0; j < 2; j++) {
                        const int alt = j ^ (i & 1);
                        std::fill(out.begin(), out.end(), 0.f);
                        const int loops = timed ? 24 : 1;
                        auto start = std::chrono::steady_clock::now();
                        for (int n = 0; n < loops; n++)
                            run(alt);
                        t[alt][i] = std::chrono::duration<double, std::micro>(
                                        std::chrono::steady_clock::now() - start)
                                        .count() /
                                    loops;
                        if (memcmp(out.data(), ref.data(), m * nc * sizeof(float))) {
                            std::fprintf(stderr, "mismatch at M=%d K=%d dot=%d alt=%d\n", m, nb * 32, dot, alt);
                            std::abort();
                        }
                    }
                for (auto &v : t)
                    std::sort(v, v + 9);
                if (timed)
                    printf("%s %d %.3f %.3f\n", dot ? "sdot" : "i8mm", m, t[0][4], t[1][4]);
            }
    }
}
