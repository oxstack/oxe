// Standalone Darwin lab. Fixed dimensions, deterministic data, no model files.
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <arm_neon.h>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <sys/sysctl.h>

extern "C" {
long svl();
void tile(const int8_t *, const int8_t *, int *, int, int);
void transition(int);
float oxe_plane_refine(const void *, int, const void *, const int *, const void *);
float trial_plane_refine(const void *, int, const void *, const int *, const void *);
}

#include "timing.h"

static int8_t a[32][32], b[512][32], ap[2][8][64], bp[32][8][64];
static float af[32][32], bf[512][32], cf[32][512];
static int c[1024][16], d[32][512];

__attribute__((noinline)) void neon(int t, int rows) {
    for (int i = 0; i < t; i += 2)
        for (int j = 0; j < rows; j += 2) {
            auto sum = vdupq_n_s32(0);
            for (int k = 0; k < 32; k += 8)
                sum = vmmlaq_s32(sum, vcombine_s8(vld1_s8(a[i] + k), vld1_s8(a[i + 1] + k)),
                                 vcombine_s8(vld1_s8(b[j] + k), vld1_s8(b[j + 1] + k)));
            vst1_s32(&d[i][j], vget_low_s32(sum));
            vst1_s32(&d[i + 1][j], vget_high_s32(sum));
        }
}

// GDN replay update and unit lower triangular solve over 128 RHS columns.
static float base[128][128], keys[25][128], delta[25][128], result[128][128], ref[128][128];
__attribute__((noinline)) void compiler_row(float *__restrict x, const float *__restrict y, float scale,
                                            float decay) {
    for (int i = 0; i < 128; ++i)
        x[i] = __builtin_fmaf(y[i], scale, x[i] * decay);
}
__attribute__((noinline)) void hand_row(float *x, const float *y, float scale, float decay) {
    for (int i = 0; i < 128; i += 16) {
        asm volatile(R"(
            ldp q0,q1,[%0]
            ldp q2,q3,[%0,#32]
            fmul v0.4s,v0.4s,%3.s[0]
            fmul v1.4s,v1.4s,%3.s[0]
            ldp q4,q5,[%1]
            fmul v2.4s,v2.4s,%3.s[0]
            fmul v3.4s,v3.4s,%3.s[0]
            ldp q6,q7,[%1,#32]
            fmla v0.4s,v4.4s,%2.s[0]
            fmla v1.4s,v5.4s,%2.s[0]
            fmla v2.4s,v6.4s,%2.s[0]
            fmla v3.4s,v7.4s,%2.s[0]
            stp q0,q1,[%0]
            stp q2,q3,[%0,#32]
        )" ::"r"(x + i),
                     "r"(y + i), "w"(scale), "w"(decay)
                     : "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7");
    }
}

template <bool hand> void update(int t, bool wy) {
    memcpy(result, base, sizeof(float) * 128 * (wy ? t : 128));
    for (int i = 0; i < t; ++i)
        if (wy) {
            for (int j = 0; j < i; ++j)
                (hand ? hand_row : compiler_row)(result[i], result[j], -delta[i][j], 1);
        } else {
            for (int j = 0; j < 128; ++j)
                (hand ? hand_row : compiler_row)(result[j], keys[i], delta[i][j], .987f);
        }
}

int main() {
    int ok = 0;
    size_t len = sizeof ok;
    if (sysctlbyname("hw.optional.arm.SME_I8I32", &ok, &len, nullptr, 0) || !ok || svl() != 64)
        return 77;
    std::mt19937 rng(90);
    for (int i = 0; i < 32; ++i)
        for (int k = 0; k < 32; ++k) {
            ap[i / 16][k / 4][4 * (i % 16) + k % 4] = af[i][k] = a[i][k] = int(rng() % 255) - 127;
        }
    for (int j = 0; j < 512; ++j)
        for (int k = 0; k < 32; ++k)
            bp[j / 16][k / 4][4 * (j % 16) + k % 4] = bf[j][k] = b[j][k] = int(rng() % 255) - 127;
    for (auto &row : base)
        for (float &x : row)
            x = float(rng()) / 4294967296.f;
    for (auto &row : keys)
        for (float &x : row)
            x = float(rng()) / 4294967296.f;
    for (auto &row : delta)
        for (float &x : row)
            x = float(rng()) / 4294967296.f;
    static unsigned char hi[8][146], lo[8][64], act[25][8][292];
    static int partial[8];
    static float scores[25], expected[25];
    for (auto &h : hi) {
        for (auto &x : h)
            x = rng();
        h[144] = 0;
        h[145] = 0x3c;
    }
    for (auto &l : lo)
        for (auto &x : l)
            x = rng();
    for (auto &lane : act)
        for (auto &block : lane) {
            for (auto &x : block)
                x = rng();
            float scale = .03125f;
            memcpy(block, &scale, 4);
        }
    for (auto &x : partial)
        x = int(rng() % 100000) - 50000;
    printf("transition,0,%.3f\n", measure(100, [] { transition(1000); }).ns / 1000);
    for (int t : {1, 4, 8, 25}) {
        for (int rows : {16, 512}) {
            int panels = (t + 15) / 16;
            int repeats = rows == 16 ? 10000 : 1000;
            auto sme = measure(repeats, [&] { tile(bp[0][0], ap[0][0], c[0], panels, rows / 16); });
            auto simd = measure(repeats, [&] { neon(t, rows); });
            auto blas = measure(1000, [&] {
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, t, rows, 32, 1, af[0], 32, bf[0],
                            32, 0, cf[0], 512);
            });
            for (int i = 0; i < t; ++i)
                for (int j = 0; j < rows; ++j) {
                    int sum = 0;
                    for (int k = 0; k < 32; ++k)
                        sum += a[i][k] * b[j][k];
                    assert(sum == c[(j / 16) * panels * 16 + i][j % 16] && sum == d[i][j] &&
                           sum == cf[i][j]);
                }
            printf("dot%d,%d,%.3f,%.3f,%.3f\n", rows, t, simd.ns, sme.ns, blas.ns);
        }
        for (bool wy : {false, true}) {
            int count = wy ? 500 : 50;
            auto clang = measure(count, [&] { update<false>(t, wy); });
            memcpy(ref, result, sizeof ref);
            auto hand = measure(count, [&] { update<true>(t, wy); });
            assert(!memcmp(ref, result, sizeof ref));
            printf("%s,%d,%.3f,%.3f\n", wy ? "wy" : "gdn", t, clang.ns, hand.ns);
        }
        auto orig = measure(1000, [&] {
            for (int i = 0; i < t; ++i)
                expected[i] = oxe_plane_refine(hi, 8, act[i], partial, lo);
        });
        auto trial = measure(1000, [&] {
            for (int i = 0; i < t; ++i)
                scores[i] = trial_plane_refine(hi, 8, act[i], partial, lo);
        });
        assert(!memcmp(expected, scores, t * sizeof(float)));
        printf("plane,%d,%.3f,%.3f,%.3f,%.3f\n", t, orig.ns, trial.ns, orig.cycles, trial.cycles);
    }
}
