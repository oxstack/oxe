// Linux AArch64. Single thread, pinned by the caller.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <random>
#include <linux/perf_event.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

extern "C" {
using Dot = void(int, float *, size_t, const void *, size_t, const void *, size_t, int);
using Slab = void(float *, float *, const float *, const float *, const float *,
                  const float *, float *, float *, float, float, float);
using Rows = void(int, size_t, const uint8_t *, size_t, const uint8_t *const *, float *const *, size_t);
Rows gcc_rows, clang_rows, fg_q2_0_1, fg_q2_0_2, fg_q2_0_3, fg_q2_0_4, fg_q2_0_5, fg_q2_0_6, fg_q2_0_7, fg_q2_0_8;
using Solve = void(float *, const float *, const float *, const float *);
using Score = void(const float *, const float *, float *, float);
Solve gcc_wy, clang_wy, lab_wy;
Score gcc_scores, clang_scores, fg_w3_scores;
Dot gcc_q2, clang_q2, lab_q2;
Slab gcc_slab, clang_slab, fg_w3_slab, lab_slab;
}
static Dot *dots[] = {gcc_q2, clang_q2, lab_q2};
static Slab *slabs[] = {gcc_slab, clang_slab, fg_w3_slab, lab_slab};
static std::mt19937 rng(904);
#include "timing.inc"
struct Result { float state[128*128], y[128], delta[128]; };
static Result ref, out;
alignas(64) static float in[128*128], tmp[128*128], q[128], k[128], val[128];
static void head(int v, Result &r) {
    for (int j = 0; j < 128; j += 4)
        slabs[v](r.state+j*128, tmp+j*128, in+j*128, q, k, val+j,
                 r.y+j, r.delta+j, .981f, .65f, .08838835f);
}
alignas(64) static unsigned char x[4096][18*32], y[68*32];
static void fill(unsigned char *a, int size, int stride) {
    for (int j = 0; j < size; j += stride) {
        uint16_t h = 0x1800 + rng()%8192;
        memcpy(a+j, &h, 2);
        for (int i = 2; i < stride; ++i) a[j+i] = rng();
    }
}
#include "plane.inc"
#include "requant.inc"
#include "q2k.inc"
int main(int argc, char **argv) {
    if (argc != 3) return 2;
    FILE *rows = fopen(argv[1], "rb");
    if (!rows) return 2;
    for (auto &row : x) fill(row, sizeof(row), 18);
    float result[3];
    for (int i = 0; i < 6144; ++i) {
        int n = i < 5120 ? 64*(1+i%32) : 2048;
        if (i < 5120) fill(y, sizeof(y), 34);
        else if (fread(y, 1, sizeof(y), rows) != sizeof(y)) return 2;
        for (int v = 0; v < 3; ++v) {
            dots[v](n, &result[v], 0, x[i%4096], 0, y, 0, 1);
            if (memcmp(result, result+v, 4)) {
                fprintf(stderr, "dot mismatch %d %d\n", i, v);
                return 1;
            }
        }
    }
    rewind(rows);
    for (int i = 3072; i < 4096; ++i) requant(rows, x[i], nullptr);
    rewind(rows);
    constexpr int counts[] = {1, 2, 3, 4, 5, 6, 7, 8};
    Rows *kernels[] = {fg_q2_0_1, fg_q2_0_2, fg_q2_0_3, fg_q2_0_4, fg_q2_0_5, fg_q2_0_6, fg_q2_0_7, fg_q2_0_8};
    const uint8_t *acts[8];
    float *outs[8];
    static uint8_t inputs[8][2176];
    static float dst[8][256], expected[8][256];
    for (int i = 0; i < 8; ++i) {
        acts[i] = inputs[i];
        outs[i] = dst[i];
    }
    auto route = [&](int idx, int v, int blocks, int nrows, int start) {
        Rows *fn = v == 0 ? gcc_rows : v == 1 ? clang_rows : kernels[idx];
        fn(42, blocks*64, x[start], nrows, acts, outs, counts[idx]);
    };
    for (int i = 0; i < 512; ++i) {
        for (auto &input : inputs) {
            if (i < 384) fill(input, sizeof(input), 34);
            else if (fread(input, 1, sizeof(input), rows) != sizeof(input)) return 2;
        }
        for (int idx = 0; idx < 8; ++idx) {
            for (int v = 0; v < 3; ++v) {
                memset(dst, 0xff, sizeof(dst));
                route(idx, v, i < 384 ? 1+i%32 : 32, 8, i*8);
                if (!v) memcpy(expected, dst, sizeof(dst));
                else if (memcmp(expected, dst, sizeof(dst))) {
                    fprintf(stderr, "route mismatch trial=%d T=%d variant=%d\n", i, counts[idx], v);
                    return 1;
                }
            }
        }
    }
    for (int i = 0; i < 2048; ++i) {
        for (auto *a : {in, q, k, val})
            for (int j = 0; j < (a == in ? 128*128 : 128); ++j)
                a[j] = (int(rng()%65536)-32768) / 131072.f;
        head(0, ref);
        for (int v = 1; v < 4; ++v) {
            head(v, out);
            if (memcmp(&ref, &out, sizeof(out))) {
                fprintf(stderr, "slab mismatch %d %d\n", i, v);
                return 1;
            }
        }
    }
    Solve *solve[] = {gcc_wy, clang_wy, lab_wy};
    Score *score[] = {gcc_scores, clang_scores, fg_w3_scores};
    static float delta[3][8192], scores[3][4], tri[4096];
    auto wy = [&](int v, int) {
        memcpy(delta[v], in, sizeof(delta[v]));
        solve[v](delta[v], in+8192, val, tri);
    };
    auto qsa = [&](int v, int) { score[v](in, in+512, scores[v], .125f); };
    for (int i = 0; i < 1024; ++i) {
        for (auto &z : in) z = (int(rng()%65536)-32768) / 65536.f;
        for (auto &z : tri) z = (int(rng()%65536)-32768) / 1048576.f;
        for (int v = 0; v < 3; ++v) {
            wy(v, 0);
            qsa(v, 0);
            if (memcmp(delta[v], delta[0], sizeof(delta[0])) ||
                memcmp(scores[v], scores[0], sizeof(scores[0]))) {
                fprintf(stderr, "WY or QSA mismatch %d %d\n", i, v);
                return 1;
            }
        }
    }
    fprintf(stderr, "6144 dots and 2048 heads matched\n");
    start_perf();
    for (int count : {1,4096})
        bench(count == 1 ? "dot" : "rows", 3, 16384, 32, 86, [&](int v, int j) {
            dots[v](2048, result, 0, x[j%count], 0, y, 0, 1);
        });
    for (int idx = 0; idx < 8; ++idx) {
        char name[16];
        snprintf(name, sizeof(name), "routed%d", counts[idx]);
        bench(name, 3, 32, 256*32, 18+68*counts[idx], [&](int v, int j) {
            route(idx, v, 32, 256, (j%16)*256);
        });
    }
    bench("wy", 3, 128, 1, 3*8192*4+64*4+2016*4, wy);
    bench("scores", 3, 32768, 1, 4112, qsa);
    bench("head", 4, 512, 32, 4096, [](int v, int) { head(v, out); });
    plane(argv[2]);
    rewind(rows);
    q2k(rows);
    fclose(rows);
}
