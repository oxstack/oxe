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

#include "timing.inc"
extern "C" {
using Pack = int(const void *, void *, int64_t, int64_t);
Pack oxe_repack_q3_K_8x8, oxe_repack_q4_K_8x8, oxe_repack_q5_K_8x8, oxe_repack_q6_K_8x8;
using Panel = int(int, int, float *const *, const void *, const void *const *, int, int);
Panel oxe_vl_gemv, lab_vl;
using Pair = void(int, const void *, const void *, const void *const *, float *const *,
                  float *const *, void *const *, int, int);
Pair oxe_w10_lanes, lab_pair;
void oxe_quantize_row_q8_K(const float *, void *, int64_t);
}
int main(int argc, char **argv) {
    start_perf();
    std::mt19937 rng(2345);
    Pack *pack[] = {oxe_repack_q3_K_8x8, oxe_repack_q4_K_8x8,
                    oxe_repack_q5_K_8x8, oxe_repack_q6_K_8x8};
    int sizes[] = {110,144,176,210};
    alignas(64) static uint8_t src[8192*210], packed[8192*210], act[8][8*292];
    struct Output {
        float g[8][2048], u[8][256];
        uint8_t dst[8][584];
    };
    static Output results[2];
    const void *a[8];
    for (int i = 0; i < 8; ++i) {
        float values[2048];
        for (float &z : values) z = (int(rng()%65536)-32768)/32768.f;
        oxe_quantize_row_q8_K(values, act[i], 2048);
        a[i] = act[i];
    }
    for (int type : {3,4,5,6}) {
        if (argc == 3 && type != 4) continue;
        int bytes = sizes[type-3];
        for (auto &x : src) x = rng();
        for (int b = 0; b < 8192; ++b) {
            auto *p = src + b*bytes;
            if (type == 4 || type == 5) p[1] = p[3] = 0x20;
            else p[bytes-1] = 0x20;
        }
        for (bool pair : {false,true}) {
            if (pair && type != 4 && type != 6) continue;
            int k = pair ? 2048 : 512;
            if (pack[type-3](src, packed, 8192*256/k, k)) return 2;
            for (int t : {1,2,3,4,5,6,7,8}) {
                if (argc == 3 && t < 7) continue;
                auto run = [&](int variant, int j) {
                    float *g[8], *u[8];
                    void *dst[8];
                    for (int i = 0; i < t; ++i) {
                        g[i] = results[variant].g[i];
                        u[i] = results[variant].u[i];
                        dst[i] = results[variant].dst[i];
                    }
                    if (pair) {
                        (variant ? lab_pair : oxe_w10_lanes)(type, packed, packed+4096*bytes,
                                                            a, g, u, dst, t, 2);
                    } else if (!(variant ? lab_vl : oxe_vl_gemv)(
                                   type, k, g, packed+(j%2)*4096*bytes, a, t, 2048)) exit(2);
                };
                for (int j = 0; j < (argc == 3 ? 64 : 2); ++j) {
                    if (argc == 3) {
                        if (j < 8) {
                            for (int side = 0; side < 2; ++side) {
                                FILE *f = fopen(argv[side+1], "rb");
                                int len = 4096*bytes;
                                if (!f || fseek(f, j*len, SEEK_SET) ||
                                    fread(src+side*len, 1, len, f) != size_t(len)) return 2;
                                fclose(f);
                            }
                        } else {
                            for (int b = 0; b < 8192; ++b) {
                                auto *p = src+b*bytes;
                                for (int i = 0; i < bytes; ++i) p[i] = rng();
                                p[1] = p[3] = 0x20;
                            }
                        }
                        if (pack[type-3](src, packed, 8192*256/k, k)) return 2;
                        for (int i = 0; i < t; ++i) {
                            float values[2048];
                            for (float &z : values) z = (int(rng()%65536)-32768)/32768.f;
                            oxe_quantize_row_q8_K(values, act[i], 2048);
                        }
                    }
                    memset(results, 0, sizeof(results));
                    run(0, j);
                    run(1, j);
                    if (memcmp(results, results+1, sizeof(Output))) {
                        fprintf(stderr, "panel mismatch Q%d T=%d pair=%d\n", type, t, pair);
                        return 1;
                    }
                }
                char name[32];
                snprintf(name, sizeof(name), "%s_q%d_t%d", pair ? "pair" : "down", type, t);
                bench(name, 2, 8, pair ? 8192 : 4096, bytes, run);
            }
        }
    }
}
