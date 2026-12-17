// Linux AArch64. Single thread, pinned by the caller.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <random>
#include <string>
#include <linux/perf_event.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include "timing.inc"
extern "C" {
using Pack = int(const void *, void *, int64_t, int64_t);
Pack oxe_repack_q8_0_4x8, oxe_repack_q3_K_8x8, oxe_repack_q4_K_8x8, oxe_repack_q5_K_8x8, oxe_repack_q6_K_8x8;
using Panel = int(int, int, float *const *, const void *, const void *const *, int, int);
Panel oxe_vl_gemv, lab_vl;
using Pair = void(int, const void *, const void *, const void *const *, float *const *,
                  float *const *, void *const *, int, int);
Pair oxe_w10_lanes, lab_pair;
void quantize_row_q8_0(const float *, void *, int64_t);
void dequantize_row_q8_0(const void *, float *, int64_t);
void oxe_quantize_row_q8_K(const float *, void *, int64_t);
}
int main(int argc, char **argv) {
    const bool elite = argc == 2;
    auto read_panel = [&](const char *name, void *dst, size_t size) {
        FILE *file = fopen((std::string(argv[1]) + "/" + name).c_str(), "rb");
        if (!file || fread(dst, 1, size, file) != size) exit(2);
        fclose(file);
    };
    start_perf();
    std::mt19937 rng(2345);
    Pack *pack[] = {oxe_repack_q3_K_8x8, oxe_repack_q4_K_8x8,
                    oxe_repack_q5_K_8x8, oxe_repack_q6_K_8x8};
    int sizes[] = {110,144,176,210};
    alignas(64) static uint8_t src[8192*210], packed[8192*210], act[8][16*292];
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
    for (int type : {3,4,5,6,80}) {
        const bool dense = type == 80;
        if (dense && !elite) continue;
        auto repack = dense ? oxe_repack_q8_0_4x8 : pack[type-3];
        if (argc == 3 && type != 4) continue;
        int bytes = dense ? 34 : sizes[type-3];
        for (auto &x : src) x = rng();
        for (int b = 0; b < 8192; ++b) {
            auto *p = src + b*bytes;
            if (type == 4 || type == 5) p[1] = p[3] = 0x20;
            else p[bytes-1] = 0x20;
        }
        const char *projections[] = {"qkv", "out", "shared", "gdn"};
        const int widths[] = {2048, 4096, 512, 4096};
        for (int shape = 0; shape < (dense ? 4 : 3); ++shape) {
            const bool pair = !dense && shape == 1;
            if (!dense && shape == 2 && (!elite || type != 6)) continue;
            if (pair && type != 4 && type != 6) continue;
            int k = dense ? widths[shape] : (pair || shape == 2 ? 2048 : 512);
            int blocks = dense ? 8192 : 4096;
            int rows = blocks * (dense ? 32 : 256) / k;
            if (repack(src, packed, 2*rows, k)) return 2;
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
                                   type, k, g, packed+(j%2)*blocks*bytes, a, t, rows)) exit(2);
                };
                for (int j = 0; j < (argc == 3 ? 64 : elite ? 10 : 2); ++j) {
                    if (elite) {
                        if (j < 2 && type != 3) {
                            int len = blocks * bytes;
                            if (type == 4) {
                                read_panel("gate", src, len);
                                read_panel("up", src + len, len);
                            } else {
                                read_panel(dense ? projections[shape] : type == 5 ? "q5" : "plane", src, 2*len);
                            }
                        } else {
                            for (int b = 0; b < 2*blocks; ++b) {
                                auto *p = src + b*bytes;
                                for (int i = 0; i < bytes; ++i) p[i] = rng();
                                if (dense) p[1] = 0x20;
                                else if (type == 4 || type == 5) p[1] = p[3] = 0x20;
                                else p[bytes-1] = 0x20;
                            }
                        }
                        if (repack(src, packed, 2*rows, k)) return 2;
                        alignas(64) uint8_t excerpt[8][128*34];
                        if (j < 2) read_panel("rows", excerpt, sizeof(excerpt));
                        for (int i = 0; i < t; ++i) {
                            float values[4096];
                            if (j < 2) dequantize_row_q8_0(excerpt[i], values, k);
                            else for (float &z : values) z = (int(rng()%65536)-32768)/32768.f;
                            (dense ? quantize_row_q8_0 : oxe_quantize_row_q8_K)(values, act[i], k);
                        }
                    } else if (argc == 3) {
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
                        if (repack(src, packed, 2*rows, k)) return 2;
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
                const char *label = dense ? projections[shape] : pair ? "pair" : shape == 2 ? "head" : "down";
                snprintf(name, sizeof(name), "%s_q%d_t%d", label, type, t);
                bench(name, 2, 8, pair ? 8192 : blocks, bytes, run);
            }
        }
    }
}
