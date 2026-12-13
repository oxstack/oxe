// Standalone binary-output differential test for two builds of oxe_shim.cpp.
// See ARM64-ROUND2.md. Use the same generator binary object for both builds.
#include "ggml_subset.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>

extern "C" int oxe_vl_gemv(int, int, float *const *, const void *, const void *const *, int, int);

static uint32_t state = 42;
static uint32_t next_bits() {
    state = 1664525 * state + 1013904223;
    return state;
}

static void check(int type, int nb, int rows, int pass, int only = 0) {
    constexpr int max_rows = 72, max_blocks = 80;
    alignas(64) static uint8_t weights[max_rows * max_blocks * sizeof(block_q6_K)];
    static block_q8_K acts[16][max_blocks];
    static float out[16][max_rows + 2];

    // Directly populate interleaved x8 blocks. Both start with eight FP16
    // scales. Q4_K also has eight FP16 minima, then arbitrary packed bytes.
    const int stride = 8 * (type == 4 ? sizeof(block_q4_K) : sizeof(block_q6_K));
    const uint16_t half[] = {1, 0x8001, 0x8000, 0, 0x3ff, 0x83ff, 0x7bff, 0xfbff, 0x3c00, 0xbc00};
    const uint32_t single[] = {1, 0x80000001, 0x80000000, 0, 0x7fffff, 0x807fffff, 0x3f800000, 0xbf800000};
    for (int b = 0; b < nb * (rows / 8); ++b) {
        auto *p = weights + b * stride;
        for (int i = 0; i < stride; ++i)
            p[i] = pass == 2 ? (b % 2 ? 0 : 255) : next_bits() >> 24;
        for (int i = 0; i < (type == 4 ? 16 : 8); ++i) {
            uint16_t bits = pass ? half[(i + b) % 10] : (next_bits() >> 16) & 0xfbff;
            memcpy(p + 2 * i, &bits, 2);
        }
    }
    for (int l = 0; l < 16; ++l) {
        for (int b = 0; b < nb; ++b) {
            auto &a = acts[l][b];
            uint32_t bits = pass ? single[(l + b + pass - 1) % 8] : ((next_bits() & 0x807fffff) | 0x3c000000);
            memcpy(&a.d, &bits, 4);
            for (int i = 0; i < QK_K / 16; ++i) {
                int sum = 0;
                for (int j = 0; j < 16; ++j) {
                    int8_t code = pass == 2 ? ((i + l) % 2 ? 127 : -128) : int(next_bits() >> 24) - 128;
                    a.qs[i * 16 + j] = code;
                    sum += code;
                }
                a.bsums[i] = sum;
            }
        }
    }

    for (int nl = only ? only : 1; nl <= (only ? only : 16); ++nl) {
        float *dst[16] = {};
        const void *src[16] = {};
        memset(out, 0xa5, sizeof(out));
        for (int l = 0; l < nl; ++l) {
            dst[l] = out[l] + 1;
            src[l] = acts[l];
        }
        if (!oxe_vl_gemv(type, QK_K * nb, dst, weights, src, nl, rows)) abort();
        for (int l = 0; l < 16; ++l) {
            for (int i = 0; i < max_rows + 2; ++i) {
                if (l < nl && i > 0 && i <= rows) continue;
                uint32_t bits;
                memcpy(&bits, &out[l][i], 4);
                if (bits != 0xa5a5a5a5) abort();
            }
            if (l < nl && fwrite(dst[l], sizeof(float), rows, stdout) != size_t(rows)) abort();
        }
    }
}

int main(int argc, char **argv) {
    if (argc < 2 || argc > 3) return 2;
    int type = atoi(argv[1]);
    if (type != 4 && type != 6) return 2;
    if (argc == 3) {
        int lanes = atoi(argv[2]);
        if (lanes < 1 || lanes > 16) return 2;
        check(type, 8, 8, 0, lanes);
    } else {
        for (int pass = 0; pass < 3; ++pass)
            for (int nb : {1, 2, 3, 8, 16, 17, 20, 32, 33, 48, 49, 63, 64, 65, 80})
                for (int rows : {8, 24, 72}) check(type, nb, rows, pass);
    }
    return fflush(stdout) != 0;
}
