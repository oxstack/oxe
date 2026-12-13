// Standalone differential, trace and native timing driver. Build once and
// link the same object with each shim. See ARM64-TSUNAMI-A.md.
#include "ggml_subset.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <vector>

extern "C" int oxe_vl_gemv(int, int, float *const *, const void *, const void *const *, int, int);

static unsigned state = 6701;
static unsigned bits() {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

static uint16_t half_bits(int pass, int i) {
    const uint16_t edge[] = {1, 0x8001, 0x8000, 0, 0x3ff, 0x83ff, 0x7bff, 0xfbff, 0x3c00, 0xbc00};
    return pass ? edge[i%10] : bits() & 0xfbff;
}

static void check(int type, int nb, int rows, int pass, int only = 0, int reps = 0) {
    const int group = type == 80 ? 4 : 8;
    const int k = type == 80 ? QK8_0 : QK_K;
    const int stride = group * (type == 3 ? sizeof(block_q3_K) :
                                type == 4 ? sizeof(block_q4_K) :
                                type == 6 ? sizeof(block_q6_K) :
                                type == 5 ? sizeof(block_q5_K) : sizeof(block_q8_0));
    std::vector<uint8_t> weights(size_t(nb)*rows/group*stride);
    for (int b = 0; b < nb*(rows/group); ++b) {
        auto *p = weights.data() + b*stride;
        for (int i = 0; i < stride; ++i)
            p[i] = pass == 2 ? (b%2 ? 0 : 255) : bits();
        for (int i = 0; i < ((type == 4 || type == 5) ? 16 : group); ++i) {
            uint16_t h = half_bits(pass, i+b);
            memcpy(p+2*i, &h, 2);
        }
    }
    const uint32_t single[] = {1, 0x80000001, 0x80000000, 0, 0x7fffff, 0x807fffff, 0x3f800000, 0xbf800000};
    std::vector<block_q8_K> act(16*nb);
    std::vector<block_q8_0> act8(16*nb);
    std::vector<float> out(16*(rows+2));
    for (int l = 0; l < 16; ++l) {
        for (int b = 0; b < nb; ++b) {
            auto &a = act[l*nb+b];
            auto &c = act8[l*nb+b];
            uint32_t d = pass ? single[(l+b)%8] : (bits() & 0x807fffff) | 0x3c000000;
            memcpy(&a.d, &d, 4);
            uint16_t h = half_bits(pass, b+l);
            memcpy(&c.d, &h, 2);
            for (int i = 0; i < k/16; ++i) {
                int sum = 0;
                for (int j = 0; j < 16; ++j) {
                    int8_t code = pass == 2 ? ((i+l)%2 ? 127 : -128) : int(bits()>>24)-128;
                    (type == 80 ? c.qs : a.qs)[16*i+j] = code;
                    sum += code;
                }
                a.bsums[i] = sum;
            }
        }
    }
    for (int nl = only ? only : 1; nl <= (only ? only : 16); ++nl) {
        float *dst[16] = {};
        const void *src[16] = {};
        memset(out.data(), 0xa5, out.size()*4);
        for (int l = 0; l < nl; ++l) {
            dst[l] = out.data()+l*(rows+2)+1;
            src[l] = type == 80 ? (const void *)&act8[l*nb] : (const void *)&act[l*nb];
        }
        auto run = [&] {
            if (!oxe_vl_gemv(type, nb*k, dst, weights.data(), src, nl, rows)) abort();
        };
        run();
        if (reps) {
            auto begin = std::chrono::steady_clock::now();
            for (int j = 0; j < reps; ++j) run();
            double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now()-begin).count();
            fprintf(stderr, "type=%d lanes=%d rows=%d K=%d us/call=%.3f\n", type, nl, rows, nb*k, us/reps);
        }
        for (int l = 0; l < 16; ++l) {
            for (int i = 0; i < rows+2; ++i) {
                if (l < nl && i && i <= rows) continue;
                unsigned u;
                memcpy(&u, &out[l*(rows+2)+i], 4);
                if (u != 0xa5a5a5a5) abort();
            }
            if (l < nl && fwrite(dst[l], 4, rows, stdout) != size_t(rows)) abort();
        }
    }
}

int main(int argc, char **argv) {
    if (argc < 2 || argc > 4) return 2;
    int type = atoi(argv[1]);
    if (type != 3 && type != 4 && type != 6 && type != 5 && type != 80) return 2;
    if (argc >= 3) {
        int nl = atoi(argv[2]), reps = argc == 4 ? atoi(argv[3]) : 0;
        if (nl < 1 || nl > 16 || reps < 0) return 2;
        check(type, type == 80 ? 64 : 8, reps ? 8192 : 8, 0, nl, reps);
    } else {
        for (int pass = 0; pass < 3; ++pass) {
            for (int nb : {1,2,3,7,8,9,15,16,17,32,33,48,49,63,64,65}) {
                check(type, nb, type == 80 ? 4 : 8, pass);
                check(type, nb, type == 80 ? 12 : 24, pass);
            }
            if (type == 80)
                for (int nb : {128,129,384,385}) check(type, nb, 12, pass);
        }
    }
    return fflush(stdout) != 0;
}
