// Link with mtp_raw.S and ggml Arm nrc=1 dots, with contraction both fast and off.
#include <stdio.h>
#include <string.h>
#include "ggml-cpu.h"
#include "quants.h"
#include "../csrc/mtp_raw.h"

static uint32_t bits(void) {
    static uint32_t x = 0xcafef00d;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return x;
}

static int check(int bytes, ggml_vec_dot_t dot) {
    enum { rows = 13, stride = rows + 4, blocks = 81 };
    static unsigned char w[rows][blocks * 136 + 8];
    static unsigned char a[8][blocks * 292 + 12];
    float got[8][stride], ref[8][stride];
    const void *acts[8];
    float *outs[8];
    const int iq = bytes == 136, ab = iq ? 292 : 34;
    const int mode = mtp_raw_probe(dot, bytes);
    printf("block bytes=%d mode=%d\n", bytes, mode);
    if (mode < 0) return 1;
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < blocks; ++b) {
            unsigned char *p = w[r] + b * bytes;
            for (int j = 0; j < bytes; ++j) p[j] = bits();
            p[1] = 0x30 + bits() % 12;
            if (r < 2) memset(p + 2, r ? 255 : 0, bytes - 2);
        }
    }
    for (int t = 0; t < 8; ++t) {
        acts[t] = a[t];
        for (int b = 0; b < blocks; ++b) {
            unsigned char *p = a[t] + b * ab;
            for (int j = 0; j < ab; ++j) p[j] = bits();
            if (iq) {
                const float d = (int32_t)bits() * 0x1p-36f;
                memcpy(p, &d, 4);
            } else p[1] = 0x30 + bits() % 12;
            if (t < 2) memset(p + (iq ? 4 : 2), 127 + t, iq ? 256 : 32);
        }
    }
    for (int n = 1; n <= 8; ++n) {
        for (int k = 1; k <= blocks; k += k < 17 || k >= 80 ? 1 : 63) {
            memset(ref, 0x55, sizeof(ref));
            for (int r = 0; r < rows; ++r)
                for (int t = 0; t < n; ++t)
                    dot(k * (iq ? 256 : 32), &ref[t][r + 1], 0, w[r], 0, a[t], 0, 1);
            for (int nth = 1; nth <= 16; nth *= 4) {
                memset(got, 0x55, sizeof(got));
                for (int i = 0; i < nth; ++i) {
                    int lo = rows * i / nth, hi = rows * (i + 1) / nth;
                    for (int t = 0; t < n; ++t) outs[t] = got[t] + lo + 1;
                    mtp_raw_rows(w[lo], sizeof(w[0]), acts, outs, hi - lo, k, n, mode, bytes);
                }
                if (memcmp(ref, got, sizeof(ref))) {
                    fprintf(stderr, "Mismatch T=%d blocks=%d workers=%d\n", n, k, nth);
                    return 1;
                }
            }
        }
    }
    return 0;
}

int main(void) {
    return check(sizeof(block_iq4_xs), ggml_vec_dot_iq4_xs_q8_K) |
           check(sizeof(block_q8_0), ggml_vec_dot_q8_0_q8_0) |
           check(sizeof(block_q4_0), ggml_vec_dot_q4_0_q8_0);
}
