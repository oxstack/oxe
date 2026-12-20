// Link with mtp_q45.S and the Arm ggml-cpu nrc=1 dots. Run with both
// -ffp-contract=fast and -ffp-contract=off builds of the reference.
#include <stdio.h>
#include <string.h>
#include "ggml-cpu.h"
#include "quants.h"
#include "../csrc/mtp_q45.h"

static uint32_t random_bits(void) {
    static uint32_t x = 0xcafef00d;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return x;
}

static int check(bool q5, ggml_vec_dot_t dot) {
    enum { rows = 13, stride = rows + 4, blocks = 17 };
    static unsigned char w[rows][blocks * 176];
    static block_q8_K a[8][blocks + 1];
    float got[8][stride], ref[8][stride];
    const int bytes = q5 ? sizeof(block_q5_K) : sizeof(block_q4_K);
    const int mode = mtp_q45_probe(dot, q5);
    if (mode < 0) return 1;
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < blocks; ++b) {
            unsigned char *p = w[r] + b * bytes;
            for (int j = 0; j < bytes; ++j) p[j] = random_bits();
            p[1] = 0x30 + random_bits() % 12;
            p[3] = 0x30 + random_bits() % 12;
            if (r < 2) memset(p + 4, r ? 255 : 0, bytes - 4);
        }
    }
    for (int t = 0; t < 8; ++t) {
        for (int b = 0; b < blocks; ++b) {
            block_q8_K *p = &a[t][b];
            p->d = (int32_t) random_bits() * 0x1p-36f;
            memset(p->bsums, 0, sizeof(p->bsums));
            for (int j = 0; j < 256; ++j) {
                p->qs[j] = t == 0 ? -128 : t == 1 ? 127 : (int8_t) random_bits();
                p->bsums[j / 16] += p->qs[j];
            }
        }
    }
    for (int n = 2; n <= 8; ++n) {
        for (int k = 1; k <= blocks; ++k) {
            memset(got, 0x55, sizeof(got));
            memset(ref, 0x55, sizeof(ref));
            for (int r = 0; r < rows; ++r) {
                for (int t = 0; t < n; ++t)
                    dot(k * 256, &ref[t][r + 1], 0, w[r], 0, a[t], 0, 1);
                fg_mtp_q45(w[r], a, sizeof(a[0]), &got[0][r + 1], sizeof(got[0]), k, n, mode);
            }
            if (memcmp(got, ref, sizeof(got))) {
                fprintf(stderr, "Mismatch mode=%d T=%d blocks=%d\n", mode, n, k);
                return 1;
            }
        }
    }
    printf("Q%d_K mode=%d bitwise pass\n", q5 ? 5 : 4, mode);
    return 0;
}

int main(void) {
    return check(false, ggml_vec_dot_q4_K_q8_K) | check(true, ggml_vec_dot_q5_K_q8_K);
}
