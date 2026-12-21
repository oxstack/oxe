// Link with mtp_q6.S and vendor/ggml-flash/oxf_kernels.c on AArch64
// with dotprod and -ffp-contract=fast (production nrc=1 fold).
#include "oxf_kernels.h"
#include <stdint.h>
#include <string.h>

extern void fg_mtp_q6(const void *, const void *, size_t, float *, size_t, size_t, size_t);

static uint32_t random_bits(void) {
    static uint32_t state = 0xcafef00d;
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

typedef struct {
    uint8_t lo[128], hi[64];
    int8_t scale[16];
    _Float16 d;
} weight;

typedef struct {
    float d;
    int8_t q[256];
    int16_t sums[16];
} activation;

_Static_assert(sizeof(weight) == 210 && sizeof(activation) == 292, "block sizes");

static float scalar(const weight *w, const activation *a, int blocks) {
    float sum = 0;
    for (int b = 0; b < blocks; ++b) {
        int dot = 0;
        for (int i = 0; i < 256; ++i) {
            int lo = w[b].lo[i / 128 * 64 + i % 64] >> (i / 64 % 2 * 4);
            int hi = w[b].hi[i / 128 * 32 + i % 32] >> (i / 32 % 4 * 2);
            int code = (lo & 15) + 16 * (hi & 3) - 32;
            dot += code * a[b].q[i] * w[b].scale[i / 16];
        }
        sum = __builtin_fmaf((float)w[b].d * a[b].d, (float)dot, sum);
    }
    return sum;
}

int main(void) {
    enum { rows = 13, stride = rows + 4, blocks = 17 };
    static weight w[rows][blocks];
    static activation a[8][blocks + 1];
    float got[8][stride], ref[8][stride];
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < blocks; ++b) {
            weight *p = &w[r][b];
            for (int j = 0; j < 208; ++j) ((uint8_t *)p)[j] = random_bits();
            p->d = (int16_t)random_bits() * 0x1p-19f;
        }
    }
    for (int t = 0; t < 8; ++t) {
        for (int b = 0; b < blocks; ++b) {
            activation *p = &a[t][b];
            p->d = (int32_t)random_bits() * 0x1p-36f;
            for (int j = 0; j < 256; ++j) {
                p->q[j] = random_bits();
                p->sums[j / 16] += p->q[j];
            }
        }
    }
    for (int n = 1; n <= 8; ++n) {
        for (int k = 1; k <= blocks; ++k) {
            memset(got, 0x55, sizeof(got));
            memset(ref, 0x55, sizeof(ref));
            for (int r = 0; r < rows; ++r) {
                for (int t = 0; t < n; ++t) {
                    ref[t][r + 1] = scalar(w[r], a[t], k);
                    float prod;
                    oxf_vec_dot_q6_K_q8_K(k * 256, &prod, 0, w[r], 0, a[t], 0, 1);
                    if (memcmp(&prod, &ref[t][r + 1], sizeof(prod))) return 200 + k;
                }
                if (n == 1)
                    oxf_vec_dot_q6_K_q8_K(k * 256, &got[0][r + 1], 0, w[r], 0, a[0], 0, 1);
                else
                    fg_mtp_q6(w[r], a, sizeof(a[0]), &got[0][r + 1], sizeof(got[0]), k, n);
            }
            if (memcmp(got, ref, sizeof(got))) return n * 20 + k;
        }
    }
    return 0;
}
