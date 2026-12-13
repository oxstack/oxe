// Standalone differential test and single-core microbenchmark. See ARM64-ROUND3.md.
#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "pf_expert_lut4.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    float d[4];
    int8_t sc[8][4];
    uint8_t qs[8][64];
} weights;

static uint32_t state = 1234567;
static uint32_t random_word(void) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

static float scale(int i) {
    const float cases[] = {0.f, -0.f, 0x1p-149f, -0x1p-149f, 0x1p-126f, -0x1p-24f,
                           1.f, -1.f, 65504.f, -65504.f};
    return i % 16 < 10 ? cases[i % 16] : (int32_t)random_word() * 0x1p-29f;
}

static void run(int kind, int nb, int rows, int nl, int reps) {
    const size_t count = (size_t)nb * (rows / 4);
    weights *w = calloc(2 * count + 1, sizeof(weights));
    block_q8_K *x = calloc(nl * nb + 1, sizeof(block_q8_K));
    const void *y[nl];
    float *out[3][nl];
    if (!x || !w) abort();
    for (int l = 0; l < nl; ++l) {
        y[l] = x + l * nb;
        for (int b = 0; b < nb; ++b) {
            block_q8_K *q = x + l * nb + b;
            q->d = reps ? 0.25f : scale(b + l + rows + nl);
            for (int i = 0; i < 256; ++i)
                q->qs[i] = b == 1 ? -128 : b == 2 ? 127 : (int8_t)random_word();
        }
        for (int m = 0; m < 3; ++m) {
            float *buf = malloc((rows + 2) * sizeof(float));
            if (!buf) abort();
            for (int i = 0; i < rows + 2; ++i) buf[i] = -1234567.f;
            out[m][l] = buf + 1;
        }
    }
    for (size_t b = 0; b < 2 * count; ++b) {
        for (int r = 0; r < 4; ++r) {
            w[b].d[r] = reps ? -0.125f : scale(b * 4 + r + kind + nb);
            for (int i = 0; i < 8; ++i)
                w[b].sc[i][r] = i == 0 ? -32 : i == 1 ? 31 : (int)(random_word() % 64) - 32;
        }
        for (int i = 0; i < 8; ++i)
            for (int j = 0; j < 64; ++j)
                w[b].qs[i][j] = i == 0 ? 0xff : i == 1 ? 0 : random_word();
    }
    const int k = 256 * nb;
    pf_expert_lut4_vl(kind, k, w, rows, y, out[0], nl);
    if (reps > 0) {
        struct timespec start, end;
        clock_gettime(CLOCK_MONOTONIC, &start);
        for (int i = 0; i < reps; ++i)
            pf_expert_lut4_vl(kind, k, w, rows, y, out[0], nl);
        clock_gettime(CLOCK_MONOTONIC, &end);
        printf("K=%d rows=%d lanes=%d %.2f us/call\n", k, rows, nl,
               ((end.tv_sec - start.tv_sec) * 1e6 + (end.tv_nsec - start.tv_nsec) / 1e3) / reps);
    } else if (!reps) {
        pf_expert_lut4_vl_gate_up(kind, k, w, w + count, rows, y, out[1], out[2], nl);
        for (int l = 0; l < nl; ++l) {
            if (memcmp(out[0][l], out[1][l], rows * sizeof(float))) abort();
            for (int m = 0; m < 3; ++m) {
                float *v = out[m][l];
                if (v[-1] != -1234567.f || v[rows] != -1234567.f) abort();
                if (fwrite(v, sizeof(float), rows, stdout) != (size_t)rows) abort();
            }
        }
    }
    for (int m = 0; m < 3; ++m)
        for (int l = 0; l < nl; ++l) free(out[m][l] - 1);
    free(w);
    free(x);
}

int main(int argc, char **argv) {
    if (argc == 2) {
        int nl = atoi(argv[1]);
        if (nl < 1 || nl > 16) return 1;
        run(0, 8, 8, nl, -1);
    } else if (argc == 3 && !strcmp(argv[1], "bench")) {
        int reps = atoi(argv[2]);
        if (reps < 1) return 1;
        for (int nl = 1; nl <= 16; ++nl) {
            run(0, 8, 512, nl, reps);
            run(0, 2, 2048, nl, reps);
        }
    } else {
        const int rows[] = {0, 4, 12, 68};
        for (int kind = 0; kind < 3; ++kind)
            for (int nl = 1; nl <= 16; ++nl)
                for (int nb = 0; nb <= 18; ++nb)
                    for (int i = 0; i < 4; ++i)
                        run(kind, nb, rows[i], nl, 0);
    }
}
