// SPDX-License-Identifier: MIT
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
void base(unsigned, size_t, size_t, float *, size_t, const uint8_t *, const uint8_t *, size_t, size_t);
void oxe_mixed(unsigned, size_t, size_t, float *, size_t, const uint8_t *, const uint8_t *, size_t, size_t);
void oxe_mixed_lanes(unsigned, size_t, size_t, float *const *, const uint8_t *, const uint8_t *const *,
                     size_t, size_t);
enum { N = 1024, K = 2048, B = K / 256, M = 128 };
// Q8_K uses 292 bytes per block. The interleaved layout groups four lanes by eight bytes.
static uint8_t w[N * B * 110], a[M][B * 292], packed[M * B * 292];
static float y[2][M][N];
static const uint8_t *x[M];
static int sizes[7] = {84, 50, 66, 74, 82, 98, 110}, ids[7] = {10, 19, 16, 17, 22, 18, 21};
static double run(int q, int m, int fast, int reps, int inter) {
    int sz = sizes[q], ty = ids[q];
    double start = omp_get_wtime();
#pragma omp parallel
    {
        int nth = omp_get_num_threads(), ith = omp_get_thread_num(), r = N * ith / nth,
            n = N * (ith + 1) / nth - r;
        float *outs[M];
        for (int l = 0; l < m; l++)
            outs[l] = y[fast][l] + r;
        for (int j = 0; j < reps; j++) {
            if (inter)
                (fast ? oxe_mixed : base)(ty, sz, K, outs[0], N, w + r * B * sz, packed, m, n);
            else if (fast)
                oxe_mixed_lanes(ty, sz, K, outs, w + r * B * sz, x, m, n);
            else
                for (int l = 0; l < m; l++)
                    base(ty, sz, K, outs[l], 0, w + r * B * sz, x[l], 1, n);
        }
    }
    return (omp_get_wtime() - start) * 1e6 / reps;
}
void oxe_mixed_dot(const int8_t *, const int *, const uint8_t *, const uint8_t *const *, int *, size_t,
                   size_t);
int main(void) {
    oxe_mixed_dot(NULL, NULL, NULL, NULL, NULL, 0, 0);
    for (size_t i = 0; i < sizeof w; i++)
        w[i] = rand();
    for (int l = 0; l < M; l++) {
        x[l] = a[l];
        for (int b = 0; b < B; b++) {
            float d = 0.034567f * (1 + l + b);
            uint8_t *v = a[l] + b * 292, *p = packed + (l / 4 * B + b) * 1168;
            memcpy(v, &d, 4);
            memcpy(p + l % 4 * 4, &d, 4);
            for (int i = 0; i < 256; i++)
                p[16 + (i / 8 * 4 + l % 4) * 8 + i % 8] = v[4 + i] = rand();
        }
    }
    for (int q = 0; q < 7; q++) {
        for (int b = 0; b < N * B; b++) {
            uint8_t *p = w + b * sizes[q] + (q == 0 ? 80 : 0);
            p[1] = 0x34 + (b % 7);
            if (!q)
                p[3] = 0x38;
        }
        for (int m = 1; m <= 128; m += m < 25 ? 1 : m == 25 ? 7 : m) {
            for (int inter = 0; inter < 2; inter++) {
                if (inter && m % 4)
                    continue;
                run(q, m, 0, 1, inter);
                run(q, m, 1, 1, inter);
                if (memcmp(y[0], y[1], 4 * m * N)) {
                    for (int i = 0; i < m; i++)
                        for (int r = 0; r < N; r++)
                            if (memcmp(y[0][i] + r, y[1][i] + r, 4)) {
                                printf("DIFF %d %d %d %d %d %a %a\n", q, m, inter, i, r, y[0][i][r],
                                       y[1][i][r]);
                                return 1;
                            }
                }
                if (!inter && (q == 0 || q == 3) && (m == 1 || m == 4 || m == 8 || m == 16 || m == 25)) {
                    double t[2] = {};
                    for (int j = 0; j < 4; j++) {
                        int f = j == 1 || j == 2;
                        t[f] += run(q, m, f, 16, 0) / 2;
                    }
                    printf("%d %d %d %.2f %.2f %.3f\n", omp_get_max_threads(), ids[q], m, t[0], t[1],
                           t[0] / t[1]);
                    fflush(stdout);
                }
            }
        }
    }
    puts("parity pass");
}
