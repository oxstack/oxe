// SPDX-License-Identifier: MIT
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
void nemo_gdp_wy_solve64(float *, float *, float *, size_t);
void nemo_reflect64(float *, float *, float *, float *, float *, size_t);
float rnd(void) { return ((int)(rand() % 1000) - 500) / 16000.f; }
int main(void) {
    float a[128 * 128], d[128 * 64], e[128 * 64], u[128], v[128], x[64], y[64], z[64];
    for (int m = 1; m <= 128; m++) {
        for (int i = 0; i < m * m; i++)
            a[i] = rnd();
        for (int i = 0; i < m * 64; i++)
            d[i] = e[i] = rnd();
        nemo_gdp_wy_solve64(a, d, d, m);
        for (int i = 0; i < m; i++)
            for (int j = 0; j < i; j++)
                for (int k = 0; k < 64; k++)
                    e[i * 64 + k] = fmaf(-a[i * m + j], e[j * 64 + k], e[i * 64 + k]);
        assert(!memcmp(d, e, m * 256));
        for (int i = 0; i < m; i++)
            u[i] = rnd(), v[i] = rnd();
        for (int k = 0; k < 64; k++)
            x[k] = rnd(), z[k] = -0.f;
        nemo_reflect64(d, u, x, v, y, m);
        for (int i = 0; i < m; i++)
            for (int k = 0; k < 64; k++) {
                e[i * 64 + k] += x[k] * u[i];
                z[k] += e[i * 64 + k] * v[i];
            }
        assert(!memcmp(d, e, m * 256));
        assert(!memcmp(y, z, 256));
    }
    puts("128 widths, bitwise equal");
}
