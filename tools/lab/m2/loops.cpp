#include <algorithm>
#include <arm_neon.h>
#include <cstring>

extern "C" {
#ifdef ROWS
#define GGML_TYPE_Q2_K 10
#include "rows.inc"
#else

int dot_cpp(const unsigned char *w, const signed char *y) {
    int s = 0;
    for (int j = 0; j < 16; j++) {
        int p = 16 + 32 * (j / 8) + 16 * (j % 2);
        for (int i = 0; i < 16; i++)
            s += ((w[p + i] >> (j & 6)) & 3) * (w[j] & 15) * y[16 * j + i];
    }
    return s;
}

void fold_cpp(float *__restrict d, const float *__restrict x, const float *__restrict c, int n) {
    for (int r = 0; r < n; r++)
        for (int i = 0; i < 128; i++)
            d[i] = __builtin_fmaf(c[r], x[128 * r + i], d[i]);
}
#endif
}
