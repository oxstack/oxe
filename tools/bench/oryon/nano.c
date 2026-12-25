// SPDX-License-Identifier: MIT
// Per-worker L1-resident Nano ABBA. Link the baseline with prefixed symbols.
#include <assert.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define DECLARE(prefix)                                                        \
  void prefix##nemo_gdp_wy_solve64(float *, float *, float *, size_t);         \
  void prefix##nemo_reflect64(float *, float *, float *, float *, float *,     \
                              size_t);                                         \
  void prefix##nemo_q8_8(int8_t *, uint16_t *, void **, size_t, float *)
DECLARE(base_);
DECLARE();

struct block {
  int8_t v[32];
  float d;
};
static double run(int kernel, int candidate) {
  double elapsed = 0;
#pragma omp parallel reduction(max : elapsed)
  {
    float a[4096], input[4096], out[4096], ref[4096], state[4096];
    int8_t weights[96 * 128];
    uint16_t peaks[96 * 4];
    struct block x[8][96];
    void *lanes[8];
    int id = omp_get_thread_num();
    for (int i = 0; i < 4096; ++i) {
      a[i] = ((i + id) % 13 - 6) * 0.00001f;
      input[i] = ((7 * i + id) % 19 - 9) * 0.001f;
    }
    for (int i = 0; i < 96 * 128; ++i)
      weights[i] = (i + id) % 251 - 125;
    for (int i = 0; i < 96 * 4; ++i)
      peaks[i] = 0x3f00 + i % 128;
    for (int j = 0; j < 8; ++j) {
      lanes[j] = x[j];
      for (int b = 0; b < 96; ++b) {
        x[j][b].d = (b + 1) * 0.0001f;
        for (int k = 0; k < 32; ++k)
          x[j][b].v[k] = (b + j + k + id) % 127 - 63;
      }
    }
    memcpy(state, input, sizeof(state));
    const int reps = kernel == 0 ? 1000 : 5000;
    double start = 0;
    for (int i = -2; i < reps; ++i) {
      if (i == 0) {
#pragma omp barrier
        start = omp_get_wtime();
      }
      int use_b = i == -2 ? 0 : i == -1 ? 1 : candidate;
      float *y = i == -2 ? ref : out;
      if (kernel == 0)
        (use_b ? nemo_gdp_wy_solve64 : base_nemo_gdp_wy_solve64)(a, input, y,
                                                                 64);
      else if (kernel == 1)
        (use_b ? nemo_reflect64 : base_nemo_reflect64)(state, a, input, a + 64,
                                                       y, 63);
      else
        (use_b ? nemo_q8_8 : base_nemo_q8_8)(weights, peaks, lanes, 96, y);
      if (i == -2)
        memcpy(state, input, sizeof(state));
      if (i == -1)
        assert(!memcmp(ref, out,
                       (kernel == 0   ? 4096
                        : kernel == 1 ? 64
                                      : 32) *
                           sizeof(float)));
    }
    elapsed = (omp_get_wtime() - start) * 1e9 / reps;
  }
  return elapsed;
}
int main(void) {
  const char *names[] = {"solve64", "reflect64", "Q8"};
  for (int pass = 0; pass < 7; ++pass) {
    for (int k = 0; k < 3; ++k) {
      double a = run(k, 0);
      double b = run(k, 1);
      b += run(k, 1);
      a += run(k, 0);
      printf("%d %s %.2f %.2f %.5f\n", omp_get_max_threads(), names[k], a / 2,
             b / 2, a / b);
    }
  }
}
