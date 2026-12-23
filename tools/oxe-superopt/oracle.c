// SPDX-License-Identifier: MIT
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

extern void fitq_bf16_decode(const uint16_t *, const float *, float *, size_t);
extern void fitq_bf16_ordered(const uint16_t *, const float *, float *, size_t,
                              size_t, size_t);

static float bits(uint32_t u) {
  float f;
  memcpy(&f, &u, 4);
  return f;
}

// End each array immediately before an inaccessible page.
static void *guard(size_t n) {
  size_t page = sysconf(_SC_PAGESIZE);
  char *p = mmap(NULL, 2 * page, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE,
                 -1, 0);
  if (n > page || p == MAP_FAILED || mprotect(p + page, page, PROT_NONE))
    abort();
  return p + page - n;
}
static void release(void *p, size_t n) {
  size_t page = sysconf(_SC_PAGESIZE);
  if (munmap((char *)p + n - page, 2 * page))
    abort();
}

static int verify(void) {
  const uint16_t special[] = {0,      0x8000, 0x7f80, 0xff80, 0x7fc1,
                              0x7f91, 1,      0x807f, 0x3f80};
  for (int t = 1; t <= 8; t++)
    for (int k = 1; k <= 31; k++) {
      size_t nw = 16 * k, nx = 4 * t * k, ny = 4 * ((t - 1) * 13 + 8);
      uint16_t *w = guard(nw);
      float *x = guard(nx), *y = guard(ny), ref[8 * 13];
      for (int test = 0; test < 3; test++) {
        for (int i = 0; i < 8 * k; i++)
          w[i] = test == 1 ? special[i % 9] : 0x3b00 + i * 37;
        for (int i = 0; i < t * k; i++)
          x[i] = test == 2 ? bits((uint32_t)special[i % 9] << 16)
                           : ((i * 51 % 67) - 33) * 0.071f;
        memset(y, 0xa5, ny);
        memset(ref, 0xa5, ny);
        for (int i = 0; i < t; i++)
          for (int j = 0; j < 8; j++) {
            float a = 0;
            for (int l = 0; l < k; l++)
              a += bits((uint32_t)w[8 * l + j] << 16) * x[i * k + l];
            ref[13 * i + j] = a;
          }
        fitq_bf16_ordered(w, x, y, k, 52, t);
        if (memcmp(y, ref, ny)) {
          fprintf(stderr, "bit mismatch T=%d K=%d case=%d", t, k, test);
          return 1;
        }
      }
      if (t == 1) {
        // Exercise the odd panel register and the scalar K tail independently.
        uint16_t *panels = guard(4 * nw);
        float *decoded = guard(128);
        for (int i = 0; i < k; i++)
          x[i] = (i - 17) * 0.0137f;
        for (int i = 0; i < 32 * k; i++)
          panels[i] = 0x3a00 + (i * 37 % 1200);
        for (int j = 0; j < 32; j++) {
          float sum = 0;
          for (int i = 0; i < k; i++) {
            int index = (j / 8 * k + i) * 8 + j % 8;
            sum += bits((uint32_t)panels[index] << 16) * x[i];
          }
          ref[j] = sum;
        }
        fitq_bf16_decode(panels, x, decoded, k);
        if (memcmp(decoded, ref, 128)) {
          fprintf(stderr, "decode bit mismatch K=%d", k);
          return 1;
        }
        release(decoded, 128);
        release(panels, 4 * nw);
      }
      release(x, nx);
      release(w, nw);
      release(y, ny);
    }
  return 0;
}

static double ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec * 1e9 + ts.tv_nsec;
}
enum { K = 2048, N = 1024, T = 128 };
static uint16_t w[K * N];
static float x[T * K], y[T * N];
int main(int argc, char **argv) {
  if (argc == 1)
    return verify();
  int block = atoi(argv[1]);
  int rows = argc == 4 ? atoi(argv[3]) : T;
  if ((argc != 3 && argc != 4) || rows < 1 || rows > T || block <= 0 ||
      block > N || block % 8 || N % block)
    return 2;
  for (int i = 0; i < N * K; i++)
    w[i] = 0x3c00 + (i % 720);
  for (int i = 0; i < T * K; i++)
    x[i] = (i % 61 - 30) * 0.0123f;
  double start = ns(), elapsed, duration = atof(argv[2]) * 1e6;
  size_t calls = 0;
  do {
    for (int b = 0; b < N; b += block)
      for (int i = 0; i < rows; i += 8)
        for (int j = b; j < b + block; j += 8)
          fitq_bf16_ordered(w + j * K, x + i * K, y + i * N + j, K, N * 4,
                            rows - i < 8 ? rows - i : 8);
    calls += rows * N / 8;
    elapsed = ns() - start;
  } while (elapsed < duration);
  printf("%.3f\n", elapsed / calls);
}
