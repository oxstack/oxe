#include "ggml_subset.h"
#define DECL(k)                                                                \
  void forge_q4_##k(float *, const void *, const void *, int);                 \
  void forge_q6_##k(float *, const void *, const void *, int);                 \
  void forge_q8_##k(float *, const void *, const void *, int);                 \
  void forge_dense4_##k(void *, void *, float *, size_t, size_t);              \
  void forge_dense6_##k(void *, void *, float *, size_t, size_t);
void forge_q4_pair_2048(float *, const void *, const void *, int, float *,
                        const void *);
void forge_q4_pair_2560(float *, const void *, const void *, int, float *,
                        const void *);
void forge_q6_pair_2048(float *, const void *, const void *, int, float *,
                        const void *);
void forge_q6_pair_2560(float *, const void *, const void *, int, float *,
                        const void *);
void forge_q8_pair_2048(float *, const void *, const void *, int, float *,
                        const void *);
void forge_q8_pair_2560(float *, const void *, const void *, int, float *,
                        const void *);
DECL(2048)
DECL(2560)
void oxe_w6_dense4(void *, void *, float *, size_t, size_t);
void oxe_w6_dense6(void *, void *, float *, size_t, size_t);
#define PICK(name) (k == 2048 ? forge_##name##_2048 : forge_##name##_2560)
static unsigned char weights[30 << 20], acts[4096];
static float ref[10248], got[10248];
static unsigned seed = 42;
static void fill(unsigned char *p, int len) {
  for (int i = 0; i < len; i++)
    p[i] = (seed = 1664525 * seed + 1013904223) >> 24;
}
typedef void (*tile)(void *, void **, float **, size_t, size_t, void *);
void oxe_w7_single(void *, void **, float **, size_t, size_t, void *);
void forge_v2_q4_2048_m1(void *, void **, float **, size_t, size_t, void *);
void forge_v2_q4_2048_m2(void *, void **, float **, size_t, size_t, void *);
void forge_v2_q4_2048_m3(void *, void **, float **, size_t, size_t, void *);
void forge_v2_q4_2048_m4(void *, void **, float **, size_t, size_t, void *);
void forge_v2_q4_2560_m1(void *, void **, float **, size_t, size_t, void *);
void forge_v2_q4_2560_m2(void *, void **, float **, size_t, size_t, void *);
void forge_v2_q4_2560_m3(void *, void **, float **, size_t, size_t, void *);
void forge_v2_q4_2560_m4(void *, void **, float **, size_t, size_t, void *);
void forge_v2_q6_2048_m1(void *, void **, float **, size_t, size_t, void *);
void forge_v2_q6_2048_m2(void *, void **, float **, size_t, size_t, void *);
void forge_v2_q6_2048_m3(void *, void **, float **, size_t, size_t, void *);
void forge_v2_q6_2048_m4(void *, void **, float **, size_t, size_t, void *);
void forge_v2_q6_2560_m1(void *, void **, float **, size_t, size_t, void *);
void forge_v2_q6_2560_m2(void *, void **, float **, size_t, size_t, void *);
void forge_v2_q6_2560_m3(void *, void **, float **, size_t, size_t, void *);
void forge_v2_q6_2560_m4(void *, void **, float **, size_t, size_t, void *);
static tile leaves[] = {
    forge_v2_q4_2048_m1, forge_v2_q4_2048_m2, forge_v2_q4_2048_m3,
    forge_v2_q4_2048_m4, forge_v2_q4_2560_m1, forge_v2_q4_2560_m2,
    forge_v2_q4_2560_m3, forge_v2_q4_2560_m4, forge_v2_q6_2048_m1,
    forge_v2_q6_2048_m2, forge_v2_q6_2048_m3, forge_v2_q6_2048_m4,
    forge_v2_q6_2560_m1, forge_v2_q6_2560_m2, forge_v2_q6_2560_m3,
    forge_v2_q6_2560_m4};
int main(void) {
  int sizes[] = {512, 1024, 2048, 4096, 8192, 10240};
  for (int t = 0; t < 5; t++)
    for (int z = 0; z < 6; z++) {
      int n = sizes[z], k = z == 5 ? 2560 : 2048, b = k / (t == 2 ? 32 : 256);
      int stride = ((int[]){1152, 1680, 136, 592, 1096})[t],
          panels = n / (t < 2 ? 8 : 4);
      for (int lane = 0; lane < 8; lane++) {
        unsigned char *w = weights + 4 * lane, *a = acts + 4 * lane;
        fill(w, stride * panels * b);
        for (int i = 0; i < panels * b; i++)
          for (int j = 0; j < ((int[]){16, 8, 4, 8, 4})[t]; j++) {
            uint16_t scale = (i + j) % 2 ? 0xbbfb : 0x2471;
            memcpy(w + i * stride + (t >= 3 ? 64 : 0) + 2 * j, &scale, 2);
          }
        for (int i = 0; i < b; i++) {
          unsigned char *p = a + i * (t == 2 ? 34 : 292);
          if (t == 2) {
            uint16_t h = 0xb543;
            memcpy(p, &h, 2);
            fill(p + 2, 32);
          } else {
            float d = -0.01987f;
            memcpy(p, &d, 4);
            fill(p + 4, 256);
            if (lane < 2)
              memset(p + 4, lane ? 127 : 128, 256);
            for (int j = 0; j < 16; j++) {
              int16_t sum = 0;
              for (int l = 0; l < 16; l++)
                sum += (int8_t)p[4 + j * 16 + l];
              memcpy(p + 260 + 2 * j, &sum, 2);
            }
          }
        }
        float *r = ref + lane, *o = got + lane;
        if (t < 3) {
          (t == 0   ? ggml_gemv_q4_K_8x8_q8_K
           : t == 1 ? ggml_gemv_q6_K_8x8_q8_K
                    : ggml_gemv_q8_0_4x8_q8_0)(k, r, 0, w, a, 1, n);
          (t == 0 ? PICK(q4) : t == 1 ? PICK(q6) : PICK(q8))(o, w, a, n);
          if (memcmp(o, r, n * 4))
            return 2;
          static float second[10240], gold[10240];
          static unsigned char a2[4096];
          memcpy(a2, a, b * (t == 2 ? 34 : 292));
          a2[10] ^= 127;
          (t == 0   ? ggml_gemv_q4_K_8x8_q8_K
           : t == 1 ? ggml_gemv_q6_K_8x8_q8_K
                    : ggml_gemv_q8_0_4x8_q8_0)(k, gold, 0, w, a2, 1, n);
          (t == 0   ? PICK(q4_pair)
           : t == 1 ? PICK(q6_pair)
                    : PICK(q8_pair))(o, w, a, n, second, a2);
          if (memcmp(second, gold, n * 4))
            return 3;
        } else {
          (t == 3 ? oxe_w6_dense4 : oxe_w6_dense6)(w, a, r, b, panels);
          (t == 3 ? PICK(dense4) : PICK(dense6))(w, a, o, b, panels);
        }
        if (memcmp(o, r, n * 4)) {
          printf("mismatch format=%d k=%d n=%d lane=%d\n", t, k, n, lane);
          return 1;
        }
      }
    }

  for (int t = 0; t < 2; t++)
    for (int z = 0; z < 6; z++) {
      int n = sizes[z], b = z == 5 ? 10 : 8, stride = t ? 840 : 592;
      unsigned char *w = weights + 4;
      fill(w, n / 4 * b * stride);
      for (int j = 0; j < n / 4 * b; j++)
        for (int i = 0; i < (t ? 4 : 8); i++) {
          uint16_t d = 0xabcd;
          memcpy(w + j * stride + 64 + 2 * i, &d, 2);
        }
      static unsigned char act[4][292 * 10];
      static float expected[4][10240], actual[4][10240];
      void *a[4];
      float *y[4];
      for (int i = 0; i < 4; i++) {
        a[i] = act[i];
        y[i] = actual[i];
        fill(act[i], b * 292);
        for (int j = 0; j < b; j++) {
          float d = 0.0123f * (i + 1);
          memcpy(act[i] + 292 * j, &d, 4);
        }
        float *base = expected[i];
        if (t)
          oxe_w7_single(w, a + i, &base, b, n / 4, NULL);
        else
          oxe_w6_dense4(w, a[i], base, b, n / 4);
        memset(actual, 0, sizeof(actual));
        leaves[t * 8 + (b == 10 ? 4 : 0) + i](w, a, y, b, n / 4, NULL);
        for (int j = 0; j <= i; j++)
          if (memcmp(expected[j], y[j], 4 * n)) {
            printf("panel mismatch t=%d n=%d m=%d row=%d\n", t, n, i + 1, j);
            return 4;
          }
      }
    }
  puts("648 bitwise row comparisons passed");
}
