#include <algorithm>
#include <array>
#ifndef __APPLE__
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <omp.h>
#include <random>
#include <sched.h>
#include <unistd.h>

using Decode = void(int, float *, const void *, const void *, int);
using Wide = void(int, float *const *, const void *, const void *const *, int,
                  int);
extern "C" {
int oxe_vl_gemv(int, int, float *const *, const void *, const void *const *,
                int, int);
#define DECL(S, T) Decode decode##S##_oxe_w14_q##T
#define GEMM(S, T) Wide verify##S##_oxe_w14_q##T
#define BOTH(S)                                                                \
  DECL(S, 4);                                                                  \
  DECL(S, 5);                                                                  \
  DECL(S, 6);                                                                  \
  DECL(S, 80);                                                                 \
  GEMM(S, 4);                                                                  \
  GEMM(S, 5);                                                                  \
  GEMM(S, 6);                                                                  \
  GEMM(S, 80_pairs)
BOTH(stock);
BOTH(0);
BOTH(64);
BOTH(128);
Decode oxe_w12_q4, oxe_w12_q6, oxe_w13_q4_4, oxe_w13_q6_4;
}
#define D(T)                                                                   \
  {decodestock_oxe_w14_q##T, decode0_oxe_w14_q##T, decode64_oxe_w14_q##T,      \
   decode128_oxe_w14_q##T}
#define W(T)                                                                   \
  {verifystock_oxe_w14_q##T, verify0_oxe_w14_q##T, verify64_oxe_w14_q##T,      \
   verify128_oxe_w14_q##T}

static unsigned char *matrix(size_t bytes) {
  auto p =
      (unsigned char *)aligned_alloc(16384, (bytes + 16383) / 16384 * 16384);
  if (!p)
    abort();
  std::mt19937 rng(101);
  for (size_t i = 0; i < bytes; i++)
    p[i] = rng();
  return p;
}

void run(int t, int m, std::array<Decode *, 4> d, std::array<Wide *, 4> g,
         Decode *a, Decode *b) {
  constexpr int k = 2048, n = 2048;
  const int threads = omp_get_max_threads();
  int nb = k / (t == 80 ? 32 : 256), act = t == 80 ? 34 : 292,
      rec = t == 4   ? 1152
            : t == 5 ? 1408
            : t == 6 ? 1680
                     : 136;
  int bytes = nb * rec * (n / (t == 80 ? 4 : 8));
  int copies = m == 1 ? 4 : 1;
  auto w = matrix(bytes * threads * copies), x = matrix(nb * act * m);
  for (int i = 0; i < bytes * threads * copies; i += rec)
    for (int j = 1; j < (t <= 5 ? 32 : t == 6 ? 16 : 8); j += 2)
      w[i + j] = 0x28;
  for (int i = 0; i < nb * act * m; i += act) {
    auto p = x + i;
    if (t == 80)
      p[1] = 0x30;
    else {
      float scale = 0.03125f;
      memcpy(p, &scale, 4);
      for (int j = 0; j < 16; j++) {
        short sum = 0;
        for (int h = 0; h < 16; h++)
          sum += (signed char)p[4 + j * 16 + h];
        memcpy(p + 260 + 2 * j, &sum, 2);
      }
    }
  }
  int len = n * threads * m * copies;
  auto ref = matrix(len * 4), out = matrix(len * 4);
  auto call = [&](int id, unsigned char *dst) {
#pragma omp parallel for schedule(static)
    for (int thread = 0; thread < threads; thread++) {
      for (int c = 0; c < copies; c++) {
        int i = thread * copies + c;
        auto weight = w + i * bytes;
        float *y[128];
        const void *xs[128];
        for (int j = 0; j < m; j++) {
          xs[j] = x + j * nb * act;
          y[j] = (float *)dst + (i * m + j) * n;
        }
        if (!id) {
          for (int j = 0; j < m; j += 8)
            if (!oxe_vl_gemv(t, k, y + j, weight, xs + j, std::min(m, 8), n))
              abort();
        } else if (m > 1)
          g[id - 1](k, y, weight, xs, n, m);
        else
          (id == 5 ? a : id == 6 ? b : d[id - 1])(k, y[0], weight, xs[0], n);
      }
    }
  };
  call(0, ref);
  int count = m == 1 && a ? 7 : 5;
  double time[7][7];
  for (int r = 0; r < 7; r++)
    for (int j = 0; j < count; j++) {
      int id = (r + j) % count;
      auto start = std::chrono::steady_clock::now();
      call(id, out);
      time[id][r] = std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - start)
                        .count();
      if (memcmp(out, ref, len * 4)) {
        printf("mismatch %d %d %d\n", t, m, id);
        exit(1);
      }
    }
  printf("Q%d M%d %s", t, m, m == 1 ? "GB/s" : "Gop/s");
  for (int id = 0; id < count; id++) {
    std::sort(time[id], time[id] + 7);
    printf(" %.3f", (m == 1 ? double(bytes) * threads * copies : 2. * len * k) /
                        1e9 / time[id][3]);
  }
  puts("");
  free(w);
  free(x);
  free(ref);
  free(out);
}

// Two writers touch different counters in the same 256-byte-aligned array.
static void sharing() {
  alignas(256) std::atomic<unsigned> words[128]{};
  for (int stride : {64, 128, 256}) {
    std::array<double, 7> samples;
    for (double &sec : samples) {
      auto start = std::chrono::steady_clock::now();
#pragma omp parallel num_threads(2)
      {
        auto &word = words[omp_get_thread_num() * stride / sizeof(words[0])];
        for (int j = 0; j < 1000000; j++)
          word.fetch_add(1, std::memory_order_relaxed);
      }
      sec = std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                          start)
                .count();
    }
    std::sort(samples.begin(), samples.end());
    printf("spacing=%d bytes %.4f ms\n", stride, samples[3] * 1000);
  }
}

int main() {
#ifndef __APPLE__
  auto h = getauxval(AT_HWCAP), h2 = getauxval(AT_HWCAP2);
  if (!(h & HWCAP_CPUID) || !(h & HWCAP_ASIMDDP) || !(h2 & HWCAP2_I8MM) ||
      !(h & HWCAP_ASIMDHP))
    return 1;
  unsigned long ctr;
  asm volatile("mrs %0, ctr_el0" : "=r"(ctr));
  printf("hwcap=%lx hwcap2=%lx ctr=%lx DminLine=%lu page=%ld\n", h, h2, ctr,
         4ul << ((ctr >> 16) & 15), sysconf(_SC_PAGESIZE));
#pragma omp parallel
  {
    if (omp_get_num_threads() != 4 ||
        sched_getcpu() != 4 + omp_get_thread_num())
      abort();
  }
  sharing();
#endif
  puts("VL W14 LDP LDP64 LDP128 [W12 W13]");
  for (int m : {1, 128}) {
    run(4, m, D(4), W(4), oxe_w12_q4, oxe_w13_q4_4);
    run(5, m, D(5), W(5), nullptr, nullptr);
    run(6, m, D(6), W(6), oxe_w12_q6, oxe_w13_q6_4);
    run(80, m, D(80), W(80_pairs), nullptr, nullptr);
  }
}
