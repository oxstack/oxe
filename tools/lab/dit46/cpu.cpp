#include "check.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <omp.h>
#include <string>
#include <vector>
using namespace std;
extern "C" {
void oxe_quantize_mat_q8_K_4x8(const float *, void *, int64_t);
void oxe_quantize_mat_q8_0_4x8(const float *, void *, int64_t);
void oxe_dot_f16_tile(int, const uint16_t *, int64_t, int, const uint16_t *, int64_t, int, float *,
                      int64_t, int64_t, const int *);
void int_tile(const void *, const void *, void *, int, long);
void bf_tile(const void *, const void *, void *, int, long);
#define PF(t) void oxe_pf_gemm_##t(int, float *, size_t, const void *, const void *, int, int)
PF(q4_K);
PF(q6_K);
PF(q8_0);
}
template <class F> void bench(const char *op, int m, double ops, F f) {
  f();
  for (int i = 0; i < 3; i++) {
    auto t = chrono::steady_clock::now();
    f();
    double ms = chrono::duration<double, milli>(chrono::steady_clock::now() - t).count();
    printf("cpu%d,%s,%d,%d,%.5f,%.3f\n", omp_get_max_threads(), op, m, i, ms, ops / ms / 1e6);
    fflush(stdout);
  }
}
void dense(int m, int k, int n) {
  vector<float> c(m * n);
  double ops = 2. * m * k * n;
  for (int p = 0; p < 5; p++) {
    // Fixed packed payloads for ggml. No conversion or packing in timings.
    int w[] = {144, 210, 272, 256, 512}, a[] = {292, 292, 272, 256, 512};
    int ws = k / 256 * w[p], as = k / 256 * a[p];
    vector<unsigned char> x(m * as, 0x30), y(n * ws, 0x30);
    if (p < 3) {
      vector<float> src(4 * k);
      for (int z = 0; z < 4 * k; z++)
        src[z] = (z % 19 - 8) / 64.f;
      for (int r = 0; r < m; r += 4)
        (p == 2 ? oxe_quantize_mat_q8_0_4x8 : oxe_quantize_mat_q8_K_4x8)(src.data(),
                                                                         x.data() + r * as, k);
    }
    auto pf = p == 0 ? oxe_pf_gemm_q4_K : p == 1 ? oxe_pf_gemm_q6_K : oxe_pf_gemm_q8_0;
    auto tile = p == 3 ? int_tile : bf_tile;
    if (p >= 3) {
      for (auto b : {&x, &y})
        for (size_t i = 0; i < b->size(); i++)
          (*b)[i] = p == 3 ? (i * 17 + i / 11) % 19 - 9 : (i % 2 ? 0x3f : i % 128);
    }
    const char *names[] = {"q4k", "q6k", "q80", "smmla", "bfmmla"};
    bench((string(names[p]) + (k == 4096   ? "_wide"
                               : k == 4608 ? "_dit"
                                           : ""))
              .c_str(),
          m, ops, [&] {
#pragma omp parallel for collapse(2) schedule(dynamic)
            for (int i = 0; i < m; i += 64)
              for (int j = 0; j < n; j += 128) {
                if (p < 3)
                  pf(k, c.data() + i * n + j, n, y.data() + j * ws, x.data() + i * as, 64, 128);
                else
                  for (int u = i; u < i + 64; u += 8)
                    for (int v = j; v < j + 128; v += 8)
                      tile(x.data() + u * as, y.data() + v * ws, c.data() + u * n + v,
                           k / (p == 3 ? 8 : 4), 4L * n);
              }
          });
    if (p < 3) {
      if (!isfinite(c.back()) || c.back() == 0)
        abort();
      continue;
    }
    for (int i : {0, 3, 6, m - 1})
      for (int j : {0, 1, 4, n - 1}) {
        auto get = [&](auto &b, int row, int z) {
          int l = p == 3 ? 8 : 4;
          int idx = row / 8 * 8 * as + (z / l * 64 + row % 8 * 8) + (z % l) * (8 / l);
          return p == 3 ? float((signed char)b[idx]) : 0.5f + b[idx] / 256.f;
        };
        float sum = 0;
        for (int z = 0; z < k; z++)
          sum += get(x, i, z) * get(y, j, z);
        float val = c[i * n + j];
        if (p == 3) {
          int q;
          __builtin_memcpy(&q, &val, 4);
          val = q;
        }
        if (!(abs(val - sum) <= (p == 3 ? 0 : sum * 0.001f))) {
          fprintf(stderr, "bad %s %g %g\n", names[p], val, sum);
          abort();
        }
      }
  }
}

void other(int m) {
  for (string op : {"attn", "attn256", "ada", "norm", "qkrope", "rope3", "conv"}) {
    bool conv = op == "conv", attn = op == "attn" || op == "attn256", ada = op == "ada",
         rope = !ada && !attn && !conv;
    int k = conv ? 128 : ada ? 3072 : op == "attn256" ? 256 : 128;
    int side = m == 1024 ? 512 : 1024;
    int rows = conv ? side * side : rope ? m * 24 : m;
    int nb = conv ? 9 * k * k : attn ? 2 * m * k : rope ? 64 * k : 3 * k;
    vector<float> a(rows * k), b(nb), c(rows * k);
    for (auto buf : {&a, &b})
      for (int i = 0; i < int(buf->size()); i++)
        (*buf)[i] = ((i * 13 + i / 17) % 15 - 7) / 64.f;
    if (rope)
      for (int i = 0; i < nb; i += 2) {
        float theta = (i / k) * powf(10000.f, -(i % 64) / 64.f);
        b[i] = cosf(theta);
        b[i + 1] = sinf(theta);
      }
    double ops = attn ? 4. * m * m * k : conv ? 18. * rows * k * k : 8. * rows * k;
    bench(op.c_str(), conv ? side : m, ops, [&] {
#pragma omp parallel for schedule(dynamic, 64)
      for (int i = 0; i < rows; i++) {
        float *out = c.data() + i * k;
        if (attn) {
          float hi = -1e30f, den = 0;
          fill_n(out, k, 0.f);
          for (int j = 0; j < m; j += 8) {
            float s[8], high = hi;
            for (int r = 0; r < 8; r++) {
              float dot = 0;
#pragma omp simd reduction(+ : dot)
              for (int d = 0; d < k; d++)
                dot += a[i * k + d] * b[(j + r) * k + d];
              s[r] = dot / sqrtf(float(k));
              high = max(high, s[r]);
            }
            float old = expf(hi - high);
            hi = high;
            den *= old;
            for (int r = 0; r < 8; r++) {
              s[r] = expf(s[r] - hi);
              den += s[r];
            }
#pragma omp simd
            for (int d = 0; d < k; d++) {
              float sum = out[d] * old;
              for (int r = 0; r < 8; r++)
                sum += s[r] * b[(m + j + r) * k + d];
              out[d] = sum;
            }
          }
          for (int d = 0; d < k; d++)
            out[d] /= den;
        } else if (conv) {
          float sum[128] = {};
          for (int t = 0; t < 9; t++) {
            int y = i / side + t / 3 - 1, x = i % side + t % 3 - 1;
            if (y < 0 || x < 0 || y >= side || x >= side)
              continue;
            for (int d = 0; d < 128; d++) {
              float v = a[(y * side + x) * 128 + d];
#pragma omp simd
              for (int j = 0; j < 128; j++)
                sum[j] += v * b[(t * 128 + d) * 128 + j];
            }
          }
          copy_n(sum, 128, out);
        } else {
          float ss = 0;
#pragma omp simd reduction(+ : ss)
          for (int d = 0; d < k; d++)
            ss += a[i * k + d] * a[i * k + d];
          float inv = 1 / sqrtf(ss / k + 1e-6f);
          if (ada) {
#pragma omp simd
            for (int d = 0; d < k; d++)
              out[d] = (a[i * k + d] * inv * (1 + b[d]) + b[d + k]) * b[d + 2 * k];
          } else if (op == "norm") {
            for (int d = 0; d < 128; d++)
              out[d] = a[i * 128 + d] * inv;
          } else {
            int token = i / 24;
            bool third = op == "rope3";
            for (int d = 0; d < 128; d += 2) {
              int pos = third && d < 32 ? 1 : d < 64 ? token % 64 : token / 64;
              int z = pos * 128 + d;
              float x = a[i * 128 + d] * inv, y = a[i * 128 + d + 1] * inv;
              out[d] = x * b[z] - y * b[z + 1];
              out[d + 1] = y * b[z] + x * b[z + 1];
            }
          }
        }
      }
    });
    check(op, m, k, rows, a.data(), b.data(), c.data());
  }
}
extern "C" {
void i8g_probe_sdot4x4(const int8_t *, const int8_t *, size_t, int32_t *);
void i8g_dot8x8(const int8_t *, const int8_t *, size_t, int32_t *);
}
// Compare both existing raw integer tiles with identical logical matrices.
void integer_baselines(int m, int k) {
  vector<int8_t> a(m * k), w(k * k);
  vector<int> result(m * k), reference(m * k);
  for (int tile : {8, 4}) {
    auto pack = [&](vector<int8_t> &data, int seed) {
      int step = 64 / tile;
      for (int row = 0; row < int(data.size()) / k; row++)
        for (int z = 0; z < k; z++)
          data[row / tile * tile * k + z / step * 64 + row % tile * step + z % step] =
              ((row * seed + z * 13 + z / 17) % 255) - 127;
    };
    pack(a, 7);
    pack(w, 11);
    auto f = tile == 8 ? i8g_dot8x8 : i8g_probe_sdot4x4;
    string name = tile == 8 ? "i8g" : "sdot";
    if (k == 4608)
      name += "_dit";
    bench(name.c_str(), m, 2. * m * k * k, [&] {
#pragma omp parallel for collapse(2) schedule(dynamic)
      for (int i = 0; i < m; i += 64)
        for (int j = 0; j < k; j += 128)
          for (int u = i; u < i + 64; u += tile)
            for (int v = j; v < j + 128; v += tile) {
              int tmp[64];
              f(a.data() + u * k, w.data() + v * k, k * tile / 64, tmp);
              for (int r = 0; r < tile; r++)
                copy_n(tmp + r * tile, tile, result.data() + (u + r) * k + v);
            }
    });
    if (tile == 8) {
      // Time the strided trial on the same bytes and 64x128 work units.
      bench(k == 4608 ? "paired_smmla_dit" : "paired_smmla", m, 2. * m * k * k, [&] {
#pragma omp parallel for collapse(2) schedule(dynamic)
        for (int i = 0; i < m; i += 64)
          for (int j = 0; j < k; j += 128)
            for (int u = i; u < i + 64; u += 8)
              for (int v = j; v < j + 128; v += 8)
                int_tile(a.data() + u * k, w.data() + v * k, reference.data() + u * k + v,
                         k / 8, k * 4L);
      });
    }
    if (reference != result)
      abort();
  }
}

extern "C" {
void i8g_fattn_qk_f32(const float *, const float *, size_t, size_t, float *, size_t);
void i8g_fattn_pv_f32(const float *, const float *, size_t, size_t, size_t, float *);
float i8g_fattn_softmax_f32(const float *, size_t, size_t, float, float *, size_t);
}
// One head. Transpose and prescale Q before timing, as in image-dit.
void flash(int m, int k) {
  string op = k == 128 ? "flash" : "flash256";
  vector<float> a(m * k), b(2 * m * k), c(m * k), qt(m * k), kt(m * k), vt(m * k);
  for (auto buf : {&a, &b})
    for (int i = 0; i < int(buf->size()); i++)
      (*buf)[i] = ((i * 13 + i / 17) % 15 - 7) / 64.f;
  for (int i = 0; i < m; i++)
    for (int d = 0; d < k; d++) {
      int j = i / 8 * k * 8 + d * 8 + i % 8;
      qt[j] = a[i * k + d] / sqrtf(k);
      kt[j] = b[i * k + d];
      vt[d / 8 * m * 8 + i * 8 + d % 8] = b[(i + m) * k + d];
    }
  bench(op.c_str(), m, 4. * m * m * k, [&] {
#pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < m; i += 8) {
      constexpr int block = 128;
      float score[8 * block], prob[8 * block], hi[8], den[8] = {};
      fill_n(hi, 8, -1e30f);
      float *out = c.data() + i * k;
      fill_n(out, 8 * k, 0.f);
      for (int j = 0; j < m; j += block) {
        i8g_fattn_qk_f32(qt.data() + i * k, kt.data() + j * k, k, block / 8, score, block);
        for (int r = 0; r < 8; r++) {
          auto row = score + r * block;
          float top = max(hi[r], *max_element(row, row + block));
          float old = expf(hi[r] - top);
          hi[r] = top;
          den[r] = old * den[r] + i8g_fattn_softmax_f32(row, block, block, top, prob, r);
          for (int d = 0; d < k; d++)
            out[r * k + d] *= old;
        }
        i8g_fattn_pv_f32(prob, vt.data() + j * 8, block, k, m * 8, out);
      }
      for (int r = 0; r < 8; r++)
        for (int d = 0; d < k; d++)
          out[r * k + d] /= den[r];
    }
  });
  check(op, m, k, m, a.data(), b.data(), c.data());
}

extern "C" void conv_tap(const float *, const float *, float *);
void conv_asm(int side) {
  int rows = side * side;
  vector<float> a(rows * 128), b(9 * 128 * 128), c(rows * 128);
  for (auto buf : {&a, &b})
    for (int i = 0; i < int(buf->size()); i++)
      (*buf)[i] = ((i * 13 + i / 17) % 15 - 7) / 64.f;
  bench("conv_asm", side, 18. * rows * 128 * 128, [&] {
#pragma omp parallel for schedule(dynamic)
    for (int y = 0; y < side; y++) {
      float border[4 * 128];
      for (int x = 0; x < side; x += 4) {
        auto out = c.data() + (y * side + x) * 128;
        fill_n(out, 4 * 128, 0.f);
        for (int t = 0; t < 9; t++) {
          int yy = y + t / 3 - 1, xx = x + t % 3 - 1;
          if (yy < 0 || yy >= side)
            continue;
          auto row = a.data() + yy * side * 128;
          const float *input;
          if (xx < 0 || xx + 4 > side) {
            fill_n(border, 4 * 128, 0.f);
            if (xx < 0)
              copy_n(row, 3 * 128, border + 128);
            else
              copy_n(row + xx * 128, 3 * 128, border);
            input = border;
          } else
            input = row + xx * 128;
          for (int j = 0; j < 128; j += 16)
            conv_tap(input, b.data() + t * 128 * 128 + j, out + j);
        }
      }
    }
  });
  check("conv", side == 512 ? 1024 : 4096, 128, rows, a.data(), b.data(), c.data());
}

int main(int argc, char **argv) {
  const string suite = argc > 1 ? argv[1] : "main";
  if (suite == "conv") {
    conv_asm(512);
    conv_asm(1024);
    return 0;
  }
  if (suite == "flash") {
    for (int m : {1024, 4096})
      for (int k : {128, 256})
        flash(m, k);
    return 0;
  }
  if (suite == "integer") {
    for (int m : {1024, 4096})
      for (int k : {3072, 4608})
        integer_baselines(m, k);
    return 0;
  }
  for (int m : {128, 1024, 4096}) {
    dense(m, 3072, 3072);
    if (m == 128)
      continue;
    dense(m, 4096, 16384);
    dense(m, 4608, 4608);
    constexpr int k = 3072;
    vector<uint16_t> x(m * k, 0x2800), y(k * k, 0x2800);
    vector<float> out(m * k);
    bench("fp16", m, 2. * m * k * k, [&] {
#pragma omp parallel for collapse(2) schedule(dynamic)
      for (int i = 0; i < m; i += 64)
        for (int j = 0; j < k; j += 128)
          oxe_dot_f16_tile(k, y.data() + j * k, k, 128, x.data() + i * k, k, 64,
                           out.data() + i * k + j, 1, k, nullptr);
    });
    if (out.back() != 3.f)
      abort();
    // Existing 8-query FP32 tile also computes prepacked AB^T.
    vector<float> q(m * k, 1.f / 16), w(k * k, 1.f / 32);
    bench("fp32", m, 2. * m * k * k, [&] {
#pragma omp parallel for collapse(2) schedule(dynamic)
      for (int i = 0; i < m; i += 64)
        for (int j = 0; j < k; j += 128)
          for (int u = i; u < i + 64; u += 8)
            i8g_fattn_qk_f32(q.data() + u * k, w.data() + j * k, k, 16, out.data() + u * k + j, k);
    });
    if (out.back() != 6.f)
      abort();
    other(m);
  }
}
