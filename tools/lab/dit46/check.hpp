#pragma once
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

inline void check(const std::string &op, int m, int k, int rows, const float *a, const float *b,
                  const float *c) {
  const bool attn = op == "attn" || op == "attn256" || op == "sub" || op == "sub256" ||
                    op == "flash" || op == "flash256";
  const bool h = op == "fp16" || op == "dit16", ada = op == "ada", conv = op == "conv";
  const bool rope = op == "norm" || op == "qkrope" || op == "rope3";
  const int side = m == 1024 ? 512 : 1024, n = k;
  // Compare interior and boundary outputs to scalar dot products.
  for (int i : {0, rows / 2 + 7, rows - 1})
    for (int j : {0, 13, n - 1}) {
      double ref = 0;
      if (attn) {
        double den = 0;
        for (int z = 0; z < m; z++) {
          double dot = 0;
          for (int d = 0; d < k; d++)
            dot += a[i * k + d] * b[z * k + d];
          double w = exp(dot / sqrt(double(k)));
          ref += w * b[(m + z) * k + j];
          den += w;
        }
        ref /= den;
      } else if (ada || rope) {
        double ss = 0;
        for (int d = 0; d < k; d++)
          ss += a[i * k + d] * a[i * k + d];
        double inv = 1 / sqrt(ss / k + 1e-6);
        ref = a[i * k + j] * inv;
        if (ada)
          ref = (ref * (1 + b[j]) + b[j + k]) * b[j + 2 * k];
        else if (op != "norm") {
          int token = i / 24;
          int pos = j < 64 ? token % 64 : token / 64;
          if (op == "rope3")
            pos = j < 32 ? 1 : j < 64 ? token % 64 : token / 64;
          int off = pos * k + (j & ~1);
          ref = ref * b[off] + (j % 2 ? 1 : -1) * a[i * k + (j ^ 1)] * inv * b[off + 1];
        }
      } else {
        for (int z = 0; z < (conv ? 9 : 1); z++) {
          int row = i;
          if (conv) {
            int y = i / side + z / 3 - 1, x = i % side + z % 3 - 1;
            if (y < 0 || x < 0 || y >= side || x >= side)
              continue;
            row = y * side + x;
          }
          for (int d = 0; d < k; d++) {
            ref += h ? float(reinterpret_cast<const _Float16 *>(a)[row * k + d]) *
                           float(reinterpret_cast<const _Float16 *>(b)[(z * k + d) * n + j])
                     : a[row * k + d] * b[(z * k + d) * n + j];
            if (h)
              ref = float((_Float16)ref);
          }
        }
      }
      float actual = h ? float(reinterpret_cast<const _Float16 *>(c)[i * n + j]) : c[i * n + j];
      if (!(std::abs(ref - actual) < 0.0001)) {
        fprintf(stderr, "%s %d %d expected %.8f got %.8f\n", op.c_str(), i, j, ref, actual);
        abort();
      }
    }
}
