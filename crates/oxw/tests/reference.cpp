#include "../include/oxw.h"
#include <cstdio>
#include <cstring>
#ifdef OXW_GGML
#include "ggml-quants.h"
#endif

// Independent row traversal of the original GGML blocks.
using byte = unsigned char;
static float source(const byte *p, int l, int i) {
    int j = i / 32, x = i % 32;
    if (l == 5)
        return oxw_half(p) * (((p[2 + i / 4] >> (2 * (i % 4))) & 3) - 1);
    if (l == 4) {
        int s = p[i / 16], q = (p[16 + i / 128 * 32 + x] >> (2 * (j % 4))) & 3;
        return oxw_half(p + 80) * (s % 16) * q - oxw_half(p + 82) * (s / 16);
    }
    if (l == 3) {
        int sc =
            ((p[4 + j / 2] >> (4 * (j % 2))) & 15) + 16 * (((p[2] + 256 * p[3]) >> (2 * j)) & 3);
        int code = (p[8 + 16 * j + x % 16] >> (4 * (x / 16))) & 15;
        return oxw_half(p) * (sc - 32) * oxw_iq[code];
    }
    int sc = j < 4 ? p[4 + j] % 64 : p[8 + j] % 16 + 16 * (p[j] / 64);
    int mn = j < 4 ? p[8 + j] % 64 : p[8 + j] / 16 + 16 * (p[4 + j] / 64);
    int q = (p[(l == 2 ? 48 : 16) + 32 * (j / 2) + x] >> (4 * (j % 2))) & 15;
    if (l == 2)
        q += 16 * ((p[16 + x] >> j) & 1);
    return oxw_half(p) * sc * q - oxw_half(p + 2) * mn;
}
static bool same(float a, float b) {
    return !std::memcmp(&a, &b, 4) || (std::isnan(a) && std::isnan(b));
}
int main() {
    alignas(64) byte tile[2240], b[176];
    int sizes[] = {0, 144, 176, 136, 84, 18}, strides[] = {0, 1216, 1472, 1152, 2240, 576};
    for (int l = 1; l <= 5; l++)
        for (int n = 0; n < 128; n++) {
            if (!std::fread(tile, strides[l], 1, stdin))
                return 1;
            for (int r = 0; r < 8; r++) {
                if (!std::fread(b, sizes[l], 1, stdin))
                    return 2;
                int k = l == 5 ? 64 : 256;
#ifdef OXW_GGML
                float y[256];
                switch (l) {
                case 1:
                    dequantize_row_q4_K((block_q4_K *)b, y, k);
                    break;
                case 2:
                    dequantize_row_q5_K((block_q5_K *)b, y, k);
                    break;
                case 3:
                    dequantize_row_iq4_xs((block_iq4_xs *)b, y, k);
                    break;
                case 4:
                    dequantize_row_q2_K((block_q2_K *)b, y, k);
                    break;
                case 5:
                    dequantize_row_q2_0((block_q2_0 *)b, y, k);
                    break;
                }
#endif
                float a = 0, c = 0;
                for (int i = 0; i < k; i++) {
                    float u = source(b, l, i), v = oxw_value(tile, l, r, i), rust;
                    if (!std::fread(&rust, 4, 1, stdin))
                        return 3;
                    if (!same(u, v) || !same(u, rust))
                        return 4;
#ifdef OXW_GGML
                    if (!same(u, y[i]))
                        return 5;
#endif
                    float act = float((i * 73 + n) % 97 - 48) / 37;
                    a += u * act;
                    c += v * act;
                }
                if (!same(a, c))
                    return 6;
            }
        }
}
