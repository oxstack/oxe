// Qualification path for the engine's repacked GGUF weights. Each group
// of four ZA tiles has its own subblock scales. Keep float updates in the
// original GEMM or independent GEMV order. Compiled with contraction off.
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <math.h>

extern int oxe_sme_blocks(const int8_t *, const int8_t *, int32_t *, size_t, size_t);

static float half_at(const uint8_t *p, int i) {
    __fp16 h;
    memcpy(&h, p + 2 * i, 2);
    return h;
}
static float float_at(const uint8_t *p, int i) {
    float f;
    memcpy(&f, p + 4 * i, 4);
    return f;
}

static int code(int q, const uint8_t *w, int r, int k) {
    int lane = k / 8, j = r * 8 + k % 8;
    if (q == 8)
        return (int8_t)w[8 + lane * 32 + j];
    int hi = lane / 16 * 4 + lane % 4;
    if (q == 4)
        return (w[128 + (lane / 8 * 4 + lane % 4) * 64 + j] >> (lane / 4 % 2 * 4)) & 15;
    int lo = lane / 16 * 8 + lane % 8;
    int l = w[144 + lo * 64 + j] >> (lane / 8 % 2 * 4);
    int h = w[1168 + hi * 64 + j] >> (lane / 4 % 4 * 2);
    return ((l & 15) | ((h & 3) << 4)) - 32;
}

// One 16-channel tile. Pad the final token group with zero codes.
// Scratch = two 16x256 byte panels and 16x16x16 i32 partial sums.
int oxe_m4_quant(int q, int lanes, int m, int k, int n, const uint8_t *weights, const uint8_t *acts,
                 float *out, int32_t *scratch) {
    int8_t *x = (int8_t *)(scratch + 4096), *y = x + 4096;
    int group = q == 8 ? 4 : 8, wb = q == 8 ? 136 : q == 4 ? 1152 : 1680;
    int ab = q == 8 ? 136 : 1168, blocks = k / (q == 8 ? 32 : 256);
    int width = q == 6 ? 16 : 32, parts = q == 8 ? 4 : 256 / width;
    int step = q == 8 ? 4 : 1;
    memset(out, 0, (size_t)m * n * sizeof(float));
    for (int t = 0; t < m; t += 16) {
        int rows = m - t < 16 ? m - t : 16;
        for (int b = 0; b < blocks; b += step) {
            int sums[16][8] = {0};
            for (int s = 0; s < parts; ++s) {
                int block = b + (q == 8 ? s : 0);
                for (int i = 0; i < 16; ++i) {
                    for (int j = 0; j < width; ++j) {
                        int u = q == 8 ? j : s * width + j;
                        int z = ((s / 4 * (width / 4) + j / 4) * 4 + s % 4) * 64 + i * 4 + j % 4;
                        int v = 0;
                        if (i < rows) {
                            const uint8_t *a = acts + ((t + i) / 4 * blocks + block) * ab;
                            v = (int8_t)a[(q == 8 ? 8 : 16) + (u / 8 * 4 + i % 4) * 8 + u % 8];
                        }
                        x[z] = v;
                        if (q == 4)
                            sums[i][s] += v;
                    }
                }
            }
            for (int c = 0; c < n; c += 16) {
                for (int s = 0; s < parts; ++s) {
                    for (int r = 0; r < 16; ++r) {
                        int block = b + (q == 8 ? s : 0);
                        const uint8_t *w = weights + ((c + r) / group * blocks + block) * wb;
                        for (int j = 0; j < width; ++j) {
                            int z = ((s / 4 * (width / 4) + j / 4) * 4 + s % 4) * 64 + r * 4 + j % 4;
                            y[z] = code(q, w, r % group, q == 8 ? j : s * width + j);
                        }
                    }
                }
                if (!oxe_sme_blocks(x, y, scratch, width / 4, parts / 4))
                    return 0;
                for (int i = 0; i < rows; ++i) {
                    const uint8_t *a = acts + ((t + i) / 4 * blocks + b) * ab;
                    for (int r = 0; r < 16; ++r) {
                        const uint8_t *w = weights + ((c + r) / group * blocks + b) * wb;
                        int row = r % group;
                        float *acc = out + (t + i) * n + c + r;
                        int dot = 0, bias = 0;
                        for (int s = 0; s < parts; ++s) {
                            int part = scratch[((s / 4 * 16 + i) * 4 + s % 4) * 16 + r];
                            if (q == 8) {
                                float d = half_at(w + s * wb, row) * half_at(a + s * ab, i % 4);
                                *acc = fmaf(part, d, *acc);
                            } else if (q == 6) {
                                dot += part * (int8_t)w[16 + s * 8 + row];
                            } else {
                                const uint8_t *p = w + 32 + s * 12 + row % 4;
                                int sc = row < 4 ? p[0] & 63 : (p[8] & 15) | (p[0] >> 6 << 4);
                                int mn = row < 4 ? p[4] & 63 : (p[8] >> 4) | (p[4] >> 6 << 4);
                                bias += sums[i][s] * mn;
                                if (lanes)
                                    *acc = fmaf(part * sc, half_at(w, row) * float_at(a, i % 4), *acc);
                                else
                                    dot += part * sc;
                            }
                        }
                        if (q == 4)
                            *acc -= bias * (half_at(w, row + 8) * float_at(a, i % 4));
                        if (q == 6 || (q == 4 && !lanes))
                            *acc += dot * (half_at(w, row) * float_at(a, i % 4));
                    }
                }
            }
        }
    }
    return 1;
}
