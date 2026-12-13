// Standalone differential driver for oxe_pfa2x.cpp. See ARM64-ROUND4.md.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

extern "C" int64_t oxe_pfa2x_scratch_bytes(int, int, int);
extern "C" int oxe_pfa2x_unit(int, int, int, int, float, const uint16_t *, const uint16_t *,
                              int64_t, int, const uint16_t *, int, int, void *, int64_t, float *);

static uint32_t state = 123;
static void fill(std::vector<uint16_t> &v, bool edge) {
    const uint16_t cases[] = {0, 0x8000, 1, 0x8001, 0x03ff, 0x83ff, 0x3c00, 0xbc00};
    for (auto &x : v) {
        state = 1664525 * state + 1013904223;
        x = edge ? cases[state >> 29] : (state >> 16) & 0xbbff;
    }
}

static void check(int fold, int hd, int cols, int group, int start, int ch, bool edge) {
    const int ctx = (start + (cols - 1) / group + 32) / 32 * 32;
    const int stride = ctx + 32;
    std::vector<uint16_t> k(ctx * hd), vt(stride * hd), q(cols * hd);
    fill(k, edge);
    fill(vt, edge);
    fill(q, edge);
    const int64_t bytes = oxe_pfa2x_scratch_bytes(hd, cols, ch);
    std::vector<uint8_t> scratch(bytes + 2, 0xa5);
    std::vector<float> out(cols * hd + 2, -42.0f);
    if (oxe_pfa2x_unit(hd, cols, group, start, edge ? -0.125f : 0.0625f, k.data(), vt.data(),
                       stride, ctx, q.data(), ch, fold, scratch.data() + 1, bytes, out.data() + 1))
        abort();
    if (scratch.front() != 0xa5 || scratch.back() != 0xa5 || out.front() != -42 || out.back() != -42)
        abort();
    if (fwrite(out.data() + 1, sizeof(float), cols * hd, stdout) != size_t(cols * hd)) abort();
}

int main(int argc, char **argv) {
    if (argc == 2) {
        check(atoi(argv[1]), 64, 16, 8, 62, 64, false);
    } else {
        for (int fold : {8, 16, 32}) {
            for (bool edge : {false, true}) {
                for (int cols = 1; cols <= 17; ++cols)
                    check(fold, 32, cols, 1, 31, 32, edge);
                check(fold, 64, 31, 3, 0, 128, edge);
                check(fold, 128, 64, 8, 126, 128, edge);
                check(fold, 256, 256, 8, 511, 512, edge);
            }
            // Cross a 64K boundary with one column masked in the final chunk.
            check(fold, 32, 3, 1, 65535, 128, false);
        }
    }
    return fflush(stdout) != 0;
}
