// Exercise the production fused panels with deterministic, finite scales.
// Build twice using experts.sh. Only the assembly schedule differs.
#include "oxe_shim.cpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>

extern "C" void oxe_w10_gu4(const void *, const void *, const void *, float *, void *, int);

static block_q4_Kx8 gate[512], up[512];
static block_q5_Kx8 down[512];
static block_q8_K input[25][8], mid[25][2];
static float gate_tmp[25][256], up_tmp[25][256], output[25][2048];

#include "timing.h"

int main() {
    std::mt19937 rng(90);
    auto fill = [&](auto &panel) {
        for (auto &block : panel) {
            auto p = reinterpret_cast<unsigned char *>(&block);
            for (size_t i = 0; i < sizeof block; ++i)
                p[i] = rng();
            for (auto &x : block.d)
                x = 0x1000;
            for (auto &x : block.dmin)
                x = 0x1000;
        }
    };
    fill(gate);
    fill(up);
    fill(down);
    const void *a[25], *y[25];
    void *dst[25];
    float *g[25], *u[25], *out[25];
    for (int i = 0; i < 25; ++i) {
        a[i] = input[i];
        y[i] = dst[i] = mid[i];
        g[i] = gate_tmp[i];
        u[i] = up_tmp[i];
        out[i] = output[i];
        for (auto &block : input[i]) {
            block.d = 1.f / 128;
            for (int j = 0; j < 256; ++j) {
                block.qs[j] = int(rng() % 255) - 127;
                block.bsums[j / 16] += block.qs[j];
            }
        }
    }
    for (int t : {1, 4, 8, 25}) {
        auto gu = measure(40, [&] {
            for (int i = 0; i < t; i += 16) {
                int m = std::min(16, t - i);
                if (m == 1)
                    oxe_w10_gu4(gate, up, a[i], g[i], dst[i], 64);
                else
                    oxe_w10_lanes(4, gate, up, a + i, g + i, u + i, dst + i, m, 2);
            }
        });
        auto dn = measure(40, [&] {
            for (int i = 0; i < t; i += 8)
                if (!oxe_vl_q5k_nlanes(512, out + i, down, y + i, std::min(8, t - i), 2048))
                    abort();
        });
        for (int i = 0; i < t; ++i)
            for (float x : output[i])
                if (!std::isfinite(x))
                    abort();
        fwrite(mid, sizeof mid[0], t, stdout);
        fwrite(output, sizeof output[0], t, stdout);
        fprintf(stderr, "expert,%d,%.2f,%.2f,%.2f,%.2f\n", t, gu.ns, dn.ns, gu.cycles, dn.cycles);
    }
}
