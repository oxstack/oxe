#include <random>
#include <cstdio>
#include <chrono>
#include <vector>
#include "crates/qwen4exp/csrc/mtp_screen.h"

using namespace mtp_screen;

// Original row loop with the same prepared query as the assembly leaf.
extern "C" __attribute__((noipa, aligned(128))) void original(const Block *rows, const Query *q, int blocks, int end,
                                                              float *y) {
    for (int r = 0; r < end; ++r) {
        float s = 0;
        for (int i = 0; i < blocks; ++i) {
            const auto &b = rows[r * blocks + i];
            s += dot(b, q[i]) * (q[i].scale * 0.5f * b.scale());
        }
        y[r] = s;
    }
}

extern "C" decltype(original) fg_mtp_screen4;
int main() {
    constexpr int n = 248320;
    std::vector<Block> w(n * 32);
    float x[2048];
    Query q[32];
    std::vector<float> a(n), b(n);
    for (int seed : {13, 37, 73}) {
        std::mt19937 rng(seed);
        for (auto &v : w) {
            for (auto &c : v.bits)
                c = rng();
            v.residual = rng();
            v.bf16 = 0x3800 + rng() % 2048;
        }
        for (auto &v : x)
            v = int(rng() % 255) - 127;
        for (int j = 0; j < 32; j++)
            q[j] = prepare(x + 64 * j);
        for (int i = -2; i < 153; i++) {
            double t[2];
            for (int j = 0; j < 2; j++) {
                int k = (i & 1) ^ j;
                auto s = std::chrono::steady_clock::now();
                (k ? fg_mtp_screen4 : original)(w.data(), q, 32, n, k ? b.data() : a.data());
                t[k] = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - s).count();
            }
            if (memcmp(a.data(), b.data(), n * sizeof(float))) {
                puts("FAIL");
                return 1;
            }
            if (i >= 0)
                printf("mtp %d %d %.3f %.3f\n", seed, i, t[0], t[1]);
        }
    }
}
