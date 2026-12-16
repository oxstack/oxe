// Link against the production ggml-base archive. Input is a raw Q8_0 embedding slice.
#include <algorithm>
#include <cstdint>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <random>
#include <vector>

extern "C" {
void dequantize_row_q8_0(const void *, float *, int64_t);
void quantize_row_q2_K_ref(const float *, void *, int64_t);
void quantize_row_q2_0_ref(const float *, void *, int64_t);
void quantize_row_q8_K_ref(const float *, void *, int64_t);
void quantize_row_q8_0_ref(const float *, void *, int64_t);
using Kernel = void(int, size_t, const uint8_t *, size_t, const uint8_t *const *, float *const *, size_t);
Kernel grouped, baseline, candidate;
}

int main() {
    constexpr int rows = 4096, width = 3072;
    std::vector<uint8_t> raw(rows * width / 32 * 34);
    if (fread(raw.data(), 1, raw.size(), stdin) != raw.size()) return 2;
    std::mt19937 rng(904);
    std::uniform_real_distribution<float> sample(-1.f, 1.f);
    std::vector<float> x(rows * width);
    for (int type : {10, 42}) {
        const bool k = type == 10;
        const int block = k ? 256 : 64, wb = k ? 84 : 18, ab = k ? 292 : 68;
        std::vector<uint8_t> weights(rows * width / block * wb);
        std::vector<uint8_t> activation(9 * width / block * ab);
        const uint8_t *acts[9];
        static float ref[9][rows], result[9][rows];
        float *out[9], *expected[9];
        for (int i = 0; i < 9; ++i) {
            acts[i] = activation.data() + i * width / block * ab;
            out[i] = result[i];
            expected[i] = ref[i];
        }
        Kernel *variants[] = {grouped, baseline, candidate};
        constexpr int count = std::size(variants);
        for (bool real : {false, true}) {
            if (real) dequantize_row_q8_0(raw.data(), x.data(), x.size());
            else for (auto &v : x) v = sample(rng);
            (k ? quantize_row_q2_K_ref : quantize_row_q2_0_ref)(x.data(), weights.data(), x.size());
            for (int w : {block, 768, 2048, width}) {
                for (int i = 0; i < 9 * width; ++i) x[i] = sample(rng);
                (k ? quantize_row_q8_K_ref : quantize_row_q8_0_ref)(x.data(), activation.data(), 9 * width);
                for (int n = 1; n <= 9; ++n) {
                    grouped(type, w, weights.data(), rows, acts, expected, n);
                    for (int j = 1; j < count; ++j) {
                        memset(result, 0xff, sizeof(result));
                        variants[j](type, w, weights.data(), rows, acts, out, n);
                        for (int i = 0; i < n; ++i)
                            for (int r = 0; r < rows; ++r)
                                if (!std::isfinite(ref[i][r]) || memcmp(&ref[i][r], &result[i][r], 4)) {
                                    fprintf(stderr, "Mismatch type=%d real=%d width=%d T=%d variant=%d lane=%d row=%d\n",
                                            type, real, w, n, j, i, r);
                                    return 1;
                                }
                    }
                }
            }
        }
        for (int run = 0; run < 3; ++run) {
            for (int n = 1; n <= 8; ++n) {
                constexpr int trials = 15, batch = 256, w = 2048;
                double times[count][trials];
                for (int trial = -1; trial < trials; ++trial) {
                    const auto *p = weights.data() + (trial + 1) * batch * (w / block) * wb;
                    for (int idx = 0; idx < count; ++idx) {
                        int j = (idx + run + trial + 1) % count;
                        auto start = std::chrono::steady_clock::now();
                        variants[j](type, w, p, batch, acts, out, n);
                        auto stop = std::chrono::steady_clock::now();
                        if (trial >= 0) times[j][trial] = std::chrono::duration<double, std::micro>(stop - start).count();
                    }
                }
                printf("%d %d %d", type, run, n);
                for (auto &samples : times) {
                    std::sort(samples, samples + trials);
                    printf(" %.3f", samples[trials / 2]);
                }
                puts("");
            }
        }
    }
}
