// Linux ARM64. Both release shims see identical weights, activations and
// worker placement. Time each ABBA leg through the last worker's arrival.
#include <algorithm>
#include <array>
#include <barrier>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <pthread.h>
#include <thread>
#include <vector>

using Kernel = int(int, int, float *const *, const void *, const void *const *, int, int);
extern "C" Kernel wide_on, wide_off;
constexpr int workers = 8, rows = 8192, slice = rows / workers;
static std::barrier sync_point(workers);

static double median(std::array<double, 12> samples) {
    std::sort(samples.begin(), samples.end());
    return (samples[5] + samples[6]) / 2;
}

int main() {
    using Clock = std::chrono::steady_clock;
    std::vector<unsigned char> weights(rows * 4096 / 256 * 210);
    alignas(64) unsigned char acts[16][16 * 292];
    unsigned seed = 854027;
    auto fill = [&](unsigned char *p, int n) {
        while (n--) {
            seed = seed * 1664525 + 1013904223;
            *p++ = seed >> 24;
        }
    };
    for (auto &a : acts) {
        fill(a, sizeof a);
        for (int j = 0; j < 16; ++j) {
            float d = 0.00125f;
            memcpy(a + 292*j, &d, sizeof d);
        }
    }
    puts("type K T off_us on_us speedup");
    for (int q : {4, 6}) for (int k : {512, 2048, 4096}) {
        const int block = q == 4 ? 1152 : 1680;
        const int bytes = rows / 8 * k / 256 * block;
        fill(weights.data(), bytes);
        for (int j = 0; j < bytes; j += block)
            for (int i = 1; i < (q == 4 ? 32 : 16); i += 2)
                weights[j+i] = 0x17; // finite FP16 scale and minimum

        std::vector<std::thread> pool;
        for (int cpu = 0; cpu < workers; ++cpu) pool.emplace_back([&, cpu] {
            cpu_set_t mask;
            CPU_ZERO(&mask);
            CPU_SET(cpu, &mask);
            if (pthread_setaffinity_np(pthread_self(), sizeof mask, &mask)) abort();
            const void *input[16];
            float *output[16];
            alignas(64) float y[16][slice], ref[16][slice];
            for (int i = 0; i < 16; ++i) {
                input[i] = acts[i];
                output[i] = y[i];
            }
            const auto *w = weights.data() + cpu * (bytes / workers);
            for (int t : {2, 4, 6, 7, 8, 12, 16}) {
                auto run = [&](Kernel *f) {
                    if (!f(q, k, output, w, input, t, slice)) abort();
                };
                run(wide_off);
                memcpy(ref, y, t * sizeof y[0]);
                run(wide_on);
                if (memcmp(ref, y, t * sizeof y[0])) abort();

                const int reps = 65536 / k;
                std::array<double, 12> samples[2];
                for (int j = 0; j < 24; ++j) {
                    const int mode = j % 4 == 1 || j % 4 == 2;
                    auto fn = mode ? wide_on : wide_off;
                    sync_point.arrive_and_wait();
                    auto start = Clock::now();
                    for (int i = 0; i < reps; ++i) run(fn);
                    sync_point.arrive_and_wait();
                    auto dt = std::chrono::duration<double, std::micro>(Clock::now() - start);
                    samples[mode][j/2] = dt.count() / reps;
                }
                if (cpu == 0) {
                    const double a = median(samples[0]), b = median(samples[1]);
                    printf("Q%dK %d %d %.3f %.3f %.3f\n", q, k, t, a, b, a/b);
                }
            }
        });
        for (auto &p : pool) p.join();
    }
}
