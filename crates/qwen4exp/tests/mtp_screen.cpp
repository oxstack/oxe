// Standalone kernel check. Build with -O3 -mavx2 -fopenmp on x86.
#include "../csrc/mtp_screen.h"
#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <omp.h>
#include <random>
#include <vector>

static std::atomic<int> allocations{0};
void *operator new(size_t n) {
    ++allocations;
    if (auto p = std::malloc(n))
        return p;
    throw std::bad_alloc();
}
void operator delete(void *p) noexcept { std::free(p); }
void operator delete(void *p, size_t) noexcept { std::free(p); }

int main(int argc, char **) {
    using namespace mtp_screen;
    constexpr int d = 2048;
    int n = argc > 1 ? 248320 : 512;
    std::vector<float> w(size_t(n) * d), x(d), y(n), scores(n), ref(n);
    std::vector<Block> rows(size_t(n) * 32);
    std::mt19937 rng(37);
    std::normal_distribution<float> normal;
    for (auto &v : w)
        v = normal(rng);
    for (size_t i = 0; i < rows.size(); ++i)
        rows[i] = pack(w.data() + 64 * i);
    double full = 0, screen = 0;
    int hits = 0;
    for (int t = -1; t < 32; ++t) {
        for (auto &v : x)
            v = normal(rng);
        auto exact = [&](int r) {
            float s = 0;
#pragma omp simd reduction(+ : s)
            for (int i = 0; i < d; ++i)
                s += x[i] * w[r * d + i];
            return s;
        };
        auto start = omp_get_wtime();
#pragma omp parallel for
        for (int r = 0; r < n; ++r)
            ref[r] = exact(r);
        auto mid = omp_get_wtime();
        int before = allocations.load();
#pragma omp parallel
        {
            int a = omp_get_thread_num(), b = omp_get_num_threads();
            score(rows.data(), x.data(), 32, n * a / b, n * (a + 1) / b, scores.data());
        }
        rescore(scores.data(), n, 32, y.data(), exact);
        auto end = omp_get_wtime();
        assert(allocations.load() == before);
        int count = 0;
        for (int i = 0; i < n; ++i)
            if (std::isfinite(y[i])) {
                assert(y[i] == ref[i]);
                ++count;
            }
        assert(count == 32);
        for (int i = 0; i < 512; ++i) {
            auto q = prepare(x.data() + 64 * (i % 32));
            assert(dot(rows[i], q) == scalar(rows[i], q));
        }
        if (t < 0)
            continue;
        hits += std::max_element(y.begin(), y.end()) - y.begin() ==
                std::max_element(ref.begin(), ref.end()) - ref.begin();
        full += mid - start;
        screen += end - mid;
    }
    printf("rows=%d bytes=%zu full_ms=%.3f screen_ms=%.3f hits=%d/32\n", n, rows.size() * sizeof(Block),
           full * 1000 / 32, screen * 1000 / 32, hits);
}
