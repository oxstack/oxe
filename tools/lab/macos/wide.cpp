// Raw packed 8x8 integer tile, including output stores, excluding scales.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
extern "C" void i8g_dot8x8(const int8_t *, const int8_t *, size_t, int32_t *);

int main() {
    constexpr int m = 4096, d = 4608;
    std::vector<int8_t> x(m*d, 1), w(d*d, 2);
    std::vector<int32_t> y(m*d);
    std::array<double, 7> times;
    for (int trial = -1; trial < 7; ++trial) {
        auto start = std::chrono::steady_clock::now();
#pragma omp parallel for schedule(static)
        for (int i = 0; i < m; i += 8)
            for (int j = 0; j < d; j += 8)
                i8g_dot8x8(x.data()+i*d, w.data()+j*d, d/8, y.data()+i*d+j*8);
        double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        if (trial >= 0) times[trial] = seconds;
        if (!std::all_of(y.begin(), y.end(), [](int v){return v == 2*d;})) std::abort();
    }
    std::sort(times.begin(), times.end());
    printf("SMMLA %.3f ms %.3f TOPS\n", times[3]*1e3, 2.*m*d*d/times[3]/1e12);
}
