// Compile the assembly with -march=armv9.2-a+sme. Keep the harness baseline.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <sys/sysctl.h>

extern "C" unsigned long sme_trial(unsigned long, float *);

int main() {
    int available = 0;
    size_t len = sizeof(available);
    if (sysctlbyname("hw.optional.arm.SME_F32F32", &available, &len, nullptr, 0) ||
        !available)
        return 1;
    constexpr int loops = 262144;
    std::array<float, 4 * 64 * 64> out;
    std::array<double, 7> times;
    unsigned long lanes = 0;
    for (int i = -1; i < 7; ++i) {
        out.fill(0);
        auto start = std::chrono::steady_clock::now();
        lanes = sme_trial(loops, out.data());
        double sec = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - start).count();
        if (!lanes || lanes > 64 ||
            !std::all_of(out.begin(), out.begin() + 4 * lanes * lanes,
                         [](float v) { return v == 8 * loops; }))
            return 2;
        if (i >= 0) times[i] = sec;
    }
    std::sort(times.begin(), times.end());
    printf("SME SVL %lu bits FMOPA %.3f ms %.3f TFLOPS\n", lanes * 32,
           times[3] * 1e3, 2. * loops * 32 * lanes * lanes / times[3] / 1e12);
}
