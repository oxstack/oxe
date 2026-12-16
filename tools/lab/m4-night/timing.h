#pragma once
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <libproc.h>
#include <sys/resource.h>
#include <unistd.h>

static uint64_t cycles() {
    rusage_info_v4 info{};
    if (proc_pid_rusage(getpid(), RUSAGE_INFO_V4, reinterpret_cast<rusage_info_t *>(&info)))
        abort();
    return info.ri_cycles;
}

struct Timing {
    double ns, cycles;
};

template <class F> Timing measure(int n, F f) {
    double samples[11], counts[11];
    for (int j = 0; j < 11; ++j) {
        f();
        auto before = cycles();
        auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < n; ++i) {
            f();
            asm volatile("" ::: "memory");
        }
        samples[j] =
            std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count() /
            n;
        counts[j] = double(cycles() - before) / n;
    }
    std::sort(samples, samples + 11);
    std::sort(counts, counts + 11);
    return {samples[5], counts[5]};
}
