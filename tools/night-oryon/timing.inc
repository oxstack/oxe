static int cycles_fd;
static long long cycles() {
    long long count;
    if (read(cycles_fd, &count, sizeof(count)) != sizeof(count)) {
        perror("cycles");
        exit(2);
    }
    return count;
}
static long long ns() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return ts.tv_sec * 1000000000LL + ts.tv_nsec;
}
template<class F>
void bench(const char *name, int variants, int reps, int units, int bytes, F run) {
    for (int trial = -1; trial < 15; ++trial) {
        for (int i = 0; i < variants; ++i) {
            int v = (trial + 1 + i) % variants;
            auto t = ns(), c = cycles();
            for (int j = 0; j < reps; ++j) run(v, j);
            c = cycles() - c;
            t = ns() - t;
            if (trial >= 0)
                printf("%s,%d,%d,%d,%d,%lld,%lld\n", name, v, trial, reps*units, bytes, c, t);
        }
    }
}
static void start_perf() {
    perf_event_attr attr{};
    attr.size = sizeof(attr);
    attr.type = PERF_TYPE_HARDWARE;
    attr.config = PERF_COUNT_HW_CPU_CYCLES;
    attr.exclude_kernel = attr.exclude_hv = 1;
    cycles_fd = syscall(SYS_perf_event_open, &attr, 0, -1, -1, 0);
    if (cycles_fd < 0) { perror("perf_event_open"); exit(2); }
    puts("case,variant,trial,blocks,bytes_per_block,cycles,ns");
}
