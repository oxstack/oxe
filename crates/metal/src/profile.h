// Diagnostic only. Split before binding the next pipeline so no bindings
// cross command buffers. Accumulate GPU time without CPU submission gaps.
struct StageTimer {
    bool enabled, ok = true, started = false;
    unsigned last = 0;
    static constexpr unsigned capacity = 40;
    double ms[capacity] = {};
    unsigned calls[capacity] = {};

    StageTimer() {
        const char *flag = getenv(PROFILE_ENV);
        enabled = flag && !strcmp(flag, "1");
    }

    void record(id<MTLCommandBuffer> cmd) {
        ms[last] += (cmd.GPUEndTime - cmd.GPUStartTime) * 1000;
        ++calls[last];
    }

    void begin(unsigned op, id<MTLCommandQueue> queue,
               id<MTLCommandBuffer> __strong &cmd, id<MTLComputeCommandEncoder> __strong &enc) {
        if (!enabled || !ok) return;
        if (started) {
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            record(cmd);
            ok = cmd.status == MTLCommandBufferStatusCompleted;
            cmd = ok ? [queue commandBuffer] : nil;
            enc = [cmd computeCommandEncoder];
            ok = ok && enc != nil;
        }
        started = true;
        last = op;
    }

    void report(id<MTLCommandBuffer> cmd, NSArray *names, unsigned rows) {
        if (!enabled) return;
        record(cmd);
        for (unsigned i = 0; i < names.count; ++i)
            if (calls[i])
                fprintf(stderr, "Metal profile rows=%u stage=%s calls=%u gpu_ms=%.3f\n",
                        rows, [names[i] UTF8String], calls[i], ms[i]);
    }
};
