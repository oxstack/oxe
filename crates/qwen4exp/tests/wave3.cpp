// Built by tools/tsunami4/wave3.py from the production slab and journal.
#include <chrono>
#include <cstring>
#define main pending_main
#include "pending_gdn.cpp"
#undef main

static void emit(const float *p, size_t count) {
    assert(std::fwrite(p, sizeof(float), count, stdout) == count);
}

template <class F> static void bench(const char *name, int count, F fn) {
    using Clock = std::chrono::steady_clock;
    double ns[11];
    for (auto &sample : ns) {
        const auto start = Clock::now();
        for (int i = 0; i < count; ++i) {
            fn();
            asm volatile("" ::: "memory");
        }
        sample = std::chrono::duration<double, std::nano>(Clock::now() - start).count() / count;
    }
    std::sort(ns, ns + 11);
    std::fprintf(stderr, "%s %s %.2f ns\n", fg_wave3_enabled() ? "on" : "off", name, ns[5]);
}

int main(int argc, char **argv) {
    assert(getauxval(AT_HWCAP) & HWCAP_ASIMDDP);
    assert(getauxval(AT_HWCAP2) & HWCAP2_I8MM);
    const char *mode = std::getenv("OXE_ASM_KERNELS");
    assert(fg_wave3_enabled() == (!mode || std::strcmp(mode, "off") != 0));
    constexpr int N = 16;
    float q[N][D], k[N][D], v[N][D], y[N][D], delta[N][D], decay[N], g[N], beta[N];
    const float *qp[N], *kp[N], *vp[N], *dp[N];
    float *yp[N];
    Floats base(D * D), state(D * D), replay(D * D);
    for (int i = 0; i < D * D; ++i)
        base[i] = sample(i);
    for (int t = 0; t < N; ++t) {
        qp[t] = q[t];
        kp[t] = k[t];
        vp[t] = v[t];
        dp[t] = delta[t];
        yp[t] = y[t];
        g[t] = -std::abs(sample(t + 83));
        beta[t] = 0.5f + sample(t + 7);
        for (int i = 0; i < D; ++i) {
            q[t][i] = sample(t * D + i + 55);
            k[t][i] = sample(t * D + i + 17);
            v[t][i] = sample(t * D + i + 732);
        }
        if (fg_wave3_enabled()) {
            float expected[4], actual[4], journal[4], leaf[4];
            fg_w3_slab(state.data(), nullptr, base.data(), q[t], k[t], v[t],
                       expected, journal, expf(g[t]), beta[t], 0.125f);
            fg_w3_slab(nullptr, nullptr, base.data(), q[t], k[t], v[t],
                       actual, leaf, expf(g[t]), beta[t], 0.125f);
            assert(!std::memcmp(expected, actual, sizeof actual));
            assert(!std::memcmp(journal, leaf, sizeof leaf));
        }
        const int n = t + 1;
        fg_gdn_steps_x4_linear(state.data(), base.data(), qp, kp, vp, g, beta, yp, n, D, {delta[0], decay, 1});
        emit(state.data(), D * D);
        emit(y[0], n * D);
        emit(delta[0], n * D);
        fg_gdn_delta_replay(replay.data(), base.data(), kp, dp, decay, n, D);
        equal(state, replay);
        replay = base;
        for (int j = 0; j < n; ++j) {
            fg_gdn_step_x4_from(replay.data(), replay.data(), qp[j], kp[j], vp[j], g[j], beta[j], D, yp[j],
                                j % 2);
        }
        equal(state, replay);
        emit(y[0], n * D);
        fg_gdn_steps_x4_linear(replay.data(), base.data(), nullptr, kp, vp, g, beta, nullptr, n, D);
        equal(state, replay);
    }

    constexpr float constants[] = {
        -80.f,    80.f,   1.4426950408889634f, 0.693145751953125f, 1.428606765330187e-6f, 1.f / 120,
        1.f / 24, 1.f / 6};
    for (float gain : {0.f, 1.f, 100.f, 10000.f, 100000.f}) {
        const float *taps[8];
        for (int j = 0; j < 4; ++j) {
            taps[j] = q[j];
            taps[j + 4] = k[j];
            for (int i = 0; i < D; ++i)
                q[j][i] = sample(j * D + i + 42) * gain;
        }
        auto conv = [&] {
            if (fg_wave3_enabled())
                fg_w3_conv(taps, y[0], constants);
            else
                for (int i = 0; i < D; i += 4) {
                    auto a = vmulq_f32(vld1q_f32(q[0] + i), vld1q_f32(k[0] + i));
                    for (int j = 1; j < 4; ++j)
                        a = vfmaq_f32(a, vld1q_f32(q[j] + i), vld1q_f32(k[j] + i));
                    vst1q_f32(y[0] + i, vmulq_f32(a, fg_neon_sigmoid_f32x4(a)));
                }
        };
        conv();
        emit(y[0], D);
        double ss = fg_neon_sum_sq_f64(y[0], D);
        assert(std::fwrite(&ss, sizeof(ss), 1, stdout) == 1);
        const float eps = 1e-6f / D, inv = 1.f / sqrtf(D);
        auto l2 = [&] {
            if (fg_wave3_enabled())
                fg_w3_l2(y[0], y[1], eps, inv);
            else {
                const double sum = fg_neon_sum_sq_f64(y[0], D);
                const float scale = (1.f / sqrtf(float(sum / D) + eps)) * inv;
                for (int i = 0; i < D; ++i)
                    y[1][i] = y[0][i] * scale;
            }
        };
        l2();
        if (argc == 2 && std::strcmp(argv[1], "--bench") == 0 && gain == 1.f) {
            for (bool stream : {false, true})
                bench(stream ? "stream" : "slab", 256, [&] {
                    fg_gdn_step_x4_from(state.data(), base.data(), q[0], k[0], v[0], g[0], beta[0], D, y[2], stream);
                });
            bench("replay8", 128, [&] {
                fg_gdn_delta_replay(replay.data(), base.data(), kp, dp, decay, 8, D);
            });
            bench("squares", 32768, [&] {
                double sum = fg_neon_sum_sq_f64(y[0], D);
                asm volatile("" : : "w"(sum));
            });
            bench("conv", 8192, conv);
            bench("l2", 16384, l2);
        }
        emit(y[1], D);
    }
    fg_ctx a(false), b(true);
    if (FULL) {
        check_round(a, b, 1, 5, false, 4);
        check_round(a, b, 2, 5, true, 4);
        check_round(a, b, 3, 2, false, 2);
        auto snapshot = b.save();
        equal(a.save(), snapshot);
        emit(b.hidden.data(), b.hidden.size());
        emit(snapshot.data(), snapshot.size());
        return 0;
    }
    for (int n = 1; n <= N; ++n) {
        check_round(a, b, 2 * n, 17, true, n);
        check_round(a, b, 2 * n + 1, 16, false, n);
        equal(a.save(), b.save());
        emit(b.hidden.data(), b.hidden.size());
        auto snapshot = b.save();
        emit(snapshot.data(), snapshot.size());
    }
}
