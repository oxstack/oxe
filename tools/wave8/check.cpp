#include "flash_graph.cpp"
#include <random>
#include <numeric>
#include <chrono>
using Clock8 = std::chrono::steady_clock;
static bool timing;
static void same8(const std::vector<float> (&outputs)[2], const char *op, int m) {
    if (memcmp(outputs[0].data(), outputs[1].data(), outputs[0].size() * sizeof(float))) {
        fprintf(stderr, "%s M=%d differs from reference\n", op, m);
        abort();
    }
}
static std::mt19937 gen8(12345);
static float sample8() { return (int32_t)gen8() * 0x1p-34f; }
template <class F> void bench8(const char *name, int n, int m, F run) {
    if (!timing)
        return;
    double times[2][7];
    for (int i = 0; i < 7; ++i)
        for (int j = 0; j < 2; ++j) {
            int mode = (i + j) % 2;
            auto start = Clock8::now();
            run(mode);
            times[mode][i] = std::chrono::duration<double, std::micro>(Clock8::now() - start).count();
        }
    for (auto &t : times)
        std::sort(t, t + 7);
    printf("%s %d %d %.2f %.2f %.3f\n", name, n, m, times[0][3], times[1][3], times[0][3] / times[1][3]);
    fflush(stdout);
}
#include "baseline.inc"
static void attention8(int n, int m, bool q4, bool sparse = false, int banks = 1, bool paged = false) {
    int vs = q4 ? 144 : 272;
    std::vector<char> k(n * 544 * banks + 1), v(n * vs * 2 * banks + 1);
    for (auto p : {&k, &v}) {
        int stride = p == &k ? 34 : vs / 8;
        for (auto &b : *p)
            b = gen8();
        for (int i = 1; i < (int)p->size(); i += stride) {
            float16_t d = sample8() * (stride == 34 ? .125f : 2.f);
            memcpy(p->data() + i, &d, 2);
        }
    }
    std::vector<uint32_t> logical;
    if (paged) {
        logical.resize(n);
        for (int j = 0; j < n; ++j) logical[j] = 17 + 3 * j;
        std::shuffle(logical.begin(), logical.end(), gen8);
    }
    std::vector<int> pos((n + 1) * m);
    for (int t = 0; t < m; ++t) {
        auto row = pos.data() + t * (n + 1);
        for (int j = 0; j < n; ++j)
            if (!sparse || (gen8() % 5 && t != 2))
                row[++row[0]] = j;
    }
    std::vector<float> q(m * 4096 + 1);
    for (auto &x : q)
        x = sample8();
    std::fill_n(q.data() + 1, 32, 0.f);
    ggml_tensor qt{}, kt{}, vt{}, sel{}, dst{};
    qt.data = q.data() + 1;
    qt.ne[2] = 16;
    qt.nb[1] = 16384;
    qt.nb[2] = 1024;
    kt.ne[1] = n;
    kt.ne[2] = 2;
    kt.nb[1] = 544;
    kt.nb[2] = 272;
    vt.nb[1] = vs * 2;
    vt.nb[2] = vs;
    sel.data = pos.data();
    sel.nb[1] = (n + 1) * 4;
    dst.nb[1] = 1024;
    dst.nb[2] = 16384;
    std::vector<float> result[2];
    const int parts = m == 1 && !sparse ? (n + 255) / 256 : 1;
    for (auto &r : result)
        r.resize(m * 4096 * banks * parts + 2);
    Qwen4AttnShared sh;
    auto run = [&](int mode) {
        for (int i = 0; i < banks; ++i) {
            dst.data = result[mode].data() + 1 + i * m * 4096 * parts;
            kt.data = k.data() + 1 + n * 544 * i;
            vt.data = v.data() + 1 + n * vs * 2 * i;
            if (m == 1 && !sparse) {
                for (int g = 0; g < 2; ++g) {
                    const float *qs[8];
                    for (int h = 0; h < 8; ++h)
                        qs[h] = q.data() + 1 + (g * 8 + h) * 256;
                    float mx[8], sum[8];
                    for (int j = 0; j < n; j += 256)
                        (mode ? qwen4_attn_block_gqa : baseline_block)(
                            qs, 8, (char *)kt.data + 272 * g, 544, (char *)vt.data + vs * g, 2 * vs,
                            pos.data() + 1 + j, nullptr, std::min(256, n - j), .0625f, true, mx, sum,
                            (float *)dst.data + g * 2048 + (j / 256) * 4096, 256, q4);
                }
                continue;
            }
            (mode ? qwen4_attention_verify_union : baseline_union)(&dst, &qt, &kt, &vt, &sel, m, 0, 1, .0625f,
                                                                   q4, &sh, paged ? logical.data() : nullptr, logical.size(), 0, 256);
        }
    };
    run(0);
    run(1);
    same8(result, "attention", m);
    if (n >= 512 && !sparse)
        bench8(banks == 1 ? (q4 ? "V4" : "V8") : (q4 ? "V4-stream" : "V8-stream"), n, m, run);
}
static void gdn8(int banks, int m) {
    constexpr int s = 128, sz = s * s;
    std::vector<float> src(banks * sz + 1), dst[2], y[2], delta[2];
    for (auto &x : src)
        x = sample8();
    float q[16][s], k[16][s], v[16][s], g[16], beta[16], decay[16];
    const float *qp[16], *kp[16], *vp[16];
    float *yp[16];
    for (int i = 0; i < m; ++i) {
        for (int h = 0; h < s; ++h) {
            q[i][h] = sample8();
            k[i][h] = sample8();
            v[i][h] = sample8();
        }
        qp[i] = q[i];
        kp[i] = k[i];
        vp[i] = v[i];
        g[i] = -fabsf(sample8());
        beta[i] = 0.5f + sample8();
    }
    for (int j = 0; j < 2; ++j) {
        dst[j].resize(sz * banks);
        y[j].resize(m * s);
        delta[j].resize(m * s);
    }
    auto run = [&](int mode) {
        for (int i = 0; i < m; ++i)
            yp[i] = y[mode].data() + s * i;
        for (int b = 0; b < banks; ++b) {
            float *out = dst[mode].data() + b * sz, *in = src.data() + 1 + b * sz;
            if (!mode)
                baseline_gdn(out, in, qp, kp, vp, g, beta, yp, m, s, {delta[mode].data(), decay, 1});
            else
                fg_gdn_steps_x4_linear(out, in, qp, kp, vp, g, beta, yp, m, s, {delta[mode].data(), decay, 1},
                                       nullptr, size_t(banks) * sz * sizeof(float));
        }
    };
    run(0);
    run(1);
    same8(dst, "state", m);
    same8(y, "readout", m);
    same8(delta, "journal", m);
    if (banks > 1)
        bench8("GDN", banks, m, run);
}

extern "C" {
int oxe_repack_q4_K_8x8(const void *, void *, int64_t, int64_t);
int oxe_repack_q6_K_8x8(const void *, void *, int64_t, int64_t);
void oxe_quantize_row_q8_K(const float *, void *, int64_t);
int oxe_vl_gemv(int, int, float *const *, const void *, const void *const *, int, int);
void ggml_gemv_q4_K_8x8_q8_K(int, float *, size_t, const void *, const void *, int, int);
void ggml_gemv_q6_K_8x8_q8_K(int, float *, size_t, const void *, const void *, int, int);
}
static void down8(int ty, int banks, int m) {
    constexpr int rows = 2048, cols = 512;
    int size = ty == 4 ? 144 : 210;
    int bytes = size * rows * 2;
    std::vector<uint8_t> raw(bytes), packed(bytes * banks);
    for (auto &b : raw)
        b = gen8();
    for (int j = 0; j < bytes; j += size) {
        float16_t d[2] = {float16_t(sample8() * .01f), float16_t(sample8() * .01f)};
        memcpy(raw.data() + j + (ty == 4 ? 0 : 208), d, ty == 4 ? 4 : 2);
    }
    for (int i = 0; i < banks; ++i) {
        raw[9] ^= 0x5a;
        (ty == 4 ? oxe_repack_q4_K_8x8 : oxe_repack_q6_K_8x8)(raw.data(), packed.data() + i * bytes, rows,
                                                              cols);
    }
    alignas(64) uint8_t act[16 * 584];
    const void *acts[16];
    std::vector<float> result[2];
    for (auto &r : result)
        r.resize(m * (rows + 1));
    for (int i = 0; i < m; ++i) {
        float x[cols];
        for (auto &a : x)
            a = sample8();
        oxe_quantize_row_q8_K(x, act + 584 * i, cols);
        acts[i] = act + 584 * i;
    }
    auto run = [&](int mode) {
        float *outs[16];
        for (int i = 0; i < m; ++i)
            outs[i] = result[mode].data() + i * (rows + 1) + 1;
        for (int b = 0; b < banks; ++b) {
            auto w = packed.data() + b * bytes;
            if (mode && fg_wave3_enabled()) {
                W8Down batch;
                for (int i = 0; i < m; ++i) {
                    batch.outputs[i] = outs[i];
                    batch.panels[batch.count++] = banks == 2 ? packed.data() + (i % 2) * bytes : w;
                }
                batch.flush(ty == 4 ? GGML_TYPE_Q4_K : GGML_TYPE_Q6_K, act);
            } else
                for (int i = 0; i < m; ++i)
                    (ty == 4 ? ggml_gemv_q4_K_8x8_q8_K : ggml_gemv_q6_K_8x8_q8_K)(
                        cols, outs[i], 0, banks == 2 ? packed.data() + (i % 2) * bytes : w, acts[i], 1, rows);
        }
    };
    run(0);
    run(1);
    same8(result, "down", m);
    if (banks != 2)
        bench8(ty == 4 ? "Q4K" : "Q6K", banks, m, run);
}

// Exercise the real resident graph callback, including batch overflow,
// a final partial batch, repeated and distinct routes and padded outputs.
static void routed8(int ty) {
    constexpr int tokens = 16, used = 3, experts = 4;
    const int block = ty == 4 ? 144 : 210;
    const int bytes = block * 4096;
    std::vector<uint8_t> raw(bytes), gate(bytes * experts), down(bytes * experts);
    const auto pack = ty == 4 ? oxe_repack_q4_K_8x8 : oxe_repack_q6_K_8x8;
    for (int e = 0; e < experts; ++e) {
        for (auto &x : raw)
            x = gen8();
        for (int j = 0; j < bytes; j += block) {
            float16_t d[2] = {float16_t(sample8() * .0001f), float16_t(sample8() * .001f)};
            memcpy(raw.data() + j + (ty == 4 ? 0 : 208), d, ty == 4 ? 4 : 2);
        }
        pack(raw.data(), gate.data() + e * bytes, 512, 2048);
        pack(raw.data(), down.data() + e * bytes, 2048, 512);
    }
    std::vector<float> in(tokens * 2048);
    for (auto &x : in)
        x = sample8();
    int routes[tokens * used];
    for (int i = 0; i < tokens * used; ++i)
        routes[i] = i % experts;
    ggml_tensor gu{}, wd{}, x{}, ids{}, dst{};
    gu.data = gate.data();
    wd.data = down.data();
    gu.type = wd.type = ty == 4 ? GGML_TYPE_Q4_K : GGML_TYPE_Q6_K;
    gu.ne[0] = 2048;
    gu.ne[1] = 512;
    gu.nb[2] = wd.nb[2] = bytes;
    x.data = in.data();
    x.nb[1] = 2048 * 4;
    ids.data = routes;
    ids.nb[1] = used * 4;
    ids.ne[0] = used;
    ids.ne[1] = tokens;
    dst.src[0] = dst.src[1] = &gu;
    dst.src[2] = &wd;
    dst.src[3] = &x;
    dst.src[4] = &ids;
    dst.nb[1] = 2049 * 4;
    dst.nb[2] = dst.nb[1] * used;
    for (int nth : {1, 2, 5, 8}) {
        std::vector<float> result[2];
        for (int mode = 0; mode < 2; ++mode) {
            result[mode].resize(tokens * used * 2049 + 1, -1.f);
            dst.data = result[mode].data() + 1;
            g_repack_ops.vl_gemv = mode ? oxe_vl_gemv : nullptr;
            for (int ith = 0; ith < nth; ++ith)
                repack_moe_op(&dst, ith, nth, nullptr);
        }
        same8(result, "routed MoE", tokens);
    }
}

#ifndef WAVE9_CHECK
int main(int argc, char **) {
    timing = false;
    g_repack_ops.vl_gemv = oxe_vl_gemv;
    g_repack_ops.gemv_q4k = ggml_gemv_q4_K_8x8_q8_K;
    g_repack_ops.gemv_q6k = ggml_gemv_q6_K_8x8_q8_K;
    for (int m = 1; m <= 16; ++m) {
        for (bool q4 : {false, true}) {
            attention8(273, m, q4, true);
            for (int n : {1, 15, 16, 17, 255, 256, 257})
                attention8(n, m, q4);
            down8(q4 ? 4 : 6, 2, m);
            down8(q4 ? 4 : 6, 1, m);
        }
        gdn8(1, m);
    }
    const auto seed = gen8;
    g_repack_ops.quant_row_q8k = oxe_quantize_row_q8_K;
    routed8(4);
    routed8(6);
    gen8 = seed;
    timing = argc == 1;
    if (!timing)
        return 0;
    for (int b : {8, 512})
        for (int m : {1, 4, 8, 16})
            gdn8(b, m);
    for (int b : {1, 64})
        for (int m : {1, 2, 4, 8, 16})
            for (int ty : {4, 6})
                down8(ty, b, m);
    for (int n : {512, 5548})
        for (int m : {1, 4, 8, 16})
            for (bool q4 : {true, false}) {
                attention8(n, m, q4);
                attention8(n, m, q4, false, n == 512 ? 64 : 8);
            }
}
#endif
