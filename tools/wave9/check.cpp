#define WAVE9_CHECK
#include "../wave8/check.cpp"

extern "C" void oxe_w9_gu4(const void *, const void *, const void *, float *, int, int);
extern "C" decltype(oxe_w9_gu4) oxe_w9_gu6;
extern "C" void oxe_w9_v2_gu6(const void *, const void *, const void *, float *, int, int);
extern "C" void oxe_w7_dense6(const void *, const void *, float *, size_t, size_t);
extern "C" void oxe_vl_q4k_1lane(int, float *, const void *, const void *, int);
extern "C" decltype(oxe_vl_q4k_1lane) oxe_vl_q6k_1lane;

extern "C" void oxe_w9_v2_pair4(const void *, const void *, const void **, float **, int, int);
extern "C" void oxe_w7_q4_m2_dot(const void *, const void **, float **, size_t, size_t, const void *);

enum class Layout9 { Resident, Cached, V2 };

static void gate9(int ty, int banks, int m, int cols = 2048, int rows = 512,
                  Layout9 layout = Layout9::Resident) {
    const bool pair = layout == Layout9::V2 && ty == 4;
    if (pair && m % 2) abort();
    const int block = pair ? 148 : (ty == 4 ? 144 : 210);
    const int bytes = block * rows * (cols / 256);
    std::vector<uint8_t> raw(bytes), packed(bytes * banks * 2 + 2);
    for (auto &b : raw) b = gen8();
    for (int i = 0; i < banks * 2; ++i) {
        if (layout == Layout9::V2) {
            // At byte 64, four Q6 scales or four Q4 scales and four minima.
            auto p = packed.data() + 2 + i * bytes;
            for (int j = 0; j < bytes; j += 4 * block) {
                for (int k = 0; k < 4 * block; ++k) p[j + k] = gen8();
                for (int k = 0; k < (pair ? 8 : 4); ++k) {
                    float16_t d = sample8() * .01f;
                    memcpy(p + j + 64 + k * 2, &d, 2);
                }
            }
            continue;
        }
        for (int j = 0; j < bytes; j += block) {
            const float factor = cols == 256 ? 1.f : .01f;
            float16_t d[] = {float16_t(sample8() * factor), float16_t(sample8() * factor)};
            memcpy(raw.data() + j + (ty == 4 ? 0 : 208), d, ty == 4 ? 4 : 2);
        }
        (ty == 4 ? oxe_repack_q4_K_8x8 : oxe_repack_q6_K_8x8)(raw.data(), packed.data() + 2 + i * bytes, rows, cols);
    }
    const int stride = cols / 256 * 292;
    std::vector<uint8_t> act(stride * m + 4);
    std::vector<float> in(cols), g(rows * 2), u(rows * 2), result[2];
    for (auto &r : result) r.resize((rows + 1) * m * banks + 1);
    for (int i = 0; i < m; ++i) {
        for (auto &x : in) x = i == 2 && rows == 8 ? 0.f : sample8();
        oxe_quantize_row_q8_K(in.data(), act.data() + 4 + i * stride, cols);
    }
    auto run = [&](int mode) {
        for (int i = 0; i < m; i += pair ? 2 : 1)
            for (int b = 0; b < banks; ++b) {
                auto w = packed.data() + 2 + b * 2 * bytes;
                auto a = act.data() + 4 + stride * i;
                auto dst = result[mode].data() + 1 + (i * banks + b) * (rows + 1);
                if (pair) {
                    const void *ap[] = {a, a + stride};
                    float *yp[] = {dst, dst + banks * (rows + 1)};
                    if (mode && fg_wave3_enabled()) {
                        oxe_w9_v2_pair4(w, w + bytes, ap, yp, rows / 4, cols / 256);
                    } else {
                        float *gp[] = {g.data(), g.data() + rows};
                        float *up[] = {u.data(), u.data() + rows};
                        oxe_w7_q4_m2_dot(w, ap, gp, cols / 256, rows / 4, nullptr);
                        oxe_w7_q4_m2_dot(w + bytes, ap, up, cols / 256, rows / 4, nullptr);
                        for (int j = 0; j < 2; ++j) ggml_vec_swiglu_f32(rows, yp[j], gp[j], up[j]);
                    }
                    continue;
                }
                if (mode && fg_wave3_enabled()) {
                    if (layout == Layout9::V2)
                        oxe_w9_v2_gu6(w, w + bytes, a, dst, rows / 4, cols / 256);
                    else
                        (ty == 4 ? oxe_w9_gu4 : oxe_w9_gu6)(w, w + bytes, a, dst, rows / 8, cols / 256);
                    continue;
                }
                auto mv = [&](const void *panel, float *out) {
                    if (layout == Layout9::V2)
                        oxe_w7_dense6(panel, a, out, cols / 256, rows / 4);
                    else if (layout == Layout9::Cached)
                        (ty == 4 ? oxe_vl_q4k_1lane : oxe_vl_q6k_1lane)(cols, out, panel, a, rows);
                    else
                        (ty == 4 ? ggml_gemv_q4_K_8x8_q8_K : ggml_gemv_q6_K_8x8_q8_K)(
                            cols, out, 0, panel, a, 1, rows);
                };
                mv(w, g.data());
                mv(w + bytes, u.data());
                ggml_vec_swiglu_f32(rows, dst, g.data(), u.data());
            }
    };
    run(0);
    run(1);
    same8(result, ty == 4 ? "gate4" : "gate6", m);
    const char *name = pair ? "V2-GU4" : layout == Layout9::V2 ? "V2-GU6" :
                       layout == Layout9::Cached ? (ty == 4 ? "cached4" : "cached6") :
                       (ty == 4 ? "GU4" : "GU6");
    if (cols == 2048) bench8(name, banks, m, run);
}

static void combine9(int banks, int m, int nth, bool shared, bool prune, int width = 2048) {
    constexpr int slots = 8;
    const int stride = width + 1;
    std::vector<float> x(stride * slots * m * banks + 1), w(slots * m), extra(m * width + 1), result[2];
    for (auto &a : x) a = sample8();
    for (auto &a : extra) a = sample8();
    for (auto &a : w) a = sample8();
    if (prune) {
        w[1] = -0.f;
        w[5] = 0.f;
        for (int j : {1, 5}) std::fill_n(x.data() + 1 + stride * j, width, NAN);
    }
    ggml_tensor dst{}, exp{}, weights{}, sh{};
    dst.ne[0] = sh.ne[0] = width;
    dst.ne[1] = m;
    exp.ne[1] = slots;
    exp.nb[1] = stride * 4;
    exp.nb[2] = stride * slots * 4;
    weights.nb[1] = 4;
    weights.nb[2] = slots * 4;
    weights.data = w.data();
    sh.nb[1] = width * 4;
    sh.data = extra.data() + 1;
    dst.src[0] = &exp;
    dst.src[1] = &weights;
    dst.src[2] = shared ? &sh : nullptr;
    for (auto &r : result) r.resize(m * width * banks + 2);
    auto run = [&](int mode) {
        for (int b = 0; b < banks; ++b) {
            dst.data = result[mode].data() + 1 + m * width * b;
            exp.data = x.data() + 1 + stride * slots * m * b;
            for (int i = 0; i < nth; ++i)
                (mode ? fg_moe_combine_op : baseline_combine)(&dst, i, nth, nullptr);
        }
    };
    run(0);
    run(1);
    same8(result, "combine", m);
    for (float y : result[1]) if (!std::isfinite(y)) abort();
    if (width == 2048) bench8("combine", banks, m, run);
}


int main(int argc, char **) {
    g_repack_ops.vl_gemv = oxe_vl_gemv;
    g_repack_ops.gemv_q4k = ggml_gemv_q4_K_8x8_q8_K;
    g_repack_ops.gemv_q6k = ggml_gemv_q6_K_8x8_q8_K;
    g_repack_ops.quant_row_q8k = oxe_quantize_row_q8_K;
    timing = false;
    for (int ty : {4, 6}) {
        routed8(ty);
        for (int m = 1; m <= 16; ++m) {
            gate9(ty, 1, m, 256, 8);
            gate9(ty, 1, m, 768, 24);
            gate9(ty, 1, m);
            if (ty == 6 || m % 2 == 0) gate9(ty, 1, m, 2048, 512, Layout9::V2);
            down8(ty, 2, m);
        }
    }
    for (int m = 1; m <= 16; ++m)
        for (int nth : {1, 5, 17})
            for (bool shared : {true, false})
                for (int n : {31, 32, 33, 132, 2048})
                    combine9(1, m, nth, shared, true, n);
    // Include non-pruned worker tails on the unrolled eight-slot path.
    for (int m : {1, 4, 16})
        for (bool shared : {true, false}) combine9(1, m, 17, shared, false, 2052);
    timing = argc == 1;
    for (int m : {1, 2, 4, 8, 16}) {
        for (int banks : {1, 512 / m}) combine9(banks, m, 1, true, false);
        for (int ty : {4, 6})
            for (int banks : {1, 32}) {
                gate9(ty, banks, m);
                gate9(ty, banks, m, 2048, 512, Layout9::Cached);
                if (ty == 6 || m % 2 == 0) gate9(ty, banks, m, 2048, 512, Layout9::V2);
            }
    }
    for (int m = 1; m <= 16; ++m)
        for (bool q4 : {true, false}) {
            attention8(273, m, q4, true);
            attention8(4097, m, q4, true, 1, true);
            for (int n : {1, 2, 15, 16, 17, 255, 256, 257})
                attention8(n, m, q4);
        }
    for (int m : {1, 2, 4, 8, 16})
        for (bool q4 : {true, false}) {
            attention8(4096, m, q4);
            attention8(65536, m, q4);
        }
}
