#define WAVE9_CHECK
#include "../wave8/check.cpp"

extern "C" void oxe_w9_gu4(const void *, const void *, const void *, float *, int, int);
extern "C" decltype(oxe_w9_gu4) oxe_w9_gu6;
extern "C" void oxe_w5_gate(const float *, const float *, void *, size_t, float *);

static void expert10(int ty, int banks, int m, int rows) {
    const int block = ty == 4 ? 144 : 210;
    const int bytes = block * rows * 8;
    std::vector<uint8_t> raw(bytes), packed(bytes * banks * 2 + 2);
    for (auto &b : raw) b = gen8();
    for (int i = 0; i < banks * 2; ++i) {
        for (int j = 0; j < bytes; j += block) {
            float16_t d[] = {float16_t(sample8() * .01f), float16_t(sample8() * .01f)};
            memcpy(raw.data() + j + (ty == 4 ? 0 : 208), d, ty == 4 ? 4 : 2);
        }
        (ty == 4 ? oxe_repack_q4_K_8x8 : oxe_repack_q6_K_8x8)(raw.data(), packed.data() + 2 + i * bytes, rows, 2048);
    }
    std::vector<uint8_t> act(2336 * m), result[2];
    for (auto &r : result) r.resize(588 * m * banks + 4, 0xa5);
    std::vector<float> in(2048), gate(512 * m), up(512 * m), tile(512);
    const void *a[16];
    float *g[16], *u[16];
    void *dst[16];
    for (int i = 0; i < m; ++i) {
        for (auto &x : in) x = !timing && i == 0 ? 0.f : sample8();
        oxe_quantize_row_q8_K(in.data(), act.data() + 2336 * i, 2048);
        a[i] = act.data() + 2336 * i;
        g[i] = gate.data() + 512 * i;
        u[i] = up.data() + 512 * i;
    }
    bool resident = false;
    auto run = [&](int mode) {
        for (int b = 0; b < banks; ++b) {
            auto w = packed.data() + 2 + b * 2 * bytes;
            for (int i = 0; i < m; ++i) dst[i] = result[mode].data() + 4 + (b * m + i) * 588;
            if (mode && fg_wave3_enabled()) {
                if (m == 1)
                    (ty == 4 ? oxe_w10_gu4 : oxe_w10_gu6)(w, w + bytes, a[0], tile.data(), dst[0], rows / 8);
                else
                    oxe_w10_lanes(ty, w, w + bytes, a, g, u, dst, m, rows / 256);
            } else if (m == 1 || resident) {
                for (int i = 0; i < m; ++i) {
                    (ty == 4 ? oxe_w9_gu4 : oxe_w9_gu6)(w, w + bytes, a[i], tile.data(), rows / 8, 8);
                    oxe_quantize_row_q8_K(tile.data(), dst[i], rows);
                }
            } else {
                if (!oxe_vl_gemv(ty, 2048, g, w, a, m, rows) ||
                    !oxe_vl_gemv(ty, 2048, u, w + bytes, a, m, rows)) abort();
                for (int i = 0; i < m; ++i)
                    oxe_w5_gate(g[i], u[i], dst[i], rows, tile.data());
            }
        }
    };
    auto measure = [&](const char *name) {
        run(0);
        run(1);
        if (result[0] != result[1]) {
            fprintf(stderr, "%s M=%d packed output differs\n", name, m);
            abort();
        }
        // Amortize timer noise on a hot panel. Each DRAM sweep visits
        // every bank exactly once, including in the resident comparison.
        bench8(name, banks, m, [&](int mode) {
            for (int i = 0; i < (banks == 1 ? 16 : 1); ++i) run(mode);
        });
    };
    measure(rows == 512 ? (ty == 4 ? "Q4" : "Q6") : (ty == 4 ? "half4" : "half6"));
    if (rows == 512 && m > 1) {
        resident = true;
        measure(ty == 4 ? "resident4" : "resident6");
    }
}
int main(int argc, char **) {
    g_repack_ops.gemv_q4k = ggml_gemv_q4_K_8x8_q8_K;
    g_repack_ops.gemv_q6k = ggml_gemv_q6_K_8x8_q8_K;
    g_repack_ops.quant_row_q8k = oxe_quantize_row_q8_K;
    routed8(4);
    routed8(6);
    timing = argc == 1;
    for (int b : {8, 512})
        for (int m : {1, 4, 8, 16}) gdn8(b, m);
    for (int rows : {512, 256})
        for (int ty : {4, 6})
            for (int m = 1; m <= 16; ++m) {
                expert10(ty, 1, m, rows);
                if (timing) expert10(ty, 48 * 512 / rows, m, rows);
            }
}
