// Standalone portable ggml reference benchmark. Link a native build of the
// pinned ggml-cpu and ggml-base with -O3 -fopenmp.
// This measures a synthetic Q6_K projection plus scatter, excluding startup.
// The ARM graph and its repackers are tested separately by latin_head_graph_bitwise.
#include "ggml-cpu.h"
#include "ggml.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
int main() {
    constexpr int K = 2048, R = 248320, M = 161408;
    auto * ctx = ggml_init({1024ull << 20, nullptr, false});
    std::vector<uint32_t> ids;
    auto * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, K);
    auto * full = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, K, R);
    auto * trim = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, K, M);
    std::vector<float> values(128 * K);
    for (int i = 0; i < 128 * K; ++i)
        values[i] = float((i * 73) % 317 - 158) / 256;
    std::memcpy(x->data, values.data(), K * sizeof(float));
    for (int i = 0; i < R; i += 128)
        ggml_quantize_chunk(GGML_TYPE_Q6_K, values.data(), (char *)full->data + full->nb[1] * i, 0, 128, K,
                            nullptr);
    for (int i = 0; i < R; i++)
        if (i * 7 / 20 == (i + 1) * 7 / 20) {
            std::memcpy((char *)trim->data + ids.size() * trim->nb[1], (char *)full->data + i * full->nb[1],
                        full->nb[1]);
            ids.push_back(i);
        }
    if (ids.size() != M) return 1;
    auto * ref = ggml_mul_mat(ctx, full, x);
    auto * small = ggml_mul_mat(ctx, trim, x);
    auto scatter = [](ggml_tensor * dst, int, int, void * ud) {
        const auto & ids = *(std::vector<uint32_t> *)ud;
        auto *y = (float *)dst->data, *x = (float *)dst->src[0]->data;
        std::fill_n(y, R, -INFINITY);
        for (size_t i = 0; i < ids.size(); ++i)
            y[ids[i]] = x[i];
    };
    auto * out = ggml_custom_4d(ctx, GGML_TYPE_F32, R, 1, 1, 1, &small, 1, scatter, 1, &ids);
    ggml_cgraph * graphs[] = {ggml_new_graph(ctx), ggml_new_graph(ctx)};
    ggml_build_forward_expand(graphs[0], ref);
    ggml_build_forward_expand(graphs[1], out);
    std::vector<double> ms[2];
    for (int r = 0; r < 12; r++)
        for (int j = 0; j < 2; j++) {
            int k = (r + j) % 2;
            auto start = std::chrono::steady_clock::now();
            if (ggml_graph_compute_with_ctx(ctx, graphs[k], 1) != GGML_STATUS_SUCCESS) return 2;
            if (r)
                ms[k].push_back(
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                        .count());
        }
    for (int i = 0; i < R; i++) {
        float expected = i * 7 / 20 == (i + 1) * 7 / 20 ? ((float *)ref->data)[i] : -INFINITY;
        if (std::memcmp(&expected, (float *)out->data + i, sizeof(float))) return 3;
    }
    for (auto & v : ms)
        std::sort(v.begin(), v.end());
    printf("Q6_K portable ggml 248320x2048 35%% drop median %.3f ms / %.3f ms = %.3fx\n", ms[0][5], ms[1][5],
           ms[0][5] / ms[1][5]);
    ggml_free(ctx);
}
