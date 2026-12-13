// Deterministic binary transcript on stdout. Diagnostics and timings on stderr.
#include "ggml_subset.h"
#include <algorithm>
#include <chrono>
#include <vector>

extern "C" {
void oxe_rms_q8k(const float *, const float *, void *, int64_t, float *, float);
int oxe_argmax_first(const float *, int);
void oxe_quantize_row_q8_K(const float *, void *, int64_t);
void oxe_rms_norm_f32(const float *, float *, int64_t, float);
void oxe_rms_norm_mul_f32(const float *, const float *, float *, int64_t, float);
void oxe_silu_f32(int, float *, const float *);
void oxe_swiglu_f32(int, float *, const float *, const float *);
void oxe_rope_neox_inplace(float *, int, const float *);
void oxe_soft_max_f32(int, float *, const float *, float, const float *, float *);
void oxe_argsort_top_k_f32(const float *, int, int, int32_t *, int32_t *);
void oxe_dot_q8_tile(int, const uint8_t *, int64_t, int, const uint8_t *, int64_t, int, float *, int64_t, int64_t);
void oxe_pv_q8_fast(int, const uint8_t *, int64_t, int, int, const uint16_t *, int64_t, int, float *, float *);
}

static uint32_t seed = 92741;
static uint32_t rng() {
    seed ^= seed << 13;
    seed ^= seed >> 17;
    return seed ^= seed << 5;
}
static float sample() {
    return int32_t(rng()) * 0x1p-28f;
}
template <class T> static void emit(const T *p, size_t n) {
    if (fwrite(p, sizeof(T), n, stdout) != n)
        abort();
}
static void mark(const char *what) {
    fprintf(stderr, "%s @ %ld\n", what, ftell(stdout));
}
template <class F> static void bench(const char *name, int reps, F f) {
    f();
    using Clock = std::chrono::steady_clock;
    auto start = Clock::now();
    for (int i = 0; i < reps; ++i)
        f();
    double ns = std::chrono::duration<double, std::nano>(Clock::now() - start).count();
    fprintf(stderr, "%s %.0f ns/call (emulated)\n", name, ns / reps);
}

template <class Block, class Dot> static void dots(int width, const void *act, Dot dot) {
    std::vector<Block> row(32);
    for (int i = 0; i < 512; ++i) {
        for (auto &b : row) {
            for (size_t j = 0; j < sizeof(b); ++j)
                ((uint8_t *)&b)[j] = rng();
            if constexpr (sizeof(Block) == sizeof(block_q4_K)) {
                uint16_t scales[] = {oxe_fp32_to_fp16(sample()), oxe_fp32_to_fp16(sample())};
                memcpy(&b, scales, sizeof(scales));
            } else
                b.d = oxe_fp32_to_fp16(sample());
        }
        float result;
        dot((i % 33) * width, &result, 0, row.data(), 0, act, 0, 1);
        emit(&result, 1);
    }
}

int main() {
    constexpr int N = 1 << 20;
    std::vector<float> a(N), b(N), y(N), scratch(N);
    std::vector<int> idx(N);
    for (float &x : a)
        x = sample();
    for (float &x : b)
        x = sample();
    std::vector<block_q8_K> k(N / 256);
    std::vector<block_q8_0> q(N / 32);
    // Every possible first maximum, opposite-sign ties, half-integers and zero blocks.
    for (int i = 0; i < 256; ++i) {
        float *x = a.data() + i * 256;
        for (int j = 0; j < 256; ++j)
            x[j] = (j % 251) - 125.5f;
        x[i] = (i & 1) ? 127 : -127;
        if (i < 255)
            x[i + 1] = -x[i];
    }
    std::fill_n(a.data() + 65536, 256, -0.f);
    std::fill_n(a.data() + 65792, 256, 0x1p-140f);
    mark("q8k");
    oxe_quantize_row_q8_K(a.data(), k.data(), N);
    emit(k.data(), k.size());
    // Independent ggml-base oracle. It leaves zero-block sums untouched,
    // so value-initialize them. Skip the intentional reciprocal overflow.
    std::vector<block_q8_K> reference(k.size());
    quantize_row_q8_K_ref(a.data(), reference.data(), 65792);
    quantize_row_q8_K_ref(a.data() + 66048, reference.data() + 258, N - 66048);
    for (size_t i = 0; i < k.size(); ++i) {
        if (i != 257 && memcmp(&reference[i], &k[i], sizeof(block_q8_K))) {
            fprintf(stderr, "ggml-base mismatch in Q8_K block %zu\n", i);
            abort();
        }
    }
    mark("q80");
    quantize_row_q8_0(a.data(), q.data(), N);
    emit(q.data(), q.size());
    for (int n = 0; n <= 32; ++n) {
        oxe_quantize_row_q8_K(b.data(), k.data(), n * 256);
        quantize_row_q8_0(b.data(), q.data(), n * 32);
        emit(k.data(), n + 1);
        emit(q.data(), n + 1);
    }
    mark("q4");
    dots<block_q4_K>(256, k.data(), ggml_vec_dot_q4_K_q8_K_generic);
    mark("q6");
    dots<block_q6_K>(256, k.data(), ggml_vec_dot_q6_K_q8_K_generic);
    mark("q8");
    dots<block_q8_0>(32, q.data(), ggml_vec_dot_q8_0_q8_0_generic);
    mark("ops");
    float *x = a.data() + 70000, *w = b.data(), *out = y.data();
    for (int i = 0; i < 24; ++i)
        x[i] = (i - 12) * 13.125f;
    std::vector<int> sizes;
    for (int i = 0; i <= 129; ++i)
        sizes.push_back(i);
    for (int n : {255, 256, 257, 4096, 8193, 152064, 152065})
        sizes.push_back(n);
    for (int n : sizes) {
        if (n) {
            oxe_rms_norm_f32(x, out, n, 1e-5f);
            emit(out, n);
            std::copy_n(x, n, out);
            oxe_rms_norm_mul_f32(out, w, out, n, 1e-6f);
            emit(out, n);
            if (n % 256 == 0) {
                oxe_quantize_row_q8_K(out, k.data(), n);
                emit(k.data(), n / 256);
            }
        }
        oxe_silu_f32(n, out, x);
        emit(out, n);
        oxe_swiglu_f32(n, out, x, w);
        emit(out, n);
        if (n % 2 == 0) {
            std::copy_n(x, n, out);
            oxe_rope_neox_inplace(out, n, w);
            emit(out, n);
        }
        if (!n)
            continue;
        for (int mask = 0; mask < 2; ++mask) {
            oxe_soft_max_f32(n, out, x, 0.71f, mask ? w : nullptr, scratch.data());
            emit(out, n);
        }
        for (int tie = 0; tie <= 1; ++tie) {
            std::copy_n(w, n, out);
            out[rng() % n] = 30;
            if (tie)
                out[0] = out[n - 1] = 31;
            int id;
            oxe_argsort_top_k_f32(out, n, 1, &id, idx.data());
            emit(&id, 1);
            id = oxe_argmax_first(out, n);
            if (id != std::max_element(out, out + n) - out)
                abort();
            emit(&id, 1);
        }
    }
    mark("fused RMS");
    std::vector<block_q8_K> fused(k.size());
    for (int n : {256, 512, 768, 4096, 8192, N}) {
        oxe_rms_norm_mul_f32(a.data(), w, out, n, 1e-5f);
        oxe_quantize_row_q8_K(out, k.data(), n);
        oxe_rms_q8k(a.data(), w, fused.data(), n, scratch.data(), 1e-5f);
        if (memcmp(fused.data(), k.data(), n / 256 * sizeof(block_q8_K)))
            abort();
        emit(fused.data(), n / 256);
    }
    mark("qk");
    auto kv = reinterpret_cast<uint8_t *>(q.data());
    for (int nb : {1, 2, 3, 4, 5, 8, 9}) {
        int stride = 34 * (nb + 1);
        for (int rows : {1, 3, 4, 5, 6, 7, 8, 15, 64, 1025}) {
            for (int cols = 1; cols <= 9; ++cols) {
                std::fill_n(out, (rows + 1) * cols, -11.f);
                oxe_dot_q8_tile(nb * 32, kv, stride, rows, kv + 34, stride, cols, out, 1, rows + 1);
                emit(out, (rows + 1) * cols);
            }
        }
    }
    mark("pv");
    std::vector<uint16_t> prob(1024 * 16);
    for (auto &p : prob)
        p = oxe_fp32_to_fp16((rng() % 1000 + 1) / 1024.f);
    for (int n : {0, 1, 2, 3, 4, 7, 8, 9, 31, 128, 511, 512, 513}) {
        for (int cols = 1; cols <= 16; ++cols) {
            oxe_pv_q8_fast(128, kv, 170, 3, n + 3, prob.data(), 1024, cols, out, scratch.data());
            emit(out, 128 * cols);
        }
    }
    // Long, dense decode scans. Keep the position fold intact across the
    // entire scan, including a nonzero row stride and four-column padding.
    mark("long KV");
    for (int n : {8192, 262144}) {
        std::vector<block_q8_0> cache(n);
        std::vector<uint16_t> weights(n);
        std::vector<float> ws(8 * n);
        for (int i = 0; i < n; ++i) {
            cache[i] = q[i % 2048];
            weights[i] = prob[i % prob.size()];
        }
        auto rows = reinterpret_cast<const uint8_t *>(cache.data());
        oxe_dot_q8_tile(32, rows, 34, n, kv, 34, 1, out, 1, n);
        emit(out, n);
        oxe_pv_q8_fast(32, rows, 34, 0, n, weights.data(), n, 1, out, ws.data());
        emit(out, 32);
    }
    mark("special");
    for (float special : {0.f, -0.f, INFINITY, -INFINITY, NAN, 0x1p-149f, 0x1.fffffep127f}) {
        std::copy_n(w, 256, out);
        out[7] = special;
        oxe_quantize_row_q8_K(out, k.data(), 256);
        quantize_row_q8_0(out, q.data(), 256);
        emit(k.data(), 1);
        emit(q.data(), 8);
        int id = oxe_argmax_first(out, 256);
        emit(&id, 1);
        oxe_swiglu_f32(256, out, out, w);
        emit(out, 256);
    }
    mark("end");
    bench("RMS+Q8_K 4096", 40, [&] { oxe_rms_q8k(x, w, k.data(), 4096, scratch.data(), 1e-5f); });
    bench("Q8_K 4096", 40, [&] { oxe_quantize_row_q8_K(x, k.data(), 4096); });
    bench("Q8_0 4096", 40, [&] { quantize_row_q8_0(x, q.data(), 4096); });
    bench("QK 512x4x128", 10, [&] { oxe_dot_q8_tile(128, kv, 170, 512, kv, 170, 4, out, 1, 512); });
    bench("PV 512x4x128", 10,
          [&] { oxe_pv_q8_fast(128, kv, 170, 0, 512, prob.data(), 1024, 4, out, scratch.data()); });
    bench("RMS 4096", 40, [&] { oxe_rms_norm_mul_f32(x, w, out, 4096, 1e-6f); });
    bench("SwiGLU 4096", 40, [&] { oxe_swiglu_f32(4096, out, x, w); });
    bench("softmax 4096", 40, [&] { oxe_soft_max_f32(4096, out, x, 1.f, nullptr, scratch.data()); });
    bench("RoPE 128", 256, [&] {
        std::copy_n(w, 128, out);
        oxe_rope_neox_inplace(out, 128, x);
    });
    bench("top1 152064", 10, [&] { oxe_argsort_top_k_f32(w, 152064, 1, idx.data(), idx.data() + 1); });
    return fflush(stdout) != 0;
}
