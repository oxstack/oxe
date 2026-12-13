// Native A/B. Write full outputs (including intermediates) for byte comparison.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>

using namespace std;
using H = uint16_t;
using B = uint8_t;
extern "C" {
void oxe_quantize_mat_q8_K_4x8(const float *, void *, int64_t);
void oxe_quantize_mat_q8_0_4x8(const float *, void *, int64_t);
void oxe_quantize_mat_q4_0_4x8(const float *, B *, int64_t);
void oxe_dot_f16_tile_f32(int, const H *, int64_t, int, const H *, int64_t, int, float *, int64_t, int64_t,
                          const int *);
void oxe_dot_f16_tile(int, const H *, int64_t, int, const H *, int64_t, int, float *, int64_t, int64_t,
                      const int *);
void oxe_dot_q8_tile(int, const B *, int64_t, int, const B *, int64_t, int, float *, int64_t, int64_t);
void oxe_attn_fmerge_f32(int, const float *, int64_t, const float *, const float *, int64_t, int, int,
                         const float *, float *, float *);
void oxe_attn_fchunk_f16(float *, int64_t, int, const int *, int, int, float, const H *, int64_t, int, H *,
                         float *, float *);
void oxe_attn_fchunk_q8(float *, int64_t, int, const int *, int, float, const B *, int, const B *const *, int, int,
                        int64_t, int, H *, float *, float *, float *);
#ifdef KERNELS_SYS_WAVE4_KV
void oxe_w4_top16(const float *, size_t, size_t, float *, uint32_t *);
float oxe_w4_scaled_max(const float *, size_t, float);
void oxe_w4_normalize(float *, size_t, float);
size_t oxe_w4_above(const float *, size_t, float);
size_t oxe_w4_cdf(const float *, size_t, size_t, float);
#else
void oxe_w4_top16(const float *x, size_t n, size_t base, float *scores, uint32_t *ids) {
    int slot = 0;
    for (int j = 1; j < 16; ++j)
        if (scores[j] < scores[slot]) slot = j;
    for (size_t i = 0; i < n; ++i)
        if (x[i] > scores[slot]) {
            scores[slot] = x[i];
            ids[slot] = base + i;
            slot = 0;
            for (int j = 1; j < 16; ++j)
                if (scores[j] < scores[slot]) slot = j;
        }
}
float oxe_w4_scaled_max(const float *x, size_t n, float s) {
    float m = -INFINITY;
    for (size_t i = 0; i < n; ++i)
        if (x[i] * s > m) m = x[i] * s;
    return m;
}
void oxe_w4_normalize(float *x, size_t n, float s) {
    for (size_t i = 0; i < n; ++i)
        x[i] *= s;
}
size_t oxe_w4_above(const float *x, size_t n, float floor) {
    size_t i = 0;
    while (i < n && !(x[i] > floor))
        ++i;
    return i;
}
size_t oxe_w4_cdf(const float *x, size_t n, size_t skip, float target) {
    float s = 0;
    size_t last = 0;
    for (size_t i = 0; i < n; ++i)
        if (i != skip) {
            last = i;
            s += x[i];
            if (s > target) break;
        }
    return last;
}
#endif
}

static FILE *results;
template <class T> void save(const vector<T> &v) {
    if (fwrite(v.data(), sizeof(T), v.size(), results) != v.size()) abort();
}
static uint32_t seed = 17;
static float rnd() {
    seed = seed * 1664525 + 1013904223;
    return int32_t(seed) / 2147483648.f;
}
static H half(float x) {
    __fp16 h = x;
    H u;
    memcpy(&u, &h, 2);
    return u;
}

static double thread_ns() {
    timespec ts{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) != 0) abort();
    return ts.tv_sec * 1e9 + ts.tv_nsec;
}

template <class F> void bench(const string &name, F run) {
    using clock = chrono::steady_clock;
    double samples[9];
    run();
    for (double &t : samples) {
        // Measure wall latency. Retry a batch if descheduled for >5%.
        for (int retry = 0;; ++retry) {
            int count = 0;
            double cpu = thread_ns();
            auto start = clock::now();
            do {
                run();
                asm volatile("" ::: "memory");
                ++count;
                t = chrono::duration<double, nano>(clock::now() - start).count();
            } while (t < 1500000);
            if (thread_ns() - cpu >= 0.95 * t) {
                t /= count;
                break;
            }
            if (retry == 100) {
                fprintf(stderr, "CPU busy during %s, retry on a quiet core\n", name.c_str());
                exit(1);
            }
        }
    }
    sort(samples, samples + 9);
    printf("%s %.3f\n", name.c_str(), samples[4]);
}

static void quant() {
    for (int k : {32, 96, 128, 256, 512, 4096, 11008}) {
        vector<float> x(4 * k);
        for (auto &v : x)
            v = rnd() * 127;
        fill_n(x.begin(), min(k, 256), -0.f);
        x[k] = 128;
        x[k + 31] = -128;
        x[2 * k] = -128;
        x[2 * k + min(k, 256) - 1] = 128;
        x[3 * k] = 127;
        x[3 * k + 1] = 0.5f;
        for (int kind : {256, 8, 4}) {
            if (kind == 256 && k % 256 != 0) continue;
            int bytes = kind == 256 ? 1168 * k / 256 : (kind == 8 ? 136 : 72) * k / 32;
            vector<B> y(bytes + 32, 0x55);
            auto run = [&] {
                if (kind == 256) oxe_quantize_mat_q8_K_4x8(x.data(), y.data(), k);
                if (kind == 8) oxe_quantize_mat_q8_0_4x8(x.data(), y.data(), k);
                if (kind == 4) oxe_quantize_mat_q4_0_4x8(x.data(), y.data(), k);
            };
            run();
            save(y);
            if (k == 4096) bench(kind == 256 ? "Q8_K" : kind == 8 ? "Q8_0" : "Q4_0", run);
        }
    }
}
static void attention(int g, int d, int lanes, bool q8, int n, bool wide = false) {
    int cols = g * lanes, rb = d / 32 * 34, ss = n + 3;
    vector<H> k(n * d), q(cols * d), v(n * d), p(n * cols);
    vector<B> k8(n * rb), qv(cols * rb), v8(n * rb);
    for (auto a : {&k, &q, &v})
        for (auto &x : *a)
            x = half(rnd());
    for (auto a : {&k8, &qv, &v8})
        for (size_t i = 0; i < a->size(); i += 34) {
            H h = half(rnd() / 64);
            memcpy(a->data() + i, &h, 2);
            for (int j = 2; j < 34; ++j)
                (*a)[i + j] = int(rnd() * 128);
        }
    vector<int> valid(cols, n);
    vector<float> scores(cols * ss), out(cols * d), ml(2 * cols), scr(2 * ((cols + 3) & ~3) * n);
    auto dot = [&] {
        if (q8)
            oxe_dot_q8_tile(d, k8.data(), rb, n, qv.data(), rb, cols, scores.data(), 1, ss);
        else if (wide)
            oxe_dot_f16_tile_f32(d, k.data(), d, n, q.data(), d, cols, scores.data(), 1, ss, nullptr);
        else
            oxe_dot_f16_tile(d, k.data(), d, n, q.data(), d, cols, scores.data(), 1, ss, nullptr);
    };
    const float scale = 1.f / sqrtf(float(d));
    auto pv = [&] {
        if (q8)
            oxe_attn_fchunk_q8(scores.data(), ss, cols, valid.data(), n, scale, v8.data(), n, nullptr, 0, 0, rb, d,
                               p.data(), scr.data(), out.data(), ml.data());
        else
            oxe_attn_fchunk_f16(scores.data(), ss, cols, valid.data(), n, n, scale, v.data(), n, d, p.data(),
                                out.data(), ml.data());
    };
    dot();
    save(scores);
    pv();
    save(p);
    save(ml);
    save(out);
    if (n == 128 && (lanes == 1 || lanes == 8 || lanes == 16)) {
        string tag = string(q8     ? "Q8"
                            : wide ? "F16w"
                                   : "F16") +
                     "-G" + to_string(g) + "-D" + to_string(d) + "-M" + to_string(lanes);
        bench(tag, [&] {
            dot();
            pv();
        });
        if (lanes == 1) {
            bench(tag + "-QK", dot);
            bench(tag + "-softmaxPV", pv);
        }
    }
    vector<float> parts = out, stats = ml;
    for (int i = 0; i < cols; ++i)
        valid[i] = n - lanes + 1 + i / g;
    scores[0] = -10000;
    scores[1] = -INFINITY;
    pv();
    save(p);
    save(ml);
    save(out);
    parts.insert(parts.end(), out.begin(), out.end());
    stats.insert(stats.end(), ml.begin(), ml.end());
    vector<float> gate(d), w(4);
    for (auto &v : gate)
        v = rnd();
    auto merge = [&](int begin, int end) {
        for (int c = 0; c < cols; ++c)
            oxe_attn_fmerge_f32(2, parts.data() + c * d, cols * d, stats.data() + c, stats.data() + cols + c,
                                2 * cols, begin, end, gate.data(), out.data() + c * d, w.data());
    };
    merge(0, d);
    save(out);
    if (n == 128 && lanes == 1 && g == 8) bench("merge-2x8x256", [&] { merge(0, d); });
    stats[cols] = 0; // An empty first chunk must contribute nothing.
    merge(1, d - 2);
    save(out);
}

// Exercise the long ordered scan independently of the timed call. Check both
// sides of a prefix boundary, including exact equality, where > matters.
static void check_cdf(const vector<float> &p) {
    for (size_t skip : {size_t(0), size_t(63), size_t(64), size_t(65), p.size()/3, p.size()}) {
        float sum = 0;
        for (size_t i = 0; i < p.size(); ++i) {
            if (i != skip) sum += p[i];
            if (i > 260 && i % 8192 != 0 && i + 1 != p.size()) continue;
            if (p.size() > 4096 && i < 260) continue;
            for (float t : {nextafterf(sum, -INFINITY), sum, nextafterf(sum, INFINITY)}) {
                float prefix = 0;
                size_t last = 0;
                for (size_t j = 0; j < p.size(); ++j) {
                    if (j == skip) continue;
                    prefix += p[j];
                    last = j;
                    if (prefix > t) break;
                }
                if (oxe_w4_cdf(p.data(), p.size(), skip, t) != last) abort();
            }
        }
    }
}

static void sampling() {
    for (size_t n = 1; n <= 67; ++n) {
        vector<float> x(n);
        for (auto &v : x)
            v = fabsf(rnd());
        x.back() = 0;
        vector<float> maxes = {oxe_w4_scaled_max(x.data(), n, 1.25f)};
        save(maxes);
        oxe_w4_normalize(x.data(), n, 1.f / n);
        save(x);
        vector<size_t> indices;
        for (size_t i = 0; i <= n; ++i) {
            for (float t : {0.f, 0.1f, 0.4f, 1.f})
                indices.push_back(oxe_w4_cdf(x.data(), n, i, t));
            indices.push_back(oxe_w4_above(x.data() + i, n - i, 0.8f / n));
        }
        save(indices);
    }
    const int n = 131072;
    vector<float> x(n);
    for (auto &v : x)
        v = fabsf(rnd()) / n;
    check_cdf(x);
    for (float step : {0.f, 0x1p-26f, 0x1.8p-25f, 0x1p-25f, 0x1p-10f}) {
        vector<float> edge(321, step);
        edge[0] = 0.25f;
        edge[64] = nextafterf(step, INFINITY);
        edge[147] = -step;
        edge[192] = 0.25f;
        check_cdf(edge);
    }
    vector<float> scores(16);
    vector<uint32_t> ids(16);
    auto select = [&] {
        fill(scores.begin(), scores.end(), -INFINITY);
        fill(ids.begin(), ids.end(), UINT32_MAX);
        oxe_w4_top16(x.data(), n / 2, 0, scores.data(), ids.data());
        oxe_w4_top16(x.data() + n / 2, n / 2, n / 2, scores.data(), ids.data());
    };
    select();
    save(scores);
    save(ids);
    bench("top16", select);
    volatile float peak;
    volatile size_t idx;
    bench("scaled-max", [&] { peak = oxe_w4_scaled_max(x.data(), n, 1.25f); });
    bench("topk-floor", [&] { idx = oxe_w4_above(x.data(), n, 1.f / n); });
    bench("residual-CDF", [&] { idx = oxe_w4_cdf(x.data(), n, n / 3, 0.45f); });
    bench("normalize", [&] { oxe_w4_normalize(x.data(), n, 1.000001f); });
}
int main(int argc, char **argv) {
    if (argc != 2 || !(results = fopen(argv[1], "wb"))) return 1;
    quant();
    sampling();
    for (int m = 1; m <= 16; ++m)
        for (int n : {128, 67}) {
            attention(16, 128, m, false, n);
            attention(16, 128, m, false, n, true);
            attention(16, 128, m, true, n);
            attention(8, 256, m, true, n);
            attention(4, 128, m, true, n);
            attention(4, 128, m, false, n);
            attention(2, 128, m, true, n);
        }
    return fclose(results) != 0;
}
