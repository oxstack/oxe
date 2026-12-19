// Standalone kernel check. Build with -O3 -mavx2 -fopenmp on x86.
#include "../csrc/mtp_screen.h"
#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <omp.h>
#include <random>
#include <vector>

static std::atomic<int> allocations{0};
void *operator new(size_t n) {
    ++allocations;
    if (auto p = std::malloc(n))
        return p;
    throw std::bad_alloc();
}
void operator delete(void *p) noexcept { std::free(p); }
void operator delete(void *p, size_t) noexcept { std::free(p); }

using namespace mtp_screen;
constexpr int d = 2048;
constexpr int ks[] = {32, 64, 128};
enum Method { Peak, Legacy, Rms, Rotated, Refined };
constexpr const char *methods[] = {"peak", "#409", "RMS", "FWHT+RMS", "FWHT+residual"};
constexpr const char *cases[] = {"Gaussian", "outlier", "peaked"};

struct Plain {
    uint8_t bits[16];
    float scale;
};
static_assert(sizeof(Plain) == sizeof(Block));

static Plain proxy(const float *w, int method) {
    float rotated[64];
    if (method == Rotated) {
        rotate(w, rotated, false);
        w = rotated;
    }
    float peak = 0, sum = 0, energy = 0;
    for (int i = 0; i < 64; ++i) {
        peak = std::max(peak, std::abs(w[i]));
        sum += std::abs(w[i]);
        energy += w[i] * w[i];
    }
    Plain b{};
    b.scale = method == Peak ? peak / 3 : method == Legacy ? sum * (0.62f / 64) : 0.498f * std::sqrt(energy / 64);
    for (int i = 0; i < 64; ++i)
        b.bits[i % 16] |= code(w[i], b.scale) << (2 * (i / 16));
    return b;
}

static void plain_score(const Plain *rows, const float *x, int first, int end, float *y, bool rotated) {
    Query q[32];
    for (int i = 0; i < 32; ++i)
        q[i] = prepare(x + 64 * i, rotated, false);
    for (int r = first; r < end; ++r) {
        float s = 0;
        for (int i = 0; i < 32; ++i) {
            const auto &b = rows[r * 32 + i];
            s += dot2(b.bits, q[i]) * (q[i].scale * b.scale);
        }
        y[r] = s;
    }
}

// Same fixed FP32 head for all queries. Add sparse activation spikes or
// correlate x with 16 random rows to induce a log-rank signal above noise.
static void query(std::mt19937 &rng, const float *w, int n, int kind, float *x) {
    std::normal_distribution<float> normal;
    for (int i = 0; i < d; ++i)
        x[i] = normal(rng);
    if (kind == 1) {
        for (int i = 0; i < 8; ++i)
            x[rng() % d] *= 32;
    } else if (kind == 2) {
        int first = rng() % (n - 15);
        for (int rank = 1; rank <= 16; ++rank) {
            float strength = (8.f - 1.5f * std::log(float(rank))) / std::sqrt(float(d));
            for (int i = 0; i < d; ++i)
                x[i] += strength * w[(first + rank - 1) * d + i];
        }
    }
}

struct Stats {
    double scan = 0, extra[3]{};
    int hits[3]{};
};

// Use only integer-generated dyadic inputs so the parity fixture is independent
// of the C++ library's normal_distribution and of architecture-specific libm.
static void parity() {
    std::mt19937 rng(912);
    uint32_t digest = 0;
    for (int t = 0; t < 4096; ++t) {
        float w[64], x[64], rotated[64];
        for (int i = 0; i < 64; ++i) {
            w[i] = (int(rng() % 2049) - 1024) / 128.f;
            x[i] = (int(rng() % 2049) - 1024) / 128.f;
        }
        rotate(w, rotated, false);
        float original[64];
        rotate(rotated, original, false);
        assert(std::equal(w, w + 64, original));
        Block b = pack(w);
        Query q = prepare(x);
        assert(dot(b, q) == scalar(b, q));
        float y;
        score(&b, x, 1, 0, 1, &y);
        assert(y == scalar(b, q) * (q.scale * 0.5f * b.scale()));
        uint32_t bits;
        std::memcpy(&bits, &y, sizeof(bits));
        digest = digest * 31 + bits;
    }
    // Exercise both extrema, beyond the range of a signed 16-bit sum.
    Block b{};
    Query q{};
    std::fill_n(q.x, 64, 127);
    q.bias = 3 * 64 * 127;
    q.first_sum = 16 * 127;
    assert(dot(b, q) == -50800);
    std::fill_n(b.bits, 16, 255);
    b.residual = 65535;
    assert(dot(b, q) == 50800);
    float zero[64]{};
    assert(pack(zero).scale() == 0 && dot(b, prepare(zero)) == 0);
    float constant[64], spread[64];
    std::fill_n(constant, 64, 1.f);
    rotate(constant, spread);
    for (float z : spread)
        assert(std::abs(z) == 1.f);
#ifdef FG_MTP_SCREEN_ASM
    // Include both integer extrema, signed zero, BF16 subnormal and max,
    // and all tail lengths on a nonzero worker offset.
    Block rows[13 * 32]{};
    constexpr uint16_t scales[] = {0, 0x8000, 1, 0x3f80, 0x7f7f, 0x7f80, 0x7fc0};
    for (int i = 0; i < 13 * 32; ++i) {
        for (auto &c : rows[i].bits)
            c = i == 1 ? 0 : i == 2 ? 255 : rng();
        rows[i].residual = i == 1 ? 0 : i == 2 ? 65535 : rng();
        rows[i].bf16 = i < 3 ? 0x3f80 : scales[i % std::size(scales)];
    }
    q.scale = 1;
    float edge[4];
    fg_mtp_screen4(rows, &q, 1, 4, edge);
    assert(edge[1] == -25400 && edge[2] == 25400);
    float input[d];
    for (float &v : input)
        v = float(int(rng() % 255) - 127);
    for (int blocks = 1; blocks <= 32; ++blocks) {
        for (int end = 9; end <= 12; ++end) {
            float actual[13]{}, expected[13]{};
            score(rows, input, blocks, 1, end, actual);
            for (int r = 1; r < end; ++r)
                for (int i = 0; i < blocks; ++i) {
                    const Query query = prepare(input + 64 * i);
                    const Block &block = rows[r * blocks + i];
                    expected[r] = std::fma(float(scalar(block, query)), query.scale * 0.5f * block.scale(), expected[r]);
                }
            assert(!std::memcmp(actual, expected, sizeof(actual)));
        }
        for (auto &row : rows)
            row.bf16 = 0x3800 + rng() % 2048;
    }
#endif
    assert(digest == 0xa26037ffu);
    printf("parity=%08x\n", digest);
}

// Compare the same uneven worker ranges, including SIMD tails. Use an
// independent serial pass to verify survivor order as well as scattered bits.
static void short_batch() {
    constexpr int n = 517, blocks = 5;
    std::vector<Block> rows(n * blocks);
    std::vector<float> x(3 * blocks * 64), scores(3*n), ref(3*n), logits(3*n), expected(3*n);
    std::mt19937 rng(409);
    for (auto &v : x) v = (int(rng() % 2049) - 1024) / 128.f;
    for (auto &b : rows) {
        for (auto &v : b.bits) v = rng();
        b.residual = rng();
        b.bf16 = 0x3f80;
    }
    std::vector<ShortBatch> scratch(1);
    auto &work = scratch.front();
    for (int batch : {1, 2, 3}) {
        for (int k : {8, 127, 128}) {
#pragma omp parallel num_threads(4)
            {
                int t = omp_get_thread_num(), nt = omp_get_num_threads();
                auto wait = [] {
#pragma omp barrier
                };
                work.scan(rows.data(), x.data(), blocks, n, batch, t, nt, scores.data(), wait);
                for (int i = 0; i < batch; ++i)
                    score(rows.data(), x.data()+i*blocks*64, blocks, n*t/nt, n*(t+1)/nt, ref.data()+i*n);
            }
            assert(!std::memcmp(scores.data(), ref.data(), batch*n*sizeof(float)));
            for (int j = 0; j < batch*n; ++j) {
                if (k == 127) scores[j] = j % 7 == 0 ? NAN : float(j % 3);
                if (k == 8 && j % n > 4) scores[j] = INFINITY;
            }
#pragma omp parallel num_threads(4)
            {
                int t = omp_get_thread_num(), nt = omp_get_num_threads();
                work.select(scores.data(), logits.data(), n, batch, k, t, nt, [] {
#pragma omp barrier
                });
                for (int i = 0; i < batch; ++i)
                    for (int j = t; j < work.best[i].count; j += nt) {
                        int r = work.best[i].ids[j];
                        logits[i*n+r] = float(r);
                    }
            }
            for (int i = 0; i < batch; ++i) {
                int count = 0;
                rescore(scores.data()+i*n, n, k, expected.data()+i*n, [&](int r) {
                    assert(work.best[i].ids[count++] == r);
                    return float(r);
                });
                assert(count == work.best[i].count);
            }
            assert(!std::memcmp(logits.data(), expected.data(), batch*n*sizeof(float)));
        }
    }
}

int main(int argc, char **argv) {
    parity();
    short_batch();
    if (argc > 1 && !std::strcmp(argv[1], "parity"))
        return 0;
    int n = argc > 1 ? 248320 : 512, trials = argc > 1 ? 256 : 4;
    std::vector<float> w(size_t(n) * d), x(d), y(n), scores(n), ref(n);
    std::vector<Plain> rows[Refined];
    std::vector<Block> refined(n * 32);
    const bool holdout = argc > 2 && !std::strcmp(argv[2], "holdout");
    std::mt19937 rng(holdout ? 38 : 37);
    std::normal_distribution<float> normal;
    for (auto &v : w)
        v = normal(rng);
#pragma omp parallel for
    for (int i = 0; i < n * 32; ++i)
        refined[i] = pack(w.data() + 64 * i);
    for (int m = 0; !holdout && m < Refined; ++m) {
        rows[m].resize(size_t(n) * 32);
#pragma omp parallel for
        for (int i = 0; i < n * 32; ++i)
            rows[m][i] = proxy(w.data() + 64 * i, m);
    }
    printf("rows=%d bytes/proxy=%zu\n", n, refined.size() * sizeof(Block));
    auto exact = [&](int r) {
        float s = 0;
#pragma omp simd reduction(+ : s)
        for (int i = 0; i < d; ++i)
            s += x[i] * w[r * d + i];
        return s;
    };
    for (int kind = 0; kind < 3; ++kind) {
        Stats stats[std::size(methods)]{};
        double full = 0;
        for (int t = -1; t < trials; ++t) {
            query(rng, w.data(), n, kind, x.data());
            double start = omp_get_wtime();
#pragma omp parallel for
            for (int r = 0; r < n; ++r)
                ref[r] = exact(r);
            if (t >= 0)
                full += omp_get_wtime() - start;
            int winner = std::max_element(ref.begin(), ref.end()) - ref.begin();
            int before = allocations.load();
            for (int j = 0; j < int(std::size(methods)); ++j) {
                int m = (j + t + 1) % std::size(methods);
                if (holdout && m != Refined)
                    continue;
                auto &a = stats[m];
                start = omp_get_wtime();
#pragma omp parallel
                {
                    int id = omp_get_thread_num(), count = omp_get_num_threads();
                    int first = n * id / count, end = n * (id + 1) / count;
                    if (m == Refined)
                        score(refined.data(), x.data(), 32, first, end, scores.data());
                    else
                        plain_score(rows[m].data(), x.data(), first, end, scores.data(), m == Rotated);
                }
                if (t >= 0)
                    a.scan += omp_get_wtime() - start;
                // Rotate rescore order. Report the common scan plus each K's
                // own selection, output initialization and original FP32 dots.
                for (int l = 0; l < 3; ++l) {
                    int slot = (l + t + 1) % 3;
                    int k = ks[slot];
                    start = omp_get_wtime();
                    rescore(scores.data(), n, k, y.data(), exact);
                    if (t >= 0) {
                        a.extra[slot] += omp_get_wtime() - start;
                        a.hits[slot] += std::max_element(y.begin(), y.end()) - y.begin() == winner;
                    }
                    int count = 0;
                    for (int i = 0; i < n; ++i)
                        if (std::isfinite(y[i])) {
                            assert(std::memcmp(&y[i], &ref[i], sizeof(float)) == 0);
                            ++count;
                        } else {
                            assert(y[i] == -INFINITY);
                        }
                    assert(count == k);
                }
                if (t < 0)
                    for (int i = 0; i < 512; ++i) {
                        auto q = prepare(x.data() + 64 * (i % 32), m >= Rotated, m == Refined);
                        if (m == Refined)
                            assert(dot(refined[i], q) == scalar(refined[i], q));
                        else
                            assert(dot2(rows[m][i].bits, q) == scalar2(rows[m][i].bits, q));
                    }
            }
            assert(allocations.load() == before);
        }
        printf("%s full_ms=%.3f\n", cases[kind], full * 1000 / trials);
        for (int m = 0; m < int(std::size(methods)); ++m) {
            if (holdout && m != Refined)
                continue;
            auto &a = stats[m];
            for (int l = 0; l < 3; ++l) {
                double seconds = a.scan + a.extra[l];
                printf("%s k=%d hits=%d/%d ms=%.3f speedup=%.2f\n", methods[m], ks[l], a.hits[l], trials,
                       seconds * 1000 / trials, full / seconds);
            }
        }
        fflush(stdout);
    }
}
