// Standalone Linux ARM64 shadow test. Optional arguments are a GGUF and
// byte offset of its 130560 x 2048 Q6_K output tensor. A third argument
// supplies packed Q8_K activations, a fourth the matching FP32 logits.
#include "../csrc/oxe_plane_head.cpp"
#include <cassert>
#include <chrono>
#include <random>
#include <vector>

extern "C" void oxe_w14_q6(int, float *, const void *, const void *, int);

static bool same(float a, float b) { return !std::memcmp(&a, &b, 4); }

int main(int argc, char **argv) {
    const int rows = argc >= 3 ? 130560 : 256;
    std::mt19937 rng(42);
    std::vector<uint8_t> packed(rows * 1680);
    const bool real = argc >= 3;
    FILE *f = nullptr;
    if (real) {
        f = std::fopen(argv[1], "rb");
        assert(f && !std::fseek(f, std::strtol(argv[2], nullptr, 10), SEEK_SET));
    }
    float correlated[2048]{};
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < 8; ++b) {
            uint8_t raw[210];
            if (f) {
                assert(std::fread(raw, 1, sizeof raw, f) == sizeof raw);
            } else {
                for (auto &a : raw)
                    a = rng();
                raw[209] %= 124;
            }
            if (r < 2) {
                __fp16 d;
                std::memcpy(&d, raw + 208, 2);
                for (int i = 0; i < 256; ++i) {
                    int l = raw[i / 128 * 64 + i % 64] >> (i / 64 % 2 * 4);
                    int h = raw[128 + i / 128 * 32 + i % 32] >> (i / 32 % 4 * 2);
                    correlated[b * 256 + i] +=
                        float(d) * int8_t(raw[192 + i / 16]) * ((l & 15) + 16 * (h & 3) - 32);
                }
            }
            auto p = packed.data() + (r / 8 * 8 + b) * 1680;
            const int lane = r % 8;
            std::memcpy(p + lane * 2, raw + 208, 2);
            for (int g = 0; g < 16; ++g)
                p[16 + g * 8 + lane] = raw[192 + g];
            for (int g = 0; g < 24; ++g)
                std::memcpy(p + 144 + g * 64 + lane * 8, raw + g * 8, 8);
        }
    }
    if (f)
        std::fclose(f);
    std::vector<uint8_t> buf(rows * 780 + 63);
    auto data = buf.data() + (-uintptr_t(buf.data()) & 63);
    assert(convert3(data, packed.data(), rows));
    const auto meta = reinterpret_cast<const Meta3 *>(data + rows * 768);
    OxePlane head{
        {reinterpret_cast<const High *>(data), nullptr, rows, 8}, size_t(rows) * 780, packed.data()};
    Activation x[8]{};
    Hit top[2], watch[3] = {{0, 0}, {0, 23}, {0, rows - 1}};
    Lane lane{x, top, watch, 3};
    std::vector<float> ref(rows);
    auto exact = [&] { oxe_w12_q6(2048, ref.data(), packed.data(), x, rows); };
    FILE *activations = argc >= 4 ? std::fopen(argv[3], "rb") : nullptr;
    FILE *logits = argc >= 5 ? std::fopen(argv[4], "rb") : nullptr;
    assert((argc < 4 || activations) && (argc < 5 || logits));
    int skipped = 0;
    const int trials = real ? 12 : 500;
    for (int trial = 0; trial < trials || activations; ++trial) {
        double sq = 0;
        if (trial < trials)
            for (auto &b : x) {
                b.d = trial ? std::ldexp((rng() & 1) ? 1.f : -1.f, real ? -7 : int(rng() % 141) - 80) : 0;
                const auto row = correlated + (&b - x) * 256;
                if (trial == 1) {
                    float peak = 0;
                    for (int j = 0; j < 256; ++j)
                        peak = std::max(peak, std::abs(row[j]));
                    b.d = peak / 127;
                }
                std::fill_n(b.bsums, 16, 0);
                for (auto &a : b.qs) {
                    a = trial == 1 && b.d ? int8_t(std::round(row[&a - b.qs] / b.d)) : int8_t(rng());
                    b.bsums[(&a - b.qs) / 16] += a;
                    sq += a * a * double(b.d) * b.d;
                }
            }
        if (trial >= trials) {
            const auto n = std::fread(x, 1, sizeof x, activations);
            if (!n && std::feof(activations)) {
                assert(trial > trials);
                break;
            }
            assert(n == sizeof x);
            sq = 0;
            for (auto &b : x)
                for (int a : b.qs)
                    sq += a * a * double(b.d) * b.d;
        }
        exact();
        if (trial >= trials && logits) {
            std::vector<float> expected(rows);
            assert(std::fread(expected.data(), sizeof(float), rows, logits) == size_t(rows));
            assert(!std::memcmp(expected.data(), ref.data(), rows * sizeof(float)));
        }
        Hit want[2] = {{-INFINITY, -1}, {-INFINITY, -1}};
        for (int id = 0; id < rows; ++id) {
            assert(oxe_plane3_upper(data + id * 768, x, meta + id, up_norm(sq)) >= ref[id]);
            insert(want, 2, {ref[id], id});
        }
        int count = 0;
        assert(select3(&head, 0, rows, lane, rng() % rows, &count));
        for (int i = 0; i < 2; ++i) {
            assert(top[i].id == want[i].id && same(top[i].score, want[i].score));
        }
        for (auto h : watch)
            assert(same(h.score, ref[h.id]));
        // Merge uneven worker ranges. The seed panel need not be local.
        Hit merged[2] = {{-INFINITY, -1}, {-INFINITY, -1}};
        for (int t = 0; t < 11; ++t) {
            OxeHit local[2];
            const void *acts[] = {x};
            assert(oxe_plane_top2_seeded(&head, rows * t / 11, rows * (t + 1) / 11, acts, local, nullptr,
                                         nullptr, 0, 0));
            for (auto h : local)
                if (h.id >= 0)
                    insert(merged, 2, {h.score, h.id});
        }
        for (int i = 0; i < 2; ++i)
            assert(merged[i].id == want[i].id && same(merged[i].score, want[i].score));
        if (trial < trials)
            skipped += rows - count;
        if (real)
            std::printf("trial %d survivors %d/%d\n", trial, count, rows);
    }
    if (activations)
        std::fclose(activations);
    if (logits)
        std::fclose(logits);
    assert(skipped > 0);
    if (real) {
        auto bench = [](const char *name, auto fn) {
            double ms[11];
            for (auto &t : ms) {
                const auto start = std::chrono::steady_clock::now();
                fn();
                t = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                        .count();
            }
            std::sort(ms, ms + 11);
            std::printf("%s %.4f ms\n", name, ms[5]);
        };
        unsetenv("OXE_PLANE_HEAD_3BIT");
        auto old = oxe_plane_open(packed.data(), packed.size(), rows);
        assert(old && !old->original);
        const void *acts[] = {x};
        OxeHit hits[2];
        auto scan = [&](OxePlane *h) {
            assert(oxe_plane_top2_seeded(h, 0, rows, acts, hits, nullptr, nullptr, 0, 23));
            for (int i = 0; i < 2; ++i)
                assert(hits[i].id == top[i].id && same(hits[i].score, top[i].score));
        };
        auto scratch = std::make_unique<Scratch>();
        Hit baseline[2];
        Lane legacy{x, baseline};
        Traffic traffic;
        assert(plane_head::select(old->w, 0, rows, &legacy, 1, 2, *scratch, traffic));
        std::printf("4+2 survivors %llu/%d\n", (unsigned long long)(traffic.low_blocks / 8), rows);
        std::vector<float> dense(rows);
        bench("Q6", [&] {
            oxe_w14_q6(2048, dense.data(), packed.data(), x, rows);
            Hit best[2] = {{-INFINITY, -1}, {-INFINITY, -1}};
            for (int id = 0; id < rows; ++id)
                if (dense[id] >= best[1].score)
                    insert(best, 2, {dense[id], id});
            for (int i = 0; i < 2; ++i)
                assert(best[i].id == top[i].id && same(best[i].score, top[i].score));
        });
        assert(!std::memcmp(ref.data(), dense.data(), rows * sizeof(float)));
        bench("4+2", [&] { scan(old); });
        bench("3-bit", [&] { scan(&head); });
        oxe_plane_close(old);
    }
    for (float d : {NAN, INFINITY, -INFINITY, 0x1p-149f, 0x1p127f}) {
        x[0].d = d;
        assert(!select3(&head, 0, rows, lane, 0));
    }
    packed[1] = 0x7c;
    assert(!convert3(data, packed.data(), rows));
}
