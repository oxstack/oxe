// Binary stdout includes intermediate scores, rounded probabilities and both
// online-softmax scalars. Timings go to stderr and exclude input generation.
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
void oxe_dot_f16_tile(int, const uint16_t *, int64_t, int, const uint16_t *, int64_t, int,
                      float *, int64_t, int64_t, const int *);
void oxe_dot_q8_tile(int, const uint8_t *, int64_t, int, const uint8_t *, int64_t, int,
                     float *, int64_t, int64_t);
void oxe_attn_fchunk_f16(float *, int64_t, int, const int *, int, int, float, const uint16_t *,
                         int64_t, int, uint16_t *, float *, float *);
void oxe_attn_fchunk_q8(float *, int64_t, int, const int *, int, float, const uint8_t *, int,
                        const uint8_t *const *, int, int, int64_t, int, uint16_t *, float *, float *, float *);
}

static uint32_t next_bits() {
    static uint32_t x = 85891;
    x ^= x << 13;
    x ^= x >> 17;
    return x ^= x << 5;
}

template<class T> static void emit(const std::vector<T> &v) {
    if (fwrite(v.data(), sizeof(T), v.size(), stdout) != v.size()) abort();
}

static void attention(int hd, int len, int heads, bool q8, int reps) {
    const int pitch = hd + 8, bytes = 34 * (hd / 32 + 1), ss = len + 3;
    std::vector<uint16_t> k((len + heads) * pitch), vt(hd * (len + 32)), prob(len * heads);
    for (auto *v : {&k, &vt})
        for (auto &x : *v) x = (next_bits() & 0x83ff) | 0x3000;
    std::vector<uint8_t> kv((len + heads) * bytes);
    for (auto &x : kv) x = next_bits();
    for (size_t i = 0; i < kv.size(); i += 34) kv[i+1] = 0x1c;
    std::vector<float> scores(heads * ss, -42), ml(2 * heads), out(heads * hd);
    std::vector<float> scratch(2 * len * ((heads + 3) & ~3));
    std::vector<int> valid(heads);
    for (int c = 0; c < heads; ++c) valid[c] = len - c;
    auto qk = [&] {
        if (q8)
            oxe_dot_q8_tile(hd, kv.data(), bytes, len, kv.data() + len * bytes, bytes, heads,
                            scores.data(), 1, ss);
        else
            oxe_dot_f16_tile(hd, k.data(), pitch, len, k.data() + len * pitch, pitch, heads,
                             scores.data(), 1, ss, nullptr);
    };
    auto pv = [&] {
        if (q8)
            oxe_attn_fchunk_q8(scores.data(), ss, heads, valid.data(), len, 0.08838835f, kv.data(), len,
                               nullptr, 0, 0, bytes, hd, prob.data(), scratch.data(), out.data(), ml.data());
        else
            oxe_attn_fchunk_f16(scores.data(), ss, heads, valid.data(), len, len + 32, 0.08838835f,
                                vt.data(), len + 32, hd, prob.data(), out.data(), ml.data());
    };
    qk();
    pv();
    emit(scores);
    emit(prob);
    emit(ml);
    emit(out);
    if (reps) {
        auto time = [&](auto run) {
            const auto start = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) run();
            return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now()-start).count()/reps;
        };
        double q = time(qk), v = time(pv);
        fprintf(stderr, "%s hd=%d len=%d heads=%d QK_us=%.3f softmax_PV_us=%.3f\n",
                q8 ? "Q8_0" : "F16", hd, len, heads, q, v);
    } else {
        // A rounded maximum is subtracted from a nearly equal product.
        // This exposes contraction differences even after f16 rounding.
        for (int i = 0; i < heads * ss; ++i) scores[i] = 100000.0f + (i % 23) * 0.125f;
        pv();
        emit(prob);
        emit(ml);
        emit(out);
        // Empty, scalar, partial and saturated exp groups, including negative zero.
        for (int c = 0; c < heads; ++c) {
            valid[c] = c;
            for (int i = 0; i < len; ++i)
                scores[c*ss+i] = i % 4 ? -(i * 300.0f) : -0.0f;
        }
        pv();
        emit(prob);
        emit(ml);
        emit(out);
    }
}

int main(int argc, char **argv) {
    int reps = argc == 2 ? atoi(argv[1]) : 0;
    for (int m = 1; m <= 16; ++m)
        for (bool q8 : {false, true}) {
            attention(128, 512, m, q8, reps);
            if (!reps) {
                attention(32, 32, m, q8, 0);
                attention(256, 96, m, q8, 0);
                attention(96, 544, m, q8, 0);
            }
        }
    return fflush(stdout) != 0;
}
