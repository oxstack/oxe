// Test the shared qwen4exp GQA / QT4 / QSA V-row expansion independently
// of the graph and production ggml archives.
#include "ggml_subset.h"
#include <arm_neon.h>
#include <vector>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "../../qwen4exp/csrc/flash_v_row.inc"
constexpr int HEAD_D = 256;
#include "../../qwen4exp/csrc/flash_gqa_qk.inc"

static __attribute__((noinline)) void scores(const float *const *qs, const char *key,
                                              float32x4_t *out, int groups, bool q8) {
    fg_gqa_scores(qs, key, out, groups, q8);
}

static void gqa(int groups, bool q8, int reps) {
    alignas(16) float queries[16][HEAD_D];
    const float *qs[16];
    alignas(16) char key[HEAD_D*2];
    float32x4_t out[16], ref[16];
    uint32_t state = 72451;
    auto bits = [&]() {
        state ^= state << 13;
        state ^= state >> 17;
        return state ^= state << 5;
    };
    for (int h = 0; h < groups; ++h) {
        qs[h] = queries[h];
        for (auto &x : queries[h]) x = (int(bits() >> 16) - 32768) * 0.000031f;
    }
    for (int pass = 0; pass < 32; ++pass) {
        for (auto &x : key) x = char(bits());
        for (int b = 0; b < (q8 ? HEAD_D/32 : HEAD_D); ++b) {
            uint16_t d = bits() & 0xfbff;
            memcpy(key + b*(q8 ? 34 : 2), &d, 2);
        }
        scores(qs, key, out, groups, q8);
        fg_gqa_reference(qs, key, ref, groups, q8);
        if (memcmp(out, ref, groups * sizeof(*out))) abort();
    }
    if (reps && groups % 4 == 0) {
        auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i)
            for (int j = 0; j < 1024; ++j) scores(qs, key, out, groups, q8);
        double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now()-start).count();
        fprintf(stderr, "%s GQA=%d QK hd=256 us/1024_rows=%.3f\n", q8 ? "Q8_0" : "F16", groups, us/reps);
    }
}

template<bool Q4>
static __attribute__((noinline)) void expand(const uint8_t *src, float *dst) {
    fg_expand_v<Q4>(src, dst, 8);
}

template<bool Q4>
static void check(int reps) {
    constexpr int stride = Q4 ? 18 : 34;
    uint8_t bytes[1 + stride * 8];
    float out[258] = {};
    uint8_t *src = bytes + 1;
    const uint16_t scales[] = {0, 0x8000, 1, 0x83ff, 0x0400, 0x7bff, 0xfbff, 0x3421};
    for (int i = 0; i < 256; ++i) {
        for (int b = 0; b < 8; ++b) {
            uint8_t *p = src + b * stride;
            memcpy(p, scales+b, 2);
            for (int j = 2; j < stride; ++j) p[j] = i + j*19 + b;
        }
        expand<Q4>(src, out+1);
        if (out[0] || out[257]) abort();
        for (int b = 0; b < 8; ++b) {
            __fp16 d;
            memcpy(&d, scales+b, 2);
            const auto *p = src + b*stride + 2;
            for (int j = 0; j < 32; ++j) {
                int code = Q4 ? ((p[j%16] >> (4*(j/16))) & 15) - 8 : int(int8_t(p[j]));
                float expected = float(code) * float(d);
                if (memcmp(&expected, out+1+32*b+j, 4)) abort();
            }
        }
        if (fwrite(out+1, 4, 256, stdout) != 256) abort();
    }
    if (reps) {
        auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) {
            for (int j = 0; j < 1024; ++j) expand<Q4>(src, out+1);
        }
        double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now()-start).count();
        fprintf(stderr, "Q%d_0 V hd=256 us/1024_rows=%.3f\n", Q4 ? 4 : 8, us/reps);

        // flash_graph expands tiles into alignas(64) float vf[16][HEAD_D].
        // Keep the misaligned single-row stress test above as well.
        alignas(64) uint8_t rows[16][stride * 8];
        alignas(64) float vf[16][HEAD_D];
        for (auto &row : rows) memcpy(row, src, sizeof(row));
        start = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i)
            for (int j = 0; j < 1024; ++j) expand<Q4>(rows[j%16], vf[j%16]);
        us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now()-start).count();
        for (auto &row : vf)
            if (memcmp(row, out+1, sizeof(row))) abort();
        fprintf(stderr, "Q%d_0 V hd=256 tile=16 us/1024_rows=%.3f\n", Q4 ? 4 : 8, us/reps);
    }
}

extern "C" void pf_expert_iq4xs_vl(int64_t, const void *, int64_t, const void *const *, float *const *, int);

static void iq4(int blocks, int rows, int reps) {
    std::vector<block_iq4_xs> weights(blocks * rows);
    std::vector<block_q8_K> inputs(blocks * 4);
    std::vector<float> result(rows * 4);
    uint32_t state = 4621;
    auto bits = [&]() {
        state ^= state << 13;
        state ^= state >> 17;
        return state ^= state << 5;
    };
    for (auto &w : weights) {
        w.d = bits() & 0xfbff;
        w.scales_h = bits();
        for (auto &x : w.scales_l) x = bits();
        for (auto &x : w.qs) x = bits();
    }
    for (auto &a : inputs) {
        a.d = (int(bits() >> 16) - 32768) * 0.00001f;
        for (auto &x : a.qs) x = int(bits() >> 24) - 128;
    }
    const void *src[4];
    float *dst[4];
    for (int i = 0; i < 4; ++i) {
        src[i] = inputs.data() + i * blocks;
        dst[i] = result.data() + i * rows;
    }
    for (int m = 1; m <= (reps ? 1 : 4); ++m) {
        auto run = [&] { pf_expert_iq4xs_vl(256 * blocks, weights.data(), rows, src, dst, m); };
        run();
        if (reps) {
            auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < reps; ++i) run();
            double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now()-start).count();
            fprintf(stderr, "IQ4_XS M=1 rows=%d K=%d us/call=%.3f\n", rows, blocks*256, us/reps);
        }
        if (fwrite(result.data(), sizeof(float), rows*m, stdout) != size_t(rows*m)) abort();
    }
}

int main(int argc, char **argv) {
    int reps = argc == 2 ? atoi(argv[1]) : 0;
    for (int h = 1; h <= 16; ++h) {
        gqa(h, false, reps);
        gqa(h, true, reps);
    }
    if (reps) iq4(8, 8192, reps);
    else for (int blocks : {1, 2, 3, 8, 17, 49}) iq4(blocks, 19, 0);
    check<true>(reps);
    check<false>(reps);
    return fflush(stdout) != 0;
}
