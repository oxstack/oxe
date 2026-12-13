// Build with asm_tsunami_b.sh. Include the private microkernel in this TU.
#include "../csrc/oxe_pfg.cpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

extern "C" void oxe_pf_gemm_q8_0(int, float *, size_t, const void *, const void *, int, int);

static uint32_t state = 0x957face1;
static uint32_t random_bits() {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

static uint16_t half_bits(int mode, size_t i) {
    static const uint16_t edge[] = {0, 0x8000, 1, 0x8001, 0x03ff, 0x83ff, 0x0400, 0x8400,
                                    0x3c00, 0xbc00, 0x7bff, 0xfbff};
    if (mode == 0) return (i & 1) ? 0x8000 : 0;
    if (mode == 1) return edge[i % 12];
    if (mode == 2) return (random_bits() & 0x8000) | (random_bits() % 0x7c00);
    return (random_bits() & 0x8000) | (random_bits() % 0x4000);
}

struct Block {
    uint16_t d[4];
    int8_t qs[128];
};
static_assert(sizeof(Block) == 136);

static void fill(std::vector<Block> & data, int mode) {
    size_t i = 0;
    for (auto & block : data) {
        for (auto & scale : block.d) scale = half_bits(mode, i++);
        for (auto & code : block.qs) code = static_cast<int8_t>(random_bits());
    }
}

template <class Run>
static void measure(const char * name, bool bench, float * out, size_t count, Run run) {
    run();
    if (!bench) {
        if (fwrite(out, sizeof(float), count, stdout) != count) std::abort();
        return;
    }
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    constexpr int repeats = 1000;
    for (int i = 0; i < repeats; ++i) {
        run();
        asm volatile("" ::: "memory");
    }
    const double ns = std::chrono::duration<double, std::nano>(Clock::now() - start).count();
    printf("%s %.1f ns/call\n", name, ns / repeats);
}

static void gemm(int blocks, int nr, int nc, int mode, bool bench = false) {
    std::vector<Block> a(nr / 4 * blocks), b(nc / 4 * blocks);
    fill(a, mode);
    fill(b, mode);
    const int stride = nc + 5;
    std::vector<float> result(nr * stride + 2, -99.0f);
    measure("Q8_0", bench, result.data(), result.size(), [&] {
        oxe_pf_gemm_q8_0(32 * blocks, result.data() + 1, stride, b.data(), a.data(), nr, nc);
    });
}

static pg_mk_fn volatile run_attention = pg_mk_f32_elem;

static void attention(int k, int mode, bool bench = false) {
    std::vector<__fp16> a(16 * k + 1), b(8 * k + 1);
    for (auto p : {&a, &b}) {
        size_t i = 0;
        for (auto & h : *p) {
            uint16_t bits = half_bits(mode, i++);
            memcpy(&h, &bits, sizeof(bits));
        }
    }
    float result[130] = {};
    measure("PFG", bench, result, 130, [&] {
        run_attention(k, b.data() + 1, a.data() + 1, result + 1);
    });
}

extern "C" void oxe_gated_delta_net_step_f32_x4_from(float *, const float *, const float *, const float *,
                                                      const float *, float, float, int64_t, float *, float *);

static float sample(int mode, size_t i) {
    if (mode < 2) {
        static const uint32_t edge[] = {0, 0x80000000, 1, 0x80000001, 0x007fffff, 0x807fffff,
                                        0x00800000, 0x80800000, 0x3f800000, 0xbf800000};
        const uint32_t bits = edge[i % (mode == 0 ? 2 : 10)];
        float f;
        memcpy(&f, &bits, sizeof(f));
        return f;
    }
    return (int(random_bits() % 65537) - 32768) / 65536.0f;
}

static void gdn(int n, int mode, bool inplace, bool bench = false) {
    std::vector<float> input(n * n), q(n), k(n), v(n), result(n * n + 2 * n + 2, -99.0f);
    size_t i = 0;
    for (auto p : {&input, &q, &k, &v})
        for (auto & f : *p) f = sample(mode, i++);
    float * out = result.data() + 1;
    if (inplace) std::copy(input.begin(), input.end(), out);
    measure("GDN", bench, result.data(), result.size(), [&] {
        oxe_gated_delta_net_step_f32_x4_from(out, inplace ? out : input.data(), q.data(), k.data(), v.data(),
                                             -0.375f, 0.7f, n, out + n * n, out + n * n + n);
    });
}

int main(int argc, char ** argv) {
    if (argc > 1) {
        const bool bench = strcmp(argv[1], "bench") == 0;
        gemm(8, 32, 32, 3, bench);
        attention(128, 3, bench);
        gdn(128, 3, false, bench);
    } else {
        for (int mode = 0; mode < 6; ++mode) {
            for (int n : {1, 15, 16, 17, 32, 48, 64, 80, 96, 128, 144, 256}) {
                gdn(n, mode, false);
                gdn(n, mode, true);
            }
            for (int k : {8, 16, 24, 32, 56, 64, 72, 128, 256, 504, 1024}) attention(k, mode);
            for (int blocks : {1, 2, 7, 32})
                for (int nr : {4, 8, 12, 28, 64, 68, 76})
                    for (int nc : {4, 8, 12, 16, 60, 64, 72}) gemm(blocks, nr, nc, mode);
        }
    }
    return fflush(stdout) != 0;
}
