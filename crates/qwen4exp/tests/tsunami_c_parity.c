// Binary stdout is compared across independently built kernels. Keep the
// generator and harness identical across builds, including the input bits.
#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "pf_kernels.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

void pf_expert_pack_x8_q8_0(int64_t, int, const void *const *, int8_t *, float *);
size_t pf_expert_iq4nl_scratch(int64_t, int64_t);
void pf_expert_iq4nl_rows(int64_t, const void *, int64_t, const int8_t *, const float *, int64_t, float *const *, void *);
void pair_tile(const int8_t *, const int8_t *, size_t, const float *, const float *, float *);
void score(int, const __fp16 **, const __fp16 **, float *);

static uint32_t seed = 12985;
static uint32_t rnd(void) {
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    return seed;
}

static float scale(int edge) {
    static const float special[] = {-0.f, 0.f, -0x1p-149f, 0x1.fffffcp-127f, -0x1p-126f, -1.f, 1.f};
    return edge ? special[rnd() % 7] : ((int)(rnd() % 65536) - 32768) / 65535.f;
}

enum { K = 4096, DK = 512 };
static int8_t x[K*8], w[K*4];
static int16_t sc[K/16*4];
static float dx[K/32*8], dw[K/32*4], result[64];
static __fp16 rows[8][DK];
static const __fp16 *q[4], *k[4];

static void generate(int trial) {
    for (size_t i = 0; i < sizeof(x); ++i) x[i] = (int8_t)rnd();
    for (size_t i = 0; i < sizeof(w); ++i) w[i] = (int8_t)rnd();
    for (int i = 0; i < K/16*4; ++i) sc[i] = (int16_t)(rnd() % 255) - 127;
    for (int i = 0; i < K/32*8; ++i) dx[i] = scale(trial % 3 == 1);
    for (int i = 0; i < K/32*4; ++i) dw[i] = scale(trial % 3 == 2);
    for (int r = 0; r < 8; ++r)
        for (int j = 0; j < DK; ++j) {
            uint16_t bits = (rnd() & 0x8000) | (rnd() % (trial % 3 == 1 ? 1024 : 0x4000));
            memcpy(&rows[r][j], &bits, 2);
        }
    for (int i = 0; i < 4; ++i) {
        q[i] = rows[i > trial % 4 ? trial % 4 : i];
        k[i] = rows[4 + (i > trial / 4 % 4 ? trial / 4 % 4 : i)];
    }
}

static void emit(void) {
    if (fwrite(result, sizeof(result), 1, stdout) != 1) exit(1);
    memset(result, 0x55, sizeof(result));
}

// Include the real 640-wide down path, with two row tiles, negative
// and subnormal half scales, and NULL destinations for padded tokens.
static void down_tails(void) {
    block_q8_0 activations[8][20];
    block_iq4_nl weights[8][20];
    const void *src[8];
    float *dst[8];
    void *scratch = malloc(pf_expert_iq4nl_scratch(640, 8));
    if (!scratch) exit(1);
    for (int i = 0; i < 8; ++i) {
        src[i] = activations[i];
        for (int j = 0; j < 20; ++j) {
            block_q8_0 *a = &activations[i][j];
            block_iq4_nl *b = &weights[i][j];
            a->d = (rnd() & 0x8000) | (rnd() % 0x4000);
            b->d = j % 3 ? 0xb555 : 0x8001;
            for (size_t l = 0; l < sizeof(a->qs); ++l) a->qs[l] = (int8_t)rnd();
            for (size_t l = 0; l < sizeof(b->qs); ++l) b->qs[l] = (uint8_t)rnd();
        }
    }
    for (int count = 1; count <= 8; ++count) {
        for (int i = 0; i < 8; ++i) dst[i] = i < count ? result + i*8 : NULL;
        pf_expert_pack_x8_q8_0(640, count, src, x, dx);
        pf_expert_iq4nl_rows(640, weights, 8, x, dx, 1, dst, scratch);
        emit();
    }
    free(scratch);
}

static void parity(void) {
    down_tails();
    const int blocks[] = {0,1,2,3,5,8,12,16};
    const int pairs[] = {0,1,2,3,7,10,11,64};
    const int dims[] = {0,32,64,96,128,192,256,512};
    for (int t = 0; t < 128; ++t) {
        generate(t);
        int j = t % 8;
        int tail = (t / 8) % 8 + 1;
        for (int s = 0; s < K/8; ++s) memset(x + s*64 + tail*8, 0, (8-tail)*8);
        pair_tile(x, w, pairs[j], dx, dw, result);
        emit();
        for (int sub = 8; sub <= 16; sub *= 2) {
            for (int variant = 0; variant < 3; ++variant) {
                int stride = variant == 1 ? 7 : 4, fused = variant != 2;
                pf_tile8x4_two(x, w, sc, blocks[j], sub, 32/sub, dx, dw, result, stride, fused);
                float ref[64];
                memset(ref, 0x55, sizeof(ref));
                pf_tile8x4_two_ref(x, w, sc, blocks[j], sub, 32/sub, dx, dw, ref, stride, fused);
                if (memcmp(result, ref, sizeof(ref))) {
                    fprintf(stderr, "scalar mismatch trial %d sub %d variant %d\n", t, sub, variant);
                    exit(1);
                }
                emit();
            }
        }
        for (int d = 0; d < 8; ++d) {
            score(dims[d], k, q, result);
            emit();
        }
    }
}

// Keep this stream separate so the original multi-kernel digest stays comparable.
// Vary the starting halfword and repeat the last real row/column for every tail.
static void score_parity(void) {
    static __fp16 data[8][K+8];
    float out[18];
    seed = 1778;
    for (int pattern = 0; pattern < 5; ++pattern) {
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < K+8; ++j) {
                uint16_t bits = rnd() & 0x8000;  // signed zeros
                if (pattern == 1) bits |= rnd() % 1024;  // subnormals
                if (pattern == 2) bits |= rnd() % 0x4200;
                if (pattern == 3) bits |= rnd() % 0x7c00;  // all finite exponents
                if (pattern == 4) bits |= (rnd() & 1) ? 0x3c00 : 0x8001;
                memcpy(&data[i][j], &bits, sizeof(bits));
            }
        }
        for (int nr = 1; nr <= 4; ++nr) {
            for (int nc = 1; nc <= 4; ++nc) {
                for (int n = 0; n <= K; n += 32) {
                    for (int j = 0; j < 4; ++j) {
                        k[j] = j < nr ? data[j] + (n/32+j)%8 : k[nr-1];
                        q[j] = j < nc ? data[4+j] + (3*n/32+j)%8 : q[nc-1];
                    }
                    memset(out, 0x55, sizeof(out));
                    score(n, k, q, out+1);
                    uint32_t guards[2];
                    memcpy(guards, out, 4);
                    memcpy(guards+1, out+17, 4);
                    if (guards[0] != 0x55555555 || guards[1] != 0x55555555) abort();
                    if (fwrite(out+1, sizeof(float), 16, stdout) != 16) exit(1);
                }
            }
        }
    }
}

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    if (argc == 1) {
        parity();
        return 0;
    }
    if (strcmp(argv[1], "qk") == 0) {
        score_parity();
        return 0;
    }
    generate(15);
    int reps = atoi(argv[1]);
    if (reps < 1) return 2;
#define RUN(name,call) do { \
    double start = now(); \
    for (int i = 0; i < reps; ++i) { call; } \
    printf("%s %.1f ns/tile sample=%a\n", name, (now()-start)*1e9/reps, result[0]); \
} while (0)
    RUN("IQ4_NL K640", pair_tile(x,w,10,dx,dw,result));
    RUN("8x4 K2048", pf_tile8x4_two(x,w,sc,8,8,4,dx,dw,result,4,1));
    RUN("16x2 K2048", pf_tile8x4_two(x,w,sc,8,16,2,dx,dw,result,4,1));
    RUN("QK DK256", score(256,k,q,result));
}
