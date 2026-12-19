// Compare the actual rows entry points, including the caller and scratch layout.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef void rows(int64_t, const void *, int64_t, const int8_t *, const float *, int64_t, float *const *, void *);
extern rows pf_expert_iq2s_rows, pf_expert_iq4xs_rows, pf_expert_iq4nl_rows;
extern rows ref_pf_expert_iq2s_rows, ref_pf_expert_iq4xs_rows, ref_pf_expert_iq4nl_rows;

struct kernel {
    const char *name;
    rows *fn[2];
    int width, bytes, subscale_bytes;
};

static const struct kernel kernels[] = {
    {"iq2s", {ref_pf_expert_iq2s_rows, pf_expert_iq2s_rows}, 256, 328, 128},
    {"iq4xs", {ref_pf_expert_iq4xs_rows, pf_expert_iq4xs_rows}, 256, 136, 64},
    {"iq4nl", {ref_pf_expert_iq4nl_rows, pf_expert_iq4nl_rows}, 32, 18, 0},
};

static int64_t now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return t.tv_sec * 1000000000LL + t.tv_nsec;
}

static void run(const struct kernel *k, int seed, int nb, int groups, int timed) {
    enum { N = 32 };
    const int n = nb * k->width;
    const int r4 = k->subscale_bytes == 128;
    const int blocks = N * nb / (r4 ? 4 : 1);
    const int bytes = blocks * k->bytes;
    const int used = N * n + N * nb * (16 + k->subscale_bytes) / 4;
    uint8_t *w = malloc(bytes), *buf = malloc(used + n + 64), *ref = malloc(used);
    int8_t *x = malloc(n * 8);
    float dx[8 * nb], y[8][N], expected[8][N], *out[8];
    for (int i = 0; i < 8; i++) out[i] = y[i];
    srand(seed);
    for (int i = 0; i < bytes; i++) w[i] = rand();
    const uint16_t scales[] = {0, 0x8000, 1, 0x83ff, 0x7bff, 0xfbff, 0x0400, 0x3c00};
    for (int i = 0; i < blocks; i++)
        for (int j = 0; j < (r4 ? 4 : 1); j++)
            memcpy(w + i * k->bytes + 2 * j, &scales[(i + j + seed) % 8], 2);
    for (int i = 0; i < n * 8; i++) x[i] = rand();
    for (int i = 0; i < nb * 8; i++) dx[i] = (rand() % 256 - 128) / 4096.f;

    for (int b = 0; b < 2; b++) {
        memset(buf, b ? 0xaa : 0x55, used + n + 64);
        memset(y, b, sizeof y);
        k->fn[b](n, w, N, x, dx, groups, out, buf);
        if (!b) {
            memcpy(ref, buf, used);
            memcpy(expected, y, sizeof y);
        } else if (memcmp(ref, buf, used) || (groups && memcmp(expected, y, sizeof y))) {
            fprintf(stderr, "mismatch %s seed=%d nb=%d groups=%d\n", k->name, seed, nb, groups);
            exit(1);
        }
    }
    // NL's reference needs an extra temporary row. No leaf may write there.
    for (int i = used; i < used + n + 64; i++) {
        if (buf[i] != 0xaa) abort();
    }
    if (timed) {
        for (int pair = -10; pair < 153; pair++) {
            int64_t ns[2];
            for (int side = 0; side < 2; side++) {
                int b = (pair & 1) ^ side;
                int64_t start = now();
                for (int rep = 0; rep < 32; rep++) k->fn[b](n, w, N, x, dx, groups, out, buf);
                ns[b] = now() - start;
            }
            if (pair >= 0) printf("%s %d %d %d %ld %ld\n", k->name, groups, seed, pair, ns[0], ns[1]);
        }
    }
    free(x);
    free(ref);
    free(buf);
    free(w);
}

int main(void) {
    for (int i = 0; i < 3; i++) {
        const struct kernel *k = kernels + i;
        for (int seed = 1; seed <= 3; seed++) {
            for (int nb = 1; nb <= 21; nb++)
                for (int g = 0; g <= 1; g++)
                    if (!g || k->width != 32 || !(nb & 1)) run(k, seed, nb, g, 0);
            for (int g = 0; g <= 1; g++) run(k, seed, k->width == 32 ? 20 : 8, g, 1);
        }
    }
}
