// Compare two assembled DSpark hot vocabulary kernels on AArch64 Linux.
// Each Q2_K panel packs eight rows into four pairs. One Q8_K block has
// an FP32 scale, 256 signed codes and 16 signed sums.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

enum { blocks = 8, panels = 2048, rows = panels * 8, rounds = 12 };
typedef void kernel(const void *, const void *, float *, size_t, size_t, size_t, size_t);
extern kernel baseline, candidate;
static uint8_t weights[panels * blocks * 672], inputs[7 * blocks * 292];
static float results[2][7 * rows];

static void fixture(uint8_t *data, size_t length, uint32_t state) {
    for (size_t i = 0; i < length; ++i) {
        state = state * 1664525u + 1013904223u;
        data[i] = state >> 24;
    }
}

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * t.tv_nsec;
}

int main(void) {
    kernel *versions[] = {baseline, candidate};
    fixture(weights, sizeof(weights), 7123);
    fixture(inputs, sizeof(inputs), 4312);
    // Keep scales finite. Random signed sums stress both bias bytes.
    for (size_t i = 0; i < sizeof(weights); i += 168)
        for (int j = 1; j < 8; j += 2)
            weights[i + j] = 0x30;
    for (size_t i = 3; i < sizeof(inputs); i += 292)
        inputs[i] = 0x38;
    for (size_t lanes = 1; lanes <= 7; ++lanes) {
        for (int v = 0; v < 2; ++v) {
            memset(results[v], 0, sizeof(results[v]));
            versions[v](weights, inputs, results[v], rows, blocks, panels, lanes);
        }
        for (size_t i = 0; i < 7 * rows; ++i) {
            if (!isfinite(results[0][i]) ||
                memcmp(&results[0][i], &results[1][i], sizeof(float)) ||
                (i >= lanes * rows && results[1][i] != 0)) {
                fprintf(stderr, "Mismatch with %zu lanes at %zu\n", lanes, i);
                return 1;
            }
        }
    }
    puts("All seven lane counts agree bitwise");
    for (int trial = 0; trial < 12; ++trial) {
        int v = trial % 4 == 1 || trial % 4 == 2;
        double start = now();
        for (int i = 0; i < rounds; ++i)
            versions[v](weights, inputs, results[v], rows, blocks, panels, 7);
        printf("%c %.4f ms\n", 'A' + v, 1000 * (now() - start) / rounds);
    }
}
