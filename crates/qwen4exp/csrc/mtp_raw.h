// Included after ggml-cpu.h by the graph and the standalone Arm test.
#pragma once
#ifdef __cplusplus
extern "C"
#endif
void fg_mtp_raw(const void *, const void *const *, float *const *, size_t,
                size_t, size_t, size_t, size_t);

// Identify scalar and vector contraction independently. The production
// archive is supplied separately and may differ from the vendored build.
// Test both paired blocks and the scalar tail with non-power-of-two scales.
static int mtp_raw_probe(ggml_vec_dot_t dot, int bytes) {
    const int iq = bytes == 136;
    const int ab = iq ? 292 : 34;
    uint32_t weights[7 * 136 / 4], acts[7 * 292 / 4];
    const void *in[] = {acts};
    float got, ref;
    float *out[] = {&got};
    unsigned modes = iq ? 3 : 15;
    uint32_t seed = 17;
    for (int trial = 0; trial < 64; ++trial) {
        for (int b = 0; b < 7; ++b) {
            unsigned char *w = (unsigned char *)weights + b * bytes;
            unsigned char *a = (unsigned char *)acts + b * ab;
            for (int j = 0; j < bytes + ab; ++j) {
                seed = seed * 1664525u + 1013904223u;
                if (j < bytes) w[j] = seed >> 24;
                else a[j - bytes] = seed >> 24;
            }
            w[1] = 0x34 + (w[1] & 7);
            if (iq) {
                const float d = (int32_t)seed * 0x1p-36f;
                memcpy(a, &d, 4);
            } else {
                a[1] = 0x34 + (a[1] & 7);
            }
        }
        const int blocks = 7 - trial % 2;
        dot(blocks * (iq ? 256 : 32), &ref, 0, weights, 0, acts, 0, 1);
        for (int m = 0; m < 4; ++m) {
            if (!(modes & (1u << m))) continue;
            fg_mtp_raw(weights, in, out, 0, blocks, 1, m, bytes);
            if (memcmp(&got, &ref, sizeof(ref))) modes &= ~(1u << m);
        }
    }
    // Ambiguous or unsupported folds stay on the original implementation.
    for (int m = 0; m < 4; ++m) if (modes == (1u << m)) return m;
    return -1;
}

static void mtp_raw_rows(const void *weights, size_t stride, const void *const *acts,
                         float *const *out, size_t rows, size_t blocks, size_t n,
                         size_t mode, size_t bytes) {
    for (size_t r = 0; r < rows; ++r)
        fg_mtp_raw((const char *)weights + r * stride, acts, out, r, blocks, n, mode, bytes);
}
