// Included after ggml-cpu.h. Also exercised by the standalone Arm test.
#pragma once
#ifdef __cplusplus
extern "C"
#endif
void fg_mtp_q45(const void *, const void *, size_t, float *, size_t, size_t, size_t, size_t);

// Production supplies ggml separately. In FP32, 3*(1+2^-23) rounds up.
// Q4_K cancels against 3, testing contraction of the minimum and the
// dot independently. Q5_K subtracts equal products within a block, so
// fusing one term gives a signed residual and rounding both gives zero.
static int mtp_q45_probe(ggml_vec_dot_t dot, bool q5) {
    const int bytes = q5 ? 176 : 144;
    uint32_t weights[2 * 176 / 4] = {};
    uint32_t acts[3][2 * 292 / 4] = {};
    for (int b = 0; b < 2; ++b) {
        unsigned char *w = (unsigned char *) weights + b * bytes;
        w[1] = w[3] = 0x3c; // d = dmin = FP16 1
        w[4] = w[5] = 1;    // scales for groups 0 and 1
        w[8] = b;           // minimum only in block 1, group 0
        w[q5 ? 48 : 16] = (!b || q5) ? 0x11 : 0x10;
        for (int t = 0; t < 2; ++t) {
            unsigned char *a = (unsigned char *) acts[t] + b * 292;
            const float d = b ? 0x1.000002p0f : (t ? -1.0f : 1.0f);
            memcpy(a, &d, 4);
            // Q5_K starts from zero. Both columns exercise group 0.
            const int group = q5 ? 0 : t;
            a[4 + 32 * group] = a[260 + 4 * group] = q5 && !b ? 0 : 3;
        }
        // Mixed signs and nontrivial scales distinguish the Arm block
        // reduction from implementations accumulating eight separate sums.
        unsigned char *a = (unsigned char *) acts[2] + b * 292;
        const float scale = b ? -0.0314159f : 0.0271828f;
        memcpy(a, &scale, 4);
        for (int g = 2; g < 4; ++g) {
            w[4 + g] = 17 + g;
            w[8 + g] = 5 + b;
            int16_t sums[2] = {};
            for (int j = 0; j < 32; ++j) {
                if (g == 2) w[(q5 ? 48 : 16) + 32 + j] = 37 * j + b;
                const int8_t v = (int8_t) (53 * j + 13 * g + b);
                a[4 + 32 * g + j] = v;
                sums[j / 16] += v;
            }
            memcpy(a + 260 + 4 * g, sums, sizeof(sums));
        }
    }
    float ref[3], got[3];
    for (int t = 0; t < 3; ++t) dot(512, ref + t, 0, weights, 0, acts[t], 0, 1);
    // Q4 modes 0,1 fuse both terms or neither. Q5 modes 2,3,4 fuse
    // the dot, the minimum, or neither, respectively.
    for (int mode = q5 ? 2 : 0; mode <= (q5 ? 4 : 1); ++mode) {
        fg_mtp_q45(weights, acts, sizeof(acts[0]), got, sizeof(float), 2, 3, mode);
        if (!memcmp(ref, got, sizeof(ref))) return mode;
    }
    fprintf(stderr, "Q%d_K MTP SDOT cannot identify linked ggml fold, using one-column dots\n", q5 ? 5 : 4);
    return -1;
}
