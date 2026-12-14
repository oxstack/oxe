extern "C" void fg_w8_qk(const uint8_t *, const void *, const void *, void *, uint32_t);
extern "C" void fg_w8_pv(const void *, const float *, float *, int);

struct W8Step {
    const float *k, *q, *v;
    float *y, *delta;
    float decay, beta;
};
static_assert(sizeof(W8Step) == 48 && offsetof(W8Step, decay) == 40);
extern "C" void fg_w8_gdn(float *, const float *, const W8Step *, int, size_t, float *, float);

// Each entry belongs to this worker. Equal panels mean identical experts.
// Only postpone the down multiply, leaving token quantization, gate/up,
// SwiGLU and the graph's subsequent ordered weighted sum untouched.
struct W8Down {
    static constexpr int capacity = 16;
    int count = 0;
    const void *panels[capacity];
    float *outputs[capacity];

    void flush(ggml_type type, const uint8_t *packed) {
        for (int i = 0; i < count; ++i) {
            if (!outputs[i]) continue;
            float *dst[capacity];
            const void *acts[capacity];
            int lanes = 0;
            for (int j = i; j < count; ++j) {
                if (panels[i] != panels[j]) continue;
                dst[lanes] = outputs[j];
                acts[lanes++] = packed + j * 584; // two Q8_K blocks
                outputs[j] = nullptr;
            }
            if (!g_repack_ops.vl_gemv(repack_vl_ty(type), 512, dst, panels[i], acts, lanes, 2048)) {
                for (int j = 0; j < lanes; ++j)
                    repack_gemv(type, 512, dst[j], panels[i], acts[j], 2048);
            }
        }
        count = 0;
    }
};
