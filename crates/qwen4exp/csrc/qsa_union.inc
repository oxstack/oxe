// Exact CPU union prefill and Vulkan dispatch.
static void qwen4_attention(ggml_tensor * dst, int ith, int nth, void * ud);

// Optional Vulkan QSA offload callback registered by Rust (`vk_qsa.rs`).
// Returns 0 on success; non-zero falls back cleanly to CPU Union-Pool QSA.
typedef int (*fg_vk_qsa_fn)(
    int64_t n_rows, int64_t heads, int64_t n_kvh, int64_t n_kv,
    const float * q_data, size_t q_nb1, size_t q_nb2,
    const uint8_t * k_data, size_t k_nb1, size_t k_nb2,
    const uint8_t * v_data, size_t v_nb1, size_t v_nb2,
    const int32_t * sel_data, size_t sel_nb1,
    float * dst_data, size_t dst_nb1, size_t dst_nb2,
    float scale, int v_q40,
    int ith, int nth, void * userdata
);

static std::atomic<fg_vk_qsa_fn> g_vk_qsa_fn{nullptr};
static std::atomic<void *> g_vk_qsa_ud{nullptr};
static std::atomic<int> g_qsa_union_override{-1}; // -1 = env/default, 0 = force off, 1 = force on

extern "C" void fg_set_vk_qsa_fn(fg_vk_qsa_fn fn, void * userdata) {
    g_vk_qsa_ud.store(userdata, std::memory_order_release);
    g_vk_qsa_fn.store(fn, std::memory_order_release);
}

static inline int qsa_vk_try_dispatch(
    ggml_tensor * dst,
    const ggml_tensor * q,
    const ggml_tensor * k,
    const ggml_tensor * v,
    const ggml_tensor * mask,
    int ith, int nth,
    float scale,
    bool v_q40
) {
    fg_vk_qsa_fn fn = g_vk_qsa_fn.load(std::memory_order_acquire);
    if (!fn) return 1;
    void * ud = g_vk_qsa_ud.load(std::memory_order_acquire);
    return fn(
        q->ne[1], q->ne[2], k->ne[2], k->ne[1],
        (const float *) q->data, q->nb[1], q->nb[2],
        (const uint8_t *) k->data, k->nb[1], k->nb[2],
        (const uint8_t *) v->data, v->nb[1], v->nb[2],
        (const int32_t *) mask->data, mask->nb[1],
        (float *) dst->data, dst->nb[1], dst->nb[2],
        scale, v_q40 ? 1 : 0,
        ith, nth, ud
    );
}

#if defined(__ARM_NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)

static inline bool qsa_union_enabled() {
    const int ov = g_qsa_union_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = [] {
        const char * e = std::getenv("OXE_QSA_UNION");
        return !e || std::strcmp(e, "0") != 0;
    }();
    return enabled;
}

static void qwen4_attention_qsa_union(
    ggml_tensor * dst, const ggml_tensor * q, const ggml_tensor * k,
    const ggml_tensor * v, const ggml_tensor * mask, int ith, int nth,
    float scale, bool v_q40, int64_t begin, int64_t end,
    Qwen4AttnShared * sh = nullptr, const uint32_t * raw = nullptr, int64_t raw_len = 0);

#endif // __ARM_NEON && __ARM_FEATURE_FP16_VECTOR_ARITHMETIC

// Model-free parity & microbenchmark for CPU position-bucketed union QSA vs original `qwen4_attention`.
// Generates realistic Qwen4 shapes (`D=256, H=16, H_kv=2, KPOOL=4, top_k=2048`) with heterogeneous
// top-512 pool selections past pos 2048 (sinks + local window + drifting semantic pools, strictly
// causal `key_pos <= query_pos`).
// out6: [max_abs_q8, cos_sim_q8, ms_orig, ms_union, max_abs_q4, cos_sim_q4].
// Returns 0 on pass (bitwise equality for both V formats and thread invariance).
extern "C" int fg_selftest_qsa_union(int n_kv, int n_rows, int nth, int reps, double * out6) {
    if (n_kv < 64 || n_rows < 8 || nth < 1) return -1;
    if (reps < 1) reps = 1;
    const int64_t DK = HEAD_D; // 256
    const int64_t NH = 16;
    const int64_t NKV = 2;
    const int64_t gqa_w = DK * NKV;
    const int64_t max_sel = std::min<int64_t>(n_kv, IDX_TOP_K + KPOOL);

    const size_t q_bytes = (size_t) DK * (size_t) n_rows * (size_t) NH * sizeof(float);
    const size_t kv_f32_bytes = (size_t) gqa_w * (size_t) n_kv * sizeof(float);
    const size_t kv_q8_bytes = (size_t) n_kv * ggml_row_size(GGML_TYPE_Q8_0, gqa_w);
    const size_t kv_q4_bytes = (size_t) n_kv * ggml_row_size(GGML_TYPE_Q4_0, gqa_w);
    const size_t sel_bytes = (size_t) (1 + max_sel) * (size_t) n_rows * sizeof(int32_t);
    const size_t out_bytes = (size_t) DK * (size_t) NH * (size_t) n_rows * sizeof(float);
    const size_t mem_sz = q_bytes + 2 * kv_f32_bytes + 2 * kv_q8_bytes + kv_q4_bytes +
                          sel_bytes + 10 * out_bytes + (size_t) n_kv * sizeof(int64_t) + 64 * 1024 * 1024;

    ggml_init_params gp = {mem_sz, nullptr, false};
    ggml_context * ctx = ggml_init(gp);
    if (!ctx) return -2;

    ggml_tensor * q     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, DK, n_rows, NH);
    ggml_tensor * k_f32 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, gqa_w, n_kv);
    ggml_tensor * v_f32 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, gqa_w, n_kv);
    ggml_tensor * idxs  = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_kv);
    ggml_tensor * k_q8c = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, gqa_w, n_kv);
    ggml_tensor * v_q8c = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, gqa_w, n_kv);
    ggml_tensor * v_q4c = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, gqa_w, n_kv);
    ggml_tensor * csel  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1 + max_sel, n_rows);

    uint64_t rng = 0x9e3779b97f4a7c15ULL;
    auto next_f32 = [&]() -> float {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        uint32_t u = (uint32_t) ((rng * 0x2545F4914F6CDD1DULL) >> 40);
        return ((float) u * (1.0f / 8388608.0f) - 1.0f) * 1.25f;
    };

    float * qp = (float *) q->data;
    for (int64_t i = 0; i < DK * n_rows * NH; ++i) qp[i] = next_f32();
    float * kfp = (float *) k_f32->data;
    float * vfp = (float *) v_f32->data;
    for (int64_t p = 0; p < n_kv; ++p) {
        ((int64_t *) idxs->data)[p] = p;
        for (int64_t i = 0; i < gqa_w; ++i) {
            kfp[p * gqa_w + i] = next_f32();
            vfp[p * gqa_w + i] = next_f32();
        }
    }
    {
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, k_q8c, k_f32, idxs));
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, v_q8c, v_f32, idxs));
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, v_q4c, v_f32, idxs));
        ggml_graph_compute_with_ctx(ctx, gf, std::min(nth, 8));
    }

    ggml_tensor * k_q8 = ggml_permute(ctx, ggml_view_4d(ctx, k_q8c, DK, NKV, n_kv, 1,
        ggml_row_size(GGML_TYPE_Q8_0, DK), ggml_row_size(GGML_TYPE_Q8_0, gqa_w),
        ggml_row_size(GGML_TYPE_Q8_0, gqa_w * n_kv), 0), 0, 2, 1, 3);
    ggml_tensor * v_q8 = ggml_permute(ctx, ggml_view_4d(ctx, v_q8c, DK, NKV, n_kv, 1,
        ggml_row_size(GGML_TYPE_Q8_0, DK), ggml_row_size(GGML_TYPE_Q8_0, gqa_w),
        ggml_row_size(GGML_TYPE_Q8_0, gqa_w * n_kv), 0), 0, 2, 1, 3);
    ggml_tensor * v_q4 = ggml_permute(ctx, ggml_view_4d(ctx, v_q4c, DK, NKV, n_kv, 1,
        ggml_row_size(GGML_TYPE_Q4_0, DK), ggml_row_size(GGML_TYPE_Q4_0, gqa_w),
        ggml_row_size(GGML_TYPE_Q4_0, gqa_w * n_kv), 0), 0, 2, 1, 3);

    const int64_t pos0 = n_kv - n_rows;
    std::vector<int32_t> pool_ids;
    std::vector<uint8_t> used_pool((size_t) ((n_kv + KPOOL - 1) / KPOOL) + 1, 0);
    for (int64_t t = 0; t < n_rows; ++t) {
        const int64_t qpos = pos0 + t;
        int32_t * row = (int32_t *) ((char *) csel->data + (size_t) t * csel->nb[1]);
        const int64_t n_full_pools = (qpos + 1) / KPOOL;
        const int64_t n_top = IDX_TOP_K / KPOOL; // 512
        int64_t na = 0;
        if (n_full_pools <= n_top) {
            for (int64_t p = 0; p <= qpos && na < max_sel; ++p) row[1 + na++] = (int32_t) p;
        } else {
            pool_ids.clear();
            auto add_pool = [&](int32_t ip) {
                if (ip >= 0 && ip < n_full_pools && !used_pool[(size_t) ip]) {
                    used_pool[(size_t) ip] = 1;
                    pool_ids.push_back(ip);
                }
            };
            for (int32_t ip = 0; ip < 16 && ip < n_full_pools; ++ip) add_pool(ip);
            for (int32_t ip = (int32_t) std::max<int64_t>(0, n_full_pools - 256); ip < n_full_pools; ++ip) add_pool(ip);
            const int64_t mid_lo = 16;
            const int64_t mid_hi = n_full_pools - 256;
            if (mid_hi > mid_lo) {
                const int64_t span = mid_hi - mid_lo;
                const int64_t grp = t / 16;
                for (int64_t k = 0; k < 200 && (int64_t) pool_ids.size() < n_top; ++k) {
                    uint64_t h = (uint64_t) (grp * 1315423911ULL + k * 2654435761ULL + 0x517cc1b727220a95ULL);
                    h ^= h >> 33; h *= 0xff51afd7ed558ccdULL; h ^= h >> 33;
                    add_pool((int32_t) (mid_lo + (int64_t) (h % (uint64_t) span)));
                }
                for (int64_t k = 0; (int64_t) pool_ids.size() < n_top && k < 512; ++k) {
                    uint64_t h = (uint64_t) ((t + 1) * 0x9e3779b97f4a7c15ULL + k * 0xbf58476d1ce4e5b9ULL);
                    h ^= h >> 30; h *= 0xbf58476d1ce4e5b9ULL; h ^= h >> 27;
                    add_pool((int32_t) (mid_lo + (int64_t) (h % (uint64_t) span)));
                }
            }
            for (int32_t ip : pool_ids) used_pool[(size_t) ip] = 0;
            std::sort(pool_ids.begin(), pool_ids.end());
            for (int32_t ip : pool_ids) {
                for (int k = 0; k < KPOOL && na < max_sel; ++k) {
                    const int32_t p = ip * KPOOL + k;
                    if (p <= qpos) row[1 + na++] = p;
                }
            }
            for (int64_t p = n_full_pools * KPOOL; p <= qpos && na < max_sel; ++p) {
                row[1 + na++] = (int32_t) p;
            }
        }
        row[0] = (int32_t) na;
    }

    auto shared = std::make_unique<Qwen4AttnShared>();
    auto run_once = [&](ggml_tensor * v_t, int use_union, int n_thr, std::vector<float> & dst_vec) -> double {
        g_qsa_union_override.store(use_union, std::memory_order_relaxed);
        ggml_tensor * inputs[] = {q, k_q8, v_t, csel};
        ggml_tensor * out = ggml_custom_4d(ctx, GGML_TYPE_F32, DK, NH, n_rows, 1, inputs, 4, qwen4_attention, GGML_N_TASKS_MAX, shared.get());
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        const auto t0 = std::chrono::steady_clock::now();
        ggml_graph_compute_with_ctx(ctx, gf, n_thr);
        const auto t1 = std::chrono::steady_clock::now();
        g_qsa_union_override.store(-1, std::memory_order_relaxed);
        dst_vec.assign((const float *) out->data, (const float *) out->data + ggml_nelements(out));
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };

    auto compare = [](const std::vector<float> & a, const std::vector<float> & b, double & max_abs, double & cos_sim) {
        max_abs = 0.0;
        double dot = 0.0, na2 = 0.0, nb2 = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double va = (double) a[i], vb = (double) b[i];
            const double d = std::fabs(va - vb);
            if (d > max_abs) max_abs = d;
            dot += va * vb;
            na2 += va * va;
            nb2 += vb * vb;
        }
        cos_sim = (na2 > 0.0 && nb2 > 0.0) ? (dot / (std::sqrt(na2) * std::sqrt(nb2))) : 1.0;
    };

    std::vector<float> ref_q8, uni_q8, uni_q8_t1, ref_q4, uni_q4;
    run_once(v_q8, 0, nth, ref_q8);
    run_once(v_q8, 1, nth, uni_q8);
    run_once(v_q8, 1, 1,   uni_q8_t1);

    const bool thr_inv = (std::memcmp(uni_q8.data(), uni_q8_t1.data(), uni_q8.size() * sizeof(float)) == 0);
    double max_abs_q8 = 0.0, cos_q8 = 0.0;
    compare(ref_q8, uni_q8, max_abs_q8, cos_q8);

    run_once(v_q4, 0, nth, ref_q4);
    run_once(v_q4, 1, nth, uni_q4);
    double max_abs_q4 = 0.0, cos_q4 = 0.0;
    compare(ref_q4, uni_q4, max_abs_q4, cos_q4);

    auto bench_mode = [&](int use_union) -> double {
        g_qsa_union_override.store(use_union, std::memory_order_relaxed);
        ggml_tensor * inputs[] = {q, k_q8, v_q8, csel};
        ggml_tensor * out = ggml_custom_4d(ctx, GGML_TYPE_F32, DK, NH, n_rows, 1, inputs, 4, qwen4_attention, GGML_N_TASKS_MAX, shared.get());
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        double best_ms = 1e18;
        for (int r = 0; r < reps; ++r) {
            const auto t0 = std::chrono::steady_clock::now();
            ggml_graph_compute_with_ctx(ctx, gf, nth);
            const auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            if (ms < best_ms) best_ms = ms;
        }
        g_qsa_union_override.store(-1, std::memory_order_relaxed);
        return best_ms;
    };

    const double ms_orig  = bench_mode(0);
    const double ms_union = bench_mode(1);

    ggml_free(ctx);

    if (out6) {
        out6[0] = max_abs_q8;
        out6[1] = cos_q8;
        out6[2] = ms_orig;
        out6[3] = ms_union;
        out6[4] = max_abs_q4;
        out6[5] = cos_q4;
    }

    std::fprintf(stderr,
        "fg_selftest_qsa_union n_kv=%d n_rows=%d nth=%d: thr_inv=%d "
        "q8(max_abs=%.3e cos=%.8f) q4(max_abs=%.3e cos=%.8f) "
        "orig=%.2f ms union=%.2f ms speedup=%.2fx\n",
        n_kv, n_rows, nth, (int) thr_inv,
        max_abs_q8, cos_q8, max_abs_q4, cos_q4,
        ms_orig, ms_union, ms_orig / std::max(ms_union, 1e-6));

    const bool ok = thr_inv &&
        std::memcmp(ref_q8.data(), uni_q8.data(), ref_q8.size() * sizeof(float)) == 0 &&
        std::memcmp(ref_q4.data(), uni_q4.data(), ref_q4.size() * sizeof(float)) == 0;
    return ok ? 0 : 1;
}
