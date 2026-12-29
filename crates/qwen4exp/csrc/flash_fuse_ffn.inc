// flash_fuse_ffn.inc: fused decode phases P5 (MoE router) and P6 (shared expert + routed-expert combine).
// #included by flash_graph.cpp after struct G and fg_ctx (N_EMBD, N_EXPERT, N_USED, FuseBarrier, fuse_split and
// ggml_vec_swiglu_f32 are visible there). Plain C++, no includes of its own.
//
#if defined(__APPLE__) && defined(__aarch64__)
extern "C" uint32_t oxe_silicon_begin(uint32_t width);
extern "C" void oxe_silicon_end(bool success);
#endif

// Replaces, per layer (results/m3/sc-op-inventory.md, sections P5 and P6):
//   P5: FFN.01-FFN.12 of build_moe_ffn (logits mm, soft_max, argsort_top_k, get_rows, sum_rows, clamp, div)
//   P6: FFN.S1-FFN.S7 (build_shexp), FFN.18 (weighted MUL), FFN.19-37 (10 VIEW + 9 ADD), FFN.38 (ffn_out ADD)
// The expert kernels FETCH/UP/GATE/DOWN stay ggml custom nodes; they consume the router's selected_experts view and
// the combine consumes the DOWN output (moe_down).
//
// Numerics: each value is bit-identical to the ggml node chain it replaces, for the production build (ggml-prod
// libggml-cpu.a). Measured there: ggml_cpu_has_llamafile() returns 0 and ggml-cpu.c.o has no reference to
// llamafile_sgemm, so ggml_compute_forward_mul_mat never takes the sgemm path; every matvec is the weight type's
// vec_dot with nrc = 1 per (output row, column). The type traits give nrows == 2 for Q8_0 and Q6_K under
// __ARM_FEATURE_MATMUL_INT8 (the production flags include +i8mm); production then calls vec_dot with nrc = 2 when the
// column count is even. fuse_matvec_ok() refuses that case (builders return nullptr, the caller keeps the ggml nodes),
// so the kernels here only run with nrc = 1, the same as production for odd column counts (decode nt = 1).
//
// Barrier structure (every thread of the graph calls each custom node; FuseBarrier::wait(nth) per step):
//   P5 router: S0 quantise cur (block-split) | barrier | S1 logit rows split | barrier | S2 one token per thread
//   P6 combine: S1 quantise cur per input type (block-split) | barrier | S2 gate/up rows split, gate_inp by thread 0
//               | barrier | S3 swiglu over nt*F (chunks of 4) + sigmoid per token | barrier
//               | S4 quantise swiglu output (block-split) | barrier | S5 down rows split by element e: per-element
//               down, *sigmoid, routed-expert sum in graph order, + shared expert (no barrier needed, own elements)
// Each node is followed by ggml's own barrier, so consumers see complete outputs.
//
// Output layouts. Custom node dst = F32 with ne0 = total_bytes / 4 (scratch lives in the tail of dst; the caller views
// only the head). All offsets are bytes from dst->data.
//
// P5 router, fuse_build_router(ctx, bar, cur [N_EMBD, nt], w_gate_inp): srcs {cur, w_gate_inp}, userdata = bar.
//   [0, 40 nt)                 ids: I32 [N_USED, nt], contiguous (view: fuse_router_selected, nb1 = 40).
//                              The view is an F32 custom output re-typed to I32 (both 4 bytes).
//   [40 nt, 80 nt)             weights: F32 [1, N_USED, nt], nb = {4, 4, 40} (view: fuse_router_weights).
//                              Values = ffn_moe_weights_norm: probs[sel] / clamp(sum(probs[sel]), 6.1035e-5).
//   [80 nt, 2128 nt)           logits scratch F32 [N_EXPERT, nt]
//   [2128 nt, 4176 nt)         probs scratch F32 [N_EXPERT, nt]
//   [4176 nt, +nt*row_size)    quantised cur scratch
//
// P6 combine, fuse_build_shexp_combine(ctx, bar, cur, moe_down, weights, w_gate, w_up, w_down, w_gate_inp):
//   srcs {cur, moe_down, weights, w_gate, w_up, w_down, w_gate_inp}, userdata = bar.
//   moe_down: F32 [N_EMBD, N_USED, nt] (strides read from the tensor); weights: F32 [1, N_USED, nt] (strides read).
//   [0, 4 N_EMBD nt)           ffn_out: F32 [N_EMBD, nt], contiguous (view: fuse_shexp_combine_out)
//   then scratch: D (nt x N_EMBD), sigmoid(gate) (nt), G (nt x F), U (nt x F), A = swiglu (nt x F),
//   quantised cur per distinct input type (up to 3), quantised A for w_down.
//   F = w_gate->ne[1] (shared-expert width; must be a multiple of 4 and of the w_down quant block size).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

extern "C" double ggml_vec_soft_max_f32(const int n, float * y, const float * x, float max); // vec.cpp, exported

// ---------------------------------------------------------------------------------------------------------------------
// shared helpers
// ---------------------------------------------------------------------------------------------------------------------

// Element-wise helpers, marked noinline so no multiply and add of different graph nodes can be contracted into one FMA
// (production stores each product to memory as its own F32 node). Each helper does one IEEE operation per element.
__attribute__((noinline)) static void fuse_mul_store(float * p, const float * x, float w, int64_t n) {
    for (int64_t i = 0; i < n; ++i) p[i] = x[i] * w;
}
__attribute__((noinline)) static void fuse_add_inplace(float * a, const float * b, int64_t n) {
    for (int64_t i = 0; i < n; ++i) a[i] = a[i] + b[i];
}
__attribute__((noinline)) static void fuse_scale_inplace(float * a, float s, int64_t n) {
    for (int64_t i = 0; i < n; ++i) a[i] = a[i] * s;
}

// A type can take this path when production would call its vec_dot with nrc = 1 for the given column count
// (or when the weight is 8x8/4x8 i8mm repacked and nt <= FG_GRAPH_SLOTS).
static bool fuse_matvec_ok(const ggml_tensor * w, int64_t nt, bool exact = false) {
    if (fg_is_repacked(w) && g_repack_ops.gemv_q4k && repack_type_ok(w->type)) {
        return nt >= 1 && nt <= FG_GRAPH_SLOTS;
    }
    const auto * tr = ggml_get_type_traits_cpu(w->type);
    if (!tr || !tr->vec_dot || !tr->from_float) return false;
    if (w->nb[0] != ggml_type_size(w->type)) return false;
    if (exact) return nt >= 1 && nt <= FG_GRAPH_SLOTS;
    return tr->nrows == 1 || (nt % 2) == 1;
}

// src[t] (row stride src_stride bytes, K floats per row) quantised to vt into q (row stride q_stride bytes).
// Split by whole quant blocks over the threads; per block the result is the same as production's from_float.
static void fuse_quant_rows(ggml_type vt, const char * src, size_t src_stride, int64_t nt, int64_t K,
                            char * q, size_t q_stride, int ith, int nth, bool use_repack_q8k = false) {
    const auto * tr = ggml_get_type_traits_cpu(vt);
    const ggml_from_float_t qfn = (use_repack_q8k && vt == GGML_TYPE_Q8_K && g_repack_ops.quant_row_q8k)
        ? (ggml_from_float_t) g_repack_ops.quant_row_q8k : tr->from_float;
    int64_t lo = 0, hi = 0;
    fuse_split(K, ith, nth, ggml_blck_size(vt), lo, hi);
    if (hi <= lo) return;
    for (int64_t t = 0; t < nt; ++t) {
        const float * x = (const float *) (src + t * src_stride) + lo;
        qfn(x, q + t * q_stride + ggml_row_size(vt, lo), hi - lo);
    }
}

// out[t * ldo + j] = vec_dot(K, row (r0 + j) of w, quantised column t) for j in [0, nc).
static void fuse_matvec_rows_at(const ggml_tensor * w, const char * qin, size_t qin_stride, int64_t nt,
                                float * out, int64_t ldo, int64_t r0, int64_t nc) {
    if (nc <= 0) return;
    const int K = (int) w->ne[0];
    if (fg_is_repacked(w)) {
        const uint8_t * wp_base = (const uint8_t *) w->data + (size_t) r0 * w->nb[1];
        const int64_t strip = (nt > 16) ? repack_l2_strip(w) : nc;
        for (int64_t s0 = 0; s0 < nc; s0 += strip) {
            const int64_t sc = std::min<int64_t>(strip, nc - s0);
            const uint8_t * wp = wp_base + (size_t) s0 * w->nb[1];
            for (int64_t t0 = 0; t0 < nt; t0 += 16) {
                const int64_t gn = std::min<int64_t>(16, nt - t0);
                if (gn == 1 && !repack_vl_1lane_ok(w->type)) {
                    repack_gemv(w->type, K, out + t0 * ldo + s0, wp, qin + (size_t) t0 * qin_stride, (int) sc);
                } else {
                    float * outs[16];
                    const void * acts[16];
                    for (int64_t i = 0; i < gn; ++i) {
                        outs[i] = out + (t0 + i) * ldo + s0;
                        acts[i] = qin + (size_t) (t0 + i) * qin_stride;
                    }
                    if (!g_repack_ops.vl_gemv || !g_repack_ops.vl_gemv(repack_vl_ty(w->type), K, outs, wp, acts, (int) gn, (int) sc)) {
                        for (int64_t i = 0; i < gn; ++i) repack_gemv(w->type, K, outs[i], wp, acts[i], (int) sc);
                    }
                }
            }
        }
        return;
    }
#ifdef FG_WAVE3
    if (mtp_raw_dense(w, qin, qin_stride, nt, out, ldo * sizeof(float), r0, nc)) return;
#endif
    const auto * tr = ggml_get_type_traits_cpu(w->type);
    for (int64_t j = 0; j < nc; ++j) {
        const char * row = (const char *) w->data + (r0 + j) * w->nb[1];
        for (int64_t t = 0; t < nt; ++t) {
            float s = 0.0f;
            tr->vec_dot(K, &s, 0, row, 0, qin + t * qin_stride, 0, 1);
            out[t * ldo + j] = s;
        }
    }
}

// out[t * ldo + r] = vec_dot(K, row r of w, quantised column t) for r in [r0, r1).
// Supports both un-repacked ggml weights (vec_dot nrc = 1) and i8mm repacked weights (repack_gemv / oxe_vl_gemv).
static void fuse_matvec_rows(const ggml_tensor * w, const char * qin, size_t qin_stride, int64_t nt,
                             float * out, int64_t ldo, int64_t r0, int64_t r1) {
    if (r1 <= r0) return;
    fuse_matvec_rows_at(w, qin, qin_stride, nt, out + r0, ldo, r0, r1 - r0);
}

// ---------------------------------------------------------------------------------------------------------------------
// P5: router (build_moe_ffn FFN.01-FFN.12)
// ---------------------------------------------------------------------------------------------------------------------

struct FuseRouterLayout {
    size_t o_w, o_logit, o_prob, o_q, total;
};

static FuseRouterLayout fuse_router_layout(int64_t nt, ggml_type vdt, int64_t embd, int64_t n_exp, int64_t n_used) {
    FuseRouterLayout L;
    L.o_w     = (size_t) nt * (size_t) n_used * 4;
    L.o_logit = L.o_w + (size_t) nt * (size_t) n_used * 4;
    L.o_prob  = L.o_logit + (size_t) nt * (size_t) n_exp * 4;
    L.o_q     = L.o_prob + (size_t) nt * (size_t) n_exp * 4;
    L.total   = L.o_q + (size_t) nt * ggml_row_size(vdt, embd);
    return L;
}

// Lever B: Dynamic MoE expert weight-threshold pruning (decode/verify nt <= 16 ONLY).
// `sel[0..n_used]` and `wn[0..n_used]` are sorted descending by weight (`sum(wn) == 1.0`).
// Drops trailing slots `j >= eff_min_k` with `wn[j] < tau` (`sel[j] = -1, wn[j] = 0.0f`)
// and renormalizes surviving `wn[0..k_eff]` so their sum equals `1.0f`.
static inline void fuse_router_prune_weights(
    int32_t * sel, float * wn, int64_t n_used, float tau, int min_k) {
    if (!(tau > 0.0f) || n_used <= 1) return;
    int64_t eff_min_k = (min_k > 0) ? (int64_t) min_k : 6;
    if (eff_min_k < 1) eff_min_k = 1;
    if (eff_min_k > n_used) eff_min_k = n_used;
    int64_t k_eff = n_used;
    while (k_eff > eff_min_k && wn[k_eff - 1] < tau) {
        --k_eff;
        sel[k_eff] = -1;
        wn[k_eff] = 0.0f;
    }
    if (k_eff < n_used) {
        double s = 0.0;
        for (int64_t j = 0; j < k_eff; ++j) s += (double) wn[j];
        const float fs = (float) s;
        const float lo = 6.103515625e-5f;
        float c = fs < INFINITY ? fs : INFINITY;
        c = c > lo ? c : lo;
        for (int64_t j = 0; j < k_eff; ++j) wn[j] = wn[j] / c;
    }
}

// One token: soft_max over n_exp logits, argsort DESC (full std::sort, as production's argsort; the top-k view is
// its first n_used entries), gather, sum_rows (sequential double), clamp, div.
static void fuse_router_token(const float * lg, float * pr, int32_t * sel, float * wn, int64_t n_exp, int64_t n_used,
                              float prune_tau = 0.0f, int prune_min_k = 0) {
    float mx = -INFINITY;
    for (int64_t i = 0; i < n_exp; ++i) mx = mx > lg[i] ? mx : lg[i];
    const double s0 = ggml_vec_soft_max_f32((int) n_exp, pr, lg, mx);
    const double inv = 1.0 / s0;
    const float v = (float) inv;
    for (int64_t i = 0; i < n_exp; ++i) pr[i] = pr[i] * v;

    int32_t idx[N_EXPERT];
    for (int64_t i = 0; i < n_exp; ++i) idx[i] = (int32_t) i;
    std::sort(idx, idx + n_exp, [pr](int32_t a, int32_t b) { return pr[a] > pr[b]; });

    float w[N_USED];
    for (int64_t j = 0; j < n_used; ++j) {
        sel[j] = idx[j];
        w[j] = pr[idx[j]];
    }
    double s = 0.0;
    for (int64_t j = 0; j < n_used; ++j) s += (double) w[j];
    const float fs = (float) s;

    const float lo = 6.103515625e-5f;
    float c = fs < INFINITY ? fs : INFINITY;
    c = c > lo ? c : lo;

    for (int64_t j = 0; j < n_used; ++j) wn[j] = w[j] / c;
    if (prune_tau > 0.0f) {
        fuse_router_prune_weights(sel, wn, n_used, prune_tau, prune_min_k);
    }
}

// Fast O(n_exp) top-k selection for prefill (nt >= 4): identical softmax + normalization as fuse_router_token,
// replacing full O(n_exp log n_exp) std::sort over all 256 experts with a single linear scan for the top n_used.
static void fuse_router_token_fast(const float * lg, float * pr, int32_t * sel, float * wn, int64_t n_exp, int64_t n_used,
                                   float prune_tau = 0.0f, int prune_min_k = 0) {
    float mx = -INFINITY;
    for (int64_t i = 0; i < n_exp; ++i) mx = mx > lg[i] ? mx : lg[i];
    const double s0 = ggml_vec_soft_max_f32((int) n_exp, pr, lg, mx);
    const float v = (float) (1.0 / s0);
    for (int64_t i = 0; i < n_exp; ++i) pr[i] = pr[i] * v;

    float top_p[N_USED];
    int32_t top_i[N_USED];
    int64_t filled = 0;
    for (int64_t i = 0; i < n_exp; ++i) {
        const float p = pr[i];
        if (filled < n_used) {
            int64_t pos = filled++;
            while (pos > 0 && p > top_p[pos - 1]) {
                top_p[pos] = top_p[pos - 1];
                top_i[pos] = top_i[pos - 1];
                --pos;
            }
            top_p[pos] = p;
            top_i[pos] = (int32_t) i;
        } else if (p > top_p[n_used - 1]) {
            int64_t pos = n_used - 1;
            while (pos > 0 && p > top_p[pos - 1]) {
                top_p[pos] = top_p[pos - 1];
                top_i[pos] = top_i[pos - 1];
                --pos;
            }
            top_p[pos] = p;
            top_i[pos] = (int32_t) i;
        }
    }

    double s = 0.0;
    for (int64_t j = 0; j < n_used; ++j) {
        sel[j] = top_i[j];
        s += (double) top_p[j];
    }
    const float fs = (float) s;
    const float lo = 6.103515625e-5f;
    float c = fs < INFINITY ? fs : INFINITY;
    c = c > lo ? c : lo;
    for (int64_t j = 0; j < n_used; ++j) wn[j] = top_p[j] / c;
    if (prune_tau > 0.0f) {
        fuse_router_prune_weights(sel, wn, n_used, prune_tau, prune_min_k);
    }
}

#if defined(__ARM_NEON)
// Legacy L1 K-blocked 4x4 dot-product F32 router kernel (kept for 9 <= nt < 16 or n_exp % 8 != 0,
// and as the BEFORE reference for 6x8 parity & microbenchmark verification).
static void fuse_router_gemm_4x4_f32_neon(
    const float * xp, const float * wp, float * logit,
    int64_t nt, int64_t embd, int64_t n_exp, int ith, int nth) {
    auto hred4 = [](float32x4_t a, float32x4_t b, float32x4_t c, float32x4_t d) -> float32x4_t {
        return vpaddq_f32(vpaddq_f32(a, b), vpaddq_f32(c, d));
    };
    int64_t r0 = 0, r1 = 0;
    fuse_split(n_exp, ith, nth, 4, r0, r1);
    constexpr int64_t KBLK = 256;
    for (int64_t t_blk = 0; t_blk < nt; t_blk += 32) {
        const int64_t t_end = (t_blk + 32 < nt) ? (t_blk + 32) : nt;
        for (int64_t k0 = 0; k0 < embd; k0 += KBLK) {
            const int64_t k1 = (k0 + KBLK < embd) ? (k0 + KBLK) : embd;
            const bool first_k = (k0 == 0);
            for (int64_t r = r0; r < r1; r += 4) {
                const float * wr0 = wp + (size_t) (r + 0) * (size_t) embd;
                const float * wr1 = wp + (size_t) (r + 1) * (size_t) embd;
                const float * wr2 = wp + (size_t) (r + 2) * (size_t) embd;
                const float * wr3 = wp + (size_t) (r + 3) * (size_t) embd;
                int64_t t = t_blk;
                for (; t + 4 <= t_end; t += 4) {
                    const float * xt0 = xp + (size_t) (t + 0) * (size_t) embd;
                    const float * xt1 = xp + (size_t) (t + 1) * (size_t) embd;
                    const float * xt2 = xp + (size_t) (t + 2) * (size_t) embd;
                    const float * xt3 = xp + (size_t) (t + 3) * (size_t) embd;
                    float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f), c02 = vdupq_n_f32(0.0f), c03 = vdupq_n_f32(0.0f);
                    float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f), c12 = vdupq_n_f32(0.0f), c13 = vdupq_n_f32(0.0f);
                    float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f), c22 = vdupq_n_f32(0.0f), c23 = vdupq_n_f32(0.0f);
                    float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f), c32 = vdupq_n_f32(0.0f), c33 = vdupq_n_f32(0.0f);
                    for (int64_t k = k0; k < k1; k += 4) {
                        const float32x4_t w0 = vld1q_f32(wr0 + k);
                        const float32x4_t w1 = vld1q_f32(wr1 + k);
                        const float32x4_t w2 = vld1q_f32(wr2 + k);
                        const float32x4_t w3 = vld1q_f32(wr3 + k);
                        const float32x4_t x0 = vld1q_f32(xt0 + k);
                        const float32x4_t x1 = vld1q_f32(xt1 + k);
                        const float32x4_t x2 = vld1q_f32(xt2 + k);
                        const float32x4_t x3 = vld1q_f32(xt3 + k);
                        c00 = vfmaq_f32(c00, w0, x0); c01 = vfmaq_f32(c01, w0, x1); c02 = vfmaq_f32(c02, w0, x2); c03 = vfmaq_f32(c03, w0, x3);
                        c10 = vfmaq_f32(c10, w1, x0); c11 = vfmaq_f32(c11, w1, x1); c12 = vfmaq_f32(c12, w1, x2); c13 = vfmaq_f32(c13, w1, x3);
                        c20 = vfmaq_f32(c20, w2, x0); c21 = vfmaq_f32(c21, w2, x1); c22 = vfmaq_f32(c22, w2, x2); c23 = vfmaq_f32(c23, w2, x3);
                        c30 = vfmaq_f32(c30, w3, x0); c31 = vfmaq_f32(c31, w3, x1); c32 = vfmaq_f32(c32, w3, x2); c33 = vfmaq_f32(c33, w3, x3);
                    }
                    float32x4_t v0 = hred4(c00, c10, c20, c30);
                    float32x4_t v1 = hred4(c01, c11, c21, c31);
                    float32x4_t v2 = hred4(c02, c12, c22, c32);
                    float32x4_t v3 = hred4(c03, c13, c23, c33);
                    float * l0 = logit + (t + 0) * n_exp + r;
                    float * l1 = logit + (t + 1) * n_exp + r;
                    float * l2 = logit + (t + 2) * n_exp + r;
                    float * l3 = logit + (t + 3) * n_exp + r;
                    if (first_k) {
                        vst1q_f32(l0, v0); vst1q_f32(l1, v1); vst1q_f32(l2, v2); vst1q_f32(l3, v3);
                    } else {
                        vst1q_f32(l0, vaddq_f32(vld1q_f32(l0), v0));
                        vst1q_f32(l1, vaddq_f32(vld1q_f32(l1), v1));
                        vst1q_f32(l2, vaddq_f32(vld1q_f32(l2), v2));
                        vst1q_f32(l3, vaddq_f32(vld1q_f32(l3), v3));
                    }
                }
                for (; t < t_end; ++t) {
                    const float * xt = xp + (size_t) t * (size_t) embd;
                    float32x4_t c0 = vdupq_n_f32(0.0f), c1 = vdupq_n_f32(0.0f), c2 = vdupq_n_f32(0.0f), c3 = vdupq_n_f32(0.0f);
                    for (int64_t k = k0; k < k1; k += 4) {
                        const float32x4_t x = vld1q_f32(xt + k);
                        c0 = vfmaq_f32(c0, vld1q_f32(wr0 + k), x);
                        c1 = vfmaq_f32(c1, vld1q_f32(wr1 + k), x);
                        c2 = vfmaq_f32(c2, vld1q_f32(wr2 + k), x);
                        c3 = vfmaq_f32(c3, vld1q_f32(wr3 + k), x);
                    }
                    float32x4_t vt = hred4(c0, c1, c2, c3);
                    float * lt = logit + t * n_exp + r;
                    if (first_k) vst1q_f32(lt, vt);
                    else vst1q_f32(lt, vaddq_f32(vld1q_f32(lt), vt));
                }
            }
        }
    }
}

// Wave 5A: 2D-tiled (t_tile, r_tile) outer-product exact FP32 NEON MoE router micro-kernel.
// - Primary 5x16 micro-kernel (n_exp % 16 == 0, Qwen4 N=256): 20 float32x4_t accumulators + 5 X + 4 W
//   = 29 <= 32 NEON registers (zero spills, >=16 accs saturating all 4 Oryon FMA pipes, 0 vpaddq_f32).
// - Fallback 8x8 micro-kernel (n_exp % 8 == 0): 16 float32x4_t accumulators + 8 X + 2 W = 26 regs.
// - L1-resident transposed W panel amortized over T_TILE tokens.
// - Dynamic atomic 2D tile work-stealing via `work_next` across all 8-12 Oryon cores (<2% tail).
static void fuse_router_gemm_6x8_f32_neon(
    const float * xp, const float * wp, float * logit,
    int64_t nt, int64_t embd, int64_t n_exp, std::atomic<int64_t> & work_next) {
    constexpr int64_t KBLK = 256;
    if ((n_exp % 16) == 0) {
        const int64_t T_TILE = (nt >= 256) ? 160 : ((nt >= 80) ? 40 : 20);
        const int64_t n_t_tiles = (nt + T_TILE - 1) / T_TILE;
        const int64_t n_r_tiles = n_exp / 16;
        const int64_t total_tiles = n_t_tiles * n_r_tiles;
        alignas(64) float wp_blk[KBLK * 16];

        for (;;) {
            const int64_t tile = work_next.fetch_add(1, std::memory_order_relaxed);
            if (tile >= total_tiles) break;
            const int64_t t_blk = (tile / n_r_tiles) * T_TILE;
            const int64_t t_end = (t_blk + T_TILE < nt) ? (t_blk + T_TILE) : nt;
            const int64_t r     = (tile % n_r_tiles) * 16;

            for (int64_t k0 = 0; k0 < embd; k0 += KBLK) {
                const int64_t k1 = (k0 + KBLK < embd) ? (k0 + KBLK) : embd;
                const int64_t klen = k1 - k0;
                const bool first_k = (k0 == 0);

                // Pack 16 rows x klen of W into L1-resident [klen, 16] panel via 4x4 NEON transposes.
                for (int g = 0; g < 4; ++g) {
                    const float * wr0 = wp + (size_t) (r + g * 4 + 0) * (size_t) embd + k0;
                    const float * wr1 = wp + (size_t) (r + g * 4 + 1) * (size_t) embd + k0;
                    const float * wr2 = wp + (size_t) (r + g * 4 + 2) * (size_t) embd + k0;
                    const float * wr3 = wp + (size_t) (r + g * 4 + 3) * (size_t) embd + k0;
                    for (int64_t k = 0; k < klen; k += 4) {
                        const float32x4_t a0 = vld1q_f32(wr0 + k), a1 = vld1q_f32(wr1 + k);
                        const float32x4_t a2 = vld1q_f32(wr2 + k), a3 = vld1q_f32(wr3 + k);
                        const float32x4_t t0 = vtrn1q_f32(a0, a1), t1 = vtrn2q_f32(a0, a1);
                        const float32x4_t t2 = vtrn1q_f32(a2, a3), t3 = vtrn2q_f32(a2, a3);
                        vst1q_f32(wp_blk + (k + 0) * 16 + g * 4, vcombine_f32(vget_low_f32(t0),  vget_low_f32(t2)));
                        vst1q_f32(wp_blk + (k + 1) * 16 + g * 4, vcombine_f32(vget_low_f32(t1),  vget_low_f32(t3)));
                        vst1q_f32(wp_blk + (k + 2) * 16 + g * 4, vcombine_f32(vget_high_f32(t0), vget_high_f32(t2)));
                        vst1q_f32(wp_blk + (k + 3) * 16 + g * 4, vcombine_f32(vget_high_f32(t1), vget_high_f32(t3)));
                    }
                }

                int64_t t = t_blk;
                for (; t + 5 <= t_end; t += 5) {
                    const float * xt0 = xp + (size_t) (t + 0) * (size_t) embd + k0;
                    const float * xt1 = xp + (size_t) (t + 1) * (size_t) embd + k0;
                    const float * xt2 = xp + (size_t) (t + 2) * (size_t) embd + k0;
                    const float * xt3 = xp + (size_t) (t + 3) * (size_t) embd + k0;
                    const float * xt4 = xp + (size_t) (t + 4) * (size_t) embd + k0;
                    float * l0 = logit + (size_t) (t + 0) * (size_t) n_exp + r;
                    float * l1 = logit + (size_t) (t + 1) * (size_t) n_exp + r;
                    float * l2 = logit + (size_t) (t + 2) * (size_t) n_exp + r;
                    float * l3 = logit + (size_t) (t + 3) * (size_t) n_exp + r;
                    float * l4 = logit + (size_t) (t + 4) * (size_t) n_exp + r;

                    float32x4_t c00, c01, c02, c03;
                    float32x4_t c10, c11, c12, c13;
                    float32x4_t c20, c21, c22, c23;
                    float32x4_t c30, c31, c32, c33;
                    float32x4_t c40, c41, c42, c43;
                    if (first_k) {
                        const float32x4_t z = vdupq_n_f32(0.0f);
                        c00 = z; c01 = z; c02 = z; c03 = z;
                        c10 = z; c11 = z; c12 = z; c13 = z;
                        c20 = z; c21 = z; c22 = z; c23 = z;
                        c30 = z; c31 = z; c32 = z; c33 = z;
                        c40 = z; c41 = z; c42 = z; c43 = z;
                    } else {
                        c00 = vld1q_f32(l0 + 0); c01 = vld1q_f32(l0 + 4); c02 = vld1q_f32(l0 + 8); c03 = vld1q_f32(l0 + 12);
                        c10 = vld1q_f32(l1 + 0); c11 = vld1q_f32(l1 + 4); c12 = vld1q_f32(l1 + 8); c13 = vld1q_f32(l1 + 12);
                        c20 = vld1q_f32(l2 + 0); c21 = vld1q_f32(l2 + 4); c22 = vld1q_f32(l2 + 8); c23 = vld1q_f32(l2 + 12);
                        c30 = vld1q_f32(l3 + 0); c31 = vld1q_f32(l3 + 4); c32 = vld1q_f32(l3 + 8); c33 = vld1q_f32(l3 + 12);
                        c40 = vld1q_f32(l4 + 0); c41 = vld1q_f32(l4 + 4); c42 = vld1q_f32(l4 + 8); c43 = vld1q_f32(l4 + 12);
                    }

                    const float * wptr = wp_blk;
                    for (int64_t k = 0; k < klen; k += 4, wptr += 64) {
                        const float32x4_t x0 = vld1q_f32(xt0 + k);
                        const float32x4_t x1 = vld1q_f32(xt1 + k);
                        const float32x4_t x2 = vld1q_f32(xt2 + k);
                        const float32x4_t x3 = vld1q_f32(xt3 + k);
                        const float32x4_t x4 = vld1q_f32(xt4 + k);

                        #define FG_RTR_5X16_STEP(L, OFF) do { \
                            const float32x4_t w0 = vld1q_f32(wptr + (OFF) +  0); \
                            const float32x4_t w1 = vld1q_f32(wptr + (OFF) +  4); \
                            const float32x4_t w2 = vld1q_f32(wptr + (OFF) +  8); \
                            const float32x4_t w3 = vld1q_f32(wptr + (OFF) + 12); \
                            c00 = vfmaq_laneq_f32(c00, w0, x0, L); c01 = vfmaq_laneq_f32(c01, w1, x0, L); \
                            c02 = vfmaq_laneq_f32(c02, w2, x0, L); c03 = vfmaq_laneq_f32(c03, w3, x0, L); \
                            c10 = vfmaq_laneq_f32(c10, w0, x1, L); c11 = vfmaq_laneq_f32(c11, w1, x1, L); \
                            c12 = vfmaq_laneq_f32(c12, w2, x1, L); c13 = vfmaq_laneq_f32(c13, w3, x1, L); \
                            c20 = vfmaq_laneq_f32(c20, w0, x2, L); c21 = vfmaq_laneq_f32(c21, w1, x2, L); \
                            c22 = vfmaq_laneq_f32(c22, w2, x2, L); c23 = vfmaq_laneq_f32(c23, w3, x2, L); \
                            c30 = vfmaq_laneq_f32(c30, w0, x3, L); c31 = vfmaq_laneq_f32(c31, w1, x3, L); \
                            c32 = vfmaq_laneq_f32(c32, w2, x3, L); c33 = vfmaq_laneq_f32(c33, w3, x3, L); \
                            c40 = vfmaq_laneq_f32(c40, w0, x4, L); c41 = vfmaq_laneq_f32(c41, w1, x4, L); \
                            c42 = vfmaq_laneq_f32(c42, w2, x4, L); c43 = vfmaq_laneq_f32(c43, w3, x4, L); \
                        } while (0)
                        FG_RTR_5X16_STEP(0,  0);
                        FG_RTR_5X16_STEP(1, 16);
                        FG_RTR_5X16_STEP(2, 32);
                        FG_RTR_5X16_STEP(3, 48);
                        #undef FG_RTR_5X16_STEP
                    }

                    vst1q_f32(l0 + 0, c00); vst1q_f32(l0 + 4, c01); vst1q_f32(l0 + 8, c02); vst1q_f32(l0 + 12, c03);
                    vst1q_f32(l1 + 0, c10); vst1q_f32(l1 + 4, c11); vst1q_f32(l1 + 8, c12); vst1q_f32(l1 + 12, c13);
                    vst1q_f32(l2 + 0, c20); vst1q_f32(l2 + 4, c21); vst1q_f32(l2 + 8, c22); vst1q_f32(l2 + 12, c23);
                    vst1q_f32(l3 + 0, c30); vst1q_f32(l3 + 4, c31); vst1q_f32(l3 + 8, c32); vst1q_f32(l3 + 12, c33);
                    vst1q_f32(l4 + 0, c40); vst1q_f32(l4 + 4, c41); vst1q_f32(l4 + 8, c42); vst1q_f32(l4 + 12, c43);
                }
                for (; t < t_end; ++t) {
                    const float * xt = xp + (size_t) t * (size_t) embd + k0;
                    float * lt = logit + (size_t) t * (size_t) n_exp + r;
                    float32x4_t c0 = first_k ? vdupq_n_f32(0.0f) : vld1q_f32(lt +  0);
                    float32x4_t c1 = first_k ? vdupq_n_f32(0.0f) : vld1q_f32(lt +  4);
                    float32x4_t c2 = first_k ? vdupq_n_f32(0.0f) : vld1q_f32(lt +  8);
                    float32x4_t c3 = first_k ? vdupq_n_f32(0.0f) : vld1q_f32(lt + 12);
                    const float * wptr = wp_blk;
                    for (int64_t k = 0; k < klen; k += 4, wptr += 64) {
                        const float32x4_t xv = vld1q_f32(xt + k);
                        #define FG_RTR_1X16_STEP(L, OFF) do { \
                            c0 = vfmaq_laneq_f32(c0, vld1q_f32(wptr + (OFF) +  0), xv, L); \
                            c1 = vfmaq_laneq_f32(c1, vld1q_f32(wptr + (OFF) +  4), xv, L); \
                            c2 = vfmaq_laneq_f32(c2, vld1q_f32(wptr + (OFF) +  8), xv, L); \
                            c3 = vfmaq_laneq_f32(c3, vld1q_f32(wptr + (OFF) + 12), xv, L); \
                        } while (0)
                        FG_RTR_1X16_STEP(0,  0);
                        FG_RTR_1X16_STEP(1, 16);
                        FG_RTR_1X16_STEP(2, 32);
                        FG_RTR_1X16_STEP(3, 48);
                        #undef FG_RTR_1X16_STEP
                    }
                    vst1q_f32(lt +  0, c0); vst1q_f32(lt +  4, c1);
                    vst1q_f32(lt +  8, c2); vst1q_f32(lt + 12, c3);
                }
            }
        }
        return;
    }

    // Fallback for n_exp % 8 == 0 && n_exp % 16 != 0: 8x8 outer-product (16 accumulators, 26 NEON regs).
    const int64_t T_TILE = (nt >= 256) ? 192 : ((nt >= 96) ? 64 : 24);
    const int64_t n_t_tiles = (nt + T_TILE - 1) / T_TILE;
    const int64_t n_r_tiles = n_exp / 8;
    const int64_t total_tiles = n_t_tiles * n_r_tiles;
    alignas(64) float wp_blk[KBLK * 8];

    for (;;) {
        const int64_t tile = work_next.fetch_add(1, std::memory_order_relaxed);
        if (tile >= total_tiles) break;
        const int64_t t_blk = (tile / n_r_tiles) * T_TILE;
        const int64_t t_end = (t_blk + T_TILE < nt) ? (t_blk + T_TILE) : nt;
        const int64_t r     = (tile % n_r_tiles) * 8;

        for (int64_t k0 = 0; k0 < embd; k0 += KBLK) {
            const int64_t k1 = (k0 + KBLK < embd) ? (k0 + KBLK) : embd;
            const int64_t klen = k1 - k0;
            const bool first_k = (k0 == 0);

            const float * wr0 = wp + (size_t) (r + 0) * (size_t) embd + k0;
            const float * wr1 = wp + (size_t) (r + 1) * (size_t) embd + k0;
            const float * wr2 = wp + (size_t) (r + 2) * (size_t) embd + k0;
            const float * wr3 = wp + (size_t) (r + 3) * (size_t) embd + k0;
            const float * wr4 = wp + (size_t) (r + 4) * (size_t) embd + k0;
            const float * wr5 = wp + (size_t) (r + 5) * (size_t) embd + k0;
            const float * wr6 = wp + (size_t) (r + 6) * (size_t) embd + k0;
            const float * wr7 = wp + (size_t) (r + 7) * (size_t) embd + k0;
            for (int64_t k = 0; k < klen; k += 4) {
                const float32x4_t a0 = vld1q_f32(wr0 + k), a1 = vld1q_f32(wr1 + k);
                const float32x4_t a2 = vld1q_f32(wr2 + k), a3 = vld1q_f32(wr3 + k);
                const float32x4_t t0 = vtrn1q_f32(a0, a1), t1 = vtrn2q_f32(a0, a1);
                const float32x4_t t2 = vtrn1q_f32(a2, a3), t3 = vtrn2q_f32(a2, a3);
                vst1q_f32(wp_blk + (k + 0) * 8 + 0, vcombine_f32(vget_low_f32(t0),  vget_low_f32(t2)));
                vst1q_f32(wp_blk + (k + 1) * 8 + 0, vcombine_f32(vget_low_f32(t1),  vget_low_f32(t3)));
                vst1q_f32(wp_blk + (k + 2) * 8 + 0, vcombine_f32(vget_high_f32(t0), vget_high_f32(t2)));
                vst1q_f32(wp_blk + (k + 3) * 8 + 0, vcombine_f32(vget_high_f32(t1), vget_high_f32(t3)));

                const float32x4_t b0 = vld1q_f32(wr4 + k), b1 = vld1q_f32(wr5 + k);
                const float32x4_t b2 = vld1q_f32(wr6 + k), b3 = vld1q_f32(wr7 + k);
                const float32x4_t u0 = vtrn1q_f32(b0, b1), u1 = vtrn2q_f32(b0, b1);
                const float32x4_t u2 = vtrn1q_f32(b2, b3), u3 = vtrn2q_f32(b2, b3);
                vst1q_f32(wp_blk + (k + 0) * 8 + 4, vcombine_f32(vget_low_f32(u0),  vget_low_f32(u2)));
                vst1q_f32(wp_blk + (k + 1) * 8 + 4, vcombine_f32(vget_low_f32(u1),  vget_low_f32(u3)));
                vst1q_f32(wp_blk + (k + 2) * 8 + 4, vcombine_f32(vget_high_f32(u0), vget_high_f32(u2)));
                vst1q_f32(wp_blk + (k + 3) * 8 + 4, vcombine_f32(vget_high_f32(u1), vget_high_f32(u3)));
            }

            int64_t t = t_blk;
            for (; t + 8 <= t_end; t += 8) {
                const float * xt0 = xp + (size_t) (t + 0) * (size_t) embd + k0;
                const float * xt1 = xp + (size_t) (t + 1) * (size_t) embd + k0;
                const float * xt2 = xp + (size_t) (t + 2) * (size_t) embd + k0;
                const float * xt3 = xp + (size_t) (t + 3) * (size_t) embd + k0;
                const float * xt4 = xp + (size_t) (t + 4) * (size_t) embd + k0;
                const float * xt5 = xp + (size_t) (t + 5) * (size_t) embd + k0;
                const float * xt6 = xp + (size_t) (t + 6) * (size_t) embd + k0;
                const float * xt7 = xp + (size_t) (t + 7) * (size_t) embd + k0;
                float * l0 = logit + (size_t) (t + 0) * (size_t) n_exp + r;
                float * l1 = logit + (size_t) (t + 1) * (size_t) n_exp + r;
                float * l2 = logit + (size_t) (t + 2) * (size_t) n_exp + r;
                float * l3 = logit + (size_t) (t + 3) * (size_t) n_exp + r;
                float * l4 = logit + (size_t) (t + 4) * (size_t) n_exp + r;
                float * l5 = logit + (size_t) (t + 5) * (size_t) n_exp + r;
                float * l6 = logit + (size_t) (t + 6) * (size_t) n_exp + r;
                float * l7 = logit + (size_t) (t + 7) * (size_t) n_exp + r;

                float32x4_t c0a, c0b, c1a, c1b, c2a, c2b, c3a, c3b;
                float32x4_t c4a, c4b, c5a, c5b, c6a, c6b, c7a, c7b;
                if (first_k) {
                    const float32x4_t z = vdupq_n_f32(0.0f);
                    c0a = z; c0b = z; c1a = z; c1b = z; c2a = z; c2b = z; c3a = z; c3b = z;
                    c4a = z; c4b = z; c5a = z; c5b = z; c6a = z; c6b = z; c7a = z; c7b = z;
                } else {
                    c0a = vld1q_f32(l0 + 0); c0b = vld1q_f32(l0 + 4); c1a = vld1q_f32(l1 + 0); c1b = vld1q_f32(l1 + 4);
                    c2a = vld1q_f32(l2 + 0); c2b = vld1q_f32(l2 + 4); c3a = vld1q_f32(l3 + 0); c3b = vld1q_f32(l3 + 4);
                    c4a = vld1q_f32(l4 + 0); c4b = vld1q_f32(l4 + 4); c5a = vld1q_f32(l5 + 0); c5b = vld1q_f32(l5 + 4);
                    c6a = vld1q_f32(l6 + 0); c6b = vld1q_f32(l6 + 4); c7a = vld1q_f32(l7 + 0); c7b = vld1q_f32(l7 + 4);
                }

                const float * wptr = wp_blk;
                for (int64_t k = 0; k < klen; k += 4, wptr += 32) {
                    const float32x4_t x0 = vld1q_f32(xt0 + k), x1 = vld1q_f32(xt1 + k);
                    const float32x4_t x2 = vld1q_f32(xt2 + k), x3 = vld1q_f32(xt3 + k);
                    const float32x4_t x4 = vld1q_f32(xt4 + k), x5 = vld1q_f32(xt5 + k);
                    const float32x4_t x6 = vld1q_f32(xt6 + k), x7 = vld1q_f32(xt7 + k);
                    #define FG_RTR_8X8_STEP(L, OFF) do { \
                        const float32x4_t wa = vld1q_f32(wptr + (OFF) + 0); \
                        const float32x4_t wb = vld1q_f32(wptr + (OFF) + 4); \
                        c0a = vfmaq_laneq_f32(c0a, wa, x0, L); c0b = vfmaq_laneq_f32(c0b, wb, x0, L); \
                        c1a = vfmaq_laneq_f32(c1a, wa, x1, L); c1b = vfmaq_laneq_f32(c1b, wb, x1, L); \
                        c2a = vfmaq_laneq_f32(c2a, wa, x2, L); c2b = vfmaq_laneq_f32(c2b, wb, x2, L); \
                        c3a = vfmaq_laneq_f32(c3a, wa, x3, L); c3b = vfmaq_laneq_f32(c3b, wb, x3, L); \
                        c4a = vfmaq_laneq_f32(c4a, wa, x4, L); c4b = vfmaq_laneq_f32(c4b, wb, x4, L); \
                        c5a = vfmaq_laneq_f32(c5a, wa, x5, L); c5b = vfmaq_laneq_f32(c5b, wb, x5, L); \
                        c6a = vfmaq_laneq_f32(c6a, wa, x6, L); c6b = vfmaq_laneq_f32(c6b, wb, x6, L); \
                        c7a = vfmaq_laneq_f32(c7a, wa, x7, L); c7b = vfmaq_laneq_f32(c7b, wb, x7, L); \
                    } while (0)
                    FG_RTR_8X8_STEP(0,  0);
                    FG_RTR_8X8_STEP(1,  8);
                    FG_RTR_8X8_STEP(2, 16);
                    FG_RTR_8X8_STEP(3, 24);
                    #undef FG_RTR_8X8_STEP
                }

                vst1q_f32(l0 + 0, c0a); vst1q_f32(l0 + 4, c0b); vst1q_f32(l1 + 0, c1a); vst1q_f32(l1 + 4, c1b);
                vst1q_f32(l2 + 0, c2a); vst1q_f32(l2 + 4, c2b); vst1q_f32(l3 + 0, c3a); vst1q_f32(l3 + 4, c3b);
                vst1q_f32(l4 + 0, c4a); vst1q_f32(l4 + 4, c4b); vst1q_f32(l5 + 0, c5a); vst1q_f32(l5 + 4, c5b);
                vst1q_f32(l6 + 0, c6a); vst1q_f32(l6 + 4, c6b); vst1q_f32(l7 + 0, c7a); vst1q_f32(l7 + 4, c7b);
            }
            for (; t < t_end; ++t) {
                const float * xt = xp + (size_t) t * (size_t) embd + k0;
                float * lt = logit + (size_t) t * (size_t) n_exp + r;
                float32x4_t ca = first_k ? vdupq_n_f32(0.0f) : vld1q_f32(lt + 0);
                float32x4_t cb = first_k ? vdupq_n_f32(0.0f) : vld1q_f32(lt + 4);
                const float * wptr = wp_blk;
                for (int64_t k = 0; k < klen; k += 4, wptr += 32) {
                    const float32x4_t xv = vld1q_f32(xt + k);
                    ca = vfmaq_laneq_f32(ca, vld1q_f32(wptr +  0), xv, 0); cb = vfmaq_laneq_f32(cb, vld1q_f32(wptr +  4), xv, 0);
                    ca = vfmaq_laneq_f32(ca, vld1q_f32(wptr +  8), xv, 1); cb = vfmaq_laneq_f32(cb, vld1q_f32(wptr + 12), xv, 1);
                    ca = vfmaq_laneq_f32(ca, vld1q_f32(wptr + 16), xv, 2); cb = vfmaq_laneq_f32(cb, vld1q_f32(wptr + 20), xv, 2);
                    ca = vfmaq_laneq_f32(ca, vld1q_f32(wptr + 24), xv, 3); cb = vfmaq_laneq_f32(cb, vld1q_f32(wptr + 28), xv, 3);
                }
                vst1q_f32(lt + 0, ca);
                vst1q_f32(lt + 4, cb);
            }
        }
    }
}
#endif

// T=1 only. Append gate, up and scalar to the router node so its existing
// publication barrier covers all three. P6 explicitly retains this node.
static void router_shared_rows(ggml_tensor *dst, int ith, int nth, float *g) {
    const auto *cur = dst->src[0], *wg = dst->src[2], *wu = dst->src[3], *sg = dst->src[4];
    const int64_t f = wg->ne[1], k = cur->ne[0];
    alignas(64) char q[4096];
    const size_t stride = ggml_row_size(GGML_TYPE_Q8_K, k);
    const char *x = static_cast<const char *>(cur->data);
    fuse_quant_rows(GGML_TYPE_Q8_K, x, cur->nb[1], 1, k, q, stride, 0, 1,
                    fg_is_repacked(wg) || fg_is_repacked(wu));
    int64_t a, b;
    const auto align = [](const ggml_tensor *w) { return fg_is_repacked(w) ? repack_nr_group(w->type) : 1; };
    fuse_split(f, ith, nth, std::max(align(wg), align(wu)), a, b);
    fuse_matvec_rows(wg, q, stride, 1, g, f, a, b);
    fuse_matvec_rows(wu, q, stride, 1, g + f, f, a, b);
    if (ith == 0) fuse_matvec_rows(sg, x, cur->nb[1], 1, g + 2*f, 1, 0, 1);
}

// dst: F32 custom node. dst->src = {cur [embd, nt], w_gate_inp}. ud = FuseBarrier *.
void fuse_router_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    FuseBarrier * bar = (FuseBarrier *) ud;
    const ggml_tensor * cur = dst->src[0];
    const ggml_tensor * w = dst->src[1];
    const int64_t embd = cur->ne[0];
    const int64_t nt_full = cur->ne[1];
    const int64_t nt = (bar && bar->active_lanes)
        ? std::min<int64_t>(nt_full, std::max<int64_t>(1, bar->active_lanes->load(std::memory_order_relaxed)))
        : nt_full;
    const int64_t n_exp = w->ne[1];
    const int64_t n_used = bar->param > 0 ? bar->param : N_USED;
    const ggml_type vdt = ggml_get_type_traits_cpu(w->type)->vec_dot_type;
    const FuseRouterLayout L = fuse_router_layout(nt_full, vdt, embd, n_exp, n_used);
    char * base = (char *) dst->data;
    int32_t * ids = (int32_t *) base;
    float * wout = (float *) (base + L.o_w);
    float * logit = (float *) (base + L.o_logit);
    float * prob = (float *) (base + L.o_prob);
    char * q = base + L.o_q;
    const size_t qs = ggml_row_size(vdt, embd);

    // Lever B: Layer-adaptive + batch-aware MoE expert pruning ONLY for actual decode (`vmode==0, nt==1`)
    // or speculative verification (`vmode==1, nt <= FG_GRAPH_SLOTS`, e.g. Burst-24) on contexts wired
    // with streaming routed experts (`bar->tap_ctx != nullptr && allow_fast_decode`, NEVER prompt prefill
    // of any width and NEVER `repack_moe_op` MTP blk.40!). Edge layers stay at full k=8 (0 pruning).
    float prune_tau = 0.0f;
    float prune_tau_solo = 0.0f;
    int prune_min_k = 0;
    const fg_ctx * adaptive = nullptr;
    if (nt_full <= FG_GRAPH_SLOTS && bar && bar->tap_ctx && ((const fg_ctx *) bar->tap_ctx)->allow_fast_decode) {
        const fg_ctx * pctx = (const fg_ctx *) bar->tap_ctx;
        const int il = bar->layer_idx;
        const int n_layers = (pctx->m && pctx->m->shape.layers > 0) ? (int) pctx->m->shape.layers : (int) N_LAYER;
        const bool is_edge = (il >= 0) &&
            ((pctx->moe_prune_edge_first > 0 && il < pctx->moe_prune_edge_first) ||
             (pctx->moe_prune_edge_last > 0 && il >= n_layers - pctx->moe_prune_edge_last));
        // Replace both threshold passes, including at the protected edges.
        if (pctx->union_budget && pctx->union_run && n_exp == 256 && n_used == 8 && nt_full <= 16) {
            if (!is_edge && il >= 4 && il < n_layers - 4 && nt * n_used > pctx->union_budget)
                adaptive = pctx;
        } else if (!is_edge) {
            prune_tau = pctx->moe_prune_tau;
            prune_tau_solo = pctx->moe_prune_tau_solo;
            prune_min_k = pctx->moe_prune_min_k;
        }
    }

    // No new barrier. The worker owning a top-k row also trims it before
    // the expert callback builds buckets. Count all eligible rows, including k=8.
    auto route_rows = [&]() {
        auto * owner = static_cast<fg_ctx *>(bar->tap_ctx);
        const auto * pm = owner ? &owner->prefill_mass : nullptr;
        const bool mass = nt_full > FG_GRAPH_SLOTS && nt_full >= 256 && pm &&
            pm->mass_threshold > 0.0f && pm->prompt_len >= 4096 && n_used == pm->max_k &&
            owner->m && bar->layer_idx >= pm->edge_first &&
            bar->layer_idx < (int64_t) owner->m->shape.layers - pm->edge_last &&
            bar->tap_tok_off >= 0 && bar->tap_tok_off <= pm->prompt_len - pm->chunk_pos0 - nt_full;
        uint64_t rows = 0, kept = 0;
        for (int64_t t = ith; t < nt; t += nth) {
            int32_t * ids_t = ids + t * n_used;
            float * wn_t = wout + t * n_used;
            fuse_router_token_fast(logit + t * n_exp, prob + t * n_exp, ids_t, wn_t,
                                   n_exp, n_used, prune_tau, prune_min_k);
            if (!mass) continue;
            const int64_t gpos = pm->chunk_pos0 + bar->tap_tok_off + t;
            if (gpos < pm->sink_tokens || gpos >= pm->prompt_len - pm->tail_tokens) continue;
            double cum = 0.0;
            int k = 0;
            do {
                cum += wn_t[k++];
            } while (k < pm->min_k || (cum < pm->mass_threshold && k < pm->max_k));
            if (!(cum > 0.0) || !std::isfinite(cum)) continue;
            for (int j = k; j < n_used; ++j) {
                ids_t[j] = -1;
                wn_t[j] = 0.0f;
            }
            for (int j = 0; j < k; ++j) wn_t[j] = (float) (wn_t[j] / cum);
            ++rows;
            kept += k;
        }
        if (rows) {
            owner->mass_rows.fetch_add(rows, std::memory_order_relaxed);
            owner->mass_kept.fetch_add(kept, std::memory_order_relaxed);
        }
    };

    auto apply_batch_singleton_prune = [&]() {
        if (adaptive) {
            bar->wait(ith, nth);
            if (ith == 0 && adaptive->union_run(ids, wout, (int)nt, bar->layer_idx, adaptive->union_budget))
                adaptive->union_used = true;
            return;
        }
        if (nt < 2 || nt > 16 || prune_min_k >= n_used || !(prune_tau_solo > 0.0f)) return;
        bar->wait(ith, nth);
        if (ith != 0) return;
        uint8_t freq[N_EXPERT];
        std::memset(freq, 0, (size_t) n_exp);
        for (int64_t t = 0; t < nt; ++t) {
            const int32_t * sel_t = ids + t * n_used;
            for (int64_t j = 0; j < n_used; ++j) {
                const int32_t e = sel_t[j];
                if (e >= 0 && e < n_exp && freq[e] < 255) freq[e]++;
            }
        }
        const int64_t k_floor = (prune_min_k > 0) ? std::min<int64_t>(prune_min_k, n_used) : 3;
        for (int64_t t = 0; t < nt; ++t) {
            int32_t * sel_t = ids + t * n_used;
            float   * wn_t  = wout + t * n_used;
            int64_t active = 0;
            for (int64_t j = 0; j < n_used; ++j) {
                if (sel_t[j] >= 0) ++active;
            }
            if (active <= k_floor) continue;
            bool changed = false;
            // Keep slot 0 active (top-1 expert); keep shared experts (freq >= 2 -> 0 MB extra DRAM);
            // prune singleton tail experts (freq == 1 && wn < prune_tau_solo) down to k_floor.
            for (int64_t j = n_used - 1; j >= 1 && active > k_floor; --j) {
                const int32_t e = sel_t[j];
                if (e < 0) continue;
                if (freq[e] == 1 && wn_t[j] < prune_tau_solo) {
                    sel_t[j] = -1;
                    wn_t[j] = 0.0f;
                    --active;
                    changed = true;
                }
            }
            if (changed) {
                double s = 0.0;
                for (int64_t j = 0; j < n_used; ++j) {
                    if (sel_t[j] >= 0) s += (double) wn_t[j];
                }
                const float fs = (float) s;
                const float lo = 6.103515625e-5f;
                float c = fs < INFINITY ? fs : INFINITY;
                c = c > lo ? c : lo;
                for (int64_t j = 0; j < n_used; ++j) {
                    if (sel_t[j] >= 0) wn_t[j] = wn_t[j] / c;
                }
            }
        }
    };

    if (dst->src[2]) router_shared_rows(dst, ith, nth, reinterpret_cast<float *>(base + L.total));

    // S0 + S1: 2D-tiled 6x8 outer-product exact FP32 NEON SGEMM when weights are F32 and nt > FG_GRAPH_SLOTS (prefill),
    // with 4x4 fallback when n_exp % 8 != 0.
    // Decode/verify widths nt = 1..FG_GRAPH_SLOTS stay on the exact vec_dot path for 0-ULP bit-identical parity with T=1.
#if defined(__ARM_NEON)
    if (w->type == GGML_TYPE_F32 && nt > FG_GRAPH_SLOTS && (embd % 4) == 0 && (n_exp % 4) == 0 &&
        ggml_is_contiguous(cur) && ggml_is_contiguous(w)) {
        const float * xp = (const float *) cur->data;
        const float * wp = (const float *) w->data;
        if (nt >= 16 && (n_exp % 8) == 0) {
            fuse_router_gemm_6x8_f32_neon(xp, wp, logit, nt, embd, n_exp, bar->work_next);
        } else {
            fuse_router_gemm_4x4_f32_neon(xp, wp, logit, nt, embd, n_exp, ith, nth);
        }
        bar->wait(ith, nth);
        if (ith == 0) bar->work_next.store(0, std::memory_order_relaxed);
        route_rows();
        apply_batch_singleton_prune();
        return;
    }
#endif

#if defined(__APPLE__) && defined(__aarch64__)
    // The graph owner selects one backend for the whole projection.
    // Each worker owns complete 16-expert panels across all tokens.
    const fg_ctx *ctx = bar ? static_cast<const fg_ctx *>(bar->tap_ctx) : nullptr;
    if (ctx && ctx->m && bar->layer_idx >= 0 && bar->layer_idx < N_LAYER &&
        ctx->m->layers[bar->layer_idx].ffn_gate_inp == w && ctx->m->ordered[bar->layer_idx] &&
        nt >= 1 && nt <= 25 && embd == 2048 && n_exp == 256 &&
        cur->type == GGML_TYPE_F32 && ggml_is_contiguous(cur)) {
        if (ith == 0) {
            bar->router_route = oxe_silicon_begin(static_cast<uint32_t>(nt));
            bar->router_failed.store(false, std::memory_order_relaxed);
        }
        bar->wait(ith, nth);
        const auto route = bar->router_route;
        int64_t lo, hi;
        fuse_split(n_exp, ith, nth, 16, lo, hi);
        if (lo < hi) {
            const bool projected = route != 2 && oxe_router_run(ctx->m->ordered[bar->layer_idx].get(),
                static_cast<const float *>(cur->data), logit, nt, lo, hi);
            if (!projected) {
                if (route == 1) bar->router_failed.store(true, std::memory_order_relaxed);
                fuse_matvec_rows(w, (const char *)cur->data, cur->nb[1], nt, logit, n_exp, lo, hi);
            }
        }
        bar->wait(ith, nth);
        if (ith == 0 && route) oxe_silicon_end(!bar->router_failed.load(std::memory_order_relaxed));
        route_rows();
        apply_batch_singleton_prune();
        return;
    }
#endif
    // S0: quantise the input (when vdt == F32, read cur->data directly to skip memcpy + 40 barriers/step)
    const char * q_in = (const char *) cur->data;
    size_t q_stride = cur->nb[1];
    if (vdt != GGML_TYPE_F32) {
        fuse_quant_rows(vdt, (const char *) cur->data, cur->nb[1], nt, embd, q, qs, ith, nth);
        bar->wait(ith, nth);
        q_in = q;
        q_stride = qs;
    }

    // S1: logits rows (n_exp) split over threads
    int64_t r0 = 0, r1 = 0;
    const int64_t align = fg_is_repacked(w) ? repack_nr_group(w->type) : 1;
    fuse_split(n_exp, ith, nth, align, r0, r1);
    if (bar->packed_router && nt_full == 1 && embd == 2048 && n_exp == 256 && vdt == GGML_TYPE_F32)
        fg_router_rows(bar->packed_router, static_cast<const float *>(cur->data), logit, r0, r1);
    else
        fuse_matvec_rows(w, q_in, q_stride, nt, logit, n_exp, r0, r1);
    bar->wait(ith, nth);

    // S2: one token per thread (O(n_exp) top-k scan, identical softmax + normalization to fuse_router_token)
    route_rows();
    apply_batch_singleton_prune();
}

// Views of the router output (caller side). nt = number of tokens.
ggml_tensor * fuse_router_selected(ggml_context * ctx, ggml_tensor * node, int64_t nt, int64_t n_used = N_USED) {
    ggml_tensor * v = ggml_view_2d(ctx, node, n_used, nt, (size_t) n_used * sizeof(int32_t), 0);
    v->type = GGML_TYPE_I32; // same 4-byte element as the F32 node
    return v;
}

ggml_tensor * fuse_router_weights(ggml_context * ctx, ggml_tensor * node, int64_t nt, int64_t n_used = N_USED) {
    return ggml_view_3d(ctx, node, 1, n_used, nt, sizeof(float), (size_t) n_used * sizeof(float),
                        (size_t) nt * (size_t) n_used * sizeof(float));
}

// Returns the custom node, or nullptr when the shapes or types are not covered (caller keeps the ggml nodes).
ggml_tensor * fuse_build_router(ggml_context * ctx, FuseBarrier * bar, ggml_tensor * cur, ggml_tensor * w_gate_inp,
                                int64_t n_used = N_USED, bool exact = false,
                                ggml_tensor *wg = nullptr, ggml_tensor *wu = nullptr, ggml_tensor *sg = nullptr) {
    const int64_t embd = cur->ne[0];
    const int64_t n_exp = w_gate_inp->ne[1];
    if (cur->type != GGML_TYPE_F32 || cur->nb[0] != sizeof(float) || embd <= 0 || embd > N_EMBD || cur->ne[2] != 1 ||
        cur->ne[3] != 1) {
        return nullptr;
    }
    const int64_t nt = cur->ne[1];
    if (nt < 1 || w_gate_inp->ne[0] != embd || n_exp <= 0 || n_exp > N_EXPERT || n_used <= 0 || n_used > N_USED ||
        !fuse_matvec_ok(w_gate_inp, nt, exact)) {
        return nullptr;
    }
    bar->param = n_used;
    const ggml_type vdt = ggml_get_type_traits_cpu(w_gate_inp->type)->vec_dot_type;
    const FuseRouterLayout L = fuse_router_layout(nt, vdt, embd, n_exp, n_used);
    const bool joint = nt == 1 && vdt == GGML_TYPE_F32 && wg && wu && sg &&
        wg->ne[0] == embd && wu->ne[0] == embd && sg->ne[0] == embd && sg->ne[1] == 1 &&
        wg->ne[1] == wu->ne[1] && wg->ne[1] == 512 && sg->type == GGML_TYPE_F32 &&
        embd % 256 == 0 && ggml_row_size(GGML_TYPE_Q8_K, embd) <= 4096 &&
        fuse_matvec_ok(wg, 1, exact) && fuse_matvec_ok(wu, 1, exact) && fuse_matvec_ok(sg, 1, exact) &&
        ggml_get_type_traits_cpu(wg->type)->vec_dot_type == GGML_TYPE_Q8_K &&
        ggml_get_type_traits_cpu(wu->type)->vec_dot_type == GGML_TYPE_Q8_K;
    ggml_tensor * args[5] = {cur, w_gate_inp, wg, wu, sg};
    const int64_t extra = joint ? 2 * wg->ne[1] + 1 : 0;
    return ggml_custom_4d(ctx, GGML_TYPE_F32, (int64_t) (L.total / 4) + extra, 1, 1, 1, args, joint ? 5 : 2, fuse_router_op,
                          GGML_N_TASKS_MAX, bar);
}

// ---------------------------------------------------------------------------------------------------------------------
// P6: shared expert + routed combine (build_shexp FFN.S1-S7, FFN.18, FFN.19-38)
// ---------------------------------------------------------------------------------------------------------------------

struct FuseCombLayout {
    int64_t embd;               // model embedding width
    int64_t F;                  // shared-expert width
    ggml_type vt[3];            // distinct quantised-input types among gate / up / gate_inp
    int nslot;
    int slot_g, slot_u, slot_sg;
    ggml_type vd;               // quantised-input type of w_down
    size_t o_out, o_D, o_sg, o_G, o_U, o_A, o_q[3], o_qa, total;
};

static FuseCombLayout fuse_comb_layout(int64_t nt, const ggml_tensor * wg, const ggml_tensor * wu,
                                       const ggml_tensor * wd, const ggml_tensor * wsg) {
    FuseCombLayout L{};
    L.embd = wg->ne[0];
    L.F = wg->ne[1];
    const ggml_type want[3] = {ggml_get_type_traits_cpu(wg->type)->vec_dot_type,
                               ggml_get_type_traits_cpu(wu->type)->vec_dot_type,
                               ggml_get_type_traits_cpu(wsg->type)->vec_dot_type};
    L.vd = ggml_get_type_traits_cpu(wd->type)->vec_dot_type;
    int * slot[3] = {&L.slot_g, &L.slot_u, &L.slot_sg};
    L.nslot = 0;
    for (int i = 0; i < 3; ++i) {
        int s = -1;
        for (int k = 0; k < L.nslot; ++k) {
            if (L.vt[k] == want[i]) s = k;
        }
        if (s < 0) {
            s = L.nslot;
            L.vt[L.nslot++] = want[i];
        }
        *slot[i] = s;
    }
    size_t o = 0;
    L.o_out = o; o += (size_t) nt * (size_t) L.embd * 4;
    L.o_D   = o; o += (size_t) nt * (size_t) L.embd * 4;
    L.o_sg  = o; o += (size_t) nt * 4;
    L.o_G   = o; o += (size_t) nt * (size_t) L.F * 4;
    L.o_U   = o; o += (size_t) nt * (size_t) L.F * 4;
    L.o_A   = o; o += (size_t) nt * (size_t) L.F * 4;
    for (int k = 0; k < L.nslot; ++k) {
        L.o_q[k] = o;
        o += (size_t) nt * ggml_row_size(L.vt[k], L.embd);
    }
    L.o_qa = o; o += (size_t) nt * ggml_row_size(L.vd, L.F);
    L.total = o;
    return L;
}

// dst: F32 custom node. dst->src = {cur, moe_down, weights, w_gate, w_up, w_down, w_gate_inp}. ud = FuseBarrier *.
void fuse_shexp_combine_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    FuseBarrier * bar = (FuseBarrier *) ud;
    const ggml_tensor * cur = dst->src[0];
    const ggml_tensor * md = dst->src[1];
    const ggml_tensor * wt = dst->src[2];
    const ggml_tensor * wg = dst->src[3];
    const ggml_tensor * wu = dst->src[4];
    const ggml_tensor * wd = dst->src[5];
    const ggml_tensor * wsg = dst->src[6];
    const int64_t embd = cur->ne[0];
    const int64_t nt_full = cur->ne[1];
    const int64_t nt = (bar && bar->active_lanes)
        ? std::min<int64_t>(nt_full, std::max<int64_t>(1, bar->active_lanes->load(std::memory_order_relaxed)))
        : nt_full;
    const int64_t n_used = md->ne[1];
    const FuseCombLayout L = fuse_comb_layout(nt_full, wg, wu, wd, wsg);
    const int64_t F = L.F;

    char * base = (char *) dst->data;
    float * out = (float *) (base + L.o_out);
    float * D = (float *) (base + L.o_D);
    float * sg = (float *) (base + L.o_sg);
    float * G = (float *) (base + L.o_G);
    float * U = (float *) (base + L.o_U);
    float * A = (float *) (base + L.o_A);
    char * qa = base + L.o_qa;
    const size_t qa_stride = ggml_row_size(L.vd, F);

    if (const auto *router = dst->src[7]) {
        G = static_cast<float *>(router->data) + router->ne[0] - (2*F + 1);
        U = G + F;
        sg = U + F;
    } else {
        // S1: quantise cur once per distinct input type.
        // For nt == 1 (10 KiB F32 -> ~2.9 KiB Q8_K), quantise locally on L1 stack to eliminate Barrier 1 (-40 barriers/tok).
        const bool rp_in = fg_is_repacked(wg) || fg_is_repacked(wu) || fg_is_repacked(wsg);
        alignas(64) uint8_t q_loc[3][4096];
        const char * q_slot_ptr[3] = {};
        size_t q_slot_stride[3] = {};
        bool can_local_q = (nt == 1);
        if (can_local_q) {
            for (int s = 0; s < L.nslot; ++s) {
                if (L.vt[s] != GGML_TYPE_F32 && ggml_row_size(L.vt[s], embd) > sizeof(q_loc[0])) {
                    can_local_q = false;
                    break;
                }
            }
        }
        if (can_local_q) {
            for (int s = 0; s < L.nslot; ++s) {
                if (L.vt[s] == GGML_TYPE_F32) {
                    q_slot_ptr[s] = (const char *) cur->data;
                    q_slot_stride[s] = cur->nb[1];
                } else {
                    const auto * tr = ggml_get_type_traits_cpu(L.vt[s]);
                    const ggml_from_float_t qfn = (rp_in && L.vt[s] == GGML_TYPE_Q8_K && g_repack_ops.quant_row_q8k)
                        ? (ggml_from_float_t) g_repack_ops.quant_row_q8k : tr->from_float;
                    qfn((const float *) cur->data, q_loc[s], embd);
                    q_slot_ptr[s] = (const char *) q_loc[s];
                    q_slot_stride[s] = ggml_row_size(L.vt[s], embd);
                }
            }
        } else {
            for (int s = 0; s < L.nslot; ++s) {
                q_slot_stride[s] = ggml_row_size(L.vt[s], embd);
                if (L.vt[s] == GGML_TYPE_F32) {
                    q_slot_ptr[s] = (const char *) cur->data;
                    q_slot_stride[s] = cur->nb[1];
                } else {
                    fuse_quant_rows(L.vt[s], (const char *) cur->data, cur->nb[1], nt, embd, base + L.o_q[s],
                                    q_slot_stride[s], ith, nth, rp_in);
                    q_slot_ptr[s] = base + L.o_q[s];
                }
            }
            bool any_quant = false;
            for (int s = 0; s < L.nslot; ++s) if (L.vt[s] != GGML_TYPE_F32) any_quant = true;
            if (any_quant) bar->wait(ith, nth);
        }

        // S2: gate and up (F rows each, split), gate_inp (one row, thread 0)
        int64_t r0 = 0, r1 = 0;
        const int64_t align_g = fg_is_repacked(wg) ? repack_nr_group(wg->type) : 1;
        const int64_t align_u = fg_is_repacked(wu) ? repack_nr_group(wu->type) : 1;
        fuse_split(F, ith, nth, std::max(align_g, align_u), r0, r1);
        fuse_matvec_rows(wg, q_slot_ptr[L.slot_g], q_slot_stride[L.slot_g], nt, G, F, r0, r1);
        fuse_matvec_rows(wu, q_slot_ptr[L.slot_u], q_slot_stride[L.slot_u], nt, U, F, r0, r1);
        if (ith == 0) {
            fuse_matvec_rows(wsg, q_slot_ptr[L.slot_sg], q_slot_stride[L.slot_sg], nt, sg, 1, 0, 1);
        }
        bar->wait(ith, nth);
    }

    // S3+S4: fused swiglu(F=512) + sigmoid(sg) + quantise for w_down.
    // For nt <= 4 (F <= 1024 -> <= 2.3 KiB Q8_K), compute locally on L1 stack to eliminate Barrier 3
    // (-40 barriers/tok; nt == 1 drops from 3 -> 1 total barrier, 100% bitwise identical!).
    const auto * tr_vd = ggml_get_type_traits_cpu(L.vd);
    const ggml_from_float_t qfn_d = (L.vd == GGML_TYPE_Q8_K && fg_is_repacked(wd) && g_repack_ops.quant_row_q8k)
        ? (ggml_from_float_t) g_repack_ops.quant_row_q8k : tr_vd->from_float;
    alignas(64) float a_loc[1024];
    alignas(64) float sg_loc[4];
    alignas(64) uint8_t qa_loc[4 * 4096];
    const char * qa_in = qa;
    const float * sg_in = sg;
    if (nt <= 4 && F <= 1024 && qa_stride <= 4096) {
        for (int64_t t = 0; t < nt; ++t) {
            ggml_vec_swiglu_f32((int) F, a_loc, G + t * F, U + t * F);
            sg_loc[t] = 1.0f / (1.0f + expf(-sg[t]));
            qfn_d(a_loc, qa_loc + (size_t) t * qa_stride, F);
        }
        qa_in = (const char *) qa_loc;
        sg_in = sg_loc;
    } else {
        for (int64_t t = ith; t < nt; t += nth) {
            ggml_vec_swiglu_f32((int) F, A + t * F, G + t * F, U + t * F);
            sg[t] = 1.0f / (1.0f + expf(-sg[t]));
            qfn_d(A + t * F, qa + t * qa_stride, F);
        }
        bar->wait(ith, nth);
    }

    // S5: element range [e0, e1) of embd owned by this thread: down rows, gating, then the routed sum in graph order
    //     (acc = ev0; acc = acc + ev_j for j = 1..n_used-1; ffn_out = acc + shexp_gated), all on the owned elements only.
    const int64_t align_d = fg_is_repacked(wd) ? repack_nr_group(wd->type) : 1;
    int64_t e0 = 0, e1 = 0;
    fuse_split(embd, ith, nth, align_d, e0, e1);
    const int64_t Ln = e1 - e0;
    if (Ln <= 0) return;
    fuse_matvec_rows(wd, qa_in, qa_stride, nt, D, embd, e0, e1);
    float p[N_EMBD];
    for (int64_t t = 0; t < nt; ++t) {
        float * d = D + t * embd + e0;
        fuse_scale_inplace(d, sg_in[t], Ln); // ffn_shexp_gated = ffn_shexp * sigmoid(gate)
        float * o = out + t * embd + e0;
        const char * mdt = (const char *) md->data + t * md->nb[2];
        const char * wtt = (const char *) wt->data + t * wt->nb[2];
        fuse_mul_store(o, (const float *) (mdt + 0 * md->nb[1]) + e0, *(const float *) (wtt + 0 * wt->nb[1]), Ln);
        for (int64_t j = 1; j < n_used; ++j) {
            const float wj = *(const float *) (wtt + j * wt->nb[1]);
            if (wj == 0.0f) continue; // pruned slot: md->data[j] is uninitialized / may contain NaN
            fuse_mul_store(p, (const float *) (mdt + j * md->nb[1]) + e0, wj, Ln);
            fuse_add_inplace(o, p, Ln);
        }
        fuse_add_inplace(o, d, Ln); // ffn_out = moe_out + ffn_shexp_gated
    }
}

// Returns the custom node, or nullptr when shapes / types are not covered (caller keeps the ggml nodes).
ggml_tensor * fuse_build_shexp_combine(ggml_context * ctx, FuseBarrier * bar, ggml_tensor * cur, ggml_tensor * moe_down,
                                       ggml_tensor * weights, ggml_tensor * w_gate, ggml_tensor * w_up,
                                       ggml_tensor * w_down, ggml_tensor * w_gate_inp, bool exact = false, ggml_tensor *router = nullptr) {
    const int64_t embd = cur->ne[0];
    if (cur->type != GGML_TYPE_F32 || cur->nb[0] != sizeof(float) || embd <= 0 || embd > N_EMBD || cur->ne[2] != 1 ||
        cur->ne[3] != 1) {
        return nullptr;
    }
    const int64_t nt = cur->ne[1];
    const int64_t F = w_gate->ne[1];
    const int64_t n_used = moe_down->ne[1];
    if (nt < 1 || F < 4 || (F % 4) != 0 || n_used < 1 || n_used > N_USED) return nullptr;
    if (w_gate->ne[0] != embd || w_up->ne[0] != embd || w_up->ne[1] != F) return nullptr;
    if (w_down->ne[0] != F || w_down->ne[1] != embd) return nullptr;
    if (w_gate_inp->ne[0] != embd || w_gate_inp->ne[1] != 1) return nullptr;
    if (F % ggml_blck_size(ggml_get_type_traits_cpu(w_down->type)->vec_dot_type) != 0) return nullptr;
    if (moe_down->type != GGML_TYPE_F32 || moe_down->nb[0] != sizeof(float) || moe_down->ne[0] != embd ||
        moe_down->ne[1] != n_used || moe_down->ne[2] != nt || moe_down->ne[3] != 1) {
        return nullptr;
    }
    if (weights->type != GGML_TYPE_F32 || weights->nb[0] != sizeof(float) || weights->ne[0] != 1 ||
        weights->ne[1] != n_used || weights->ne[2] != nt) {
        return nullptr;
    }
    if (!fuse_matvec_ok(w_gate, nt, exact) || !fuse_matvec_ok(w_up, nt, exact) || !fuse_matvec_ok(w_down, nt, exact) ||
        !fuse_matvec_ok(w_gate_inp, nt, exact)) {
        return nullptr;
    }
    const FuseCombLayout L = fuse_comb_layout(nt, w_gate, w_up, w_down, w_gate_inp);
    const bool joint = router && nt == 1 && router->src[0] == cur && router->src[2] == w_gate &&
                       router->src[3] == w_up && router->src[4] == w_gate_inp;
    ggml_tensor * args[8] = {cur, moe_down, weights, w_gate, w_up, w_down, w_gate_inp, router};
    return ggml_custom_4d(ctx, GGML_TYPE_F32, (int64_t) (L.total / 4), 1, 1, 1, args, joint ? 8 : 7, fuse_shexp_combine_op,
                          GGML_N_TASKS_MAX, bar);
}

// ffn_out view [embd, nt] of the combine node (caller side).
ggml_tensor * fuse_shexp_combine_out(ggml_context * ctx, ggml_tensor * node, int64_t nt, int64_t embd = N_EMBD) {
    return ggml_view_2d(ctx, node, embd, nt, (size_t) embd * sizeof(float), 0);
}

// ---------------------------------------------------------------------------------------------------------------------
// model-free test: fused P5 + P6 against the ggml node chain of build_moe_ffn / build_shexp / the combine
// ---------------------------------------------------------------------------------------------------------------------

// Returns the number of mismatching checks (0 = all bitwise equal).
static int fuse_ffn_case(int nth, int64_t nt, ggml_type rty, bool joint = false) {
    const int64_t E = joint ? 2048 : N_EMBD, F = 512, experts = joint ? 256 : N_EXPERT;
    const size_t mem = 96u << 20;
    std::vector<uint8_t> buf(mem);
    ggml_init_params ip = {mem, buf.data(), false};
    ggml_context * ctx = ggml_init(ip);
    uint64_t x = 0x2545F4914F6CDD1Dull ^ (uint64_t) (nt * 7919 + (int) rty * 104729);
    auto rnd = [&]() {
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        return (float) ((x >> 11) * (1.0 / 9007199254740992.0)) * 2.0f - 1.0f;
    };
    auto fill = [&](ggml_tensor * t, float sc) {
        float * p = (float *) t->data;
        for (int64_t i = 0; i < ggml_nelements(t); ++i) p[i] = rnd() * sc;
    };
    auto wmat = [&](ggml_type ty, int64_t k, int64_t n) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx, ty, k, n);
        if (ty == GGML_TYPE_F32) {
            fill(t, 0.05f);
        } else {
            std::vector<float> w(k * n);
            for (auto & v : w) v = rnd() * 0.05f;
            ggml_quantize_chunk(ty, w.data(), t->data, 0, n, k, nullptr);
        }
        return t;
    };

    ggml_tensor * cur = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, nt);
    fill(cur, 1.0f);
    ggml_tensor * md = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, E, N_USED, nt); // stands in for FFN.17 (DOWN)
    fill(md, 1.0f);
    ggml_tensor * wgi = wmat(rty, E, experts);
    // identical router rows: exact logit ties, so the argsort order is exercised
    memcpy((char *) wgi->data + 9 * wgi->nb[1], (char *) wgi->data + 5 * wgi->nb[1], wgi->nb[1]);
    memcpy((char *) wgi->data + (experts-2) * wgi->nb[1], (char *) wgi->data + 5 * wgi->nb[1], wgi->nb[1]);
    PackedRouter packed;
    if (joint) {
        auto *w = static_cast<float *>(wgi->data);
        for (int64_t i = 0; i < E*experts; ++i) w[i] = std::round(w[i]*1024) / 1024;
        packed.reset(fg_pack_router(w));
        if (!packed) { ggml_free(ctx); return 1; }
    }
    ggml_tensor * wg = wmat(GGML_TYPE_Q6_K, E, F);
    ggml_tensor * wu = wmat(joint ? GGML_TYPE_Q4_K : GGML_TYPE_Q8_0, E, F);
    ggml_tensor * wd = wmat(GGML_TYPE_Q6_K, F, E);
    ggml_tensor * wsg = wmat(GGML_TYPE_F32, E, 1);

    // reference: build_moe_ffn up to the expert fetch (FFN.01-12), build_shexp, and the combine (FFN.18-38)
    ggml_tensor * logits = ggml_mul_mat(ctx, wgi, cur);
    ggml_tensor * probs = ggml_soft_max(ctx, logits);
    ggml_tensor * top = ggml_argsort_top_k(ctx, probs, N_USED);
    ggml_tensor * probs3 = ggml_reshape_3d(ctx, probs, 1, experts, nt);
    ggml_tensor * rw = ggml_get_rows(ctx, probs3, top);
    rw = ggml_reshape_2d(ctx, rw, N_USED, nt);
    ggml_tensor * ws = ggml_sum_rows(ctx, rw);
    ws = ggml_clamp(ctx, ws, 6.103515625e-5, INFINITY);
    ggml_tensor * rwn = ggml_div(ctx, rw, ws);
    ggml_tensor * rwn3 = ggml_reshape_3d(ctx, rwn, 1, N_USED, nt);

    ggml_tensor * up = ggml_mul_mat(ctx, wu, cur);
    ggml_tensor * gt = ggml_mul_mat(ctx, wg, cur);
    gt = ggml_swiglu_split(ctx, gt, up);
    ggml_tensor * dn = ggml_mul_mat(ctx, wd, gt);
    ggml_tensor * sgt = ggml_sigmoid(ctx, ggml_mul_mat(ctx, wsg, cur));
    dn = ggml_mul(ctx, dn, sgt);

    ggml_tensor * ex = ggml_mul(ctx, md, rwn3);
    ggml_tensor * acc = ggml_view_2d(ctx, ex, E, nt, ex->nb[2], 0);
    for (int64_t i = 1; i < N_USED; ++i) {
        acc = ggml_add(ctx, acc, ggml_view_2d(ctx, ex, E, nt, ex->nb[2], i * ex->nb[1]));
    }
    ggml_tensor * ref_out = ggml_add(ctx, acc, dn);

    ggml_cgraph * gr = ggml_new_graph(ctx);
    ggml_build_forward_expand(gr, ref_out);
    ggml_graph_compute_with_ctx(ctx, gr, nth);

    std::vector<int32_t> ref_ids(nt * N_USED);
    std::vector<float> ref_w(nt * N_USED), ref_o(E * nt);
    for (int64_t t = 0; t < nt; ++t) {
        for (int64_t j = 0; j < N_USED; ++j) {
            ref_ids[t * N_USED + j] = *(const int32_t *) ((const char *) top->data + j * top->nb[0] + t * top->nb[1]);
            ref_w[t * N_USED + j] = *(const float *) ((const char *) rwn3->data + j * rwn3->nb[1] + t * rwn3->nb[2]);
        }
    }
    memcpy(ref_o.data(), ref_out->data, ref_o.size() * sizeof(float));

    // fused: P5 router node + views, P6 combine node + output view
    FuseBarrier bar_r, bar_c;
    bar_r.packed_router = packed.get();
    ggml_tensor * rn = fuse_build_router(ctx, &bar_r, cur, wgi, N_USED, false, joint ? wg : nullptr, wu, wsg);
    ggml_tensor * sel = rn ? fuse_router_selected(ctx, rn, nt) : nullptr;
    ggml_tensor * wsel = rn ? fuse_router_weights(ctx, rn, nt) : nullptr;
    ggml_tensor * cn = rn ? fuse_build_shexp_combine(ctx, &bar_c, cur, md, wsel, wg, wu, wd, wsg, false, rn) : nullptr;
    ggml_tensor * fo = cn ? fuse_shexp_combine_out(ctx, cn, nt) : nullptr;
    if (!fo || (joint && !cn->src[7])) {
        std::fprintf(stderr, "fg_selftest_fuse_ffn nth %d nt %lld router %d: builders refused the shapes\n", nth,
                     (long long) nt, (int) rty);
        ggml_free(ctx);
        return 1;
    }
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, fo);
    ggml_build_forward_expand(gf, sel);

    int bad_ids = 0, bad_w = 0, bad_o = 0;
    const int reps = 3;
    for (int rep = 0; rep < reps; ++rep) {
        ggml_graph_compute_with_ctx(ctx, gf, nth);
        for (int64_t t = 0; t < nt; ++t) {
            for (int64_t j = 0; j < N_USED; ++j) {
                const int32_t a = *(const int32_t *) ((const char *) sel->data + j * sel->nb[0] + t * sel->nb[1]);
                const float b = *(const float *) ((const char *) wsel->data + j * wsel->nb[1] + t * wsel->nb[2]);
                const float rb = ref_w[t * N_USED + j];
                if (a != ref_ids[t * N_USED + j]) ++bad_ids;
                if (std::memcmp(&b, &rb, sizeof(float)) != 0) ++bad_w;
            }
        }
        if (std::memcmp(fo->data, ref_o.data(), ref_o.size() * sizeof(float)) != 0) {
            for (size_t i = 0; i < ref_o.size(); ++i) {
                if (std::memcmp((const float *) fo->data + i, &ref_o[i], sizeof(float)) != 0) ++bad_o;
            }
        }
    }
    const bool ok = bad_ids == 0 && bad_w == 0 && bad_o == 0;
    std::fprintf(stderr,
                 "fg_selftest_fuse_ffn nth %d nt %lld router %s: selected %s, weights %s, ffn_out %s (mismatches %d %d %d, %d reps)\n",
                 nth, (long long) nt, rty == GGML_TYPE_F32 ? "F32" : "Q8_0", bad_ids ? "FAIL" : "ok",
                 bad_w ? "FAIL" : "ok", bad_o ? "FAIL" : "ok", bad_ids, bad_w, bad_o, reps);
    ggml_free(ctx);
    return ok ? 0 : 1;
}

// 0 = pass: for router types F32 and Q8_0, decode (1 token) and 3 tokens, with the given thread count.
int fg_selftest_fuse_ffn(int nth) {
    int fails = fuse_ffn_case(nth, 1, GGML_TYPE_F32, true);
    for (ggml_type rty : {GGML_TYPE_F32, GGML_TYPE_Q8_0}) {
        for (int64_t nt : {1, 3}) {
            fails += fuse_ffn_case(nth, nt, rty);
        }
    }
    return fails ? 1 : 0;
}
