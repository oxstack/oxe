// flash_fuse_attn.inc: fused decode phase P7 (attention pre / post) for the Flash decode graph, one ggml custom node
// each. #included by flash_graph.cpp at file scope, after flash_fuse_gdn.inc (uses FuseBarrier, fuse_split,
// fuse_quant_rows, fuse_matvec_rows, fuse_matvec_ok, N_EMBD, N_HEAD, N_HEAD_KV, HEAD_D, EPS).
// Replaces (results/m3/sc-op-inventory.md, sections 2.8 and P7; build_layer_attn in flash_graph.cpp):
//   PRE  = AT.01-AT.12 and AT.14's input side: wq / wk / wv matvecs (one quantised input, cur), the gate split out of
//          the interleaved wq output (AT.10-AT.11), the q / k rms norms (AT.02-AT.04, AT.07-AT.09), the v reshape.
//          Outputs are the pre-rope q / k and the raw v, plus the gate (consumed by POST).
//   POST = AT.29-AT.31: sigmoid(gate) * attention output, then the wo matvec.
// Kept as ggml nodes (not fused, see the scope note below): AT.13 / AT.14 rope_multi (q and k), AT.16 / AT.18 KV
// set_rows, AT.19-AT.25 cache views and permutes, the fixed-chunk attention customs AT.26 / AT.27 (attn_part_op,
// attn_merge_op), the indexer QSA.01-QSA.33 (its projections, norms and rope included) and QSA.34-QSA.37
// (lightning, top-k, top-k mask). The indexer projections take cur too, but none of their outputs is an input of PRE
// or POST, so build_qsa_sel is unchanged and may run before or after the PRE node.
//
// Scope decision: RoPE stays a ggml node. results/m3/sc-ggml-numerics.md section 18 leaves the rope products'
// fused / unfused operand mapping UNVERIFIED and requires the running theta product, so bit-exact replication was not
// established from source. PRE therefore ends at the normed q / k (pre-rope), which is exactly what rope_multi reads.
//
// Numerics (results/m3/sc-ggml-numerics.md):
//   matvec   = weight type's vec_dot with nrc = 1 per (row, column), on cur quantised once per distinct vec_dot_type
//              (fuse_quant_rows / fuse_matvec_rows of flash_fuse_ffn.inc). Routing: fuse_matvec_ok (nrows == 1 types,
//              or odd nt for nrows == 2 types), and nt <= ATN_MAX_NT (= 7) as in flash_fuse_gdn.inc.
//   rms_norm = ggml_compute_forward_rms_norm_f32: one thread per (token, head) row, double sum in element order,
//              scale = 1 / sqrtf((float)(sum / 256) + EPS), then (x * scale) * w as the fused rms_norm_mul does.
//   sigmoid  = libm 1.f / (1.f + expf(-x)) per element (unary-ops.cpp).
//   mul      = one IEEE product per element (attn * sigmoid(gate)).
// Contraction: no product in this phase feeds an add (the rms sum adds a double widened from a float product, which
// GCC does not contract; the scale add is mean + eps with no product), so the helpers carry no asm barrier. This is
// argued from the source, not from a disassembly of the build the owner will compile.
//
// Output layout. Custom node dst = F32 with ne0 = total floats (scratch is process-wide static, not in dst).
// PRE, fuse_build_attn_pre(ctx, bar, cur [N_EMBD, nt], wq [N_EMBD, 12288], wk [N_EMBD, 512], wv [N_EMBD, 512],
//                          q_norm [HEAD_D], k_norm [HEAD_D]):
//   srcs {cur, wq, wk, wv, q_norm, k_norm}, userdata = FuseBarrier *, dst F32 [13312 * nt, 1].
//   Regions in floats (L = attn_pre_layout(nt)); each holds nt tokens back to back:
//     q    L.q = 0,        [HEAD_D, N_HEAD, nt]   nb = {4, 1024, 24576}  (normed, pre-rope; = AT.04 contiguous)
//     k    L.k = 6144 nt,  [HEAD_D, N_HEAD_KV, nt] nb = {4, 1024, 2048}  (normed, pre-rope; = AT.09)
//     v    L.v = 6656 nt,  [HEAD_D, N_HEAD_KV, nt] nb = {4, 1024, 2048}  (raw; = AT.12, the reshape of AT.06)
//     gate L.g = 7168 nt,  [N_HEAD * HEAD_D, nt]  nb = {4, 24576}       (= AT.11, the cont of AT.10)
//   Views (fuse_attn_pre_q / _k / _v / _gate) reproduce these ne / nb exactly.
//
// POST, fuse_build_attn_post(ctx, bar, att [6144, nt] (kqv_out after the reshape_2d), gate [6144, nt] (view of PRE),
//                            wo [6144, N_EMBD]):
//   srcs {att, gate, wo}, userdata = FuseBarrier *, dst F32 [N_EMBD, nt] contiguous (= AT.31 attn_output).
//
// Steps (PRE, 2 barriers; S2 is the last step):
//   S0  quantise cur per distinct vec_dot_type of wq / wk / wv (block-split)                         | barrier 1
//   S1  matvec rows over [0, 13312): wq rows -> qraw scratch (12288 wide), wk rows -> kraw scratch (512 wide),
//       wv rows -> v region directly; each (row, token) = vec_dot over K = N_EMBD                    | barrier 2
//   S2  q and k rows (token, head): rms_norm(EPS) * q_norm / k_norm, one thread per row; gate element copy from qraw
//       (gate of head h, dim d = qraw row h * 512 + 256 + d)
//
// Steps (POST, 2 barriers; S2 is the last step):
//   S0  gated[t][j] = att[t][j] * (1 / (1 + expf(-gate[t][j])))  (element split)                       | barrier 1
//   S1  quantise gated per token to vec_dot_type(wo) (block-split over K = 6144)                       | barrier 2
//   S2  wo rows (N_EMBD): vec_dot over K = 6144 per (row, token) into dst
//
// Caller side (per QSA layer, cur = the layer's attn-mix output [N_EMBD, nt]; c = the graph builder):
//   ggml_tensor * sel = build_qsa_sel(cur, il);                               // unchanged, kept nodes
//   ggml_tensor * f = fuse_build_attn_pre(ctx0, c.fuse_barrier(), cur, L.wq, L.wk, L.wv, L.attn_q_norm, L.attn_k_norm);
//   if (!f) { ...the existing Qfull / Kcur / Vcur / norm / gate nodes... }                      // nullptr: keep nodes
//   else {
//     ggml_tensor * q = fuse_attn_pre_q(ctx0, f, nt);      ggml_tensor * k = fuse_attn_pre_k(ctx0, f, nt);
//     ggml_tensor * v = fuse_attn_pre_v(ctx0, f, nt);      ggml_tensor * g = fuse_attn_pre_gate(ctx0, f, nt);
//     q = ggml_rope_multi(...q...);  k = ggml_rope_multi(...k...);                 // kept (AT.13, AT.14)
//     ggml_build_forward_expand / set_rows of k and of v = ggml_view_2d(ctx0, v, HEAD_D * N_HEAD_KV, nt, v->nb[2], 0)
//     cur = build_attn_qsa(q, k, v, sel, kq_scale, il);                            // kept, unchanged
//     ggml_tensor * o = fuse_build_attn_post(ctx0, c.fuse_barrier(), cur, g, L.wo);
//     if (!o) { ...the existing sigmoid / mul / mm(wo) nodes on cur and g... }
//   }
// Contract:
//   - Use a builder's result only when it is non-null; both builders check every ne / nb and the matvec routing.
//   - The PRE node reads cur and the weights only. It does not read the KV or indexer caches, so no n_kv dependence.
//   - The POST att input must be the contiguous [6144, nt] kqv_out (AT.28); the gate input must be the PRE gate view.
//   - Scratch is process-wide static sized for ATN_MAX_TOK tokens; one fused attention node runs at a time (as for
//     P1 / P3 / P4 / P5 / P6). Each node gets its own FuseBarrier (c.fuse_barrier()); no barrier is shared.
//   - The views are plain ggml views of the custom output; graph order comes from the data dependencies.
// ---------------------------------------------------------------------------------------------------------------------

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr int64_t ATN_NH = N_HEAD;                   // 24 query heads
constexpr int64_t ATN_NKV = N_HEAD_KV;               // 2 kv heads
constexpr int64_t ATN_D = HEAD_D;                    // 256 head dim
constexpr int64_t ATN_QW = 2 * ATN_D * ATN_NH;       // 12288: wq rows (per head: q 256, then gate 256)
constexpr int64_t ATN_KW = ATN_D * ATN_NKV;          // 512: wk / wv rows
constexpr int64_t ATN_QD = ATN_D * ATN_NH;           // 6144: attention output / gate width
constexpr int64_t ATN_MAX_TOK = FG_GRAPH_SLOTS;                  // scratch sized for this many tokens
constexpr int64_t ATN_MAX_NT = ATN_MAX_TOK;          // matvec routing (repacked up to 16 lanes in chunks of 8)

static_assert(ATN_QD == 6144 && ATN_KW == 512 && ATN_QW == 12288, "production attention shapes");

// PRE output layout in floats for nt tokens and nh query heads.
struct AttnPreLayout {
    int64_t q, k, v, g, total;
};

AttnPreLayout attn_pre_layout(int64_t nt, int64_t nh = ATN_NH) {
    const int64_t qd = ATN_D * nh;
    AttnPreLayout L;
    L.q = 0;
    L.k = L.q + qd * nt;
    L.v = L.k + ATN_KW * nt;
    L.g = L.v + ATN_KW * nt;
    L.total = L.g + qd * nt;
    return L;
}

// Scratch (process-wide, see the header comment).
alignas(64) float   g_attn_qraw[ATN_MAX_TOK * ATN_QW];               // wq matvec output [ATN_QW, nt]
alignas(64) float   g_attn_kraw[ATN_MAX_TOK * ATN_KW];               // wk matvec output [ATN_KW, nt]
alignas(64) uint8_t g_attn_q8[3][ATN_MAX_TOK * N_EMBD * sizeof(float)]; // cur quantised per matvec weight slot
alignas(64) float   g_attn_gated[ATN_MAX_TOK * ATN_QD];              // POST: att * sigmoid(gate) [ATN_QD, nt]
alignas(64) uint8_t g_attn_qo[ATN_MAX_TOK * ATN_QD * sizeof(float)]; // POST: gated quantised for wo

// ggml_compute_forward_rms_norm_f32 for one row (same as gdn_rms_scale, own copy so this file stands alone).
inline float attn_rms_scale(const float * x, int64_t n, float eps) {
    double sum = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        sum += (double) (x[i] * x[i]);
    }
    const float mean = (float) (sum / (double) n);
    return 1.0f / sqrtf(mean + eps);
}

// PRE node. Srcs: see the header comment.
void fuse_attn_pre_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    FuseBarrier * bar = (FuseBarrier *) ud;
    const ggml_tensor * cur = dst->src[0];
    const ggml_tensor * w[3] = {dst->src[1], dst->src[2], dst->src[3]}; // wq, wk, wv
    const ggml_tensor * qnw_t = dst->src[4];
    const ggml_tensor * knw_t = dst->src[5];

    const int64_t nt_full = cur->ne[1];
    const int64_t nt = (bar && bar->active_lanes)
        ? std::min<int64_t>(nt_full, std::max<int64_t>(1, bar->active_lanes->load(std::memory_order_relaxed)))
        : nt_full;
    const int64_t embd = cur->ne[0];
    const int64_t qw = w[0]->ne[1];
    const int64_t qd = qw / 2;
    const int64_t nh = qd / ATN_D;
    const AttnPreLayout L = attn_pre_layout(nt_full, nh);
    float *       out = (float *) dst->data;
    const float * qnw = (const float *) qnw_t->data;
    const float * knw = (const float *) knw_t->data;
    int64_t lo = 0, hi = 0;

    // matvec weights: quantised operand per distinct vec_dot_type (qs[i] = slot holding weight i's operand)
    ggml_type vd[3];
    int qs[3];
    for (int i = 0; i < 3; ++i) {
        vd[i] = ggml_get_type_traits_cpu(w[i]->type)->vec_dot_type;
        qs[i] = i;
        for (int j = 0; j < i; ++j) {
            if (vd[j] == vd[i]) {
                qs[i] = qs[j];
                break;
            }
        }
    }

#if defined(__ARM_NEON)
    if (bar && bar->param == 1 && nt <= ATN_MAX_TOK) {
        // ZERO-BARRIER NEON megakernel P7 PRE:
        // Each thread quantises cur [embd, nt] in L1, computes its own query heads of wq -> immediate
        // L1 RMSNorm (Q) + gate split (zero g_attn_qraw DRAM traffic!), plus wk -> RMSNorm and wv.
        thread_local std::vector<char> lq[3];
        size_t qst_l[3] = {};
        for (int i = 0; i < 3; ++i) {
            if (qs[i] == i && vd[i] != GGML_TYPE_F32) {
                const size_t rs = ggml_row_size(vd[i], embd);
                qst_l[i] = rs;
                if (lq[i].size() < rs * (size_t) nt) lq[i].resize(rs * (size_t) nt);
                const ggml_from_float_t qfn = (vd[i] == GGML_TYPE_Q8_K && g_repack_ops.quant_row_q8k)
                    ? (ggml_from_float_t) g_repack_ops.quant_row_q8k
                    : ggml_get_type_traits_cpu(vd[i])->from_float;
                for (int64_t t = 0; t < nt; ++t) {
                    qfn((const float *) ((const char *) cur->data + (size_t) t * cur->nb[1]),
                        lq[i].data() + (size_t) t * rs, embd);
                }
            }
        }
        auto get_qin = [&](int g, size_t & stride) -> const char * {
            if (vd[g] == GGML_TYPE_F32) {
                stride = cur->nb[1];
                return (const char *) cur->data;
            }
            stride = qst_l[qs[g]];
            return lq[qs[g]].data();
        };

        // 1. wq heads [h0, h1) -> L1 buffer -> immediate RMSNorm(Q) + gate copy
        int64_t h0 = 0, h1 = 0;
        fuse_split(nh, ith, nth, 1, h0, h1);
        size_t qst0 = 0;
        const char * qin0 = get_qin(0, qst0);
        alignas(64) float qraw_l[ATN_MAX_TOK * 2 * ATN_D];
        for (int64_t h = h0; h < h1; ++h) {
            fuse_matvec_rows_at(w[0], qin0, qst0, nt, qraw_l, 2 * ATN_D, h * 2 * ATN_D, 2 * ATN_D);
            for (int64_t t = 0; t < nt; ++t) {
                const float * xp = qraw_l + t * 2 * ATN_D;
                float * yp = out + L.q + (t * nh + h) * ATN_D;
                const double mean = fg_neon_sum_sq_f64(xp, ATN_D) / (double) ATN_D;
                const float scale = 1.0f / sqrtf((float) mean + EPS);
                const float32x4_t vs = vdupq_n_f32(scale);
                for (int64_t i = 0; i < ATN_D; i += 4) {
                    vst1q_f32(yp + i, vmulq_f32(vmulq_f32(vld1q_f32(xp + i), vs), vld1q_f32(qnw + i)));
                }
                std::memcpy(out + L.g + t * qd + h * ATN_D, xp + ATN_D, ATN_D * sizeof(float));
            }
        }

        // 2. wk (ATN_NKV heads -> RMSNorm) + wv (ATN_NKV heads -> L.v), 4 independent head-units
        int64_t kv0 = 0, kv1 = 0;
        fuse_split(2 * ATN_NKV, ith, nth, 1, kv0, kv1);
        alignas(64) float kraw_l[ATN_MAX_TOK * ATN_D];
        for (int64_t u = kv0; u < kv1; ++u) {
            if (u < ATN_NKV) {
                size_t qst1 = 0;
                const char * qin1 = get_qin(1, qst1);
                fuse_matvec_rows_at(w[1], qin1, qst1, nt, kraw_l, ATN_D, u * ATN_D, ATN_D);
                for (int64_t t = 0; t < nt; ++t) {
                    const float * xp = kraw_l + t * ATN_D;
                    float * yp = out + L.k + (t * ATN_NKV + u) * ATN_D;
                    const double mean = fg_neon_sum_sq_f64(xp, ATN_D) / (double) ATN_D;
                    const float scale = 1.0f / sqrtf((float) mean + EPS);
                    const float32x4_t vs = vdupq_n_f32(scale);
                    for (int64_t i = 0; i < ATN_D; i += 4) {
                        vst1q_f32(yp + i, vmulq_f32(vmulq_f32(vld1q_f32(xp + i), vs), vld1q_f32(knw + i)));
                    }
                }
            } else {
                const int64_t vh_idx = u - ATN_NKV;
                size_t qst2 = 0;
                const char * qin2 = get_qin(2, qst2);
                fuse_matvec_rows(w[2], qin2, qst2, nt, out + L.v, ATN_KW, vh_idx * ATN_D, (vh_idx + 1) * ATN_D);
            }
        }
        return;
    }
#endif

    // S0: quantise cur (block-split) once per distinct vec_dot_type
    for (int i = 0; i < 3; ++i) {
        if (qs[i] == i && vd[i] != GGML_TYPE_F32) {
            fuse_quant_rows(vd[i], (const char *) cur->data, cur->nb[1], nt, embd, (char *) g_attn_q8[i],
                            ggml_row_size(vd[i], embd), ith, nth);
        }
    }
    bar->wait(ith, nth); // barrier 1

    // S1: matvec rows over the combined row space: wq (qw) | wk (ATN_KW) | wv (ATN_KW), aligned to 8 for repacked i8mm
    const int64_t gs[4] = {0, qw, qw + ATN_KW, qw + 2 * ATN_KW};
    fuse_split(gs[3], ith, nth, 8, lo, hi);
    for (int g = 0; g < 3; ++g) {
        const int64_t a0 = std::max(lo, gs[g]);
        const int64_t a1 = std::min(hi, gs[g + 1]);
        if (a0 >= a1) continue;
        const bool f32 = vd[g] == GGML_TYPE_F32;
        const char * qin = f32 ? (const char *) cur->data : (const char *) g_attn_q8[qs[g]];
        const size_t qst = f32 ? cur->nb[1] : ggml_row_size(vd[g], embd);
        float * o = nullptr;
        int64_t ldo = 0;
        switch (g) {
            case 0:  o = g_attn_qraw; ldo = qw; break;
            case 1:  o = g_attn_kraw; ldo = ATN_KW; break;
            default: o = out + L.v;   ldo = ATN_KW; break;
        }
        fuse_matvec_rows(w[g], qin, qst, nt, o, ldo, a0 - gs[g], a1 - gs[g]);
    }
    bar->wait(ith, nth); // barrier 2

    // S2a: q and k rows, rms_norm over HEAD_D per (token, head) row, one thread per row. Rows [0, NQ) are q rows
    // (t * nh + h), rows [NQ, NR) are k rows (t * N_HEAD_KV + h). Output row index = region row (rr * HEAD_D).
    const int64_t NQ = nh * nt;
    const int64_t NR = NQ + ATN_NKV * nt;
    fuse_split(NR, ith, nth, 1, lo, hi);
    for (int64_t r = lo; r < hi; ++r) {
        const bool isq = r < NQ;
        const int64_t rr = isq ? r : r - NQ;
        const int64_t n_h = isq ? nh : ATN_NKV;
        const int64_t t = rr / n_h;
        const int64_t h = rr % n_h;
        const float * x = isq ? g_attn_qraw + t * qw + h * 2 * ATN_D : g_attn_kraw + t * ATN_KW + h * ATN_D;
        float *       y = out + (isq ? L.q : L.k) + rr * ATN_D;
        const float * wn = isq ? qnw : knw;
#if defined(__ARM_NEON)
        if (bar && bar->param == 1) {
            const double mean = fg_neon_sum_sq_f64(x, ATN_D) / (double) ATN_D;
            const float scale = 1.0f / sqrtf((float) mean + EPS);
            const float32x4_t vs = vdupq_n_f32(scale);
            for (int64_t i = 0; i < ATN_D; i += 4) {
                vst1q_f32(y + i, vmulq_f32(vmulq_f32(vld1q_f32(x + i), vs), vld1q_f32(wn + i)));
            }
            continue;
        }
#endif
        const float scale = attn_rms_scale(x, ATN_D, EPS);
        for (int64_t i = 0; i < ATN_D; ++i) {
            y[i] = (x[i] * scale) * wn[i];
        }
    }

    // S2b: gate = the second half of each wq head row (AT.10 view at offset HEAD_D, then AT.11 cont)
    if (bar && bar->param == 1) {
        int64_t g0 = 0, g1 = 0;
        fuse_split(nt * nh, ith, nth, 1, g0, g1);
        for (int64_t r = g0; r < g1; ++r) {
            const int64_t t = r / nh;
            const int64_t h = r % nh;
            std::memcpy(out + L.g + t * qd + h * ATN_D, g_attn_qraw + t * qw + h * 2 * ATN_D + ATN_D,
                        ATN_D * sizeof(float));
        }
        return;
    }
    fuse_split(nt * qd, ith, nth, 1, lo, hi);
    for (int64_t e = lo; e < hi; ++e) {
        const int64_t t = e / qd;
        const int64_t j = e % qd;
        const int64_t h = j / ATN_D;
        const int64_t d = j % ATN_D;
        out[L.g + e] = g_attn_qraw[t * qw + h * 2 * ATN_D + ATN_D + d];
    }
}

// POST node. Srcs: see the header comment.
void fuse_attn_post_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    FuseBarrier * bar = (FuseBarrier *) ud;
    const ggml_tensor * att = dst->src[0];
    const ggml_tensor * gt  = dst->src[1];
    const ggml_tensor * wo  = dst->src[2];

    const int64_t nt_full = att->ne[1];
    const int64_t nt = (bar && bar->active_lanes)
        ? std::min<int64_t>(nt_full, std::max<int64_t>(1, bar->active_lanes->load(std::memory_order_relaxed)))
        : nt_full;
    const int64_t qd = att->ne[0];
    const int64_t embd = dst->ne[0];
    float *       out = (float *) dst->data;
    const ggml_type vd = ggml_get_type_traits_cpu(wo->type)->vec_dot_type;
    int64_t lo = 0, hi = 0;

#if defined(__ARM_NEON)
    if (bar && bar->param == 1 && vd != GGML_TYPE_F32 && (qd % 256) == 0 && (256 % ggml_blck_size(vd)) == 0) {
        // Fast NEON 1-barrier POST: att * sigmoid(gate) + quantise in 256-float L1 chunks directly into g_attn_qo!
        const auto * tv = ggml_get_type_traits_cpu(vd);
        const size_t qo_stride = ggml_row_size(vd, qd);
        const size_t blk_bytes = ggml_row_size(vd, 256);
        const int64_t nblk = qd / 256;
        int64_t b0 = 0, b1 = 0;
        fuse_split(nblk, ith, nth, 1, b0, b1);
        alignas(64) float tmp[256];
        for (int64_t b = b0; b < b1; ++b) {
            const int64_t j0 = b * 256;
            for (int64_t t = 0; t < nt; ++t) {
                const float * xp = (const float *) ((const char *) att->data + t * att->nb[1]) + j0;
                const float * gp = (const float *) ((const char *) gt->data + t * gt->nb[1]) + j0;
                for (int64_t i = 0; i < 256; i += 4) {
                    vst1q_f32(tmp + i, vmulq_f32(vld1q_f32(xp + i), fg_neon_sigmoid_f32x4(vld1q_f32(gp + i))));
                }
                tv->from_float(tmp, g_attn_qo + t * qo_stride + (size_t) b * blk_bytes, 256);
            }
        }
        bar->wait(ith, nth); // single barrier!
        fuse_split(embd, ith, nth, 8, lo, hi);
        fuse_matvec_rows(wo, (const char *) g_attn_qo, qo_stride, nt, out, embd, lo, hi);
        return;
    }
#endif

    // S0: gated[t][j] = att[t][j] * sigmoid(gate[t][j]) (graph order: cur * gate_sigmoid), element split
    fuse_split(nt * qd, ith, nth, 1, lo, hi);
    for (int64_t e = lo; e < hi; ++e) {
        const int64_t t = e / qd, j = e % qd;
        g_attn_gated[e] = -*(const float *) ((const char *) gt->data + t * gt->nb[1] + j * gt->nb[0]);
    }
    if (hi > lo) oxe_exp::batch(&g_attn_gated[lo], hi - lo);
    for (int64_t e = lo; e < hi; ++e) {
        const int64_t t = e / qd, j = e % qd;
        const float x = *(const float *) ((const char *) att->data + t * att->nb[1] + j * att->nb[0]);
        g_attn_gated[e] = x * (1.f / (1.f + g_attn_gated[e]));
    }
    bar->wait(ith, nth); // barrier 1

    // S1: quantise gated (block-split) to vec_dot_type(wo)
    if (vd != GGML_TYPE_F32) {
        fuse_quant_rows(vd, (const char *) g_attn_gated, (size_t) qd * sizeof(float), nt, qd, (char *) g_attn_qo,
                        ggml_row_size(vd, qd), ith, nth);
    }
    bar->wait(ith, nth); // barrier 2

    // S2: wo rows (embd) per token into dst [embd, nt], aligned to 8 for repacked i8mm
    const bool f32 = vd == GGML_TYPE_F32;
    fuse_split(embd, ith, nth, 8, lo, hi);
    fuse_matvec_rows(wo, f32 ? (const char *) g_attn_gated : (const char *) g_attn_qo,
                     f32 ? (size_t) qd * sizeof(float) : ggml_row_size(vd, qd), nt, out, embd, lo, hi);
}

// Gate for PRE. Caller contract: use the fused node only when this returns true; otherwise keep the ggml nodes.
bool fuse_attn_pre_supported(const ggml_tensor * cur, const ggml_tensor * w_q, const ggml_tensor * w_k,
                             const ggml_tensor * w_v, const ggml_tensor * q_norm, const ggml_tensor * k_norm,
                             bool exact = false) {
    const int64_t nt = cur->ne[1];
    const int64_t embd = cur->ne[0];
    if (nt < 1 || nt > ATN_MAX_NT) return false;
    if (embd <= 0 || embd > N_EMBD || (embd % 8) != 0) return false;
    if (cur->type != GGML_TYPE_F32 || cur->ne[2] != 1 || cur->ne[3] != 1 ||
        cur->nb[0] != sizeof(float) || cur->nb[1] != (size_t) embd * sizeof(float)) {
        return false;
    }
    if (!w_q || !fuse_matvec_ok(w_q, nt, exact) || w_q->ne[0] != embd) return false;
    const int64_t qw = w_q->ne[1];
    if (qw <= 0 || qw > ATN_QW || (qw % (2 * ATN_D)) != 0) return false;
    if (!w_k || !fuse_matvec_ok(w_k, nt, exact) || w_k->ne[0] != embd || w_k->ne[1] != ATN_KW) return false;
    if (!w_v || !fuse_matvec_ok(w_v, nt, exact) || w_v->ne[0] != embd || w_v->ne[1] != ATN_KW) return false;
    for (const ggml_tensor * n : {q_norm, k_norm}) {
        if (n->type != GGML_TYPE_F32 || n->ne[0] != ATN_D || !ggml_is_contiguous(n)) return false;
    }
    return true;
}

// Gate for POST. Same contract as fuse_attn_pre_supported.
bool fuse_attn_post_supported(const ggml_tensor * att, const ggml_tensor * gate, const ggml_tensor * w_o,
                              bool exact = false) {
    const int64_t nt = att->ne[1];
    const int64_t qd = att->ne[0];
    if (nt < 1 || nt > ATN_MAX_NT) return false;
    if (qd <= 0 || qd > ATN_QD || (qd % ATN_D) != 0) return false;
    if (att->type != GGML_TYPE_F32 || att->ne[2] != 1 || att->ne[3] != 1 ||
        att->nb[0] != sizeof(float) || att->nb[1] != (size_t) qd * sizeof(float)) {
        return false;
    }
    if (gate->type != GGML_TYPE_F32 || gate->ne[0] != qd || gate->ne[1] != nt || gate->ne[2] != 1 ||
        gate->nb[0] != sizeof(float) || gate->nb[1] != (size_t) qd * sizeof(float)) {
        return false;
    }
    if (!w_o || !fuse_matvec_ok(w_o, nt, exact) || w_o->ne[0] != qd || w_o->ne[1] <= 0 || w_o->ne[1] > N_EMBD || (w_o->ne[1] % 8) != 0) return false;
    return true;
}

} // namespace

// ---------------------------------------------------------------------------------------------------------------------
// Public builders and views (same translation unit as flash_graph.cpp).
// ---------------------------------------------------------------------------------------------------------------------

// PRE node. cur [embd, nt] F32, wq / wk / wv quantised [embd, 2*nh*256 / 512 / 512], q_norm / k_norm [HEAD_D] F32.
// Returns nullptr if unsupported (the caller keeps the ggml nodes).
ggml_tensor * fuse_build_attn_pre(ggml_context * ctx0, FuseBarrier * bar, ggml_tensor * cur, ggml_tensor * w_q,
                                  ggml_tensor * w_k, ggml_tensor * w_v, ggml_tensor * q_norm, ggml_tensor * k_norm,
                                  bool exact = false) {
    if (!fuse_attn_pre_supported(cur, w_q, w_k, w_v, q_norm, k_norm, exact)) {
        return nullptr;
    }
    const int64_t nt = cur->ne[1];
    const int64_t nh = w_q->ne[1] / (2 * ATN_D);
    const AttnPreLayout L = attn_pre_layout(nt, nh);
    ggml_tensor * args[6] = {cur, w_q, w_k, w_v, q_norm, k_norm};
    return ggml_custom_4d(ctx0, GGML_TYPE_F32, L.total, 1, 1, 1, args, 6, fuse_attn_pre_op, GGML_N_TASKS_MAX, bar);
}

// PRE views. Each reproduces the ne / nb of the production tensor it replaces.
// q: AT.04 [HEAD_D, nh, nt, 1], contiguous.
ggml_tensor * fuse_attn_pre_q(ggml_context * ctx0, ggml_tensor * f, int64_t nt, int64_t nh = ATN_NH) {
    const int64_t qd = ATN_D * nh;
    const AttnPreLayout L = attn_pre_layout(nt, nh);
    return ggml_view_4d(ctx0, f, ATN_D, nh, nt, 1, ATN_D * sizeof(float), (size_t) qd * sizeof(float),
                        (size_t) qd * sizeof(float) * nt, (size_t) L.q * sizeof(float));
}

// k: AT.09 [HEAD_D, N_HEAD_KV, nt, 1], contiguous.
ggml_tensor * fuse_attn_pre_k(ggml_context * ctx0, ggml_tensor * f, int64_t nt, int64_t nh = ATN_NH) {
    const AttnPreLayout L = attn_pre_layout(nt, nh);
    return ggml_view_4d(ctx0, f, ATN_D, ATN_NKV, nt, 1, ATN_D * sizeof(float), ATN_KW * sizeof(float),
                        ATN_KW * sizeof(float) * nt, (size_t) L.k * sizeof(float));
}

// v: AT.12 reshape [HEAD_D, N_HEAD_KV, nt, 1], contiguous. The kept KV write reads view_2d(v, HEAD_D * N_HEAD_KV, nt,
// v->nb[2], 0), exactly as build_attn_qsa does with the production reshape.
ggml_tensor * fuse_attn_pre_v(ggml_context * ctx0, ggml_tensor * f, int64_t nt, int64_t nh = ATN_NH) {
    const AttnPreLayout L = attn_pre_layout(nt, nh);
    return ggml_view_4d(ctx0, f, ATN_D, ATN_NKV, nt, 1, ATN_D * sizeof(float), ATN_KW * sizeof(float),
                        ATN_KW * sizeof(float) * nt, (size_t) L.v * sizeof(float));
}

// gate: AT.11 [nh * HEAD_D, nt], contiguous (the cont_2d of the interleaved wq output's gate half).
ggml_tensor * fuse_attn_pre_gate(ggml_context * ctx0, ggml_tensor * f, int64_t nt, int64_t nh = ATN_NH) {
    const int64_t qd = ATN_D * nh;
    const AttnPreLayout L = attn_pre_layout(nt, nh);
    return ggml_view_2d(ctx0, f, qd, nt, (size_t) qd * sizeof(float), (size_t) L.g * sizeof(float));
}

// POST node. att: kqv_out [qd, nt] contiguous (AT.28), gate: fuse_attn_pre_gate, wo: attn_output weight
// [qd, embd]. Returns nullptr if unsupported.
ggml_tensor * fuse_build_attn_post(ggml_context * ctx0, FuseBarrier * bar, ggml_tensor * att, ggml_tensor * gate,
                                   ggml_tensor * w_o, bool exact = false) {
    if (!fuse_attn_post_supported(att, gate, w_o, exact)) {
        return nullptr;
    }
    const int64_t nt = att->ne[1];
    const int64_t embd = w_o->ne[1];
    ggml_tensor * args[3] = {att, gate, w_o};
    return ggml_custom_4d(ctx0, GGML_TYPE_F32, embd, nt, 1, 1, args, 3, fuse_attn_post_op, GGML_N_TASKS_MAX, bar);
}

// ---------------------------------------------------------------------------------------------------------------------
// Model-free check.
// ---------------------------------------------------------------------------------------------------------------------

namespace {

// Bitwise equality of two F32 tensors element by element (strides read from each tensor).
bool attn_same_bits(const ggml_tensor * a, const ggml_tensor * b) {
    for (int d = 0; d < 4; ++d) {
        if (a->ne[d] != b->ne[d]) return false;
    }
    for (int64_t i3 = 0; i3 < a->ne[3]; ++i3)
    for (int64_t i2 = 0; i2 < a->ne[2]; ++i2)
    for (int64_t i1 = 0; i1 < a->ne[1]; ++i1)
    for (int64_t i0 = 0; i0 < a->ne[0]; ++i0) {
        const char * pa = (const char *) a->data + i0 * a->nb[0] + i1 * a->nb[1] + i2 * a->nb[2] + i3 * a->nb[3];
        const char * pb = (const char *) b->data + i0 * b->nb[0] + i1 * b->nb[1] + i2 * b->nb[2] + i3 * b->nb[3];
        uint32_t xa = 0, xb = 0;
        std::memcpy(&xa, pa, sizeof(float));
        std::memcpy(&xb, pb, sizeof(float));
        if (xa != xb || (xa & 0x7f800000u) == 0x7f800000u) return false; // reject matching NaNs and infinities
    }
    return true;
}

// build_layer_attn's rope_multi call, as written there (applied to both reference and fused views).
ggml_tensor * attn_ref_rope(ggml_context * ctx, ggml_tensor * x, ggml_tensor * pos) {
    int sections[4] = {11, 11, 10, 0};
    return ggml_rope_multi(ctx, x, pos, nullptr, N_ROT, sections, ROPE_TYPE, N_CTX_ORIG, FREQ_BASE, FREQ_SCALE,
                           EXT_FACTOR, ATTN_FACTOR, BETA_FAST, BETA_SLOW);
}

} // namespace

// Compares PRE + POST against the node sequence of build_layer_attn at both Flash (2560, 24 heads)
// and Qwen4-35B-A3B (2048, 16 heads) shapes. Bitwise on all replaced outputs and views.
int fg_selftest_fuse_attn(int nth) {
    struct Case { int64_t nt, embd, nh; ggml_type t_q, t_k, t_v, t_o; };
    const Case cases[] = {
        {1, N_EMBD, ATN_NH, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0},
        {1, N_EMBD, ATN_NH, GGML_TYPE_Q6_K, GGML_TYPE_Q6_K, GGML_TYPE_Q6_K, GGML_TYPE_Q6_K},
        {3, N_EMBD, ATN_NH, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0},
        {3, N_EMBD, ATN_NH, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0},
        {1, 2048,   16,     GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0},
        {3, 2048,   16,     GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0},
    };
    int fails = 0;
    for (const Case & cs : cases) {
        const int64_t nt = cs.nt, embd = cs.embd, nh = cs.nh;
        const int64_t qd = ATN_D * nh, qw = 2 * qd;
        // weights total < 60 MB at production shapes; activations are a few MB
        const size_t mem = (size_t) 128 << 20;
        std::vector<uint8_t> buf(mem);
        ggml_init_params ip = {mem, buf.data(), false};
        ggml_context * ctx = ggml_init(ip);
        uint64_t s = 0x2545F4914F6CDD1Dull ^ (uint64_t) nt;
        auto rnd = [&]() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (float) ((s >> 11) * (1.0 / 9007199254740992.0)) * 2.0f - 1.0f; };
        auto fill = [&](ggml_tensor * t, float amp, float bias) {
            for (int64_t i = 0; i < ggml_nelements(t); ++i) ((float *) t->data)[i] = rnd() * amp + bias;
        };
        // n rows of k values (ne0 = k, ne1 = n) of type ty, quantised row by row (keeps the temporary small)
        auto mat = [&](ggml_type ty, int64_t k, int64_t n, float amp) {
            ggml_tensor * t = ggml_new_tensor_2d(ctx, ty, k, n);
            std::vector<float> row((size_t) k);
            for (int64_t r = 0; r < n; ++r) {
                for (auto & v : row) v = rnd() * amp;
                ggml_quantize_chunk(ty, row.data(), (char *) t->data + r * t->nb[1], 0, 1, k, nullptr);
            }
            return t;
        };

        ggml_tensor * cur = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, embd, nt);
        fill(cur, 1.0f, 0.0f);
        ggml_tensor * att = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, qd, nt);   // stands in for AT.28
        fill(att, 1.0f, 0.0f);
        ggml_tensor * wq = mat(cs.t_q, embd, qw, 0.05f);
        ggml_tensor * wk = mat(cs.t_k, embd, ATN_KW, 0.05f);
        ggml_tensor * wv = mat(cs.t_v, embd, ATN_KW, 0.05f);
        ggml_tensor * wo = mat(cs.t_o, qd, embd, 0.05f);
        ggml_tensor * qnw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, HEAD_D);
        fill(qnw, 0.1f, 1.0f);
        ggml_tensor * knw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, HEAD_D);
        fill(knw, 0.1f, 1.0f);
        ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4 * nt);   // 4 mrope positions per token
        for (int64_t i = 0; i < 4 * nt; ++i) ((int32_t *) pos->data)[i] = (int32_t) (100 + i / 4);

        // reference: build_layer_attn, node for node (AT.01-AT.04, AT.05, AT.06-AT.09, AT.10-AT.12, AT.13-AT.14, AT.29-31)
        ggml_cgraph * gr = ggml_new_graph(ctx);
        ggml_tensor * qf_r = ggml_mul_mat(ctx, wq, cur);                                       // AT.01 Qcur_full
        ggml_tensor * qv_r = ggml_view_3d(ctx, qf_r, HEAD_D, nh, nt, ATN_D * 2 * sizeof(float),
                                          ATN_D * 2 * nh * sizeof(float), 0);                  // AT.02
        ggml_tensor * qn_r = ggml_mul(ctx, ggml_rms_norm(ctx, qv_r, EPS), qnw);                // AT.03-AT.04
        ggml_tensor * kr_raw = ggml_mul_mat(ctx, wk, cur);                                     // AT.05 Kcur
        ggml_tensor * k3_r = ggml_reshape_3d(ctx, kr_raw, HEAD_D, N_HEAD_KV, nt);             // AT.07
        ggml_tensor * kn_r = ggml_mul(ctx, ggml_rms_norm(ctx, k3_r, EPS), knw);                // AT.08-AT.09
        ggml_tensor * vr_raw = ggml_mul_mat(ctx, wv, cur);                                     // AT.06 Vcur
        ggml_tensor * v3_r = ggml_reshape_3d(ctx, vr_raw, HEAD_D, N_HEAD_KV, nt);             // AT.12
        ggml_tensor * gv_r = ggml_view_3d(ctx, qf_r, HEAD_D, nh, nt, ATN_D * 2 * sizeof(float),
                                          ATN_D * 2 * nh * sizeof(float), ATN_D * sizeof(float)); // AT.10
        ggml_tensor * g_r = ggml_cont_2d(ctx, gv_r, qd, nt);                                   // AT.11
        ggml_tensor * qr_r = attn_ref_rope(ctx, qn_r, pos);                                    // AT.13 (kept)
        ggml_tensor * kc_r = attn_ref_rope(ctx, kn_r, pos);                                    // AT.14 (kept)
        ggml_tensor * vc_r = ggml_view_2d(ctx, v3_r, ATN_KW, nt, v3_r->nb[2], 0);              // AT.17 (KV write input)
        ggml_tensor * sg_r = ggml_sigmoid(ctx, g_r);                                           // AT.29
        ggml_tensor * gm_r = ggml_mul(ctx, att, sg_r);                                         // AT.30
        ggml_tensor * out_r = ggml_mul_mat(ctx, wo, gm_r);                                     // AT.31
        ggml_build_forward_expand(gr, qn_r);
        ggml_build_forward_expand(gr, kn_r);
        ggml_build_forward_expand(gr, v3_r);
        ggml_build_forward_expand(gr, g_r);
        ggml_build_forward_expand(gr, qr_r);
        ggml_build_forward_expand(gr, kc_r);
        ggml_build_forward_expand(gr, vc_r);
        ggml_build_forward_expand(gr, out_r);

        // fused: PRE, the kept views and rope, POST
        FuseBarrier bar_pre, bar_post;
        ggml_tensor * f = fuse_build_attn_pre(ctx, &bar_pre, cur, wq, wk, wv, qnw, knw);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_tensor * qn_f = nullptr, * kn_f = nullptr, * v3_f = nullptr, * g_f = nullptr;
        ggml_tensor * qr_f = nullptr, * kc_f = nullptr, * vc_f = nullptr, * out_f = nullptr;
        if (f) {
            qn_f = fuse_attn_pre_q(ctx, f, nt, nh);
            kn_f = fuse_attn_pre_k(ctx, f, nt, nh);
            v3_f = fuse_attn_pre_v(ctx, f, nt, nh);
            g_f  = fuse_attn_pre_gate(ctx, f, nt, nh);
            qr_f = attn_ref_rope(ctx, qn_f, pos);
            kc_f = attn_ref_rope(ctx, kn_f, pos);
            vc_f = ggml_view_2d(ctx, v3_f, ATN_KW, nt, v3_f->nb[2], 0);
            out_f = fuse_build_attn_post(ctx, &bar_post, att, g_f, wo);
        }
        if (!f || !out_f) {
            std::fprintf(stderr, "fg_selftest_fuse_attn nth %d tokens %d (wq %s, wk %s, wv %s, wo %s): unsupported "
                         "(matvec routing or shapes), FAIL\n", nth, (int) nt, ggml_type_name(cs.t_q),
                         ggml_type_name(cs.t_k), ggml_type_name(cs.t_v), ggml_type_name(cs.t_o));
            ++fails;
            ggml_free(ctx);
            continue;
        }
        ggml_build_forward_expand(gf, qn_f);
        ggml_build_forward_expand(gf, kn_f);
        ggml_build_forward_expand(gf, v3_f);
        ggml_build_forward_expand(gf, g_f);
        ggml_build_forward_expand(gf, qr_f);
        ggml_build_forward_expand(gf, kc_f);
        ggml_build_forward_expand(gf, vc_f);
        ggml_build_forward_expand(gf, out_f);

        if (ggml_graph_compute_with_ctx(ctx, gr, nth) != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr, "fg_selftest_fuse_attn: gr compute failed\n");
            ggml_free(ctx);
            return 1;
        }
        if (ggml_graph_compute_with_ctx(ctx, gf, nth) != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr, "fg_selftest_fuse_attn: gf compute failed\n");
            ggml_free(ctx);
            return 1;
        }

        const bool ok_q  = attn_same_bits(qn_r, qn_f);
        const bool ok_k  = attn_same_bits(kn_r, kn_f);
        const bool ok_v  = attn_same_bits(v3_r, v3_f);
        const bool ok_g  = attn_same_bits(g_r, g_f);
        const bool ok_rq = attn_same_bits(qr_r, qr_f);
        const bool ok_rk = attn_same_bits(kc_r, kc_f);
        const bool ok_vc = attn_same_bits(vc_r, vc_f);
        const bool ok_o  = attn_same_bits(out_r, out_f);
        const bool ok = ok_q && ok_k && ok_v && ok_g && ok_rq && ok_rk && ok_vc && ok_o;
        std::fprintf(stderr,
                     "fg_selftest_fuse_attn nth %d tokens %d (wq %s, wk %s, wv %s, wo %s): bitwise %d "
                     "(q %d k %d v %d gate %d rope_q %d rope_k %d v_view %d attn_out %d)\n",
                     nth, (int) nt, ggml_type_name(cs.t_q), ggml_type_name(cs.t_k), ggml_type_name(cs.t_v),
                     ggml_type_name(cs.t_o), (int) ok, (int) ok_q, (int) ok_k, (int) ok_v, (int) ok_g, (int) ok_rq,
                     (int) ok_rk, (int) ok_vc, (int) ok_o);
        if (!ok) ++fails;

#if defined(__ARM_NEON)
        // Also verify fast NEON mode (bar->param == 1).
        {
            FuseBarrier bp_fast, bo_fast;
            bp_fast.param = 1;
            bo_fast.param = 1;
            ggml_tensor * f2 = fuse_build_attn_pre(ctx, &bp_fast, cur, wq, wk, wv, qnw, knw);
            ggml_tensor * g2 = fuse_attn_pre_gate(ctx, f2, nt, nh);
            ggml_tensor * o2 = fuse_build_attn_post(ctx, &bo_fast, att, g2, wo);
            ggml_cgraph * gf2 = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf2, o2);
            if (ggml_graph_compute_with_ctx(ctx, gf2, nth) != GGML_STATUS_SUCCESS) {
                std::fprintf(stderr, "fg_selftest_fuse_attn: gf2 compute failed\n");
                ggml_free(ctx);
                return 1;
            }
            double max_o = 0.0;
            for (int64_t i = 0; i < ggml_nelements(out_r); ++i) {
                const float ref = ((const float *) out_r->data)[i];
                const float candidate = ((const float *) o2->data)[i];
                if (!std::isfinite(ref) || !std::isfinite(candidate)) {
                    max_o = INFINITY;
                    break;
                }
                max_o = std::max(max_o, std::fabs((double) candidate - ref));
            }
            const bool ok_fast = max_o < 1e-4;
            std::fprintf(stderr, "fg_selftest_fuse_attn fast NEON nth %d tokens %d: ok %d (max_o %.3e)\n",
                         nth, (int) nt, (int) ok_fast, max_o);
            if (!ok_fast) ++fails;
        }
#endif
        ggml_free(ctx);
    }
    return fails == 0 ? 0 : 1;
}
