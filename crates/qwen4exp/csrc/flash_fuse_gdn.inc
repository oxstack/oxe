#include "tsunami_d_asm.inc"

// flash_fuse_gdn.inc: fused decode phases P3 (GDN pre) and P4 (GDN post) for the Flash decode graph, one ggml custom
// node each. #included by flash_graph.cpp at file scope, after flash_fuse_hc.inc and flash_fuse_ffn.inc (uses
// FuseBarrier, fuse_split, fuse_quant_rows, fuse_matvec_rows, fuse_matvec_ok, ggml_vec_silu_f32, N_EMBD_R, N_EMBD_S).
// Replaces (results/m3/sc-op-inventory.md, section 2.5 and P3 / P4):
//   P3 = GDN.01-GDN.32 of build_layer_attn_linear, plus the conv state write GDN.20:
//        qkv / z / beta / alpha matvecs, beta = sigmoid(beta), gate = softplus(alpha + ssm_dt) * ssm_a,
//        conv input = concat(stored conv state, qkv row), ssm_conv, silu, q / k: rms_norm(EPS/128) * (1/sqrt(128)),
//        conv state <- last SSM_CONV-1 columns of the conv input.
//        The GDN op GDN.33 (ggml_gated_delta_net) stays a ggml node and reads P3's views.
//   P4 = GDN.34-GDN.44: gated norm ((rms_norm(attn) * ssm_norm) * sigmoid(z)) and the ssm_out matvec, plus the ssm
//        state write GDN.37 (new_state -> ssm state rows).
//
// Numerics (results/m3/sc-ggml-numerics.md): matvec = weight type's vec_dot with nrc = 1 per (row, column) on the
// activation quantised once per distinct vec_dot_type (fuse_quant_rows / fuse_matvec_rows of flash_fuse_ffn.inc);
// elementwise ops use the op's own formula (libm expf / log1pf; ggml_vec_silu_f32 with chunk bounds on multiples of 4);
// the rms / l2 reductions run one thread per row, a sequential double sum in element order. ssm_conv is the
// ggml_compute_forward_ssm_conv_f32 loop in tap order (see GdnConv).
//
// Routing predicate (fuse_matvec_ok, flash_fuse_ffn.inc): nrows == 1 types, or nt odd for nrows == 2 types. Additionally
// nt <= GDN_MAX_NT (= 7): the tiled kernel of production starts at nt >= 8 for K-quant weights (flash_fuse_hc.inc notes).
//
// Threads and scratch: all nth threads of a custom node run the op with (ith, nth); every step is split over threads
// and dependent steps are separated by FuseBarrier::wait(nth). Every thread reaches every barrier. Scratch is
// process-wide static storage sized for GDN_MAX_TOK tokens (one fused GDN node runs at a time, as for P1 / P5 / P6).
//
// ---------------------------------------------------------------------------------------------------------------------
// P3 (fuse_build_gdn_pre): custom node, dst = F32 [total, 1], total = gdn_pre_layout(nt).total floats.
//   srcs: {cur [N_EMBD, nt], conv_rows [N_EMBD_R, 1] (state row 0, read in place and overwritten), w_qkv, w_z, w_beta,
//          w_alpha, ssm_conv1d [SSM_CONV, CONV_CH], ssm_dt [SSM_VH], ssm_a [SSM_VH]}, userdata = FuseBarrier *.
//   Regions (F32, each holds nt tokens back to back; byte offset = 4 * float offset). L = gdn_pre_layout(nt):
//     conv  [0, CONV_CH nt)        silu(ssm_conv) output, [CONV_CH, nt] (= production conv_output_silu)
//                                  v view = offset 2*GDN_QK floats in each token row, nb1 = 512, nb2 = CONV_CH*4
//     q     L.q, [SSM_D, SSM_KH, nt]  nb = {4, 512, 8192}   (q_conv_predelta, contiguous)
//     k     L.k, [SSM_D, SSM_KH, nt]  nb = {4, 512, 8192}   (k_conv_predelta, contiguous)
//     z     L.z, [GDN_V, nt]          nb = {4, 24576}       (z, flat; P4 views it as [SSM_D, SSM_VH, nt])
//     gate  L.g, [1, SSM_VH, nt]      nb = {4, 4, 192}      (contiguous, as the GDN op requires)
//     beta  L.b, [1, SSM_VH, nt]      nb = {4, 4, 192}
//   Views (fuse_gdn_pre_q/k/v/z/gate/beta) give exactly the ne / nb of the production tensors they replace.
//
//   Steps (5 barriers):
//     S0  quantise cur per distinct vec_dot_type of the 4 matvec weights (block-split)                 | barrier 1
//     S1  matvec rows over the combined row space [0, 16480): qkv 10240 (-> g_gdn_qkv), z 6144 (-> z region),
//         beta 48 (-> g_gdn_braw), alpha 48 (-> g_gdn_araw); each (row, token) = vec_dot over K = N_EMBD    | barrier 2
//     S2  (a) conv input per channel: cin[ch][0..2] = conv state (old values), cin[ch][3+t] = qkv[t][ch]
//         (b) per (token, head): beta = sigmoid(braw), gate = softplus(araw + dt[h]) * a[h]                | barrier 3
//         The old conv state is read only in S2.
//     S3  ssm_conv per channel -> g_gdn_craw; conv state write: state[ch][j] = cin[ch][nt + j]  | barrier 4
//         (the write is after barrier 3, i.e. after every thread's read of the old state)
//     S4  silu over the flat nt*CONV_CH array, chunk bounds multiples of 4 -> conv region                    | barrier 5
//     S5  q / k rows (2 * SSM_KH * nt): rms_norm with eps EPS/128, then * (1/sqrt(128)), one thread per row
//
// P4 (fuse_build_gdn_post): custom node, dst = F32 [N_EMBD, nt] contiguous = linear_attn_out.
//   srcs: {attn [SSM_D, SSM_VH, nt] view of the GDN result (nb 512, 24576), new_state [SSM_D, SSM_D, SSM_VH, 1] view
//          of the GDN result (nb 512, 65536), z [GDN_V, nt] (P3 z region), ssm_norm [SSM_D], ssm_out [GDN_V, N_EMBD],
//          state target [N_EMBD_S, 1] (view of the stored ssm state, written here)}, userdata = FuseBarrier *.
//   Steps (3 barriers):
//     S0  rms scale per (token, head) row (sequential double sum, eps EPS) ; ssm state write: new_state rows
//         (head, j) -> state rows 128 floats each (GDN.37, bytes as ggml_cpy)                              | barrier 1
//     S1  gated[t][h][d] = ((attn * rs) * ssm_norm[d]) * sigmoid(z[t][h][d])   (graph order)               | barrier 2
//     S2  quantise gated per token to vec_dot_type(ssm_out) (block-split)                                   | barrier 3
//     S3  ssm_out rows (N_EMBD): vec_dot over K = GDN_V per (row, token) into dst
//
// Caller side (per GDN layer, nt = cur->ne[1]; conv_rows = the build_rs view of r_l, as build_conv_state_at takes it;
// only valid under opts.rs_view with rs_z < 0, where build_rs returns exactly that view):
//   ggml_tensor * f = fuse_build_gdn_pre(ctx0, bar3, cur, conv_rows, wqkv, wqkv_gate, ssm_beta, ssm_alpha,
//                                        ssm_conv1d, ssm_dt, ssm_a);                                      // nullptr: keep nodes
//   q = fuse_gdn_pre_q(ctx0, f, nt); k = fuse_gdn_pre_k(...); v = fuse_gdn_pre_v(...);
//   gate = fuse_gdn_pre_gate(...); beta = fuse_gdn_pre_beta(...); z = fuse_gdn_pre_z(...);
//   state = reshape_4d(build_rs(ssm_states_all, N_EMBD_S), SSM_D, SSM_D, SSM_VH, 1);
//   result = ggml_gated_delta_net(ctx0, q, k, v, gate, beta, state, 1);                                    // unchanged
//   attn = fuse_gdn_attn_view(ctx0, result, nt); ns = fuse_gdn_state_view(ctx0, result, nt);
//   lin = fuse_build_gdn_post(ctx0, bar4, attn, ns, z, L.ssm_norm, L.ssm_out,
//                             fuse_gdn_state_target(ctx0, ssm_states_all));                              // nullptr: keep nodes
// ---------------------------------------------------------------------------------------------------------------------

namespace {

constexpr int64_t GDN_MAX_TOK = FG_GRAPH_SLOTS;         // scratch sized for this many tokens
constexpr int64_t GDN_MAX_NT = GDN_MAX_TOK; // matvec routing (repacked up to 16 lanes in chunks of 8)
constexpr int64_t GDN_QK = SSM_D * SSM_KH;  // 2048: q (and k) width inside the conv output
constexpr int64_t GDN_V = SSM_D * SSM_VH;   // 6144: v width, z width, gated-output width
constexpr int64_t GDN_NS = SSM_CONV - 1;    // 3: conv state columns per channel

static_assert(GDN_NS == 3, "conv state layout");
static_assert(CONV_CH % 4 == 0, "silu chunks rely on CONV_CH % 4 == 0 (every row takes the NEON groups)");

// P3 output layout in floats (region offsets for nt tokens and vh value heads).
struct GdnPreLayout {
    int64_t conv, q, k, z, g, b, total;
};

GdnPreLayout gdn_pre_layout(int64_t nt, int64_t vh = SSM_VH) {
    const int64_t v_dim = SSM_D * vh;
    const int64_t conv_ch = 2 * GDN_QK + v_dim;
    GdnPreLayout L;
    L.conv = 0;
    L.q = L.conv + conv_ch * nt;
    L.k = L.q + GDN_QK * nt;
    L.z = L.k + GDN_QK * nt;
    L.g = L.z + v_dim * nt;
    L.b = L.g + vh * nt;
    L.total = L.b + vh * nt;
    return L;
}

// Scratch (process-wide, see the header comment).
alignas(64) float   g_gdn_qkv[GDN_MAX_TOK * CONV_CH];                   // qkv matvec output [CONV_CH, nt]
alignas(64) float   g_gdn_braw[GDN_MAX_TOK * SSM_VH];                   // beta matvec output [SSM_VH, nt]
alignas(64) float   g_gdn_araw[GDN_MAX_TOK * SSM_VH];                   // alpha matvec output [SSM_VH, nt]
alignas(64) float   g_gdn_cin[CONV_CH * (GDN_NS + GDN_MAX_TOK)];        // conv input, [GDN_NS + nt] per channel
alignas(64) float   g_gdn_craw[GDN_MAX_TOK * CONV_CH];                  // ssm_conv output before silu [CONV_CH, nt]
alignas(64) uint8_t g_gdn_q[4][GDN_MAX_TOK * N_EMBD * sizeof(float)];   // cur quantised per matvec weight slot
alignas(64) float   g_gdn_rs[GDN_MAX_TOK * SSM_VH];                     // P4 rms scale per (token, head)
alignas(64) float   g_gdn_gated[GDN_MAX_TOK * GDN_V];                   // P4 gated output [GDN_V, nt]
alignas(64) uint8_t g_gdn_qo[GDN_MAX_TOK * GDN_V * sizeof(float)];      // P4 gated output quantised for ssm_out

// ggml_compute_forward_rms_norm_f32 for one row: scale = 1 / sqrtf(mean + eps), mean = (float)(sum / n) with the
// sum in double, sequential in element order (one thread per row).
inline float gdn_rms_scale(const float * x, int64_t n, float eps) {
    double sum = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        sum += (double) (x[i] * x[i]);
    }
    const float mean = (float) (sum / (double) n);
    return 1.0f / sqrtf(mean + eps);
}

// Matvec output rows are computed with fuse_matvec_rows (flash_fuse_ffn.inc): out[t * ldo + r] for r in [r0, r1).

enum class GdnConvMode { Sequential, Fma, Pairwise, Unsupported };

// Share the exact arithmetic between the probe and both linear and tree windows.
template<GdnConvMode mode>
struct GdnConv {
#if defined(__GNUC__) && !defined(__clang__)
    __attribute__((optimize("fp-contract=off")))
#endif
    float operator()(const float * x, const float * w) const {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
        static_assert(SSM_CONV == 4);
        if constexpr (mode == GdnConvMode::Fma) {
            float sum = 0.0f;
            for (int i = 0; i < 4; ++i) sum = fmaf(x[i], w[i], sum);
            return sum;
        } else if constexpr (mode == GdnConvMode::Pairwise) {
            return (x[0]*w[0] + x[1]*w[1]) + (x[2]*w[2] + x[3]*w[3]);
        } else {
            float sum = 0.0f;
            for (int i = 0; i < 4; ++i) sum += x[i] * w[i];
            return sum;
        }
    }
};

// Contraction depends on the compiler that built the linked ggml CPU archive.
// Probe at graph construction, before entering any custom-op worker pool.
static GdnConvMode ggml_ssm_conv_mode() {
    static const GdnConvMode mode = [] {
        // Sequential, FMA and pairwise give 0x3f4a3d70, 0x3f4a3d71 and 0x3f4a3d72.
        const float x[] = {1.0f, 0.7f, -1.0f, -0.7f};
        const float w[] = {1.0f, 1.0f, 0.7f, 0.3f};
        ggml_context * ctx = ggml_init({16 * 1024, nullptr, false});
        if (!ctx) return GdnConvMode::Unsupported;
        auto * input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, SSM_CONV, 1, 1);
        auto * weight = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, SSM_CONV, 1);
        memcpy(input->data, x, sizeof(x));
        memcpy(weight->data, w, sizeof(w));
        auto * out = ggml_ssm_conv(ctx, input, weight);
        auto * graph = ggml_new_graph_custom(ctx, 4, false);
        ggml_build_forward_expand(graph, out);
        GdnConvMode result = GdnConvMode::Unsupported;
        if (ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS) {
            const float seq = GdnConv<GdnConvMode::Sequential>{}(x, w);
            const float fma = GdnConv<GdnConvMode::Fma>{}(x, w);
            const float pair = GdnConv<GdnConvMode::Pairwise>{}(x, w);
            if (seq != fma && seq != pair && fma != pair) {
                if (memcmp(out->data, &seq, sizeof(float)) == 0) result = GdnConvMode::Sequential;
                if (memcmp(out->data, &fma, sizeof(float)) == 0) result = GdnConvMode::Fma;
                if (memcmp(out->data, &pair, sizeof(float)) == 0) result = GdnConvMode::Pairwise;
            }
        }
        ggml_free(ctx);
        return result;
    }();
    return mode;
}

// The P3 custom op. src: see the header comment.
void fuse_gdn_pre_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    FuseBarrier * bar = (FuseBarrier *) ud;
    const ggml_tensor * cur  = dst->src[0];
    const ggml_tensor * crow = dst->src[1];
    const ggml_tensor * w[4] = {dst->src[2], dst->src[3], dst->src[4], dst->src[5]}; // qkv, z, beta, alpha
    const ggml_tensor * cw  = dst->src[6];
    const ggml_tensor * dtw = dst->src[7];
    const ggml_tensor * aw  = dst->src[8];

    const int64_t nt_full = cur->ne[1];
    const int64_t nt = (bar && bar->active_lanes)
        ? std::min<int64_t>(nt_full, std::max<int64_t>(1, bar->active_lanes->load(std::memory_order_relaxed)))
        : nt_full;
    const int64_t embd = cur->ne[0];
    const int64_t vh = w[2]->ne[1];
    const int64_t v_dim = SSM_D * vh;
    const int64_t conv_ch = 2 * GDN_QK + v_dim;
    const GdnPreLayout L = gdn_pre_layout(nt_full, vh);
    const bool save_cin = dst->ne[0] > L.total;
    float *       out  = (float *) dst->data;
    float *       st   = (float *) crow->data;   // conv state rows, state(j, ch) = st[ch * GDN_NS + j]
    const float * cwf  = (const float *) cw->data;
    const float * dtv  = (const float *) dtw->data;
    const float * av   = (const float *) aw->data;
    const int64_t ncs  = GDN_NS + nt_full;
    float *       cin_buf = save_cin ? (out + L.total) : g_gdn_cin;
    int64_t lo = 0, hi = 0;

    // matvec weights: quantised operand per distinct vec_dot_type (qs[i] = slot holding weight i's operand)
    ggml_type vd[4];
    int qs[4];
    for (int i = 0; i < 4; ++i) {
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
    if (bar && bar->param == 1 && nt <= GDN_MAX_TOK) {
        // ZERO-BARRIER NEON megakernel P3:
        // Each thread quantises cur [embd, nt] into L1 thread-local buffer, computes its own disjoint heads
        // of wqkv -> conv1d -> SiLU -> Q/K L2-norm completely inside L1 (zero g_gdn_qkv DRAM traffic!),
        // plus its own rows of wqkv_gate (z) and ssm_beta/ssm_alpha -> sigmoid/softplus. ZERO internal barriers!
        thread_local std::vector<char> lq[4];
        size_t qst_l[4] = {};
        for (int i = 0; i < 4; ++i) {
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

        // 1. wqkv + conv1d + SiLU + Q/K L2-norm per 4-head L1 tile (512 rows, 12 KiB stack -> zero DRAM roundtrip)
        const bool is_tree = (bar && bar->tree_active && *bar->tree_active && bar->tree_conv_tap);
#ifdef FG_TSUNAMI_D_ASM
        const bool decode_asm = nt == 1 && !save_cin && !is_tree && fg_tsunami_d_enabled();
#endif
        const int64_t n_heads = 2 * SSM_KH + vh;
        const float eps_l2 = EPS / (float) SSM_D;
        const float inv_l2 = 1.0f / sqrtf((float) SSM_D);
        int64_t h0 = 0, h1 = 0;
        fuse_split(n_heads, ith, nth, 1, h0, h1);
        size_t qst0 = 0;
        const char * qin0 = get_qin(0, qst0);
        constexpr int64_t HB = 4;
        alignas(64) float qkv_loc[GDN_MAX_TOK * HB * SSM_D];
        alignas(64) float hbuf[GDN_MAX_TOK * SSM_D];
        for (int64_t hb = h0; hb < h1; hb += HB) {
            const int64_t hn = std::min<int64_t>(HB, h1 - hb);
            const int64_t ldo = hn * SSM_D;
            fuse_matvec_rows_at(w[0], qin0, qst0, nt, qkv_loc, ldo, hb * SSM_D, ldo);
            for (int64_t hi_l = 0; hi_l < hn; ++hi_l) {
                const int64_t h = hb + hi_l;
                const int64_t ch_base = h * SSM_D;
                const bool is_qk = h < 2 * SSM_KH;
#ifdef FG_TSUNAMI_D_ASM
                static_assert(SSM_D == 128 && GDN_NS == 3 && SSM_CONV == 4);
                if (decode_asm) {
                    fg_gdn_decode_128(st + ch_base * 3, cwf + ch_base * 4, qkv_loc + hi_l * SSM_D,
                                      is_qk ? hbuf : out + L.conv + ch_base);
                } else
#endif
                for (int64_t d = 0; d < SSM_D; d += 4) {
                    const int64_t ch = ch_base + d;
                    const float32x4x4_t w4 = vld4q_f32(cwf + ch * 4);
                    const float32x4x3_t st3 = vld3q_f32(st + ch * 3);
                    float32x4_t s0 = st3.val[0], s1 = st3.val[1], s2 = st3.val[2];
                    if (save_cin) {
                        alignas(16) float a0[4], a1[4], a2[4];
                        vst1q_f32(a0, s0); vst1q_f32(a1, s1); vst1q_f32(a2, s2);
                        for (int k = 0; k < 4; ++k) {
                            float * cb = cin_buf + (ch + k) * ncs;
                            cb[0] = a0[k]; cb[1] = a1[k]; cb[2] = a2[k];
                        }
                    }
                    if (is_tree) {
                        float32x4_t cwin[GDN_NS + GDN_MAX_TOK];
                        cwin[0] = s0; cwin[1] = s1; cwin[2] = s2;
                        for (int64_t t = 0; t < nt; ++t) {
                            const float32x4_t x = vld1q_f32(qkv_loc + t * ldo + hi_l * SSM_D + d);
                            cwin[GDN_NS + t] = x;
                            if (save_cin) {
                                alignas(16) float xv[4];
                                vst1q_f32(xv, x);
                                for (int k = 0; k < 4; ++k) cin_buf[(ch + k) * ncs + GDN_NS + t] = xv[k];
                            }
                            const int32_t * tp = bar->tree_conv_tap[t];
                            float32x4_t acc = vmulq_f32(cwin[tp[0]], w4.val[0]);
                            acc = vfmaq_f32(acc, cwin[tp[1]], w4.val[1]);
                            acc = vfmaq_f32(acc, cwin[tp[2]], w4.val[2]);
                            acc = vfmaq_f32(acc, cwin[tp[3]], w4.val[3]);
                            const float32x4_t y = vmulq_f32(acc, fg_neon_sigmoid_f32x4(acc));
                            if (is_qk) {
                                vst1q_f32(hbuf + t * SSM_D + d, y);
                            } else {
                                vst1q_f32(out + L.conv + t * conv_ch + ch, y);
                            }
                        }
                    } else {
                        for (int64_t t = 0; t < nt; ++t) {
                            const float32x4_t x = vld1q_f32(qkv_loc + t * ldo + hi_l * SSM_D + d);
                            if (save_cin) {
                                alignas(16) float xv[4];
                                vst1q_f32(xv, x);
                                for (int k = 0; k < 4; ++k) cin_buf[(ch + k) * ncs + GDN_NS + t] = xv[k];
                            }
                            float32x4_t acc = vmulq_f32(s0, w4.val[0]);
                            acc = vfmaq_f32(acc, s1, w4.val[1]);
                            acc = vfmaq_f32(acc, s2, w4.val[2]);
                            acc = vfmaq_f32(acc, x,  w4.val[3]);
                            const float32x4_t y = vmulq_f32(acc, fg_neon_sigmoid_f32x4(acc));
                            if (is_qk) {
                                vst1q_f32(hbuf + t * SSM_D + d, y);
                            } else {
                                vst1q_f32(out + L.conv + t * conv_ch + ch, y);
                            }
                            s0 = s1; s1 = s2; s2 = x;
                        }
                    }
                    if (!save_cin) {
                        float32x4x3_t st_out;
                        st_out.val[0] = s0; st_out.val[1] = s1; st_out.val[2] = s2;
                        vst3q_f32(st + ch * 3, st_out);
                    }
                }
                if (is_qk) {
                    const bool is_q = h < SSM_KH;
                    const int64_t hk = is_q ? h : (h - SSM_KH);
                    for (int64_t t = 0; t < nt; ++t) {
                        const float * xp = hbuf + t * SSM_D;
                        float * yp = out + (is_q ? L.q : L.k) + t * GDN_QK + hk * SSM_D;
#ifdef FG_WAVE3
                        if (fg_wave3_enabled()) {
                            fg_w3_l2(xp, yp, eps_l2, inv_l2);
                            continue;
                        }
#endif
                        const double mean = fg_neon_sum_sq_f64(xp, SSM_D) / (double) SSM_D;
                        const float scale = (1.0f / sqrtf((float) mean + eps_l2)) * inv_l2;
                        const float32x4_t vs = vdupq_n_f32(scale);
                        for (int64_t d = 0; d < SSM_D; d += 4) {
                            vst1q_f32(yp + d, vmulq_f32(vld1q_f32(xp + d), vs));
                        }
                    }
                }
            }
        }

        // 2. wqkv_gate (z) directly into out + L.z
        fuse_split(v_dim, ith, nth, 8, lo, hi);
        if (hi > lo) {
            size_t qst1 = 0;
            const char * qin1 = get_qin(1, qst1);
            fuse_matvec_rows(w[1], qin1, qst1, nt, out + L.z, v_dim, lo, hi);
        }

        // 3. ssm_beta + ssm_alpha + sigmoid / softplus directly into out + L.b / out + L.g
        const int64_t align_ba = std::max<int64_t>(
            fg_is_repacked(w[2]) ? repack_nr_group(w[2]->type) : 1,
            fg_is_repacked(w[3]) ? repack_nr_group(w[3]->type) : 1);
        fuse_split(vh, ith, nth, align_ba, lo, hi);
        if (hi > lo) {
            const int64_t nc = hi - lo;
            alignas(64) float braw_l[GDN_MAX_TOK * SSM_VH];
            alignas(64) float araw_l[GDN_MAX_TOK * SSM_VH];
            size_t qst2 = 0, qst3 = 0;
            const char * qin2 = get_qin(2, qst2);
            const char * qin3 = get_qin(3, qst3);
            fuse_matvec_rows_at(w[2], qin2, qst2, nt, braw_l, nc, lo, nc);
            fuse_matvec_rows_at(w[3], qin3, qst3, nt, araw_l, nc, lo, nc);
            for (int64_t t = 0; t < nt; ++t) {
                for (int64_t j = 0; j < nc; ++j) {
                    const int64_t h = lo + j;
                    const float braw = braw_l[t * nc + j];
                    out[L.b + t * vh + h] = 1.f / (1.f + expf(-braw));
                    const float ab = araw_l[t * nc + j] + dtv[h];
                    const float sp = (ab > 20.0f) ? ab : log1pf(expf(ab));
                    out[L.g + t * vh + h] = sp * av[h];
                }
            }
        }
        return;
    }
#endif

    // S0: quantise cur (block-split) once per distinct vec_dot_type
    for (int i = 0; i < 4; ++i) {
        if (qs[i] == i && vd[i] != GGML_TYPE_F32) {
            fuse_quant_rows(vd[i], (const char *) cur->data, cur->nb[1], nt, embd, (char *) g_gdn_q[i],
                            ggml_row_size(vd[i], embd), ith, nth);
        }
    }
    bar->wait(ith, nth); // barrier 1

    // S1: matvec rows over the combined row space: qkv | z | beta | alpha (aligned to 8 for repacked i8mm)
    const int64_t gs[5] = {0, conv_ch, conv_ch + v_dim, conv_ch + v_dim + vh, conv_ch + v_dim + 2 * vh};
    fuse_split(gs[4], ith, nth, 8, lo, hi);
    for (int g = 0; g < 4; ++g) {
        const int64_t a0 = std::max(lo, gs[g]);
        const int64_t a1 = std::min(hi, gs[g + 1]);
        if (a0 >= a1) continue;
        const bool f32 = vd[g] == GGML_TYPE_F32;
        const char * qin = f32 ? (const char *) cur->data : (const char *) g_gdn_q[qs[g]];
        const size_t qst = f32 ? cur->nb[1] : ggml_row_size(vd[g], embd);
        float * o = nullptr;
        int64_t ldo = 0;
        switch (g) {
            case 0:  o = g_gdn_qkv;  ldo = conv_ch; break;
            case 1:  o = out + L.z;  ldo = v_dim;   break;
            case 2:  o = g_gdn_braw; ldo = vh;      break;
            default: o = g_gdn_araw; ldo = vh;      break;
        }
        fuse_matvec_rows(w[g], qin, qst, nt, o, ldo, a0 - gs[g], a1 - gs[g]);
    }
    bar->wait(ith, nth); // barrier 2

    // S2a: conv input. Reads the OLD conv state (rows st), which S3 overwrites after barrier 3 (unless save_cin/verify).
    fuse_split(conv_ch, ith, nth, 1, lo, hi);
    for (int64_t ch = lo; ch < hi; ++ch) {
        float * c = cin_buf + ch * ncs;
        for (int64_t k = 0; k < GDN_NS; ++k) c[k] = st[ch * GDN_NS + k];
        for (int64_t t = 0; t < nt; ++t) c[GDN_NS + t] = g_gdn_qkv[t * conv_ch + ch];
    }
    // S2b: beta = sigmoid(beta_raw); gate = softplus(alpha_raw + dt) * a, per (token, head); element e = t * vh + h
    fuse_split(nt * vh, ith, nth, 1, lo, hi);
    for (int64_t e = lo; e < hi; ++e) {
        const int64_t h = e % vh;
        const float braw = g_gdn_braw[e];
        out[L.b + e] = 1.f / (1.f + expf(-braw));                          // ggml sigmoid
        const float ab = g_gdn_araw[e] + dtv[h];                          // ggml add (alpha + ssm_dt)
        const float sp = (ab > 20.0f) ? ab : log1pf(expf(ab));           // ggml softplus
        out[L.g + e] = sp * av[h];                                        // ggml mul (* ssm_a)
    }
    bar->wait(ith, nth); // barrier 3

    // S3: ssm_conv in tap order, and the
    // conv state write (GDN.20) when !save_cin: state[ch][j] = cin[ch][nt + j].
    const bool is_tree_sc = (bar && bar->tree_active && *bar->tree_active && bar->tree_conv_tap);
    fuse_split(conv_ch, ith, nth, 1, lo, hi);
    auto convolve = [&](auto conv) {
        for (int64_t ch = lo; ch < hi; ++ch) {
            const float * c  = cin_buf + ch * ncs;
            const float * wt = cwf + ch * SSM_CONV;
            for (int64_t t = 0; t < nt; ++t) {
                if (is_tree_sc) {
                    const int32_t * tp = bar->tree_conv_tap[t];
                    const float taps[] = {c[tp[0]], c[tp[1]], c[tp[2]], c[tp[3]]};
                    g_gdn_craw[t * conv_ch + ch] = conv(taps, wt);
                } else {
                    g_gdn_craw[t * conv_ch + ch] = conv(c + t, wt);
                }
            }
            if (!save_cin) {
                for (int64_t j = 0; j < GDN_NS; ++j) {
                    st[ch * GDN_NS + j] = c[nt + j];
                }
            }
        }
    };
    switch (ggml_ssm_conv_mode()) {
        case GdnConvMode::Sequential: convolve(GdnConv<GdnConvMode::Sequential>{}); break;
        case GdnConvMode::Fma:        convolve(GdnConv<GdnConvMode::Fma>{}); break;
        case GdnConvMode::Pairwise:   convolve(GdnConv<GdnConvMode::Pairwise>{}); break;
        case GdnConvMode::Unsupported: GGML_ABORT("unsupported ggml SSM convolution");
    }
    bar->wait(ith, nth); // barrier 4

    // S4: silu over the flat [nt, conv_ch] array (ggml_vec_silu_f32 per row in production; conv_ch % 4 == 0, so the
    // chunk bounds on multiples of 4 give the same NEON groups and no scalar tail)
    fuse_split(nt * conv_ch, ith, nth, 4, lo, hi);
    if (hi > lo) {
        ggml_vec_silu_f32((int) (hi - lo), out + L.conv + lo, g_gdn_craw + lo);
    }
    bar->wait(ith, nth); // barrier 5

    // S5: q and k. build_gdn_l2_norm: rms_norm(x, EPS / n) then ggml_scale by 1 / sqrtf(n) (two float products).
    // Row r: kind = r / (SSM_KH * nt) (0 = q, 1 = k), then token and head.
    const int64_t NRW = 2 * SSM_KH * nt;
    const float eps = EPS / (float) SSM_D;                 // EPS / n, float division as in the graph
    const float inv = 1.0f / sqrtf((float) SSM_D);         // 1.0f / sqrtf(n)
    fuse_split(NRW, ith, nth, 1, lo, hi);
    for (int64_t r = lo; r < hi; ++r) {
        const int64_t kind = r / (SSM_KH * nt);
        const int64_t rem = r % (SSM_KH * nt);
        const int64_t t = rem / SSM_KH;
        const int64_t h = rem % SSM_KH;
        const float * x = out + L.conv + t * conv_ch + kind * GDN_QK + h * SSM_D;
        float *       y = out + (kind == 0 ? L.q : L.k) + t * GDN_QK + h * SSM_D;
        const float scale = gdn_rms_scale(x, SSM_D, eps);
        for (int64_t i = 0; i < SSM_D; ++i) {
            y[i] = (x[i] * scale) * inv;
        }
    }
}

// The P4 custom op. srcs = {att, z, wn, wo [, ns, sd]}.
void fuse_gdn_post_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    FuseBarrier * bar = (FuseBarrier *) ud;
    const ggml_tensor * att = dst->src[0];
    const ggml_tensor * z   = dst->src[1];
    const ggml_tensor * wn  = dst->src[2];
    const ggml_tensor * wo  = dst->src[3];
    const ggml_tensor * ns  = dst->src[4];
    ggml_tensor *       sd  = dst->src[5];

    const int64_t nt_full = att->ne[2];
    const int64_t nt = (bar && bar->active_lanes)
        ? std::min<int64_t>(nt_full, std::max<int64_t>(1, bar->active_lanes->load(std::memory_order_relaxed)))
        : nt_full;
    const int64_t vh = att->ne[1];
    const int64_t v_dim = SSM_D * vh;
    const int64_t embd = dst->ne[0];
    float *       out = (float *) dst->data;
    const float * wnf = (const float *) wn->data;
    const ggml_type vd = ggml_get_type_traits_cpu(wo->type)->vec_dot_type;
    int64_t lo = 0, hi = 0;

#if defined(__ARM_NEON)
    if (bar && bar->param == 1 && !ns && !sd && vd != GGML_TYPE_F32 &&
        (v_dim % 256) == 0 && (256 % ggml_blck_size(vd)) == 0 && (vh % 2) == 0) {
        // Fast NEON 1-barrier P4: compute RMSNorm * w_norm * sigmoid(z) for 2 heads (256 floats) in L1
        // and quantise immediately to g_gdn_qo without touching DRAM g_gdn_gated!
        const auto * tv = ggml_get_type_traits_cpu(vd);
        const size_t qo_stride = ggml_row_size(vd, v_dim);
        const size_t blk_bytes = ggml_row_size(vd, 256);
        const int64_t npairs = vh / 2;
        int64_t p0 = 0, p1 = 0;
        fuse_split(npairs, ith, nth, 1, p0, p1);
        alignas(64) float tmp[256];
        for (int64_t p = p0; p < p1; ++p) {
            for (int64_t t = 0; t < nt; ++t) {
                for (int sub = 0; sub < 2; ++sub) {
                    const int64_t h = p * 2 + sub;
                    const float * xp = (const float *) ((const char *) att->data + t * att->nb[2] + h * att->nb[1]);
                    const float * zp = (const float *) ((const char *) z->data + t * z->nb[1] + (size_t) (h * SSM_D) * z->nb[0]);
                    const double mean = fg_neon_sum_sq_f64(xp, SSM_D) / (double) SSM_D;
                    const float scale = 1.0f / sqrtf((float) mean + EPS);
                    const float32x4_t vs = vdupq_n_f32(scale);
                    float * dst_sub = tmp + sub * SSM_D;
                    for (int64_t d = 0; d < SSM_D; d += 4) {
                        const float32x4_t n = vmulq_f32(vmulq_f32(vld1q_f32(xp + d), vs), vld1q_f32(wnf + d));
                        const float32x4_t s = fg_neon_sigmoid_f32x4(vld1q_f32(zp + d));
                        vst1q_f32(dst_sub + d, vmulq_f32(n, s));
                    }
                }
                tv->from_float(tmp, g_gdn_qo + t * qo_stride + (size_t) p * blk_bytes, 256);
            }
        }
        bar->wait(ith, nth); // single barrier!
        fuse_split(embd, ith, nth, 8, lo, hi);
        fuse_matvec_rows(wo, (const char *) g_gdn_qo, qo_stride, nt, out, embd, lo, hi);
        return;
    }
#endif

    // S0: rms scale per (token, head) row; optional ssm state write (GDN.37) when ns && sd
    fuse_split(nt * vh, ith, nth, 1, lo, hi);
    for (int64_t r = lo; r < hi; ++r) {
        const int64_t t = r / vh;
        const int64_t h = r % vh;
        const float * x = (const float *) ((const char *) att->data + t * att->nb[2] + h * att->nb[1]);
        g_gdn_rs[r] = gdn_rms_scale(x, SSM_D, EPS);
    }
    if (ns && sd) {
        fuse_split(vh * SSM_D, ith, nth, 1, lo, hi);
        float * sdst = (float *) sd->data;
        for (int64_t q = lo; q < hi; ++q) {
            const int64_t h = q / SSM_D;
            const int64_t j = q % SSM_D;
            std::memcpy(sdst + q * SSM_D, (const char *) ns->data + h * ns->nb[2] + j * ns->nb[1], SSM_D * sizeof(float));
        }
    }
    bar->wait(ith, nth); // barrier 1

    // S1: gated[t][h][d] = ((attn * rs) * ssm_norm[d]) * sigmoid(z[t][h][d]), graph order
    fuse_split(nt * v_dim, ith, nth, 1, lo, hi);
    for (int64_t e = lo; e < hi; ++e) {
        const int64_t t = e / v_dim;
        const int64_t rem = e % v_dim;
        const int64_t h = rem / SSM_D;
        const int64_t d = rem % SSM_D;
        const float x  = *(const float *) ((const char *) att->data + t * att->nb[2] + h * att->nb[1] + d * att->nb[0]);
        const float zv = *(const float *) ((const char *) z->data + t * z->nb[1] + rem * z->nb[0]);
        const float normalized = (x * g_gdn_rs[t * vh + h]) * wnf[d];
        const float gate = 1.f / (1.f + expf(-zv));
        g_gdn_gated[e] = normalized * gate;
    }
    bar->wait(ith, nth); // barrier 2

    // S2: quantise gated (block-split) to vec_dot_type(ssm_out)
    if (vd != GGML_TYPE_F32) {
        fuse_quant_rows(vd, (const char *) g_gdn_gated, (size_t) v_dim * sizeof(float), nt, v_dim, (char *) g_gdn_qo,
                        ggml_row_size(vd, v_dim), ith, nth);
    }
    bar->wait(ith, nth); // barrier 3

    // S3: ssm_out rows (embd) per token into dst [embd, nt], aligned to 8 for repacked i8mm
    const bool f32 = vd == GGML_TYPE_F32;
    fuse_split(embd, ith, nth, 8, lo, hi);
    fuse_matvec_rows(wo, f32 ? (const char *) g_gdn_gated : (const char *) g_gdn_qo,
                     f32 ? (size_t) v_dim * sizeof(float) : ggml_row_size(vd, v_dim), nt, out, embd, lo, hi);
}

// Gate for P3. Caller contract: use the fused node only when this returns true; otherwise keep the ggml nodes.
bool fuse_gdn_pre_supported(const ggml_tensor * cur, const ggml_tensor * crow, const ggml_tensor * w_qkv,
                            const ggml_tensor * w_z, const ggml_tensor * w_beta, const ggml_tensor * w_alpha,
                            const ggml_tensor * conv1d, const ggml_tensor * dt, const ggml_tensor * a,
                            bool exact = false) {
    const int64_t nt = cur->ne[1];
    const int64_t embd = cur->ne[0];
    if (nt < 1 || nt > GDN_MAX_NT) return false;
    if (embd <= 0 || embd > N_EMBD || (embd % 8) != 0) return false;
    if (cur->type != GGML_TYPE_F32 || cur->nb[0] != sizeof(float) ||
        cur->nb[1] != (size_t) embd * sizeof(float)) {
        return false;
    }
    if (!w_beta || !fuse_matvec_ok(w_beta, nt, exact) || w_beta->ne[0] != embd) return false;
    const int64_t vh = w_beta->ne[1];
    if (vh <= 0 || vh > SSM_VH || (vh % 8) != 0) return false;
    const int64_t v_dim = SSM_D * vh;
    const int64_t conv_ch = 2 * GDN_QK + v_dim;
    if (crow->type != GGML_TYPE_F32 || crow->ne[0] != GDN_NS * conv_ch || crow->nb[0] != sizeof(float) || !ggml_is_contiguous(crow)) {
        return false;
    }
    if (!w_qkv || !fuse_matvec_ok(w_qkv, nt, exact) || w_qkv->ne[0] != embd || w_qkv->ne[1] != conv_ch) return false;
    if (!w_z || !fuse_matvec_ok(w_z, nt, exact) || w_z->ne[0] != embd || w_z->ne[1] != v_dim) return false;
    if (!w_alpha || !fuse_matvec_ok(w_alpha, nt, exact) || w_alpha->ne[0] != embd || w_alpha->ne[1] != vh) return false;
    if (conv1d->type != GGML_TYPE_F32 || conv1d->ne[0] != SSM_CONV || conv1d->ne[1] != conv_ch ||
        conv1d->nb[0] != sizeof(float) || conv1d->nb[1] != SSM_CONV * sizeof(float)) {
        return false;
    }
    for (const ggml_tensor * v : {dt, a}) {
        if (v->type != GGML_TYPE_F32 || v->ne[0] != vh || !ggml_is_contiguous(v)) return false;
    }
    // Keep the original ggml nodes if no unique arithmetic match was found.
    return ggml_ssm_conv_mode() != GdnConvMode::Unsupported;
}

// Gate for P4. Same contract as fuse_gdn_pre_supported. ns and st may both be nullptr (MTP verify mode).
bool fuse_gdn_post_supported(const ggml_tensor * att, const ggml_tensor * ns, const ggml_tensor * z,
                             const ggml_tensor * w_norm, const ggml_tensor * w_out, const ggml_tensor * st,
                             bool exact = false) {
    const int64_t nt = att->ne[2];
    const int64_t vh = att->ne[1];
    if (nt < 1 || nt > GDN_MAX_NT) return false;
    if (vh <= 0 || vh > SSM_VH || (vh % 8) != 0) return false;
    const int64_t v_dim = SSM_D * vh;
    if (att->type != GGML_TYPE_F32 || att->ne[0] != SSM_D || att->nb[0] != sizeof(float) ||
        att->nb[1] != SSM_D * sizeof(float)) {
        return false;
    }
    if ((ns != nullptr) != (st != nullptr)) return false;
    if (ns) {
        if (ns->type != GGML_TYPE_F32 || ns->ne[0] != SSM_D || ns->ne[1] != SSM_D || ns->ne[2] != vh ||
            ns->nb[0] != sizeof(float) || ns->nb[1] != SSM_D * sizeof(float) || ns->nb[2] != SSM_D * SSM_D * sizeof(float)) {
            return false;
        }
        if (st->type != GGML_TYPE_F32 || st->ne[0] != SSM_D * SSM_D * vh || !ggml_is_contiguous(st)) return false;
    }
    if (z->type != GGML_TYPE_F32 || z->ne[0] != v_dim || z->ne[1] != nt || z->nb[0] != sizeof(float)) return false;
    if (w_norm->type != GGML_TYPE_F32 || w_norm->ne[0] != SSM_D || !ggml_is_contiguous(w_norm)) return false;
    if (!w_out || !fuse_matvec_ok(w_out, nt, exact) || w_out->ne[0] != v_dim || w_out->ne[1] <= 0 || w_out->ne[1] > N_EMBD || (w_out->ne[1] % 8) != 0) return false;
    return true;
}

} // namespace

// ---------------------------------------------------------------------------------------------------------------------
// Public builders and views (same translation unit as flash_graph.cpp).
// ---------------------------------------------------------------------------------------------------------------------

// P3 node. cur [embd, nt] F32, conv_rows [3*conv_ch, 1] F32 (the state row, from build_rs), the four matvec weights
// (qkv, z, beta, alpha), ssm_conv1d [SSM_CONV, conv_ch], ssm_dt [vh], ssm_a [vh]. If save_cin is true (verify mode),
// appends conv_input [3+nt, conv_ch] to the output and leaves conv_rows untouched. Returns nullptr if unsupported.
ggml_tensor * fuse_build_gdn_pre(ggml_context * ctx0, FuseBarrier * bar, ggml_tensor * cur, ggml_tensor * conv_rows,
                                 ggml_tensor * w_qkv, ggml_tensor * w_z, ggml_tensor * w_beta, ggml_tensor * w_alpha,
                                 ggml_tensor * conv1d, ggml_tensor * dt, ggml_tensor * a, bool save_cin = false,
                                 bool exact = false) {
    if (!fuse_gdn_pre_supported(cur, conv_rows, w_qkv, w_z, w_beta, w_alpha, conv1d, dt, a, exact)) {
        return nullptr;
    }
    const int64_t nt = cur->ne[1];
    const int64_t vh = w_beta->ne[1];
    const int64_t conv_ch = 2 * GDN_QK + SSM_D * vh;
    const GdnPreLayout L = gdn_pre_layout(nt, vh);
    const int64_t total = L.total + (save_cin ? (GDN_NS + nt) * conv_ch : 0);
    ggml_tensor * args[9] = {cur, conv_rows, w_qkv, w_z, w_beta, w_alpha, conv1d, dt, a};
    return ggml_custom_4d(ctx0, GGML_TYPE_F32, total, 1, 1, 1, args, 9, fuse_gdn_pre_op, GGML_N_TASKS_MAX, bar);
}

// P3 views. Each one reproduces the ne / nb of the production tensor it replaces (build_layer_attn_linear).
// q_conv_predelta [SSM_D, SSM_KH, nt, 1] contiguous rows; k likewise.
ggml_tensor * fuse_gdn_pre_q(ggml_context * ctx0, ggml_tensor * f, int64_t nt, int64_t vh = SSM_VH) {
    const GdnPreLayout L = gdn_pre_layout(nt, vh);
    return ggml_view_4d(ctx0, f, SSM_D, SSM_KH, nt, 1, SSM_D * sizeof(float), GDN_QK * sizeof(float),
                        GDN_QK * sizeof(float) * nt, (size_t) L.q * sizeof(float));
}

ggml_tensor * fuse_gdn_pre_k(ggml_context * ctx0, ggml_tensor * f, int64_t nt, int64_t vh = SSM_VH) {
    const GdnPreLayout L = gdn_pre_layout(nt, vh);
    return ggml_view_4d(ctx0, f, SSM_D, SSM_KH, nt, 1, SSM_D * sizeof(float), GDN_QK * sizeof(float),
                        GDN_QK * sizeof(float) * nt, (size_t) L.k * sizeof(float));
}

// v_conv: [SSM_D, vh, nt, 1] with the production strides of the conv output view (nb1 = 512, nb2 = conv_ch * 4).
ggml_tensor * fuse_gdn_pre_v(ggml_context * ctx0, ggml_tensor * f, int64_t nt, int64_t vh = SSM_VH) {
    const int64_t conv_ch = 2 * GDN_QK + SSM_D * vh;
    return ggml_view_4d(ctx0, f, SSM_D, vh, nt, 1, SSM_D * sizeof(float), (size_t) conv_ch * sizeof(float),
                        (size_t) conv_ch * sizeof(float) * nt, 2 * GDN_QK * sizeof(float));
}

// z [v_dim, nt] flat (P4 reads it as [SSM_D, vh, nt]).
ggml_tensor * fuse_gdn_pre_z(ggml_context * ctx0, ggml_tensor * f, int64_t nt, int64_t vh = SSM_VH) {
    const int64_t v_dim = SSM_D * vh;
    const GdnPreLayout L = gdn_pre_layout(nt, vh);
    return ggml_view_2d(ctx0, f, v_dim, nt, (size_t) v_dim * sizeof(float), (size_t) L.z * sizeof(float));
}

// g [1, vh, nt, 1] contiguous, as the GDN op requires (production: reshape_4d of gate).
ggml_tensor * fuse_gdn_pre_gate(ggml_context * ctx0, ggml_tensor * f, int64_t nt, int64_t vh = SSM_VH) {
    const GdnPreLayout L = gdn_pre_layout(nt, vh);
    return ggml_view_4d(ctx0, f, 1, vh, nt, 1, sizeof(float), (size_t) vh * sizeof(float), (size_t) vh * sizeof(float) * nt,
                        (size_t) L.g * sizeof(float));
}

// beta [1, vh, nt, 1] contiguous (production: sigmoid of reshape_4d of beta).
ggml_tensor * fuse_gdn_pre_beta(ggml_context * ctx0, ggml_tensor * f, int64_t nt, int64_t vh = SSM_VH) {
    const GdnPreLayout L = gdn_pre_layout(nt, vh);
    return ggml_view_4d(ctx0, f, 1, vh, nt, 1, sizeof(float), (size_t) vh * sizeof(float), (size_t) vh * sizeof(float) * nt,
                        (size_t) L.b * sizeof(float));
}

// conv_input [GDN_NS + nt, conv_ch] contiguous view when built with save_cin = true (verify mode).
ggml_tensor * fuse_gdn_pre_cin(ggml_context * ctx0, ggml_tensor * f, int64_t nt, int64_t vh = SSM_VH) {
    const int64_t conv_ch = 2 * GDN_QK + SSM_D * vh;
    const GdnPreLayout L = gdn_pre_layout(nt, vh);
    return ggml_view_2d(ctx0, f, GDN_NS + nt, conv_ch, (size_t) (GDN_NS + nt) * sizeof(float), (size_t) L.total * sizeof(float));
}

// GDN result views, as build_layer_attn_linear takes them (output = attn [SSM_D, vh, nt]; new_state).
ggml_tensor * fuse_gdn_attn_view(ggml_context * ctx0, ggml_tensor * res, int64_t nt, int64_t vh = SSM_VH) {
    const ggml_type t = res->type;
    return ggml_view_4d(ctx0, res, SSM_D, vh, nt, 1, ggml_row_size(t, SSM_D), ggml_row_size(t, SSM_D * vh),
                        ggml_row_size(t, SSM_D * vh * nt), 0);
}

ggml_tensor * fuse_gdn_state_view(ggml_context * ctx0, ggml_tensor * res, int64_t nt, int64_t vh = SSM_VH) {
    const ggml_type t = res->type;
    return ggml_view_4d(ctx0, res, SSM_D, SSM_D, vh, 1, ggml_row_size(t, SSM_D), ggml_row_size(t, SSM_D * SSM_D),
                        ggml_row_size(t, SSM_D * SSM_D * vh), ggml_row_size(t, SSM_D * vh * nt));
}

// The state rows the GDN state write targets: view_2d(ssm_states_all, ssm_state, 1, nb1, 0) (production GDN.36).
ggml_tensor * fuse_gdn_state_target(ggml_context * ctx0, ggml_tensor * s_all, int64_t vh = SSM_VH) {
    return ggml_view_2d(ctx0, s_all, SSM_D * SSM_D * vh, 1, s_all->nb[1], 0);
}

// P4 node. att: [SSM_D, vh, nt], z: [v_dim, nt], w_norm: [SSM_D], w_out: [v_dim, embd];
// ns / st optional (both null in MTP verify mode, both non-null in decode mode). Returns nullptr if unsupported.
ggml_tensor * fuse_build_gdn_post(ggml_context * ctx0, FuseBarrier * bar, ggml_tensor * att, ggml_tensor * ns,
                                  ggml_tensor * z, ggml_tensor * w_norm, ggml_tensor * w_out, ggml_tensor * st,
                                  bool exact = false) {
    if (!fuse_gdn_post_supported(att, ns, z, w_norm, w_out, st, exact)) {
        return nullptr;
    }
    const int64_t nt = att->ne[2];
    const int64_t embd = w_out->ne[1];
    if (ns && st) {
        ggml_tensor * args[6] = {att, z, w_norm, w_out, ns, st};
        return ggml_custom_4d(ctx0, GGML_TYPE_F32, embd, nt, 1, 1, args, 6, fuse_gdn_post_op, GGML_N_TASKS_MAX, bar);
    }
    ggml_tensor * args[4] = {att, z, w_norm, w_out};
    return ggml_custom_4d(ctx0, GGML_TYPE_F32, embd, nt, 1, 1, args, 4, fuse_gdn_post_op, GGML_N_TASKS_MAX, bar);
}

// ---------------------------------------------------------------------------------------------------------------------
// Model-free check.
// ---------------------------------------------------------------------------------------------------------------------

namespace {

// Bitwise equality of two F32 tensors element by element (strides read from each tensor).
bool gdn_same_bits(const ggml_tensor * a, const ggml_tensor * b) {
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

// The graph's build_gdn_l2_norm, as written there.
ggml_tensor * gdn_ref_l2(ggml_context * ctx, ggml_tensor * x) {
    const float n = (float) x->ne[0];
    return ggml_scale(ctx, ggml_rms_norm(ctx, x, EPS / n), 1.0f / sqrtf(n));
}

} // namespace

// Compares P3 + ggml_gated_delta_net + P4 against the node sequence of build_layer_attn_linear at both
// Flash (2560, 48 vh) and Qwen4-35B-A3B (2048, 32 vh) shapes, including verify mode (save_cin + null state write).
// Returns 0 on pass.
int fg_selftest_fuse_gdn(int nth) {
    const auto mode = ggml_ssm_conv_mode();
    if (mode == GdnConvMode::Unsupported) return 1;
    std::fprintf(stderr, "fg_selftest_fuse_gdn nth %d ssm_conv %s\n", nth,
                 mode == GdnConvMode::Sequential ? "sequential" : mode == GdnConvMode::Fma ? "fma" : "pairwise");
    struct Case { int64_t nt, embd, vh; bool verify; ggml_type t_qkv, t_z, t_ba, t_out; };
    const Case cases[] = {
        {1, N_EMBD, SSM_VH, false, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_F32,  GGML_TYPE_Q8_0},
        {1, N_EMBD, SSM_VH, false, GGML_TYPE_Q6_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_Q6_K},
        {3, N_EMBD, SSM_VH, false, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0},
        {3, N_EMBD, SSM_VH, false, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_F32,  GGML_TYPE_Q6_K},
        {1, 2048,   32,     false, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_F32,  GGML_TYPE_Q8_0},
        {3, 2048,   32,     true,  GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_F32,  GGML_TYPE_Q8_0},
    };
    const int64_t D = SSM_D;
    int fails = 0;
    for (const Case & cs : cases) {
        const int64_t nt = cs.nt, embd = cs.embd, NV = cs.vh;
        const int64_t v_dim = D * NV, C = 2 * GDN_QK + v_dim;
        const int64_t r_state = GDN_NS * C, s_state = D * D * NV;
        const size_t mem = (size_t) 256 << 20;
        std::vector<uint8_t> buf(mem);
        ggml_init_params ip = {mem, buf.data(), false};
        ggml_context * ctx = ggml_init(ip);
        uint64_t s = 0x2545F4914F6CDD1Dull;
        auto rnd = [&]() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (float) ((s >> 11) * (1.0 / 9007199254740992.0)) * 2.0f - 1.0f; };
        auto fill = [&](ggml_tensor * t, float amp, float bias) {
            for (int64_t i = 0; i < ggml_nelements(t); ++i) ((float *) t->data)[i] = rnd() * amp + bias;
        };
        // k x n matrix (ne0 = k, ne1 = n) of type ty, quantised like the other selftests
        auto mat = [&](ggml_type ty, int64_t k, int64_t n, float amp) {
            std::vector<float> w((size_t) (k * n));
            for (auto & v : w) v = rnd() * amp;
            ggml_tensor * t = ggml_new_tensor_2d(ctx, ty, k, n);
            if (ty == GGML_TYPE_F32) {
                std::memcpy(t->data, w.data(), w.size() * sizeof(float));
            } else {
                ggml_quantize_chunk(ty, w.data(), t->data, 0, n, k, nullptr);
            }
            return t;
        };

        ggml_tensor * cur = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, embd, nt);
        fill(cur, 1.0f, 0.0f);
        ggml_tensor * conv_ref = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, r_state, 1);
        ggml_tensor * conv_fus = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, r_state, 1);
        fill(conv_ref, 0.5f, 0.0f);
        std::vector<float> conv_init((size_t) r_state);
        std::memcpy(conv_init.data(), conv_ref->data, ggml_nbytes(conv_ref));
        std::memcpy(conv_fus->data, conv_ref->data, ggml_nbytes(conv_ref));
        ggml_tensor * ssm_ref = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s_state, 1);
        ggml_tensor * ssm_fus = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s_state, 1);
        fill(ssm_ref, 0.05f, 0.0f);
        std::vector<float> ssm_init((size_t) s_state);
        std::memcpy(ssm_init.data(), ssm_ref->data, ggml_nbytes(ssm_ref));
        std::memcpy(ssm_fus->data, ssm_ref->data, ggml_nbytes(ssm_ref));

        ggml_tensor * wqkv = mat(cs.t_qkv, embd, C, 0.05f);
        ggml_tensor * wz   = mat(cs.t_z, embd, v_dim, 0.05f);
        ggml_tensor * wba  = mat(cs.t_ba, embd, NV, 0.05f);
        ggml_tensor * wal  = mat(cs.t_ba, embd, NV, 0.05f);
        ggml_tensor * conv1d = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, SSM_CONV, C);
        fill(conv1d, 0.5f, 0.0f);
        ggml_tensor * dt = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, NV);
        fill(dt, 0.5f, 0.0f);
        ggml_tensor * aa = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, NV);
        fill(aa, 0.3f, -0.3f);
        ggml_tensor * wnorm = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
        fill(wnorm, 0.1f, 1.0f);
        ggml_tensor * wout = mat(cs.t_out, v_dim, embd, 0.05f);

        // reference: build_layer_attn_linear (rs_view state rows), node for node
        ggml_cgraph * gr = ggml_new_graph(ctx);
        ggml_tensor * crow_r = ggml_view_2d(ctx, conv_ref, r_state, 1, conv_ref->nb[1], 0);
        ggml_tensor * srow_r = ggml_view_2d(ctx, ssm_ref, s_state, 1, ssm_ref->nb[1], 0);
        ggml_tensor * state_r = ggml_reshape_4d(ctx, srow_r, D, D, NV, 1);
        ggml_tensor * qkv = ggml_mul_mat(ctx, wqkv, cur);
        ggml_tensor * qkv3 = ggml_reshape_3d(ctx, qkv, C, nt, 1);
        ggml_tensor * z_r = ggml_mul_mat(ctx, wz, cur);
        ggml_tensor * beta_r = ggml_reshape_4d(ctx, ggml_mul_mat(ctx, wba, cur), 1, NV, nt, 1);
        ggml_tensor * alpha_r = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, wal, cur), NV, nt, 1);
        ggml_tensor * beta_s = ggml_sigmoid(ctx, beta_r);
        ggml_tensor * alpha_b = ggml_add(ctx, alpha_r, dt);
        ggml_tensor * gate_r = ggml_mul(ctx, ggml_softplus(ctx, alpha_b), aa);
        gate_r = ggml_reshape_4d(ctx, gate_r, 1, NV, nt, 1);
        // build_conv_state_at
        ggml_tensor * cst = ggml_reshape_3d(ctx, crow_r, GDN_NS, C, 1);
        ggml_tensor * cin = ggml_concat(ctx, cst, ggml_transpose(ctx, qkv3), 0);
        if (!cs.verify) {
            ggml_tensor * ctail = ggml_view_3d(ctx, cin, GDN_NS, C, 1, cin->nb[1], cin->nb[2], ggml_row_size(cin->type, nt));
            ggml_tensor * cdst = ggml_view_2d(ctx, conv_ref, GDN_NS * C, 1, conv_ref->nb[1], 0);
            ggml_build_forward_expand(gr, ggml_cpy(ctx, ctail, cdst));
        }
        // conv output and the q / k / v views
        ggml_tensor * raw_r = ggml_ssm_conv(ctx, cin, conv1d);
        ggml_tensor * silu_r = ggml_silu(ctx, raw_r);
        const size_t rowC = ggml_row_size(GGML_TYPE_F32, C);
        ggml_tensor * q_r = gdn_ref_l2(ctx, ggml_view_4d(ctx, silu_r, D, SSM_KH, nt, 1, ggml_row_size(GGML_TYPE_F32, D),
                                                         rowC, rowC * nt, 0));
        ggml_tensor * k_r = gdn_ref_l2(ctx, ggml_view_4d(ctx, silu_r, D, SSM_KH, nt, 1, ggml_row_size(GGML_TYPE_F32, D),
                                                         rowC, rowC * nt, ggml_row_size(GGML_TYPE_F32, GDN_QK)));
        ggml_tensor * v_r = ggml_view_4d(ctx, silu_r, D, NV, nt, 1, ggml_row_size(GGML_TYPE_F32, D), rowC, rowC * nt,
                                         ggml_row_size(GGML_TYPE_F32, 2 * GDN_QK));
        ggml_tensor * gdn_r = ggml_gated_delta_net(ctx, q_r, k_r, v_r, gate_r, beta_s, state_r, cs.verify ? nt : 1);
        const size_t rD = ggml_row_size(GGML_TYPE_F32, D);
        ggml_tensor * out_r = ggml_view_4d(ctx, gdn_r, D, NV, nt, 1, rD, ggml_row_size(GGML_TYPE_F32, D * NV),
                                           ggml_row_size(GGML_TYPE_F32, D * NV * nt), 0);
        ggml_tensor * ns_r = ggml_view_4d(ctx, gdn_r, D, D, NV, 1, rD, ggml_row_size(GGML_TYPE_F32, D * D),
                                          ggml_row_size(GGML_TYPE_F32, D * D * NV), ggml_row_size(GGML_TYPE_F32, D * NV * nt));
        if (!cs.verify) {
            ggml_build_forward_expand(gr, ggml_cpy(ctx, ns_r, ggml_view_2d(ctx, ssm_ref, s_state, 1, ssm_ref->nb[1], 0)));
        }
        ggml_tensor * z2_r = ggml_view_4d(ctx, z_r, D, NV, nt, 1, rD, z_r->nb[1], z_r->nb[1] * nt, 0);
        ggml_tensor * norm_r = ggml_mul(ctx, ggml_rms_norm(ctx, out_r, EPS), wnorm);
        ggml_tensor * attn_r = ggml_mul(ctx, norm_r, ggml_sigmoid(ctx, z2_r));
        ggml_tensor * lin_r = ggml_mul_mat(ctx, wout, ggml_reshape_2d(ctx, attn_r, v_dim, nt));
        ggml_build_forward_expand(gr, lin_r);

        // fused: P3, the same GDN op on P3's views, P4
        FuseBarrier bar3, bar4;
        ggml_tensor * crow_f = ggml_view_2d(ctx, conv_fus, r_state, 1, conv_fus->nb[1], 0);
        ggml_tensor * f = fuse_build_gdn_pre(ctx, &bar3, cur, crow_f, wqkv, wz, wba, wal, conv1d, dt, aa, cs.verify);
        ggml_tensor * lin_f = nullptr;
        ggml_tensor * q_f = nullptr, * k_f = nullptr, * v_f = nullptr, * g_f = nullptr, * b_f = nullptr, * z_f = nullptr;
        ggml_tensor * out_f = nullptr, * ns_f = nullptr, * cin_f = nullptr;
        ggml_cgraph * gf = ggml_new_graph(ctx);
        if (f) {
            q_f = fuse_gdn_pre_q(ctx, f, nt, NV);
            k_f = fuse_gdn_pre_k(ctx, f, nt, NV);
            v_f = fuse_gdn_pre_v(ctx, f, nt, NV);
            g_f = fuse_gdn_pre_gate(ctx, f, nt, NV);
            b_f = fuse_gdn_pre_beta(ctx, f, nt, NV);
            z_f = fuse_gdn_pre_z(ctx, f, nt, NV);
            if (cs.verify) cin_f = fuse_gdn_pre_cin(ctx, f, nt, NV);
            ggml_tensor * srow_f = ggml_view_2d(ctx, ssm_fus, s_state, 1, ssm_fus->nb[1], 0);
            ggml_tensor * state_f = ggml_reshape_4d(ctx, srow_f, D, D, NV, 1);
            ggml_tensor * gdn_f = ggml_gated_delta_net(ctx, q_f, k_f, v_f, g_f, b_f, state_f, cs.verify ? nt : 1);
            out_f = fuse_gdn_attn_view(ctx, gdn_f, nt, NV);
            ns_f = fuse_gdn_state_view(ctx, gdn_f, nt, NV);
            lin_f = fuse_build_gdn_post(ctx, &bar4, out_f, cs.verify ? nullptr : ns_f, z_f, wnorm, wout,
                                        cs.verify ? nullptr : fuse_gdn_state_target(ctx, ssm_fus, NV));
        }
        if (!f || !lin_f) {
            std::fprintf(stderr, "fg_selftest_fuse_gdn nth %d tokens %d: unsupported (matvec routing), skipped\n", nth,
                         (int) nt);
            ggml_free(ctx);
            continue;
        }
        ggml_build_forward_expand(gf, lin_f);

        if (ggml_graph_compute_with_ctx(ctx, gr, nth) != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr, "fg_selftest_fuse_gdn: gr compute failed\n");
            ggml_free(ctx);
            return 1;
        }
        if (ggml_graph_compute_with_ctx(ctx, gf, nth) != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr, "fg_selftest_fuse_gdn: gf compute failed\n");
            ggml_free(ctx);
            return 1;
        }

        // Compare both contiguous intermediates before checking normalized Q/K.
        const size_t conv_bytes = (size_t) (C * nt) * sizeof(float);
        const float * silu_f = (const float *) f->data + gdn_pre_layout(nt, NV).conv;
        const bool ok_raw = std::memcmp(raw_r->data, g_gdn_craw, conv_bytes) == 0;
        const bool ok_silu = std::memcmp(silu_r->data, silu_f, conv_bytes) == 0;
        const bool ok_q = gdn_same_bits(q_r, q_f);
        const bool ok_k = gdn_same_bits(k_r, k_f);
        const bool ok_v = gdn_same_bits(v_r, v_f);
        const bool ok_g = gdn_same_bits(gate_r, g_f);
        const bool ok_b = gdn_same_bits(beta_s, b_f);
        const bool ok_z = gdn_same_bits(z_r, z_f);
        const bool ok_c = gdn_same_bits(conv_ref, conv_fus);
        const bool ok_s = gdn_same_bits(ssm_ref, ssm_fus);
        const bool ok_o = gdn_same_bits(out_r, out_f);
        const bool ok_n = gdn_same_bits(ns_r, ns_f);
        const bool ok_l = gdn_same_bits(lin_r, lin_f);
        const bool ok_cin = !cs.verify || gdn_same_bits(ggml_view_2d(ctx, cin, GDN_NS + nt, C, cin->nb[1], 0), cin_f);
        const bool ok = ok_raw && ok_silu && ok_q && ok_k && ok_v && ok_g && ok_b && ok_z && ok_c && ok_s && ok_o && ok_n && ok_l && ok_cin;
        std::fprintf(stderr,
                     "fg_selftest_fuse_gdn nth %d tokens %d (embd %d vh %d ver %d): bitwise %d "
                     "(raw %d silu %d q %d k %d v %d gate %d beta %d z %d conv %d ssm %d gdn %d ns %d lin %d cin %d)\n",
                     nth, (int) nt, (int) embd, (int) NV, (int) cs.verify, (int) ok,
                     (int) ok_raw, (int) ok_silu, (int) ok_q, (int) ok_k, (int) ok_v,
                     (int) ok_g, (int) ok_b, (int) ok_z, (int) ok_c, (int) ok_s, (int) ok_o, (int) ok_n, (int) ok_l, (int) ok_cin);
        if (!ok) ++fails;

#if defined(__ARM_NEON)
        // Also verify fast NEON mode (bar->param == 1) on Qwen4-35B-A3B geometry (2048, 32 vh).
        if (embd == 2048 && NV == 32) {
            std::memcpy(conv_fus->data, conv_init.data(), (size_t) r_state * sizeof(float));
            std::memcpy(ssm_fus->data, ssm_init.data(), (size_t) s_state * sizeof(float));
            FuseBarrier b3_fast, b4_fast;
            b3_fast.param = 1;
            b4_fast.param = 1;
            ggml_tensor * f2 = fuse_build_gdn_pre(ctx, &b3_fast, cur, crow_f, wqkv, wz, wba, wal, conv1d, dt, aa, cs.verify);
            ggml_tensor * q2 = fuse_gdn_pre_q(ctx, f2, nt, NV);
            ggml_tensor * k2 = fuse_gdn_pre_k(ctx, f2, nt, NV);
            ggml_tensor * v2 = fuse_gdn_pre_v(ctx, f2, nt, NV);
            ggml_tensor * g2 = fuse_gdn_pre_gate(ctx, f2, nt, NV);
            ggml_tensor * b2 = fuse_gdn_pre_beta(ctx, f2, nt, NV);
            ggml_tensor * z2 = fuse_gdn_pre_z(ctx, f2, nt, NV);
            ggml_tensor * srow2 = ggml_view_2d(ctx, ssm_fus, s_state, 1, ssm_fus->nb[1], 0);
            ggml_tensor * state2 = ggml_reshape_4d(ctx, srow2, D, D, NV, 1);
            ggml_tensor * gdn2 = ggml_gated_delta_net(ctx, q2, k2, v2, g2, b2, state2, cs.verify ? nt : 1);
            ggml_tensor * out2 = fuse_gdn_attn_view(ctx, gdn2, nt, NV);
            ggml_tensor * lin2 = fuse_build_gdn_post(ctx, &b4_fast, out2, nullptr, z2, wnorm, wout, nullptr);
            ggml_cgraph * gf2 = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf2, lin2);
            if (ggml_graph_compute_with_ctx(ctx, gf2, nth) != GGML_STATUS_SUCCESS) {
                std::fprintf(stderr, "fg_selftest_fuse_gdn: gf2 compute failed\n");
                ggml_free(ctx);
                return 1;
            }
            double max_d = 0.0;
            for (int64_t i = 0; i < ggml_nelements(lin_r); ++i) {
                const float ref = ((const float *) lin_r->data)[i];
                const float candidate = ((const float *) lin2->data)[i];
                if (!std::isfinite(ref) || !std::isfinite(candidate)) {
                    max_d = INFINITY;
                    break;
                }
                max_d = std::max(max_d, std::fabs((double) candidate - ref));
            }
            const bool ok_fast = max_d < 1e-4 && (cs.verify ? gdn_same_bits(ggml_view_2d(ctx, cin, GDN_NS + nt, C, cin->nb[1], 0), fuse_gdn_pre_cin(ctx, f2, nt, NV))
                                                            : gdn_same_bits(conv_ref, conv_fus));
            std::fprintf(stderr, "fg_selftest_fuse_gdn fast NEON nth %d tokens %d (ver %d): ok %d (max_d %.3e)\n",
                         nth, (int) nt, (int) cs.verify, (int) ok_fast, max_d);
            if (!ok_fast) ++fails;
        }
#endif
        ggml_free(ctx);
    }
    return fails == 0 ? 0 : 1;
}
