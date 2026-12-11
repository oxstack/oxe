// flash_fuse_hc.inc: fused phase P1 (hc-mix) for the Flash decode graph, one ggml custom node.
// Included by flash_graph.cpp at file scope, after build_hc_mix's owner (struct G) and fg_ctx are defined.
// Replaces the first half of build_hc_mix for il >= 0 (results/m3/sc-op-inventory.md, P1):
//   xn     = rms_norm(x, EPS) * w_norm                       [N_EMBD, HC, nt]
//   lo     = silu(scale(mm(w_down, xn), 1/HC))               [HC_LR, nt]
//   gate   = mm(w_up, lo)                                    [N_EMBD, HC, nt]
//   inject = scale(mm(w_inject, xn), 1/HC)                   [HC, nt]   (only if w_inject)
// DSV4_HC_PRE (ggml_dsv4_hc_pre_gated over xn and gate) stays a ggml node.
//
// Numerics: every product is ggml's production symbol or the same expression ggml evaluates: vec_dot / from_float from
// the CPU type traits (ggml-cpu.c type_traits_cpu), ggml_vec_silu_f32 (vec.cpp), rms sum in double over float products in
// element order (ops.cpp ggml_compute_forward_rms_norm_f32), y = (x*scale)*w, y = x*(1/HC). No add-of-products is written
// here, so no FMA contraction question arises. The vec_dot path equals ggml's mul_mat only where ggml does not divert to
// llamafile_sgemm or the tiled kernel: see fuse_hc_mix_supported().
//
// Threads and scratch: all nth threads of the custom node run fuse_hc_mix_op(ith, nth). Steps are split over threads
// (FuseBarrier between dependent steps). Scratch is process-wide static storage shared by the threads of one call,
// sized for FUSE_MAX_TOK tokens. Assumes one fused hc-mix node runs at a time (ggml runs graph nodes one after another).
//
// Step / barrier structure (6 barriers):
//   a1  rms scale per (token, hc row): one thread per row, ggml's sequential double sum            -> barrier 1
//   a2  xn = (x * scale) * w_norm written into dst columns [0, HC*N_EMBD)                          -> barrier 2
//   b   quantise xn per token to vec_dot_type(w_down) (and w_inject if different), blocks split  -> barrier 3
//   c   down rows (HC_LR) and inject rows: vec_dot(nrc 1) per (token, row), scaled by 1/HC        -> barrier 4
//   d   silu over the nt*HC_LR scaled lo values, chunk bounds multiples of 4                      -> barrier 5
//   e   quantise lo per token to vec_dot_type(w_up), blocks split                                  -> barrier 6
//   f   up rows (HC*N_EMBD) vec_dot(nrc 1) into dst columns [HC*N_EMBD, 2*HC*N_EMBD)
// F32 operands (vec_dot_type F32) are used in place, without quantisation.

namespace {

constexpr int64_t FUSE_MAX_TOK = 16;
constexpr int64_t FUSE_D = HC * N_EMBD;                    // 10240: xn / gate width = w_down in-dim = w_up out-dim
constexpr int64_t FUSE_QROW_MAX = FUSE_D * (int64_t) sizeof(float); // largest vec_dot_type row used here (F32 worst case)

alignas(64) float   g_fuse_rs[FUSE_MAX_TOK * HC];            // rms scale per (token, hc row)
alignas(64) float   g_fuse_xn[FUSE_MAX_TOK * FUSE_D];        // xn scratch for folded hc_pre_gated mode (bar->param == 1)
alignas(64) float   g_fuse_pre[FUSE_MAX_TOK * HC_LR];        // lo before silu, already scaled by 1/HC
alignas(64) float   g_fuse_lo[FUSE_MAX_TOK * HC_LR];         // silu(lo)
alignas(64) uint8_t g_fuse_qd[FUSE_MAX_TOK * FUSE_QROW_MAX]; // xn quantised for vec_dot_type(w_down)
alignas(64) uint8_t g_fuse_qi[FUSE_MAX_TOK * FUSE_QROW_MAX]; // xn quantised for vec_dot_type(w_inject), if different
alignas(64) uint8_t g_fuse_qu[FUSE_MAX_TOK * FUSE_QROW_MAX]; // lo quantised for vec_dot_type(w_up)

// Quantise `rows` rows of `n` floats (row r starts at src + r*src_stride) into dst (row r at dst + r*ggml_row_size(type, n)),
// splitting whole blocks over the threads. from_float is the CPU traits' from_float of `type` (production code); each block
// is quantised independently, so the bytes equal ggml's per-row packing (ggml-cpu.c mul_mat, block-split loop).
void fuse_quant_part(ggml_type type, ggml_from_float_t from_float, const float * src, int64_t src_stride, uint8_t * dst,
                     int64_t n, int64_t rows, int ith, int nth) {
    const int64_t bs = ggml_blck_size(type);
    const int64_t nblk = n / bs;
    const size_t row_bytes = ggml_row_size(type, n);
    const int64_t b0 = nblk * ith / nth;
    const int64_t b1 = nblk * (ith + 1) / nth;
    if (b1 <= b0) return;
    for (int64_t r = 0; r < rows; ++r) {
        from_float(src + r * src_stride + b0 * bs, dst + r * row_bytes + ggml_row_size(type, b0 * bs), (b1 - b0) * bs);
    }
}

// The custom op. ud = FuseBarrier *.
// Mode bar->param == 0 (legacy/bitwise): dst = F32 [2*HC*embd + n_inj, nt], per token column:
//   [xn (HC*embd) | gate (HC*embd) | inject (n_inj)].
// Mode bar->param == 1 (folded NEON hc_pre_gated): dst = F32 [(embd + n_inj) * nt, 1]:
//   [mixed (embd * nt contiguous) | inject (n_inj * nt contiguous)].
// src = {x, w_norm, w_down, w_up, w_inject} (w_inject optional).
void fuse_hc_mix_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    FuseBarrier * bar = (FuseBarrier *) ud;
    const bool folded = bar && bar->param == 1;
    const ggml_tensor * x  = dst->src[0];
    const ggml_tensor * wn = dst->src[1];
    const ggml_tensor * wd = dst->src[2];
    const ggml_tensor * wu = dst->src[3];
    const ggml_tensor * wi = dst->src[4]; // nullptr without w_inject
    const int64_t embd = x->ne[0];
    const int64_t D = HC * embd;
    const int64_t R = wd->ne[1];
    const int64_t nt_full = x->ne[2];
    const int64_t nt = (bar && bar->active_lanes)
        ? std::min<int64_t>(nt_full, std::max<int64_t>(1, bar->active_lanes->load(std::memory_order_relaxed)))
        : nt_full;
    const int64_t n_inj = wi ? wi->ne[1] : 0;
    const int64_t OUT_W = folded ? embd : (2 * D + n_inj);

    GGML_ASSERT(embd > 0 && embd <= N_EMBD && D <= FUSE_D && R > 0 && R <= HC_LR && (R % 4) == 0);
    if (folded) {
        GGML_ASSERT(dst->type == GGML_TYPE_F32 && dst->ne[0] == (embd + n_inj) * nt_full && dst->nb[0] == sizeof(float));
    } else {
        GGML_ASSERT(dst->type == GGML_TYPE_F32 && dst->ne[0] == OUT_W && dst->ne[1] == nt_full && dst->nb[0] == sizeof(float));
    }
    GGML_ASSERT(nt_full >= 1 && nt_full <= FUSE_MAX_TOK);
    GGML_ASSERT(x->type == GGML_TYPE_F32 && x->ne[0] == embd && x->ne[1] == HC && x->ne[2] == nt_full && x->nb[0] == sizeof(float));
    GGML_ASSERT(wn->type == GGML_TYPE_F32 && wn->ne[0] == embd && wn->ne[1] == HC && wn->nb[0] == sizeof(float) &&
                wn->nb[1] == (size_t) embd * sizeof(float));
    GGML_ASSERT(wd->ne[0] == D && wd->ne[1] == R);
    GGML_ASSERT(wu->ne[0] == R && wu->ne[1] == D);
    GGML_ASSERT(!wi || (wi->ne[0] == D && n_inj >= 1));

    const ggml_type_traits_cpu * td = ggml_get_type_traits_cpu(wd->type);
    const ggml_type_traits_cpu * tu = ggml_get_type_traits_cpu(wu->type);
    const ggml_type_traits_cpu * ti = wi ? ggml_get_type_traits_cpu(wi->type) : nullptr;
    const ggml_type vd = td->vec_dot_type;
    const ggml_type vu = tu->vec_dot_type;
    const ggml_type vi = ti ? ti->vec_dot_type : GGML_TYPE_F32;
    const ggml_type_traits_cpu * tvd = ggml_get_type_traits_cpu(vd);
    const ggml_type_traits_cpu * tvu = ggml_get_type_traits_cpu(vu);
    const ggml_type_traits_cpu * tvi = ti ? ggml_get_type_traits_cpu(vi) : nullptr;
    GGML_ASSERT(td->vec_dot && (vd == GGML_TYPE_F32 || (tvd && tvd->from_float)));
    GGML_ASSERT(tu->vec_dot && (vu == GGML_TYPE_F32 || (tvu && tvu->from_float)));
    GGML_ASSERT(!ti || (ti->vec_dot && (vi == GGML_TYPE_F32 || (tvi && tvi->from_float))));
    GGML_ASSERT(D % ggml_blck_size(vd) == 0);
    GGML_ASSERT(R % ggml_blck_size(vu) == 0);
    GGML_ASSERT(ggml_row_size(vd, D) <= FUSE_QROW_MAX && ggml_row_size(vu, R) <= FUSE_QROW_MAX);
    if (ti) GGML_ASSERT(D % ggml_blck_size(vi) == 0 && ggml_row_size(vi, D) <= FUSE_QROW_MAX);

    const ggml_from_float_t qfn_d = (vd == GGML_TYPE_Q8_K && fg_is_repacked(wd) && g_repack_ops.quant_row_q8k)
        ? (ggml_from_float_t) g_repack_ops.quant_row_q8k : (tvd ? tvd->from_float : nullptr);
    const ggml_from_float_t qfn_u = (vu == GGML_TYPE_Q8_K && fg_is_repacked(wu) && g_repack_ops.quant_row_q8k)
        ? (ggml_from_float_t) g_repack_ops.quant_row_q8k : (tvu ? tvu->from_float : nullptr);
    const ggml_from_float_t qfn_i = (ti && vi == GGML_TYPE_Q8_K && fg_is_repacked(wi) && g_repack_ops.quant_row_q8k)
        ? (ggml_from_float_t) g_repack_ops.quant_row_q8k : (tvi ? tvi->from_float : nullptr);

    // inject shares the xn quantisation of w_down when the vec_dot_types and quantisers agree
    const bool inj_shares_d = ti && vi == vd && qfn_i == qfn_d;
    const uint8_t * qbuf_i = inj_shares_d ? g_fuse_qd : g_fuse_qi;

    float * out = (float *) dst->data;
    const float sc = 1.0f / (float) HC; // ggml_scale factor (production: 1.0f / (float) HC)
    float * xn_buf = folded ? g_fuse_xn : out;
    const int64_t xn_stride = folded ? D : OUT_W;

    // row pointer of xn for token t as vec_dot's second operand: F32 -> xn_buf in place, else packed bytes
    auto xq_row = [&](ggml_type ty, const uint8_t * qbuf, int64_t t) -> const void * {
        return ty == GGML_TYPE_F32 ? (const void *) (xn_buf + t * xn_stride)
                                   : (const void *) (qbuf + t * ggml_row_size(ty, D));
    };
    auto lo_row = [&](int64_t t) -> const void * {
        return vu == GGML_TYPE_F32 ? (const void *) (g_fuse_lo + t * R)
                                   : (const void *) (g_fuse_qu + t * ggml_row_size(vu, R));
    };
    auto hc_matvec_slice = [&](const ggml_tensor * w, const ggml_type_traits_cpu * tr, int64_t K,
                               auto && act_fn, float * dst_base, int64_t dst_stride, int64_t r0, int64_t nc,
                               int64_t t0, int64_t gn, float scale) {
        if (nc <= 0 || gn <= 0) return;
        if (fg_is_repacked(w)) {
            const uint8_t * wp = (const uint8_t *) w->data + (size_t) r0 * w->nb[1];
            if (gn == 1 && w->type != GGML_TYPE_Q6_K && w->type != GGML_TYPE_Q4_K) {
                repack_gemv(w->type, (int) K, dst_base, wp, act_fn(t0), (int) nc);
            } else {
                float * outs[8];
                const void * acts[8];
                for (int64_t i = 0; i < gn; ++i) {
                    outs[i] = dst_base + i * dst_stride;
                    acts[i] = act_fn(t0 + i);
                }
                if (!g_repack_ops.vl_gemv || !g_repack_ops.vl_gemv(repack_vl_ty(w->type), (int) K, outs, wp, acts, (int) gn, (int) nc)) {
                    for (int64_t i = 0; i < gn; ++i) repack_gemv(w->type, (int) K, outs[i], wp, acts[i], (int) nc);
                }
            }
            if (scale != 1.0f) {
                for (int64_t i = 0; i < gn; ++i) {
                    float * row = dst_base + i * dst_stride;
                    for (int64_t j = 0; j < nc; ++j) row[j] *= scale;
                }
            }
        } else {
            for (int64_t i = 0; i < gn; ++i) {
                const void * a = act_fn(t0 + i);
                float * row = dst_base + i * dst_stride;
                for (int64_t j = 0; j < nc; ++j) {
                    float s = 0.0f;
                    tr->vec_dot((int) K, &s, 0, (const char *) w->data + (r0 + j) * w->nb[1], 0, a, 0, 1);
                    row[j] = scale == 1.0f ? s : s * scale;
                }
            }
        }
    };
    auto hc_matvec = [&](const ggml_tensor * w, const ggml_type_traits_cpu * tr, int64_t K,
                         auto && act_fn, float * dst_base, int64_t dst_stride, int64_t r0, int64_t r1, float scale) {
        if (r1 <= r0) return;
        const int64_t nc = r1 - r0;
        for (int64_t t0 = 0; t0 < nt; t0 += 8) {
            const int64_t gn = std::min<int64_t>(8, nt - t0);
            hc_matvec_slice(w, tr, K, act_fn, dst_base + t0 * dst_stride + r0, dst_stride, r0, nc, t0, gn, scale);
        }
    };

    int64_t lo = 0, hi = 0;
    const float * wnf = (const float *) wn->data;

#if defined(__ARM_NEON)
    if (folded && nt >= 2 && (embd % ggml_blck_size(vd)) == 0 && (!ti || inj_shares_d || (embd % ggml_blck_size(vi)) == 0)) {
        // (a)+(b) Fused NEON RMSNorm + scale + L1 quantise per (token, hc) row -> 1 barrier instead of 3!
        // Only when nt >= 2 (nt*HC >= 8) so all 8 cores stay saturated.
        const size_t qd_row_sz = (vd != GGML_TYPE_F32) ? ggml_row_size(vd, D) : 0;
        const size_t qd_hc_sz  = (vd != GGML_TYPE_F32) ? ggml_row_size(vd, embd) : 0;
        const size_t qi_row_sz = (ti && !inj_shares_d && vi != GGML_TYPE_F32) ? ggml_row_size(vi, D) : 0;
        const size_t qi_hc_sz  = (ti && !inj_shares_d && vi != GGML_TYPE_F32) ? ggml_row_size(vi, embd) : 0;
        fuse_split(nt * HC, ith, nth, 1, lo, hi);
        for (int64_t r = lo; r < hi; ++r) {
            const int64_t t = r / HC;
            const int64_t hc = r % HC;
            const float * xr = (const float *) ((const char *) x->data + t * x->nb[2] + hc * x->nb[1]);
            const float * wr = wnf + hc * embd;
            float * yr = xn_buf + t * D + hc * embd;
            const double mean = fg_neon_sum_sq_f64(xr, embd) / (double) embd;
            const float scale = 1.0f / sqrtf((float) mean + EPS);
            const float32x4_t vs = vdupq_n_f32(scale);
            int64_t i0 = 0;
            for (; i0 + 4 <= embd; i0 += 4) {
                vst1q_f32(yr + i0, vmulq_f32(vmulq_f32(vld1q_f32(xr + i0), vs), vld1q_f32(wr + i0)));
            }
            for (; i0 < embd; ++i0) yr[i0] = (xr[i0] * scale) * wr[i0];
            if (vd != GGML_TYPE_F32) {
                qfn_d(yr, g_fuse_qd + t * qd_row_sz + hc * qd_hc_sz, embd);
            }
            if (ti && !inj_shares_d && vi != GGML_TYPE_F32) {
                qfn_i(yr, g_fuse_qi + t * qi_row_sz + hc * qi_hc_sz, embd);
            }
        }
        bar->wait(ith, nth); // barrier 1
    } else if (folded && nt == 1) {
        // nt == 1: 4 threads compute NEON rms scale (0.3 us), then ALL 8 threads fuse scale+quantise (1024 floats/core).
        fuse_split(HC, ith, nth, 1, lo, hi);
        for (int64_t hc = lo; hc < hi; ++hc) {
            const float * xr = (const float *) ((const char *) x->data + hc * x->nb[1]);
            const double mean = fg_neon_sum_sq_f64(xr, embd) / (double) embd;
            g_fuse_rs[hc] = 1.0f / sqrtf((float) mean + EPS);
        }
        bar->wait(ith, nth); // barrier 1
        const int64_t bs_d = vd != GGML_TYPE_F32 ? ggml_blck_size(vd) : 4;
        const int64_t bs_i = (ti && !inj_shares_d && vi != GGML_TYPE_F32) ? ggml_blck_size(vi) : 4;
        const int64_t blk = std::max<int64_t>(bs_d, bs_i);
        int64_t k0 = 0, k1 = 0;
        fuse_split(D, ith, nth, blk, k0, k1);
        for (int64_t k = k0; k < k1; k += blk) {
            const int64_t hc = k / embd;
            const int64_t i0 = k % embd;
            const int64_t kn = std::min<int64_t>(blk, k1 - k);
            const float * xr = (const float *) ((const char *) x->data + hc * x->nb[1]) + i0;
            const float * wr = wnf + k;
            float * yr = xn_buf + k;
            const float32x4_t vs = vdupq_n_f32(g_fuse_rs[hc]);
            for (int64_t j = 0; j < kn; j += 4) {
                vst1q_f32(yr + j, vmulq_f32(vmulq_f32(vld1q_f32(xr + j), vs), vld1q_f32(wr + j)));
            }
            if (vd != GGML_TYPE_F32) {
                qfn_d(yr, g_fuse_qd + ggml_row_size(vd, k), kn);
            }
            if (ti && !inj_shares_d && vi != GGML_TYPE_F32) {
                qfn_i(yr, g_fuse_qi + ggml_row_size(vi, k), kn);
            }
        }
        bar->wait(ith, nth); // barrier 2
    } else
#endif
    {
        // (a1) rms scale per (token, hc row): ggml_compute_forward_rms_norm_f32, one thread per row
        fuse_split(nt * HC, ith, nth, 1, lo, hi);
        for (int64_t r = lo; r < hi; ++r) {
            const int64_t t = r / HC;
            const int64_t hc = r % HC;
            const float * xr = (const float *) ((const char *) x->data + t * x->nb[2] + hc * x->nb[1]);
            double sum = 0.0;
            for (int64_t i0 = 0; i0 < embd; ++i0) {
                sum += (double) (xr[i0] * xr[i0]);
            }
            const float mean = sum / embd;
            g_fuse_rs[r] = 1.0f / sqrtf(mean + EPS);
        }
        bar->wait(ith, nth); // barrier 1

        // (a2) xn = (x * scale) * w_norm, element-wise; w_norm[hc * embd + i0] (ggml_mul broadcast over tokens)
        fuse_split(nt * D, ith, nth, 1, lo, hi);
        for (int64_t e = lo; e < hi; ++e) {
            const int64_t t = e / D;
            const int64_t k = e % D;
            const int64_t hc = k / embd;
            const int64_t i0 = k % embd;
            const float xv = *(const float *) ((const char *) x->data + t * x->nb[2] + hc * x->nb[1] + i0 * x->nb[0]);
            xn_buf[t * xn_stride + k] = xv * g_fuse_rs[t * HC + hc] * wnf[k];
        }
        bar->wait(ith, nth); // barrier 2

        // (b) quantise xn for the matvec operands that are not F32 (must use vec_dot_type's from_float, e.g. Q8_K for Q4_K/Q5_K/Q6_K!)
        if (vd != GGML_TYPE_F32) {
            fuse_quant_part(vd, qfn_d, xn_buf, xn_stride, g_fuse_qd, D, nt, ith, nth);
        }
        if (ti && !inj_shares_d && vi != GGML_TYPE_F32) {
            fuse_quant_part(vi, qfn_i, xn_buf, xn_stride, g_fuse_qi, D, nt, ith, nth);
        }
        bar->wait(ith, nth); // barrier 3
    }

    // (c) down rows (R, scaled by 1/HC into g_fuse_pre) and inject rows (n_inj, assigned to last thread to avoid thread-0 stall)
    const int64_t align_d = fg_is_repacked(wd) ? repack_nr_group(wd->type) : 1;
    fuse_split(R, ith, nth, align_d, lo, hi);
    hc_matvec(wd, td, D, [&](int64_t t) { return xq_row(vd, g_fuse_qd, t); }, g_fuse_pre, R, lo, hi, sc);
    if (wi && ith == nth - 1) {
        float * inj_dst = folded ? (out + embd * nt_full) : (out + 2 * D);
        const int64_t inj_stride = folded ? n_inj : OUT_W;
        hc_matvec(wi, ti, D, [&](int64_t t) { return xq_row(vi, qbuf_i, t); }, inj_dst, inj_stride, 0, n_inj, sc);
    }
    bar->wait(ith, nth); // barrier 4 (2 in folded mode)

    // (d)+(e) lo = silu(pre) + quantise lo for w_up in a single barrier (R = 256 floats/token):
    // each thread processes whole tokens it owns, eliminating one 80x/step spin barrier.
    const size_t qu_stride = (vu != GGML_TYPE_F32) ? ggml_row_size(vu, R) : 0;
    for (int64_t t = ith; t < nt; t += nth) {
        ggml_vec_silu_f32((int) R, g_fuse_lo + t * R, g_fuse_pre + t * R);
        if (vu != GGML_TYPE_F32) {
            qfn_u(g_fuse_lo + t * R, g_fuse_qu + t * qu_stride, R);
        }
    }
    bar->wait(ith, nth); // barrier 5 (3 in folded mode)

    // (f) gate rows (or folded gate + hc_pre_gated directly into contiguous mixed [embd, nt])
    const int64_t align_u = fg_is_repacked(wu) ? repack_nr_group(wu->type) : 4;
    if (folded) {
        fg_ctx * tap_c = (bar && bar->tap_slot >= 0) ? (fg_ctx *) bar->tap_ctx : nullptr;
        const bool do_tap = tap_c && tap_c->dflash_taps.active && bar->tap_slot < tap_c->dflash_taps.n_taps &&
                            !tap_c->dflash_taps.buf.empty();
        const int64_t tap_stride = do_tap ? (int64_t) tap_c->dflash_taps.n_taps * embd : 0;
        const int64_t tap_skip = do_tap ? tap_c->dflash_taps.last_skip : 0;
        const int64_t tap_tok_off = do_tap ? bar->tap_tok_off : 0;
        float * tap_base = do_tap ? (tap_c->dflash_taps.buf.data() + (size_t) bar->tap_slot * (size_t) embd) : nullptr;

        int64_t e0 = 0, e1 = 0;
        fuse_split(embd, ith, nth, align_u, e0, e1);
        constexpr int64_t EB = 256;
        alignas(64) float gtmp[HC][8 * EB];
        for (int64_t t0 = 0; t0 < nt; t0 += 8) {
            const int64_t gn = std::min<int64_t>(8, nt - t0);
            for (int64_t eb0 = e0; eb0 < e1; eb0 += EB) {
                const int64_t en = std::min<int64_t>(EB, e1 - eb0);
                for (int64_t s = 0; s < HC; ++s) {
                    hc_matvec_slice(wu, tu, R, lo_row, gtmp[s], en, s * embd + eb0, en, t0, gn, 1.0f);
                }
                for (int64_t ti_idx = 0; ti_idx < gn; ++ti_idx) {
                    const int64_t t = t0 + ti_idx;
                    const float * x0 = xn_buf + t * D + 0 * embd + eb0;
                    const float * x1 = xn_buf + t * D + 1 * embd + eb0;
                    const float * x2 = xn_buf + t * D + 2 * embd + eb0;
                    const float * x3 = xn_buf + t * D + 3 * embd + eb0;
                    const float * g0 = gtmp[0] + ti_idx * en;
                    const float * g1 = gtmp[1] + ti_idx * en;
                    const float * g2 = gtmp[2] + ti_idx * en;
                    const float * g3 = gtmp[3] + ti_idx * en;
                    float * yp = out + t * embd + eb0;
                    const int64_t gtok = tap_tok_off + t;
                    float * tp = (do_tap && gtok >= tap_skip)
                        ? (tap_base + (size_t) (gtok - tap_skip) * (size_t) tap_stride + (size_t) eb0)
                        : nullptr;
                    int64_t i = 0;
#if defined(__ARM_NEON)
                    const float32x4_t vinv = vdupq_n_f32(sc);
                    for (; i + 4 <= en; i += 4) {
                        float32x4_t acc = vmulq_f32(vld1q_f32(x0 + i), fg_neon_sigmoid_f32x4(vld1q_f32(g0 + i)));
                        acc = vfmaq_f32(acc, vld1q_f32(x1 + i), fg_neon_sigmoid_f32x4(vld1q_f32(g1 + i)));
                        acc = vfmaq_f32(acc, vld1q_f32(x2 + i), fg_neon_sigmoid_f32x4(vld1q_f32(g2 + i)));
                        acc = vfmaq_f32(acc, vld1q_f32(x3 + i), fg_neon_sigmoid_f32x4(vld1q_f32(g3 + i)));
                        const float32x4_t res_v = vmulq_f32(acc, vinv);
                        vst1q_f32(yp + i, res_v);
                        if (tp) vst1q_f32(tp + i, res_v);
                    }
#endif
                    for (; i < en; ++i) {
                        const float acc = x0[i] / (1.0f + expf(-g0[i])) + x1[i] / (1.0f + expf(-g1[i]))
                                        + x2[i] / (1.0f + expf(-g2[i])) + x3[i] / (1.0f + expf(-g3[i]));
                        const float v = acc * sc;
                        yp[i] = v;
                        if (tp) tp[i] = v;
                    }
                }
            }
        }
    } else {
        const int64_t align_raw = fg_is_repacked(wu) ? repack_nr_group(wu->type) : 1;
        fuse_split(D, ith, nth, align_raw, lo, hi);
        hc_matvec(wu, tu, R, lo_row, out + D, OUT_W, lo, hi, 1.0f);
    }
}

// True when the vec_dot path of fuse_hc_mix_op is what ggml's mul_mat computes for this weight at nt tokens.
bool fuse_w_ok(int64_t nt, const ggml_tensor * w, bool exact = false) {
    if (!w) return true;
    if (fg_is_repacked(w) && g_repack_ops.gemv_q4k && repack_type_ok(w->type)) {
        return nt >= 1 && nt <= 8;
    }
    if (exact) {
        if (nt < 1 || nt > 8) return false;
        const auto * tr = ggml_get_type_traits_cpu(w->type);
        return tr && tr->vec_dot && (w->type == GGML_TYPE_F32 || tr->from_float != nullptr);
    }
    switch (w->type) {
        case GGML_TYPE_F32:
            return nt <= 8;
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_0:
            return nt == 1;
        default: {
            const char * forced = std::getenv("GGML_CPU_TILED_MM_FORCE");
            return nt == 1 && !(forced && std::atoi(forced) == 1);
        }
    }
}

// Caller contract: use the fused node only when this returns true; otherwise keep build_hc_mix.
bool fuse_hc_mix_supported(int64_t nt, const ggml_tensor * w_down, const ggml_tensor * w_up, const ggml_tensor * w_inject, bool exact = false) {
    return nt >= 1 && nt <= FUSE_MAX_TOK && fuse_w_ok(nt, w_down, exact) && fuse_w_ok(nt, w_up, exact) && fuse_w_ok(nt, w_inject, exact);
}

// Builds the custom node. bar: a FuseBarrier that outlives the graph's compute (e.g. fg_ctx::fuse_barrier()).
// Mode bar->param == 0: returns dst F32 [2*HC*embd + n_inj, nt].
// Mode bar->param == 1 (folded hc_pre_gated): returns dst F32 [(embd + n_inj) * nt, 1] where
//   [0, embd*nt) is contiguous mixed [embd, nt] and [embd*nt, (embd+n_inj)*nt) is contiguous inject [n_inj, nt].
ggml_tensor * fuse_build_hc_mix(ggml_context * ctx0, FuseBarrier * bar, ggml_tensor * x, ggml_tensor * w_norm,
                                ggml_tensor * w_down, ggml_tensor * w_up, ggml_tensor * w_inject, bool exact = false) {
    const int64_t embd = x->ne[0];
    const int64_t D = HC * embd;
    const int64_t nt = x->ne[2];
    GGML_ASSERT(fuse_hc_mix_supported(nt, w_down, w_up, w_inject, exact));
    const int64_t n_inj = w_inject ? w_inject->ne[1] : 0;
    ggml_tensor * args[5] = {x, w_norm, w_down, w_up, w_inject};
    const int n_args = w_inject ? 5 : 4;
    if (bar && bar->param == 1) {
        return ggml_custom_4d(ctx0, GGML_TYPE_F32, (embd + n_inj) * nt, 1, 1, 1, args, n_args, fuse_hc_mix_op,
                              GGML_N_TASKS_MAX, bar);
    }
    return ggml_custom_4d(ctx0, GGML_TYPE_F32, 2 * D + n_inj, nt, 1, 1, args, n_args, fuse_hc_mix_op,
                          GGML_N_TASKS_MAX, bar);
}

// Caller side, replacing build_hc_mix's first half for il >= 0 (nt = res_hc->ne[2]):
//   ggml_tensor * f = fuse_build_hc_mix(ctx0, bar, res_hc, L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up, L.hc_attn_inject);
//   const size_t rs = N_EMBD * sizeof(float);
//   ggml_tensor * xn     = ggml_view_3d(ctx0, f, N_EMBD, HC, nt, rs, f->nb[1], 0);       // [N_EMBD, HC, nt]
//   ggml_tensor * gate   = ggml_view_3d(ctx0, f, N_EMBD, HC, nt, rs, f->nb[1], HC * rs); // [N_EMBD, HC, nt]
//   ggml_tensor * inject = ggml_view_2d(ctx0, f, HC, nt, f->nb[1], 2 * HC * rs);         // [HC, nt], as build_hc_mix's inject
//   ggml_tensor * mixed  = ggml_dsv4_hc_pre_gated(ctx0, xn, gate, 1.0f / (float) HC);   // unchanged ggml node
// The views are strided (nb[2] = OUT_W * 4); ggml_compute_forward_dsv4_hc_pre reads through nb, so this is valid.

} // namespace

// Model-free check: fused node vs the ggml subgraph build_hc_mix builds (rms_norm, mul, reshape, mul_mat, scale, silu),
// compared bitwise on xn, gate and inject, read back through the same views the caller uses. Returns 0 on pass.
int fg_selftest_fuse_hc(int nth) {
    struct Case { int64_t nt; ggml_type t_down, t_up, t_inj; };
    const Case cases[] = {
        {1, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_F32},
        {1, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0},
        {1, GGML_TYPE_Q8_0, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0},
        {1, GGML_TYPE_Q5_K, GGML_TYPE_Q5_K, GGML_TYPE_Q5_K},
        {3, GGML_TYPE_F32,  GGML_TYPE_F32,  GGML_TYPE_F32},
        {3, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0}, // not supported at 3 tokens (llamafile route): must be skipped
    };
    const int64_t D = FUSE_D, NI = HC;
    int fails = 0;
    for (const Case & cs : cases) {
        const int64_t R = (ggml_blck_size(cs.t_up) > 32) ? 256 : HC_LR;
        const int64_t nt = cs.nt;
        const size_t mem = 128u << 20;
        std::vector<uint8_t> buf(mem);
        ggml_init_params ip = {mem, buf.data(), false};
        ggml_context * ctx = ggml_init(ip);
        uint64_t s = 0x2545F4914F6CDD1Dull;
        auto rnd = [&]() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (float) ((s >> 11) * (1.0 / 9007199254740992.0)) * 2.0f - 1.0f; };
        // k x n matrix (ne0 = k, ne1 = n) of type ty, quantised like fg_selftest_exec does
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
        ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, N_EMBD, HC, nt);
        for (int64_t i = 0; i < ggml_nelements(x); ++i) ((float *) x->data)[i] = rnd();
        ggml_tensor * wn = mat(GGML_TYPE_F32, N_EMBD, HC, 1.0f);
        ggml_tensor * wd = mat(cs.t_down, D, R, 0.05f);
        ggml_tensor * wu = mat(cs.t_up, R, D, 0.05f);
        ggml_tensor * wi = mat(cs.t_inj, D, NI, 0.05f);

        if (!fuse_hc_mix_supported(nt, wd, wu, wi)) {
            std::fprintf(stderr, "fg_selftest_fuse_hc nth %d tokens %d: unsupported (ggml takes the llamafile/tiled route), skipped\n",
                         nth, (int) nt);
            ggml_free(ctx);
            continue;
        }

        // reference: the subgraph build_hc_mix builds for il >= 0, without the DSV4_HC_PRE that consumes it
        ggml_tensor * xr  = ggml_mul(ctx, ggml_rms_norm(ctx, x, EPS), wn);
        ggml_tensor * xr2 = ggml_reshape_2d(ctx, xr, D, nt);
        ggml_tensor * lo  = ggml_silu(ctx, ggml_scale(ctx, ggml_mul_mat(ctx, wd, xr2), 1.0f / (float) HC));
        ggml_tensor * gate_r = ggml_mul_mat(ctx, wu, lo);
        ggml_tensor * inj_r  = ggml_scale(ctx, ggml_mul_mat(ctx, wi, xr2), 1.0f / (float) HC);
        ggml_cgraph * gr = ggml_new_graph(ctx);
        ggml_build_forward_expand(gr, xr2);
        ggml_build_forward_expand(gr, gate_r);
        ggml_build_forward_expand(gr, inj_r);
        ggml_graph_compute_with_ctx(ctx, gr, nth);
        std::vector<float> r_xn((size_t) (D * nt)), r_gate((size_t) (D * nt)), r_inj((size_t) (NI * nt));
        std::memcpy(r_xn.data(), xr2->data, r_xn.size() * sizeof(float));
        std::memcpy(r_gate.data(), gate_r->data, r_gate.size() * sizeof(float));
        std::memcpy(r_inj.data(), inj_r->data, r_inj.size() * sizeof(float));

        // fused node and the views a caller takes from it
        FuseBarrier bar;
        ggml_tensor * f = fuse_build_hc_mix(ctx, &bar, x, wn, wd, wu, wi);
        const size_t rs = N_EMBD * sizeof(float);
        ggml_tensor * xn_v   = ggml_view_3d(ctx, f, N_EMBD, HC, nt, rs, f->nb[1], 0);
        ggml_tensor * gate_v = ggml_view_3d(ctx, f, N_EMBD, HC, nt, rs, f->nb[1], HC * rs);
        ggml_tensor * inj_v  = ggml_view_2d(ctx, f, NI, nt, f->nb[1], 2 * HC * rs);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, f);
        ggml_graph_compute_with_ctx(ctx, gf, nth);

        bool ok_xn = true, ok_gate = true, ok_inj = true;
        for (int64_t t = 0; t < nt; ++t) {
            ok_xn   &= std::memcmp((const char *) xn_v->data + t * xn_v->nb[2], r_xn.data() + t * D, D * sizeof(float)) == 0;
            ok_gate &= std::memcmp((const char *) gate_v->data + t * gate_v->nb[2], r_gate.data() + t * D, D * sizeof(float)) == 0;
            ok_inj  &= std::memcmp((const char *) inj_v->data + t * inj_v->nb[1], r_inj.data() + t * NI, NI * sizeof(float)) == 0;
        }
        const bool ok = ok_xn && ok_gate && ok_inj;
        std::fprintf(stderr, "fg_selftest_fuse_hc nth %d tokens %d: bitwise %d (w_inject %s; xn %d gate %d inject %d)\n", nth,
                     (int) nt, (int) ok, ggml_type_name(cs.t_inj), (int) ok_xn, (int) ok_gate, (int) ok_inj);
        if (!ok) ++fails;

        // Also check folded hc_pre_gated mode (bar->param == 1) against reference xn + gate + hc_pre_gated.
        FuseBarrier bar_fold;
        bar_fold.param = 1;
        ggml_tensor * ff = fuse_build_hc_mix(ctx, &bar_fold, x, wn, wd, wu, wi);
        ggml_tensor * mix_v = ggml_view_2d(ctx, ff, N_EMBD, nt, N_EMBD * sizeof(float), 0);
        ggml_tensor * inj_f = ggml_view_2d(ctx, ff, NI, nt, NI * sizeof(float), (size_t) N_EMBD * (size_t) nt * sizeof(float));
        ggml_cgraph * gff = ggml_new_graph(ctx);
        ggml_build_forward_expand(gff, ff);
        ggml_graph_compute_with_ctx(ctx, gff, nth);
        double max_mix_err = 0.0, max_inj_err = 0.0;
        for (int64_t t = 0; t < nt; ++t) {
            const float * got_m = (const float *) ((const char *) mix_v->data + t * mix_v->nb[1]);
            for (int64_t i = 0; i < N_EMBD; ++i) {
                float ref = 0.0f;
                for (int64_t s = 0; s < HC; ++s) {
                    const float xv = r_xn[t * D + s * N_EMBD + i];
                    const float gv = r_gate[t * D + s * N_EMBD + i];
                    ref += xv / (1.0f + expf(-gv));
                }
                ref *= 1.0f / (float) HC;
                max_mix_err = std::max(max_mix_err, (double) std::fabs(got_m[i] - ref));
            }
            const float * got_i = (const float *) ((const char *) inj_f->data + t * inj_f->nb[1]);
            for (int64_t j = 0; j < NI; ++j) {
                max_inj_err = std::max(max_inj_err, (double) std::fabs(got_i[j] - r_inj[t * NI + j]));
            }
        }
        const bool ok_fold = max_mix_err < 1e-5 && max_inj_err < 1e-5;
        std::fprintf(stderr, "fg_selftest_fuse_hc folded nth %d tokens %d: ok %d (max_mix %.3e max_inj %.3e)\n",
                     nth, (int) nt, (int) ok_fold, max_mix_err, max_inj_err);
        if (!ok_fold) ++fails;
        ggml_free(ctx);
    }
    return fails == 0 ? 0 : 1;
}
