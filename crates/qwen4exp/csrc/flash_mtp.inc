// flash_mtp.inc (WP-T2): MTP speculative decoding inside the graph port. Included at the end of flash_graph.cpp
// (one translation unit: it uses G, fg_model, fg_ctx). The hooks in flash_graph.cpp are small and marked "T2":
// one more slot in the per-layer arrays (index N_LAYER = the head block blk.48), G::vmode / cols_exact, the
// fg_decode_impl(ext) split, fg_ctx::pend.
//
// 1. Verify (fg_verify / fg_commit). A verify evaluates [t, d_1..d_k] at the next positions with every row
//    computed exactly as that token's one-token decode:
//      - dense matmuls: mm_cols_op, per column production's one-token path (from_float of the column into the
//        weight type's vec_dot_type, then the nrc = 1 fold per weight row). ggml's own mul_mat at 2+ columns may
//        take llamafile sgemm (Q8_0 / F32) or the 2-row i8mm kernels (even widths), which round differently;
//        at one column it is exactly this (sgemm returns false for n < 2, the tiled path needs >= 8 columns);
//      - attention: the fixed-chunk routine (row alone == row in a batch, selftest);
//      - experts: the row-wise streaming op (<= 16 rows); GDN: the fused op is token-sequential and its K > 1
//        snapshot path runs the same arithmetic in a scratch state.
//    The recurrent state is not advanced by the graph: the GDN op writes one state snapshot per token into its
//    (output-flagged) result, the conv inputs are kept; fg_commit(m) copies snapshot slot n - m and the conv
//    window [m, m + cols) into the state. KV / indexer cells are written by position; cells at or beyond the
//    committed position are masked by rank and rewritten later (a k-pool is re-pooled when it completes again).
// 2. fg_decode_h: a prefill ubatch that returns h of every row (the head needs every position).
// 3. The head (fg_mtp_attach / fg_mtp_ctx_init / fg_mtp_step): the fork's graph_mtp (qwen4exp.cpp at da5852f):
//    res = eh_proj([enorm(embd(t)) ; hnorm(h)]) per hc stream, one QSA attention block with its own cells, its
//    own MoE (mapped experts, production mul_mat_id), hc_head mixer, output. The head file carries separate
//    hc_*_down / hc_*_inject (the fork's `*_down_inject` is an optional merged form of the same rows).
//    Restricted draft output: fg_mtp_set_vocab copies the chosen rows of output.weight.

struct fg_mtp_model {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    std::map<std::string, ggml_tensor *> by_name;
    ggml_tensor *eh_proj = nullptr, *enorm = nullptr, *hnorm = nullptr, *hc_head_norm = nullptr, *hc_head_down = nullptr, *hc_head_up = nullptr;
    // restricted draft vocabulary: rows of output.weight
    ggml_context * sub_ctx = nullptr;
    ggml_tensor * out_sub = nullptr;
    void * sub_data = nullptr;
    std::vector<int32_t> sub_ids;
};

struct fg_mtp_slot {
    fg_ctx::DecCache dc;
    ggml_tensor * h_in = nullptr;
    ggml_tensor * hrow = nullptr;
    ggml_tensor * out = nullptr;
    void reset() {
        dc.reset();
        h_in = hrow = out = nullptr;
    }
};

// Only the immutable static table is shared. A cached graph may retain the
// address of rows, so allocate once and overwrite complete interleaved groups.
struct MtpTail {
    static constexpr int base = 16384, capacity = 256;
    bool enabled = false;
    size_t seen = 0;
    int count = 0, next = 0;
    // One second chance per group. A frequently reused identifier survives
    // a stream of one-off symbols without widening the projection.
    uint32_t recent = 0;
    static_assert(capacity / 8 == 32);
    std::vector<uint8_t> rows;
    std::vector<int32_t> ids;
    std::vector<uint8_t> duplicate;

    static bool supported(const fg_model & m) {
        const auto & ids = m.mtp->sub_ids;
        const auto * w = m.output;
        // Bound row storage to 2 MiB even for an unexpected GGUF shape.
        return m.kept_ids.empty() && ids.size() == base && std::is_sorted(ids.begin(), ids.end()) &&
            w && w->data && ggml_is_contiguous(w) && w->nb[1] <= 8192 &&
            w->ne[1] <= INT32_MAX && w->ne[1] % 8 == 0;
    }

    void reset() {
        seen = count = next = recent = 0;
        ids.clear();
    }

    int sync(const fg_ctx & c) {
        if (!enabled) return 0;
        const auto & h = *c.m->mtp;
        const auto * w = c.m->output;
        // Never observe provisional linear rows or tree siblings.
        const size_t end = c.pend.active ? c.pend.p0 : c.toks.size();
        if (seen > end) reset();
        // Rebuilding from a long checkpoint must not page in every output
        // group ever mentioned. Only copy final survivors, even on cold prefill.
        constexpr size_t history = 4096;
        if (end - seen > history) {
            reset();
            seen = end - history;
        }
        uint32_t dirty = 0;
        for (; seen < end; ++seen) {
            const int32_t id = c.toks[seen];
            // A corpus shortlist can omit low IDs and include high IDs.
            if (id < 0 || id >= w->ne[1] ||
                std::binary_search(h.sub_ids.begin(), h.sub_ids.end(), id)) continue;
            const int32_t first = id & ~7;
            if (first > w->ne[1] - 8) continue;
            int i = 0;
            for (; i < count; i += 8) if (ids[i] == first) break;
            if (i < count) {
                recent |= 1u << (i / 8);
                continue;
            }
            if (ids.empty()) {
                rows.resize(capacity * w->nb[1]);
                ids.resize(capacity);
                duplicate.resize(capacity);
            }
            while (recent & (1u << (next / 8))) {
                recent &= ~(1u << (next / 8));
                next = (next + 8) % capacity;
            }
            ids[next] = first;
            dirty |= 1u << (next / 8);
            count = std::min(capacity, count + 8);
            next = (next + 8) % capacity;
        }
        const size_t stride = w->nb[1];
        for (int i = 0; dirty && i < count; i += 8) {
            const uint32_t bit = 1u << (i / 8);
            if (!(dirty & bit)) continue;
            dirty &= ~bit;
            const int32_t first = ids[i];
            std::memcpy(rows.data() + i * stride,
                        (const uint8_t *) w->data + first * stride, 8 * stride);
            for (int j = 0; j < 8; ++j) {
                ids[i + j] = first + j;
                duplicate[i + j] = std::binary_search(h.sub_ids.begin(), h.sub_ids.end(), first + j);
            }
        }
        // Bucket the graph shape to avoid rebuilding on every new group.
        return count == 0 ? 0 : count <= 32 ? 32 : count <= 128 ? 128 : capacity;
    }
};

// The screen is private to the draft graph. The verifier always uses m.output.
// Keep mutable tail groups on their original exact projection, so replacements
// and duplicate masking cannot leave stale proxy rows in a cached graph.
struct DraftScreen {
    std::vector<mtp_screen::Block> rows;
    std::unique_ptr<mtp_screen::ShortBatch> scratch;
    FuseBarrier barrier;
    int k = 128;
    const ggml_tensor * source = nullptr;

    void init(const ggml_tensor * w, bool force = false) {
        const char * mode = std::getenv("OXE_QWEN4_MTP_2BIT_SCREEN");
        if ((!force && (!mode || std::strcmp(mode, "1"))) || !w || !w->data || fg_is_repacked(w) ||
            !ggml_is_contiguous(w) || w->ne[0] <= 0 || w->ne[0] > 2048 ||
            w->ne[0] % 64 || w->ne[1] < 128 || w->ne[1] > N_VOCAB ||
            w->ne[2] != 1 || w->ne[3] != 1) return;
        const auto * t = ggml_get_type_traits_cpu(w->type);
        const auto convert = ggml_get_type_traits(w->type)->to_float;
        if (!t->vec_dot || (!convert && w->type != GGML_TYPE_F32)) return;
        if (t->vec_dot_type != GGML_TYPE_F32 &&
            (!ggml_get_type_traits_cpu(t->vec_dot_type)->from_float ||
             ggml_row_size(t->vec_dot_type, w->ne[0]) > 4096)) return;
        if (auto * val = std::getenv("OXE_QWEN4_MTP_2BIT_K")) {
            char * end = nullptr;
            long count = std::strtol(val, &end, 10);
            if (!*end && count >= 8 && count <= 128) k = (int)count;
        }
        const int d = (int)w->ne[0];
        std::vector<float> tmp(d);
        scratch = std::make_unique<mtp_screen::ShortBatch>();
        source = w;
        rows.resize(w->ne[1] * (d/64));
        for (int i = 0; i < w->ne[1]; ++i) {
            const auto * p = (const char *)w->data + i*w->nb[1];
            if (w->type == GGML_TYPE_F32) std::memcpy(tmp.data(), p, d*sizeof(float));
            else convert(p, tmp.data(), d);
            for (int j = 0; j < d/64; ++j)
                rows[i*(d/64)+j] = mtp_screen::pack(tmp.data()+64*j);
        }
    }

    static void score(ggml_tensor * dst, int ith, int nth, void * ud) {
        auto & s = *static_cast<DraftScreen *>(ud);
        const auto * x = dst->src[0];
        const int n = (int)dst->ne[0];
        if (dst->ne[1] <= 3 && nth > 1 && nth <= mtp_screen::ShortBatch::workers) {
            s.scratch->scan(s.rows.data(), (const float *)x->data, (int)x->ne[0]/64, n,
                            (int)dst->ne[1], ith, nth, (float *)dst->data, [&] { s.barrier.wait(ith, nth); });
            return;
        }
        for (int i = 0; i < dst->ne[1]; ++i)
            mtp_screen::score(s.rows.data(), (const float *)x->data+i*x->ne[0],
                              (int)x->ne[0]/64, n*ith/nth, n*(ith+1)/nth, (float *)dst->data+i*n);
    }

    static void exact(ggml_tensor * dst, int ith, int nth, void * ud) {
        const auto * w = dst->src[0];
        const auto * x = dst->src[1];
        const int n = (int)w->ne[1], d = (int)w->ne[0];
        const auto * t = ggml_get_type_traits_cpu(w->type);
        alignas(64) uint8_t tmp[4096];
        auto &s = *static_cast<DraftScreen *>(ud);
        const bool parallel = dst->ne[1] <= 3 && nth > 1 && nth <= mtp_screen::ShortBatch::workers;
        const auto *scores = (const float *)dst->src[2]->data;
        auto *logits = (float *)dst->data;
        if (parallel)
            s.scratch->select(scores, logits, n, (int)dst->ne[1], s.k, ith, nth,
                              [&] { s.barrier.wait(ith, nth); });
        for (int i = parallel ? 0 : ith; i < dst->ne[1]; i += parallel ? 1 : nth) {
            const float * v = (const float *)x->data+i*d;
            const void * act = v;
            if (t->vec_dot_type != GGML_TYPE_F32) {
                ggml_get_type_traits_cpu(t->vec_dot_type)->from_float(v,tmp,d);
                act = tmp;
            }
            auto dot = [&](int r) {
                float value;
                t->vec_dot(d, &value, 0, (const char *)w->data+r*w->nb[1], 0, act, 0, 1);
                return value;
            };
            if (parallel) {
                const auto &top = s.scratch->best[i];
                for (int j = ith; j < top.count; j += nth) {
                    int r = top.ids[j];
                    logits[i*n+r] = dot(r);
                }
            } else {
                mtp_screen::rescore(scores+i*n, n, s.k, logits+i*n, dot);
            }
        }
    }
};

struct fg_mtp_ctx {
    DraftScreen screen;
    MtpTail tail;
    ggml_context * sctx = nullptr;
    ggml_backend_buffer_t sbuf = nullptr;
    ggml_gallocr_t galloc = nullptr; // uncached fallback (large prefill catch-up n > 6)
    fg_mtp_slot slots[15];           // [0..5]: want==1, n==1..6; [6..11]: want==0, n==1..6; [12..14]: want==2 (batch), n==1..3
};

static void fg_reset_mtp_tail(fg_ctx * c) {
    if (c->mtp) c->mtp->tail.reset();
}

static void fg_mtp_sub_free(fg_mtp_model * mm) {
    if (mm->sub_ctx) ggml_free(mm->sub_ctx);
    std::free(mm->sub_data);
    mm->sub_ctx = nullptr;
    mm->out_sub = nullptr;
    mm->sub_data = nullptr;
    mm->sub_ids.clear();
}

static void fg_mtp_model_free(fg_model * m) {
    if (!m->mtp) return;
    fg_mtp_sub_free(m->mtp);
    if (m->mtp->buf) ggml_backend_buffer_free(m->mtp->buf);
    if (m->mtp->ctx) ggml_free(m->mtp->ctx);
    delete m->mtp;
    m->mtp = nullptr;
}

static ggml_tensor * fg_mtp_find_tensor(const fg_model * m, const char * name) {
    if (!m || !m->mtp || !name) return nullptr;
    auto it = m->mtp->by_name.find(name);
    return (it != m->mtp->by_name.end()) ? it->second : nullptr;
}

static void fg_mtp_ctx_free(fg_ctx * c) {
    if (!c->mtp) return;
    for (auto & sl : c->mtp->slots) {
        sl.reset();
        if (sl.dc.galloc) ggml_gallocr_free(sl.dc.galloc);
    }
    if (c->mtp->galloc) ggml_gallocr_free(c->mtp->galloc);
    if (c->mtp->sbuf) ggml_backend_buffer_free(c->mtp->sbuf);
    if (c->mtp->sctx) ggml_free(c->mtp->sctx);
    delete c->mtp;
    c->mtp = nullptr;
    const int64_t il = c->m ? c->m->shape.layers : N_LAYER;
    c->k_l[il] = c->v_l[il] = c->ik_l[il] = c->ik_tail[il] = c->pk_l[il] = nullptr;
}

#ifdef FG_WAVE3
#include "mtp_q45.h"

static int mtp_q45_mode(ggml_type type, ggml_vec_dot_t dot) {
    if (type == GGML_TYPE_Q5_K) {
        static const int q5 = mtp_q45_probe(dot, true);
        return q5;
    }
    static const int q4 = mtp_q45_probe(dot, false);
    return q4;
}
#endif

static size_t fg_mtp_release_prefill_scratch(fg_ctx * c) {
    if (!c || !c->mtp || !c->mtp->galloc) return 0;
    const size_t sz = ggml_gallocr_get_buffer_size(c->mtp->galloc, 0);
    if (sz == 0) return 0;
    ggml_gallocr_free(c->mtp->galloc);
    c->mtp->galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(c->backend));
    return sz;
}

namespace {

#ifdef FG_WAVE3
extern "C" void fg_mtp_q6(const void *, const void *, size_t, float *, size_t, size_t, size_t);

// The production archive is supplied separately. Check its nrc=1 contraction
// once before using the fused fold. -3 + 3*(1+2^-23) distinguishes FMADD
// from FMUL followed by FADD. Both columns use valid Q8_K block sums.
static bool mtp_q6_compatible(ggml_vec_dot_t dot) {
    static const bool compatible = [dot] {
        alignas(16) unsigned char w[2][210] = {};
        alignas(16) unsigned char a[2][2][292] = {};
        for (int b = 0; b < 2; ++b) {
            w[b][0] = 1;
            std::memset(w[b] + 128, 0xaa, 64);
            w[b][192] = 1;
            w[b][209] = 0x3c; // FP16 1
            const float d = b ? 0x1.000002p0f : -1.0f;
            for (auto & col : a) {
                std::memcpy(col[b], &d, sizeof(d));
                col[b][4] = col[b][260] = 3;
            }
        }
        float ref, got[2];
        dot(512, &ref, 0, w, 0, a, 0, 1);
        fg_mtp_q6(w, a, sizeof(a[0]), got, sizeof(float), 2, 2);
        if (got[0] == ref && got[1] == ref) return true;
        std::fprintf(stderr, "Q6_K MTP SDOT differs from linked ggml, using one-column dots\n");
        return false;
    }();
    return compatible;
}
#endif

void mm_cols_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    const ggml_tensor * w = dst->src[0];
    const ggml_tensor * x = dst->src[1];
    const int64_t K = w->ne[0], M = w->ne[1], n = x->ne[1];
    const auto * tw = ggml_get_type_traits_cpu(w->type);
    const ggml_type vdt = tw->vec_dot_type;
    const ggml_vec_dot_t vec_dot = tw->vec_dot;
    const size_t rs = ggml_row_size(vdt, K);
    // each thread packs the columns for itself (block-wise quantisers: the same bytes as ggml's per-thread
    // block ranges); no shared buffer, no barrier
    thread_local std::vector<char> q;
    const char * cols = (const char *) x->data;
    size_t stride = x->nb[1];
    if (x->type != vdt) {
        if (q.size() < rs * (size_t) n) q.resize(rs * (size_t) n);
        const ggml_from_float_t from_float = ggml_get_type_traits_cpu(vdt)->from_float;
        for (int64_t i = 0; i < n; ++i) from_float((const float *) ((const char *) x->data + i * x->nb[1]), q.data() + i * rs, K);
        cols = q.data();
        stride = rs;
    }
    const int64_t r0 = M * ith / nth, r1 = M * (ith + 1) / nth;
#ifdef FG_WAVE3
    // Selected heads write sparse rows only. Keep their individual dots below.
    if (r0 < r1 && (!ud || (int64_t)static_cast<const fg_ctx *>(ud)->head_rows.size() != n) &&
        mtp_raw_dense(w, cols, stride, n, (float *)dst->data + r0, dst->nb[1], r0, r1 - r0)) return;
#endif
    const auto * c = static_cast<const fg_ctx *>(ud);
#ifdef FG_WAVE3
    // Only full raw rows. Sparse heads below must leave unselected logits alone.
    if ((w->type == GGML_TYPE_Q4_K || w->type == GGML_TYPE_Q5_K) &&
        vdt == GGML_TYPE_Q8_K && n >= 2 && n <= 8 && K > 0 && K % 256 == 0 &&
        (!c || (int64_t)c->head_rows.size() != n) && !fg_is_repacked(w) && fg_wave3_enabled()) {
        const int mode = mtp_q45_mode(w->type, vec_dot);
        if (mode >= 0) {
            for (int64_t r = r0; r < r1; ++r) {
                fg_mtp_q45((const char *) w->data + r * w->nb[1], cols, stride,
                           (float *) dst->data + r, dst->nb[1], K / 256, n, mode);
            }
            return;
        }
    }
#endif
    if (c && (int64_t)c->head_rows.size() == n) {
        for (int64_t i = 0; i < n; ++i) {
            const auto & ids = c->head_rows[i];
            auto * out = (float *) ((char *) dst->data + i * dst->nb[1]);
            for (auto it = std::lower_bound(ids.begin(), ids.end(), r0); it != ids.end() && *it < r1; ++it) {
                const char * wr = (const char *) w->data + *it * w->nb[1];
                vec_dot((int) K, out + *it, 0, wr, 0, cols + i * stride, 0, 1);
            }
        }
        return;
    }
#ifdef FG_WAVE3
    // Only full rows share weights. Leave sparse head selections above untouched.
    if (w->type == GGML_TYPE_Q6_K && vdt == GGML_TYPE_Q8_K && n >= 2 && n <= 8 &&
        K > 0 && K % 256 == 0 && !fg_is_repacked(w) && fg_wave3_enabled() && mtp_q6_compatible(vec_dot)) {
        for (int64_t r = r0; r < r1; ++r) {
            fg_mtp_q6((const char *) w->data + r * w->nb[1], cols, stride,
                      (float *) dst->data + r, dst->nb[1], K / 256, n);
        }
        return;
    }
#endif
    for (int64_t r = r0; r < r1; ++r) {
        const char * wr = (const char *) w->data + r * w->nb[1];
        for (int64_t i = 0; i < n; ++i) {
            float s;
            vec_dot((int) K, &s, 0, wr, 0, cols + i * stride, 0, 1);
            ((float *) ((char *) dst->data + i * dst->nb[1]))[r] = s;
        }
    }
}

// The attention inputs of one ubatch at cells p0..p0+n-1 (positions, cell indices, the k-pool tables): the same
// values fg_decode_impl writes for the trunk (llama_memory_hybrid_idx_context::set_input_kpool, one sequence,
// cell == position). Kept in step with that block by hand until the two are unified on flash-m3.
void mtp_fill_attn_inputs(G & g, int n_tokens, uint32_t p0, uint32_t n_kv, uint32_t n_pool, uint32_t n_pool_real,
                          const std::vector<uint32_t> & new_pools, uint32_t n_new_g) {
    const uint32_t n_new = (uint32_t) new_pools.size();
    int32_t * pos = (int32_t *) g.inp_pos->data;
    for (int i = 0; i < n_tokens; ++i) {
        pos[i] = pos[n_tokens + i] = pos[2 * n_tokens + i] = (int32_t) (p0 + i);
        pos[3 * n_tokens + i] = 0;
    }
    int64_t * ki = (int64_t *) g.k_idxs->data;
    int64_t * vi = (int64_t *) g.v_idxs->data;
    int64_t * ii = (int64_t *) g.idx_k_idxs->data;
    for (int i = 0; i < n_tokens; ++i) ki[i] = vi[i] = ii[i] = p0 + i;
    const int32_t sentinel = (int32_t) n_kv;
    int32_t * pcell = g.pool_cells ? (int32_t *) g.pool_cells->data : nullptr;
    int32_t * pidx = g.pool_idxs ? (int32_t *) g.pool_idxs->data : nullptr;
    int32_t * nidx = (int32_t *) g.new_pool_idxs->data;
    int64_t * nrep = (int64_t *) g.new_pool_rep->data;
    int32_t * npos = (int32_t *) g.new_pool_pos->data;
    std::fill(npos, npos + 4 * n_new_g, 0);
    uint32_t i_new = 0;
    for (uint32_t ip = 0; ip < n_pool_real; ++ip) {
        const uint32_t j = ip * KPOOL;
        const uint32_t rep = j + KPOOL - 1;
        if (pcell) pcell[ip] = (int32_t) rep;
        if (pidx) {
            for (uint32_t k = 0; k < KPOOL; ++k) pidx[ip * KPOOL + k] = (int32_t) (j + k);
        }
        if (i_new < n_new && new_pools[i_new] == ip) {
            for (uint32_t k = 0; k < KPOOL; ++k) nidx[i_new * KPOOL + k] = (int32_t) (j + k);
            nrep[i_new] = rep;
            for (int a = 0; a < 4; ++a) npos[a * n_new_g + i_new] = (int32_t) j;
            ++i_new;
        }
    }
    GGML_ASSERT(i_new == n_new);
    if (n_new_g > n_new) {
        // pcell[ip] = ip * KPOOL + (KPOOL - 1) for ip in [0, n_pool_real); skip those exact slots in O(1).
        int64_t pad_cell = 0;
        for (uint32_t i = n_new; i < n_new_g; ++i, ++pad_cell) {
            while (pad_cell < (int64_t) n_pool_real * KPOOL && (pad_cell % KPOOL) == (KPOOL - 1)) ++pad_cell;
            for (uint32_t k = 0; k < KPOOL; ++k) nidx[i * KPOOL + k] = (int32_t) pad_cell;
            nrep[i] = pad_cell;
        }
    }
    if (pcell || pidx) {
        for (uint32_t ip = n_pool_real; ip < n_pool; ++ip) {
            if (pcell) pcell[ip] = (int32_t) p0;
            if (pidx) {
                for (uint32_t k = 0; k < KPOOL; ++k) pidx[ip * KPOOL + k] = sentinel;
            }
        }
    }
    if (g.inp_pos_last) {
        int32_t * pl = (int32_t *) g.inp_pos_last->data;
        const int32_t last_p = (int32_t) (p0 + (uint32_t) (n_tokens - 1));
        pl[0] = last_p;
        pl[1] = last_p;
        pl[2] = last_p;
        pl[3] = 0;
    }
    if (g.pool_mask) {
        ggml_fp16_t * pm = (ggml_fp16_t *) g.pool_mask->data;
        const ggml_fp16_t keep = ggml_fp32_to_fp16(0.0f), drop = ggml_fp32_to_fp16(-INFINITY);
        const int64_t pm_rows = g.pool_mask->ne[1];
        const int i_start = (pm_rows == 1 && n_tokens > 1) ? (n_tokens - 1) : 0;
        for (int64_t r = 0; r < pm_rows; ++r) {
            const int64_t rank = p0 + i_start + r;
            ggml_fp16_t * row = pm + (size_t) r * n_pool;
            std::fill(row, row + n_pool, drop);
            const uint32_t nv = std::min<uint32_t>(n_pool_real, (uint32_t) ((rank + 1) / KPOOL));
            std::fill(row, row + nv, keep);
        }
    }
    if (g.tail_idxs) {
        int32_t * tidx = (int32_t *) g.tail_idxs->data;
        const int64_t ti_rows = g.tail_idxs->ne[1];
        const int i_start = (ti_rows == 1 && n_tokens > 1) ? (n_tokens - 1) : 0;
        for (int64_t r = 0; r < ti_rows; ++r) {
            const int64_t rank = p0 + i_start + r;
            const uint32_t n_tail = (uint32_t) ((rank + 1) % KPOOL);
            for (uint32_t k = 0; k < KPOOL - 1; ++k) tidx[r * (KPOOL - 1) + k] = k < n_tail ? (int32_t) (rank - k) : sentinel;
        }
    }
}

} // namespace

extern "C" {

int fg_verify(fg_ctx * c, const int32_t * tokens, int n, int n_threads, float * logits_all, float * h_all) {
    if (!logits_all) return -6;
    const fg_ext ext = {1, logits_all, h_all, nullptr, nullptr};
    const size_t before = c->toks.size();
    const int r = fg_decode_impl(c, tokens, n, n_threads, nullptr, nullptr, &ext);
    if (r != 0 && c->toks.size() > before && !c->pend.active) c->toks.resize(before); // a failed verify leaves no tokens behind
    return r;
}

int fg_verify_argmax(fg_ctx * c, const int32_t * tokens, int n, int n_threads, int32_t * argmax_out, float * h_all) {
    if (!argmax_out) return -6;
    const fg_ext ext = {1, nullptr, h_all, argmax_out, nullptr};
    const size_t before = c->toks.size();
    const int r = fg_decode_impl(c, tokens, n, n_threads, nullptr, nullptr, &ext);
    if (r != 0 && c->toks.size() > before && !c->pend.active) c->toks.resize(before);
    return r;
}

int fg_verify_tree(fg_ctx * c, const int32_t * tokens, const int32_t * parents, int n, int n_threads, float * logits_all, float * h_all) {
    if (!logits_all || !parents) return -6;
    const fg_ext ext = {1, logits_all, h_all, nullptr, parents};
    const size_t before = c->toks.size();
    const int r = fg_decode_impl(c, tokens, n, n_threads, nullptr, nullptr, &ext);
    if (r != 0 && c->toks.size() > before && !c->pend.active) c->toks.resize(before);
    return r;
}

int fg_verify_legal(fg_ctx * c, const int32_t * tokens, const int32_t * parents, int n, int nth, float * scores, size_t count) {
    if (!parents || !scores || n < 1 || n > 16 || (int)c->head_rows.size() != n) return -6;
    size_t needed = 0;
    for (const auto & ids : c->head_rows) {
        if (!ids.empty() && ids.back() >= N_VOCAB) return -6;
        needed += ids.size();
    }
    if (needed != count) return -6;
    const fg_ext ext = {1, nullptr, nullptr, nullptr, parents};
    const size_t before = c->toks.size();
    const int rc = fg_decode_impl(c, tokens, n, nth, nullptr, nullptr, &ext);
    if (rc != 0) {
        if (c->toks.size() > before && !c->pend.active) c->toks.resize(before);
        return rc;
    }
    if (c->last_verify_n != n || !c->last_verify_logits) return -6;
    for (int i = 0; i < n; ++i)
        for (uint32_t id : c->head_rows[i])
            *scores++ = c->last_verify_logits[(size_t)i * N_VOCAB + id];
    return 0;
}

int fg_verify_tree_argmax(fg_ctx * c, const int32_t * tokens, const int32_t * parents, int n, int n_threads, int32_t * argmax_out, float * h_all) {
    if (!argmax_out || !parents) return -6;
    const fg_ext ext = {1, nullptr, h_all, argmax_out, parents};
    const size_t before = c->toks.size();
    const int r = fg_decode_impl(c, tokens, n, n_threads, nullptr, nullptr, &ext);
    if (r != 0 && c->toks.size() > before && !c->pend.active) c->toks.resize(before);
    return r;
}

// Keep the exact union of partition winners. A failed partition invalidates
// the entire union, so the sampler then reads exhaustive rows lazily.
int fg_verify_topk(fg_ctx *c, const int32_t *tokens, const int32_t *parents, int n,
                   int nth, int k, int32_t *winners, float *hidden) {
    if (!c || !tokens || !winners || n < 1 || n > FG_GRAPH_SLOTS ||
        !(k == 8 || k == 16 || k == 32 || k == 64)) return -6;
    auto &am = c->fused_am;
    for (auto &part : am.sample_hits) part.clear();
    am.sample_k = k;
    am.metal_hits = false;
    // No greedy reachability proof applies to a sampled tree.
    c->lane_drop_armed = 0;
    const int rc = parents ? fg_verify_tree_argmax(c, tokens, parents, n, nth, winners, hidden)
                           : fg_verify_argmax(c, tokens, n, nth, winners, hidden);
    am.sample_k = 0;
    am.saved_k = 0;
    if (!rc && am.done && am.nt == n && am.nth > 0 && am.nth <= 64) {
        for (int i = 0; i < am.nth; ++i)
            if (am.sample_hits[i].size() != size_t(n * k)) return 0;
        am.saved_k = k;
    }
    return rc;
}

// A single sorted partition is already the global top k. Multiple
// CPU partitions and invalid rows keep the exhaustive sampler path.
int fg_verify_compact(const fg_ctx *c, int row, float *scores, uint32_t *ids) {
    if (!c || !scores || !ids || row < 0 || row >= c->last_verify_n) return 0;
    const auto &am = c->fused_am;
    int k = am.saved_k;
    if (!am.metal_hits || k <= 0 || k > 64 || am.nth != 1 ||
        am.sample_hits[0].size() < size_t(row + 1) * k) return 0;
    for (int j = 0; j < k; ++j) {
        const auto hit = am.sample_hits[0][row * k + j];
        if (!std::isfinite(hit.score) || hit.score == 0 || unsigned(hit.id) >= N_VOCAB) return 0;
        scores[j] = hit.score;
        ids[j] = hit.id;
    }
    return k;
}

int fg_verify_candidate_row(const fg_ctx *c, int row, float *dst) {
    if (!c || !dst || row < 0 || row >= c->last_verify_n) return -1;
    const auto &am = c->fused_am;
    const int k = am.saved_k;
    if (!k) return fg_verify_copy_row(c, row, dst);
    std::fill_n(dst, N_VOCAB, -INFINITY);
    for (int i = 0; i < am.nth; ++i) {
        for (int j = 0; j < k; ++j) {
            const auto hit = am.sample_hits[i][row * k + j];
            // total_cmp distinguishes signed zeros at the sampling cutoff.
            if (hit.score == 0 && j == k - 1) return fg_verify_copy_row(c, row, dst);
            dst[hit.id] = hit.score;
        }
    }
    return 0;
}

int fg_verify_copy_row(const fg_ctx * c, int row_idx, float * dst) {
    if (!c || !dst || row_idx < 0 || row_idx >= c->last_verify_n) return -1;
    if (row_idx < 32 && (c->skipped_head & (1u << row_idx))) return -1;
    if (c->fused_am.logits_skipped) {
        const ggml_tensor * w = c->fused_am.last_w;
        const int64_t K = c->fused_am.last_k;
        if (!w || row_idx >= c->fused_am.last_t || K <= 0 ||
            c->fused_am.last_x.size() < (size_t) (row_idx + 1) * (size_t) K) {
            return -1;
        }
        const ggml_type wty = w->type;
        const int64_t R = w->ne[1];
        const size_t act_rb = repack_act_row_bytes(wty, K);
        std::vector<uint8_t> qrow(act_rb);
        repack_quant_row(wty, c->fused_am.last_x.data() + (size_t) row_idx * (size_t) K, qrow.data(), K);
        const uint8_t * wp = (const uint8_t *) w->data;
        if (repack_vl_1lane_ok(wty) && g_repack_ops.vl_gemv) {
            float * out0 = dst;
            const void * act0 = qrow.data();
            if (g_repack_ops.vl_gemv(repack_vl_ty(wty), (int) K, &out0, wp, &act0, 1, (int) R)) {
                return 0;
            }
        }
        repack_gemv(wty, (int) K, dst, wp, qrow.data(), (int) R);
        return 0;
    }
#ifdef __APPLE__
    if (c->metal_sparse) return fg_step_copy_head(c->step, row_idx, dst) ? 0 : -1;
#endif
    if (!c->last_verify_logits) return -1;
    std::memcpy(dst, c->last_verify_logits + (size_t) row_idx * N_VOCAB, sizeof(float) * N_VOCAB);
    return 0;
}

#if defined(__ARM_NEON)
static void fg_gdn_replay_two_bank_path(fg_ctx * c, const int32_t * path, int m, int src_bank, int dst_bank) {
    const auto & layers = c->pend.gdn_layers;
    const int ng = (int) layers.size();
    if (ng == 0 || m <= 0) return;
    const int64_t H_v = c->m->shape.value_heads;
    const int64_t total = (int64_t) ng * H_v;
    const int max_t = std::min<int>(16, std::max<int>(1, omp_get_max_threads()));
#pragma omp parallel for schedule(static) num_threads(total < max_t ? (int) total : max_t)
    for (int64_t idx = 0; idx < total; ++idx) {
        const int il = layers[(size_t) (idx / H_v)];
        const int64_t h = idx % H_v;
        const auto & pq = c->pend_qkv[il];
        const int64_t H_k = pq.H_k;
        const int64_t S_v = pq.S_v;
        const int64_t hk = h % H_k;
        const size_t state_elems = (size_t) (S_v * S_v);
        const float * st_in = c->gdn_bank_ptr(il, src_bank) + (size_t) h * state_elems;
        float * st_out = c->gdn_bank_ptr(il, dst_bank) + (size_t) h * state_elems;
        if (m <= FG_GRAPH_SLOTS && S_v <= 128) {
            const float * k_ptrs[FG_GRAPH_SLOTS];
            const float * v_ptrs[FG_GRAPH_SLOTS];
            float g_vals[FG_GRAPH_SLOTS];
            float b_vals[FG_GRAPH_SLOTS];
            for (int r = 0; r < m; ++r) {
                const int t = path ? path[r] : r;
                k_ptrs[r] = pq.k.data() + ((size_t) t * (size_t) H_k + (size_t) hk) * (size_t) S_v;
                v_ptrs[r] = pq.v.data() + ((size_t) t * (size_t) H_v + (size_t) h) * (size_t) S_v;
                g_vals[r] = pq.g[(size_t) t * (size_t) H_v + (size_t) h];
                b_vals[r] = pq.b[(size_t) t * (size_t) H_v + (size_t) h];
            }
            fg_gdn_steps_x4_linear(st_out, st_in, nullptr, k_ptrs, v_ptrs, g_vals, b_vals, nullptr, m, S_v);
        } else {
            alignas(64) float l1_state[128 * 128];
            for (int r = 0; r < m; ++r) {
                const int t = path ? path[r] : r;
                const float * kp = pq.k.data() + ((size_t) t * (size_t) H_k + (size_t) hk) * (size_t) S_v;
                const float * vp = pq.v.data() + ((size_t) t * (size_t) H_v + (size_t) h) * (size_t) S_v;
                const float gv   = pq.g[(size_t) t * (size_t) H_v + (size_t) h];
                const float bv   = pq.b[(size_t) t * (size_t) H_v + (size_t) h];
                const float * sin_t = (r == 0) ? st_in : l1_state;
                float * sout_t = (r == m - 1) ? st_out : l1_state;
                fg_gdn_step_x4_from(sout_t, sin_t, nullptr, kp, vp, gv, bv, S_v, nullptr, /*stage_tmp=*/(r == m - 1));
            }
        }
    }
}

static void fg_gdn_commit_two_bank(fg_ctx * c, int m, int src_bank, int dst_bank) {
    const auto & layers = c->pend.gdn_layers;
    const int ng = (int) layers.size();
    if (ng == 0 || m <= 0) return;
    const int64_t H_v = c->m->shape.value_heads;
    const int64_t total = (int64_t) ng * H_v;
    const int max_t = std::min<int>(16, std::max<int>(1, omp_get_max_threads()));
#pragma omp parallel for schedule(static) num_threads(total < max_t ? (int) total : max_t)
    for (int64_t idx = 0; idx < total; ++idx) {
        const int il = layers[(size_t) (idx / H_v)];
        if (c->pend.layer_n[il] == m) {
            // Layer `il` already evaluated exactly `m` tokens into `dst_bank`: 0-byte bank flip!
            continue;
        }
        const int64_t h = idx % H_v;
        const auto & pq = c->pend_qkv[il];
        const int64_t H_k = pq.H_k;
        const int64_t S_v = pq.S_v;
        const int64_t hk = h % H_k;
        const size_t state_elems = (size_t) (S_v * S_v);
        const float * st_in = c->gdn_bank_ptr(il, src_bank) + (size_t) h * state_elems;
        float * st_out = c->gdn_bank_ptr(il, dst_bank) + (size_t) h * state_elems;
        if (m <= FG_GRAPH_SLOTS && S_v <= 128) {
            const float * k_ptrs[FG_GRAPH_SLOTS];
            const float * v_ptrs[FG_GRAPH_SLOTS];
            float g_vals[FG_GRAPH_SLOTS];
            float b_vals[FG_GRAPH_SLOTS];
            for (int r = 0; r < m; ++r) {
                k_ptrs[r] = pq.k.data() + ((size_t) r * (size_t) H_k + (size_t) hk) * (size_t) S_v;
                v_ptrs[r] = pq.v.data() + ((size_t) r * (size_t) H_v + (size_t) h) * (size_t) S_v;
                g_vals[r] = pq.g[(size_t) r * (size_t) H_v + (size_t) h];
                b_vals[r] = pq.b[(size_t) r * (size_t) H_v + (size_t) h];
            }
            fg_gdn_steps_x4_linear(st_out, st_in, nullptr, k_ptrs, v_ptrs, g_vals, b_vals, nullptr, m, S_v);
        } else {
            alignas(64) float l1_state[128 * 128];
            for (int r = 0; r < m; ++r) {
                const float * kp = pq.k.data() + ((size_t) r * (size_t) H_k + (size_t) hk) * (size_t) S_v;
                const float * vp = pq.v.data() + ((size_t) r * (size_t) H_v + (size_t) h) * (size_t) S_v;
                const float gv   = pq.g[(size_t) r * (size_t) H_v + (size_t) h];
                const float bv   = pq.b[(size_t) r * (size_t) H_v + (size_t) h];
                const float * sin_t = (r == 0) ? st_in : l1_state;
                float * sout_t = (r == m - 1) ? st_out : l1_state;
                fg_gdn_step_x4_from(sout_t, sin_t, nullptr, kp, vp, gv, bv, S_v, nullptr, /*stage_tmp=*/(r == m - 1));
            }
        }
    }
}

static void fg_gdn_replay_two_bank(fg_ctx * c, int m, int src_bank, int dst_bank) {
    fg_gdn_replay_two_bank_path(c, nullptr, m, src_bank, dst_bank);
}
#endif

static void fg_apply_pend_conv_and_toks(fg_ctx * c, int m) {
    auto & p = c->pend;
    for (const auto & e : p.conv) {
        const int64_t w = e.cols + p.n; // conv input: [cols + n, ch], column j of channel ch at ch * w + j
        for (int64_t ch = 0; ch < e.ch; ++ch) std::memcpy(e.state + ch * e.cols, e.input + ch * w + m, sizeof(float) * e.cols);
    }
    c->toks.resize(p.p0 + m);
}

static void fg_apply_pend_conv_and_toks_path(fg_ctx * c, const int32_t * path, int m) {
    auto & p = c->pend;
    for (const auto & e : p.conv) {
        const int64_t w = e.cols + p.n;
        const int64_t cols = e.cols;
        // New conv state has the last `cols` entries of [old_st[0..cols-1], input[cols + path[0..m-1]]].
        int64_t src_idx[16];
        for (int64_t j = 0; j < cols; ++j) {
            const int64_t pos_in_seq = m + j; // in [m .. m + cols - 1]
            if (pos_in_seq < cols) {
                src_idx[j] = pos_in_seq;
            } else {
                src_idx[j] = cols + path[pos_in_seq - cols];
            }
        }
        for (int64_t ch = 0; ch < e.ch; ++ch) {
            const float * inp = e.input + ch * w;
            float * st = e.state + ch * cols;
            for (int64_t j = 0; j < cols; ++j) st[j] = inp[src_idx[j]];
        }
    }
    c->toks.resize(p.p0 + m);
    for (int r = 0; r < m; ++r) c->toks[p.p0 + r] = p.tree_toks[path[r]];
}

// Recompute one completed QSA indexer pool `ip` (rows ip*KPOOL .. ip*KPOOL+KPOOL-1) into pk_l (and legacy ik_l).
static void fg_rebuild_qsa_pool_one(fg_ctx * c, int il, uint32_t ip) {
    ggml_tensor * ik = c->ik_l[il];
    ggml_tensor * ikt = c->ik_tail[il];
    const bool use_ring = (ik == nullptr);
    ggml_tensor * src_t = use_ring ? ikt : ik;
    if (!src_t || src_t->type != GGML_TYPE_F16) return;
    const Layer & L = c->m->layers[il];
    if (!L.index_k_norm || L.index_k_norm->type != GGML_TYPE_F32) return;
    const float * wn = (const float *) L.index_k_norm->data;
    char * src_base = (char *) src_t->data;
    const size_t src_nb1 = src_t->nb[1];
    const size_t ring_mask = use_ring ? ((size_t) src_t->ne[1] - 1u) : 0u;
    const uint32_t j = ip * KPOOL;
    const uint32_t rep = j + KPOOL - 1;
    alignas(64) float tmp[IDX_D];
    double sum_sq = 0.0;
    for (int64_t d = 0; d < IDX_D; ++d) {
        float acc = 0.0f;
        for (uint32_t k = 0; k < KPOOL; ++k) {
            const size_t idx = use_ring ? (((size_t) (j + k)) & ring_mask) : (size_t) (j + k);
            const ggml_fp16_t * row = (const ggml_fp16_t *) (src_base + idx * src_nb1);
            acc += ggml_fp16_to_fp32(row[d]);
        }
        tmp[d] = acc * (1.0f / (float) KPOOL);
        sum_sq += (double) tmp[d] * (double) tmp[d];
    }
    const float scale = 1.0f / sqrtf((float) (sum_sq / (double) IDX_D) + EPS);
    for (int64_t d = 0; d < IDX_D; ++d) tmp[d] = tmp[d] * scale * wn[d];
    // IMROPE text (all 3 positions == j, sections = {11, 11, 10, 0}, N_ROT = 64, EXT_FACTOR = 0):
    // identical to half-split NEOX RoPE on [0..N_ROT/2) paired with [N_ROT/2..N_ROT).
    const float pos_f = (float) j;
    const float theta_scale = powf(FREQ_BASE, -2.0f / (float) N_ROT);
    float freq = 1.0f;
    for (int64_t i = 0; i < N_ROT / 2; ++i) {
        const float angle = pos_f * freq;
        const float cs = cosf(angle);
        const float sn = sinf(angle);
        const float x0 = tmp[i];
        const float x1 = tmp[i + N_ROT / 2];
        tmp[i]             = x0 * cs - x1 * sn;
        tmp[i + N_ROT / 2] = x0 * sn + x1 * cs;
        freq *= theta_scale;
    }
    ggml_fp16_t * dst_st = (!use_ring)
        ? (ggml_fp16_t *) (src_base + (size_t) rep * src_nb1 + ggml_row_size(GGML_TYPE_F16, IDX_D))
        : nullptr;
    ggml_fp16_t * dst_pk = (c->pk_l[il] && (int64_t) ip < c->pk_l[il]->ne[1])
        ? (ggml_fp16_t *) ((char *) c->pk_l[il]->data + (size_t) ip * c->pk_l[il]->nb[1])
        : nullptr;
    for (int64_t d = 0; d < IDX_D; ++d) {
        const ggml_fp16_t h = ggml_fp32_to_fp16(tmp[d]);
        if (dst_st) dst_st[d] = h;
        if (dst_pk) dst_pk[d] = h;
    }
}

static void fg_compact_qsa_kv_path(fg_ctx * c, uint32_t p0, const int32_t * path, int m) {
    const int n_layers = (int) c->m->shape.layers;
    const uint32_t first_ip = p0 / KPOOL;
    const uint32_t last_ip = (p0 + (uint32_t) m) / KPOOL;
    for (int il = 0; il < n_layers; ++il) {
        if (is_recr(il)) continue;
        // path[0] == 0 < path[1] < ... < path[m-1], so path[r] >= r always -> forward copy is alias-safe!
        for (int r = 1; r < m; ++r) {
            if (path[r] == r) continue;
            const size_t src_row = (size_t) p0 + (size_t) path[r];
            const size_t dst_row = (size_t) p0 + (size_t) r;
            if (c->kv_paged && c->kv_pager.copy_row) {
                const int qsa_layer = c->qsa_layer_map[il];
                if (qsa_layer >= 0) {
                    const int rc = c->kv_pager.copy_row(qsa_layer, (uint32_t) src_row, (uint32_t) dst_row, c->kv_pager.userdata);
                    GGML_ASSERT(rc == 0);
                }
            } else {
                if (c->k_l[il]) {
                    const size_t nb1 = c->k_l[il]->nb[1];
                    std::memcpy((char *) c->k_l[il]->data + dst_row * nb1, (const char *) c->k_l[il]->data + src_row * nb1, nb1);
                }
                if (c->v_l[il]) {
                    const size_t nb1 = c->v_l[il]->nb[1];
                    std::memcpy((char *) c->v_l[il]->data + dst_row * nb1, (const char *) c->v_l[il]->data + src_row * nb1, nb1);
                }
            }
            if (c->ik_l[il]) {
                const size_t nb1 = c->ik_l[il]->nb[1];
                std::memcpy((char *) c->ik_l[il]->data + dst_row * nb1, (const char *) c->ik_l[il]->data + src_row * nb1, nb1);
            } else if (c->ik_tail[il]) {
                const size_t nb1 = c->ik_tail[il]->nb[1];
                const size_t mask = (size_t) c->ik_tail[il]->ne[1] - 1u;
                std::memcpy((char *) c->ik_tail[il]->data + (dst_row & mask) * nb1,
                            (const char *) c->ik_tail[il]->data + (src_row & mask) * nb1, nb1);
            }
        }
        for (uint32_t ip = first_ip; ip < last_ip; ++ip) {
            fg_rebuild_qsa_pool_one(c, il, ip);
        }
    }
}

static void fg_apply_pend_slot(fg_ctx * c, int m) {
    auto & p = c->pend;
#ifdef __APPLE__
    if(c->stepVerify) {
        fg_step_accept(c->step,m);
        c->toks.resize(p.p0+m);
        return;
    }
#endif
    const int slot = p.n - m;
    const int ng = (int) p.gdn.size();
    const size_t ssm_elems = (size_t) c->m->shape.ssm_state();
    const int max_t = std::min<int>(16, std::max<int>(1, omp_get_max_threads()));
#pragma omp parallel for schedule(static) num_threads(ng < max_t ? (ng > 0 ? ng : 1) : max_t)
    for (int i = 0; i < ng; ++i) std::memcpy(p.gdn[i].state, p.gdn[i].snaps + (size_t) slot * ssm_elems, sizeof(float) * ssm_elems);
    fg_apply_pend_conv_and_toks(c, m);
}

int fg_commit(fg_ctx * c, int m) {
    auto & p = c->pend;
    if (!p.active) return -1;
    const int max_m = p.active_n > 0 ? p.active_n : p.n;
    if (m < 1 || m > max_m) return -2;
    if (p.tree_mode) {
        int32_t lin[FG_GRAPH_SLOTS];
        for (int r = 0; r < m; ++r) lin[r] = r;
        return fg_commit_tree(c, lin, m);
    }
    if (p.two_bank) {
#if defined(__ARM_NEON)
        // Per-layer exact check: if `m == pend.layer_n[il]`, `bank ^ 1` already has exact state after `m`
        // tokens (0-byte bank flip); otherwise replay tokens `[0..m)` from pre-verify bank -> alt bank.
        bool any_replay = false;
        for (int il : p.gdn_layers) {
            if (p.layer_n[il] != m) {
                any_replay = true;
                break;
            }
        }
        if (any_replay && !c->deferred.defer(*c, nullptr, m)) {
            fg_gdn_commit_two_bank(c, m, c->gdn_bank, c->gdn_bank ^ 1);
        }
        c->gdn_bank ^= 1;
#endif
        fg_apply_pend_conv_and_toks(c, m);
    } else {
        fg_apply_pend_slot(c, m);
    }
    p.active = false;
    p.committed = m;
    if (!p.rewind_ok) {
        p.gdn.clear();
        p.gdn_layers.clear();
        p.conv.clear();
    }
    return 0;
}

int fg_commit_tree(fg_ctx * c, const int32_t * path, int m) {
    auto & p = c->pend;
    if (!p.active || !path) return -1;
    const int max_active = (p.active_n > 0) ? p.active_n : p.n;
    if (m < 1 || m > max_active || m > FG_GRAPH_SLOTS) return -2;
    if (path[0] != 0) return -2;
    for (int r = 1; r < m; ++r) {
        if (path[r] <= path[r - 1] || path[r] >= max_active) return -2;
    }
#ifdef __APPLE__
    if(c->stepVerify && p.tree_mode) {
        for(int r=1;r<m;++r)
            if(c->tree.parent[path[r]]!=path[r-1]) return -2;
        fg_step_compact(c->step,path,m);
        for(int r=0;r<m;++r) c->toks[p.p0+r]=c->toks[p.p0+path[r]];
        // The journal now contains a linear path. Reuse linear rewind,
        // including after a checkpoint exported the accepted prefix.
        p.tree_mode=false;
        return fg_commit(c,m);
    }
#endif
    if (!p.two_bank) return -3;
#if defined(__ARM_NEON)
    bool need_replay = (path[m - 1] != p.tree_primary_leaf);
    if (!need_replay) {
        for (int il : p.gdn_layers) {
            if (p.layer_n[il] <= p.tree_primary_leaf) {
                need_replay = true;
                break;
            }
        }
    }
    if (need_replay && !c->deferred.defer(*c, path, m)) {
        fg_gdn_replay_two_bank_path(c, path, m, c->gdn_bank, c->gdn_bank ^ 1);
    }
    c->gdn_bank ^= 1;
#endif
    fg_apply_pend_conv_and_toks_path(c, path, m);
    fg_compact_qsa_kv_path(c, p.p0, path, m);
    for (int r = 0; r < m; ++r) p.commit_path[r] = path[r];
    p.active = false;
    p.committed = m;
    if (!p.rewind_ok) {
        p.gdn.clear();
        p.gdn_layers.clear();
        p.conv.clear();
    }
    return 0;
}

int fg_rewind(fg_ctx * c, int keep) {
    c->deferred.finish();
    auto & p = c->pend;
    if (p.active || !p.rewind_ok || keep < 1 || keep >= p.committed) return -1;
    if (p.tree_mode && !p.two_bank) return -1;
    fg_ctx_before_kv_write(c, p.p0 + keep);
    fg_reset_mtp_tail(c);
    if (p.tree_mode) {
#if defined(__ARM_NEON)
        fg_gdn_replay_two_bank_path(c, p.commit_path, keep, c->gdn_bank ^ 1, c->gdn_bank);
#endif
        fg_apply_pend_conv_and_toks_path(c, p.commit_path, keep);
        // QSA KV at p0..p0+keep-1 was already compacted into place by fg_commit_tree!
        p.committed = keep;
        return 0;
    }
    if (p.two_bank) {
#if defined(__ARM_NEON)
        // Pre-verify state is preserved in c->gdn_bank ^ 1; replay [0..keep) into active c->gdn_bank.
        fg_gdn_replay_two_bank(c, keep, c->gdn_bank ^ 1, c->gdn_bank);
#endif
        fg_apply_pend_conv_and_toks(c, keep);
    } else {
        fg_apply_pend_slot(c, keep);
    }
    p.committed = keep;
    return 0;
}

int fg_decode_h(fg_ctx * c, const int32_t * tokens, int n, int n_threads, float * logits, float * h_all) {
    const fg_ext ext = {2, nullptr, h_all, nullptr, nullptr};
    return fg_decode_impl(c, tokens, n, n_threads, logits, nullptr, &ext);
}

void fg_mtp_set_verify_cache(int on) {
    g_mtp_verify_cache = on != 0;
}

void fg_mtp_stats(const fg_ctx * c, double * out4) {
    for (int i = 0; i < 4; ++i) out4[i] = c->mtp_stats[i];
}

int fg_ctx_h_dim(const fg_ctx * c) {
    return c && c->m ? (int) (c->m->shape.embedding * HC) : (int) (N_EMBD * HC);
}

int fg_mtp_attach(fg_model * m, const fg_tensor_ref * refs, int n, const fg_region * region) {
    if (!m || !refs || !region) return -1;
    if (m->mtp && m->mtp->ctx) return -3; // one head per model
    if (!m->mtp) m->mtp = new fg_mtp_model();
    fg_mtp_model & H = *m->mtp;
    const int64_t il_mtp = m->shape.layers;
    const int64_t embd = m->shape.embedding;
    const int64_t n_exp = m->shape.experts;
    ggml_init_params ip = {(size_t) (n + 8) * ggml_tensor_overhead(), nullptr, true};
    H.ctx = ggml_init(ip);
    H.buf = ggml_backend_cpu_buffer_from_ptr(region->base, region->size);
    for (int i = 0; i < n; ++i) {
        const fg_tensor_ref & r = refs[i];
        int nd = 4;
        while (nd > 1 && r.ne[nd - 1] == 1) --nd;
        ggml_tensor * t = ggml_new_tensor(H.ctx, (ggml_type) r.type, nd, r.ne);
        ggml_set_name(t, r.name);
        t->data = r.data;
        t->buffer = H.buf;
        H.by_name[r.name] = t;
    }
    bool ok = true;
    const std::string pre = "blk." + std::to_string((int) il_mtp) + ".";
    auto get = [&](const char * s) -> ggml_tensor * {
        auto it = H.by_name.find(pre + s);
        if (it == H.by_name.end()) {
            std::fprintf(stderr, "flash_mtp: missing head tensor %s%s\n", pre.c_str(), s);
            ok = false;
            return nullptr;
        }
        return it->second;
    };
    auto norm2 = [&](const char * s) -> ggml_tensor * {
        ggml_tensor * t = get(s);
        if (!t) return nullptr;
        if (ggml_nelements(t) != embd * HC) {
            std::fprintf(stderr, "flash_mtp: %s%s is not [n_embd * hc]\n", pre.c_str(), s);
            ok = false;
            return nullptr;
        }
        t->ne[0] = embd;
        t->ne[1] = HC;
        t->nb[1] = t->nb[0] * embd;
        t->nb[2] = t->nb[3] = t->nb[1] * HC;
        return t;
    };
    Layer & L = m->layers[il_mtp];
    L = Layer{};
    L.hc_attn_norm = norm2("hc_attn_norm.weight");
    L.hc_attn_down = get("hc_attn_down.weight");
    L.hc_attn_up = get("hc_attn_up.weight");
    L.hc_attn_inject = get("hc_attn_inject.weight");
    L.hc_ffn_norm = norm2("hc_ffn_norm.weight");
    L.hc_ffn_down = get("hc_ffn_down.weight");
    L.hc_ffn_up = get("hc_ffn_up.weight");
    L.hc_ffn_inject = get("hc_ffn_inject.weight");
    L.wq = get("attn_q.weight");
    L.wk = get("attn_k.weight");
    L.wv = get("attn_v.weight");
    L.wo = get("attn_output.weight");
    L.attn_q_norm = get("attn_q_norm.weight");
    L.attn_k_norm = get("attn_k_norm.weight");
    L.index_q_proj = get("indexer.q_proj.weight");
    L.index_k_proj = get("indexer.k_proj.weight");
    L.index_q_norm = get("indexer.q_norm.weight");
    L.index_k_norm = get("indexer.k_norm.weight");
    L.ffn_gate_inp = get("ffn_gate_inp.weight");
    L.ffn_up_exps = get("ffn_up_exps.weight");
    L.ffn_gate_exps = get("ffn_gate_exps.weight");
    L.ffn_down_exps = get("ffn_down_exps.weight");
    L.ffn_gate_inp_shexp = get("ffn_gate_inp_shexp.weight");
    L.ffn_gate_shexp = get("ffn_gate_shexp.weight");
    L.ffn_up_shexp = get("ffn_up_shexp.weight");
    L.ffn_down_shexp = get("ffn_down_shexp.weight");
    H.eh_proj = get("nextn.eh_proj.weight");
    H.enorm = get("nextn.enorm.weight");
    H.hnorm = norm2("nextn.hnorm.weight");
    H.hc_head_norm = norm2("nextn.hc_head_norm.weight");
    H.hc_head_down = get("nextn.hc_head_down.weight");
    H.hc_head_up = get("nextn.hc_head_up.weight");
    if (ok && (H.eh_proj->ne[0] != 2 * embd || H.eh_proj->ne[1] != embd || L.ffn_up_exps->ne[2] != n_exp)) {
        std::fprintf(stderr, "flash_mtp: head tensor shapes do not match this model\n");
        ok = false;
    }
    if (!ok) {
        m->layers[il_mtp] = Layer{};
        ggml_backend_buffer_free(H.buf);
        ggml_free(H.ctx);
        H.buf = nullptr;
        H.ctx = nullptr;
        H.by_name.clear();
        H.eh_proj = nullptr;
        return -1;
    }
    return 0;
}

int fg_mtp_mark_repacked(fg_model * m, const char * name) {
    if (!m || !m->mtp || !name) return -1;
    auto it = m->mtp->by_name.find(name);
    if (it == m->mtp->by_name.end() || !it->second) return -1;
    it->second->extra = (void *) &g_repack_tag;
    return 0;
}

int fg_mtp_set_vocab(fg_model * m, const int32_t * ids, int n) {
    if (m && !m->kept_ids.empty()) return -1;
    if (!m->mtp) m->mtp = new fg_mtp_model();
    fg_mtp_model & H = *m->mtp;
    fg_mtp_sub_free(&H);
    if (n <= 0) return 0;
    const size_t rs = m->output->nb[1];
    for (int i = 0; i < n; ++i)
        if (ids[i] < 0 || ids[i] >= m->output->ne[1]) return -1;
    H.sub_data = std::aligned_alloc(64, GGML_PAD(rs * (size_t) n + 64, 64));
    if (!H.sub_data) return -2;
    for (int i = 0; i < n; ++i) std::memcpy((char *) H.sub_data + (size_t) i * rs, (const char *) m->output->data + (size_t) ids[i] * rs, rs);
    ggml_init_params ip = {4 * ggml_tensor_overhead(), nullptr, true};
    H.sub_ctx = ggml_init(ip);
    H.out_sub = ggml_new_tensor_2d(H.sub_ctx, m->output->type, m->output->ne[0], n);
    ggml_set_name(H.out_sub, "output_sub.weight");
    H.out_sub->data = H.sub_data;
    H.sub_ids.assign(ids, ids + n);
    return 0;
}

int fg_mtp_set_vocab_raw(fg_model * m, const int32_t * ids, int n, const void * row_bytes, int repacked) {
    if (!m->mtp) m->mtp = new fg_mtp_model();
    fg_mtp_model & H = *m->mtp;
    fg_mtp_sub_free(&H);
    if (n <= 0) return 0;
    if (!row_bytes) return -1;
    const size_t rs = m->output->nb[1];
    for (int i = 0; i < n; ++i)
        if (ids[i] < 0 || ids[i] >= (m->kept_ids.empty() ? m->output->ne[1] : N_VOCAB)) return -1;
    H.sub_data = std::aligned_alloc(64, GGML_PAD(rs * (size_t) n + 64, 64));
    if (!H.sub_data) return -2;
    std::memcpy(H.sub_data, row_bytes, rs * (size_t) n);
    ggml_init_params ip = {4 * ggml_tensor_overhead(), nullptr, true};
    H.sub_ctx = ggml_init(ip);
    H.out_sub = ggml_new_tensor_2d(H.sub_ctx, m->output->type, m->output->ne[0], n);
    ggml_set_name(H.out_sub, "output_sub.weight");
    H.out_sub->data = H.sub_data;
    if (repacked) H.out_sub->extra = (void *) &g_repack_tag;
    H.sub_ids.assign(ids, ids + n);
    return 0;
}

int fg_mtp_ctx_init(fg_ctx * c) {
    if (!c->m->mtp || !c->m->mtp->eh_proj) return -1;
    const int64_t il = c->m->shape.layers;
    if (!c->mtp) {
        c->mtp = new fg_mtp_ctx();
        auto * sub = c->m->mtp->out_sub;
        c->mtp->screen.init(sub ? sub : c->m->output);
        c->mtp->tail.enabled = fg_mtp_tail_enabled() && MtpTail::supported(*c->m);
        ggml_init_params ip = {8 * ggml_tensor_overhead(), nullptr, true};
        c->mtp->sctx = ggml_init(ip);
        const bool compact_idx = fg_compact_idx(*c->m);
        const ggml_type k_type = (c->m->shape.layers == qwen4_35b_shape.layers) ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
        const ggml_type v_type = c->kv_v_q4 ? GGML_TYPE_Q4_0 : k_type;
        c->k_l[il] = ggml_new_tensor_2d(c->mtp->sctx, k_type, HEAD_D * N_HEAD_KV, c->n_ctx);
        c->v_l[il] = ggml_new_tensor_2d(c->mtp->sctx, v_type, HEAD_D * N_HEAD_KV, c->n_ctx);
        if (compact_idx) {
            c->ik_l[il] = nullptr;
            c->ik_tail[il] = ggml_new_tensor_2d(c->mtp->sctx, GGML_TYPE_F16, IDX_D, IK_RING);
            ggml_set_name(c->ik_tail[il], "cache_idx_tail_mtp");
        } else {
            c->ik_l[il] = ggml_new_tensor_2d(c->mtp->sctx, GGML_TYPE_F16, 2 * IDX_D, c->n_ctx);
            c->ik_tail[il] = nullptr;
            ggml_set_name(c->ik_l[il], "cache_idx_k_mtp");
        }
        c->pk_l[il] = ggml_new_tensor_2d(c->mtp->sctx, GGML_TYPE_F16, IDX_D, (int64_t) (c->n_ctx / KPOOL) + 1);
        ggml_set_name(c->k_l[il], "cache_k_mtp");
        ggml_set_name(c->v_l[il], "cache_v_mtp");
        ggml_set_name(c->pk_l[il], "cache_idx_pk_mtp");
        c->mtp->sbuf = ggml_backend_alloc_ctx_tensors(c->mtp->sctx, c->backend);
        c->mtp->galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(c->backend));
    }
    fg_reset_mtp_tail(c);
    fg_madvise_dontneed(ggml_backend_buffer_get_base(c->mtp->sbuf), ggml_backend_buffer_get_size(c->mtp->sbuf));
    return 0;
}

size_t fg_mtp_compact_bytes(const fg_ctx * c, uint32_t pos) {
    if (!c || !c->mtp || pos > c->n_ctx) return 0;
    const int il = (int) c->m->shape.layers;
    size_t n = 0;
    if (c->k_l[il]) n += (size_t) pos * c->k_l[il]->nb[1];
    if (c->v_l[il]) n += (size_t) pos * c->v_l[il]->nb[1];
    if (c->ik_l[il]) {
        n += (size_t) pos * c->ik_l[il]->nb[1];
    } else {
        if (c->pk_l[il]) n += (size_t) (pos / KPOOL) * c->pk_l[il]->nb[1];
        if (c->ik_tail[il]) n += ggml_nbytes(c->ik_tail[il]);
    }
    return n;
}

int fg_mtp_save_compact(const fg_ctx * c, void * buf, uint32_t pos) {
    if (!c || !c->mtp || pos > c->n_ctx) return -1;
    const size_t total = fg_mtp_compact_bytes(c, pos);
    if (!buf && total > 0) return -1;
    const int il = (int) c->m->shape.layers;
    char * p = (char *) buf;
    auto put = [&](const void * src, size_t b) {
        if (b > 0) std::memcpy(p, src, b);
        p += b;
    };
    if (c->k_l[il]) put(c->k_l[il]->data, (size_t) pos * c->k_l[il]->nb[1]);
    if (c->v_l[il]) put(c->v_l[il]->data, (size_t) pos * c->v_l[il]->nb[1]);
    if (c->ik_l[il]) {
        put(c->ik_l[il]->data, (size_t) pos * c->ik_l[il]->nb[1]);
    } else {
        if (c->pk_l[il]) put(c->pk_l[il]->data, (size_t) (pos / KPOOL) * c->pk_l[il]->nb[1]);
        if (c->ik_tail[il]) put(c->ik_tail[il]->data, ggml_nbytes(c->ik_tail[il]));
    }
    return 0;
}

int fg_mtp_load_compact(fg_ctx * c, const void * buf, uint32_t pos) {
    if (!c || pos > c->n_ctx) return -1;
    if (!c->mtp || c->restore_failed) return -2;
    fg_reset_mtp_tail(c);
    const size_t total = fg_mtp_compact_bytes(c, pos);
    if (!buf && total > 0) return -1;
    const int il = (int) c->m->shape.layers;
    const char * p = (const char *) buf;
    auto take = [&](void * dst, size_t b) {
        if (b > 0) std::memcpy(dst, p, b);
        p += b;
    };
    if (c->k_l[il]) take(c->k_l[il]->data, (size_t) pos * c->k_l[il]->nb[1]);
    if (c->v_l[il]) take(c->v_l[il]->data, (size_t) pos * c->v_l[il]->nb[1]);
    if (c->ik_l[il]) {
        take(c->ik_l[il]->data, (size_t) pos * c->ik_l[il]->nb[1]);
    } else {
        if (c->pk_l[il]) take(c->pk_l[il]->data, (size_t) (pos / KPOOL) * c->pk_l[il]->nb[1]);
        if (c->ik_tail[il]) take(c->ik_tail[il]->data, ggml_nbytes(c->ik_tail[il]));
    }
    if (c->pk_l[il] && c->ik_l[il]) {
        const uint32_t n_pool = pos / KPOOL;
        const size_t off_pool = ggml_row_size(GGML_TYPE_F16, IDX_D);
        const char * ik_base = (const char *) c->ik_l[il]->data;
        const size_t ik_nb1 = c->ik_l[il]->nb[1];
        char * pk_base = (char *) c->pk_l[il]->data;
        const size_t pk_nb1 = c->pk_l[il]->nb[1];
        for (uint32_t ip = 0; ip < n_pool; ++ip) {
            const size_t rep = (size_t) ip * KPOOL + (KPOOL - 1);
            std::memcpy(pk_base + (size_t) ip * pk_nb1, ik_base + rep * ik_nb1 + off_pool, pk_nb1);
        }
    }
    return 0;
}

static void mtp_extract_topk(const float * l, int64_t nv, const std::vector<int32_t> & sub_ids,
                             int k_out, int32_t * toks_out, float * probs_out, const int32_t * tail_ids = nullptr) {
    if (k_out <= 0 || nv <= 0) return;
    const int k = std::min<int>(k_out, (int) std::min<int64_t>(nv, 8));
    int64_t best_idx[8];
    float best_val[8];
    for (int j = 0; j < k; ++j) {
        best_idx[j] = 0;
        best_val[j] = -INFINITY;
    }
    for (int64_t i = 0; i < nv; ++i) {
        const float v = l[i];
        if (v > best_val[k - 1]) {
            int pos = k - 1;
            while (pos > 0 && v > best_val[pos - 1]) {
                best_val[pos] = best_val[pos - 1];
                best_idx[pos] = best_idx[pos - 1];
                --pos;
            }
            best_val[pos] = v;
            best_idx[pos] = i;
        }
    }
    const float max_v = best_val[0];
    double sum = 0.0;
    int64_t i = 0;
#if defined(__ARM_NEON)
    const float32x4_t vmax = vdupq_n_f32(max_v);
    float32x4_t vsum0 = vdupq_n_f32(0.0f);
    float32x4_t vsum1 = vdupq_n_f32(0.0f);
    for (; i + 8 <= nv; i += 8) {
        vsum0 = vaddq_f32(vsum0, fg_neon_exp_f32x4(vsubq_f32(vld1q_f32(l + i), vmax)));
        vsum1 = vaddq_f32(vsum1, fg_neon_exp_f32x4(vsubq_f32(vld1q_f32(l + i + 4), vmax)));
    }
    sum = (double) vaddvq_f32(vaddq_f32(vsum0, vsum1));
#endif
    for (; i < nv; ++i) sum += std::exp((double) l[i] - (double) max_v);
    const double inv_sum = 1.0 / sum;
    for (int j = 0; j < k; ++j) {
        if (toks_out) {
            const size_t i = (size_t) best_idx[j];
            if (sub_ids.empty()) toks_out[j] = (int32_t) i;
            else if (i < sub_ids.size()) toks_out[j] = sub_ids[i];
            else toks_out[j] = tail_ids[i - sub_ids.size()];
        }
        if (probs_out) probs_out[j] = (float) (std::exp((double) best_val[j] - (double) max_v) * inv_sum);
    }
}

static ggml_tensor * mtp_project(G & g, ggml_tensor * x, int width) {
    auto & h = *g.m.mtp;
    auto * weights = h.out_sub ? h.out_sub : g.m.output;
    auto & screen = g.c.mtp->screen;
    ggml_tensor * out;
    if (screen.source == weights && !screen.rows.empty() && x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) &&
        x->ne[0] == weights->ne[0] && x->ne[2] == 1 && x->ne[3] == 1) {
        auto * proxy = ggml_custom_4d(g.ctx0, GGML_TYPE_F32, weights->ne[1], x->ne[1], 1, 1,
                                     &x, 1, DraftScreen::score, GGML_N_TASKS_MAX, &screen);
        ggml_tensor * inputs[] = {weights, x, proxy};
        out = ggml_custom_4d(g.ctx0, GGML_TYPE_F32, weights->ne[1], x->ne[1], 1, 1,
                             inputs, 3, DraftScreen::exact, x->ne[1] <= 3 ? GGML_N_TASKS_MAX : 1, &screen);
    } else {
        out = g.mm(weights, x);
    }
    if (!h.out_sub) return g.expand_head(out);
    if (!width) return out;
    auto * w = g.m.output;
    auto * extra = ggml_new_tensor_2d(g.ctx0, w->type, w->ne[0], width);
    extra->data = g.c.mtp->tail.rows.data();
    if (fg_is_repacked(w)) extra->extra = &g_repack_tag;
    return ggml_concat(g.ctx0, out, g.mm(extra, x), 0);
}

static void mtp_draft_topk(fg_ctx * c, ggml_tensor * out, int lane, int k, int32_t * tokens, float * probs) {
    const auto & h = *c->m->mtp;
    const auto & tail = c->mtp->tail;
    float * logits = (float *) ((char *) out->data + lane * out->nb[1]);
    if (!tail.count) {
        mtp_extract_topk(logits, out->ne[0], h.sub_ids, k, tokens, probs);
        return;
    }
    // Ignore padding and don't double-count static specials adjacent to a hit.
    for (int i = 0; i < tail.count; ++i) {
        if (tail.duplicate[i]) logits[MtpTail::base + i] = -INFINITY;
    }
    mtp_extract_topk(logits, MtpTail::base + tail.count, h.sub_ids, k, tokens, probs, tail.ids.data());
}

static int fg_mtp_step_impl(fg_ctx * c, const int32_t * tokens, const float * h, int n, uint32_t pos0, int n_threads,
                            int want, int k_out, int32_t * toks_out, float * probs_out, float * h_out) {
    fg_model & m = *c->m;
    if (c->restore_failed) return -7;
    if (!m.mtp || !m.mtp->eh_proj || !c->mtp) return -1;
    if (n <= 0 || pos0 + (uint32_t) n > c->n_ctx) return -2;
    fg_mtp_model & H = *m.mtp;
    const int il = (int) m.shape.layers;
    const int64_t embd = m.shape.embedding;
    const Layer & L = m.layers[il];
    // sizes: as fg_decode_impl, for the head's own cells
    const uint32_t n_cells = pos0 + (uint32_t) n;
    const uint32_t n_kv = std::min<uint32_t>(c->n_ctx, std::max<uint32_t>(256u, GGML_PAD(n_cells, 256u)));
    const uint32_t n_pool_real = n_cells / KPOOL;
    const uint32_t n_pool = kpool_pad(n_pool_real);
    std::vector<uint32_t> new_pools;
    for (uint32_t p = pos0; p < n_cells; ++p) {
        const uint32_t k = p / KPOOL;
        if (k < n_pool_real && (new_pools.empty() || new_pools.back() != k)) new_pools.push_back(k);
    }
    const uint32_t n_new = (uint32_t) new_pools.size();
    const uint32_t n_pool_max = c->n_ctx / KPOOL;
    const uint32_t bound = (uint32_t) n / KPOOL + 1;
    const uint32_t n_new_g = std::max({n_new, 1u, std::min({bound, n_pool - 1, n_pool_max})});
    const int64_t n_top_pool = std::min<int64_t>(n_pool, IDX_TOP_K / KPOOL);
    const uint32_t n_sel = (uint32_t) (KPOOL * n_top_pool + KPOOL - 1);
    const int64_t eff_top_pool = (n <= FG_GRAPH_SLOTS && c->qsa_fast_top_pools > 0 && c->qsa_fast_top_pools < n_top_pool)
        ? (int64_t) c->qsa_fast_top_pools
        : n_top_pool;
    const bool skip_index_q = fg_is_qwen4_fast(m) && fg_qsa_skip_iq_enabled() && !c->trace &&
                              ((int64_t) (n_cells / KPOOL) <= eff_top_pool);

    const size_t graph_size = 2048;
    const int slot_idx = (c->reuse_graph && n >= 1 && n <= 6) ? (want ? (n - 1) : (5 + n)) : -1;
    const int tail_width = want ? c->mtp->tail.sync(*c) : 0;
    const uint64_t key[6] = {
        (uint64_t) n | ((uint64_t) (want != 0) << 32) | ((uint64_t) (skip_index_q ? 1 : 0) << 33) | ((uint64_t) tail_width << 40),
        (uint64_t) n_kv | ((uint64_t) n_pool << 32),
        (uint64_t) n_new_g | ((uint64_t) n_sel << 32),
        (uint64_t) (uintptr_t) (H.out_sub ? H.out_sub : m.output),
        (uint64_t) c->opts.fixed_attn | ((uint64_t) c->opts.executor << 8) | ((uint64_t) n_threads << 16) | ((uint64_t) (c->opts.fuse & 0xff) << 32),
        (uint64_t) (uintptr_t) c->k_l[il],
    };

    fg_mtp_slot * sl = slot_idx >= 0 ? &c->mtp->slots[slot_idx] : nullptr;

    auto build_mtp = [&](std::vector<uint8_t> & meta, ggml_context *& ctx0, ggml_cgraph *& gf, G *& gp,
                         ggml_tensor *& h_in, ggml_tensor *& hrow, ggml_tensor *& out) {
        meta.resize(ggml_tensor_overhead() * graph_size * 2 + ggml_graph_overhead_custom(graph_size, false));
        ggml_init_params ip = {meta.size(), meta.data(), true};
        ctx0 = ggml_init(ip);
        gf = ggml_new_graph_custom(ctx0, graph_size, false);
        gp = new G{m, *c, ctx0, gf, n, 1, n_kv, n_pool, n_new_g, n_sel};
        G & g = *gp;
        g.rs_z = -1;
        g.skip_index_q = skip_index_q;
        // the head's experts are resident tensors (repack_moe_op or production mul_mat_id): no streaming callback here
        const fg_expert_fn saved_fn = c->expert_fn;
        c->expert_fn = nullptr;
        // Offload blk.40 dense catch-up projections (eh_proj, hc_attn_down/up, attn_k/v) to NPU only when
        // !want && n >= npu_min_tokens so all draft / verify / small catch-up steps stay 100% exact CPU.
        const fg_npu_mm_fn saved_npu_fn = c->npu_mm_fn;
        const fg_npu_hc_mix_fn saved_npu_hc_fn = c->npu_hc_mix_fn;
        const fg_npu_hc_chain_fn saved_npu_hc_chain_fn = c->npu_hc_chain_fn;
        const fg_npu_mm_fn saved_gpu_fn = c->gpu_mm_fn;
        if (want || n < c->npu_min_tokens) {
            c->npu_mm_fn = nullptr;
            c->npu_hc_mix_fn = nullptr;
            c->npu_hc_chain_fn = nullptr;
            c->gpu_mm_fn = nullptr;
        }
        std::deque<FuseBarrier> * prev_bars = c->cur_bars;
        if (sl) {
            c->cur_bars = &sl->dc.bars;
        } else {
            c->fuse_bars.clear();
            c->cur_bars = &c->fuse_bars;
        }
        const int saved_fuse = c->opts.fuse;
        // Enable P1 hc_mix (1), P5 router (2), P6 shexp+combine (4), P2 hc_post (8), P7 attn (32) for blk.40 draft steps
        // (including fused catch-up + draft i=0 when n in 2..=6); flash_fuse_*.inc dispatch repacked weights through i8mm vl_gemv.
        c->opts.fuse = want
            ? (saved_fuse & (FG_FUSE_HC | FG_FUSE_ROUTER | FG_FUSE_HCPOST | FG_FUSE_COMB | FG_FUSE_ATTN))
            : 0;

        auto input = [&](ggml_tensor * t) {
            ggml_set_input(t);
            ggml_build_forward_expand(gf, t);
            return t;
        };
        g.inp_tokens = input(ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n));
        h_in = input(ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, embd * HC, n));
        g.idx_k_idxs = input(ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n));
        if (want) {
            const int64_t q_rows = (n > 1) ? 1 : n;
            g.pool_cells = input(ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_pool));
            g.pool_idxs = input(ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, KPOOL, n_pool));
            g.pool_mask = input(ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_pool, q_rows));
            g.tail_idxs = input(ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, KPOOL - 1, q_rows));
            g.inp_out_ids = input(ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 1));
            if (n > 1) {
                g.inp_pos_last = input(ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4));
            }
        }
        g.new_pool_idxs = input(ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, KPOOL, n_new_g));
        g.new_pool_flat = ggml_reshape_1d(ctx0, g.new_pool_idxs, KPOOL * n_new_g);
        g.new_pool_rep = input(ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_new_g));
        g.new_pool_pos = input(ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4 * n_new_g));
        g.inp_pos = input(ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n * 4));
        g.k_idxs = input(ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n));
        g.v_idxs = input(ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n));

        // graph_mtp: [enorm(e) ; hnorm(h)_s] -> eh_proj per hc stream (the trunk's token table, as the merged load)
        ggml_tensor * e = g.build_tok_embd(g.inp_tokens);
        g.cb(e, "mtp_tok_embd", il);
        ggml_tensor * h_norm = g.build_norm(ggml_reshape_3d(ctx0, h_in, embd, HC, n), H.hnorm, il);
        g.cb(h_norm, "mtp_hnorm", il);
        ggml_tensor * e_norm = g.build_norm(e, H.enorm, il);
        e_norm = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, e_norm, embd, 1, n), embd, HC, n, 1);
        g.cb(e_norm, "mtp_enorm", il);
        ggml_tensor * res_hc = g.mm(H.eh_proj, ggml_concat(ctx0, e_norm, h_norm, 0)); // [embd, HC, n]
        g.cb(res_hc, "mtp_eh_proj", il);

        G::hc_mix attn_mix = g.build_hc_mix(res_hc, L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up, want ? L.hc_attn_inject : nullptr, il);
        ggml_tensor * cur = attn_mix.cur;
        ggml_build_forward_expand(gf, cur);
        out = nullptr;
        hrow = nullptr;
        if (!want) {
            g.build_layer_attn_kv_only(cur, il); // writes the head's K / V / indexer cells of these positions
        } else {
            if (n > 1) {
                // Fused catch-up + draft: update K/V/indexer for all n positions, then crop BEFORE
                // Wq, indexer Q, QSA top-k, attention, gating, Wo, FFN, and lm_head (1 token only!).
                cur = g.build_layer_attn_q_last_only(cur, il);
                ggml_build_forward_expand(gf, cur);
                const size_t off_res = (size_t) (n - 1) * res_hc->nb[2];
                res_hc = ggml_view_3d(ctx0, res_hc, res_hc->ne[0], res_hc->ne[1], 1,
                                      res_hc->nb[1], res_hc->nb[2], off_res);
                if (attn_mix.inject) {
                    const size_t off_inj = (size_t) (n - 1) * attn_mix.inject->nb[1];
                    attn_mix.inject = ggml_view_2d(ctx0, attn_mix.inject, attn_mix.inject->ne[0], 1,
                                                   attn_mix.inject->nb[1], off_inj);
                }
                g.n_tokens = 1;
            } else {
                cur = g.build_layer_attn(cur, il); // writes the head's K / V / indexer cells of position 0
                ggml_build_forward_expand(gf, cur);
            }
            res_hc = g.build_hc_combine(res_hc, cur, attn_mix.inject, il);
            G::hc_mix ffn_mix = g.build_hc_mix(res_hc, L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_up, L.hc_ffn_inject, il);
            cur = g.build_layer_ffn(ffn_mix.cur, il);
            res_hc = g.build_hc_combine(res_hc, cur, ffn_mix.inject, il);
            g.n_tokens = n;
            // the next draft step reads the last row's residual as its h
            ggml_tensor * flat = ggml_reshape_2d(ctx0, res_hc, embd * HC, 1);
            hrow = ggml_get_rows(ctx0, flat, g.inp_out_ids);
            g.cb(hrow, "h_nextn", il);
            ggml_set_output(hrow);
            ggml_build_forward_expand(gf, hrow);
            G::hc_mix head_mix = g.build_hc_mix(ggml_reshape_3d(ctx0, hrow, embd, HC, 1), H.hc_head_norm, H.hc_head_down, H.hc_head_up, nullptr, il);
            out = mtp_project(g, head_mix.cur, tail_width);
            g.cb(out, "result_output", -1);
            ggml_set_output(out);
            ggml_build_forward_expand(gf, out);
        }
        c->expert_fn = saved_fn;
        c->npu_mm_fn = saved_npu_fn;
        c->npu_hc_mix_fn = saved_npu_hc_fn;
        c->npu_hc_chain_fn = saved_npu_hc_chain_fn;
        c->gpu_mm_fn = saved_gpu_fn;
        c->opts.fuse = saved_fuse;
        c->cur_bars = prev_bars;
    };

    std::vector<uint8_t> tmp_meta;
    ggml_context * tmp_ctx0 = nullptr;
    ggml_cgraph * gf = nullptr;
    G * gp = nullptr;
    ggml_tensor * h_in = nullptr;
    ggml_tensor * hrow = nullptr;
    ggml_tensor * out = nullptr;

    if (sl) {
        if (!sl->dc.valid || std::memcmp(sl->dc.key, key, sizeof(key)) != 0) {
            sl->reset();
            if (!sl->dc.galloc) sl->dc.galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(c->backend));
            G * built_g = nullptr;
            build_mtp(sl->dc.meta, sl->dc.ctx0, sl->dc.gf, built_g, sl->h_in, sl->hrow, sl->out);
            sl->dc.g = built_g;
            sl->dc.del = [](void * p) { delete (G *) p; };
            if (!ggml_gallocr_alloc_graph(sl->dc.galloc, sl->dc.gf)) {
                sl->reset();
                return -3;
            }
            std::memcpy(sl->dc.key, key, sizeof(key));
            sl->dc.valid = true;
        }
        gf = sl->dc.gf;
        gp = (G *) sl->dc.g;
        h_in = sl->h_in;
        hrow = sl->hrow;
        out = sl->out;
    } else {
        build_mtp(tmp_meta, tmp_ctx0, gf, gp, h_in, hrow, out);
        if (!ggml_gallocr_alloc_graph(c->mtp->galloc, gf)) {
            delete gp;
            ggml_free(tmp_ctx0);
            return -3;
        }
    }

    G & g = *gp;
    std::memcpy(g.inp_tokens->data, tokens, sizeof(int32_t) * n);
    std::memcpy(h_in->data, h, sizeof(float) * (size_t) embd * HC * (size_t) n);
    if (g.inp_out_ids && g.inp_out_ids->data) ((int32_t *) g.inp_out_ids->data)[0] = 0;
    mtp_fill_attn_inputs(g, n, pos0, n_kv, n_pool, n_pool_real, new_pools, n_new_g);

    ggml_status st = GGML_STATUS_SUCCESS;
    if (sl && c->opts.executor) {
        fg_ctx::DecCache * prev_dc = c->cur_dc;
        c->cur_dc = &sl->dc;
        if (!sl->dc.ex_built) ex_build(c, gf, n_threads);
        if (sl->dc.ex_ok && sl->dc.ex_nth == n_threads) {
            if (!ex_run(c, gf)) st = GGML_STATUS_ABORTED;
        } else {
            ggml_backend_cpu_set_n_threads(c->backend, n_threads);
            st = ggml_backend_graph_compute(c->backend, gf);
        }
        c->cur_dc = prev_dc;
    } else {
        ggml_backend_cpu_set_n_threads(c->backend, n_threads);
        st = ggml_backend_graph_compute(c->backend, gf);
    }
    if (st != GGML_STATUS_SUCCESS) {
        if (!sl) {
            delete gp;
            ggml_free(tmp_ctx0);
        }
        return -4;
    }
    c->mtp_stats[3] += 1;
    if (want) {
        mtp_draft_topk(c, out, 0, k_out, toks_out, probs_out);
        if (h_out) std::memcpy(h_out, hrow->data, sizeof(float) * (size_t) embd * HC);
    }
    if (!sl) {
        delete gp;
        ggml_free(tmp_ctx0);
    }
    return 0;
}

int fg_mtp_step(fg_ctx * c, const int32_t * tokens, const float * h, int n, uint32_t pos0, int n_threads, int want, int32_t * tok,
                float * prob, float * h_out) {
    return fg_mtp_step_impl(c, tokens, h, n, pos0, n_threads, want, 1, tok, prob, h_out);
}

int fg_mtp_step_topk(fg_ctx * c, const int32_t * tokens, const float * h, int n, uint32_t pos0, int n_threads,
                     int k_out, int32_t * toks_out, float * probs_out, float * h_out) {
    if (k_out <= 0 || k_out > 8) return -2;
    return fg_mtp_step_impl(c, tokens, h, n, pos0, n_threads, 1, k_out, toks_out, probs_out, h_out);
}

// Batched sibling tree drafting in blk.40 (n in 1..=3 siblings at RoPE position `pos_d`).
// Each sibling `j` writes its ephemeral K/V to `cells[j]` (> base_p0) and attends ONLY to
// history [0..base_p0] + its own `anc_cells[j][0..anc_cnt[j])` + `cells[j]`.
int fg_mtp_step_batch_topk(fg_ctx * c, const int32_t * tokens, const float * h, int n, uint32_t base_p0, uint32_t pos_d,
                           const uint32_t * cells, const uint32_t * anc_cells, const int32_t * anc_cnt, int max_anc,
                           int n_threads, int k_out, int32_t * toks_out, float * probs_out, float * h_out) {
    fg_model & m = *c->m;
    if (c->restore_failed) return -7;
    if (!m.mtp || !m.mtp->eh_proj || !c->mtp) return -1;
    if (n <= 0 || n > 3 || k_out <= 0 || k_out > 8 || !tokens || !h || !cells) return -2;
    uint32_t max_cell = base_p0;
    for (int j = 0; j < n; ++j) {
        if (cells[j] <= base_p0 || cells[j] >= c->n_ctx) return -2;
        if (cells[j] > max_cell) max_cell = cells[j];
    }
    struct MtTreeGuard {
        Qwen4AttnShared * sh;
        ~MtTreeGuard() { if (sh) sh->tree_active = false; }
    } mt_guard{c->qwen4_attn};
    if (c->qwen4_attn && !qwen4_mtp_tree_map(*c->qwen4_attn, base_p0, pos_d, n, cells, anc_cells, anc_cnt, max_anc)) return -2;
    fg_mtp_model & H = *m.mtp;
    const int il = (int) m.shape.layers;
    const int64_t embd = m.shape.embedding;
    const Layer & L = m.layers[il];

    const uint32_t n_cells = max_cell + 1;
    const uint32_t n_kv = std::min<uint32_t>(c->n_ctx, std::max<uint32_t>(256u, GGML_PAD(n_cells, 256u)));
    const uint32_t n_hist = base_p0 + 1;
    const uint32_t n_pool_real = n_hist / KPOOL;
    const uint32_t n_pool = kpool_pad(n_cells / KPOOL);
    const uint32_t n_new_g = 1;
    const int64_t n_top_pool = std::min<int64_t>(n_pool, IDX_TOP_K / KPOOL);
    const uint32_t n_sel = (uint32_t) (KPOOL * n_top_pool + KPOOL - 1 + FG_GRAPH_SLOTS);
    const int64_t eff_top_pool = (n <= FG_GRAPH_SLOTS && c->qsa_fast_top_pools > 0 && c->qsa_fast_top_pools < n_top_pool)
        ? (int64_t) c->qsa_fast_top_pools
        : n_top_pool;
    const int64_t max_tree_pools = (int64_t) n_pool_real +
        (int64_t) ((n_hist - n_pool_real * KPOOL) + (uint32_t) std::max(0, max_anc) + 1u) / KPOOL;
    const bool skip_index_q = fg_is_qwen4_fast(m) && fg_qsa_skip_iq_enabled() && !c->trace &&
                              std::max<int64_t>((int64_t) (n_cells / KPOOL), max_tree_pools) <= eff_top_pool;

    const size_t graph_size = 2048;
    const int slot_idx = (c->reuse_graph && n >= 1 && n <= 3) ? (11 + n) : -1;
    const int tail_width = c->mtp->tail.sync(*c);
    const uint64_t key[6] = {
        (uint64_t) n | (2ull << 32) | ((uint64_t) (skip_index_q ? 1 : 0) << 34) | ((uint64_t) tail_width << 40),
        (uint64_t) n_kv | ((uint64_t) n_pool << 32),
        (uint64_t) n_new_g | ((uint64_t) n_sel << 32),
        (uint64_t) (uintptr_t) (H.out_sub ? H.out_sub : m.output),
        (uint64_t) c->opts.fixed_attn | ((uint64_t) c->opts.executor << 8) | ((uint64_t) n_threads << 16) | ((uint64_t) (c->opts.fuse & 0xff) << 32),
        (uint64_t) (uintptr_t) c->k_l[il],
    };

    fg_mtp_slot * sl = slot_idx >= 0 ? &c->mtp->slots[slot_idx] : nullptr;

    auto build_batch = [&](std::vector<uint8_t> & meta, ggml_context *& ctx0, ggml_cgraph *& gf, G *& gp,
                           ggml_tensor *& h_in, ggml_tensor *& hrow, ggml_tensor *& out) {
        meta.resize(ggml_tensor_overhead() * graph_size * 2 + ggml_graph_overhead_custom(graph_size, false));
        ggml_init_params ip = {meta.size(), meta.data(), true};
        ctx0 = ggml_init(ip);
        gf = ggml_new_graph_custom(ctx0, graph_size, false);
        gp = new G{m, *c, ctx0, gf, n, n, n_kv, n_pool, n_new_g, n_sel};
        G & g = *gp;
        g.rs_z = -1;
        g.skip_index_q = skip_index_q;
        const fg_expert_fn saved_fn = c->expert_fn;
        c->expert_fn = nullptr;
        const fg_npu_mm_fn saved_npu_fn = c->npu_mm_fn;
        const fg_npu_hc_mix_fn saved_npu_hc_fn = c->npu_hc_mix_fn;
        const fg_npu_hc_chain_fn saved_npu_hc_chain_fn = c->npu_hc_chain_fn;
        const fg_npu_mm_fn saved_gpu_fn = c->gpu_mm_fn;
        c->npu_mm_fn = nullptr;
        c->npu_hc_mix_fn = nullptr;
        c->npu_hc_chain_fn = nullptr;
        c->gpu_mm_fn = nullptr;
        std::deque<FuseBarrier> * prev_bars = c->cur_bars;
        if (sl) {
            c->cur_bars = &sl->dc.bars;
        } else {
            c->fuse_bars.clear();
            c->cur_bars = &c->fuse_bars;
        }
        const int saved_fuse = c->opts.fuse;
        c->opts.fuse = saved_fuse & (FG_FUSE_HC | FG_FUSE_ROUTER | FG_FUSE_HCPOST | FG_FUSE_COMB | FG_FUSE_ATTN);

        auto input = [&](ggml_tensor * t) {
            ggml_set_input(t);
            ggml_build_forward_expand(gf, t);
            return t;
        };
        g.inp_tokens = input(ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n));
        h_in = input(ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, embd * HC, n));
        g.idx_k_idxs = input(ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n));
        g.pool_cells = input(ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_pool));
        g.pool_idxs = input(ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, KPOOL, n_pool));
        g.pool_mask = input(ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_pool, n));
        g.tail_idxs = input(ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, KPOOL - 1, n));
        g.new_pool_idxs = input(ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, KPOOL, n_new_g));
        g.new_pool_flat = ggml_reshape_1d(ctx0, g.new_pool_idxs, KPOOL * n_new_g);
        g.new_pool_rep = input(ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_new_g));
        g.new_pool_pos = input(ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4 * n_new_g));
        g.inp_pos = input(ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n * 4));
        g.k_idxs = input(ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n));
        g.v_idxs = input(ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n));

        ggml_tensor * e = g.build_tok_embd(g.inp_tokens);
        ggml_tensor * h_norm = g.build_norm(ggml_reshape_3d(ctx0, h_in, embd, HC, n), H.hnorm, il);
        ggml_tensor * e_norm = g.build_norm(e, H.enorm, il);
        e_norm = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, e_norm, embd, 1, n), embd, HC, n, 1);
        ggml_tensor * res_hc = g.mm(H.eh_proj, ggml_concat(ctx0, e_norm, h_norm, 0));

        G::hc_mix attn_mix = g.build_hc_mix(res_hc, L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up, L.hc_attn_inject, il);
        ggml_tensor * cur = attn_mix.cur;
        ggml_build_forward_expand(gf, cur);
        cur = g.build_layer_attn(cur, il);
        ggml_build_forward_expand(gf, cur);
        res_hc = g.build_hc_combine(res_hc, cur, attn_mix.inject, il);
        G::hc_mix ffn_mix = g.build_hc_mix(res_hc, L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_up, L.hc_ffn_inject, il);
        cur = g.build_layer_ffn(ffn_mix.cur, il);
        res_hc = g.build_hc_combine(res_hc, cur, ffn_mix.inject, il);

        hrow = ggml_reshape_2d(ctx0, res_hc, embd * HC, n);
        ggml_set_output(hrow);
        ggml_build_forward_expand(gf, hrow);
        G::hc_mix head_mix = g.build_hc_mix(res_hc, H.hc_head_norm, H.hc_head_down, H.hc_head_up, nullptr, il);
        out = mtp_project(g, head_mix.cur, tail_width);
        ggml_set_output(out);
        ggml_build_forward_expand(gf, out);

        c->expert_fn = saved_fn;
        c->npu_mm_fn = saved_npu_fn;
        c->npu_hc_mix_fn = saved_npu_hc_fn;
        c->npu_hc_chain_fn = saved_npu_hc_chain_fn;
        c->gpu_mm_fn = saved_gpu_fn;
        c->opts.fuse = saved_fuse;
        c->cur_bars = prev_bars;
    };

    std::vector<uint8_t> tmp_meta;
    ggml_context * tmp_ctx0 = nullptr;
    ggml_cgraph * gf = nullptr;
    G * gp = nullptr;
    ggml_tensor * h_in = nullptr;
    ggml_tensor * hrow = nullptr;
    ggml_tensor * out = nullptr;

    if (sl) {
        if (!sl->dc.valid || std::memcmp(sl->dc.key, key, sizeof(key)) != 0) {
            sl->reset();
            if (!sl->dc.galloc) sl->dc.galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(c->backend));
            G * built_g = nullptr;
            build_batch(sl->dc.meta, sl->dc.ctx0, sl->dc.gf, built_g, sl->h_in, sl->hrow, sl->out);
            sl->dc.g = built_g;
            sl->dc.del = [](void * p) { delete (G *) p; };
            if (!ggml_gallocr_alloc_graph(sl->dc.galloc, sl->dc.gf)) {
                sl->reset();
                return -3;
            }
            std::memcpy(sl->dc.key, key, sizeof(key));
            sl->dc.valid = true;
        }
        gf = sl->dc.gf;
        gp = (G *) sl->dc.g;
        h_in = sl->h_in;
        hrow = sl->hrow;
        out = sl->out;
    } else {
        build_batch(tmp_meta, tmp_ctx0, gf, gp, h_in, hrow, out);
        if (!ggml_gallocr_alloc_graph(c->mtp->galloc, gf)) {
            delete gp;
            ggml_free(tmp_ctx0);
            return -3;
        }
    }

    G & g = *gp;
    std::memcpy(g.inp_tokens->data, tokens, sizeof(int32_t) * n);
    std::memcpy(h_in->data, h, sizeof(float) * (size_t) embd * HC * (size_t) n);
    int32_t * pos = (int32_t *) g.inp_pos->data;
    int64_t * ki = (int64_t *) g.k_idxs->data;
    int64_t * vi = (int64_t *) g.v_idxs->data;
    int64_t * ii = (int64_t *) g.idx_k_idxs->data;
    for (int j = 0; j < n; ++j) {
        pos[j] = pos[n + j] = pos[2 * n + j] = (int32_t) pos_d;
        pos[3 * n + j] = 0;
        ki[j] = vi[j] = ii[j] = (int64_t) cells[j];
    }
    const int32_t sentinel = (int32_t) n_kv;
    int32_t * pcell = (int32_t *) g.pool_cells->data;
    int32_t * pidx = (int32_t *) g.pool_idxs->data;
    int32_t * nidx = (int32_t *) g.new_pool_idxs->data;
    int64_t * nrep = (int64_t *) g.new_pool_rep->data;
    int32_t * npos = (int32_t *) g.new_pool_pos->data;
    std::fill(npos, npos + 4 * n_new_g, 0);
    for (uint32_t ip = 0; ip < n_pool_real; ++ip) {
        const uint32_t j = ip * KPOOL;
        pcell[ip] = (int32_t) (j + KPOOL - 1);
        for (uint32_t k = 0; k < KPOOL; ++k) pidx[ip * KPOOL + k] = (int32_t) (j + k);
    }
    for (uint32_t ip = n_pool_real; ip < n_pool; ++ip) {
        pcell[ip] = (int32_t) base_p0;
        for (uint32_t k = 0; k < KPOOL; ++k) pidx[ip * KPOOL + k] = sentinel;
    }
    // Pad new_pool_rep onto a non-rep cell so speculative sibling calls never overwrite any pool!
    int64_t pad_cell = 0;
    while (pad_cell < (int64_t) n_pool_real * KPOOL && (pad_cell % KPOOL) == (KPOOL - 1)) ++pad_cell;
    for (uint32_t k = 0; k < KPOOL; ++k) nidx[k] = (int32_t) pad_cell;
    nrep[0] = pad_cell;

    ggml_fp16_t * pm = (ggml_fp16_t *) g.pool_mask->data;
    const ggml_fp16_t keep = ggml_fp32_to_fp16(0.0f), drop = ggml_fp32_to_fp16(-INFINITY);
    int32_t * tidx = (int32_t *) g.tail_idxs->data;
    const uint32_t pre_start = n_pool_real * KPOOL;
    if (c->qwen4_attn) {
        c->qwen4_attn->tree_pre_start = pre_start;
    }
    for (int j = 0; j < n; ++j) {
        ggml_fp16_t * row = pm + (size_t) j * n_pool;
        std::fill(row, row + n_pool, drop);
        std::fill(row, row + n_pool_real, keep);
        for (uint32_t k = 0; k < KPOOL - 1; ++k) tidx[j * (KPOOL - 1) + k] = sentinel;
        if (c->qwen4_attn) {
            int32_t cnt = 0;
            for (uint32_t p = pre_start; p <= base_p0; ++p) {
                c->qwen4_attn->tree_tail[j][cnt++] = (int32_t) p;
            }
            const int32_t ac = (anc_cells && anc_cnt) ? anc_cnt[j] : 0;
            for (int32_t a = 0; a < ac && cnt < KPOOL + FG_GRAPH_SLOTS - 1; ++a) {
                c->qwen4_attn->tree_tail[j][cnt++] = (int32_t) anc_cells[(size_t) j * (size_t) max_anc + (size_t) a];
            }
            c->qwen4_attn->tree_tail[j][cnt++] = (int32_t) cells[j];
            c->qwen4_attn->tree_tail_cnt[j] = cnt;
        }
    }

    ggml_status st = GGML_STATUS_SUCCESS;
    if (sl && c->opts.executor) {
        fg_ctx::DecCache * prev_dc = c->cur_dc;
        c->cur_dc = &sl->dc;
        if (!sl->dc.ex_built) ex_build(c, gf, n_threads);
        if (sl->dc.ex_ok && sl->dc.ex_nth == n_threads) {
            if (!ex_run(c, gf)) st = GGML_STATUS_ABORTED;
        } else {
            ggml_backend_cpu_set_n_threads(c->backend, n_threads);
            st = ggml_backend_graph_compute(c->backend, gf);
        }
        c->cur_dc = prev_dc;
    } else {
        ggml_backend_cpu_set_n_threads(c->backend, n_threads);
        st = ggml_backend_graph_compute(c->backend, gf);
    }
    if (st != GGML_STATUS_SUCCESS) {
        if (!sl) {
            delete gp;
            ggml_free(tmp_ctx0);
        }
        return -4;
    }
    c->mtp_stats[3] += 1;
    for (int j = 0; j < n; ++j) {
        mtp_draft_topk(c, out, j, k_out,
                         toks_out ? (toks_out + (size_t) j * (size_t) k_out) : nullptr,
                         probs_out ? (probs_out + (size_t) j * (size_t) k_out) : nullptr);
    }
    if (h_out) {
        const size_t row_bytes = sizeof(float) * (size_t) embd * HC;
        for (int j = 0; j < n; ++j) {
            std::memcpy(h_out + (size_t) j * (size_t) embd * HC,
                        (const char *) hrow->data + (size_t) j * hrow->nb[1], row_bytes);
        }
    }
    if (!sl) {
        delete gp;
        ggml_free(tmp_ctx0);
    }
    return 0;
}

// Model-free bitwise parity self-test for speculative tree ops (0 = pass):
// (a) GDN tree branching (parent = [-1, 0, 0, 1, 1, 2]) matches running each branch path sequentially bitwise;
// (b) PLE dilated conv1d tree op matches running each branch path sequentially bitwise.
int fg_selftest_tree(int nth) {
    (void) nth;
    bool ok = true;
    uint64_t rng = 0x9e3779b97f4a7c15ull;
    auto rnd = [&]() -> float {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        return (float) ((rng >> 11) * (1.0 / 9007199254740992.0)) * 0.4f - 0.2f;
    };
#if defined(__ARM_NEON)
    // (a) GDN tree branching parity on 8-node tree: 0 -> {1, 2}, 1 -> {3, 4}, 2 -> {5, 6}, 3 -> {7}.
    {
        const int T = 8;
        const int32_t parent[T] = {-1, 0, 0, 1, 1, 2, 2, 3};
        const int32_t branch_slot[T] = {0, 1, 2, 3, -1, -1, -1, -1};
        const int64_t S_v = 128;
        std::vector<float> st0(S_v * S_v), q(T * S_v), k(T * S_v), v(T * S_v), g(T), b(T);
        for (auto & x : st0) x = rnd();
        for (auto & x : q) x = rnd();
        for (auto & x : k) x = rnd();
        for (auto & x : v) x = rnd();
        for (int t = 0; t < T; ++t) { g[t] = -0.2f - 0.1f * t; b[t] = 0.2f + 0.05f * t; }
        std::vector<float> branch_buf(4 * S_v * S_v), l1(S_v * S_v), out_tree(T * S_v);
        for (int t = 0; t < T; ++t) {
            const float * sin_t = (parent[t] < 0) ? st0.data() : (branch_buf.data() + (size_t) branch_slot[parent[t]] * (S_v * S_v));
            float * sout_t = (branch_slot[t] >= 0) ? (branch_buf.data() + (size_t) branch_slot[t] * (S_v * S_v)) : l1.data();
            fg_gdn_step_x4_from(sout_t, sin_t, q.data() + t * S_v, k.data() + t * S_v, v.data() + t * S_v, g[t], b[t], S_v,
                                out_tree.data() + t * S_v, false);
        }
        const int paths[4][4] = {{0, 1, 3, 7}, {0, 1, 4, -1}, {0, 2, 5, -1}, {0, 2, 6, -1}};
        for (int p = 0; p < 4; ++p) {
            std::vector<float> s_ref = st0, s_tmp(S_v * S_v), a_ref(S_v);
            for (int r = 0; r < 4 && paths[p][r] >= 0; ++r) {
                const int t = paths[p][r];
                fg_gdn_step_x4_from(s_tmp.data(), s_ref.data(), q.data() + t * S_v, k.data() + t * S_v, v.data() + t * S_v,
                                    g[t], b[t], S_v, a_ref.data(), false);
                s_ref.swap(s_tmp);
                if (std::memcmp(a_ref.data(), out_tree.data() + t * S_v, (size_t) S_v * sizeof(float)) != 0) {
                    std::fprintf(stderr, "fg_selftest_tree FAIL gdn path %d step %d\n", p, r);
                    ok = false;
                }
            }
        }
        // (b) Tree mid-verify lane dropping parity: drop T=8 -> T_eff=5 (pruning primary_leaf=7 and
        //     nodes 5,6 mid-verify) using row-slab fg_gdn_steps_x4_tree and verify bitwise parity on
        //     all surviving paths [0, 1, 3], [0, 1, 4], [0, 2]!
        {
            const int T_eff = 5;
            const float * qp[T];
            const float * kp[T];
            const float * vp[T];
            float * aop[T];
            std::vector<float> out_drop(T * S_v, 0.0f);
            std::vector<float> st_alt(S_v * S_v, 0.0f);
            for (int t = 0; t < T; ++t) {
                qp[t] = q.data() + t * S_v;
                kp[t] = k.data() + t * S_v;
                vp[t] = v.data() + t * S_v;
                aop[t] = out_drop.data() + t * S_v;
            }
            fg_gdn_steps_x4_tree(st_alt.data(), st0.data(), qp, kp, vp, g.data(), b.data(), aop,
                                 parent, branch_slot, /*primary_leaf=*/7, T_eff, S_v);
            for (int t = 0; t < T_eff; ++t) {
                if (std::memcmp(out_drop.data() + t * S_v, out_tree.data() + t * S_v, (size_t) S_v * sizeof(float)) != 0) {
                    std::fprintf(stderr, "fg_selftest_tree FAIL tree_lane_drop node %d\n", t);
                    ok = false;
                }
            }
            // Replay committed path [0, 1, 4] from pre-verify st0 and compare bitwise to sequential T=1!
            const int32_t cpath[3] = {0, 1, 4};
            std::vector<float> s_replay(S_v * S_v), s_seq = st0, s_tmp(S_v * S_v);
            const float * rkp[3] = {kp[0], kp[1], kp[4]};
            const float * rvp[3] = {vp[0], vp[1], vp[4]};
            const float rg[3] = {g[0], g[1], g[4]};
            const float rb[3] = {b[0], b[1], b[4]};
            fg_gdn_steps_x4_linear(s_replay.data(), st0.data(), nullptr, rkp, rvp, rg, rb, nullptr, 3, S_v);
            for (int r = 0; r < 3; ++r) {
                const int t = cpath[r];
                fg_gdn_step_x4_from(s_tmp.data(), s_seq.data(), nullptr, kp[t], vp[t], g[t], b[t], S_v, nullptr, false);
                s_seq.swap(s_tmp);
            }
            if (std::memcmp(s_replay.data(), s_seq.data(), (size_t) (S_v * S_v) * sizeof(float)) != 0) {
                std::fprintf(stderr, "fg_selftest_tree FAIL tree_lane_drop replay state\n");
                ok = false;
            }
        }
        // (b2) 16-node branching tree GDN parity + mid-verify lane drop (T=16 -> T_eff=10) bitwise!
        {
            const int T16 = 16;
            // Balanced 16-node tree with depth up to 5 and 9 internal branch nodes:
            // 0 -> {1, 2}, 1 -> {3, 4}, 2 -> {5, 6}, 3 -> {7, 8}, 4 -> {9, 10}, 5 -> {11, 12},
            // 6 -> {13}, 7 -> {14}, 9 -> {15}
            const int32_t p16[T16] = {-1, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7, 9};
            int has_c[T16] = {};
            for (int i = 1; i < T16; ++i) has_c[p16[i]] = 1;
            int32_t bs16[T16];
            int nbs16 = 0;
            for (int i = 0; i < T16; ++i) bs16[i] = has_c[i] ? (nbs16++) : -1;
            std::vector<float> q16(T16 * S_v), k16(T16 * S_v), v16(T16 * S_v), g16(T16), b16(T16);
            for (auto & x : q16) x = rnd();
            for (auto & x : k16) x = rnd();
            for (auto & x : v16) x = rnd();
            for (int t = 0; t < T16; ++t) { g16[t] = -0.15f - 0.04f * t; b16[t] = 0.15f + 0.03f * t; }
            const float * qp16[T16];
            const float * kp16[T16];
            const float * vp16[T16];
            float * aop16[T16];
            float * aop16_d[T16];
            std::vector<float> out16(T16 * S_v, 0.0f), out16_d(T16 * S_v, 0.0f);
            std::vector<float> st16(S_v * S_v, 0.0f), st16_d(S_v * S_v, 0.0f);
            for (int t = 0; t < T16; ++t) {
                qp16[t] = q16.data() + t * S_v;
                kp16[t] = k16.data() + t * S_v;
                vp16[t] = v16.data() + t * S_v;
                aop16[t] = out16.data() + t * S_v;
                aop16_d[t] = out16_d.data() + t * S_v;
            }
            // primary_leaf = 14 (0 -> 1 -> 3 -> 7 -> 14)
            fg_gdn_steps_x4_tree(st16.data(), st0.data(), qp16, kp16, vp16, g16.data(), b16.data(), aop16,
                                 p16, bs16, /*primary_leaf=*/14, T16, S_v);
            fg_gdn_steps_x4_tree(st16_d.data(), st0.data(), qp16, kp16, vp16, g16.data(), b16.data(), aop16_d,
                                 p16, bs16, /*primary_leaf=*/14, /*T_eff=*/10, S_v);
            // Verify EVERY single node 0..15 against sequential root-to-node replay bitwise!
            for (int target = 0; target < T16; ++target) {
                int chain[T16];
                int clen = 0;
                for (int u = target; u >= 0; u = p16[u]) chain[clen++] = u;
                std::vector<float> s_ref = st0, s_tmp(S_v * S_v), a_ref(S_v);
                for (int r = clen - 1; r >= 0; --r) {
                    const int t = chain[r];
                    fg_gdn_step_x4_from(s_tmp.data(), s_ref.data(), qp16[t], kp16[t], vp16[t], g16[t], b16[t],
                                        S_v, a_ref.data(), false);
                    s_ref.swap(s_tmp);
                }
                if (std::memcmp(a_ref.data(), out16.data() + target * S_v, (size_t) S_v * sizeof(float)) != 0) {
                    std::fprintf(stderr, "fg_selftest_tree FAIL gdn_t16 node %d\n", target);
                    ok = false;
                }
                if (target == 14 && std::memcmp(s_ref.data(), st16.data(), (size_t) (S_v * S_v) * sizeof(float)) != 0) {
                    std::fprintf(stderr, "fg_selftest_tree FAIL gdn_t16 primary_leaf state\n");
                    ok = false;
                }
                if (target < 10 && std::memcmp(a_ref.data(), out16_d.data() + target * S_v, (size_t) S_v * sizeof(float)) != 0) {
                    std::fprintf(stderr, "fg_selftest_tree FAIL gdn_t16_drop node %d\n", target);
                    ok = false;
                }
            }
        }
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        // (c) Exact Union-Pool Verify QSA parity (8, 12, and 16 verify lanes, partially overlapping top-K selections,
        //     both Q8_0 V and Q4_0 V, plus mid-verify lane drop) vs per-token qwen4_attn_block_gqa!
        for (int64_t n_rows : {8, 12, 16}) {
            const int64_t heads = 16, n_kvh = 2, n_kv = 640, sel_cap = 320;
            const size_t mem = 64u << 20;
            std::vector<uint8_t> buf(mem);
            ggml_init_params ip = {mem, buf.data(), false};
            ggml_context * qc = ggml_init(ip);
            ggml_tensor * qt = ggml_new_tensor_3d(qc, GGML_TYPE_F32, HEAD_D, n_rows, heads);
            for (int64_t i = 0; i < ggml_nelements(qt); ++i) ((float *) qt->data)[i] = rnd();
            std::vector<float> kf((size_t) HEAD_D * (size_t) n_kv * (size_t) n_kvh);
            std::vector<float> vf((size_t) HEAD_D * (size_t) n_kv * (size_t) n_kvh);
            for (auto & x : kf) x = rnd();
            for (auto & x : vf) x = rnd();
            ggml_tensor * kt = ggml_new_tensor_3d(qc, GGML_TYPE_Q8_0, HEAD_D, n_kv, n_kvh);
            ggml_quantize_chunk(GGML_TYPE_Q8_0, kf.data(), kt->data, 0, n_kv * n_kvh, HEAD_D, nullptr);
            ggml_tensor * mask = ggml_new_tensor_2d(qc, GGML_TYPE_I32, sel_cap + 1, n_rows);
            for (int64_t t = 0; t < n_rows; ++t) {
                int32_t * row = (int32_t *) ((char *) mask->data + (size_t) t * mask->nb[1]);
                std::vector<int32_t> pos;
                // Shared core [0..160) + token-specific sparse indices + causal tree tail [600..600+t]
                for (int32_t p = 0; p < 160; ++p) pos.push_back(p);
                for (int32_t p = 0; p < 40; ++p) pos.push_back(180 + (int32_t) (t * 7 + p * 9) % 380);
                for (int32_t p = 0; p <= (int32_t) t; ++p) pos.push_back(600 + p);
                std::sort(pos.begin(), pos.end());
                pos.erase(std::unique(pos.begin(), pos.end()), pos.end());
                row[0] = (int32_t) pos.size();
                for (size_t j = 0; j < pos.size(); ++j) row[1 + j] = pos[j];
            }
            const int n_t = std::max(1, nth);
            const int drop_to = (n_rows == 8) ? 4 : ((n_rows == 12) ? 7 : 10);
            for (int v_mode = 0; v_mode < 2; ++v_mode) {
                const ggml_type vty = v_mode == 0 ? GGML_TYPE_Q8_0 : GGML_TYPE_Q4_0;
                ggml_tensor * vt = ggml_new_tensor_3d(qc, vty, HEAD_D, n_kv, n_kvh);
                ggml_quantize_chunk(vty, vf.data(), vt->data, 0, n_kv * n_kvh, HEAD_D, nullptr);
                ggml_tensor * dst_ref = ggml_new_tensor_3d(qc, GGML_TYPE_F32, HEAD_D, heads, n_rows);
                ggml_tensor * dst_uni = ggml_new_tensor_3d(qc, GGML_TYPE_F32, HEAD_D, heads, n_rows);
                dst_ref->src[0] = dst_uni->src[0] = qt;
                dst_ref->src[1] = dst_uni->src[1] = kt;
                dst_ref->src[2] = dst_uni->src[2] = vt;
                dst_ref->src[3] = dst_uni->src[3] = mask;
                // Reference: per-token qwen4_attention with ud = nullptr (no union path)
                qwen4_attention(dst_ref, 0, 1, nullptr);
                // Union-Pool Verify QSA across n_t threads (full n_rows + lane-drop)
                Qwen4AttnShared sh;
                fg_ctx dummy_c;
                sh.ctx = &dummy_c;
                for (int active_test : {(int) n_rows, drop_to}) {
                    dummy_c.lane_drop_enabled = (active_test < n_rows) ? 1u : 0u;
                    dummy_c.active_lanes.store(active_test, std::memory_order_relaxed);
                    std::memset(dst_uni->data, 0, ggml_nbytes(dst_uni));
#pragma omp parallel num_threads(n_t)
                    {
                        qwen4_attention(dst_uni, omp_get_thread_num(), n_t, &sh);
                    }
                    double max_d = 0.0;
                    for (int64_t t = 0; t < active_test; ++t) {
                        for (int64_t h = 0; h < heads; ++h) {
                            const float * r0 = (const float *) ((const char *) dst_ref->data + (size_t) h * dst_ref->nb[1] + (size_t) t * dst_ref->nb[2]);
                            const float * r1 = (const float *) ((const char *) dst_uni->data + (size_t) h * dst_uni->nb[1] + (size_t) t * dst_uni->nb[2]);
                            for (int64_t d = 0; d < HEAD_D; ++d) {
                                const double diff = std::fabs((double) r0[d] - (double) r1[d]);
                                if (diff > max_d) max_d = diff;
                            }
                        }
                    }
                    if (!(max_d < 1e-5)) {
                        std::fprintf(stderr, "fg_selftest_tree FAIL qsa_verify_union n_rows=%lld v_q4=%d active=%d nth=%d max_d=%.3e\n",
                                     (long long) n_rows, v_mode, active_test, n_t, max_d);
                        ok = false;
                    }
                }
            }
            ggml_free(qc);
        }
#endif
    }
#endif
    return ok ? 0 : 1;
}

// Model-free self-test, 0 = pass:
// (a) mm_cols_op vs a one-column ggml_mul_mat graph per column (bitwise) for F32 / BF16 / Q8_0 / Q3_K / Q4_K / Q4_0 / Q5_0 / Q6_K
//     weights at widths 1–4 and up to 8 for Q6_K. Report ggml's multi-column result separately
//     because it can use a different fold.
// (b) GDN: snapshot slot n - m of a K = n pass over n tokens == the final state of a K = 1 pass over the first
//     m tokens, and the first m score rows agree (bitwise), for the model's GDN shape;
// (c) the conv-state window rule of fg_commit == the state write of an m-token graph (bitwise).
int fg_selftest_mtp(int nth) {
    const size_t mem = 512u << 20;
    std::vector<uint8_t> buf(mem);
    ggml_init_params ip = {mem, buf.data(), false};
    ggml_context * ctx = ggml_init(ip);
    uint64_t x = 0xD1B54A32D192ED03ull;
    auto rnd = [&]() { x ^= x << 13; x ^= x >> 7; x ^= x << 17; return (float) ((x >> 11) * (1.0 / 9007199254740992.0)) * 2.0f - 1.0f; };
    const int64_t K = 2560, M = 640, W = 8;
    bool ok = true;
    ggml_tensor * xin = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, W);
    for (int64_t i = 0; i < K * W; ++i) ((float *) xin->data)[i] = rnd() * 2.0f;
    const ggml_type types[] = {GGML_TYPE_F32, GGML_TYPE_BF16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_0, GGML_TYPE_Q6_K,
                               GGML_TYPE_Q3_K, GGML_TYPE_Q4_0, GGML_TYPE_Q5_K};
    for (ggml_type ty : types) {
        std::vector<float> wf(K * M);
        for (auto & v : wf) v = rnd() * 0.05f;
        ggml_tensor * w = ggml_new_tensor_2d(ctx, ty, K, M);
        ggml_quantize_chunk(ty, wf.data(), w->data, 0, M, K, nullptr);
        // reference: each column alone through production's mul_mat
        const int64_t widths = ty == GGML_TYPE_Q6_K ? W : 4;
        std::vector<std::vector<float>> ref(widths);
        for (int64_t i = 0; i < widths; ++i) {
            ggml_tensor * col = ggml_view_2d(ctx, xin, K, 1, xin->nb[1], i * xin->nb[1]);
            ggml_tensor * y = ggml_mul_mat(ctx, w, col);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, y);
            ggml_graph_compute_with_ctx(ctx, gf, nth);
            ref[i].assign((float *) y->data, (float *) y->data + M);
        }
        for (int64_t wd = 1; wd <= widths; ++wd) {
            ggml_tensor * xs = ggml_view_2d(ctx, xin, K, wd, xin->nb[1], 0);
            ggml_tensor * a[2] = {w, xs};
            ggml_tensor * y = ggml_custom_4d(ctx, GGML_TYPE_F32, M, wd, 1, 1, a, 2, mm_cols_op, GGML_N_TASKS_MAX, nullptr);
            ggml_tensor * yg = ggml_mul_mat(ctx, w, xs);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, y);
            ggml_build_forward_expand(gf, yg);
            ggml_graph_compute_with_ctx(ctx, gf, nth);
            bool same = true, ggml_same = true;
            for (int64_t i = 0; i < wd; ++i) {
                same &= std::memcmp((const char *) y->data + i * y->nb[1], ref[i].data(), M * sizeof(float)) == 0;
                ggml_same &= std::memcmp((const char *) yg->data + i * yg->nb[1], ref[i].data(), M * sizeof(float)) == 0;
            }
            std::fprintf(stderr, "fg_selftest_mtp nth %d: %s width %lld: mm_cols == one-column mul_mat %d (ggml's own %lld-column mul_mat: %d)\n", nth,
                         ggml_type_name(ty), (long long) wd, (int) same, (long long) wd, (int) ggml_same);
            ok &= same;
        }
    }
    // (b) GDN snapshots
    {
        const int64_t S = SSM_D, HV = SSM_VH, HK = SSM_KH, n = 3;
        auto t4 = [&](int64_t a, int64_t b, int64_t c2, float sc, float off) {
            ggml_tensor * t = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, a, b, c2, 1);
            for (int64_t i = 0; i < a * b * c2; ++i) ((float *) t->data)[i] = rnd() * sc + off;
            return t;
        };
        ggml_tensor * q = t4(S, HK, n, 0.09f, 0.0f), * k = t4(S, HK, n, 0.09f, 0.0f), * v = t4(S, HV, n, 1.0f, 0.0f);
        ggml_tensor * gt = t4(1, HV, n, 0.05f, -0.06f), * beta = t4(1, HV, n, 0.4f, 0.5f);
        ggml_tensor * st = t4(S, S, HV, 0.3f, 0.0f);
        ggml_tensor * full = ggml_gated_delta_net(ctx, q, k, v, gt, beta, st, n);
        {
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, full);
            ggml_graph_compute_with_ctx(ctx, gf, nth);
        }
        const float * fs = (const float *) full->data;
        const int64_t snap = S * S * HV;
        for (int64_t m = 1; m <= n; ++m) {
            auto head = [&](ggml_tensor * t) { return ggml_view_4d(ctx, t, t->ne[0], t->ne[1], m, 1, t->nb[1], t->nb[2], t->nb[2] * m, 0); };
            ggml_tensor * part = ggml_gated_delta_net(ctx, head(q), head(k), head(v), head(gt), head(beta), st, 1);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, part);
            ggml_graph_compute_with_ctx(ctx, gf, nth);
            const float * ps = (const float *) part->data;
            const bool scores = std::memcmp(ps, fs, sizeof(float) * S * HV * m) == 0;
            const bool state = std::memcmp(ps + S * HV * m, fs + S * HV * n + (n - m) * snap, sizeof(float) * snap) == 0;
            std::fprintf(stderr, "fg_selftest_mtp nth %d: GDN commit %lld of %lld: scores %d, state (slot %lld) %d\n", nth, (long long) m,
                         (long long) n, (int) scores, (long long) (n - m), (int) state);
            ok &= scores && state;
        }
#if defined(__ARM_NEON)
        // (b2) 2-bank zero-copy GDN verify at T=8 + mid-verify lane drop (layer 0 runs 8, layer 1 drops to 4)
        //      + commit(4) (0-byte flip on layer 1, selective replay on layer 0) + rewind(2) == bitwise identical!
        {
            const int64_t n8 = 8;
            ggml_tensor * q8 = t4(S, HK, n8, 0.09f, 0.0f), * k8 = t4(S, HK, n8, 0.09f, 0.0f), * v8 = t4(S, HV, n8, 1.0f, 0.0f);
            ggml_tensor * gt8 = t4(1, HV, n8, 0.05f, -0.06f), * beta8 = t4(1, HV, n8, 0.4f, 0.5f);
            ggml_tensor * ref8 = ggml_gated_delta_net(ctx, q8, k8, v8, gt8, beta8, st, n8);
            {
                ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, ref8);
                ggml_graph_compute_with_ctx(ctx, gf, nth);
            }
            const float * fs8 = (const float *) ref8->data;

            fg_model dummy_m{};
            dummy_m.shape = flash_shape;
            fg_ctx dummy_c{};
            dummy_c.m = &dummy_m;
            dummy_c.fresh = false;
            dummy_c.s_l[0] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S * S * HV, 1);
            dummy_c.s_l[1] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S * S * HV, 1);
            std::memcpy(dummy_c.s_l[0]->data, st->data, sizeof(float) * snap);
            std::memcpy(dummy_c.s_l[1]->data, st->data, sizeof(float) * snap);
            dummy_c.ensure_s_alt();
            // Layer 0 runs all 8 lanes; layer 1 simulates mid-verify drop to active_lanes = 4!
            dummy_c.lane_drop_enabled = 1;
            dummy_c.active_lanes = 8;
            dummy_c.gdn_ud_v[0] = {&dummy_c, 0, 1};
            dummy_c.gdn_ud_v[1] = {&dummy_c, 1, 1};
            ggml_tensor * ga0[6] = {q8, k8, v8, gt8, beta8, st};
            ggml_tensor * out0 = ggml_custom_4d(ctx, GGML_TYPE_F32, S * HV * n8, 1, 1, 1, ga0, 6, fg_gdn_x4_op,
                                                GGML_N_TASKS_MAX, (void *) &dummy_c.gdn_ud_v[0]);
            {
                ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, out0);
                ggml_graph_compute_with_ctx(ctx, gf, nth);
            }
            dummy_c.active_lanes = 4;
            ggml_tensor * out1 = ggml_custom_4d(ctx, GGML_TYPE_F32, S * HV * n8, 1, 1, 1, ga0, 6, fg_gdn_x4_op,
                                                GGML_N_TASKS_MAX, (void *) &dummy_c.gdn_ud_v[1]);
            {
                ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, out1);
                ggml_graph_compute_with_ctx(ctx, gf, nth);
            }
            const bool scores0 = std::memcmp(out0->data, fs8, sizeof(float) * S * HV * n8) == 0;
            const bool scores1 = std::memcmp(out1->data, fs8, sizeof(float) * S * HV * 4) == 0;
            const bool full_l0 = std::memcmp(dummy_c.gdn_bank_ptr(0, 1), fs8 + S * HV * n8, sizeof(float) * snap) == 0;
            const bool drop_l1 = std::memcmp(dummy_c.gdn_bank_ptr(1, 1), fs8 + S * HV * n8 + (n8 - 4) * snap, sizeof(float) * snap) == 0;
            dummy_c.pend.two_bank = true;
            dummy_c.pend.gdn_layers = {0, 1};
            dummy_c.pend.n = (int) n8;
            dummy_c.pend.active_n = 4;
            dummy_c.pend.p0 = 0;
            dummy_c.pend.active = true;
            dummy_c.pend.rewind_ok = true;
            bool drop_commit_ok = (dummy_c.pend.layer_n[0] == 8 && dummy_c.pend.layer_n[1] == 4);
            // Reject m > active_n (5 > 4)
            drop_commit_ok &= (fg_commit(&dummy_c, 5) == -2);
            // Commit m == 4: layer 1 flips 0-byte, layer 0 replays 4 tokens from bank 0 -> bank 1!
            drop_commit_ok &= (fg_commit(&dummy_c, 4) == 0);
            drop_commit_ok &= (dummy_c.gdn_bank == 1);
            drop_commit_ok &= std::memcmp(dummy_c.gdn_bank_ptr(0, dummy_c.gdn_bank), fs8 + S * HV * n8 + (n8 - 4) * snap, sizeof(float) * snap) == 0;
            drop_commit_ok &= std::memcmp(dummy_c.gdn_bank_ptr(1, dummy_c.gdn_bank), fs8 + S * HV * n8 + (n8 - 4) * snap, sizeof(float) * snap) == 0;
            // Rewind to keep == 2: both layers must match snapshot for m=2 bitwise!
            drop_commit_ok &= (fg_rewind(&dummy_c, 2) == 0);
            drop_commit_ok &= std::memcmp(dummy_c.gdn_bank_ptr(0, dummy_c.gdn_bank), fs8 + S * HV * n8 + (n8 - 2) * snap, sizeof(float) * snap) == 0;
            drop_commit_ok &= std::memcmp(dummy_c.gdn_bank_ptr(1, dummy_c.gdn_bank), fs8 + S * HV * n8 + (n8 - 2) * snap, sizeof(float) * snap) == 0;
            if (dummy_c.s_alt_mem) {
                std::free(dummy_c.s_alt_mem);
                dummy_c.s_alt_mem = nullptr;
            }
            std::fprintf(stderr, "fg_selftest_mtp nth %d: 2-bank GDN T=8 + mid-verify drop: scores=(%d,%d) full_l0=%d drop_l1=%d commit+rewind=%d\n",
                         nth, (int) scores0, (int) scores1, (int) full_l0, (int) drop_l1, (int) drop_commit_ok);
            ok &= scores0 && scores1 && full_l0 && drop_l1 && drop_commit_ok;
        }
        // (b3) 2-bank zero-copy GDN verify at T=16 + mid-verify lane drop (layer 0 runs 16, layer 1 drops to 10)
        //      + commit(10) + rewind(6) == bitwise identical!
        {
            const int64_t n16 = 16;
            ggml_tensor * q16 = t4(S, HK, n16, 0.09f, 0.0f), * k16 = t4(S, HK, n16, 0.09f, 0.0f), * v16 = t4(S, HV, n16, 1.0f, 0.0f);
            ggml_tensor * gt16 = t4(1, HV, n16, 0.05f, -0.06f), * beta16 = t4(1, HV, n16, 0.4f, 0.5f);
            ggml_tensor * ref16 = ggml_gated_delta_net(ctx, q16, k16, v16, gt16, beta16, st, n16);
            {
                ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, ref16);
                ggml_graph_compute_with_ctx(ctx, gf, nth);
            }
            const float * fs16 = (const float *) ref16->data;

            fg_model dummy_m{};
            dummy_m.shape = flash_shape;
            fg_ctx dummy_c{};
            dummy_c.m = &dummy_m;
            dummy_c.fresh = false;
            dummy_c.s_l[0] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S * S * HV, 1);
            dummy_c.s_l[1] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S * S * HV, 1);
            std::memcpy(dummy_c.s_l[0]->data, st->data, sizeof(float) * snap);
            std::memcpy(dummy_c.s_l[1]->data, st->data, sizeof(float) * snap);
            dummy_c.ensure_s_alt();
            dummy_c.lane_drop_enabled = 1;
            dummy_c.active_lanes = 16;
            dummy_c.gdn_ud_v[0] = {&dummy_c, 0, 1};
            dummy_c.gdn_ud_v[1] = {&dummy_c, 1, 1};
            ggml_tensor * ga0[6] = {q16, k16, v16, gt16, beta16, st};
            ggml_tensor * out0 = ggml_custom_4d(ctx, GGML_TYPE_F32, S * HV * n16, 1, 1, 1, ga0, 6, fg_gdn_x4_op,
                                                GGML_N_TASKS_MAX, (void *) &dummy_c.gdn_ud_v[0]);
            {
                ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, out0);
                ggml_graph_compute_with_ctx(ctx, gf, nth);
            }
            dummy_c.active_lanes = 10;
            ggml_tensor * out1 = ggml_custom_4d(ctx, GGML_TYPE_F32, S * HV * n16, 1, 1, 1, ga0, 6, fg_gdn_x4_op,
                                                GGML_N_TASKS_MAX, (void *) &dummy_c.gdn_ud_v[1]);
            {
                ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, out1);
                ggml_graph_compute_with_ctx(ctx, gf, nth);
            }
            const bool scores0 = std::memcmp(out0->data, fs16, sizeof(float) * S * HV * n16) == 0;
            const bool scores1 = std::memcmp(out1->data, fs16, sizeof(float) * S * HV * 10) == 0;
            const bool full_l0 = std::memcmp(dummy_c.gdn_bank_ptr(0, 1), fs16 + S * HV * n16, sizeof(float) * snap) == 0;
            const bool drop_l1 = std::memcmp(dummy_c.gdn_bank_ptr(1, 1), fs16 + S * HV * n16 + (n16 - 10) * snap, sizeof(float) * snap) == 0;
            dummy_c.pend.two_bank = true;
            dummy_c.pend.gdn_layers = {0, 1};
            dummy_c.pend.n = (int) n16;
            dummy_c.pend.active_n = 10;
            dummy_c.pend.p0 = 0;
            dummy_c.pend.active = true;
            dummy_c.pend.rewind_ok = true;
            bool drop_commit_ok = (dummy_c.pend.layer_n[0] == 16 && dummy_c.pend.layer_n[1] == 10);
            drop_commit_ok &= (fg_commit(&dummy_c, 11) == -2);
            drop_commit_ok &= (fg_commit(&dummy_c, 10) == 0);
            drop_commit_ok &= (dummy_c.gdn_bank == 1);
            drop_commit_ok &= std::memcmp(dummy_c.gdn_bank_ptr(0, dummy_c.gdn_bank), fs16 + S * HV * n16 + (n16 - 10) * snap, sizeof(float) * snap) == 0;
            drop_commit_ok &= std::memcmp(dummy_c.gdn_bank_ptr(1, dummy_c.gdn_bank), fs16 + S * HV * n16 + (n16 - 10) * snap, sizeof(float) * snap) == 0;
            drop_commit_ok &= (fg_rewind(&dummy_c, 6) == 0);
            drop_commit_ok &= std::memcmp(dummy_c.gdn_bank_ptr(0, dummy_c.gdn_bank), fs16 + S * HV * n16 + (n16 - 6) * snap, sizeof(float) * snap) == 0;
            drop_commit_ok &= std::memcmp(dummy_c.gdn_bank_ptr(1, dummy_c.gdn_bank), fs16 + S * HV * n16 + (n16 - 6) * snap, sizeof(float) * snap) == 0;
            if (dummy_c.s_alt_mem) {
                std::free(dummy_c.s_alt_mem);
                dummy_c.s_alt_mem = nullptr;
            }
            std::fprintf(stderr, "fg_selftest_mtp nth %d: 2-bank GDN T=16 + mid-verify drop: scores=(%d,%d) full_l0=%d drop_l1=%d commit+rewind=%d\n",
                         nth, (int) scores0, (int) scores1, (int) full_l0, (int) drop_l1, (int) drop_commit_ok);
            ok &= scores0 && scores1 && full_l0 && drop_l1 && drop_commit_ok;
        }
#endif
    }
    // (c) conv-state window: fg_commit's index rule (columns [m, m + cols) of the n-token conv input, per channel)
    // == the state an m-token graph writes itself (build_conv_state_at's tail view + cpy), bitwise
    {
        const int64_t cols = 3, ch = 257, n = 4;
        ggml_tensor * state = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols * ch, 1);
        ggml_tensor * xs = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ch, n, 1);
        for (int64_t i = 0; i < cols * ch; ++i) ((float *) state->data)[i] = rnd();
        for (int64_t i = 0; i < ch * n; ++i) ((float *) xs->data)[i] = rnd();
        auto conv_in = [&](int64_t m) {
            ggml_tensor * xm = ggml_view_3d(ctx, xs, ch, m, 1, xs->nb[1], xs->nb[1] * m, 0);
            return ggml_concat(ctx, ggml_reshape_3d(ctx, state, cols, ch, 1), ggml_transpose(ctx, xm), 0);
        };
        ggml_tensor * full = conv_in(n);
        {
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, full);
            ggml_graph_compute_with_ctx(ctx, gf, nth);
        }
        for (int64_t m = 1; m <= n; ++m) {
            ggml_tensor * ci = conv_in(m);
            ggml_tensor * dst = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols * ch, 1);
            ggml_tensor * tail = ggml_view_3d(ctx, ci, cols, ch, 1, ci->nb[1], ci->nb[2], ggml_row_size(ci->type, ci->ne[0] - cols));
            ggml_tensor * cp = ggml_cpy(ctx, tail, ggml_view_2d(ctx, dst, cols * ch, 1, dst->nb[1], 0));
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, cp);
            ggml_graph_compute_with_ctx(ctx, gf, nth);
            std::vector<float> mine(cols * ch);
            const int64_t w = cols + n;
            for (int64_t c2 = 0; c2 < ch; ++c2) std::memcpy(mine.data() + c2 * cols, (const float *) full->data + c2 * w + m, sizeof(float) * cols);
            const bool same = std::memcmp(mine.data(), dst->data, sizeof(float) * cols * ch) == 0;
            std::fprintf(stderr, "fg_selftest_mtp nth %d: conv window commit %lld of %lld: %d\n", nth, (long long) m, (long long) n, (int) same);
            ok &= same;
        }
    }
    ggml_free(ctx);
    return ok ? 0 : 1;
}

// Exercise the real draft projection and verify/commit against plain greedy
// on the small deterministic graph used by the compact-index self-test.
static bool selftest_mtp_tail(fg_model * m, int nth) {
    constexpr int base = MtpTail::base;
    const int64_t k = m->shape.embedding;
    std::vector<int32_t> ids(base);
    for (int i = 0; i < base; ++i) ids[i] = i;
    ids.back() = base + 7; // static special sharing the first adaptive group
    if (fg_mtp_set_vocab(m, ids.data(), base) != 0) return false;
    auto * a = fg_ctx_new(m, 512);
    auto * b = fg_ctx_new(m, 512);
    a->mtp = new fg_mtp_ctx();
    b->mtp = new fg_mtp_ctx();
    auto & ta = a->mtp->tail;
    auto & tb = b->mtp->tail;
    ta.enabled = tb.enabled = MtpTail::supported(*m);
    auto check = [&]() {
        const int32_t low[] = {1, 2, base + 7};
        fg_ctx_set_tokens(a, low, 3);
        if (ta.sync(*a) || !ta.rows.empty()) return false;
        const int32_t other = base + 16;
        fg_ctx_set_tokens(b, &other, 1);
        if (!tb.sync(*b) || tb.ids[0] != other) return false;
        std::vector<int32_t> many;
        for (int i = 0; i <= MtpTail::capacity; i += 8) many.push_back(base + i);
        fg_ctx_set_tokens(a, many.data(), many.size());
        if (ta.sync(*a) != MtpTail::capacity || ta.ids[0] != many.back() ||
            tb.ids[0] != other || tb.count != 8) return false;
        // Only exercise the token history here, not a 16K graph allocation.
        // A repeated low ID missing from the static list must survive churn.
        ta.reset();
        a->toks.assign(17000, 1);
        a->toks.front() = base + 512;
        a->toks.push_back(base - 1);
        a->toks.push_back(base - 1);
        a->toks.insert(a->toks.end(), many.begin(), many.end());
        const auto * stable = ta.rows.data();
        if (ta.sync(*a) != MtpTail::capacity || ta.ids[0] != base - 8 ||
            !ta.duplicate[0] || ta.duplicate[7] || ta.rows.data() != stable ||
            std::memcmp(stable, (const uint8_t *)m->output->data + (base - 8) * m->output->nb[1],
                        8 * m->output->nb[1]) || tb.count != 8) return false;
        a->toks.resize(1);
        if (ta.sync(*a) != 32 || ta.ids[0] != base + 512) return false;
        fg_ctx_clear(a);
        fg_ctx_clear(b);
        if (ta.sync(*a) || tb.sync(*b)) return false;

        const int32_t prompt = base;
        std::vector<float> plain(N_VOCAB), got(N_VOCAB * 2), h(2 * HC * k);
        if (fg_decode(a, &prompt, 1, nth, got.data(), nullptr) ||
            fg_decode(b, &prompt, 1, nth, plain.data(), nullptr) ||
            std::memcmp(plain.data(), got.data(), N_VOCAB * sizeof(float)) ||
            !ta.sync(*a) || ta.count != 8 || ta.ids[0] != prompt || !ta.duplicate[7]) return false;
        const int32_t winner = std::max_element(plain.begin(), plain.end()) - plain.begin();
        if (winner < base + 8) return false;
        std::vector<uint8_t> saved(fg_ctx_recurrent_bytes(a));
        fg_ctx_save_recurrent(a, saved.data());
        const int32_t proposal[] = {winner, winner < base + 16 ? base + 24 : base + 8};
        if (fg_verify(a, proposal, 2, nth, got.data(), h.data()) ||
            !ta.sync(*a) || ta.count != 8 || fg_commit(a, 1) ||
            fg_decode(b, &winner, 1, nth, plain.data(), nullptr) ||
            a->toks != b->toks || std::memcmp(plain.data(), got.data(), N_VOCAB * sizeof(float))) return false;
        const int width = ta.sync(*a);
        if (ta.count != 16 || ta.ids[8] != (winner & ~7)) return false;

        // Choose head vectors aligned with each desired row. Both prompt
        // and committed output must win through the batched draft head.
        ggml_context * ctx = ggml_init({4u << 20, nullptr, false});
        auto * gf = ggml_new_graph(ctx);
        G g{*m, *a, ctx, gf, 2, 2, 0, 0, 0, 0};
        auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 2);
        const int32_t expected[] = {prompt, winner};
        for (int j = 0; j < 2; ++j) {
            const auto * row = (const ggml_fp16_t *) m->output->data + k * expected[j];
            for (int i = 0; i < k; ++i) ((float *) x->data)[j*k+i] = ggml_fp16_to_fp32(row[i]);
        }
        auto * baseline = mtp_project(g, x, width);
        ggml_build_forward_expand(gf, baseline);
        ggml_set_output(baseline);
        a->mtp->screen.init(m->mtp->out_sub, true);
        auto * out = mtp_project(g, x, width);
        ggml_build_forward_expand(gf, out);
        bool exact = ggml_graph_compute_with_ctx(ctx, gf, nth) == GGML_STATUS_SUCCESS;
        for (int j = 0; j < 2 && exact; ++j) {
            int32_t token = -1;
            mtp_draft_topk(a, out, j, 1, &token, nullptr);
            exact = token == expected[j] && !a->mtp->screen.rows.empty();
            const float * scores = (const float *)out->data + j*out->ne[0];
            int kept = 0;
            for (int i = 0; i < base; ++i) kept += std::isfinite(scores[i]);
            mtp_draft_topk(a, baseline, j, 1, &token, nullptr);
            exact = exact && token == expected[j] && kept == a->mtp->screen.k;
        }
        ggml_free(ctx);
        if (!exact || fg_ctx_restore_recurrent(a, saved.data(), 1) ||
            !ta.sync(*a) || ta.count != 8 || ta.ids[0] != prompt || !ta.duplicate[7]) return false;
        if (fg_verify(a, proposal, 2, nth, got.data(), h.data()) || fg_commit(a, 2) ||
            ta.sync(*a) != 32 || ta.count != 24 || fg_rewind(a, 1) || !ta.sync(*a) || ta.count != 16) return false;
        return a->toks == b->toks && ta.ids[8] == (winner & ~7);
    };
    const bool ok = check();
    fg_ctx_free(a);
    fg_ctx_free(b);
    fg_mtp_model_free(m);
    return ok;
}

// Reuse the synthetic trunk's last QSA layer as a one-block MTP model.
// Compare writable state after crossing a pool boundary, then consume it.
static bool selftest_cache_only(fg_model * m, int nth) {
    const int d = (int)m->shape.embedding;
    const int il = (int)m->shape.layers;
    m->layers[il] = m->layers[il-1];
    m->mtp = new fg_mtp_model();
    auto & h = *m->mtp;
    h.hnorm = h.hc_head_norm = m->hc_head_norm;
    h.hc_head_down = m->hc_head_down;
    h.hc_head_up = m->hc_head_up;
    h.enorm = ggml_new_tensor_1d(m->ctx, GGML_TYPE_F32, d);
    h.enorm->data = m->hc_head_norm->data;
    h.eh_proj = ggml_new_tensor_2d(m->ctx, GGML_TYPE_F32, 2*d, d);
    std::vector<float> proj(2*d*d);
    for (int i = 0; i < 2*d*d; ++i) proj[i] = (i%37-18)*0.003f;
    h.eh_proj->data = proj.data();
    auto * a = fg_ctx_new(m, 512);
    auto * b = fg_ctx_new(m, 512);
    auto check = [&]() {
        int32_t vocab[128];
        for (int i = 0; i < 128; ++i) vocab[i] = i;
        if (fg_mtp_set_vocab(m, vocab, 128) || fg_mtp_ctx_init(a) || fg_mtp_ctx_init(b)) return false;
        const int32_t toks[] = {3, 11, 19, 91, 7, 2};
        std::vector<float> x(6*HC*d), y(HC*d), z(HC*d);
        for (size_t i = 0; i < x.size(); ++i) x[i] = (int(i%43)-21)*0.03f;
        int32_t u = -1, v = -1;
        if (fg_mtp_step(a,toks,x.data(),5,0,nth,0,nullptr,nullptr,nullptr) ||
            fg_mtp_step(b,toks,x.data(),5,0,nth,1,&v,nullptr,z.data())) return false;
        std::vector<uint8_t> left(fg_mtp_compact_bytes(a,5)), right(left.size());
        if (left.empty() || fg_mtp_save_compact(a,left.data(),5) ||
            fg_mtp_save_compact(b,right.data(),5) || left != right) return false;
        const auto * next = x.data()+5*HC*d;
        return !fg_mtp_step(a,toks+5,next,1,5,nth,1,&u,nullptr,y.data()) &&
               !fg_mtp_step(b,toks+5,next,1,5,nth,1,&v,nullptr,z.data()) &&
               u == v && !std::memcmp(y.data(),z.data(),y.size()*sizeof(float));
    };
    bool ok = check();
    fg_ctx_free(a);
    fg_ctx_free(b);
    fg_mtp_model_free(m);
    m->layers[il] = {};
    return ok;
}

// End-to-end verification of compact QSA indexer (ik_tail ring + pk_l, no 512 B/tok ik_l)
// and fg_ctx_release_prefill_scratch across:
//   1. Exact memory savings (state_bytes & compact_bytes) vs legacy full ik_l;
//   2. Multi-chunk prefill with non-multiple-of-4 boundary (131 + 19 + 1) vs legacy ik_l;
//   3. fg_ctx_release_prefill_scratch frees > 0 after prefill, 0 on second call, keeps dslot decode exact;
//   4. fg_ctx_save_compact + fg_ctx_load_compact at mid-pool (pos = 131, 131 % 4 == 3);
//   5. fg_ctx_save_recurrent + fg_ctx_restore_recurrent at mid-pool after advancing 40 tokens (> IK_RING=32);
//   6. fg_ctx_copy_state at mid-pool;
//   7. fg_verify_tree + fg_commit_tree + fg_rewind across a pool boundary (on ARM NEON 2-bank path).
int fg_selftest_compact_idx(int nth) {
    if (nth < 1) nth = 1;
    constexpr ModelShape S{64, 8, 4, 16, 4, 64, 16, 16, 262144};
    constexpr int64_t HC_DIM = HC * S.embedding;
    constexpr int64_t HC_LR_T = 32;
    constexpr int64_t VOC_TOK = 256;
    constexpr int64_t PLE_ROWS_TOT = 512;
    constexpr uint32_t N_CTX = 512;

    std::vector<std::vector<float>> f32_bufs;
    std::vector<ggml_fp16_t> out_w_f16;
    f32_bufs.reserve(256);

    auto make_model = [&](bool fast_ops, bool init_weights) -> fg_model * {
        auto * m = new fg_model();
        m->shape = S;
        m->test_fast_ops = fast_ops;
        m->ple_mult[0] = 1000003ULL; m->ple_mult[1] = 2000003ULL; m->ple_mult[2] = 3000017ULL;
        for (int i = 0; i < PLE_HEADS; ++i) {
            m->ple_off[i] = (uint32_t) (i * 32);
            m->ple_voc[i] = 32u;
        }
        m->ple_eos = 0;
        ggml_init_params ip = {(size_t) 512 * ggml_tensor_overhead(), nullptr, true};
        m->ctx = ggml_init(ip);

        uint64_t rng = 0x517cc1b727220a95ULL;
        auto next_f32 = [&](float scale) -> float {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            const int32_t v = (int32_t) ((rng >> 40) & 0xFFFF) - 32768;
            return ((float) v / 32768.0f) * scale;
        };
        size_t buf_idx = 0;
        auto make_f32 = [&](const std::string & name, int64_t n0, int64_t n1 = 1, int64_t n2 = 1,
                            float scale = 0.06f, float bias = 0.0f) -> ggml_tensor * {
            int nd = 1;
            int64_t ne[4] = {n0, n1, n2, 1};
            if (n2 > 1) nd = 3;
            else if (n1 > 1) nd = 2;
            ggml_tensor * t = ggml_new_tensor(m->ctx, GGML_TYPE_F32, nd, ne);
            ggml_set_name(t, name.c_str());
            if (init_weights) {
                f32_bufs.emplace_back((size_t) (n0 * n1 * n2));
                auto & buf = f32_bufs.back();
                for (size_t i = 0; i < buf.size(); ++i) buf[i] = bias + next_f32(scale);
            }
            t->data = f32_bufs[buf_idx++].data();
            m->by_name[name] = t;
            return t;
        };

        m->tok_embd = make_f32("token_embd.weight", S.embedding, VOC_TOK, 1, 0.25f, 0.0f);
        {
            if (init_weights) {
                out_w_f16.resize((size_t) S.embedding * (size_t) N_VOCAB);
                for (size_t i = 0; i < out_w_f16.size(); ++i) out_w_f16[i] = ggml_fp32_to_fp16(next_f32(0.08f));
            }
            ggml_tensor * ow = ggml_new_tensor_2d(m->ctx, GGML_TYPE_F16, S.embedding, N_VOCAB);
            ggml_set_name(ow, "output.weight");
            ow->data = out_w_f16.data();
            m->by_name["output.weight"] = ow;
            m->output = ow;
        }
        m->hc_head_norm = make_f32("output_hc_norm.weight", S.embedding, HC, 1, 0.1f, 1.0f);
        m->hc_head_down = make_f32("output_hc_down.weight", HC_DIM, HC_LR_T, 1, 0.06f);
        m->hc_head_up   = make_f32("output_hc_up.weight", HC_LR_T, HC_DIM, 1, 0.06f);
        m->per_layer_tok_embd = make_f32("per_layer_token_embd.weight", S.ple_width, PLE_ROWS_TOT, 1, 0.15f);

        for (int il = 0; il < S.layers; ++il) {
            Layer & L = m->layers[il];
            auto n = [&](const char * s) { return "blk." + std::to_string(il) + "." + s; };
            L.hc_attn_norm   = make_f32(n("hc_attn_norm.weight"), S.embedding, HC, 1, 0.1f, 1.0f);
            L.hc_attn_down   = make_f32(n("hc_attn_down.weight"), HC_DIM, HC_LR_T, 1, 0.06f);
            L.hc_attn_up     = make_f32(n("hc_attn_up.weight"), HC_LR_T, HC_DIM, 1, 0.06f);
            L.hc_attn_inject = make_f32(n("hc_attn_inject.weight"), HC_DIM, HC, 1, 0.06f);
            L.hc_ffn_norm    = make_f32(n("hc_ffn_norm.weight"), S.embedding, HC, 1, 0.1f, 1.0f);
            L.hc_ffn_down    = make_f32(n("hc_ffn_down.weight"), HC_DIM, HC_LR_T, 1, 0.06f);
            L.hc_ffn_up      = make_f32(n("hc_ffn_up.weight"), HC_LR_T, HC_DIM, 1, 0.06f);
            L.hc_ffn_inject  = make_f32(n("hc_ffn_inject.weight"), HC_DIM, HC, 1, 0.06f);
            if (is_recr(il)) {
                const int64_t cch = S.conv_channels();
                const int64_t vh_dim = SSM_D * S.value_heads;
                L.wqkv       = make_f32(n("attn_qkv.weight"), S.embedding, cch, 1, 0.04f);
                L.wqkv_gate  = make_f32(n("attn_gate.weight"), S.embedding, vh_dim, 1, 0.04f);
                L.ssm_conv1d = make_f32(n("ssm_conv1d.weight"), SSM_CONV, cch, 1, 0.15f);
                L.ssm_dt     = make_f32(n("ssm_dt.bias"), S.value_heads, 1, 1, 0.1f, -0.5f);
                L.ssm_a      = make_f32(n("ssm_a"), S.value_heads, 1, 1, 0.1f, -0.5f);
                L.ssm_beta   = make_f32(n("ssm_beta.weight"), S.embedding, S.value_heads, 1, 0.06f);
                L.ssm_alpha  = make_f32(n("ssm_alpha.weight"), S.embedding, S.value_heads, 1, 0.06f);
                L.ssm_norm   = make_f32(n("ssm_norm.weight"), SSM_D, 1, 1, 0.1f, 1.0f);
                L.ssm_out    = make_f32(n("ssm_out.weight"), vh_dim, S.embedding, 1, 0.03f);
            } else {
                L.wq           = make_f32(n("attn_q.weight"), S.embedding, HEAD_D * S.heads * 2, 1, 0.04f);
                L.wk           = make_f32(n("attn_k.weight"), S.embedding, HEAD_D * N_HEAD_KV, 1, 0.05f);
                L.wv           = make_f32(n("attn_v.weight"), S.embedding, HEAD_D * N_HEAD_KV, 1, 0.05f);
                L.wo           = make_f32(n("attn_output.weight"), HEAD_D * S.heads, S.embedding, 1, 0.03f);
                L.attn_q_norm  = make_f32(n("attn_q_norm.weight"), HEAD_D, 1, 1, 0.1f, 1.0f);
                L.attn_k_norm  = make_f32(n("attn_k_norm.weight"), HEAD_D, 1, 1, 0.1f, 1.0f);
                L.index_q_proj = make_f32(n("indexer.q_proj.weight"), S.embedding, IDX_D * IDX_H, 1, 0.05f);
                L.index_k_proj = make_f32(n("indexer.k_proj.weight"), S.embedding, IDX_D, 1, 0.05f);
                L.index_q_norm = make_f32(n("indexer.q_norm.weight"), IDX_D, 1, 1, 0.1f, 1.0f);
                L.index_k_norm = make_f32(n("indexer.k_norm.weight"), IDX_D, 1, 1, 0.1f, 1.0f);
            }
            if (il == PLE_LAYER) {
                L.ple_key        = make_f32(n("ple_key.weight"), S.ple_width * PLE_HEADS, HC_DIM, 1, 0.05f);
                L.ple_value      = make_f32(n("ple_value.weight"), S.ple_width * PLE_HEADS, S.embedding, 1, 0.05f);
                L.ple_norm_key   = make_f32(n("ple_norm_key.weight"), S.embedding, HC, 1, 0.1f, 1.0f);
                L.ple_norm_query = make_f32(n("ple_norm_query.weight"), S.embedding, HC, 1, 0.1f, 1.0f);
                L.ple_norm_conv  = make_f32(n("ple_norm_conv.weight"), S.embedding, HC, 1, 0.1f, 1.0f);
                L.ple_conv1d     = make_f32(n("ple_conv1d.weight"), PLE_KERN, HC_DIM, 1, 0.15f);
            }
            L.ffn_gate_inp       = make_f32(n("ffn_gate_inp.weight"), S.embedding, S.experts, 1, 0.08f);
            L.ffn_gate_exps      = make_f32(n("ffn_gate_exps.weight"), S.embedding, S.expert_width, S.experts, 0.05f);
            L.ffn_up_exps        = make_f32(n("ffn_up_exps.weight"), S.embedding, S.expert_width, S.experts, 0.05f);
            L.ffn_down_exps      = make_f32(n("ffn_down_exps.weight"), S.expert_width, S.embedding, S.experts, 0.05f);
            L.ffn_gate_inp_shexp = make_f32(n("ffn_gate_inp_shexp.weight"), S.embedding, 1, 1, 0.06f);
            L.ffn_gate_shexp     = make_f32(n("ffn_gate_shexp.weight"), S.embedding, S.expert_width, 1, 0.05f);
            L.ffn_up_shexp       = make_f32(n("ffn_up_shexp.weight"), S.embedding, S.expert_width, 1, 0.05f);
            L.ffn_down_shexp     = make_f32(n("ffn_down_shexp.weight"), S.expert_width, S.embedding, 1, 0.05f);
        }
        return m;
    };

    fg_model * m_compact = make_model(true, true);
    fg_model * m_legacy  = make_model(false, false);

    // Let greedy winners anywhere in the vocabulary feed back as input.
    auto * original = m_compact->tok_embd;
    auto * full = ggml_new_tensor_2d(m_compact->ctx, GGML_TYPE_F32, S.embedding, N_VOCAB);
    std::vector<float> embeddings(S.embedding * N_VOCAB);
    for (int i = 0; i < N_VOCAB; ++i)
        std::memcpy(embeddings.data() + i * S.embedding,
                    (const float *) original->data + (i % VOC_TOK) * S.embedding, original->nb[1]);
    full->data = embeddings.data();
    m_compact->tok_embd = full;
    const int old_cache = g_mtp_verify_cache;
    g_mtp_verify_cache = 1;
    const bool tail_ok = selftest_mtp_tail(m_compact, nth);
    g_mtp_verify_cache = old_cache;
    m_compact->tok_embd = original;
    std::vector<float>().swap(embeddings);
    if (!tail_ok) std::fprintf(stderr, "fg_selftest_compact_idx FAIL adaptive MTP tail\n");

    fg_ctx * ctx_c = fg_ctx_new(m_compact, N_CTX);
    fg_ctx * ctx_l = fg_ctx_new(m_legacy, N_CTX);
    fg_options opts{};
    opts.rs_view = 1;
    opts.fuse = 0;
    fg_ctx_set_options(ctx_c, &opts);
    fg_ctx_set_options(ctx_l, &opts);

    bool ok = selftest_cache_only(m_compact, nth) && tail_ok;
    // 1. Check compact indexer eliminates ik_l and cuts state_bytes + compact_bytes.
    if (ctx_c->ik_l[3] != nullptr || ctx_c->ik_tail[3] == nullptr || ctx_c->pk_l[3] == nullptr || ctx_c->pk_sbuf != nullptr) {
        std::fprintf(stderr, "fg_selftest_compact_idx FAIL layout pointers\n");
        ok = false;
    }
    const size_t sb_c = fg_ctx_state_bytes(ctx_c);
    const size_t sb_l = fg_ctx_state_bytes(ctx_l);
    const size_t cb_c = fg_ctx_compact_bytes(ctx_c, 256);
    const size_t cb_l = fg_ctx_compact_bytes(ctx_l, 256);
    if (!(sb_c < sb_l && cb_c < cb_l)) {
        std::fprintf(stderr, "fg_selftest_compact_idx FAIL size reduction sb=(%zu vs %zu) cb=(%zu vs %zu)\n",
                     sb_c, sb_l, cb_c, cb_l);
        ok = false;
    }

    std::vector<int32_t> toks(200);
    for (int i = 0; i < 200; ++i) toks[i] = (int32_t) ((i * 37 + 11) % VOC_TOK);
    std::vector<float> lc(N_VOCAB), ll(N_VOCAB), ltmp(N_VOCAB);

    // 2. Chunk 1: p0=0, nt=131 (131 % 4 == 3 -> leaves 3-token incomplete pool tail in ik_tail!).
    if (fg_decode(ctx_c, toks.data(), 131, nth, lc.data(), nullptr) != 0 ||
        fg_decode(ctx_l, toks.data(), 131, nth, ll.data(), nullptr) != 0) {
        std::fprintf(stderr, "fg_selftest_compact_idx FAIL chunk1 decode\n");
        ok = false;
    }

    // 3. Win 1: release_prefill_scratch must free > 0 after prefill and 0 on repeat call.
    const size_t freed1 = fg_ctx_release_prefill_scratch(ctx_c);
    const size_t freed2 = fg_ctx_release_prefill_scratch(ctx_c);
    if (freed1 == 0 || freed2 != 0) {
        std::fprintf(stderr, "fg_selftest_compact_idx FAIL release_prefill_scratch freed=(%zu, %zu)\n", freed1, freed2);
        ok = false;
    }

    // Save compact, recurrent, and copy_state snapshots right at mid-pool pos=131!
    std::vector<uint8_t> snap_compact(fg_ctx_compact_bytes(ctx_c, 131));
    fg_ctx_save_compact(ctx_c, snap_compact.data());
    std::vector<uint8_t> snap_rec(fg_ctx_recurrent_bytes(ctx_c));
    fg_ctx_save_recurrent(ctx_c, snap_rec.data());
    fg_ctx * ctx_copy = fg_ctx_new(m_compact, N_CTX);
    fg_ctx_set_options(ctx_copy, &opts);
    if (fg_ctx_copy_state(ctx_copy, ctx_c) != 0) {
        std::fprintf(stderr, "fg_selftest_compact_idx FAIL copy_state\n");
        ok = false;
    }

    // Advance ctx_c by 19 + 1 tokens (131 -> 150 -> 151) and ctx_l by the same tokens.
    if (fg_decode(ctx_c, toks.data() + 131, 19, nth, lc.data(), nullptr) != 0 ||
        fg_decode(ctx_l, toks.data() + 131, 19, nth, ll.data(), nullptr) != 0 ||
        fg_decode(ctx_c, toks.data() + 150, 1, nth, lc.data(), nullptr) != 0 ||
        fg_decode(ctx_l, toks.data() + 150, 1, nth, ll.data(), nullptr) != 0) {
        std::fprintf(stderr, "fg_selftest_compact_idx FAIL chunk2+decode\n");
        ok = false;
    }
    // Check Layer 3 pk_l (first attention layer, identical inputs!) matches legacy ik_l pooled keys!
    {
        const uint32_t n_pool = 151 / KPOOL;
        const size_t off_pool = ggml_row_size(GGML_TYPE_F16, IDX_D);
        double max_dp = 0.0;
        for (uint32_t ip = 0; ip < n_pool; ++ip) {
            const auto * pc = (const ggml_fp16_t *) ((const char *) ctx_c->pk_l[3]->data + (size_t) ip * ctx_c->pk_l[3]->nb[1]);
            const auto * pl = (const ggml_fp16_t *) ((const char *) ctx_l->ik_l[3]->data + (size_t) (ip * KPOOL + KPOOL - 1) * ctx_l->ik_l[3]->nb[1] + off_pool);
            for (int64_t d = 0; d < IDX_D; ++d) {
                const double diff = std::fabs((double) ggml_fp16_to_fp32(pc[d]) - (double) ggml_fp16_to_fp32(pl[d]));
                if (diff > max_dp) max_dp = diff;
            }
        }
        if (!(max_dp <= 1e-3)) {
            std::fprintf(stderr, "fg_selftest_compact_idx FAIL L3 pk_l vs legacy ik_l max_dp=%.3e\n", max_dp);
            ok = false;
        }
    }

    // 2b. Bitwise parity of fg_qsa_k_write_and_pool_op + fg_qsa_pool_write_op:
    // compact ring (ik_tail + pk_l) vs legacy (ik_l + pk_l) on identical k_raw across 131 + 19 tokens.
    {
        const size_t qmem = 16u << 20;
        std::vector<uint8_t> qbuf(qmem);
        ggml_init_params qip = {qmem, qbuf.data(), false};
        ggml_context * qc = ggml_init(qip);
        uint64_t qr = 0x243f6a8885a308d3ULL;
        auto qf = [&]() -> float {
            qr = qr * 6364136223846793005ULL + 1442695040888963407ULL;
            return ((float) ((int32_t) ((qr >> 40) & 0xFFFF) - 32768) / 32768.0f) * 1.5f;
        };
        ggml_tensor * ik_leg  = ggml_new_tensor_2d(qc, GGML_TYPE_F16, 2 * IDX_D, N_CTX);
        ggml_tensor * pk_leg  = ggml_new_tensor_2d(qc, GGML_TYPE_F16, IDX_D, (int64_t) (N_CTX / KPOOL) + 1);
        ggml_tensor * ik_ring = ggml_new_tensor_2d(qc, GGML_TYPE_F16, IDX_D, IK_RING);
        ggml_tensor * pk_ring = ggml_new_tensor_2d(qc, GGML_TYPE_F16, IDX_D, (int64_t) (N_CTX / KPOOL) + 1);
        std::memset(ik_leg->data, 0, ggml_nbytes(ik_leg));
        std::memset(pk_leg->data, 0, ggml_nbytes(pk_leg));
        std::memset(ik_ring->data, 0, ggml_nbytes(ik_ring));
        std::memset(pk_ring->data, 0, ggml_nbytes(pk_ring));
        ggml_tensor * knorm = ggml_new_tensor_1d(qc, GGML_TYPE_F32, IDX_D);
        for (int64_t d = 0; d < IDX_D; ++d) ((float *) knorm->data)[d] = 1.0f + qf() * 0.1f;

        const int chunks[2] = {131, 19};
        uint32_t pcur = 0;
        for (int nt_c : chunks) {
            const uint32_t p_end = pcur + (uint32_t) nt_c;
            std::vector<uint32_t> nps;
            for (uint32_t p = pcur; p < p_end; ++p) {
                const uint32_t k = p / KPOOL;
                if (k < p_end / KPOOL && (nps.empty() || nps.back() != k)) nps.push_back(k);
            }
            const int64_t ng = (int64_t) nps.size();
            ggml_tensor * kraw = ggml_new_tensor_2d(qc, GGML_TYPE_F32, IDX_D, nt_c);
            for (int64_t i = 0; i < IDX_D * nt_c; ++i) ((float *) kraw->data)[i] = qf();
            ggml_tensor * idxs = ggml_new_tensor_1d(qc, GGML_TYPE_I64, nt_c);
            for (int i = 0; i < nt_c; ++i) ((int64_t *) idxs->data)[i] = (int64_t) (pcur + (uint32_t) i);
            ggml_tensor * pflat = ggml_new_tensor_1d(qc, GGML_TYPE_I32, KPOOL * ng);
            ggml_tensor * nrep  = ggml_new_tensor_1d(qc, GGML_TYPE_I64, ng);
            for (int64_t g = 0; g < ng; ++g) {
                const uint32_t j = nps[(size_t) g] * KPOOL;
                for (uint32_t k = 0; k < KPOOL; ++k) ((int32_t *) pflat->data)[g * KPOOL + k] = (int32_t) (j + k);
                ((int64_t *) nrep->data)[g] = (int64_t) (j + KPOOL - 1);
            }
            FuseBarrier b_leg, b_ring;
            ggml_tensor * a_leg[5] = {kraw, ik_leg, idxs, pflat, knorm};
            ggml_tensor * out_leg = ggml_custom_4d(qc, GGML_TYPE_F32, IDX_D, ng, 1, 1, a_leg, 5,
                                                   fg_qsa_k_write_and_pool_op, GGML_N_TASKS_MAX, &b_leg);
            ggml_tensor * pooled_st = ggml_view_2d(qc, ik_leg, IDX_D, N_CTX, ik_leg->nb[1], ggml_row_size(GGML_TYPE_F16, IDX_D));
            ggml_tensor * pw_leg_a[4] = {pooled_st, out_leg, nrep, pk_leg};
            ggml_tensor * pw_leg = ggml_custom_4d(qc, GGML_TYPE_F32, 1, 1, 1, 1, pw_leg_a, 4,
                                                  fg_qsa_pool_write_op, GGML_N_TASKS_MAX, nullptr);

            ggml_tensor * a_ring[5] = {kraw, ik_ring, idxs, pflat, knorm};
            ggml_tensor * out_ring = ggml_custom_4d(qc, GGML_TYPE_F32, IDX_D, ng, 1, 1, a_ring, 5,
                                                    fg_qsa_k_write_and_pool_op, GGML_N_TASKS_MAX, &b_ring);
            ggml_tensor * pw_ring_a[3] = {pk_ring, out_ring, nrep};
            ggml_tensor * pw_ring = ggml_custom_4d(qc, GGML_TYPE_F32, 1, 1, 1, 1, pw_ring_a, 3,
                                                   fg_qsa_pool_write_op, GGML_N_TASKS_MAX, nullptr);

            ggml_cgraph * qgf = ggml_new_graph(qc);
            ggml_build_forward_expand(qgf, pw_leg);
            ggml_build_forward_expand(qgf, pw_ring);
            ggml_graph_compute_with_ctx(qc, qgf, nth);
            if (std::memcmp(out_leg->data, out_ring->data, ggml_nbytes(out_leg)) != 0) {
                std::fprintf(stderr, "fg_selftest_compact_idx FAIL bitwise qsa_k_pool pcur=%u\n", pcur);
                ok = false;
            }
            pcur = p_end;
        }
        const size_t pk_bytes = (size_t) (pcur / KPOOL) * pk_leg->nb[1];
        if (std::memcmp(pk_leg->data, pk_ring->data, pk_bytes) != 0) {
            std::fprintf(stderr, "fg_selftest_compact_idx FAIL bitwise pk_l\n");
            ok = false;
        }
        ggml_free(qc);
    }

    auto check_exact_pk_and_logits = [&](const char * tag, fg_ctx * other, const std::vector<float> & other_l) {
        double dl = 0.0;
        for (size_t i = 0; i < (size_t) N_VOCAB; ++i) {
            const double d = std::fabs((double) lc[i] - (double) other_l[i]);
            if (d > dl) dl = d;
        }
        bool pk_same = true;
        for (int il : {3, 7}) {
            const size_t nbytes = (size_t) (151 / KPOOL) * ctx_c->pk_l[il]->nb[1];
            if (std::memcmp(ctx_c->pk_l[il]->data, other->pk_l[il]->data, nbytes) != 0) pk_same = false;
        }
        if (!(dl <= 1e-5 && pk_same)) {
            std::fprintf(stderr, "fg_selftest_compact_idx FAIL %s dl=%.3e pk_same=%d\n", tag, dl, (int) pk_same);
            ok = false;
        }
    };

    // 4. Mid-pool save_compact + load_compact into fresh ctx -> decode 19 + 1 -> exact match!
    {
        fg_ctx * ctx_load = fg_ctx_new(m_compact, N_CTX);
        fg_ctx_set_options(ctx_load, &opts);
        if (fg_ctx_load_compact(ctx_load, snap_compact.data(), 131) != 0) {
            std::fprintf(stderr, "fg_selftest_compact_idx FAIL load_compact\n");
            ok = false;
        }
        fg_ctx_set_tokens(ctx_load, toks.data(), 131);
        if (fg_decode(ctx_load, toks.data() + 131, 19, nth, ltmp.data(), nullptr) != 0 ||
            fg_decode(ctx_load, toks.data() + 150, 1, nth, ltmp.data(), nullptr) != 0) {
            std::fprintf(stderr, "fg_selftest_compact_idx FAIL loaded decode\n");
            ok = false;
        }
        check_exact_pk_and_logits("save_load_compact_midpool", ctx_load, ltmp);
        fg_ctx_free(ctx_load);
    }

    // 5. Mid-pool copy_state -> decode 19 + 1 -> exact match!
    {
        if (fg_decode(ctx_copy, toks.data() + 131, 19, nth, ltmp.data(), nullptr) != 0 ||
            fg_decode(ctx_copy, toks.data() + 150, 1, nth, ltmp.data(), nullptr) != 0) {
            std::fprintf(stderr, "fg_selftest_compact_idx FAIL copy decode\n");
            ok = false;
        }
        check_exact_pk_and_logits("copy_state_midpool", ctx_copy, ltmp);
    }

    // 6. Mid-pool restore_recurrent AFTER advancing 40 tokens (> IK_RING = 32!) -> decode 19 + 1 -> exact match!
    {
        // ctx_copy is at pos=151; push 20 more tokens (total +40 past 131, wrapping IK_RING=32!)
        if (fg_decode(ctx_copy, toks.data() + 151, 20, nth, ltmp.data(), nullptr) != 0 ||
            fg_ctx_restore_recurrent(ctx_copy, snap_rec.data(), 131) != 0 ||
            fg_decode(ctx_copy, toks.data() + 131, 19, nth, ltmp.data(), nullptr) != 0 ||
            fg_decode(ctx_copy, toks.data() + 150, 1, nth, ltmp.data(), nullptr) != 0) {
            std::fprintf(stderr, "fg_selftest_compact_idx FAIL restore_recurrent_wrap\n");
            ok = false;
        }
        check_exact_pk_and_logits("restore_recurrent_past_ik_ring", ctx_copy, ltmp);
    }

#if defined(__ARM_NEON)
    // 7. Tree verify + commit_tree + rewind across a pool boundary (p0 = 130 -> 130, 131, 132 -> rewind to 132).
    {
        const int prev_vcache = g_mtp_verify_cache;
        g_mtp_verify_cache = 1;
        fg_options opts_tree = opts;
        opts_tree.fuse = FG_FUSE_GDN;
        fg_ctx * ctx_tree = fg_ctx_new(m_compact, N_CTX);
        fg_ctx * ctx_seq  = fg_ctx_new(m_compact, N_CTX);
        fg_ctx_set_options(ctx_tree, &opts_tree);
        fg_ctx_set_options(ctx_seq, &opts_tree);
        if (fg_decode(ctx_tree, toks.data(), 130, nth, ltmp.data(), nullptr) != 0 ||
            fg_decode(ctx_seq, toks.data(), 130, nth, ltmp.data(), nullptr) != 0) {
            std::fprintf(stderr, "fg_selftest_compact_idx FAIL tree prefix\n");
            ok = false;
        }
        // 5-node tree: 0 -> {1, 2}, 1 -> 3, 2 -> 4; commit branch [0, 2, 4] (non-identity compaction!),
        // then rewind to keep=2 (positions 130, 131 -> completes pool 32!), then decode 3 more tokens!
        const int32_t t_toks[5]    = {17, 23, 41, 59, 73};
        const int32_t t_parents[5] = {-1, 0, 0, 1, 2};
        const int32_t t_path[3]    = {0, 2, 4};
        std::vector<float> t_logits(5 * (size_t) N_VOCAB);
        std::vector<float> t_h(5 * (size_t) HC_DIM);
        if (fg_verify_tree(ctx_tree, t_toks, t_parents, 5, nth, t_logits.data(), t_h.data()) != 0 ||
            fg_commit_tree(ctx_tree, t_path, 3) != 0 ||
            fg_rewind(ctx_tree, 2) != 0) {
            std::fprintf(stderr, "fg_selftest_compact_idx FAIL tree verify/commit/rewind\n");
            ok = false;
        }
        // Verify the compact legal-score ABI on exactly the same causal prefix.
        fg_ctx * restricted = fg_ctx_new(m_compact, N_CTX);
        fg_ctx_set_options(restricted, &opts_tree);
        const uint32_t ids[] = {0, 17, N_VOCAB - 1};
        float scores[12] = {};
        if (fg_ctx_copy_state(restricted, ctx_seq) != 0) ok = false;
        for (int i = 0; i < 5; ++i) fg_head_rows(restricted, i, ids, i == 1 ? 0 : 3);
        if (fg_verify_legal(restricted, t_toks, t_parents, 5, nth, scores, 12) != 0 ||
            fg_commit_tree(restricted, t_path, 3) != 0) ok = false;
        size_t at = 0;
        for (int i = 0; i < 5; ++i) {
            for (auto id : restricted->head_rows[i]) {
                if (std::memcmp(scores + at++, &t_logits[(size_t)i * N_VOCAB + id], sizeof(float))) ok = false;
            }
        }
        fg_ctx_free(restricted);
        const int32_t tail_toks[3] = {88, 91, 97};
        std::vector<float> lt_out(N_VOCAB), ls_out(N_VOCAB);
        // Reference sequential path: 130 -> 17, 41 (keep=2 of [0,2,4]) -> 88, 91, 97.
        const int32_t seq_toks[5] = {17, 41, 88, 91, 97};
        for (int i = 0; i < 3; ++i) {
            if (fg_decode(ctx_tree, &tail_toks[i], 1, nth, lt_out.data(), nullptr) != 0) ok = false;
        }
        for (int i = 0; i < 5; ++i) {
            if (fg_decode(ctx_seq, &seq_toks[i], 1, nth, ls_out.data(), nullptr) != 0) ok = false;
        }
        double dl = 0.0;
        for (size_t i = 0; i < (size_t) N_VOCAB; ++i) {
            const double d = std::fabs((double) lt_out[i] - (double) ls_out[i]);
            if (d > dl) dl = d;
        }
        bool pk_ok = true;
        for (int il : {3, 7}) {
            const uint32_t np = 135 / KPOOL;
            const auto * p1 = (const ggml_fp16_t *) ctx_tree->pk_l[il]->data;
            const auto * p2 = (const ggml_fp16_t *) ctx_seq->pk_l[il]->data;
            for (size_t i = 0; i < (size_t) np * IDX_D; ++i) {
                if (std::fabs((double) ggml_fp16_to_fp32(p1[i]) - (double) ggml_fp16_to_fp32(p2[i])) > 1e-3) {
                    pk_ok = false;
                }
            }
        }
        if (!(dl < 1e-3 && pk_ok)) {
            std::fprintf(stderr, "fg_selftest_compact_idx FAIL tree_commit_rewind dl=%.3e pk_ok=%d\n", dl, (int) pk_ok);
            ok = false;
        }
        // 8. v0.5.4 T=12 and T=16 end-to-end linear verify + tree verify + commit_tree + single-owner DecCache::meta
        //    reclamation check against sequential T=1 fg_decode!
        {
            auto count_live_verify_meta = [](const fg_ctx * c) {
                int live = 0;
                for (int i = 1; i < 2 * FG_GRAPH_SLOTS; ++i) {
                    if (!c->dcs[i].meta.empty()) ++live;
                }
                return live;
            };
            // T=12 linear verify -> commit(9) + verify_galloc_owner single-meta invariant
            const int32_t lin12[12] = {11, 22, 33, 44, 55, 66, 77, 88, 99, 110, 121, 132};
            std::vector<float> l12_all(12 * (size_t) N_VOCAB);
            std::vector<float> h12_all(12 * (size_t) HC_DIM);
            if (fg_verify(ctx_tree, lin12, 12, nth, l12_all.data(), h12_all.data()) != 0 ||
                fg_commit(ctx_tree, 9) != 0) {
                std::fprintf(stderr, "fg_selftest_compact_idx FAIL T=12 linear verify/commit\n");
                ok = false;
            }
            if (count_live_verify_meta(ctx_tree) != 1) {
                std::fprintf(stderr, "fg_selftest_compact_idx FAIL live_verify_meta=%d after T=12\n",
                             count_live_verify_meta(ctx_tree));
                ok = false;
            }
            double dl12 = 0.0;
            for (int i = 0; i < 9; ++i) {
                if (fg_decode(ctx_seq, &lin12[i], 1, nth, ls_out.data(), nullptr) != 0) ok = false;
                const float * got = l12_all.data() + (size_t) i * N_VOCAB;
                for (size_t j = 0; j < (size_t) N_VOCAB; ++j) {
                    const double d = std::fabs((double) got[j] - (double) ls_out[j]);
                    if (d > dl12) dl12 = d;
                }
            }
            if (!(dl12 < 1e-3)) {
                std::fprintf(stderr, "fg_selftest_compact_idx FAIL T=12 linear logits dl=%.3e\n", dl12);
                ok = false;
            }

            // T=16 branching tree verify -> commit_tree on non-linear deep path [0, 2, 5, 11, 15] -> decode 2 follow tokens!
            // Tree (16 nodes): 0->{1,2}, 1->{3,4}, 2->{5,6}, 3->{7,8}, 4->{9,10}, 5->{11,12}, 6->{13}, 7->{14}, 11->{15}
            const int32_t t16_toks[16]    = {5, 13, 29, 37, 43, 53, 61, 71, 79, 83, 89, 101, 107, 113, 127, 137};
            const int32_t t16_parents[16] = {-1, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7, 11};
            const int32_t t16_path[5]     = {0, 2, 5, 11, 15};
            std::vector<float> l16_all(16 * (size_t) N_VOCAB);
            std::vector<float> h16_all(16 * (size_t) HC_DIM);
            if (fg_verify_tree(ctx_tree, t16_toks, t16_parents, 16, nth, l16_all.data(), h16_all.data()) != 0 ||
                fg_commit_tree(ctx_tree, t16_path, 5) != 0) {
                std::fprintf(stderr, "fg_selftest_compact_idx FAIL T=16 tree verify/commit\n");
                ok = false;
            }
            // Switching verify width 5 -> 12 -> 16 must reclaim previous owners so live_verify_meta stays == 1!
            if (count_live_verify_meta(ctx_tree) != 1) {
                std::fprintf(stderr, "fg_selftest_compact_idx FAIL live_verify_meta=%d after T=16\n",
                             count_live_verify_meta(ctx_tree));
                ok = false;
            }
            double dl16 = 0.0;
            for (int r = 0; r < 5; ++r) {
                const int node = t16_path[r];
                if (fg_decode(ctx_seq, &t16_toks[node], 1, nth, ls_out.data(), nullptr) != 0) ok = false;
                const float * got = l16_all.data() + (size_t) node * N_VOCAB;
                for (size_t j = 0; j < (size_t) N_VOCAB; ++j) {
                    const double d = std::fabs((double) got[j] - (double) ls_out[j]);
                    if (d > dl16) dl16 = d;
                }
            }
            // Also verify post-commit_tree follow-up decode parity (proves GDN, conv1d, PLE, and compacted QSA KV are exact!)
            const int32_t follow16[2] = {149, 157};
            for (int i = 0; i < 2; ++i) {
                if (fg_decode(ctx_tree, &follow16[i], 1, nth, lt_out.data(), nullptr) != 0 ||
                    fg_decode(ctx_seq, &follow16[i], 1, nth, ls_out.data(), nullptr) != 0) {
                    ok = false;
                }
            }
            double dl16_post = 0.0;
            for (size_t j = 0; j < (size_t) N_VOCAB; ++j) {
                const double d = std::fabs((double) lt_out[j] - (double) ls_out[j]);
                if (d > dl16_post) dl16_post = d;
            }
            if (!(dl16 < 1e-3 && dl16_post < 1e-3)) {
                std::fprintf(stderr, "fg_selftest_compact_idx FAIL T=16 tree dl16=%.3e dl16_post=%.3e\n", dl16, dl16_post);
                ok = false;
            }

            // Burst-24 (`T = 25`) linear verify -> commit(21) -> follow-up decode parity against T=1!
            // Exercises `FG_GRAPH_SLOTS = 25`, 32-bit `u_mask` (bits 16..24), 16-lane `acc03/acc47`
            // sub-tiling, `IK_RING = 32` (`3 + 25 = 28 <= 32`), and `fg_ctx_drop_layer == shape.layers`.
            const int32_t lin25[25] = {
                7, 17, 23, 31, 41, 47, 59, 67, 73, 83, 97, 103, 109,
                127, 131, 139, 151, 163, 173, 181, 191, 197, 211, 223, 229
            };
            std::vector<float> l25_all(25 * (size_t) N_VOCAB);
            std::vector<float> h25_all(25 * (size_t) HC_DIM);
            if (fg_verify(ctx_tree, lin25, 25, nth, l25_all.data(), h25_all.data()) != 0 ||
                fg_ctx_drop_layer(ctx_tree) != (int) ctx_tree->m->shape.layers ||
                fg_commit(ctx_tree, 21) != 0) {
                std::fprintf(stderr, "fg_selftest_compact_idx FAIL T=25 Burst-24 verify/commit drop_layer=%d\n",
                             fg_ctx_drop_layer(ctx_tree));
                ok = false;
            }
            if (count_live_verify_meta(ctx_tree) != 1) {
                std::fprintf(stderr, "fg_selftest_compact_idx FAIL live_verify_meta=%d after T=25\n",
                             count_live_verify_meta(ctx_tree));
                ok = false;
            }
            double dl25 = 0.0;
            for (int i = 0; i < 21; ++i) {
                if (fg_decode(ctx_seq, &lin25[i], 1, nth, ls_out.data(), nullptr) != 0) ok = false;
                const float * got = l25_all.data() + (size_t) i * N_VOCAB;
                for (size_t j = 0; j < (size_t) N_VOCAB; ++j) {
                    const double d = std::fabs((double) got[j] - (double) ls_out[j]);
                    if (d > dl25) dl25 = d;
                }
            }
            const int32_t follow25 = 233;
            if (fg_decode(ctx_tree, &follow25, 1, nth, lt_out.data(), nullptr) != 0 ||
                fg_decode(ctx_seq, &follow25, 1, nth, ls_out.data(), nullptr) != 0) {
                ok = false;
            }
            double dl25_post = 0.0;
            for (size_t j = 0; j < (size_t) N_VOCAB; ++j) {
                const double d = std::fabs((double) lt_out[j] - (double) ls_out[j]);
                if (d > dl25_post) dl25_post = d;
            }
            if (!(dl25 < 1e-3 && dl25_post < 1e-3)) {
                std::fprintf(stderr, "fg_selftest_compact_idx FAIL T=25 Burst-24 dl25=%.3e dl25_post=%.3e\n", dl25, dl25_post);
                ok = false;
            }
        }
        fg_ctx_free(ctx_tree);
        fg_ctx_free(ctx_seq);
        g_mtp_verify_cache = prev_vcache;
    }
#endif

    fg_ctx_free(ctx_copy);
    fg_ctx_free(ctx_c);
    fg_ctx_free(ctx_l);
    fg_model_free(m_compact);
    fg_model_free(m_legacy);
    return ok ? 0 : 1;
}

// End-to-end 0-ULP bit-exact parity test comparing RAM-resident QSA KV vs NVMe-paged QSA KV
// (with a tiny 2-page RAM cache passed from Rust forcing >90% NVMe evictions & misses) across:
//   1. Prefill chunk 1 (131 tokens: mid-pool & mid-page boundary);
//   2. Compact checkpoint save & byte-for-byte compatibility vs RAM checkpoint;
//   3. Prefill chunk 2 (37 tokens -> 168) + 12 single-token decodes (-> 180);
//   4. Rewind/truncate via `fg_ctx_restore_recurrent` to pos=131 + alternate continuation (25 tokens);
//   5. Checkpoint restore via `fg_ctx_load_compact` into both a fresh paged context and a fresh RAM context;
//   6. `fg_ctx_copy_state` from paged -> RAM.
int fg_selftest_qsa_nvme_pager(
    int nth,
    const fg_kv_pager_ops * pager_ops,
    const fg_kv_pager_ops * pager_ops_load,
    int kv_v_q4, bool (*check_save_failure)(fg_ctx *)
) {
    if (nth < 1) nth = 1;
    if (!pager_ops || !pager_ops_load) return 1;
    constexpr ModelShape S{64, 8, 4, 16, 4, 64, 16, 16, 262144};
    constexpr int64_t HC_DIM = HC * S.embedding;
    constexpr int64_t HC_LR_T = 32;
    constexpr int64_t VOC_TOK = 256;
    constexpr int64_t PLE_ROWS_TOT = 512;
    constexpr uint32_t N_CTX = 512;

    std::vector<std::vector<float>> f32_bufs;
    std::vector<ggml_fp16_t> out_w_f16;
    f32_bufs.reserve(256);

    auto * m = new fg_model();
    m->shape = S;
    m->test_fast_ops = true;
    m->ple_mult[0] = 1000003ULL; m->ple_mult[1] = 2000003ULL; m->ple_mult[2] = 3000017ULL;
    for (int i = 0; i < PLE_HEADS; ++i) {
        m->ple_off[i] = (uint32_t) (i * 32);
        m->ple_voc[i] = 32u;
    }
    m->ple_eos = 0;
    ggml_init_params ip = {(size_t) 512 * ggml_tensor_overhead(), nullptr, true};
    m->ctx = ggml_init(ip);

    uint64_t rng = 0x736f6d6570736575ULL;
    auto next_f32 = [&](float scale) -> float {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        const int32_t v = (int32_t) ((rng >> 40) & 0xFFFF) - 32768;
        return ((float) v / 32768.0f) * scale;
    };
    auto make_f32 = [&](const std::string & name, int64_t n0, int64_t n1 = 1, int64_t n2 = 1,
                        float scale = 0.06f, float bias = 0.0f) -> ggml_tensor * {
        int nd = 1;
        int64_t ne[4] = {n0, n1, n2, 1};
        if (n2 > 1) nd = 3;
        else if (n1 > 1) nd = 2;
        ggml_tensor * t = ggml_new_tensor(m->ctx, GGML_TYPE_F32, nd, ne);
        ggml_set_name(t, name.c_str());
        f32_bufs.emplace_back((size_t) (n0 * n1 * n2));
        auto & buf = f32_bufs.back();
        for (size_t i = 0; i < buf.size(); ++i) buf[i] = bias + next_f32(scale);
        t->data = buf.data();
        m->by_name[name] = t;
        return t;
    };

    m->tok_embd = make_f32("token_embd.weight", S.embedding, VOC_TOK, 1, 0.25f, 0.0f);
    {
        out_w_f16.resize((size_t) S.embedding * (size_t) N_VOCAB);
        for (size_t i = 0; i < out_w_f16.size(); ++i) out_w_f16[i] = ggml_fp32_to_fp16(next_f32(0.08f));
        ggml_tensor * ow = ggml_new_tensor_2d(m->ctx, GGML_TYPE_F16, S.embedding, N_VOCAB);
        ggml_set_name(ow, "output.weight");
        ow->data = out_w_f16.data();
        m->by_name["output.weight"] = ow;
        m->output = ow;
    }
    m->hc_head_norm = make_f32("output_hc_norm.weight", S.embedding, HC, 1, 0.1f, 1.0f);
    m->hc_head_down = make_f32("output_hc_down.weight", HC_DIM, HC_LR_T, 1, 0.06f);
    m->hc_head_up   = make_f32("output_hc_up.weight", HC_LR_T, HC_DIM, 1, 0.06f);
    m->per_layer_tok_embd = make_f32("per_layer_token_embd.weight", S.ple_width, PLE_ROWS_TOT, 1, 0.15f);

    for (int il = 0; il < S.layers; ++il) {
        Layer & L = m->layers[il];
        auto n = [&](const char * s) { return "blk." + std::to_string(il) + "." + s; };
        L.hc_attn_norm   = make_f32(n("hc_attn_norm.weight"), S.embedding, HC, 1, 0.1f, 1.0f);
        L.hc_attn_down   = make_f32(n("hc_attn_down.weight"), HC_DIM, HC_LR_T, 1, 0.06f);
        L.hc_attn_up     = make_f32(n("hc_attn_up.weight"), HC_LR_T, HC_DIM, 1, 0.06f);
        L.hc_attn_inject = make_f32(n("hc_attn_inject.weight"), HC_DIM, HC, 1, 0.06f);
        L.hc_ffn_norm    = make_f32(n("hc_ffn_norm.weight"), S.embedding, HC, 1, 0.1f, 1.0f);
        L.hc_ffn_down    = make_f32(n("hc_ffn_down.weight"), HC_DIM, HC_LR_T, 1, 0.06f);
        L.hc_ffn_up      = make_f32(n("hc_ffn_up.weight"), HC_LR_T, HC_DIM, 1, 0.06f);
        L.hc_ffn_inject  = make_f32(n("hc_ffn_inject.weight"), HC_DIM, HC, 1, 0.06f);
        if (is_recr(il)) {
            const int64_t cch = S.conv_channels();
            const int64_t vh_dim = SSM_D * S.value_heads;
            L.wqkv       = make_f32(n("attn_qkv.weight"), S.embedding, cch, 1, 0.04f);
            L.wqkv_gate  = make_f32(n("attn_gate.weight"), S.embedding, vh_dim, 1, 0.04f);
            L.ssm_conv1d = make_f32(n("ssm_conv1d.weight"), SSM_CONV, cch, 1, 0.15f);
            L.ssm_dt     = make_f32(n("ssm_dt.bias"), S.value_heads, 1, 1, 0.1f, -0.5f);
            L.ssm_a      = make_f32(n("ssm_a"), S.value_heads, 1, 1, 0.1f, -0.5f);
            L.ssm_beta   = make_f32(n("ssm_beta.weight"), S.embedding, S.value_heads, 1, 0.06f);
            L.ssm_alpha  = make_f32(n("ssm_alpha.weight"), S.embedding, S.value_heads, 1, 0.06f);
            L.ssm_norm   = make_f32(n("ssm_norm.weight"), SSM_D, 1, 1, 0.1f, 1.0f);
            L.ssm_out    = make_f32(n("ssm_out.weight"), vh_dim, S.embedding, 1, 0.03f);
        } else {
            L.wq           = make_f32(n("attn_q.weight"), S.embedding, HEAD_D * S.heads * 2, 1, 0.04f);
            L.wk           = make_f32(n("attn_k.weight"), S.embedding, HEAD_D * N_HEAD_KV, 1, 0.05f);
            L.wv           = make_f32(n("attn_v.weight"), S.embedding, HEAD_D * N_HEAD_KV, 1, 0.05f);
            L.wo           = make_f32(n("attn_output.weight"), HEAD_D * S.heads, S.embedding, 1, 0.03f);
            L.attn_q_norm  = make_f32(n("attn_q_norm.weight"), HEAD_D, 1, 1, 0.1f, 1.0f);
            L.attn_k_norm  = make_f32(n("attn_k_norm.weight"), HEAD_D, 1, 1, 0.1f, 1.0f);
            L.index_q_proj = make_f32(n("indexer.q_proj.weight"), S.embedding, IDX_D * IDX_H, 1, 0.05f);
            L.index_k_proj = make_f32(n("indexer.k_proj.weight"), S.embedding, IDX_D, 1, 0.05f);
            L.index_q_norm = make_f32(n("indexer.q_norm.weight"), IDX_D, 1, 1, 0.1f, 1.0f);
            L.index_k_norm = make_f32(n("indexer.k_norm.weight"), IDX_D, 1, 1, 0.1f, 1.0f);
        }
        if (il == PLE_LAYER) {
            L.ple_key        = make_f32(n("ple_key.weight"), S.ple_width * PLE_HEADS, HC_DIM, 1, 0.05f);
            L.ple_value      = make_f32(n("ple_value.weight"), S.ple_width * PLE_HEADS, S.embedding, 1, 0.05f);
            L.ple_norm_key   = make_f32(n("ple_norm_key.weight"), S.embedding, HC, 1, 0.1f, 1.0f);
            L.ple_norm_query = make_f32(n("ple_norm_query.weight"), S.embedding, HC, 1, 0.1f, 1.0f);
            L.ple_norm_conv  = make_f32(n("ple_norm_conv.weight"), S.embedding, HC, 1, 0.1f, 1.0f);
            L.ple_conv1d     = make_f32(n("ple_conv1d.weight"), PLE_KERN, HC_DIM, 1, 0.15f);
        }
        L.ffn_gate_inp       = make_f32(n("ffn_gate_inp.weight"), S.embedding, S.experts, 1, 0.08f);
        L.ffn_gate_exps      = make_f32(n("ffn_gate_exps.weight"), S.embedding, S.expert_width, S.experts, 0.05f);
        L.ffn_up_exps        = make_f32(n("ffn_up_exps.weight"), S.embedding, S.expert_width, S.experts, 0.05f);
        L.ffn_down_exps      = make_f32(n("ffn_down_exps.weight"), S.expert_width, S.embedding, S.experts, 0.05f);
        L.ffn_gate_inp_shexp = make_f32(n("ffn_gate_inp_shexp.weight"), S.embedding, 1, 1, 0.06f);
        L.ffn_gate_shexp     = make_f32(n("ffn_gate_shexp.weight"), S.embedding, S.expert_width, 1, 0.05f);
        L.ffn_up_shexp       = make_f32(n("ffn_up_shexp.weight"), S.embedding, S.expert_width, 1, 0.05f);
        L.ffn_down_shexp     = make_f32(n("ffn_down_shexp.weight"), S.expert_width, S.embedding, 1, 0.05f);
    }

    fg_ctx * ctx_ram  = fg_ctx_new_kv(m, N_CTX, kv_v_q4);
    fg_ctx * ctx_nvme = fg_ctx_new_kv_paged(m, N_CTX, kv_v_q4, pager_ops);
    fg_ctx * ctx_load = fg_ctx_new_kv_paged(m, N_CTX, kv_v_q4, pager_ops_load);
    fg_ctx * ctx_ram_load = fg_ctx_new_kv(m, N_CTX, kv_v_q4);
    fg_ctx * ctx_ram_copy = fg_ctx_new_kv(m, N_CTX, kv_v_q4);

    fg_options opts{};
    opts.rs_view = 1;
    opts.fuse = 0;
    for (fg_ctx * cx : {ctx_ram, ctx_nvme, ctx_load, ctx_ram_load, ctx_ram_copy}) {
        fg_ctx_set_options(cx, &opts);
    }

    bool ok = true;
    auto check_bit_exact = [&](const std::vector<float> & a, const std::vector<float> & b, const char * tag) {
        if (a.size() != b.size() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) != 0) {
            double maxd = 0.0;
            size_t diffs = 0;
            for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
                if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
                    diffs++;
                    maxd = std::max(maxd, (double) std::fabs(a[i] - b[i]));
                }
            }
            std::fprintf(stderr, "fg_selftest_qsa_nvme_pager FAIL %s (diffs=%zu maxd=%.3e)\n", tag, diffs, maxd);
            ok = false;
        }
    };

    // Verify RAM savings on paged ctx (k_l & v_l NOT allocated in sbuf!).
    if (fg_ctx_is_kv_paged(ctx_nvme) != 1 || fg_ctx_is_kv_paged(ctx_ram) != 0 ||
        ctx_nvme->k_l[3] != nullptr || ctx_nvme->v_l[3] != nullptr ||
        !(fg_ctx_state_bytes(ctx_nvme) < fg_ctx_state_bytes(ctx_ram))) {
        std::fprintf(stderr, "fg_selftest_qsa_nvme_pager FAIL layout/state_bytes (%zu vs %zu)\n",
                     fg_ctx_state_bytes(ctx_nvme), fg_ctx_state_bytes(ctx_ram));
        ok = false;
    }

    std::vector<int32_t> toks(200);
    for (int i = 0; i < 200; ++i) toks[i] = (int32_t) ((i * 53 + 17) % VOC_TOK);
    std::vector<int32_t> alt_toks(32);
    for (int i = 0; i < 32; ++i) alt_toks[i] = (int32_t) ((i * 97 + 41) % VOC_TOK);

    std::vector<float> l_ram(N_VOCAB), l_nvme(N_VOCAB), l_load(N_VOCAB), l_rload(N_VOCAB), l_rcopy(N_VOCAB);

    // 1. Prefill chunk 1 (131 tokens: mid-pool 131%4==3 AND mid-page 131%16==3!).
    if (fg_decode(ctx_ram, toks.data(), 131, nth, l_ram.data(), nullptr) != 0 ||
        fg_decode(ctx_nvme, toks.data(), 131, nth, l_nvme.data(), nullptr) != 0) {
        std::fprintf(stderr, "fg_selftest_qsa_nvme_pager FAIL prefill1\n");
        ok = false;
    }
    check_bit_exact(l_ram, l_nvme, "prefill1_131");

    // 2. Save recurrent snapshot & compact checkpoint at pos=131; verify byte-for-byte parity!
    const size_t cb_ram = fg_ctx_compact_bytes(ctx_ram, 131);
    const size_t cb_nvme = fg_ctx_compact_bytes(ctx_nvme, 131);
    if (cb_ram != cb_nvme) {
        std::fprintf(stderr, "fg_selftest_qsa_nvme_pager FAIL compact_bytes (%zu vs %zu)\n", cb_ram, cb_nvme);
        ok = false;
    }
    std::vector<uint8_t> snap_ram(cb_ram), snap_nvme(cb_nvme);
    fg_ctx_save_compact(ctx_ram, snap_ram.data());
    fg_ctx_save_compact(ctx_nvme, snap_nvme.data());
    if (snap_ram != snap_nvme) {
        std::fprintf(stderr, "fg_selftest_qsa_nvme_pager FAIL compact checkpoint bytes mismatch\n");
        ok = false;
    }
    std::vector<uint8_t> rec_ram(fg_ctx_recurrent_bytes(ctx_ram));
    std::vector<uint8_t> rec_nvme(fg_ctx_recurrent_bytes(ctx_nvme));
    fg_ctx_save_recurrent(ctx_ram, rec_ram.data());
    fg_ctx_save_recurrent(ctx_nvme, rec_nvme.data());

    // Verify copy_state paged -> RAM at pos=131.
    if (fg_ctx_copy_state(ctx_ram_copy, ctx_nvme) != 0) {
        std::fprintf(stderr, "fg_selftest_qsa_nvme_pager FAIL copy_state paged->ram\n");
        ok = false;
    }

    // 3. Prefill chunk 2 (37 tokens -> 168) + 12 single-token decodes (-> 180).
    if (fg_decode(ctx_ram, toks.data() + 131, 37, nth, l_ram.data(), nullptr) != 0 ||
        fg_decode(ctx_nvme, toks.data() + 131, 37, nth, l_nvme.data(), nullptr) != 0) {
        std::fprintf(stderr, "fg_selftest_qsa_nvme_pager FAIL prefill2\n");
        ok = false;
    }
    check_bit_exact(l_ram, l_nvme, "prefill2_168");
    for (int d = 0; d < 12; ++d) {
        const int32_t tk = toks[168 + d];
        if (fg_decode(ctx_ram, &tk, 1, nth, l_ram.data(), nullptr) != 0 ||
            fg_decode(ctx_nvme, &tk, 1, nth, l_nvme.data(), nullptr) != 0) {
            std::fprintf(stderr, "fg_selftest_qsa_nvme_pager FAIL decode step %d\n", d);
            ok = false;
        }
        check_bit_exact(l_ram, l_nvme, "decode_step");
    }

    // 4. Rewind / truncate both back to pos=131 (mid-page!) and decode an alternate branch!
    if (fg_ctx_restore_recurrent(ctx_ram, rec_ram.data(), 131) != 0 ||
        fg_ctx_restore_recurrent(ctx_nvme, rec_nvme.data(), 131) != 0) {
        std::fprintf(stderr, "fg_selftest_qsa_nvme_pager FAIL restore_recurrent\n");
        ok = false;
    }
    // 5. Restore compact checkpoint into a fresh paged ctx AND a fresh RAM ctx!
    if (fg_ctx_load_compact(ctx_load, snap_nvme.data(), 131) != 0 ||
        fg_ctx_load_compact(ctx_ram_load, snap_nvme.data(), 131) != 0) {
        std::fprintf(stderr, "fg_selftest_qsa_nvme_pager FAIL load_compact\n");
        ok = false;
    }
    fg_ctx_set_tokens(ctx_load, toks.data(), 131);
    fg_ctx_set_tokens(ctx_ram_load, toks.data(), 131);

    // Run 19-token chunk + 6 single-token decodes on alternate branch across ALL 5 contexts!
    if (fg_decode(ctx_ram, alt_toks.data(), 19, nth, l_ram.data(), nullptr) != 0 ||
        fg_decode(ctx_nvme, alt_toks.data(), 19, nth, l_nvme.data(), nullptr) != 0 ||
        fg_decode(ctx_load, alt_toks.data(), 19, nth, l_load.data(), nullptr) != 0 ||
        fg_decode(ctx_ram_load, alt_toks.data(), 19, nth, l_rload.data(), nullptr) != 0 ||
        fg_decode(ctx_ram_copy, alt_toks.data(), 19, nth, l_rcopy.data(), nullptr) != 0) {
        std::fprintf(stderr, "fg_selftest_qsa_nvme_pager FAIL alt chunk\n");
        ok = false;
    }
    check_bit_exact(l_ram, l_nvme, "rewind_alt_chunk");
    check_bit_exact(l_ram, l_load, "checkpoint_paged_alt_chunk");
    check_bit_exact(l_ram, l_rload, "checkpoint_ram_alt_chunk");
    check_bit_exact(l_ram, l_rcopy, "copy_state_alt_chunk");

    for (int d = 0; d < 6; ++d) {
        const int32_t tk = alt_toks[19 + d];
        if (fg_decode(ctx_ram, &tk, 1, nth, l_ram.data(), nullptr) != 0 ||
            fg_decode(ctx_nvme, &tk, 1, nth, l_nvme.data(), nullptr) != 0 ||
            fg_decode(ctx_load, &tk, 1, nth, l_load.data(), nullptr) != 0 ||
            fg_decode(ctx_ram_load, &tk, 1, nth, l_rload.data(), nullptr) != 0 ||
            fg_decode(ctx_ram_copy, &tk, 1, nth, l_rcopy.data(), nullptr) != 0) {
            std::fprintf(stderr, "fg_selftest_qsa_nvme_pager FAIL alt decode %d\n", d);
            ok = false;
        }
        check_bit_exact(l_ram, l_nvme, "rewind_alt_decode");
        check_bit_exact(l_ram, l_load, "checkpoint_paged_alt_decode");
        check_bit_exact(l_ram, l_rload, "checkpoint_ram_alt_decode");
        check_bit_exact(l_ram, l_rcopy, "copy_state_alt_decode");
    }

    // Inject I/O faults after parity checks. A failed load must survive even
    // a recurrent rollback attempt, since KV may already be overwritten.
    const auto saved_ops = ctx_load->kv_pager;
    ctx_load->kv_pager.read_range = [](int, uint32_t, size_t, uint8_t *, uint8_t *, void *) { return -1; };
    if (!check_save_failure(ctx_load)) ok = false;
    ctx_load->kv_pager = saved_ops;
    ctx_load->kv_pager.write_rows = [](int, const uint32_t *, const uint8_t *, const uint8_t *, size_t, void *) { return -1; };
    if (fg_ctx_load_compact(ctx_load, snap_nvme.data(), 131) != -3 ||
        fg_ctx_restore_recurrent(ctx_load, rec_nvme.data(), 131) != -7 ||
        fg_decode(ctx_load, toks.data(), 1, nth, l_load.data(), nullptr) != -7) ok = false;
    ctx_load->kv_pager = saved_ops;
    fg_ctx_clear(ctx_load);
    if (fg_decode(ctx_load, toks.data(), 1, nth, l_load.data(), nullptr) != 0) ok = false;
    ctx_load->kv_pager.truncate_to = [](uint32_t, void *) { return -1; };
    if (fg_ctx_restore_recurrent(ctx_load, rec_nvme.data(), 0) != -2 ||
        fg_decode(ctx_load, toks.data(), 1, nth, l_load.data(), nullptr) != -7) ok = false;
    ctx_load->kv_pager = saved_ops;

    // Synchronize cancellation with the first between-node poll. No sleeps
    // or assumptions about how fast a synthetic model can finish.
    struct Cancel { unsigned char flag = 0, polling = 0; } cancel;
    ctx_ram->force_ggml_compute = true;
    fg_ctx_set_abort(ctx_ram, &cancel.flag);
    ggml_backend_cpu_set_abort_callback(ctx_ram->backend, [](void * p) {
        auto & test = *(Cancel *) p;
        __atomic_store_n(&test.polling, 1, __ATOMIC_RELEASE);
        while (!fg_abort_cb(&test.flag)) std::this_thread::yield();
        return true;
    }, &cancel);
    std::thread writer([&] {
        while (!__atomic_load_n(&cancel.polling, __ATOMIC_ACQUIRE)) std::this_thread::yield();
        __atomic_store_n(&cancel.flag, 1, __ATOMIC_RELAXED);
    });
    const int aborted = fg_decode(ctx_ram, toks.data(), 37, nth, l_ram.data(), nullptr);
    __atomic_store_n(&cancel.polling, 1, __ATOMIC_RELEASE);
    writer.join();
    fg_ctx_set_abort(ctx_ram, nullptr);
    if (aborted != -6 || fg_decode(ctx_ram, toks.data(), 1, nth, l_ram.data(), nullptr) != -7) ok = false;
    fg_ctx_clear(ctx_ram);
    if (fg_decode(ctx_ram, toks.data(), 1, nth, l_ram.data(), nullptr) != 0) ok = false;

    fg_ctx_free(ctx_ram_copy);
    fg_ctx_free(ctx_ram_load);
    fg_ctx_free(ctx_load);
    fg_ctx_free(ctx_nvme);
    fg_ctx_free(ctx_ram);
    fg_model_free(m);
    return ok ? 0 : 1;
}

} // extern "C"
