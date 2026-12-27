/* SPDX-License-Identifier: MIT
 * Fused routed-MoE FFN (gate + up + in-VTCM 4xHVX SwiGLU + down) with zero-bubble
 * inter-stage & inter-expert UDMA || 4xHVX work-stealing || HMX pipelining on Hexagon v73
 * (OXN_OP_MOE_FFN).
 */
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "oxn_moe_ffn.h"
#include "oxn_moe_hvx.h"
#include "oxn_moe_w4a8_hvx.h"
#include "oxn_hvx_pool.h"
#include "oxn_gemm.h"

#define OXN_TB 2048u
#define OXN_MOE_MAX_R_SLICE 16u

static inline uint64_t moe_cycles(void) {
    uint64_t c;
    __asm__ __volatile__(" %0 = c15:14\n" : "=r"(c));
    return c;
}

static inline uint32_t au2048(uint32_t v) { return (v + 2047u) & ~2047u; }
static inline uint32_t au128(uint32_t v)  { return (v + 127u) & ~127u; }

static inline uint64_t moe_wait(dma_queue *dq, uint32_t *popped, uint32_t seq) {
    if (*popped > seq) return 0;
    uint64_t t0 = moe_cycles();
    while (*popped <= seq) {
        dma_queue_pop(dq);
        (*popped)++;
    }
    return moe_cycles() - t0;
}

/* Non-blocking UDMA completion check: refreshes hardware status via dmpoll() and drains
 * already-completed descriptors without stalling HMX when a prefetch is still in flight. */
static inline int moe_dma_ready(dma_queue *dq, uint32_t *popped, uint32_t seq) {
    if (*popped > seq) return 1;
    dma_ring *r = dq->ring0;
    dmpoll();
    while (*popped <= seq && r->pop_idx != r->push_idx) {
        volatile dma_descriptor_2d *desc = &r->desc[r->pop_idx];
        if (!desc->done) return 0;
        dma_queue_pop_nowait(dq);
        (*popped)++;
    }
    return (*popped > seq) ? 1 : 0;
}

struct moe_swiglu_rect_job {
    uint16_t       *gbuf;
    const uint16_t *ubuf;
    uint32_t        R;
    uint32_t        nkt_ff;
    uint32_t        c_start;
    uint32_t        c_cnt;
    atomic_uint     next_tile;
};

struct moe_repack_job {
    uint16_t       *dst;       /* abuf[next_a]: [R][nkt][1024] fp16 HMX activation tiles */
    const uint16_t *src;       /* raw_buf: [R*32][K] row-major fp16 */
    const uint16_t *tok_idx;   /* R*32 u16 token indices (OXN_MOE_GATHER_PAD -> zero row) */
    uint32_t        R;
    uint32_t        K;
    uint32_t        nkt;       /* K / 32 (multiple of 8, always even) */
    atomic_uint     next_rp;
};

struct moe_deq_job {
    uint16_t *wbuf;
    const uint8_t *sbuf;
    uint8_t *vtcm_luts;      /* 3 x 128 B in VTCM */
    uint32_t total;          /* Cb * nb super-blocks (8 tiles each) */
    uint32_t chunk;          /* super-blocks stolen per atomic fetch-add (1..4) */
    uint32_t nb;
    uint32_t strip_bytes;
    uint32_t kind;
    atomic_uint next;
    /* Wave 11A optional fused epilogue work (0 extra pool barriers!) */
    struct moe_swiglu_rect_job *swiglu;
    struct moe_repack_job      *repack;
};

static inline uint32_t moe_deq_chunk(uint32_t total) {
    if (total >= 48u) return 4u;
    if (total >= 8u)  return 2u;
    return 1u;
}

static inline uint32_t moe_div_nb(uint32_t idx, uint32_t nb, uint32_t inv_nb) {
    return (nb == 1u) ? idx : (uint32_t)(((uint64_t)idx * inv_nb) >> 32);
}

static __attribute__((noinline)) void moe_deq_lut4_loop(struct moe_deq_job *j) {
    const uint32_t total = j->total;
    const uint32_t chunk = j->chunk;
    const uint32_t nb    = j->nb;
    const uint32_t inv_nb = (nb > 1u) ? (uint32_t)((0x100000000ull + nb - 1u) / nb) : 0u;
    const uint32_t strip_bytes = j->strip_bytes;
    const HVX_Vector v_lut = hvx_vmem(j->vtcm_luts + (size_t)j->kind * 128u);
    for (;;) {
        const uint32_t start = atomic_fetch_add_explicit(&j->next, chunk, memory_order_relaxed);
        if (start >= total) break;
        const uint32_t end = (start + chunk < total) ? (start + chunk) : total;
        uint32_t c  = moe_div_nb(start, nb, inv_nb);
        uint32_t kb = start - c * nb;
        for (uint32_t idx = start; idx < end; idx++) {
            oxn_moe_lut4_k256_hvx(j->wbuf + (size_t)idx * 8u * 1024u,
                                  j->sbuf + (size_t)c * strip_bytes, nb, kb, v_lut);
            if (++kb == nb) { kb = 0u; c++; }
        }
    }
}

static __attribute__((noinline)) void moe_deq_q4k_loop(struct moe_deq_job *j) {
    const uint32_t total = j->total;
    const uint32_t chunk = j->chunk;
    const uint32_t nb    = j->nb;
    const uint32_t inv_nb = (nb > 1u) ? (uint32_t)((0x100000000ull + nb - 1u) / nb) : 0u;
    const uint32_t strip_bytes = j->strip_bytes;
    for (;;) {
        const uint32_t start = atomic_fetch_add_explicit(&j->next, chunk, memory_order_relaxed);
        if (start >= total) break;
        const uint32_t end = (start + chunk < total) ? (start + chunk) : total;
        uint32_t c  = moe_div_nb(start, nb, inv_nb);
        uint32_t kb = start - c * nb;
        for (uint32_t idx = start; idx < end; idx++) {
            oxn_moe_q45k_k256_hvx(j->wbuf + (size_t)idx * 8u * 1024u,
                                  j->sbuf + (size_t)c * strip_bytes, nb, kb, 0);
            if (++kb == nb) { kb = 0u; c++; }
        }
    }
}

static __attribute__((noinline)) void moe_deq_q5k_loop(struct moe_deq_job *j) {
    const uint32_t total = j->total;
    const uint32_t chunk = j->chunk;
    const uint32_t nb    = j->nb;
    const uint32_t inv_nb = (nb > 1u) ? (uint32_t)((0x100000000ull + nb - 1u) / nb) : 0u;
    const uint32_t strip_bytes = j->strip_bytes;
    for (;;) {
        const uint32_t start = atomic_fetch_add_explicit(&j->next, chunk, memory_order_relaxed);
        if (start >= total) break;
        const uint32_t end = (start + chunk < total) ? (start + chunk) : total;
        uint32_t c  = moe_div_nb(start, nb, inv_nb);
        uint32_t kb = start - c * nb;
        for (uint32_t idx = start; idx < end; idx++) {
            oxn_moe_q45k_k256_hvx(j->wbuf + (size_t)idx * 8u * 1024u,
                                  j->sbuf + (size_t)c * strip_bytes, nb, kb, 1);
            if (++kb == nb) { kb = 0u; c++; }
        }
    }
}

static __attribute__((noinline)) void moe_deq_q6k_loop(struct moe_deq_job *j) {
    const uint32_t total = j->total;
    const uint32_t chunk = j->chunk;
    const uint32_t nb    = j->nb;
    const uint32_t inv_nb = (nb > 1u) ? (uint32_t)((0x100000000ull + nb - 1u) / nb) : 0u;
    const uint32_t strip_bytes = j->strip_bytes;
    for (;;) {
        const uint32_t start = atomic_fetch_add_explicit(&j->next, chunk, memory_order_relaxed);
        if (start >= total) break;
        const uint32_t end = (start + chunk < total) ? (start + chunk) : total;
        uint32_t c  = moe_div_nb(start, nb, inv_nb);
        uint32_t kb = start - c * nb;
        for (uint32_t idx = start; idx < end; idx++) {
            oxn_moe_q6k_k256_hvx(j->wbuf + (size_t)idx * 8u * 1024u,
                                 j->sbuf + (size_t)c * strip_bytes, nb, kb);
            if (++kb == nb) { kb = 0u; c++; }
        }
    }
}

/* Wave 11A: 1-tile (16 HVX vecs = 8 lockstep pairs) Q15 SwiGLU kernel (noinline -> 0 HVX spills). */
static __attribute__((noinline)) void moe_swiglu_tile_hvx(uint16_t *g, const uint16_t *u) {
    oxn_moe_swiglu_vecs(g, g, u, 16u);
}

/* Wave 11A: work-stealing rectangular HVX Q15 SwiGLU over tiles [0..R) x [c_start..c_start+c_cnt).
 * Marked noinline so T0 driver functions emit 0 HVX instructions. */
static __attribute__((noinline)) void moe_swiglu_rect_work(struct moe_swiglu_rect_job *sj) {
    const uint32_t c_cnt  = sj->c_cnt;
    const uint32_t total  = sj->R * c_cnt;
    const uint32_t nkt_ff = sj->nkt_ff;
    const uint32_t c0     = sj->c_start;
    for (;;) {
        const uint32_t idx = atomic_fetch_add_explicit(&sj->next_tile, 2u, memory_order_relaxed);
        if (idx >= total) break;
        const uint32_t end = (idx + 2u < total) ? (idx + 2u) : total;
        for (uint32_t t = idx; t < end; t++) {
            const uint32_t r = t / c_cnt;
            const uint32_t c = c0 + (t - r * c_cnt);
            const size_t off = ((size_t)r * nkt_ff + c) * 1024u;
            moe_swiglu_tile_hvx(sj->gbuf + off, sj->ubuf + off);
        }
    }
}

static __attribute__((noinline)) void moe_swiglu_rect_worker(void *arg, uint32_t tid, uint32_t nw_pool) {
    (void)tid;
    (void)nw_pool;
    moe_swiglu_rect_work((struct moe_swiglu_rect_job *)arg);
}

/* Pure-HVX work-stealing row-major fp16 [R*32, K] -> HMX 32x32 activation tile [R][K/32][1024] repack.
 * Marked noinline so T0 driver functions emit 0 HVX instructions. */
static __attribute__((noinline)) void moe_repack_work(struct moe_repack_job *j) {
    const uint32_t total_pairs = j->R * 16u;
    const uint32_t K           = j->K;
    const uint32_t nkt         = j->nkt;
    const uint32_t nb64        = nkt >> 1;
    const HVX_Vector vzero     = Q6_V_vzero();

    for (;;) {
        const uint32_t start = atomic_fetch_add_explicit(&j->next_rp, 2u, memory_order_relaxed);
        if (start >= total_pairs) break;
        const uint32_t end = (start + 2u < total_pairs) ? (start + 2u) : total_pairs;
        for (uint32_t rp = start; rp < end; rp++) {
            const uint32_t rt  = rp >> 4;
            const uint32_t p   = rp & 15u;
            const uint32_t m0  = rt * 32u + 2u * p;
            const uint32_t m1  = m0 + 1u;
            const int pad0     = (j->tok_idx[m0] == OXN_MOE_GATHER_PAD);
            const int pad1     = (j->tok_idx[m1] == OXN_MOE_GATHER_PAD);
            const uint16_t *r0 = j->src + (size_t)m0 * K;
            const uint16_t *r1 = j->src + (size_t)m1 * K;
            uint16_t *tile_row = j->dst + (size_t)rt * nkt * 1024u + (size_t)p * 64u;

            if (!pad0 && !pad1) {
                for (uint32_t b = 0; b < nb64; b++) {
                    const HVX_Vector v0 = hvx_vmem(r0 + (size_t)b * 64u);
                    const HVX_Vector v1 = hvx_vmem(r1 + (size_t)b * 64u);
                    const HVX_VectorPair sh = Q6_W_vshuff_VVR(v1, v0, -2);
                    hvx_vmem(tile_row + (size_t)(2u * b)      * 1024u) = Q6_V_lo_W(sh);
                    hvx_vmem(tile_row + (size_t)(2u * b + 1u) * 1024u) = Q6_V_hi_W(sh);
                }
            } else if (pad0 && pad1) {
                for (uint32_t b = 0; b < nb64; b++) {
                    hvx_vmem(tile_row + (size_t)(2u * b)      * 1024u) = vzero;
                    hvx_vmem(tile_row + (size_t)(2u * b + 1u) * 1024u) = vzero;
                }
            } else {
                for (uint32_t b = 0; b < nb64; b++) {
                    const HVX_Vector v0 = pad0 ? vzero : hvx_vmem(r0 + (size_t)b * 64u);
                    const HVX_Vector v1 = pad1 ? vzero : hvx_vmem(r1 + (size_t)b * 64u);
                    const HVX_VectorPair sh = Q6_W_vshuff_VVR(v1, v0, -2);
                    hvx_vmem(tile_row + (size_t)(2u * b)      * 1024u) = Q6_V_lo_W(sh);
                    hvx_vmem(tile_row + (size_t)(2u * b + 1u) * 1024u) = Q6_V_hi_W(sh);
                }
            }
        }
    }
}

static __attribute__((noinline)) void moe_repack_worker(void *arg, uint32_t tid, uint32_t nw_pool) {
    (void)tid;
    (void)nw_pool;
    moe_repack_work((struct moe_repack_job *)arg);
}

static __attribute__((noinline)) void moe_deq_worker(void *arg, uint32_t tid, uint32_t nw_pool) {
    (void)tid;
    (void)nw_pool;
    struct moe_deq_job *j = (struct moe_deq_job *)arg;
    const uint32_t kind = j->kind;
    if (kind <= OXN_MOE_LUT4_IQ3_XXS)      moe_deq_lut4_loop(j);
    else if (kind == OXN_MOE_Q4K_8X8)      moe_deq_q4k_loop(j);
    else if (kind == OXN_MOE_Q5K_8X8)      moe_deq_q5k_loop(j);
    else                                   moe_deq_q6k_loop(j);
    if (j->swiglu) moe_swiglu_rect_work(j->swiglu);
    if (j->repack) moe_repack_work(j->repack);
}

/* Single-pass fused bounds validation + coalesced UDMA row gathers from DDR x_base -> VTCM raw_buf.
 * Copies tok_idx (<= 1 KiB) from VTCM into L1D-cached idx_dst (optional, else stack) so both T0 and
 * HVX quant workers read tok_idx from L1D cache. Supports bank-skewed dst_row_bytes (> row_bytes)
 * via single 2D UDMA descriptor per contiguous run to eliminate 32-bank VTCM conflicts! */
static int moe_push_gather_rows_ex(dma_queue *dq, uint32_t *pushed, uint32_t *popped,
                                   uint16_t *raw_buf, const uint8_t *x_base, uint32_t x_cap,
                                   const uint16_t *tok_idx, uint16_t *idx_l1_out,
                                   uint32_t n_rows, uint32_t row_bytes, uint32_t dst_row_bytes,
                                   uint32_t skip_tok_base, uint32_t skip_tok_end,
                                   uint32_t *out_last_seq, int *out_pushed_any,
                                   struct oxn_gemm_stats *st) {
    *out_last_seq   = 0u;
    *out_pushed_any = 0;
    uint16_t idx_tmp[OXN_MOE_MAX_R_SLICE * 32u] __attribute__((aligned(8)));
    uint16_t *idx_l1 = idx_l1_out ? idx_l1_out : idx_tmp;
    memcpy(idx_l1, tok_idx, (size_t)n_rows * sizeof(uint16_t));
    const uint32_t max_tok  = row_bytes ? (x_cap / row_bytes) : 0u;
    const uint32_t ring_cap = dma_queue_capacity(dq);
    const int is_strided    = (dst_row_bytes != row_bytes);
    const int has_skip      = (skip_tok_end > skip_tok_base);
    uint32_t i = 0u;
    while (i < n_rows) {
        const uint16_t t0 = idx_l1[i];
        if (t0 == OXN_MOE_GATHER_PAD) {
            i++;
            continue;
        }
        if ((uint32_t)t0 >= max_tok) {
            return OXN_GEMM_EDIM;
        }
        if (has_skip && (uint32_t)t0 >= skip_tok_base && (uint32_t)t0 < skip_tok_end) {
            i++;
            continue;
        }
        uint32_t run = 1u;
        while (i + run < n_rows) {
            const uint16_t tn = idx_l1[i + run];
            if (tn == OXN_MOE_GATHER_PAD) break;
            if ((uint32_t)tn >= max_tok) return OXN_GEMM_EDIM;
            if (has_skip && (uint32_t)tn >= skip_tok_base && (uint32_t)tn < skip_tok_end) break;
            if (tn != (uint16_t)(t0 + run) ||
                (size_t)(run + 1u) * dst_row_bytes > DMA_SAFE_CHUNK_SIZE) {
                break;
            }
            run++;
        }
        if (ring_cap > 4u && (*pushed - *popped) >= ring_cap - 4u) {
            st->wait_pcycles += moe_wait(dq, popped, *popped);
        }
        uint8_t *dst       = (uint8_t *)raw_buf + (size_t)i * dst_row_bytes;
        const uint8_t *src = x_base + (size_t)t0 * row_bytes;
        if (!is_strided || run == 1u) {
            const uint32_t nb = run * row_bytes;
            if (!dma_queue_push(dq, dma_make_data(dst, src), nb, nb, nb, 1)) {
                return OXN_GEMM_EDMA;
            }
        } else {
            if (!dma_queue_push(dq, dma_make_data(dst, src), dst_row_bytes, row_bytes, row_bytes, run)) {
                return OXN_GEMM_EDMA;
            }
        }
        *out_last_seq   = (*pushed)++;
        *out_pushed_any = 1;
        i += run;
    }
    return 0;
}

static int moe_push_gather_rows(dma_queue *dq, uint32_t *pushed, uint32_t *popped,
                                uint16_t *raw_buf, const uint8_t *x_base, uint32_t x_cap,
                                const uint16_t *tok_idx, uint32_t n_rows, uint32_t row_bytes,
                                uint32_t *out_last_seq, int *out_pushed_any,
                                struct oxn_gemm_stats *st) {
    return moe_push_gather_rows_ex(dq, pushed, popped, raw_buf, x_base, x_cap,
                                   tok_idx, NULL, n_rows, row_bytes, row_bytes,
                                   0u, 0u, out_last_seq, out_pushed_any, st);
}

/* Optional overlapped repack descriptor piggybacked onto Down HVX workers once raw_buf lands. */
struct moe_repack_opt {
    struct moe_repack_job *job;
    uint32_t               raw_seq;
    int                    has_raw_seq;
    int                   *out_done;
};

/* Pre-launched UDMA weight strips already targeting sbuf[slot[0..count-1]],
 * plus optional pre-dequantized step-0 fp16 tiles in wbuf[w_slot]. */
struct moe_prefetched {
    uint32_t count;      /* 0, 1, or 2 */
    uint32_t slot[2];    /* slot[1] == (slot[0] ^ 1) whenever count == 2 */
    uint32_t seq[2];
    uint32_t deq_ready;  /* 1 if step 0 is already dequantized into wbuf[w_slot] (sbuf[slot[0]] free!) */
    uint32_t w_slot;     /* wbuf index (0 or 1) holding pre-dequantized step 0 */
};

/* Next-stage / next-expert UDMA prefetch + step-0 HVX dequant overlap descriptor. */
struct moe_next_pref {
    const uint8_t *w_ddr;
    uint32_t no;
    uint32_t C;
    uint32_t strip;
    uint32_t kind;
    uint32_t nb;
    uint16_t *next_abuf;
    const uint8_t *next_x;
    uint32_t next_x_bytes;
    /* Optional OXN_MOE_F_GATHER_ROWS prefetch into VTCM raw_buf */
    uint16_t *next_raw_buf;
    const uint8_t *gather_x_base;
    uint32_t gather_x_cap;
    uint32_t gather_row_bytes;
    uint32_t gather_dst_row_bytes;
    uint32_t gather_skip_base;
    uint32_t gather_skip_end;
    const uint16_t *next_idx_vtcm;
    uint16_t *next_idx_l1;
    uint32_t next_idx_seq;
    int has_next_idx_seq;
    uint32_t next_n_rows;
};

static int moe_run_proj(dma_queue *dq, int ycol, uint32_t *pushed, uint32_t *popped,
                        struct oxn_hvx_pool *pool, int use_pool, int t0_hvx,
                        const uint16_t *scales, const uint16_t *act_vtcm,
                        const uint8_t *w_ddr, uint32_t K, uint32_t O, uint32_t R,
                        uint32_t kind, uint32_t C_max,
                        uint8_t *vtcm_luts,
                        uint8_t *sbuf[2], uint16_t *wbuf[2],
                        uint16_t *vtcm_out, uint16_t *obuf[2], uint8_t *ddr_out,
                        uint32_t act_seq, int has_act_seq,
                        uint32_t prev_obuf_seq, int has_prev_obuf,
                        const struct moe_prefetched *in_pre,
                        const struct moe_next_pref *next_p,
                        struct moe_prefetched *out_pre,
                        uint32_t *out_next_act_seq, int *out_has_next_act,
                        struct moe_swiglu_rect_job *tail_swiglu, int *out_swiglu_done,
                        const struct moe_repack_opt *repack_opt,
                        struct oxn_gemm_stats *st) {
    const uint32_t nkt = K / 32u;
    const uint32_t nb  = K / 256u;
    const uint32_t no  = O / 32u;
    const uint32_t strip = oxn_moe_strip32_bytes(kind, K);
    const uint32_t C = no < C_max ? no : C_max;
    const uint32_t n_steps = (no + C - 1u) / C;

    const uint32_t s_base = (in_pre && in_pre->count > 0u) ? (in_pre->slot[0] & 1u) : 0u;
    const int step0_ready = (in_pre && in_pre->deq_ready != 0u) ? 1 : 0;
    const uint32_t w_base = step0_ready ? (in_pre->w_slot & 1u) : 0u;
    uint32_t s_seq[2]   = { 0, 0 };
    uint32_t out_seq[2] = { 0, 0 };
    if (out_pre) {
        out_pre->count     = 0u;
        out_pre->slot[0]   = 0u;
        out_pre->slot[1]   = 0u;
        out_pre->seq[0]    = 0u;
        out_pre->seq[1]    = 0u;
        out_pre->deq_ready = 0u;
        out_pre->w_slot    = 0u;
    }
    if (out_has_next_act) *out_has_next_act = 0;
    if (out_swiglu_done)  *out_swiglu_done  = 0;
    if (repack_opt && repack_opt->out_done) *repack_opt->out_done = 0;

    struct moe_deq_job job;
    job.vtcm_luts   = vtcm_luts;
    job.nb          = nb;
    job.strip_bytes = strip;
    job.kind        = kind;
    job.swiglu      = NULL;
    job.repack      = NULL;

    int pool_busy = 0;

#define MPUSH(dst, src, dstr, sstr, rsz, nr) do { \
    const uint32_t _rcap = dma_queue_capacity(dq); \
    if (_rcap > 4u && (*pushed - *popped) >= _rcap - 2u) { \
        st->wait_pcycles += moe_wait(dq, popped, *popped); \
    } \
    if (!dma_queue_push(dq, dma_make_data((dst), (src)), (dstr), (sstr), (rsz), (nr))) { \
        if (pool_busy) oxn_hvx_pool_wait(pool); \
        return OXN_GEMM_EDMA; \
    } \
    (*pushed)++; \
} while (0)

    /* Use pre-fetched weight strips for step 0 / step 1 when available, else push now.
     * When step0_ready != 0, step 0 is ALREADY dequantized in wbuf[w_base] and sbuf[s_base] is free! */
    if (!step0_ready) {
        if (in_pre && in_pre->count >= 1u) {
            s_seq[s_base] = in_pre->seq[0];
        } else {
            const uint32_t Cb0 = no < C ? no : C;
            MPUSH(sbuf[s_base], w_ddr, Cb0 * strip, Cb0 * strip, Cb0 * strip, 1);
            s_seq[s_base] = *pushed - 1u;
        }
    }
    if (n_steps > 1u) {
        const uint32_t s1 = s_base ^ 1u;
        if (in_pre && in_pre->count >= 2u) {
            s_seq[s1] = in_pre->seq[1];
        } else {
            const uint32_t Cb1 = (no - C) < C ? (no - C) : C;
            MPUSH(sbuf[s1], w_ddr + (size_t)C * strip, Cb1 * strip, Cb1 * strip, Cb1 * strip, 1);
            s_seq[s1] = *pushed - 1u;
        }
    }

    /* Dequant step 0 across ALL 4 HVX threads unless already overlapped by previous stage's tail HMX */
    if (!step0_ready) {
        st->wait_pcycles += moe_wait(dq, popped, s_seq[s_base]);
        const uint32_t Cb0 = no < C ? no : C;
        const uint64_t d0 = moe_cycles();
        job.wbuf   = wbuf[w_base];
        job.sbuf   = sbuf[s_base];
        job.total  = Cb0 * nb;
        job.chunk  = moe_deq_chunk(job.total);
        job.swiglu = NULL;
        job.repack = NULL;
        atomic_init(&job.next, 0u);
        if (use_pool) {
            oxn_hvx_pool_submit(pool, moe_deq_worker, &job);
            if (t0_hvx) {
                moe_deq_worker(&job, 0, 1);
                asm volatile("syncht" ::: "memory");
            }
            oxn_hvx_pool_wait(pool);
        } else {
            moe_deq_worker(&job, 0, 1);
            asm volatile("syncht" ::: "memory");
        }
        st->deq_pcycles += moe_cycles() - d0;
    }

    const uint32_t next_C = (next_p && next_p->w_ddr) ? (next_p->no < next_p->C ? next_p->no : next_p->C) : 0u;
    const uint32_t next_n_steps = next_C ? ((next_p->no + next_C - 1u) / next_C) : 0u;
    int next_act_pushed  = 0;
    int next_deq_pending = 0;
    int swiglu_launched  = 0;
    int repack_launched  = 0;
    uint32_t next_deq_w_slot = 0u;

    for (uint32_t s = 0; s < n_steps; s++) {
        const uint32_t cb     = s;
        const uint32_t Cb     = (no - cb * C) < C ? (no - cb * C) : C;
        const uint32_t s_slot = (s + s_base) & 1u;
        const uint32_t w_slot = (s + w_base) & 1u;

        if (pool_busy) {
            const uint64_t d0 = moe_cycles();
            if (t0_hvx) {
                /* Thread 0 joins work-stealing for any remaining super-blocks of step s */
                moe_deq_worker(&job, 0, 1);
                asm volatile("syncht" ::: "memory");
            }
            oxn_hvx_pool_wait(pool);
            pool_busy = 0;
            st->deq_pcycles += moe_cycles() - d0;
        }

        /* sbuf[s_slot] is now 100% free: prefetch step s+2 OR next-stage/next-expert weights FIRST
         * (before any gather/activation UDMAs to eliminate UDMA FIFO HoL blocking on weights!). */
        if (s + 2u < n_steps) {
            const uint32_t ncb = s + 2u;
            const uint32_t nCb = (no - ncb * C) < C ? (no - ncb * C) : C;
            const uint8_t *src = w_ddr + (size_t)ncb * C * strip;
            MPUSH(sbuf[s_slot], src, nCb * strip, nCb * strip, nCb * strip, 1);
            s_seq[s_slot] = *pushed - 1u;
        } else if (next_p && out_pre && next_n_steps > 0u) {
            if (out_pre->count == 0u) {
                const uint32_t nCb0 = next_p->no < next_C ? next_p->no : next_C;
                MPUSH(sbuf[s_slot], next_p->w_ddr,
                      nCb0 * next_p->strip, nCb0 * next_p->strip, nCb0 * next_p->strip, 1);
                out_pre->slot[0] = s_slot;
                out_pre->seq[0]  = *pushed - 1u;
                out_pre->count   = 1u;
                /* If this projection has only 1 step, the other sbuf slot was never used: prefetch step 1 too! */
                if (n_steps == 1u && next_n_steps > 1u) {
                    const uint32_t other = s_slot ^ 1u;
                    const uint32_t nCb1 = (next_p->no - next_C) < next_C ? (next_p->no - next_C) : next_C;
                    MPUSH(sbuf[other], next_p->w_ddr + (size_t)next_C * next_p->strip,
                          nCb1 * next_p->strip, nCb1 * next_p->strip, nCb1 * next_p->strip, 1);
                    out_pre->slot[1] = other;
                    out_pre->seq[1]  = *pushed - 1u;
                    out_pre->count   = 2u;
                }
            } else if (out_pre->count == 1u && next_n_steps > 1u) {
                const uint32_t nCb1 = (next_p->no - next_C) < next_C ? (next_p->no - next_C) : next_C;
                MPUSH(sbuf[s_slot], next_p->w_ddr + (size_t)next_C * next_p->strip,
                      nCb1 * next_p->strip, nCb1 * next_p->strip, nCb1 * next_p->strip, 1);
                out_pre->slot[1] = s_slot;
                out_pre->seq[1]  = *pushed - 1u;
                out_pre->count   = 2u;
            }
        }

        /* Kick HVX pool workers for step s+1 (OR next-stage step-0 on s == n_steps - 1!) overlapped with step s HMX.
         * Piggyback optional tail SwiGLU (during Up tail) or next-expert repack (during Down once raw_buf lands!). */
        if (s + 1u < n_steps) {
            const uint32_t ncb     = s + 1u;
            const uint32_t nCb     = (no - ncb * C) < C ? (no - ncb * C) : C;
            const uint32_t ns_slot = s_slot ^ 1u;
            st->wait_pcycles += moe_wait(dq, popped, s_seq[ns_slot]);
            job.wbuf        = wbuf[w_slot ^ 1u];
            job.sbuf        = sbuf[ns_slot];
            job.total       = nCb * nb;
            job.chunk       = moe_deq_chunk(job.total);
            job.nb          = nb;
            job.strip_bytes = strip;
            job.kind        = kind;
            job.swiglu      = NULL;
            job.repack      = NULL;
            if (use_pool && repack_opt && !repack_launched &&
                (!repack_opt->has_raw_seq || moe_dma_ready(dq, popped, repack_opt->raw_seq))) {
                job.repack      = repack_opt->job;
                repack_launched = 1;
            }
            atomic_store_explicit(&job.next, 0u, memory_order_relaxed);
            if (use_pool) {
                oxn_hvx_pool_submit(pool, moe_deq_worker, &job);
                pool_busy = 1;
            } else {
                const uint64_t d0 = moe_cycles();
                moe_deq_worker(&job, 0, 1);
                asm volatile("syncht" ::: "memory");
                st->deq_pcycles += moe_cycles() - d0;
            }
        } else if (use_pool && n_steps >= 2u && next_p && next_n_steps > 0u &&
                   out_pre && out_pre->count >= 1u) {
            /* Tail HMX step (s == n_steps - 1): wbuf[w_slot ^ 1] is 100% idle and out_pre->slot[0]
             * was already prefetched at s == n_steps - 2. Overlap next-stage/next-expert step-0 HVX dequant! */
            const uint32_t next_w = w_slot ^ 1u;
            const uint32_t nCb0   = next_p->no < next_C ? next_p->no : next_C;
            st->wait_pcycles += moe_wait(dq, popped, out_pre->seq[0]);
            job.wbuf        = wbuf[next_w];
            job.sbuf        = sbuf[out_pre->slot[0]];
            job.total       = nCb0 * next_p->nb;
            job.chunk       = moe_deq_chunk(job.total);
            job.nb          = next_p->nb;
            job.strip_bytes = next_p->strip;
            job.kind        = next_p->kind;
            job.swiglu      = tail_swiglu;
            job.repack      = NULL;
            if (tail_swiglu) swiglu_launched = 1;
            if (repack_opt && !repack_launched &&
                (!repack_opt->has_raw_seq || moe_dma_ready(dq, popped, repack_opt->raw_seq))) {
                job.repack      = repack_opt->job;
                repack_launched = 1;
            }
            atomic_store_explicit(&job.next, 0u, memory_order_relaxed);
            oxn_hvx_pool_submit(pool, moe_deq_worker, &job);
            pool_busy        = 1;
            next_deq_pending = 1;
            next_deq_w_slot  = next_w;
        }

        /* Wave 11A UDMA FIFO HoL fix: push next-expert activations / gather rows on s == n_steps - 1
         * AFTER w_next[0..1] are queued AND AFTER HVX workers are already running! */
        if (s + 1u == n_steps && next_p && !next_act_pushed) {
            if (next_p->next_abuf) {
                MPUSH(next_p->next_abuf, next_p->next_x,
                      next_p->next_x_bytes, next_p->next_x_bytes, next_p->next_x_bytes, 1);
                if (out_next_act_seq) *out_next_act_seq = *pushed - 1u;
                if (out_has_next_act) *out_has_next_act = 1;
                next_act_pushed = 1;
            } else if (next_p->next_raw_buf) {
                if (next_p->has_next_idx_seq) {
                    st->wait_pcycles += moe_wait(dq, popped, next_p->next_idx_seq);
                }
                uint32_t gseq = 0u;
                int gpushed   = 0;
                int grc = moe_push_gather_rows_ex(dq, pushed, popped,
                                                  next_p->next_raw_buf,
                                                  next_p->gather_x_base,
                                                  next_p->gather_x_cap,
                                                  next_p->next_idx_vtcm,
                                                  next_p->next_idx_l1,
                                                  next_p->next_n_rows,
                                                  next_p->gather_row_bytes,
                                                  next_p->gather_dst_row_bytes ? next_p->gather_dst_row_bytes : next_p->gather_row_bytes,
                                                  next_p->gather_skip_base,
                                                  next_p->gather_skip_end,
                                                  &gseq, &gpushed, st);
                if (grc) {
                    if (pool_busy) oxn_hvx_pool_wait(pool);
                    return grc;
                }
                if (out_next_act_seq) *out_next_act_seq = gseq;
                if (out_has_next_act) *out_has_next_act = gpushed;
                next_act_pushed = 1;
            }
        }

        if (has_act_seq && s == 0u) {
            st->wait_pcycles += moe_wait(dq, popped, act_seq);
        }
        /* Wait on prev_obuf_seq unconditionally on s == 0 when requested (guards BOTH ddr_out obuf[0..1]
         * AND vtcm_out ubuf, since Wave 11A overlays obuf[0..1] onto ubuf!). */
        if (s == 0u && has_prev_obuf) {
            st->wait_pcycles += moe_wait(dq, popped, prev_obuf_seq);
        }
        if (ddr_out && s >= 2u) {
            st->wait_pcycles += moe_wait(dq, popped, out_seq[s & 1u]);
        }

        {
            const uint64_t h0 = moe_cycles();
            if (vtcm_out) {
                oxn_hmx_dot_block(vtcm_out + (size_t)(cb * C) * 1024u, no, 1u,
                                  act_vtcm, wbuf[w_slot], scales, R, Cb, nkt);
            } else {
                oxn_hmx_dot_block(obuf[s & 1u], ycol ? 1u : C, ycol ? R : 1u,
                                  act_vtcm, wbuf[w_slot], scales, R, Cb, nkt);
            }
            asm volatile("syncht" ::: "memory");
            st->hmx_pcycles += moe_cycles() - h0;
        }

        if (ddr_out) {
            /* Optimize writeback descriptors:
             * 1) R == 1 or full-width contiguous single-step -> 1 single 1D DMA (zero stride limit).
             * 2) no * 2048 <= 65535 -> 1 single 2D DMA across all R rows.
             * 3) Otherwise (e.g. O=2048 -> 131072 B > 16-bit hardware stride) -> R contiguous 1D DMAs. */
            if (ycol || R == 1u || (Cb == no && C == no && (uint64_t)R * Cb * OXN_TB <= DMA_SAFE_CHUNK_SIZE)) {
                uint8_t *dst = ddr_out + (size_t)(cb * C) * (ycol ? R : 1u) * OXN_TB;
                const uint32_t nb_out = R * Cb * OXN_TB;
                MPUSH(dst, obuf[s & 1u], nb_out, nb_out, nb_out, 1);
            } else if (no * OXN_TB <= 65535u) {
                uint8_t *dst = ddr_out + (size_t)(cb * C) * (ycol ? R : 1u) * OXN_TB;
                MPUSH(dst, obuf[s & 1u], no * OXN_TB, C * OXN_TB, Cb * OXN_TB, R);
            } else {
                for (uint32_t r = 0; r < R; r++) {
                    uint8_t *dst = ddr_out + ((size_t)r * no + cb * C) * OXN_TB;
                    const uint8_t *src = (const uint8_t *)(obuf[s & 1u] + (size_t)r * C * 1024u);
                    MPUSH(dst, src, Cb * OXN_TB, Cb * OXN_TB, Cb * OXN_TB, 1);
                }
            }
            out_seq[s & 1u] = *pushed - 1u;
        }
        st->steps++;
    }

    if (next_deq_pending) {
        const uint64_t d0 = moe_cycles();
        if (t0_hvx) {
            moe_deq_worker(&job, 0, 1);
            asm volatile("syncht" ::: "memory");
        }
        oxn_hvx_pool_wait(pool);
        pool_busy = 0;
        st->deq_pcycles += moe_cycles() - d0;
        out_pre->deq_ready = 1u;
        out_pre->w_slot    = next_deq_w_slot;
    }
    if (out_swiglu_done) *out_swiglu_done = swiglu_launched;
    if (repack_opt && repack_opt->out_done) *repack_opt->out_done = repack_launched;
#undef MPUSH
    return 0;
}

/* =========================================================================
 * Wave 12 Coarse-Scale W4A8 INT8xINT8 HMX MoE FFN Driver (OXN_MOE_W_W4A8)
 * Pure scalar + HMX T0 driver: ZERO HVX instructions and ZERO scalar VTCM
 * loads/stores on T0! (HVX unpack prebuilds 2-pass HMX bias tables + wt_sc
 * via 1-cycle vmem; Gate->Up and Down->Gate tail combines overlap step 0 HMX.)
 * ========================================================================= */
static __attribute__((noinline)) void moe_w4a8_dot_block_2pass_prebias(
        uint8_t * restrict out0,
        uint8_t * restrict out1,
        const uint8_t * restrict act,
        const int8_t * restrict wt,
        const uint32_t * restrict bias_256_pairs,
        uint32_t R64, uint32_t C32, uint32_t nkt) {
    const size_t act_row_stride = (size_t)nkt * OXN_W8A8_ACT_BYTES;
    const size_t wt_col_stride  = (size_t)nkt * OXN_W8A8_WT_BYTES;
    const uint32_t n_loops      = nkt / 32u;
    const uint32_t rem          = nkt % 32u;
    const uint32_t rem_act_rng  = rem * OXN_W8A8_ACT_BYTES - 1u;
    const uint32_t rem_wt_rng   = rem * OXN_W8A8_WT_BYTES - 1u;

#ifdef OXN_MOE_TILE_R
    /* Traverse an R x C macro tile in row order. Reuse the VTCM row
     * address for adjacent columns. Each dot still issues its own mxmem.
     * The combine workers use the same column pitch, including odd tails. */
    for (uint32_t cc = 0; cc < C32; cc += OXN_MOE_TILE_C) {
        for (uint32_t rr = 0; rr < R64; rr += OXN_MOE_TILE_R) {
            for (uint32_t r = rr; r < R64 && r < rr + OXN_MOE_TILE_R; ++r) {
                const uint8_t *row_base = act + (size_t)r * act_row_stride;
                for (uint32_t c = cc; c < C32 && c < cc + OXN_MOE_TILE_C; ++c) {
                    const uint32_t *b0 = bias_256_pairs + (size_t)c * 128u;
                    const uint32_t *b1 = b0 + 64u;
                    const int8_t *col_base = wt + (size_t)c * wt_col_stride;
                    const size_t offset = ((size_t)c * moe_out_pitch(R64) + r) * OXN_W8A8_OUT_BYTES;
                    uint8_t *o0 = out0 + offset;
                    uint8_t *o1 = out1 + offset;
#else
    for (uint32_t c = 0; c < C32; ++c) {
        const uint32_t *b0      = bias_256_pairs + (size_t)c * 128u;
        const uint32_t *b1      = b0 + 64u;
        const int8_t  *col_base = wt + (size_t)c * wt_col_stride;
        const uint8_t *row_base = act;
        uint8_t *o0 = out0 + (size_t)c * R64 * OXN_W8A8_OUT_BYTES;
        uint8_t *o1 = out1 + (size_t)c * R64 * OXN_W8A8_OUT_BYTES;

        for (uint32_t r = 0; r < R64; ++r) {
#endif
            const uint8_t *ap = row_base;
            const int8_t  *wp = col_base;
            asm volatile("mxclracc\n" ::: "memory");
            for (uint32_t l = 0; l < n_loops; ++l) {
                asm volatile(
                    "{\n"
                    "  activation.ub = mxmem(%0, %2):deep\n"
                    "  weight.b = mxmem(%1, %3)\n"
                    "}\n"
                    :: "r"(ap), "r"(wp),
                       "r"(32u * OXN_W8A8_ACT_BYTES - 1u),
                       "r"(32u * OXN_W8A8_WT_BYTES - 1u)
                    : "memory"
                );
                ap += 32u * OXN_W8A8_ACT_BYTES;
                wp += 32u * OXN_W8A8_WT_BYTES;
            }
            if (rem) {
                asm volatile(
                    "{\n"
                    "  activation.ub = mxmem(%0, %2):deep\n"
                    "  weight.b = mxmem(%1, %3)\n"
                    "}\n"
                    :: "r"(ap), "r"(wp), "r"(rem_act_rng), "r"(rem_wt_rng)
                    : "memory"
                );
            }
            asm volatile(
                "bias = mxmem2(%0)\n"
                "mxmem(%2, %4):after:retain.ub = acc\n"
                "bias = mxmem2(%1)\n"
                "mxmem(%3, %4):after.ub = acc\n"
                :: "r"(b0), "r"(b1),
                   "r"(o0), "r"(o1), "r"(0)
                : "memory"
            );
#ifdef OXN_MOE_TILE_R
                }
            }
#else
            row_base += act_row_stride;
            o0 += OXN_W8A8_OUT_BYTES;
            o1 += OXN_W8A8_OUT_BYTES;
#endif
        }
    }
}

struct moe_w4a8_prefetched {
    uint32_t count;
    uint32_t slot[2];
    uint32_t seq[2];
    uint32_t deq_ready;
    uint32_t w_slot;
    uint32_t sc_slot;
};

struct moe_w4a8_tail_comb {
    int             valid;
    uint32_t        o_slot;
    uint32_t        sc_slot;
    const uint64_t *act_pa;
    uint8_t        *vtcm_out;
    uint32_t        comb_mode;
    uint8_t        *ddr_out;
    uint32_t        R;
    uint32_t        R64;
    uint32_t        cb;
    uint32_t        C;
    uint32_t        Cb;
    uint32_t        no;
    uint32_t        obuf_seq;
    int             obuf_valid;
    int             had_prev_up_step;
};

struct moe_w4a8_quant_opt {
    struct moe_w4a8_quant_job *job;
    uint32_t                   raw_seq;
    int                        has_raw_seq;
    int                        raw_pushed;
    uint32_t                   done_quads;
    uint32_t                   extra_steps;
    int                       *out_done;
};

static int moe_w4a8_push_obuf(dma_queue *dq, int ycol, uint32_t *pushed, uint32_t *popped,
                              uint8_t *ddr_out, const uint16_t *obuf_ptr,
                              uint32_t cb, uint32_t C, uint32_t Cb, uint32_t no, uint32_t R,
                              struct oxn_gemm_stats *st) {
#define W4_MPUSH(dst, src, dstr, sstr, rsz, nr) do { \
    const uint32_t _rcap = dma_queue_capacity(dq); \
    if (_rcap > 4u && (*pushed - *popped) >= _rcap - 2u) { \
        st->wait_pcycles += moe_wait(dq, popped, *popped); \
    } \
    if (!dma_queue_push(dq, dma_make_data((dst), (src)), (dstr), (sstr), (rsz), (nr))) { \
        return OXN_GEMM_EDMA; \
    } \
    (*pushed)++; \
} while (0)
    if (ycol || R == 1u || (Cb == no && C == no && (uint64_t)R * Cb * OXN_TB <= DMA_SAFE_CHUNK_SIZE)) {
        uint8_t *dst = ddr_out + (size_t)(cb * C) * (ycol ? R : 1u) * OXN_TB;
        const uint32_t nb_out = R * Cb * OXN_TB;
        W4_MPUSH(dst, obuf_ptr, nb_out, nb_out, nb_out, 1);
    } else if (no * OXN_TB <= 65535u) {
        uint8_t *dst = ddr_out + (size_t)(cb * C) * (ycol ? R : 1u) * OXN_TB;
        W4_MPUSH(dst, obuf_ptr, no * OXN_TB, C * OXN_TB, Cb * OXN_TB, R);
    } else {
        for (uint32_t r = 0; r < R; r++) {
            uint8_t *dst = ddr_out + ((size_t)r * no + cb * C) * OXN_TB;
            const uint8_t *src = (const uint8_t *)(obuf_ptr + (size_t)r * C * 1024u);
            W4_MPUSH(dst, src, Cb * OXN_TB, Cb * OXN_TB, Cb * OXN_TB, 1);
        }
    }
#undef W4_MPUSH
    return 0;
}

static int moe_w4a8_run_proj(dma_queue *dq, uint32_t kind, int ycol, uint32_t *pushed, uint32_t *popped,
                             struct oxn_hvx_pool *pool, int use_pool, int t0_hvx, uint32_t t0_tid,
                             const uint8_t *act_ub, const uint64_t *act_pa,
                             const uint8_t *w_ddr, uint32_t K, uint32_t O, uint32_t R,
                             uint32_t C_max,
                             uint8_t *sbuf[2], int8_t *wbuf[2],
                             uint16_t *wt_sc[3], uint32_t *wt_bias2[2],
                             uint8_t *out_slot[2],
                             uint8_t *vtcm_out, uint32_t comb_mode,
                             uint64_t *amax_part,
                             uint16_t *obuf[2], uint8_t *ddr_out,
                             uint32_t prev_obuf_seq, int has_prev_obuf,
                             const struct moe_w4a8_prefetched *in_pre,
                             const struct moe_w4a8_tail_comb *in_tail,
                             uint32_t *out_tail_obuf_seq, int *out_tail_has_obuf,
                             const struct moe_next_pref *next_p,
                             int push_next_act_early,
                             struct moe_w4a8_prefetched *out_pre,
                             struct moe_w4a8_tail_comb *out_tail,
                             uint32_t *out_next_act_seq, int *out_has_next_act,
                             struct moe_w4a8_quant_opt *quant_opt,
                             struct oxn_gemm_stats *st) {
    const uint32_t nkt     = K / 32u;
    const uint32_t no      = O / 32u;
    const uint32_t R64     = (R + 1u) >> 1;
    const uint32_t strip   = oxn_moe_strip32_bytes(kind, K);
    const uint32_t shift   = w4a8_shift_for_k(kind, K);
    const uint32_t C       = no < C_max ? no : C_max;
    const uint32_t n_steps = (no + C - 1u) / C;

    const uint32_t s_base = (in_pre && in_pre->count > 0u) ? (in_pre->slot[0] & 1u) : 0u;
    const int step0_ready = (in_pre && in_pre->deq_ready != 0u) ? 1 : 0;
    const uint32_t w_base = step0_ready ? (in_pre->w_slot & 1u) : 0u;
    const uint32_t o_base = (in_tail && in_tail->valid) ? (in_tail->o_slot ^ 1u) : 0u;
    uint32_t sc_cur = step0_ready
        ? (in_pre->sc_slot % 3u)
        : ((in_tail && in_tail->valid) ? ((in_tail->sc_slot + 1u) % 3u) : 0u);
    uint32_t sc_prev = 0u;

    uint32_t s_seq[2]   = { 0u, 0u };
    uint32_t out_seq[2] = { prev_obuf_seq, prev_obuf_seq };
    int out_valid[2]    = { (ddr_out && has_prev_obuf) ? 1 : 0, (ddr_out && has_prev_obuf) ? 1 : 0 };

    if (out_pre) {
        out_pre->count     = 0u;
        out_pre->slot[0]   = 0u;
        out_pre->slot[1]   = 0u;
        out_pre->seq[0]    = 0u;
        out_pre->seq[1]    = 0u;
        out_pre->deq_ready = 0u;
        out_pre->w_slot    = 0u;
        out_pre->sc_slot   = 0u;
    }
    if (out_tail) out_tail->valid = 0;
    if (out_has_next_act) *out_has_next_act = 0;
    if (quant_opt && quant_opt->out_done) *quant_opt->out_done = 0;

    int pool_busy = 0;
    const uint32_t ring_cap = dma_queue_capacity(dq);

#define W4_PUSH(dst, src, dstr, sstr, rsz, nr) do { \
    if (ring_cap > 4u && (*pushed - *popped) >= ring_cap - 2u) { \
        st->wait_pcycles += moe_wait(dq, popped, *popped); \
    } \
    if (!dma_queue_push(dq, dma_make_data((dst), (src)), (dstr), (sstr), (rsz), (nr))) { \
        if (pool_busy) oxn_hvx_pool_wait(pool); \
        return OXN_GEMM_EDMA; \
    } \
    (*pushed)++; \
} while (0)

    if (!step0_ready) {
        if (in_pre && in_pre->count >= 1u) {
            s_seq[s_base] = in_pre->seq[0];
        } else {
            const uint32_t Cb0 = no < C ? no : C;
            W4_PUSH(sbuf[s_base], w_ddr, Cb0 * strip, Cb0 * strip, Cb0 * strip, 1);
            s_seq[s_base] = *pushed - 1u;
        }
    }
    if (n_steps > 1u) {
        const uint32_t s1 = s_base ^ 1u;
        if (in_pre && in_pre->count >= 2u) {
            s_seq[s1] = in_pre->seq[1];
        } else {
            const uint32_t Cb1 = (no - C) < C ? (no - C) : C;
            W4_PUSH(sbuf[s1], w_ddr + (size_t)C * strip, Cb1 * strip, Cb1 * strip, Cb1 * strip, 1);
            s_seq[s1] = *pushed - 1u;
        }
    }

    struct moe_w4a8_pipe_job pjob;
    pjob.amax_part = amax_part;

    if (!step0_ready) {
        st->wait_pcycles += moe_wait(dq, popped, s_seq[s_base]);
        const uint32_t Cb0 = no < C ? no : C;
        const uint64_t d0 = moe_cycles();
        pjob.unp_wbuf     = wbuf[w_base];
        pjob.unp_wt_sc    = wt_sc[sc_cur];
        pjob.unp_wt_bias2 = wt_bias2[w_base];
        pjob.unp_sbuf     = sbuf[s_base];
        pjob.unp_cols     = Cb0;
        pjob.unp_nkt      = nkt;
        pjob.unp_strip    = strip;
        pjob.unp_shift    = shift;
        pjob.comb_Cb      = 0u;
        pjob.quant        = NULL;
        atomic_init(&pjob.next_unp, 0u);
        if (use_pool) {
            oxn_hvx_pool_submit(pool, moe_w4a8_pipe_worker, &pjob);
            if (t0_hvx) {
                moe_w4a8_pipe_work(&pjob, t0_tid);
                asm volatile("syncht" ::: "memory");
            }
            oxn_hvx_pool_wait(pool);
        } else {
            moe_w4a8_pipe_work(&pjob, 0u);
            asm volatile("syncht" ::: "memory");
        }
        st->deq_pcycles += moe_cycles() - d0;
    }

    const uint32_t next_C = (next_p && next_p->w_ddr) ? (next_p->no < next_p->C ? next_p->no : next_p->C) : 0u;
    const uint32_t next_n_steps = next_C ? ((next_p->no + next_C - 1u) / next_C) : 0u;
    int next_act_pushed       = 0;
    int next_deq_pending      = 0;
    uint32_t quant_done_quads = (quant_opt) ? quant_opt->done_quads : 0u;
    const uint32_t quant_total_quads = (use_pool && quant_opt && quant_opt->job)
        ? (quant_opt->job->R64 * 16u) : 0u;
    uint32_t q_raw_seq        = (quant_opt) ? quant_opt->raw_seq : 0u;
    int      q_has_raw_seq    = (quant_opt) ? quant_opt->has_raw_seq : 0;
    int      q_raw_pushed     = (quant_opt) ? quant_opt->raw_pushed : 0;
    const uint32_t q_extra_steps = (quant_opt) ? quant_opt->extra_steps : 0u;
    uint32_t next_deq_w_slot  = 0u;
    uint32_t next_deq_sc_slot = 0u;

    uint32_t prev_Cb = 0u;
    uint32_t prev_cb = 0u;

    for (uint32_t s = 0; s < n_steps; ++s) {
        const uint32_t cb     = s;
        const uint32_t Cb     = (no - cb * C) < C ? (no - cb * C) : C;
        const uint32_t s_slot = (s + s_base) & 1u;
        const uint32_t w_slot = (s + w_base) & 1u;
        const uint32_t o_slot = (s + o_base) & 1u;

        /* 0. Join previous step's HVX pool job (after its obuf DDR writeback was already pushed!)
         *    before reusing sbuf[s_slot] / pjob / wbuf[w_slot]. */
        if (pool_busy) {
            const uint64_t d0 = moe_cycles();
            if (t0_hvx) {
                moe_w4a8_pipe_work(&pjob, t0_tid);
                asm volatile("syncht" ::: "memory");
            }
            oxn_hvx_pool_wait(pool);
            pool_busy = 0;
            st->deq_pcycles += moe_cycles() - d0;
        }

        /* 1. sbuf[s_slot] is free: prefetch step s+2 or next stage/expert step 0..1 */
        if (s + 2u < n_steps) {
            const uint32_t ncb = s + 2u;
            const uint32_t nCb = (no - ncb * C) < C ? (no - ncb * C) : C;
            const uint8_t *src = w_ddr + (size_t)ncb * C * strip;
            W4_PUSH(sbuf[s_slot], src, nCb * strip, nCb * strip, nCb * strip, 1);
            s_seq[s_slot] = *pushed - 1u;
        } else if (next_p && out_pre && next_n_steps > 0u) {
            if (out_pre->count == 0u) {
                const uint32_t nCb0 = next_p->no < next_C ? next_p->no : next_C;
                W4_PUSH(sbuf[s_slot], next_p->w_ddr,
                        nCb0 * next_p->strip, nCb0 * next_p->strip, nCb0 * next_p->strip, 1);
                out_pre->slot[0] = s_slot;
                out_pre->seq[0]  = *pushed - 1u;
                out_pre->count   = 1u;
                if (n_steps == 1u && next_n_steps > 1u) {
                    const uint32_t other = s_slot ^ 1u;
                    const uint32_t nCb1  = (next_p->no - next_C) < next_C ? (next_p->no - next_C) : next_C;
                    W4_PUSH(sbuf[other], next_p->w_ddr + (size_t)next_C * next_p->strip,
                            nCb1 * next_p->strip, nCb1 * next_p->strip, nCb1 * next_p->strip, 1);
                    out_pre->slot[1] = other;
                    out_pre->seq[1]  = *pushed - 1u;
                    out_pre->count   = 2u;
                }
            } else if (out_pre->count == 1u && next_n_steps > 1u) {
                const uint32_t nCb1 = (next_p->no - next_C) < next_C ? (next_p->no - next_C) : next_C;
                W4_PUSH(sbuf[s_slot], next_p->w_ddr + (size_t)next_C * next_p->strip,
                        nCb1 * next_p->strip, nCb1 * next_p->strip, nCb1 * next_p->strip, 1);
                out_pre->slot[1] = s_slot;
                out_pre->seq[1]  = *pushed - 1u;
                out_pre->count   = 2u;
            }
        }

        /* 2. Build fused 1-barrier HVX job: combine(s-1 or in_tail) + unpack(s+1 or next_p[0]) + optional quant */
        pjob.unp_cols = 0u;
        pjob.comb_Cb  = 0u;
        pjob.quant    = NULL;
        atomic_store_explicit(&pjob.comb_workers_done, 0u, memory_order_relaxed);

        int comb_active  = 0;
        uint32_t sc_comb = 0u;

        if (s > 0u) {
            const uint32_t po_slot = ((s - 1u) + o_base) & 1u;
            if (ddr_out && out_valid[po_slot]) {
                st->wait_pcycles += moe_wait(dq, popped, out_seq[po_slot]);
                out_valid[po_slot] = 0;
            }
            const size_t p_stride = (size_t)moe_out_pitch(R64) * prev_Cb * OXN_W8A8_OUT_BYTES;
            pjob.comb_out0       = out_slot[po_slot];
            pjob.comb_out1       = pjob.comb_out0 + p_stride;
            pjob.comb_act_pa     = act_pa;
            pjob.comb_wt_sc      = wt_sc[sc_prev];
            pjob.comb_dst        = vtcm_out ? vtcm_out : (uint8_t *)obuf[po_slot];
            pjob.comb_mode       = vtcm_out ? comb_mode : W4A8_COMB_TILES;
            pjob.comb_merge_amax = (s > 1u) ? 1u : 0u;
            pjob.comb_R          = R;
            pjob.comb_R64        = R64;
            pjob.comb_Cb         = prev_Cb;
            pjob.comb_ycol      = ycol;
            pjob.comb_dst_stride = vtcm_out ? no : C;
            pjob.comb_c0         = vtcm_out ? (prev_cb * C) : 0u;
            atomic_store_explicit(&pjob.next_comb, 0u, memory_order_relaxed);
            comb_active = 1;
            sc_comb     = sc_prev;
        } else if (in_tail && in_tail->valid) {
            if (in_tail->ddr_out && in_tail->obuf_valid) {
                st->wait_pcycles += moe_wait(dq, popped, in_tail->obuf_seq);
            }
            const size_t p_stride = (size_t)moe_out_pitch(in_tail->R64) * in_tail->Cb * OXN_W8A8_OUT_BYTES;
            pjob.comb_out0       = out_slot[in_tail->o_slot];
            pjob.comb_out1       = pjob.comb_out0 + p_stride;
            pjob.comb_act_pa     = in_tail->act_pa;
            pjob.comb_wt_sc      = wt_sc[in_tail->sc_slot];
            pjob.comb_dst        = in_tail->vtcm_out ? in_tail->vtcm_out : (uint8_t *)obuf[in_tail->o_slot];
            pjob.comb_mode       = in_tail->vtcm_out ? in_tail->comb_mode : W4A8_COMB_TILES;
            pjob.comb_merge_amax = 0u;
            pjob.comb_R          = in_tail->R;
            pjob.comb_R64        = in_tail->R64;
            pjob.comb_Cb         = in_tail->Cb;
            pjob.comb_ycol      = ycol;
            pjob.comb_dst_stride = in_tail->vtcm_out ? in_tail->no : in_tail->C;
            pjob.comb_c0         = in_tail->vtcm_out ? (in_tail->cb * in_tail->C) : 0u;
            atomic_store_explicit(&pjob.next_comb, 0u, memory_order_relaxed);
            comb_active = 1;
            sc_comb     = in_tail->sc_slot;
        }

        const uint32_t sc_next = comb_active ? (3u - sc_cur - sc_comb) : ((sc_cur + 1u) % 3u);
        int defer_unp          = 0;
        uint32_t defer_nCb     = 0u;
        uint32_t defer_ns_slot = 0u;
        uint32_t defer_nw_slot = 0u;

        if (s + 1u < n_steps) {
            const uint32_t ncb     = s + 1u;
            const uint32_t nCb     = (no - ncb * C) < C ? (no - ncb * C) : C;
            const uint32_t ns_slot = s_slot ^ 1u;
            const uint32_t nw_slot = w_slot ^ 1u;
            if (moe_dma_ready(dq, popped, s_seq[ns_slot])) {
                pjob.unp_wbuf     = wbuf[nw_slot];
                pjob.unp_wt_sc    = wt_sc[sc_next];
                pjob.unp_wt_bias2 = wt_bias2[nw_slot];
                pjob.unp_sbuf     = sbuf[ns_slot];
                pjob.unp_cols     = nCb;
                pjob.unp_nkt      = nkt;
                pjob.unp_strip    = strip;
                pjob.unp_shift    = shift;
                atomic_store_explicit(&pjob.next_unp, 0u, memory_order_relaxed);
            } else {
                defer_unp     = 1;
                defer_nCb     = nCb;
                defer_ns_slot = ns_slot;
                defer_nw_slot = nw_slot;
            }
        } else if (use_pool && next_p && next_n_steps > 0u &&
                   out_pre && out_pre->count >= 1u) {
            if (moe_dma_ready(dq, popped, out_pre->seq[0])) {
                const uint32_t next_w   = w_slot ^ 1u;
                const uint32_t nCb0     = next_p->no < next_C ? next_p->no : next_C;
                const uint32_t next_nkt = next_p->nb; /* for W4A8 next_p->nb stores K_next / 32 */
                pjob.unp_wbuf     = wbuf[next_w];
                pjob.unp_wt_sc    = wt_sc[sc_next];
                pjob.unp_wt_bias2 = wt_bias2[next_w];
                pjob.unp_sbuf     = sbuf[out_pre->slot[0]];
                pjob.unp_cols     = nCb0;
                pjob.unp_nkt      = next_nkt;
                pjob.unp_strip    = next_p->strip;
                pjob.unp_shift    = w4a8_shift_for_k(kind, next_nkt * 32u);
                atomic_store_explicit(&pjob.next_unp, 0u, memory_order_relaxed);
                next_deq_pending = 1;
                next_deq_w_slot  = next_w;
                next_deq_sc_slot = sc_next;
            }
        }

        if (q_raw_pushed && quant_total_quads > 0u && quant_done_quads < quant_total_quads &&
            (!q_has_raw_seq || moe_dma_ready(dq, popped, q_raw_seq))) {
            const uint32_t rem_steps = (n_steps - s) + q_extra_steps;
            const uint32_t rem_quads = quant_total_quads - quant_done_quads;
            uint32_t step_quads;
            if (pjob.comb_Cb == 0u && rem_steps >= 2u) {
                /* Step 0 has ZERO combine work: front-load ~2x quant share so later steps
                 * (especially the final step unpacking Gate(e+1)[0]) have minimal quant load! */
                const uint32_t denom = (rem_steps >= 3u) ? rem_steps : 2u;
                step_quads = (2u * rem_quads + denom - 1u) / denom;
            } else {
                /* Reserve final step for heavy next-expert Gate[0] unpack when >= 2 steps remain */
                const uint32_t eff_steps = (rem_steps >= 2u && next_p && next_n_steps > 0u)
                    ? (rem_steps - 1u) : rem_steps;
                step_quads = (rem_quads + eff_steps - 1u) / eff_steps;
            }
            step_quads = (step_quads + 3u) & ~3u; /* balance equally across all 4 HVX workers! */
            if (step_quads < 4u) step_quads = 4u;
            uint32_t new_limit = quant_done_quads + step_quads;
            if (new_limit > quant_total_quads || rem_steps == 1u) new_limit = quant_total_quads;
            atomic_store_explicit(&quant_opt->job->next_quad, quant_done_quads, memory_order_relaxed);
            quant_opt->job->quant_limit = new_limit;
            pjob.quant                  = quant_opt->job;
            quant_done_quads            = new_limit;
        }

        const int has_hvx_work = (pjob.unp_cols > 0u || pjob.comb_Cb > 0u || pjob.quant != NULL);
        if (has_hvx_work) {
            if (use_pool) {
                oxn_hvx_pool_submit(pool, moe_w4a8_pipe_worker, &pjob);
                pool_busy = 1;
            } else {
                const uint64_t d0 = moe_cycles();
                moe_w4a8_pipe_work(&pjob, 0u);
                asm volatile("syncht" ::: "memory");
                st->deq_pcycles += moe_cycles() - d0;
            }
        }

        /* 3. Push next-expert raw_buf UDMA: at s == 0 in Down (since gbuf overlay on raw_buf is now
         *    100% dead and Down overlaps both raw_buf UDMA and raw_buf->act_ub quant!), or at tail
         *    step in gate_only mode. */
        const int want_push_act = push_next_act_early ? (s == 0u) : (s + 1u == n_steps);
        if (want_push_act && next_p && !next_act_pushed) {
            if (next_p->next_abuf) {
                W4_PUSH(next_p->next_abuf, next_p->next_x,
                        next_p->next_x_bytes, next_p->next_x_bytes, next_p->next_x_bytes, 1);
                q_raw_seq     = *pushed - 1u;
                q_has_raw_seq = 1;
                q_raw_pushed  = 1;
                if (out_next_act_seq) *out_next_act_seq = q_raw_seq;
                if (out_has_next_act) *out_has_next_act = 1;
                next_act_pushed = 1;
            } else if (next_p->next_raw_buf) {
                if (next_p->has_next_idx_seq) {
                    st->wait_pcycles += moe_wait(dq, popped, next_p->next_idx_seq);
                }
                uint32_t gseq = 0u;
                int gpushed   = 0;
                int grc = moe_push_gather_rows_ex(dq, pushed, popped,
                                                  next_p->next_raw_buf,
                                                  next_p->gather_x_base,
                                                  next_p->gather_x_cap,
                                                  next_p->next_idx_vtcm,
                                                  next_p->next_idx_l1,
                                                  next_p->next_n_rows,
                                                  next_p->gather_row_bytes,
                                                  next_p->gather_dst_row_bytes ? next_p->gather_dst_row_bytes : next_p->gather_row_bytes,
                                                  next_p->gather_skip_base,
                                                  next_p->gather_skip_end,
                                                  &gseq, &gpushed, st);
                if (grc) {
                    if (pool_busy) oxn_hvx_pool_wait(pool);
                    return grc;
                }
                q_raw_seq     = gseq;
                q_has_raw_seq = gpushed;
                q_raw_pushed  = 1;
                if (out_next_act_seq) *out_next_act_seq = gseq;
                if (out_has_next_act) *out_has_next_act = gpushed;
                next_act_pushed = 1;
            }
        }

        /* 4. T0 runs HMX INT8xINT8 2-pass prebuilt-bias dot overlapped with 4xHVX pool! */
        {
            const uint64_t h0 = moe_cycles();
            const size_t stride_p = (size_t)moe_out_pitch(R64) * Cb * OXN_W8A8_OUT_BYTES;
            uint8_t *o0 = out_slot[o_slot];
            uint8_t *o1 = o0 + stride_p;
            moe_w4a8_dot_block_2pass_prebias(o0, o1, act_ub, wbuf[w_slot], wt_bias2[w_slot],
                                             R64, Cb, nkt);
            asm volatile("syncht" ::: "memory");
            st->hmx_pcycles += moe_cycles() - h0;
        }

        /* 5. Push async DDR writeback as soon as combine finishes (BEFORE waiting on unpack/quant!) */
        const int push_prev_obuf = (s > 0u && ddr_out != NULL);
        const int push_tail_obuf = (s == 0u && in_tail && in_tail->valid && in_tail->ddr_out != NULL);
        if (push_prev_obuf || push_tail_obuf) {
            if (pool_busy) {
                const uint64_t d0 = moe_cycles();
                if (t0_hvx) {
                    moe_w4a8_pipe_work(&pjob, t0_tid);
                    asm volatile("syncht" ::: "memory");
                    oxn_hvx_pool_wait(pool);
                    pool_busy = 0;
                } else {
                    const uint32_t nw = pool->active_workers;
                    while (atomic_load_explicit(&pjob.comb_workers_done, memory_order_acquire) < nw) {
                    }
                    asm volatile("syncht" ::: "memory");
                }
                st->deq_pcycles += moe_cycles() - d0;
            }
            if (push_prev_obuf) {
                const uint32_t po_slot = ((s - 1u) + o_base) & 1u;
                int wrc = moe_w4a8_push_obuf(dq, ycol, pushed, popped, ddr_out, obuf[po_slot],
                                             prev_cb, C, prev_Cb, no, R, st);
                if (wrc) {
                    if (pool_busy) oxn_hvx_pool_wait(pool);
                    return wrc;
                }
                out_seq[po_slot]   = *pushed - 1u;
                out_valid[po_slot] = 1;
            } else {
                int wrc = moe_w4a8_push_obuf(dq, ycol, pushed, popped, in_tail->ddr_out, obuf[in_tail->o_slot],
                                             in_tail->cb, in_tail->C, in_tail->Cb, in_tail->no, in_tail->R, st);
                if (wrc) {
                    if (pool_busy) oxn_hvx_pool_wait(pool);
                    return wrc;
                }
                if (out_tail_obuf_seq) *out_tail_obuf_seq = *pushed - 1u;
                if (out_tail_has_obuf) *out_tail_has_obuf = 1;
            }
        }

        /* 6. If step s+1 unpack was deferred (DMA was in flight at step start), finish it now
         *    after HMX step s has overlapped most/all of the weight fetch! */
        if (defer_unp) {
            if (pool_busy) {
                const uint64_t d0 = moe_cycles();
                if (t0_hvx) {
                    moe_w4a8_pipe_work(&pjob, t0_tid);
                    asm volatile("syncht" ::: "memory");
                }
                oxn_hvx_pool_wait(pool);
                pool_busy = 0;
                st->deq_pcycles += moe_cycles() - d0;
            }
            st->wait_pcycles += moe_wait(dq, popped, s_seq[defer_ns_slot]);
            const uint64_t d0 = moe_cycles();
            pjob.unp_wbuf     = wbuf[defer_nw_slot];
            pjob.unp_wt_sc    = wt_sc[sc_next];
            pjob.unp_wt_bias2 = wt_bias2[defer_nw_slot];
            pjob.unp_sbuf     = sbuf[defer_ns_slot];
            pjob.unp_cols     = defer_nCb;
            pjob.unp_nkt      = nkt;
            pjob.unp_strip    = strip;
            pjob.unp_shift    = shift;
            pjob.comb_Cb      = 0u;
            pjob.quant        = NULL;
            atomic_store_explicit(&pjob.next_unp, 0u, memory_order_relaxed);
            if (use_pool) {
                oxn_hvx_pool_submit(pool, moe_w4a8_pipe_worker, &pjob);
                if (t0_hvx) {
                    moe_w4a8_pipe_work(&pjob, t0_tid);
                    asm volatile("syncht" ::: "memory");
                }
                oxn_hvx_pool_wait(pool);
            } else {
                moe_w4a8_pipe_work(&pjob, 0u);
                asm volatile("syncht" ::: "memory");
            }
            st->deq_pcycles += moe_cycles() - d0;
        } else if (pool_busy && s + 1u == n_steps) {
            const uint64_t d0 = moe_cycles();
            if (t0_hvx) {
                moe_w4a8_pipe_work(&pjob, t0_tid);
                asm volatile("syncht" ::: "memory");
            }
            oxn_hvx_pool_wait(pool);
            pool_busy = 0;
            st->deq_pcycles += moe_cycles() - d0;
        }

        prev_cb = cb;
        prev_Cb = Cb;
        if (s + 1u < n_steps) {
            sc_prev = sc_cur;
            sc_cur  = sc_next;
        }
        st->steps++;
    }

    /* Final combine for step n_steps - 1: either defer to next stage's step 0 (zero barrier!)
     * or flush synchronously when required (gate_only, final Down). */
    {
        const uint32_t last_s  = n_steps - 1u;
        const uint32_t lo_slot = (last_s + o_base) & 1u;
        if (out_tail) {
            out_tail->valid            = 1;
            out_tail->o_slot           = lo_slot;
            out_tail->sc_slot          = sc_cur;
            out_tail->act_pa           = act_pa;
            out_tail->vtcm_out         = vtcm_out;
            out_tail->comb_mode        = comb_mode;
            out_tail->ddr_out          = ddr_out;
            out_tail->R                = R;
            out_tail->R64              = R64;
            out_tail->cb               = prev_cb;
            out_tail->C                = C;
            out_tail->Cb               = prev_Cb;
            out_tail->no               = no;
            out_tail->obuf_seq         = out_seq[lo_slot];
            out_tail->obuf_valid       = out_valid[lo_slot];
            out_tail->had_prev_up_step = (n_steps > 1u) ? 1 : 0;
        } else {
            if (ddr_out && out_valid[lo_slot]) {
                st->wait_pcycles += moe_wait(dq, popped, out_seq[lo_slot]);
                out_valid[lo_slot] = 0;
            }
            const size_t p_stride = (size_t)moe_out_pitch(R64) * prev_Cb * OXN_W8A8_OUT_BYTES;
            pjob.unp_cols        = 0u;
            pjob.quant           = NULL;
            pjob.comb_out0       = out_slot[lo_slot];
            pjob.comb_out1       = pjob.comb_out0 + p_stride;
            pjob.comb_act_pa     = act_pa;
            pjob.comb_wt_sc      = wt_sc[sc_cur];
            pjob.comb_dst        = vtcm_out ? vtcm_out : (uint8_t *)obuf[lo_slot];
            pjob.comb_mode       = vtcm_out ? comb_mode : W4A8_COMB_TILES;
            pjob.comb_merge_amax = (n_steps > 1u) ? 1u : 0u;
            pjob.comb_R          = R;
            pjob.comb_R64        = R64;
            pjob.comb_Cb         = prev_Cb;
            pjob.comb_ycol      = ycol;
            pjob.comb_dst_stride = vtcm_out ? no : C;
            pjob.comb_c0         = vtcm_out ? (prev_cb * C) : 0u;
            atomic_store_explicit(&pjob.next_comb, 0u, memory_order_relaxed);

            const uint64_t d0 = moe_cycles();
            if (use_pool) {
                oxn_hvx_pool_submit(pool, moe_w4a8_pipe_worker, &pjob);
                if (t0_hvx) {
                    moe_w4a8_pipe_work(&pjob, t0_tid);
                    asm volatile("syncht" ::: "memory");
                }
                oxn_hvx_pool_wait(pool);
            } else {
                moe_w4a8_pipe_work(&pjob, 0u);
                asm volatile("syncht" ::: "memory");
            }
            st->deq_pcycles += moe_cycles() - d0;

            if (ddr_out) {
                int wrc = moe_w4a8_push_obuf(dq, ycol, pushed, popped, ddr_out, obuf[lo_slot],
                                             prev_cb, C, prev_Cb, no, R, st);
                if (wrc) return wrc;
            }
        }
    }

    if (next_deq_pending) {
        out_pre->deq_ready = 1u;
        out_pre->w_slot    = next_deq_w_slot;
        out_pre->sc_slot   = next_deq_sc_slot;
    }
    if (quant_opt) {
        quant_opt->raw_seq     = q_raw_seq;
        quant_opt->has_raw_seq = q_has_raw_seq;
        quant_opt->raw_pushed  = q_raw_pushed;
        quant_opt->done_quads  = quant_done_quads;
        if (quant_opt->out_done) {
            *quant_opt->out_done = (quant_total_quads > 0u && quant_done_quads >= quant_total_quads) ? 1 : 0;
        }
    }
#undef W4_PUSH
    return 0;
}

#define W4A8_PREQ_MAX_TOKS 3072u
#define W4A8_USED_MAX_TOKS 4096u

static uint16_t g_w4a8_preq_sc[W4A8_PREQ_MAX_TOKS] __attribute__((aligned(128)));
static uint32_t g_w4a8_used_bits[W4A8_USED_MAX_TOKS / 32u] __attribute__((aligned(128)));

struct w4a8_vtcm_view {
    uint32_t  R_cap;
    uint32_t  C_gu;
    uint32_t  C_dn;
    int       dbl_abuf;
    int       overlay_rg;
    int       no_raw;
    uint32_t  vtcm_used;
    uint8_t  *act_ub[2];
    uint64_t *act_pa[2];
    uint16_t *raw_buf;
    uint8_t  *gbuf;
    uint8_t  *mid_ub;
    uint8_t  *sbuf[2];
    int8_t   *wbuf[2];
    uint16_t *wt_sc[3];
    uint32_t *wt_bias2[2];
    uint8_t  *out_slot[2];
    uint16_t *obuf[2];
};

static inline uint32_t w4a8_view_score(const struct w4a8_vtcm_view *v) {
    return (v->C_gu << 12)
         | ((uint32_t)(v->dbl_abuf != 0) << 10)
         | (v->C_dn << 2)
         | ((uint32_t)(v->overlay_rg == 0) << 0);
}

static inline uint64_t w4a8_vtcm_need_view(uint32_t kind, uint32_t K, uint32_t FF,
                                           uint32_t R_cap, uint32_t C_gu, uint32_t C_dn,
                                           int dbl_abuf, int overlay_rg, int no_raw) {
    const uint32_t r64_cap  = (R_cap + 1u) >> 1;
    const uint32_t nkt_k    = K / 32u;
    const uint32_t nkt_ff   = FF / 32u;
    const uint32_t c_max    = C_dn > C_gu ? C_dn : C_gu;
    const uint32_t gu_strip = oxn_moe_strip32_bytes(kind, K);
    const uint32_t dn_strip = oxn_moe_strip32_bytes(kind, FF);
    const uint32_t act_ub   = au2048(r64_cap * nkt_k * OXN_W8A8_ACT_BYTES);
    const uint32_t raw_row  = ((2u * K) & 4095u) == 0u ? (2u * K + 128u) : (2u * K);
    const uint32_t raw_sz   = no_raw ? 0u : au2048(R_cap * 32u * raw_row);
    const uint32_t gbuf_sz  = au2048(r64_cap * (nkt_ff * 4096u + 2048u));
    const uint64_t rg_sz    = (overlay_rg && !no_raw)
        ? (uint64_t)(raw_sz > gbuf_sz ? raw_sz : gbuf_sz)
        : ((uint64_t)raw_sz + (uint64_t)gbuf_sz);
    const uint32_t mid_ub   = au2048(r64_cap * nkt_ff * OXN_W8A8_ACT_BYTES);
    const uint32_t s_max    = (C_gu * gu_strip > C_dn * dn_strip) ? (C_gu * gu_strip) : (C_dn * dn_strip);
    const uint32_t s_blk_sz = au2048(s_max + 128u);
    const uint32_t w_gu     = C_gu * nkt_k * OXN_W8A8_WT_BYTES;
    const uint32_t w_dn     = C_dn * nkt_ff * OXN_W8A8_WT_BYTES;
    const uint32_t w_blk_sz = au2048(w_gu > w_dn ? w_gu : w_dn);
    const uint32_t sc_sz    = au2048(c_max * 128u);
    const uint32_t bias2_sz = au2048(c_max * 512u);
    const uint32_t out_s_sz = au2048(2u * moe_out_pitch(r64_cap) * c_max * OXN_W8A8_OUT_BYTES);
    const uint32_t o_blk_sz = au2048(R_cap * c_max * OXN_TB);
    const uint64_t n_act    = dbl_abuf ? 2ull : 1ull;
    return 8192ull
         + n_act * (uint64_t)act_ub
         + rg_sz + (uint64_t)mid_ub
         + 2ull * s_blk_sz + 2ull * w_blk_sz
         + 3ull * sc_sz + 2ull * bias2_sz
         + 2ull * out_s_sz + 2ull * o_blk_sz;
}

/* Wave 13B W4A8 VTCM view planner (priority: R_cap -> C_gu -> dbl_abuf -> C_dn -> overlay_rg=0).
 * Keeping C_dn and dbl_abuf ahead of overlay_rg=0 eliminates the 449-row C_dn=16->8 cliff at
 * 8 MiB VTCM AND allows independent short vs tall views inside the same DSP command! */
static int w4a8_plan_view(uint32_t kind, uint8_t *vtcm, uint32_t vtcm_budget,
                          uint64_t act_pa_buf[2][128],
                          uint32_t K, uint32_t FF, uint32_t max_r_target,
                          int want_dbl_hint, int no_raw,
                          struct w4a8_vtcm_view *v) {
    const uint32_t nkt_k  = K / 32u;
    const uint32_t nkt_ff = FF / 32u;
    const uint32_t row_bytes     = 2u * K;
    const uint32_t raw_row_bytes = (row_bytes & 4095u) == 0u ? (row_bytes + 128u) : row_bytes;
    const uint32_t C_gu_hi = (nkt_ff >= 16u) ? 8u : (nkt_ff < 4u ? nkt_ff : 4u);
    /* Keep two or more steps for the next projection's unpack overlap.
     * Larger strips amortize pool wakeups on short, heavily routed experts. */
    const int wide = max_r_target <= (nkt_ff >= 32u ? 2u : 4u);
    const uint32_t gu_wide = wide && nkt_ff >= 32u ? 16u : C_gu_hi;
    const uint32_t C_gu_lo = (nkt_ff < 4u) ? nkt_ff : 4u;
    const uint32_t C_dn_hi = (nkt_k >= 16u) ? 16u : (nkt_k >= 8u ? 8u : (nkt_k < 4u ? nkt_k : 4u));
    const uint32_t dn_wide = wide && nkt_k >= 64u ? 32u : C_dn_hi;
    const uint32_t C_dn_md = (C_dn_hi > 8u) ? 8u : C_dn_hi;
    const uint32_t C_dn_lo = (C_dn_md > 4u) ? 4u : C_dn_md;

    uint32_t R_cap = max_r_target < OXN_MOE_MAX_R_SLICE ? max_r_target : OXN_MOE_MAX_R_SLICE;
    uint32_t C_gu = C_gu_lo;
    uint32_t C_dn = C_dn_lo;
    int dbl_abuf   = 0;
    int overlay_rg = 0;
    int found_cfg  = 0;
    const int oi_max = no_raw ? 1 : 2;

    for (; R_cap >= 1u && !found_cfg; R_cap--) {
        const int want_dbl = (want_dbl_hint || max_r_target > R_cap) ? 1 : 0;
        const uint32_t cg_list[3] = { gu_wide, C_gu_hi, C_gu_lo };
        const uint32_t cd_list[4] = { dn_wide, C_dn_hi, C_dn_md, C_dn_lo };
        for (int gi = 0; gi < 3 && !found_cfg; gi++) {
            if (gi > 0 && cg_list[gi] == cg_list[gi - 1]) continue;
            for (int di = 0; di < 2 && !found_cfg; di++) {
                const int dbl_try = (di == 0) ? want_dbl : 0;
                if (di == 1 && want_dbl == 0) continue;
                for (int ci = 0; ci < 4 && !found_cfg; ci++) {
                    if (ci > 0 && cd_list[ci] == cd_list[ci - 1]) continue;
                    for (int oi = 0; oi < oi_max && !found_cfg; oi++) {
                        if (w4a8_vtcm_need_view(kind, K, FF, R_cap, cg_list[gi], cd_list[ci],
                                                dbl_try, oi, no_raw) <= (uint64_t)vtcm_budget) {
                            C_gu       = cg_list[gi];
                            C_dn       = cd_list[ci];
                            dbl_abuf   = dbl_try;
                            overlay_rg = oi;
                            found_cfg  = 1;
                        }
                    }
                }
            }
        }
        if (found_cfg) break;
    }
    if (!found_cfg) return 0;

    uint8_t *p = vtcm + 8192u;
    const uint32_t r64_cap  = (R_cap + 1u) >> 1;
    const uint32_t c_max    = C_dn > C_gu ? C_dn : C_gu;
    const uint32_t gu_strip = oxn_moe_strip32_bytes(kind, K);
    const uint32_t dn_strip = oxn_moe_strip32_bytes(kind, FF);
    const uint32_t act_ub_s = au2048(r64_cap * nkt_k * OXN_W8A8_ACT_BYTES);
    const uint32_t raw_sz   = no_raw ? 0u : au2048(R_cap * 32u * raw_row_bytes);
    const uint32_t gbuf_sz  = au2048(r64_cap * (nkt_ff * 4096u + 2048u));
    const uint32_t rg_sz    = raw_sz > gbuf_sz ? raw_sz : gbuf_sz;
    const uint32_t mid_ub_s = au2048(r64_cap * nkt_ff * OXN_W8A8_ACT_BYTES);
    const uint32_t s_max    = (C_gu * gu_strip > C_dn * dn_strip) ? (C_gu * gu_strip) : (C_dn * dn_strip);
    const uint32_t s_blk_sz = au2048(s_max + 128u);
    const uint32_t w_gu     = C_gu * nkt_k * OXN_W8A8_WT_BYTES;
    const uint32_t w_dn     = C_dn * nkt_ff * OXN_W8A8_WT_BYTES;
    const uint32_t w_blk_sz = au2048(w_gu > w_dn ? w_gu : w_dn);
    const uint32_t sc_sz    = au2048(c_max * 128u);
    const uint32_t bias2_sz = au2048(c_max * 512u);
    const uint32_t out_s_sz = au2048(2u * moe_out_pitch(r64_cap) * c_max * OXN_W8A8_OUT_BYTES);
    const uint32_t o_blk_sz = au2048(R_cap * c_max * OXN_TB);

    v->R_cap      = R_cap;
    v->C_gu       = C_gu;
    v->C_dn       = C_dn;
    v->dbl_abuf   = dbl_abuf;
    v->overlay_rg = overlay_rg;
    v->no_raw     = no_raw;
    v->act_pa[0]  = act_pa_buf[0];
    v->act_pa[1]  = dbl_abuf ? act_pa_buf[1] : act_pa_buf[0];

    v->act_ub[0]  = p;                                    p += act_ub_s;
    if (dbl_abuf) {
        v->act_ub[1] = p;                                 p += act_ub_s;
    } else {
        v->act_ub[1] = v->act_ub[0];
    }
    if (no_raw) {
        v->raw_buf = NULL;
        v->gbuf    = p;                                   p += gbuf_sz;
    } else if (overlay_rg) {
        v->raw_buf = (uint16_t *)p;
        v->gbuf    = p;                                   p += rg_sz;
    } else {
        v->raw_buf = (uint16_t *)p;                       p += raw_sz;
        v->gbuf    = p;                                   p += gbuf_sz;
    }
    v->mid_ub      = p;                                   p += mid_ub_s;
    v->sbuf[0]     = p;                                   p += s_blk_sz;
    v->sbuf[1]     = p;                                   p += s_blk_sz;
    v->wbuf[0]     = (int8_t *)p;                         p += w_blk_sz;
    v->wbuf[1]     = (int8_t *)p;                         p += w_blk_sz;
    v->wt_sc[0]    = (uint16_t *)p;                       p += sc_sz;
    v->wt_sc[1]    = (uint16_t *)p;                       p += sc_sz;
    v->wt_sc[2]    = (uint16_t *)p;                       p += sc_sz;
    v->wt_bias2[0] = (uint32_t *)p;                       p += bias2_sz;
    v->wt_bias2[1] = (uint32_t *)p;                       p += bias2_sz;
    v->out_slot[0] = p;                                   p += out_s_sz;
    v->out_slot[1] = p;                                   p += out_s_sz;
    v->obuf[0]     = (uint16_t *)p;                       p += o_blk_sz;
    v->obuf[1]     = (uint16_t *)p;                       p += o_blk_sz;
    v->vtcm_used   = (uint32_t)(p - vtcm);
    return (v->vtcm_used <= vtcm_budget) ? 1 : 0;
}

struct w4a8_tok_scan {
    uint32_t min_tok;
    uint32_t max_tok;
    uint32_t n_unique;
    uint32_t total_rows;
    int      overflow_bits;
};

/* Pure scalar + UDMA scan of tok_idx across descs[e_start..e_end): populates g_w4a8_used_bits
 * and computes exact [min_tok..max_tok], unique token count, and total active gathered rows.
 * Uses vtcm_scratch (at least 64 KiB) temporarily before compute starts. */
static int w4a8_scan_tokens(dma_queue *dq, uint32_t *pushed, uint32_t *popped,
                            uint8_t *vtcm_scratch, uint32_t scratch_bytes,
                            const struct oxn_moe_desc *descs, uint32_t e_start, uint32_t e_end,
                            const uint8_t *desc_ddr, uint32_t flags, uint32_t max_tok_x,
                            struct w4a8_tok_scan *out, struct oxn_gemm_stats *st) {
    memset(g_w4a8_used_bits, 0, sizeof(g_w4a8_used_bits));
    out->min_tok       = 0xffffffffu;
    out->max_tok       = 0u;
    out->n_unique      = 0u;
    out->total_rows    = 0u;
    out->overflow_bits = 0;

    uint16_t idx_l1[OXN_MOE_MAX_R_SLICE * 32u] __attribute__((aligned(8)));
    const uint32_t ring_cap = dma_queue_capacity(dq);
    uint32_t e = e_start;
    while (e < e_end) {
        /* Batch as many descriptors' tok_idx UDMAs as fit into vtcm_scratch & DMA ring */
        uint32_t off = 0u;
        uint32_t e_batch_end = e;
        uint32_t last_seq = 0u;
        int any_pushed = 0;
        const uint32_t max_batch = (ring_cap > 8u) ? (ring_cap - 6u) : 4u;
        uint32_t n_pushed = 0u;
        while (e_batch_end < e_end && n_pushed < max_batch) {
            const struct oxn_moe_desc d = descs[e_batch_end];
            const uint32_t rt = oxn_moe_desc_rtiles(d.r_tiles, flags);
            uint32_t ib = rt * 64u;
            if (off + ib > scratch_bytes) break;
            /* The host normally packs adjacent index lists. Fetch each contiguous
             * run once, retaining the individual descriptor bounds checks below. */
            while (e_batch_end + 1u < e_end) {
                const struct oxn_moe_desc next = descs[e_batch_end + 1u];
                const uint32_t nb = oxn_moe_desc_rtiles(next.r_tiles, flags) * 64u;
                if ((uint64_t)d.x_off + ib != next.x_off ||
                    off + ib + nb > scratch_bytes || ib + nb > DMA_SAFE_CHUNK_SIZE) break;
                ib += nb;
                e_batch_end++;
            }
            if (!dma_queue_push(dq, dma_make_data(vtcm_scratch + off, desc_ddr + d.x_off),
                                ib, ib, ib, 1)) {
                return OXN_GEMM_EDMA;
            }
            last_seq = (*pushed)++;
            any_pushed = 1;
            n_pushed++;
            off += ib;
            e_batch_end++;
        }
        if (any_pushed) {
            st->wait_pcycles += moe_wait(dq, popped, last_seq);
        }
        uint32_t roff = 0u;
        for (uint32_t k = e; k < e_batch_end; ++k) {
            const uint32_t rt = oxn_moe_desc_rtiles(descs[k].r_tiles, flags);
            const uint32_t n_rows = rt * 32u;
            memcpy(idx_l1, vtcm_scratch + roff, (size_t)n_rows * sizeof(uint16_t));
            roff += rt * 64u;
            for (uint32_t i = 0; i < n_rows; ++i) {
                const uint16_t t = idx_l1[i];
                if (t == OXN_MOE_GATHER_PAD) continue;
                if ((uint32_t)t >= max_tok_x) return OXN_GEMM_EDIM;
                out->total_rows++;
                if ((uint32_t)t < out->min_tok) out->min_tok = (uint32_t)t;
                if ((uint32_t)t > out->max_tok) out->max_tok = (uint32_t)t;
                if ((uint32_t)t < W4A8_USED_MAX_TOKS) {
                    const uint32_t w = (uint32_t)t >> 5;
                    const uint32_t m = 1u << ((uint32_t)t & 31u);
                    if ((g_w4a8_used_bits[w] & m) == 0u) {
                        g_w4a8_used_bits[w] |= m;
                        out->n_unique++;
                    }
                } else {
                    out->overflow_bits = 1;
                }
            }
        }
        e = e_batch_end;
    }
    return 0;
}

/* Wave 13B: Double-buffered UDMA || 4xHVX once-per-token FP16 -> u8 + FP16 scale pre-quantization.
 * Streams active tokens in [tok_base .. tok_base + preq_cap) in 32-row chunks into temporary
 * VTCM scratch [vtcm+8192 .. preq_ub) and populates preq_ub + preq_sc with exact Wave 13A bits! */
static int w4a8_run_prequant_pass(dma_queue *dq, uint32_t *pushed, uint32_t *popped,
                                  struct oxn_hvx_pool *pool, int use_pool, int t0_hvx,
                                  uint8_t *vtcm_scratch, uint32_t scratch_bytes,
                                  uint8_t *preq_ub, uint16_t *preq_sc,
                                  uint32_t preq_stride_b,
                                  const uint8_t *x_base, uint32_t K,
                                  uint32_t tok_base, uint32_t preq_cap,
                                  struct oxn_gemm_stats *st) {
    const uint32_t row_bytes     = 2u * K;
    const uint32_t raw_row_bytes = (row_bytes & 4095u) == 0u ? (row_bytes + 128u) : row_bytes;
    const uint32_t raw_row_elms  = raw_row_bytes >> 1;
    const uint32_t nb128         = K >> 7;
    const int is_strided         = (raw_row_bytes != row_bytes);

    uint32_t chunk_max = 32u;
    if (2u * au2048(chunk_max * raw_row_bytes) > scratch_bytes) chunk_max = 16u;
    if (2u * au2048(chunk_max * raw_row_bytes) > scratch_bytes) return OXN_GEMM_EVTCM;
    const uint32_t chunk_sz = au2048(chunk_max * raw_row_bytes);
    uint16_t *stage[2] = { (uint16_t *)vtcm_scratch, (uint16_t *)(vtcm_scratch + chunk_sz) };

    uint16_t chunk_tok[2][32]  __attribute__((aligned(8)));
    uint16_t chunk_slot[2][32] __attribute__((aligned(8)));
    uint32_t chunk_n[2]   = { 0u, 0u };
    uint32_t chunk_seq[2] = { 0u, 0u };
    int      chunk_has[2] = { 0, 0 };

    const uint32_t ring_cap = dma_queue_capacity(dq);
    const uint32_t tok_end  = tok_base + preq_cap;
    uint32_t cur_t = tok_base;

    /* Helper macro: fill slot `sl` with up to `chunk_max` active tokens & push coalesced UDMAs */
#define PREQ_FETCH_CHUNK(sl) do { \
    uint32_t _n = 0u; \
    while (cur_t < tok_end && _n < chunk_max) { \
        if (cur_t < W4A8_USED_MAX_TOKS) { \
            const uint32_t _w = g_w4a8_used_bits[cur_t >> 5]; \
            if (_w == 0u) { cur_t = (cur_t + 32u) & ~31u; continue; } \
            if ((_w & (1u << (cur_t & 31u))) == 0u) { cur_t++; continue; } \
        } \
        chunk_tok[(sl)][_n]  = (uint16_t)cur_t; \
        chunk_slot[(sl)][_n] = (uint16_t)(cur_t - tok_base); \
        _n++; \
        cur_t++; \
    } \
    chunk_n[(sl)]   = _n; \
    chunk_has[(sl)] = 0; \
    uint32_t _i = 0u; \
    while (_i < _n) { \
        const uint32_t _t0 = chunk_tok[(sl)][_i]; \
        uint32_t _run = 1u; \
        while (_i + _run < _n && chunk_tok[(sl)][_i + _run] == (uint16_t)(_t0 + _run) && \
               (size_t)(_run + 1u) * raw_row_bytes <= DMA_SAFE_CHUNK_SIZE) { \
            _run++; \
        } \
        if (ring_cap > 4u && (*pushed - *popped) >= ring_cap - 4u) { \
            st->wait_pcycles += moe_wait(dq, popped, *popped); \
        } \
        uint8_t *_dst       = (uint8_t *)stage[(sl)] + (size_t)_i * raw_row_bytes; \
        const uint8_t *_src = x_base + (size_t)_t0 * row_bytes; \
        if (!is_strided || _run == 1u) { \
            const uint32_t _nb = _run * row_bytes; \
            if (!dma_queue_push(dq, dma_make_data(_dst, _src), _nb, _nb, _nb, 1)) { \
                return OXN_GEMM_EDMA; \
            } \
        } else { \
            if (!dma_queue_push(dq, dma_make_data(_dst, _src), raw_row_bytes, row_bytes, row_bytes, _run)) { \
                return OXN_GEMM_EDMA; \
            } \
        } \
        chunk_seq[(sl)] = (*pushed)++; \
        chunk_has[(sl)] = 1; \
        _i += _run; \
    } \
} while (0)

    uint32_t sl = 0u;
    PREQ_FETCH_CHUNK(0u);
    while (chunk_n[sl] > 0u) {
        const uint32_t nsl = sl ^ 1u;
        PREQ_FETCH_CHUNK(nsl);
        if (chunk_has[sl]) {
            st->wait_pcycles += moe_wait(dq, popped, chunk_seq[sl]);
        }
        const uint64_t q0 = moe_cycles();
        struct moe_w4a8_prequant_job pqj;
        pqj.preq_ub       = preq_ub;
        pqj.preq_sc       = preq_sc;
        pqj.src_fp16      = stage[sl];
        pqj.slot_idx      = chunk_slot[sl];
        pqj.n_rows        = chunk_n[sl];
        pqj.src_row_elms  = raw_row_elms;
        pqj.preq_stride_b = preq_stride_b;
        pqj.nb128         = nb128;
        atomic_init(&pqj.next_row, 0u);
        if (use_pool) {
            oxn_hvx_pool_submit(pool, moe_w4a8_prequant_worker, &pqj);
            if (t0_hvx) {
                moe_w4a8_prequant_work(&pqj);
                asm volatile("syncht" ::: "memory");
            }
            oxn_hvx_pool_wait(pool);
        } else {
            moe_w4a8_prequant_work(&pqj);
            asm volatile("syncht" ::: "memory");
        }
        st->deq_pcycles += moe_cycles() - q0;
        sl = nsl;
    }
#undef PREQ_FETCH_CHUNK
    if (*popped < *pushed) st->wait_pcycles += moe_wait(dq, popped, *pushed - 1u);
    return 0;
}

static int oxn_moe_w4a8_run(uint8_t *vtcm, uint32_t vtcm_bytes, dma_queue *dq,
                            struct oxn_hvx_pool *pool,
                            const uint8_t *x_base, uint32_t x_cap,
                            const uint8_t *w_base, uint32_t w_cap,
                            const struct oxn_moe_slot *slots, uint32_t n_slots,
                            uint8_t *y_base, uint32_t y_cap,
                            const uint8_t *desc_ddr, uint32_t d_cap,
                            uint32_t K, uint32_t FF, uint32_t E,
                            uint32_t gate_kind, uint32_t down_kind, uint32_t flags,
                            struct oxn_gemm_stats *st) {
    const uint64_t t_begin = moe_cycles();
    memset(st, 0, sizeof(*st));

    const uint32_t gate_only        = (flags & OXN_MOE_F_GATE_ONLY) != 0u;
    const uint32_t per_expert_wslot = (flags & OXN_MOE_F_PER_EXPERT_WSLOT) != 0u;
    const uint32_t gather_rows      = (flags & OXN_MOE_F_GATHER_ROWS) != 0u;
    const uint32_t nkt_k            = K / 32u;
    const uint32_t nkt_ff           = FF / 32u;
    const uint32_t row_bytes        = 2u * K;
    const uint32_t raw_row_bytes    = (row_bytes & 4095u) == 0u ? (row_bytes + 128u) : row_bytes;
    const uint32_t raw_row_elms     = raw_row_bytes >> 1;
    const uint32_t gu_strip         = oxn_moe_strip32_bytes(gate_kind, K);
    const uint32_t dn_strip         = oxn_moe_strip32_bytes(down_kind, FF);
    const size_t gate_mat_bytes     = oxn_moe_matrix_bytes(gate_kind, FF, K);
    const size_t down_mat_bytes     = oxn_moe_matrix_bytes(down_kind, K, FF);
    const size_t exp_w_bytes        = gate_only
        ? gate_mat_bytes
        : (2u * gate_mat_bytes + down_mat_bytes);

    /* Fixed 8192 B VTCM header:
     *   [0..2047]    reserved / 2 KiB alignment pad
     *   [2048..4095] idx_buf[2] (2 x 1024 B UDMA landing)
     *   [4096..8191] descs (256 x 16 B = 4096 B)
     * All small scalar-read arrays (act_pa, mid_pa, amax_part, idx_l1) live in L1D/L2-cached
     * memory so HVX workers hit 1-cycle L1D cache instead of 25-cycle uncached scalar VTCM! */
    uint8_t *p = vtcm;
    p += 2048u;
    uint16_t *idx_buf[2]       = { (uint16_t *)p, (uint16_t *)(p + 1024u) }; p += 2048u;
    struct oxn_moe_desc *descs = (struct oxn_moe_desc *)p;

    uint64_t act_pa_buf[2][128] __attribute__((aligned(128)));
    uint64_t mid_pa_buf[128]    __attribute__((aligned(128)));
    uint64_t amax_part[128]     __attribute__((aligned(128)));
    uint16_t idx_l1_buf[2][OXN_MOE_MAX_R_SLICE * 32u] __attribute__((aligned(8)));

    /* UDMA descriptor array from DDR into VTCM */
    uint32_t pushed = 0u, popped = 0u;
    {
        const uint32_t d_bytes = au128(E * (uint32_t)sizeof(struct oxn_moe_desc));
        if ((uint64_t)E * sizeof(struct oxn_moe_desc) > d_cap) {
            return OXN_GEMM_EDIM;
        }
        const uint32_t copy_bytes = d_bytes <= d_cap ? d_bytes : (E * (uint32_t)sizeof(struct oxn_moe_desc));
        if (!dma_queue_push(dq, dma_make_data(descs, desc_ddr), copy_bytes, copy_bytes, copy_bytes, 1)) {
            return OXN_GEMM_EDMA;
        }
        pushed++;
        st->wait_pcycles += moe_wait(dq, &popped, pushed - 1u);
    }

    uint32_t max_r = 0u;
    const uint32_t desc_table_bytes = E * (uint32_t)sizeof(struct oxn_moe_desc);
    for (uint32_t e = 0; e < E; e++) {
        const struct oxn_moe_desc d = descs[e];
        const uint32_t r_tiles = oxn_moe_desc_rtiles(d.r_tiles, flags);
        if (!r_tiles || r_tiles > 16u || ((d.w_off | d.y_off) & 127u)) {
            return OXN_GEMM_EDIM;
        }
        const uint64_t y_sz = (uint64_t)r_tiles * (gate_only ? nkt_ff : nkt_k) * OXN_TB;
        if ((uint64_t)d.y_off + y_sz > y_cap) {
            return OXN_GEMM_EDIM;
        }
        if (gather_rows) {
            const uint64_t idx_sz = (uint64_t)r_tiles * 64u;
            if ((d.x_off & 63u) || d.x_off < desc_table_bytes || (uint64_t)d.x_off + idx_sz > d_cap) {
                return OXN_GEMM_EDIM;
            }
        } else {
            const uint64_t x_sz = (uint64_t)r_tiles * nkt_k * OXN_TB;
            if ((d.x_off & 127u) || (uint64_t)d.x_off + x_sz > x_cap) {
                return OXN_GEMM_EDIM;
            }
        }
        if (per_expert_wslot) {
            const uint32_t ws = d.r_tiles >> 16;
            if (!slots || ws >= n_slots || !slots[ws].va ||
                (uint64_t)d.w_off + exp_w_bytes > slots[ws].bytes) {
                return OXN_GEMM_EDIM;
            }
        } else if ((uint64_t)d.w_off + exp_w_bytes > w_cap) {
            return OXN_GEMM_EDIM;
        }
        if (r_tiles > max_r) max_r = r_tiles;
    }

    /* Wave 13B Discovery #1: Dual-View (Tall vs Short) W4A8 VTCM Planner!
     * Plan tall_view for max_r, then check whether shorter descriptors in the SAME command can
     * run with a strictly higher-throughput view (avoiding the 449-row C_dn/dbl/overlay cliff)
     * OR unlock full in-VTCM once-per-token activation pre-quantization! */
    struct w4a8_vtcm_view tall_view;
    if (!w4a8_plan_view(gate_kind, vtcm, vtcm_bytes, act_pa_buf, K, FF, max_r, (E > 1u) ? 1 : 0, 0, &tall_view)) {
        return OXN_GEMM_EVTCM;
    }
    /* A YCOL descriptor is one complete column-major rectangle. */
    if ((flags & OXN_MOE_F_YCOL) && tall_view.R_cap < max_r) return OXN_GEMM_EVTCM;
    const uint32_t tall_score = w4a8_view_score(&tall_view);

    struct w4a8_vtcm_view short_view;
    int      has_short_view = 0;
    uint32_t short_r_cut    = 0u;

    if (E > 1u && max_r > 1u) {
        uint32_t best_score = tall_score;
        uint32_t best_cut   = 0u;
        for (uint32_t r_try = 1u; r_try < max_r; ++r_try) {
            uint32_t cnt_le = 0u, max_le = 0u;
            for (uint32_t e = 0; e < E; ++e) {
                const uint32_t rt = oxn_moe_desc_rtiles(descs[e].r_tiles, flags);
                if (rt <= r_try) {
                    cnt_le++;
                    if (rt > max_le) max_le = rt;
                }
            }
            if (cnt_le == 0u) continue;
            struct w4a8_vtcm_view cand;
            if (w4a8_plan_view(gate_kind, vtcm, vtcm_bytes, act_pa_buf, K, FF, max_le,
                               (cnt_le > 1u) ? 1 : 0, 0, &cand) &&
                cand.R_cap >= max_le) {
                const uint32_t sc = w4a8_view_score(&cand);
                if (sc > best_score || (sc == best_score && best_cut > 0u && r_try > best_cut)) {
                    best_score = sc;
                    best_cut   = r_try;
                }
            }
        }
        if (best_cut > 0u) {
            uint32_t cnt_le = 0u, max_le = 0u;
            for (uint32_t e = 0; e < E; ++e) {
                const uint32_t rt = oxn_moe_desc_rtiles(descs[e].r_tiles, flags);
                if (rt <= best_cut) {
                    cnt_le++;
                    if (rt > max_le) max_le = rt;
                }
            }
            if (cnt_le > 0u &&
                w4a8_plan_view(gate_kind, vtcm, vtcm_bytes, act_pa_buf, K, FF, max_le,
                               (cnt_le > 1u) ? 1 : 0, 0, &short_view)) {
                has_short_view = 1;
                short_r_cut    = best_cut;
            }
        }
    }

    /* Wave 13B Discovery #2: Once-Per-Token In-VTCM Pre-Quantization Cache!
     * Eliminates up to 16x redundant FP16 DDR gathers & HVX quantization across routed experts
     * with 0 extra host RAM, 0 wire changes, and 0-ULP bit-exact parity vs Wave 13A! */
    uint8_t  *preq_ub       = NULL;
    uint32_t  preq_tok_base = 0u;
    uint32_t  preq_cap      = 0u;
    uint32_t  preq_stride_b = 0u;
    uint32_t  preq_bytes    = 0u;
    int       preq_full     = 0; /* 1: 100% of tokens in preq_ub (raw_buf eliminated!) */
    uint32_t  preq_start_e  = E; /* first descriptor index where preq_ub is active */
    int       preq_ready    = 0;

    if (gather_rows && (K & 127u) == 0u && E >= 2u) {
        /* If we have a tall prefix followed by a contiguous short suffix (the 100% real-world
         * shexp + routed-experts ordering!), detect where the suffix begins. Even if tall_view
         * had optimal score, a single tall R=12..14 descriptor can shrink free VTCM so splitting
         * off a tall prefix lets the short suffix fit 100% of tokens in VTCM! */
        uint32_t suffix_e = 0u;
        uint32_t suffix_max_r = max_r;
        if (has_short_view) {
            /* Find earliest e after which ALL remaining descriptors use short_view */
            suffix_e = E;
            for (uint32_t e = E; e > 0u; --e) {
                const uint32_t rt = oxn_moe_desc_rtiles(descs[e - 1u].r_tiles, flags);
                if (rt <= short_r_cut) suffix_e = e - 1u;
                else break;
            }
            if (suffix_e < E) {
                suffix_max_r = 0u;
                for (uint32_t e = suffix_e; e < E; ++e) {
                    const uint32_t rt = oxn_moe_desc_rtiles(descs[e].r_tiles, flags);
                    if (rt > suffix_max_r) suffix_max_r = rt;
                }
            }
        } else if (max_r >= 9u) {
            /* Check for a small tall prefix (r_tiles >= 9) before a short routed suffix (r_tiles <= 8) */
            uint32_t suf = E;
            for (uint32_t e = E; e > 0u; --e) {
                const uint32_t rt = oxn_moe_desc_rtiles(descs[e - 1u].r_tiles, flags);
                if (rt <= 8u) suf = e - 1u;
                else break;
            }
            if (suf > 0u && suf + 2u <= E) {
                uint32_t smax = 0u;
                for (uint32_t e = suf; e < E; ++e) {
                    const uint32_t rt = oxn_moe_desc_rtiles(descs[e].r_tiles, flags);
                    if (rt > smax) smax = rt;
                }
                if (smax > 0u && smax < max_r) {
                    suffix_e     = suf;
                    suffix_max_r = smax;
                }
            }
        }

        const uint32_t scan_e = (suffix_e < E && (E - suffix_e) >= 2u) ? suffix_e : 0u;
        const uint32_t scan_r = (scan_e == suffix_e) ? suffix_max_r : max_r;
        const uint32_t max_tok_x = row_bytes ? (x_cap / row_bytes) : 0u;
        struct w4a8_tok_scan tscan;
        int src_rc = w4a8_scan_tokens(dq, &pushed, &popped,
                                      vtcm + 8192u, vtcm_bytes - 8192u,
                                      descs, 0u, E, desc_ddr, flags, max_tok_x,
                                      &tscan, st);
        if (src_rc) return src_rc;

        const uint32_t n_span = (tscan.max_tok >= tscan.min_tok)
            ? (tscan.max_tok - tscan.min_tok + 1u) : 0u;
        if (!tscan.overflow_bits && tscan.n_unique > 0u &&
            tscan.total_rows >= 2u * tscan.n_unique && n_span > 0u) {
            /* Try Full In-VTCM Pre-Quant (no_raw = 1) first! */
            struct w4a8_vtcm_view cand_noraw;
            const uint32_t skew_stride = ((K & 2047u) == 0u) ? (K + 128u) : K;
            int got_full = 0;
            /* Try one no-raw view first so shared and routed experts share
             * prequantized tokens and can pipeline across the boundary. */
            uint32_t start = scan_e;
            for (int pass = scan_e ? 0 : 1; pass <= 1 && !got_full; ++pass) {
                const uint32_t rows = pass ? scan_r : max_r;
                if (n_span > W4A8_PREQ_MAX_TOKS ||
                    !w4a8_plan_view(gate_kind, vtcm, vtcm_bytes, act_pa_buf, K, FF, rows, 1, 1, &cand_noraw) ||
                    cand_noraw.R_cap < rows || w4a8_view_score(&cand_noraw) < tall_score) continue;
                start = pass ? scan_e : 0u;
                const uint32_t free_b = vtcm_bytes - cand_noraw.vtcm_used;
                const uint32_t need_skew = au2048(n_span * skew_stride);
                const uint32_t need_tight = au2048(n_span * K);
                if (need_skew <= free_b) {
                    preq_stride_b = skew_stride;
                    preq_bytes    = need_skew;
                    got_full      = 1;
                } else if (need_tight <= free_b) {
                    preq_stride_b = K;
                    preq_bytes    = need_tight;
                    got_full      = 1;
                }
            }
            if (got_full) {
                preq_tok_base = tscan.min_tok;
                preq_cap      = n_span;
                preq_ub       = vtcm + (vtcm_bytes - preq_bytes);
                preq_full     = 1;
                preq_start_e  = start;
                if (start == 0u) {
                    has_short_view = 0;
                    tall_view = cand_noraw;
                } else {
                    short_view     = cand_noraw;
                    has_short_view = 1;
                    short_r_cut    = scan_r;
                }
            } else {
                /* Partial Hybrid In-VTCM Pre-Quant: cache as many tokens as fit above view_with_raw! */
                const struct w4a8_vtcm_view *base_v = (has_short_view && scan_e > 0u)
                    ? &short_view : &tall_view;
                if (scan_e > 0u && !has_short_view) {
                    struct w4a8_vtcm_view cand_raw;
                    if (w4a8_plan_view(gate_kind, vtcm, vtcm_bytes, act_pa_buf, K, FF, scan_r, 1, 0, &cand_raw) &&
                        cand_raw.R_cap >= scan_r) {
                        const uint32_t free_b = vtcm_bytes - cand_raw.vtcm_used;
                        uint32_t cap = free_b / K;
                        if (cap > n_span) cap = n_span;
                        if (cap > W4A8_PREQ_MAX_TOKS) cap = W4A8_PREQ_MAX_TOKS;
                        if (cap >= 128u && cap * 4u >= n_span) {
                            short_view     = cand_raw;
                            has_short_view = 1;
                            short_r_cut    = scan_r;
                            preq_tok_base  = tscan.min_tok;
                            preq_cap       = cap;
                            preq_stride_b  = K;
                            preq_bytes     = au2048(cap * K);
                            preq_ub        = vtcm + (vtcm_bytes - preq_bytes);
                            preq_full      = 0;
                            preq_start_e   = scan_e;
                        }
                    }
                } else {
                    const uint32_t free_b = vtcm_bytes - base_v->vtcm_used;
                    uint32_t cap = free_b / K;
                    if (cap > n_span) cap = n_span;
                    if (cap > W4A8_PREQ_MAX_TOKS) cap = W4A8_PREQ_MAX_TOKS;
                    if (cap >= 128u && cap * 4u >= n_span) {
                        preq_tok_base = tscan.min_tok;
                        preq_cap      = cap;
                        preq_stride_b = K;
                        preq_bytes    = au2048(cap * K);
                        preq_ub       = vtcm + (vtcm_bytes - preq_bytes);
                        preq_full     = 0;
                        preq_start_e  = scan_e;
                    }
                }
            }
        }
    }

    st->vtcm_used = tall_view.vtcm_used;
    if (has_short_view) {
        const uint32_t su = short_view.vtcm_used + preq_bytes;
        if (su > st->vtcm_used) st->vtcm_used = su;
    } else if (preq_bytes > 0u) {
        const uint32_t tu = tall_view.vtcm_used + preq_bytes;
        if (tu > st->vtcm_used) st->vtcm_used = tu;
    }
    if (st->vtcm_used > vtcm_bytes) return OXN_GEMM_EVTCM;

    int use_pool = 0;
    if (pool && pool->n_workers > 0u) {
        if (oxn_hvx_pool_enter(pool) > 0u) use_pool = 1;
    }
    int t0_hvx = oxn_hvx_t0_lock(pool);
    if (!use_pool && !t0_hvx) return OXN_GEMM_EVTCM;
    const uint32_t t0_tid = use_pool ? pool->active_workers : 0u;

    /* If preq starts at e == 0, run the one-time 4xHVX pre-quant pass immediately! */
    int rc = 0;
    if (preq_ub && preq_start_e == 0u) {
        rc = w4a8_run_prequant_pass(dq, &pushed, &popped, pool, use_pool, t0_hvx,
                                    vtcm + 8192u, (uint32_t)(preq_ub - (vtcm + 8192u)),
                                    preq_ub, g_w4a8_preq_sc, preq_stride_b,
                                    x_base, K, preq_tok_base, preq_cap, st);
        if (!rc) preq_ready = 1;
    }

    struct moe_w4a8_prefetched cur_gate_pre = { 0u, { 0u, 0u }, { 0u, 0u }, 0u, 0u, 0u };
    struct moe_w4a8_tail_comb  pending_down_tail;
    memset(&pending_down_tail, 0, sizeof(pending_down_tail));
    uint32_t cur_a            = 0u;
    int      has_cur_act      = 0;
    uint32_t prev_obuf_seq    = 0u;
    int      has_prev_obuf    = 0;
    uint32_t cur_idx_slot     = 0u;
    int      cur_raw_ready    = 0;
    uint32_t cur_raw_seq      = 0u;
    int      has_cur_raw_seq  = 0;
    int      cur_idx_prefetched = 0;
    uint32_t cur_idx_seq      = 0u;
    uint64_t *mid_pa          = mid_pa_buf;

    for (uint32_t e = 0; e < E && !rc; e++) {
        const struct oxn_moe_desc d = descs[e];
        const uint32_t r_tiles = oxn_moe_desc_rtiles(d.r_tiles, flags);

        /* Trigger deferred pre-quant pass right as we enter the short suffix! */
        if (preq_ub && !preq_ready && e == preq_start_e) {
            /* next_need_preq_init forced cross_view_next on the preceding
             * descriptor. Both Down exits already drained its writes. */
            rc = w4a8_run_prequant_pass(dq, &pushed, &popped, pool, use_pool, t0_hvx,
                                        vtcm + 8192u, (uint32_t)(preq_ub - (vtcm + 8192u)),
                                        preq_ub, g_w4a8_preq_sc, preq_stride_b,
                                        x_base, K, preq_tok_base, preq_cap, st);
            if (rc) break;
            preq_ready = 1;
        }

        const int use_short = (has_short_view && r_tiles <= short_r_cut &&
                               (!preq_ub || e >= preq_start_e || preq_ready)) ? 1 : 0;
        const struct w4a8_vtcm_view *vw = use_short ? &short_view : &tall_view;
        const uint32_t R_cap      = vw->R_cap;
        const uint32_t C_gu       = vw->C_gu;
        const uint32_t C_dn       = vw->C_dn;
        const int      dbl_abuf   = vw->dbl_abuf;
        const int      overlay_rg = vw->overlay_rg;
        const int      e_preq_on  = (preq_ready && e >= preq_start_e) ? 1 : 0;
        const int      e_preq_full = (e_preq_on && preq_full && vw->no_raw) ? 1 : 0;
        const uint32_t skip_base  = e_preq_on ? preq_tok_base : 0u;
        const uint32_t skip_end   = e_preq_on ? (preq_tok_base + preq_cap) : 0u;

        uint8_t  *act_ub[2]   = { vw->act_ub[0],   vw->act_ub[1] };
        uint64_t *act_pa[2]   = { vw->act_pa[0],   vw->act_pa[1] };
        uint16_t *raw_buf     = vw->raw_buf;
        uint8_t  *gbuf        = vw->gbuf;
        uint8_t  *mid_ub      = vw->mid_ub;
        uint8_t  *sbuf[2]     = { vw->sbuf[0],     vw->sbuf[1] };
        int8_t   *wbuf[2]     = { vw->wbuf[0],     vw->wbuf[1] };
        uint16_t *wt_sc[3]    = { vw->wt_sc[0],    vw->wt_sc[1], vw->wt_sc[2] };
        uint32_t *wt_bias2[2] = { vw->wt_bias2[0], vw->wt_bias2[1] };
        uint8_t  *out_slot[2] = { vw->out_slot[0], vw->out_slot[1] };
        uint16_t *obuf[2]     = { vw->obuf[0],     vw->obuf[1] };

        const uint8_t *w_gate = per_expert_wslot
            ? (slots[d.r_tiles >> 16].va + d.w_off)
            : (w_base + d.w_off);
        const uint8_t *w_up   = w_gate + gate_mat_bytes;
        const uint8_t *w_down = w_up   + gate_mat_bytes;

        for (uint32_t r0 = 0; r0 < r_tiles && !rc; r0 += R_cap) {
            const uint32_t R = (r_tiles - r0) < R_cap ? (r_tiles - r0) : R_cap;
            const uint8_t *x_ptr = gather_rows ? NULL : (x_base + d.x_off + (size_t)r0 * nkt_k * OXN_TB);
            const uint32_t x_bytes = R * nkt_k * OXN_TB;
            const uint32_t cur_idx_off = d.x_off + r0 * 64u;

            int has_next_item = 0;
            int cross_view_next = 0;
            uint32_t next_a = dbl_abuf ? (cur_a ^ 1u) : 0u;
            uint32_t next_nR = 0u;
            uint32_t next_idx_off = 0u;
            struct moe_next_pref next_item_pref;
            memset(&next_item_pref, 0, sizeof(next_item_pref));
            if (r0 + R < r_tiles) {
                const uint32_t nR = (r_tiles - (r0 + R)) < R_cap ? (r_tiles - (r0 + R)) : R_cap;
                has_next_item = 1;
                next_nR = nR;
                next_idx_off = d.x_off + (r0 + R) * 64u;
                next_item_pref.w_ddr = w_gate;
                next_item_pref.no    = nkt_ff;
                next_item_pref.C     = C_gu;
                next_item_pref.strip = gu_strip;
                next_item_pref.kind  = gate_kind;
                next_item_pref.nb    = nkt_k;
                if (!gather_rows) {
                    next_item_pref.next_abuf    = raw_buf;
                    next_item_pref.next_x       = x_base + d.x_off + (size_t)(r0 + R) * nkt_k * OXN_TB;
                    next_item_pref.next_x_bytes = nR * nkt_k * OXN_TB;
                }
            } else if (e + 1u < E) {
                const struct oxn_moe_desc nd = descs[e + 1u];
                const uint32_t nr_tiles = oxn_moe_desc_rtiles(nd.r_tiles, flags);
                const int next_need_preq_init = (preq_ub && !preq_ready && (e + 1u) == preq_start_e) ? 1 : 0;
                const int next_use_short = (has_short_view && nr_tiles <= short_r_cut &&
                                            (!preq_ub || (e + 1u) >= preq_start_e || preq_ready)) ? 1 : 0;
                if (next_use_short != use_short || next_need_preq_init) {
                    /* Safe view-switch boundary: drain before re-carving VTCM! */
                    cross_view_next = 1;
                } else {
                    const uint32_t nR = nr_tiles < R_cap ? nr_tiles : R_cap;
                    const uint8_t *nw_gate = per_expert_wslot
                        ? (slots[nd.r_tiles >> 16].va + nd.w_off)
                        : (w_base + nd.w_off);
                    has_next_item = 1;
                    next_nR = nR;
                    next_idx_off = nd.x_off;
                    next_item_pref.w_ddr = nw_gate;
                    next_item_pref.no    = nkt_ff;
                    next_item_pref.C     = C_gu;
                    next_item_pref.strip = gu_strip;
                    next_item_pref.kind  = gate_kind;
                    next_item_pref.nb    = nkt_k;
                    if (!gather_rows) {
                        next_item_pref.next_abuf    = raw_buf;
                        next_item_pref.next_x       = x_base + nd.x_off;
                        next_item_pref.next_x_bytes = nR * nkt_k * OXN_TB;
                    }
                }
            }

            const int same_next_x = gather_rows
                ? (has_next_item && next_idx_off == cur_idx_off && next_nR == R ? 1 : 0)
                : (has_next_item && next_item_pref.next_x == x_ptr && next_item_pref.next_x_bytes == x_bytes ? 1 : 0);
            if (same_next_x) {
                next_item_pref.next_abuf = NULL;
            }

            uint32_t next_idx_slot = cur_idx_slot ^ 1u;
            uint32_t next_idx_seq  = 0u;
            int      has_next_idx  = 0;

            /* Ensure current quantized activations are ready in act_ub[cur_a] + act_pa[cur_a] */
            if (!has_cur_act) {
                if (gather_rows) {
                    if (e_preq_full) {
                        if (cur_idx_prefetched) {
                            st->wait_pcycles += moe_wait(dq, &popped, cur_idx_seq);
                            cur_idx_prefetched = 0;
                        } else {
                            const uint32_t ibytes = R * 64u;
                            const uint32_t rcap = dma_queue_capacity(dq);
                            if (rcap > 4u && (pushed - popped) >= rcap - 2u) {
                                st->wait_pcycles += moe_wait(dq, &popped, popped);
                            }
                            if (!dma_queue_push(dq, dma_make_data(idx_buf[cur_idx_slot], desc_ddr + cur_idx_off),
                                                ibytes, ibytes, ibytes, 1)) {
                                rc = OXN_GEMM_EDMA; break;
                            }
                            const uint32_t iseq = pushed++;
                            st->wait_pcycles += moe_wait(dq, &popped, iseq);
                        }
                        memcpy(idx_l1_buf[cur_idx_slot], idx_buf[cur_idx_slot], (size_t)R * 64u);
                    } else {
                        if (!cur_raw_ready) {
                            const uint32_t ibytes = R * 64u;
                            const uint32_t rcap = dma_queue_capacity(dq);
                            if (rcap > 4u && (pushed - popped) >= rcap - 2u) {
                                st->wait_pcycles += moe_wait(dq, &popped, popped);
                            }
                            if (!dma_queue_push(dq, dma_make_data(idx_buf[cur_idx_slot], desc_ddr + cur_idx_off),
                                                ibytes, ibytes, ibytes, 1)) {
                                rc = OXN_GEMM_EDMA; break;
                            }
                            const uint32_t iseq = pushed++;
                            st->wait_pcycles += moe_wait(dq, &popped, iseq);
                            rc = moe_push_gather_rows_ex(dq, &pushed, &popped, raw_buf, x_base, x_cap,
                                                         idx_buf[cur_idx_slot], idx_l1_buf[cur_idx_slot],
                                                         R * 32u, row_bytes, raw_row_bytes,
                                                         skip_base, skip_end,
                                                         &cur_raw_seq, &has_cur_raw_seq, st);
                            if (rc) break;
                        }
                        if (has_cur_raw_seq) {
                            st->wait_pcycles += moe_wait(dq, &popped, cur_raw_seq);
                            has_cur_raw_seq = 0;
                        }
                    }
                } else {
                    if (!cur_raw_ready) {
                        const uint32_t rcap = dma_queue_capacity(dq);
                        if (rcap > 4u && (pushed - popped) >= rcap - 2u) {
                            st->wait_pcycles += moe_wait(dq, &popped, popped);
                        }
                        if (!dma_queue_push(dq, dma_make_data(raw_buf, x_ptr), x_bytes, x_bytes, x_bytes, 1)) {
                            rc = OXN_GEMM_EDMA; break;
                        }
                        cur_raw_seq     = pushed++;
                        has_cur_raw_seq = 1;
                    }
                    if (has_cur_raw_seq) {
                        st->wait_pcycles += moe_wait(dq, &popped, cur_raw_seq);
                        has_cur_raw_seq = 0;
                    }
                }

                const uint64_t q0 = moe_cycles();
                struct moe_w4a8_quant_job qj;
                qj.act_ub          = act_ub[cur_a];
                qj.act_pa          = act_pa[cur_a];
                qj.src             = raw_buf;
                qj.tok_idx         = gather_rows ? idx_l1_buf[cur_idx_slot] : NULL;
                qj.preq_ub         = e_preq_on ? preq_ub : NULL;
                qj.preq_sc         = e_preq_on ? g_w4a8_preq_sc : NULL;
                qj.preq_tok_base   = preq_tok_base;
                qj.preq_cap        = preq_cap;
                qj.preq_stride_b   = preq_stride_b;
                qj.R               = R;
                qj.R64             = (R + 1u) >> 1;
                qj.row_stride_elms = raw_row_elms;
                qj.nkt             = nkt_k;
                qj.quant_limit     = qj.R64 * 16u;
                atomic_init(&qj.next_quad, 0u);
                if (use_pool) {
                    oxn_hvx_pool_submit(pool, moe_w4a8_quant_worker, &qj);
                    if (t0_hvx) {
                        moe_w4a8_quant_work(&qj);
                        asm volatile("syncht" ::: "memory");
                    }
                    oxn_hvx_pool_wait(pool);
                } else {
                    moe_w4a8_quant_work(&qj);
                    asm volatile("syncht" ::: "memory");
                }
                st->deq_pcycles += moe_cycles() - q0;
                has_cur_act   = 1;
                cur_raw_ready = 0;
            }

            if (gather_rows && has_next_item && !same_next_x) {
                const uint32_t nibytes = next_nR * 64u;
                const uint32_t rcap = dma_queue_capacity(dq);
                if (rcap > 4u && (pushed - popped) >= rcap - 2u) {
                    st->wait_pcycles += moe_wait(dq, &popped, popped);
                }
                if (!dma_queue_push(dq, dma_make_data(idx_buf[next_idx_slot], desc_ddr + next_idx_off),
                                    nibytes, nibytes, nibytes, 1)) {
                    rc = OXN_GEMM_EDMA; break;
                }
                next_idx_seq = pushed++;
                has_next_idx = 1;
                if (gate_only && !e_preq_full) {
                    next_item_pref.next_raw_buf         = raw_buf;
                    next_item_pref.gather_x_base        = x_base;
                    next_item_pref.gather_x_cap         = x_cap;
                    next_item_pref.gather_row_bytes     = row_bytes;
                    next_item_pref.gather_dst_row_bytes = raw_row_bytes;
                    next_item_pref.gather_skip_base     = skip_base;
                    next_item_pref.gather_skip_end      = skip_end;
                    next_item_pref.next_idx_vtcm        = idx_buf[next_idx_slot];
                    next_item_pref.next_idx_l1          = idx_l1_buf[next_idx_slot];
                    next_item_pref.next_idx_seq         = next_idx_seq;
                    next_item_pref.has_next_idx_seq     = 1;
                    next_item_pref.next_n_rows          = next_nR * 32u;
                }
            }

            if (gate_only) {
                uint8_t *y_ptr = y_base + d.y_off + (size_t)r0 * nkt_ff * OXN_TB;
                struct moe_w4a8_prefetched next_gate_pre;
                uint32_t next_raw_seq = 0u;
                int has_next_raw = 0;
                rc = moe_w4a8_run_proj(dq, gate_kind, (flags & OXN_MOE_F_YCOL) != 0, &pushed, &popped, pool, use_pool, t0_hvx, t0_tid,
                                       act_ub[cur_a], act_pa[cur_a],
                                       w_gate, K, FF, R, C_gu,
                                       sbuf, wbuf, wt_sc, wt_bias2, out_slot,
                                       NULL, W4A8_COMB_TILES, amax_part,
                                       obuf, y_ptr,
                                       prev_obuf_seq, has_prev_obuf,
                                       &cur_gate_pre, NULL, NULL, NULL,
                                       has_next_item ? &next_item_pref : NULL, 0,
                                       &next_gate_pre, NULL,
                                       &next_raw_seq, &has_next_raw,
                                       NULL, st);
                if (rc) break;
                prev_obuf_seq = pushed - 1u;
                has_prev_obuf = 1;
                cur_gate_pre  = next_gate_pre;
                if (cross_view_next) {
                    if (popped < pushed) st->wait_pcycles += moe_wait(dq, &popped, pushed - 1u);
                    memset(&cur_gate_pre, 0, sizeof(cur_gate_pre));
                    has_cur_act        = 0;
                    has_prev_obuf      = 0;
                    cur_raw_ready      = 0;
                    has_cur_raw_seq    = 0;
                    cur_idx_prefetched = 0;
                    cur_a              = 0u;
                } else if (same_next_x) {
                    has_cur_act = 1;
                } else {
                    has_cur_act        = 0;
                    cur_raw_ready      = (has_next_item && !e_preq_full) ? 1 : 0;
                    cur_raw_seq        = next_raw_seq;
                    has_cur_raw_seq    = has_next_raw;
                    cur_idx_prefetched = (e_preq_full && has_next_idx) ? 1 : 0;
                    cur_idx_seq        = next_idx_seq;
                    if (gather_rows) cur_idx_slot ^= 1u;
                    if (dbl_abuf) cur_a ^= 1u;
                }
                continue;
            }

            /* 1. Gate: act_ub[cur_a] -> quad-native gbuf, overlapping previous Down(e-1) tail
             *    combine + DDR writeback with step 0 HMX, deferring Gate tail combine to Up s=0! */
            struct moe_next_pref up_next;
            memset(&up_next, 0, sizeof(up_next));
            up_next.w_ddr = w_up;
            up_next.no    = nkt_ff;
            up_next.C     = C_gu;
            up_next.strip = gu_strip;
            up_next.kind  = gate_kind;
            up_next.nb    = nkt_k;
            struct moe_w4a8_prefetched up_pre;
            struct moe_w4a8_tail_comb  gate_tail;
            uint32_t flushed_obuf_seq = 0u;
            int      flushed_has_obuf = 0;
            rc = moe_w4a8_run_proj(dq, gate_kind, (flags & OXN_MOE_F_YCOL) != 0, &pushed, &popped, pool, use_pool, t0_hvx, t0_tid,
                                   act_ub[cur_a], act_pa[cur_a],
                                   w_gate, K, FF, R, C_gu,
                                   sbuf, wbuf, wt_sc, wt_bias2, out_slot,
                                   gbuf, W4A8_COMB_GATE_QUAD, amax_part,
                                   obuf, NULL,
                                   0u, 0,
                                   &cur_gate_pre,
                                   pending_down_tail.valid ? &pending_down_tail : NULL,
                                   &flushed_obuf_seq, &flushed_has_obuf,
                                   &up_next, 0, &up_pre, &gate_tail,
                                   NULL, NULL, NULL, st);
            if (rc) break;
            pending_down_tail.valid = 0;
            if (flushed_has_obuf) {
                prev_obuf_seq = flushed_obuf_seq;
                has_prev_obuf = 1;
            }

            /* 2. Up + Fused vlut16 SwiGLU + inline amax tracking in quad-native gbuf!
             *    In full pre-quant mode, ZERO raw_buf gather UDMAs are pushed! */
            struct moe_next_pref dn_next;
            memset(&dn_next, 0, sizeof(dn_next));
            dn_next.w_ddr = w_down;
            dn_next.no    = nkt_k;
            dn_next.C     = C_dn;
            dn_next.strip = dn_strip;
            dn_next.kind  = gate_kind;
            dn_next.nb    = nkt_ff;
            if (!e_preq_full && !overlay_rg && has_next_item && !same_next_x) {
                if (gather_rows && has_next_idx) {
                    dn_next.next_raw_buf         = raw_buf;
                    dn_next.gather_x_base        = x_base;
                    dn_next.gather_x_cap         = x_cap;
                    dn_next.gather_row_bytes     = row_bytes;
                    dn_next.gather_dst_row_bytes = raw_row_bytes;
                    dn_next.gather_skip_base     = skip_base;
                    dn_next.gather_skip_end      = skip_end;
                    dn_next.next_idx_vtcm        = idx_buf[next_idx_slot];
                    dn_next.next_idx_l1          = idx_l1_buf[next_idx_slot];
                    dn_next.next_idx_seq         = next_idx_seq;
                    dn_next.has_next_idx_seq     = 1;
                    dn_next.next_n_rows          = next_nR * 32u;
                } else if (!gather_rows) {
                    dn_next.next_abuf    = raw_buf;
                    dn_next.next_x       = next_item_pref.next_x;
                    dn_next.next_x_bytes = next_item_pref.next_x_bytes;
                }
            }
            uint32_t up_raw_seq = 0u;
            int      up_has_raw = 0;
            struct moe_w4a8_prefetched dn_pre;
            struct moe_w4a8_tail_comb  up_tail;
            rc = moe_w4a8_run_proj(dq, gate_kind, (flags & OXN_MOE_F_YCOL) != 0, &pushed, &popped, pool, use_pool, t0_hvx, t0_tid,
                                   act_ub[cur_a], act_pa[cur_a],
                                   w_up, K, FF, R, C_gu,
                                   sbuf, wbuf, wt_sc, wt_bias2, out_slot,
                                   gbuf, W4A8_COMB_UP_SWIGLU, amax_part,
                                   obuf, NULL,
                                   0u, 0,
                                   &up_pre, &gate_tail, NULL, NULL,
                                   &dn_next, 0, &dn_pre, &up_tail,
                                   &up_raw_seq, &up_has_raw,
                                   NULL, st);
            if (rc) break;

            /* 3. Wave 13A: SINGLE 1-barrier HVX job fusing Up tail vlut16 SwiGLU + inline amax +
             *    1-pass zero-permute mid_ub/mid_pa quant + optional w_down[0] weight unpack! */
            struct moe_w4a8_up_quant_job uqj;
            {
                const uint64_t q0 = moe_cycles();
                uqj.unp_cols        = 0u;
                int fused_dn0       = 0;
                uint32_t dn0_w_slot = 0u;
                uint32_t dn0_sc     = (up_tail.sc_slot + 1u) % 3u;
                if (!dn_pre.deq_ready && dn_pre.count >= 1u &&
                    moe_dma_ready(dq, &popped, dn_pre.seq[0])) {
                    const uint32_t dn_Cb0 = nkt_k < C_dn ? nkt_k : C_dn;
                    uqj.unp_wbuf     = wbuf[dn0_w_slot];
                    uqj.unp_wt_sc    = wt_sc[dn0_sc];
                    uqj.unp_wt_bias2 = wt_bias2[dn0_w_slot];
                    uqj.unp_sbuf     = sbuf[dn_pre.slot[0]];
                    uqj.unp_cols     = dn_Cb0;
                    uqj.unp_nkt      = nkt_ff;
                    uqj.unp_strip    = dn_strip;
                    uqj.unp_shift    = w4a8_shift_for_k(down_kind, FF);
                    atomic_init(&uqj.next_unp, 0u);
                    fused_dn0 = 1;
                }
                const size_t t_stride = (size_t)moe_out_pitch(up_tail.R64) * up_tail.Cb * OXN_W8A8_OUT_BYTES;
                uqj.tail_out0     = out_slot[up_tail.o_slot];
                uqj.tail_out1     = uqj.tail_out0 + t_stride;
                uqj.tail_act_pa   = up_tail.act_pa;
                uqj.tail_wt_sc    = wt_sc[up_tail.sc_slot];
                uqj.amax_part     = amax_part;
                uqj.has_prev_amax = up_tail.had_prev_up_step;
                uqj.tail_c0       = up_tail.cb * up_tail.C;
                uqj.tail_Cb       = up_tail.valid ? up_tail.Cb : 0u;
                uqj.gbuf_quad     = gbuf;
                uqj.mid_ub        = mid_ub;
                uqj.mid_pa        = mid_pa;
                uqj.R             = R;
                uqj.R64           = (R + 1u) >> 1;
                uqj.nkt_ff        = nkt_ff;
                atomic_init(&uqj.next_quad, 0u);
                if (use_pool) {
                    oxn_hvx_pool_submit(pool, moe_w4a8_up_quant_worker, &uqj);
                    if (t0_hvx) {
                        moe_w4a8_up_quant_work(&uqj);
                        asm volatile("syncht" ::: "memory");
                    }
                } else {
                    moe_w4a8_up_quant_work(&uqj);
                    asm volatile("syncht" ::: "memory");
                }
                if (fused_dn0) {
                    dn_pre.deq_ready = 1u;
                    dn_pre.w_slot    = dn0_w_slot;
                    dn_pre.sc_slot   = dn0_sc;
                }
                st->deq_pcycles += moe_cycles() - q0;
            }

            /* Keep uqj and its buffers live while T0 prepares the next expert.
             * Only the next index slot and scalar descriptors are touched here.
             * Join before Down reads mid_ub/mid_pa or reuses the pool. */
            /* 4. Down: mid_ub -> Y_e in DDR, overlapping next-expert act_ub[next_a] pack/quant across
             *    Down steps, prefetching w_gate(e+1)[0..1], and deferring Down tail to Gate(e+1)! */
            uint8_t *y_ptr = y_base + d.y_off + (size_t)r0 * nkt_k * OXN_TB;
            struct moe_w4a8_prefetched next_gate_pre;
            struct moe_next_pref dn_out_next = next_item_pref;
            if (!e_preq_full && overlay_rg && has_next_item && !same_next_x) {
                if (gather_rows && has_next_idx) {
                    dn_out_next.next_raw_buf         = raw_buf;
                    dn_out_next.gather_x_base        = x_base;
                    dn_out_next.gather_x_cap         = x_cap;
                    dn_out_next.gather_row_bytes     = row_bytes;
                    dn_out_next.gather_dst_row_bytes = raw_row_bytes;
                    dn_out_next.gather_skip_base     = skip_base;
                    dn_out_next.gather_skip_end      = skip_end;
                    dn_out_next.next_idx_vtcm        = idx_buf[next_idx_slot];
                    dn_out_next.next_idx_l1          = idx_l1_buf[next_idx_slot];
                    dn_out_next.next_idx_seq         = next_idx_seq;
                    dn_out_next.has_next_idx_seq     = 1;
                    dn_out_next.next_n_rows          = next_nR * 32u;
                }
            } else {
                dn_out_next.next_abuf    = NULL;
                dn_out_next.next_raw_buf = NULL;
            }
            struct moe_w4a8_quant_job next_qj;
            struct moe_w4a8_quant_opt qopt;
            int quant_done = 0;
            uint32_t dn_raw_seq = up_raw_seq;
            int      dn_has_raw = up_has_raw;
            const int want_quant = (dbl_abuf && has_next_item && !same_next_x && use_pool &&
                                    (!gather_rows || has_next_idx)) ? 1 : 0;
            if (want_quant) {
                next_qj.act_ub          = act_ub[next_a];
                next_qj.act_pa          = act_pa[next_a];
                next_qj.src             = raw_buf;
                /* Full prequant uses the other VTCM index bank directly. Down
                 * polls its DMA sequence before publishing any work to HVX.
                 * The bank stays live through the final pool join. */
                next_qj.tok_idx = !gather_rows ? NULL :
                    (e_preq_full ? idx_buf[next_idx_slot] : idx_l1_buf[next_idx_slot]);
                next_qj.preq_ub         = e_preq_on ? preq_ub : NULL;
                next_qj.preq_sc         = e_preq_on ? g_w4a8_preq_sc : NULL;
                next_qj.preq_tok_base   = preq_tok_base;
                next_qj.preq_cap        = preq_cap;
                next_qj.preq_stride_b   = preq_stride_b;
                next_qj.R               = next_nR;
                next_qj.R64             = (next_nR + 1u) >> 1;
                next_qj.row_stride_elms = raw_row_elms;
                next_qj.nkt             = nkt_k;
                next_qj.quant_limit     = next_qj.R64 * 16u;
                atomic_init(&next_qj.next_quad, 0u);
                qopt.job         = &next_qj;
                qopt.raw_seq     = e_preq_full ? next_idx_seq : up_raw_seq;
                qopt.has_raw_seq = e_preq_full ? has_next_idx : up_has_raw;
                qopt.raw_pushed  = (e_preq_full || !overlay_rg) ? 1 : 0;
                qopt.done_quads  = 0u;
                qopt.extra_steps = 0u;
                qopt.out_done    = &quant_done;
            }
            if (use_pool) {
                const uint64_t q0 = moe_cycles();
                oxn_hvx_pool_wait(pool);
                st->deq_pcycles += moe_cycles() - q0;
            }
            rc = moe_w4a8_run_proj(dq, gate_kind, (flags & OXN_MOE_F_YCOL) != 0, &pushed, &popped, pool, use_pool, t0_hvx, t0_tid,
                                   mid_ub, mid_pa,
                                   w_down, FF, K, R, C_dn,
                                   sbuf, wbuf, wt_sc, wt_bias2, out_slot,
                                   NULL, W4A8_COMB_TILES, amax_part,
                                   obuf, y_ptr,
                                   prev_obuf_seq, has_prev_obuf,
                                   &dn_pre, NULL, NULL, NULL,
                                   has_next_item ? &dn_out_next : NULL,
                                   (!e_preq_full && overlay_rg) ? 1 : 0,
                                   &next_gate_pre,
                                   has_next_item ? &pending_down_tail : NULL,
                                   (!e_preq_full && overlay_rg) ? &dn_raw_seq : NULL,
                                   (!e_preq_full && overlay_rg) ? &dn_has_raw : NULL,
                                   want_quant ? &qopt : NULL, st);
            if (rc) break;

            if (cross_view_next) {
                /* Drain ALL in-flight DDR writebacks before switching VTCM layout views! */
                if (popped < pushed) st->wait_pcycles += moe_wait(dq, &popped, pushed - 1u);
                memset(&cur_gate_pre, 0, sizeof(cur_gate_pre));
                pending_down_tail.valid = 0;
                has_cur_act        = 0;
                has_prev_obuf      = 0;
                cur_raw_ready      = 0;
                has_cur_raw_seq    = 0;
                cur_idx_prefetched = 0;
                cur_a              = 0u;
                continue;
            }

            if (!has_next_item) {
                prev_obuf_seq = pushed - 1u;
                has_prev_obuf = 1;
            }
            cur_gate_pre = next_gate_pre;
            if (same_next_x) {
                has_cur_act = 1;
            } else {
                if (quant_done) {
                    has_cur_act        = 1;
                    cur_raw_ready      = 0;
                    has_cur_raw_seq    = 0;
                    cur_idx_prefetched = 0;
                } else {
                    has_cur_act        = 0;
                    cur_raw_ready      = (has_next_item && !e_preq_full) ? 1 : 0;
                    cur_raw_seq        = dn_raw_seq;
                    has_cur_raw_seq    = dn_has_raw;
                    cur_idx_prefetched = (e_preq_full && has_next_idx) ? 1 : 0;
                    cur_idx_seq        = next_idx_seq;
                }
                if (gather_rows) cur_idx_slot ^= 1u;
                if (dbl_abuf) cur_a ^= 1u;
            }
        }
    }

    if (popped < pushed) st->wait_pcycles += moe_wait(dq, &popped, pushed - 1u);
    if (t0_hvx) oxn_hvx_t0_unlock(pool);
    if (use_pool) oxn_hvx_pool_leave(pool);

    st->rblk    = tall_view.R_cap;
    st->cblk    = has_short_view ? short_view.C_gu : tall_view.C_gu;
    st->pcycles = moe_cycles() - t_begin;
    return rc;
}

int oxn_moe_ffn_run(uint8_t *vtcm, uint32_t vtcm_bytes, dma_queue *dq,
                    struct oxn_hvx_pool *pool,
                    const uint8_t *x_base, uint32_t x_cap,
                    const uint8_t *w_base, uint32_t w_cap,
                    const struct oxn_moe_slot *slots, uint32_t n_slots,
                    uint8_t *y_base, uint32_t y_cap,
                    const uint8_t *desc_ddr, uint32_t d_cap,
                    uint32_t K, uint32_t FF, uint32_t E,
                    uint32_t gate_kind, uint32_t down_kind, uint32_t flags,
                    struct oxn_gemm_stats *st) {
    if (oxn_moe_is_w4a8(gate_kind) || oxn_moe_is_w4a8(down_kind)) {
        return oxn_moe_w4a8_run(vtcm, vtcm_bytes, dq, pool,
                                x_base, x_cap, w_base, w_cap, slots, n_slots,
                                y_base, y_cap, desc_ddr, d_cap,
                                K, FF, E, gate_kind, down_kind, flags, st);
    }
    const uint64_t t_begin = moe_cycles();
    memset(st, 0, sizeof(*st));

    const uint32_t gate_only        = (flags & OXN_MOE_F_GATE_ONLY) != 0u;
    const uint32_t per_expert_wslot = (flags & OXN_MOE_F_PER_EXPERT_WSLOT) != 0u;
    const uint32_t gather_rows      = (flags & OXN_MOE_F_GATHER_ROWS) != 0u;
    const uint32_t nkt_k            = K / 32u;
    const uint32_t nkt_ff           = FF / 32u;
    const uint32_t row_bytes        = 2u * K;
    const size_t gate_mat_bytes = oxn_moe_matrix_bytes(gate_kind, FF, K);
    const size_t down_mat_bytes = oxn_moe_matrix_bytes(down_kind, K, FF);
    const size_t exp_w_bytes = gate_only
        ? gate_mat_bytes
        : (2u * gate_mat_bytes + down_mat_bytes);

    /* Reserve fixed 8192 B VTCM header (all HMX buffers remain 2048B-aligned!):
     *   [0..255]     scales (256 B, 2048B-aligned)
     *   [256..639]   vtcm_luts (3 x 128 B, 128B-aligned)
     *   [2048..3071] idx_buf[0] (up to R_cap=16 -> 1024 B, 128B-aligned)
     *   [3072..4095] idx_buf[1] (up to R_cap=16 -> 1024 B, 128B-aligned)
     *   [4096..8191] descs (256 x 16 B = 4096 B, 2048B-aligned) */
    uint8_t *p = vtcm;
    uint16_t *scales       = (uint16_t *)p;
    uint8_t  *vtcm_luts    = p + 256u;               p += 2048u;
    uint16_t *idx_buf[2]   = { (uint16_t *)p, (uint16_t *)(p + 1024u) }; p += 2048u;
    struct oxn_moe_desc *descs = (struct oxn_moe_desc *)p;               p += 4096u;
    uint16_t idx_l1_buf[2][OXN_MOE_MAX_R_SLICE * 32u] __attribute__((aligned(8)));

    /* UDMA descriptor array from DDR into VTCM (100% cache-coherent with ARM64 host!) */
    uint32_t pushed = 0, popped = 0;
    {
        const uint32_t d_bytes = au128(E * (uint32_t)sizeof(struct oxn_moe_desc));
        if ((uint64_t)E * sizeof(struct oxn_moe_desc) > d_cap) {
            return OXN_GEMM_EDIM;
        }
        const uint32_t copy_bytes = d_bytes <= d_cap ? d_bytes : (E * (uint32_t)sizeof(struct oxn_moe_desc));
        if (!dma_queue_push(dq, dma_make_data(descs, desc_ddr), copy_bytes, copy_bytes, copy_bytes, 1)) {
            return OXN_GEMM_EDMA;
        }
        pushed++;
        st->wait_pcycles += moe_wait(dq, &popped, pushed - 1u);
    }

    /* Validate every expert descriptor before launching compute */
    uint32_t max_r = 0;
    const uint32_t desc_table_bytes = E * (uint32_t)sizeof(struct oxn_moe_desc);
    for (uint32_t e = 0; e < E; e++) {
        const struct oxn_moe_desc d = descs[e];
        const uint32_t r_tiles = oxn_moe_desc_rtiles(d.r_tiles, flags);
        if (!r_tiles || r_tiles > 16u || ((d.w_off | d.y_off) & 127u)) {
            return OXN_GEMM_EDIM;
        }
        const uint64_t y_sz = (uint64_t)r_tiles * (gate_only ? nkt_ff : nkt_k) * OXN_TB;
        if ((uint64_t)d.y_off + y_sz > y_cap) {
            return OXN_GEMM_EDIM;
        }
        if (gather_rows) {
            const uint64_t idx_sz = (uint64_t)r_tiles * 64u; /* r_tiles * 32 u16 indices */
            if ((d.x_off & 63u) || d.x_off < desc_table_bytes || (uint64_t)d.x_off + idx_sz > d_cap) {
                return OXN_GEMM_EDIM;
            }
        } else {
            const uint64_t x_sz = (uint64_t)r_tiles * nkt_k * OXN_TB;
            if ((d.x_off & 127u) || (uint64_t)d.x_off + x_sz > x_cap) {
                return OXN_GEMM_EDIM;
            }
        }
        if (per_expert_wslot) {
            const uint32_t ws = d.r_tiles >> 16;
            if (!slots || ws >= n_slots || !slots[ws].va ||
                (uint64_t)d.w_off + exp_w_bytes > slots[ws].bytes) {
                return OXN_GEMM_EDIM;
            }
        } else if ((uint64_t)d.w_off + exp_w_bytes > w_cap) {
            return OXN_GEMM_EDIM;
        }
        if (r_tiles > max_r) max_r = r_tiles;
    }

    /* Wave 11A full 8.0 MiB VTCM planner:
     * - Lifts OXN_MOE_MAX_R_SLICE 8 -> 16 (512 tok/slice: 2x less weight re-streaming on shexp & hot experts!).
     * - Overlays obuf[0..1] onto ubuf (disjoint lifetimes -> saves 256-512 KB VTCM!).
     * - Enables abuf[2] even in GATHER_ROWS mode whenever VTCM allows (R_cap <= 11 at C_dn=16, R_cap=12 at C_dn=8). */
    const uint32_t C_gu_hi  = (nkt_ff >= 16u) ? 8u : (nkt_ff < 4u ? nkt_ff : 4u);
    const uint32_t C_gu_lo  = (nkt_ff < 4u) ? nkt_ff : 4u;
    const uint32_t C_dn_hi  = (K >= 512u && FF <= 512u && nkt_k >= 16u) ? 16u
                            : (nkt_k < 4u ? nkt_k : 4u);
    const uint32_t C_dn_lo  = (C_dn_hi > 8u) ? 8u : C_dn_hi;

    uint32_t R_cap = max_r < OXN_MOE_MAX_R_SLICE ? max_r : OXN_MOE_MAX_R_SLICE;
    uint32_t C_gu = C_gu_lo;
    uint32_t C_dn = C_dn_hi;
    int dbl_abuf  = 0;
    int found_cfg = 0;

    for (; R_cap >= 1u && !found_cfg; R_cap--) {
        const int want_dbl = (E > 1u || max_r > R_cap) ? 1 : 0;
        const uint32_t cg_list[2] = { C_gu_hi, C_gu_lo };
        const uint32_t cd_list[2] = { C_dn_hi, C_dn_lo };
        for (int gi = 0; gi < 2 && !found_cfg; gi++) {
            if (gi == 1 && cg_list[1] == cg_list[0]) continue;
            for (int di = 0; di < 2 && !found_cfg; di++) {
                const int dbl_try = (di == 0) ? want_dbl : 0;
                if (di == 1 && want_dbl == 0) continue;
                for (int ci = 0; ci < 2 && !found_cfg; ci++) {
                    if (ci == 1 && cd_list[1] == cd_list[0]) continue;
                    if (oxn_moe_ffn_vtcm_need_ex(K, FF, gate_kind, down_kind, R_cap,
                                                 cg_list[gi], cd_list[ci], flags, dbl_try) <= vtcm_bytes) {
                        C_gu      = cg_list[gi];
                        C_dn      = cd_list[ci];
                        dbl_abuf  = dbl_try;
                        found_cfg = 1;
                    }
                }
            }
        }
        if (found_cfg) break;
    }
    if (!found_cfg || ((flags & OXN_MOE_F_YCOL) && R_cap < max_r)) return OXN_GEMM_EVTCM;

    const uint32_t gu_strip  = oxn_moe_strip32_bytes(gate_kind, K);
    const uint32_t dn_strip  = oxn_moe_strip32_bytes(down_kind, FF);
    const uint32_t a_blk_sz  = au2048(R_cap * nkt_k * OXN_TB);
    const uint32_t gu_act_sz = au2048(R_cap * nkt_ff * OXN_TB);
    const uint32_t s_blk_sz  = au2048(((C_gu * gu_strip > C_dn * dn_strip) ? C_gu * gu_strip : C_dn * dn_strip) + 128u);
    const uint32_t w_blk_gu  = C_gu * nkt_k * OXN_TB;
    const uint32_t w_blk_dn  = C_dn * nkt_ff * OXN_TB;
    const uint32_t w_blk_sz  = au2048(w_blk_gu > w_blk_dn ? w_blk_gu : w_blk_dn);
    const uint32_t o_blk_sz  = au2048(R_cap * (C_dn > C_gu ? C_dn : C_gu) * OXN_TB);
    const uint32_t uo_blk_sz = (2u * o_blk_sz > gu_act_sz) ? (2u * o_blk_sz) : gu_act_sz;

    uint16_t *abuf[2];
    abuf[0] = (uint16_t *)p;                         p += a_blk_sz;
    if (dbl_abuf) {
        abuf[1] = (uint16_t *)p;                     p += a_blk_sz;
    } else {
        abuf[1] = abuf[0];
    }
    uint16_t *raw_buf = NULL;
    if (gather_rows) {
        raw_buf = (uint16_t *)p;                     p += a_blk_sz;
    }
    uint16_t *gbuf    = (uint16_t *)p;               p += gu_act_sz;
    /* Wave 11A overlay: ubuf and obuf[0..1] have 100% disjoint lifetimes (Up writes ubuf after
     * waiting on prev_obuf_seq; SwiGLU consumes ubuf; Down writes obuf[0..1]!). */
    uint8_t  *uo_base = p;                           p += uo_blk_sz;
    uint16_t *ubuf    = (uint16_t *)uo_base;
    uint16_t *obuf[2] = { (uint16_t *)uo_base, (uint16_t *)(uo_base + o_blk_sz) };
    uint8_t  *sbuf[2];
    sbuf[0] = p;                                     p += s_blk_sz;
    sbuf[1] = p;                                     p += s_blk_sz;
    uint16_t *wbuf[2];
    wbuf[0] = (uint16_t *)p;                         p += w_blk_sz;
    wbuf[1] = (uint16_t *)p;                         p += w_blk_sz;

    st->vtcm_used = (uint32_t)(p - vtcm);
    if (st->vtcm_used > vtcm_bytes) return OXN_GEMM_EVTCM;

    /* Populate HMX scales (1/64 matching 64x HVX dequant boost) and LUT4 tables in VTCM once per batch */
    {
        volatile uint32_t *s32 = (volatile uint32_t *)scales;
        for (int i = 0; i < 32; i++) s32[i] = OXN_HMX_W_INV_SCALE;
        for (int i = 32; i < 64; i++) s32[i] = 0;
        oxn_moe_init_lut_vtcm(vtcm_luts + 0u,   OXN_MOE_LUT4_IQ4_XS);
        oxn_moe_init_lut_vtcm(vtcm_luts + 128u, OXN_MOE_LUT4_IQ3_S);
        oxn_moe_init_lut_vtcm(vtcm_luts + 256u, OXN_MOE_LUT4_IQ3_XXS);
        asm volatile("syncht" ::: "memory");
    }

    int use_pool = 0;
    if (pool && pool->n_workers > 0) {
        if (oxn_hvx_pool_enter(pool) > 0) use_pool = 1;
    }
    int t0_hvx = oxn_hvx_t0_lock(pool);
    if (!use_pool && !t0_hvx) return OXN_GEMM_EVTCM;

    /* Inter-expert / inter-slice pipeline state */
    struct moe_prefetched cur_gate_pre = { 0u, { 0u, 0u }, { 0u, 0u }, 0u, 0u };
    uint32_t cur_a             = 0u;
    uint32_t cur_act_seq       = 0u;
    int      has_cur_act       = 0;
    int      cur_act_need_wait = 0;
    uint32_t prev_obuf_seq     = 0u;
    int      has_prev_obuf     = 0;
    /* GATHER_ROWS pipeline state: raw_buf holds DDR-gathered rows, idx_buf[2] double-buffers tok_idx */
    uint32_t cur_idx_slot      = 0u;
    int      cur_raw_ready     = 0;
    uint32_t cur_raw_seq       = 0u;
    int      has_cur_raw_seq   = 0;

    int rc = 0;
    for (uint32_t e = 0; e < E && !rc; e++) {
        const struct oxn_moe_desc d = descs[e];
        const uint32_t r_tiles = oxn_moe_desc_rtiles(d.r_tiles, flags);
        const uint8_t *w_gate = per_expert_wslot
            ? (slots[d.r_tiles >> 16].va + d.w_off)
            : (w_base + d.w_off);
        const uint8_t *w_up   = w_gate + gate_mat_bytes;
        const uint8_t *w_down = w_up   + gate_mat_bytes;

        for (uint32_t r0 = 0; r0 < r_tiles && !rc; r0 += R_cap) {
            const uint32_t R = (r_tiles - r0) < R_cap ? (r_tiles - r0) : R_cap;
            const uint8_t *x_ptr = gather_rows ? NULL : (x_base + d.x_off + (size_t)r0 * nkt_k * OXN_TB);
            const uint32_t x_bytes = R * nkt_k * OXN_TB;
            const uint32_t cur_idx_off = d.x_off + r0 * 64u;

            /* Determine next work item (next slice of this expert, or slice 0 of expert e+1) */
            int has_next_item = 0;
            uint32_t next_a = dbl_abuf ? (cur_a ^ 1u) : 0u;
            uint32_t next_nR = 0u;
            uint32_t next_idx_off = 0u;
            struct moe_next_pref next_item_pref;
            memset(&next_item_pref, 0, sizeof(next_item_pref));
            if (r0 + R < r_tiles) {
                const uint32_t nR = (r_tiles - (r0 + R)) < R_cap ? (r_tiles - (r0 + R)) : R_cap;
                has_next_item = 1;
                next_nR = nR;
                next_idx_off = d.x_off + (r0 + R) * 64u;
                next_item_pref.w_ddr        = w_gate;
                next_item_pref.no           = nkt_ff;
                next_item_pref.C            = C_gu;
                next_item_pref.strip        = gu_strip;
                next_item_pref.kind         = gate_kind;
                next_item_pref.nb           = K / 256u;
                if (!gather_rows) {
                    next_item_pref.next_abuf    = (!gate_only || dbl_abuf) ? abuf[next_a] : NULL;
                    next_item_pref.next_x       = x_base + d.x_off + (size_t)(r0 + R) * nkt_k * OXN_TB;
                    next_item_pref.next_x_bytes = nR * nkt_k * OXN_TB;
                }
            } else if (e + 1u < E) {
                const struct oxn_moe_desc nd = descs[e + 1u];
                const uint32_t nr_tiles = oxn_moe_desc_rtiles(nd.r_tiles, flags);
                const uint32_t nR = nr_tiles < R_cap ? nr_tiles : R_cap;
                const uint8_t *nw_gate = per_expert_wslot
                    ? (slots[nd.r_tiles >> 16].va + nd.w_off)
                    : (w_base + nd.w_off);
                has_next_item = 1;
                next_nR = nR;
                next_idx_off = nd.x_off;
                next_item_pref.w_ddr        = nw_gate;
                next_item_pref.no           = nkt_ff;
                next_item_pref.C            = C_gu;
                next_item_pref.strip        = gu_strip;
                next_item_pref.kind         = gate_kind;
                next_item_pref.nb           = K / 256u;
                if (!gather_rows) {
                    next_item_pref.next_abuf    = (!gate_only || dbl_abuf) ? abuf[next_a] : NULL;
                    next_item_pref.next_x       = x_base + nd.x_off;
                    next_item_pref.next_x_bytes = nR * nkt_k * OXN_TB;
                }
            }

            /* Wave 7: Skip redundant abuf UDMA when the next item reuses the exact same input
             * slice (e.g. Nanbeige 3-slice dense Q6_K where all 3 slices share x_off = 0). */
            const int same_next_x = gather_rows
                ? (has_next_item && next_idx_off == cur_idx_off && next_nR == R ? 1 : 0)
                : (has_next_item && next_item_pref.next_x == x_ptr && next_item_pref.next_x_bytes == x_bytes ? 1 : 0);
            if (same_next_x) {
                next_item_pref.next_abuf = NULL;
            }

            uint32_t next_idx_slot = cur_idx_slot ^ 1u;
            uint32_t next_idx_seq  = 0u;
            int      has_next_idx  = 0;

            if (gather_rows) {
                if (!has_cur_act) {
                    if (!cur_raw_ready) {
                        const uint32_t ibytes = R * 64u;
                        const uint32_t rcap = dma_queue_capacity(dq);
                        if (rcap > 4u && (pushed - popped) >= rcap - 2u) {
                            st->wait_pcycles += moe_wait(dq, &popped, popped);
                        }
                        if (!dma_queue_push(dq, dma_make_data(idx_buf[cur_idx_slot], desc_ddr + cur_idx_off),
                                            ibytes, ibytes, ibytes, 1)) {
                            rc = OXN_GEMM_EDMA; break;
                        }
                        const uint32_t iseq = pushed++;
                        st->wait_pcycles += moe_wait(dq, &popped, iseq);
                        rc = moe_push_gather_rows_ex(dq, &pushed, &popped, raw_buf, x_base, x_cap,
                                                     idx_buf[cur_idx_slot], idx_l1_buf[cur_idx_slot],
                                                     R * 32u, row_bytes, row_bytes, 0u, 0u,
                                                     &cur_raw_seq, &has_cur_raw_seq, st);
                        if (rc) break;
                    }
                    if (has_cur_raw_seq) {
                        st->wait_pcycles += moe_wait(dq, &popped, cur_raw_seq);
                        has_cur_raw_seq = 0;
                    }
                    {
                        const uint64_t r0c = moe_cycles();
                        struct moe_repack_job rj;
                        rj.dst     = abuf[cur_a];
                        rj.src     = raw_buf;
                        rj.tok_idx = idx_l1_buf[cur_idx_slot];
                        rj.R       = R;
                        rj.K       = K;
                        rj.nkt     = nkt_k;
                        atomic_init(&rj.next_rp, 0u);
                        if (use_pool) {
                            oxn_hvx_pool_submit(pool, moe_repack_worker, &rj);
                            if (t0_hvx) {
                                moe_repack_work(&rj);
                                asm volatile("syncht" ::: "memory");
                            }
                            oxn_hvx_pool_wait(pool);
                        } else {
                            moe_repack_work(&rj);
                            asm volatile("syncht" ::: "memory");
                        }
                        st->deq_pcycles += moe_cycles() - r0c;
                    }
                    has_cur_act       = 1;
                    cur_act_need_wait = 0;
                    cur_raw_ready     = 0;
                }
                /* Pre-fetch next slice's tiny u16 token index array NOW so it is already resident in
                 * idx_buf[next] before Up (or Gate in gate_only) pushes gather UDMAs into raw_buf! */
                if (has_next_item && !same_next_x) {
                    const uint32_t nibytes = next_nR * 64u;
                    const uint32_t rcap = dma_queue_capacity(dq);
                    if (rcap > 4u && (pushed - popped) >= rcap - 2u) {
                        st->wait_pcycles += moe_wait(dq, &popped, popped);
                    }
                    if (!dma_queue_push(dq, dma_make_data(idx_buf[next_idx_slot], desc_ddr + next_idx_off),
                                        nibytes, nibytes, nibytes, 1)) {
                        rc = OXN_GEMM_EDMA; break;
                    }
                    next_idx_seq = pushed++;
                    has_next_idx = 1;
                    if (gate_only) {
                        next_item_pref.next_raw_buf     = raw_buf;
                        next_item_pref.gather_x_base    = x_base;
                        next_item_pref.gather_x_cap     = x_cap;
                        next_item_pref.gather_row_bytes = row_bytes;
                        next_item_pref.next_idx_vtcm    = idx_buf[next_idx_slot];
                        next_item_pref.next_idx_l1      = idx_l1_buf[next_idx_slot];
                        next_item_pref.next_idx_seq     = next_idx_seq;
                        next_item_pref.has_next_idx_seq = 1;
                        next_item_pref.next_n_rows      = next_nR * 32u;
                    }
                }
            } else if (!has_cur_act) {
                /* Push current activations only if not already resident/prefetched */
                if (!dma_queue_push(dq, dma_make_data(abuf[cur_a], x_ptr), x_bytes, x_bytes, x_bytes, 1)) {
                    rc = OXN_GEMM_EDMA; break;
                }
                cur_act_seq       = pushed++;
                has_cur_act       = 1;
                cur_act_need_wait = 1;
            }

            if (gate_only) {
                uint8_t *y_ptr = y_base + d.y_off + (size_t)r0 * nkt_ff * OXN_TB;
                struct moe_prefetched next_gate_pre;
                uint32_t next_act_seq = 0u;
                int has_next_act = 0;
                rc = moe_run_proj(dq, (flags & OXN_MOE_F_YCOL) != 0, &pushed, &popped, pool, use_pool, t0_hvx, scales, abuf[cur_a],
                                  w_gate, K, FF, R, gate_kind, C_gu,
                                  vtcm_luts, sbuf, wbuf, NULL, obuf, y_ptr,
                                  cur_act_seq, cur_act_need_wait,
                                  prev_obuf_seq, has_prev_obuf,
                                  &cur_gate_pre,
                                  has_next_item ? &next_item_pref : NULL,
                                  &next_gate_pre, &next_act_seq, &has_next_act,
                                  NULL, NULL, NULL, st);
                if (rc) break;
                prev_obuf_seq = pushed - 1u;
                has_prev_obuf = 1;
                cur_gate_pre  = next_gate_pre;
                if (same_next_x) {
                    has_cur_act       = 1;
                    cur_act_need_wait = 0;
                } else if (gather_rows) {
                    has_cur_act       = 0;
                    cur_act_need_wait = 0;
                    cur_raw_ready     = has_next_item ? 1 : 0;
                    cur_raw_seq       = next_act_seq;
                    has_cur_raw_seq   = has_next_act;
                    cur_idx_slot     ^= 1u;
                    if (dbl_abuf) cur_a ^= 1u;
                } else {
                    cur_act_seq       = next_act_seq;
                    has_cur_act       = has_next_act;
                    cur_act_need_wait = has_next_act;
                    if (dbl_abuf) cur_a ^= 1u;
                }
                continue;
            }

            /* 1. Gate: abuf[cur_a] -> gbuf (in VTCM), prefetching w_up[0..1] + overlapping w_up[0] HVX dequant!
             *    Previous slice's Down writebacks from obuf[0..1] overlap 100% with Gate (ubuf not touched)! */
            struct moe_next_pref up_next;
            memset(&up_next, 0, sizeof(up_next));
            up_next.w_ddr = w_up;
            up_next.no    = nkt_ff;
            up_next.C     = C_gu;
            up_next.strip = gu_strip;
            up_next.kind  = gate_kind;
            up_next.nb    = K / 256u;
            struct moe_prefetched up_pre;
            rc = moe_run_proj(dq, (flags & OXN_MOE_F_YCOL) != 0, &pushed, &popped, pool, use_pool, t0_hvx, scales, abuf[cur_a],
                              w_gate, K, FF, R, gate_kind, C_gu,
                              vtcm_luts, sbuf, wbuf, gbuf, obuf, NULL,
                              cur_act_seq, cur_act_need_wait,
                              0u, 0,
                              &cur_gate_pre, &up_next, &up_pre, NULL, NULL,
                              NULL, NULL, NULL, st);
            if (rc) break;

            /* 2. Up: abuf[cur_a] -> ubuf (overlaid on obuf[0..1], safely waits on prev_obuf_seq at s=0!),
             *    prefetching w_down[0..1] + overlapping w_down[0] dequant & SwiGLU cols [0..pre_cols),
             *    AND pushing next-expert raw_buf gather rows AFTER w_down[0..1] & HVX launch! */
            struct moe_next_pref dn_next;
            memset(&dn_next, 0, sizeof(dn_next));
            dn_next.w_ddr = w_down;
            dn_next.no    = nkt_k;
            dn_next.C     = C_dn;
            dn_next.strip = dn_strip;
            dn_next.kind  = down_kind;
            dn_next.nb    = FF / 256u;
            if (gather_rows && has_next_idx) {
                dn_next.next_raw_buf     = raw_buf;
                dn_next.gather_x_base    = x_base;
                dn_next.gather_x_cap     = x_cap;
                dn_next.gather_row_bytes = row_bytes;
                dn_next.next_idx_vtcm    = idx_buf[next_idx_slot];
                dn_next.next_idx_l1      = idx_l1_buf[next_idx_slot];
                dn_next.next_idx_seq     = next_idx_seq;
                dn_next.has_next_idx_seq = 1;
                dn_next.next_n_rows      = next_nR * 32u;
            }

            const uint32_t up_C       = nkt_ff < C_gu ? nkt_ff : C_gu;
            const uint32_t up_n_steps = (nkt_ff + up_C - 1u) / up_C;
            const uint32_t pre_cols   = (up_n_steps >= 2u) ? ((up_n_steps - 1u) * up_C) : 0u;
            struct moe_swiglu_rect_job pre_sj;
            if (pre_cols > 0u) {
                pre_sj.gbuf    = gbuf;
                pre_sj.ubuf    = ubuf;
                pre_sj.R       = R;
                pre_sj.nkt_ff  = nkt_ff;
                pre_sj.c_start = 0u;
                pre_sj.c_cnt   = pre_cols;
                atomic_init(&pre_sj.next_tile, 0u);
            }
            int pre_swiglu_done = 0;
            uint32_t up_gather_seq = 0u;
            int      up_has_gather = 0;
            struct moe_prefetched dn_pre;
            rc = moe_run_proj(dq, (flags & OXN_MOE_F_YCOL) != 0, &pushed, &popped, pool, use_pool, t0_hvx, scales, abuf[cur_a],
                              w_up, K, FF, R, gate_kind, C_gu,
                              vtcm_luts, sbuf, wbuf, ubuf, obuf, NULL,
                              0u, 0,
                              prev_obuf_seq, has_prev_obuf,
                              &up_pre, &dn_next, &dn_pre,
                              &up_gather_seq, &up_has_gather,
                              (pre_cols > 0u && use_pool) ? &pre_sj : NULL, &pre_swiglu_done,
                              NULL, st);
            if (rc) break;
            has_prev_obuf = 0; /* Up waited on prev_obuf_seq before writing ubuf */

            /* 3. In-VTCM 4-thread HVX Q15 SwiGLU tail: only remaining cols [done_cols..nkt_ff)! */
            {
                const uint32_t done_cols = pre_swiglu_done ? pre_cols : 0u;
                const uint32_t rem_cols  = nkt_ff - done_cols;
                if (rem_cols > 0u) {
                    const uint64_t s0 = moe_cycles();
                    struct moe_swiglu_rect_job sj;
                    sj.gbuf    = gbuf;
                    sj.ubuf    = ubuf;
                    sj.R       = R;
                    sj.nkt_ff  = nkt_ff;
                    sj.c_start = done_cols;
                    sj.c_cnt   = rem_cols;
                    atomic_init(&sj.next_tile, 0u);
                    if (use_pool) {
                        oxn_hvx_pool_submit(pool, moe_swiglu_rect_worker, &sj);
                        if (t0_hvx) {
                            moe_swiglu_rect_work(&sj);
                            asm volatile("syncht" ::: "memory");
                        }
                        oxn_hvx_pool_wait(pool);
                    } else {
                        moe_swiglu_rect_work(&sj);
                        asm volatile("syncht" ::: "memory");
                    }
                    st->deq_pcycles += moe_cycles() - s0;
                }
            }

            /* 4. Down: gbuf -> Y_e in DDR, prefetching w_gate(e+1)[0..1] (and abuf in non-gather mode)
             *    AND overlapping moe_repack_work(e+1) into abuf[next_a] as soon as raw_buf lands -> 0 ms repack stall! */
            uint8_t *y_ptr = y_base + d.y_off + (size_t)r0 * nkt_k * OXN_TB;
            struct moe_prefetched next_gate_pre;
            uint32_t next_act_seq = 0u;
            int has_next_act = 0;
            struct moe_repack_job next_rj;
            struct moe_repack_opt ropt;
            int repack_done = 0;
            const int want_repack = (gather_rows && has_next_idx && use_pool) ? 1 : 0;
            if (want_repack) {
                next_rj.dst     = abuf[next_a];
                next_rj.src     = raw_buf;
                next_rj.tok_idx = idx_l1_buf[next_idx_slot];
                next_rj.R       = next_nR;
                next_rj.K       = K;
                next_rj.nkt     = nkt_k;
                atomic_init(&next_rj.next_rp, 0u);
                ropt.job         = &next_rj;
                ropt.raw_seq     = up_gather_seq;
                ropt.has_raw_seq = up_has_gather;
                ropt.out_done    = &repack_done;
            }
            rc = moe_run_proj(dq, (flags & OXN_MOE_F_YCOL) != 0, &pushed, &popped, pool, use_pool, t0_hvx, scales, gbuf,
                              w_down, FF, K, R, down_kind, C_dn,
                              vtcm_luts, sbuf, wbuf, NULL, obuf, y_ptr,
                              0u, 0,
                              0u, 0,
                              &dn_pre,
                              has_next_item ? &next_item_pref : NULL,
                              &next_gate_pre, &next_act_seq, &has_next_act,
                              NULL, NULL,
                              want_repack ? &ropt : NULL, st);
            if (rc) break;

            prev_obuf_seq = pushed - 1u;
            has_prev_obuf = 1;
            cur_gate_pre  = next_gate_pre;
            if (same_next_x) {
                has_cur_act       = 1;
                cur_act_need_wait = 0;
            } else if (gather_rows) {
                if (repack_done) {
                    has_cur_act       = 1;
                    cur_act_need_wait = 0;
                    cur_raw_ready     = 0;
                    has_cur_raw_seq   = 0;
                } else {
                    has_cur_act       = 0;
                    cur_act_need_wait = 0;
                    cur_raw_ready     = has_next_idx ? 1 : 0;
                    cur_raw_seq       = up_gather_seq;
                    has_cur_raw_seq   = up_has_gather;
                }
                cur_idx_slot ^= 1u;
                if (dbl_abuf) cur_a ^= 1u;
            } else {
                cur_act_seq       = next_act_seq;
                has_cur_act       = has_next_act;
                cur_act_need_wait = has_next_act;
                if (dbl_abuf) cur_a ^= 1u;
            }
        }
    }

    if (popped < pushed) st->wait_pcycles += moe_wait(dq, &popped, pushed - 1u);
    if (t0_hvx) oxn_hvx_t0_unlock(pool);
    if (use_pool) oxn_hvx_pool_leave(pool);

    st->rblk = R_cap;
    st->cblk = C_gu;
    st->pcycles = moe_cycles() - t_begin;
    return rc;
}
