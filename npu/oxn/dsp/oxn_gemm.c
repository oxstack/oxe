/* SPDX-License-Identifier: MIT
 * oxn fp16 / W8 / native quantized (Q4_K, Q5_K, Q6_K, LUT4) HMX GEMM (Hexagon v73), see oxn_gemm.h.
 *
 * The inner HMX loop (oxn_hmx_dot_block) is adapted from core_dot_chunk_fp16 in
 * llama.cpp ggml/src/ggml-hexagon/htp/hmx-mm-kernels-tiled.h
 * (MIT, Copyright (c) 2023-2026 The ggml authors; see ggml/LICENSE-ggml).
 * The blocking, cb-outer weight-stationary loop, native quant integration, and DMA pipeline
 * around it are oxn's own.
 */
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "hmx-utils.h"
#include "hex-utils.h"
#include "dma-queue.h"
#include "oxn_gemm.h"
#include "oxn_w8_hvx.h"
#include "oxn_moe_hvx.h"
#include "oxn_hvx_pool.h"
#include "../common/oxn_tiles.h"
#include "../common/oxn_w8.h"
#include "../common/oxn_moe_check.h"
#include "../common/oxn_proto.h"

#define OXN_TB OXN_TILE_BYTES  /* 2048 */

static inline uint64_t oxn_cycles(void) {
    uint64_t c;
    __asm__ __volatile__(" %0 = c15:14\n" : "=r"(c));
    return c;
}

static inline uint32_t align_up_u32(uint32_t v, uint32_t a) { return (v + a - 1u) & ~(a - 1u); }

/* R x C output tiles; act rows [R][nkt], weight cols [C][nkt]. Output tile (r, c) goes to
 * out + (r*out_stride_r + c*out_stride_c) tiles: [r][c] is (C, 1), column-major [c][r] is (1, R). */
void oxn_hmx_dot_block(uint16_t * restrict out, uint32_t out_stride_r, uint32_t out_stride_c,
                              const uint16_t * restrict act, const uint16_t * restrict wt,
                              const uint16_t * restrict scales, uint32_t R, uint32_t C, uint32_t nkt) {
    asm volatile(HMX_SET_BIAS("%0") :: "r"((unsigned int) scales));
    const size_t dot_stride = (size_t) nkt * OXN_TILE_ELMS;
    const uint32_t n_loops  = nkt / 32;
    const uint32_t rem      = nkt % 32;
    const uint32_t rem_rng  = 2048u * rem - 1;

    for (uint32_t r = 0; r < R; ++r) {
        const uint16_t * row_base = act + r * dot_stride;
        const uint16_t * col_base = wt;
        uint16_t * out_tile = out + (size_t) r * out_stride_r * OXN_TILE_ELMS;
        for (uint32_t c = 0; c < C; ++c) {
            const uint16_t * rt = row_base;
            const uint16_t * ct = col_base;
            asm volatile(HMX_CLRACC_F16());
            for (uint32_t l = 0; l < n_loops; ++l) {
                asm volatile(HMX_LOAD_MPY_DEEP_F16("%1", "%2", "%0") : : "r"(65535), "r"(rt), "r"(ct));
                rt += 32 * OXN_TILE_ELMS;
                ct += 32 * OXN_TILE_ELMS;
            }
            if (rem) {
                asm volatile(HMX_LOAD_MPY_DEEP_F16("%1", "%2", "%0") : : "r"(rem_rng), "r"(rt), "r"(ct));
            }
            asm volatile(HMX_STORE_AFTER_F16("%0", "%1") : : "r"(out_tile), "r"(0) : "memory");
            col_base += dot_stride;
            out_tile += out_stride_c * OXN_TILE_ELMS;
        }
    }
}

/* wait until the DMA transfer with push sequence number `seq` (0-based) is complete */
static inline uint64_t wait_seq(dma_queue * dq, uint32_t * popped, uint32_t seq) {
    if (*popped > seq) return 0;
    uint64_t t0 = oxn_cycles();
    while (*popped <= seq) {
        dma_queue_pop(dq);
        (*popped)++;
    }
    return oxn_cycles() - t0;
}

/* Wave E56 (B3): Push a contiguous batch of 1D descriptors onto ring0 using a
 * single dmlink() at the tail, avoiding per-row DMA frontend stalls in WRITE_OUT.
 * Wait: preserves exact dma_ring push_idx/data/desc semantics and returns count pushed. */
static inline int gemm_dma_push_batch_1d(dma_queue * dq, uint32_t * pushed, uint32_t * popped,
                                         struct oxn_gemm_stats * st,
                                         uint8_t * const * dsts, const uint8_t * const * srcs,
                                         uint32_t size, uint32_t count) {
    if (count == 0u) return 0;
    if (size == 0u || size > DMA_MAX_SIZE_24B || count == 1u) {
        const uint32_t _rcap = dma_queue_capacity(dq);
        for (uint32_t i = 0u; i < count; ++i) {
            if (_rcap > 4u && (*pushed - *popped) >= _rcap - 2u) {
                st->wait_pcycles += wait_seq(dq, popped, *popped);
            }
            if (!dma_queue_push(dq, dma_make_data(dsts[i], srcs[i]), size, size, size, 1)) return -1;
            (*pushed)++;
        }
        return 0;
    }
    dma_ring * r = dq->ring0;
    const uint32_t _rcap = r->capacity;
    while (_rcap > count + 2u && (*pushed - *popped) + count >= _rcap - 1u) {
        st->wait_pcycles += wait_seq(dq, popped, *popped);
    }
    /* Ensure room in ring0 */
    if (r->trace != NULL || ((r->push_idx + count) & r->idx_mask) == r->pop_idx ||
        dma_ring_depth(r) + count >= r->capacity - 1u) {
        for (uint32_t i = 0u; i < count; ++i) {
            if (_rcap > 4u && (*pushed - *popped) >= _rcap - 2u) {
                st->wait_pcycles += wait_seq(dq, popped, *popped);
            }
            if (!dma_queue_push(dq, dma_make_data(dsts[i], srcs[i]), size, size, size, 1)) return -1;
            (*pushed)++;
        }
        return 0;
    }
    uint32_t idx0 = r->push_idx;
    dma_descriptor_1d * first = (dma_descriptor_1d *) &r->desc[idx0];
    dma_descriptor_1d * prev  = NULL;
    uint32_t cur = idx0;
    for (uint32_t i = 0u; i < count; ++i) {
        dma_descriptor_1d * d = (dma_descriptor_1d *) &r->desc[cur];
        d->next       = NULL;
        d->size       = size;
        d->desc_size  = 0;
        d->dst_comp   = 0;
        d->src_comp   = 0;
        d->dst_bypass = 1;
        d->src_bypass = 1;
        d->order      = 0;
        d->done       = 0;
        d->src        = (uint32_t)(dma_addr_t)srcs[i];
        d->dst        = (uint32_t)(dma_addr_t)dsts[i];
        r->data[cur]  = dma_make_data(dsts[i], srcs[i]);
        if (prev) prev->next = d;
        prev = d;
        cur = (cur + 1u) & r->idx_mask;
    }
    /* Release each distinct 128B cache line tail-to-head (4x fewer release:at ops);
     * skip `first`'s cache line here because dmlink() releases `first` last. */
    const uintptr_t first_line = (uintptr_t)first & ~(uintptr_t)127u;
    uintptr_t prev_line = 0u;
    for (int i = (int)count - 1; i >= 1; --i) {
        uint32_t ci = (idx0 + (uint32_t)i) & r->idx_mask;
        const uintptr_t line = (uintptr_t)&r->desc[ci] & ~(uintptr_t)127u;
        if (line != first_line && line != prev_line) {
            asm volatile(" release(%0):at" : : "r"((void *)line) : "memory");
            prev_line = line;
        }
    }
    dmlink(r->tail, first);
    r->tail     = (dma_descriptor_2d *)prev;
    r->push_idx = cur;
    *pushed    += count;
    return 0;
}


int oxn_gemm_hmx(uint8_t * vtcm, uint32_t vtcm_bytes, dma_queue * dq,
                 const uint16_t * xt, const uint16_t * wt, uint16_t * yt,
                 uint32_t T, uint32_t K, uint32_t O, struct oxn_gemm_stats * st) {
    static const struct oxn_gemm_opts zero_opts = { 0, 0, 0 };
    return oxn_gemm_hmx2(vtcm, vtcm_bytes, dq, xt, wt, yt, T, K, O, &zero_opts, st);
}

/* Unified work-stealing HVX dequant job for W8 and native 4/5/6-bit formats. */
struct gemm_deq_job {
    uint16_t *dst;
    const uint8_t *src;
    const uint8_t *vtcm_lut128; /* non-NULL for LUT4 formats */
    uint32_t total;             /* W8: ntiles; native: Cb * nb super-blocks (8 tiles each) */
    uint32_t chunk;             /* W8: tiles per steal; native: super-blocks per steal (1..4) */
    uint32_t nb;                /* native: K / 256 */
    uint32_t strip_bytes;       /* native: oxn_moe_strip32_bytes(native_kind, K) */
    int      native_kind;       /* -1 for W8, else enum oxn_moe_kind */
    atomic_uint next;
};

static inline uint32_t w8_deq_chunk(uint32_t ntiles) {
    uint32_t c = ntiles >> 4;
    if (c < 1u) c = 1u;
    if (c > 16u) c = 16u;
    return c;
}

static inline uint32_t native_deq_chunk(uint32_t total) {
    if (total >= 48u) return 4u;
    if (total >= 8u)  return 2u;
    return 1u;
}

static inline uint32_t gemm_div_nb(uint32_t idx, uint32_t nb, uint32_t inv_nb) {
    return (nb == 1u) ? idx : (uint32_t)(((uint64_t)idx * inv_nb) >> 32);
}

static __attribute__((noinline)) void gemm_deq_lut4_loop(struct gemm_deq_job *j) {
    const uint32_t total       = j->total;
    const uint32_t chunk       = j->chunk;
    const uint32_t nb          = j->nb;
    const uint32_t inv_nb      = (nb > 1u) ? (uint32_t)((0x100000000ull + nb - 1u) / nb) : 0u;
    const uint32_t strip_bytes = j->strip_bytes;
    const HVX_Vector v_lut     = hvx_vmem(j->vtcm_lut128);
    for (;;) {
        const uint32_t start = atomic_fetch_add_explicit(&j->next, chunk, memory_order_relaxed);
        if (start >= total) break;
        const uint32_t end = (start + chunk < total) ? (start + chunk) : total;
        uint32_t c  = gemm_div_nb(start, nb, inv_nb);
        uint32_t kb = start - c * nb;
        for (uint32_t idx = start; idx < end; idx++) {
            oxn_moe_lut4_k256_hvx(j->dst + (size_t)idx * 8u * OXN_TILE_ELMS,
                                  j->src + (size_t)c * strip_bytes, nb, kb, v_lut);
            if (++kb == nb) { kb = 0u; c++; }
        }
    }
}

static __attribute__((noinline)) void gemm_deq_q4k_loop(struct gemm_deq_job *j) {
    const uint32_t total       = j->total;
    const uint32_t chunk       = j->chunk;
    const uint32_t nb          = j->nb;
    const uint32_t inv_nb      = (nb > 1u) ? (uint32_t)((0x100000000ull + nb - 1u) / nb) : 0u;
    const uint32_t strip_bytes = j->strip_bytes;
    for (;;) {
        const uint32_t start = atomic_fetch_add_explicit(&j->next, chunk, memory_order_relaxed);
        if (start >= total) break;
        const uint32_t end = (start + chunk < total) ? (start + chunk) : total;
        uint32_t c  = gemm_div_nb(start, nb, inv_nb);
        uint32_t kb = start - c * nb;
        for (uint32_t idx = start; idx < end; idx++) {
            oxn_moe_q45k_k256_hvx(j->dst + (size_t)idx * 8u * OXN_TILE_ELMS,
                                  j->src + (size_t)c * strip_bytes, nb, kb, 0);
            if (++kb == nb) { kb = 0u; c++; }
        }
    }
}

static __attribute__((noinline)) void gemm_deq_q5k_loop(struct gemm_deq_job *j) {
    const uint32_t total       = j->total;
    const uint32_t chunk       = j->chunk;
    const uint32_t nb          = j->nb;
    const uint32_t inv_nb      = (nb > 1u) ? (uint32_t)((0x100000000ull + nb - 1u) / nb) : 0u;
    const uint32_t strip_bytes = j->strip_bytes;
    for (;;) {
        const uint32_t start = atomic_fetch_add_explicit(&j->next, chunk, memory_order_relaxed);
        if (start >= total) break;
        const uint32_t end = (start + chunk < total) ? (start + chunk) : total;
        uint32_t c  = gemm_div_nb(start, nb, inv_nb);
        uint32_t kb = start - c * nb;
        for (uint32_t idx = start; idx < end; idx++) {
            oxn_moe_q45k_k256_hvx(j->dst + (size_t)idx * 8u * OXN_TILE_ELMS,
                                  j->src + (size_t)c * strip_bytes, nb, kb, 1);
            if (++kb == nb) { kb = 0u; c++; }
        }
    }
}

static __attribute__((noinline)) void gemm_deq_q6k_loop(struct gemm_deq_job *j) {
    const uint32_t total       = j->total;
    const uint32_t chunk       = j->chunk;
    const uint32_t nb          = j->nb;
    const uint32_t inv_nb      = (nb > 1u) ? (uint32_t)((0x100000000ull + nb - 1u) / nb) : 0u;
    const uint32_t strip_bytes = j->strip_bytes;
    for (;;) {
        const uint32_t start = atomic_fetch_add_explicit(&j->next, chunk, memory_order_relaxed);
        if (start >= total) break;
        const uint32_t end = (start + chunk < total) ? (start + chunk) : total;
        uint32_t c  = gemm_div_nb(start, nb, inv_nb);
        uint32_t kb = start - c * nb;
        for (uint32_t idx = start; idx < end; idx++) {
            oxn_moe_q6k_k256_hvx(j->dst + (size_t)idx * 8u * OXN_TILE_ELMS,
                                 j->src + (size_t)c * strip_bytes, nb, kb);
            if (++kb == nb) { kb = 0u; c++; }
        }
    }
}

static __attribute__((noinline)) void gemm_deq_worker(void *arg, uint32_t tid, uint32_t nw) {
    (void)tid;
    (void)nw;
    struct gemm_deq_job *j = (struct gemm_deq_job *)arg;
    if (j->native_kind < 0) {
        const uint32_t ntiles = j->total;
        const uint32_t chunk  = j->chunk;
        for (;;) {
            const uint32_t start = atomic_fetch_add_explicit(&j->next, chunk, memory_order_relaxed);
            if (start >= ntiles) break;
            const uint32_t end = (start + chunk < ntiles) ? (start + chunk) : ntiles;
            oxn_w8_dequant_tiles(j->dst + (size_t)start * OXN_TILE_ELMS,
                                 j->src + (size_t)start * OXN_W8_TILE_BYTES,
                                 end - start);
        }
    } else if (j->native_kind <= (int)OXN_MOE_LUT4_IQ3_XXS) {
        gemm_deq_lut4_loop(j);
    } else if (j->native_kind == (int)OXN_MOE_Q4K_8X8) {
        gemm_deq_q4k_loop(j);
    } else if (j->native_kind == (int)OXN_MOE_Q5K_8X8) {
        gemm_deq_q5k_loop(j);
    } else {
        gemm_deq_q6k_loop(j);
    }
}

static inline void gemm_deq_prepare(struct gemm_deq_job *j, uint16_t *dst, const uint8_t *src,
                                    uint32_t Cb, uint32_t nkt) {
    j->dst = dst;
    j->src = src;
    if (j->native_kind < 0) {
        j->total = Cb * nkt;
        j->chunk = w8_deq_chunk(j->total);
    } else {
        j->total = Cb * j->nb;
        j->chunk = native_deq_chunk(j->total);
    }
    atomic_store_explicit(&j->next, 0u, memory_order_relaxed);
}

static inline int gemm_flags_to_native_kind(uint32_t wf) {
    switch (wf) {
        case OXN_GF_Q4K:          return (int)OXN_MOE_Q4K_8X8;
        case OXN_GF_Q5K:          return (int)OXN_MOE_Q5K_8X8;
        case OXN_GF_Q6K:          return (int)OXN_MOE_Q6K_8X8;
        case OXN_GF_LUT4_IQ4_XS:  return (int)OXN_MOE_LUT4_IQ4_XS;
        case OXN_GF_LUT4_IQ3_S:   return (int)OXN_MOE_LUT4_IQ3_S;
        case OXN_GF_LUT4_IQ3_XXS: return (int)OXN_MOE_LUT4_IQ3_XXS;
        default:                  return -1;
    }
}

/* W9-3: Fused gate+up HVX SwiGLU epilogue (OXN_GF_SWIGLU).
 * obuf holds Rb x Cb interleaved [g_j, u_j] 32-col tiles; writes half-width Rb x (Cb/2) fp16 tiles into hbuf.
 * Marked noinline so oxn_gemm_hmx3 (T0) emits 0 HVX instructions. */
struct gemm_swiglu_job {
    uint16_t       *hbuf;
    const uint16_t *obuf;
    uint32_t        Rb;
    uint32_t        Ch;       /* Cb / 2 */
    uint32_t        R_stride; /* R (used when ycol != 0) */
    uint32_t        C_stride; /* C (used when ycol == 0) */
    uint32_t        ycol;
    uint32_t        total_nw;
};

static __attribute__((noinline)) void gemm_swiglu_worker(void *arg, uint32_t tid, uint32_t nw_pool) {
    const struct gemm_swiglu_job *j = (const struct gemm_swiglu_job *)arg;
    const uint32_t nw           = j->total_nw ? j->total_nw : nw_pool;
    const uint32_t total_chunks = j->Rb * j->Ch * 4u; /* 4 chunks of 4 HVX vecs (256 fp16) per 32x32 tile */
    const uint32_t start        = (total_chunks * tid) / nw;
    const uint32_t end          = (total_chunks * (tid + 1u)) / nw;
    if (end <= start) return;

    const uint32_t Ch     = j->Ch;
    const uint32_t C_full = j->C_stride;
    const uint32_t C_half = C_full >> 1;
    const uint32_t R_str  = j->R_stride;
    const uint32_t ycol   = j->ycol;

    uint32_t tile_idx = start >> 2;
    uint32_t sub      = start & 3u;
    uint32_t r        = tile_idx / Ch;
    uint32_t p        = tile_idx - r * Ch;

    for (uint32_t idx = start; idx < end; idx++) {
        const size_t el_off = (size_t)sub * 256u;
        const uint16_t *g_tile;
        const uint16_t *u_tile;
        uint16_t       *h_tile;
        if (ycol) {
            g_tile = j->obuf + ((size_t)(2u * p)      * R_str + r) * OXN_TILE_ELMS + el_off;
            u_tile = j->obuf + ((size_t)(2u * p + 1u) * R_str + r) * OXN_TILE_ELMS + el_off;
            h_tile = j->hbuf + ((size_t)p             * R_str + r) * OXN_TILE_ELMS + el_off;
        } else {
            g_tile = j->obuf + ((size_t)r * C_full + 2u * p)      * OXN_TILE_ELMS + el_off;
            u_tile = j->obuf + ((size_t)r * C_full + 2u * p + 1u) * OXN_TILE_ELMS + el_off;
            h_tile = j->hbuf + ((size_t)r * C_half + p)           * OXN_TILE_ELMS + el_off;
        }
        oxn_moe_swiglu_vecs(h_tile, g_tile, u_tile, 4u);
        if (++sub == 4u) {
            sub = 0u;
            if (++p == Ch) { p = 0u; r++; }
        }
    }
}

int oxn_gemm_hmx2(uint8_t * vtcm, uint32_t vtcm_bytes, dma_queue * dq,
                  const uint16_t * xt, const uint16_t * wt, uint16_t * yt,
                  uint32_t T, uint32_t K, uint32_t O, const struct oxn_gemm_opts * opt,
                  struct oxn_gemm_stats * st) {
    return oxn_gemm_hmx3(vtcm, vtcm_bytes, dq, xt, wt, yt, T, K, O, opt, NULL, st);
}

int oxn_gemm_hmx3(uint8_t * vtcm, uint32_t vtcm_bytes, dma_queue * dq,
                  const uint16_t * xt, const uint16_t * wt, uint16_t * yt,
                  uint32_t T, uint32_t K, uint32_t O, const struct oxn_gemm_opts * opt,
                  struct oxn_hvx_pool * pool, struct oxn_gemm_stats * st) {
    const uint64_t c_start = oxn_cycles();
    memset(st, 0, sizeof(*st));

    if (!T || !K || !O || (T % 32) || (K % 32) || (O % 32)) return OXN_GEMM_EDIM;
    if ((((uintptr_t) xt) | ((uintptr_t) wt) | ((uintptr_t) yt)) & 127u) return OXN_GEMM_EALIGN;

    const uint32_t flags = opt->flags;
    const uint32_t wf    = flags & OXN_GF_WFMT_MASK;
    if ((flags & ~OXN_GF_KNOWN) || (wf & (wf - 1u))) return OXN_GEMM_EDIM;

    const int ycol    = (flags & OXN_GF_YCOL) != 0u;
    const int swiglu  = (flags & OXN_GF_SWIGLU) != 0u;
    const int nowf    = (flags & OXN_GF_NO_WFETCH) != 0u;
    const int noyw    = (flags & OXN_GF_NO_YWRITE) != 0u;
    const int nohmx   = (flags & OXN_GF_NO_HMX) != 0u;
    const int native_kind = gemm_flags_to_native_kind(wf);
    const int is_native   = (native_kind >= 0);
    const int is_quant    = (wf == OXN_GF_W8) || is_native;
    const int need_hvx    = is_quant || swiglu;
    const int balance     = opt->R != 0 || opt->C != 0 || ycol || swiglu;

    if (is_native && (K % 256u)) return OXN_GEMM_EDIM;
    if (swiglu && ((O % 64u) || (opt->C && (opt->C & 1u)))) return OXN_GEMM_EDIM;

    const uint32_t nrt = T / 32u, nkt = K / 32u, not_ = O / 32u;
    const uint32_t not_h = swiglu ? (not_ >> 1) : not_;
    const uint32_t nb  = K / 256u;
    const uint32_t tk  = nkt * OXN_TB;  /* bytes of one row/col tile strip over K (fp16) */
    const uint32_t sk  = is_native ? oxn_moe_strip32_bytes((uint32_t)native_kind, K)
                       : (wf == OXN_GF_W8) ? (nkt * OXN_W8_TILE_BYTES)
                       : tk;
    const uint32_t s_pad = is_native ? 128u : 0u; /* hvx_vmemu trailing safety pad for native quant */
    const uint32_t hdr   = 4096u;                 /* scales (256 B) + optional LUT4 (128 B) + alignment slack */
    if (vtcm_bytes <= hdr) return OXN_GEMM_EVTCM;
    const uint32_t budget = vtcm_bytes - hdr;

    /* Try 3-way pipelined dequant (double-buffered sbuf[2] + wbuf[2] + HVX worker pool) when it
     * keeps R >= 1. Works uniformly for W8, Q4_K, Q5_K, Q6_K, and LUT4. */
    int q_pipe = (is_quant && !nowf && !nohmx && pool != NULL && pool->n_workers > 0) ? 1 : 0;

    const uint32_t c_min  = swiglu ? 2u : 1u;
    const uint32_t c_step = swiglu ? 2u : 1u;
    uint32_t C = opt->C ? (opt->C < not_ ? opt->C : not_) : (not_ < 4u ? not_ : 4u), R = 0;
    /* Wave E56 (B2): For FP16 row-major GEMM with K<=2048 and O>=4096, C=8 halves
     * WRITE_OUT dmlink transactions while keeping n_rb unchanged. */
    if (!opt->C && !is_quant && !swiglu && !ycol && K <= 2048u && O >= 4096u) {
        const uint32_t c4 = not_ < 4u ? not_ : 4u;
        uint32_t base_r = 0u;
        const uint64_t f4 = 2ull * c4 * tk;
        if (f4 < budget) base_r = (uint32_t)((budget - f4) / ((uint64_t)tk + 2ull * c4 * OXN_TB));
        if (base_r > nrt) base_r = nrt;
        const uint32_t base_nrb = base_r ? ((nrt + base_r - 1u) / base_r) : 0xffffffffu;
        const uint32_t c8 = not_ < 8u ? not_ : 8u;
        if (c8 > c4 && 2u * (c8 + 2u) + 2u <= 48u && 2ull * c8 * tk < budget) {
            uint32_t r8 = (uint32_t)((budget - 2ull * c8 * tk) / ((uint64_t)tk + 2ull * c8 * OXN_TB));
            if (r8 > nrt) r8 = nrt;
            if (r8 >= 1u && ((nrt + r8 - 1u) / r8) <= base_nrb) C = c8;
        }
    }
    if (swiglu && (C & 1u)) C &= ~1u;
    if (C < c_min) return OXN_GEMM_EDIM;
    if (q_pipe) {
        uint32_t C_try = C, R_try = 0;
        for (;;) {
            uint64_t s_blk = align_up_u32(C_try * sk + s_pad, OXN_TB);
            uint64_t w_blk = align_up_u32(C_try * tk, OXN_TB);
            uint64_t fixed = 2ull * (s_blk + w_blk);
            if (fixed < budget) {
                /* swiglu uses obuf[0] (R*C) + hbuf[2] (2*R*C/2) == 2*R*C tiles, same as obuf[2]! */
                uint64_t per_r = (uint64_t) tk + 2ull * C_try * OXN_TB;
                R_try = (uint32_t) ((budget - fixed) / per_r);
            }
            if (R_try >= 1u || C_try <= c_min) break;
            C_try -= c_step;
        }
        if (R_try >= 1u) {
            C = C_try;
            R = R_try;
        } else {
            q_pipe = 0;
        }
    }
    if (!q_pipe) {
        for (;;) {
            uint64_t fixed = is_quant
                ? ((uint64_t) align_up_u32(C * sk + s_pad, OXN_TB) + align_up_u32(C * tk, OXN_TB))
                : 2ull * C * tk;
            if (fixed < budget) {
                uint64_t per_r = (uint64_t) tk + 2ull * C * OXN_TB;
                R = (uint32_t) ((budget - fixed) / per_r);
            }
            if (R >= 1u || C <= c_min) break;
            C -= c_step;
        }
    }
    if (R < 1u) return OXN_GEMM_EVTCM;
    if (R > nrt) R = nrt;
    if (opt->R && R > opt->R) R = opt->R;

    /* balanced row blocks: the same number of blocks, sized evenly (e.g. 31 + 17 -> 24 + 24) */
    if (balance) {
        const uint32_t n_rb_bal = (nrt + R - 1u) / R;
        R = (nrt + n_rb_bal - 1u) / n_rb_bal;
    }

    /* DMA ring (64 entries): a step pushes at most 1 activation, 1 weight and C output
     * descriptors; about two steps are in flight. Keep the total below 48. */
    if (2u * (C + 2u) + 2u > 48u) return OXN_GEMM_EDIM;

    uint32_t n_rb    = (nrt + R - 1u) / R;
    const uint32_t n_cb    = (not_ + C - 1u) / C;
    uint32_t n_steps = n_rb * n_cb;

    /* Flip to cb-outer / rb-inner weight-stationary loop when n_rb > 1 and weight streaming
     * (plus HVX dequant amortization) exceeds activation re-streaming. When R <= 6, HMX work
     * per weight block is too short to hide HVX dequant, so quantized weights effectively cost
     * ~2x tk (DDR + exposed HVX dequant). Each dequantized wbuf is then reused across all n_rb
     * row blocks (2-11x less weight DDR & HVX dequant!). */
    const uint64_t w_eff = is_quant
        ? ((R <= 6u) ? (2ull * (uint64_t)tk)
                     : ((uint64_t)sk + ((uint64_t)tk >> (is_native ? 1 : 2))))
        : (uint64_t)tk;
    const int cb_outer = (n_rb > 1u && !nowf &&
                          (uint64_t)(n_rb - 1u) * (uint64_t)not_ * w_eff >
                          (uint64_t)(n_cb - 1u) * (uint64_t)nrt * (uint64_t)tk) ? 1 : 0;

    /* VTCM layout */
    const uint32_t s_blk_sz = align_up_u32(C * sk + s_pad, OXN_TB);
    const uint32_t w_blk_sz = align_up_u32(C * tk, OXN_TB);
    const uint32_t fixed_vtcm = 2048u
                              + (q_pipe ? (2u * s_blk_sz + 2u * w_blk_sz)
                                        : is_quant ? (s_blk_sz + w_blk_sz) : (2u * w_blk_sz));
    uint32_t a_blk_sz  = align_up_u32(R * tk, OXN_TB);
    uint32_t o_blk_sz  = R * C * OXN_TB;
    uint32_t base_vtcm = fixed_vtcm + a_blk_sz + 2u * o_blk_sz;
    if (base_vtcm > vtcm_bytes) return OXN_GEMM_EVTCM;
    /* In cb-outer mode, prefer double-buffered abuf[2] so activation UDMA overlaps HMX:
     * if greedy R filled VTCM for 1 abuf, trim R (keeping R >= 2) when VTCM permits 2 abufs. */
    if (cb_outer && (base_vtcm + a_blk_sz > vtcm_bytes) && !opt->R && fixed_vtcm < vtcm_bytes) {
        const uint64_t per_r_dbl = 2ull * (uint64_t)tk + 2ull * (uint64_t)C * OXN_TB;
        uint32_t R_dbl = (uint32_t)(((uint64_t)vtcm_bytes - fixed_vtcm) / per_r_dbl);
        if (R_dbl > nrt) R_dbl = nrt;
        if (R_dbl >= 2u) {
            if (balance) {
                const uint32_t n_rb_dbl = (nrt + R_dbl - 1u) / R_dbl;
                R_dbl = (nrt + n_rb_dbl - 1u) / n_rb_dbl;
            }
            const uint32_t a_dbl = align_up_u32(R_dbl * tk, OXN_TB);
            const uint32_t o_dbl = R_dbl * C * OXN_TB;
            if ((uint64_t)fixed_vtcm + 2ull * a_dbl + 2ull * o_dbl <= vtcm_bytes) {
                R         = R_dbl;
                n_rb      = (nrt + R - 1u) / R;
                n_steps   = n_rb * n_cb;
                a_blk_sz  = a_dbl;
                o_blk_sz  = o_dbl;
                base_vtcm = fixed_vtcm + a_blk_sz + 2u * o_blk_sz;
            }
        }
    }
    const int dbl_abuf = (cb_outer && (base_vtcm + a_blk_sz <= vtcm_bytes)) ? 1 : 0;

    uint8_t * p = vtcm;
    uint16_t * scales      = (uint16_t *) p;
    uint8_t  * vtcm_lut128 = p + 256u;               p += 2048u;
    uint16_t * abuf[2];
    abuf[0] = (uint16_t *) p;                        p += a_blk_sz;
    if (dbl_abuf) {
        abuf[1] = (uint16_t *) p;                    p += a_blk_sz;
    } else {
        abuf[1] = abuf[0];
    }
    uint8_t * sbuf[2] = { NULL, NULL };
    uint16_t * wbuf[2];
    if (q_pipe) {
        sbuf[0] = p;                                 p += s_blk_sz;
        sbuf[1] = p;                                 p += s_blk_sz;
        wbuf[0] = (uint16_t *) p;                    p += w_blk_sz;
        wbuf[1] = (uint16_t *) p;                    p += w_blk_sz;
    } else if (is_quant) {
        sbuf[0] = p;                                 p += s_blk_sz;
        sbuf[1] = sbuf[0];
        wbuf[0] = (uint16_t *) p;                    p += w_blk_sz;
        wbuf[1] = wbuf[0];                           /* single-buf quant fallback */
    } else {
        wbuf[0] = (uint16_t *) p;                    p += w_blk_sz;
        wbuf[1] = (uint16_t *) p;                    p += w_blk_sz;
    }
    uint16_t * obuf[2];
    uint16_t * hbuf[2] = { NULL, NULL };
    int dbl_obuf = 0;
    if (swiglu) {
        const uint32_t h_blk_sz = R * (C >> 1) * OXN_TB;
        const uint64_t cur_used = (uint64_t)(p - vtcm) + (uint64_t)o_blk_sz + 2ull * h_blk_sz;
        dbl_obuf = (((q_pipe && cb_outer) || (!q_pipe && !cb_outer && !is_quant && pool != NULL && pool->n_workers > 0u && !nohmx))
                    && cur_used + (uint64_t)o_blk_sz <= vtcm_bytes) ? 1 : 0;
        obuf[0] = (uint16_t *) p;                    p += o_blk_sz;
        if (dbl_obuf) {
            obuf[1] = (uint16_t *) p;                p += o_blk_sz;
        } else {
            obuf[1] = obuf[0];
        }
        hbuf[0] = (uint16_t *) p;                    p += h_blk_sz;
        hbuf[1] = (uint16_t *) p;                    p += h_blk_sz;
    } else {
        obuf[0] = (uint16_t *) p;                    p += o_blk_sz;
        obuf[1] = (uint16_t *) p;                    p += o_blk_sz;
    }
    st->vtcm_used = (uint32_t) (p - vtcm);
    if (st->vtcm_used > vtcm_bytes) return OXN_GEMM_EVTCM;

    /* HMX column scales (bytes 0..255) + optional LUT4 table (bytes 256..383):
     * Quantized paths pre-scale weights by 64x in HVX dequant -> HMX hardware column scale 1/64 (0x2400).
     * Raw FP16 weights use identity column scale 1.0 (0x3c00). */
    {
        const uint32_t col_sc = is_quant ? OXN_HMX_W_INV_SCALE : 0x00003c00u;
        volatile uint32_t * s32 = (volatile uint32_t *) scales;
        for (int i = 0; i < 32; i++) s32[i] = col_sc;
        for (int i = 32; i < 64; i++) s32[i] = 0;
        if (is_native && native_kind <= (int)OXN_MOE_LUT4_IQ3_XXS) {
            oxn_moe_init_lut_vtcm(vtcm_lut128, (uint32_t)native_kind);
            asm volatile("syncht" ::: "memory");
        }
    }

    /* output tile strides inside obuf, in tiles: [r][c] (row-major) or [c][r] (OXN_GF_YCOL) */
    const uint32_t os_r = ycol ? 1u : C;
    const uint32_t os_c = ycol ? R : 1u;

    uint32_t pushed = 0, popped = 0;
    uint32_t w_seq[2]   = { 0, 0 };  /* fp16: seq of the weight block in wbuf[slot] */
    uint32_t s_seq[2]   = { 0, 0 };  /* quant: seq of the staging block in sbuf[slot] */
    uint32_t a_seq[2]   = { 0, 0 };
    uint32_t out_seq[2] = { 0, 0 };  /* seq of the last descriptor of the write-back of step s&1 */

    int q_pipe_entered = 0;
    int t0_hvx         = 0;
    int deq_pending    = 0;
    int sw_pending     = 0;

    struct gemm_deq_job deq_job;
    memset(&deq_job, 0, sizeof(deq_job));
    deq_job.vtcm_lut128 = vtcm_lut128;
    deq_job.nb          = nb;
    deq_job.strip_bytes = sk;
    deq_job.native_kind = native_kind;
    atomic_init(&deq_job.next, 0u);

#define PUSH(dst, src, dstr, sstr, rsz, nr)                                                   \
    do {                                                                                      \
        const uint32_t _rcap = dma_queue_capacity(dq);                                        \
        if (_rcap > 4u && (pushed - popped) >= _rcap - 2u) {                                  \
            st->wait_pcycles += wait_seq(dq, &popped, popped);                                \
        }                                                                                     \
        if (!dma_queue_push(dq, dma_make_data((dst), (src)), (dstr), (sstr), (rsz), (nr))) { \
            while (popped < pushed) { dma_queue_pop(dq); popped++; }                          \
            if (deq_pending || sw_pending) { oxn_hvx_pool_wait(pool); deq_pending = 0; sw_pending = 0; } \
            if (t0_hvx) oxn_hvx_t0_unlock(pool);                                              \
            if (q_pipe_entered) oxn_hvx_pool_leave(pool);                                     \
            return OXN_GEMM_EDMA;                                                             \
        }                                                                                     \
        pushed++;                                                                             \
    } while (0)

#define RUN_SWIGLU(SLOT_IDX, RB_VAL, CB_VAL)                                                  \
    do {                                                                                      \
        const uint64_t _s0 = oxn_cycles();                                                    \
        const uint32_t _pnw = q_pipe_entered ? pool->active_workers : 0u;                     \
        const uint32_t _tnw = _pnw + (t0_hvx ? 1u : 0u);                                      \
        struct gemm_swiglu_job _sj = {                                                        \
            hbuf[(SLOT_IDX)], obuf[(SLOT_IDX)], (RB_VAL), (CB_VAL) >> 1, R, C, (uint32_t)ycol, \
            _tnw ? _tnw : 1u                                                                  \
        };                                                                                    \
        if (q_pipe_entered) {                                                                 \
            oxn_hvx_pool_submit(pool, gemm_swiglu_worker, &_sj);                              \
            if (t0_hvx) {                                                                     \
                gemm_swiglu_worker(&_sj, _pnw, _sj.total_nw);                                 \
                asm volatile("syncht" ::: "memory");                                          \
            }                                                                                 \
            oxn_hvx_pool_wait(pool);                                                          \
        } else {                                                                              \
            gemm_swiglu_worker(&_sj, 0u, 1u);                                                 \
            asm volatile("syncht" ::: "memory");                                              \
        }                                                                                     \
        st->deq_pcycles += oxn_cycles() - _s0;                                                \
    } while (0)

#define WRITE_OUT(SLOT_IDX, RB_IDX, CB_IDX, RB_VAL, CB_VAL)                                   \
    do {                                                                                      \
        if (!noyw) {                                                                          \
            if (swiglu) {                                                                     \
                const uint32_t _Ch = (CB_VAL) >> 1;                                           \
                const uint32_t _Ch_str = C >> 1;                                              \
                if (ycol) {                                                                   \
                    uint8_t * _dsts[16]; const uint8_t * _srcs[16]; uint32_t _nb = 0u;        \
                    const uint32_t _sz = (RB_VAL) * OXN_TB;                                   \
                    for (uint32_t _p = 0; _p < _Ch; _p++) {                                   \
                        _dsts[_nb] = (uint8_t *) yt + ((size_t)((CB_IDX) * _Ch_str + _p) * nrt + (size_t)(RB_IDX) * R) * OXN_TB; \
                        _srcs[_nb] = (const uint8_t *)(hbuf[(SLOT_IDX)] + (size_t)_p * R * OXN_TILE_ELMS); \
                        if (++_nb == 16u || _p + 1u == _Ch) {                                 \
                            if (gemm_dma_push_batch_1d(dq, &pushed, &popped, st, _dsts, _srcs, _sz, _nb)) { \
                                while (popped < pushed) { dma_queue_pop(dq); popped++; }      \
                                if (deq_pending || sw_pending) { oxn_hvx_pool_wait(pool); deq_pending = 0; sw_pending = 0; } \
                                if (t0_hvx) oxn_hvx_t0_unlock(pool);                          \
                                if (q_pipe_entered) oxn_hvx_pool_leave(pool);                 \
                                return OXN_GEMM_EDMA;                                         \
                            }                                                                 \
                            _nb = 0u;                                                         \
                        }                                                                     \
                    }                                                                         \
                } else if (not_h * OXN_TB <= 65535u) {                                        \
                    uint8_t * _dst = (uint8_t *) yt + ((size_t)(RB_IDX) * R * not_h + (size_t)(CB_IDX) * _Ch_str) * OXN_TB; \
                    PUSH(_dst, hbuf[(SLOT_IDX)], not_h * OXN_TB, _Ch_str * OXN_TB, _Ch * OXN_TB, (RB_VAL)); \
                } else {                                                                      \
                    uint8_t * _dsts[16]; const uint8_t * _srcs[16]; uint32_t _nb = 0u;        \
                    const uint32_t _sz = _Ch * OXN_TB;                                        \
                    for (uint32_t _r = 0; _r < (RB_VAL); _r++) {                              \
                        _dsts[_nb] = (uint8_t *) yt + (((size_t)(RB_IDX) * R + _r) * not_h + (size_t)(CB_IDX) * _Ch_str) * OXN_TB; \
                        _srcs[_nb] = (const uint8_t *)(hbuf[(SLOT_IDX)] + (size_t)_r * _Ch_str * OXN_TILE_ELMS); \
                        if (++_nb == 16u || _r + 1u == (RB_VAL)) {                            \
                            if (gemm_dma_push_batch_1d(dq, &pushed, &popped, st, _dsts, _srcs, _sz, _nb)) { \
                                while (popped < pushed) { dma_queue_pop(dq); popped++; }      \
                                if (deq_pending || sw_pending) { oxn_hvx_pool_wait(pool); deq_pending = 0; sw_pending = 0; } \
                                if (t0_hvx) oxn_hvx_t0_unlock(pool);                          \
                                if (q_pipe_entered) oxn_hvx_pool_leave(pool);                 \
                                return OXN_GEMM_EDMA;                                         \
                            }                                                                 \
                            _nb = 0u;                                                         \
                        }                                                                     \
                    }                                                                         \
                }                                                                             \
            } else if (ycol) {                                                                \
                uint8_t * _dsts[16]; const uint8_t * _srcs[16]; uint32_t _nb = 0u;            \
                const uint32_t _sz = (RB_VAL) * OXN_TB;                                       \
                for (uint32_t _c = 0; _c < (CB_VAL); _c++) {                                  \
                    _dsts[_nb] = (uint8_t *) yt + ((size_t)((CB_IDX) * C + _c) * nrt + (size_t)(RB_IDX) * R) * OXN_TB; \
                    _srcs[_nb] = (const uint8_t *)(obuf[(SLOT_IDX)] + (size_t)_c * R * OXN_TILE_ELMS); \
                    if (++_nb == 16u || _c + 1u == (CB_VAL)) {                                \
                        if (gemm_dma_push_batch_1d(dq, &pushed, &popped, st, _dsts, _srcs, _sz, _nb)) { \
                            while (popped < pushed) { dma_queue_pop(dq); popped++; }          \
                            if (deq_pending || sw_pending) { oxn_hvx_pool_wait(pool); deq_pending = 0; sw_pending = 0; } \
                            if (t0_hvx) oxn_hvx_t0_unlock(pool);                              \
                            if (q_pipe_entered) oxn_hvx_pool_leave(pool);                     \
                            return OXN_GEMM_EDMA;                                             \
                        }                                                                     \
                        _nb = 0u;                                                             \
                    }                                                                         \
                }                                                                             \
            } else if (not_ * OXN_TB <= 65535u) {                                             \
                uint8_t * _dst = (uint8_t *) yt + ((size_t)(RB_IDX) * R * not_ + (size_t)(CB_IDX) * C) * OXN_TB; \
                PUSH(_dst, obuf[(SLOT_IDX)], not_ * OXN_TB, C * OXN_TB, (CB_VAL) * OXN_TB, (RB_VAL)); \
            } else {                                                                          \
                uint8_t * _dsts[16]; const uint8_t * _srcs[16]; uint32_t _nb = 0u;            \
                const uint32_t _sz = (CB_VAL) * OXN_TB;                                       \
                for (uint32_t _r = 0; _r < (RB_VAL); _r++) {                                  \
                    _dsts[_nb] = (uint8_t *) yt + (((size_t)(RB_IDX) * R + _r) * not_ + (size_t)(CB_IDX) * C) * OXN_TB; \
                    _srcs[_nb] = (const uint8_t *)(obuf[(SLOT_IDX)] + (size_t)_r * C * OXN_TILE_ELMS); \
                    if (++_nb == 16u || _r + 1u == (RB_VAL)) {                                \
                        if (gemm_dma_push_batch_1d(dq, &pushed, &popped, st, _dsts, _srcs, _sz, _nb)) { \
                            while (popped < pushed) { dma_queue_pop(dq); popped++; }          \
                            if (deq_pending || sw_pending) { oxn_hvx_pool_wait(pool); deq_pending = 0; sw_pending = 0; } \
                            if (t0_hvx) oxn_hvx_t0_unlock(pool);                              \
                            if (q_pipe_entered) oxn_hvx_pool_leave(pool);                     \
                            return OXN_GEMM_EDMA;                                             \
                        }                                                                     \
                        _nb = 0u;                                                             \
                    }                                                                         \
                }                                                                             \
            }                                                                                 \
            out_seq[(SLOT_IDX)] = pushed - 1u;                                                \
        }                                                                                     \
    } while (0)

    if (q_pipe) {
        if (oxn_hvx_pool_enter(pool) > 0u) {
            q_pipe_entered = 1;
            t0_hvx = oxn_hvx_t0_lock(pool);
        } else {
            q_pipe = 0;
        }
    }
    if (!q_pipe && need_hvx) {
        if (pool != NULL && pool->n_workers > 0u && oxn_hvx_pool_enter(pool) > 0u) {
            q_pipe_entered = 1;
        }
        t0_hvx = oxn_hvx_t0_lock(pool);
        if (!q_pipe_entered && !t0_hvx) return OXN_GEMM_EVTCM;
    }

    /* Keep Q6_K expansion out of the concurrent HMX dot window. On v73
     * overlapping these two operations can change whole output channels
     * even when the packed weights and activations are identical. Both
     * loop orders still prefetch the next packed weights with DMA. */
    if (q_pipe && cb_outer) {
        /* cb-outer 3-way pipeline: weight block cb is fetched & dequantized ONCE and reused
         * across all n_rb row blocks while cb+1 dequant & cb+2 UDMA overlap with HMX! */
        const uint32_t Cb0 = not_ < C ? not_ : C;
        PUSH(sbuf[0], (const uint8_t *) wt, Cb0 * sk, Cb0 * sk, Cb0 * sk, 1);
        s_seq[0] = pushed - 1u;
        if (n_cb > 1u) {
            const uint32_t Cb1 = (not_ - C) < C ? (not_ - C) : C;
            PUSH(sbuf[1], (const uint8_t *) wt + (size_t) C * sk, Cb1 * sk, Cb1 * sk, Cb1 * sk, 1);
            s_seq[1] = pushed - 1u;
        }
        {
            const uint32_t Rb0 = nrt < R ? nrt : R;
            PUSH(abuf[0], (const uint8_t *) xt, Rb0 * tk, Rb0 * tk, Rb0 * tk, 1);
            a_seq[0] = pushed - 1u;
        }
        /* Step cb=0 dequant across ALL 4 HVX threads */
        st->wait_pcycles += wait_seq(dq, &popped, s_seq[0]);
        {
            const uint64_t d0 = oxn_cycles();
            gemm_deq_prepare(&deq_job, wbuf[0], sbuf[0], Cb0, nkt);
            oxn_hvx_pool_submit(pool, gemm_deq_worker, &deq_job);
            if (t0_hvx) {
                gemm_deq_worker(&deq_job, 0, 1);
                asm volatile("syncht" ::: "memory");
            }
            oxn_hvx_pool_wait(pool);
            st->deq_pcycles += oxn_cycles() - d0;
        }

        struct gemm_swiglu_job async_sj;
        memset(&async_sj, 0, sizeof(async_sj));
        uint32_t sw_slot = 0u, sw_rb = 0u, sw_cb = 0u, sw_Rb = 0u, sw_Cb = 0u;

        uint32_t s = 0u;
        for (uint32_t cb = 0; cb < n_cb; cb++) {
            const uint32_t Cb = (not_ - cb * C) < C ? (not_ - cb * C) : C;

            if (sw_pending) {
                const uint64_t _s0 = oxn_cycles();
                oxn_hvx_pool_wait(pool);
                sw_pending = 0;
                st->deq_pcycles += oxn_cycles() - _s0;
                WRITE_OUT(sw_slot, sw_rb, sw_cb, sw_Rb, sw_Cb);
            }
            if (deq_pending) {
                const uint64_t d0 = oxn_cycles();
                if (t0_hvx) {
                    gemm_deq_worker(&deq_job, 0, 1);
                    asm volatile("syncht" ::: "memory");
                }
                oxn_hvx_pool_wait(pool);
                deq_pending = 0;
                st->deq_pcycles += oxn_cycles() - d0;
            }
            /* sbuf[cb & 1] is now free: prefetch cb + 2 */
            if (cb + 2u < n_cb) {
                const uint32_t ncb = cb + 2u;
                const uint32_t nCb = (not_ - ncb * C) < C ? (not_ - ncb * C) : C;
                const uint8_t * src = (const uint8_t *) wt + (size_t) ncb * C * sk;
                PUSH(sbuf[cb & 1u], src, nCb * sk, nCb * sk, nCb * sk, 1);
                s_seq[cb & 1u] = pushed - 1u;
            }
            /* Kick HVX pool workers for cb + 1 overlapped across rb=0 (or all n_rb) HMX! */
            if (cb + 1u < n_cb) {
                const uint32_t ncb = cb + 1u;
                const uint32_t nCb = (not_ - ncb * C) < C ? (not_ - ncb * C) : C;
                st->wait_pcycles += wait_seq(dq, &popped, s_seq[(cb + 1u) & 1u]);
                gemm_deq_prepare(&deq_job, wbuf[(cb + 1u) & 1u], sbuf[(cb + 1u) & 1u], nCb, nkt);
                oxn_hvx_pool_submit(pool, gemm_deq_worker, &deq_job);
                if (native_kind == (int)OXN_MOE_Q6K_8X8) {
                    oxn_hvx_pool_wait(pool);
                } else {
                    deq_pending = 1;
                }
            }

            for (uint32_t rb = 0; rb < n_rb; rb++, s++) {
                const uint32_t Rb    = (nrt - rb * R) < R ? (nrt - rb * R) : R;
                const uint32_t a_cur = dbl_abuf ? (s & 1u) : 0u;

                if (!dbl_abuf && s > 0u) {
                    const uint8_t * src = (const uint8_t *) xt + (size_t) rb * R * tk;
                    PUSH(abuf[0], src, Rb * tk, Rb * tk, Rb * tk, 1);
                    a_seq[0] = pushed - 1u;
                } else if (dbl_abuf && s + 1u < n_steps) {
                    const uint32_t nrb = (s + 1u) % n_rb;
                    const uint32_t nRb = (nrt - nrb * R) < R ? (nrt - nrb * R) : R;
                    const uint8_t * src = (const uint8_t *) xt + (size_t) nrb * R * tk;
                    PUSH(abuf[a_cur ^ 1u], src, nRb * tk, nRb * tk, nRb * tk, 1);
                    a_seq[a_cur ^ 1u] = pushed - 1u;
                }

                uint32_t need = a_seq[a_cur];
                if (!noyw && s >= 2u && out_seq[s & 1u] > need) need = out_seq[s & 1u];
                st->wait_pcycles += wait_seq(dq, &popped, need);

                {
                    const uint64_t h0 = oxn_cycles();
                    oxn_hmx_dot_block(obuf[s & 1u], os_r, os_c, abuf[a_cur], wbuf[cb & 1u], scales, Rb, Cb, nkt);
                    asm volatile("syncht" ::: "memory");
                    st->hmx_pcycles += oxn_cycles() - h0;
                }

                if (sw_pending) {
                    const uint64_t _s0 = oxn_cycles();
                    oxn_hvx_pool_wait(pool);
                    sw_pending = 0;
                    st->deq_pcycles += oxn_cycles() - _s0;
                    WRITE_OUT(sw_slot, sw_rb, sw_cb, sw_Rb, sw_Cb);
                }

                if (swiglu) {
                    if (dbl_obuf && !deq_pending && rb + 1u < n_rb) {
                        async_sj.hbuf     = hbuf[s & 1u];
                        async_sj.obuf     = obuf[s & 1u];
                        async_sj.Rb       = Rb;
                        async_sj.Ch       = Cb >> 1;
                        async_sj.R_stride = R;
                        async_sj.C_stride = C;
                        async_sj.ycol     = (uint32_t)ycol;
                        async_sj.total_nw = pool->active_workers ? pool->active_workers : 1u;
                        oxn_hvx_pool_submit(pool, gemm_swiglu_worker, &async_sj);
                        sw_pending = 1;
                        sw_slot    = s & 1u;
                        sw_rb      = rb;
                        sw_cb      = cb;
                        sw_Rb      = Rb;
                        sw_Cb      = Cb;
                    } else {
                        if (deq_pending) {
                            const uint64_t d0 = oxn_cycles();
                            if (t0_hvx) {
                                gemm_deq_worker(&deq_job, 0, 1);
                                asm volatile("syncht" ::: "memory");
                            }
                            oxn_hvx_pool_wait(pool);
                            deq_pending = 0;
                            st->deq_pcycles += oxn_cycles() - d0;
                        }
                        RUN_SWIGLU(s & 1u, Rb, Cb);
                        WRITE_OUT(s & 1u, rb, cb, Rb, Cb);
                    }
                } else {
                    WRITE_OUT(s & 1u, rb, cb, Rb, Cb);
                }
            }
        }
        if (sw_pending) {
            oxn_hvx_pool_wait(pool);
            sw_pending = 0;
            WRITE_OUT(sw_slot, sw_rb, sw_cb, sw_Rb, sw_Cb);
        }
        if (deq_pending) { oxn_hvx_pool_wait(pool); deq_pending = 0; }
        if (pushed) st->wait_pcycles += wait_seq(dq, &popped, pushed - 1u);
        if (t0_hvx) oxn_hvx_t0_unlock(pool);
        oxn_hvx_pool_leave(pool);
        st->steps   = n_steps;
        st->rblk    = R;
        st->cblk    = C;
        st->pcycles = oxn_cycles() - c_start;
        return 0;
    }

    if (q_pipe) {
        /* rb-outer 3-way pipeline: UDMA (s+2 weights, s-1 output) || 4xHVX work-stealing (s+1 dequant) || HMX (s) */
        const uint32_t Cb0 = not_ < C ? not_ : C;
        PUSH(sbuf[0], (const uint8_t *) wt, Cb0 * sk, Cb0 * sk, Cb0 * sk, 1);
        s_seq[0] = pushed - 1u;
        if (n_steps > 1u) {
            const uint32_t ncb = 1u % n_cb;
            const uint32_t nCb = (not_ - ncb * C) < C ? (not_ - ncb * C) : C;
            const uint8_t * src = (const uint8_t *) wt + (size_t) ncb * C * sk;
            PUSH(sbuf[1], src, nCb * sk, nCb * sk, nCb * sk, 1);
            s_seq[1] = pushed - 1u;
        }
        /* Prefetch row block 0 activations while step 0 weights arrive/dequant */
        {
            const uint32_t Rb0 = nrt < R ? nrt : R;
            PUSH(abuf[0], (const uint8_t *) xt, Rb0 * tk, Rb0 * tk, Rb0 * tk, 1);
            a_seq[0] = pushed - 1u;
        }
        /* Step 0 dequant across ALL 4 HVX threads (3 pool workers + Thread 0!) */
        st->wait_pcycles += wait_seq(dq, &popped, s_seq[0]);
        {
            const uint64_t d0 = oxn_cycles();
            gemm_deq_prepare(&deq_job, wbuf[0], sbuf[0], Cb0, nkt);
            oxn_hvx_pool_submit(pool, gemm_deq_worker, &deq_job);
            if (t0_hvx) {
                gemm_deq_worker(&deq_job, 0, 1);
                asm volatile("syncht" ::: "memory");
            }
            oxn_hvx_pool_wait(pool);
            st->deq_pcycles += oxn_cycles() - d0;
        }

        for (uint32_t s = 0; s < n_steps; s++) {
            const uint32_t rb = s / n_cb, cb = s % n_cb;
            const uint32_t Rb = (nrt - rb * R) < R ? (nrt - rb * R) : R;
            const uint32_t Cb = (not_ - cb * C) < C ? (not_ - cb * C) : C;

            if (deq_pending) {
                /* Help finish any remaining tiles of step s on Thread 0, then sync pool. */
                const uint64_t d0 = oxn_cycles();
                if (t0_hvx) {
                    gemm_deq_worker(&deq_job, 0, 1);
                    asm volatile("syncht" ::: "memory");
                }
                oxn_hvx_pool_wait(pool);
                deq_pending = 0;
                st->deq_pcycles += oxn_cycles() - d0;
            }
            if (cb == 0u && s > 0u) {
                /* New row block: previous row block's HMX is finished, reload abuf. */
                const uint8_t * src = (const uint8_t *) xt + (size_t) rb * R * tk;
                PUSH(abuf[0], src, Rb * tk, Rb * tk, Rb * tk, 1);
                a_seq[0] = pushed - 1u;
            }
            /* sbuf[s&1] is now free (HVX already finished reading it for step s); prefetch s+2 */
            if (s + 2u < n_steps) {
                const uint32_t ncb = (s + 2u) % n_cb;
                const uint32_t nCb = (not_ - ncb * C) < C ? (not_ - ncb * C) : C;
                const uint8_t * src = (const uint8_t *) wt + (size_t) ncb * C * sk;
                PUSH(sbuf[s & 1u], src, nCb * sk, nCb * sk, nCb * sk, 1);
                s_seq[s & 1u] = pushed - 1u;
            }
            /* Launch HVX dequant for step s+1 (overlapped with step s's HMX!) */
            if (s + 1u < n_steps) {
                const uint32_t ncb = (s + 1u) % n_cb;
                const uint32_t nCb = (not_ - ncb * C) < C ? (not_ - ncb * C) : C;
                st->wait_pcycles += wait_seq(dq, &popped, s_seq[(s + 1u) & 1u]);
                gemm_deq_prepare(&deq_job, wbuf[(s + 1u) & 1u], sbuf[(s + 1u) & 1u], nCb, nkt);
                oxn_hvx_pool_submit(pool, gemm_deq_worker, &deq_job);
                if (native_kind == (int)OXN_MOE_Q6K_8X8) {
                    oxn_hvx_pool_wait(pool);
                } else {
                    deq_pending = 1;
                }
            }

            /* Wait for abuf and previous obuf/hbuf[s&1] writeback before HMX/HVX writes */
            uint32_t need = a_seq[0];
            if (!noyw && s >= 2u && out_seq[s & 1u] > need) need = out_seq[s & 1u];
            st->wait_pcycles += wait_seq(dq, &popped, need);

            {
                const uint64_t h0 = oxn_cycles();
                oxn_hmx_dot_block(obuf[s & 1u], os_r, os_c, abuf[0], wbuf[s & 1u], scales, Rb, Cb, nkt);
                asm volatile("syncht" ::: "memory");
                st->hmx_pcycles += oxn_cycles() - h0;
            }

            if (swiglu) {
                if (deq_pending) {
                    const uint64_t d0 = oxn_cycles();
                    if (t0_hvx) {
                        gemm_deq_worker(&deq_job, 0, 1);
                        asm volatile("syncht" ::: "memory");
                    }
                    oxn_hvx_pool_wait(pool);
                    deq_pending = 0;
                    st->deq_pcycles += oxn_cycles() - d0;
                }
                RUN_SWIGLU(s & 1u, Rb, Cb);
            }

            WRITE_OUT(s & 1u, rb, cb, Rb, Cb);
        }
        if (deq_pending) { oxn_hvx_pool_wait(pool); deq_pending = 0; }
        if (pushed) st->wait_pcycles += wait_seq(dq, &popped, pushed - 1u);
        if (t0_hvx) oxn_hvx_t0_unlock(pool);
        oxn_hvx_pool_leave(pool);
        st->steps   = n_steps;
        st->rblk    = R;
        st->cblk    = C;
        st->pcycles = oxn_cycles() - c_start;
        return 0;
    }

    if (cb_outer) {
        /* cb-outer non-pipelined path (fp16 weights or single-buf quant fallback):
         * weight block cb is loaded/dequantized ONCE and reused across all n_rb row blocks. */
        {
            const uint32_t Cb0 = not_ < C ? not_ : C;
            if (is_quant) {
                PUSH(sbuf[0], (const uint8_t *) wt, Cb0 * sk, Cb0 * sk, Cb0 * sk, 1);
                s_seq[0] = pushed - 1u;
            } else {
                PUSH(wbuf[0], (const uint8_t *) wt, Cb0 * tk, Cb0 * tk, Cb0 * tk, 1);
                w_seq[0] = pushed - 1u;
            }
            if (dbl_abuf) {
                const uint32_t Rb0 = nrt < R ? nrt : R;
                PUSH(abuf[0], (const uint8_t *) xt, Rb0 * tk, Rb0 * tk, Rb0 * tk, 1);
                a_seq[0] = pushed - 1u;
            }
        }

        uint32_t s = 0u;
        for (uint32_t cb = 0; cb < n_cb; cb++) {
            const uint32_t Cb = (not_ - cb * C) < C ? (not_ - cb * C) : C;
            uint16_t * wb = is_quant ? wbuf[0] : wbuf[cb & 1u];

            if (is_quant) {
                st->wait_pcycles += wait_seq(dq, &popped, s_seq[0]);
                const uint64_t d0 = oxn_cycles();
                gemm_deq_prepare(&deq_job, wbuf[0], sbuf[0], Cb, nkt);
                if (q_pipe_entered) {
                    oxn_hvx_pool_submit(pool, gemm_deq_worker, &deq_job);
                    if (t0_hvx) {
                        gemm_deq_worker(&deq_job, 0, 1);
                        asm volatile("syncht" ::: "memory");
                    }
                    oxn_hvx_pool_wait(pool);
                } else {
                    gemm_deq_worker(&deq_job, 0, 1);
                    asm volatile("syncht" ::: "memory");
                }
                st->deq_pcycles += oxn_cycles() - d0;
                if (cb + 1u < n_cb) {
                    const uint32_t ncb = cb + 1u;
                    const uint32_t nCb = (not_ - ncb * C) < C ? (not_ - ncb * C) : C;
                    const uint8_t * src = (const uint8_t *) wt + (size_t) ncb * C * sk;
                    PUSH(sbuf[0], src, nCb * sk, nCb * sk, nCb * sk, 1);
                    s_seq[0] = pushed - 1u;
                }
            } else if (cb + 1u < n_cb) {
                const uint32_t ncb = cb + 1u;
                const uint32_t nCb = (not_ - ncb * C) < C ? (not_ - ncb * C) : C;
                const uint8_t * src = (const uint8_t *) wt + (size_t) ncb * C * tk;
                PUSH(wbuf[(cb + 1u) & 1u], src, nCb * tk, nCb * tk, nCb * tk, 1);
                w_seq[(cb + 1u) & 1u] = pushed - 1u;
            }

            for (uint32_t rb = 0; rb < n_rb; rb++, s++) {
                const uint32_t Rb    = (nrt - rb * R) < R ? (nrt - rb * R) : R;
                const uint32_t a_cur = dbl_abuf ? (s & 1u) : 0u;

                if (!dbl_abuf) {
                    const uint8_t * src = (const uint8_t *) xt + (size_t) rb * R * tk;
                    PUSH(abuf[0], src, Rb * tk, Rb * tk, Rb * tk, 1);
                    a_seq[0] = pushed - 1u;
                } else if (s + 1u < n_steps) {
                    const uint32_t nrb = (s + 1u) % n_rb;
                    const uint32_t nRb = (nrt - nrb * R) < R ? (nrt - nrb * R) : R;
                    const uint8_t * src = (const uint8_t *) xt + (size_t) nrb * R * tk;
                    PUSH(abuf[a_cur ^ 1u], src, nRb * tk, nRb * tk, nRb * tk, 1);
                    a_seq[a_cur ^ 1u] = pushed - 1u;
                }

                uint32_t need = a_seq[a_cur];
                if (!is_quant && rb == 0u && w_seq[cb & 1u] > need) need = w_seq[cb & 1u];
                if (!noyw && s >= 2u && out_seq[s & 1u] > need) need = out_seq[s & 1u];
                st->wait_pcycles += wait_seq(dq, &popped, need);

                if (!nohmx) {
                    const uint64_t h0 = oxn_cycles();
                    oxn_hmx_dot_block(obuf[s & 1u], os_r, os_c, abuf[a_cur], wb, scales, Rb, Cb, nkt);
                    asm volatile("syncht" ::: "memory");
                    st->hmx_pcycles += oxn_cycles() - h0;
                    if (swiglu) RUN_SWIGLU(s & 1u, Rb, Cb);
                }

                WRITE_OUT(s & 1u, rb, cb, Rb, Cb);
            }
        }
        if (pushed) st->wait_pcycles += wait_seq(dq, &popped, pushed - 1u);
        if (t0_hvx) oxn_hvx_t0_unlock(pool);
        if (q_pipe_entered) oxn_hvx_pool_leave(pool);
        st->steps   = n_steps;
        st->rblk    = R;
        st->cblk    = C;
        st->pcycles = oxn_cycles() - c_start;
        return 0;
    }

    /* rb-outer non-pipelined path (fp16 tiles or single-buf quant fallback) */
    struct gemm_swiglu_job rb_async_sj;
    memset(&rb_async_sj, 0, sizeof(rb_async_sj));
    uint32_t rb_sw_slot = 0u, rb_sw_rb = 0u, rb_sw_cb = 0u, rb_sw_Rb = 0u, rb_sw_Cb = 0u;
    {
        const uint32_t Cb0 = not_ < C ? not_ : C;
        if (is_quant) {
            PUSH(sbuf[0], (const uint8_t *) wt, Cb0 * sk, Cb0 * sk, Cb0 * sk, 1);
            s_seq[0] = pushed - 1u;
        } else {
            PUSH(wbuf[0], (const uint8_t *) wt, Cb0 * tk, Cb0 * tk, Cb0 * tk, 1);
            w_seq[0] = pushed - 1u;
        }
    }

    for (uint32_t s = 0; s < n_steps; s++) {
        const uint32_t rb = s / n_cb, cb = s % n_cb;
        const uint32_t Rb = (nrt - rb * R) < R ? (nrt - rb * R) : R;
        const uint32_t Cb = (not_ - cb * C) < C ? (not_ - cb * C) : C;
        uint16_t * wb = (nowf || is_quant) ? wbuf[0] : wbuf[s & 1u];

        if (cb == 0u) {  /* new row block: (re)load activations; previous compute is finished */
            const uint8_t * src = (const uint8_t *) xt + (size_t) rb * R * tk;
            PUSH(abuf[0], src, Rb * tk, Rb * tk, Rb * tk, 1);
            a_seq[0] = pushed - 1u;
        }

        if (is_quant) {
            if (!nowf || s == 0u) {
                st->wait_pcycles += wait_seq(dq, &popped, s_seq[0]);
                const uint64_t d0 = oxn_cycles();
                gemm_deq_prepare(&deq_job, wbuf[0], sbuf[0], Cb, nkt);
                if (q_pipe_entered) {
                    oxn_hvx_pool_submit(pool, gemm_deq_worker, &deq_job);
                    if (t0_hvx) {
                        gemm_deq_worker(&deq_job, 0, 1);
                        asm volatile("syncht" ::: "memory");
                    }
                    oxn_hvx_pool_wait(pool);
                } else {
                    gemm_deq_worker(&deq_job, 0, 1);
                    asm volatile("syncht" ::: "memory");  /* HVX stores visible to HMX loads */
                }
                st->deq_pcycles += oxn_cycles() - d0;
            }
            if (s + 1u < n_steps && !nowf) {
                const uint32_t ncb = (s + 1u) % n_cb;
                const uint32_t nCb = (not_ - ncb * C) < C ? (not_ - ncb * C) : C;
                const uint8_t * src = (const uint8_t *) wt + (size_t) ncb * C * sk;
                PUSH(sbuf[0], src, nCb * sk, nCb * sk, nCb * sk, 1);
                s_seq[0] = pushed - 1u;
            }
        } else if (s + 1u < n_steps && !nowf) {
            const uint32_t ncb = (s + 1u) % n_cb;
            const uint32_t nCb = (not_ - ncb * C) < C ? (not_ - ncb * C) : C;
            const uint8_t * src = (const uint8_t *) wt + (size_t) ncb * C * tk;
            PUSH(wbuf[(s + 1u) & 1u], src, nCb * tk, nCb * tk, nCb * tk, 1);
            w_seq[(s + 1u) & 1u] = pushed - 1u;
        }

        uint32_t need = a_seq[0];
        if (!is_quant && !nowf && w_seq[s & 1u] > need) need = w_seq[s & 1u];
        if (!noyw && !(swiglu && dbl_obuf && q_pipe_entered && !t0_hvx) && s >= 2u && out_seq[s & 1u] > need) need = out_seq[s & 1u];
        st->wait_pcycles += wait_seq(dq, &popped, need);

        if (!nohmx) {
            uint64_t h0 = oxn_cycles();
            oxn_hmx_dot_block(obuf[s & 1u], os_r, os_c, abuf[0], wb, scales, Rb, Cb, nkt);
            asm volatile("syncht" ::: "memory");
            st->hmx_pcycles += oxn_cycles() - h0;
            if (swiglu) {
                if (dbl_obuf && q_pipe_entered && !t0_hvx) {
                    if (sw_pending) {
                        const uint64_t _s0 = oxn_cycles();
                        oxn_hvx_pool_wait(pool);
                        sw_pending = 0;
                        st->deq_pcycles += oxn_cycles() - _s0;
                        WRITE_OUT(rb_sw_slot, rb_sw_rb, rb_sw_cb, rb_sw_Rb, rb_sw_Cb);
                    }
                    if (!noyw && s >= 2u) st->wait_pcycles += wait_seq(dq, &popped, out_seq[s & 1u]);
                    if (s + 1u < n_steps) {
                        rb_async_sj.hbuf     = hbuf[s & 1u];
                        rb_async_sj.obuf     = obuf[s & 1u];
                        rb_async_sj.Rb       = Rb;
                        rb_async_sj.Ch       = Cb >> 1;
                        rb_async_sj.R_stride = R;
                        rb_async_sj.C_stride = C;
                        rb_async_sj.ycol     = (uint32_t)ycol;
                        rb_async_sj.total_nw = pool->active_workers ? pool->active_workers : 1u;
                        oxn_hvx_pool_submit(pool, gemm_swiglu_worker, &rb_async_sj);
                        sw_pending = 1;
                        rb_sw_slot = s & 1u;
                        rb_sw_rb   = rb;
                        rb_sw_cb   = cb;
                        rb_sw_Rb   = Rb;
                        rb_sw_Cb   = Cb;
                    } else {
                        RUN_SWIGLU(s & 1u, Rb, Cb);
                        WRITE_OUT(s & 1u, rb, cb, Rb, Cb);
                    }
                } else {
                    RUN_SWIGLU(s & 1u, Rb, Cb);
                    WRITE_OUT(s & 1u, rb, cb, Rb, Cb);
                }
            } else {
                WRITE_OUT(s & 1u, rb, cb, Rb, Cb);
            }
        } else {
            WRITE_OUT(s & 1u, rb, cb, Rb, Cb);
        }
    }
    if (sw_pending) {
        const uint64_t _s0 = oxn_cycles();
        oxn_hvx_pool_wait(pool);
        sw_pending = 0;
        st->deq_pcycles += oxn_cycles() - _s0;
        WRITE_OUT(rb_sw_slot, rb_sw_rb, rb_sw_cb, rb_sw_Rb, rb_sw_Cb);
    }
    if (pushed) st->wait_pcycles += wait_seq(dq, &popped, pushed - 1u);
    if (t0_hvx) oxn_hvx_t0_unlock(pool);
    if (q_pipe_entered) oxn_hvx_pool_leave(pool);
#undef WRITE_OUT
#undef RUN_SWIGLU
#undef PUSH

    st->steps   = n_steps;
    st->rblk    = R;
    st->cblk    = C;
    st->pcycles = oxn_cycles() - c_start;
    return 0;
}
