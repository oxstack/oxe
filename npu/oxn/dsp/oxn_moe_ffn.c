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
#include "oxn_hvx_pool.h"
#include "oxn_gemm.h"

#define OXN_TB 2048u
#define OXN_MOE_MAX_R_SLICE 8u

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

struct moe_deq_job {
    uint16_t *wbuf;
    const uint8_t *sbuf;
    uint8_t *vtcm_luts;      /* 3 x 128 B in VTCM */
    uint32_t total;          /* Cb * nb super-blocks (8 tiles each) */
    uint32_t nb;
    uint32_t strip_bytes;
    uint32_t kind;
    atomic_uint next;
};

static inline uint32_t moe_div_nb(uint32_t idx, uint32_t nb, uint32_t inv_nb) {
    return (nb == 1u) ? idx : (uint32_t)(((uint64_t)idx * inv_nb) >> 32);
}

static __attribute__((noinline)) void moe_deq_lut4_loop(struct moe_deq_job *j) {
    const uint32_t total = j->total;
    const uint32_t nb    = j->nb;
    const uint32_t inv_nb = (nb > 1u) ? (uint32_t)((0x100000000ull + nb - 1u) / nb) : 0u;
    const uint32_t strip_bytes = j->strip_bytes;
    const HVX_Vector v_lut = hvx_vmem(j->vtcm_luts + (size_t)j->kind * 128u);
    for (;;) {
        const uint32_t idx = atomic_fetch_add_explicit(&j->next, 1u, memory_order_relaxed);
        if (idx >= total) break;
        const uint32_t c  = moe_div_nb(idx, nb, inv_nb);
        const uint32_t kb = idx - c * nb;
        oxn_moe_lut4_k256_hvx(j->wbuf + (size_t)idx * 8u * 1024u,
                              j->sbuf + (size_t)c * strip_bytes, nb, kb, v_lut);
    }
}

static __attribute__((noinline)) void moe_deq_q4k_loop(struct moe_deq_job *j) {
    const uint32_t total = j->total;
    const uint32_t nb    = j->nb;
    const uint32_t inv_nb = (nb > 1u) ? (uint32_t)((0x100000000ull + nb - 1u) / nb) : 0u;
    const uint32_t strip_bytes = j->strip_bytes;
    for (;;) {
        const uint32_t idx = atomic_fetch_add_explicit(&j->next, 1u, memory_order_relaxed);
        if (idx >= total) break;
        const uint32_t c  = moe_div_nb(idx, nb, inv_nb);
        const uint32_t kb = idx - c * nb;
        oxn_moe_q45k_k256_hvx(j->wbuf + (size_t)idx * 8u * 1024u,
                              j->sbuf + (size_t)c * strip_bytes, nb, kb, 0);
    }
}

static __attribute__((noinline)) void moe_deq_q5k_loop(struct moe_deq_job *j) {
    const uint32_t total = j->total;
    const uint32_t nb    = j->nb;
    const uint32_t inv_nb = (nb > 1u) ? (uint32_t)((0x100000000ull + nb - 1u) / nb) : 0u;
    const uint32_t strip_bytes = j->strip_bytes;
    for (;;) {
        const uint32_t idx = atomic_fetch_add_explicit(&j->next, 1u, memory_order_relaxed);
        if (idx >= total) break;
        const uint32_t c  = moe_div_nb(idx, nb, inv_nb);
        const uint32_t kb = idx - c * nb;
        oxn_moe_q45k_k256_hvx(j->wbuf + (size_t)idx * 8u * 1024u,
                              j->sbuf + (size_t)c * strip_bytes, nb, kb, 1);
    }
}

static __attribute__((noinline)) void moe_deq_q6k_loop(struct moe_deq_job *j) {
    const uint32_t total = j->total;
    const uint32_t nb    = j->nb;
    const uint32_t inv_nb = (nb > 1u) ? (uint32_t)((0x100000000ull + nb - 1u) / nb) : 0u;
    const uint32_t strip_bytes = j->strip_bytes;
    for (;;) {
        const uint32_t idx = atomic_fetch_add_explicit(&j->next, 1u, memory_order_relaxed);
        if (idx >= total) break;
        const uint32_t c  = moe_div_nb(idx, nb, inv_nb);
        const uint32_t kb = idx - c * nb;
        oxn_moe_q6k_k256_hvx(j->wbuf + (size_t)idx * 8u * 1024u,
                             j->sbuf + (size_t)c * strip_bytes, nb, kb);
    }
}

static void moe_deq_worker(void *arg, uint32_t tid, uint32_t nw_pool) {
    (void)tid;
    (void)nw_pool;
    struct moe_deq_job *j = (struct moe_deq_job *)arg;
    const uint32_t kind = j->kind;
    if (kind <= OXN_MOE_LUT4_IQ3_XXS)      moe_deq_lut4_loop(j);
    else if (kind == OXN_MOE_Q4K_8X8)      moe_deq_q4k_loop(j);
    else if (kind == OXN_MOE_Q5K_8X8)      moe_deq_q5k_loop(j);
    else                                   moe_deq_q6k_loop(j);
}

struct moe_swiglu_job {
    uint16_t *dst;
    const uint16_t *gate;
    const uint16_t *up;
    uint32_t n_vecs;
    uint32_t total_nw;
};

static void moe_swiglu_worker(void *arg, uint32_t tid, uint32_t nw_pool) {
    const struct moe_swiglu_job *j = (const struct moe_swiglu_job *)arg;
    const uint32_t nw    = j->total_nw ? j->total_nw : nw_pool;
    const uint32_t start = (j->n_vecs * tid) / nw;
    const uint32_t end   = (j->n_vecs * (tid + 1u)) / nw;
    if (end > start) {
        oxn_moe_swiglu_vecs(j->dst + (size_t)start * 64u,
                            j->gate + (size_t)start * 64u,
                            j->up + (size_t)start * 64u,
                            end - start);
    }
}

/* Pre-launched UDMA weight strips already targeting sbuf[slot[0..count-1]]. */
struct moe_prefetched {
    uint32_t count;      /* 0, 1, or 2 */
    uint32_t slot[2];    /* slot[1] == (slot[0] ^ 1) whenever count == 2 */
    uint32_t seq[2];
};

/* Next-stage / next-expert UDMA prefetch descriptor launched during tail HMX steps. */
struct moe_next_pref {
    const uint8_t *w_ddr;
    uint32_t no;
    uint32_t C;
    uint32_t strip;
    uint16_t *next_abuf;
    const uint8_t *next_x;
    uint32_t next_x_bytes;
};

static int moe_run_proj(dma_queue *dq, uint32_t *pushed, uint32_t *popped,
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
                        struct oxn_gemm_stats *st) {
    const uint32_t nkt = K / 32u;
    const uint32_t nb  = K / 256u;
    const uint32_t no  = O / 32u;
    const uint32_t strip = oxn_moe_strip32_bytes(kind, K);
    const uint32_t C = no < C_max ? no : C_max;
    const uint32_t n_steps = (no + C - 1u) / C;

    const uint32_t s_base = (in_pre && in_pre->count > 0u) ? (in_pre->slot[0] & 1u) : 0u;
    uint32_t s_seq[2]   = { 0, 0 };
    uint32_t out_seq[2] = { 0, 0 };
    if (out_pre) { out_pre->count = 0u; out_pre->slot[0] = 0u; out_pre->slot[1] = 0u; }
    if (out_has_next_act) *out_has_next_act = 0;

    struct moe_deq_job job;
    job.vtcm_luts   = vtcm_luts;
    job.nb          = nb;
    job.strip_bytes = strip;
    job.kind        = kind;

#define MPUSH(dst, src, dstr, sstr, rsz, nr) do { \
    if (!dma_queue_push(dq, dma_make_data((dst), (src)), (dstr), (sstr), (rsz), (nr))) { \
        return OXN_GEMM_EDMA; \
    } \
    (*pushed)++; \
} while (0)

    /* Use pre-fetched weight strips for step 0 / step 1 when available, else push now */
    if (in_pre && in_pre->count >= 1u) {
        s_seq[s_base] = in_pre->seq[0];
    } else {
        const uint32_t Cb0 = no < C ? no : C;
        MPUSH(sbuf[s_base], w_ddr, Cb0 * strip, Cb0 * strip, Cb0 * strip, 1);
        s_seq[s_base] = *pushed - 1u;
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

    /* Dequant step 0 across ALL 4 HVX threads (3 pool workers + Thread 0 work-stealing!) */
    st->wait_pcycles += moe_wait(dq, popped, s_seq[s_base]);
    {
        const uint32_t Cb0 = no < C ? no : C;
        const uint64_t d0 = moe_cycles();
        job.wbuf  = wbuf[0];
        job.sbuf  = sbuf[s_base];
        job.total = Cb0 * nb;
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
    int next_act_pushed = 0;

    for (uint32_t s = 0; s < n_steps; s++) {
        const uint32_t cb     = s;
        const uint32_t Cb     = (no - cb * C) < C ? (no - cb * C) : C;
        const uint32_t s_slot = (s + s_base) & 1u;

        if (s > 0u && use_pool) {
            const uint64_t d0 = moe_cycles();
            if (t0_hvx) {
                /* Thread 0 joins work-stealing for any remaining super-blocks of step s */
                moe_deq_worker(&job, 0, 1);
                asm volatile("syncht" ::: "memory");
            }
            oxn_hvx_pool_wait(pool);
            st->deq_pcycles += moe_cycles() - d0;
        }

        /* sbuf[s_slot] is now 100% free: prefetch step s+2 OR next-stage/next-expert weights & act! */
        if (s + 2u < n_steps) {
            const uint32_t ncb = s + 2u;
            const uint32_t nCb = (no - ncb * C) < C ? (no - ncb * C) : C;
            const uint8_t *src = w_ddr + (size_t)ncb * C * strip;
            MPUSH(sbuf[s_slot], src, nCb * strip, nCb * strip, nCb * strip, 1);
            s_seq[s_slot] = *pushed - 1u;
        } else if (next_p && out_pre) {
            if (next_p->next_abuf && !next_act_pushed) {
                MPUSH(next_p->next_abuf, next_p->next_x,
                      next_p->next_x_bytes, next_p->next_x_bytes, next_p->next_x_bytes, 1);
                if (out_next_act_seq) *out_next_act_seq = *pushed - 1u;
                if (out_has_next_act) *out_has_next_act = 1;
                next_act_pushed = 1;
            }
            if (next_n_steps > 0u) {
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
        }

        /* Kick 3 HVX pool workers for step s+1 overlapped with step s HMX */
        if (s + 1u < n_steps) {
            const uint32_t ncb     = s + 1u;
            const uint32_t nCb     = (no - ncb * C) < C ? (no - ncb * C) : C;
            const uint32_t ns_slot = s_slot ^ 1u;
            st->wait_pcycles += moe_wait(dq, popped, s_seq[ns_slot]);
            job.wbuf  = wbuf[(s + 1u) & 1u];
            job.sbuf  = sbuf[ns_slot];
            job.total = nCb * nb;
            atomic_store_explicit(&job.next, 0u, memory_order_relaxed);
            if (use_pool) {
                oxn_hvx_pool_submit(pool, moe_deq_worker, &job);
            } else {
                const uint64_t d0 = moe_cycles();
                moe_deq_worker(&job, 0, 1);
                asm volatile("syncht" ::: "memory");
                st->deq_pcycles += moe_cycles() - d0;
            }
        }

        if (has_act_seq && s == 0u) {
            st->wait_pcycles += moe_wait(dq, popped, act_seq);
        }
        if (ddr_out) {
            if (s == 0u && has_prev_obuf) {
                st->wait_pcycles += moe_wait(dq, popped, prev_obuf_seq);
            }
            if (s >= 2u) {
                st->wait_pcycles += moe_wait(dq, popped, out_seq[s & 1u]);
            }
        }

        {
            const uint64_t h0 = moe_cycles();
            if (vtcm_out) {
                oxn_hmx_dot_block(vtcm_out + (size_t)(cb * C) * 1024u, no, 1u,
                                  act_vtcm, wbuf[s & 1u], scales, R, Cb, nkt);
            } else {
                oxn_hmx_dot_block(obuf[s & 1u], C, 1u,
                                  act_vtcm, wbuf[s & 1u], scales, R, Cb, nkt);
            }
            asm volatile("syncht" ::: "memory");
            st->hmx_pcycles += moe_cycles() - h0;
        }

        if (ddr_out) {
            /* Hexagon UDMA 2D dst_stride is 16-bit (max 65535 B). For O=2048 (no*2048=131072 B),
             * emit R contiguous 1-D transfers (zero stride limit!). */
            if (no * OXN_TB <= 65535u) {
                uint8_t *dst = ddr_out + (size_t)(cb * C) * OXN_TB;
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
#undef MPUSH
    return 0;
}

int oxn_moe_ffn_run(uint8_t *vtcm, uint32_t vtcm_bytes, dma_queue *dq,
                    struct oxn_hvx_pool *pool,
                    const uint8_t *x_base, uint32_t x_cap,
                    const uint8_t *w_base, uint32_t w_cap,
                    const struct oxn_moe_slot *slots, uint32_t n_slots,
                    uint8_t *y_base, uint32_t y_cap,
                    const uint8_t *desc_ddr,
                    uint32_t K, uint32_t FF, uint32_t E,
                    uint32_t gate_kind, uint32_t down_kind, uint32_t flags,
                    struct oxn_gemm_stats *st) {
    const uint64_t t_begin = moe_cycles();
    memset(st, 0, sizeof(*st));

    const uint32_t gate_only = (flags & OXN_MOE_F_GATE_ONLY) != 0u;
    const uint32_t per_expert_wslot = (flags & OXN_MOE_F_PER_EXPERT_WSLOT) != 0u;
    const uint32_t nkt_k  = K / 32u;
    const uint32_t nkt_ff = FF / 32u;
    const size_t gate_mat_bytes = oxn_moe_matrix_bytes(gate_kind, FF, K);
    const size_t down_mat_bytes = oxn_moe_matrix_bytes(down_kind, K, FF);
    const size_t exp_w_bytes = gate_only
        ? gate_mat_bytes
        : (2u * gate_mat_bytes + down_mat_bytes);

    /* Reserve fixed VTCM header: ALL buffers MUST remain 2048B aligned for HMX hardware! */
    uint8_t *p = vtcm;
    uint16_t *scales       = (uint16_t *)p;          p += 2048u;
    uint8_t  *vtcm_luts    = p;                      p += 2048u;
    struct oxn_moe_desc *descs = (struct oxn_moe_desc *)p; p += 4096u;

    /* UDMA descriptor array from DDR into VTCM (100% cache-coherent with ARM64 host!) */
    uint32_t pushed = 0, popped = 0;
    {
        const uint32_t d_bytes = au128(E * (uint32_t)sizeof(struct oxn_moe_desc));
        if (!dma_queue_push(dq, dma_make_data(descs, desc_ddr), d_bytes, d_bytes, d_bytes, 1)) {
            return OXN_GEMM_EDMA;
        }
        pushed++;
        st->wait_pcycles += moe_wait(dq, &popped, pushed - 1u);
    }

    /* Validate every expert descriptor before launching compute */
    uint32_t max_r = 0;
    for (uint32_t e = 0; e < E; e++) {
        const struct oxn_moe_desc d = descs[e];
        const uint32_t r_tiles = oxn_moe_desc_rtiles(d.r_tiles, flags);
        if (!r_tiles || r_tiles > 16u || ((d.x_off | d.w_off | d.y_off) & 127u)) {
            return OXN_GEMM_EDIM;
        }
        const uint64_t x_sz = (uint64_t)r_tiles * nkt_k * OXN_TB;
        const uint64_t y_sz = (uint64_t)r_tiles * (gate_only ? nkt_ff : nkt_k) * OXN_TB;
        if ((uint64_t)d.x_off + x_sz > x_cap ||
            (uint64_t)d.y_off + y_sz > y_cap) {
            return OXN_GEMM_EDIM;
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

    const uint32_t R_cap = max_r < OXN_MOE_MAX_R_SLICE ? max_r : OXN_MOE_MAX_R_SLICE;
    const uint32_t C_gu = (nkt_ff < 4u) ? nkt_ff : 4u;
    const uint32_t C_dn = (K >= 512u && FF <= 512u && nkt_k >= 16u) ? 16u
                        : (nkt_k < 4u ? nkt_k : 4u);

    const uint32_t gu_strip = oxn_moe_strip32_bytes(gate_kind, K);
    const uint32_t dn_strip = oxn_moe_strip32_bytes(down_kind, FF);
    const uint32_t s_blk_sz = au2048(((C_gu * gu_strip > C_dn * dn_strip) ? C_gu * gu_strip : C_dn * dn_strip) + 128u);
    const uint32_t w_blk_gu = C_gu * nkt_k * OXN_TB;
    const uint32_t w_blk_dn = C_dn * nkt_ff * OXN_TB;
    const uint32_t w_blk_sz = au2048(w_blk_gu > w_blk_dn ? w_blk_gu : w_blk_dn);
    const uint32_t o_blk_sz = au2048(R_cap * (C_dn > C_gu ? C_dn : C_gu) * OXN_TB);
    const uint32_t a_blk_sz = au2048(R_cap * nkt_k * OXN_TB);
    const uint32_t gu_act_sz = au2048(R_cap * nkt_ff * OXN_TB);

    const uint32_t base_vtcm = 8192u + a_blk_sz + 2u * gu_act_sz
                             + 2u * s_blk_sz + 2u * w_blk_sz + 2u * o_blk_sz;
    if (base_vtcm > vtcm_bytes) return OXN_GEMM_EVTCM;
    /* Double-buffer abuf[2] whenever VTCM permits so next expert/slice activation prefetches cleanly */
    const int dbl_abuf = (base_vtcm + a_blk_sz <= vtcm_bytes) ? 1 : 0;

    uint16_t *abuf[2];
    abuf[0] = (uint16_t *)p;                         p += a_blk_sz;
    if (dbl_abuf) {
        abuf[1] = (uint16_t *)p;                     p += a_blk_sz;
    } else {
        abuf[1] = abuf[0];
    }
    uint16_t *gbuf   = (uint16_t *)p;                p += gu_act_sz;
    uint16_t *ubuf   = (uint16_t *)p;                p += gu_act_sz;
    uint8_t  *sbuf[2];
    sbuf[0] = p;                                     p += s_blk_sz;
    sbuf[1] = p;                                     p += s_blk_sz;
    uint16_t *wbuf[2];
    wbuf[0] = (uint16_t *)p;                         p += w_blk_sz;
    wbuf[1] = (uint16_t *)p;                         p += w_blk_sz;
    uint16_t *obuf[2];
    obuf[0] = (uint16_t *)p;                         p += o_blk_sz;
    obuf[1] = (uint16_t *)p;                         p += o_blk_sz;

    st->vtcm_used = (uint32_t)(p - vtcm);
    if (st->vtcm_used > vtcm_bytes) return OXN_GEMM_EVTCM;

    /* Populate HMX scales and LUT4 tables in VTCM once per batch */
    {
        volatile uint32_t *s32 = (volatile uint32_t *)scales;
        for (int i = 0; i < 32; i++) s32[i] = 0x00003c00u;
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
    int t0_hvx = (qurt_hvx_lock(QURT_HVX_MODE_128B) == 0) ? 1 : 0;
    const uint32_t pool_nw  = use_pool ? pool->active_workers : 0u;
    const uint32_t total_nw = pool_nw + (t0_hvx ? 1u : 0u);

    /* Inter-expert / inter-slice pipeline state */
    struct moe_prefetched cur_gate_pre = { 0u, { 0u, 0u }, { 0u, 0u } };
    uint32_t cur_a         = 0u;
    uint32_t cur_act_seq   = 0u;
    int      has_cur_act   = 0;
    uint32_t prev_obuf_seq = 0u;
    int      has_prev_obuf = 0;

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
            const uint8_t *x_ptr = x_base + d.x_off + (size_t)r0 * nkt_k * OXN_TB;
            const uint32_t x_bytes = R * nkt_k * OXN_TB;

            /* Determine next work item (next slice of this expert, or slice 0 of expert e+1) */
            int has_next_item = 0;
            uint32_t next_a = dbl_abuf ? (cur_a ^ 1u) : 0u;
            struct moe_next_pref next_item_pref;
            memset(&next_item_pref, 0, sizeof(next_item_pref));
            if (r0 + R < r_tiles) {
                const uint32_t nR = (r_tiles - (r0 + R)) < R_cap ? (r_tiles - (r0 + R)) : R_cap;
                has_next_item = 1;
                next_item_pref.w_ddr        = w_gate;
                next_item_pref.no           = nkt_ff;
                next_item_pref.C            = C_gu;
                next_item_pref.strip        = gu_strip;
                next_item_pref.next_abuf    = (!gate_only || dbl_abuf) ? abuf[next_a] : NULL;
                next_item_pref.next_x       = x_base + d.x_off + (size_t)(r0 + R) * nkt_k * OXN_TB;
                next_item_pref.next_x_bytes = nR * nkt_k * OXN_TB;
            } else if (e + 1u < E) {
                const struct oxn_moe_desc nd = descs[e + 1u];
                const uint32_t nr_tiles = oxn_moe_desc_rtiles(nd.r_tiles, flags);
                const uint32_t nR = nr_tiles < R_cap ? nr_tiles : R_cap;
                const uint8_t *nw_gate = per_expert_wslot
                    ? (slots[nd.r_tiles >> 16].va + nd.w_off)
                    : (w_base + nd.w_off);
                has_next_item = 1;
                next_item_pref.w_ddr        = nw_gate;
                next_item_pref.no           = nkt_ff;
                next_item_pref.C            = C_gu;
                next_item_pref.strip        = gu_strip;
                next_item_pref.next_abuf    = (!gate_only || dbl_abuf) ? abuf[next_a] : NULL;
                next_item_pref.next_x       = x_base + nd.x_off;
                next_item_pref.next_x_bytes = nR * nkt_k * OXN_TB;
            }

            /* Push current activations only if not already prefetched by previous Down stage */
            if (!has_cur_act) {
                if (!dma_queue_push(dq, dma_make_data(abuf[cur_a], x_ptr), x_bytes, x_bytes, x_bytes, 1)) {
                    rc = OXN_GEMM_EDMA; break;
                }
                cur_act_seq = pushed++;
                has_cur_act = 1;
            }

            if (gate_only) {
                uint8_t *y_ptr = y_base + d.y_off + (size_t)r0 * nkt_ff * OXN_TB;
                struct moe_prefetched next_gate_pre;
                uint32_t next_act_seq = 0u;
                int has_next_act = 0;
                rc = moe_run_proj(dq, &pushed, &popped, pool, use_pool, t0_hvx, scales, abuf[cur_a],
                                  w_gate, K, FF, R, gate_kind, C_gu,
                                  vtcm_luts, sbuf, wbuf, NULL, obuf, y_ptr,
                                  cur_act_seq, has_cur_act,
                                  prev_obuf_seq, has_prev_obuf,
                                  &cur_gate_pre,
                                  has_next_item ? &next_item_pref : NULL,
                                  &next_gate_pre, &next_act_seq, &has_next_act, st);
                if (rc) break;
                prev_obuf_seq = pushed - 1u;
                has_prev_obuf = 1;
                cur_gate_pre  = next_gate_pre;
                cur_act_seq   = next_act_seq;
                has_cur_act   = has_next_act;
                if (dbl_abuf) cur_a ^= 1u;
                continue;
            }

            /* 1. Gate: abuf[cur_a] -> gbuf (in VTCM), prefetching w_up[0..1] during Gate tail HMX! */
            struct moe_next_pref up_next = { w_up, nkt_ff, C_gu, gu_strip, NULL, NULL, 0u };
            struct moe_prefetched up_pre;
            rc = moe_run_proj(dq, &pushed, &popped, pool, use_pool, t0_hvx, scales, abuf[cur_a],
                              w_gate, K, FF, R, gate_kind, C_gu,
                              vtcm_luts, sbuf, wbuf, gbuf, obuf, NULL,
                              cur_act_seq, has_cur_act,
                              0u, 0,
                              &cur_gate_pre, &up_next, &up_pre, NULL, NULL, st);
            if (rc) break;

            /* 2. Up: abuf[cur_a] -> ubuf (in VTCM), prefetching w_down[0..1] during Up tail HMX (before SwiGLU)! */
            struct moe_next_pref dn_next = { w_down, nkt_k, C_dn, dn_strip, NULL, NULL, 0u };
            struct moe_prefetched dn_pre;
            rc = moe_run_proj(dq, &pushed, &popped, pool, use_pool, t0_hvx, scales, abuf[cur_a],
                              w_up, K, FF, R, gate_kind, C_gu,
                              vtcm_luts, sbuf, wbuf, ubuf, obuf, NULL,
                              0u, 0,
                              0u, 0,
                              &up_pre, &dn_next, &dn_pre, NULL, NULL, st);
            if (rc) break;

            /* 3. In-VTCM 4-thread HVX SwiGLU: gbuf = silu(gbuf) * ubuf (while w_down[0..1] UDMA arrives!) */
            {
                const uint64_t s0 = moe_cycles();
                struct moe_swiglu_job sj = { gbuf, gbuf, ubuf, R * nkt_ff * 16u, total_nw ? total_nw : 1u };
                if (use_pool) {
                    oxn_hvx_pool_submit(pool, moe_swiglu_worker, &sj);
                    if (t0_hvx) {
                        moe_swiglu_worker(&sj, pool_nw, sj.total_nw);
                        asm volatile("syncht" ::: "memory");
                    }
                    oxn_hvx_pool_wait(pool);
                } else {
                    moe_swiglu_worker(&sj, 0, 1);
                    asm volatile("syncht" ::: "memory");
                }
                st->deq_pcycles += moe_cycles() - s0;
            }

            /* 4. Down: gbuf -> Y_e in DDR, prefetching next expert/slice abuf + w_gate[0..1] during Down tail HMX!
             *    NO hard drain at end of expert e: Down writebacks overlap with expert e+1 Gate! */
            uint8_t *y_ptr = y_base + d.y_off + (size_t)r0 * nkt_k * OXN_TB;
            struct moe_prefetched next_gate_pre;
            uint32_t next_act_seq = 0u;
            int has_next_act = 0;
            rc = moe_run_proj(dq, &pushed, &popped, pool, use_pool, t0_hvx, scales, gbuf,
                              w_down, FF, K, R, down_kind, C_dn,
                              vtcm_luts, sbuf, wbuf, NULL, obuf, y_ptr,
                              0u, 0,
                              prev_obuf_seq, has_prev_obuf,
                              &dn_pre,
                              has_next_item ? &next_item_pref : NULL,
                              &next_gate_pre, &next_act_seq, &has_next_act, st);
            if (rc) break;

            prev_obuf_seq = pushed - 1u;
            has_prev_obuf = 1;
            cur_gate_pre  = next_gate_pre;
            cur_act_seq   = next_act_seq;
            has_cur_act   = has_next_act;
            if (dbl_abuf) cur_a ^= 1u;
        }
    }

    if (popped < pushed) st->wait_pcycles += moe_wait(dq, &popped, pushed - 1u);
    if (t0_hvx) qurt_hvx_unlock();
    if (use_pool) oxn_hvx_pool_leave(pool);

    st->rblk = R_cap;
    st->cblk = C_gu;
    st->pcycles = moe_cycles() - t_begin;
    return rc;
}
