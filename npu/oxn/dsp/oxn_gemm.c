/* SPDX-License-Identifier: MIT
 * oxn fp16 HMX GEMM, see oxn_gemm.h.
 *
 * The inner HMX loop (oxn_hmx_dot_block) is adapted from core_dot_chunk_fp16 in
 * llama.cpp ggml/src/ggml-hexagon/htp/hmx-mm-kernels-tiled.h
 * (MIT, Copyright (c) 2023-2026 The ggml authors; see ggml/LICENSE-ggml).
 * The blocking / DMA pipeline around it is oxn's own.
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
#include "oxn_hvx_pool.h"
#include "../common/oxn_tiles.h"
#include "../common/oxn_w8.h"
#include "../common/oxn_proto.h"

#define OXN_TB OXN_TILE_BYTES  /* 2048 */

static inline uint64_t oxn_cycles(void) {
    uint64_t c;
    __asm__ __volatile__(" %0 = c15:14\n" : "=r"(c));
    return c;
}

static inline uint32_t align_up_u32(uint32_t v, uint32_t a) { return (v + a - 1) & ~(a - 1); }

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
    uint64_t t0 = oxn_cycles();
    while (*popped <= seq) {
        dma_queue_pop(dq);
        (*popped)++;
    }
    return oxn_cycles() - t0;
}

int oxn_gemm_hmx(uint8_t * vtcm, uint32_t vtcm_bytes, dma_queue * dq,
                 const uint16_t * xt, const uint16_t * wt, uint16_t * yt,
                 uint32_t T, uint32_t K, uint32_t O, struct oxn_gemm_stats * st) {
    static const struct oxn_gemm_opts zero_opts = { 0, 0, 0 };
    return oxn_gemm_hmx2(vtcm, vtcm_bytes, dq, xt, wt, yt, T, K, O, &zero_opts, st);
}

struct w8_deq_job {
    uint16_t *dst;
    const uint8_t *src;
    uint32_t ntiles;
    uint32_t chunk;
    atomic_uint next;
};

static inline uint32_t w8_deq_chunk(uint32_t ntiles) {
    uint32_t c = ntiles >> 4;
    if (c < 1u) c = 1u;
    if (c > 16u) c = 16u;
    return c;
}

static void w8_deq_worker(void *arg, uint32_t tid, uint32_t nw) {
    (void)tid;
    (void)nw;
    struct w8_deq_job *j = (struct w8_deq_job *)arg;
    const uint32_t ntiles = j->ntiles;
    const uint32_t chunk  = j->chunk;
    for (;;) {
        const uint32_t start = atomic_fetch_add_explicit(&j->next, chunk, memory_order_relaxed);
        if (start >= ntiles) break;
        const uint32_t end = (start + chunk < ntiles) ? (start + chunk) : ntiles;
        oxn_w8_dequant_tiles(j->dst + (size_t)start * OXN_TILE_ELMS,
                             j->src + (size_t)start * OXN_W8_TILE_BYTES,
                             end - start);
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

    const int ycol    = (opt->flags & OXN_GF_YCOL) != 0;
    const int nowf    = (opt->flags & OXN_GF_NO_WFETCH) != 0;
    const int noyw    = (opt->flags & OXN_GF_NO_YWRITE) != 0;
    const int nohmx   = (opt->flags & OXN_GF_NO_HMX) != 0;
    const int w8      = (opt->flags & OXN_GF_W8) != 0;   /* wt = W8 records, expanded per block */
    const int balance = opt->R != 0 || opt->C != 0 || ycol;

    const uint32_t nrt = T / 32, nkt = K / 32, not_ = O / 32;
    const uint32_t tk  = nkt * OXN_TB;              /* bytes of one row/col tile strip over K (fp16) */
    const uint32_t sk  = nkt * OXN_W8_TILE_BYTES;   /* bytes of one col tile strip over K (W8 records) */
    const uint32_t hdr = 4096;                      /* scales (256 B) + alignment slack */
    if (vtcm_bytes <= hdr) return OXN_GEMM_EVTCM;
    const uint32_t budget = vtcm_bytes - hdr;

    /* Try 3-way pipelined W8 (double-buffered sbuf[2] + wbuf[2] + HVX worker pool) when it
     * keeps R >= nrt (or at least fits cleanly without forcing extra row passes). */
    int w8_pipe = (w8 && !nowf && !nohmx && pool != NULL && pool->n_workers > 0) ? 1 : 0;

    uint32_t C = opt->C ? (opt->C < not_ ? opt->C : not_) : (not_ < 4 ? not_ : 4), R = 0;
    if (w8_pipe) {
        /* Check if 2*(sbuf + wbuf) fits with good R; otherwise fall back to single-buf W8. */
        uint32_t C_try = C, R_try = 0;
        for (;;) {
            uint64_t s_blk = align_up_u32(C_try * sk, OXN_TB);
            uint64_t w_blk = align_up_u32(C_try * tk, OXN_TB);
            uint64_t fixed = 2ull * (s_blk + w_blk);
            if (fixed < budget) {
                uint64_t per_r = (uint64_t) tk + 2ull * C_try * OXN_TB;
                R_try = (uint32_t) ((budget - fixed) / per_r);
            }
            if (R_try >= 1 || C_try == 1) break;
            C_try--;
        }
        if (R_try >= 1) {
            C = C_try;
            R = R_try;
        } else {
            w8_pipe = 0;
        }
    }
    if (!w8_pipe) {
        for (;;) {
            uint64_t fixed = w8 ? ((uint64_t) align_up_u32(C * sk, OXN_TB) + align_up_u32(C * tk, OXN_TB))
                                : 2ull * C * tk;
            if (fixed < budget) {
                uint64_t per_r = (uint64_t) tk + 2ull * C * OXN_TB;
                R = (uint32_t) ((budget - fixed) / per_r);
            }
            if (R >= 1 || C == 1) break;
            C--;
        }
    }
    if (R < 1) return OXN_GEMM_EVTCM;
    if (R > nrt) R = nrt;
    if (opt->R && R > opt->R) R = opt->R;

    /* balanced row blocks: the same number of blocks, sized evenly (e.g. 31 + 17 -> 24 + 24) */
    if (balance) {
        const uint32_t n_rb_bal = (nrt + R - 1) / R;
        R = (nrt + n_rb_bal - 1) / n_rb_bal;
    }

    /* DMA ring (64 entries): a step pushes at most 1 activation, 1 weight and C output
     * descriptors; about two steps are in flight. Keep the total below 48. */
    if (2u * (C + 2) + 2 > 48) return OXN_GEMM_EDIM;

    /* VTCM layout */
    uint8_t * p = vtcm;
    uint16_t * scales = (uint16_t *) p;              p += 2048;
    uint16_t * abuf   = (uint16_t *) p;              p += align_up_u32(R * tk, OXN_TB);
    uint8_t * sbuf[2] = { NULL, NULL };
    uint16_t * wbuf[2];
    if (w8_pipe) {
        sbuf[0] = p;                                 p += align_up_u32(C * sk, OXN_TB);
        sbuf[1] = p;                                 p += align_up_u32(C * sk, OXN_TB);
        wbuf[0] = (uint16_t *) p;                    p += align_up_u32(C * tk, OXN_TB);
        wbuf[1] = (uint16_t *) p;                    p += align_up_u32(C * tk, OXN_TB);
    } else if (w8) {
        sbuf[0] = p;                                 p += align_up_u32(C * sk, OXN_TB);
        sbuf[1] = sbuf[0];
        wbuf[0] = (uint16_t *) p;                    p += align_up_u32(C * tk, OXN_TB);
        wbuf[1] = wbuf[0];                           /* W8 fallback: one fp16 block */
    } else {
        wbuf[0] = (uint16_t *) p;                    p += align_up_u32(C * tk, OXN_TB);
        wbuf[1] = (uint16_t *) p;                    p += align_up_u32(C * tk, OXN_TB);
    }
    uint16_t * obuf[2];
    obuf[0] = (uint16_t *) p;                        p += R * C * OXN_TB;
    obuf[1] = (uint16_t *) p;                        p += R * C * OXN_TB;
    st->vtcm_used = (uint32_t) (p - vtcm);
    if (st->vtcm_used > vtcm_bytes) return OXN_GEMM_EVTCM;

    /* HMX column scales: fp16 pairs (scale 1.0, bias 0.0) for 64 columns, then 128 zero bytes */
    {
        volatile uint32_t * s32 = (volatile uint32_t *) scales;
        for (int i = 0; i < 32; i++) s32[i] = 0x00003c00u;
        for (int i = 32; i < 64; i++) s32[i] = 0;
    }

    /* output tile strides inside obuf, in tiles: [r][c] (row-major) or [c][r] (OXN_GF_YCOL) */
    const uint32_t os_r = ycol ? 1u : C;
    const uint32_t os_c = ycol ? R : 1u;

    const uint32_t n_rb = (nrt + R - 1) / R, n_cb = (not_ + C - 1) / C;
    const uint32_t n_steps = n_rb * n_cb;
    uint32_t pushed = 0, popped = 0;
    uint32_t w_seq[2] = { 0, 0 };    /* fp16: seq of the weight block in wbuf[s&1] */
    uint32_t s_seq[2] = { 0, 0 };    /* W8: seq of the staging block in sbuf[s&1] */
    uint32_t a_seq = 0;
    uint32_t out_seq[2] = { 0, 0 };  /* seq of the last descriptor of the write-back of step s&1 */

    int w8_pipe_entered = 0;
    int t0_hvx = 0;

#define PUSH(dst, src, dstr, sstr, rsz, nr)                                                   \
    do {                                                                                      \
        if (!dma_queue_push(dq, dma_make_data((dst), (src)), (dstr), (sstr), (rsz), (nr))) { \
            while (popped < pushed) { dma_queue_pop(dq); popped++; }                          \
            if (t0_hvx) qurt_hvx_unlock();                                                    \
            if (w8_pipe_entered) oxn_hvx_pool_leave(pool);                                    \
            return OXN_GEMM_EDMA;                                                             \
        }                                                                                     \
        pushed++;                                                                             \
    } while (0)

    if (w8_pipe) {
        if (oxn_hvx_pool_enter(pool) > 0) {
            w8_pipe_entered = 1;
            t0_hvx = (qurt_hvx_lock(QURT_HVX_MODE_128B) == 0) ? 1 : 0;
        } else {
            w8_pipe = 0;
        }
    }

    if (w8_pipe) {
        /* 3-way pipeline: UDMA (s+2 weights, s-1 output) || 4xHVX work-stealing (s+1 dequant) || HMX (s) */
        struct w8_deq_job deq_job;
        const uint32_t Cb0 = not_ < C ? not_ : C;
        PUSH(sbuf[0], (const uint8_t *) wt, Cb0 * sk, Cb0 * sk, Cb0 * sk, 1);
        s_seq[0] = pushed - 1;
        if (n_steps > 1) {
            const uint32_t ncb = 1 % n_cb;
            const uint32_t nCb = (not_ - ncb * C) < C ? (not_ - ncb * C) : C;
            const uint8_t * src = (const uint8_t *) wt + (size_t) ncb * C * sk;
            PUSH(sbuf[1], src, nCb * sk, nCb * sk, nCb * sk, 1);
            s_seq[1] = pushed - 1;
        }
        /* Prefetch row block 0 activations while step 0 weights arrive/dequant */
        {
            const uint32_t Rb0 = nrt < R ? nrt : R;
            PUSH(abuf, (const uint8_t *) xt, Rb0 * tk, Rb0 * tk, Rb0 * tk, 1);
            a_seq = pushed - 1;
        }
        /* Step 0 dequant across ALL 4 HVX threads (3 pool workers + Thread 0!) */
        st->wait_pcycles += wait_seq(dq, &popped, s_seq[0]);
        {
            const uint64_t d0 = oxn_cycles();
            deq_job.dst = wbuf[0];
            deq_job.src = sbuf[0];
            deq_job.ntiles = Cb0 * nkt;
            deq_job.chunk = w8_deq_chunk(deq_job.ntiles);
            atomic_init(&deq_job.next, 0u);
            oxn_hvx_pool_submit(pool, w8_deq_worker, &deq_job);
            if (t0_hvx) {
                w8_deq_worker(&deq_job, 0, 1);
                asm volatile("syncht" ::: "memory");
            }
            oxn_hvx_pool_wait(pool);
            st->deq_pcycles += oxn_cycles() - d0;
        }

        for (uint32_t s = 0; s < n_steps; s++) {
            const uint32_t rb = s / n_cb, cb = s % n_cb;
            const uint32_t Rb = (nrt - rb * R) < R ? (nrt - rb * R) : R;
            const uint32_t Cb = (not_ - cb * C) < C ? (not_ - cb * C) : C;

            if (s > 0) {
                /* Help finish any remaining W8 tiles of step s on Thread 0, then sync pool. */
                const uint64_t d0 = oxn_cycles();
                if (t0_hvx) {
                    w8_deq_worker(&deq_job, 0, 1);
                    asm volatile("syncht" ::: "memory");
                }
                oxn_hvx_pool_wait(pool);
                st->deq_pcycles += oxn_cycles() - d0;
            }
            if (cb == 0 && s > 0) {
                /* New row block: previous row block's HMX is finished, reload abuf. */
                const uint8_t * src = (const uint8_t *) xt + (size_t) rb * R * tk;
                PUSH(abuf, src, Rb * tk, Rb * tk, Rb * tk, 1);
                a_seq = pushed - 1;
            }
            /* sbuf[s&1] is now free (HVX already finished reading it for step s); prefetch s+2 */
            if (s + 2 < n_steps) {
                const uint32_t ncb = (s + 2) % n_cb;
                const uint32_t nCb = (not_ - ncb * C) < C ? (not_ - ncb * C) : C;
                const uint8_t * src = (const uint8_t *) wt + (size_t) ncb * C * sk;
                PUSH(sbuf[s & 1], src, nCb * sk, nCb * sk, nCb * sk, 1);
                s_seq[s & 1] = pushed - 1;
            }
            /* Launch HVX dequant for step s+1 (overlapped with step s's HMX!) */
            if (s + 1 < n_steps) {
                const uint32_t ncb = (s + 1) % n_cb;
                const uint32_t nCb = (not_ - ncb * C) < C ? (not_ - ncb * C) : C;
                st->wait_pcycles += wait_seq(dq, &popped, s_seq[(s + 1) & 1]);
                deq_job.dst = wbuf[(s + 1) & 1];
                deq_job.src = sbuf[(s + 1) & 1];
                deq_job.ntiles = nCb * nkt;
                deq_job.chunk = w8_deq_chunk(deq_job.ntiles);
                atomic_store_explicit(&deq_job.next, 0u, memory_order_relaxed);
                oxn_hvx_pool_submit(pool, w8_deq_worker, &deq_job);
            }

            /* Wait for abuf and previous obuf[s&1] writeback before HMX writes obuf[s&1] */
            uint32_t need = a_seq;
            if (!noyw && s >= 2 && out_seq[s & 1] > need) need = out_seq[s & 1];
            st->wait_pcycles += wait_seq(dq, &popped, need);

            {
                const uint64_t h0 = oxn_cycles();
                oxn_hmx_dot_block(obuf[s & 1], os_r, os_c, abuf, wbuf[s & 1], scales, Rb, Cb, nkt);
                asm volatile("syncht" ::: "memory");
                st->hmx_pcycles += oxn_cycles() - h0;
            }

            if (!noyw) {
                if (ycol) {
                    for (uint32_t c = 0; c < Cb; c++) {
                        uint8_t * dst = (uint8_t *) yt + ((size_t) (cb * C + c) * nrt + (size_t) rb * R) * OXN_TB;
                        const uint8_t * src = (const uint8_t *) (obuf[s & 1] + (size_t) c * R * OXN_TILE_ELMS);
                        PUSH(dst, src, Rb * OXN_TB, Rb * OXN_TB, Rb * OXN_TB, 1);
                    }
                } else {
                    uint8_t * dst = (uint8_t *) yt + ((size_t) rb * R * not_ + (size_t) cb * C) * OXN_TB;
                    PUSH(dst, obuf[s & 1], not_ * OXN_TB, C * OXN_TB, Cb * OXN_TB, Rb);
                }
                out_seq[s & 1] = pushed - 1;
            }
        }
        if (pushed) st->wait_pcycles += wait_seq(dq, &popped, pushed - 1);
        if (t0_hvx) qurt_hvx_unlock();
        oxn_hvx_pool_leave(pool);
        st->steps   = n_steps;
        st->rblk    = R;
        st->cblk    = C;
        st->pcycles = oxn_cycles() - c_start;
        return 0;
    }

    /* prefetch the first weight block (fp16 tiles, or the first W8 staging block) */
    {
        const uint32_t cb = 0, Cb = (not_ - cb * C) < C ? (not_ - cb * C) : C;
        if (w8) {
            PUSH(sbuf[0], (const uint8_t *) wt, Cb * sk, Cb * sk, Cb * sk, 1);
            s_seq[0] = pushed - 1;
        } else {
            const uint8_t * src = (const uint8_t *) wt + (size_t) cb * C * tk;
            PUSH(wbuf[0], src, Cb * tk, Cb * tk, Cb * tk, 1);
            w_seq[0] = pushed - 1;
        }
    }

    for (uint32_t s = 0; s < n_steps; s++) {
        const uint32_t rb = s / n_cb, cb = s % n_cb;
        const uint32_t Rb = (nrt - rb * R) < R ? (nrt - rb * R) : R;
        const uint32_t Cb = (not_ - cb * C) < C ? (not_ - cb * C) : C;
        uint16_t * wb = nowf ? wbuf[0] : wbuf[s & 1];   /* NO_WFETCH: always the first block */

        if (cb == 0) {  /* new row block: (re)load activations; previous compute is finished */
            const uint8_t * src = (const uint8_t *) xt + (size_t) rb * R * tk;
            PUSH(abuf, src, Rb * tk, Rb * tk, Rb * tk, 1);
            a_seq = pushed - 1;
        }

        if (w8) {
            if (!nowf || s == 0) {
                st->wait_pcycles += wait_seq(dq, &popped, s_seq[0]);
                const uint64_t d0 = oxn_cycles();
                oxn_w8_dequant_tiles(wbuf[0], sbuf[0], Cb * nkt);
                asm volatile("syncht" ::: "memory");  /* HVX stores visible to HMX loads */
                st->deq_pcycles += oxn_cycles() - d0;
            }
            if (s + 1 < n_steps && !nowf) {
                const uint32_t ncb = (s + 1) % n_cb;
                const uint32_t nCb = (not_ - ncb * C) < C ? (not_ - ncb * C) : C;
                const uint8_t * src = (const uint8_t *) wt + (size_t) ncb * C * sk;
                PUSH(sbuf[0], src, nCb * sk, nCb * sk, nCb * sk, 1);
                s_seq[0] = pushed - 1;
            }
        } else if (s + 1 < n_steps && !nowf) {
            const uint32_t ncb = (s + 1) % n_cb;
            const uint32_t nCb = (not_ - ncb * C) < C ? (not_ - ncb * C) : C;
            const uint8_t * src = (const uint8_t *) wt + (size_t) ncb * C * tk;
            PUSH(wbuf[(s + 1) & 1], src, nCb * tk, nCb * tk, nCb * tk, 1);
            w_seq[(s + 1) & 1] = pushed - 1;
        }

        uint32_t need = a_seq;
        if (!w8 && !nowf && w_seq[s & 1] > need) need = w_seq[s & 1];
        if (!noyw && s >= 2 && out_seq[s & 1] > need) need = out_seq[s & 1];
        st->wait_pcycles += wait_seq(dq, &popped, need);

        if (!nohmx) {
            uint64_t h0 = oxn_cycles();
            oxn_hmx_dot_block(obuf[s & 1], os_r, os_c, abuf, wb, scales, Rb, Cb, nkt);
            asm volatile("syncht" ::: "memory");
            st->hmx_pcycles += oxn_cycles() - h0;
        }

        if (!noyw) {
            if (ycol) {
                for (uint32_t c = 0; c < Cb; c++) {
                    uint8_t * dst = (uint8_t *) yt + ((size_t) (cb * C + c) * nrt + (size_t) rb * R) * OXN_TB;
                    const uint8_t * src = (const uint8_t *) (obuf[s & 1] + (size_t) c * R * OXN_TILE_ELMS);
                    PUSH(dst, src, Rb * OXN_TB, Rb * OXN_TB, Rb * OXN_TB, 1);
                }
            } else {
                uint8_t * dst = (uint8_t *) yt + ((size_t) rb * R * not_ + (size_t) cb * C) * OXN_TB;
                PUSH(dst, obuf[s & 1], not_ * OXN_TB, C * OXN_TB, Cb * OXN_TB, Rb);
            }
            out_seq[s & 1] = pushed - 1;
        }
    }
    if (pushed) st->wait_pcycles += wait_seq(dq, &popped, pushed - 1);
#undef PUSH

    st->steps   = n_steps;
    st->rblk    = R;
    st->cblk    = C;
    st->pcycles = oxn_cycles() - c_start;
    return 0;
}
