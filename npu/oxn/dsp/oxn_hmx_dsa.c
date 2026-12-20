/* SPDX-License-Identifier: MIT
 * Phase 5G Hexagon v73 VTCM-resident FP16 HMX DeepSeek Sparse Attention (OXN_OP_DSA = 25).
 *
 * Architecture:
 *   - Fixed geometry: Hq=16, Hkv=1, D=256 (nd=8), ih=4, d_idx=128 (ni=4), top_k=2048, nkv <= 4096.
 *   - Resident VTCM layout (7.95 MiB / 8.00 MiB at nkv=4096, 3.72 MiB at nkv=2048):
 *       K_wt[n_kblk][8][8] + V_wt[n_kblk][8][8] (+ idx_K_wt[n_kblk][8][4] when nkv_eff > 2048).
 *       Stage-0 load aliases k_raw[2]/v_raw[2] onto sp_tiles[2]/pv_tiles[2] and idxk_raw[2] onto q_tiles.
 *   - Zero-copy bypass: whenever q_pos0 + nq <= 2048, skips idx_K load, idx_hmx, and idx_topk completely;
 *     within a sparse request, skips idx_hmx/idx_topk for every query block with max_q_pos + 1 <= 2048,
 *     and dispatches fully-selected 256-key blocks directly to unmasked dsa_sm_full_tok.
 *   - Zero-spill dsa_sm_masked_hf: splits Pass 1 (ct-outer, v-inner, mask decoded once per tile,
 *     in-place -inf store on partial tiles) and Pass 2 (unmasked pipelined Q10->Q15 exp2) into
 *     separate noinline helpers so every register stays live with zero stack spilling.
 *   - Zero-spill exact dsa_topk_worker: IEEE-total_cmp-monotone int32 keys, Pass-0 min/max/zero
 *     shortcut, guaranteed-terminating 4-way exact threshold search (no iteration cap bug!),
 *     ascending key-index tie-break (selErr == 0), overlapped with idx_hmx[qb+1].
 *   - Thread 0 runs HMX + UDMA only (0 HVX instructions); all HVX runs in noinline pool workers.
 */
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "hmx-utils.h"
#include "hvx-base.h"
#include "hex-utils.h"
#include "dma-queue.h"
#include "oxn_hmx_dsa.h"
#include "oxn_hvx_pool.h"
#include "../common/oxn_proto.h"
#include "../common/oxn_tiles.h"
#include "../common/oxn_dsa_check.h"

#define DSA_NEGINF         (-1.0e30f)
#define DSA_LOG2E          1.4426950408889634f
#define DSA_SCALE_ATTN     0.0625f           /* 1 / sqrt(256) */
#define DSA_IDX_BIAS_F16   0x00003400u       /* 0.25 exact power-of-2 (prevents FP16 dot overflow) */
#define DSA_IDX_PROJ_MULT  0.17677669529663689f /* 4.0 / sqrt(512) == 1 / (4 * sqrt(2)) */
#define DSA_HMX_SCALE_PV   0x00002c00u       /* 1/16 pairs with P * 16.0 (bias 0x4c00) */
#define DSA_MAX_N_KBLK     16u               /* 4096 / 256 */

/* =========================================================================
 * Thread-0 helpers (ZERO HVX instructions!)
 * ========================================================================= */
static inline uint64_t dsa_cycles(void) {
    uint64_t c;
    __asm__ __volatile__(" %0 = c15:14\n" : "=r"(c));
    return c;
}

static inline uint64_t dsa_wait_seq(dma_queue * dq, uint32_t * popped, uint32_t seq) {
    if (*popped > seq) return 0u;
    uint64_t t0 = dsa_cycles();
    while (*popped <= seq) {
        dma_queue_pop(dq);
        (*popped)++;
    }
    return dsa_cycles() - t0;
}

static inline void dsa_run_sync(struct oxn_hvx_pool * pool, uint32_t nw, oxn_pool_fn fn, void * ctx) {
    if (nw > 0u) {
        oxn_hvx_pool_submit(pool, fn, ctx);
        oxn_hvx_pool_wait(pool);
    } else {
        fn(ctx, 0u, 1u);
    }
}

static __attribute__((noinline)) void dsa_hmx_dot_strided(
    uint16_t * out,
    const uint16_t * act,
    const uint16_t * wt,
    const uint16_t * scales,
    uint32_t R, uint32_t C, uint32_t nkt,
    uint32_t act_stride_tiles, uint32_t wt_stride_tiles, uint32_t out_stride_tiles)
{
    asm volatile(HMX_SET_BIAS("%0") :: "r"((unsigned int)scales));
    const size_t act_stride = (size_t)act_stride_tiles * OXN_TILE_ELMS;
    const size_t wt_stride  = (size_t)wt_stride_tiles * OXN_TILE_ELMS;
    const size_t out_stride = (size_t)out_stride_tiles * OXN_TILE_ELMS;
    const uint32_t rem_rng  = nkt * OXN_TILE_BYTES - 1u;
    for (uint32_t r = 0u; r < R; ++r) {
        const uint16_t * row_base = act + (size_t)r * act_stride;
        const uint16_t * col_base = wt;
        uint16_t * out_tile       = out + (size_t)r * out_stride;
        for (uint32_t c = 0u; c < C; ++c) {
            asm volatile(HMX_CLRACC_F16());
            asm volatile(HMX_LOAD_MPY_DEEP_F16("%1", "%2", "%0")
                         : : "r"(rem_rng), "r"(row_base), "r"(col_base));
            asm volatile(HMX_STORE_AFTER_F16("%0", "%1")
                         : : "r"(out_tile), "r"(0) : "memory");
            col_base += wt_stride;
            out_tile += OXN_TILE_ELMS;
        }
    }
    asm volatile("syncht" ::: "memory");
}

static inline uint32_t dsa_c_eff(uint32_t k0, uint32_t max_ve_qb) {
    if (max_ve_qb >= k0 + OXN_DSA_BK) return OXN_DSA_CK;
    if (max_ve_qb <= k0) return 1u;
    uint32_t c = (max_ve_qb - k0 + 31u) >> 5;
    return (c < OXN_DSA_CK) ? c : OXN_DSA_CK;
}

static inline void dsa_fill_row_valid_end(uint32_t * row_valid_end, uint32_t t0, uint32_t bq,
                                          uint32_t r_qb, uint32_t q_pos0, uint32_t nkv) {
    const uint32_t m_val = bq * OXN_DSA_HQ;
    for (uint32_t ti = 0u; ti < bq; ++ti) {
        uint32_t ve = q_pos0 + t0 + ti + 1u;
        if (ve > nkv) ve = nkv;
        for (uint32_t g = 0u; g < OXN_DSA_HQ; ++g) {
            row_valid_end[ti * OXN_DSA_HQ + g] = ve;
        }
    }
    for (uint32_t m = m_val; m < r_qb * 32u; ++m) {
        row_valid_end[m] = 0u;
    }
}

static inline int dsa_push_out_dma(
    dma_queue * dq, uint32_t * pushed, uint32_t * out_seq_slot, int * out_inflight_slot,
    uint16_t * o_ddr, const uint16_t * o_out_buf, uint32_t t0, uint32_t bq)
{
    const uint32_t bytes = bq * OXN_DSA_HQ * OXN_DSA_D * 2u;
    uint16_t * dst_ddr   = o_ddr + (size_t)t0 * OXN_DSA_HQ * OXN_DSA_D;
    if (!dma_queue_push(dq, dma_make_data(dst_ddr, o_out_buf), bytes, bytes, bytes, 1)) {
        return 0;
    }
    *out_seq_slot      = (*pushed)++;
    *out_inflight_slot = 1;
    return 1;
}

static inline int dsa_push_proj_dma(
    dma_queue * dq, uint32_t * pushed, uint32_t * seq_slot,
    float * proj_dst, const float * proj_src, uint32_t bq)
{
    const uint32_t bytes = (bq * OXN_DSA_IH * 4u + 127u) & ~127u;
    if (!dma_queue_push(dq, dma_make_data(proj_dst, proj_src), bytes, bytes, bytes, 1)) {
        return 0;
    }
    *seq_slot = (*pushed)++;
    return 1;
}

/* =========================================================================
 * HVX math helpers (pure HVX, ZERO stack spills)
 * ========================================================================= */
static inline HVX_Vector dsa_hmax_pair_hf(HVX_Vector v) {
    v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, 4));
    return v;
}

static inline HVX_Vector dsa_hmin_i32(HVX_Vector v) {
    v = Q6_Vw_vmin_VwVw(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vw_vmin_VwVw(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vw_vmin_VwVw(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vw_vmin_VwVw(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vw_vmin_VwVw(v, Q6_V_vror_VR(v, 4));
    return v;
}

static inline HVX_Vector dsa_hmax_i32(HVX_Vector v) {
    v = Q6_Vw_vmax_VwVw(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vw_vmax_VwVw(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vw_vmax_VwVw(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vw_vmax_VwVw(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vw_vmax_VwVw(v, Q6_V_vror_VR(v, 4));
    return v;
}

static inline uint32_t dsa_hsum_i32(HVX_Vector v) {
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 4));
    return (uint32_t)Q6_R_vextract_VR(v, 0);
}

static inline uint32_t dsa_hsum_u16_64(HVX_Vector v) {
    v = Q6_Vh_vadd_VhVh(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vh_vadd_VhVh(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vh_vadd_VhVh(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vh_vadd_VhVh(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vh_vadd_VhVh(v, Q6_V_vror_VR(v, 4));
    uint32_t w = (uint32_t)Q6_R_vextract_VR(v, 0);
    return (w & 0xffffu) + (w >> 16);
}

static inline uint32_t dsa_hor_u32(HVX_Vector v) {
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 64));
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 32));
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 16));
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 8));
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 4));
    return (uint32_t)Q6_R_vextract_VR(v, 0);
}

static inline HVX_VectorPair dsa_exp2_neg_pair_f32(HVX_Vector y0, HVX_Vector y1, int32_t bias_exp) {
    const HVX_Vector c_lo    = hvx_vec_splat_f32(-126.0f);
    const HVX_Vector zero    = Q6_V_vzero();
    const HVX_Vector one     = Q6_V_vsplat_R(bias_exp << 23);
    const HVX_VectorPred neg0 = Q6_Q_vcmp_gt_VsfVsf(zero, y0);
    const HVX_VectorPred neg1 = Q6_Q_vcmp_gt_VsfVsf(zero, y1);
    const HVX_VectorPred ok0 = Q6_Q_vcmp_gt_VsfVsf(y0, c_lo);
    const HVX_VectorPred ok1 = Q6_Q_vcmp_gt_VsfVsf(y1, c_lo);
    y0 = Q6_V_vmux_QVV(ok0, y0, c_lo);
    y1 = Q6_V_vmux_QVV(ok1, y1, c_lo);

    /* Native Hexagon v73 int32<->float32 (CVI_VS, 1 cycle): eliminates magic-add
     * rounding and the v73 Vsf=Vqf32 bit-0 quirk (0x4b400000->+1 and 0x4abffffc->-1.5). */
    HVX_Vector ni0 = Q6_Vw_equals_Vsf(y0);
    HVX_Vector ni1 = Q6_Vw_equals_Vsf(y1);
    HVX_Vector nf0 = Q6_Vsf_equals_Vw(ni0);
    HVX_Vector nf1 = Q6_Vsf_equals_Vw(ni1);
    HVX_Vector f0  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(y0, nf0));
    HVX_Vector f1  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(y1, nf1));

    /* Relative-minimax degree-5 fit for 2^f on [-1, 0] (worst rel err 3.07e-7, exact 1.0 at f=0). */
    const HVX_Vector c5 = hvx_vec_splat_f32(0.0009944173f);
    const HVX_Vector c4 = hvx_vec_splat_f32(0.0093253793f);
    const HVX_Vector c3 = hvx_vec_splat_f32(0.0553963927f);
    const HVX_Vector c2 = hvx_vec_splat_f32(0.2402121348f);
    const HVX_Vector c1 = hvx_vec_splat_f32(0.6931468577f);
    const HVX_Vector c0 = hvx_vec_splat_f32(1.0f);

    HVX_Vector p0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(c5, f0), c4));
    HVX_Vector p1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(c5, f1), c4));
    p0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p0, f0), c3));
    p1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p1, f1), c3));
    p0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p0, f0), c2));
    p1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p1, f1), c2));
    p0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p0, f0), c1));
    p1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p1, f1), c1));
    p0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p0, f0), c0));
    p1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p1, f1), c0));

    const HVX_Vector vbias = Q6_V_vsplat_R(bias_exp);
    HVX_Vector e0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(p0, Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(ni0, vbias), 23)));
    HVX_Vector e1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(p1, Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(ni1, vbias), 23)));
    e0 = Q6_V_vmux_QVV(neg0, Q6_V_vmux_QVV(ok0, e0, zero), one);
    e1 = Q6_V_vmux_QVV(neg1, Q6_V_vmux_QVV(ok1, e1, zero), one);
    return Q6_W_vcombine_VV(e1, e0);
}

static inline HVX_Vector dsa_rcp_pos_f32(HVX_Vector d) {
    const HVX_Vector zero      = Q6_V_vzero();
    const HVX_Vector one       = hvx_vec_splat_f32(1.0f);
    const HVX_Vector two       = hvx_vec_splat_f32(2.0f);
    const HVX_Vector sign_mask = Q6_V_vsplat_R(0x80000000u);
    const HVX_VectorPred pos   = Q6_Q_vcmp_gt_VsfVsf(d, zero);
    HVX_Vector ds  = Q6_V_vmux_QVV(pos, d, one);
    HVX_Vector nd  = Q6_V_vxor_VV(ds, sign_mask);
    HVX_Vector y   = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x7ef311c3), ds);
    HVX_Vector t   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(nd, y), two));
    y = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(y, t));
    t = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(nd, y), two));
    y = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(y, t));
    t = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(nd, y), two));
    y = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(y, t));
    return Q6_V_vmux_QVV(pos, y, zero);
}

/* =========================================================================
 * HVX Worker 1: Pack K[bk,256] -> K_wt[8][8], V[bk,256] -> V_wt[8][8],
 *               and optional idx_K[bk,128] -> idx_K_wt[8][4]
 * ========================================================================= */
struct dsa_pack_kv_job {
    const uint16_t * k_raw;
    const uint16_t * v_raw;
    const uint16_t * idxk_raw;
    uint16_t       * k_wt;
    uint16_t       * v_wt;
    uint16_t       * idxk_wt;
    uint32_t         bk;
    int              pack_idxk;
};

static __attribute__((noinline)) void dsa_pack_kv_worker(void * arg, uint32_t tid, uint32_t nw) {
    const struct dsa_pack_kv_job * j = (const struct dsa_pack_kv_job *)arg;
    const uint32_t total_pairs = OXN_DSA_BK >> 1; /* 128 */
    const uint32_t p0 = (nw == 4u) ? (tid << 5) : ((total_pairs * tid) / nw);
    const uint32_t p1 = (nw == 4u) ? ((tid + 1u) << 5) : ((total_pairs * (tid + 1u)) / nw);
    if (p1 <= p0) return;

    const uint32_t r0 = p0 * 2u;
    const uint32_t r1 = p1 * 2u;
    const uint32_t bk = j->bk;

    hmx_interleave_rows_to_tiles((__fp16 *)j->k_wt, (const __fp16 *)j->k_raw,
                                 bk, OXN_DSA_D, OXN_DSA_D, r0, r1);
    hvx_gather_sync(j->k_wt);

    if (j->pack_idxk) {
        hmx_interleave_rows_to_tiles((__fp16 *)j->idxk_wt, (const __fp16 *)j->idxk_raw,
                                     bk, OXN_DSA_D_IDX, OXN_DSA_D_IDX, r0, r1);
        hvx_gather_sync(j->idxk_wt);
    }

    const HVX_Vector vzero = Q6_V_vzero();
    const size_t dt_stride = (size_t)OXN_DSA_CK * OXN_TILE_ELMS;
    for (uint32_t r = r0; r < r1; r += 2u) {
        const uint32_t ct    = r >> 5;
        const uint32_t v_idx = (r & 31u) >> 1;
        const uint16_t * vp0 = (r < bk) ? (j->v_raw + (size_t)r * OXN_DSA_D) : NULL;
        const uint16_t * vp1 = (r + 1u < bk) ? (j->v_raw + (size_t)(r + 1u) * OXN_DSA_D) : NULL;
        uint16_t * dst       = j->v_wt + (size_t)ct * OXN_TILE_ELMS + (size_t)v_idx * 64u;
        for (uint32_t i = 0u; i < 4u; ++i) {
            HVX_Vector v0 = vp0 ? hvx_vmem(vp0 + (size_t)i * 64u) : vzero;
            HVX_Vector v1 = vp1 ? hvx_vmem(vp1 + (size_t)i * 64u) : vzero;
            HVX_VectorPair vp = Q6_W_vshuff_VVR(v1, v0, -2);
            hvx_vmem(dst + (size_t)(2u * i + 0u) * dt_stride) = Q6_V_lo_W(vp);
            hvx_vmem(dst + (size_t)(2u * i + 1u) * dt_stride) = Q6_V_hi_W(vp);
        }
    }
}

/* =========================================================================
 * HVX Worker 2: Pack Q_raw -> Q_tiles (+ optional idx_Q_raw -> idx_Q_tiles)
 *               and reset m_run_v, l_run_v
 * ========================================================================= */
struct dsa_prep_q_job {
    const uint16_t * q_raw;
    uint16_t       * q_tiles;
    HVX_Vector     * m_run_v;
    HVX_Vector     * l_run_v;
    uint32_t         m_valid;
    uint32_t         r_qb;
    int              pack_idxq;
    const uint16_t * idxq_raw;
    uint16_t       * idxq_tiles;
    uint32_t         bq_idx;
};

static __attribute__((noinline)) void dsa_pack_idxq_body(
    const uint16_t * idxq_raw, uint16_t * idxq_tiles, uint32_t bq_idx, uint32_t tid, uint32_t nw)
{
    const uint32_t m_idx = bq_idx * OXN_DSA_IH;
    const uint32_t r_idx = (m_idx + 31u) / 32u;
    const uint32_t r0    = (r_idx * tid) / nw;
    const uint32_t r1    = (r_idx * (tid + 1u)) / nw;
    const HVX_Vector vzero = Q6_V_vzero();
    for (uint32_t rt = r0; rt < r1; ++rt) {
        for (uint32_t v_idx = 0u; v_idx < 16u; ++v_idx) {
            const uint32_t m0   = rt * 32u + v_idx * 2u;
            const uint32_t m1   = m0 + 1u;
            const uint16_t * p0 = (m0 < m_idx) ? (idxq_raw + (size_t)m0 * OXN_DSA_D_IDX) : NULL;
            const uint16_t * p1 = (m1 < m_idx) ? (idxq_raw + (size_t)m1 * OXN_DSA_D_IDX) : NULL;
            uint16_t * dst      = idxq_tiles + (size_t)rt * OXN_DSA_NI * OXN_TILE_ELMS + (size_t)v_idx * 64u;
            for (uint32_t i = 0u; i < 2u; ++i) {
                HVX_Vector q0 = p0 ? hvx_vmem(p0 + (size_t)i * 64u) : vzero;
                HVX_Vector q1 = p1 ? hvx_vmem(p1 + (size_t)i * 64u) : vzero;
                HVX_VectorPair vp = Q6_W_vshuff_VVR(q1, q0, -2);
                hvx_vmem(dst + (size_t)(2u * i + 0u) * OXN_TILE_ELMS) = Q6_V_lo_W(vp);
                hvx_vmem(dst + (size_t)(2u * i + 1u) * OXN_TILE_ELMS) = Q6_V_hi_W(vp);
            }
        }
    }
}

static __attribute__((noinline)) void dsa_prep_q_worker(void * arg, uint32_t tid, uint32_t nw) {
    const struct dsa_prep_q_job * j = (const struct dsa_prep_q_job *)arg;
    const uint32_t r0 = (nw == 4u) ? ((j->r_qb * tid) >> 2) : ((j->r_qb * tid) / nw);
    const uint32_t r1 = (nw == 4u) ? ((j->r_qb * (tid + 1u)) >> 2) : ((j->r_qb * (tid + 1u)) / nw);
    const HVX_Vector vzero    = Q6_V_vzero();
    const HVX_Vector v_neginf = hvx_vec_splat_f32(DSA_NEGINF);
    const uint32_t m_valid    = j->m_valid;

    for (uint32_t rt = r0; rt < r1; ++rt) {
        j->m_run_v[rt] = v_neginf;
        j->l_run_v[rt] = vzero;
        for (uint32_t v_idx = 0u; v_idx < 16u; ++v_idx) {
            const uint32_t m0   = rt * 32u + v_idx * 2u;
            const uint32_t m1   = m0 + 1u;
            const uint16_t * p0 = (m0 < m_valid) ? (j->q_raw + (size_t)m0 * OXN_DSA_D) : NULL;
            const uint16_t * p1 = (m1 < m_valid) ? (j->q_raw + (size_t)m1 * OXN_DSA_D) : NULL;
            uint16_t * dst      = j->q_tiles + (size_t)rt * OXN_DSA_ND * OXN_TILE_ELMS + (size_t)v_idx * 64u;
            for (uint32_t i = 0u; i < 4u; ++i) {
                HVX_Vector q0 = p0 ? hvx_vmem(p0 + (size_t)i * 64u) : vzero;
                HVX_Vector q1 = p1 ? hvx_vmem(p1 + (size_t)i * 64u) : vzero;
                HVX_VectorPair vp = Q6_W_vshuff_VVR(q1, q0, -2);
                hvx_vmem(dst + (size_t)(2u * i + 0u) * OXN_TILE_ELMS) = Q6_V_lo_W(vp);
                hvx_vmem(dst + (size_t)(2u * i + 1u) * OXN_TILE_ELMS) = Q6_V_hi_W(vp);
            }
        }
    }
    if (j->pack_idxq) {
        dsa_pack_idxq_body(j->idxq_raw, j->idxq_tiles, j->bq_idx, tid, nw);
    }
}

/* =========================================================================
 * HVX Worker 3: Zero-spill exact Top-2048 indexer (NO iter cap bug, selErr == 0!)
 * ========================================================================= */
/* A future or empty block bypasses softmax (exact zero weight, -inf max, 0 sum)
 * so dsa_merge_body skips it cleanly and oxn_dsa_run skips whole-block QK^T/PV. */
enum { DSA_FUTURE = 0, DSA_PARTIAL = 1, DSA_FULL = 2, DSA_EMPTY = 3 };
struct dsa_topk_job {
    const uint16_t * idx_s_tiles;  /* [R_idx][c_idx_stride] */
    const float    * proj_raw;     /* [bq, 4] */
    HVX_Vector     * score_buf;    /* [OXN_DSA_MAX_TOPK_WORKERS][192] (128 i32 + 64 i16/eq_b) */
    uint8_t        * mask_b;       /* [16][4096] 1B/key in vunpack-native (4*lane + ct) order */
    uint8_t        * blk_state;    /* [16][16] per-token block state */
    uint32_t         t0;
    uint32_t         bq;
    uint32_t         q_pos0;
    uint32_t         nkv;
    uint32_t         top_k;
    uint32_t         c_idx_stride; /* n_kblk * 8 */
    uint32_t         act_mask;     /* bit kb = 1 iff any token has FULL or PARTIAL in kb */
    uint32_t         full_mask;    /* bit kb = 1 iff all tokens have FULL in kb */
};

/* Combine 4 indexer heads into IEEE-total_cmp-monotone int32 keys (padded tail = INT32_MIN)
 * and packed upper-16-bit signed int16 keys (64 keys/vec -> 2x faster coarse search!).
 * Simultaneously computes global min/max and counts >0.0 and ==0.0 for instant ReLU exit! */
static __attribute__((noinline)) void dsa_topk_build_keys(
    const uint16_t * idx_s_rt,
    uint32_t v_idx_0,
    const float * proj_tok,
    HVX_Vector * key_out,
    HVX_Vector * khi_out,
    uint32_t n_keys,
    uint32_t n_vec,
    int32_t * out_min,
    int32_t * out_max,
    uint32_t * out_gt0,
    uint32_t * out_eq0)
{
    const float p0 = proj_tok[0] * DSA_IDX_PROJ_MULT;
    const float p1 = proj_tok[1] * DSA_IDX_PROJ_MULT;
    const float p2 = proj_tok[2] * DSA_IDX_PROJ_MULT;
    const float p3 = proj_tok[3] * DSA_IDX_PROJ_MULT;
    const HVX_Vector vp0     = hvx_vec_splat_f32(p0);
    const HVX_Vector vp1     = hvx_vec_splat_f32(p1);
    const HVX_Vector vp2     = hvx_vec_splat_f32(p2);
    const HVX_Vector vp3     = hvx_vec_splat_f32(p3);
    const HVX_Vector vzero   = Q6_V_vzero();
    const HVX_Vector v_one   = Q6_V_vsplat_R(1);
    const HVX_Vector v_mask  = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector v_7fff  = Q6_V_vsplat_R(0x7fff7fff);
    const HVX_Vector v_min_s = Q6_V_vsplat_R((int32_t)0x80000000u);

    HVX_Vector vmin  = Q6_V_vsplat_R(0x7fffffff);
    HVX_Vector vmax  = v_min_s;
    HVX_Vector c_gt0 = vzero;
    HVX_Vector c_eq0 = vzero;
    HVX_Vector k_prev = v_min_s;

    const uint16_t * p01 = idx_s_rt + (size_t)v_idx_0 * 64u;
    const uint16_t * p23 = p01 + 64u;
    const uint32_t tail_n = n_keys & 31u;

    const uint32_t n_full = tail_n ? (n_vec - 1u) : n_vec;
    const uint32_t n_pair = n_full >> 1;
    uint32_t p_ok = 1u;
    {
        const float pa[4] = { p0, p1, p2, p3 };
        for (int i = 0; i < 4; ++i) {
            uint32_t u; memcpy(&u, &pa[i], 4);
            uint32_t e = u & 0x7f800000u;
            if (e == 0x7f800000u || (e == 0u && (u & 0x7fffffffu) != 0u)) { p_ok = 0u; break; }
        }
    }
    uint32_t pi0 = 0u;
    if (p_ok && n_pair >= 2u) {
        const HVX_Vector qp0 = Q6_Vqf32_vadd_VsfVsf(vp0, vzero);
        const HVX_Vector qp1 = Q6_Vqf32_vadd_VsfVsf(vp1, vzero);
        const HVX_Vector qp2 = Q6_Vqf32_vadd_VsfVsf(vp2, vzero);
        const HVX_Vector qp3 = Q6_Vqf32_vadd_VsfVsf(vp3, vzero);
        const HVX_Vector v_1hf = Q6_Vh_vsplat_R(0x3c00);
        register HVX_Vector r_min_s asm("v0")  = v_min_s;
        register HVX_Vector r_one   asm("v1")  = v_one;
        register HVX_Vector r_mask  asm("v2")  = v_mask;
        register HVX_Vector r_7fff  asm("v3")  = v_7fff;
        register HVX_Vector r_qp0   asm("v4")  = qp0;
        register HVX_Vector r_qp1   asm("v5")  = qp1;
        register HVX_Vector r_zero  asm("v6")  = vzero;
        register HVX_Vector r_qp2   asm("v7")  = qp2;
        register HVX_Vector r_qp3   asm("v8")  = qp3;
        register HVX_Vector r_vmin  asm("v9")  = vmin;
        register HVX_Vector r_vmax  asm("v10") = vmax;
        register HVX_Vector r_ceq0  asm("v11") = c_eq0;
        register HVX_Vector r_cgt0  asm("v12") = c_gt0;
        register HVX_Vector r_1hf   asm("v13") = v_1hf;
        const uint8_t *rp = (const uint8_t *)p01;
        uint8_t *rk = (uint8_t *)key_out;
        uint8_t *rh = (uint8_t *)khi_out;
        const uint32_t sh31 = 31u;
        const uint32_t stride_2k = 2048u;
        const uint32_t cnt = n_pair - 1u;
        asm volatile(
            "{ v16 = vmem(%[rp]+#0) }\n\t"
            "{ v17 = vmem(%[rp]+#1); %[rp] = add(%[rp], %[s2k]) }\n\t"
            "{ v18 = vmem(%[rp]+#0); v16.hf = vmax(v16.hf, v6.hf) }\n\t"
            "{ v19 = vmem(%[rp]+#1); v17.hf = vmax(v17.hf, v6.hf); %[rp] = add(%[rp], %[s2k]) }\n\t"
            "{ v21:20.qf32 = vmpy(v16.hf, v13.hf); v18.hf = vmax(v18.hf, v6.hf) }\n\t"
            "{ v23:22.qf32 = vmpy(v17.hf, v13.hf); v19.hf = vmax(v19.hf, v6.hf) }\n\t"
            "{ v25:24.qf32 = vmpy(v18.hf, v13.hf) }\n\t"
            "{ v27:26.qf32 = vmpy(v19.hf, v13.hf); loop0(1f, %[cnt]) }\n\t"
            ".p2align 4\n\t"
            "1:\n\t"
            "{ v28.qf32 = vmpy(v20.qf32, v4.qf32); v14 = vor(v16, v17); v16 = vmem(%[rp]+#0) }\n\t"
            "{ v29.qf32 = vmpy(v24.qf32, v4.qf32); v15 = vor(v18, v19); v17 = vmem(%[rp]+#1) }\n\t"
            "{ v30.qf32 = vmpy(v21.qf32, v5.qf32); v14 = vand(v14, v3); %[rp] = add(%[rp], %[s2k]) }\n\t"
            "{ v31.qf32 = vmpy(v25.qf32, v5.qf32); v15 = vand(v15, v3); v18 = vmem(%[rp]+#0) }\n\t"
            "{ v20.qf32 = vmpy(v22.qf32, v7.qf32); v28.qf32 = vadd(v28.qf32, v30.qf32); v19 = vmem(%[rp]+#1) }\n\t"
            "{ v24.qf32 = vmpy(v26.qf32, v7.qf32); v29.qf32 = vadd(v29.qf32, v31.qf32); %[rp] = add(%[rp], %[s2k]) }\n\t"
            "{ v22.qf32 = vmpy(v23.qf32, v8.qf32); q0 = vcmp.eq(v14.w, v6.w); v16.hf = vmax(v16.hf, v6.hf) }\n\t"
            "{ v26.qf32 = vmpy(v27.qf32, v8.qf32); q1 = vcmp.eq(v15.w, v6.w); v17.hf = vmax(v17.hf, v6.hf) }\n\t"
            "{ v28.qf32 = vadd(v28.qf32, v20.qf32); v18.hf = vmax(v18.hf, v6.hf) }\n\t"
            "{ v29.qf32 = vadd(v29.qf32, v24.qf32); v19.hf = vmax(v19.hf, v6.hf) }\n\t"
            "{ v28.qf32 = vadd(v28.qf32, v22.qf32); v21:20.qf32 = vmpy(v16.hf, v13.hf) }\n\t"
            "{ v29.qf32 = vadd(v29.qf32, v26.qf32); v23:22.qf32 = vmpy(v17.hf, v13.hf) }\n\t"
            "{ v28.sf = v28.qf32; v25:24.qf32 = vmpy(v18.hf, v13.hf) }\n\t"
            "{ v29.sf = v29.qf32; v27:26.qf32 = vmpy(v19.hf, v13.hf) }\n\t"
            "{ v28 = vmux(q0, v6, v28); v29 = vmux(q1, v6, v29) }\n\t"
            "{ q2 = vcmp.eq(v28.w, v0.w); q3 = vcmp.eq(v29.w, v0.w) }\n\t"
            "{ v28 = vmux(q2, v6, v28); v29 = vmux(q3, v6, v29) }\n\t"
            "{ v14.w = vasr(v28.w, %[sh31]) }\n\t"
            "{ v15.w = vasr(v29.w, %[sh31]); v14 = vand(v14, v2) }\n\t"
            "{ v15 = vand(v15, v2); v14 = vxor(v28, v14); vmem(%[rk]++#1) = v14.new }\n\t"
            "{ v15 = vxor(v29, v15); q0 = vcmp.gt(v14.w, v6.w); q1 = vcmp.eq(v14.w, v6.w); vmem(%[rk]++#1) = v15.new }\n\t"
            "{ v28 = vand(q0, v1); q2 = vcmp.gt(v15.w, v6.w); q3 = vcmp.eq(v15.w, v6.w); v9.w = vmin(v9.w, v14.w) }\n\t"
            "{ v12.w = vadd(v12.w, v28.w); v28 = vand(q1, v1); v29 = vand(q2, v1); v10.w = vmax(v10.w, v14.w) }\n\t"
            "{ v11.w = vadd(v11.w, v28.w); v30 = vand(q3, v1); v9.w = vmin(v9.w, v15.w); v28.h = vshuffo(v15.h, v14.h) }\n\t"
            "{ v12.w = vadd(v12.w, v29.w); v11.w = vadd(v11.w, v30.w); v10.w = vmax(v10.w, v15.w); vmem(%[rh]++#1) = v28 } :endloop0\n\t"
            /* Peeled final pair (ZERO past-end reads!) */
            "{ v28.qf32 = vmpy(v20.qf32, v4.qf32); v14 = vor(v16, v17) }\n\t"
            "{ v29.qf32 = vmpy(v21.qf32, v5.qf32); v15 = vor(v18, v19) }\n\t"
            "{ v30.qf32 = vmpy(v22.qf32, v7.qf32); v14 = vand(v14, v3); v28.qf32 = vadd(v28.qf32, v29.qf32) }\n\t"
            "{ v31.qf32 = vmpy(v23.qf32, v8.qf32); v15 = vand(v15, v3) }\n\t"
            "{ v28.qf32 = vadd(v28.qf32, v30.qf32) }\n\t"
            "{ v29.qf32 = vmpy(v24.qf32, v4.qf32); q0 = vcmp.eq(v14.w, v6.w); v28.qf32 = vadd(v28.qf32, v31.qf32) }\n\t"
            "{ v30.qf32 = vmpy(v25.qf32, v5.qf32); q1 = vcmp.eq(v15.w, v6.w); v28.sf = v28.qf32 }\n\t"
            "{ v31.qf32 = vmpy(v26.qf32, v7.qf32); v29.qf32 = vadd(v29.qf32, v30.qf32) }\n\t"
            "{ v24.qf32 = vmpy(v27.qf32, v8.qf32); v28 = vmux(q0, v6, v28) }\n\t"
            "{ v29.qf32 = vadd(v29.qf32, v31.qf32); q2 = vcmp.eq(v28.w, v0.w) }\n\t"
            "{ v29.qf32 = vadd(v29.qf32, v24.qf32); v28 = vmux(q2, v6, v28) }\n\t"
            "{ v29.sf = v29.qf32 }\n\t"
            "{ v29 = vmux(q1, v6, v29); v14.w = vasr(v28.w, %[sh31]) }\n\t"
            "{ q3 = vcmp.eq(v29.w, v0.w); v14 = vand(v14, v2) }\n\t"
            "{ v29 = vmux(q3, v6, v29); v14 = vxor(v28, v14); vmem(%[rk]++#1) = v14.new }\n\t"
            "{ v15.w = vasr(v29.w, %[sh31]) }\n\t"
            "{ q0 = vcmp.gt(v14.w, v6.w); q1 = vcmp.eq(v14.w, v6.w); v15 = vand(v15, v2); v9.w = vmin(v9.w, v14.w) }\n\t"
            "{ v28 = vand(q0, v1); v15 = vxor(v29, v15); v10.w = vmax(v10.w, v14.w); vmem(%[rk]++#1) = v15.new }\n\t"
            "{ v12.w = vadd(v12.w, v28.w); v28 = vand(q1, v1); q2 = vcmp.gt(v15.w, v6.w); q3 = vcmp.eq(v15.w, v6.w) }\n\t"
            "{ v11.w = vadd(v11.w, v28.w); v29 = vand(q2, v1); v30 = vand(q3, v1); v9.w = vmin(v9.w, v15.w) }\n\t"
            "{ v12.w = vadd(v12.w, v29.w); v11.w = vadd(v11.w, v30.w); v10.w = vmax(v10.w, v15.w); v28.h = vshuffo(v15.h, v14.h) }\n\t"
            "{ vmem(%[rh]++#1) = v28 }\n\t"
            : [rp]"+r"(rp), [rk]"+r"(rk), [rh]"+r"(rh),
              "+v"(r_vmin), "+v"(r_vmax), "+v"(r_ceq0), "+v"(r_cgt0)
            : [cnt]"r"(cnt), [s2k]"r"(stride_2k), [sh31]"r"(sh31),
              "v"(r_min_s), "v"(r_one), "v"(r_mask), "v"(r_7fff),
              "v"(r_qp0), "v"(r_qp1), "v"(r_zero), "v"(r_qp2), "v"(r_qp3), "v"(r_1hf)
            : "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22",
              "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31",
              "q0", "q1", "q2", "q3", "lc0", "sa0", "memory"
        );
        vmin = r_vmin; vmax = r_vmax; c_eq0 = r_ceq0; c_gt0 = r_cgt0;
        p01 += (size_t)n_pair * 2u * OXN_TILE_ELMS;
        p23 += (size_t)n_pair * 2u * OXN_TILE_ELMS;
        pi0 = n_pair;
    }
    #pragma clang loop unroll(disable)
    for (uint32_t pi = pi0; pi < n_pair; ++pi) {
        const HVX_Vector h01a = Q6_Vhf_vmax_VhfVhf(hvx_vmem(p01), vzero);
        const HVX_Vector h23a = Q6_Vhf_vmax_VhfVhf(hvx_vmem(p23), vzero);
        const HVX_Vector h01b = Q6_Vhf_vmax_VhfVhf(hvx_vmem(p01 + OXN_TILE_ELMS), vzero);
        const HVX_Vector h23b = Q6_Vhf_vmax_VhfVhf(hvx_vmem(p23 + OXN_TILE_ELMS), vzero);
        p01 += 2u * OXN_TILE_ELMS;
        p23 += 2u * OXN_TILE_ELMS;

        const HVX_VectorPair d01a = hvx_vec_f16_to_f32_shuff(h01a);
        const HVX_VectorPair d23a = hvx_vec_f16_to_f32_shuff(h23a);
        const HVX_VectorPair d01b = hvx_vec_f16_to_f32_shuff(h01b);
        const HVX_VectorPair d23b = hvx_vec_f16_to_f32_shuff(h23b);

        HVX_Vector acca = Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(d01a), vp0);
        HVX_Vector accb = Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(d01b), vp0);
        acca = Q6_Vqf32_vadd_Vqf32Vqf32(acca, Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(d01a), vp1));
        accb = Q6_Vqf32_vadd_Vqf32Vqf32(accb, Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(d01b), vp1));
        acca = Q6_Vqf32_vadd_Vqf32Vqf32(acca, Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(d23a), vp2));
        accb = Q6_Vqf32_vadd_Vqf32Vqf32(accb, Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(d23b), vp2));
        acca = Q6_Vqf32_vadd_Vqf32Vqf32(acca, Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(d23a), vp3));
        accb = Q6_Vqf32_vadd_Vqf32Vqf32(accb, Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(d23b), vp3));
        HVX_Vector sa = Q6_Vsf_equals_Vqf32(acca);
        HVX_Vector sb = Q6_Vsf_equals_Vqf32(accb);
        /* Hexagon v73 Vsf=Vqf32 maps exact zero to 0x00000002 (breaks c_eq0/ReLU exit).
         * Force exact +0.0f whenever all four ReLU'd indexer heads are zero (incl. -0.0h). */
        const HVX_Vector h_nza = Q6_V_vand_VV(Q6_V_vor_VV(h01a, h23a), v_7fff);
        const HVX_Vector h_nzb = Q6_V_vand_VV(Q6_V_vor_VV(h01b, h23b), v_7fff);
        sa = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(h_nza, vzero), vzero, sa);
        sb = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(h_nzb, vzero), vzero, sb);
        sa = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(sa, v_min_s), vzero, sa);
        sb = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(sb, v_min_s), vzero, sb);
        const HVX_Vector ka = Q6_V_vxor_VV(sa, Q6_V_vand_VV(Q6_Vw_vasr_VwR(sa, 31), v_mask));
        const HVX_Vector kb = Q6_V_vxor_VV(sb, Q6_V_vand_VV(Q6_Vw_vasr_VwR(sb, 31), v_mask));

        key_out[2u * pi + 0u] = ka;
        key_out[2u * pi + 1u] = kb;
        khi_out[pi] = Q6_Vh_vshuffo_VhVh(kb, ka);
        vmin  = Q6_Vw_vmin_VwVw(vmin, Q6_Vw_vmin_VwVw(ka, kb));
        vmax  = Q6_Vw_vmax_VwVw(vmax, Q6_Vw_vmax_VwVw(ka, kb));
        c_gt0 = Q6_Vw_vadd_VwVw(c_gt0, Q6_V_vand_QV(Q6_Q_vcmp_gt_VwVw(ka, vzero), v_one));
        c_gt0 = Q6_Vw_vadd_VwVw(c_gt0, Q6_V_vand_QV(Q6_Q_vcmp_gt_VwVw(kb, vzero), v_one));
        c_eq0 = Q6_Vw_vadd_VwVw(c_eq0, Q6_V_vand_QV(Q6_Q_vcmp_eq_VwVw(ka, vzero), v_one));
        c_eq0 = Q6_Vw_vadd_VwVw(c_eq0, Q6_V_vand_QV(Q6_Q_vcmp_eq_VwVw(kb, vzero), v_one));
    }
    for (uint32_t vi = n_pair * 2u; vi < n_vec; ++vi) {
        HVX_Vector h01 = Q6_Vhf_vmax_VhfVhf(hvx_vmem(p01), vzero);
        HVX_Vector h23 = Q6_Vhf_vmax_VhfVhf(hvx_vmem(p23), vzero);
        p01 += OXN_TILE_ELMS;
        p23 += OXN_TILE_ELMS;
        HVX_VectorPair d01 = hvx_vec_f16_to_f32_shuff(h01);
        HVX_VectorPair d23 = hvx_vec_f16_to_f32_shuff(h23);
        HVX_Vector acc = Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(d01), vp0);
        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(d01), vp1));
        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(d23), vp2));
        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(d23), vp3));
        HVX_Vector s = Q6_Vsf_equals_Vqf32(acc);
        const HVX_Vector h_nz = Q6_V_vand_VV(Q6_V_vor_VV(h01, h23), v_7fff);
        s = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(h_nz, vzero), vzero, s);
        s = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(s, v_min_s), vzero, s);
        HVX_Vector k = Q6_V_vxor_VV(s, Q6_V_vand_VV(Q6_Vw_vasr_VwR(s, 31), v_mask));
        if (tail_n && vi + 1u == n_vec) {
            HVX_VectorPred q_val = Q6_Q_vsetq_R(tail_n * 4u);
            k = Q6_V_vmux_QVV(q_val, k, v_min_s);
            key_out[vi] = k;
            vmin  = Q6_Vw_vmin_VwVw(vmin, Q6_V_vmux_QVV(q_val, k, Q6_V_vsplat_R(0x7fffffff)));
            vmax  = Q6_Vw_vmax_VwVw(vmax, k);
            c_gt0 = Q6_Vw_vadd_VwVw(c_gt0, Q6_V_vand_QV(Q6_Q_and_QQ(q_val, Q6_Q_vcmp_gt_VwVw(k, vzero)), v_one));
            c_eq0 = Q6_Vw_vadd_VwVw(c_eq0, Q6_V_vand_QV(Q6_Q_and_QQ(q_val, Q6_Q_vcmp_eq_VwVw(k, vzero)), v_one));
        } else {
            key_out[vi] = k;
            vmin  = Q6_Vw_vmin_VwVw(vmin, k);
            vmax  = Q6_Vw_vmax_VwVw(vmax, k);
            c_gt0 = Q6_Vw_vadd_VwVw(c_gt0, Q6_V_vand_QV(Q6_Q_vcmp_gt_VwVw(k, vzero), v_one));
            c_eq0 = Q6_Vw_vadd_VwVw(c_eq0, Q6_V_vand_QV(Q6_Q_vcmp_eq_VwVw(k, vzero), v_one));
        }
        if ((vi & 1u) == 0u) {
            k_prev = k;
        } else {
            khi_out[vi >> 1] = Q6_Vh_vshuffo_VhVh(k, k_prev);
        }
    }
    if (n_vec & 1u) {
        khi_out[n_vec >> 1] = Q6_Vh_vshuffo_VhVh(v_min_s, k_prev);
    }
    *out_min = (int32_t)Q6_R_vextract_VR(dsa_hmin_i32(vmin), 0);
    *out_max = (int32_t)Q6_R_vextract_VR(dsa_hmax_i32(vmax), 0);
    *out_gt0 = dsa_hsum_i32(c_gt0);
    *out_eq0 = dsa_hsum_i32(c_eq0);
}

/* Coarse 64-keys/vec exact 4-way threshold search over upper 16 bits (signed int16 in u16 space).
 * Returns unique thr_hi_u with count(kh > thr_hi) == n_gt_hi < top_k <= count(kh >= thr_hi). */
static __attribute__((noinline)) void dsa_topk_search_hi16(
    const HVX_Vector * khi_buf,
    uint32_t n_hi,
    uint32_t top_k,
    uint32_t lo_u,
    uint32_t hi_u,
    uint32_t n_gt_hi,
    uint32_t * out_thr_hi_u,
    uint32_t * out_ngt)
{
    const HVX_Vector vzero = Q6_V_vzero();
    const HVX_Vector v_one = Q6_Vh_vsplat_R(1);

    while (lo_u < hi_u) {
        const uint32_t span = hi_u - lo_u;
        const uint32_t q    = span >> 2;
        uint32_t t1, t2, t3;
        if (q == 0u) {
            t1 = lo_u + 1u;
            t2 = (span >= 2u) ? (lo_u + 2u) : hi_u;
            t3 = hi_u;
        } else {
            t1 = lo_u + q;
            t2 = t1 + q;
            t3 = t2 + q;
        }
        const HVX_Vector vp1 = Q6_Vh_vsplat_R((int32_t)(int16_t)((t1 - 1u) ^ 0x8000u));
        const HVX_Vector vp2 = Q6_Vh_vsplat_R((int32_t)(int16_t)((t2 - 1u) ^ 0x8000u));
        const HVX_Vector vp3 = Q6_Vh_vsplat_R((int32_t)(int16_t)((t3 - 1u) ^ 0x8000u));
        HVX_Vector vc1 = vzero, vc2 = vzero, vc3 = vzero;
        uint32_t vi = 0u;
        const uint32_t n_pair = n_hi >> 1;
        if (n_pair >= 4u && (n_pair & 1u) == 0u) {
            /* Wave E56 (A5): 2x-unrolled 10-pkt / 4-vec (5.0 pkts/pair, zero move ops,
             * peeled last pair + memory clobber per PR #460 P2). */
            const uint8_t *kp = (const uint8_t *)khi_buf;
            uint32_t cnt = (n_pair >> 1) - 1u;
            HVX_Vector k0, k1, vc3b = vzero;
            asm volatile(
                "{ %1 = vmem(%0++#1) }\n"
                "{ %2 = vmem(%0++#1)\n"
                "  loop0(1f, %7) }\n"
                ".p2align 4\n"
                "1:\n"
                "{ q0 = vcmp.gt(%1.h, %8.h)\n"
                "  q1 = vcmp.gt(%1.h, %9.h)\n"
                "  q2 = vcmp.gt(%1.h, %10.h)\n"
                "  v10 = vmem(%0++#1) }\n"
                "{ q3 = vcmp.gt(%2.h, %8.h)\n"
                "  v12 = vand(q0, %11)\n"
                "  v13 = vand(q1, %11)\n"
                "  v11 = vmem(%0++#1) }\n"
                "{ q0 = vcmp.gt(%2.h, %9.h)\n"
                "  q1 = vcmp.gt(%2.h, %10.h)\n"
                "  v14 = vand(q2, %11)\n"
                "  v15 = vand(q3, %11) }\n"
                "{ %3.h = vadd(%3.h, v12.h)\n"
                "  %4.h = vadd(%4.h, v13.h)\n"
                "  v12 = vand(q0, %11)\n"
                "  v13 = vand(q1, %11) }\n"
                "{ %5.h = vadd(%5.h, v14.h)\n"
                "  %3.h = vadd(%3.h, v15.h)\n"
                "  q0 = vcmp.gt(v10.h, %8.h)\n"
                "  q1 = vcmp.gt(v10.h, %9.h) }\n"
                "{ %4.h = vadd(%4.h, v12.h)\n"
                "  %5.h = vadd(%5.h, v13.h)\n"
                "  q2 = vcmp.gt(v10.h, %10.h)\n"
                "  %1 = vmem(%0++#1) }\n"
                "{ q3 = vcmp.gt(v11.h, %8.h)\n"
                "  v12 = vand(q0, %11)\n"
                "  v13 = vand(q1, %11)\n"
                "  %2 = vmem(%0++#1) }\n"
                "{ q0 = vcmp.gt(v11.h, %9.h)\n"
                "  q1 = vcmp.gt(v11.h, %10.h)\n"
                "  v14 = vand(q2, %11)\n"
                "  v15 = vand(q3, %11) }\n"
                "{ %3.h = vadd(%3.h, v12.h)\n"
                "  %4.h = vadd(%4.h, v13.h)\n"
                "  v12 = vand(q0, %11)\n"
                "  v13 = vand(q1, %11) }\n"
                "{ %5.h = vadd(%5.h, v14.h)\n"
                "  %3.h = vadd(%3.h, v15.h)\n"
                "  %4.h = vadd(%4.h, v12.h)\n"
                "  %6.h = vadd(%6.h, v13.h) } :endloop0\n"
                "{ q0 = vcmp.gt(%1.h, %8.h)\n"
                "  q1 = vcmp.gt(%1.h, %9.h)\n"
                "  q2 = vcmp.gt(%1.h, %10.h)\n"
                "  v10 = vmem(%0++#1) }\n"
                "{ q3 = vcmp.gt(%2.h, %8.h)\n"
                "  v12 = vand(q0, %11)\n"
                "  v13 = vand(q1, %11)\n"
                "  v11 = vmem(%0++#1) }\n"
                "{ q0 = vcmp.gt(%2.h, %9.h)\n"
                "  q1 = vcmp.gt(%2.h, %10.h)\n"
                "  v14 = vand(q2, %11)\n"
                "  v15 = vand(q3, %11) }\n"
                "{ %3.h = vadd(%3.h, v12.h)\n"
                "  %4.h = vadd(%4.h, v13.h)\n"
                "  v12 = vand(q0, %11)\n"
                "  v13 = vand(q1, %11) }\n"
                "{ %5.h = vadd(%5.h, v14.h)\n"
                "  %3.h = vadd(%3.h, v15.h)\n"
                "  %1 = v10\n"
                "  %2 = v11 }\n"
                "{ %4.h = vadd(%4.h, v12.h)\n"
                "  %5.h = vadd(%5.h, v13.h) }\n"
                : "+r"(kp), "=&v"(k0), "=&v"(k1), "+v"(vc1), "+v"(vc2), "+v"(vc3), "+v"(vc3b)
                : "r"(cnt), "v"(vp1), "v"(vp2), "v"(vp3), "v"(v_one)
                : "v10", "v11", "v12", "v13", "v14", "v15",
                  "q0", "q1", "q2", "q3", "lc0", "sa0", "memory");
            vc3 = Q6_Vh_vadd_VhVh(vc3, vc3b);
            vc1 = Q6_Vh_vadd_VhVh(vc1, Q6_V_vand_QV(Q6_Q_vcmp_gt_VhVh(k0, vp1), v_one));
            vc2 = Q6_Vh_vadd_VhVh(vc2, Q6_V_vand_QV(Q6_Q_vcmp_gt_VhVh(k0, vp2), v_one));
            vc3 = Q6_Vh_vadd_VhVh(vc3, Q6_V_vand_QV(Q6_Q_vcmp_gt_VhVh(k0, vp3), v_one));
            vc1 = Q6_Vh_vadd_VhVh(vc1, Q6_V_vand_QV(Q6_Q_vcmp_gt_VhVh(k1, vp1), v_one));
            vc2 = Q6_Vh_vadd_VhVh(vc2, Q6_V_vand_QV(Q6_Q_vcmp_gt_VhVh(k1, vp2), v_one));
            vc3 = Q6_Vh_vadd_VhVh(vc3, Q6_V_vand_QV(Q6_Q_vcmp_gt_VhVh(k1, vp3), v_one));
            vi = n_pair * 2u;
        } else if (n_pair > 1u) {
            /* Wave E48 (Strike 2B): 6-packet software-pipelined pair loop (+ memory clobber). */
            const uint8_t *kp = (const uint8_t *)khi_buf;
            uint32_t cnt = n_pair - 1u;
            HVX_Vector k0, k1;
            asm volatile(
                "{ %1 = vmem(%0++#1) }\n"
                "{ %2 = vmem(%0++#1)\n"
                "  loop0(1f, %6) }\n"
                ".p2align 4\n"
                "1:\n"
                "{ q0 = vcmp.gt(%1.h, %7.h)\n"
                "  q1 = vcmp.gt(%1.h, %8.h)\n"
                "  q2 = vcmp.gt(%1.h, %9.h)\n"
                "  v10 = vmem(%0++#1) }\n"
                "{ q3 = vcmp.gt(%2.h, %7.h)\n"
                "  v12 = vand(q0, %10)\n"
                "  v13 = vand(q1, %10)\n"
                "  v11 = vmem(%0++#1) }\n"
                "{ q0 = vcmp.gt(%2.h, %8.h)\n"
                "  q1 = vcmp.gt(%2.h, %9.h)\n"
                "  v14 = vand(q2, %10)\n"
                "  v15 = vand(q3, %10) }\n"
                "{ %3.h = vadd(%3.h, v12.h)\n"
                "  %4.h = vadd(%4.h, v13.h)\n"
                "  v12 = vand(q0, %10)\n"
                "  v13 = vand(q1, %10) }\n"
                "{ %5.h = vadd(%5.h, v14.h)\n"
                "  %3.h = vadd(%3.h, v15.h)\n"
                "  %1 = v10\n"
                "  %2 = v11 }\n"
                "{ %4.h = vadd(%4.h, v12.h)\n"
                "  %5.h = vadd(%5.h, v13.h) } :endloop0\n"
                : "+r"(kp), "=&v"(k0), "=&v"(k1), "+v"(vc1), "+v"(vc2), "+v"(vc3)
                : "r"(cnt), "v"(vp1), "v"(vp2), "v"(vp3), "v"(v_one)
                : "v10", "v11", "v12", "v13", "v14", "v15",
                  "q0", "q1", "q2", "q3", "lc0", "sa0", "memory");
            vc1 = Q6_Vh_vadd_VhVh(vc1, Q6_V_vand_QV(Q6_Q_vcmp_gt_VhVh(k0, vp1), v_one));
            vc2 = Q6_Vh_vadd_VhVh(vc2, Q6_V_vand_QV(Q6_Q_vcmp_gt_VhVh(k0, vp2), v_one));
            vc3 = Q6_Vh_vadd_VhVh(vc3, Q6_V_vand_QV(Q6_Q_vcmp_gt_VhVh(k0, vp3), v_one));
            vc1 = Q6_Vh_vadd_VhVh(vc1, Q6_V_vand_QV(Q6_Q_vcmp_gt_VhVh(k1, vp1), v_one));
            vc2 = Q6_Vh_vadd_VhVh(vc2, Q6_V_vand_QV(Q6_Q_vcmp_gt_VhVh(k1, vp2), v_one));
            vc3 = Q6_Vh_vadd_VhVh(vc3, Q6_V_vand_QV(Q6_Q_vcmp_gt_VhVh(k1, vp3), v_one));
            vi = n_pair * 2u;
        } else {
            for (; vi + 1u < n_hi; vi += 2u) {
                const HVX_Vector k0 = khi_buf[vi];
                const HVX_Vector k1 = khi_buf[vi + 1u];
                vc1 = Q6_Vh_vadd_VhVh(vc1, Q6_V_vand_QV(Q6_Q_vcmp_gt_VhVh(k0, vp1), v_one));
                vc2 = Q6_Vh_vadd_VhVh(vc2, Q6_V_vand_QV(Q6_Q_vcmp_gt_VhVh(k0, vp2), v_one));
                vc3 = Q6_Vh_vadd_VhVh(vc3, Q6_V_vand_QV(Q6_Q_vcmp_gt_VhVh(k0, vp3), v_one));
                vc1 = Q6_Vh_vadd_VhVh(vc1, Q6_V_vand_QV(Q6_Q_vcmp_gt_VhVh(k1, vp1), v_one));
                vc2 = Q6_Vh_vadd_VhVh(vc2, Q6_V_vand_QV(Q6_Q_vcmp_gt_VhVh(k1, vp2), v_one));
                vc3 = Q6_Vh_vadd_VhVh(vc3, Q6_V_vand_QV(Q6_Q_vcmp_gt_VhVh(k1, vp3), v_one));
            }
        }
        if (vi < n_hi) {
            const HVX_Vector k0 = khi_buf[vi];
            vc1 = Q6_Vh_vadd_VhVh(vc1, Q6_V_vand_QV(Q6_Q_vcmp_gt_VhVh(k0, vp1), v_one));
            vc2 = Q6_Vh_vadd_VhVh(vc2, Q6_V_vand_QV(Q6_Q_vcmp_gt_VhVh(k0, vp2), v_one));
            vc3 = Q6_Vh_vadd_VhVh(vc3, Q6_V_vand_QV(Q6_Q_vcmp_gt_VhVh(k0, vp3), v_one));
        }
        const uint32_t c1 = dsa_hsum_u16_64(vc1);
        const uint32_t c2 = dsa_hsum_u16_64(vc2);
        const uint32_t c3 = dsa_hsum_u16_64(vc3);
        if (c3 >= top_k)      { lo_u = t3; }
        else if (c2 >= top_k) { lo_u = t2; hi_u = t3 - 1u; n_gt_hi = c3; }
        else if (c1 >= top_k) { lo_u = t1; hi_u = t2 - 1u; n_gt_hi = c2; }
        else                  { hi_u = t1 - 1u; n_gt_hi = c1; }
    }
    *out_thr_hi_u = lo_u;
    *out_ngt      = n_gt_hi;
}

/* Forward declaration for bucket overflow fallback. */
static __attribute__((noinline)) void dsa_topk_search_exact(
    const HVX_Vector * key_buf, uint32_t n_vec, uint32_t top_k,
    uint32_t lo_u, uint32_t hi_u, uint32_t n_gt_hi,
    int32_t * out_thr_k, uint32_t * out_ngt);

/* Resolve exact 32-bit threshold within the winning 16-bit upper bucket [lo_u, lo_u | 0xffff].
 * Tracks bucket min/max and matching-chunk bitmask in Pass 1 while packing lo16 keys into
 * eq_buf[2*qi + {0,1}] (64 vecs, aliases khi_buf). Exits in 1 pass when min_b == max_b;
 * otherwise runs pure HVX 8-way lo16 select ONLY over hit 128-key chunks (0 scalar VTCM reads,
 * 0 cands[128] stack array, 0 spills). */
static __attribute__((noinline)) void dsa_topk_resolve_bucket(
    const HVX_Vector * key_buf,
    HVX_Vector * eq_buf,
    uint32_t n_keys,
    uint32_t n_vec,
    uint32_t top_k,
    uint32_t thr_hi_u,
    uint32_t n_gt_hi,
    int32_t * out_thr_k,
    uint32_t * out_ngt)
{
    const uint32_t lo_u = thr_hi_u << 16;
    const uint32_t hi_u = lo_u | 0xffffu;
    const HVX_Vector v_mask_hi = Q6_V_vsplat_R((int32_t)0xffff0000u);
    const HVX_Vector v_tgt_hi  = Q6_V_vsplat_R((int32_t)((thr_hi_u ^ 0x8000u) << 16));
    const HVX_Vector v_s8000   = Q6_Vh_vsplat_R((int32_t)0x8000);
    const HVX_Vector vzero     = Q6_V_vzero();
    const HVX_Vector v_imax    = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector v_imin    = Q6_V_vsplat_R((int32_t)0x80000000u);
    const uint32_t n_quad      = (n_vec + 3u) >> 2;
    const uint32_t tail_n      = n_keys & 31u;
    const HVX_VectorPred q_tail = tail_n ? Q6_Q_vsetq_R(tail_n * 4u) : Q6_Q_vcmp_eq_VwVw(vzero, vzero);

    HVX_Vector v_hit_qi = vzero;
    HVX_Vector v_min_b  = v_imax;
    HVX_Vector v_max_b  = v_imin;
    const uint32_t n_full_q = (n_vec == n_quad * 4u && tail_n == 0u) ? n_quad : (n_quad ? (n_quad - 1u) : 0u);
    uint32_t qi = 0u;
    #pragma clang loop unroll(disable)
    for (; qi < n_full_q; ++qi) {
        const uint32_t base = qi * 4u;
        const HVX_Vector k0 = key_buf[base + 0u];
        const HVX_Vector k1 = key_buf[base + 1u];
        const HVX_Vector k2 = key_buf[base + 2u];
        const HVX_Vector k3 = key_buf[base + 3u];
        const HVX_VectorPred q0 = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(k0, v_mask_hi), v_tgt_hi);
        const HVX_VectorPred q1 = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(k1, v_mask_hi), v_tgt_hi);
        const HVX_VectorPred q2 = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(k2, v_mask_hi), v_tgt_hi);
        const HVX_VectorPred q3 = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(k3, v_mask_hi), v_tgt_hi);
        const HVX_Vector l0 = Q6_V_vmux_QVV(q0, k0, vzero);
        const HVX_Vector l1 = Q6_V_vmux_QVV(q1, k1, vzero);
        const HVX_Vector l2 = Q6_V_vmux_QVV(q2, k2, vzero);
        const HVX_Vector l3 = Q6_V_vmux_QVV(q3, k3, vzero);
        const HVX_Vector v_bit = Q6_V_vsplat_R((int32_t)(1u << qi));
        v_hit_qi = Q6_V_vor_VV(v_hit_qi, Q6_V_vor_VV(
            Q6_V_vor_VV(Q6_V_vand_QV(q0, v_bit), Q6_V_vand_QV(q1, v_bit)),
            Q6_V_vor_VV(Q6_V_vand_QV(q2, v_bit), Q6_V_vand_QV(q3, v_bit))));
        v_min_b  = Q6_Vw_vmin_VwVw(v_min_b, Q6_V_vmux_QVV(q0, k0, v_imax));
        v_max_b  = Q6_Vw_vmax_VwVw(v_max_b, Q6_V_vmux_QVV(q0, k0, v_imin));
        v_min_b  = Q6_Vw_vmin_VwVw(v_min_b, Q6_V_vmux_QVV(q1, k1, v_imax));
        v_max_b  = Q6_Vw_vmax_VwVw(v_max_b, Q6_V_vmux_QVV(q1, k1, v_imin));
        v_min_b  = Q6_Vw_vmin_VwVw(v_min_b, Q6_V_vmux_QVV(q2, k2, v_imax));
        v_max_b  = Q6_Vw_vmax_VwVw(v_max_b, Q6_V_vmux_QVV(q2, k2, v_imin));
        v_min_b  = Q6_Vw_vmin_VwVw(v_min_b, Q6_V_vmux_QVV(q3, k3, v_imax));
        v_max_b  = Q6_Vw_vmax_VwVw(v_max_b, Q6_V_vmux_QVV(q3, k3, v_imin));
        /* Non-matching keys map to 0x0000 ^ 0x8000 = -32768, never > (t-1)^0x8000 for t >= 1. */
        eq_buf[2u * qi + 0u] = Q6_V_vxor_VV(Q6_Vh_vpacke_VwVw(l1, l0), v_s8000);
        eq_buf[2u * qi + 1u] = Q6_V_vxor_VV(Q6_Vh_vpacke_VwVw(l3, l2), v_s8000);
    }
    if (qi < n_quad) {
        const uint32_t base = qi * 4u;
        const HVX_Vector v_bit = Q6_V_vsplat_R((int32_t)(1u << qi));
        HVX_Vector l0 = vzero, l1 = vzero, l2 = vzero, l3 = vzero, e_any = vzero;
        if (base + 0u < n_vec) {
            const HVX_Vector kv = key_buf[base + 0u];
            HVX_VectorPred qm = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(kv, v_mask_hi), v_tgt_hi);
            if (tail_n && base + 1u == n_vec) qm = Q6_Q_and_QQ(qm, q_tail);
            l0    = Q6_V_vmux_QVV(qm, kv, vzero);
            e_any = Q6_V_vor_VV(e_any, Q6_V_vand_QV(qm, v_bit));
            v_min_b = Q6_Vw_vmin_VwVw(v_min_b, Q6_V_vmux_QVV(qm, kv, v_imax));
            v_max_b = Q6_Vw_vmax_VwVw(v_max_b, Q6_V_vmux_QVV(qm, kv, v_imin));
        }
        if (base + 1u < n_vec) {
            const HVX_Vector kv = key_buf[base + 1u];
            HVX_VectorPred qm = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(kv, v_mask_hi), v_tgt_hi);
            if (tail_n && base + 2u == n_vec) qm = Q6_Q_and_QQ(qm, q_tail);
            l1    = Q6_V_vmux_QVV(qm, kv, vzero);
            e_any = Q6_V_vor_VV(e_any, Q6_V_vand_QV(qm, v_bit));
            v_min_b = Q6_Vw_vmin_VwVw(v_min_b, Q6_V_vmux_QVV(qm, kv, v_imax));
            v_max_b = Q6_Vw_vmax_VwVw(v_max_b, Q6_V_vmux_QVV(qm, kv, v_imin));
        }
        if (base + 2u < n_vec) {
            const HVX_Vector kv = key_buf[base + 2u];
            HVX_VectorPred qm = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(kv, v_mask_hi), v_tgt_hi);
            if (tail_n && base + 3u == n_vec) qm = Q6_Q_and_QQ(qm, q_tail);
            l2    = Q6_V_vmux_QVV(qm, kv, vzero);
            e_any = Q6_V_vor_VV(e_any, Q6_V_vand_QV(qm, v_bit));
            v_min_b = Q6_Vw_vmin_VwVw(v_min_b, Q6_V_vmux_QVV(qm, kv, v_imax));
            v_max_b = Q6_Vw_vmax_VwVw(v_max_b, Q6_V_vmux_QVV(qm, kv, v_imin));
        }
        if (base + 3u < n_vec) {
            const HVX_Vector kv = key_buf[base + 3u];
            HVX_VectorPred qm = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(kv, v_mask_hi), v_tgt_hi);
            if (tail_n && base + 4u == n_vec) qm = Q6_Q_and_QQ(qm, q_tail);
            l3    = Q6_V_vmux_QVV(qm, kv, vzero);
            e_any = Q6_V_vor_VV(e_any, Q6_V_vand_QV(qm, v_bit));
            v_min_b = Q6_Vw_vmin_VwVw(v_min_b, Q6_V_vmux_QVV(qm, kv, v_imax));
            v_max_b = Q6_Vw_vmax_VwVw(v_max_b, Q6_V_vmux_QVV(qm, kv, v_imin));
        }
        v_hit_qi = Q6_V_vor_VV(v_hit_qi, e_any);
        eq_buf[2u * qi + 0u] = Q6_V_vxor_VV(Q6_Vh_vpacke_VwVw(l1, l0), v_s8000);
        eq_buf[2u * qi + 1u] = Q6_V_vxor_VV(Q6_Vh_vpacke_VwVw(l3, l2), v_s8000);
    }

    const int32_t min_b = (int32_t)Q6_R_vextract_VR(dsa_hmin_i32(v_min_b), 0);
    const int32_t max_b = (int32_t)Q6_R_vextract_VR(dsa_hmax_i32(v_max_b), 0);
    if (min_b == max_b) {
        *out_thr_k = min_b;
        *out_ngt   = n_gt_hi;
        return;
    }

    const uint32_t hit_q_orig = dsa_hor_u32(v_hit_qi);
    if (!hit_q_orig) {
        dsa_topk_search_exact(key_buf, n_vec, top_k, lo_u, hi_u, n_gt_hi, out_thr_k, out_ngt);
        return;
    }

    uint32_t lo_l = ((uint32_t)min_b ^ 0x80000000u) & 0xffffu;
    uint32_t hi_l = ((uint32_t)max_b ^ 0x80000000u) & 0xffffu;
    uint32_t gt_l = n_gt_hi;
    const HVX_Vector v_one_h = Q6_Vh_vsplat_R(1);
    while (lo_l < hi_l) {
        const uint32_t span = hi_l - lo_l;
        const uint32_t q    = span >> 2;
        uint32_t t1, t2, t3;
        if (q == 0u) {
            t1 = lo_l + 1u;
            t2 = (span >= 2u) ? (lo_l + 2u) : hi_l;
            t3 = hi_l;
        } else {
            t1 = lo_l + q; t2 = t1 + q; t3 = t2 + q;
        }
        const HVX_Vector vp1 = Q6_Vh_vsplat_R((int32_t)(int16_t)((t1 - 1u) ^ 0x8000u));
        const HVX_Vector vp2 = Q6_Vh_vsplat_R((int32_t)(int16_t)((t2 - 1u) ^ 0x8000u));
        const HVX_Vector vp3 = Q6_Vh_vsplat_R((int32_t)(int16_t)((t3 - 1u) ^ 0x8000u));
        HVX_Vector vc1 = vzero, vc2 = vzero, vc3 = vzero;
        uint32_t hq = hit_q_orig;
        /* Wave E48 (Strike 2C): 8-packet v.cur lo16 select loop (zero past-end reads, 0 spills). */
        const uint8_t *eb = (const uint8_t *)eq_buf;
        uint32_t qi_h, hm, ptr;
        asm volatile(
            "{ %4 = ct0(%3)\n"
            "  %5 = add(%3, #-1)\n"
            "  %6 = %7 }\n"
            "{ %6 += asl(%4, #8)\n"
            "  %3 = and(%3, %5) }\n"
            ".p2align 4\n"
            "2:\n"
            "{ q0 = vcmp.gt(v8.h, %8.h)\n"
            "  v8.cur = vmem(%6+#0)\n"
            "  %4 = ct0(%3)\n"
            "  %5 = add(%3, #-1) }\n"
            "{ q1 = vcmp.gt(v8.h, %9.h)\n"
            "  q2 = vcmp.gt(v8.h, %10.h)\n"
            "  q3 = vcmp.gt(v9.h, %8.h)\n"
            "  v9.cur = vmem(%6+#1) }\n"
            "{ v12 = vand(q0, %11)\n"
            "  v13 = vand(q1, %11)\n"
            "  v14 = vand(q2, %11)\n"
            "  q0 = vcmp.gt(v9.h, %9.h) }\n"
            "{ %0.h = vadd(%0.h, v12.h)\n"
            "  %1.h = vadd(%1.h, v13.h)\n"
            "  v15 = vand(q3, %11)\n"
            "  q1 = vcmp.gt(v9.h, %10.h) }\n"
            "{ %2.h = vadd(%2.h, v14.h)\n"
            "  %0.h = vadd(%0.h, v15.h)\n"
            "  v12 = vand(q0, %11)\n"
            "  v13 = vand(q1, %11) }\n"
            "{ %1.h = vadd(%1.h, v12.h)\n"
            "  %2.h = vadd(%2.h, v13.h)\n"
            "  %6 = %7\n"
            "  p0 = !cmp.eq(%3, #0) }\n"
            "{ %6 += asl(%4, #8)\n"
            "  %3 = and(%3, %5)\n"
            "  if (p0) jump:t 2b }\n"
            : "+v"(vc1), "+v"(vc2), "+v"(vc3), "+r"(hq),
              "=&r"(qi_h), "=&r"(hm), "=&r"(ptr)
            : "r"(eb), "v"(vp1), "v"(vp2), "v"(vp3), "v"(v_one_h)
            : "v8", "v9", "v12", "v13", "v14", "v15", "q0", "q1", "q2", "q3", "p0", "memory");
        const uint32_t c1 = n_gt_hi + dsa_hsum_u16_64(vc1);
        const uint32_t c2 = n_gt_hi + dsa_hsum_u16_64(vc2);
        const uint32_t c3 = n_gt_hi + dsa_hsum_u16_64(vc3);
        if (c3 >= top_k)      { lo_l = t3; }
        else if (c2 >= top_k) { lo_l = t2; hi_l = t3 - 1u; gt_l = c3; }
        else if (c1 >= top_k) { lo_l = t1; hi_l = t2 - 1u; gt_l = c2; }
        else                  { hi_l = t1 - 1u; gt_l = c1; }
    }
    *out_thr_k = (int32_t)((lo_u | lo_l) ^ 0x80000000u);
    *out_ngt   = gt_l;
}

/* Zero-spill exact 4-way threshold search over monotone int32 keys (stored in u32 space [lo_u, hi_u]).
 * Invariant: count(u > hi_u) == n_gt_hi < top_k <= count(u >= lo_u).
 * Guaranteed termination in <= 16 iterations (NO cap bug!). */
static __attribute__((noinline)) void dsa_topk_search_exact(
    const HVX_Vector * key_buf,
    uint32_t n_vec,
    uint32_t top_k,
    uint32_t lo_u,
    uint32_t hi_u,
    uint32_t n_gt_hi,
    int32_t * out_thr_k,
    uint32_t * out_ngt)
{
    const HVX_Vector vzero = Q6_V_vzero();
    const HVX_Vector v_one = Q6_V_vsplat_R(1);

    while (lo_u < hi_u) {
        const uint32_t span = hi_u - lo_u;
        const uint32_t q    = span >> 2;
        uint32_t t1, t2, t3;
        if (q == 0u) {
            t1 = lo_u + 1u;
            t2 = (span >= 2u) ? (lo_u + 2u) : hi_u;
            t3 = hi_u;
        } else {
            t1 = lo_u + q;
            t2 = t1 + q;
            t3 = t2 + q;
        }
        /* t1,t2,t3 >= lo_u + 1 >= 1, so t - 1 never underflows; k > p <=> u >= t. */
        const HVX_Vector vp1 = Q6_V_vsplat_R((int32_t)((t1 - 1u) ^ 0x80000000u));
        const HVX_Vector vp2 = Q6_V_vsplat_R((int32_t)((t2 - 1u) ^ 0x80000000u));
        const HVX_Vector vp3 = Q6_V_vsplat_R((int32_t)((t3 - 1u) ^ 0x80000000u));
        HVX_Vector vc1 = vzero;
        HVX_Vector vc2 = vzero;
        HVX_Vector vc3 = vzero;

        uint32_t vi = 0u;
        #pragma clang loop unroll(disable)
        for (; vi + 1u < n_vec; vi += 2u) {
            HVX_Vector k0 = key_buf[vi];
            HVX_Vector k1 = key_buf[vi + 1u];
            vc1 = Q6_Vw_vadd_VwVw(vc1, Q6_V_vand_QV(Q6_Q_vcmp_gt_VwVw(k0, vp1), v_one));
            vc2 = Q6_Vw_vadd_VwVw(vc2, Q6_V_vand_QV(Q6_Q_vcmp_gt_VwVw(k0, vp2), v_one));
            vc3 = Q6_Vw_vadd_VwVw(vc3, Q6_V_vand_QV(Q6_Q_vcmp_gt_VwVw(k0, vp3), v_one));
            vc1 = Q6_Vw_vadd_VwVw(vc1, Q6_V_vand_QV(Q6_Q_vcmp_gt_VwVw(k1, vp1), v_one));
            vc2 = Q6_Vw_vadd_VwVw(vc2, Q6_V_vand_QV(Q6_Q_vcmp_gt_VwVw(k1, vp2), v_one));
            vc3 = Q6_Vw_vadd_VwVw(vc3, Q6_V_vand_QV(Q6_Q_vcmp_gt_VwVw(k1, vp3), v_one));
        }
        if (vi < n_vec) {
            HVX_Vector k0 = key_buf[vi];
            vc1 = Q6_Vw_vadd_VwVw(vc1, Q6_V_vand_QV(Q6_Q_vcmp_gt_VwVw(k0, vp1), v_one));
            vc2 = Q6_Vw_vadd_VwVw(vc2, Q6_V_vand_QV(Q6_Q_vcmp_gt_VwVw(k0, vp2), v_one));
            vc3 = Q6_Vw_vadd_VwVw(vc3, Q6_V_vand_QV(Q6_Q_vcmp_gt_VwVw(k0, vp3), v_one));
        }

        const uint32_t c1 = dsa_hsum_i32(vc1);
        const uint32_t c2 = dsa_hsum_i32(vc2);
        const uint32_t c3 = dsa_hsum_i32(vc3);

        if (c3 >= top_k) {
            lo_u = t3;
        } else if (c2 >= top_k) {
            lo_u    = t2;
            hi_u    = t3 - 1u;
            n_gt_hi = c3;
        } else if (c1 >= top_k) {
            lo_u    = t1;
            hi_u    = t2 - 1u;
            n_gt_hi = c2;
        } else {
            hi_u    = t1 - 1u;
            n_gt_hi = c1;
        }
    }
    *out_thr_k = (int32_t)(lo_u ^ 0x80000000u);
    *out_ngt   = n_gt_hi;
}

/* Ultra-fast linear 1-byte/key mask emit using vpacke + hit_q (skips all empty chunks!).
 * Inline HVX tail masking (0 memset calls, 0 spills), popcountll+u64 partial tie writes,
 * and fused per-chunk kept/dropped bit tracking (eliminates the 32-vec dst_v re-read loop). */
static __attribute__((noinline)) uint32_t dsa_topk_emit_mask_b(
    const HVX_Vector * key_buf,
    HVX_Vector * eq_buf,
    uint8_t * mask_tok,
    uint8_t * blk_tok,
    uint32_t n_keys,
    uint32_t n_vec,
    uint32_t top_k,
    int32_t thr_k,
    uint32_t n_gt)
{
    const HVX_Vector v_thr  = Q6_V_vsplat_R(thr_k);
    const HVX_Vector v_all1 = Q6_V_vsplat_R(-1);
    const HVX_Vector vzero  = Q6_V_vzero();
    const uint32_t n_quad   = (n_vec + 3u) >> 2; /* 128-key chunks (<= 32) */
    HVX_Vector * dst_v      = (HVX_Vector *)mask_tok;

    const uint32_t n_full_q = (n_vec == n_quad * 4u && (n_keys & 127u) == 0u) ? n_quad : (n_quad ? (n_quad - 1u) : 0u);
    HVX_Vector v_eq_qi = vzero;
    HVX_Vector v_act_q = vzero;
    HVX_Vector v_drp_q = vzero;
    uint32_t qi_e = 0u;
    if (n_full_q > 0u) {
        /* Wave E56 (A6): 14-pkt/quad 0-spill asm mask emit (down from 27 pkts/quad, zero Q spills!). */
        const uint8_t *kp = (const uint8_t *)key_buf;
        uint8_t *dp = (uint8_t *)dst_v;
        uint8_t *ep = (uint8_t *)eq_buf;
        uint32_t bit = 1u;
        register HVX_Vector r_zero asm("v0") = vzero;
        register HVX_Vector r_all1 asm("v1") = v_all1;
        register HVX_Vector r_thr  asm("v2") = v_thr;
        register HVX_Vector r_eqqi asm("v3") = v_eq_qi;
        register HVX_Vector r_actq asm("v4") = v_act_q;
        register HVX_Vector r_drpq asm("v5") = v_drp_q;
        asm volatile(
            "loop0(1f, %[cnt])\n\t"
            ".p2align 4\n\t"
            "1:\n\t"
            "{ v6 = vmem(%[kp]++#1); v7 = vsplat(%[bit]); %[bit] = add(%[bit], %[bit]) }\n\t"
            "{ v8 = vmem(%[kp]++#1); q0 = vcmp.gt(v6.w, v2.w); q1 = vcmp.eq(v6.w, v2.w) }\n\t"
            "{ v9 = vmem(%[kp]++#1); q2 = vcmp.gt(v8.w, v2.w); q3 = vcmp.eq(v8.w, v2.w); v10 = vand(q0, v1) }\n\t"
            "{ v11 = vmem(%[kp]++#1); v12 = vand(q1, v1); v13 = vand(q2, v1); v14 = vand(q3, v1) }\n\t"
            "{ q0 = vcmp.gt(v9.w, v2.w); q1 = vcmp.eq(v9.w, v2.w); q2 = vcmp.gt(v11.w, v2.w); q3 = vcmp.eq(v11.w, v2.w) }\n\t"
            "{ v15 = vand(q0, v1); v16 = vand(q1, v1); v17 = vand(q2, v1); v18 = vand(q3, v1) }\n\t"
            "{ v19.h = vpacke(v13.w, v10.w); v20 = vor(v12, v14) }\n\t"
            "{ v21.h = vpacke(v17.w, v15.w); v22 = vor(v16, v18) }\n\t"
            "{ v23.h = vpacke(v14.w, v12.w); v24 = vor(v20, v22) }\n\t"
            "{ v25.h = vpacke(v18.w, v16.w); v24 = vand(v24, v7) }\n\t"
            "{ v26.b = vpacke(v21.h, v19.h); v3 = vor(v3, v24) }\n\t"
            "{ v27.b = vpacke(v25.h, v23.h); vmem(%[dp]++#1) = v26; q0 = vcmp.gt(v26.uw, v0.uw); q1 = vcmp.gt(v1.uw, v26.uw) }\n\t"
            "{ vmem(%[ep]++#1) = v27; v28 = vand(q0, v7); v29 = vand(q1, v7) }\n\t"
            "{ v4 = vor(v4, v28); v5 = vor(v5, v29) } :endloop0\n\t"
            : [kp]"+r"(kp), [dp]"+r"(dp), [ep]"+r"(ep), [bit]"+r"(bit),
              "+v"(r_eqqi), "+v"(r_actq), "+v"(r_drpq)
            : [cnt]"r"(n_full_q), "v"(r_zero), "v"(r_all1), "v"(r_thr)
            : "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
              "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25",
              "v26", "v27", "v28", "v29", "q0", "q1", "q2", "q3", "lc0", "sa0", "memory"
        );
        v_eq_qi = r_eqqi; v_act_q = r_actq; v_drp_q = r_drpq;
        qi_e = n_full_q;
    }
    if (qi_e < n_quad) {
        const uint32_t base = qi_e * 4u;
        HVX_Vector g0, e0, g1 = vzero, e1 = vzero, g2 = vzero, e2 = vzero, g3 = vzero, e3 = vzero;
        {
            const HVX_Vector k0 = key_buf[base + 0u];
            g0 = Q6_V_vand_QV(Q6_Q_vcmp_gt_VwVw(k0, v_thr), v_all1);
            e0 = Q6_V_vand_QV(Q6_Q_vcmp_eq_VwVw(k0, v_thr), v_all1);
        }
        if (base + 1u < n_vec) {
            const HVX_Vector k1 = key_buf[base + 1u];
            g1 = Q6_V_vand_QV(Q6_Q_vcmp_gt_VwVw(k1, v_thr), v_all1);
            e1 = Q6_V_vand_QV(Q6_Q_vcmp_eq_VwVw(k1, v_thr), v_all1);
        }
        if (base + 2u < n_vec) {
            const HVX_Vector k2 = key_buf[base + 2u];
            g2 = Q6_V_vand_QV(Q6_Q_vcmp_gt_VwVw(k2, v_thr), v_all1);
            e2 = Q6_V_vand_QV(Q6_Q_vcmp_eq_VwVw(k2, v_thr), v_all1);
        }
        if (base + 3u < n_vec) {
            const HVX_Vector k3 = key_buf[base + 3u];
            g3 = Q6_V_vand_QV(Q6_Q_vcmp_gt_VwVw(k3, v_thr), v_all1);
            e3 = Q6_V_vand_QV(Q6_Q_vcmp_eq_VwVw(k3, v_thr), v_all1);
        }
        HVX_Vector d  = Q6_Vb_vpacke_VhVh(Q6_Vh_vpacke_VwVw(g3, g2), Q6_Vh_vpacke_VwVw(g1, g0));
        HVX_Vector ev = Q6_Vb_vpacke_VhVh(Q6_Vh_vpacke_VwVw(e3, e2), Q6_Vh_vpacke_VwVw(e1, e0));
        if (n_keys & 127u) {
            const HVX_VectorPred q_tail_b = Q6_Q_vsetq_R(n_keys & 127u);
            d  = Q6_V_vmux_QVV(q_tail_b, d, vzero);
            ev = Q6_V_vmux_QVV(q_tail_b, ev, vzero);
        }
        const HVX_Vector v_bit = Q6_V_vsplat_R((int32_t)(1u << qi_e));
        dst_v[qi_e]  = d;
        eq_buf[qi_e] = ev;
        v_eq_qi = Q6_V_vor_VV(v_eq_qi, Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(ev, vzero), v_bit));
        v_act_q = Q6_V_vor_VV(v_act_q, Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(d, vzero), v_bit));
        v_drp_q = Q6_V_vor_VV(v_drp_q, Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(v_all1, d), v_bit));
    }

    for (uint32_t qi = n_quad; qi < 32u; ++qi) {
        dst_v[qi] = vzero;
    }

    uint32_t act_q = dsa_hor_u32(v_act_q);
    uint32_t drp_q = dsa_hor_u32(v_drp_q) | ((n_quad < 32u) ? (~0u << n_quad) : 0u);

    /* Exact ascending key-index tie-break: batch 8/4 chunks when rem >= 1024/512
     * (1 vextract per batch instead of 1 per chunk!), and defer drp_q reduction to
     * a single dsa_hor_u32 after the loop. */
    uint32_t rem = (top_k > n_gt) ? (top_k - n_gt) : 0u;
    if (rem > 0u) {
        uint32_t hit_q = dsa_hor_u32(v_eq_qi);
        uint32_t touched_q = 0u;
        HVX_Vector v_drp_new = vzero;
        HVX_Vector v_act_new = vzero;
        const uint64_t * eq64 = (const uint64_t *)eq_buf;
        uint64_t * dst64 = (uint64_t *)mask_tok;

        /* Wave E48 (Strike 2D): single generalized batch loop up to 16 chunks (<= 2048 bytes,
         * max lane sum 16*16 = 256 << 65535) with 1 vextract per batch! */
        while (rem >= 128u && hit_q) {
            const uint32_t avail = (uint32_t)__builtin_popcount(hit_q);
            uint32_t batch = rem >> 7;
            if (batch > avail) batch = avail;
            if (batch > 16u) batch = 16u;
            HVX_Vector vs = vzero;
            for (uint32_t k = 0u; k < batch; ++k) {
                const uint32_t qi = (uint32_t)__builtin_ctz(hit_q);
                hit_q &= hit_q - 1u;
                const HVX_Vector ev = eq_buf[qi];
                const HVX_Vector nd = Q6_V_vor_VV(dst_v[qi], ev);
                dst_v[qi] = nd;
                vs = Q6_Vh_vadd_VhVh(vs, Q6_Vh_vpopcount_Vh(ev));
                const uint32_t bit = 1u << qi;
                touched_q |= bit;
                act_q |= bit;
                v_drp_new = Q6_V_vor_VV(v_drp_new, Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(v_all1, nd), Q6_V_vsplat_R((int32_t)bit)));
            }
            rem -= dsa_hsum_u16_64(vs) >> 3;
        }

        while (hit_q && rem > 0u) {
            const uint32_t qi = (uint32_t)__builtin_ctz(hit_q);
            hit_q &= hit_q - 1u;
            const HVX_Vector ev = eq_buf[qi];
            if (rem > 1u) {
                uint32_t count = dsa_hsum_u16_64(Q6_Vh_vpopcount_Vh(ev)) >> 3;
                if (count <= rem) {
                    const HVX_Vector nd = Q6_V_vor_VV(dst_v[qi], ev);
                    dst_v[qi] = nd;
                    const uint32_t bit = 1u << qi;
                    touched_q |= bit;
                    act_q |= bit;
                    v_drp_new = Q6_V_vor_VV(v_drp_new, Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(v_all1, nd), Q6_V_vsplat_R((int32_t)bit)));
                    rem -= count;
                    continue;
                }
            }
            const uint32_t wbase = qi * 16u;
            for (uint32_t w = 0u; w < 16u && rem > 0u; ++w) {
                uint64_t bits = eq64[wbase + w];
                if (!bits) continue;
                const uint32_t base_k = (wbase + w) * 8u;
                if (base_k + 8u <= n_keys) {
                    const uint32_t cnt = (uint32_t)__builtin_popcountll(bits) >> 3;
                    if (cnt <= rem) {
                        dst64[wbase + w] |= bits;
                        rem -= cnt;
                        continue;
                    }
                }
                while (bits && rem > 0u) {
                    const uint32_t b = (uint32_t)__builtin_ctzll(bits) >> 3;
                    bits &= ~(0xffull << (b * 8u));
                    const uint32_t key_i = base_k + b;
                    if (key_i >= n_keys) break;
                    mask_tok[key_i] = 0xffu;
                    rem--;
                }
            }
            {
                const HVX_Vector nd = dst_v[qi];
                const uint32_t bit = 1u << qi;
                const HVX_Vector vbit = Q6_V_vsplat_R((int32_t)bit);
                touched_q |= bit;
                v_act_new = Q6_V_vor_VV(v_act_new, Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(nd, vzero), vbit));
                v_drp_new = Q6_V_vor_VV(v_drp_new, Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(v_all1, nd), vbit));
            }
        }
        if (touched_q) {
            act_q |= dsa_hor_u32(v_act_new);
            drp_q = (drp_q & ~touched_q) | dsa_hor_u32(v_drp_new);
        }
    }

    _Static_assert(DSA_MAX_N_KBLK == 16 && OXN_DSA_BK == 256, "two 16-bit block masks");
    uint32_t tok_act = 0u, tok_full = 0u;
    for (uint32_t kb = 0u; kb < DSA_MAX_N_KBLK; ++kb) {
        const uint32_t k_act = (kb * OXN_DSA_BK < n_keys) ? (((act_q >> (2u * kb)) & 3u) != 0u) : 0u;
        const uint32_t k_drp = ((drp_q >> (2u * kb)) & 3u) != 0u;
        const uint32_t k_ful = k_act ? (1u ^ k_drp) : 0u;
        blk_tok[kb] = kb * OXN_DSA_BK >= n_keys ? DSA_FUTURE :
                      !k_act ? DSA_EMPTY : k_ful ? DSA_FULL : DSA_PARTIAL;
        tok_act  |= (k_act << kb);
        tok_full |= (k_ful << kb);
    }
    return tok_act | (tok_full << 16);
}

static __attribute__((noinline)) void dsa_topk_worker(void * arg, uint32_t tid, uint32_t nw) {
    struct dsa_topk_job * j = (struct dsa_topk_job *)arg;
    const uint32_t eff_nw = (nw > OXN_DSA_MAX_TOPK_WORKERS) ? OXN_DSA_MAX_TOPK_WORKERS : nw;
    if (tid >= eff_nw) return;

    const uint32_t ti0 = (j->bq * tid) / eff_nw;
    const uint32_t ti1 = (j->bq * (tid + 1u)) / eff_nw;
    if (ti1 <= ti0) return;

    HVX_Vector * key_buf = j->score_buf + (size_t)tid * ((OXN_DSA_MAX_N / 32u) + (OXN_DSA_MAX_N / 64u));
    HVX_Vector * khi_buf = key_buf + (OXN_DSA_MAX_N / 32u);
    /* eq_buf needs 32 HVX vectors (4 KiB): reuse mask_tok (free until emit_mask_b!) — ZERO overlap with khi_buf! */
    const uint32_t top_k = j->top_k;
    uint32_t loc_act  = 0u;
    uint32_t loc_full = 0xffffu;

    for (uint32_t ti = ti0; ti < ti1; ++ti) {
        uint32_t n_keys = j->q_pos0 + j->t0 + ti + 1u;
        if (n_keys > j->nkv) n_keys = j->nkv;
        uint8_t * mask_tok = j->mask_b + (size_t)ti * OXN_DSA_MAX_N;
        uint8_t * blk_tok  = j->blk_state + (size_t)ti * DSA_MAX_N_KBLK;

        if (n_keys <= top_k) {
            const uint32_t full_q = n_keys >> 7;
            const uint32_t rem_k  = n_keys & 127u;
            HVX_Vector * dst_v = (HVX_Vector *)mask_tok;
            const HVX_Vector v_all1 = Q6_V_vsplat_R(-1);
            const HVX_Vector vzero  = Q6_V_vzero();
            for (uint32_t qi = 0u; qi < full_q; ++qi) dst_v[qi] = v_all1;
            uint32_t qi = full_q;
            if (rem_k) {
                memset(mask_tok + (qi << 7), 0xff, rem_k);
                memset(mask_tok + (qi << 7) + rem_k, 0, 128u - rem_k);
                qi++;
            }
            for (; qi < 32u; ++qi) dst_v[qi] = vzero;
            uint32_t tok_act = 0u, tok_full = 0u;
            for (uint32_t kb = 0u; kb < DSA_MAX_N_KBLK; ++kb) {
                const uint32_t k0 = kb * OXN_DSA_BK;
                if (k0 >= n_keys) {
                    blk_tok[kb] = DSA_FUTURE;
                } else if (k0 + OXN_DSA_BK <= n_keys) {
                    blk_tok[kb] = DSA_FULL;
                    tok_act  |= (1u << kb);
                    tok_full |= (1u << kb);
                } else {
                    blk_tok[kb] = DSA_PARTIAL;
                    tok_act  |= (1u << kb);
                }
            }
            loc_act  |= tok_act;
            loc_full &= tok_full;
            continue;
        }

        const uint32_t n_vec   = (n_keys + 31u) >> 5;
        const uint32_t n_hi    = (n_vec + 1u) >> 1;
        const uint32_t rt_idx  = ti >> 3;
        const uint32_t v_idx_0 = (ti & 7u) * 2u;
        const uint16_t * idx_s_rt = j->idx_s_tiles + (size_t)rt_idx * j->c_idx_stride * OXN_TILE_ELMS;
        const float * proj_tok = j->proj_raw + (size_t)ti * OXN_DSA_IH;

        int32_t min_k = 0, max_k = 0;
        uint32_t c_gt0 = 0u, c_eq0 = 0u;
        dsa_topk_build_keys(idx_s_rt, v_idx_0, proj_tok,
                            key_buf, khi_buf, n_keys, n_vec, &min_k, &max_k, &c_gt0, &c_eq0);

        int32_t thr_k = 0;
        uint32_t n_gt = 0u;
        if (min_k == max_k) {
            thr_k = min_k;
            n_gt  = 0u;
        } else if (c_gt0 < top_k && c_gt0 + c_eq0 >= top_k) {
            thr_k = 0;
            n_gt  = c_gt0;
        } else {
            uint32_t lo_u, hi_u, n_gt_hi;
            const uint32_t min_u = (uint32_t)min_k ^ 0x80000000u;
            const uint32_t max_u = (uint32_t)max_k ^ 0x80000000u;
            if (c_gt0 >= top_k) {
                lo_u    = (min_u > 0x80000001u) ? min_u : 0x80000001u;
                hi_u    = max_u;
                n_gt_hi = 0u;
            } else {
                lo_u    = min_u;
                hi_u    = (c_gt0 + c_eq0 == 0u) ? max_u : 0x7fffffffu;
                n_gt_hi = c_gt0 + c_eq0;
            }
            uint32_t thr_hi_u = 0u, n_gt_h = 0u;
            dsa_topk_search_hi16(khi_buf, n_hi, top_k, lo_u >> 16, hi_u >> 16, n_gt_hi, &thr_hi_u, &n_gt_h);
            dsa_topk_resolve_bucket(key_buf, khi_buf, n_keys, n_vec, top_k, thr_hi_u, n_gt_h, &thr_k, &n_gt);
        }
        const uint32_t af = dsa_topk_emit_mask_b(key_buf, khi_buf, mask_tok, blk_tok, n_keys, n_vec, top_k, thr_k, n_gt);
        loc_act  |= (af & 0xffffu);
        loc_full &= (af >> 16);
    }
    __atomic_fetch_or(&j->act_mask, loc_act, __ATOMIC_RELAXED);
    __atomic_fetch_and(&j->full_mask, loc_full, __ATOMIC_RELAXED);
}

/* =========================================================================
 * HVX Worker 4: Zero-spill Q10->Q15 Softmax (Unmasked + Split Masked!)
 * ========================================================================= */
#define DSA_EXP2_S1(v0_, v1_, mhf_, eh0_, eh1_, f0_, f1_) do {                                         \
    HVX_Vector _y0 = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf((v0_), (mhf_))), c_lo); \
    HVX_Vector _y1 = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf((v1_), (mhf_))), c_lo); \
    HVX_Vector _q0 = Q6_Vh_equals_Vhf(Q6_Vh_vadd_VhVh(_y0, v_exp10));                                  \
    HVX_Vector _q1 = Q6_Vh_equals_Vhf(Q6_Vh_vadd_VhVh(_y1, v_exp10));                                  \
    (eh0_) = Q6_Vh_vadd_VhVh(Q6_V_vand_VV(_q0, v_fc00), v_4c00);                                       \
    (eh1_) = Q6_Vh_vadd_VhVh(Q6_V_vand_VV(_q1, v_fc00), v_4c00);                                       \
    (f0_)  = Q6_Vh_vasl_VhR(Q6_V_vand_VV(_q0, v_03ff), 5);                                             \
    (f1_)  = Q6_Vh_vasl_VhR(Q6_V_vand_VV(_q1, v_03ff), 5);                                             \
} while (0)

#define DSA_EXP2_S2(eh0_, eh1_, f0_, f1_, e0_, e1_) do {                                               \
    HVX_Vector _p0 = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(c3, (f0_)), c2);                       \
    HVX_Vector _p1 = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(c3, (f1_)), c2);                       \
    _p0            = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(_p0, (f0_)), c1);                      \
    _p1            = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(_p1, (f1_)), c1);                      \
    HVX_Vector _m0 = Q6_Vuh_vlsr_VuhR(Q6_Vh_vmpy_VhVh_s1_rnd_sat(_p0, (f0_)), 5);                      \
    HVX_Vector _m1 = Q6_Vuh_vlsr_VuhR(Q6_Vh_vmpy_VhVh_s1_rnd_sat(_p1, (f1_)), 5);                      \
    (e0_)          = Q6_Vh_vmax_VhVh(Q6_Vh_vadd_VhVh((eh0_), _m0), vzero);                             \
    (e1_)          = Q6_Vh_vmax_VhVh(Q6_Vh_vadd_VhVh((eh1_), _m1), vzero);                             \
} while (0)

struct dsa_sm_job {
    uint16_t       * sp_tiles;
    HVX_Vector     * m_blk_v;
    HVX_Vector     * l_blk_v;
    HVX_Vector     * m_hf_buf;     /* [8][16] */
    const uint32_t * row_valid_end;
    const uint8_t  * mask_b;       /* [16][4096] byte mask, or [16][8192] bitmask when use_bitmask != 0 */
    const uint8_t  * blk_state;    /* [16][16] (or [16][256] when use_bitmask != 0) */
    uint32_t         r_qb;
    uint32_t         kb;
    uint32_t         k0;
    uint32_t         c_eff;
    int              full_valid;   /* 1 => all 8 tiles unmasked for all rows */
    int              use_mask;     /* 1 => top-k mask active */
    int              use_bitmask;  /* 1 => streaming 1-bit/key mask_b and 256-col blk_state */
};

/* Zero-spill unmasked 8-tile softmax for pair_v range [pv0, pv1) within rt_base.
 * Updates *m_tile_io and *l_tile_io in place via valign(..., 4). */
/* Auto-scheduled, llvm-mc-verified 115-packet (97.4% of 112-pkt shift floor) 8-tile
 * exact Q10->Q15 exp2 + qf16 sum kernel shared by dsa_sm_full_pairs_hf and
 * dsa_sm_masked_pass2_tok (c_eff == 8). 0 spills, 0 OOB, 100% 0-byte EXACT. */
/* Auto-scheduled, llvm-mc-verified 115-packet (97.4% of 112-pkt shift floor) 8-tile
 * exact Q10->Q15 exp2 + qf16 sum kernel shared by dsa_sm_full_pairs_hf and
 * dsa_sm_masked_pass2_tok (c_eff == 8). 0 spills, 0 OOB, 100% 0-byte EXACT. */
static __attribute__((noinline)) void dsa_sm_full_pairs_hf(
    uint16_t * rt_base,
    uint32_t pv0, uint32_t pv1,
    HVX_Vector * m_tile_io,
    HVX_Vector * l_tile_io)
{
    const HVX_Vector c_lo      = Q6_Vh_vsplat_R(0xcd00u); /* -20.0 */
    const HVX_Vector v_exp10   = Q6_Vh_vsplat_R(0x2800u);
    const HVX_Vector v_fc00    = Q6_Vh_vsplat_R(0xfc00u);
    const HVX_Vector v_03ff    = Q6_Vh_vsplat_R(0x03ffu);
    const HVX_Vector v_4c00    = Q6_Vh_vsplat_R(0x4c00u);
    const HVX_Vector c3        = Q6_Vh_vsplat_R(2375);
    const HVX_Vector c2        = Q6_Vh_vsplat_R(7616);
    const HVX_Vector c1        = Q6_Vh_vsplat_R(22777);
    const HVX_Vector v_1_16_hf = Q6_Vh_vsplat_R(0x2c00u);
    const HVX_Vector vzero     = Q6_V_vzero();

    HVX_Vector m_tile = *m_tile_io;
    HVX_Vector l_tile = *l_tile_io;

    for (uint32_t pair_v = pv0; pair_v < pv1; ++pair_v) {
        uint16_t * sp_a = rt_base + (size_t)(2u * pair_v) * 64u;
        uint16_t * sp_b = sp_a + 64u;

        HVX_Vector a0 = Q6_Vhf_vmax_VhfVhf(
            Q6_Vhf_vmax_VhfVhf(hvx_vmem(sp_a + 0u * OXN_TILE_ELMS), hvx_vmem(sp_a + 1u * OXN_TILE_ELMS)),
            Q6_Vhf_vmax_VhfVhf(hvx_vmem(sp_a + 2u * OXN_TILE_ELMS), hvx_vmem(sp_a + 3u * OXN_TILE_ELMS)));
        HVX_Vector b0 = Q6_Vhf_vmax_VhfVhf(
            Q6_Vhf_vmax_VhfVhf(hvx_vmem(sp_b + 0u * OXN_TILE_ELMS), hvx_vmem(sp_b + 1u * OXN_TILE_ELMS)),
            Q6_Vhf_vmax_VhfVhf(hvx_vmem(sp_b + 2u * OXN_TILE_ELMS), hvx_vmem(sp_b + 3u * OXN_TILE_ELMS)));
        HVX_Vector a1 = Q6_Vhf_vmax_VhfVhf(
            Q6_Vhf_vmax_VhfVhf(hvx_vmem(sp_a + 4u * OXN_TILE_ELMS), hvx_vmem(sp_a + 5u * OXN_TILE_ELMS)),
            Q6_Vhf_vmax_VhfVhf(hvx_vmem(sp_a + 6u * OXN_TILE_ELMS), hvx_vmem(sp_a + 7u * OXN_TILE_ELMS)));
        HVX_Vector b1 = Q6_Vhf_vmax_VhfVhf(
            Q6_Vhf_vmax_VhfVhf(hvx_vmem(sp_b + 4u * OXN_TILE_ELMS), hvx_vmem(sp_b + 5u * OXN_TILE_ELMS)),
            Q6_Vhf_vmax_VhfVhf(hvx_vmem(sp_b + 6u * OXN_TILE_ELMS), hvx_vmem(sp_b + 7u * OXN_TILE_ELMS)));
        HVX_Vector mx_a = Q6_Vhf_vmax_VhfVhf(a0, a1);
        HVX_Vector mx_b = Q6_Vhf_vmax_VhfVhf(b0, b1);

        mx_a = Q6_Vhf_vmax_VhfVhf(mx_a, Q6_V_vror_VR(mx_a, 64));
        mx_b = Q6_Vhf_vmax_VhfVhf(mx_b, Q6_V_vror_VR(mx_b, 64));
        mx_a = Q6_Vhf_vmax_VhfVhf(mx_a, Q6_V_vror_VR(mx_a, 32));
        mx_b = Q6_Vhf_vmax_VhfVhf(mx_b, Q6_V_vror_VR(mx_b, 32));
        mx_a = Q6_Vhf_vmax_VhfVhf(mx_a, Q6_V_vror_VR(mx_a, 16));
        mx_b = Q6_Vhf_vmax_VhfVhf(mx_b, Q6_V_vror_VR(mx_b, 16));
        mx_a = Q6_Vhf_vmax_VhfVhf(mx_a, Q6_V_vror_VR(mx_a, 8));
        mx_b = Q6_Vhf_vmax_VhfVhf(mx_b, Q6_V_vror_VR(mx_b, 8));
        const HVX_Vector m_a = Q6_Vhf_vmax_VhfVhf(mx_a, Q6_V_vror_VR(mx_a, 4));
        const HVX_Vector m_b = Q6_Vhf_vmax_VhfVhf(mx_b, Q6_V_vror_VR(mx_b, 4));

        HVX_VectorPair vm_a = hvx_vec_f16_to_f32_shuff(m_a);
        HVX_VectorPair vm_b = hvx_vec_f16_to_f32_shuff(m_b);
        m_tile = Q6_V_valign_VVI(Q6_V_lo_W(vm_a), m_tile, 4);
        m_tile = Q6_V_valign_VVI(Q6_V_hi_W(vm_a), m_tile, 4);
        m_tile = Q6_V_valign_VVI(Q6_V_lo_W(vm_b), m_tile, 4);
        m_tile = Q6_V_valign_VVI(Q6_V_hi_W(vm_b), m_tile, 4);

        HVX_Vector eh0, eh1, f0, f1;
        DSA_EXP2_S1(hvx_vmem(sp_a), hvx_vmem(sp_a + OXN_TILE_ELMS), m_a, eh0, eh1, f0, f1);
        HVX_Vector sum_a = vzero;
        HVX_Vector sum_b = vzero;
        #pragma clang loop unroll(disable)
        for (uint32_t pi = 0u; pi < 3u; ++pi) {
            uint16_t * pa = sp_a + (size_t)(2u * pi) * OXN_TILE_ELMS;
            uint16_t * pb = sp_b + (size_t)(2u * pi) * OXN_TILE_ELMS;
            HVX_Vector neh0, neh1, nf0, nf1, e0, e1;
            DSA_EXP2_S2(eh0, eh1, f0, f1, e0, e1);
            DSA_EXP2_S1(hvx_vmem(pb), hvx_vmem(pb + OXN_TILE_ELMS), m_b, neh0, neh1, nf0, nf1);
            hvx_vmem(pa)                 = e0;
            hvx_vmem(pa + OXN_TILE_ELMS) = e1;
            sum_a = Q6_Vqf16_vadd_Vqf16Vqf16(sum_a, Q6_Vqf16_vadd_VhfVhf(e0, e1));

            DSA_EXP2_S2(neh0, neh1, nf0, nf1, e0, e1);
            DSA_EXP2_S1(hvx_vmem(pa + 2u * OXN_TILE_ELMS), hvx_vmem(pa + 3u * OXN_TILE_ELMS), m_a, eh0, eh1, f0, f1);
            hvx_vmem(pb)                 = e0;
            hvx_vmem(pb + OXN_TILE_ELMS) = e1;
            sum_b = Q6_Vqf16_vadd_Vqf16Vqf16(sum_b, Q6_Vqf16_vadd_VhfVhf(e0, e1));
        }
        {
            uint16_t * pa = sp_a + 6u * OXN_TILE_ELMS;
            uint16_t * pb = sp_b + 6u * OXN_TILE_ELMS;
            HVX_Vector neh0, neh1, nf0, nf1, e0, e1;
            DSA_EXP2_S2(eh0, eh1, f0, f1, e0, e1);
            DSA_EXP2_S1(hvx_vmem(pb), hvx_vmem(pb + OXN_TILE_ELMS), m_b, neh0, neh1, nf0, nf1);
            hvx_vmem(pa)                 = e0;
            hvx_vmem(pa + OXN_TILE_ELMS) = e1;
            sum_a = Q6_Vqf16_vadd_Vqf16Vqf16(sum_a, Q6_Vqf16_vadd_VhfVhf(e0, e1));
            DSA_EXP2_S2(neh0, neh1, nf0, nf1, e0, e1);
            hvx_vmem(pb)                 = e0;
            hvx_vmem(pb + OXN_TILE_ELMS) = e1;
            sum_b = Q6_Vqf16_vadd_Vqf16Vqf16(sum_b, Q6_Vqf16_vadd_VhfVhf(e0, e1));
        }

        sum_a = Q6_Vqf16_vadd_Vqf16Vqf16(sum_a, Q6_V_vror_VR(sum_a, 64));
        sum_b = Q6_Vqf16_vadd_Vqf16Vqf16(sum_b, Q6_V_vror_VR(sum_b, 64));
        sum_a = Q6_Vqf16_vadd_Vqf16Vqf16(sum_a, Q6_V_vror_VR(sum_a, 32));
        sum_b = Q6_Vqf16_vadd_Vqf16Vqf16(sum_b, Q6_V_vror_VR(sum_b, 32));
        sum_a = Q6_Vqf16_vadd_Vqf16Vqf16(sum_a, Q6_V_vror_VR(sum_a, 16));
        sum_b = Q6_Vqf16_vadd_Vqf16Vqf16(sum_b, Q6_V_vror_VR(sum_b, 16));
        sum_a = Q6_Vqf16_vadd_Vqf16Vqf16(sum_a, Q6_V_vror_VR(sum_a, 8));
        sum_b = Q6_Vqf16_vadd_Vqf16Vqf16(sum_b, Q6_V_vror_VR(sum_b, 8));
        sum_a = Q6_Vqf16_vadd_Vqf16Vqf16(sum_a, Q6_V_vror_VR(sum_a, 4));
        sum_b = Q6_Vqf16_vadd_Vqf16Vqf16(sum_b, Q6_V_vror_VR(sum_b, 4));

        HVX_VectorPair vla = Q6_Wqf32_vmpy_Vqf16Vhf(sum_a, v_1_16_hf);
        HVX_VectorPair vlb = Q6_Wqf32_vmpy_Vqf16Vhf(sum_b, v_1_16_hf);
        l_tile = Q6_V_valign_VVI(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vla)), l_tile, 4);
        l_tile = Q6_V_valign_VVI(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vla)), l_tile, 4);
        l_tile = Q6_V_valign_VVI(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vlb)), l_tile, 4);
        l_tile = Q6_V_valign_VVI(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vlb)), l_tile, 4);
    }
    *m_tile_io = m_tile;
    *l_tile_io = l_tile;
}

/* Split Pass 1 for a single masked token (8 vectors = 16 heads):
 * Decodes 2 vshuffe-packed HVX_Vectors (256 keys!) via vunpack in 0.75 ops/tile -> ZERO spills! */
static __attribute__((noinline)) void dsa_sm_masked_pass1_tok(
    uint16_t * sp_tok,
    const HVX_Vector * mask_kb,
    uint32_t c_eff,
    HVX_Vector * m_hf_out)
{
    const HVX_Vector v_neginf_hf = Q6_Vh_vsplat_R(0xfc00u);
    const HVX_Vector v_all1      = Q6_V_vsplat_R(-1);

    HVX_Vector mx0 = v_neginf_hf;
    HVX_Vector mx1 = v_neginf_hf;
    HVX_Vector mx2 = v_neginf_hf;
    HVX_Vector mx3 = v_neginf_hf;
    HVX_Vector mx4 = v_neginf_hf;
    HVX_Vector mx5 = v_neginf_hf;
    HVX_Vector mx6 = v_neginf_hf;
    HVX_Vector mx7 = v_neginf_hf;

    uint16_t * p = sp_tok;
    const uint32_t n_half = (c_eff + 3u) >> 2; /* 1 for c_eff<=4, 2 for c_eff<=8 */
    for (uint32_t hi = 0u; hi < n_half; ++hi) {
        const uint32_t lim  = (c_eff - hi * 4u > 4u) ? 4u : (c_eff - hi * 4u);
        register HVX_Vector r_nf  asm("v0")  = v_neginf_hf;
        register HVX_Vector r_m0  asm("v1")  = mx0;
        register HVX_Vector r_m1  asm("v2")  = mx1;
        register HVX_Vector r_m2  asm("v3")  = mx2;
        register HVX_Vector r_m3  asm("v4")  = mx3;
        register HVX_Vector r_m4  asm("v5")  = mx4;
        register HVX_Vector r_m5  asm("v6")  = mx5;
        register HVX_Vector r_m6  asm("v7")  = mx6;
        register HVX_Vector r_m7  asm("v8")  = mx7;
        register HVX_Vector r_all asm("v18") = v_all1;
        const HVX_Vector * mkp = &mask_kb[hi];
        if (lim == 4u) {
            /* Wave E56 (A3): Straight-line 4-tile software-pipelined Pass 1 (42 pkts vs 54, -22%). */
            const uint32_t stride_2k = 2048u;
            uint8_t *p2;
            asm volatile(
                "{ v9 = vmem(%[mkp]+#0) }\n\t"
                "{ v25:24.h = vunpack(v9.b) }\n\t"
                "{ v21:20.w = vunpack(v24.h) }\n\t"
                "{ v23:22.w = vunpack(v25.h) }\n\t"
                "{ q0 = vcmp.eq(v20.b, v18.b); v10 = vmem(%[p]+#0) }\n\t"
                "{ v11 = vmem(%[p]+#1) }\n\t"
                "{ v10 = vmux(q0, v10, v0); v12 = vmem(%[p]+#2) }\n\t"
                "{ v11 = vmux(q0, v11, v0); v13 = vmem(%[p]+#3) }\n\t"
                "{ v1.hf = vmax(v1.hf, v10.hf); v12 = vmux(q0, v12, v0); v14 = vmem(%[p]+#4); vmem(%[p]+#0) = v10 }\n\t"
                "{ v2.hf = vmax(v2.hf, v11.hf); v13 = vmux(q0, v13, v0); v15 = vmem(%[p]+#5); vmem(%[p]+#1) = v11 }\n\t"
                "{ v3.hf = vmax(v3.hf, v12.hf); v14 = vmux(q0, v14, v0); v16 = vmem(%[p]+#6); vmem(%[p]+#2) = v12 }\n\t"
                "{ v4.hf = vmax(v4.hf, v13.hf); v15 = vmux(q0, v15, v0); v17 = vmem(%[p]+#7); vmem(%[p]+#3) = v13 }\n\t"
                "{ v5.hf = vmax(v5.hf, v14.hf); v16 = vmux(q0, v16, v0); vmem(%[p]+#4) = v14; %[p2] = add(%[p], %[s2k]) }\n\t"
                "{ v6.hf = vmax(v6.hf, v15.hf); v17 = vmux(q0, v17, v0); vmem(%[p]+#5) = v15; v10 = vmem(%[p2]+#0) }\n\t"
                "{ v7.hf = vmax(v7.hf, v16.hf); q0 = vcmp.eq(v21.b, v18.b); vmem(%[p]+#6) = v16; v11 = vmem(%[p2]+#1) }\n\t"
                "{ v8.hf = vmax(v8.hf, v17.hf); v10 = vmux(q0, v10, v0); vmem(%[p]+#7) = v17; v12 = vmem(%[p2]+#2) }\n\t"
                "{ v1.hf = vmax(v1.hf, v10.hf); v11 = vmux(q0, v11, v0); v13 = vmem(%[p2]+#3); vmem(%[p2]+#0) = v10 }\n\t"
                "{ v2.hf = vmax(v2.hf, v11.hf); v12 = vmux(q0, v12, v0); v14 = vmem(%[p2]+#4); vmem(%[p2]+#1) = v11 }\n\t"
                "{ v3.hf = vmax(v3.hf, v12.hf); v13 = vmux(q0, v13, v0); v15 = vmem(%[p2]+#5); vmem(%[p2]+#2) = v12 }\n\t"
                "{ v4.hf = vmax(v4.hf, v13.hf); v14 = vmux(q0, v14, v0); v16 = vmem(%[p2]+#6); vmem(%[p2]+#3) = v13 }\n\t"
                "{ v5.hf = vmax(v5.hf, v14.hf); v15 = vmux(q0, v15, v0); v17 = vmem(%[p2]+#7); vmem(%[p2]+#4) = v14 }\n\t"
                "{ v6.hf = vmax(v6.hf, v15.hf); v16 = vmux(q0, v16, v0); vmem(%[p2]+#5) = v15; %[p] = add(%[p2], %[s2k]) }\n\t"
                "{ v7.hf = vmax(v7.hf, v16.hf); v17 = vmux(q0, v17, v0); vmem(%[p2]+#6) = v16; v10 = vmem(%[p]+#0) }\n\t"
                "{ v8.hf = vmax(v8.hf, v17.hf); q0 = vcmp.eq(v22.b, v18.b); vmem(%[p2]+#7) = v17; v11 = vmem(%[p]+#1) }\n\t"
                "{ v10 = vmux(q0, v10, v0); v12 = vmem(%[p]+#2) }\n\t"
                "{ v1.hf = vmax(v1.hf, v10.hf); v11 = vmux(q0, v11, v0); v13 = vmem(%[p]+#3); vmem(%[p]+#0) = v10 }\n\t"
                "{ v2.hf = vmax(v2.hf, v11.hf); v12 = vmux(q0, v12, v0); v14 = vmem(%[p]+#4); vmem(%[p]+#1) = v11 }\n\t"
                "{ v3.hf = vmax(v3.hf, v12.hf); v13 = vmux(q0, v13, v0); v15 = vmem(%[p]+#5); vmem(%[p]+#2) = v12 }\n\t"
                "{ v4.hf = vmax(v4.hf, v13.hf); v14 = vmux(q0, v14, v0); v16 = vmem(%[p]+#6); vmem(%[p]+#3) = v13 }\n\t"
                "{ v5.hf = vmax(v5.hf, v14.hf); v15 = vmux(q0, v15, v0); v17 = vmem(%[p]+#7); vmem(%[p]+#4) = v14 }\n\t"
                "{ v6.hf = vmax(v6.hf, v15.hf); v16 = vmux(q0, v16, v0); vmem(%[p]+#5) = v15; %[p2] = add(%[p], %[s2k]) }\n\t"
                "{ v7.hf = vmax(v7.hf, v16.hf); v17 = vmux(q0, v17, v0); vmem(%[p]+#6) = v16; v10 = vmem(%[p2]+#0) }\n\t"
                "{ v8.hf = vmax(v8.hf, v17.hf); q0 = vcmp.eq(v23.b, v18.b); vmem(%[p]+#7) = v17; v11 = vmem(%[p2]+#1) }\n\t"
                "{ v10 = vmux(q0, v10, v0); v12 = vmem(%[p2]+#2) }\n\t"
                "{ v1.hf = vmax(v1.hf, v10.hf); v11 = vmux(q0, v11, v0); v13 = vmem(%[p2]+#3); vmem(%[p2]+#0) = v10 }\n\t"
                "{ v2.hf = vmax(v2.hf, v11.hf); v12 = vmux(q0, v12, v0); v14 = vmem(%[p2]+#4); vmem(%[p2]+#1) = v11 }\n\t"
                "{ v3.hf = vmax(v3.hf, v12.hf); v13 = vmux(q0, v13, v0); v15 = vmem(%[p2]+#5); vmem(%[p2]+#2) = v12 }\n\t"
                "{ v4.hf = vmax(v4.hf, v13.hf); v14 = vmux(q0, v14, v0); v16 = vmem(%[p2]+#6); vmem(%[p2]+#3) = v13 }\n\t"
                "{ v5.hf = vmax(v5.hf, v14.hf); v15 = vmux(q0, v15, v0); v17 = vmem(%[p2]+#7); vmem(%[p2]+#4) = v14 }\n\t"
                "{ v6.hf = vmax(v6.hf, v15.hf); v16 = vmux(q0, v16, v0); vmem(%[p2]+#5) = v15 }\n\t"
                "{ v7.hf = vmax(v7.hf, v16.hf); v17 = vmux(q0, v17, v0); vmem(%[p2]+#6) = v16 }\n\t"
                "{ v8.hf = vmax(v8.hf, v17.hf); vmem(%[p2]+#7) = v17; %[p] = add(%[p2], %[s2k]) }\n\t"
                : [p]"+r"(p), [p2]"=&r"(p2), "+v"(r_m0), "+v"(r_m1), "+v"(r_m2), "+v"(r_m3),
                  "+v"(r_m4), "+v"(r_m5), "+v"(r_m6), "+v"(r_m7)
                : [mkp]"r"(mkp), [s2k]"r"(stride_2k), "v"(r_nf), "v"(r_all)
                : "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17",
                  "v20", "v21", "v22", "v23", "v24", "v25", "q0", "memory"
            );
        } else asm volatile(
            "{ v9 = vmem(%[mkp]+#0) }\n\t"
            "{ v25:24.h = vunpack(v9.b) }\n\t"
            "{ v21:20.w = vunpack(v24.h) }\n\t"
            "{ v23:22.w = vunpack(v25.h) }\n\t"
            "{ q0 = vcmp.eq(v20.b, v18.b); v10 = vmem(%[p]+#0) }\n\t"
            "{ v11 = vmem(%[p]+#1) }\n\t"
            "{ v10 = vmux(q0, v10, v0); v12 = vmem(%[p]+#2) }\n\t"
            "{ v11 = vmux(q0, v11, v0); v13 = vmem(%[p]+#3) }\n\t"
            "{ v1.hf = vmax(v1.hf, v10.hf); v12 = vmux(q0, v12, v0); v14 = vmem(%[p]+#4); vmem(%[p]+#0) = v10 }\n\t"
            "{ v2.hf = vmax(v2.hf, v11.hf); v13 = vmux(q0, v13, v0); v15 = vmem(%[p]+#5); vmem(%[p]+#1) = v11 }\n\t"
            "{ v3.hf = vmax(v3.hf, v12.hf); v14 = vmux(q0, v14, v0); v16 = vmem(%[p]+#6); vmem(%[p]+#2) = v12 }\n\t"
            "{ v4.hf = vmax(v4.hf, v13.hf); v15 = vmux(q0, v15, v0); v17 = vmem(%[p]+#7); vmem(%[p]+#3) = v13 }\n\t"
            "{ v5.hf = vmax(v5.hf, v14.hf); v16 = vmux(q0, v16, v0); vmem(%[p]+#4) = v14 }\n\t"
            "{ v6.hf = vmax(v6.hf, v15.hf); v17 = vmux(q0, v17, v0); vmem(%[p]+#5) = v15 }\n\t"
            "{ v7.hf = vmax(v7.hf, v16.hf); vmem(%[p]+#6) = v16 }\n\t"
            "{ v8.hf = vmax(v8.hf, v17.hf); vmem(%[p]+#7) = v17; %[p] = add(%[p], #2048) }\n\t"
            "p0 = cmp.gtu(%[lim], #1)\n\t"
            "if (!p0) jump 1f\n\t"
            "{ q0 = vcmp.eq(v21.b, v18.b); v10 = vmem(%[p]+#0) }\n\t"
            "{ v11 = vmem(%[p]+#1) }\n\t"
            "{ v10 = vmux(q0, v10, v0); v12 = vmem(%[p]+#2) }\n\t"
            "{ v11 = vmux(q0, v11, v0); v13 = vmem(%[p]+#3) }\n\t"
            "{ v1.hf = vmax(v1.hf, v10.hf); v12 = vmux(q0, v12, v0); v14 = vmem(%[p]+#4); vmem(%[p]+#0) = v10 }\n\t"
            "{ v2.hf = vmax(v2.hf, v11.hf); v13 = vmux(q0, v13, v0); v15 = vmem(%[p]+#5); vmem(%[p]+#1) = v11 }\n\t"
            "{ v3.hf = vmax(v3.hf, v12.hf); v14 = vmux(q0, v14, v0); v16 = vmem(%[p]+#6); vmem(%[p]+#2) = v12 }\n\t"
            "{ v4.hf = vmax(v4.hf, v13.hf); v15 = vmux(q0, v15, v0); v17 = vmem(%[p]+#7); vmem(%[p]+#3) = v13 }\n\t"
            "{ v5.hf = vmax(v5.hf, v14.hf); v16 = vmux(q0, v16, v0); vmem(%[p]+#4) = v14 }\n\t"
            "{ v6.hf = vmax(v6.hf, v15.hf); v17 = vmux(q0, v17, v0); vmem(%[p]+#5) = v15 }\n\t"
            "{ v7.hf = vmax(v7.hf, v16.hf); vmem(%[p]+#6) = v16 }\n\t"
            "{ v8.hf = vmax(v8.hf, v17.hf); vmem(%[p]+#7) = v17; %[p] = add(%[p], #2048) }\n\t"
            "p0 = cmp.gtu(%[lim], #2)\n\t"
            "if (!p0) jump 1f\n\t"
            "{ q0 = vcmp.eq(v22.b, v18.b); v10 = vmem(%[p]+#0) }\n\t"
            "{ v11 = vmem(%[p]+#1) }\n\t"
            "{ v10 = vmux(q0, v10, v0); v12 = vmem(%[p]+#2) }\n\t"
            "{ v11 = vmux(q0, v11, v0); v13 = vmem(%[p]+#3) }\n\t"
            "{ v1.hf = vmax(v1.hf, v10.hf); v12 = vmux(q0, v12, v0); v14 = vmem(%[p]+#4); vmem(%[p]+#0) = v10 }\n\t"
            "{ v2.hf = vmax(v2.hf, v11.hf); v13 = vmux(q0, v13, v0); v15 = vmem(%[p]+#5); vmem(%[p]+#1) = v11 }\n\t"
            "{ v3.hf = vmax(v3.hf, v12.hf); v14 = vmux(q0, v14, v0); v16 = vmem(%[p]+#6); vmem(%[p]+#2) = v12 }\n\t"
            "{ v4.hf = vmax(v4.hf, v13.hf); v15 = vmux(q0, v15, v0); v17 = vmem(%[p]+#7); vmem(%[p]+#3) = v13 }\n\t"
            "{ v5.hf = vmax(v5.hf, v14.hf); v16 = vmux(q0, v16, v0); vmem(%[p]+#4) = v14 }\n\t"
            "{ v6.hf = vmax(v6.hf, v15.hf); v17 = vmux(q0, v17, v0); vmem(%[p]+#5) = v15 }\n\t"
            "{ v7.hf = vmax(v7.hf, v16.hf); vmem(%[p]+#6) = v16 }\n\t"
            "{ v8.hf = vmax(v8.hf, v17.hf); vmem(%[p]+#7) = v17; %[p] = add(%[p], #2048) }\n\t"
            "p0 = cmp.gtu(%[lim], #3)\n\t"
            "if (!p0) jump 1f\n\t"
            "{ q0 = vcmp.eq(v23.b, v18.b); v10 = vmem(%[p]+#0) }\n\t"
            "{ v11 = vmem(%[p]+#1) }\n\t"
            "{ v10 = vmux(q0, v10, v0); v12 = vmem(%[p]+#2) }\n\t"
            "{ v11 = vmux(q0, v11, v0); v13 = vmem(%[p]+#3) }\n\t"
            "{ v1.hf = vmax(v1.hf, v10.hf); v12 = vmux(q0, v12, v0); v14 = vmem(%[p]+#4); vmem(%[p]+#0) = v10 }\n\t"
            "{ v2.hf = vmax(v2.hf, v11.hf); v13 = vmux(q0, v13, v0); v15 = vmem(%[p]+#5); vmem(%[p]+#1) = v11 }\n\t"
            "{ v3.hf = vmax(v3.hf, v12.hf); v14 = vmux(q0, v14, v0); v16 = vmem(%[p]+#6); vmem(%[p]+#2) = v12 }\n\t"
            "{ v4.hf = vmax(v4.hf, v13.hf); v15 = vmux(q0, v15, v0); v17 = vmem(%[p]+#7); vmem(%[p]+#3) = v13 }\n\t"
            "{ v5.hf = vmax(v5.hf, v14.hf); v16 = vmux(q0, v16, v0); vmem(%[p]+#4) = v14 }\n\t"
            "{ v6.hf = vmax(v6.hf, v15.hf); v17 = vmux(q0, v17, v0); vmem(%[p]+#5) = v15 }\n\t"
            "{ v7.hf = vmax(v7.hf, v16.hf); vmem(%[p]+#6) = v16 }\n\t"
            "{ v8.hf = vmax(v8.hf, v17.hf); vmem(%[p]+#7) = v17; %[p] = add(%[p], #2048) }\n\t"
            "1:\n\t"
            : [p]"+r"(p), "+v"(r_m0), "+v"(r_m1), "+v"(r_m2), "+v"(r_m3),
              "+v"(r_m4), "+v"(r_m5), "+v"(r_m6), "+v"(r_m7)
            : [mkp]"r"(mkp), [lim]"r"(lim), "v"(r_nf), "v"(r_all)
            : "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17",
              "v20", "v21", "v22", "v23", "v24", "v25", "q0", "p0", "memory"
        );
        mx0 = r_m0; mx1 = r_m1; mx2 = r_m2; mx3 = r_m3;
        mx4 = r_m4; mx5 = r_m5; mx6 = r_m6; mx7 = r_m7;
    }
    m_hf_out[0] = dsa_hmax_pair_hf(mx0);
    m_hf_out[1] = dsa_hmax_pair_hf(mx1);
    m_hf_out[2] = dsa_hmax_pair_hf(mx2);
    m_hf_out[3] = dsa_hmax_pair_hf(mx3);
    m_hf_out[4] = dsa_hmax_pair_hf(mx4);
    m_hf_out[5] = dsa_hmax_pair_hf(mx5);
    m_hf_out[6] = dsa_hmax_pair_hf(mx6);
    m_hf_out[7] = dsa_hmax_pair_hf(mx7);
}

/* Split Pass 2 for a single masked token (ZERO masking logic, exact pipelined S1||S2!). */
static __attribute__((noinline)) void dsa_sm_masked_pass2_tok(
    uint16_t * sp_tok,
    const HVX_Vector * m_hf_in,
    uint32_t c_eff,
    HVX_Vector * m_tile_io,
    HVX_Vector * l_tile_io)
{
    const HVX_Vector c_lo      = Q6_Vh_vsplat_R(0xcd00u); /* -20.0 */
    const HVX_Vector v_exp10   = Q6_Vh_vsplat_R(0x2800u);
    const HVX_Vector v_fc00    = Q6_Vh_vsplat_R(0xfc00u);
    const HVX_Vector v_03ff    = Q6_Vh_vsplat_R(0x03ffu);
    const HVX_Vector v_4c00    = Q6_Vh_vsplat_R(0x4c00u);
    const HVX_Vector c3        = Q6_Vh_vsplat_R(2375);
    const HVX_Vector c2        = Q6_Vh_vsplat_R(7616);
    const HVX_Vector c1        = Q6_Vh_vsplat_R(22777);
    const HVX_Vector v_1_16_hf = Q6_Vh_vsplat_R(0x2c00u);
    const HVX_Vector vzero     = Q6_V_vzero();

    HVX_Vector m_tile = *m_tile_io;
    HVX_Vector l_tile = *l_tile_io;

    for (uint32_t p = 0u; p < 4u; ++p) {
        const HVX_Vector m_a = m_hf_in[2u * p + 0u];
        const HVX_Vector m_b = m_hf_in[2u * p + 1u];
        uint16_t * sp_a = sp_tok + (size_t)(2u * p) * 64u;
        uint16_t * sp_b = sp_a + 64u;

        HVX_VectorPair vm_a = hvx_vec_f16_to_f32_shuff(m_a);
        HVX_VectorPair vm_b = hvx_vec_f16_to_f32_shuff(m_b);
        m_tile = Q6_V_valign_VVI(Q6_V_lo_W(vm_a), m_tile, 4);
        m_tile = Q6_V_valign_VVI(Q6_V_hi_W(vm_a), m_tile, 4);
        m_tile = Q6_V_valign_VVI(Q6_V_lo_W(vm_b), m_tile, 4);
        m_tile = Q6_V_valign_VVI(Q6_V_hi_W(vm_b), m_tile, 4);

        HVX_Vector sum_a = vzero;
        HVX_Vector sum_b = vzero;
        if (c_eff == 8u) {
            HVX_Vector eh0, eh1, f0, f1;
            DSA_EXP2_S1(hvx_vmem(sp_a), hvx_vmem(sp_a + OXN_TILE_ELMS), m_a, eh0, eh1, f0, f1);
            #pragma clang loop unroll(disable)
            for (uint32_t pi = 0u; pi < 3u; ++pi) {
                uint16_t * pa = sp_a + (size_t)(2u * pi) * OXN_TILE_ELMS;
                uint16_t * pb = sp_b + (size_t)(2u * pi) * OXN_TILE_ELMS;
                HVX_Vector neh0, neh1, nf0, nf1, e0, e1;
                DSA_EXP2_S2(eh0, eh1, f0, f1, e0, e1);
                DSA_EXP2_S1(hvx_vmem(pb), hvx_vmem(pb + OXN_TILE_ELMS), m_b, neh0, neh1, nf0, nf1);
                hvx_vmem(pa)                 = e0;
                hvx_vmem(pa + OXN_TILE_ELMS) = e1;
                sum_a = Q6_Vqf16_vadd_Vqf16Vqf16(sum_a, Q6_Vqf16_vadd_VhfVhf(e0, e1));

                DSA_EXP2_S2(neh0, neh1, nf0, nf1, e0, e1);
                DSA_EXP2_S1(hvx_vmem(pa + 2u * OXN_TILE_ELMS), hvx_vmem(pa + 3u * OXN_TILE_ELMS), m_a, eh0, eh1, f0, f1);
                hvx_vmem(pb)                 = e0;
                hvx_vmem(pb + OXN_TILE_ELMS) = e1;
                sum_b = Q6_Vqf16_vadd_Vqf16Vqf16(sum_b, Q6_Vqf16_vadd_VhfVhf(e0, e1));
            }
            {
                uint16_t * pa = sp_a + 6u * OXN_TILE_ELMS;
                uint16_t * pb = sp_b + 6u * OXN_TILE_ELMS;
                HVX_Vector neh0, neh1, nf0, nf1, e0, e1;
                DSA_EXP2_S2(eh0, eh1, f0, f1, e0, e1);
                DSA_EXP2_S1(hvx_vmem(pb), hvx_vmem(pb + OXN_TILE_ELMS), m_b, neh0, neh1, nf0, nf1);
                hvx_vmem(pa)                 = e0;
                hvx_vmem(pa + OXN_TILE_ELMS) = e1;
                sum_a = Q6_Vqf16_vadd_Vqf16Vqf16(sum_a, Q6_Vqf16_vadd_VhfVhf(e0, e1));
                DSA_EXP2_S2(neh0, neh1, nf0, nf1, e0, e1);
                hvx_vmem(pb)                 = e0;
                hvx_vmem(pb + OXN_TILE_ELMS) = e1;
                sum_b = Q6_Vqf16_vadd_Vqf16Vqf16(sum_b, Q6_Vqf16_vadd_VhfVhf(e0, e1));
            }
        } else if (c_eff > 0u) {
            HVX_Vector eh0, eh1, f0, f1;
            {
                HVX_Vector _y0 = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(hvx_vmem(sp_a), m_a)), c_lo);
                HVX_Vector _y1 = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(hvx_vmem(sp_b), m_b)), c_lo);
                HVX_Vector _q0 = Q6_Vh_equals_Vhf(Q6_Vh_vadd_VhVh(_y0, v_exp10));
                HVX_Vector _q1 = Q6_Vh_equals_Vhf(Q6_Vh_vadd_VhVh(_y1, v_exp10));
                eh0 = Q6_Vh_vadd_VhVh(Q6_V_vand_VV(_q0, v_fc00), v_4c00);
                eh1 = Q6_Vh_vadd_VhVh(Q6_V_vand_VV(_q1, v_fc00), v_4c00);
                f0  = Q6_Vh_vasl_VhR(Q6_V_vand_VV(_q0, v_03ff), 5);
                f1  = Q6_Vh_vasl_VhR(Q6_V_vand_VV(_q1, v_03ff), 5);
            }
            #pragma clang loop unroll(disable)
            for (uint32_t ct = 1u; ct < c_eff; ++ct) {
                uint16_t * pa_prev = sp_a + (size_t)(ct - 1u) * OXN_TILE_ELMS;
                uint16_t * pb_prev = sp_b + (size_t)(ct - 1u) * OXN_TILE_ELMS;
                uint16_t * pa = pa_prev + OXN_TILE_ELMS;
                uint16_t * pb = pb_prev + OXN_TILE_ELMS;
                HVX_Vector e0, e1;
                DSA_EXP2_S2(eh0, eh1, f0, f1, e0, e1);
                HVX_Vector _y0 = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(hvx_vmem(pa), m_a)), c_lo);
                HVX_Vector _y1 = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(hvx_vmem(pb), m_b)), c_lo);
                HVX_Vector _q0 = Q6_Vh_equals_Vhf(Q6_Vh_vadd_VhVh(_y0, v_exp10));
                HVX_Vector _q1 = Q6_Vh_equals_Vhf(Q6_Vh_vadd_VhVh(_y1, v_exp10));
                eh0 = Q6_Vh_vadd_VhVh(Q6_V_vand_VV(_q0, v_fc00), v_4c00);
                eh1 = Q6_Vh_vadd_VhVh(Q6_V_vand_VV(_q1, v_fc00), v_4c00);
                f0  = Q6_Vh_vasl_VhR(Q6_V_vand_VV(_q0, v_03ff), 5);
                f1  = Q6_Vh_vasl_VhR(Q6_V_vand_VV(_q1, v_03ff), 5);
                hvx_vmem(pa_prev) = e0;
                hvx_vmem(pb_prev) = e1;
                sum_a = Q6_Vqf16_vadd_Vqf16Vhf(sum_a, e0);
                sum_b = Q6_Vqf16_vadd_Vqf16Vhf(sum_b, e1);
            }
            {
                uint16_t * pa = sp_a + (size_t)(c_eff - 1u) * OXN_TILE_ELMS;
                uint16_t * pb = sp_b + (size_t)(c_eff - 1u) * OXN_TILE_ELMS;
                HVX_Vector e0, e1;
                DSA_EXP2_S2(eh0, eh1, f0, f1, e0, e1);
                hvx_vmem(pa) = e0;
                hvx_vmem(pb) = e1;
                sum_a = Q6_Vqf16_vadd_Vqf16Vhf(sum_a, e0);
                sum_b = Q6_Vqf16_vadd_Vqf16Vhf(sum_b, e1);
            }
        }

        sum_a = Q6_Vqf16_vadd_Vqf16Vqf16(sum_a, Q6_V_vror_VR(sum_a, 64));
        sum_b = Q6_Vqf16_vadd_Vqf16Vqf16(sum_b, Q6_V_vror_VR(sum_b, 64));
        sum_a = Q6_Vqf16_vadd_Vqf16Vqf16(sum_a, Q6_V_vror_VR(sum_a, 32));
        sum_b = Q6_Vqf16_vadd_Vqf16Vqf16(sum_b, Q6_V_vror_VR(sum_b, 32));
        sum_a = Q6_Vqf16_vadd_Vqf16Vqf16(sum_a, Q6_V_vror_VR(sum_a, 16));
        sum_b = Q6_Vqf16_vadd_Vqf16Vqf16(sum_b, Q6_V_vror_VR(sum_b, 16));
        sum_a = Q6_Vqf16_vadd_Vqf16Vqf16(sum_a, Q6_V_vror_VR(sum_a, 8));
        sum_b = Q6_Vqf16_vadd_Vqf16Vqf16(sum_b, Q6_V_vror_VR(sum_b, 8));
        sum_a = Q6_Vqf16_vadd_Vqf16Vqf16(sum_a, Q6_V_vror_VR(sum_a, 4));
        sum_b = Q6_Vqf16_vadd_Vqf16Vqf16(sum_b, Q6_V_vror_VR(sum_b, 4));

        HVX_VectorPair vla = Q6_Wqf32_vmpy_Vqf16Vhf(sum_a, v_1_16_hf);
        HVX_VectorPair vlb = Q6_Wqf32_vmpy_Vqf16Vhf(sum_b, v_1_16_hf);
        l_tile = Q6_V_valign_VVI(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vla)), l_tile, 4);
        l_tile = Q6_V_valign_VVI(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vla)), l_tile, 4);
        l_tile = Q6_V_valign_VVI(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vlb)), l_tile, 4);
        l_tile = Q6_V_valign_VVI(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vlb)), l_tile, 4);
    }
    *m_tile_io = m_tile;
    *l_tile_io = l_tile;
}

/* dsa_sm_empty_tok removed: DSA_EMPTY now dispatches directly to dsa_sm_zero_tok
 * so empty blocks emit exact (sp=0, m=DSA_NEGINF, l=0) and skip merge cleanly. */

static __attribute__((noinline)) void dsa_sm_zero_tok(
    uint16_t * sp_tok, uint32_t c_eff, HVX_Vector * m_tile_io, HVX_Vector * l_tile_io)
{
    const HVX_Vector vzero      = Q6_V_vzero();
    const HVX_Vector v_neginf_f = hvx_vec_splat_f32(DSA_NEGINF);
    uint16_t * p = sp_tok;
    for (uint32_t ct = 0u; ct < c_eff; ++ct) {
        hvx_vmem(p + 0u * 64u) = vzero;
        hvx_vmem(p + 1u * 64u) = vzero;
        hvx_vmem(p + 2u * 64u) = vzero;
        hvx_vmem(p + 3u * 64u) = vzero;
        hvx_vmem(p + 4u * 64u) = vzero;
        hvx_vmem(p + 5u * 64u) = vzero;
        hvx_vmem(p + 6u * 64u) = vzero;
        hvx_vmem(p + 7u * 64u) = vzero;
        p += OXN_TILE_ELMS;
    }
    *m_tile_io = Q6_V_valign_VVR(v_neginf_f, *m_tile_io, 64);
    *l_tile_io = Q6_V_valign_VVR(vzero, *l_tile_io, 64);
}

/* Causal diagonal softmax when top-k is inactive (dense prefix q_pos + 1 <= 2048). */
static __attribute__((noinline)) void dsa_sm_causal_tok(
    uint16_t * sp_tok,
    uint32_t ve,
    uint32_t k0,
    uint32_t c_eff,
    HVX_Vector * m_hf_buf_tok,
    HVX_Vector * m_tile_io,
    HVX_Vector * l_tile_io)
{
    if (ve <= k0) {
        dsa_sm_zero_tok(sp_tok, c_eff, m_tile_io, l_tile_io);
        return;
    }
    if (k0 + OXN_DSA_BK <= ve) {
        /* Caller passes sp_tok at the token's offset (0 or 8*64), so pairs [0, 4) cover all 16 heads. */
        dsa_sm_full_pairs_hf(sp_tok, 0u, 4u, m_tile_io, l_tile_io);
        return;
    }
    uint8_t mb_c[256] __attribute__((aligned(128)));
    const uint32_t lim = (ve - k0 > OXN_DSA_BK) ? OXN_DSA_BK : (ve - k0);
    memset(mb_c, 0xff, lim);
    memset(mb_c + lim, 0, sizeof(mb_c) - lim);
    dsa_sm_masked_pass1_tok(sp_tok, (const HVX_Vector *)mb_c, c_eff, m_hf_buf_tok);
    dsa_sm_masked_pass2_tok(sp_tok, m_hf_buf_tok, c_eff, m_tile_io, l_tile_io);
}

static __attribute__((noinline)) void dsa_sm_unpack_mask32(const uint8_t * mb32, uint8_t * mb_out) {
    const uint32_t * src = (const uint32_t *)mb32;
    uint32_t * dst = (uint32_t *)mb_out;
    for (uint32_t wi = 0u; wi < 8u; ++wi) {
        const uint32_t w = src[wi];
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t b  = (w >> (k * 8u)) & 0xffu;
            const uint32_t lo = ((b & 1u) | ((b & 2u) << 7) | ((b & 4u) << 14) | ((b & 8u) << 21)) * 0xffu;
            const uint32_t hi = (((b >> 4) & 1u) | (((b >> 4) & 2u) << 7) | (((b >> 4) & 4u) << 14) | (((b >> 4) & 8u) << 21)) * 0xffu;
            dst[8u * wi + 2u * k + 0u] = lo;
            dst[8u * wi + 2u * k + 1u] = hi;
        }
    }
}

static __attribute__((noinline)) void dsa_softmax_worker(void * arg, uint32_t tid, uint32_t nw) {
    const struct dsa_sm_job * j = (const struct dsa_sm_job *)arg;
    const uint32_t r0 = (nw == 4u) ? ((j->r_qb * tid) >> 2) : ((j->r_qb * tid) / nw);
    const uint32_t r1 = (nw == 4u) ? ((j->r_qb * (tid + 1u)) >> 2) : ((j->r_qb * (tid + 1u)) / nw);
    if (r1 <= r0) return;

    const HVX_Vector vzero = Q6_V_vzero();
    for (uint32_t rt = r0; rt < r1; ++rt) {
        uint16_t * rt_base = j->sp_tiles + (size_t)rt * OXN_DSA_CK * OXN_TILE_ELMS;
        HVX_Vector m_tile  = vzero;
        HVX_Vector l_tile  = vzero;
        if (j->full_valid) {
            dsa_sm_full_pairs_hf(rt_base, 0u, 8u, &m_tile, &l_tile);
        } else if (j->use_mask) {
            const uint32_t ti0        = 2u * rt;
            const uint32_t ti1        = ti0 + 1u;
            const uint32_t blk_stride = j->use_bitmask ? OXN_DSA_STR_MAX_KBLK : DSA_MAX_N_KBLK;
            const uint8_t s0          = j->blk_state[ti0 * blk_stride + j->kb];
            const uint8_t s1          = j->blk_state[ti1 * blk_stride + j->kb];
            HVX_Vector * mh0          = j->m_hf_buf + (size_t)rt * 16u;
            HVX_Vector * mh1          = mh0 + 8u;
            uint8_t mb_exp[256] __attribute__((aligned(128)));
            if (s0 == DSA_FULL) {
                dsa_sm_full_pairs_hf(rt_base, 0u, 4u, &m_tile, &l_tile);
            } else if (s0 == DSA_FUTURE || s0 == DSA_EMPTY) {
                dsa_sm_zero_tok(rt_base, j->c_eff, &m_tile, &l_tile);
            } else {
                const HVX_Vector * mkb;
                if (j->use_bitmask) {
                    dsa_sm_unpack_mask32(j->mask_b + (size_t)ti0 * OXN_DSA_STR_MASK_BYTES + j->kb * 32u, mb_exp);
                    mkb = (const HVX_Vector *)mb_exp;
                } else {
                    mkb = (const HVX_Vector *)(j->mask_b + (size_t)ti0 * OXN_DSA_MAX_N + j->kb * OXN_DSA_BK);
                }
                dsa_sm_masked_pass1_tok(rt_base, mkb, j->c_eff, mh0);
                dsa_sm_masked_pass2_tok(rt_base, mh0, j->c_eff, &m_tile, &l_tile);
            }
            if (s1 == DSA_FULL) {
                dsa_sm_full_pairs_hf(rt_base, 4u, 8u, &m_tile, &l_tile);
            } else if (s1 == DSA_FUTURE || s1 == DSA_EMPTY) {
                dsa_sm_zero_tok(rt_base + 8u * 64u, j->c_eff, &m_tile, &l_tile);
            } else {
                const HVX_Vector * mkb;
                if (j->use_bitmask) {
                    dsa_sm_unpack_mask32(j->mask_b + (size_t)ti1 * OXN_DSA_STR_MASK_BYTES + j->kb * 32u, mb_exp);
                    mkb = (const HVX_Vector *)mb_exp;
                } else {
                    mkb = (const HVX_Vector *)(j->mask_b + (size_t)ti1 * OXN_DSA_MAX_N + j->kb * OXN_DSA_BK);
                }
                dsa_sm_masked_pass1_tok(rt_base + 8u * 64u, mkb, j->c_eff, mh1);
                dsa_sm_masked_pass2_tok(rt_base + 8u * 64u, mh1, j->c_eff, &m_tile, &l_tile);
            }
        } else {
            const uint32_t ve0 = j->row_valid_end[rt * 32u];
            const uint32_t ve1 = j->row_valid_end[rt * 32u + 16u];
            HVX_Vector * mh0   = j->m_hf_buf + (size_t)rt * 16u;
            dsa_sm_causal_tok(rt_base, ve0, j->k0, j->c_eff, mh0, &m_tile, &l_tile);
            dsa_sm_causal_tok(rt_base + 8u * 64u, ve1, j->k0, j->c_eff, mh0 + 8u, &m_tile, &l_tile);
        }
        j->m_blk_v[rt] = m_tile;
        j->l_blk_v[rt] = l_tile;
    }
}

/* =========================================================================
 * HVX Worker 5: Native Vqf32 Online O_acc Merge (+ optional prep_q / prep_idxq)
 * ========================================================================= */
struct dsa_merge_job {
    const uint16_t   * pv_tiles;
    const HVX_Vector * m_blk_v;
    const HVX_Vector * l_blk_v;
    HVX_Vector       * o_acc;
    HVX_Vector       * m_run_v;
    HVX_Vector       * l_run_v;
    HVX_Vector       * ab_vtcm;
    HVX_Vector       * inv_l_v;
    uint32_t           r_qb;
    int                first_kb;
    int                compute_inv_l;
    int                also_prep_q;
    struct dsa_prep_q_job pq_job;
};

/* Hand-scheduled 0-spill 8-tile HVX merge: oa0[dt] += lo(pv[dt]*vb_hf), oa1[dt] += hi(pv[dt]*vb_hf).
 * Hits 24-load-packet port floor (3 pkts/tile, zero X/vshuff, zero spills, 0-byte EXACT). */
static inline void dsa_merge_add8_asm(const uint16_t * pv_p, HVX_Vector * oa0, HVX_Vector * oa1, uint32_t bhf_u) {
    /* Wave E48: 28-packet 0-spill fused-vsplat 8-tile add8 (strict gap>=2, down from 33 pkts). */
    asm volatile(
        "{ v0 = vmem(%[pvp]++m0); v1 = vsplat(%[rb]) }\n\t"
        "{ v2 = vmem(%[o1p]+#6) }\n\t"
        "{ v3 = vmem(%[pvp]++m0); v5:4.qf32 = vmpy(v0.hf, v1.hf) }\n\t"
        "{ v0 = vmem(%[o0p]+#3) }\n\t"
        "{ v8 = vmem(%[pvp]++m0); v7:6.qf32 = vmpy(v3.hf, v1.hf) }\n\t"
        "{ v3 = vmem(%[o0p]+#0) }\n\t"
        "{ v9 = vmem(%[pvp]++m0); v11:10.qf32 = vmpy(v8.hf, v1.hf) }\n\t"
        "{ v8.qf32 = vadd(v3.qf32, v4.qf32); v12 = vmem(%[o1p]+#1) }\n\t"
        "{ v3 = vmem(%[pvp]++m0); v15:14.qf32 = vmpy(v9.hf, v1.hf) }\n\t"
        "{ v9.qf32 = vadd(v12.qf32, v7.qf32); vmem(%[o0p]+#0) = v8; v13 = vmem(%[o1p]+#2) }\n\t"
        "{ v8 = vmem(%[pvp]++m0); v12.qf32 = vadd(v0.qf32, v14.qf32); v17:16.qf32 = vmpy(v3.hf, v1.hf) }\n\t"
        "{ v0.qf32 = vadd(v13.qf32, v11.qf32); vmem(%[o1p]+#1) = v9; v3 = vmem(%[o1p]+#3) }\n\t"
        "{ v9 = vmem(%[pvp]++m0); vmem(%[o0p]+#3) = v12; v19:18.qf32 = vmpy(v8.hf, v1.hf) }\n\t"
        "{ v8.qf32 = vadd(v3.qf32, v15.qf32); vmem(%[o1p]+#2) = v0; v12 = vmem(%[o0p]+#5) }\n\t"
        "{ v0 = vmem(%[pvp]++m0); v15:14.qf32 = vmpy(v9.hf, v1.hf) }\n\t"
        "{ vmem(%[o1p]+#3) = v8; v3.qf32 = vadd(v12.qf32, v18.qf32); v9 = vmem(%[o0p]+#1) }\n\t"
        "{ v8 = vmem(%[o1p]+#5); v20.qf32 = vadd(v2.qf32, v15.qf32); v13:12.qf32 = vmpy(v0.hf, v1.hf) }\n\t"
        "{ vmem(%[o0p]+#5) = v3; v0.qf32 = vadd(v9.qf32, v6.qf32); v1 = vmem(%[o0p]+#7) }\n\t"
        "{ v2.qf32 = vadd(v8.qf32, v19.qf32); vmem(%[o1p]+#6) = v20; v3 = vmem(%[o1p]+#0) }\n\t"
        "{ vmem(%[o0p]+#1) = v0; v6 = vmem(%[o1p]+#7); v7.qf32 = vadd(v1.qf32, v12.qf32) }\n\t"
        "{ vmem(%[o1p]+#5) = v2; v0.qf32 = vadd(v3.qf32, v5.qf32); v1 = vmem(%[o1p]+#4) }\n\t"
        "{ v2.qf32 = vadd(v6.qf32, v13.qf32); vmem(%[o0p]+#7) = v7; v3 = vmem(%[o0p]+#4) }\n\t"
        "{ vmem(%[o1p]+#0) = v0; v4.qf32 = vadd(v1.qf32, v17.qf32); v5 = vmem(%[o0p]+#6) }\n\t"
        "{ v0.qf32 = vadd(v3.qf32, v16.qf32); v1 = vmem(%[o0p]+#2); vmem(%[o1p]+#7) = v2 }\n\t"
        "{ v2.qf32 = vadd(v5.qf32, v14.qf32); vmem(%[o1p]+#4) = v4 }\n\t"
        "{ vmem(%[o0p]+#4) = v0; v3.qf32 = vadd(v1.qf32, v10.qf32) }\n\t"
        "{ vmem(%[o0p]+#6) = v2 }\n\t"
        "{ vmem(%[o0p]+#2) = v3 }\n\t"
        : [pvp]"+r"(pv_p)
        : [o0p]"r"(oa0), [o1p]"r"(oa1), [rb]"r"(bhf_u)
        : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10",
          "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20",
          "m0", "memory"
    );
}

/* Hand-scheduled 0-spill 8-tile HVX merge:
 *   oa0[dt] = oa0[dt]*va0_q + lo(pv[dt]*vb_hf)
 *   oa1[dt] = oa1[dt]*va1_q + hi(pv[dt]*vb_hf)
 * 0-byte bitwise EXACT, strict 4-slot HVX legal (never vmpy + 2 vmem). */
static inline void dsa_merge_first8_asm(const uint16_t * pv_p, HVX_Vector * oa0, HVX_Vector * oa1, HVX_Vector vb_hf) {
    /* Caller sets m0 = OXN_TILE_BYTES (2048 B). */
    register HVX_Vector r_b asm("v0") = vb_hf;
    asm volatile(
        "{ v4 = vmem(%[pvp]++m0) }\n\t"
        "{ v5 = vmem(%[pvp]++m0) }\n\t"
        "{ v11:10.qf32 = vmpy(v4.hf, v0.hf); v4 = vmem(%[pvp]++m0) }\n\t"
        "{ v13:12.qf32 = vmpy(v5.hf, v0.hf); v5 = vmem(%[pvp]++m0) }\n\t"
        "{ vmem(%[o0p]+#0) = v10 }\n\t"
        "{ vmem(%[o1p]+#0) = v11 }\n\t"
        "{ v15:14.qf32 = vmpy(v4.hf, v0.hf); v4 = vmem(%[pvp]++m0); vmem(%[o0p]+#1) = v12 }\n\t"
        "{ v17:16.qf32 = vmpy(v5.hf, v0.hf); v5 = vmem(%[pvp]++m0); vmem(%[o1p]+#1) = v13 }\n\t"
        "{ vmem(%[o0p]+#2) = v14 }\n\t"
        "{ vmem(%[o1p]+#2) = v15 }\n\t"
        "{ v11:10.qf32 = vmpy(v4.hf, v0.hf); v4 = vmem(%[pvp]++m0); vmem(%[o0p]+#3) = v16 }\n\t"
        "{ v13:12.qf32 = vmpy(v5.hf, v0.hf); v5 = vmem(%[pvp]++m0); vmem(%[o1p]+#3) = v17 }\n\t"
        "{ vmem(%[o0p]+#4) = v10 }\n\t"
        "{ vmem(%[o1p]+#4) = v11 }\n\t"
        "{ v15:14.qf32 = vmpy(v4.hf, v0.hf); vmem(%[o0p]+#5) = v12 }\n\t"
        "{ v17:16.qf32 = vmpy(v5.hf, v0.hf); vmem(%[o1p]+#5) = v13 }\n\t"
        "{ vmem(%[o0p]+#6) = v14 }\n\t"
        "{ vmem(%[o1p]+#6) = v15 }\n\t"
        "{ vmem(%[o0p]+#7) = v16 }\n\t"
        "{ vmem(%[o1p]+#7) = v17 }\n\t"
        : [pvp]"+r"(pv_p)
        : [o0p]"r"(oa0), [o1p]"r"(oa1), "v"(r_b)
        : "v4", "v5", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "m0", "memory"
    );
}

/* Wave E48: 33-packet 0-spill fused-vsplat 8-tile HVX merge (strict gap>=2, down from 37 pkts). */
static inline void dsa_merge_muladd8_asm(const uint16_t * pv_p, HVX_Vector * oa0, HVX_Vector * oa1,
                                         uint32_t bhf_u, uint32_t a0_u, uint32_t a1_u, HVX_Vector vzero) {
    register HVX_Vector r_zero asm("v30") = vzero;
    asm volatile(
        "{ v0 = vmem(%[pvp]++m0); v1 = vsplat(%[ra1]); v2 = vsplat(%[ra0]) }\n\t"
        "{ v3 = vsplat(%[rb]); v4 = vmem(%[o0p]+#3) }\n\t"
        "{ v5 = vmem(%[pvp]++m0); v6.qf32 = vadd(v2.sf, v30.sf) }\n\t"
        "{ v2.qf32 = vadd(v1.sf, v30.sf); v7 = vmem(%[o1p]+#1); v9:8.qf32 = vmpy(v0.hf, v3.hf) }\n\t"
        "{ v10 = vmem(%[pvp]++m0); v1:0.qf32 = vmpy(v5.hf, v3.hf) }\n\t"
        "{ v5 = vmem(%[o0p]+#2); v11.qf32 = vmpy(v7.qf32, v2.qf32) }\n\t"
        "{ v7 = vmem(%[pvp]++m0); v12.qf32 = vmpy(v4.qf32, v6.qf32) }\n\t"
        "{ v4 = vmem(%[o0p]+#0); v13.qf32 = vadd(v11.qf32, v1.qf32); v14.qf32 = vmpy(v5.qf32, v6.qf32) }\n\t"
        "{ v5 = vmem(%[pvp]++m0); v17:16.qf32 = vmpy(v7.hf, v3.hf) }\n\t"
        "{ v7 = vmem(%[o1p]+#0); vmem(%[o1p]+#1) = v13; v11.qf32 = vmpy(v4.qf32, v6.qf32) }\n\t"
        "{ v4 = vmem(%[pvp]++m0); v13.qf32 = vadd(v12.qf32, v16.qf32); v19:18.qf32 = vmpy(v5.hf, v3.hf) }\n\t"
        "{ v5 = vmem(%[o0p]+#5); v12.qf32 = vadd(v11.qf32, v8.qf32); v15.qf32 = vmpy(v7.qf32, v2.qf32) }\n\t"
        "{ v7 = vmem(%[pvp]++m0); v21:20.qf32 = vmpy(v4.hf, v3.hf); vmem(%[o0p]+#3) = v13 }\n\t"
        "{ v4 = vmem(%[o1p]+#2); v11.qf32 = vadd(v15.qf32, v9.qf32); vmem(%[o0p]+#0) = v12 }\n\t"
        "{ v12 = vmem(%[pvp]++m0); v9:8.qf32 = vmpy(v7.hf, v3.hf) }\n\t"
        "{ v7 = vmem(%[o1p]+#5); vmem(%[o1p]+#0) = v11; v23:22.qf32 = vmpy(v10.hf, v3.hf) }\n\t"
        "{ v10 = vmem(%[o0p]+#1); v11.qf32 = vmpy(v4.qf32, v2.qf32) }\n\t"
        "{ v4 = vmem(%[o0p]+#6); v13.qf32 = vadd(v14.qf32, v22.qf32); v15.qf32 = vmpy(v7.qf32, v2.qf32) }\n\t"
        "{ v7.qf32 = vadd(v11.qf32, v23.qf32); v14 = vmem(%[o1p]+#4); v24.qf32 = vmpy(v5.qf32, v6.qf32) }\n\t"
        "{ v5 = vmem(%[o1p]+#7); v23:22.qf32 = vmpy(v12.hf, v3.hf); v11.qf32 = vadd(v15.qf32, v21.qf32) }\n\t"
        "{ v3 = vmem(%[o1p]+#6); v12.qf32 = vadd(v24.qf32, v20.qf32); vmem(%[o1p]+#2) = v7 }\n\t"
        "{ v7 = vmem(%[o0p]+#7); vmem(%[o0p]+#2) = v13; v15.qf32 = vmpy(v10.qf32, v6.qf32) }\n\t"
        "{ v10 = vmem(%[o0p]+#4); vmem(%[o0p]+#5) = v12; v13.qf32 = vmpy(v3.qf32, v2.qf32) }\n\t"
        "{ v3 = vmem(%[o1p]+#3); v12.qf32 = vadd(v15.qf32, v0.qf32); v20.qf32 = vmpy(v5.qf32, v2.qf32) }\n\t"
        "{ v0.qf32 = vmpy(v14.qf32, v2.qf32); v1.qf32 = vadd(v13.qf32, v9.qf32); vmem(%[o1p]+#5) = v11 }\n\t"
        "{ vmem(%[o0p]+#1) = v12; v5.qf32 = vadd(v20.qf32, v23.qf32); v11.qf32 = vmpy(v7.qf32, v6.qf32) }\n\t"
        "{ v7.qf32 = vadd(v0.qf32, v19.qf32); v12.qf32 = vmpy(v10.qf32, v6.qf32); vmem(%[o1p]+#6) = v1 }\n\t"
        "{ vmem(%[o1p]+#7) = v5; v0.qf32 = vadd(v11.qf32, v22.qf32); v1.qf32 = vmpy(v4.qf32, v6.qf32) }\n\t"
        "{ vmem(%[o1p]+#4) = v7; v4.qf32 = vadd(v12.qf32, v18.qf32); v5.qf32 = vmpy(v3.qf32, v2.qf32) }\n\t"
        "{ v2.qf32 = vadd(v1.qf32, v8.qf32); vmem(%[o0p]+#7) = v0 }\n\t"
        "{ v0.qf32 = vadd(v5.qf32, v17.qf32); vmem(%[o0p]+#4) = v4 }\n\t"
        "{ vmem(%[o0p]+#6) = v2 }\n\t"
        "{ vmem(%[o1p]+#3) = v0 }\n\t"
        : [pvp]"+r"(pv_p)
        : [o0p]"r"(oa0), [o1p]"r"(oa1), [rb]"r"(bhf_u), [ra0]"r"(a0_u), [ra1]"r"(a1_u), "v"(r_zero)
        : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",
          "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21",
          "v22", "v23", "v24", "m0", "memory"
    );
}

static __attribute__((noinline)) void dsa_merge_body(const struct dsa_merge_job * j, uint32_t tid, uint32_t nw) {
    const uint32_t r0 = (nw == 4u) ? ((j->r_qb * tid) >> 2) : ((j->r_qb * tid) / nw);
    const uint32_t r1 = (nw == 4u) ? ((j->r_qb * (tid + 1u)) >> 2) : ((j->r_qb * (tid + 1u)) / nw);
    if (r1 <= r0) return;

    const HVX_Vector zero = Q6_V_vzero();
    const HVX_Vector one  = hvx_vec_splat_f32(1.0f);

    if (j->first_kb) {
        for (uint32_t rt = r0; rt < r1; ++rt) {
            HVX_Vector vm_b = j->m_blk_v[rt];
            HVX_Vector vl_b = j->l_blk_v[rt];
            HVX_VectorPred hb = Q6_Q_vcmp_gt_VsfVsf(vl_b, zero);
            HVX_Vector vb = Q6_V_vmux_QVV(hb, one, zero);
            j->m_run_v[rt] = vm_b;
            j->l_run_v[rt] = vl_b;
            if (j->compute_inv_l) j->inv_l_v[rt] = dsa_rcp_pos_f32(vl_b);
            j->ab_vtcm[2u * rt + 1u] = hvx_vec_f32_to_f16(vb, vb);
        }

        asm volatile("m0 = %0" :: "r"(OXN_TILE_BYTES) : "m0");
        for (uint32_t rt = r0; rt < r1; ++rt) {
            const uint32_t * b_hf_ptr = (const uint32_t *)&j->ab_vtcm[2u * rt + 1u];
            const uint16_t * rt_pv    = j->pv_tiles + (size_t)rt * OXN_DSA_ND * OXN_TILE_ELMS;
            HVX_Vector * rt_oa        = j->o_acc + (size_t)rt * 32u * OXN_DSA_ND;
            for (uint32_t v_idx = 0u; v_idx < 16u; ++v_idx) {
                const uint32_t bhf_u = b_hf_ptr[v_idx];
                HVX_Vector * oa0 = rt_oa + (size_t)(v_idx * 2u) * OXN_DSA_ND;
                HVX_Vector * oa1 = oa0 + OXN_DSA_ND;
                if (bhf_u == 0u) {
                    for (uint32_t dt = 0u; dt < OXN_DSA_ND; ++dt) {
                        oa0[dt] = zero;
                        oa1[dt] = zero;
                    }
                    continue;
                }
                const HVX_Vector vb_hf   = Q6_V_vsplat_R((int32_t)bhf_u);
                const uint16_t * pv_p    = rt_pv + (size_t)v_idx * 64u;
                dsa_merge_first8_asm(pv_p, oa0, oa1, vb_hf);
            }
        }
        return;
    }

    HVX_Vector * restrict m_run_p = j->m_run_v;
    const HVX_Vector * restrict m_blk_p = j->m_blk_v;
    HVX_Vector * restrict l_run_p = j->l_run_v;
    const HVX_Vector * restrict l_blk_p = j->l_blk_v;
    HVX_Vector * restrict ab_p = j->ab_vtcm;
    HVX_Vector * restrict inv_l_p = j->inv_l_v;
    const int do_inv = j->compute_inv_l;
    for (uint32_t rt = r0; rt < r1; ++rt) {
        HVX_Vector vm_r = m_run_p[rt];
        HVX_Vector vm_b = m_blk_p[rt];
        HVX_Vector vl_r = l_run_p[rt];
        HVX_Vector vl_b = l_blk_p[rt];

        HVX_VectorPred hb = Q6_Q_vcmp_gt_VsfVsf(vl_b, zero);
        HVX_VectorPred hr = Q6_Q_vcmp_gt_VsfVsf(vl_r, zero);
        HVX_Vector vm_n = Q6_V_vmux_QVV(hb, Q6_V_vmux_QVV(hr, Q6_Vsf_vmax_VsfVsf(vm_r, vm_b), vm_b), vm_r);

        HVX_VectorPair eab = dsa_exp2_neg_pair_f32(
            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vm_r, vm_n)),
            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vm_b, vm_n)), 127);

        HVX_Vector va = Q6_V_vmux_QVV(hb, Q6_V_vmux_QVV(hr, Q6_V_lo_W(eab), zero), one);
        HVX_Vector vb = Q6_V_vmux_QVV(hb, Q6_V_vmux_QVV(hr, Q6_V_hi_W(eab), one),  zero);

        HVX_Vector vl_n = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                              Q6_Vqf32_vmpy_VsfVsf(va, vl_r), Q6_Vqf32_vmpy_VsfVsf(vb, vl_b)));
        m_run_p[rt] = vm_n;
        l_run_p[rt] = vl_n;
        if (do_inv) inv_l_p[rt] = dsa_rcp_pos_f32(vl_n);
        ab_p[2u * rt + 0u] = va;
        ab_p[2u * rt + 1u] = hvx_vec_f32_to_f16(vb, vb);
    }

    asm volatile("m0 = %0" :: "r"(OXN_TILE_BYTES) : "m0");
    for (uint32_t rt = r0; rt < r1; ++rt) {
        const uint64_t * a64_ptr  = (const uint64_t *)&j->ab_vtcm[2u * rt + 0u];
        const uint32_t * b_hf_ptr = (const uint32_t *)&j->ab_vtcm[2u * rt + 1u];
        const uint16_t * rt_pv    = j->pv_tiles + (size_t)rt * OXN_DSA_ND * OXN_TILE_ELMS;
        HVX_Vector * rt_oa        = j->o_acc + (size_t)rt * 32u * OXN_DSA_ND;
        const uint64_t one_pair   = 0x3f8000003f800000ull;
        uint64_t a01 = a64_ptr[0];
        uint32_t bhf_u = b_hf_ptr[0];
        for (uint32_t v_idx = 0u; v_idx < 16u; ++v_idx) {
            const uint64_t cur_a = a01;
            const uint32_t cur_b = bhf_u;
            if (v_idx + 1u < 16u) {
                a01 = a64_ptr[v_idx + 1u];
                bhf_u = b_hf_ptr[v_idx + 1u];
            }
            const uint32_t a0_u = (uint32_t)cur_a;
            const uint32_t a1_u = (uint32_t)(cur_a >> 32);
            const uint16_t * pv_p = rt_pv + (size_t)v_idx * 64u;
            HVX_Vector * oa0      = rt_oa + (size_t)(v_idx * 2u) * OXN_DSA_ND;
            HVX_Vector * oa1      = oa0 + OXN_DSA_ND;
            if (__builtin_expect(cur_a != one_pair, 1)) {
                dsa_merge_muladd8_asm(pv_p, oa0, oa1, cur_b, a0_u, a1_u, zero);
            } else if (cur_b != 0u) {
                dsa_merge_add8_asm(pv_p, oa0, oa1, cur_b);
            }
        }
    }
}

static __attribute__((noinline)) void dsa_merge_worker(void * arg, uint32_t tid, uint32_t nw) {
    const struct dsa_merge_job * j = (const struct dsa_merge_job *)arg;
    dsa_merge_body(j, tid, nw);
    if (j->also_prep_q) {
        dsa_prep_q_worker((void *)&j->pq_job, tid, nw);
    }
}

/* =========================================================================
 * HVX Worker 6: Epilogue (Vqf32 O_acc * inv_l -> row-major FP16 O[bq,16,256])
 * ========================================================================= */
struct dsa_epilogue_job {
    const HVX_Vector * o_acc;
    const HVX_Vector * inv_l_v;
    uint16_t         * o_out;
    uint32_t           bq;
};

static __attribute__((noinline)) void dsa_epilogue_worker(void * arg, uint32_t tid, uint32_t nw) {
    const struct dsa_epilogue_job * j = (const struct dsa_epilogue_job *)arg;
    const uint32_t total = j->bq * OXN_DSA_HQ;
    const uint32_t start = (nw == 4u) ? ((total * tid) >> 2) : ((total * tid) / nw);
    const uint32_t end   = (nw == 4u) ? ((total * (tid + 1u)) >> 2) : ((total * (tid + 1u)) / nw);
    if (end <= start) return;

    const uint32_t * inv_l_ptr = (const uint32_t *)j->inv_l_v;
    const HVX_Vector zero      = Q6_V_vzero();
    for (uint32_t m = start; m < end; ++m) {
        const HVX_Vector v_inv_q = Q6_Vqf32_vadd_VsfVsf(Q6_V_vsplat_R((int32_t)inv_l_ptr[m]), zero);
        const HVX_Vector * src   = j->o_acc + (size_t)m * OXN_DSA_ND;
        uint16_t * dst           = j->o_out + (size_t)m * OXN_DSA_D;
        register HVX_Vector r_inv asm("v0") = v_inv_q;
        asm volatile(
            "{ v2 = vmem(%[s]+#0) }\n\t"
            "{ v3 = vmem(%[s]+#1) }\n\t"
            "{ v4 = vmem(%[s]+#2); v8.qf32 = vmpy(v2.qf32, v0.qf32) }\n\t"
            "{ v5 = vmem(%[s]+#3); v9.qf32 = vmpy(v3.qf32, v0.qf32) }\n\t"
            "{ v6 = vmem(%[s]+#4); v10.qf32 = vmpy(v4.qf32, v0.qf32); v12.hf = v9:8.qf32 }\n\t"
            "{ v7 = vmem(%[s]+#5); v11.qf32 = vmpy(v5.qf32, v0.qf32); v12.h = vdeal(v12.h) }\n\t"
            "{ v2 = vmem(%[s]+#6); v8.qf32 = vmpy(v6.qf32, v0.qf32); vmem(%[d]+#0) = v12 }\n\t"
            "{ v3 = vmem(%[s]+#7); v9.qf32 = vmpy(v7.qf32, v0.qf32); v13.hf = v11:10.qf32 }\n\t"
            "{ v13.h = vdeal(v13.h) }\n\t"
            "{ v10.qf32 = vmpy(v2.qf32, v0.qf32); v14.hf = v9:8.qf32; vmem(%[d]+#1) = v13 }\n\t"
            "{ v11.qf32 = vmpy(v3.qf32, v0.qf32); v14.h = vdeal(v14.h) }\n\t"
            "{ v15.hf = v11:10.qf32; vmem(%[d]+#2) = v14 }\n\t"
            "{ v15.h = vdeal(v15.h) }\n\t"
            "{ vmem(%[d]+#3) = v15 }\n\t"
            :
            : [s]"r"(src), [d]"r"(dst), "v"(r_inv)
            : "v2", "v3", "v4", "v5", "v6", "v7",
              "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "memory"
        );
    }
}

/* =========================================================================
 * Tiled streaming OXN_OP_DSA (nkv_eff in (4096, 65535])
 *   Phase 1: Stream idx_K in 2048-key chunks with exact streaming Top-2048
 *            merge (ascending global key-index tie-break, 0 ULP diff).
 *   Phase 2: Stream ONLY active 256-key K/V blocks in double-buffered
 *            up-to-2048-key chunks, reusing the exact HMX+HVX attention loop.
 * ========================================================================= */
struct dsa_pack_idxk_job {
    const uint16_t * idxk_raw;
    uint16_t       * idxk_wt;
    uint32_t         ck;
};

static __attribute__((noinline)) void dsa_pack_idxk_worker(void * arg, uint32_t tid, uint32_t nw) {
    const struct dsa_pack_idxk_job * j = (const struct dsa_pack_idxk_job *)arg;
    const uint32_t total_pairs = OXN_DSA_BK >> 1; /* 128 */
    const uint32_t p0 = (nw == 4u) ? (tid << 5) : ((total_pairs * tid) / nw);
    const uint32_t p1 = (nw == 4u) ? ((tid + 1u) << 5) : ((total_pairs * (tid + 1u)) / nw);
    if (p1 <= p0) return;

    const uint32_t r0 = p0 * 2u;
    const uint32_t r1 = p1 * 2u;
    const uint32_t cb = (j->ck + OXN_DSA_BK - 1u) / OXN_DSA_BK;
    const size_t idxk_wt_blk_elms = (size_t)OXN_DSA_CK * OXN_DSA_NI * OXN_TILE_ELMS;
    for (uint32_t bi = 0u; bi < cb; ++bi) {
        const uint32_t k0 = bi * OXN_DSA_BK;
        const uint32_t bk = (j->ck - k0 > OXN_DSA_BK) ? OXN_DSA_BK : (j->ck - k0);
        uint16_t * dst = j->idxk_wt + (size_t)bi * idxk_wt_blk_elms;
        hmx_interleave_rows_to_tiles((__fp16 *)dst,
                                     (const __fp16 *)(j->idxk_raw + (size_t)k0 * OXN_DSA_D_IDX),
                                     bk, OXN_DSA_D_IDX, OXN_DSA_D_IDX, r0, r1);
        hvx_gather_sync(dst);
    }
}

struct dsa_pack_kv_batch_job {
    const uint16_t * k_raw_base;
    const uint16_t * v_raw_base;
    uint16_t       * k_wt_base;
    uint16_t       * v_wt_base;
    uint16_t         bks[OXN_DSA_STR_CHUNK_BK];
    uint32_t         cb;
};

static __attribute__((noinline)) void dsa_pack_kv_batch_worker(void * arg, uint32_t tid, uint32_t nw) {
    const struct dsa_pack_kv_batch_job * j = (const struct dsa_pack_kv_batch_job *)arg;
    const uint32_t total_pairs = OXN_DSA_BK >> 1; /* 128 */
    const uint32_t p0 = (nw == 4u) ? (tid << 5) : ((total_pairs * tid) / nw);
    const uint32_t p1 = (nw == 4u) ? ((tid + 1u) << 5) : ((total_pairs * (tid + 1u)) / nw);
    if (p1 <= p0) return;

    const uint32_t r0 = p0 * 2u;
    const uint32_t r1 = p1 * 2u;
    const HVX_Vector vzero = Q6_V_vzero();
    const size_t kv_raw_blk_elms = (size_t)OXN_DSA_BK * OXN_DSA_D;
    const size_t kv_wt_blk_elms  = (size_t)OXN_DSA_CK * OXN_DSA_ND * OXN_TILE_ELMS;
    const size_t dt_stride       = (size_t)OXN_DSA_CK * OXN_TILE_ELMS;

    for (uint32_t bi = 0u; bi < j->cb; ++bi) {
        const uint32_t bk      = j->bks[bi];
        const uint16_t * k_raw = j->k_raw_base + (size_t)bi * kv_raw_blk_elms;
        const uint16_t * v_raw = j->v_raw_base + (size_t)bi * kv_raw_blk_elms;
        uint16_t * k_wt        = j->k_wt_base + (size_t)bi * kv_wt_blk_elms;
        uint16_t * v_wt        = j->v_wt_base + (size_t)bi * kv_wt_blk_elms;
        hmx_interleave_rows_to_tiles((__fp16 *)k_wt, (const __fp16 *)k_raw,
                                     bk, OXN_DSA_D, OXN_DSA_D, r0, r1);
        hvx_gather_sync(k_wt);
        for (uint32_t r = r0; r < r1; r += 2u) {
            const uint32_t ct    = r >> 5;
            const uint32_t v_idx = (r & 31u) >> 1;
            const uint16_t * vp0 = (r < bk) ? (v_raw + (size_t)r * OXN_DSA_D) : NULL;
            const uint16_t * vp1 = (r + 1u < bk) ? (v_raw + (size_t)(r + 1u) * OXN_DSA_D) : NULL;
            uint16_t * dst       = v_wt + (size_t)ct * OXN_TILE_ELMS + (size_t)v_idx * 64u;
            for (uint32_t i = 0u; i < 4u; ++i) {
                HVX_Vector v0 = vp0 ? hvx_vmem(vp0 + (size_t)i * 64u) : vzero;
                HVX_Vector v1 = vp1 ? hvx_vmem(vp1 + (size_t)i * 64u) : vzero;
                HVX_VectorPair vp = Q6_W_vshuff_VVR(v1, v0, -2);
                hvx_vmem(dst + (size_t)(2u * i + 0u) * dt_stride) = Q6_V_lo_W(vp);
                hvx_vmem(dst + (size_t)(2u * i + 1u) * dt_stride) = Q6_V_hi_W(vp);
            }
        }
    }
}

static __attribute__((noinline)) void dsa_topk_stats_khi_2048(
    const HVX_Vector * best_in,
    HVX_Vector * key_out,
    HVX_Vector * khi_out,
    int32_t * out_min,
    int32_t * out_max,
    uint32_t * out_gt0,
    uint32_t * out_eq0)
{
    const HVX_Vector vzero = Q6_V_vzero();
    const HVX_Vector v_one = Q6_V_vsplat_R(1);
    HVX_Vector vmin  = Q6_V_vsplat_R(0x7fffffff);
    HVX_Vector vmax  = Q6_V_vsplat_R((int32_t)0x80000000u);
    HVX_Vector c_gt0 = vzero;
    HVX_Vector c_eq0 = vzero;
    #pragma clang loop unroll(disable)
    for (uint32_t pi = 0u; pi < 32u; ++pi) {
        const HVX_Vector ka = best_in[2u * pi + 0u];
        const HVX_Vector kb = best_in[2u * pi + 1u];
        key_out[2u * pi + 0u] = ka;
        key_out[2u * pi + 1u] = kb;
        khi_out[pi] = Q6_Vh_vshuffo_VhVh(kb, ka);
        vmin  = Q6_Vw_vmin_VwVw(vmin, Q6_Vw_vmin_VwVw(ka, kb));
        vmax  = Q6_Vw_vmax_VwVw(vmax, Q6_Vw_vmax_VwVw(ka, kb));
        c_gt0 = Q6_Vw_vadd_VwVw(c_gt0, Q6_V_vand_QV(Q6_Q_vcmp_gt_VwVw(ka, vzero), v_one));
        c_gt0 = Q6_Vw_vadd_VwVw(c_gt0, Q6_V_vand_QV(Q6_Q_vcmp_gt_VwVw(kb, vzero), v_one));
        c_eq0 = Q6_Vw_vadd_VwVw(c_eq0, Q6_V_vand_QV(Q6_Q_vcmp_eq_VwVw(ka, vzero), v_one));
        c_eq0 = Q6_Vw_vadd_VwVw(c_eq0, Q6_V_vand_QV(Q6_Q_vcmp_eq_VwVw(kb, vzero), v_one));
    }
    *out_min = (int32_t)Q6_R_vextract_VR(dsa_hmin_i32(vmin), 0);
    *out_max = (int32_t)Q6_R_vextract_VR(dsa_hmax_i32(vmax), 0);
    *out_gt0 = dsa_hsum_i32(c_gt0);
    *out_eq0 = dsa_hsum_i32(c_eq0);
}

struct dsa_topk_stream_job {
    const uint16_t * idx_s_tiles;  /* [R_idx][64] */
    const float    * proj_raw;     /* [bq, 4] */
    HVX_Vector     * score_buf;    /* [7][192] */
    uint8_t        * sel_mask_buf; /* [7][4096] */
    HVX_Vector     * best_key;     /* [16][64] (int32_t[16][2048]) */
    uint16_t       * best_idx;     /* [16][2048] */
    uint32_t         t0;
    uint32_t         bq;
    uint32_t         q_pos0;
    uint32_t         nkv;
    uint32_t         top_k;
    uint32_t         k0;
    uint32_t         ck;
    int              is_first;
};

static __attribute__((noinline)) void dsa_topk_stream_worker(void * arg, uint32_t tid, uint32_t nw) {
    const struct dsa_topk_stream_job * j = (const struct dsa_topk_stream_job *)arg;
    const uint32_t eff_nw = (nw > OXN_DSA_MAX_TOPK_WORKERS) ? OXN_DSA_MAX_TOPK_WORKERS : nw;
    if (tid >= eff_nw) return;

    const uint32_t ti0 = (j->bq * tid) / eff_nw;
    const uint32_t ti1 = (j->bq * (tid + 1u)) / eff_nw;
    if (ti1 <= ti0) return;

    HVX_Vector * key_buf = j->score_buf + (size_t)tid * ((OXN_DSA_MAX_N / 32u) + (OXN_DSA_MAX_N / 64u));
    HVX_Vector * khi_buf = key_buf + (OXN_DSA_MAX_N / 32u);
    uint8_t * sel_mask   = j->sel_mask_buf + (size_t)tid * OXN_DSA_MAX_N;
    const uint32_t top_k = j->top_k;
    uint8_t dummy_blk[DSA_MAX_N_KBLK];

    for (uint32_t ti = ti0; ti < ti1; ++ti) {
        uint32_t n_keys = j->q_pos0 + j->t0 + ti + 1u;
        if (n_keys > j->nkv) n_keys = j->nkv;
        if (n_keys <= top_k || j->k0 >= n_keys) continue;

        const uint32_t ck = (n_keys - j->k0 > j->ck) ? j->ck : (n_keys - j->k0);
        const uint32_t n_vec_c = (ck + 31u) >> 5;
        const uint32_t n_hi_c  = (n_vec_c + 1u) >> 1;
        const uint32_t rt_idx  = ti >> 3;
        const uint32_t v_idx_0 = (ti & 7u) * 2u;
        const uint16_t * idx_s_rt = j->idx_s_tiles + (size_t)rt_idx * 64u * OXN_TILE_ELMS;
        const float * proj_tok = j->proj_raw + (size_t)ti * OXN_DSA_IH;
        HVX_Vector * best_key_tok = j->best_key + (size_t)ti * 64u;
        uint16_t * best_idx_tok   = j->best_idx + (size_t)ti * OXN_DSA_TOPK;

        if (j->is_first) {
            int32_t dummy_min = 0, dummy_max = 0;
            uint32_t dummy_gt0 = 0u, dummy_eq0 = 0u;
            dsa_topk_build_keys(idx_s_rt, v_idx_0, proj_tok,
                                best_key_tok, khi_buf, OXN_DSA_TOPK, 64u,
                                &dummy_min, &dummy_max, &dummy_gt0, &dummy_eq0);
            uint16_t id0[64] __attribute__((aligned(128)));
            for (uint32_t i = 0u; i < 64u; ++i) id0[i] = (uint16_t)i;
            HVX_Vector v_id = *(const HVX_Vector *)id0;
            const HVX_Vector v_64 = Q6_Vh_vsplat_R(64);
            HVX_Vector * bi_v = (HVX_Vector *)best_idx_tok;
            for (uint32_t vi = 0u; vi < 32u; ++vi) {
                bi_v[vi] = v_id;
                v_id = Q6_Vh_vadd_VhVh(v_id, v_64);
            }
            continue;
        }

        int32_t b_min = 0, b_max = 0, c_min = 0, c_max = 0;
        uint32_t b_gt0 = 0u, b_eq0 = 0u, c_gt0 = 0u, c_eq0 = 0u;
        dsa_topk_stats_khi_2048(best_key_tok, key_buf, khi_buf, &b_min, &b_max, &b_gt0, &b_eq0);
        dsa_topk_build_keys(idx_s_rt, v_idx_0, proj_tok,
                            key_buf + 64u, khi_buf + 32u, ck, n_vec_c,
                            &c_min, &c_max, &c_gt0, &c_eq0);
        /* Every key in best_idx has strictly smaller global index than j->k0,
         * so equal keys in the new chunk always lose tie-breaks. */
        if (c_max <= b_min) continue;

        const int32_t min_k  = (b_min < c_min) ? b_min : c_min;
        const int32_t max_k  = (b_max > c_max) ? b_max : c_max;
        const uint32_t gt0   = b_gt0 + c_gt0;
        const uint32_t eq0   = b_eq0 + c_eq0;
        const uint32_t n_tot = OXN_DSA_TOPK + ck;
        const uint32_t n_vec = 64u + n_vec_c;
        const uint32_t n_hi  = 32u + n_hi_c;

        int32_t thr_k = 0;
        uint32_t n_gt = 0u;
        if (gt0 < top_k && gt0 + eq0 >= top_k) {
            thr_k = 0;
            n_gt  = gt0;
        } else {
            uint32_t lo_u, hi_u, n_gt_hi;
            const uint32_t min_u = (uint32_t)min_k ^ 0x80000000u;
            const uint32_t max_u = (uint32_t)max_k ^ 0x80000000u;
            if (gt0 >= top_k) {
                lo_u    = (min_u > 0x80000001u) ? min_u : 0x80000001u;
                hi_u    = max_u;
                n_gt_hi = 0u;
            } else {
                lo_u    = min_u;
                hi_u    = (gt0 + eq0 == 0u) ? max_u : 0x7fffffffu;
                n_gt_hi = gt0 + eq0;
            }
            uint32_t thr_hi_u = 0u, n_gt_h = 0u;
            dsa_topk_search_hi16(khi_buf, n_hi, top_k, lo_u >> 16, hi_u >> 16, n_gt_hi, &thr_hi_u, &n_gt_h);
            dsa_topk_resolve_bucket(key_buf, khi_buf, n_tot, n_vec, top_k, thr_hi_u, n_gt_h, &thr_k, &n_gt);
        }
        (void)dsa_topk_emit_mask_b(key_buf, khi_buf, sel_mask, dummy_blk, n_tot, n_vec, top_k, thr_k, n_gt);

        /* Pure HVX+L1D branchless stable forward compaction (0 scalar VTCM loads/stores,
         * 0 ctzll mispredicts!). Preserves strictly ascending best_idx order; <= 896 B stack. */
        uint64_t s_l1[16]    __attribute__((aligned(128)));
        uint16_t i_l1[64]    __attribute__((aligned(128)));
        int32_t  k_l1[32]    __attribute__((aligned(128)));
        int32_t  bk_buf[64]  __attribute__((aligned(128)));
        uint16_t bi_buf[128] __attribute__((aligned(128)));
        const HVX_Vector * sel_v = (const HVX_Vector *)sel_mask;
        const HVX_Vector * bi_in = (const HVX_Vector *)best_idx_tok;
        HVX_Vector * bk_out_v    = best_key_tok;
        HVX_Vector * bi_out_v    = (HVX_Vector *)best_idx_tok;
        uint32_t bk_n = 0u, bk_vec = 0u;
        uint32_t bi_n = 0u, bi_vec = 0u;

        for (uint32_t g = 0u; g < 16u; ++g) {
            *(HVX_Vector *)s_l1 = sel_v[g];
            for (uint32_t q = 0u; q < 2u; ++q) {
                uint64_t any_s = s_l1[q * 8u] | s_l1[q * 8u + 1u] | s_l1[q * 8u + 2u] | s_l1[q * 8u + 3u]
                               | s_l1[q * 8u + 4u] | s_l1[q * 8u + 5u] | s_l1[q * 8u + 6u] | s_l1[q * 8u + 7u];
                if (!any_s) continue;
                *(HVX_Vector *)i_l1 = bi_in[g * 2u + q];
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    *(HVX_Vector *)k_l1 = key_buf[g * 4u + q * 2u + sub];
                    for (uint32_t w = 0u; w < 4u; ++w) {
                        const uint64_t m = s_l1[q * 8u + sub * 4u + w];
                        if (!m) continue;
                        const uint32_t i0  = sub * 32u + w * 8u;
                        const uint32_t k0w = w * 8u;
                        if (m == ~0ull) {
                            for (uint32_t b = 0u; b < 8u; ++b) {
                                bk_buf[bk_n + b] = k_l1[k0w + b];
                                bi_buf[bi_n + b] = i_l1[i0 + b];
                            }
                            bk_n += 8u;
                            bi_n += 8u;
                        } else {
                            uint32_t lo = (uint32_t)m;
                            uint32_t hi = (uint32_t)(m >> 32);
                            for (uint32_t b = 0u; b < 4u; ++b) {
                                const uint32_t keep = lo & 1u;
                                lo >>= 8;
                                bk_buf[bk_n] = k_l1[k0w + b];
                                bi_buf[bi_n] = i_l1[i0 + b];
                                bk_n += keep;
                                bi_n += keep;
                            }
                            for (uint32_t b = 4u; b < 8u; ++b) {
                                const uint32_t keep = hi & 1u;
                                hi >>= 8;
                                bk_buf[bk_n] = k_l1[k0w + b];
                                bi_buf[bi_n] = i_l1[i0 + b];
                                bk_n += keep;
                                bi_n += keep;
                            }
                        }
                        if (bk_n >= 32u && bk_vec < 64u) {
                            bk_out_v[bk_vec++] = *(const HVX_Vector *)bk_buf;
                            const uint32_t rem = bk_n - 32u;
                            for (uint32_t t = 0u; t < rem; ++t) bk_buf[t] = bk_buf[32u + t];
                            bk_n = rem;
                        }
                        if (bi_n >= 64u && bi_vec < 32u) {
                            bi_out_v[bi_vec++] = *(const HVX_Vector *)bi_buf;
                            const uint32_t rem = bi_n - 64u;
                            for (uint32_t t = 0u; t < rem; ++t) bi_buf[t] = bi_buf[64u + t];
                            bi_n = rem;
                        }
                    }
                }
            }
        }
        const uint32_t n_grp_c = (ck + 127u) >> 7;
        for (uint32_t g = 0u; g < n_grp_c && bk_vec < 64u; ++g) {
            *(HVX_Vector *)s_l1 = sel_v[16u + g];
            for (uint32_t q = 0u; q < 2u && bk_vec < 64u; ++q) {
                uint64_t any_s = s_l1[q * 8u] | s_l1[q * 8u + 1u] | s_l1[q * 8u + 2u] | s_l1[q * 8u + 3u]
                               | s_l1[q * 8u + 4u] | s_l1[q * 8u + 5u] | s_l1[q * 8u + 6u] | s_l1[q * 8u + 7u];
                if (!any_s) continue;
                for (uint32_t sub = 0u; sub < 2u && bk_vec < 64u; ++sub) {
                    const uint32_t c_base = g * 128u + q * 64u + sub * 32u;
                    if (c_base >= ck) break;
                    *(HVX_Vector *)k_l1 = key_buf[64u + g * 4u + q * 2u + sub];
                    for (uint32_t w = 0u; w < 4u && bk_vec < 64u; ++w) {
                        const uint64_t m = s_l1[q * 8u + sub * 4u + w];
                        if (!m) continue;
                        const uint32_t idx_base = j->k0 + c_base + w * 8u;
                        const uint32_t k0w = w * 8u;
                        if (m == ~0ull && c_base + w * 8u + 8u <= ck) {
                            for (uint32_t b = 0u; b < 8u; ++b) {
                                bk_buf[bk_n + b] = k_l1[k0w + b];
                                bi_buf[bi_n + b] = (uint16_t)(idx_base + b);
                            }
                            bk_n += 8u;
                            bi_n += 8u;
                        } else if (c_base + w * 8u + 8u <= ck) {
                            uint32_t lo = (uint32_t)m;
                            uint32_t hi = (uint32_t)(m >> 32);
                            for (uint32_t b = 0u; b < 4u; ++b) {
                                const uint32_t keep = lo & 1u;
                                lo >>= 8;
                                bk_buf[bk_n] = k_l1[k0w + b];
                                bi_buf[bi_n] = (uint16_t)(idx_base + b);
                                bk_n += keep;
                                bi_n += keep;
                            }
                            for (uint32_t b = 4u; b < 8u; ++b) {
                                const uint32_t keep = hi & 1u;
                                hi >>= 8;
                                bk_buf[bk_n] = k_l1[k0w + b];
                                bi_buf[bi_n] = (uint16_t)(idx_base + b);
                                bk_n += keep;
                                bi_n += keep;
                            }
                        } else {
                            for (uint32_t b = 0u; b < 8u; ++b) {
                                if (c_base + w * 8u + b >= ck) break;
                                const uint32_t keep = (uint32_t)((m >> (b * 8u)) & 1u);
                                bk_buf[bk_n] = k_l1[k0w + b];
                                bi_buf[bi_n] = (uint16_t)(idx_base + b);
                                bk_n += keep;
                                bi_n += keep;
                            }
                        }
                        if (bk_n >= 32u && bk_vec < 64u) {
                            bk_out_v[bk_vec++] = *(const HVX_Vector *)bk_buf;
                            const uint32_t rem = bk_n - 32u;
                            for (uint32_t t = 0u; t < rem; ++t) bk_buf[t] = bk_buf[32u + t];
                            bk_n = rem;
                        }
                        if (bi_n >= 64u && bi_vec < 32u) {
                            bi_out_v[bi_vec++] = *(const HVX_Vector *)bi_buf;
                            const uint32_t rem = bi_n - 64u;
                            for (uint32_t t = 0u; t < rem; ++t) bi_buf[t] = bi_buf[64u + t];
                            bi_n = rem;
                        }
                    }
                }
            }
        }
    }
}

struct dsa_topk_stream_mask_job {
    const uint16_t * best_idx;   /* [16][2048] */
    uint8_t        * mask_bits;  /* [16][8192] */
    uint8_t        * blk_state;  /* [16][256] */
    uint32_t         t0;
    uint32_t         bq;
    uint32_t         q_pos0;
    uint32_t         nkv;
    uint32_t         top_k;
    uint32_t         n_kblk_qb;
    uint32_t         act_bits[8];
    uint32_t         full_bits[8];
};

static __attribute__((noinline)) void dsa_topk_stream_mask_worker(void * arg, uint32_t tid, uint32_t nw) {
    struct dsa_topk_stream_mask_job * j = (struct dsa_topk_stream_mask_job *)arg;
    const uint32_t eff_nw = (nw > OXN_DSA_MAX_TOPK_WORKERS) ? OXN_DSA_MAX_TOPK_WORKERS : nw;
    if (tid >= eff_nw) return;

    const uint32_t ti0 = (j->bq * tid) / eff_nw;
    const uint32_t ti1 = (j->bq * (tid + 1u)) / eff_nw;
    if (ti1 <= ti0) return;

    const uint32_t n_kblk = j->n_kblk_qb;
    const uint32_t n_words = (n_kblk + 31u) >> 5;
    uint32_t loc_act[8]  = { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
    uint32_t loc_full[8] = { ~0u, ~0u, ~0u, ~0u, ~0u, ~0u, ~0u, ~0u };
    const HVX_Vector vzero = Q6_V_vzero();
    uint8_t win[256]  __attribute__((aligned(128)));
    uint16_t bi_l1[64] __attribute__((aligned(128)));

    for (uint32_t ti = ti0; ti < ti1; ++ti) {
        uint32_t n_keys = j->q_pos0 + j->t0 + ti + 1u;
        if (n_keys > j->nkv) n_keys = j->nkv;
        uint8_t * mb = j->mask_bits + (size_t)ti * OXN_DSA_STR_MASK_BYTES;
        uint8_t * bs = j->blk_state + (size_t)ti * OXN_DSA_STR_MAX_KBLK;
        uint32_t tok_act[8]  = { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
        uint32_t tok_full[8] = { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u };

        if (n_keys <= j->top_k) {
            const HVX_Vector v_all1 = Q6_V_vsplat_R(-1);
            const uint32_t n_bytes  = n_kblk * 32u;
            const uint32_t full_b   = n_keys >> 3;
            const uint32_t rem_b    = n_keys & 7u;
            HVX_Vector * mb_v = (HVX_Vector *)mb;
            const uint32_t n_v = (n_bytes + 127u) >> 7;
            for (uint32_t vi = 0u; vi < n_v; ++vi) {
                const uint32_t b0 = vi * 128u;
                if (b0 + 128u <= full_b) {
                    mb_v[vi] = v_all1;
                } else if (b0 >= full_b + (rem_b ? 1u : 0u)) {
                    mb_v[vi] = vzero;
                } else {
                    memset(win, 0, 128u);
                    if (full_b > b0) memset(win, 0xff, full_b - b0);
                    if (rem_b) win[full_b - b0] = (uint8_t)((1u << rem_b) - 1u);
                    mb_v[vi] = *(const HVX_Vector *)win;
                }
            }
            for (uint32_t kb = 0u; kb < n_kblk; ++kb) {
                const uint32_t k0 = kb * OXN_DSA_BK;
                if (k0 >= n_keys) {
                    bs[kb] = DSA_FUTURE;
                } else if (k0 + OXN_DSA_BK <= n_keys) {
                    bs[kb] = DSA_FULL;
                    tok_act[kb >> 5]  |= (1u << (kb & 31u));
                    tok_full[kb >> 5] |= (1u << (kb & 31u));
                } else {
                    bs[kb] = DSA_PARTIAL;
                    tok_act[kb >> 5]  |= (1u << (kb & 31u));
                }
            }
        } else {
            /* best_idx is strictly ascending: build 1-bit/key mask inside a 256 B L1D
             * sliding window (2048 keys = 8 blocks) -> 0 scalar VTCM reads/RMWs! */
            const HVX_Vector * bi_v = (const HVX_Vector *)(j->best_idx + (size_t)ti * OXN_DSA_TOPK);
            HVX_Vector * mb_v = (HVX_Vector *)mb;
            uint32_t win_blk = 0u;
            int win_dirty = 0;
            *(HVX_Vector *)(win + 0u)   = vzero;
            *(HVX_Vector *)(win + 128u) = vzero;

            for (uint32_t vi = 0u; vi < 32u; ++vi) {
                *(HVX_Vector *)bi_l1 = bi_v[vi];
                for (uint32_t e = 0u; e < 64u; ++e) {
                    const uint32_t idx = bi_l1[e];
                    const uint32_t kb_i = idx >> 8;
                    const uint32_t target_blk = kb_i & ~7u;
                    while (win_blk < target_blk) {
                        mb_v[win_blk >> 2]      = *(const HVX_Vector *)(win + 0u);
                        mb_v[(win_blk >> 2) + 1u] = *(const HVX_Vector *)(win + 128u);
                        const uint32_t b_end = (win_blk + 8u < n_kblk) ? (win_blk + 8u) : n_kblk;
                        if (win_dirty) {
                            for (uint32_t kb = win_blk; kb < b_end; ++kb) {
                                if (kb * OXN_DSA_BK >= n_keys) { bs[kb] = DSA_FUTURE; continue; }
                                const uint32_t * w = (const uint32_t *)(win + (kb - win_blk) * 32u);
                                const uint32_t any = w[0] | w[1] | w[2] | w[3] | w[4] | w[5] | w[6] | w[7];
                                const uint32_t all = w[0] & w[1] & w[2] & w[3] & w[4] & w[5] & w[6] & w[7];
                                if (!any) bs[kb] = DSA_EMPTY;
                                else if (all == 0xffffffffu) {
                                    bs[kb] = DSA_FULL;
                                    tok_act[kb >> 5]  |= (1u << (kb & 31u));
                                    tok_full[kb >> 5] |= (1u << (kb & 31u));
                                } else {
                                    bs[kb] = DSA_PARTIAL;
                                    tok_act[kb >> 5]  |= (1u << (kb & 31u));
                                }
                            }
                            *(HVX_Vector *)(win + 0u)   = vzero;
                            *(HVX_Vector *)(win + 128u) = vzero;
                            win_dirty = 0;
                        } else {
                            for (uint32_t kb = win_blk; kb < b_end; ++kb) {
                                bs[kb] = (kb * OXN_DSA_BK >= n_keys) ? DSA_FUTURE : DSA_EMPTY;
                            }
                        }
                        win_blk += 8u;
                    }
                    const uint32_t off_k = idx - (win_blk << 8);
                    win[off_k >> 3] |= (uint8_t)(1u << (off_k & 7u));
                    win_dirty = 1;
                }
            }
            while (win_blk < n_kblk) {
                mb_v[win_blk >> 2] = *(const HVX_Vector *)(win + 0u);
                if (win_blk + 4u < n_kblk) {
                    mb_v[(win_blk >> 2) + 1u] = *(const HVX_Vector *)(win + 128u);
                }
                const uint32_t b_end = (win_blk + 8u < n_kblk) ? (win_blk + 8u) : n_kblk;
                if (win_dirty) {
                    for (uint32_t kb = win_blk; kb < b_end; ++kb) {
                        if (kb * OXN_DSA_BK >= n_keys) { bs[kb] = DSA_FUTURE; continue; }
                        const uint32_t * w = (const uint32_t *)(win + (kb - win_blk) * 32u);
                        const uint32_t any = w[0] | w[1] | w[2] | w[3] | w[4] | w[5] | w[6] | w[7];
                        const uint32_t all = w[0] & w[1] & w[2] & w[3] & w[4] & w[5] & w[6] & w[7];
                        if (!any) bs[kb] = DSA_EMPTY;
                        else if (all == 0xffffffffu) {
                            bs[kb] = DSA_FULL;
                            tok_act[kb >> 5]  |= (1u << (kb & 31u));
                            tok_full[kb >> 5] |= (1u << (kb & 31u));
                        } else {
                            bs[kb] = DSA_PARTIAL;
                            tok_act[kb >> 5]  |= (1u << (kb & 31u));
                        }
                    }
                    *(HVX_Vector *)(win + 0u)   = vzero;
                    *(HVX_Vector *)(win + 128u) = vzero;
                    win_dirty = 0;
                } else {
                    for (uint32_t kb = win_blk; kb < b_end; ++kb) {
                        bs[kb] = (kb * OXN_DSA_BK >= n_keys) ? DSA_FUTURE : DSA_EMPTY;
                    }
                }
                win_blk += 8u;
            }
        }
        for (uint32_t wi = 0u; wi < n_words; ++wi) {
            loc_act[wi]  |= tok_act[wi];
            loc_full[wi] &= tok_full[wi];
        }
    }
    for (uint32_t wi = 0u; wi < n_words; ++wi) {
        __atomic_fetch_or(&j->act_bits[wi], loc_act[wi], __ATOMIC_RELAXED);
        __atomic_fetch_and(&j->full_bits[wi], loc_full[wi], __ATOMIC_RELAXED);
    }
}

/* Thread-0 streaming driver (ZERO HVX instructions!). */
static __attribute__((noinline)) int oxn_dsa_run_stream(
    uint8_t * vtcm, uint32_t vtcm_bytes, dma_queue * dq,
    struct oxn_hvx_pool * pool,
    const uint16_t * q_ddr,
    const uint16_t * k_ddr,
    const uint16_t * v_ddr,
    const uint16_t * idxk_ddr,
    const uint16_t * idxq_ddr,
    const float    * proj_ddr,
    uint16_t       * o_ddr,
    uint32_t nq, uint32_t nkv,
    uint32_t q_pos0, uint32_t top_k,
    struct oxn_gemm_stats * st,
    uint64_t c_start)
{
    const uint64_t vtcm_req = oxn_dsa_stream_vtcm_bytes();
    if (vtcm_req > (uint64_t)vtcm_bytes) return OXN_GEMM_EVTCM;

    /* Partition VTCM (exact match with oxn_dsa_stream_vtcm_bytes). */
    const uint32_t hdr_sz        = 4096u;
    const uint32_t q_raw_sz      = OXN_DSA_R * OXN_DSA_ND * 2048u;     /* 131072 */
    const uint32_t q_tile_sz     = OXN_DSA_R * OXN_DSA_ND * 2048u;     /* 131072 */
    const uint32_t sp_sz         = OXN_DSA_R * OXN_DSA_CK * 2048u;     /* 131072 */
    const uint32_t pv_sz         = OXN_DSA_R * OXN_DSA_ND * 2048u;     /* 131072 */
    const uint32_t o_acc_sz      = OXN_DSA_R * OXN_DSA_ND * 4096u;     /* 262144 */
    const uint32_t ml_sz         = 12288u;
    const uint32_t m_hf_sz       = OXN_DSA_R * 16u * 128u;             /* 16384 */
    const uint32_t o_out_sz      = OXN_DSA_BQ_TOK * OXN_DSA_HQ * OXN_DSA_D * 2u; /* 131072 */
    const uint32_t idx_q_raw_sz  = OXN_DSA_BQ_TOK * OXN_DSA_IH * OXN_DSA_D_IDX * 2u; /* 16384 */
    const uint32_t idx_q_tl_sz   = OXN_DSA_R_IDX * OXN_DSA_NI * 2048u; /* 16384 */
    const uint32_t mask_bits_sz  = OXN_DSA_BQ_TOK * OXN_DSA_STR_MASK_BYTES; /* 131072 */
    const uint32_t blk_st_sz     = OXN_DSA_BQ_TOK * OXN_DSA_STR_MAX_KBLK;   /* 4096 */
    const uint32_t union_sz      = 6u * 1024u * 1024u;                 /* 6291456 */

    const uint32_t kv_wt_blk_b    = OXN_DSA_CK * OXN_DSA_ND * 2048u;   /* 131072 */
    const uint32_t kv_raw_blk_b   = OXN_DSA_BK * OXN_DSA_D * 2u;       /* 131072 */
    const uint32_t idxk_wt_ch_b   = OXN_DSA_STR_CHUNK_BK * OXN_DSA_CK * OXN_DSA_NI * 2048u; /* 524288 */
    const uint32_t idxk_raw_ch_b  = OXN_DSA_STR_CHUNK_K * OXN_DSA_D_IDX * 2u; /* 524288 */
    const uint32_t idx_s_ch_b     = OXN_DSA_R_IDX * (OXN_DSA_STR_CHUNK_BK * OXN_DSA_CK) * 2048u; /* 262144 */
    const uint32_t idx_scr_sz     = OXN_DSA_MAX_TOPK_WORKERS * OXN_DSA_IDX_SCORE_STRIDE; /* 172032 */
    const uint32_t best_key_sz    = OXN_DSA_BQ_TOK * OXN_DSA_TOPK * 4u; /* 131072 */
    const uint32_t best_idx_sz    = OXN_DSA_BQ_TOK * OXN_DSA_TOPK * 2u; /* 65536 */
    const uint32_t sel_mask_sz    = OXN_DSA_MAX_TOPK_WORKERS * OXN_DSA_MAX_N; /* 28672 */

    const size_t kv_wt_blk_elms  = (size_t)OXN_DSA_CK * OXN_DSA_ND * OXN_TILE_ELMS;
    const size_t kv_wt_ch_elms   = (size_t)OXN_DSA_STR_CHUNK_BK * kv_wt_blk_elms;
    const size_t kv_raw_blk_elms = (size_t)OXN_DSA_BK * OXN_DSA_D;
    const uint32_t kv_row_b      = OXN_DSA_D * 2u;     /* 512 */
    const uint32_t idxk_row_b    = OXN_DSA_D_IDX * 2u; /* 256 */

    uint8_t * p = vtcm;
    uint16_t * scales_qk     = (uint16_t *)(p + 0u);
    uint16_t * scales_pv     = (uint16_t *)(p + 256u);
    uint16_t * scales_idx    = (uint16_t *)(p + 512u);
    uint32_t * row_valid_end = (uint32_t *)(p + 1024u);
    float    * proj_raw[2]   = { (float *)(p + 2048u), (float *)(p + 2304u) };
    p += hdr_sz;

    uint16_t * q_raw[2]    = { (uint16_t *)p, (uint16_t *)(p + q_raw_sz) };    p += 2u * q_raw_sz;
    uint16_t * q_tiles     = (uint16_t *)p;                                     p += q_tile_sz;
    uint16_t * sp_tiles[2] = { (uint16_t *)p, (uint16_t *)(p + sp_sz) };       p += 2u * sp_sz;
    uint16_t * pv_tiles[2] = { (uint16_t *)p, (uint16_t *)(p + pv_sz) };       p += 2u * pv_sz;
    HVX_Vector * o_acc[2]  = { (HVX_Vector *)p, (HVX_Vector *)(p + o_acc_sz) }; p += 2u * o_acc_sz;

    HVX_Vector * ml_base    = (HVX_Vector *)p; p += ml_sz;
    HVX_Vector * m_run_v[2] = { ml_base + 0u * OXN_DSA_R, ml_base + 1u * OXN_DSA_R };
    HVX_Vector * l_run_v[2] = { ml_base + 2u * OXN_DSA_R, ml_base + 3u * OXN_DSA_R };
    HVX_Vector * m_blk_v[2] = { ml_base + 4u * OXN_DSA_R, ml_base + 5u * OXN_DSA_R };
    HVX_Vector * l_blk_v[2] = { ml_base + 6u * OXN_DSA_R, ml_base + 7u * OXN_DSA_R };
    HVX_Vector * ab_vtcm    = ml_base + 8u * OXN_DSA_R;
    HVX_Vector * inv_l_v[2] = { ml_base + 10u * OXN_DSA_R, ml_base + 11u * OXN_DSA_R };

    HVX_Vector * m_hf_buf     = (HVX_Vector *)p;                                  p += m_hf_sz;
    uint16_t * o_out[2]       = { (uint16_t *)p, (uint16_t *)(p + o_out_sz) };    p += 2u * o_out_sz;
    uint16_t * idx_q_raw[2]   = { (uint16_t *)p, (uint16_t *)(p + idx_q_raw_sz) }; p += 2u * idx_q_raw_sz;
    uint16_t * idx_q_tiles[2] = { (uint16_t *)p, (uint16_t *)(p + idx_q_tl_sz) }; p += 2u * idx_q_tl_sz;
    uint8_t * mask_bits       = p;                                                p += mask_bits_sz;
    uint8_t * blk_state       = p;                                                p += blk_st_sz;

    uint8_t * u_base = p;
    p += union_sz;

    st->vtcm_used = (uint32_t)(p - vtcm);
    st->rblk      = OXN_DSA_R;
    st->cblk      = OXN_DSA_CK;
    if (st->vtcm_used > vtcm_bytes) return OXN_GEMM_EVTCM;

    /* Phase 1 view inside the 6.00 MiB shared union (2.88 MiB used). */
    uint8_t * up1             = u_base;
    uint16_t * idxk_wt[2]     = { (uint16_t *)up1, (uint16_t *)(up1 + idxk_wt_ch_b) };  up1 += 2u * idxk_wt_ch_b;
    uint16_t * idxk_raw[2]    = { (uint16_t *)up1, (uint16_t *)(up1 + idxk_raw_ch_b) }; up1 += 2u * idxk_raw_ch_b;
    uint16_t * idx_s_tiles[2] = { (uint16_t *)up1, (uint16_t *)(up1 + idx_s_ch_b) };    up1 += 2u * idx_s_ch_b;
    HVX_Vector * idx_score_buf = (HVX_Vector *)up1;                                     up1 += idx_scr_sz;
    HVX_Vector * best_key     = (HVX_Vector *)up1;                                      up1 += best_key_sz;
    uint16_t * best_idx       = (uint16_t *)up1;                                        up1 += best_idx_sz;
    uint8_t * sel_mask_buf    = up1;

    /* Phase 2 view inside the 6.00 MiB shared union (exact 6.00 MiB used). */
    uint16_t * k_wt_ch[2] = { (uint16_t *)u_base, (uint16_t *)(u_base + 2u * OXN_DSA_STR_CHUNK_BK * kv_wt_blk_b) };
    uint16_t * v_wt_ch[2] = { k_wt_ch[0] + kv_wt_ch_elms, k_wt_ch[1] + kv_wt_ch_elms };
    uint16_t * k_raw_ch   = (uint16_t *)(u_base + 4u * OXN_DSA_STR_CHUNK_BK * kv_wt_blk_b);
    uint16_t * v_raw_ch   = k_raw_ch + (size_t)OXN_DSA_STR_CHUNK_BK * kv_raw_blk_elms;
    (void)kv_raw_blk_b;

    {
        const uint32_t qk_bias = (uint32_t)oxn_f2h(DSA_SCALE_ATTN * DSA_LOG2E);
        volatile uint32_t * sqk = (volatile uint32_t *)scales_qk;
        volatile uint32_t * spv = (volatile uint32_t *)scales_pv;
        volatile uint32_t * six = (volatile uint32_t *)scales_idx;
        for (int i = 0; i < 32; i++) {
            sqk[i] = qk_bias;
            spv[i] = DSA_HMX_SCALE_PV;
            six[i] = DSA_IDX_BIAS_F16;
        }
        for (int i = 32; i < 64; i++) {
            sqk[i] = 0u;
            spv[i] = 0u;
            six[i] = 0u;
        }
        asm volatile("syncht" ::: "memory");
    }

    uint32_t nw = (pool && pool->n_workers > 0u) ? oxn_hvx_pool_enter(pool) : 0u;
    int t0_hvx  = 0;
    if (nw == 0u) {
        t0_hvx = oxn_hvx_t0_lock(pool);
        if (!t0_hvx) return OXN_GEMM_EDIM;
    }

    const uint32_t nkv_eff = q_pos0 + nq;
    const uint32_t n_qb    = (nq + OXN_DSA_BQ_TOK - 1u) / OXN_DSA_BQ_TOK;
    uint32_t pushed = 0u, popped = 0u;
    uint64_t wait_cyc = 0u, hmx_cyc = 0u, slot1_cyc = 0u;
    uint32_t steps = 0u;
    int rc = 0;

    uint32_t q_seq[2]    = { 0u, 0u };
    uint32_t idxq_seq[2] = { 0u, 0u };
    uint32_t proj_seq[2] = { 0u, 0u };
    uint32_t out_seq[2]  = { 0u, 0u };
    int out_inflight[2]  = { 0, 0 };

    uint32_t qb_first_sparse = n_qb;
    for (uint32_t qb = 0u; qb < n_qb; ++qb) {
        const uint32_t t0 = qb * OXN_DSA_BQ_TOK;
        const uint32_t bq = (nq - t0 > OXN_DSA_BQ_TOK) ? OXN_DSA_BQ_TOK : (nq - t0);
        if (q_pos0 + t0 + bq > top_k) {
            qb_first_sparse = qb;
            break;
        }
    }

    const uint32_t bq0  = (nq > OXN_DSA_BQ_TOK) ? OXN_DSA_BQ_TOK : nq;
    const uint32_t q0_b = bq0 * OXN_DSA_HQ * OXN_DSA_D * 2u;
    if (!dma_queue_push(dq, dma_make_data(q_raw[0], q_ddr), q0_b, q0_b, q0_b, 1)) { rc = OXN_GEMM_EDMA; goto done; }
    q_seq[0] = pushed++;
    const int sp0 = (0u >= qb_first_sparse) ? 1 : 0;
    if (sp0) {
        const uint32_t i0_b = bq0 * OXN_DSA_IH * OXN_DSA_D_IDX * 2u;
        if (!dma_queue_push(dq, dma_make_data(idx_q_raw[0], idxq_ddr), i0_b, i0_b, i0_b, 1)) { rc = OXN_GEMM_EDMA; goto done; }
        idxq_seq[0] = pushed++;
        if (!dsa_push_proj_dma(dq, &pushed, &proj_seq[0], proj_raw[0], proj_ddr, bq0)) { rc = OXN_GEMM_EDMA; goto done; }
    }

    wait_cyc += dsa_wait_seq(dq, &popped, q_seq[0]);
    if (sp0) {
        wait_cyc += dsa_wait_seq(dq, &popped, idxq_seq[0]);
        wait_cyc += dsa_wait_seq(dq, &popped, proj_seq[0]);
    }
    if (n_qb > 1u) {
        const uint32_t tn   = OXN_DSA_BQ_TOK;
        const uint32_t bqn  = (nq - tn > OXN_DSA_BQ_TOK) ? OXN_DSA_BQ_TOK : (nq - tn);
        const uint32_t qn_b = bqn * OXN_DSA_HQ * OXN_DSA_D * 2u;
        if (!dma_queue_push(dq, dma_make_data(q_raw[1], q_ddr + (size_t)tn * OXN_DSA_HQ * OXN_DSA_D), qn_b, qn_b, qn_b, 1)) { rc = OXN_GEMM_EDMA; goto done; }
        q_seq[1] = pushed++;
        if (1u >= qb_first_sparse) {
            const uint32_t in_b = bqn * OXN_DSA_IH * OXN_DSA_D_IDX * 2u;
            if (!dma_queue_push(dq, dma_make_data(idx_q_raw[1], idxq_ddr + (size_t)tn * OXN_DSA_IH * OXN_DSA_D_IDX), in_b, in_b, in_b, 1)) { rc = OXN_GEMM_EDMA; goto done; }
            idxq_seq[1] = pushed++;
            if (!dsa_push_proj_dma(dq, &pushed, &proj_seq[1], proj_raw[1], proj_ddr + (size_t)tn * OXN_DSA_IH, bqn)) { rc = OXN_GEMM_EDMA; goto done; }
        }
    }
    {
        const uint32_t r_qb0 = (bq0 * OXN_DSA_HQ + 31u) / 32u;
        struct dsa_prep_q_job pqj = {
            q_raw[0], q_tiles, m_run_v[0], l_run_v[0], bq0 * OXN_DSA_HQ, r_qb0,
            sp0, sp0 ? idx_q_raw[0] : NULL, sp0 ? idx_q_tiles[0] : NULL, bq0
        };
        dsa_run_sync(pool, nw, dsa_prep_q_worker, &pqj);
    }

    for (uint32_t qb = 0u; qb < n_qb; ++qb) {
        const uint32_t qs    = qb & 1u;
        const uint32_t os    = qb & 1u;
        const uint32_t t0    = qb * OXN_DSA_BQ_TOK;
        const uint32_t bq    = (nq - t0 > OXN_DSA_BQ_TOK) ? OXN_DSA_BQ_TOK : (nq - t0);
        const uint32_t m_val = bq * OXN_DSA_HQ;
        const uint32_t r_qb  = (m_val + 31u) / 32u;
        const int is_sparse  = (qb >= qb_first_sparse) ? 1 : 0;
        const uint32_t min_ve       = (q_pos0 + t0 + 1u < nkv) ? (q_pos0 + t0 + 1u) : nkv;
        const uint32_t max_ve       = (q_pos0 + t0 + bq < nkv) ? (q_pos0 + t0 + bq) : nkv;
        const int has_pad_rows      = (m_val < r_qb * 32u);
        const uint32_t n_kblk_qb    = (max_ve + OXN_DSA_BK - 1u) / OXN_DSA_BK;
        dsa_fill_row_valid_end(row_valid_end, t0, bq, r_qb, q_pos0, nkv);
        if (has_pad_rows && bq < OXN_DSA_BQ_TOK) {
            memset(blk_state + (size_t)bq * OXN_DSA_STR_MAX_KBLK, DSA_FUTURE, n_kblk_qb);
        }

        uint8_t active_kbs[OXN_DSA_STR_MAX_KBLK];
        uint32_t n_active = 0u;
        uint32_t full_bits[8] = { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u };

        if (is_sparse) {
            /* Phase 1: Double-buffered 2048-key idx_K streaming + exact Top-2048 merge. */
            const uint32_t n_ch  = (max_ve + OXN_DSA_STR_CHUNK_K - 1u) / OXN_DSA_STR_CHUNK_K;
            const uint32_t r_idx = (bq * OXN_DSA_IH + 31u) / 32u;
            uint32_t idxk_seq[2] = { 0u, 0u };
            const uint32_t ck0   = (max_ve > OXN_DSA_STR_CHUNK_K) ? OXN_DSA_STR_CHUNK_K : max_ve;
            const uint32_t bi0   = ck0 * idxk_row_b;
            if (!dma_queue_push(dq, dma_make_data(idxk_raw[0], idxk_ddr), bi0, bi0, bi0, 1)) { rc = OXN_GEMM_EDMA; goto done; }
            idxk_seq[0] = pushed++;

            uint32_t prev_k0 = 0u, prev_ck = 0u, prev_cs = 0u;
            for (uint32_t ch = 0u; ch < n_ch; ++ch) {
                const uint32_t cs  = ch & 1u;
                const uint32_t ns  = cs ^ 1u;
                const uint32_t k0  = ch * OXN_DSA_STR_CHUNK_K;
                const uint32_t ck  = (max_ve - k0 > OXN_DSA_STR_CHUNK_K) ? OXN_DSA_STR_CHUNK_K : (max_ve - k0);
                if (ch + 1u < n_ch) {
                    const uint32_t kn  = (ch + 1u) * OXN_DSA_STR_CHUNK_K;
                    const uint32_t ckn = (max_ve - kn > OXN_DSA_STR_CHUNK_K) ? OXN_DSA_STR_CHUNK_K : (max_ve - kn);
                    const uint32_t bin = ckn * idxk_row_b;
                    if (!dma_queue_push(dq, dma_make_data(idxk_raw[ns], idxk_ddr + (size_t)kn * OXN_DSA_D_IDX), bin, bin, bin, 1)) { rc = OXN_GEMM_EDMA; goto done; }
                    idxk_seq[ns] = pushed++;
                }
                wait_cyc += dsa_wait_seq(dq, &popped, idxk_seq[cs]);
                struct dsa_pack_idxk_job pkj = { idxk_raw[cs], idxk_wt[cs], ck };
                dsa_run_sync(pool, nw, dsa_pack_idxk_worker, &pkj);

                const uint32_t c_idx = (ck + 31u) >> 5;
                if (ch > 0u) {
                    struct dsa_topk_stream_job tkj = {
                        idx_s_tiles[prev_cs], proj_raw[qs], idx_score_buf, sel_mask_buf,
                        best_key, best_idx, t0, bq, q_pos0, nkv, top_k,
                        prev_k0, prev_ck, (ch == 1u) ? 1 : 0
                    };
                    if (nw > 0u) {
                        oxn_hvx_pool_submit(pool, dsa_topk_stream_worker, &tkj);
                        uint64_t ht0 = dsa_cycles();
                        dsa_hmx_dot_strided(idx_s_tiles[cs], idx_q_tiles[qs], idxk_wt[cs], scales_idx,
                                            r_idx, c_idx, OXN_DSA_NI, OXN_DSA_NI, OXN_DSA_NI, 64u);
                        hmx_cyc += dsa_cycles() - ht0;
                        oxn_hvx_pool_wait(pool);
                    } else {
                        dsa_topk_stream_worker(&tkj, 0u, 1u);
                        uint64_t ht0 = dsa_cycles();
                        dsa_hmx_dot_strided(idx_s_tiles[cs], idx_q_tiles[qs], idxk_wt[cs], scales_idx,
                                            r_idx, c_idx, OXN_DSA_NI, OXN_DSA_NI, OXN_DSA_NI, 64u);
                        hmx_cyc += dsa_cycles() - ht0;
                    }
                } else {
                    uint64_t ht0 = dsa_cycles();
                    dsa_hmx_dot_strided(idx_s_tiles[cs], idx_q_tiles[qs], idxk_wt[cs], scales_idx,
                                        r_idx, c_idx, OXN_DSA_NI, OXN_DSA_NI, OXN_DSA_NI, 64u);
                    hmx_cyc += dsa_cycles() - ht0;
                }
                prev_k0 = k0;
                prev_ck = ck;
                prev_cs = cs;
            }
            {
                struct dsa_topk_stream_job tkj = {
                    idx_s_tiles[prev_cs], proj_raw[qs], idx_score_buf, sel_mask_buf,
                    best_key, best_idx, t0, bq, q_pos0, nkv, top_k,
                    prev_k0, prev_ck, (n_ch == 1u) ? 1 : 0
                };
                dsa_run_sync(pool, nw, dsa_topk_stream_worker, &tkj);
            }
            struct dsa_topk_stream_mask_job mkj;
            mkj.best_idx  = best_idx;
            mkj.mask_bits = mask_bits;
            mkj.blk_state = blk_state;
            mkj.t0        = t0;
            mkj.bq        = bq;
            mkj.q_pos0    = q_pos0;
            mkj.nkv       = nkv;
            mkj.top_k     = top_k;
            mkj.n_kblk_qb = n_kblk_qb;
            for (uint32_t wi = 0u; wi < 8u; ++wi) {
                mkj.act_bits[wi]  = 0u;
                mkj.full_bits[wi] = ~0u;
            }
            dsa_run_sync(pool, nw, dsa_topk_stream_mask_worker, &mkj);

            const uint32_t n_words = (n_kblk_qb + 31u) >> 5;
            for (uint32_t wi = 0u; wi < n_words; ++wi) {
                full_bits[wi] = __atomic_load_n(&mkj.full_bits[wi], __ATOMIC_RELAXED);
                uint32_t am   = __atomic_load_n(&mkj.act_bits[wi], __ATOMIC_RELAXED);
                if (wi + 1u == n_words && (n_kblk_qb & 31u)) {
                    am &= (1u << (n_kblk_qb & 31u)) - 1u;
                }
                while (am) {
                    const uint32_t b = (uint32_t)__builtin_ctz(am);
                    am &= am - 1u;
                    active_kbs[n_active++] = (uint8_t)(wi * 32u + b);
                }
            }
            if (n_active == 0u) active_kbs[n_active++] = 0u;
        } else {
            for (uint32_t kb = 0u; kb < n_kblk_qb; ++kb) active_kbs[n_active++] = (uint8_t)kb;
        }

        /* Phase 2: Stream ONLY active 256-key K/V blocks in double-buffered <=8-block chunks. */
        const uint32_t n_kch = (n_active + OXN_DSA_STR_CHUNK_BK - 1u) / OXN_DSA_STR_CHUNK_BK;
        uint32_t kv_seq = 0u;
        struct dsa_pack_kv_batch_job pkj_kv;
        pkj_kv.k_raw_base = k_raw_ch;
        pkj_kv.v_raw_base = v_raw_ch;

        {
            const uint32_t cb0 = (n_active > OXN_DSA_STR_CHUNK_BK) ? OXN_DSA_STR_CHUNK_BK : n_active;
            for (uint32_t bi = 0u; bi < cb0; ++bi) {
                const uint32_t kb = active_kbs[bi];
                const uint32_t k0 = kb * OXN_DSA_BK;
                const uint32_t bk = (nkv_eff - k0 > OXN_DSA_BK) ? OXN_DSA_BK : (nkv_eff - k0);
                const uint32_t bn = bk * kv_row_b;
                pkj_kv.bks[bi] = (uint16_t)bk;
                if (!dma_queue_push(dq, dma_make_data(k_raw_ch + (size_t)bi * kv_raw_blk_elms, k_ddr + (size_t)k0 * OXN_DSA_D), bn, bn, bn, 1)) { rc = OXN_GEMM_EDMA; goto done; }
                pushed++;
                if (!dma_queue_push(dq, dma_make_data(v_raw_ch + (size_t)bi * kv_raw_blk_elms, v_ddr + (size_t)k0 * OXN_DSA_D), bn, bn, bn, 1)) { rc = OXN_GEMM_EDMA; goto done; }
                kv_seq = pushed++;
            }
            pkj_kv.cb        = cb0;
            pkj_kv.k_wt_base = k_wt_ch[0];
            pkj_kv.v_wt_base = v_wt_ch[0];
            wait_cyc += dsa_wait_seq(dq, &popped, kv_seq);
            dsa_run_sync(pool, nw, dsa_pack_kv_batch_worker, &pkj_kv);
        }

        uint32_t r_qb_next = 0u;
        for (uint32_t kch = 0u; kch < n_kch; ++kch) {
            const uint32_t ks  = kch & 1u;
            const uint32_t kns = ks ^ 1u;
            const uint32_t a0  = kch * OXN_DSA_STR_CHUNK_BK;
            const uint32_t cb  = (n_active - a0 > OXN_DSA_STR_CHUNK_BK) ? OXN_DSA_STR_CHUNK_BK : (n_active - a0);

            uint32_t next_seq = 0u;
            uint32_t cb_next  = 0u;
            if (kch + 1u < n_kch) {
                const uint32_t an = (kch + 1u) * OXN_DSA_STR_CHUNK_BK;
                cb_next = (n_active - an > OXN_DSA_STR_CHUNK_BK) ? OXN_DSA_STR_CHUNK_BK : (n_active - an);
                for (uint32_t bi = 0u; bi < cb_next; ++bi) {
                    const uint32_t kb = active_kbs[an + bi];
                    const uint32_t k0 = kb * OXN_DSA_BK;
                    const uint32_t bk = (nkv_eff - k0 > OXN_DSA_BK) ? OXN_DSA_BK : (nkv_eff - k0);
                    const uint32_t bn = bk * kv_row_b;
                    pkj_kv.bks[bi] = (uint16_t)bk;
                    if (!dma_queue_push(dq, dma_make_data(k_raw_ch + (size_t)bi * kv_raw_blk_elms, k_ddr + (size_t)k0 * OXN_DSA_D), bn, bn, bn, 1)) { rc = OXN_GEMM_EDMA; goto done; }
                    pushed++;
                    if (!dma_queue_push(dq, dma_make_data(v_raw_ch + (size_t)bi * kv_raw_blk_elms, v_ddr + (size_t)k0 * OXN_DSA_D), bn, bn, bn, 1)) { rc = OXN_GEMM_EDMA; goto done; }
                    next_seq = pushed++;
                }
            }

            {
                const uint32_t kb0_c = active_kbs[a0];
                const uint32_t c0_c  = dsa_c_eff(kb0_c * OXN_DSA_BK, max_ve);
                uint64_t ht0 = dsa_cycles();
                dsa_hmx_dot_strided(sp_tiles[0], q_tiles, k_wt_ch[ks],
                                    scales_qk, r_qb, c0_c, OXN_DSA_ND, OXN_DSA_ND, OXN_DSA_ND, OXN_DSA_CK);
                hmx_cyc += dsa_cycles() - ht0;
            }

            uint32_t cur = 0u, prev_slot = 0u;
            for (uint32_t bi = 0u; bi < cb; ++bi) {
                const uint32_t kb    = active_kbs[a0 + bi];
                const uint32_t next  = cur ^ 1u;
                const uint32_t k0    = kb * OXN_DSA_BK;
                const uint32_t c_cur = dsa_c_eff(k0, max_ve);

                int blk_full = (!has_pad_rows && (k0 + OXN_DSA_BK <= min_ve)) ? 1 : 0;
                if (is_sparse && blk_full) {
                    blk_full = ((full_bits[kb >> 5] >> (kb & 31u)) & 1u) ? 1 : 0;
                }

                struct dsa_sm_job smj;
                smj.sp_tiles      = sp_tiles[cur];
                smj.m_blk_v       = m_blk_v[cur];
                smj.l_blk_v       = l_blk_v[cur];
                smj.m_hf_buf      = m_hf_buf;
                smj.row_valid_end = row_valid_end;
                smj.mask_b        = mask_bits;
                smj.blk_state     = blk_state;
                smj.r_qb          = r_qb;
                smj.kb            = kb;
                smj.k0            = k0;
                smj.c_eff         = c_cur;
                smj.full_valid    = blk_full;
                smj.use_mask      = is_sparse;
                smj.use_bitmask   = is_sparse;

                uint64_t s1_t0 = dsa_cycles();
                if (nw > 0u) {
                    oxn_hvx_pool_submit(pool, dsa_softmax_worker, &smj);
                    if (bi + 1u < cb) {
                        const uint32_t kb_n  = active_kbs[a0 + bi + 1u];
                        const uint32_t c_nxt = dsa_c_eff(kb_n * OXN_DSA_BK, max_ve);
                        uint64_t ht0 = dsa_cycles();
                        dsa_hmx_dot_strided(sp_tiles[next], q_tiles,
                                            k_wt_ch[ks] + (size_t)(bi + 1u) * kv_wt_blk_elms,
                                            scales_qk, r_qb, c_nxt, OXN_DSA_ND, OXN_DSA_ND, OXN_DSA_ND, OXN_DSA_CK);
                        hmx_cyc += dsa_cycles() - ht0;
                    }
                    oxn_hvx_pool_wait(pool);
                } else {
                    dsa_softmax_worker(&smj, 0u, 1u);
                    if (bi + 1u < cb) {
                        const uint32_t kb_n  = active_kbs[a0 + bi + 1u];
                        const uint32_t c_nxt = dsa_c_eff(kb_n * OXN_DSA_BK, max_ve);
                        uint64_t ht0 = dsa_cycles();
                        dsa_hmx_dot_strided(sp_tiles[next], q_tiles,
                                            k_wt_ch[ks] + (size_t)(bi + 1u) * kv_wt_blk_elms,
                                            scales_qk, r_qb, c_nxt, OXN_DSA_ND, OXN_DSA_ND, OXN_DSA_ND, OXN_DSA_CK);
                        hmx_cyc += dsa_cycles() - ht0;
                    }
                }
                slot1_cyc += dsa_cycles() - s1_t0;

                if (bi > 0u) {
                    struct dsa_merge_job mgj;
                    mgj.pv_tiles      = pv_tiles[prev_slot];
                    mgj.m_blk_v       = m_blk_v[prev_slot];
                    mgj.l_blk_v       = l_blk_v[prev_slot];
                    mgj.o_acc         = o_acc[os];
                    mgj.m_run_v       = m_run_v[os];
                    mgj.l_run_v       = l_run_v[os];
                    mgj.ab_vtcm       = ab_vtcm;
                    mgj.inv_l_v       = inv_l_v[os];
                    mgj.r_qb          = r_qb;
                    mgj.first_kb      = (kch == 0u && bi == 1u) ? 1 : 0;
                    mgj.compute_inv_l = 0;
                    mgj.also_prep_q   = 0;
                    if (nw > 0u) {
                        oxn_hvx_pool_submit(pool, dsa_merge_worker, &mgj);
                        uint64_t ht0 = dsa_cycles();
                        dsa_hmx_dot_strided(pv_tiles[cur], sp_tiles[cur],
                                            v_wt_ch[ks] + (size_t)bi * kv_wt_blk_elms,
                                            scales_pv, r_qb, OXN_DSA_ND, c_cur, OXN_DSA_CK, OXN_DSA_CK, OXN_DSA_ND);
                        hmx_cyc += dsa_cycles() - ht0;
                        oxn_hvx_pool_wait(pool);
                    } else {
                        dsa_merge_worker(&mgj, 0u, 1u);
                        uint64_t ht0 = dsa_cycles();
                        dsa_hmx_dot_strided(pv_tiles[cur], sp_tiles[cur],
                                            v_wt_ch[ks] + (size_t)bi * kv_wt_blk_elms,
                                            scales_pv, r_qb, OXN_DSA_ND, c_cur, OXN_DSA_CK, OXN_DSA_CK, OXN_DSA_ND);
                        hmx_cyc += dsa_cycles() - ht0;
                    }
                } else {
                    uint64_t ht0 = dsa_cycles();
                    dsa_hmx_dot_strided(pv_tiles[cur], sp_tiles[cur],
                                        v_wt_ch[ks] + (size_t)bi * kv_wt_blk_elms,
                                        scales_pv, r_qb, OXN_DSA_ND, c_cur, OXN_DSA_CK, OXN_DSA_CK, OXN_DSA_ND);
                    hmx_cyc += dsa_cycles() - ht0;
                }
                prev_slot = cur;
                cur = next;
                steps++;
            }

            const int is_last_ch = (kch + 1u == n_kch) ? 1 : 0;
            struct dsa_merge_job mgj;
            mgj.pv_tiles      = pv_tiles[prev_slot];
            mgj.m_blk_v       = m_blk_v[prev_slot];
            mgj.l_blk_v       = l_blk_v[prev_slot];
            mgj.o_acc         = o_acc[os];
            mgj.m_run_v       = m_run_v[os];
            mgj.l_run_v       = l_run_v[os];
            mgj.ab_vtcm       = ab_vtcm;
            mgj.inv_l_v       = inv_l_v[os];
            mgj.r_qb          = r_qb;
            mgj.first_kb      = (kch == 0u && cb == 1u) ? 1 : 0;
            mgj.compute_inv_l = is_last_ch;
            mgj.also_prep_q   = 0;

            if (is_last_ch && qb + 1u < n_qb) {
                const uint32_t qsn     = (qb + 1u) & 1u;
                const uint32_t osn     = (qb + 1u) & 1u;
                const uint32_t tn      = (qb + 1u) * OXN_DSA_BQ_TOK;
                const uint32_t bqn     = (nq - tn > OXN_DSA_BQ_TOK) ? OXN_DSA_BQ_TOK : (nq - tn);
                const uint32_t m_val_n = bqn * OXN_DSA_HQ;
                const int sp_next      = ((qb + 1u) >= qb_first_sparse) ? 1 : 0;
                r_qb_next              = (m_val_n + 31u) / 32u;

                wait_cyc += dsa_wait_seq(dq, &popped, q_seq[qsn]);
                if (sp_next) {
                    wait_cyc += dsa_wait_seq(dq, &popped, idxq_seq[qsn]);
                    wait_cyc += dsa_wait_seq(dq, &popped, proj_seq[qsn]);
                }
                mgj.also_prep_q       = 1;
                mgj.pq_job.q_raw      = q_raw[qsn];
                mgj.pq_job.q_tiles    = q_tiles;
                mgj.pq_job.m_run_v    = m_run_v[osn];
                mgj.pq_job.l_run_v    = l_run_v[osn];
                mgj.pq_job.m_valid    = m_val_n;
                mgj.pq_job.r_qb       = r_qb_next;
                mgj.pq_job.pack_idxq  = sp_next;
                mgj.pq_job.idxq_raw   = sp_next ? idx_q_raw[qsn] : NULL;
                mgj.pq_job.idxq_tiles = sp_next ? idx_q_tiles[qsn] : NULL;
                mgj.pq_job.bq_idx     = bqn;
            }
            dsa_run_sync(pool, nw, dsa_merge_worker, &mgj);

            if (!is_last_ch) {
                pkj_kv.cb        = cb_next;
                pkj_kv.k_wt_base = k_wt_ch[kns];
                pkj_kv.v_wt_base = v_wt_ch[kns];
                wait_cyc += dsa_wait_seq(dq, &popped, next_seq);
                dsa_run_sync(pool, nw, dsa_pack_kv_batch_worker, &pkj_kv);
            }
        }
        (void)r_qb_next;

        if (qb + 2u < n_qb) {
            const uint32_t qs2  = (qb + 2u) & 1u;
            const uint32_t t2   = (qb + 2u) * OXN_DSA_BQ_TOK;
            const uint32_t bq2  = (nq - t2 > OXN_DSA_BQ_TOK) ? OXN_DSA_BQ_TOK : (nq - t2);
            const uint32_t q2_b = bq2 * OXN_DSA_HQ * OXN_DSA_D * 2u;
            if (!dma_queue_push(dq, dma_make_data(q_raw[qs2], q_ddr + (size_t)t2 * OXN_DSA_HQ * OXN_DSA_D), q2_b, q2_b, q2_b, 1)) { rc = OXN_GEMM_EDMA; goto done; }
            q_seq[qs2] = pushed++;
            if ((qb + 2u) >= qb_first_sparse) {
                const uint32_t i2_b = bq2 * OXN_DSA_IH * OXN_DSA_D_IDX * 2u;
                if (!dma_queue_push(dq, dma_make_data(idx_q_raw[qs2], idxq_ddr + (size_t)t2 * OXN_DSA_IH * OXN_DSA_D_IDX), i2_b, i2_b, i2_b, 1)) { rc = OXN_GEMM_EDMA; goto done; }
                idxq_seq[qs2] = pushed++;
                if (!dsa_push_proj_dma(dq, &pushed, &proj_seq[qs2], proj_raw[qs2], proj_ddr + (size_t)t2 * OXN_DSA_IH, bq2)) { rc = OXN_GEMM_EDMA; goto done; }
            }
        }

        if (out_inflight[qs]) {
            wait_cyc += dsa_wait_seq(dq, &popped, out_seq[qs]);
            out_inflight[qs] = 0;
        }
        struct dsa_epilogue_job ej = { o_acc[os], inv_l_v[os], o_out[qs], bq };
        dsa_run_sync(pool, nw, dsa_epilogue_worker, &ej);
        if (!dsa_push_out_dma(dq, &pushed, &out_seq[qs], &out_inflight[qs], o_ddr, o_out[qs], t0, bq)) {
            rc = OXN_GEMM_EDMA;
            goto done;
        }
    }

done:
    if (out_inflight[0]) wait_cyc += dsa_wait_seq(dq, &popped, out_seq[0]);
    if (out_inflight[1]) wait_cyc += dsa_wait_seq(dq, &popped, out_seq[1]);
    dma_queue_flush(dq);
    dmwait();

    if (nw > 0u) oxn_hvx_pool_leave(pool);
    if (t0_hvx) oxn_hvx_t0_unlock(pool);

    st->pcycles      = dsa_cycles() - c_start;
    st->wait_pcycles = wait_cyc;
    st->hmx_pcycles  = hmx_cyc;
    st->deq_pcycles  = slot1_cyc;
    st->steps        = steps;
    return rc;
}

/* =========================================================================
 * Main entry: oxn_dsa_run (Thread 0: HMX + UDMA only, ZERO HVX!)
 * ========================================================================= */
int oxn_dsa_run(uint8_t * vtcm, uint32_t vtcm_bytes, dma_queue * dq,
                struct oxn_hvx_pool * pool,
                const uint16_t * q_ddr,
                const uint16_t * k_ddr,
                const uint16_t * v_ddr,
                const uint16_t * idxk_ddr,
                const uint16_t * idxq_ddr,
                const float    * proj_ddr,
                uint16_t       * o_ddr,
                uint32_t nq, uint32_t nkv,
                uint32_t q_pos0, uint32_t top_k,
                uint32_t flags,
                struct oxn_gemm_stats * st)
{
    const uint64_t c_start = dsa_cycles();
    memset(st, 0, sizeof(*st));

    if (!nq || nq > OXN_DSA_MAX_N || !nkv || nkv > OXN_DSA_STREAM_MAX_N ||
        q_pos0 > nkv || nq > nkv - q_pos0 || top_k != OXN_DSA_TOPK ||
        (flags & ~OXN_DSA_F_KNOWN) || !(flags & OXN_DSA_F_CAUSAL)) {
        return OXN_GEMM_EDIM;
    }

    const uint32_t nkv_eff = q_pos0 + nq;
    if (nkv_eff > OXN_DSA_MAX_N) {
        return oxn_dsa_run_stream(vtcm, vtcm_bytes, dq, pool,
                                  q_ddr, k_ddr, v_ddr, idxk_ddr, idxq_ddr, proj_ddr, o_ddr,
                                  nq, nkv, q_pos0, top_k, st, c_start);
    }

    const uint32_t n_kblk   = (nkv_eff + OXN_DSA_BK - 1u) / OXN_DSA_BK;
    const int need_idx      = (nkv_eff > OXN_DSA_TOPK) ? 1 : 0;
    const uint64_t vtcm_req = oxn_dsa_vtcm_bytes(n_kblk, need_idx);
    if (vtcm_req > (uint64_t)vtcm_bytes) return OXN_GEMM_EVTCM;

    /* Partition VTCM (exact byte-for-byte match with oxn_dsa_vtcm_bytes). */
    const uint32_t hdr_sz       = 4096u;
    const uint32_t q_raw_sz     = OXN_DSA_R * OXN_DSA_ND * 2048u;     /* 131072 */
    const uint32_t q_tile_sz    = OXN_DSA_R * OXN_DSA_ND * 2048u;     /* 131072 */
    const uint32_t sp_sz        = OXN_DSA_R * OXN_DSA_CK * 2048u;     /* 131072 */
    const uint32_t pv_sz        = OXN_DSA_R * OXN_DSA_ND * 2048u;     /* 131072 */
    const uint32_t o_acc_sz     = OXN_DSA_R * OXN_DSA_ND * 4096u;     /* 262144 */
    const uint32_t ml_sz        = 12288u;
    const uint32_t m_hf_sz      = OXN_DSA_R * 16u * 128u;             /* 16384 */
    const uint32_t o_out_sz     = OXN_DSA_BQ_TOK * OXN_DSA_HQ * OXN_DSA_D * 2u; /* 131072 */
    const uint32_t mask_sz      = OXN_DSA_BQ_TOK * OXN_DSA_MAX_N;                 /* 65536 */
    const uint32_t kv_wt_blk_b  = OXN_DSA_CK * OXN_DSA_ND * 2048u;    /* 131072 */
    const uint32_t idxk_wt_blk_b = OXN_DSA_CK * OXN_DSA_NI * 2048u;   /* 65536 */
    const uint32_t idx_q_raw_sz = OXN_DSA_BQ_TOK * OXN_DSA_IH * OXN_DSA_D_IDX * 2u; /* 16384 */
    const uint32_t idx_q_tl_sz  = OXN_DSA_R_IDX * OXN_DSA_NI * 2048u; /* 16384 */
    const uint32_t idx_s_sz     = n_kblk * OXN_DSA_R_IDX * OXN_DSA_CK * 2048u;
    const uint32_t idx_scr_sz   = OXN_DSA_MAX_TOPK_WORKERS * OXN_DSA_IDX_SCORE_STRIDE;

    const size_t kv_wt_blk_elms   = (size_t)OXN_DSA_CK * OXN_DSA_ND * OXN_TILE_ELMS;
    const size_t idxk_wt_blk_elms = (size_t)OXN_DSA_CK * OXN_DSA_NI * OXN_TILE_ELMS;
    const uint32_t c_idx_stride   = n_kblk * OXN_DSA_CK;

    uint8_t * p = vtcm;
    uint16_t * scales_qk     = (uint16_t *)(p + 0u);
    uint16_t * scales_pv     = (uint16_t *)(p + 256u);
    uint16_t * scales_idx    = (uint16_t *)(p + 512u);
    uint32_t * row_valid_end = (uint32_t *)(p + 1024u);
    float    * proj_raw[2]   = { (float *)(p + 2048u), (float *)(p + 2304u) };
    uint8_t  * blk_state[2]  = { p + 2560u, p + 2816u };
    p += hdr_sz;

    uint16_t * q_raw[2]    = { (uint16_t *)p, (uint16_t *)(p + q_raw_sz) };    p += 2u * q_raw_sz;
    uint16_t * q_tiles     = (uint16_t *)p;                                     p += q_tile_sz;
    uint16_t * sp_tiles[2] = { (uint16_t *)p, (uint16_t *)(p + sp_sz) };       p += 2u * sp_sz;
    uint16_t * pv_tiles[2] = { (uint16_t *)p, (uint16_t *)(p + pv_sz) };       p += 2u * pv_sz;
    HVX_Vector * o_acc[2]  = { (HVX_Vector *)p, (HVX_Vector *)(p + o_acc_sz) }; p += 2u * o_acc_sz;

    HVX_Vector * ml_base    = (HVX_Vector *)p; p += ml_sz;
    HVX_Vector * m_run_v[2] = { ml_base + 0u * OXN_DSA_R, ml_base + 1u * OXN_DSA_R };
    HVX_Vector * l_run_v[2] = { ml_base + 2u * OXN_DSA_R, ml_base + 3u * OXN_DSA_R };
    HVX_Vector * m_blk_v[2] = { ml_base + 4u * OXN_DSA_R, ml_base + 5u * OXN_DSA_R };
    HVX_Vector * l_blk_v[2] = { ml_base + 6u * OXN_DSA_R, ml_base + 7u * OXN_DSA_R };
    HVX_Vector * ab_vtcm    = ml_base + 8u * OXN_DSA_R;
    HVX_Vector * inv_l_v[2] = { ml_base + 10u * OXN_DSA_R, ml_base + 11u * OXN_DSA_R };

    HVX_Vector * m_hf_buf  = (HVX_Vector *)p;                                  p += m_hf_sz;
    uint16_t * o_out[2]    = { (uint16_t *)p, (uint16_t *)(p + o_out_sz) };    p += 2u * o_out_sz;
    uint8_t * mask_b       = p;                                                p += mask_sz;

    uint16_t * idx_q_raw[2]   = { NULL, NULL };
    uint16_t * idx_q_tiles[2] = { NULL, NULL };
    uint16_t * idx_s_tiles[2] = { NULL, NULL };
    HVX_Vector * idx_score_buf = NULL;
    uint16_t * idxk_wt_base   = NULL;
    if (need_idx) {
        idx_q_raw[0]   = (uint16_t *)p; p += idx_q_raw_sz;
        idx_q_raw[1]   = (uint16_t *)p; p += idx_q_raw_sz;
        idx_q_tiles[0] = (uint16_t *)p; p += idx_q_tl_sz;
        idx_q_tiles[1] = (uint16_t *)p; p += idx_q_tl_sz;
        idx_s_tiles[0] = (uint16_t *)p; p += idx_s_sz;
        idx_s_tiles[1] = (uint16_t *)p; p += idx_s_sz;
        idx_score_buf  = (HVX_Vector *)p; p += idx_scr_sz;
        idxk_wt_base   = (uint16_t *)p; p += (size_t)n_kblk * idxk_wt_blk_b;
    }
    uint16_t * k_wt_base = (uint16_t *)p; p += (size_t)n_kblk * kv_wt_blk_b;
    uint16_t * v_wt_base = (uint16_t *)p; p += (size_t)n_kblk * kv_wt_blk_b;

    st->vtcm_used = (uint32_t)(p - vtcm);
    st->rblk      = OXN_DSA_R;
    st->cblk      = OXN_DSA_CK;
    if (st->vtcm_used > vtcm_bytes) return OXN_GEMM_EVTCM;

    /* Stage-0 DMA staging buffers alias sp_tiles[2], pv_tiles[2], and q_tiles. */
    uint16_t * k_raw[2]    = { sp_tiles[0], sp_tiles[1] };
    uint16_t * v_raw[2]    = { pv_tiles[0], pv_tiles[1] };
    uint16_t * idxk_raw[2] = { q_tiles, q_tiles + 32768u }; /* 2 * 65536 B = 131072 B */

    {
        const uint32_t qk_bias = (uint32_t)oxn_f2h(DSA_SCALE_ATTN * DSA_LOG2E);
        volatile uint32_t * sqk = (volatile uint32_t *)scales_qk;
        volatile uint32_t * spv = (volatile uint32_t *)scales_pv;
        volatile uint32_t * six = (volatile uint32_t *)scales_idx;
        for (int i = 0; i < 32; i++) {
            sqk[i] = qk_bias;
            spv[i] = DSA_HMX_SCALE_PV;
            six[i] = DSA_IDX_BIAS_F16;
        }
        for (int i = 32; i < 64; i++) {
            sqk[i] = 0u;
            spv[i] = 0u;
            six[i] = 0u;
        }
        asm volatile("syncht" ::: "memory");
    }

    uint32_t nw = (pool && pool->n_workers > 0u) ? oxn_hvx_pool_enter(pool) : 0u;
    int t0_hvx  = 0;
    if (nw == 0u) {
        t0_hvx = oxn_hvx_t0_lock(pool);
        if (!t0_hvx) return OXN_GEMM_EDIM;
    }

    uint32_t pushed = 0u, popped = 0u;
    uint64_t wait_cyc = 0u, hmx_cyc = 0u, slot1_cyc = 0u;
    uint32_t steps = 0u;
    int rc = 0;

    /* Stage 0: Stream & pack all K, V, (and idx_K when need_idx) into resident VTCM. */
    {
        uint32_t kv_seq[2] = { 0u, 0u };
        const uint32_t kv_row_b   = OXN_DSA_D * 2u;     /* 512 */
        const uint32_t idxk_row_b = OXN_DSA_D_IDX * 2u; /* 256 */
        for (uint32_t kb = 0u; kb < n_kblk; ++kb) {
            const uint32_t s = kb & 1u;
            if (kb == 0u) {
                const uint32_t bk0 = (nkv_eff > OXN_DSA_BK) ? OXN_DSA_BK : nkv_eff;
                const uint32_t b0  = bk0 * kv_row_b;
                if (!dma_queue_push(dq, dma_make_data(k_raw[0], k_ddr), b0, b0, b0, 1)) { rc = OXN_GEMM_EDMA; goto done; }
                pushed++;
                if (!dma_queue_push(dq, dma_make_data(v_raw[0], v_ddr), b0, b0, b0, 1)) { rc = OXN_GEMM_EDMA; goto done; }
                if (need_idx) {
                    const uint32_t bi0 = bk0 * idxk_row_b;
                    pushed++;
                    if (!dma_queue_push(dq, dma_make_data(idxk_raw[0], idxk_ddr), bi0, bi0, bi0, 1)) { rc = OXN_GEMM_EDMA; goto done; }
                }
                kv_seq[0] = pushed++;
            }
            if (kb + 1u < n_kblk) {
                const uint32_t sn  = (kb + 1u) & 1u;
                const uint32_t kn  = (kb + 1u) * OXN_DSA_BK;
                const uint32_t bkn = (nkv_eff - kn > OXN_DSA_BK) ? OXN_DSA_BK : (nkv_eff - kn);
                const uint32_t bn  = bkn * kv_row_b;
                if (!dma_queue_push(dq, dma_make_data(k_raw[sn], k_ddr + (size_t)kn * OXN_DSA_D), bn, bn, bn, 1)) { rc = OXN_GEMM_EDMA; goto done; }
                pushed++;
                if (!dma_queue_push(dq, dma_make_data(v_raw[sn], v_ddr + (size_t)kn * OXN_DSA_D), bn, bn, bn, 1)) { rc = OXN_GEMM_EDMA; goto done; }
                if (need_idx) {
                    const uint32_t bin = bkn * idxk_row_b;
                    pushed++;
                    if (!dma_queue_push(dq, dma_make_data(idxk_raw[sn], idxk_ddr + (size_t)kn * OXN_DSA_D_IDX), bin, bin, bin, 1)) { rc = OXN_GEMM_EDMA; goto done; }
                }
                kv_seq[sn] = pushed++;
            }
            wait_cyc += dsa_wait_seq(dq, &popped, kv_seq[s]);
            const uint32_t k0 = kb * OXN_DSA_BK;
            const uint32_t bk = (nkv_eff - k0 > OXN_DSA_BK) ? OXN_DSA_BK : (nkv_eff - k0);
            struct dsa_pack_kv_job kvj = {
                k_raw[s], v_raw[s], need_idx ? idxk_raw[s] : NULL,
                k_wt_base + (size_t)kb * kv_wt_blk_elms,
                v_wt_base + (size_t)kb * kv_wt_blk_elms,
                need_idx ? (idxk_wt_base + (size_t)kb * idxk_wt_blk_elms) : NULL,
                bk, need_idx
            };
            dsa_run_sync(pool, nw, dsa_pack_kv_worker, &kvj);
        }
    }

    const uint32_t n_qb = (nq + OXN_DSA_BQ_TOK - 1u) / OXN_DSA_BQ_TOK;
    uint32_t q_seq[2]    = { 0u, 0u };
    uint32_t idxq_seq[2] = { 0u, 0u };
    uint32_t proj_seq[2] = { 0u, 0u };
    uint32_t out_seq[2]  = { 0u, 0u };
    int out_inflight[2]  = { 0, 0 };
    int idxs_ready[2]    = { 0, 0 };

    /* Find first sparse qb (where max query position + 1 > top_k). */
    uint32_t qb_first_sparse = n_qb;
    if (need_idx) {
        for (uint32_t qb = 0u; qb < n_qb; ++qb) {
            const uint32_t t0 = qb * OXN_DSA_BQ_TOK;
            const uint32_t bq = (nq - t0 > OXN_DSA_BQ_TOK) ? OXN_DSA_BQ_TOK : (nq - t0);
            if (q_pos0 + t0 + bq > top_k) {
                qb_first_sparse = qb;
                break;
            }
        }
    }

    /* Helper: prefetch Q[qb] (and idx_Q[qb]/proj[qb] when qb >= qb_first_sparse). */
    const uint32_t bq0  = (nq > OXN_DSA_BQ_TOK) ? OXN_DSA_BQ_TOK : nq;
    const uint32_t q0_b = bq0 * OXN_DSA_HQ * OXN_DSA_D * 2u;
    if (!dma_queue_push(dq, dma_make_data(q_raw[0], q_ddr), q0_b, q0_b, q0_b, 1)) { rc = OXN_GEMM_EDMA; goto done; }
    q_seq[0] = pushed++;
    if (need_idx && 0u >= qb_first_sparse) {
        const uint32_t i0_b = bq0 * OXN_DSA_IH * OXN_DSA_D_IDX * 2u;
        if (!dma_queue_push(dq, dma_make_data(idx_q_raw[0], idxq_ddr), i0_b, i0_b, i0_b, 1)) { rc = OXN_GEMM_EDMA; goto done; }
        idxq_seq[0] = pushed++;
        if (!dsa_push_proj_dma(dq, &pushed, &proj_seq[0], proj_raw[0], proj_ddr, bq0)) { rc = OXN_GEMM_EDMA; goto done; }
    }

    /* Prologue for qb = 0: wait Q[0], prefetch Q[1], prep Q[0] (+ idx_Q[0]), run QK^T[0,0] (+ idx_hmx[0]). */
    const uint32_t r_qb0 = (bq0 * OXN_DSA_HQ + 31u) / 32u;
    wait_cyc += dsa_wait_seq(dq, &popped, q_seq[0]);
    const int sp0 = (need_idx && 0u >= qb_first_sparse) ? 1 : 0;
    if (sp0) {
        wait_cyc += dsa_wait_seq(dq, &popped, idxq_seq[0]);
        wait_cyc += dsa_wait_seq(dq, &popped, proj_seq[0]);
    }
    if (n_qb > 1u) {
        const uint32_t tn   = OXN_DSA_BQ_TOK;
        const uint32_t bqn  = (nq - tn > OXN_DSA_BQ_TOK) ? OXN_DSA_BQ_TOK : (nq - tn);
        const uint32_t qn_b = bqn * OXN_DSA_HQ * OXN_DSA_D * 2u;
        if (!dma_queue_push(dq, dma_make_data(q_raw[1], q_ddr + (size_t)tn * OXN_DSA_HQ * OXN_DSA_D), qn_b, qn_b, qn_b, 1)) { rc = OXN_GEMM_EDMA; goto done; }
        q_seq[1] = pushed++;
        if (need_idx && 1u >= qb_first_sparse) {
            const uint32_t in_b = bqn * OXN_DSA_IH * OXN_DSA_D_IDX * 2u;
            if (!dma_queue_push(dq, dma_make_data(idx_q_raw[1], idxq_ddr + (size_t)tn * OXN_DSA_IH * OXN_DSA_D_IDX), in_b, in_b, in_b, 1)) { rc = OXN_GEMM_EDMA; goto done; }
            idxq_seq[1] = pushed++;
            if (!dsa_push_proj_dma(dq, &pushed, &proj_seq[1], proj_raw[1], proj_ddr + (size_t)tn * OXN_DSA_IH, bqn)) { rc = OXN_GEMM_EDMA; goto done; }
        }
    }
    {
        struct dsa_prep_q_job pqj = {
            q_raw[0], q_tiles, m_run_v[0], l_run_v[0], bq0 * OXN_DSA_HQ, r_qb0,
            sp0, sp0 ? idx_q_raw[0] : NULL, sp0 ? idx_q_tiles[0] : NULL, bq0
        };
        dsa_run_sync(pool, nw, dsa_prep_q_worker, &pqj);
    }
    if (sp0) {
        const uint32_t max_ve0 = (q_pos0 + bq0 < nkv) ? (q_pos0 + bq0) : nkv;
        const uint32_t c_idx0  = (max_ve0 + 31u) >> 5;
        const uint32_t r_idx0  = (bq0 * OXN_DSA_IH + 31u) / 32u;
        uint64_t ht0 = dsa_cycles();
        dsa_hmx_dot_strided(idx_s_tiles[0], idx_q_tiles[0], idxk_wt_base, scales_idx,
                            r_idx0, c_idx0, OXN_DSA_NI, OXN_DSA_NI, OXN_DSA_NI, c_idx_stride);
        hmx_cyc += dsa_cycles() - ht0;
        idxs_ready[0] = 1;
    }
    {
        const uint32_t max_ve0 = (q_pos0 + bq0 < nkv) ? (q_pos0 + bq0) : nkv;
        const uint32_t c0      = dsa_c_eff(0u, max_ve0);
        uint64_t ht0 = dsa_cycles();
        dsa_hmx_dot_strided(sp_tiles[0], q_tiles, k_wt_base, scales_qk,
                            r_qb0, c0, OXN_DSA_ND, OXN_DSA_ND, OXN_DSA_ND, OXN_DSA_CK);
        hmx_cyc += dsa_cycles() - ht0;
    }

    uint32_t pred_kb0 = 0u, pred_kb1 = 1u;
    uint32_t ep_prefetched_kb = 0u;
    for (uint32_t qb = 0u; qb < n_qb; ++qb) {
        const uint32_t qs    = qb & 1u;
        const uint32_t os    = qb & 1u;
        const uint32_t t0    = qb * OXN_DSA_BQ_TOK;
        const uint32_t bq    = (nq - t0 > OXN_DSA_BQ_TOK) ? OXN_DSA_BQ_TOK : (nq - t0);
        const uint32_t m_val = bq * OXN_DSA_HQ;
        const uint32_t r_qb  = (m_val + 31u) / 32u;
        const int is_sparse  = (need_idx && qb >= qb_first_sparse) ? 1 : 0;

        const uint32_t min_ve       = (q_pos0 + t0 + 1u < nkv) ? (q_pos0 + t0 + 1u) : nkv;
        const uint32_t max_ve       = (q_pos0 + t0 + bq < nkv) ? (q_pos0 + t0 + bq) : nkv;
        const int has_pad_rows      = (m_val < r_qb * 32u);
        dsa_fill_row_valid_end(row_valid_end, t0, bq, r_qb, q_pos0, nkv);

        const uint32_t q_pos_max = q_pos0 + t0 + bq - 1u;
        uint32_t n_kblk_qb = (q_pos_max + 1u + OXN_DSA_BK - 1u) / OXN_DSA_BK;
        if (n_kblk_qb > n_kblk) n_kblk_qb = n_kblk;

        /* For sparse qb: run idx_topk[qb] overlapped with predicted QK^T[qb, kb_p1] into sp_tiles[1]! */
        uint32_t qk1_kb = 0xffffffffu;
        uint32_t act_mask = 0u;
        uint32_t full_mask = 0u;
        if (is_sparse) {
            if (!idxs_ready[qs]) {
                const uint32_t c_idx = (max_ve + 31u) >> 5;
                const uint32_t r_idx = (bq * OXN_DSA_IH + 31u) / 32u;
                uint64_t ht0 = dsa_cycles();
                dsa_hmx_dot_strided(idx_s_tiles[qs], idx_q_tiles[qs], idxk_wt_base, scales_idx,
                                    r_idx, c_idx, OXN_DSA_NI, OXN_DSA_NI, OXN_DSA_NI, c_idx_stride);
                hmx_cyc += dsa_cycles() - ht0;
                idxs_ready[qs] = 1;
            }
            struct dsa_topk_job tkj = {
                idx_s_tiles[qs], proj_raw[qs], idx_score_buf, mask_b, blk_state[qs],
                t0, bq, q_pos0, nkv, top_k, c_idx_stride, 0u, 0xffffu
            };
            if (nw > 0u && n_kblk_qb >= 2u) {
                uint32_t kb_p1 = pred_kb1;
                if (kb_p1 == ep_prefetched_kb || kb_p1 >= n_kblk_qb) {
                    kb_p1 = (ep_prefetched_kb == 0u) ? 1u : 0u;
                }
                oxn_hvx_pool_submit(pool, dsa_topk_worker, &tkj);
                const uint32_t c_nxt = dsa_c_eff(kb_p1 * OXN_DSA_BK, max_ve);
                uint64_t ht0 = dsa_cycles();
                dsa_hmx_dot_strided(sp_tiles[1], q_tiles,
                                    k_wt_base + (size_t)kb_p1 * kv_wt_blk_elms,
                                    scales_qk, r_qb, c_nxt, OXN_DSA_ND, OXN_DSA_ND, OXN_DSA_ND, OXN_DSA_CK);
                hmx_cyc += dsa_cycles() - ht0;
                qk1_kb = kb_p1;
                oxn_hvx_pool_wait(pool);
            } else {
                dsa_run_sync(pool, nw, dsa_topk_worker, &tkj);
            }
            act_mask  = __atomic_load_n(&tkj.act_mask, __ATOMIC_RELAXED);
            full_mask = __atomic_load_n(&tkj.full_mask, __ATOMIC_RELAXED);
            idxs_ready[qs] = 0;
        }

        /* Collect active KV blocks directly from worker-reduced bitmasks (0 VTCM reads on T0!). */
        uint8_t active_kbs[DSA_MAX_N_KBLK];
        uint32_t n_active = 0u;
        if (is_sparse) {
            /* nkv <= OXN_DSA_MAX_N (4096) guarantees n_kblk_qb <= DSA_MAX_N_KBLK (16). */
            uint32_t am = act_mask & ((1u << n_kblk_qb) - 1u);
            while (am) {
                const uint32_t kb = (uint32_t)__builtin_ctz(am);
                am &= am - 1u;
                active_kbs[n_active++] = (uint8_t)kb;
            }
            if (n_active == 0u) active_kbs[n_active++] = 0u;
            pred_kb0 = active_kbs[0];
            pred_kb1 = (n_active >= 2u) ? active_kbs[1]
                : ((active_kbs[0] + 1u < n_kblk_qb) ? (active_kbs[0] + 1u) : 0u);
        } else {
            for (uint32_t kb = 0u; kb < n_kblk_qb; ++kb) active_kbs[n_active++] = (uint8_t)kb;
        }

        /* Track which sp_tiles slot holds a precomputed QK^T result (if any). */
        uint32_t sp_slot_kb[2] = { ep_prefetched_kb, qk1_kb };
        uint32_t cur = 0u;
        if (sp_slot_kb[0] == active_kbs[0]) {
            cur = 0u;
        } else if (sp_slot_kb[1] == active_kbs[0]) {
            cur = 1u;
        } else {
            const uint32_t kb0_a = active_kbs[0];
            const uint32_t c_a0  = dsa_c_eff(kb0_a * OXN_DSA_BK, max_ve);
            uint64_t ht0 = dsa_cycles();
            dsa_hmx_dot_strided(sp_tiles[0], q_tiles,
                                k_wt_base + (size_t)kb0_a * kv_wt_blk_elms,
                                scales_qk, r_qb, c_a0, OXN_DSA_ND, OXN_DSA_ND, OXN_DSA_ND, OXN_DSA_CK);
            hmx_cyc += dsa_cycles() - ht0;
            sp_slot_kb[0] = kb0_a;
            cur = 0u;
        }

        /* Main attention active-kb loop: Slot 1 = QK^T[next_kb] || softmax[kb], Slot 2 = PV[kb] || merge[prev_kb]. */
        uint32_t prev_slot = 0u;
        for (uint32_t ai = 0u; ai < n_active; ++ai) {
            const uint32_t kb    = active_kbs[ai];
            const uint32_t next  = cur ^ 1u;
            const uint32_t k0    = kb * OXN_DSA_BK;
            const uint32_t c_cur = dsa_c_eff(k0, max_ve);

            int blk_full = (!has_pad_rows && (k0 + OXN_DSA_BK <= min_ve)) ? 1 : 0;
            if (is_sparse && blk_full) {
                blk_full = ((full_mask >> kb) & 1u) ? 1 : 0;
            }

            struct dsa_sm_job smj;
            smj.sp_tiles      = sp_tiles[cur];
            smj.m_blk_v       = m_blk_v[cur];
            smj.l_blk_v       = l_blk_v[cur];
            smj.m_hf_buf      = m_hf_buf;
            smj.row_valid_end = row_valid_end;
            smj.mask_b        = mask_b;
            smj.blk_state     = blk_state[qs];
            smj.r_qb          = r_qb;
            smj.kb            = kb;
            smj.k0            = k0;
            smj.c_eff         = c_cur;
            smj.full_valid    = blk_full;
            smj.use_mask      = is_sparse;
            smj.use_bitmask   = 0;

            const uint32_t kb_nxt = (ai + 1u < n_active) ? active_kbs[ai + 1u] : 0xffffffffu;
            const int need_nxt_qk = (kb_nxt != 0xffffffffu && sp_slot_kb[next] != kb_nxt);
            uint64_t s1_t0 = dsa_cycles();
            if (nw > 0u) {
                oxn_hvx_pool_submit(pool, dsa_softmax_worker, &smj);
                if (need_nxt_qk) {
                    const uint32_t c_nxt = dsa_c_eff(kb_nxt * OXN_DSA_BK, max_ve);
                    uint64_t ht0 = dsa_cycles();
                    dsa_hmx_dot_strided(sp_tiles[next], q_tiles,
                                        k_wt_base + (size_t)kb_nxt * kv_wt_blk_elms,
                                        scales_qk, r_qb, c_nxt, OXN_DSA_ND, OXN_DSA_ND, OXN_DSA_ND, OXN_DSA_CK);
                    hmx_cyc += dsa_cycles() - ht0;
                    sp_slot_kb[next] = kb_nxt;
                }
                oxn_hvx_pool_wait(pool);
            } else {
                dsa_softmax_worker(&smj, 0u, 1u);
                if (need_nxt_qk) {
                    const uint32_t c_nxt = dsa_c_eff(kb_nxt * OXN_DSA_BK, max_ve);
                    uint64_t ht0 = dsa_cycles();
                    dsa_hmx_dot_strided(sp_tiles[next], q_tiles,
                                        k_wt_base + (size_t)kb_nxt * kv_wt_blk_elms,
                                        scales_qk, r_qb, c_nxt, OXN_DSA_ND, OXN_DSA_ND, OXN_DSA_ND, OXN_DSA_CK);
                    hmx_cyc += dsa_cycles() - ht0;
                    sp_slot_kb[next] = kb_nxt;
                }
            }
            slot1_cyc += dsa_cycles() - s1_t0;

            if (ai > 0u) {
                struct dsa_merge_job mgj;
                mgj.pv_tiles      = pv_tiles[prev_slot];
                mgj.m_blk_v       = m_blk_v[prev_slot];
                mgj.l_blk_v       = l_blk_v[prev_slot];
                mgj.o_acc         = o_acc[os];
                mgj.m_run_v       = m_run_v[os];
                mgj.l_run_v       = l_run_v[os];
                mgj.ab_vtcm       = ab_vtcm;
                mgj.inv_l_v       = inv_l_v[os];
                mgj.r_qb          = r_qb;
                mgj.first_kb      = (ai == 1u) ? 1 : 0;
                mgj.compute_inv_l = 0;
                mgj.also_prep_q   = 0;
                if (nw > 0u) {
                    oxn_hvx_pool_submit(pool, dsa_merge_worker, &mgj);
                    uint64_t ht0 = dsa_cycles();
                    dsa_hmx_dot_strided(pv_tiles[cur], sp_tiles[cur],
                                        v_wt_base + (size_t)kb * kv_wt_blk_elms,
                                        scales_pv, r_qb, OXN_DSA_ND, c_cur, OXN_DSA_CK, OXN_DSA_CK, OXN_DSA_ND);
                    hmx_cyc += dsa_cycles() - ht0;
                    oxn_hvx_pool_wait(pool);
                } else {
                    dsa_merge_worker(&mgj, 0u, 1u);
                    uint64_t ht0 = dsa_cycles();
                    dsa_hmx_dot_strided(pv_tiles[cur], sp_tiles[cur],
                                        v_wt_base + (size_t)kb * kv_wt_blk_elms,
                                        scales_pv, r_qb, OXN_DSA_ND, c_cur, OXN_DSA_CK, OXN_DSA_CK, OXN_DSA_ND);
                    hmx_cyc += dsa_cycles() - ht0;
                }
            } else {
                uint64_t ht0 = dsa_cycles();
                dsa_hmx_dot_strided(pv_tiles[cur], sp_tiles[cur],
                                    v_wt_base + (size_t)kb * kv_wt_blk_elms,
                                    scales_pv, r_qb, OXN_DSA_ND, c_cur, OXN_DSA_CK, OXN_DSA_CK, OXN_DSA_ND);
                hmx_cyc += dsa_cycles() - ht0;
            }
            prev_slot = cur;
            cur = next;
            steps++;
        }

        /* Final merge[qb] fused with prep_q[qb+1] (+ prep_idxq[qb+1] when sparse)! */
        const uint32_t last = prev_slot;
        struct dsa_merge_job mgj;
        mgj.pv_tiles      = pv_tiles[last];
        mgj.m_blk_v       = m_blk_v[last];
        mgj.l_blk_v       = l_blk_v[last];
        mgj.o_acc         = o_acc[os];
        mgj.m_run_v       = m_run_v[os];
        mgj.l_run_v       = l_run_v[os];
        mgj.ab_vtcm       = ab_vtcm;
        mgj.inv_l_v       = inv_l_v[os];
        mgj.r_qb          = r_qb;
        mgj.first_kb      = (n_active == 1u) ? 1 : 0;
        mgj.compute_inv_l = 1;
        mgj.also_prep_q   = 0;

        uint32_t r_qb_next = 0u;
        if (qb + 1u < n_qb) {
            const uint32_t qsn     = (qb + 1u) & 1u;
            const uint32_t osn     = (qb + 1u) & 1u;
            const uint32_t tn      = (qb + 1u) * OXN_DSA_BQ_TOK;
            const uint32_t bqn     = (nq - tn > OXN_DSA_BQ_TOK) ? OXN_DSA_BQ_TOK : (nq - tn);
            const uint32_t m_val_n = bqn * OXN_DSA_HQ;
            const int sp_next      = (need_idx && (qb + 1u) >= qb_first_sparse) ? 1 : 0;
            r_qb_next              = (m_val_n + 31u) / 32u;

            wait_cyc += dsa_wait_seq(dq, &popped, q_seq[qsn]);
            if (sp_next) {
                wait_cyc += dsa_wait_seq(dq, &popped, idxq_seq[qsn]);
                wait_cyc += dsa_wait_seq(dq, &popped, proj_seq[qsn]);
            }
            mgj.also_prep_q       = 1;
            mgj.pq_job.q_raw      = q_raw[qsn];
            mgj.pq_job.q_tiles    = q_tiles;
            mgj.pq_job.m_run_v    = m_run_v[osn];
            mgj.pq_job.l_run_v    = l_run_v[osn];
            mgj.pq_job.m_valid    = m_val_n;
            mgj.pq_job.r_qb       = r_qb_next;
            mgj.pq_job.pack_idxq  = sp_next;
            mgj.pq_job.idxq_raw   = sp_next ? idx_q_raw[qsn] : NULL;
            mgj.pq_job.idxq_tiles = sp_next ? idx_q_tiles[qsn] : NULL;
            mgj.pq_job.bq_idx     = bqn;
        }
        dsa_run_sync(pool, nw, dsa_merge_worker, &mgj);

        /* Prefetch Q[qb+2], idx_Q[qb+2], proj[qb+2] into slot qs (now consumed!). */
        if (qb + 2u < n_qb) {
            const uint32_t qs2  = (qb + 2u) & 1u;
            const uint32_t t2   = (qb + 2u) * OXN_DSA_BQ_TOK;
            const uint32_t bq2  = (nq - t2 > OXN_DSA_BQ_TOK) ? OXN_DSA_BQ_TOK : (nq - t2);
            const uint32_t q2_b = bq2 * OXN_DSA_HQ * OXN_DSA_D * 2u;
            if (!dma_queue_push(dq, dma_make_data(q_raw[qs2], q_ddr + (size_t)t2 * OXN_DSA_HQ * OXN_DSA_D), q2_b, q2_b, q2_b, 1)) { rc = OXN_GEMM_EDMA; goto done; }
            q_seq[qs2] = pushed++;
            if (need_idx && (qb + 2u) >= qb_first_sparse) {
                const uint32_t i2_b = bq2 * OXN_DSA_IH * OXN_DSA_D_IDX * 2u;
                if (!dma_queue_push(dq, dma_make_data(idx_q_raw[qs2], idxq_ddr + (size_t)t2 * OXN_DSA_IH * OXN_DSA_D_IDX), i2_b, i2_b, i2_b, 1)) { rc = OXN_GEMM_EDMA; goto done; }
                idxq_seq[qs2] = pushed++;
                if (!dsa_push_proj_dma(dq, &pushed, &proj_seq[qs2], proj_raw[qs2], proj_ddr + (size_t)t2 * OXN_DSA_IH, bq2)) { rc = OXN_GEMM_EDMA; goto done; }
            }
        }

        if (out_inflight[qs]) {
            wait_cyc += dsa_wait_seq(dq, &popped, out_seq[qs]);
            out_inflight[qs] = 0;
        }

        struct dsa_epilogue_job ej = { o_acc[os], inv_l_v[os], o_out[qs], bq };
        if (qb + 1u < n_qb) {
            const uint32_t qsn     = (qb + 1u) & 1u;
            const uint32_t tn      = (qb + 1u) * OXN_DSA_BQ_TOK;
            const uint32_t bqn     = (nq - tn > OXN_DSA_BQ_TOK) ? OXN_DSA_BQ_TOK : (nq - tn);
            const uint32_t max_ven = (q_pos0 + tn + bqn < nkv) ? (q_pos0 + tn + bqn) : nkv;
            const int sp_next      = (need_idx && (qb + 1u) >= qb_first_sparse) ? 1 : 0;
            const uint32_t n_kblk_next = (max_ven + OXN_DSA_BK - 1u) / OXN_DSA_BK;
            const uint32_t kb_ep   = (sp_next && pred_kb0 < n_kblk_next) ? pred_kb0 : 0u;
            const uint32_t c0_next = dsa_c_eff(kb_ep * OXN_DSA_BK, max_ven);
            ep_prefetched_kb = kb_ep;
            if (nw > 0u) {
                oxn_hvx_pool_submit(pool, dsa_epilogue_worker, &ej);
                uint64_t ht0 = dsa_cycles();
                if (sp_next) {
                    const uint32_t c_idxn = (max_ven + 31u) >> 5;
                    const uint32_t r_idxn = (bqn * OXN_DSA_IH + 31u) / 32u;
                    dsa_hmx_dot_strided(idx_s_tiles[qsn], idx_q_tiles[qsn], idxk_wt_base, scales_idx,
                                        r_idxn, c_idxn, OXN_DSA_NI, OXN_DSA_NI, OXN_DSA_NI, c_idx_stride);
                    idxs_ready[qsn] = 1;
                }
                dsa_hmx_dot_strided(sp_tiles[0], q_tiles,
                                    k_wt_base + (size_t)kb_ep * kv_wt_blk_elms, scales_qk,
                                    r_qb_next, c0_next, OXN_DSA_ND, OXN_DSA_ND, OXN_DSA_ND, OXN_DSA_CK);
                hmx_cyc += dsa_cycles() - ht0;
                oxn_hvx_pool_wait(pool);
            } else {
                dsa_epilogue_worker(&ej, 0u, 1u);
                uint64_t ht0 = dsa_cycles();
                if (sp_next) {
                    const uint32_t c_idxn = (max_ven + 31u) >> 5;
                    const uint32_t r_idxn = (bqn * OXN_DSA_IH + 31u) / 32u;
                    dsa_hmx_dot_strided(idx_s_tiles[qsn], idx_q_tiles[qsn], idxk_wt_base, scales_idx,
                                        r_idxn, c_idxn, OXN_DSA_NI, OXN_DSA_NI, OXN_DSA_NI, c_idx_stride);
                    idxs_ready[qsn] = 1;
                }
                dsa_hmx_dot_strided(sp_tiles[0], q_tiles,
                                    k_wt_base + (size_t)kb_ep * kv_wt_blk_elms, scales_qk,
                                    r_qb_next, c0_next, OXN_DSA_ND, OXN_DSA_ND, OXN_DSA_ND, OXN_DSA_CK);
                hmx_cyc += dsa_cycles() - ht0;
            }
        } else {
            dsa_run_sync(pool, nw, dsa_epilogue_worker, &ej);
        }

        if (!dsa_push_out_dma(dq, &pushed, &out_seq[qs], &out_inflight[qs], o_ddr, o_out[qs], t0, bq)) {
            rc = OXN_GEMM_EDMA;
            goto done;
        }
    }

done:
    if (out_inflight[0]) wait_cyc += dsa_wait_seq(dq, &popped, out_seq[0]);
    if (out_inflight[1]) wait_cyc += dsa_wait_seq(dq, &popped, out_seq[1]);
    dma_queue_flush(dq);
    dmwait();

    if (nw > 0u) oxn_hvx_pool_leave(pool);
    if (t0_hvx) oxn_hvx_t0_unlock(pool);

    st->pcycles      = dsa_cycles() - c_start;
    st->wait_pcycles = wait_cyc;
    st->hmx_pcycles  = hmx_cyc;
    st->deq_pcycles  = slot1_cyc;
    st->steps        = steps;
    return rc;
}
