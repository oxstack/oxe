/* SPDX-License-Identifier: MIT
 * Wave 10 Hexagon v73 HMX FlashAttention-2 (OXN_OP_ATTN = 19).
 *
 * Architecture:
 *   - GQA head-folding: M = Bq_tok * GQA (multiple of 32 -> R = M/32 HMX row tiles).
 *     MiniCPM5 (GQA=16 -> Bq_tok=16, R=8, 2 tiles/HVX); Nanbeige (GQA=6 -> Bq_tok=64, R=12, 3 tiles/HVX).
 *   - KV block width Bk = 128 (Ck = 4 HMX col tiles) matching D = 128 (nd = 4).
 *   - Whole-KV-head VTCM residency whenever K_wt + V_wt + working_set <= vtcm_bytes
 *     (Nkv <= 8192 on 8 MiB v73 VTCM); seamless double-buffered streaming fallback
 *     for larger Nkv.
 *   - Ultra-fast 64-wide Vqf16 base-2 softmax + FP32 online state (m_run, l_run, O_acc):
 *       * Pass 1: 64-wide FP16 max via Q6_Vhf_vmax_VhfVhf (even=row m0, odd=row m1 in 1 vec!)
 *       * Pass 2: 64-wide Vqf16 16*2^y with magic=1536.0 (0x6600) & direct Vqf16 Horner (~27 pkts/tile, 0 spills!)
 *       * FP32 l_blk accumulation via Q6_Wqf32_vmpy_VhfVhf(p_scaled, 1.0) + FP32 m_blk/m_run/l_run/O_acc!
 *       * 32-row packed m_blk_v[rt] / l_blk_v[rt] via Q6_V_valign_VVI(..., 4)
 *       * Online merge computes 32 rows of alpha/beta in ONE FP32 exp2 call per tile!
 *   - 2-way overlapped HMX || 4xHVX pipeline:
 *       Slot 1: HMX QK^T[kb+1] (bias 1/8 = 0x3000) || 4xHVX 64-wide softmax[kb] (SP -> P*16)
 *       Slot 2: HMX PV[kb]     (bias 1/16 = 0x2c00) || 4xHVX FP32 O_acc online merge[kb-1]
 *   - Exact causal masking + tail handling for arbitrary Nq, Nkv, q_pos0, GQA.
 *   - Optional fused ATTN_F_GATED (O *= sigmoid(gate)) and ATTN_F_OUT_HMX_TILES
 *     (zero-copy HMX activation tile output for OXN_OP_BATCH chaining into out_proj).
 *   - Thread-0 runs HMX + UDMA only (0 HVX instructions); all HVX work runs in noinline
 *     workers dispatched via oxn_hvx_pool (with T0 fallback if n_workers == 0).
 */
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "hmx-utils.h"
#include "hvx-base.h"
#include "hex-utils.h"
#include "dma-queue.h"
#include "oxn_attn.h"
#include "oxn_hvx_pool.h"
#include "../common/oxn_proto.h"
#include "../common/oxn_tiles.h"
#include "../common/oxn_attn_check.h"

#define ATTN_D            128u
#define ATTN_ND           4u
#define ATTN_BK           128u
#define ATTN_CK           4u
#define ATTN_TB           OXN_TILE_BYTES /* 2048 */
#define ATTN_KV_BLK_ELMS  (ATTN_CK * ATTN_ND * OXN_TILE_ELMS) /* 16384 fp16 = 32 KiB */
#define ATTN_NEGINF       (-1.0e30f)
#define ATTN_LOG2E        1.4426950408889634f
#define ATTN_MAX_M_PAD    512u /* supports R <= 16 */

/* HMX hardware column bias scales (stored in bias.lo halfword):
 *   QK^T: 1/8  (0x3000) -> 8x dot-product headroom; HVX softmax multiplies by (scale * 8.0 * log2e).
 *   PV:   1/16 (0x2c00) -> pairs with P_scaled = 2^(S_log2 - m_blk) * 16.0f (exp bias 15+4=19 in FP16). */
#define ATTN_HMX_SCALE_QK 0x00003000u
#define ATTN_HMX_SCALE_PV 0x00002c00u

static inline uint64_t attn_cycles(void) {
    uint64_t c;
    __asm__ __volatile__(" %0 = c15:14\n" : "=r"(c));
    return c;
}

static inline uint64_t attn_wait_seq(dma_queue * dq, uint32_t * popped, uint32_t seq) {
    if (*popped > seq) return 0;
    uint64_t t0 = attn_cycles();
    while (*popped <= seq) {
        dma_queue_pop(dq);
        (*popped)++;
    }
    return attn_cycles() - t0;
}

static inline float attn_bits_to_f32(uint32_t u) {
    union { uint32_t u; float f; } c = { u };
    return c.f;
}

/* Specialized R x 4 HMX FP16 matmul with nkt = 4 (M x 128 @ 128 x 128).
 * Zero HVX instructions; runs on Thread 0. */
static __attribute__((noinline)) void attn_hmx_dot_4x4(
    uint16_t * restrict out,
    const uint16_t * restrict act,
    const uint16_t * restrict wt,
    const uint16_t * restrict scales,
    uint32_t R)
{
    asm volatile(HMX_SET_BIAS("%0") :: "r"((unsigned int)scales));
    const size_t dot_stride = 4u * OXN_TILE_ELMS;
    const uint32_t rem_rng  = 4u * OXN_TILE_BYTES - 1u; /* 8191 */
    for (uint32_t r = 0; r < R; ++r) {
        const uint16_t * row_base = act + (size_t)r * dot_stride;
        const uint16_t * col_base = wt;
        uint16_t * out_tile       = out + (size_t)r * 4u * OXN_TILE_ELMS;
        #pragma unroll(4)
        for (uint32_t c = 0; c < 4u; ++c) {
            asm volatile(HMX_CLRACC_F16());
            asm volatile(HMX_LOAD_MPY_DEEP_F16("%1", "%2", "%0")
                         : : "r"(rem_rng), "r"(row_base), "r"(col_base));
            asm volatile(HMX_STORE_AFTER_F16("%0", "%1")
                         : : "r"(out_tile), "r"(0) : "memory");
            col_base += dot_stride;
            out_tile += OXN_TILE_ELMS;
        }
    }
    asm volatile("syncht" ::: "memory");
}

/* =========================================================================
 * HVX math helpers (100% pure HVX, ZERO stack spills!)
 * ========================================================================= */

/* 64-wide interleaved FP16 horizontal max: rotates by multiples of 4 bytes (2 halfwords),
 * keeping even halfwords (row m0) and odd halfwords (row m1) completely independent! */
static inline HVX_Vector attn_hmax_pair_hf(HVX_Vector v) {
    v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, 4));
    return v; /* even lanes = max(row m0), odd lanes = max(row m1) */
}

static inline HVX_Vector attn_hmax_f32(HVX_Vector v) {
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 4));
    return v;
}

static inline HVX_Vector attn_hsum_vec_qf32(HVX_Vector q) {
    q = Q6_Vqf32_vadd_Vqf32Vqf32(q, Q6_V_vror_VR(q, 64));
    q = Q6_Vqf32_vadd_Vqf32Vqf32(q, Q6_V_vror_VR(q, 32));
    q = Q6_Vqf32_vadd_Vqf32Vqf32(q, Q6_V_vror_VR(q, 16));
    q = Q6_Vqf32_vadd_Vqf32Vqf32(q, Q6_V_vror_VR(q, 8));
    q = Q6_Vqf32_vadd_Vqf32Vqf32(q, Q6_V_vror_VR(q, 4));
    return Q6_Vsf_equals_Vqf32(q);
}

/* Lockstep pair of 64-wide Vqf16 base-2 exponentials (128 elements in parallel!).
 * Interleaving (y0, y1) lets Hexagon VLIW dual-issue MPY (slot 2) alongside ALU/perm/mem (slots 0/1/3).
 * Uses magic = 1536.0 (0x6600) so ULP is exact 1.0 for all y in [-512, 511]. */
static inline HVX_VectorPair attn_exp2_16x_hf_pair(HVX_Vector y0, HVX_Vector y1, int deg4) {
    const HVX_Vector c_lo     = Q6_Vh_vsplat_R(0xcc80u); /* -18.0 in IEEE FP16 */
    const HVX_Vector magic_hf = Q6_Vh_vsplat_R(0x6600u); /* 1536.0 in IEEE FP16 */
    const HVX_Vector vzero    = Q6_V_vzero();
    const HVX_VectorPred ok0  = Q6_Q_vcmp_gt_VhfVhf(y0, c_lo);
    const HVX_VectorPred ok1  = Q6_Q_vcmp_gt_VhfVhf(y1, c_lo);
    y0 = Q6_V_vmux_QVV(ok0, y0, c_lo);
    y1 = Q6_V_vmux_QVV(ok1, y1, c_lo);

    HVX_Vector t0  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(y0, magic_hf));
    HVX_Vector t1  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(y1, magic_hf));
    HVX_Vector ni0 = Q6_Vh_vsub_VhVh(t0, magic_hf);
    HVX_Vector ni1 = Q6_Vh_vsub_VhVh(t1, magic_hf);
    HVX_Vector nf0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(t0, magic_hf));
    HVX_Vector nf1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(t1, magic_hf));
    HVX_Vector f0  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(y0, nf0));
    HVX_Vector f1  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(y1, nf1));

    const HVX_Vector c3 = Q6_Vh_vsplat_R(0x2b1bu); /* 0.055511 */
    const HVX_Vector c2 = Q6_Vh_vsplat_R(0x33b0u); /* 0.240234 */
    const HVX_Vector c1 = Q6_Vh_vsplat_R(0x398cu); /* 0.693359 */
    const HVX_Vector c0 = Q6_Vh_vsplat_R(0x3c00u); /* 1.0      */

    HVX_Vector p0, p1;
    if (deg4) {
        const HVX_Vector c4 = Q6_Vh_vsplat_R(0x20ecu); /* 0.009613 */
        p0 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(c4, f0), c3);
        p1 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(c4, f1), c3);
        p0 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(p0, f0), c2);
        p1 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(p1, f1), c2);
    } else {
        p0 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(c3, f0), c2);
        p1 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(c3, f1), c2);
    }
    p0 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(p0, f0), c1);
    p1 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(p1, f1), c1);
    p0 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(p0, f0), c0);
    p1 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(p1, f1), c0);

    const HVX_Vector bias19 = Q6_Vh_vsplat_R(19);
    HVX_Vector pw0 = Q6_Vh_vasl_VhR(Q6_Vh_vadd_VhVh(ni0, bias19), 10);
    HVX_Vector pw1 = Q6_Vh_vasl_VhR(Q6_Vh_vadd_VhVh(ni1, bias19), 10);
    HVX_Vector e0  = Q6_V_vmux_QVV(ok0, Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(p0, pw0)), vzero);
    HVX_Vector e1  = Q6_V_vmux_QVV(ok1, Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(p1, pw1)), vzero);
    return Q6_W_vcombine_VV(e1, e0);
}

/* Lockstep FP32 pair: returns (2^(bias_exp - 127)) * 2^y for y <= 0, exact 0.0f for y <= -126.0f.
 * Used for FP32 online merge (alpha/beta), masked softmax, and sigmoid. */
static inline HVX_VectorPair attn_exp2_neg_pair_f32(HVX_Vector y0, HVX_Vector y1, int32_t bias_exp) {
    const HVX_Vector c_lo    = hvx_vec_splat_f32(-126.0f);
    const HVX_Vector zero    = Q6_V_vzero();
    const HVX_VectorPred ok0 = Q6_Q_vcmp_gt_VsfVsf(y0, c_lo);
    const HVX_VectorPred ok1 = Q6_Q_vcmp_gt_VsfVsf(y1, c_lo);
    y0 = Q6_V_vmux_QVV(ok0, y0, c_lo);
    y1 = Q6_V_vmux_QVV(ok1, y1, c_lo);

    const HVX_Vector magic   = hvx_vec_splat_f32(12582912.0f);
    const HVX_Vector magic_i = Q6_V_vsplat_R(0x4b400000);

    HVX_Vector t0  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(y0, magic));
    HVX_Vector t1  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(y1, magic));
    HVX_Vector nf0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(t0, magic));
    HVX_Vector nf1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(t1, magic));
    HVX_Vector ni0 = Q6_Vw_vsub_VwVw(t0, magic_i);
    HVX_Vector ni1 = Q6_Vw_vsub_VwVw(t1, magic_i);
    HVX_Vector f0  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(y0, nf0));
    HVX_Vector f1  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(y1, nf1));

    const HVX_Vector c5 = hvx_vec_splat_f32(0.0013333558f);
    const HVX_Vector c4 = hvx_vec_splat_f32(0.0096181291f);
    const HVX_Vector c3 = hvx_vec_splat_f32(0.0555041087f);
    const HVX_Vector c2 = hvx_vec_splat_f32(0.2402265070f);
    const HVX_Vector c1 = hvx_vec_splat_f32(0.6931471806f);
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
    e0 = Q6_V_vmux_QVV(ok0, e0, zero);
    e1 = Q6_V_vmux_QVV(ok1, e1, zero);
    return Q6_W_vcombine_VV(e1, e0);
}

/* Accurate HVX FP32 reciprocal 1/d for d > 0 (returns 0 where d <= 0). */
static inline HVX_Vector attn_rcp_pos_f32(HVX_Vector d) {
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

/* Lockstep pair of HVX FP32 sigmoids for fused ATTN_F_GATED epilogue. */
static inline HVX_VectorPair attn_sigmoid_pair_f32(HVX_Vector g0, HVX_Vector g1) {
    const HVX_Vector sign_mask = Q6_V_vsplat_R(0x80000000u);
    const HVX_Vector log2e     = hvx_vec_splat_f32(ATTN_LOG2E);
    const HVX_Vector c1        = hvx_vec_splat_f32(1.0f);
    const HVX_Vector two       = hvx_vec_splat_f32(2.0f);
    const HVX_Vector rcp_m     = Q6_V_vsplat_R(0x7ef311c3);

    HVX_Vector y0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_vor_VV(g0, sign_mask), log2e));
    HVX_Vector y1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_vor_VV(g1, sign_mask), log2e));
    HVX_VectorPair ep = attn_exp2_neg_pair_f32(y0, y1, 127);
    HVX_Vector e0 = Q6_V_lo_W(ep);
    HVX_Vector e1 = Q6_V_hi_W(ep);

    HVX_Vector d0  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(c1, e0));
    HVX_Vector d1  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(c1, e1));
    HVX_Vector nd0 = Q6_V_vxor_VV(d0, sign_mask);
    HVX_Vector nd1 = Q6_V_vxor_VV(d1, sign_mask);
    HVX_Vector r0  = Q6_Vw_vsub_VwVw(rcp_m, d0);
    HVX_Vector r1  = Q6_Vw_vsub_VwVw(rcp_m, d1);
    HVX_Vector t0  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(nd0, r0), two));
    HVX_Vector t1  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(nd1, r1), two));
    r0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r0, t0));
    r1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r1, t1));
    t0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(nd0, r0), two));
    t1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(nd1, r1), two));
    r0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r0, t0));
    r1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r1, t1));

    const HVX_Vector zero = Q6_V_vzero();
    HVX_Vector num0 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(zero, g0), e0, c1);
    HVX_Vector num1 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(zero, g1), e1, c1);
    HVX_Vector s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(num0, r0));
    HVX_Vector s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(num1, r1));
    return Q6_W_vcombine_VV(s1, s0);
}

/* =========================================================================
 * HVX Worker 1: Pack K[bk, 128] -> K_wt[4][4] AND V[bk, 128] -> V_wt[4][4]
 * ========================================================================= */
struct attn_pack_kv_job {
    const uint16_t * k_raw;
    const uint16_t * v_raw;
    uint16_t       * k_wt;
    uint16_t       * v_wt;
    uint32_t         bk; /* valid rows in [1, 128] */
};

static __attribute__((noinline)) void attn_pack_kv_worker(void * arg, uint32_t tid, uint32_t nw) {
    const struct attn_pack_kv_job * j = (const struct attn_pack_kv_job *)arg;
    const uint32_t p0 = (64u * tid) / nw;
    const uint32_t p1 = (64u * (tid + 1u)) / nw;
    if (p1 <= p0) return;

    const uint32_t start_row = p0 * 2u;
    const uint32_t end_row   = p1 * 2u;
    const uint32_t bk        = j->bk;

    hmx_interleave_rows_to_tiles((__fp16 *)j->k_wt, (const __fp16 *)j->k_raw,
                                 bk, ATTN_D, ATTN_D, start_row, end_row);
    hvx_gather_sync(j->k_wt);

    const HVX_Vector vzero = Q6_V_vzero();
    for (uint32_t r = start_row; r < end_row; r += 2u) {
        const uint32_t ct    = r >> 5;
        const uint32_t v_idx = (r & 31u) >> 1;
        HVX_Vector v0_lo, v0_hi, v1_lo, v1_hi;
        if (r + 1u < bk) {
            const uint16_t * p_r0 = j->v_raw + (size_t)r * ATTN_D;
            const uint16_t * p_r1 = p_r0 + ATTN_D;
            v0_lo = hvx_vmem(p_r0);
            v0_hi = hvx_vmem(p_r0 + 64u);
            v1_lo = hvx_vmem(p_r1);
            v1_hi = hvx_vmem(p_r1 + 64u);
        } else if (r < bk) {
            const uint16_t * p_r0 = j->v_raw + (size_t)r * ATTN_D;
            v0_lo = hvx_vmem(p_r0);
            v0_hi = hvx_vmem(p_r0 + 64u);
            v1_lo = vzero;
            v1_hi = vzero;
        } else {
            v0_lo = vzero; v0_hi = vzero; v1_lo = vzero; v1_hi = vzero;
        }
        HVX_VectorPair vp0 = Q6_W_vshuff_VVR(v1_lo, v0_lo, -2);
        HVX_VectorPair vp1 = Q6_W_vshuff_VVR(v1_hi, v0_hi, -2);
        uint16_t * dst = j->v_wt + (size_t)ct * OXN_TILE_ELMS + (size_t)v_idx * 64u;
        hvx_vmem(dst + 0u * 4u * OXN_TILE_ELMS) = Q6_V_lo_W(vp0);
        hvx_vmem(dst + 1u * 4u * OXN_TILE_ELMS) = Q6_V_hi_W(vp0);
        hvx_vmem(dst + 2u * 4u * OXN_TILE_ELMS) = Q6_V_lo_W(vp1);
        hvx_vmem(dst + 3u * 4u * OXN_TILE_ELMS) = Q6_V_hi_W(vp1);
    }
}

/* =========================================================================
 * HVX Worker 2: Pack Q_raw -> Q_tiles[R_qb][4] AND reset O_acc, m_run_v, l_run_v
 * ========================================================================= */
struct attn_prep_q_job {
    const uint16_t * q_raw;
    uint16_t       * q_tiles;
    float          * o_acc;
    HVX_Vector     * m_run_v; /* R_qb packed 32-row vectors */
    HVX_Vector     * l_run_v; /* R_qb packed 32-row vectors */
    uint32_t         m_valid; /* bq * gqa */
    uint32_t         r_qb;    /* (m_valid + 31) / 32 */
};

static __attribute__((noinline)) void attn_prep_q_worker(void * arg, uint32_t tid, uint32_t nw) {
    const struct attn_prep_q_job * j = (const struct attn_prep_q_job *)arg;
    const uint32_t r0 = (j->r_qb * tid) / nw;
    const uint32_t r1 = (j->r_qb * (tid + 1u)) / nw;
    if (r1 <= r0) return;

    const HVX_Vector vzero    = Q6_V_vzero();
    const HVX_Vector v_neginf = hvx_vec_splat_f32(ATTN_NEGINF);
    const uint32_t m_valid    = j->m_valid;

    for (uint32_t rt = r0; rt < r1; ++rt) {
        j->m_run_v[rt] = v_neginf;
        j->l_run_v[rt] = vzero;
        for (uint32_t v_idx = 0u; v_idx < 16u; ++v_idx) {
            const uint32_t m0 = rt * 32u + v_idx * 2u;
            const uint32_t m1 = m0 + 1u;
            HVX_Vector q0_lo, q0_hi, q1_lo, q1_hi;
            if (m1 < m_valid) {
                const uint16_t * pr0 = j->q_raw + (size_t)m0 * ATTN_D;
                const uint16_t * pr1 = pr0 + ATTN_D;
                q0_lo = hvx_vmem(pr0);
                q0_hi = hvx_vmem(pr0 + 64u);
                q1_lo = hvx_vmem(pr1);
                q1_hi = hvx_vmem(pr1 + 64u);
            } else if (m0 < m_valid) {
                const uint16_t * pr0 = j->q_raw + (size_t)m0 * ATTN_D;
                q0_lo = hvx_vmem(pr0);
                q0_hi = hvx_vmem(pr0 + 64u);
                q1_lo = vzero;
                q1_hi = vzero;
            } else {
                q0_lo = vzero; q0_hi = vzero; q1_lo = vzero; q1_hi = vzero;
            }
            HVX_VectorPair vp0 = Q6_W_vshuff_VVR(q1_lo, q0_lo, -2);
            HVX_VectorPair vp1 = Q6_W_vshuff_VVR(q1_hi, q0_hi, -2);
            uint16_t * dst = j->q_tiles + (size_t)rt * 4u * OXN_TILE_ELMS + (size_t)v_idx * 64u;
            hvx_vmem(dst + 0u * OXN_TILE_ELMS) = Q6_V_lo_W(vp0);
            hvx_vmem(dst + 1u * OXN_TILE_ELMS) = Q6_V_hi_W(vp0);
            hvx_vmem(dst + 2u * OXN_TILE_ELMS) = Q6_V_lo_W(vp1);
            hvx_vmem(dst + 3u * OXN_TILE_ELMS) = Q6_V_hi_W(vp1);

            float * oa0 = j->o_acc + (size_t)m0 * ATTN_D;
            float * oa1 = oa0 + ATTN_D;
            hvx_vmem(oa0 +  0u) = vzero; hvx_vmem(oa0 + 32u) = vzero;
            hvx_vmem(oa0 + 64u) = vzero; hvx_vmem(oa0 + 96u) = vzero;
            hvx_vmem(oa1 +  0u) = vzero; hvx_vmem(oa1 + 32u) = vzero;
            hvx_vmem(oa1 + 64u) = vzero; hvx_vmem(oa1 + 96u) = vzero;
        }
    }
}

/* =========================================================================
 * HVX Worker 3: 64-wide Vqf16 Base-2 Online Softmax (0 spills, ~2.5x faster!)
 * ========================================================================= */
struct attn_sm_job {
    uint16_t       * sp_tiles;
    HVX_Vector     * m_blk_v; /* R_qb packed 32-row FP32 vectors */
    HVX_Vector     * l_blk_v; /* R_qb packed 32-row FP32 vectors */
    const uint32_t * row_valid_end;
    uint32_t         r_qb;
    uint32_t         k0;
    float            eff_scale_log2e;    /* scale * 8.0f * log2(e) */
    uint16_t         eff_scale_log2e_hf; /* FP16 bits of eff_scale_log2e */
    int              full_valid;         /* 1 => all 128 keys valid & eff_scale_log2e > 0 */
    int              fast_exp;
    int              also_pack_kv;
    struct attn_pack_kv_job kv_job;
};

/* Unmasked 64-wide Vqf16 softmax: processes BOTH row m0 (even) & row m1 (odd) in ONE vector,
 * with lockstep 128-element pairs (y0,y1) and (y2,y3) + 64-wide Vqf16 horizontal sum! */
static inline __attribute__((always_inline)) void attn_sm_full_hf(
    uint16_t * restrict sp_tiles,
    HVX_Vector * restrict m_blk_v,
    HVX_Vector * restrict l_blk_v,
    uint32_t r0, uint32_t r1,
    float eff_scale_log2e, uint16_t eff_scale_log2e_hf, int deg4)
{
    const HVX_Vector v_scale_f32 = hvx_vec_splat_f32(eff_scale_log2e);
    const HVX_Vector v_scale_hf  = Q6_Vh_vsplat_R(eff_scale_log2e_hf);
    const HVX_Vector v_1_16      = hvx_vec_splat_f32(0.0625f);
    const HVX_Vector vzero       = Q6_V_vzero();

    for (uint32_t rt = r0; rt < r1; ++rt) {
        HVX_Vector m_tile = vzero;
        HVX_Vector l_tile = vzero;
        uint16_t * rt_base = sp_tiles + (size_t)rt * 4u * OXN_TILE_ELMS;

        for (uint32_t v_idx = 0u; v_idx < 16u; ++v_idx) {
            uint16_t * sp_base = rt_base + (size_t)v_idx * 64u;

            HVX_Vector v0 = hvx_vmem(sp_base + 0u * OXN_TILE_ELMS);
            HVX_Vector v1 = hvx_vmem(sp_base + 1u * OXN_TILE_ELMS);
            HVX_Vector v2 = hvx_vmem(sp_base + 2u * OXN_TILE_ELMS);
            HVX_Vector v3 = hvx_vmem(sp_base + 3u * OXN_TILE_ELMS);
            HVX_Vector m_hf = attn_hmax_pair_hf(
                Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmax_VhfVhf(v0, v1), Q6_Vhf_vmax_VhfVhf(v2, v3)));

            HVX_VectorPair m_fp32 = hvx_vec_f16_to_f32_shuff(m_hf);
            HVX_Vector vm0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(m_fp32), v_scale_f32));
            HVX_Vector vm1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(m_fp32), v_scale_f32));

            /* Lockstep pair (v0, v1) -> 128 elements in parallel! */
            HVX_Vector y0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vsub_VhfVhf(v0, m_hf), v_scale_hf));
            HVX_Vector y1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vsub_VhfVhf(v1, m_hf), v_scale_hf));
            HVX_VectorPair ep01 = attn_exp2_16x_hf_pair(y0, y1, deg4);
            HVX_Vector e0 = Q6_V_lo_W(ep01);
            HVX_Vector e1 = Q6_V_hi_W(ep01);
            hvx_vmem(sp_base + 0u * OXN_TILE_ELMS) = e0;
            hvx_vmem(sp_base + 1u * OXN_TILE_ELMS) = e1;
            HVX_Vector sum_q16 = Q6_Vqf16_vadd_VhfVhf(e0, e1);

            /* Lockstep pair (v2, v3) -> 128 elements in parallel! */
            HVX_Vector y2 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vsub_VhfVhf(v2, m_hf), v_scale_hf));
            HVX_Vector y3 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vsub_VhfVhf(v3, m_hf), v_scale_hf));
            HVX_VectorPair ep23 = attn_exp2_16x_hf_pair(y2, y3, deg4);
            HVX_Vector e2 = Q6_V_lo_W(ep23);
            HVX_Vector e3 = Q6_V_hi_W(ep23);
            hvx_vmem(sp_base + 2u * OXN_TILE_ELMS) = e2;
            hvx_vmem(sp_base + 3u * OXN_TILE_ELMS) = e3;

            /* 64-wide Vqf16 horizontal sum (16-bit internal mantissa, max 2048.0 << 65504!). */
            sum_q16 = Q6_Vqf16_vadd_Vqf16Vqf16(sum_q16, Q6_Vqf16_vadd_VhfVhf(e2, e3));
            sum_q16 = Q6_Vqf16_vadd_Vqf16Vqf16(sum_q16, Q6_V_vror_VR(sum_q16, 64));
            sum_q16 = Q6_Vqf16_vadd_Vqf16Vqf16(sum_q16, Q6_V_vror_VR(sum_q16, 32));
            sum_q16 = Q6_Vqf16_vadd_Vqf16Vqf16(sum_q16, Q6_V_vror_VR(sum_q16, 16));
            sum_q16 = Q6_Vqf16_vadd_Vqf16Vqf16(sum_q16, Q6_V_vror_VR(sum_q16, 8));
            sum_q16 = Q6_Vqf16_vadd_Vqf16Vqf16(sum_q16, Q6_V_vror_VR(sum_q16, 4));
            HVX_VectorPair vl = hvx_vec_f16_to_f32_shuff(Q6_Vhf_equals_Vqf16(sum_q16));

            m_tile = Q6_V_valign_VVI(vm0, m_tile, 4);
            m_tile = Q6_V_valign_VVI(vm1, m_tile, 4);
            l_tile = Q6_V_valign_VVI(Q6_V_lo_W(vl), l_tile, 4);
            l_tile = Q6_V_valign_VVI(Q6_V_hi_W(vl), l_tile, 4);
        }

        m_blk_v[rt] = m_tile;
        l_blk_v[rt] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(l_tile, v_1_16));
    }
}

static __attribute__((noinline)) void attn_sm_full_hf_deg4(
    uint16_t * restrict sp_tiles, HVX_Vector * restrict m_blk_v, HVX_Vector * restrict l_blk_v,
    uint32_t r0, uint32_t r1, float eff_scale_log2e, uint16_t eff_scale_log2e_hf)
{
    attn_sm_full_hf(sp_tiles, m_blk_v, l_blk_v, r0, r1, eff_scale_log2e, eff_scale_log2e_hf, 1);
}

static __attribute__((noinline)) void attn_sm_full_hf_deg3(
    uint16_t * restrict sp_tiles, HVX_Vector * restrict m_blk_v, HVX_Vector * restrict l_blk_v,
    uint32_t r0, uint32_t r1, float eff_scale_log2e, uint16_t eff_scale_log2e_hf)
{
    attn_sm_full_hf(sp_tiles, m_blk_v, l_blk_v, r0, r1, eff_scale_log2e, eff_scale_log2e_hf, 0);
}

/* Masked / diagonal / tail block softmax in exact FP32 (handles arbitrary causal & tail masks). */
static __attribute__((noinline)) void attn_sm_masked(
    uint16_t * restrict sp_tiles,
    HVX_Vector * restrict m_blk_v,
    HVX_Vector * restrict l_blk_v,
    const uint32_t * restrict row_valid_end,
    uint32_t r0, uint32_t r1, uint32_t k0, float eff_scale_log2e)
{
    const HVX_Vector v_scale  = hvx_vec_splat_f32(eff_scale_log2e);
    const HVX_Vector v_neginf = hvx_vec_splat_f32(ATTN_NEGINF);
    const HVX_Vector v_1_16   = hvx_vec_splat_f32(0.0625f);
    const HVX_Vector vzero    = Q6_V_vzero();

    for (uint32_t rt = r0; rt < r1; ++rt) {
        HVX_Vector m_tile = vzero;
        HVX_Vector l_tile = vzero;
        uint16_t * rt_base = sp_tiles + (size_t)rt * 4u * OXN_TILE_ELMS;

        for (uint32_t v_idx = 0u; v_idx < 16u; ++v_idx) {
            const uint32_t m0  = rt * 32u + v_idx * 2u;
            const uint32_t m1  = m0 + 1u;
            const uint32_t ve0 = row_valid_end[m0];
            const uint32_t ve1 = row_valid_end[m1];
            uint16_t * sp_base = rt_base + (size_t)v_idx * 64u;

            if (ve0 <= k0 && ve1 <= k0) {
                hvx_vmem(sp_base + 0u * OXN_TILE_ELMS) = vzero;
                hvx_vmem(sp_base + 1u * OXN_TILE_ELMS) = vzero;
                hvx_vmem(sp_base + 2u * OXN_TILE_ELMS) = vzero;
                hvx_vmem(sp_base + 3u * OXN_TILE_ELMS) = vzero;
                m_tile = Q6_V_valign_VVI(v_neginf, m_tile, 4);
                m_tile = Q6_V_valign_VVI(v_neginf, m_tile, 4);
                l_tile = Q6_V_valign_VVI(vzero, l_tile, 4);
                l_tile = Q6_V_valign_VVI(vzero, l_tile, 4);
                continue;
            }

            HVX_Vector max0 = v_neginf;
            HVX_Vector max1 = v_neginf;
            #pragma clang loop unroll(disable)
            for (uint32_t ct = 0u; ct < 4u; ++ct) {
                HVX_VectorPair vp = hvx_vec_f16_to_f32_shuff(hvx_vmem(sp_base + (size_t)ct * OXN_TILE_ELMS));
                HVX_Vector a0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vp), v_scale));
                HVX_Vector a1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vp), v_scale));
                const uint32_t ks = k0 + ct * 32u;
                if (ks >= ve0) a0 = v_neginf;
                else if (ks + 32u > ve0) a0 = Q6_V_vmux_QVV(Q6_Q_vsetq_R((ve0 - ks) * 4u), a0, v_neginf);
                if (ks >= ve1) a1 = v_neginf;
                else if (ks + 32u > ve1) a1 = Q6_V_vmux_QVV(Q6_Q_vsetq_R((ve1 - ks) * 4u), a1, v_neginf);
                max0 = Q6_Vsf_vmax_VsfVsf(max0, a0);
                max1 = Q6_Vsf_vmax_VsfVsf(max1, a1);
            }
            HVX_Vector vm0 = attn_hmax_f32(max0);
            HVX_Vector vm1 = attn_hmax_f32(max1);

            const int has0 = (ve0 > k0);
            const int has1 = (ve1 > k0);
            HVX_Vector sum0_q = vzero;
            HVX_Vector sum1_q = vzero;

            #pragma clang loop unroll(disable)
            for (uint32_t ct = 0u; ct < 4u; ++ct) {
                HVX_VectorPair vp = hvx_vec_f16_to_f32_shuff(hvx_vmem(sp_base + (size_t)ct * OXN_TILE_ELMS));
                HVX_Vector a0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vp), v_scale));
                HVX_Vector a1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vp), v_scale));
                const uint32_t ks = k0 + ct * 32u;
                if (ks >= ve0) a0 = v_neginf;
                else if (ks + 32u > ve0) a0 = Q6_V_vmux_QVV(Q6_Q_vsetq_R((ve0 - ks) * 4u), a0, v_neginf);
                if (ks >= ve1) a1 = v_neginf;
                else if (ks + 32u > ve1) a1 = Q6_V_vmux_QVV(Q6_Q_vsetq_R((ve1 - ks) * 4u), a1, v_neginf);

                HVX_Vector d0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(a0, vm0));
                HVX_Vector d1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(a1, vm1));
                HVX_VectorPair ep = attn_exp2_neg_pair_f32(d0, d1, 131);
                HVX_Vector e0 = has0 ? Q6_V_lo_W(ep) : vzero;
                HVX_Vector e1 = has1 ? Q6_V_hi_W(ep) : vzero;
                sum0_q = Q6_Vqf32_vadd_Vqf32Vsf(sum0_q, e0);
                sum1_q = Q6_Vqf32_vadd_Vqf32Vsf(sum1_q, e1);
                hvx_vmem(sp_base + (size_t)ct * OXN_TILE_ELMS) = hvx_vec_f32_to_f16_shuff(e0, e1);
            }

            HVX_Vector vl0 = has0 ? attn_hsum_vec_qf32(sum0_q) : vzero;
            HVX_Vector vl1 = has1 ? attn_hsum_vec_qf32(sum1_q) : vzero;
            m_tile = Q6_V_valign_VVI(has0 ? vm0 : v_neginf, m_tile, 4);
            m_tile = Q6_V_valign_VVI(has1 ? vm1 : v_neginf, m_tile, 4);
            l_tile = Q6_V_valign_VVI(vl0, l_tile, 4);
            l_tile = Q6_V_valign_VVI(vl1, l_tile, 4);
        }

        m_blk_v[rt] = m_tile;
        l_blk_v[rt] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(l_tile, v_1_16));
    }
}

static __attribute__((noinline)) void attn_softmax_worker(void * arg, uint32_t tid, uint32_t nw) {
    const struct attn_sm_job * j = (const struct attn_sm_job *)arg;
    const uint32_t r0 = (j->r_qb * tid) / nw;
    const uint32_t r1 = (j->r_qb * (tid + 1u)) / nw;
    if (r1 > r0) {
        if (j->full_valid) {
            if (j->fast_exp) {
                attn_sm_full_hf_deg3(j->sp_tiles, j->m_blk_v, j->l_blk_v, r0, r1,
                                     j->eff_scale_log2e, j->eff_scale_log2e_hf);
            } else {
                attn_sm_full_hf_deg4(j->sp_tiles, j->m_blk_v, j->l_blk_v, r0, r1,
                                     j->eff_scale_log2e, j->eff_scale_log2e_hf);
            }
        } else {
            attn_sm_masked(j->sp_tiles, j->m_blk_v, j->l_blk_v, j->row_valid_end,
                           r0, r1, j->k0, j->eff_scale_log2e);
        }
    }
    if (j->also_pack_kv) {
        attn_pack_kv_worker((void *)&j->kv_job, tid, nw);
    }
}

/* =========================================================================
 * HVX Worker 4: Zero-Spill Online FP32 O_acc Merge
 * Computes ALL 32 rows of alpha & beta in ONE single exp2 call per tile!
 * ========================================================================= */
struct attn_merge_job {
    const uint16_t   * pv_tiles;
    const HVX_Vector * m_blk_v;
    const HVX_Vector * l_blk_v;
    float            * o_acc;
    HVX_Vector       * m_run_v;
    HVX_Vector       * l_run_v;
    HVX_Vector       * ab_vtcm; /* 2*R_qb VTCM vectors: [2*rt]=alpha[32], [2*rt+1]=beta[32] */
    uint32_t           r_qb;
};

static __attribute__((noinline)) void attn_merge_worker(void * arg, uint32_t tid, uint32_t nw) {
    const struct attn_merge_job * j = (const struct attn_merge_job *)arg;
    const uint32_t r0 = (j->r_qb * tid) / nw;
    const uint32_t r1 = (j->r_qb * (tid + 1u)) / nw;
    if (r1 <= r0) return;

    const HVX_Vector zero = Q6_V_vzero();
    const HVX_Vector one  = hvx_vec_splat_f32(1.0f);

    for (uint32_t rt = r0; rt < r1; ++rt) {
        HVX_Vector vm_r = j->m_run_v[rt];
        HVX_Vector vm_b = j->m_blk_v[rt];
        HVX_Vector vl_r = j->l_run_v[rt];
        HVX_Vector vl_b = j->l_blk_v[rt];

        HVX_VectorPred hb = Q6_Q_vcmp_gt_VsfVsf(vl_b, zero);
        HVX_VectorPred hr = Q6_Q_vcmp_gt_VsfVsf(vl_r, zero);
        HVX_Vector vm_n = Q6_V_vmux_QVV(hb, Q6_V_vmux_QVV(hr, Q6_Vsf_vmax_VsfVsf(vm_r, vm_b), vm_b), vm_r);

        HVX_VectorPair eab = attn_exp2_neg_pair_f32(
            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vm_r, vm_n)),
            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vm_b, vm_n)), 127);

        HVX_Vector va = Q6_V_vmux_QVV(hb, Q6_V_vmux_QVV(hr, Q6_V_lo_W(eab), zero), one);
        HVX_Vector vb = Q6_V_vmux_QVV(hb, Q6_V_vmux_QVV(hr, Q6_V_hi_W(eab), one),  zero);

        j->m_run_v[rt] = vm_n;
        j->l_run_v[rt] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                             Q6_Vqf32_vmpy_VsfVsf(va, vl_r), Q6_Vqf32_vmpy_VsfVsf(vb, vl_b)));
        j->ab_vtcm[2u * rt + 0u] = va;
        /* Pack beta[0..31] as 32 FP16s in the low 64 bytes of ab_vtcm[2*rt+1]:
         * each 32-bit word v_idx holds (f16(beta[2*v_idx]), f16(beta[2*v_idx+1]))!
         * Splatting that word feeds Q6_Wqf32_vmpy_VhfVhf(pv, vb_hf) directly (1 op for convert+mul!). */
        j->ab_vtcm[2u * rt + 1u] = hvx_vec_f32_to_f16(vb, vb);
    }
    asm volatile("syncht" ::: "memory");

    for (uint32_t rt = r0; rt < r1; ++rt) {
        const uint32_t * a_ptr    = (const uint32_t *)&j->ab_vtcm[2u * rt + 0u];
        const uint32_t * b_hf_ptr = (const uint32_t *)&j->ab_vtcm[2u * rt + 1u];
        const uint16_t * rt_pv    = j->pv_tiles + (size_t)rt * 4u * OXN_TILE_ELMS;
        float * rt_oa             = j->o_acc + (size_t)rt * 32u * ATTN_D;

        for (uint32_t v_idx = 0u; v_idx < 16u; ++v_idx) {
            const uint32_t m0    = v_idx * 2u;
            const uint32_t m1    = m0 + 1u;
            const uint32_t a0_u  = a_ptr[m0];
            const uint32_t a1_u  = a_ptr[m1];
            const uint32_t bhf_u = b_hf_ptr[v_idx];
            if (a0_u == 0x3f800000u && a1_u == 0x3f800000u && bhf_u == 0u) continue;

            const HVX_Vector vb_hf   = Q6_V_vsplat_R((int32_t)bhf_u);
            const uint16_t * pv_base = rt_pv + (size_t)v_idx * 64u;
            float * oa0              = rt_oa + (size_t)m0 * ATTN_D;
            float * oa1              = oa0 + ATTN_D;

            if (a0_u == 0x3f800000u && a1_u == 0x3f800000u) {
                /* Fast path (85%+ of blocks): alpha0 == 1.0 && alpha1 == 1.0 -> O_acc += PV * beta! */
                #pragma unroll(4)
                for (uint32_t dt = 0u; dt < 4u; ++dt) {
                    HVX_VectorPair pv_q = Q6_Wqf32_vmpy_VhfVhf(hvx_vmem(pv_base + (size_t)dt * OXN_TILE_ELMS), vb_hf);
                    HVX_Vector o0 = hvx_vmem(oa0 + (size_t)dt * 32u);
                    HVX_Vector o1 = hvx_vmem(oa1 + (size_t)dt * 32u);
                    hvx_vmem(oa0 + (size_t)dt * 32u) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_lo_W(pv_q), o0));
                    hvx_vmem(oa1 + (size_t)dt * 32u) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_hi_W(pv_q), o1));
                }
            } else {
                const HVX_Vector va0 = Q6_V_vsplat_R((int32_t)a0_u);
                const HVX_Vector va1 = Q6_V_vsplat_R((int32_t)a1_u);
                #pragma unroll(4)
                for (uint32_t dt = 0u; dt < 4u; ++dt) {
                    HVX_VectorPair pv_q = Q6_Wqf32_vmpy_VhfVhf(hvx_vmem(pv_base + (size_t)dt * OXN_TILE_ELMS), vb_hf);
                    HVX_Vector o0 = hvx_vmem(oa0 + (size_t)dt * 32u);
                    HVX_Vector o1 = hvx_vmem(oa1 + (size_t)dt * 32u);
                    hvx_vmem(oa0 + (size_t)dt * 32u) = Q6_Vsf_equals_Vqf32(
                        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(o0, va0), Q6_V_lo_W(pv_q)));
                    hvx_vmem(oa1 + (size_t)dt * 32u) = Q6_Vsf_equals_Vqf32(
                        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(o1, va1), Q6_V_hi_W(pv_q)));
                }
            }
        }
    }
}

/* =========================================================================
 * HVX Worker 5: Final normalization (O_acc * inv_l), optional sigmoid(gate),
 * and output packing (row-major FP16 or HMX activation tiles).
 * ========================================================================= */
struct attn_epilogue_job {
    const float      * o_acc;
    const HVX_Vector * l_run_v;
    HVX_Vector       * inv_l_vtcm;
    const uint16_t   * gate_raw;
    uint16_t         * o_out;
    uint32_t           r_qb;
    uint32_t           bq;
    uint32_t           gqa;
    uint32_t           bq_tok;
    uint32_t           write_rows;
    int                out_tiles;
};

static __attribute__((noinline)) void attn_rcp_l_worker(void * arg, uint32_t tid, uint32_t nw) {
    const struct attn_epilogue_job * j = (const struct attn_epilogue_job *)arg;
    const uint32_t r0 = (j->r_qb * tid) / nw;
    const uint32_t r1 = (j->r_qb * (tid + 1u)) / nw;
    for (uint32_t rt = r0; rt < r1; ++rt) {
        j->inv_l_vtcm[rt] = attn_rcp_pos_f32(j->l_run_v[rt]);
    }
}

static inline __attribute__((always_inline)) void attn_norm_row_ungated(
    HVX_Vector * o0, HVX_Vector * o1, HVX_Vector * o2, HVX_Vector * o3,
    const float * o_acc, const uint32_t * inv_l_ptr, uint32_t m)
{
    const HVX_Vector v_inv = Q6_V_vsplat_R((int32_t)inv_l_ptr[m]);
    const float * src = o_acc + (size_t)m * ATTN_D;
    *o0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(src +  0u), v_inv));
    *o1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(src + 32u), v_inv));
    *o2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(src + 64u), v_inv));
    *o3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(src + 96u), v_inv));
}

static __attribute__((noinline)) void attn_epilogue_row_ungated(
    const struct attn_epilogue_job * j, uint32_t start, uint32_t end)
{
    const uint32_t * inv_l_ptr = (const uint32_t *)j->inv_l_vtcm;
    for (uint32_t m = start; m < end; ++m) {
        HVX_Vector o0, o1, o2, o3;
        attn_norm_row_ungated(&o0, &o1, &o2, &o3, j->o_acc, inv_l_ptr, m);
        uint16_t * dst = j->o_out + (size_t)m * ATTN_D;
        hvx_vmem(dst)       = hvx_vec_f32_to_f16(o0, o1);
        hvx_vmem(dst + 64u) = hvx_vec_f32_to_f16(o2, o3);
    }
}

static __attribute__((noinline)) void attn_epilogue_row_gated(
    const struct attn_epilogue_job * j, uint32_t start, uint32_t end)
{
    const uint32_t * inv_l_ptr = (const uint32_t *)j->inv_l_vtcm;
    for (uint32_t m = start; m < end; ++m) {
        const HVX_Vector v_inv = Q6_V_vsplat_R((int32_t)inv_l_ptr[m]);
        const float * src      = j->o_acc + (size_t)m * ATTN_D;
        const uint16_t * gp    = j->gate_raw + (size_t)m * ATTN_D;
        uint16_t * dst         = j->o_out + (size_t)m * ATTN_D;

        HVX_VectorPair pg0 = hvx_vec_f16_to_f32(hvx_vmem(gp));
        HVX_VectorPair sg0 = attn_sigmoid_pair_f32(Q6_V_lo_W(pg0), Q6_V_hi_W(pg0));
        HVX_Vector o0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
                            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(src +  0u), v_inv)),
                            Q6_V_lo_W(sg0)));
        HVX_Vector o1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
                            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(src + 32u), v_inv)),
                            Q6_V_hi_W(sg0)));
        hvx_vmem(dst) = hvx_vec_f32_to_f16(o0, o1);

        HVX_VectorPair pg1 = hvx_vec_f16_to_f32(hvx_vmem(gp + 64u));
        HVX_VectorPair sg1 = attn_sigmoid_pair_f32(Q6_V_lo_W(pg1), Q6_V_hi_W(pg1));
        HVX_Vector o2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
                            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(src + 64u), v_inv)),
                            Q6_V_lo_W(sg1)));
        HVX_Vector o3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
                            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(src + 96u), v_inv)),
                            Q6_V_hi_W(sg1)));
        hvx_vmem(dst + 64u) = hvx_vec_f32_to_f16(o2, o3);
    }
}

static inline void attn_norm_gate_row(HVX_Vector out4[4],
                                      const float * o_acc,
                                      const uint32_t * inv_l_ptr,
                                      const uint16_t * gate_raw,
                                      uint32_t m) {
    const HVX_Vector v_inv = Q6_V_vsplat_R((int32_t)inv_l_ptr[m]);
    const float * src = o_acc + (size_t)m * ATTN_D;
    out4[0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(src +  0u), v_inv));
    out4[1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(src + 32u), v_inv));
    out4[2] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(src + 64u), v_inv));
    out4[3] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(src + 96u), v_inv));
    if (gate_raw) {
        const uint16_t * gp = gate_raw + (size_t)m * ATTN_D;
        HVX_VectorPair pg0 = hvx_vec_f16_to_f32(hvx_vmem(gp));
        HVX_VectorPair sg0 = attn_sigmoid_pair_f32(Q6_V_lo_W(pg0), Q6_V_hi_W(pg0));
        out4[0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(out4[0], Q6_V_lo_W(sg0)));
        out4[1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(out4[1], Q6_V_hi_W(sg0)));
        HVX_VectorPair pg1 = hvx_vec_f16_to_f32(hvx_vmem(gp + 64u));
        HVX_VectorPair sg1 = attn_sigmoid_pair_f32(Q6_V_lo_W(pg1), Q6_V_hi_W(pg1));
        out4[2] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(out4[2], Q6_V_lo_W(sg1)));
        out4[3] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(out4[3], Q6_V_hi_W(sg1)));
    }
}

static __attribute__((noinline)) void attn_epilogue_worker(void * arg, uint32_t tid, uint32_t nw) {
    const struct attn_epilogue_job * j = (const struct attn_epilogue_job *)arg;
    const uint32_t gqa = j->gqa;
    const uint32_t bq  = j->bq;
    const uint32_t * inv_l_ptr = (const uint32_t *)j->inv_l_vtcm;

    if (!j->out_tiles) {
        const uint32_t m_valid = bq * gqa;
        const uint32_t start   = (m_valid * tid) / nw;
        const uint32_t end     = (m_valid * (tid + 1u)) / nw;
        if (j->gate_raw) {
            attn_epilogue_row_gated(j, start, end);
        } else {
            attn_epilogue_row_ungated(j, start, end);
        }
        return;
    }

    const uint32_t n_pairs = j->write_rows >> 1;
    const uint32_t total   = n_pairs * gqa;
    const uint32_t start   = (total * tid) / nw;
    const uint32_t end     = (total * (tid + 1u)) / nw;
    const HVX_Vector vzero = Q6_V_vzero();
    const int full_rt      = (j->bq_tok >= 32u);

    for (uint32_t idx = start; idx < end; ++idx) {
        const uint32_t tp  = idx / gqa;
        const uint32_t g   = idx - tp * gqa;
        const uint32_t t_e = tp * 2u;
        const uint32_t t_o = t_e + 1u;

        HVX_Vector oe[4], oo[4];
        if (t_e < bq) {
            attn_norm_gate_row(oe, j->o_acc, inv_l_ptr, j->gate_raw, t_e * gqa + g);
        } else {
            oe[0] = vzero; oe[1] = vzero; oe[2] = vzero; oe[3] = vzero;
        }
        if (t_o < bq) {
            attn_norm_gate_row(oo, j->o_acc, inv_l_ptr, j->gate_raw, t_o * gqa + g);
        } else {
            oo[0] = vzero; oo[1] = vzero; oo[2] = vzero; oo[3] = vzero;
        }

        if (full_rt) {
            const uint32_t rt_local  = t_e >> 5;
            const uint32_t v_in_tile = (t_e & 31u) >> 1;
            uint16_t * base = j->o_out
                            + ((size_t)rt_local * gqa * 4u + (size_t)g * 4u) * OXN_TILE_ELMS
                            + (size_t)v_in_tile * 64u;
            hvx_vmem(base + 0u * OXN_TILE_ELMS) = hvx_vec_f32_to_f16_shuff(oe[0], oo[0]);
            hvx_vmem(base + 1u * OXN_TILE_ELMS) = hvx_vec_f32_to_f16_shuff(oe[1], oo[1]);
            hvx_vmem(base + 2u * OXN_TILE_ELMS) = hvx_vec_f32_to_f16_shuff(oe[2], oo[2]);
            hvx_vmem(base + 3u * OXN_TILE_ELMS) = hvx_vec_f32_to_f16_shuff(oe[3], oo[3]);
        } else {
            const size_t slice_elms = (size_t)n_pairs * 64u;
            uint16_t * base = j->o_out + ((size_t)g * 4u) * slice_elms + (size_t)tp * 64u;
            hvx_vmem(base + 0u * slice_elms) = hvx_vec_f32_to_f16_shuff(oe[0], oo[0]);
            hvx_vmem(base + 1u * slice_elms) = hvx_vec_f32_to_f16_shuff(oe[1], oo[1]);
            hvx_vmem(base + 2u * slice_elms) = hvx_vec_f32_to_f16_shuff(oe[2], oo[2]);
            hvx_vmem(base + 3u * slice_elms) = hvx_vec_f32_to_f16_shuff(oe[3], oo[3]);
        }
    }
}

static inline void attn_run_sync(struct oxn_hvx_pool * pool, uint32_t nw, oxn_pool_fn fn, void * ctx) {
    if (nw > 0u) {
        oxn_hvx_pool_submit(pool, fn, ctx);
        oxn_hvx_pool_wait(pool);
    } else {
        fn(ctx, 0u, 1u);
    }
}

/* =========================================================================
 * Main entry: oxn_attn_run (Thread 0: HMX + UDMA orchestrator, 0 HVX ops!)
 * ========================================================================= */
int oxn_attn_run(uint8_t * vtcm, uint32_t vtcm_bytes, dma_queue * dq,
                 struct oxn_hvx_pool * pool,
                 const uint16_t * q_ddr,
                 const uint16_t * gate_ddr,
                 const uint16_t * k_ddr,
                 const uint16_t * v_ddr,
                 uint16_t * o_ddr,
                 uint32_t nq, uint32_t nkv,
                 uint32_t hq, uint32_t hkv,
                 uint32_t q_pos0,
                 uint32_t kv_head_stride_elems,
                 uint32_t scale_f32_bits,
                 uint32_t flags,
                 uint32_t head_dim,
                 struct oxn_gemm_stats * st)
{
    const uint64_t c_start = attn_cycles();
    memset(st, 0, sizeof(*st));

    if (head_dim != ATTN_D || !nq || !nkv || !hq || !hkv || (hq % hkv) != 0u) {
        return OXN_GEMM_EDIM;
    }

    const uint32_t gqa             = hq / hkv;
    const int causal               = (flags & OXN_ATTN_F_CAUSAL) != 0u;
    const int gated                = (flags & OXN_ATTN_F_GATED) != 0u;
    const int out_tiles            = (flags & OXN_ATTN_F_OUT_HMX_TILES) != 0u;
    const int fast_exp             = (flags & OXN_ATTN_F_FAST_EXP) != 0u;
    const float eff_scale_log2e    = attn_bits_to_f32(scale_f32_bits) * (8.0f * ATTN_LOG2E);
    const uint16_t eff_scale_hf    = oxn_f2h(eff_scale_log2e);
    /* Use exact FP32 value of eff_scale_hf for m_blk so m_blk matches the 64-wide Vqf16 scale! */
    const float eff_scale_hf_exact = oxn_h2f(eff_scale_hf);
    const int hf_scale_ok          = (eff_scale_log2e > 1.0e-3f && eff_scale_log2e < 1024.0f);

    const uint32_t bq_tok = oxn_attn_choose_bq_tok(gqa, nq, flags, vtcm_bytes);
    if (bq_tok == 0u) return OXN_GEMM_EVTCM;

    const uint32_t M     = bq_tok * gqa;
    const uint32_t R     = (M + 31u) / 32u;
    const uint32_t M_pad = R * 32u;
    if (M_pad > ATTN_MAX_M_PAD) return OXN_GEMM_EDIM;

    const uint32_t nkv_eff = (causal && (q_pos0 + nq < nkv)) ? (q_pos0 + nq) : nkv;
    const uint32_t n_kblk  = (nkv_eff + ATTN_BK - 1u) / ATTN_BK;
    const int resident_kv  = (oxn_attn_vtcm_resident_need(bq_tok, gqa, flags, n_kblk) <= (uint64_t)vtcm_bytes) ? 1 : 0;

    /* Partition VTCM (all buffers 2048-byte aligned). */
    const uint32_t hdr_sz    = 4096u;
    const uint32_t q_raw_sz  = R * 8192u;
    const uint32_t q_tile_sz = R * 8192u;
    const uint32_t sp_sz     = R * 8192u;
    const uint32_t pv_sz     = R * 8192u;
    const uint32_t o_acc_sz  = R * 16384u;
    const uint32_t ml_sz     = oxn_attn_au2048(8u * R * 128u);
    const uint32_t o_rows    = (out_tiles && bq_tok < 32u) ? 32u : bq_tok;
    const uint32_t o_out_sz  = oxn_attn_au2048(o_rows * gqa * ATTN_D * 2u);
    const uint32_t gate_sz   = gated ? q_raw_sz : 0u;
    const uint32_t kv_blk_sz = OXN_ATTN_KV_BLK_BYTES; /* 32 KiB */

    uint8_t * p = vtcm;
    uint16_t * scales_qk     = (uint16_t *)(p + 0u);
    uint16_t * scales_pv     = (uint16_t *)(p + 256u);
    uint32_t * row_valid_end = (uint32_t *)(p + 1024u);
    p += hdr_sz;

    uint16_t * q_raw[2];
    q_raw[0] = (uint16_t *)p; p += q_raw_sz;
    q_raw[1] = (uint16_t *)p; p += q_raw_sz;

    uint16_t * q_tiles = (uint16_t *)p; p += q_tile_sz;

    uint16_t * sp_tiles[2];
    sp_tiles[0] = (uint16_t *)p; p += sp_sz;
    sp_tiles[1] = (uint16_t *)p; p += sp_sz;

    uint16_t * pv_tiles[2];
    pv_tiles[0] = (uint16_t *)p; p += pv_sz;
    pv_tiles[1] = (uint16_t *)p; p += pv_sz;

    float * o_acc = (float *)p; p += o_acc_sz;

    HVX_Vector * ml_base    = (HVX_Vector *)p; p += ml_sz;
    HVX_Vector * m_run_v    = ml_base + 0u * R;
    HVX_Vector * l_run_v    = ml_base + 1u * R;
    HVX_Vector * m_blk_v[2] = { ml_base + 2u * R, ml_base + 3u * R };
    HVX_Vector * l_blk_v[2] = { ml_base + 4u * R, ml_base + 5u * R };
    HVX_Vector * ab_vtcm    = ml_base + 6u * R; /* 2 * R vectors */

    uint16_t * o_out[2];
    o_out[0] = (uint16_t *)p; p += o_out_sz;
    o_out[1] = (uint16_t *)p; p += o_out_sz;

    uint16_t * gate_raw = NULL;
    if (gated) {
        gate_raw = (uint16_t *)p; p += gate_sz;
    }

    uint16_t * k_raw[2];
    uint16_t * v_raw[2];
    k_raw[0] = (uint16_t *)p; p += kv_blk_sz;
    k_raw[1] = (uint16_t *)p; p += kv_blk_sz;
    v_raw[0] = (uint16_t *)p; p += kv_blk_sz;
    v_raw[1] = (uint16_t *)p; p += kv_blk_sz;

    uint16_t * k_wt_base = NULL;
    uint16_t * v_wt_base = NULL;
    if (resident_kv) {
        k_wt_base = (uint16_t *)p; p += (size_t)n_kblk * kv_blk_sz;
        v_wt_base = (uint16_t *)p; p += (size_t)n_kblk * kv_blk_sz;
    } else {
        k_wt_base = (uint16_t *)p; p += 2u * kv_blk_sz;
        v_wt_base = (uint16_t *)p; p += 2u * kv_blk_sz;
    }

    st->vtcm_used = (uint32_t)(p - vtcm);
    st->rblk      = R;
    st->cblk      = ATTN_CK;
    if (st->vtcm_used > vtcm_bytes) return OXN_GEMM_EVTCM;

    {
        volatile uint32_t * sqk = (volatile uint32_t *)scales_qk;
        volatile uint32_t * spv = (volatile uint32_t *)scales_pv;
        for (int i = 0; i < 32; i++) {
            sqk[i] = ATTN_HMX_SCALE_QK;
            spv[i] = ATTN_HMX_SCALE_PV;
        }
        for (int i = 32; i < 64; i++) {
            sqk[i] = 0u;
            spv[i] = 0u;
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

    const uint32_t n_qb = (nq + bq_tok - 1u) / bq_tok;

    for (uint32_t hkv_i = 0u; hkv_i < hkv; ++hkv_i) {
        const uint16_t * k_head = k_ddr + (size_t)hkv_i * kv_head_stride_elems;
        const uint16_t * v_head = v_ddr + (size_t)hkv_i * kv_head_stride_elems;
        const uint16_t * q_head = q_ddr + (size_t)hkv_i * nq * gqa * ATTN_D;
        const uint16_t * g_head = gated ? (gate_ddr + (size_t)hkv_i * nq * gqa * ATTN_D) : NULL;

        if (resident_kv) {
            uint32_t kv_seq[2] = { 0u, 0u };
            for (uint32_t kb = 0u; kb < n_kblk; ++kb) {
                const uint32_t s = kb & 1u;
                if (kb == 0u) {
                    const uint32_t bk0 = (nkv_eff > ATTN_BK) ? ATTN_BK : nkv_eff;
                    const uint32_t b0  = bk0 * ATTN_D * 2u;
                    if (!dma_queue_push(dq, dma_make_data(k_raw[0], k_head), b0, b0, b0, 1)) { rc = OXN_GEMM_EDMA; goto done; }
                    pushed++;
                    if (!dma_queue_push(dq, dma_make_data(v_raw[0], v_head), b0, b0, b0, 1)) { rc = OXN_GEMM_EDMA; goto done; }
                    kv_seq[0] = pushed++;
                }
                if (kb + 1u < n_kblk) {
                    const uint32_t sn  = (kb + 1u) & 1u;
                    const uint32_t kn  = (kb + 1u) * ATTN_BK;
                    const uint32_t bkn = (nkv_eff - kn > ATTN_BK) ? ATTN_BK : (nkv_eff - kn);
                    const uint32_t bn  = bkn * ATTN_D * 2u;
                    if (!dma_queue_push(dq, dma_make_data(k_raw[sn], k_head + (size_t)kn * ATTN_D), bn, bn, bn, 1)) { rc = OXN_GEMM_EDMA; goto done; }
                    pushed++;
                    if (!dma_queue_push(dq, dma_make_data(v_raw[sn], v_head + (size_t)kn * ATTN_D), bn, bn, bn, 1)) { rc = OXN_GEMM_EDMA; goto done; }
                    kv_seq[sn] = pushed++;
                }
                wait_cyc += attn_wait_seq(dq, &popped, kv_seq[s]);
                const uint32_t k0 = kb * ATTN_BK;
                const uint32_t bk = (nkv_eff - k0 > ATTN_BK) ? ATTN_BK : (nkv_eff - k0);
                struct attn_pack_kv_job kvj = {
                    k_raw[s], v_raw[s],
                    k_wt_base + (size_t)kb * ATTN_KV_BLK_ELMS,
                    v_wt_base + (size_t)kb * ATTN_KV_BLK_ELMS,
                    bk
                };
                attn_run_sync(pool, nw, attn_pack_kv_worker, &kvj);
            }
        }

        uint32_t q_seq[2]   = { 0u, 0u };
        uint32_t out_seq[2] = { 0u, 0u };
        int out_inflight[2] = { 0, 0 };
        {
            const uint32_t bq0  = (nq > bq_tok) ? bq_tok : nq;
            const uint32_t q0_b = bq0 * gqa * ATTN_D * 2u;
            if (!dma_queue_push(dq, dma_make_data(q_raw[0], q_head), q0_b, q0_b, q0_b, 1)) { rc = OXN_GEMM_EDMA; goto done; }
            q_seq[0] = pushed++;
        }

        for (uint32_t qb = 0u; qb < n_qb; ++qb) {
            const uint32_t qs    = qb & 1u;
            const uint32_t t0    = qb * bq_tok;
            const uint32_t bq    = (nq - t0 > bq_tok) ? bq_tok : (nq - t0);
            const uint32_t m_val = bq * gqa;
            const uint32_t r_qb  = (m_val + 31u) / 32u;

            wait_cyc += attn_wait_seq(dq, &popped, q_seq[qs]);

            if (qb + 1u < n_qb) {
                const uint32_t qsn  = (qb + 1u) & 1u;
                const uint32_t tn   = (qb + 1u) * bq_tok;
                const uint32_t bqn  = (nq - tn > bq_tok) ? bq_tok : (nq - tn);
                const uint32_t qn_b = bqn * gqa * ATTN_D * 2u;
                if (!dma_queue_push(dq, dma_make_data(q_raw[qsn], q_head + (size_t)tn * gqa * ATTN_D),
                                    qn_b, qn_b, qn_b, 1)) { rc = OXN_GEMM_EDMA; goto done; }
                q_seq[qsn] = pushed++;
            }

            uint32_t gate_seq = 0u;
            if (gated) {
                const uint32_t gb = bq * gqa * ATTN_D * 2u;
                if (!dma_queue_push(dq, dma_make_data(gate_raw, g_head + (size_t)t0 * gqa * ATTN_D),
                                    gb, gb, gb, 1)) { rc = OXN_GEMM_EDMA; goto done; }
                gate_seq = pushed++;
            }

            const uint32_t min_ve = causal ? ((q_pos0 + t0 + 1u < nkv) ? (q_pos0 + t0 + 1u) : nkv) : nkv;
            const int has_pad_rows = (m_val < r_qb * 32u);
            for (uint32_t ti = 0u; ti < bq; ++ti) {
                uint32_t ve = causal ? (q_pos0 + t0 + ti + 1u) : nkv;
                if (ve > nkv) ve = nkv;
                for (uint32_t g = 0u; g < gqa; ++g) {
                    row_valid_end[ti * gqa + g] = ve;
                }
            }
            for (uint32_t m = m_val; m < r_qb * 32u; ++m) {
                row_valid_end[m] = 0u;
            }

            {
                struct attn_prep_q_job pqj = { q_raw[qs], q_tiles, o_acc, m_run_v, l_run_v, m_val, r_qb };
                attn_run_sync(pool, nw, attn_prep_q_worker, &pqj);
            }

            const uint32_t q_pos_max = q_pos0 + t0 + bq - 1u;
            uint32_t n_kblk_qb = causal ? ((q_pos_max + 1u + ATTN_BK - 1u) / ATTN_BK) : n_kblk;
            if (n_kblk_qb > n_kblk) n_kblk_qb = n_kblk;

            if (resident_kv) {
                {
                    uint64_t ht0 = attn_cycles();
                    attn_hmx_dot_4x4(sp_tiles[0], q_tiles, k_wt_base, scales_qk, r_qb);
                    hmx_cyc += attn_cycles() - ht0;
                }

                for (uint32_t kb = 0u; kb < n_kblk_qb; ++kb) {
                    const uint32_t cur  = kb & 1u;
                    const uint32_t next = (kb + 1u) & 1u;
                    const uint32_t k0   = kb * ATTN_BK;

                    struct attn_sm_job smj;
                    smj.sp_tiles           = sp_tiles[cur];
                    smj.m_blk_v            = m_blk_v[cur];
                    smj.l_blk_v            = l_blk_v[cur];
                    smj.row_valid_end      = row_valid_end;
                    smj.r_qb               = r_qb;
                    smj.k0                 = k0;
                    smj.full_valid         = (hf_scale_ok && !has_pad_rows && (k0 + ATTN_BK <= min_ve)) ? 1 : 0;
                    smj.eff_scale_log2e    = smj.full_valid ? eff_scale_hf_exact : eff_scale_log2e;
                    smj.eff_scale_log2e_hf = eff_scale_hf;
                    smj.fast_exp           = fast_exp;
                    smj.also_pack_kv       = 0;

                    uint64_t s1_t0 = attn_cycles();
                    if (nw > 0u) {
                        oxn_hvx_pool_submit(pool, attn_softmax_worker, &smj);
                        if (kb + 1u < n_kblk_qb) {
                            uint64_t ht0 = attn_cycles();
                            attn_hmx_dot_4x4(sp_tiles[next], q_tiles,
                                             k_wt_base + (size_t)(kb + 1u) * ATTN_KV_BLK_ELMS,
                                             scales_qk, r_qb);
                            hmx_cyc += attn_cycles() - ht0;
                        }
                        oxn_hvx_pool_wait(pool);
                    } else {
                        attn_softmax_worker(&smj, 0u, 1u);
                        if (kb + 1u < n_kblk_qb) {
                            uint64_t ht0 = attn_cycles();
                            attn_hmx_dot_4x4(sp_tiles[next], q_tiles,
                                             k_wt_base + (size_t)(kb + 1u) * ATTN_KV_BLK_ELMS,
                                             scales_qk, r_qb);
                            hmx_cyc += attn_cycles() - ht0;
                        }
                    }
                    slot1_cyc += attn_cycles() - s1_t0;

                    if (kb > 0u) {
                        const uint32_t prev = (kb - 1u) & 1u;
                        struct attn_merge_job mgj = {
                            pv_tiles[prev], m_blk_v[prev], l_blk_v[prev],
                            o_acc, m_run_v, l_run_v, ab_vtcm, r_qb
                        };
                        if (nw > 0u) {
                            oxn_hvx_pool_submit(pool, attn_merge_worker, &mgj);
                            uint64_t ht0 = attn_cycles();
                            attn_hmx_dot_4x4(pv_tiles[cur], sp_tiles[cur],
                                             v_wt_base + (size_t)kb * ATTN_KV_BLK_ELMS,
                                             scales_pv, r_qb);
                            hmx_cyc += attn_cycles() - ht0;
                            oxn_hvx_pool_wait(pool);
                        } else {
                            attn_merge_worker(&mgj, 0u, 1u);
                            uint64_t ht0 = attn_cycles();
                            attn_hmx_dot_4x4(pv_tiles[cur], sp_tiles[cur],
                                             v_wt_base + (size_t)kb * ATTN_KV_BLK_ELMS,
                                             scales_pv, r_qb);
                            hmx_cyc += attn_cycles() - ht0;
                        }
                    } else {
                        uint64_t ht0 = attn_cycles();
                        attn_hmx_dot_4x4(pv_tiles[cur], sp_tiles[cur],
                                         v_wt_base + (size_t)kb * ATTN_KV_BLK_ELMS,
                                         scales_pv, r_qb);
                        hmx_cyc += attn_cycles() - ht0;
                    }
                    steps++;
                }

                if (n_kblk_qb > 0u) {
                    const uint32_t last = (n_kblk_qb - 1u) & 1u;
                    struct attn_merge_job mgj = {
                        pv_tiles[last], m_blk_v[last], l_blk_v[last],
                        o_acc, m_run_v, l_run_v, ab_vtcm, r_qb
                    };
                    attn_run_sync(pool, nw, attn_merge_worker, &mgj);
                }
            } else {
                uint32_t kv_seq[2] = { 0u, 0u };
                {
                    const uint32_t bk0 = (nkv_eff > ATTN_BK) ? ATTN_BK : nkv_eff;
                    const uint32_t b0  = bk0 * ATTN_D * 2u;
                    if (!dma_queue_push(dq, dma_make_data(k_raw[0], k_head), b0, b0, b0, 1)) { rc = OXN_GEMM_EDMA; goto done; }
                    pushed++;
                    if (!dma_queue_push(dq, dma_make_data(v_raw[0], v_head), b0, b0, b0, 1)) { rc = OXN_GEMM_EDMA; goto done; }
                    kv_seq[0] = pushed++;
                    if (n_kblk_qb > 1u) {
                        const uint32_t bk1 = (nkv_eff - ATTN_BK > ATTN_BK) ? ATTN_BK : (nkv_eff - ATTN_BK);
                        const uint32_t b1  = bk1 * ATTN_D * 2u;
                        if (!dma_queue_push(dq, dma_make_data(k_raw[1], k_head + (size_t)ATTN_BK * ATTN_D), b1, b1, b1, 1)) { rc = OXN_GEMM_EDMA; goto done; }
                        pushed++;
                        if (!dma_queue_push(dq, dma_make_data(v_raw[1], v_head + (size_t)ATTN_BK * ATTN_D), b1, b1, b1, 1)) { rc = OXN_GEMM_EDMA; goto done; }
                        kv_seq[1] = pushed++;
                    }
                    wait_cyc += attn_wait_seq(dq, &popped, kv_seq[0]);
                    struct attn_pack_kv_job kvj0 = { k_raw[0], v_raw[0], k_wt_base, v_wt_base, bk0 };
                    attn_run_sync(pool, nw, attn_pack_kv_worker, &kvj0);
                }

                for (uint32_t kb = 0u; kb < n_kblk_qb; ++kb) {
                    const uint32_t cur  = kb & 1u;
                    const uint32_t next = (kb + 1u) & 1u;
                    const uint32_t k0   = kb * ATTN_BK;

                    if (kb > 0u) {
                        const uint32_t prev = (kb - 1u) & 1u;
                        struct attn_merge_job mgj = {
                            pv_tiles[prev], m_blk_v[prev], l_blk_v[prev],
                            o_acc, m_run_v, l_run_v, ab_vtcm, r_qb
                        };
                        if (nw > 0u) {
                            oxn_hvx_pool_submit(pool, attn_merge_worker, &mgj);
                            uint64_t ht0 = attn_cycles();
                            attn_hmx_dot_4x4(sp_tiles[cur], q_tiles,
                                             k_wt_base + (size_t)cur * ATTN_KV_BLK_ELMS,
                                             scales_qk, r_qb);
                            hmx_cyc += attn_cycles() - ht0;
                            oxn_hvx_pool_wait(pool);
                        } else {
                            attn_merge_worker(&mgj, 0u, 1u);
                            uint64_t ht0 = attn_cycles();
                            attn_hmx_dot_4x4(sp_tiles[cur], q_tiles,
                                             k_wt_base + (size_t)cur * ATTN_KV_BLK_ELMS,
                                             scales_qk, r_qb);
                            hmx_cyc += attn_cycles() - ht0;
                        }
                    } else {
                        uint64_t ht0 = attn_cycles();
                        attn_hmx_dot_4x4(sp_tiles[cur], q_tiles,
                                         k_wt_base + (size_t)cur * ATTN_KV_BLK_ELMS,
                                         scales_qk, r_qb);
                        hmx_cyc += attn_cycles() - ht0;
                    }

                    struct attn_sm_job smj;
                    smj.sp_tiles           = sp_tiles[cur];
                    smj.m_blk_v            = m_blk_v[cur];
                    smj.l_blk_v            = l_blk_v[cur];
                    smj.row_valid_end      = row_valid_end;
                    smj.r_qb               = r_qb;
                    smj.k0                 = k0;
                    smj.full_valid         = (hf_scale_ok && !has_pad_rows && (k0 + ATTN_BK <= min_ve)) ? 1 : 0;
                    smj.eff_scale_log2e    = smj.full_valid ? eff_scale_hf_exact : eff_scale_log2e;
                    smj.eff_scale_log2e_hf = eff_scale_hf;
                    smj.fast_exp           = fast_exp;
                    if (kb + 1u < n_kblk_qb) {
                        wait_cyc += attn_wait_seq(dq, &popped, kv_seq[next]);
                        const uint32_t kn  = (kb + 1u) * ATTN_BK;
                        const uint32_t bkn = (nkv_eff - kn > ATTN_BK) ? ATTN_BK : (nkv_eff - kn);
                        smj.also_pack_kv  = 1;
                        smj.kv_job.k_raw  = k_raw[next];
                        smj.kv_job.v_raw  = v_raw[next];
                        smj.kv_job.k_wt   = k_wt_base + (size_t)next * ATTN_KV_BLK_ELMS;
                        smj.kv_job.v_wt   = v_wt_base + (size_t)next * ATTN_KV_BLK_ELMS;
                        smj.kv_job.bk     = bkn;
                    } else {
                        smj.also_pack_kv = 0;
                    }
                    uint64_t s1_t0 = attn_cycles();
                    attn_run_sync(pool, nw, attn_softmax_worker, &smj);
                    slot1_cyc += attn_cycles() - s1_t0;

                    if (kb + 2u < n_kblk_qb) {
                        const uint32_t k2  = (kb + 2u) * ATTN_BK;
                        const uint32_t bk2 = (nkv_eff - k2 > ATTN_BK) ? ATTN_BK : (nkv_eff - k2);
                        const uint32_t b2  = bk2 * ATTN_D * 2u;
                        if (!dma_queue_push(dq, dma_make_data(k_raw[cur], k_head + (size_t)k2 * ATTN_D), b2, b2, b2, 1)) { rc = OXN_GEMM_EDMA; goto done; }
                        pushed++;
                        if (!dma_queue_push(dq, dma_make_data(v_raw[cur], v_head + (size_t)k2 * ATTN_D), b2, b2, b2, 1)) { rc = OXN_GEMM_EDMA; goto done; }
                        kv_seq[cur] = pushed++;
                    }

                    {
                        uint64_t ht0 = attn_cycles();
                        attn_hmx_dot_4x4(pv_tiles[cur], sp_tiles[cur],
                                         v_wt_base + (size_t)cur * ATTN_KV_BLK_ELMS,
                                         scales_pv, r_qb);
                        hmx_cyc += attn_cycles() - ht0;
                    }
                    steps++;
                }

                if (n_kblk_qb > 0u) {
                    const uint32_t last = (n_kblk_qb - 1u) & 1u;
                    struct attn_merge_job mgj = {
                        pv_tiles[last], m_blk_v[last], l_blk_v[last],
                        o_acc, m_run_v, l_run_v, ab_vtcm, r_qb
                    };
                    attn_run_sync(pool, nw, attn_merge_worker, &mgj);
                }
            }

            if (gated) {
                wait_cyc += attn_wait_seq(dq, &popped, gate_seq);
            }
            if (out_inflight[qs]) {
                wait_cyc += attn_wait_seq(dq, &popped, out_seq[qs]);
                out_inflight[qs] = 0;
            }

            const uint32_t write_rows = out_tiles
                ? ((bq_tok >= 32u) ? ((bq + 31u) & ~31u)
                                   : ((t0 + bq_tok >= nq) ? (32u - (t0 & 31u)) : bq_tok))
                : bq;
            {
                struct attn_epilogue_job ej = {
                    o_acc, l_run_v, ab_vtcm,
                    gated ? gate_raw : NULL,
                    o_out[qs],
                    r_qb, bq, gqa, bq_tok, write_rows, out_tiles
                };
                attn_run_sync(pool, nw, attn_rcp_l_worker, &ej);
                attn_run_sync(pool, nw, attn_epilogue_worker, &ej);
            }

            if (!out_tiles) {
                const uint32_t row_b = gqa * ATTN_D * 2u;
                const uint32_t dst_s = hq * ATTN_D * 2u;
                uint16_t * dst_ddr = o_ddr + ((size_t)t0 * hq + (size_t)hkv_i * gqa) * ATTN_D;
                if (!dma_queue_push(dq, dma_make_data(dst_ddr, o_out[qs]), dst_s, row_b, row_b, bq)) {
                    rc = OXN_GEMM_EDMA; goto done;
                }
                out_seq[qs] = pushed++;
                out_inflight[qs] = 1;
            } else if (bq_tok >= 32u) {
                const uint32_t n_rt_blk = write_rows >> 5;
                const uint32_t nkt_out  = hq * 4u;
                const uint32_t rt0      = t0 >> 5;
                const uint32_t chunk_b  = gqa * 4u * OXN_TILE_BYTES;
                for (uint32_t rti = 0u; rti < n_rt_blk; ++rti) {
                    uint16_t * dst_ddr = o_ddr + ((size_t)(rt0 + rti) * nkt_out + (size_t)hkv_i * gqa * 4u) * OXN_TILE_ELMS;
                    const uint16_t * src_v = o_out[qs] + (size_t)rti * gqa * 4u * OXN_TILE_ELMS;
                    if (!dma_queue_push(dq, dma_make_data(dst_ddr, src_v), chunk_b, chunk_b, chunk_b, 1)) {
                        rc = OXN_GEMM_EDMA; goto done;
                    }
                    out_seq[qs] = pushed++;
                }
                out_inflight[qs] = 1;
            } else {
                const uint32_t rt      = t0 >> 5;
                const uint32_t r_in    = t0 & 31u;
                const uint32_t nkt_out = hq * 4u;
                const uint32_t row_b   = write_rows * 64u;
                uint16_t * dst_ddr = o_ddr
                                   + ((size_t)rt * nkt_out + (size_t)hkv_i * gqa * 4u) * OXN_TILE_ELMS
                                   + (size_t)r_in * 32u;
                if (!dma_queue_push(dq, dma_make_data(dst_ddr, o_out[qs]),
                                    OXN_TILE_BYTES, row_b, row_b, gqa * 4u)) {
                    rc = OXN_GEMM_EDMA; goto done;
                }
                out_seq[qs] = pushed++;
                out_inflight[qs] = 1;
            }
        }

        if (pushed > popped) {
            wait_cyc += attn_wait_seq(dq, &popped, pushed - 1u);
        }
    }

done:
    if (pushed > popped) {
        wait_cyc += attn_wait_seq(dq, &popped, pushed - 1u);
    }
    if (t0_hvx) oxn_hvx_t0_unlock(pool);
    if (nw > 0u) oxn_hvx_pool_leave(pool);

    st->pcycles      = attn_cycles() - c_start;
    st->wait_pcycles = wait_cyc;
    st->hmx_pcycles  = hmx_cyc;
    st->deq_pcycles  = slot1_cyc;
    st->steps        = steps;
    return rc;
}
