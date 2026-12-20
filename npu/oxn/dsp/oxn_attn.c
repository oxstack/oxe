/* SPDX-License-Identifier: MIT
 * Wave 10B Hexagon v73 HMX FlashAttention-2 (OXN_OP_ATTN = 19).
 *
 * Wave 10B Optimizations:
 *   1. Scale*log2(e) folded directly into HMX QK^T column bias (scales_qk = oxn_f2h(scale * log2(e))),
 *      eliminating all score scaling multiplies in softmax.
 *   2. 2-row-paired, software-pipelined 64-wide Q10->Q15 pure-integer exp2 (< 0.95 FP16 ULP, 0 spills,
 *      only 1 V_FP op/vec + exact +0x2800 FP16 exponent hack), plus pipelined 64-wide masked diagonal
 *      softmax with c_eff future-tile trimming.
 *   3. Adaptive Bk = 256 (Ck = 8) & R <= 16 (MiniCPM5 Bq_tok = 32, R = 16; Nanbeige Bq_tok = 64, R = 12;
 *      Qwen4 D=256 Bq_tok = 64, R = 16) exploiting 8 MiB v73 VTCM to halve kb iterations, merge traffic,
 *      pool barriers, and HMX_SET_BIAS.
 *   4. Native Vqf32 O_acc across the kb loop (0 Vsf conversions, first_kb direct overwrite with 0 o_acc
 *      zeroing/reads), inv_l fused into final merge, pure Q15 integer exp2 + Chebyshev deg-4 sigmoid,
 *      double-buffered gate_raw[2] & O_acc[2], and gated epilogue split across QK^T[qb, 0] & PV[qb, 0].
 *   5. 3-slot streaming KV (k_wt[3], v_wt[3]) overlapping QK^T[kb+1] || softmax[kb] and
 *      PV[kb] || (merge[kb-1] + pack_kv[kb+2]) at Nkv > resident.
 *   6. OXN_ATTN_F_KV_Q8: in-VTCM HVX Q8_0 (34 B/32 elms) dequantization via Q6_R_vextract_VR (0 scalar
 *      VTCM loads) into FP16 HMX K_wt/V_wt tiles.
 *   7. Full head_dim in {128 (nd=4), 256 (nd=8)} support (MiniCPM5, Nanbeige, Qwen4 QSA).
 *
 * Thread-0 runs HMX + UDMA only (0 HVX instructions); all HVX work runs in noinline workers
 * dispatched via oxn_hvx_pool (with T0 fallback if n_workers == 0).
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

#define ATTN_NEGINF       (-1.0e30f)
#define ATTN_LOG2E        1.4426950408889634f
#define ATTN_MAX_M_PAD    512u /* supports R <= 16 */

/* HMX hardware column bias scales (stored in bias.lo halfword):
 *   QK^T (folded): oxn_f2h(scale * log2(e)) -> scores land directly in base-2 log space!
 *   QK^T (fallback): 1/8 (0x3000) when scale*log2(e) is outside normal FP16 range.
 *   PV:   1/16 (0x2c00) -> pairs with P_scaled = 2^(S_log2 - m_blk) * 16.0f (exp bias 15+4=19). */
#define ATTN_HMX_SCALE_QK_FALLBACK 0x00003000u
#define ATTN_HMX_SCALE_PV          0x00002c00u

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

/* Generalized R x C HMX FP16 matmul with nkt in [1, 8] and configurable act/wt row/col strides.
 * Allows trimming future causal tiles (c_eff < Ck) on diagonal blocks for QK^T and PV!
 * Zero HVX instructions; runs on Thread 0. */
static __attribute__((noinline)) void attn_hmx_dot_strided(
    uint16_t * restrict out,
    const uint16_t * restrict act,
    const uint16_t * restrict wt,
    const uint16_t * restrict scales,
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

static inline void attn_hmx_dot(
    uint16_t * restrict out,
    const uint16_t * restrict act,
    const uint16_t * restrict wt,
    const uint16_t * restrict scales,
    uint32_t R, uint32_t C, uint32_t nkt)
{
    attn_hmx_dot_strided(out, act, wt, scales, R, C, nkt, nkt, nkt, C);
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

/* Lockstep pair of 64-wide sigmoids using pure Q10->Q15 integer exp2 + Chebyshev Q15 deg-4 1/(1+e).
 * ZERO V_FP Newton-Raphson ops! Returns (sig0, sig1) as FP16 in [0, 1] (< 1.2 FP16 ULP across all FP16). */
static inline HVX_VectorPair attn_sigmoid_hf_pair(HVX_Vector g0, HVX_Vector g1) {
    const HVX_Vector sign_mask = Q6_Vh_vsplat_R(0x8000u);
    const HVX_Vector log2e_hf  = Q6_Vh_vsplat_R(0x3dc5u); /* oxn_f2h(1.44269504) = 1.44238 */
    const HVX_Vector c_lo      = Q6_Vh_vsplat_R(0xcc00u); /* -16.0 (exact 0x0000 flush below -15.0) */
    const HVX_Vector v_exp10   = Q6_Vh_vsplat_R(0x2800u);
    const HVX_Vector v_fc00    = Q6_Vh_vsplat_R(0xfc00u);
    const HVX_Vector v_03ff    = Q6_Vh_vsplat_R(0x03ffu);
    const HVX_Vector c0        = Q6_Vh_vsplat_R(0x3c00u); /* 1.0 == 15 << 10 */
    const HVX_Vector v_exp14   = Q6_Vh_vsplat_R(0x3800u); /* 14 << 10 */
    const HVX_Vector vzero     = Q6_V_vzero();
    const HVX_Vector c3        = Q6_Vh_vsplat_R(2375);
    const HVX_Vector c2        = Q6_Vh_vsplat_R(7616);
    const HVX_Vector c1        = Q6_Vh_vsplat_R(22777);
    /* Chebyshev Q15 deg-4 for 0.5 / (1 + e) on e in [0, 1] -> r_q14 in [8192, 16384] */
    int32_t k_r4 = 2554, k_r3 = -8885, k_r2 = 14286, k_r1 = -16156, k_r0 = 16384;
    asm volatile("" : "+r"(k_r4), "+r"(k_r3), "+r"(k_r2), "+r"(k_r1), "+r"(k_r0));
    const HVX_Vector r4        = Q6_Vh_vsplat_R(k_r4);
    const HVX_Vector r3        = Q6_Vh_vsplat_R(k_r3);
    const HVX_Vector r2        = Q6_Vh_vsplat_R(k_r2);
    const HVX_Vector r1        = Q6_Vh_vsplat_R(k_r1);
    const HVX_Vector r0        = Q6_Vh_vsplat_R(k_r0);

    /* y = max(-|g| * log2(e), -16.0) in [-16.0, 0.0] */
    HVX_Vector y0  = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_vor_VV(g0, sign_mask), log2e_hf)), c_lo);
    HVX_Vector y1  = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_vor_VV(g1, sign_mask), log2e_hf)), c_lo);

    HVX_Vector q0  = Q6_Vh_equals_Vhf(Q6_Vh_vadd_VhVh(y0, v_exp10));
    HVX_Vector q1  = Q6_Vh_equals_Vhf(Q6_Vh_vadd_VhVh(y1, v_exp10));
    HVX_Vector eh0 = Q6_Vh_vadd_VhVh(Q6_V_vand_VV(q0, v_fc00), c0);
    HVX_Vector eh1 = Q6_Vh_vadd_VhVh(Q6_V_vand_VV(q1, v_fc00), c0);
    HVX_Vector f0  = Q6_Vh_vasl_VhR(Q6_V_vand_VV(q0, v_03ff), 5);
    HVX_Vector f1  = Q6_Vh_vasl_VhR(Q6_V_vand_VV(q1, v_03ff), 5);

    HVX_Vector p0  = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(c3, f0), c2);
    HVX_Vector p1  = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(c3, f1), c2);
    p0             = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(p0, f0), c1);
    p1             = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(p1, f1), c1);
    HVX_Vector m0  = Q6_Vuh_vlsr_VuhR(Q6_Vh_vmpy_VhVh_s1_rnd_sat(p0, f0), 5);
    HVX_Vector m1  = Q6_Vuh_vlsr_VuhR(Q6_Vh_vmpy_VhVh_s1_rnd_sat(p1, f1), 5);
    HVX_Vector e0  = Q6_Vh_vmax_VhVh(Q6_Vh_vadd_VhVh(eh0, m0), vzero);
    HVX_Vector e1  = Q6_Vh_vmax_VhVh(Q6_Vh_vadd_VhVh(eh1, m1), vzero);

    /* u = round(e * 32768) saturated to int16 [0, 32767] via +0x3c00 FP16 exponent hack! */
    HVX_Vector u0  = Q6_Vh_equals_Vhf(Q6_Vh_vadd_VhVh(e0, c0));
    HVX_Vector u1  = Q6_Vh_equals_Vhf(Q6_Vh_vadd_VhVh(e1, c0));

    /* Pure Q15 Horner for 16384 / (1 + e) -> [8192, 16384], then convert to FP16 * 2^-14 (-0x3800)! */
    HVX_Vector rp0 = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(r4, u0), r3);
    HVX_Vector rp1 = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(r4, u1), r3);
    rp0            = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(rp0, u0), r2);
    rp1            = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(rp1, u1), r2);
    rp0            = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(rp0, u0), r1);
    rp1            = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(rp1, u1), r1);
    rp0            = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(rp0, u0), r0);
    rp1            = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(rp1, u1), r0);

    HVX_Vector rh0 = Q6_Vh_vsub_VhVh(Q6_Vhf_equals_Vh(rp0), v_exp14);
    HVX_Vector rh1 = Q6_Vh_vsub_VhVh(Q6_Vhf_equals_Vh(rp1), v_exp14);

    HVX_Vector num0 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhfVhf(vzero, g0), e0, c0);
    HVX_Vector num1 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhfVhf(vzero, g1), e1, c0);
    HVX_Vector sig0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(rh0, num0));
    HVX_Vector sig1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(rh1, num1));
    return Q6_W_vcombine_VV(sig1, sig0);
}

/* Lockstep FP32 pair: returns (2^(bias_exp - 127)) * 2^y for y <= 0, exact 0.0f for y <= -126.0f.
 * Used for FP32 online merge (alpha/beta) and rare non-folded scale fallback. */
static inline HVX_VectorPair attn_exp2_neg_pair_f32(HVX_Vector y0, HVX_Vector y1, int32_t bias_exp) {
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

/* Dequantize 2 consecutive ggml block_q8_0 blocks (68 bytes -> 64 FP16s in 1 HVX_Vector).
 * Uses Q6_R_vextract_VR on the already-loaded HVX vector (ZERO scalar VTCM loads, eliminating
 * scalar-to-HVX VTCM bank stalls!). Caller guarantees >= 128 readable bytes from blk0. */
static inline HVX_Vector attn_dequant_q8_64(const uint8_t * blk0, HVX_VectorPred q32, HVX_VectorPred q64) {
    HVX_Vector raw  = hvx_vmemu(blk0);
    uint32_t w0     = (uint32_t)Q6_R_vextract_VR(raw, 0);
    uint32_t w1     = (uint32_t)Q6_R_vextract_VR(raw, 32);
    HVX_Vector v_d  = Q6_V_vmux_QVV(q64, Q6_Vh_vsplat_R((int32_t)w0), Q6_Vh_vsplat_R((int32_t)(w1 >> 16)));
    HVX_Vector v_qb = Q6_V_vmux_QVV(q32, Q6_V_vror_VR(raw, 2), Q6_V_vror_VR(raw, 4));
    HVX_Vector v_h  = Q6_V_lo_W(Q6_Wh_vunpack_Vb(v_qb));
    return Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(v_h), v_d));
}

/* =========================================================================
 * HVX Worker 1: Pack K[bk, D] -> K_wt[Ck][nd] AND V[bk, D] -> V_wt[nd][Ck]
 * Supports both FP16 rows and ATTN_F_KV_Q8 (block_q8_0 rows) for D in {128, 256}, Bk in {128, 256}.
 * ========================================================================= */
struct attn_pack_kv_job {
    const void * k_raw;
    const void * v_raw;
    uint16_t   * k_wt;
    uint16_t   * v_wt;
    uint32_t     bk;    /* valid rows in [1, Bk] */
    uint32_t     Bk;    /* 128 or 256 */
    uint32_t     D;     /* 128 or 256 */
    int          kv_q8; /* 0 = FP16, 1 = Q8_0 */
    atomic_uint  next_pair;
};

static __attribute__((noinline)) void attn_pack_kv_f16_worker(const struct attn_pack_kv_job * j,
                                                              uint32_t start_row, uint32_t end_row) {
    const uint32_t bk      = j->bk;
    const uint32_t D       = j->D;
    const uint32_t nd      = D >> 5;
    const uint32_t Ck      = j->Bk >> 5;
    const uint32_t n_pairs = nd >> 1; /* 2 for D=128, 4 for D=256 */
    const uint16_t * k_raw = (const uint16_t *)j->k_raw;
    const uint16_t * v_raw = (const uint16_t *)j->v_raw;

    hmx_interleave_rows_to_tiles((__fp16 *)j->k_wt, (const __fp16 *)k_raw,
                                 bk, D, D, start_row, end_row);

    const HVX_Vector vzero = Q6_V_vzero();
    const size_t dt_stride = (size_t)Ck * OXN_TILE_ELMS;
    for (uint32_t r = start_row; r < end_row; r += 2u) {
        const uint32_t ct    = r >> 5;
        const uint32_t v_idx = (r & 31u) >> 1;
        const uint16_t * p0  = (r < bk) ? (v_raw + (size_t)r * D) : NULL;
        const uint16_t * p1  = (r + 1u < bk) ? (v_raw + (size_t)(r + 1u) * D) : NULL;
        uint16_t * dst       = j->v_wt + (size_t)ct * OXN_TILE_ELMS + (size_t)v_idx * 64u;

        for (uint32_t i = 0u; i < n_pairs; ++i) {
            HVX_Vector v0 = p0 ? hvx_vmem(p0 + (size_t)i * 64u) : vzero;
            HVX_Vector v1 = p1 ? hvx_vmem(p1 + (size_t)i * 64u) : vzero;
            HVX_VectorPair vp = Q6_W_vshuff_VVR(v1, v0, -2);
            hvx_vmem(dst + (size_t)(2u * i + 0u) * dt_stride) = Q6_V_lo_W(vp);
            hvx_vmem(dst + (size_t)(2u * i + 1u) * dt_stride) = Q6_V_hi_W(vp);
        }
    }
}

static __attribute__((noinline)) void attn_pack_kv_q8_worker(const struct attn_pack_kv_job * j,
                                                             uint32_t start_row, uint32_t end_row) {
    const uint32_t bk         = j->bk;
    const uint32_t nd         = j->D >> 5;
    const uint32_t Ck         = j->Bk >> 5;
    const uint32_t n_pairs    = nd >> 1;
    const size_t row_bytes    = (size_t)nd * OXN_ATTN_Q8_BLK_BYTES; /* 136 or 272 */
    const uint8_t * k_raw     = (const uint8_t *)j->k_raw;
    const uint8_t * v_raw     = (const uint8_t *)j->v_raw;

    const HVX_Vector v_scat_base = hvx_vmem(hmx_transpose_scatter_offsets);
    const HVX_Vector v_scat_step = Q6_V_vsplat_R(4);
    const HVX_Vector vzero       = Q6_V_vzero();
    const HVX_VectorPred q32     = Q6_Q_vsetq_R(32);
    const HVX_VectorPred q64     = Q6_Q_vsetq_R(64);
    const size_t pair_region     = (size_t)(2u * OXN_TILE_BYTES - 1u);

    /* 1. Dequantize & scatter K[bk, D] -> K_wt[Ck][nd]. */
    for (uint32_t r = start_row; r < end_row; r += 2u) {
        const uint32_t ct      = r >> 5;
        const uint32_t local_r = r & 31u;
        const HVX_Vector v_off0 = Q6_Vw_vadd_VwVw(v_scat_base, Q6_V_vsplat_R((int32_t)(local_r * 4u)));
        const HVX_Vector v_off1 = Q6_Vw_vadd_VwVw(v_off0, v_scat_step);
        const uint8_t * p0      = (r < bk) ? (k_raw + (size_t)r * row_bytes) : NULL;
        const uint8_t * p1      = (r + 1u < bk) ? (k_raw + (size_t)(r + 1u) * row_bytes) : NULL;
        uint16_t * tile_base    = j->k_wt + (size_t)ct * nd * OXN_TILE_ELMS;

        for (uint32_t i = 0u; i < n_pairs; ++i) {
            HVX_Vector v0 = p0 ? attn_dequant_q8_64(p0 + (size_t)i * 68u, q32, q64) : vzero;
            HVX_Vector v1 = p1 ? attn_dequant_q8_64(p1 + (size_t)i * 68u, q32, q64) : vzero;
            Q6_vscatter_RMVwV((size_t)tile_base, pair_region, v_off0, v0);
            Q6_vscatter_RMVwV((size_t)tile_base, pair_region, v_off1, v1);
            tile_base += 2u * OXN_TILE_ELMS;
        }
    }

    /* 2. Dequantize & interleave V[bk, D] -> V_wt[nd][Ck]. */
    const size_t dt_stride = (size_t)Ck * OXN_TILE_ELMS;
    for (uint32_t r = start_row; r < end_row; r += 2u) {
        const uint32_t ct    = r >> 5;
        const uint32_t v_idx = (r & 31u) >> 1;
        const uint8_t * p0   = (r < bk) ? (v_raw + (size_t)r * row_bytes) : NULL;
        const uint8_t * p1   = (r + 1u < bk) ? (v_raw + (size_t)(r + 1u) * row_bytes) : NULL;
        uint16_t * dst       = j->v_wt + (size_t)ct * OXN_TILE_ELMS + (size_t)v_idx * 64u;

        for (uint32_t i = 0u; i < n_pairs; ++i) {
            HVX_Vector v0 = p0 ? attn_dequant_q8_64(p0 + (size_t)i * 68u, q32, q64) : vzero;
            HVX_Vector v1 = p1 ? attn_dequant_q8_64(p1 + (size_t)i * 68u, q32, q64) : vzero;
            HVX_VectorPair vp = Q6_W_vshuff_VVR(v1, v0, -2);
            hvx_vmem(dst + (size_t)(2u * i + 0u) * dt_stride) = Q6_V_lo_W(vp);
            hvx_vmem(dst + (size_t)(2u * i + 1u) * dt_stride) = Q6_V_hi_W(vp);
        }
    }
}

static __attribute__((noinline)) void attn_pack_kv_worker(void * arg, uint32_t tid, uint32_t nw) {
    (void)tid; (void)nw;
    struct attn_pack_kv_job * j = (struct attn_pack_kv_job *)arg;
    const uint32_t total_pairs = j->Bk >> 1;
    const uint32_t chunk = 8u; /* 16 rows per claim (half a K_wt tile) */
    int did = 0;
    for (;;) {
        const uint32_t p0 = atomic_fetch_add_explicit(&j->next_pair, chunk, memory_order_relaxed);
        if (p0 >= total_pairs) break;
        const uint32_t p1 = (p0 + chunk < total_pairs) ? (p0 + chunk) : total_pairs;
        if (j->kv_q8) {
            attn_pack_kv_q8_worker(j, p0 * 2u, p1 * 2u);
        } else {
            attn_pack_kv_f16_worker(j, p0 * 2u, p1 * 2u);
        }
        did = 1;
    }
    if (did) hvx_gather_sync(j->k_wt);
}

/* =========================================================================
 * HVX Worker 2: Pack Q_raw -> Q_tiles[R_qb][nd] AND reset Vqf32 O_acc, m_run_v, l_run_v
 * ========================================================================= */
struct attn_prep_q_job {
    const uint16_t * q_raw;
    uint16_t       * q_tiles;
    HVX_Vector     * o_acc;   /* native Vqf32: R_qb * 32 * nd vectors */
    HVX_Vector     * m_run_v; /* R_qb packed 32-row FP32 vectors */
    HVX_Vector     * l_run_v; /* R_qb packed 32-row FP32 vectors */
    uint32_t         m_valid; /* bq * gqa */
    uint32_t         r_qb;    /* (m_valid + 31) / 32 */
    uint32_t         D;       /* 128 or 256 */
    atomic_uint      next_rt;
};

static __attribute__((noinline)) void attn_prep_q_worker(void * arg, uint32_t tid, uint32_t nw) {
    (void)tid; (void)nw;
    struct attn_prep_q_job * j = (struct attn_prep_q_job *)arg;
    const HVX_Vector vzero    = Q6_V_vzero();
    const HVX_Vector v_neginf = hvx_vec_splat_f32(ATTN_NEGINF);
    const uint32_t m_valid    = j->m_valid;
    const uint32_t r_qb       = j->r_qb;
    const uint32_t D          = j->D;
    const uint32_t nd         = D >> 5;
    const uint32_t n_pairs    = nd >> 1; /* 2 for D=128, 4 for D=256 */

    for (;;) {
        const uint32_t rt = atomic_fetch_add_explicit(&j->next_rt, 1u, memory_order_relaxed);
        if (rt >= r_qb) break;
        j->m_run_v[rt] = v_neginf;
        j->l_run_v[rt] = vzero;
        for (uint32_t v_idx = 0u; v_idx < 16u; ++v_idx) {
            const uint32_t m0   = rt * 32u + v_idx * 2u;
            const uint32_t m1   = m0 + 1u;
            const uint16_t * p0 = (m0 < m_valid) ? (j->q_raw + (size_t)m0 * D) : NULL;
            const uint16_t * p1 = (m1 < m_valid) ? (j->q_raw + (size_t)m1 * D) : NULL;
            uint16_t * dst      = j->q_tiles + (size_t)rt * nd * OXN_TILE_ELMS + (size_t)v_idx * 64u;

            for (uint32_t i = 0u; i < n_pairs; ++i) {
                HVX_Vector q0 = p0 ? hvx_vmem(p0 + (size_t)i * 64u) : vzero;
                HVX_Vector q1 = p1 ? hvx_vmem(p1 + (size_t)i * 64u) : vzero;
                HVX_VectorPair vp = Q6_W_vshuff_VVR(q1, q0, -2);
                hvx_vmem(dst + (size_t)(2u * i + 0u) * OXN_TILE_ELMS) = Q6_V_lo_W(vp);
                hvx_vmem(dst + (size_t)(2u * i + 1u) * OXN_TILE_ELMS) = Q6_V_hi_W(vp);
            }
            /* Note: o_acc is overwritten directly on first_kb == 1 in attn_merge_body — zero wasted VTCM writes! */
        }
    }
}

/* =========================================================================
 * HVX Worker 3: 4-Way Unrolled 64-Wide Vqf16 Softmax (Unmasked & Masked Diagonal!)
 * ========================================================================= */
struct attn_sm_job {
    uint16_t       * sp_tiles;
    HVX_Vector     * m_blk_v; /* R_qb packed 32-row FP32 vectors */
    HVX_Vector     * l_blk_v; /* R_qb packed 32-row FP32 vectors */
    const uint32_t * row_valid_end;
    uint32_t         r_qb;
    uint32_t         k0;
    uint32_t         Ck;              /* 4 (Bk=128) or 8 (Bk=256) */
    uint32_t         c_eff;           /* active column tiles in [1, Ck] (trims future causal tiles!) */
    float            eff_scale_log2e; /* only used when qk_folded == 0 */
    int              full_valid;      /* 1 => all Bk keys valid & no pad rows */
    int              qk_folded;       /* 1 => scale*log2(e) already folded in HMX scales_qk */
    atomic_uint      next_rt;
};

/* Helper: apply 64-wide FP16 causal/tail mask to tile vector (even=row m0, odd=row m1). */
static inline HVX_Vector attn_mask_tile_hf(
    HVX_Vector v, uint32_t ks, uint32_t ve0, uint32_t ve1,
    HVX_Vector v_neginf_hf, HVX_VectorPred q_even, HVX_VectorPred q_true, HVX_VectorPred q_false)
{
    if (ks + 32u <= ve0 && ks + 32u <= ve1) {
        return v;
    }
    if (ks >= ve0 && ks >= ve1) {
        return v_neginf_hf;
    }
    if (ve0 == ve1) {
        /* Fast path (100% of even-GQA models: MiniCPM5, Nanbeige, Qwen4): ve0 - ks in [1, 31]. */
        return Q6_V_vmux_QVV(Q6_Q_vsetq_R((ve0 - ks) * 4u), v, v_neginf_hf);
    }
    HVX_VectorPred q0 = (ks >= ve0) ? q_false
                      : ((ks + 32u <= ve0) ? q_true : Q6_Q_vsetq_R((ve0 - ks) * 4u));
    HVX_VectorPred q1 = (ks >= ve1) ? q_false
                      : ((ks + 32u <= ve1) ? q_true : Q6_Q_vsetq_R((ve1 - ks) * 4u));
    HVX_VectorPred qv = Q6_Q_or_QQ(Q6_Q_and_QQ(q0, q_even), Q6_Q_and_QQn(q1, q_even));
    return Q6_V_vmux_QVV(qv, v, v_neginf_hf);
}

/* Software-pipelined Stage 1 & Stage 2 macros for Q10->Q15 integer exp2 (16.0 * 2^(v - m_hf)).
 * Stage 1 uses VLD/V_FP(vsub+vconv)/VA/VS; Stage 2 uses VX(3x vmpy.h)/VA/VS/VST/V_FP(sum).
 * Overlapping Stage 1[pi] with Stage 2[pi-1] eliminates serial latency bubbles (~2x fewer packets!). */
#define ATTN_EXP2_S1(v0_, v1_, mhf_, mlo_, eh0_, eh1_, f0_, f1_) do {                                    \
    HVX_Vector _y0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(Q6_Vhf_vmax_VhfVhf((v0_), (mlo_)), (mhf_))); \
    HVX_Vector _y1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(Q6_Vhf_vmax_VhfVhf((v1_), (mlo_)), (mhf_))); \
    HVX_Vector _q0 = Q6_Vh_equals_Vhf(Q6_Vh_vadd_VhVh(_y0, v_exp10));                                    \
    HVX_Vector _q1 = Q6_Vh_equals_Vhf(Q6_Vh_vadd_VhVh(_y1, v_exp10));                                    \
    (eh0_) = Q6_Vh_vadd_VhVh(Q6_V_vand_VV(_q0, v_fc00), v_4c00);                                         \
    (eh1_) = Q6_Vh_vadd_VhVh(Q6_V_vand_VV(_q1, v_fc00), v_4c00);                                         \
    (f0_)  = Q6_Vh_vasl_VhR(Q6_V_vand_VV(_q0, v_03ff), 5);                                               \
    (f1_)  = Q6_Vh_vasl_VhR(Q6_V_vand_VV(_q1, v_03ff), 5);                                               \
} while (0)

#define ATTN_EXP2_S2(eh0_, eh1_, f0_, f1_, e0_, e1_) do {                                                \
    HVX_Vector _p0 = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(c3, (f0_)), c2);                         \
    HVX_Vector _p1 = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(c3, (f1_)), c2);                         \
    _p0            = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(_p0, (f0_)), c1);                        \
    _p1            = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(_p1, (f1_)), c1);                        \
    HVX_Vector _m0 = Q6_Vuh_vlsr_VuhR(Q6_Vh_vmpy_VhVh_s1_rnd_sat(_p0, (f0_)), 5);                        \
    HVX_Vector _m1 = Q6_Vuh_vlsr_VuhR(Q6_Vh_vmpy_VhVh_s1_rnd_sat(_p1, (f1_)), 5);                        \
    (e0_)          = Q6_Vh_vmax_VhVh(Q6_Vh_vadd_VhVh((eh0_), _m0), vzero);                               \
    (e1_)          = Q6_Vh_vmax_VhVh(Q6_Vh_vadd_VhVh((eh1_), _m1), vzero);                               \
} while (0)

/* Zero-spill, 2-row-paired, software-pipelined 64-wide Q10->Q15 softmax (scales_qk folded).
 * Pairs (v_idx = 2*k, 2*k+1) to overlap horizontal max/sum vror+vop AND seamlessly software-pipelines
 * Stage 1 (V_FP/VLD) of pair pi with Stage 2 (VX/VST) of pair pi-1 across all 2*Ck tiles! */
static __attribute__((noinline)) void attn_sm_full_hf(
    uint16_t * restrict sp_tiles,
    HVX_Vector * restrict m_blk_v,
    HVX_Vector * restrict l_blk_v,
    atomic_uint * next_rt, uint32_t r_qb, uint32_t Ck)
{
    const HVX_Vector c_lo      = Q6_Vh_vsplat_R(0xcd00u); /* -20.0 in IEEE FP16 (eh + m < 0 -> exact 0x0000!) */
    const HVX_Vector v_exp10   = Q6_Vh_vsplat_R(0x2800u);
    const HVX_Vector v_fc00    = Q6_Vh_vsplat_R(0xfc00u);
    const HVX_Vector v_03ff    = Q6_Vh_vsplat_R(0x03ffu);
    const HVX_Vector v_4c00    = Q6_Vh_vsplat_R(0x4c00u);
    const HVX_Vector c3        = Q6_Vh_vsplat_R(2375);
    const HVX_Vector c2        = Q6_Vh_vsplat_R(7616);
    const HVX_Vector c1        = Q6_Vh_vsplat_R(22777);
    const HVX_Vector v_1_16_hf = Q6_Vh_vsplat_R(0x2c00u); /* 0.0625 = 1/16 in FP16 */
    const HVX_Vector vzero     = Q6_V_vzero();
    const uint32_t n_pairs     = Ck >> 1; /* 2 (Bk=128) or 4 (Bk=256) */

    for (;;) {
        const uint32_t rt = atomic_fetch_add_explicit(next_rt, 1u, memory_order_relaxed);
        if (rt >= r_qb) break;
        HVX_Vector m_tile  = vzero;
        HVX_Vector l_tile  = vzero;
        uint16_t * rt_base = sp_tiles + (size_t)rt * Ck * OXN_TILE_ELMS;

        for (uint32_t pair_v = 0u; pair_v < 8u; ++pair_v) {
            uint16_t * sp_a = rt_base + (size_t)(2u * pair_v) * 64u;
            uint16_t * sp_b = sp_a + 64u;

            /* Pass 1: Lockstep max across Ck tiles for BOTH sp_a and sp_b. */
            HVX_Vector mx_a, mx_b;
            if (Ck == 8u) {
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
                mx_a = Q6_Vhf_vmax_VhfVhf(a0, a1);
                mx_b = Q6_Vhf_vmax_VhfVhf(b0, b1);
            } else {
                mx_a = Q6_Vhf_vmax_VhfVhf(
                    Q6_Vhf_vmax_VhfVhf(hvx_vmem(sp_a + 0u * OXN_TILE_ELMS), hvx_vmem(sp_a + 1u * OXN_TILE_ELMS)),
                    Q6_Vhf_vmax_VhfVhf(hvx_vmem(sp_a + 2u * OXN_TILE_ELMS), hvx_vmem(sp_a + 3u * OXN_TILE_ELMS)));
                mx_b = Q6_Vhf_vmax_VhfVhf(
                    Q6_Vhf_vmax_VhfVhf(hvx_vmem(sp_b + 0u * OXN_TILE_ELMS), hvx_vmem(sp_b + 1u * OXN_TILE_ELMS)),
                    Q6_Vhf_vmax_VhfVhf(hvx_vmem(sp_b + 2u * OXN_TILE_ELMS), hvx_vmem(sp_b + 3u * OXN_TILE_ELMS)));
            }
            mx_a = Q6_Vhf_vmax_VhfVhf(mx_a, Q6_V_vror_VR(mx_a, 64));
            mx_b = Q6_Vhf_vmax_VhfVhf(mx_b, Q6_V_vror_VR(mx_b, 64));
            mx_a = Q6_Vhf_vmax_VhfVhf(mx_a, Q6_V_vror_VR(mx_a, 32));
            mx_b = Q6_Vhf_vmax_VhfVhf(mx_b, Q6_V_vror_VR(mx_b, 32));
            mx_a = Q6_Vhf_vmax_VhfVhf(mx_a, Q6_V_vror_VR(mx_a, 16));
            mx_b = Q6_Vhf_vmax_VhfVhf(mx_b, Q6_V_vror_VR(mx_b, 16));
            mx_a = Q6_Vhf_vmax_VhfVhf(mx_a, Q6_V_vror_VR(mx_a, 8));
            mx_b = Q6_Vhf_vmax_VhfVhf(mx_b, Q6_V_vror_VR(mx_b, 8));
            const HVX_Vector m_a    = Q6_Vhf_vmax_VhfVhf(mx_a, Q6_V_vror_VR(mx_a, 4));
            const HVX_Vector m_b    = Q6_Vhf_vmax_VhfVhf(mx_b, Q6_V_vror_VR(mx_b, 4));
            const HVX_Vector m_lo_a = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(m_a, c_lo));
            const HVX_Vector m_lo_b = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(m_b, c_lo));

            /* Convert m_a and m_b into m_tile now so only m_b/m_lo_b stay live past Loop A. */
            HVX_VectorPair vm_a = hvx_vec_f16_to_f32_shuff(m_a);
            HVX_VectorPair vm_b = hvx_vec_f16_to_f32_shuff(m_b);
            m_tile = Q6_V_valign_VVI(Q6_V_lo_W(vm_a), m_tile, 4);
            m_tile = Q6_V_valign_VVI(Q6_V_hi_W(vm_a), m_tile, 4);
            m_tile = Q6_V_valign_VVI(Q6_V_lo_W(vm_b), m_tile, 4);
            m_tile = Q6_V_valign_VVI(Q6_V_hi_W(vm_b), m_tile, 4);

            /* Pass 2: Unified alternating a/b software-pipelined loop (zero Bridge, breaks sum dependency!). */
            HVX_Vector eh0, eh1, f0, f1;
            ATTN_EXP2_S1(hvx_vmem(sp_a), hvx_vmem(sp_a + OXN_TILE_ELMS), m_a, m_lo_a, eh0, eh1, f0, f1);

            HVX_Vector sum_a = vzero;
            HVX_Vector sum_b = vzero;
            #pragma clang loop unroll(disable)
            for (uint32_t pi = 0u; pi + 1u < n_pairs; ++pi) {
                uint16_t * pa = sp_a + (size_t)(2u * pi) * OXN_TILE_ELMS;
                uint16_t * pb = sp_b + (size_t)(2u * pi) * OXN_TILE_ELMS;
                HVX_Vector neh0, neh1, nf0, nf1, e0, e1;
                /* Half 1: S2(a[pi]) || S1(b[pi]) */
                ATTN_EXP2_S2(eh0, eh1, f0, f1, e0, e1);
                ATTN_EXP2_S1(hvx_vmem(pb), hvx_vmem(pb + OXN_TILE_ELMS), m_b, m_lo_b, neh0, neh1, nf0, nf1);
                hvx_vmem(pa)                 = e0;
                hvx_vmem(pa + OXN_TILE_ELMS) = e1;
                sum_a = Q6_Vqf16_vadd_Vqf16Vqf16(sum_a, Q6_Vqf16_vadd_VhfVhf(e0, e1));
                /* Half 2: S2(b[pi]) || S1(a[pi+1]) */
                ATTN_EXP2_S2(neh0, neh1, nf0, nf1, e0, e1);
                ATTN_EXP2_S1(hvx_vmem(pa + 2u * OXN_TILE_ELMS), hvx_vmem(pa + 3u * OXN_TILE_ELMS), m_a, m_lo_a, eh0, eh1, f0, f1);
                hvx_vmem(pb)                 = e0;
                hvx_vmem(pb + OXN_TILE_ELMS) = e1;
                sum_b = Q6_Vqf16_vadd_Vqf16Vqf16(sum_b, Q6_Vqf16_vadd_VhfVhf(e0, e1));
            }
            /* Final pair (pi = n_pairs - 1): S2(a[last]) || S1(b[last]), then S2(b[last]). */
            {
                uint16_t * pa = sp_a + (size_t)(Ck - 2u) * OXN_TILE_ELMS;
                uint16_t * pb = sp_b + (size_t)(Ck - 2u) * OXN_TILE_ELMS;
                HVX_Vector neh0, neh1, nf0, nf1, e0, e1;
                ATTN_EXP2_S2(eh0, eh1, f0, f1, e0, e1);
                ATTN_EXP2_S1(hvx_vmem(pb), hvx_vmem(pb + OXN_TILE_ELMS), m_b, m_lo_b, neh0, neh1, nf0, nf1);
                hvx_vmem(pa)                 = e0;
                hvx_vmem(pa + OXN_TILE_ELMS) = e1;
                sum_a = Q6_Vqf16_vadd_Vqf16Vqf16(sum_a, Q6_Vqf16_vadd_VhfVhf(e0, e1));
                ATTN_EXP2_S2(neh0, neh1, nf0, nf1, e0, e1);
                hvx_vmem(pb)                 = e0;
                hvx_vmem(pb + OXN_TILE_ELMS) = e1;
                sum_b = Q6_Vqf16_vadd_Vqf16Vqf16(sum_b, Q6_Vqf16_vadd_VhfVhf(e0, e1));
            }

            /* Pass 3: Lockstep 64-wide Vqf16 horizontal sum of sum_a and sum_b -> FP32 l_tile! */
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

        m_blk_v[rt] = m_tile;
        l_blk_v[rt] = l_tile;
    }
}

/* Zero-spill 64-wide Vqf16 masked/diagonal/tail softmax with c_eff future-tile trimming! */
static __attribute__((noinline)) void attn_sm_masked_hf(
    uint16_t * restrict sp_tiles,
    HVX_Vector * restrict m_blk_v,
    HVX_Vector * restrict l_blk_v,
    const uint32_t * restrict row_valid_end,
    atomic_uint * next_rt, uint32_t r_qb, uint32_t k0, uint32_t Ck, uint32_t c_eff)
{
    const HVX_Vector c_lo        = Q6_Vh_vsplat_R(0xcd00u); /* -20.0 (exact 0x0000 flush below -19.0) */
    const HVX_Vector v_exp10     = Q6_Vh_vsplat_R(0x2800u);
    const HVX_Vector v_fc00      = Q6_Vh_vsplat_R(0xfc00u);
    const HVX_Vector v_03ff      = Q6_Vh_vsplat_R(0x03ffu);
    const HVX_Vector v_4c00      = Q6_Vh_vsplat_R(0x4c00u);
    const HVX_Vector c3          = Q6_Vh_vsplat_R(2375);
    const HVX_Vector c2          = Q6_Vh_vsplat_R(7616);
    const HVX_Vector c1          = Q6_Vh_vsplat_R(22777);
    const HVX_Vector v_neginf_hf = Q6_Vh_vsplat_R(0xfc00u); /* -inf in IEEE FP16 */
    const HVX_Vector v_neginf_f  = hvx_vec_splat_f32(ATTN_NEGINF);
    const HVX_Vector v_1_16_hf   = Q6_Vh_vsplat_R(0x2c00u); /* 0.0625 */
    const HVX_Vector vzero       = Q6_V_vzero();
    const HVX_VectorPred q_even  = Q6_Q_vcmp_eq_VhVh(Q6_V_vsplat_R(0x0000ffffu), Q6_Vh_vsplat_R(0xffffu));
    const HVX_VectorPred q_true  = Q6_Q_vcmp_eq_VbVb(vzero, vzero);
    const HVX_VectorPred q_false = Q6_Q_not_Q(q_true);

    for (;;) {
        const uint32_t rt = atomic_fetch_add_explicit(next_rt, 1u, memory_order_relaxed);
        if (rt >= r_qb) break;
        HVX_Vector m_tile  = vzero;
        HVX_Vector l_tile  = vzero;
        uint16_t * rt_base = sp_tiles + (size_t)rt * Ck * OXN_TILE_ELMS;

        for (uint32_t v_idx = 0u; v_idx < 16u; ++v_idx) {
            const uint32_t m0  = rt * 32u + v_idx * 2u;
            const uint32_t m1  = m0 + 1u;
            const uint32_t ve0 = row_valid_end[m0];
            const uint32_t ve1 = row_valid_end[m1];
            uint16_t * sp_base = rt_base + (size_t)v_idx * 64u;

            if (ve0 <= k0 && ve1 <= k0) {
                for (uint32_t ct = 0u; ct < c_eff; ++ct) {
                    hvx_vmem(sp_base + (size_t)ct * OXN_TILE_ELMS) = vzero;
                }
                m_tile = Q6_V_valign_VVI(v_neginf_f, m_tile, 4);
                m_tile = Q6_V_valign_VVI(v_neginf_f, m_tile, 4);
                l_tile = Q6_V_valign_VVI(vzero, l_tile, 4);
                l_tile = Q6_V_valign_VVI(vzero, l_tile, 4);
                continue;
            }

            const uint32_t ve_max = (ve0 > ve1) ? ve0 : ve1;
            uint32_t c_row = (ve_max - k0 + 31u) >> 5;
            if (c_row > c_eff) c_row = c_eff;

            /* Pass 1: masked FP16 max across active tiles [0, c_row). */
            HVX_Vector mx = v_neginf_hf;
            #pragma clang loop unroll(disable)
            for (uint32_t ct = 0u; ct < c_row; ++ct) {
                HVX_Vector v = attn_mask_tile_hf(
                    hvx_vmem(sp_base + (size_t)ct * OXN_TILE_ELMS),
                    k0 + ct * 32u, ve0, ve1, v_neginf_hf, q_even, q_true, q_false);
                mx = Q6_Vhf_vmax_VhfVhf(mx, v);
            }
            HVX_Vector m_hf = attn_hmax_pair_hf(mx);
            /* For single-sided empty rows (only odd GQA or pad rows), replace -inf m_hf with 0.0
             * so m_lo is finite (-19.0) and masked -inf lanes cleanly flush to 0.0 with zero NaN! */
            const int has0 = (ve0 > k0);
            const int has1 = (ve1 > k0);
            if (!has0) m_hf = Q6_V_vmux_QVV(q_even, vzero, m_hf);
            if (!has1) m_hf = Q6_V_vmux_QVV(q_even, m_hf, vzero);
            const HVX_Vector m_lo = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(m_hf, c_lo));

            /* Pass 2: software-pipelined pair exp2 on active tiles [0, c_row), zero [c_row, c_eff). */
            HVX_Vector sum_q16 = vzero;
            uint32_t ct = 0u;
            if (c_row >= 2u) {
                HVX_Vector eh0, eh1, f0, f1;
                {
                    HVX_Vector v0 = attn_mask_tile_hf(hvx_vmem(sp_base), k0, ve0, ve1, v_neginf_hf, q_even, q_true, q_false);
                    HVX_Vector v1 = attn_mask_tile_hf(hvx_vmem(sp_base + OXN_TILE_ELMS), k0 + 32u, ve0, ve1, v_neginf_hf, q_even, q_true, q_false);
                    ATTN_EXP2_S1(v0, v1, m_hf, m_lo, eh0, eh1, f0, f1);
                }
                #pragma clang loop unroll(disable)
                for (ct = 2u; ct + 1u < c_row; ct += 2u) {
                    uint16_t * p_cur  = sp_base + (size_t)ct * OXN_TILE_ELMS;
                    uint16_t * p_prev = p_cur - 2u * OXN_TILE_ELMS;
                    HVX_Vector neh0, neh1, nf0, nf1, e0, e1;
                    ATTN_EXP2_S2(eh0, eh1, f0, f1, e0, e1);
                    HVX_Vector v0 = attn_mask_tile_hf(hvx_vmem(p_cur), k0 + ct * 32u, ve0, ve1, v_neginf_hf, q_even, q_true, q_false);
                    HVX_Vector v1 = attn_mask_tile_hf(hvx_vmem(p_cur + OXN_TILE_ELMS), k0 + (ct + 1u) * 32u, ve0, ve1, v_neginf_hf, q_even, q_true, q_false);
                    ATTN_EXP2_S1(v0, v1, m_hf, m_lo, neh0, neh1, nf0, nf1);
                    hvx_vmem(p_prev)                 = e0;
                    hvx_vmem(p_prev + OXN_TILE_ELMS) = e1;
                    sum_q16 = Q6_Vqf16_vadd_Vqf16Vqf16(sum_q16, Q6_Vqf16_vadd_VhfVhf(e0, e1));
                    eh0 = neh0; eh1 = neh1; f0 = nf0; f1 = nf1;
                }
                {
                    uint16_t * p_last = sp_base + (size_t)(ct - 2u) * OXN_TILE_ELMS;
                    HVX_Vector e0, e1;
                    ATTN_EXP2_S2(eh0, eh1, f0, f1, e0, e1);
                    hvx_vmem(p_last)                 = e0;
                    hvx_vmem(p_last + OXN_TILE_ELMS) = e1;
                    sum_q16 = Q6_Vqf16_vadd_Vqf16Vqf16(sum_q16, Q6_Vqf16_vadd_VhfVhf(e0, e1));
                }
            }
            if (ct < c_row) {
                uint16_t * p0 = sp_base + (size_t)ct * OXN_TILE_ELMS;
                HVX_Vector v0 = attn_mask_tile_hf(hvx_vmem(p0), k0 + ct * 32u, ve0, ve1, v_neginf_hf, q_even, q_true, q_false);
                HVX_Vector eh0, eh1, f0, f1, e0, e1;
                ATTN_EXP2_S1(v0, v_neginf_hf, m_hf, m_lo, eh0, eh1, f0, f1);
                ATTN_EXP2_S2(eh0, eh1, f0, f1, e0, e1);
                hvx_vmem(p0) = e0;
                sum_q16 = Q6_Vqf16_vadd_Vqf16Vhf(sum_q16, e0);
            }
            for (uint32_t cz = c_row; cz < c_eff; ++cz) {
                hvx_vmem(sp_base + (size_t)cz * OXN_TILE_ELMS) = vzero;
            }

            sum_q16 = Q6_Vqf16_vadd_Vqf16Vqf16(sum_q16, Q6_V_vror_VR(sum_q16, 64));
            sum_q16 = Q6_Vqf16_vadd_Vqf16Vqf16(sum_q16, Q6_V_vror_VR(sum_q16, 32));
            sum_q16 = Q6_Vqf16_vadd_Vqf16Vqf16(sum_q16, Q6_V_vror_VR(sum_q16, 16));
            sum_q16 = Q6_Vqf16_vadd_Vqf16Vqf16(sum_q16, Q6_V_vror_VR(sum_q16, 8));
            sum_q16 = Q6_Vqf16_vadd_Vqf16Vqf16(sum_q16, Q6_V_vror_VR(sum_q16, 4));
            HVX_VectorPair vl_q = Q6_Wqf32_vmpy_Vqf16Vhf(sum_q16, v_1_16_hf);
            HVX_Vector vl0      = has0 ? Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vl_q)) : vzero;
            HVX_Vector vl1      = has1 ? Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vl_q)) : vzero;

            HVX_VectorPair vm = hvx_vec_f16_to_f32_shuff(m_hf);
            m_tile = Q6_V_valign_VVI(has0 ? Q6_V_lo_W(vm) : v_neginf_f, m_tile, 4);
            m_tile = Q6_V_valign_VVI(has1 ? Q6_V_hi_W(vm) : v_neginf_f, m_tile, 4);
            l_tile = Q6_V_valign_VVI(vl0, l_tile, 4);
            l_tile = Q6_V_valign_VVI(vl1, l_tile, 4);
        }

        m_blk_v[rt] = m_tile;
        l_blk_v[rt] = l_tile;
    }
}

/* Exact FP32 fallback softmax ONLY for non-standard scales where scale*log2(e) cannot fold into FP16. */
static __attribute__((noinline)) void attn_sm_fallback_f32(
    uint16_t * restrict sp_tiles,
    HVX_Vector * restrict m_blk_v,
    HVX_Vector * restrict l_blk_v,
    const uint32_t * restrict row_valid_end,
    atomic_uint * next_rt, uint32_t r_qb, uint32_t k0, uint32_t Ck, float eff_scale_log2e)
{
    const HVX_Vector v_scale  = hvx_vec_splat_f32(eff_scale_log2e);
    const HVX_Vector v_neginf = hvx_vec_splat_f32(ATTN_NEGINF);
    const HVX_Vector v_1_16   = hvx_vec_splat_f32(0.0625f);
    const HVX_Vector vzero    = Q6_V_vzero();

    for (;;) {
        const uint32_t rt = atomic_fetch_add_explicit(next_rt, 1u, memory_order_relaxed);
        if (rt >= r_qb) break;
        HVX_Vector m_tile  = vzero;
        HVX_Vector l_tile  = vzero;
        uint16_t * rt_base = sp_tiles + (size_t)rt * Ck * OXN_TILE_ELMS;

        for (uint32_t v_idx = 0u; v_idx < 16u; ++v_idx) {
            const uint32_t m0  = rt * 32u + v_idx * 2u;
            const uint32_t m1  = m0 + 1u;
            const uint32_t ve0 = row_valid_end[m0];
            const uint32_t ve1 = row_valid_end[m1];
            uint16_t * sp_base = rt_base + (size_t)v_idx * 64u;

            if (ve0 <= k0 && ve1 <= k0) {
                for (uint32_t ct = 0u; ct < Ck; ++ct) {
                    hvx_vmem(sp_base + (size_t)ct * OXN_TILE_ELMS) = vzero;
                }
                m_tile = Q6_V_valign_VVI(v_neginf, m_tile, 4);
                m_tile = Q6_V_valign_VVI(v_neginf, m_tile, 4);
                l_tile = Q6_V_valign_VVI(vzero, l_tile, 4);
                l_tile = Q6_V_valign_VVI(vzero, l_tile, 4);
                continue;
            }

            HVX_Vector max0 = v_neginf;
            HVX_Vector max1 = v_neginf;
            #pragma clang loop unroll(disable)
            for (uint32_t ct = 0u; ct < Ck; ++ct) {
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
            for (uint32_t ct = 0u; ct < Ck; ++ct) {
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
    (void)tid; (void)nw;
    struct attn_sm_job * j = (struct attn_sm_job *)arg;
    if (j->qk_folded) {
        if (j->full_valid) {
            attn_sm_full_hf(j->sp_tiles, j->m_blk_v, j->l_blk_v, &j->next_rt, j->r_qb, j->Ck);
        } else {
            attn_sm_masked_hf(j->sp_tiles, j->m_blk_v, j->l_blk_v, j->row_valid_end,
                              &j->next_rt, j->r_qb, j->k0, j->Ck, j->c_eff);
        }
    } else {
        attn_sm_fallback_f32(j->sp_tiles, j->m_blk_v, j->l_blk_v, j->row_valid_end,
                             &j->next_rt, j->r_qb, j->k0, j->Ck, j->eff_scale_log2e);
    }
}

/* =========================================================================
 * HVX Worker 4: Native Vqf32 Online O_acc Merge (+ optional fused inv_l / pack_kv / prep_q!)
 * Keeps O_acc in native Vqf32 across the entire kb loop (0 Vsf conversions in merge!).
 * ========================================================================= */
struct attn_merge_job {
    const uint16_t   * pv_tiles;
    const HVX_Vector * m_blk_v;
    const HVX_Vector * l_blk_v;
    HVX_Vector       * o_acc;   /* native Vqf32: R_qb * 32 * nd vectors */
    HVX_Vector       * m_run_v;
    HVX_Vector       * l_run_v;
    HVX_Vector       * ab_vtcm; /* 2 * R_qb VTCM vectors: [2*rt]=alpha(f32), [2*rt+1]=beta(f16) */
    HVX_Vector       * inv_l_v; /* written when compute_inv_l != 0 */
    uint32_t           r_qb;
    uint32_t           nd;      /* 4 (D=128) or 8 (D=256) */
    int                first_kb;      /* 1 => kb==0: direct overwrite o_acc (0 reads, 0 exp2!) */
    int                compute_inv_l;
    int                do_merge; /* 0 allows running pack_kv alone during streaming kb==0 */
    int                also_pack_kv;
    int                also_prep_q;
    atomic_uint        next_rt;
    struct attn_pack_kv_job kv_job;
    struct attn_prep_q_job  pq_job;
};

static __attribute__((noinline)) void attn_merge_body(struct attn_merge_job * j, uint32_t tid, uint32_t nw) {
    (void)tid; (void)nw;
    const HVX_Vector zero = Q6_V_vzero();
    const HVX_Vector one  = hvx_vec_splat_f32(1.0f);
    const uint32_t nd     = j->nd;
    const uint32_t r_qb   = j->r_qb;

    if (j->first_kb) {
        for (;;) {
            const uint32_t rt = atomic_fetch_add_explicit(&j->next_rt, 1u, memory_order_relaxed);
            if (rt >= r_qb) break;
            HVX_Vector vm_b = j->m_blk_v[rt];
            HVX_Vector vl_b = j->l_blk_v[rt];
            HVX_VectorPred hb = Q6_Q_vcmp_gt_VsfVsf(vl_b, zero);
            HVX_Vector vb = Q6_V_vmux_QVV(hb, one, zero);
            j->m_run_v[rt] = vm_b;
            j->l_run_v[rt] = vl_b;
            if (j->compute_inv_l) {
                j->inv_l_v[rt] = attn_rcp_pos_f32(vl_b);
            }
            j->ab_vtcm[2u * rt + 1u] = hvx_vec_f32_to_f16(vb, vb);
            asm volatile("syncht" ::: "memory");

            const uint32_t * b_hf_ptr = (const uint32_t *)&j->ab_vtcm[2u * rt + 1u];
            const uint16_t * rt_pv    = j->pv_tiles + (size_t)rt * nd * OXN_TILE_ELMS;
            HVX_Vector * rt_oa        = j->o_acc + (size_t)rt * 32u * nd;

            for (uint32_t v_idx = 0u; v_idx < 16u; ++v_idx) {
                const uint32_t m0    = v_idx * 2u;
                const uint32_t bhf_u = b_hf_ptr[v_idx];
                HVX_Vector * oa0     = rt_oa + (size_t)m0 * nd;
                HVX_Vector * oa1     = oa0 + nd;
                if (bhf_u == 0u) {
                    for (uint32_t dt = 0u; dt < nd; ++dt) {
                        oa0[dt] = zero;
                        oa1[dt] = zero;
                    }
                    continue;
                }
                const HVX_Vector vb_hf   = Q6_V_vsplat_R((int32_t)bhf_u);
                const uint16_t * pv_base = rt_pv + (size_t)v_idx * 64u;
                for (uint32_t dt = 0u; dt < nd; dt += 4u) {
                    HVX_VectorPair p0 = Q6_Wqf32_vmpy_VhfVhf(hvx_vmem(pv_base + (size_t)(dt + 0u) * OXN_TILE_ELMS), vb_hf);
                    HVX_VectorPair p1 = Q6_Wqf32_vmpy_VhfVhf(hvx_vmem(pv_base + (size_t)(dt + 1u) * OXN_TILE_ELMS), vb_hf);
                    HVX_VectorPair p2 = Q6_Wqf32_vmpy_VhfVhf(hvx_vmem(pv_base + (size_t)(dt + 2u) * OXN_TILE_ELMS), vb_hf);
                    HVX_VectorPair p3 = Q6_Wqf32_vmpy_VhfVhf(hvx_vmem(pv_base + (size_t)(dt + 3u) * OXN_TILE_ELMS), vb_hf);
                    oa0[dt + 0u] = Q6_V_lo_W(p0); oa1[dt + 0u] = Q6_V_hi_W(p0);
                    oa0[dt + 1u] = Q6_V_lo_W(p1); oa1[dt + 1u] = Q6_V_hi_W(p1);
                    oa0[dt + 2u] = Q6_V_lo_W(p2); oa1[dt + 2u] = Q6_V_hi_W(p2);
                    oa0[dt + 3u] = Q6_V_lo_W(p3); oa1[dt + 3u] = Q6_V_hi_W(p3);
                }
            }
        }
        return;
    }

    for (;;) {
        const uint32_t rt = atomic_fetch_add_explicit(&j->next_rt, 1u, memory_order_relaxed);
        if (rt >= r_qb) break;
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

        HVX_Vector vl_n = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                              Q6_Vqf32_vmpy_VsfVsf(va, vl_r), Q6_Vqf32_vmpy_VsfVsf(vb, vl_b)));
        j->m_run_v[rt] = vm_n;
        j->l_run_v[rt] = vl_n;
        if (j->compute_inv_l) {
            j->inv_l_v[rt] = attn_rcp_pos_f32(vl_n);
        }
        j->ab_vtcm[2u * rt + 0u] = va;
        j->ab_vtcm[2u * rt + 1u] = hvx_vec_f32_to_f16(vb, vb);
        asm volatile("syncht" ::: "memory");

        const uint32_t * a_ptr    = (const uint32_t *)&j->ab_vtcm[2u * rt + 0u];
        const uint32_t * b_hf_ptr = (const uint32_t *)&j->ab_vtcm[2u * rt + 1u];
        const uint16_t * rt_pv    = j->pv_tiles + (size_t)rt * nd * OXN_TILE_ELMS;
        HVX_Vector * rt_oa        = j->o_acc + (size_t)rt * 32u * nd;

        for (uint32_t v_idx = 0u; v_idx < 16u; ++v_idx) {
            const uint32_t m0    = v_idx * 2u;
            const uint32_t m1    = m0 + 1u;
            const uint32_t a0_u  = a_ptr[m0];
            const uint32_t a1_u  = a_ptr[m1];
            const uint32_t bhf_u = b_hf_ptr[v_idx];
            if (a0_u == 0x3f800000u && a1_u == 0x3f800000u && bhf_u == 0u) continue;

            const HVX_Vector vb_hf   = Q6_V_vsplat_R((int32_t)bhf_u);
            const uint16_t * pv_base = rt_pv + (size_t)v_idx * 64u;
            HVX_Vector * oa0         = rt_oa + (size_t)m0 * nd;
            HVX_Vector * oa1         = oa0 + nd;

            if (a0_u == 0x3f800000u && a1_u == 0x3f800000u) {
                /* Fast path (alpha == 1.0): unrolled 4x to eliminate V_FP .new store stalls! */
                for (uint32_t dt = 0u; dt < nd; dt += 4u) {
                    HVX_VectorPair p0 = Q6_Wqf32_vmpy_VhfVhf(hvx_vmem(pv_base + (size_t)(dt + 0u) * OXN_TILE_ELMS), vb_hf);
                    HVX_VectorPair p1 = Q6_Wqf32_vmpy_VhfVhf(hvx_vmem(pv_base + (size_t)(dt + 1u) * OXN_TILE_ELMS), vb_hf);
                    HVX_VectorPair p2 = Q6_Wqf32_vmpy_VhfVhf(hvx_vmem(pv_base + (size_t)(dt + 2u) * OXN_TILE_ELMS), vb_hf);
                    HVX_VectorPair p3 = Q6_Wqf32_vmpy_VhfVhf(hvx_vmem(pv_base + (size_t)(dt + 3u) * OXN_TILE_ELMS), vb_hf);
                    HVX_Vector r0a = Q6_Vqf32_vadd_Vqf32Vqf32(oa0[dt + 0u], Q6_V_lo_W(p0));
                    HVX_Vector r0b = Q6_Vqf32_vadd_Vqf32Vqf32(oa1[dt + 0u], Q6_V_hi_W(p0));
                    HVX_Vector r1a = Q6_Vqf32_vadd_Vqf32Vqf32(oa0[dt + 1u], Q6_V_lo_W(p1));
                    HVX_Vector r1b = Q6_Vqf32_vadd_Vqf32Vqf32(oa1[dt + 1u], Q6_V_hi_W(p1));
                    HVX_Vector r2a = Q6_Vqf32_vadd_Vqf32Vqf32(oa0[dt + 2u], Q6_V_lo_W(p2));
                    HVX_Vector r2b = Q6_Vqf32_vadd_Vqf32Vqf32(oa1[dt + 2u], Q6_V_hi_W(p2));
                    HVX_Vector r3a = Q6_Vqf32_vadd_Vqf32Vqf32(oa0[dt + 3u], Q6_V_lo_W(p3));
                    HVX_Vector r3b = Q6_Vqf32_vadd_Vqf32Vqf32(oa1[dt + 3u], Q6_V_hi_W(p3));
                    oa0[dt + 0u] = r0a; oa1[dt + 0u] = r0b;
                    oa0[dt + 1u] = r1a; oa1[dt + 1u] = r1b;
                    oa0[dt + 2u] = r2a; oa1[dt + 2u] = r2b;
                    oa0[dt + 3u] = r3a; oa1[dt + 3u] = r3b;
                }
            } else {
                const HVX_Vector va0_q = Q6_Vqf32_vadd_VsfVsf(Q6_V_vsplat_R((int32_t)a0_u), zero);
                const HVX_Vector va1_q = Q6_Vqf32_vadd_VsfVsf(Q6_V_vsplat_R((int32_t)a1_u), zero);
                for (uint32_t dt = 0u; dt < nd; dt += 2u) {
                    HVX_VectorPair p0 = Q6_Wqf32_vmpy_VhfVhf(hvx_vmem(pv_base + (size_t)(dt + 0u) * OXN_TILE_ELMS), vb_hf);
                    HVX_VectorPair p1 = Q6_Wqf32_vmpy_VhfVhf(hvx_vmem(pv_base + (size_t)(dt + 1u) * OXN_TILE_ELMS), vb_hf);
                    HVX_Vector s0a = Q6_Vqf32_vmpy_Vqf32Vqf32(oa0[dt + 0u], va0_q);
                    HVX_Vector s0b = Q6_Vqf32_vmpy_Vqf32Vqf32(oa1[dt + 0u], va1_q);
                    HVX_Vector s1a = Q6_Vqf32_vmpy_Vqf32Vqf32(oa0[dt + 1u], va0_q);
                    HVX_Vector s1b = Q6_Vqf32_vmpy_Vqf32Vqf32(oa1[dt + 1u], va1_q);
                    HVX_Vector r0a = Q6_Vqf32_vadd_Vqf32Vqf32(s0a, Q6_V_lo_W(p0));
                    HVX_Vector r0b = Q6_Vqf32_vadd_Vqf32Vqf32(s0b, Q6_V_hi_W(p0));
                    HVX_Vector r1a = Q6_Vqf32_vadd_Vqf32Vqf32(s1a, Q6_V_lo_W(p1));
                    HVX_Vector r1b = Q6_Vqf32_vadd_Vqf32Vqf32(s1b, Q6_V_hi_W(p1));
                    oa0[dt + 0u] = r0a; oa1[dt + 0u] = r0b;
                    oa0[dt + 1u] = r1a; oa1[dt + 1u] = r1b;
                }
            }
        }
    }
}

static __attribute__((noinline)) void attn_merge_worker(void * arg, uint32_t tid, uint32_t nw) {
    struct attn_merge_job * j = (struct attn_merge_job *)arg;
    if (j->do_merge) {
        attn_merge_body(j, tid, nw);
    }
    if (j->also_pack_kv) {
        attn_pack_kv_worker((void *)&j->kv_job, tid, nw);
    }
    if (j->also_prep_q) {
        attn_prep_q_worker((void *)&j->pq_job, tid, nw);
    }
}

/* =========================================================================
 * HVX Worker 5: Fused Epilogue (Vqf32 O_acc * inv_l -> FP16, 64-wide Vqf16 sigmoid,
 * row-major or zero-copy HMX activation tiles; overlaps with QK^T[qb, 0]!).
 * ========================================================================= */
struct attn_epilogue_job {
    const HVX_Vector * o_acc;   /* native Vqf32 */
    const HVX_Vector * inv_l_v; /* precomputed 1/l_run in final merge */
    const uint16_t   * gate_raw;
    uint16_t         * o_out;
    uint32_t           bq;
    uint32_t           gqa;
    uint32_t           bq_tok;
    uint32_t           write_rows;
    uint32_t           D;       /* 128 or 256 */
    int                out_tiles;
    uint32_t           item_begin; /* optional subrange for splitting gated epilogue across QK^T[0] & PV[0] */
    uint32_t           item_end;   /* 0 => full range [0, total) */
    atomic_uint        next_item;
};

static __attribute__((noinline)) void attn_epilogue_row_ungated(
    const struct attn_epilogue_job * j, uint32_t start, uint32_t end)
{
    const uint32_t * inv_l_ptr = (const uint32_t *)j->inv_l_v;
    const HVX_Vector zero      = Q6_V_vzero();
    const uint32_t D           = j->D;
    const uint32_t nd          = D >> 5;
    const uint32_t n_pairs     = nd >> 1;

    for (uint32_t m = start; m < end; ++m) {
        const HVX_Vector v_inv_q = Q6_Vqf32_vadd_VsfVsf(Q6_V_vsplat_R((int32_t)inv_l_ptr[m]), zero);
        const HVX_Vector * src   = j->o_acc + (size_t)m * nd;
        uint16_t * dst           = j->o_out + (size_t)m * D;
        for (uint32_t i = 0u; i < n_pairs; ++i) {
            HVX_Vector q0 = Q6_Vqf32_vmpy_Vqf32Vqf32(src[2u * i + 0u], v_inv_q);
            HVX_Vector q1 = Q6_Vqf32_vmpy_Vqf32Vqf32(src[2u * i + 1u], v_inv_q);
            hvx_vmem(dst + (size_t)i * 64u) = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0)));
        }
    }
}

static __attribute__((noinline)) void attn_epilogue_row_gated(
    const struct attn_epilogue_job * j, uint32_t start, uint32_t end)
{
    const uint32_t * inv_l_ptr = (const uint32_t *)j->inv_l_v;
    const HVX_Vector zero      = Q6_V_vzero();
    const uint32_t D           = j->D;
    const uint32_t nd          = D >> 5;
    const uint32_t n_quads     = nd >> 2; /* 1 for D=128 (2x64), 2 for D=256 (4x64) */

    for (uint32_t m = start; m < end; ++m) {
        const HVX_Vector v_inv_q = Q6_Vqf32_vadd_VsfVsf(Q6_V_vsplat_R((int32_t)inv_l_ptr[m]), zero);
        const HVX_Vector * src   = j->o_acc + (size_t)m * nd;
        const uint16_t * gp      = j->gate_raw + (size_t)m * D;
        uint16_t * dst           = j->o_out + (size_t)m * D;

        for (uint32_t q = 0u; q < n_quads; ++q) {
            const uint32_t d0 = q * 4u;
            const uint32_t e0 = q * 128u;
            HVX_Vector o0 = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
                Q6_Vqf32_vmpy_Vqf32Vqf32(src[d0 + 1u], v_inv_q),
                Q6_Vqf32_vmpy_Vqf32Vqf32(src[d0 + 0u], v_inv_q))));
            HVX_Vector o1 = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
                Q6_Vqf32_vmpy_Vqf32Vqf32(src[d0 + 3u], v_inv_q),
                Q6_Vqf32_vmpy_Vqf32Vqf32(src[d0 + 2u], v_inv_q))));
            HVX_VectorPair sg = attn_sigmoid_hf_pair(hvx_vmem(gp + e0), hvx_vmem(gp + e0 + 64u));
            hvx_vmem(dst + e0)       = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(sg), o0));
            hvx_vmem(dst + e0 + 64u) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(sg), o1));
        }
    }
}

static __attribute__((noinline)) void attn_epilogue_tiles_ungated(
    const struct attn_epilogue_job * j, uint32_t start, uint32_t end)
{
    const uint32_t gqa         = j->gqa;
    const uint32_t bq          = j->bq;
    const uint32_t nd          = j->D >> 5;
    const uint32_t n_pairs     = j->write_rows >> 1;
    const uint32_t * inv_l_ptr = (const uint32_t *)j->inv_l_v;
    const HVX_Vector vzero     = Q6_V_vzero();
    const int full_rt          = (j->bq_tok >= 32u);
    const size_t tile_stride   = full_rt ? (size_t)OXN_TILE_ELMS : ((size_t)n_pairs * 64u);

    for (uint32_t idx = start; idx < end; ++idx) {
        const uint32_t tp  = idx / gqa;
        const uint32_t g   = idx - tp * gqa;
        const uint32_t t_e = tp * 2u;
        const uint32_t t_o = t_e + 1u;
        const int has_e    = (t_e < bq);
        const int has_o    = (t_o < bq);
        const uint32_t me  = t_e * gqa + g;
        const uint32_t mo  = t_o * gqa + g;

        const HVX_Vector inv_e_q = has_e ? Q6_Vqf32_vadd_VsfVsf(Q6_V_vsplat_R((int32_t)inv_l_ptr[me]), vzero) : vzero;
        const HVX_Vector inv_o_q = has_o ? Q6_Vqf32_vadd_VsfVsf(Q6_V_vsplat_R((int32_t)inv_l_ptr[mo]), vzero) : vzero;
        const HVX_Vector * se    = has_e ? (j->o_acc + (size_t)me * nd) : NULL;
        const HVX_Vector * so    = has_o ? (j->o_acc + (size_t)mo * nd) : NULL;

        uint16_t * base;
        if (full_rt) {
            const uint32_t rt_local  = t_e >> 5;
            const uint32_t v_in_tile = (t_e & 31u) >> 1;
            base = j->o_out
                 + ((size_t)rt_local * gqa * nd + (size_t)g * nd) * OXN_TILE_ELMS
                 + (size_t)v_in_tile * 64u;
        } else {
            base = j->o_out + ((size_t)g * nd) * tile_stride + (size_t)tp * 64u;
        }

        #pragma clang loop unroll(disable)
        for (uint32_t dt = 0u; dt < nd; ++dt) {
            HVX_Vector qe = has_e ? Q6_Vqf32_vmpy_Vqf32Vqf32(se[dt], inv_e_q) : vzero;
            HVX_Vector qo = has_o ? Q6_Vqf32_vmpy_Vqf32Vqf32(so[dt], inv_o_q) : vzero;
            hvx_vmem(base + (size_t)dt * tile_stride) = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(qo, qe));
        }
    }
}

static __attribute__((noinline)) void attn_epilogue_tiles_gated_half(
    const HVX_Vector * se, uint32_t inv_e_bits, const uint16_t * ge_ptr,
    uint16_t * base, size_t tile_stride, uint32_t n_dim_pairs)
{
    const HVX_Vector vzero   = Q6_V_vzero();
    const HVX_Vector inv_e_q = Q6_Vqf32_vadd_VsfVsf(Q6_V_vsplat_R((int32_t)inv_e_bits), vzero);
    #pragma clang loop unroll(disable)
    for (uint32_t i = 0u; i < n_dim_pairs; ++i) {
        const uint32_t d0 = 2u * i;
        HVX_Vector t0  = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(vzero, Q6_Vqf32_vmpy_Vqf32Vqf32(se[d0 + 0u], inv_e_q)));
        HVX_Vector t1  = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(vzero, Q6_Vqf32_vmpy_Vqf32Vqf32(se[d0 + 1u], inv_e_q)));
        HVX_VectorPair gp = Q6_W_vshuff_VVR(vzero, hvx_vmem(ge_ptr + (size_t)i * 64u), -2);
        HVX_VectorPair sg = attn_sigmoid_hf_pair(Q6_V_lo_W(gp), Q6_V_hi_W(gp));
        hvx_vmem(base + (size_t)(d0 + 0u) * tile_stride) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(sg), t0));
        hvx_vmem(base + (size_t)(d0 + 1u) * tile_stride) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(sg), t1));
    }
}

static __attribute__((noinline)) void attn_epilogue_tiles_gated(
    const struct attn_epilogue_job * j, uint32_t start, uint32_t end)
{
    const uint32_t gqa         = j->gqa;
    const uint32_t bq          = j->bq;
    const uint32_t D           = j->D;
    const uint32_t nd          = D >> 5;
    const uint32_t n_dim_pairs = nd >> 1;
    const uint32_t n_pairs     = j->write_rows >> 1;
    const uint32_t * inv_l_ptr = (const uint32_t *)j->inv_l_v;
    const HVX_Vector vzero     = Q6_V_vzero();
    const int full_rt          = (j->bq_tok >= 32u);
    const size_t tile_stride   = full_rt ? (size_t)OXN_TILE_ELMS : ((size_t)n_pairs * 64u);

    for (uint32_t idx = start; idx < end; ++idx) {
        const uint32_t tp  = idx / gqa;
        const uint32_t g   = idx - tp * gqa;
        const uint32_t t_e = tp * 2u;
        const uint32_t t_o = t_e + 1u;
        const int has_e    = (t_e < bq);
        const int has_o    = (t_o < bq);
        const uint32_t me  = t_e * gqa + g;
        const uint32_t mo  = t_o * gqa + g;

        uint16_t * base;
        if (full_rt) {
            const uint32_t rt_local  = t_e >> 5;
            const uint32_t v_in_tile = (t_e & 31u) >> 1;
            base = j->o_out
                 + ((size_t)rt_local * gqa * nd + (size_t)g * nd) * OXN_TILE_ELMS
                 + (size_t)v_in_tile * 64u;
        } else {
            base = j->o_out + ((size_t)g * nd) * tile_stride + (size_t)tp * 64u;
        }

        if (has_e && has_o) {
            const HVX_Vector inv_e_q = Q6_Vqf32_vadd_VsfVsf(Q6_V_vsplat_R((int32_t)inv_l_ptr[me]), vzero);
            const HVX_Vector inv_o_q = Q6_Vqf32_vadd_VsfVsf(Q6_V_vsplat_R((int32_t)inv_l_ptr[mo]), vzero);
            const HVX_Vector * se    = j->o_acc + (size_t)me * nd;
            const HVX_Vector * so    = j->o_acc + (size_t)mo * nd;
            const uint16_t * ge_ptr  = j->gate_raw + (size_t)me * D;
            const uint16_t * go_ptr  = j->gate_raw + (size_t)mo * D;
            #pragma clang loop unroll(disable)
            for (uint32_t i = 0u; i < n_dim_pairs; ++i) {
                const uint32_t d0 = 2u * i;
                HVX_VectorPair gp = Q6_W_vshuff_VVR(hvx_vmem(go_ptr + (size_t)i * 64u),
                                                    hvx_vmem(ge_ptr + (size_t)i * 64u), -2);
                HVX_VectorPair sg = attn_sigmoid_hf_pair(Q6_V_lo_W(gp), Q6_V_hi_W(gp));

                HVX_Vector t0  = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
                    Q6_Vqf32_vmpy_Vqf32Vqf32(so[d0 + 0u], inv_o_q),
                    Q6_Vqf32_vmpy_Vqf32Vqf32(se[d0 + 0u], inv_e_q)));
                HVX_Vector t1  = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
                    Q6_Vqf32_vmpy_Vqf32Vqf32(so[d0 + 1u], inv_o_q),
                    Q6_Vqf32_vmpy_Vqf32Vqf32(se[d0 + 1u], inv_e_q)));

                hvx_vmem(base + (size_t)(d0 + 0u) * tile_stride) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(sg), t0));
                hvx_vmem(base + (size_t)(d0 + 1u) * tile_stride) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(sg), t1));
            }
        } else if (has_e) {
            attn_epilogue_tiles_gated_half(j->o_acc + (size_t)me * nd, inv_l_ptr[me],
                                           j->gate_raw + (size_t)me * D, base, tile_stride, n_dim_pairs);
        } else {
            for (uint32_t dt = 0u; dt < nd; ++dt) {
                hvx_vmem(base + (size_t)dt * tile_stride) = vzero;
            }
        }
    }
}

static __attribute__((noinline)) void attn_epilogue_worker(void * arg, uint32_t tid, uint32_t nw) {
    (void)tid; (void)nw;
    struct attn_epilogue_job * j = (struct attn_epilogue_job *)arg;
    const uint32_t total = j->out_tiles ? ((j->write_rows >> 1) * j->gqa) : (j->bq * j->gqa);
    const uint32_t base  = j->item_begin;
    const uint32_t lim   = (j->item_end > 0u) ? j->item_end : total;
    const uint32_t span  = (lim > base) ? (lim - base) : 0u;
    const uint32_t chunk = (span >= 64u) ? 8u : 4u;
    for (;;) {
        const uint32_t off = atomic_fetch_add_explicit(&j->next_item, chunk, memory_order_relaxed);
        if (off >= span) break;
        const uint32_t start = base + off;
        const uint32_t end   = (off + chunk < span) ? (base + off + chunk) : lim;
        if (!j->out_tiles) {
            if (j->gate_raw) {
                attn_epilogue_row_gated(j, start, end);
            } else {
                attn_epilogue_row_ungated(j, start, end);
            }
        } else if (j->gate_raw) {
            attn_epilogue_tiles_gated(j, start, end);
        } else {
            attn_epilogue_tiles_ungated(j, start, end);
        }
    }
}

static inline void attn_run_sync(struct oxn_hvx_pool * pool, uint32_t nw, int t0_hvx, oxn_pool_fn fn, void * ctx) {
    if (nw > 0u) {
        oxn_hvx_pool_submit(pool, fn, ctx);
        if (t0_hvx) {
            fn(ctx, nw, nw + 1u);
            asm volatile("syncht" ::: "memory");
        }
        oxn_hvx_pool_wait(pool);
    } else {
        fn(ctx, 0u, 1u);
    }
}

static inline int attn_push_out_dma(
    dma_queue * dq, uint32_t * pushed, uint32_t * out_seq_slot, int * out_inflight_slot,
    uint16_t * o_ddr, const uint16_t * o_out_buf,
    uint32_t hkv_i, uint32_t t0, uint32_t bq, uint32_t write_rows,
    uint32_t gqa, uint32_t hq, uint32_t D, uint32_t bq_tok, int out_tiles)
{
    const uint32_t nd = D >> 5;
    if (!out_tiles) {
        const uint32_t row_b = gqa * D * 2u;
        const uint32_t dst_s = hq * D * 2u;
        uint16_t * dst_ddr   = o_ddr + ((size_t)t0 * hq + (size_t)hkv_i * gqa) * D;
        if (!dma_queue_push(dq, dma_make_data(dst_ddr, o_out_buf), dst_s, row_b, row_b, bq)) {
            return 0;
        }
        *out_seq_slot      = (*pushed)++;
        *out_inflight_slot = 1;
    } else if (bq_tok >= 32u) {
        const uint32_t n_rt_blk = write_rows >> 5;
        const uint32_t nkt_out  = hq * nd;
        const uint32_t rt0      = t0 >> 5;
        const uint32_t chunk_b  = gqa * nd * OXN_TILE_BYTES;
        for (uint32_t rti = 0u; rti < n_rt_blk; ++rti) {
            uint16_t * dst_ddr     = o_ddr + ((size_t)(rt0 + rti) * nkt_out + (size_t)hkv_i * gqa * nd) * OXN_TILE_ELMS;
            const uint16_t * src_v = o_out_buf + (size_t)rti * gqa * nd * OXN_TILE_ELMS;
            if (!dma_queue_push(dq, dma_make_data(dst_ddr, src_v), chunk_b, chunk_b, chunk_b, 1)) {
                return 0;
            }
            *out_seq_slot = (*pushed)++;
        }
        *out_inflight_slot = 1;
    } else {
        const uint32_t rt      = t0 >> 5;
        const uint32_t r_in    = t0 & 31u;
        const uint32_t nkt_out = hq * nd;
        const uint32_t row_b   = write_rows * 64u;
        uint16_t * dst_ddr     = o_ddr
                               + ((size_t)rt * nkt_out + (size_t)hkv_i * gqa * nd) * OXN_TILE_ELMS
                               + (size_t)r_in * 32u;
        if (!dma_queue_push(dq, dma_make_data(dst_ddr, o_out_buf),
                            OXN_TILE_BYTES, row_b, row_b, gqa * nd)) {
            return 0;
        }
        *out_seq_slot      = (*pushed)++;
        *out_inflight_slot = 1;
    }
    return 1;
}

static inline uint32_t attn_c_eff(uint32_t k0, uint32_t max_ve_qb, uint32_t Ck, int qk_folded) {
    if (!qk_folded || max_ve_qb >= k0 + (Ck << 5)) return Ck;
    if (max_ve_qb <= k0) return 1u;
    uint32_t c = (max_ve_qb - k0 + 31u) >> 5;
    return (c < Ck) ? c : Ck;
}

static inline void attn_fill_row_valid_end(uint32_t * row_valid_end, uint32_t t0, uint32_t bq,
                                           uint32_t r_qb, uint32_t gqa, uint32_t q_pos0,
                                           uint32_t nkv, int causal) {
    const uint32_t m_val = bq * gqa;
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

    if (!oxn_attn_head_dim_valid(head_dim) || !nq || !nkv || !hq || !hkv || (hq % hkv) != 0u) {
        return OXN_GEMM_EDIM;
    }

    const uint32_t D         = head_dim;
    const uint32_t nd        = D >> 5; /* 4 or 8 */
    const uint32_t gqa       = hq / hkv;
    const int causal         = (flags & OXN_ATTN_F_CAUSAL) != 0u;
    const int gated          = (flags & OXN_ATTN_F_GATED) != 0u;
    const int kv_q8          = (flags & OXN_ATTN_F_KV_Q8) != 0u;
    const int out_tiles      = (flags & OXN_ATTN_F_OUT_HMX_TILES) != 0u;
    const float scale_f32    = attn_bits_to_f32(scale_f32_bits);
    const float scale_log2e  = scale_f32 * ATTN_LOG2E;
    const int qk_folded      = (scale_log2e > 1.0e-4f && scale_log2e < 1024.0f) ? 1 : 0;
    const uint32_t qk_bias_u = qk_folded ? (uint32_t)oxn_f2h(scale_log2e) : ATTN_HMX_SCALE_QK_FALLBACK;
    const float eff_scale_fb = scale_f32 * (8.0f * ATTN_LOG2E);

    const uint32_t nkv_eff = (causal && (q_pos0 + nq < nkv)) ? (q_pos0 + nq) : nkv;
    struct oxn_attn_plan plan;
    if (!oxn_attn_choose_plan(gqa, nq, nkv_eff, D, flags, vtcm_bytes, &plan)) {
        return OXN_GEMM_EVTCM;
    }

    const uint32_t bq_tok      = plan.bq_tok;
    const uint32_t Bk          = plan.bk;
    const uint32_t Ck          = Bk >> 5; /* 4 or 8 */
    const int resident_kv      = plan.resident;
    const int dbl_oacc         = plan.dbl_oacc;
    const uint32_t M           = bq_tok * gqa;
    const uint32_t R           = (M + 31u) / 32u;
    const uint32_t M_pad       = R * 32u;
    if (M_pad > ATTN_MAX_M_PAD) return OXN_GEMM_EDIM;

    const uint32_t n_kblk       = (nkv_eff + Bk - 1u) / Bk;
    const uint32_t kv_row_b     = oxn_attn_kv_row_bytes(D, flags); /* 256/512 fp16; 136/272 q8 */
    const uint32_t kv_raw_blk_b = oxn_attn_kv_raw_blk_bytes(Bk, D, flags);
    const uint32_t kv_wt_blk_b  = oxn_attn_kv_wt_blk_bytes(Bk, D);
    const size_t kv_wt_blk_elms = (size_t)Ck * nd * OXN_TILE_ELMS;

    /* Partition VTCM (all buffers 2048-byte aligned, matching oxn_attn_vtcm_work exact bytes). */
    const uint32_t hdr_sz    = 4096u;
    const uint32_t q_raw_sz  = R * nd * 2048u;
    const uint32_t q_tile_sz = R * nd * 2048u;
    const uint32_t sp_sz     = R * Ck * 2048u;
    const uint32_t pv_sz     = R * nd * 2048u;
    const uint32_t o_acc_sz  = R * nd * 4096u;
    const uint32_t ml_sz     = oxn_attn_au2048(12u * R * 128u);
    const uint32_t o_rows    = (out_tiles && bq_tok < 32u) ? 32u : bq_tok;
    const uint32_t o_out_sz  = oxn_attn_au2048(o_rows * gqa * D * 2u);
    const uint32_t gate_sz   = gated ? q_raw_sz : 0u;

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

    HVX_Vector * o_acc[2];
    o_acc[0] = (HVX_Vector *)p; p += o_acc_sz;
    if (dbl_oacc) {
        o_acc[1] = (HVX_Vector *)p; p += o_acc_sz;
    } else {
        o_acc[1] = o_acc[0];
    }

    HVX_Vector * ml_base    = (HVX_Vector *)p; p += ml_sz;
    HVX_Vector * m_run_v[2] = { ml_base + 0u * R, ml_base + 1u * R };
    HVX_Vector * l_run_v[2] = { ml_base + 2u * R, ml_base + 3u * R };
    HVX_Vector * m_blk_v[2] = { ml_base + 4u * R, ml_base + 5u * R };
    HVX_Vector * l_blk_v[2] = { ml_base + 6u * R, ml_base + 7u * R };
    HVX_Vector * ab_vtcm    = ml_base + 8u * R; /* 2 * R vectors */
    HVX_Vector * inv_l_v[2] = { ml_base + 10u * R, ml_base + 11u * R };

    uint16_t * o_out[2];
    o_out[0] = (uint16_t *)p; p += o_out_sz;
    o_out[1] = (uint16_t *)p; p += o_out_sz;

    uint16_t * gate_raw[2] = { NULL, NULL };
    if (gated) {
        gate_raw[0] = (uint16_t *)p; p += gate_sz;
        gate_raw[1] = (uint16_t *)p; p += gate_sz;
    }

    uint8_t * k_raw[2];
    uint8_t * v_raw[2];
    k_raw[0] = p; p += kv_raw_blk_b;
    k_raw[1] = p; p += kv_raw_blk_b;
    v_raw[0] = p; p += kv_raw_blk_b;
    v_raw[1] = p; p += kv_raw_blk_b;

    uint16_t * k_wt_base = NULL;
    uint16_t * v_wt_base = NULL;
    if (resident_kv) {
        k_wt_base = (uint16_t *)p; p += (size_t)n_kblk * kv_wt_blk_b;
        v_wt_base = (uint16_t *)p; p += (size_t)n_kblk * kv_wt_blk_b;
    } else {
        k_wt_base = (uint16_t *)p; p += 3u * kv_wt_blk_b; /* 3-slot streaming! */
        v_wt_base = (uint16_t *)p; p += 3u * kv_wt_blk_b;
    }

    st->vtcm_used = (uint32_t)(p - vtcm);
    st->rblk      = R;
    st->cblk      = Ck;
    if (st->vtcm_used > vtcm_bytes) return OXN_GEMM_EVTCM;

    {
        volatile uint32_t * sqk = (volatile uint32_t *)scales_qk;
        volatile uint32_t * spv = (volatile uint32_t *)scales_pv;
        for (int i = 0; i < 32; i++) {
            sqk[i] = qk_bias_u;
            spv[i] = ATTN_HMX_SCALE_PV;
        }
        for (int i = 32; i < 64; i++) {
            sqk[i] = 0u;
            spv[i] = 0u;
        }
        asm volatile("syncht" ::: "memory");
    }

    uint32_t nw = (pool && pool->n_workers > 0u) ? oxn_hvx_pool_enter(pool) : 0u;
    int t0_hvx  = oxn_hvx_t0_lock(pool);
    if (nw == 0u && !t0_hvx) return OXN_GEMM_EDIM;

    uint32_t pushed = 0u, popped = 0u;
    uint64_t wait_cyc = 0u, hmx_cyc = 0u, slot1_cyc = 0u;
    uint32_t steps = 0u;
    int rc = 0;

    const uint32_t n_qb = (nq + bq_tok - 1u) / bq_tok;
    const size_t kv_head_stride_b = kv_q8
        ? (size_t)kv_head_stride_elems
        : ((size_t)kv_head_stride_elems * 2u);
    const uint8_t * k_ddr_b = (const uint8_t *)k_ddr;
    const uint8_t * v_ddr_b = (const uint8_t *)v_ddr;

    for (uint32_t hkv_i = 0u; hkv_i < hkv; ++hkv_i) {
        const uint8_t  * k_head = k_ddr_b + (size_t)hkv_i * kv_head_stride_b;
        const uint8_t  * v_head = v_ddr_b + (size_t)hkv_i * kv_head_stride_b;
        const uint16_t * q_head = q_ddr + (size_t)hkv_i * nq * gqa * D;
        const uint16_t * g_head = gated ? (gate_ddr + (size_t)hkv_i * nq * gqa * D) : NULL;

        if (resident_kv) {
            uint32_t kv_seq[2] = { 0u, 0u };
            for (uint32_t kb = 0u; kb < n_kblk; ++kb) {
                const uint32_t s = kb & 1u;
                if (kb == 0u) {
                    const uint32_t bk0 = (nkv_eff > Bk) ? Bk : nkv_eff;
                    const uint32_t b0  = bk0 * kv_row_b;
                    if (!dma_queue_push(dq, dma_make_data(k_raw[0], k_head), b0, b0, b0, 1)) { rc = OXN_GEMM_EDMA; goto done; }
                    pushed++;
                    if (!dma_queue_push(dq, dma_make_data(v_raw[0], v_head), b0, b0, b0, 1)) { rc = OXN_GEMM_EDMA; goto done; }
                    kv_seq[0] = pushed++;
                }
                if (kb + 1u < n_kblk) {
                    const uint32_t sn  = (kb + 1u) & 1u;
                    const uint32_t kn  = (kb + 1u) * Bk;
                    const uint32_t bkn = (nkv_eff - kn > Bk) ? Bk : (nkv_eff - kn);
                    const uint32_t bn  = bkn * kv_row_b;
                    if (!dma_queue_push(dq, dma_make_data(k_raw[sn], k_head + (size_t)kn * kv_row_b), bn, bn, bn, 1)) { rc = OXN_GEMM_EDMA; goto done; }
                    pushed++;
                    if (!dma_queue_push(dq, dma_make_data(v_raw[sn], v_head + (size_t)kn * kv_row_b), bn, bn, bn, 1)) { rc = OXN_GEMM_EDMA; goto done; }
                    kv_seq[sn] = pushed++;
                }
                wait_cyc += attn_wait_seq(dq, &popped, kv_seq[s]);
                const uint32_t k0 = kb * Bk;
                const uint32_t bk = (nkv_eff - k0 > Bk) ? Bk : (nkv_eff - k0);
                struct attn_pack_kv_job kvj = {
                    k_raw[s], v_raw[s],
                    k_wt_base + (size_t)kb * kv_wt_blk_elms,
                    v_wt_base + (size_t)kb * kv_wt_blk_elms,
                    bk, Bk, D, kv_q8
                };
                attn_run_sync(pool, nw, t0_hvx, attn_pack_kv_worker, &kvj);
            }
        }

        uint32_t q_seq[2]    = { 0u, 0u };
        uint32_t gate_seq[2] = { 0u, 0u };
        uint32_t out_seq[2]  = { 0u, 0u };
        int out_inflight[2]  = { 0, 0 };

        /* Prefetch Q[0] (and gate[0] if gated). */
        {
            const uint32_t bq0  = (nq > bq_tok) ? bq_tok : nq;
            const uint32_t q0_b = bq0 * gqa * D * 2u;
            if (!dma_queue_push(dq, dma_make_data(q_raw[0], q_head), q0_b, q0_b, q0_b, 1)) { rc = OXN_GEMM_EDMA; goto done; }
            q_seq[0] = pushed++;
            if (gated) {
                if (!dma_queue_push(dq, dma_make_data(gate_raw[0], g_head), q0_b, q0_b, q0_b, 1)) { rc = OXN_GEMM_EDMA; goto done; }
                gate_seq[0] = pushed++;
            }
        }

        if (resident_kv && dbl_oacc) {
            /* =====================================================================
             * Fast Resident Pipeline with Fused (merge[qb-1,last] + prep_q[qb])
             * and Overlapped (epilogue[qb-1] || QK^T[qb, 0])!
             * ===================================================================== */
            /* Prologue for qb = 0: wait Q[0], prep Q[0], prefetch Q[1]/gate[1], run QK^T[0, 0]. */
            const uint32_t bq0    = (nq > bq_tok) ? bq_tok : nq;
            const uint32_t m_val0 = bq0 * gqa;
            const uint32_t r_qb0  = (m_val0 + 31u) / 32u;
            wait_cyc += attn_wait_seq(dq, &popped, q_seq[0]);
            if (n_qb > 1u) {
                const uint32_t tn   = bq_tok;
                const uint32_t bqn  = (nq - tn > bq_tok) ? bq_tok : (nq - tn);
                const uint32_t qn_b = bqn * gqa * D * 2u;
                if (!dma_queue_push(dq, dma_make_data(q_raw[1], q_head + (size_t)tn * gqa * D), qn_b, qn_b, qn_b, 1)) { rc = OXN_GEMM_EDMA; goto done; }
                q_seq[1] = pushed++;
                if (gated) {
                    if (!dma_queue_push(dq, dma_make_data(gate_raw[1], g_head + (size_t)tn * gqa * D), qn_b, qn_b, qn_b, 1)) { rc = OXN_GEMM_EDMA; goto done; }
                    gate_seq[1] = pushed++;
                }
            }
            {
                struct attn_prep_q_job pqj = { q_raw[0], q_tiles, o_acc[0], m_run_v[0], l_run_v[0], m_val0, r_qb0, D, 0 };
                atomic_init(&pqj.next_rt, 0u);
                attn_run_sync(pool, nw, t0_hvx, attn_prep_q_worker, &pqj);
            }
            {
                const uint32_t max_ve0 = causal ? ((q_pos0 + bq0 < nkv) ? (q_pos0 + bq0) : nkv) : nkv;
                const uint32_t c0      = attn_c_eff(0u, max_ve0, Ck, qk_folded);
                uint64_t ht0 = attn_cycles();
                attn_hmx_dot_strided(sp_tiles[0], q_tiles, k_wt_base, scales_qk, r_qb0, c0, nd, nd, nd, Ck);
                hmx_cyc += attn_cycles() - ht0;
            }

            int pending_ep2 = 0;
            struct attn_epilogue_job ep2_job;
            uint32_t ep2_qs = 0u, ep2_t0 = 0u, ep2_bq = 0u, ep2_wr = 0u;

            for (uint32_t qb = 0u; qb < n_qb; ++qb) {
                const uint32_t qs    = qb & 1u;
                const uint32_t os    = qb & 1u;
                const uint32_t t0    = qb * bq_tok;
                const uint32_t bq    = (nq - t0 > bq_tok) ? bq_tok : (nq - t0);
                const uint32_t m_val = bq * gqa;
                const uint32_t r_qb  = (m_val + 31u) / 32u;

                const uint32_t min_ve  = causal ? ((q_pos0 + t0 + 1u < nkv) ? (q_pos0 + t0 + 1u) : nkv) : nkv;
                const uint32_t max_ve  = causal ? ((q_pos0 + t0 + bq < nkv) ? (q_pos0 + t0 + bq) : nkv) : nkv;
                const int has_pad_rows = (m_val < r_qb * 32u);
                attn_fill_row_valid_end(row_valid_end, t0, bq, r_qb, gqa, q_pos0, nkv, causal);

                const uint32_t q_pos_max = q_pos0 + t0 + bq - 1u;
                uint32_t n_kblk_qb = causal ? ((q_pos_max + 1u + Bk - 1u) / Bk) : n_kblk;
                if (n_kblk_qb > n_kblk) n_kblk_qb = n_kblk;

                for (uint32_t kb = 0u; kb < n_kblk_qb; ++kb) {
                    const uint32_t cur   = kb & 1u;
                    const uint32_t next  = (kb + 1u) & 1u;
                    const uint32_t k0    = kb * Bk;
                    const uint32_t c_cur = attn_c_eff(k0, max_ve, Ck, qk_folded);

                    struct attn_sm_job smj;
                    smj.sp_tiles        = sp_tiles[cur];
                    smj.m_blk_v         = m_blk_v[cur];
                    smj.l_blk_v         = l_blk_v[cur];
                    smj.row_valid_end   = row_valid_end;
                    smj.r_qb            = r_qb;
                    smj.k0              = k0;
                    smj.Ck              = Ck;
                    smj.c_eff           = c_cur;
                    smj.eff_scale_log2e = eff_scale_fb;
                    smj.full_valid      = (!has_pad_rows && (k0 + Bk <= min_ve)) ? 1 : 0;
                    smj.qk_folded       = qk_folded;
                        atomic_init(&smj.next_rt, 0u);

                    uint64_t s1_t0 = attn_cycles();
                    if (nw > 0u) {
                        oxn_hvx_pool_submit(pool, attn_softmax_worker, &smj);
                        if (kb + 1u < n_kblk_qb) {
                            const uint32_t c_nxt = attn_c_eff((kb + 1u) * Bk, max_ve, Ck, qk_folded);
                            uint64_t ht0 = attn_cycles();
                            attn_hmx_dot_strided(sp_tiles[next], q_tiles,
                                                 k_wt_base + (size_t)(kb + 1u) * kv_wt_blk_elms,
                                                 scales_qk, r_qb, c_nxt, nd, nd, nd, Ck);
                            hmx_cyc += attn_cycles() - ht0;
                        }
                        
                                            if (t0_hvx) { attn_softmax_worker(&smj, nw, nw + 1u); asm volatile("syncht" ::: "memory"); }
                        oxn_hvx_pool_wait(pool);
                    } else {
                        attn_softmax_worker(&smj, 0u, 1u);
                        if (kb + 1u < n_kblk_qb) {
                            const uint32_t c_nxt = attn_c_eff((kb + 1u) * Bk, max_ve, Ck, qk_folded);
                            uint64_t ht0 = attn_cycles();
                            attn_hmx_dot_strided(sp_tiles[next], q_tiles,
                                                 k_wt_base + (size_t)(kb + 1u) * kv_wt_blk_elms,
                                                 scales_qk, r_qb, c_nxt, nd, nd, nd, Ck);
                            hmx_cyc += attn_cycles() - ht0;
                        }
                    }
                    slot1_cyc += attn_cycles() - s1_t0;

                    if (kb > 0u) {
                        const uint32_t prev = (kb - 1u) & 1u;
                        struct attn_merge_job mgj;
                        mgj.pv_tiles      = pv_tiles[prev];
                        mgj.m_blk_v       = m_blk_v[prev];
                        mgj.l_blk_v       = l_blk_v[prev];
                        mgj.o_acc         = o_acc[os];
                        mgj.m_run_v       = m_run_v[os];
                        mgj.l_run_v       = l_run_v[os];
                        mgj.ab_vtcm       = ab_vtcm;
                        mgj.inv_l_v       = inv_l_v[os];
                        mgj.r_qb          = r_qb;
                        mgj.nd            = nd;
                        mgj.first_kb      = (kb == 1u) ? 1 : 0;
                        mgj.compute_inv_l = 0;
                        mgj.do_merge      = 1;
                        mgj.also_pack_kv  = 0;
                        mgj.also_prep_q   = 0;
                        atomic_init(&mgj.next_rt, 0u);
                        atomic_init(&mgj.kv_job.next_pair, 0u);
                        atomic_init(&mgj.pq_job.next_rt, 0u);
                        if (nw > 0u) {
                            oxn_hvx_pool_submit(pool, attn_merge_worker, &mgj);
                            uint64_t ht0 = attn_cycles();
                            attn_hmx_dot_strided(pv_tiles[cur], sp_tiles[cur],
                                                 v_wt_base + (size_t)kb * kv_wt_blk_elms,
                                                 scales_pv, r_qb, nd, c_cur, Ck, Ck, nd);
                            hmx_cyc += attn_cycles() - ht0;
                            if (t0_hvx) { attn_merge_worker(&mgj, nw, nw + 1u); asm volatile("syncht" ::: "memory"); }
                            oxn_hvx_pool_wait(pool);
                        } else {
                            attn_merge_worker(&mgj, 0u, 1u);
                            uint64_t ht0 = attn_cycles();
                            attn_hmx_dot_strided(pv_tiles[cur], sp_tiles[cur],
                                                 v_wt_base + (size_t)kb * kv_wt_blk_elms,
                                                 scales_pv, r_qb, nd, c_cur, Ck, Ck, nd);
                            hmx_cyc += attn_cycles() - ht0;
                        }
                    } else if (pending_ep2) {
                        /* Overlap 2nd half of gated epilogue[qb-1] with idle PV[qb, 0] HMX shadow! */
                        if (nw > 0u) {
                            atomic_init(&ep2_job.next_item, 0u);
                            oxn_hvx_pool_submit(pool, attn_epilogue_worker, &ep2_job);
                            uint64_t ht0 = attn_cycles();
                            attn_hmx_dot_strided(pv_tiles[cur], sp_tiles[cur],
                                                 v_wt_base + (size_t)kb * kv_wt_blk_elms,
                                                 scales_pv, r_qb, nd, c_cur, Ck, Ck, nd);
                            hmx_cyc += attn_cycles() - ht0;
                            if (t0_hvx) { attn_epilogue_worker(&ep2_job, nw, nw + 1u); asm volatile("syncht" ::: "memory"); }
                            oxn_hvx_pool_wait(pool);
                        } else {
                            attn_epilogue_worker(&ep2_job, 0u, 1u);
                            uint64_t ht0 = attn_cycles();
                            attn_hmx_dot_strided(pv_tiles[cur], sp_tiles[cur],
                                                 v_wt_base + (size_t)kb * kv_wt_blk_elms,
                                                 scales_pv, r_qb, nd, c_cur, Ck, Ck, nd);
                            hmx_cyc += attn_cycles() - ht0;
                        }
                        pending_ep2 = 0;
                        if (!attn_push_out_dma(dq, &pushed, &out_seq[ep2_qs], &out_inflight[ep2_qs],
                                               o_ddr, o_out[ep2_qs], hkv_i, ep2_t0, ep2_bq, ep2_wr,
                                               gqa, hq, D, bq_tok, out_tiles)) {
                            rc = OXN_GEMM_EDMA; goto done;
                        }
                        /* gate_raw[ep2_qs] is now free: prefetch gate[qb + 1]! */
                        if (gated && qb + 1u < n_qb) {
                            const uint32_t t_nx = (qb + 1u) * bq_tok;
                            const uint32_t bq_n = (nq - t_nx > bq_tok) ? bq_tok : (nq - t_nx);
                            const uint32_t gn_b = bq_n * gqa * D * 2u;
                            if (!dma_queue_push(dq, dma_make_data(gate_raw[ep2_qs], g_head + (size_t)t_nx * gqa * D), gn_b, gn_b, gn_b, 1)) { rc = OXN_GEMM_EDMA; goto done; }
                            gate_seq[ep2_qs] = pushed++;
                        }
                    } else {
                        uint64_t ht0 = attn_cycles();
                        attn_hmx_dot_strided(pv_tiles[cur], sp_tiles[cur],
                                             v_wt_base + (size_t)kb * kv_wt_blk_elms,
                                             scales_pv, r_qb, nd, c_cur, Ck, Ck, nd);
                        hmx_cyc += attn_cycles() - ht0;
                    }
                    steps++;
                }

                /* Final merge[qb] (with inv_l fused!) + fused prep_q[qb+1] when qb+1 < n_qb! */
                const uint32_t last = (n_kblk_qb - 1u) & 1u;
                struct attn_merge_job mgj;
                mgj.pv_tiles      = pv_tiles[last];
                mgj.m_blk_v       = m_blk_v[last];
                mgj.l_blk_v       = l_blk_v[last];
                mgj.o_acc         = o_acc[os];
                mgj.m_run_v       = m_run_v[os];
                mgj.l_run_v       = l_run_v[os];
                mgj.ab_vtcm       = ab_vtcm;
                mgj.inv_l_v       = inv_l_v[os];
                mgj.r_qb          = r_qb;
                mgj.nd            = nd;
                mgj.first_kb      = (n_kblk_qb == 1u) ? 1 : 0;
                mgj.compute_inv_l = 1;
                mgj.do_merge      = (n_kblk_qb > 0u) ? 1 : 0;
                mgj.also_pack_kv  = 0;
                mgj.also_prep_q   = 0;
                        atomic_init(&mgj.next_rt, 0u);
                        atomic_init(&mgj.kv_job.next_pair, 0u);
                        atomic_init(&mgj.pq_job.next_rt, 0u);

                uint32_t r_qb_next = 0u;
                if (qb + 1u < n_qb) {
                    const uint32_t qsn     = (qb + 1u) & 1u;
                    const uint32_t osn     = (qb + 1u) & 1u;
                    const uint32_t tn      = (qb + 1u) * bq_tok;
                    const uint32_t bqn     = (nq - tn > bq_tok) ? bq_tok : (nq - tn);
                    const uint32_t m_val_n = bqn * gqa;
                    r_qb_next              = (m_val_n + 31u) / 32u;

                    wait_cyc += attn_wait_seq(dq, &popped, q_seq[qsn]);

                    mgj.also_prep_q    = 1;
                    mgj.pq_job.q_raw   = q_raw[qsn];
                    mgj.pq_job.q_tiles = q_tiles;
                    mgj.pq_job.o_acc   = o_acc[osn];
                    mgj.pq_job.m_run_v = m_run_v[osn];
                    mgj.pq_job.l_run_v = l_run_v[osn];
                    mgj.pq_job.m_valid = m_val_n;
                    mgj.pq_job.r_qb    = r_qb_next;
                    mgj.pq_job.D       = D;
                    atomic_init(&mgj.pq_job.next_rt, 0u);
                }
                attn_run_sync(pool, nw, t0_hvx, attn_merge_worker, &mgj);

                /* Prefetch Q[qb+2] now that q_raw[qs] was consumed at qb and q_raw[qsn] was just packed! */
                if (qb + 2u < n_qb) {
                    const uint32_t qs2  = (qb + 2u) & 1u;
                    const uint32_t t2   = (qb + 2u) * bq_tok;
                    const uint32_t bq2  = (nq - t2 > bq_tok) ? bq_tok : (nq - t2);
                    const uint32_t q2_b = bq2 * gqa * D * 2u;
                    if (!dma_queue_push(dq, dma_make_data(q_raw[qs2], q_head + (size_t)t2 * gqa * D), q2_b, q2_b, q2_b, 1)) { rc = OXN_GEMM_EDMA; goto done; }
                    q_seq[qs2] = pushed++;
                }

                if (gated) {
                    wait_cyc += attn_wait_seq(dq, &popped, gate_seq[qs]);
                }
                if (out_inflight[qs]) {
                    wait_cyc += attn_wait_seq(dq, &popped, out_seq[qs]);
                    out_inflight[qs] = 0;
                }

                const uint32_t write_rows = out_tiles
                    ? ((bq_tok >= 32u) ? ((bq + 31u) & ~31u)
                                       : ((t0 + bq_tok >= nq) ? (32u - (t0 & 31u)) : bq_tok))
                    : bq;
                struct attn_epilogue_job ej = {
                    o_acc[os], inv_l_v[os],
                    gated ? gate_raw[qs] : NULL,
                    o_out[qs],
                    bq, gqa, bq_tok, write_rows, D, out_tiles,
                    0u, 0u, 0
                };

                /* Overlap epilogue[qb] (4xHVX) with QK^T[qb+1, 0] (HMX) — and for gated, split 2nd half into PV[qb+1, 0]! */
                if (qb + 1u < n_qb) {
                    const uint32_t tn      = (qb + 1u) * bq_tok;
                    const uint32_t bqn     = (nq - tn > bq_tok) ? bq_tok : (nq - tn);
                    const uint32_t max_ven = causal ? ((q_pos0 + tn + bqn < nkv) ? (q_pos0 + tn + bqn) : nkv) : nkv;
                    const uint32_t c0_next = attn_c_eff(0u, max_ven, Ck, qk_folded);
                    int split_gated = 0;
                    if (gated) {
                        const uint32_t total_ep = out_tiles ? ((write_rows >> 1) * gqa) : (bq * gqa);
                        const uint32_t mid_ep   = total_ep >> 1;
                        if (mid_ep > 0u && mid_ep < total_ep) {
                            ej.item_begin = 0u;
                            ej.item_end   = mid_ep;
                            ep2_job       = ej;
                            atomic_init(&ep2_job.next_item, 0u);
                            ep2_job.item_begin = mid_ep;
                            ep2_job.item_end   = total_ep;
                            ep2_qs        = qs;
                            ep2_t0        = t0;
                            ep2_bq        = bq;
                            ep2_wr        = write_rows;
                            pending_ep2   = 1;
                            split_gated   = 1;
                        }
                    }
                    if (nw > 0u) {
                        atomic_init(&ej.next_item, 0u);
                        oxn_hvx_pool_submit(pool, attn_epilogue_worker, &ej);
                        uint64_t ht0 = attn_cycles();
                        attn_hmx_dot_strided(sp_tiles[0], q_tiles, k_wt_base, scales_qk, r_qb_next, c0_next, nd, nd, nd, Ck);
                        hmx_cyc += attn_cycles() - ht0;
                        if (t0_hvx) { attn_epilogue_worker(&ej, nw, nw + 1u); asm volatile("syncht" ::: "memory"); }
                        oxn_hvx_pool_wait(pool);
                    } else {
                        attn_epilogue_worker(&ej, 0u, 1u);
                        uint64_t ht0 = attn_cycles();
                        attn_hmx_dot_strided(sp_tiles[0], q_tiles, k_wt_base, scales_qk, r_qb_next, c0_next, nd, nd, nd, Ck);
                        hmx_cyc += attn_cycles() - ht0;
                    }
                    if (!split_gated) {
                        if (gated && qb + 2u < n_qb) {
                            const uint32_t qs2  = (qb + 2u) & 1u;
                            const uint32_t t2   = (qb + 2u) * bq_tok;
                            const uint32_t bq2  = (nq - t2 > bq_tok) ? bq_tok : (nq - t2);
                            const uint32_t g2_b = bq2 * gqa * D * 2u;
                            if (!dma_queue_push(dq, dma_make_data(gate_raw[qs2], g_head + (size_t)t2 * gqa * D), g2_b, g2_b, g2_b, 1)) { rc = OXN_GEMM_EDMA; goto done; }
                            gate_seq[qs2] = pushed++;
                        }
                        if (!attn_push_out_dma(dq, &pushed, &out_seq[qs], &out_inflight[qs],
                                               o_ddr, o_out[qs], hkv_i, t0, bq, write_rows,
                                               gqa, hq, D, bq_tok, out_tiles)) {
                            rc = OXN_GEMM_EDMA; goto done;
                        }
                    }
                } else {
                    atomic_init(&ej.next_item, 0u);
                    attn_run_sync(pool, nw, t0_hvx, attn_epilogue_worker, &ej);
                    if (!attn_push_out_dma(dq, &pushed, &out_seq[qs], &out_inflight[qs],
                                           o_ddr, o_out[qs], hkv_i, t0, bq, write_rows,
                                           gqa, hq, D, bq_tok, out_tiles)) {
                        rc = OXN_GEMM_EDMA; goto done;
                    }
                }
            }
        } else {
            /* =====================================================================
             * General Path: 3-Slot Overlapped Streaming KV (Nkv > resident) OR single-o_acc resident.
             * Streaming overlaps:
             *   Slot 1: HMX QK^T[kb+1] (wt[(kb+1)%3]) || 4xHVX softmax[kb]
             *   Slot 2: HMX PV[kb]     (wt[kb%3])     || 4xHVX (merge[kb-1] + pack_kv[kb+2] -> wt[(kb+2)%3])
             *   UDMA:   prefetches kb+3 in background!
             * ===================================================================== */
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
                    const uint32_t qn_b = bqn * gqa * D * 2u;
                    if (!dma_queue_push(dq, dma_make_data(q_raw[qsn], q_head + (size_t)tn * gqa * D),
                                        qn_b, qn_b, qn_b, 1)) { rc = OXN_GEMM_EDMA; goto done; }
                    q_seq[qsn] = pushed++;
                    if (gated) {
                        if (!dma_queue_push(dq, dma_make_data(gate_raw[qsn], g_head + (size_t)tn * gqa * D),
                                            qn_b, qn_b, qn_b, 1)) { rc = OXN_GEMM_EDMA; goto done; }
                        gate_seq[qsn] = pushed++;
                    }
                }

                const uint32_t min_ve  = causal ? ((q_pos0 + t0 + 1u < nkv) ? (q_pos0 + t0 + 1u) : nkv) : nkv;
                const uint32_t max_ve  = causal ? ((q_pos0 + t0 + bq < nkv) ? (q_pos0 + t0 + bq) : nkv) : nkv;
                const int has_pad_rows = (m_val < r_qb * 32u);
                attn_fill_row_valid_end(row_valid_end, t0, bq, r_qb, gqa, q_pos0, nkv, causal);

                {
                    struct attn_prep_q_job pqj = { q_raw[qs], q_tiles, o_acc[0], m_run_v[0], l_run_v[0], m_val, r_qb, D, 0 };
                    atomic_init(&pqj.next_rt, 0u);
                    attn_run_sync(pool, nw, t0_hvx, attn_prep_q_worker, &pqj);
                }

                const uint32_t q_pos_max = q_pos0 + t0 + bq - 1u;
                uint32_t n_kblk_qb = causal ? ((q_pos_max + 1u + Bk - 1u) / Bk) : n_kblk;
                if (n_kblk_qb > n_kblk) n_kblk_qb = n_kblk;

                if (resident_kv) {
                    {
                        const uint32_t c0 = attn_c_eff(0u, max_ve, Ck, qk_folded);
                        uint64_t ht0 = attn_cycles();
                        attn_hmx_dot_strided(sp_tiles[0], q_tiles, k_wt_base, scales_qk, r_qb, c0, nd, nd, nd, Ck);
                        hmx_cyc += attn_cycles() - ht0;
                    }
                    for (uint32_t kb = 0u; kb < n_kblk_qb; ++kb) {
                        const uint32_t cur   = kb & 1u;
                        const uint32_t next  = (kb + 1u) & 1u;
                        const uint32_t k0    = kb * Bk;
                        const uint32_t c_cur = attn_c_eff(k0, max_ve, Ck, qk_folded);

                        struct attn_sm_job smj;
                        smj.sp_tiles        = sp_tiles[cur];
                        smj.m_blk_v         = m_blk_v[cur];
                        smj.l_blk_v         = l_blk_v[cur];
                        smj.row_valid_end   = row_valid_end;
                        smj.r_qb            = r_qb;
                        smj.k0              = k0;
                        smj.Ck              = Ck;
                        smj.c_eff           = c_cur;
                        smj.eff_scale_log2e = eff_scale_fb;
                        smj.full_valid      = (!has_pad_rows && (k0 + Bk <= min_ve)) ? 1 : 0;
                        smj.qk_folded       = qk_folded;
                        atomic_init(&smj.next_rt, 0u);

                        uint64_t s1_t0 = attn_cycles();
                        if (nw > 0u) {
                            oxn_hvx_pool_submit(pool, attn_softmax_worker, &smj);
                            if (kb + 1u < n_kblk_qb) {
                                const uint32_t c_nxt = attn_c_eff((kb + 1u) * Bk, max_ve, Ck, qk_folded);
                                uint64_t ht0 = attn_cycles();
                                attn_hmx_dot_strided(sp_tiles[next], q_tiles,
                                                     k_wt_base + (size_t)(kb + 1u) * kv_wt_blk_elms,
                                                     scales_qk, r_qb, c_nxt, nd, nd, nd, Ck);
                                hmx_cyc += attn_cycles() - ht0;
                            }
                            
                                                if (t0_hvx) { attn_softmax_worker(&smj, nw, nw + 1u); asm volatile("syncht" ::: "memory"); }
                        oxn_hvx_pool_wait(pool);
                    } else {
                            attn_softmax_worker(&smj, 0u, 1u);
                            if (kb + 1u < n_kblk_qb) {
                                const uint32_t c_nxt = attn_c_eff((kb + 1u) * Bk, max_ve, Ck, qk_folded);
                                uint64_t ht0 = attn_cycles();
                                attn_hmx_dot_strided(sp_tiles[next], q_tiles,
                                                     k_wt_base + (size_t)(kb + 1u) * kv_wt_blk_elms,
                                                     scales_qk, r_qb, c_nxt, nd, nd, nd, Ck);
                                hmx_cyc += attn_cycles() - ht0;
                            }
                        }
                        slot1_cyc += attn_cycles() - s1_t0;

                        if (kb > 0u) {
                            const uint32_t prev = (kb - 1u) & 1u;
                            struct attn_merge_job mgj;
                            mgj.pv_tiles      = pv_tiles[prev];
                            mgj.m_blk_v       = m_blk_v[prev];
                            mgj.l_blk_v       = l_blk_v[prev];
                            mgj.o_acc         = o_acc[0];
                            mgj.m_run_v       = m_run_v[0];
                            mgj.l_run_v       = l_run_v[0];
                            mgj.ab_vtcm       = ab_vtcm;
                            mgj.inv_l_v       = inv_l_v[0];
                            mgj.r_qb          = r_qb;
                            mgj.nd            = nd;
                            mgj.first_kb      = (kb == 1u) ? 1 : 0;
                            mgj.compute_inv_l = 0;
                            mgj.do_merge      = 1;
                            mgj.also_pack_kv  = 0;
                            mgj.also_prep_q   = 0;
                        atomic_init(&mgj.next_rt, 0u);
                        atomic_init(&mgj.kv_job.next_pair, 0u);
                        atomic_init(&mgj.pq_job.next_rt, 0u);
                            if (nw > 0u) {
                                oxn_hvx_pool_submit(pool, attn_merge_worker, &mgj);
                                uint64_t ht0 = attn_cycles();
                                attn_hmx_dot_strided(pv_tiles[cur], sp_tiles[cur],
                                                     v_wt_base + (size_t)kb * kv_wt_blk_elms,
                                                     scales_pv, r_qb, nd, c_cur, Ck, Ck, nd);
                                hmx_cyc += attn_cycles() - ht0;
                                if (t0_hvx) { attn_merge_worker(&mgj, nw, nw + 1u); asm volatile("syncht" ::: "memory"); }
                            oxn_hvx_pool_wait(pool);
                            } else {
                                attn_merge_worker(&mgj, 0u, 1u);
                                uint64_t ht0 = attn_cycles();
                                attn_hmx_dot_strided(pv_tiles[cur], sp_tiles[cur],
                                                     v_wt_base + (size_t)kb * kv_wt_blk_elms,
                                                     scales_pv, r_qb, nd, c_cur, Ck, Ck, nd);
                                hmx_cyc += attn_cycles() - ht0;
                            }
                        } else {
                            uint64_t ht0 = attn_cycles();
                            attn_hmx_dot_strided(pv_tiles[cur], sp_tiles[cur],
                                                 v_wt_base + (size_t)kb * kv_wt_blk_elms,
                                                 scales_pv, r_qb, nd, c_cur, Ck, Ck, nd);
                            hmx_cyc += attn_cycles() - ht0;
                        }
                        steps++;
                    }
                } else {
                    /* 3-Slot Streaming Prologue: fetch kb=0 & kb=1, pack kb=0, then overlap QK^T[0] || pack_kv[1]! */
                    uint32_t kv_seq[2] = { 0u, 0u };
                    {
                        const uint32_t bk0 = (nkv_eff > Bk) ? Bk : nkv_eff;
                        const uint32_t b0  = bk0 * kv_row_b;
                        if (!dma_queue_push(dq, dma_make_data(k_raw[0], k_head), b0, b0, b0, 1)) { rc = OXN_GEMM_EDMA; goto done; }
                        pushed++;
                        if (!dma_queue_push(dq, dma_make_data(v_raw[0], v_head), b0, b0, b0, 1)) { rc = OXN_GEMM_EDMA; goto done; }
                        kv_seq[0] = pushed++;

                        if (n_kblk_qb > 1u) {
                            const uint32_t bk1 = (nkv_eff - Bk > Bk) ? Bk : (nkv_eff - Bk);
                            const uint32_t b1  = bk1 * kv_row_b;
                            if (!dma_queue_push(dq, dma_make_data(k_raw[1], k_head + (size_t)Bk * kv_row_b), b1, b1, b1, 1)) { rc = OXN_GEMM_EDMA; goto done; }
                            pushed++;
                            if (!dma_queue_push(dq, dma_make_data(v_raw[1], v_head + (size_t)Bk * kv_row_b), b1, b1, b1, 1)) { rc = OXN_GEMM_EDMA; goto done; }
                            kv_seq[1] = pushed++;
                        }

                        wait_cyc += attn_wait_seq(dq, &popped, kv_seq[0]);
                        struct attn_pack_kv_job kvj0 = { k_raw[0], v_raw[0], k_wt_base, v_wt_base, bk0, Bk, D, kv_q8, 0 };
                        atomic_init(&kvj0.next_pair, 0u);
                        attn_run_sync(pool, nw, t0_hvx, attn_pack_kv_worker, &kvj0);

                        /* raw[0] is now free: prefetch kb=2 into raw[0]! */
                        if (n_kblk_qb > 2u) {
                            const uint32_t k2  = 2u * Bk;
                            const uint32_t bk2 = (nkv_eff - k2 > Bk) ? Bk : (nkv_eff - k2);
                            const uint32_t b2  = bk2 * kv_row_b;
                            if (!dma_queue_push(dq, dma_make_data(k_raw[0], k_head + (size_t)k2 * kv_row_b), b2, b2, b2, 1)) { rc = OXN_GEMM_EDMA; goto done; }
                            pushed++;
                            if (!dma_queue_push(dq, dma_make_data(v_raw[0], v_head + (size_t)k2 * kv_row_b), b2, b2, b2, 1)) { rc = OXN_GEMM_EDMA; goto done; }
                            kv_seq[0] = pushed++;
                        }

                        /* Overlap QK^T[0] (wt[0]) || pack_kv[1] (raw[1] -> wt[1])! */
                        const uint32_t c0_st = attn_c_eff(0u, max_ve, Ck, qk_folded);
                        if (n_kblk_qb > 1u) {
                            wait_cyc += attn_wait_seq(dq, &popped, kv_seq[1]);
                            const uint32_t bk1 = (nkv_eff - Bk > Bk) ? Bk : (nkv_eff - Bk);
                            struct attn_pack_kv_job kvj1 = {
                                k_raw[1], v_raw[1],
                                k_wt_base + kv_wt_blk_elms,
                                v_wt_base + kv_wt_blk_elms,
                                bk1, Bk, D, kv_q8, 0
                            };
                            atomic_init(&kvj1.next_pair, 0u);
                            if (nw > 0u) {
                                oxn_hvx_pool_submit(pool, attn_pack_kv_worker, &kvj1);
                                uint64_t ht0 = attn_cycles();
                                attn_hmx_dot_strided(sp_tiles[0], q_tiles, k_wt_base, scales_qk, r_qb, c0_st, nd, nd, nd, Ck);
                                hmx_cyc += attn_cycles() - ht0;
                                if (t0_hvx) { attn_pack_kv_worker(&kvj1, nw, nw + 1u); asm volatile("syncht" ::: "memory"); }
                                oxn_hvx_pool_wait(pool);
                            } else {
                                attn_pack_kv_worker(&kvj1, 0u, 1u);
                                uint64_t ht0 = attn_cycles();
                                attn_hmx_dot_strided(sp_tiles[0], q_tiles, k_wt_base, scales_qk, r_qb, c0_st, nd, nd, nd, Ck);
                                hmx_cyc += attn_cycles() - ht0;
                            }
                        } else {
                            uint64_t ht0 = attn_cycles();
                            attn_hmx_dot_strided(sp_tiles[0], q_tiles, k_wt_base, scales_qk, r_qb, c0_st, nd, nd, nd, Ck);
                            hmx_cyc += attn_cycles() - ht0;
                        }
                    }

                    uint32_t w0 = 0u, w1 = 1u, w2 = 2u;
                    for (uint32_t kb = 0u; kb < n_kblk_qb; ++kb) {
                        const uint32_t cur   = kb & 1u;
                        const uint32_t next  = (kb + 1u) & 1u;
                        const uint32_t k0    = kb * Bk;
                        const uint32_t c_cur = attn_c_eff(k0, max_ve, Ck, qk_folded);

                        /* raw[(kb+3)&1] was consumed by pack_kv[kb+1] in previous iter (or prologue): prefetch kb+3! */
                        if (kb + 3u < n_kblk_qb) {
                            const uint32_t r_push = (kb + 3u) & 1u;
                            const uint32_t k3     = (kb + 3u) * Bk;
                            const uint32_t bk3    = (nkv_eff - k3 > Bk) ? Bk : (nkv_eff - k3);
                            const uint32_t b3     = bk3 * kv_row_b;
                            if (!dma_queue_push(dq, dma_make_data(k_raw[r_push], k_head + (size_t)k3 * kv_row_b), b3, b3, b3, 1)) { rc = OXN_GEMM_EDMA; goto done; }
                            pushed++;
                            if (!dma_queue_push(dq, dma_make_data(v_raw[r_push], v_head + (size_t)k3 * kv_row_b), b3, b3, b3, 1)) { rc = OXN_GEMM_EDMA; goto done; }
                            kv_seq[r_push] = pushed++;
                        }

                        /* Slot 1: HMX QK^T[kb+1] (wt[w1]) || 4xHVX softmax[kb]! */
                        struct attn_sm_job smj;
                        smj.sp_tiles        = sp_tiles[cur];
                        smj.m_blk_v         = m_blk_v[cur];
                        smj.l_blk_v         = l_blk_v[cur];
                        smj.row_valid_end   = row_valid_end;
                        smj.r_qb            = r_qb;
                        smj.k0              = k0;
                        smj.Ck              = Ck;
                        smj.c_eff           = c_cur;
                        smj.eff_scale_log2e = eff_scale_fb;
                        smj.full_valid      = (!has_pad_rows && (k0 + Bk <= min_ve)) ? 1 : 0;
                        smj.qk_folded       = qk_folded;
                        atomic_init(&smj.next_rt, 0u);

                        uint64_t s1_t0 = attn_cycles();
                        if (nw > 0u) {
                            oxn_hvx_pool_submit(pool, attn_softmax_worker, &smj);
                            if (kb + 1u < n_kblk_qb) {
                                const uint32_t c_nxt = attn_c_eff((kb + 1u) * Bk, max_ve, Ck, qk_folded);
                                uint64_t ht0 = attn_cycles();
                                attn_hmx_dot_strided(sp_tiles[next], q_tiles,
                                                     k_wt_base + (size_t)w1 * kv_wt_blk_elms,
                                                     scales_qk, r_qb, c_nxt, nd, nd, nd, Ck);
                                hmx_cyc += attn_cycles() - ht0;
                            }
                            
                                                if (t0_hvx) { attn_softmax_worker(&smj, nw, nw + 1u); asm volatile("syncht" ::: "memory"); }
                        oxn_hvx_pool_wait(pool);
                    } else {
                            attn_softmax_worker(&smj, 0u, 1u);
                            if (kb + 1u < n_kblk_qb) {
                                const uint32_t c_nxt = attn_c_eff((kb + 1u) * Bk, max_ve, Ck, qk_folded);
                                uint64_t ht0 = attn_cycles();
                                attn_hmx_dot_strided(sp_tiles[next], q_tiles,
                                                     k_wt_base + (size_t)w1 * kv_wt_blk_elms,
                                                     scales_qk, r_qb, c_nxt, nd, nd, nd, Ck);
                                hmx_cyc += attn_cycles() - ht0;
                            }
                        }
                        slot1_cyc += attn_cycles() - s1_t0;

                        /* Slot 2: HMX PV[kb] (wt[w0]) || 4xHVX (merge[kb-1] + pack_kv[kb+2] -> wt[w2])! */
                        const int do_mg = (kb > 0u) ? 1 : 0;
                        const int do_pk = (kb + 2u < n_kblk_qb) ? 1 : 0;
                        if (do_mg || do_pk) {
                            struct attn_merge_job mgj;
                            const uint32_t prev = (kb - 1u) & 1u;
                            mgj.pv_tiles      = pv_tiles[prev];
                            mgj.m_blk_v       = m_blk_v[prev];
                            mgj.l_blk_v       = l_blk_v[prev];
                            mgj.o_acc         = o_acc[0];
                            mgj.m_run_v       = m_run_v[0];
                            mgj.l_run_v       = l_run_v[0];
                            mgj.ab_vtcm       = ab_vtcm;
                            mgj.inv_l_v       = inv_l_v[0];
                            mgj.r_qb          = r_qb;
                            mgj.nd            = nd;
                            mgj.first_kb      = (kb == 1u) ? 1 : 0;
                            mgj.compute_inv_l = 0;
                            mgj.do_merge      = do_mg;
                            mgj.also_pack_kv  = do_pk;
                            mgj.also_prep_q   = 0;
                        atomic_init(&mgj.next_rt, 0u);
                        atomic_init(&mgj.kv_job.next_pair, 0u);
                        atomic_init(&mgj.pq_job.next_rt, 0u);
                            if (do_pk) {
                                const uint32_t r_next2 = (kb + 2u) & 1u;
                                wait_cyc += attn_wait_seq(dq, &popped, kv_seq[r_next2]);
                                const uint32_t k2  = (kb + 2u) * Bk;
                                const uint32_t bk2 = (nkv_eff - k2 > Bk) ? Bk : (nkv_eff - k2);
                                mgj.kv_job.k_raw = k_raw[r_next2];
                                mgj.kv_job.v_raw = v_raw[r_next2];
                                mgj.kv_job.k_wt  = k_wt_base + (size_t)w2 * kv_wt_blk_elms;
                                mgj.kv_job.v_wt  = v_wt_base + (size_t)w2 * kv_wt_blk_elms;
                                mgj.kv_job.bk    = bk2;
                                mgj.kv_job.Bk    = Bk;
                                mgj.kv_job.D     = D;
                                mgj.kv_job.kv_q8 = kv_q8;
                                atomic_init(&mgj.kv_job.next_pair, 0u);
                            }
                            if (nw > 0u) {
                                oxn_hvx_pool_submit(pool, attn_merge_worker, &mgj);
                                uint64_t ht0 = attn_cycles();
                                attn_hmx_dot_strided(pv_tiles[cur], sp_tiles[cur],
                                                     v_wt_base + (size_t)w0 * kv_wt_blk_elms,
                                                     scales_pv, r_qb, nd, c_cur, Ck, Ck, nd);
                                hmx_cyc += attn_cycles() - ht0;
                                if (t0_hvx) { attn_merge_worker(&mgj, nw, nw + 1u); asm volatile("syncht" ::: "memory"); }
                            oxn_hvx_pool_wait(pool);
                            } else {
                                attn_merge_worker(&mgj, 0u, 1u);
                                uint64_t ht0 = attn_cycles();
                                attn_hmx_dot_strided(pv_tiles[cur], sp_tiles[cur],
                                                     v_wt_base + (size_t)w0 * kv_wt_blk_elms,
                                                     scales_pv, r_qb, nd, c_cur, Ck, Ck, nd);
                                hmx_cyc += attn_cycles() - ht0;
                            }
                        } else {
                            uint64_t ht0 = attn_cycles();
                            attn_hmx_dot_strided(pv_tiles[cur], sp_tiles[cur],
                                                 v_wt_base + (size_t)w0 * kv_wt_blk_elms,
                                                 scales_pv, r_qb, nd, c_cur, Ck, Ck, nd);
                            hmx_cyc += attn_cycles() - ht0;
                        }

                        const uint32_t tmp = w0;
                        w0 = w1; w1 = w2; w2 = tmp;
                        steps++;
                    }
                }

                if (n_kblk_qb > 0u) {
                    const uint32_t last = (n_kblk_qb - 1u) & 1u;
                    struct attn_merge_job mgj;
                    mgj.pv_tiles      = pv_tiles[last];
                    mgj.m_blk_v       = m_blk_v[last];
                    mgj.l_blk_v       = l_blk_v[last];
                    mgj.o_acc         = o_acc[0];
                    mgj.m_run_v       = m_run_v[0];
                    mgj.l_run_v       = l_run_v[0];
                    mgj.ab_vtcm       = ab_vtcm;
                    mgj.inv_l_v       = inv_l_v[0];
                    mgj.r_qb          = r_qb;
                    mgj.nd            = nd;
                    mgj.first_kb      = (n_kblk_qb == 1u) ? 1 : 0;
                    mgj.compute_inv_l = 1;
                    mgj.do_merge      = 1;
                    mgj.also_pack_kv  = 0;
                    mgj.also_prep_q   = 0;
                        atomic_init(&mgj.next_rt, 0u);
                        atomic_init(&mgj.kv_job.next_pair, 0u);
                        atomic_init(&mgj.pq_job.next_rt, 0u);
                    attn_run_sync(pool, nw, t0_hvx, attn_merge_worker, &mgj);
                }

                if (gated) {
                    wait_cyc += attn_wait_seq(dq, &popped, gate_seq[qs]);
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
                        o_acc[0], inv_l_v[0],
                        gated ? gate_raw[qs] : NULL,
                        o_out[qs],
                        bq, gqa, bq_tok, write_rows, D, out_tiles,
                        0u, 0u, 0
                    };
                    atomic_init(&ej.next_item, 0u);
                    attn_run_sync(pool, nw, t0_hvx, attn_epilogue_worker, &ej);
                }

                if (!attn_push_out_dma(dq, &pushed, &out_seq[qs], &out_inflight[qs],
                                       o_ddr, o_out[qs], hkv_i, t0, bq, write_rows,
                                       gqa, hq, D, bq_tok, out_tiles)) {
                    rc = OXN_GEMM_EDMA; goto done;
                }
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
