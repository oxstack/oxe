/* SPDX-License-Identifier: MIT
 * Fused in-VTCM HyperConnections / Shared-Expert chain on Hexagon v73 (OXN_OP_HC_CHAIN = 16):
 *   - flags == 0:                 hc_down -> scale*SiLU -> hc_up -> y_ddr[O]
 *   - flags == OXN_HC_F_PRE_GATED: hc_down -> scale*SiLU -> (hc_up || HVX hc_pre_gated) -> y_ddr[O/4]
 *   - flags == OXN_HC_F_SWIGLU:    gate||up -> HVX SwiGLU -> down -> y_ddr[O]
 * with 3-way UDMA || 4xHVX || HMX pipelining and VTCM overlay reuse.
 */
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <qurt_hvx.h>

#include "oxn_hc_chain.h"
#include "oxn_moe_hvx.h"
#include "oxn_w8_hvx.h"
#include "hvx-base.h"
#include "../common/oxn_tiles.h"
#include "../common/oxn_w8.h"

#define OXN_TB OXN_TILE_BYTES /* 2048u */

static inline uint64_t hc_cycles(void) {
    uint64_t c;
    __asm__ __volatile__(" %0 = c15:14\n" : "=r"(c));
    return c;
}

static inline uint32_t hc_au2048(uint32_t v) { return (v + 2047u) & ~2047u; }

static inline uint64_t hc_wait(dma_queue *dq, uint32_t *popped, uint32_t seq) {
    if (*popped > seq) return 0;
    uint64_t t0 = hc_cycles();
    while (*popped <= seq) {
        dma_queue_pop(dq);
        (*popped)++;
    }
    return hc_cycles() - t0;
}

/* Fast accurate HVX fp32 exp(x) for x <= 0 (clamped to [-40, 0]), using fused Vqf32 ops. */
static inline HVX_Vector oxn_hc_exp_neg_f32(HVX_Vector x) {
    const HVX_Vector c_lo = hvx_vec_splat_f32(-40.0f);
    x = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(c_lo, x), c_lo, x);

    const HVX_Vector log2e   = hvx_vec_splat_f32(1.4426950408889634f);
    const HVX_Vector neg_ln2 = hvx_vec_splat_f32(-0.6931471805599453f);
    const HVX_Vector magic   = hvx_vec_splat_f32(12582912.0f);

    HVX_Vector t_rnd = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(x, log2e), magic));
    HVX_Vector n_f   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(t_rnd, magic));
    HVX_Vector n_i   = Q6_Vw_vsub_VwVw(t_rnd, Q6_V_vsplat_R(0x4b400000));
    HVX_Vector r     = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(n_f, neg_ln2), x));

    const HVX_Vector c5 = hvx_vec_splat_f32(1.0f / 120.0f);
    const HVX_Vector c4 = hvx_vec_splat_f32(1.0f / 24.0f);
    const HVX_Vector c3 = hvx_vec_splat_f32(1.0f / 6.0f);
    const HVX_Vector c2 = hvx_vec_splat_f32(0.5f);
    const HVX_Vector c1 = hvx_vec_splat_f32(1.0f);

    HVX_Vector p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(c5, r), c4));
    p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p, r), c3));
    p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p, r), c2));
    p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p, r), c1));
    p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p, r), c1));

    HVX_Vector pow2n = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(n_i, Q6_V_vsplat_R(127)), 23);
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(p, pow2n));
}

static inline HVX_Vector oxn_hc_rcp_pos_f32(HVX_Vector d) {
    const HVX_Vector two   = hvx_vec_splat_f32(2.0f);
    const HVX_Vector neg_d = Q6_V_vxor_VV(d, Q6_V_vsplat_R(0x80000000u));
    HVX_Vector y = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x7ef311c3), d);
    HVX_Vector e0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(neg_d, y), two));
    y = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(y, e0));
    HVX_Vector e1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(neg_d, y), two));
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(y, e1));
}

static inline HVX_Vector oxn_hc_sigmoid_f32(HVX_Vector g) {
    const HVX_Vector one        = hvx_vec_splat_f32(1.0f);
    const HVX_Vector neg_abs_g  = Q6_V_vor_VV(g, Q6_V_vsplat_R(0x80000000u));
    const HVX_Vector e          = oxn_hc_exp_neg_f32(neg_abs_g);
    const HVX_Vector d          = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(one, e));
    const HVX_Vector inv        = oxn_hc_rcp_pos_f32(d);
    const HVX_VectorPred is_neg = Q6_Q_vcmp_gt_VsfVsf(Q6_V_vzero(), g);
    const HVX_Vector num        = Q6_V_vmux_QVV(is_neg, e, one);
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(num, inv));
}

/* Lockstep pair of HVX fp32 sigmoids (lo + hi interleaved) for 2x VLIW dual-issue & zero spills. */
static inline HVX_VectorPair oxn_hc_sigmoid_pair_f32(HVX_Vector g0, HVX_Vector g1) {
    const HVX_Vector sign_mask = Q6_V_vsplat_R(0x80000000u);
    const HVX_Vector c_lo      = hvx_vec_splat_f32(-40.0f);
    const HVX_Vector log2e     = hvx_vec_splat_f32(1.4426950408889634f);
    const HVX_Vector neg_ln2   = hvx_vec_splat_f32(-0.6931471805599453f);
    const HVX_Vector magic     = hvx_vec_splat_f32(12582912.0f);

    HVX_Vector x0 = Q6_V_vor_VV(g0, sign_mask);
    HVX_Vector x1 = Q6_V_vor_VV(g1, sign_mask);
    x0 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(c_lo, x0), c_lo, x0);
    x1 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(c_lo, x1), c_lo, x1);

    HVX_Vector tr0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(x0, log2e), magic));
    HVX_Vector tr1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(x1, log2e), magic));
    HVX_Vector nf0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(tr0, magic));
    HVX_Vector nf1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(tr1, magic));
    const HVX_Vector magic_i = Q6_V_vsplat_R(0x4b400000);
    HVX_Vector ni0 = Q6_Vw_vsub_VwVw(tr0, magic_i);
    HVX_Vector ni1 = Q6_Vw_vsub_VwVw(tr1, magic_i);
    HVX_Vector r0  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(nf0, neg_ln2), x0));
    HVX_Vector r1  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(nf1, neg_ln2), x1));

    const HVX_Vector c5 = hvx_vec_splat_f32(1.0f / 120.0f);
    const HVX_Vector c4 = hvx_vec_splat_f32(1.0f / 24.0f);
    const HVX_Vector c3 = hvx_vec_splat_f32(1.0f / 6.0f);
    const HVX_Vector c2 = hvx_vec_splat_f32(0.5f);
    const HVX_Vector c1 = hvx_vec_splat_f32(1.0f);

    HVX_Vector p0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(c5, r0), c4));
    HVX_Vector p1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(c5, r1), c4));
    p0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p0, r0), c3));
    p1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p1, r1), c3));
    p0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p0, r0), c2));
    p1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p1, r1), c2));
    p0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p0, r0), c1));
    p1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p1, r1), c1));
    p0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p0, r0), c1));
    p1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p1, r1), c1));

    const HVX_Vector bias = Q6_V_vsplat_R(127);
    HVX_Vector e0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(p0, Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(ni0, bias), 23)));
    HVX_Vector e1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(p1, Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(ni1, bias), 23)));

    HVX_Vector d0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(c1, e0));
    HVX_Vector d1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(c1, e1));
    const HVX_Vector rcp_m = Q6_V_vsplat_R(0x7ef311c3);
    const HVX_Vector two   = hvx_vec_splat_f32(2.0f);
    HVX_Vector nd0 = Q6_V_vxor_VV(d0, sign_mask);
    HVX_Vector nd1 = Q6_V_vxor_VV(d1, sign_mask);
    HVX_Vector y0  = Q6_Vw_vsub_VwVw(rcp_m, d0);
    HVX_Vector y1  = Q6_Vw_vsub_VwVw(rcp_m, d1);
    HVX_Vector t0  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(nd0, y0), two));
    HVX_Vector t1  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(nd1, y1), two));
    y0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(y0, t0));
    y1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(y1, t1));
    t0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(nd0, y0), two));
    t1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(nd1, y1), two));
    y0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(y0, t0));
    y1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(y1, t1));

    const HVX_Vector zero = Q6_V_vzero();
    HVX_Vector num0 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(zero, g0), e0, c1);
    HVX_Vector num1 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(zero, g1), e1, c1);
    HVX_Vector s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(num0, y0));
    HVX_Vector s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(num1, y1));
    return Q6_W_vcombine_VV(s1, s0);
}

static inline HVX_Vector oxn_hc_scale_silu_f32(HVX_Vector x, HVX_Vector v_scale) {
    const HVX_Vector g = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x, v_scale));
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(g, oxn_hc_sigmoid_f32(g)));
}

static inline void oxn_hc_scale_silu_vecs(uint16_t * restrict buf, uint32_t n_vecs, uint32_t scale_bits) {
    union { uint32_t u; float f; } sc = { scale_bits };
    const uint32_t abs_sb = scale_bits & 0x7fffffffu;
    const float abs_sc = (union { uint32_t u; float f; }){ abs_sb }.f;
    const uint16_t sc_h = oxn_f2h(sc.f);
    const float sc_round = oxn_h2f(sc_h);
    const int use_hf = (sc.f == sc_round) || (abs_sc >= 0.001f && abs_sc <= 256.0f);
    if (use_hf) {
        const HVX_Vector v_sc     = Q6_Vh_vsplat_R((int32_t)sc_h);
        const HVX_Vector v_neg9p5 = Q6_Vh_vsplat_R(0xc8c0u); /* -9.5f: keeps |g|*log2(e) < 14 (no Q15 flush) */
        const HVX_Vector vzero    = Q6_V_vzero();
        const HVX_Vector vones    = Q6_V_vsplat_R(1);
        HVX_VectorPred q_ok       = Q6_Q_vcmp_eq_VbVb(vzero, vzero);
        for (uint32_t i = 0u; i < n_vecs; i++) {
            HVX_Vector g = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(hvx_vmem(buf + (size_t)i * 64u), v_sc));
            q_ok = Q6_Q_and_QQ(q_ok, Q6_Q_vcmp_gt_VhfVhf(g, v_neg9p5));
        }
        uint64_t tail_buf[16] __attribute__((aligned(128)));
        hvx_vmem(tail_buf) = Q6_V_vmux_QVV(q_ok, vzero, vones);
        uint64_t any_tail = 0u;
        for (uint32_t k = 0u; k < 16u; k++) any_tail |= tail_buf[k];
        if (__builtin_expect(any_tail == 0u, 1)) {
            uint32_t i = 0u;
            #pragma clang loop unroll(disable)
            for (; i + 1u < n_vecs; i += 2u) {
                HVX_Vector g0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(hvx_vmem(buf + (size_t)i * 64u), v_sc));
                HVX_Vector g1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(hvx_vmem(buf + (size_t)(i + 1u) * 64u), v_sc));
                HVX_VectorPair s = oxn_moe_sigmoid_hf_pair(g0, g1);
                hvx_vmem(buf + (size_t)i * 64u)        = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(g0, Q6_V_lo_W(s)));
                hvx_vmem(buf + (size_t)(i + 1u) * 64u) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(g1, Q6_V_hi_W(s)));
                asm volatile("" ::: "memory");
            }
            if (i < n_vecs) {
                HVX_Vector g0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(hvx_vmem(buf + (size_t)i * 64u), v_sc));
                HVX_VectorPair s = oxn_moe_sigmoid_hf_pair(g0, g0);
                hvx_vmem(buf + (size_t)i * 64u) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(g0, Q6_V_lo_W(s)));
            }
            return;
        }
    }
    const HVX_Vector v_scale = Q6_V_vsplat_R((int32_t)scale_bits);
    for (uint32_t i = 0; i < n_vecs; i++) {
        HVX_Vector v     = hvx_vmem(buf + (size_t)i * 64u);
        HVX_VectorPair p = hvx_vec_f16_to_f32_shuff(v);
        HVX_Vector g_lo  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p), v_scale));
        HVX_Vector g_hi  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p), v_scale));
        HVX_VectorPair s = oxn_hc_sigmoid_pair_f32(g_lo, g_hi);
        HVX_Vector lo    = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(g_lo, Q6_V_lo_W(s)));
        HVX_Vector hi    = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(g_hi, Q6_V_hi_W(s)));
        hvx_vmem(buf + (size_t)i * 64u) = hvx_vec_f32_to_f16_shuff(lo, hi);
    }
}

static inline void oxn_hc_swiglu_inplace_vecs(uint16_t * restrict gate_io,
                                              const uint16_t * restrict up,
                                              uint32_t n_vecs) {
    for (uint32_t i = 0; i < n_vecs; i++) {
        HVX_Vector vg     = hvx_vmem(gate_io + (size_t)i * 64u);
        HVX_Vector vu     = hvx_vmem(up      + (size_t)i * 64u);
        HVX_VectorPair pg = hvx_vec_f16_to_f32_shuff(vg);
        HVX_VectorPair pu = hvx_vec_f16_to_f32_shuff(vu);
        HVX_Vector g_lo   = Q6_V_lo_W(pg);
        HVX_Vector g_hi   = Q6_V_hi_W(pg);
        HVX_VectorPair s  = oxn_hc_sigmoid_pair_f32(g_lo, g_hi);
        HVX_Vector sl_lo  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(g_lo, Q6_V_lo_W(s)));
        HVX_Vector sl_hi  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(g_hi, Q6_V_hi_W(s)));
        HVX_Vector lo     = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(sl_lo, Q6_V_lo_W(pu)));
        HVX_Vector hi     = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(sl_hi, Q6_V_hi_W(pu)));
        hvx_vmem(gate_io + (size_t)i * 64u) = hvx_vec_f32_to_f16_shuff(lo, hi);
    }
}

/* Lane-aligned 4-stream HC pre-gated mix for one 32x32 tile (16 HVX vectors):
 *   dst = f16(0.25 * sum_{s=0..3} f32(x_s) * sigmoid(f32(g_s)))
 * Uses pure Q10->Q15 integer exp2 + Chebyshev deg-4 sigmoid on stream pairs (0,1) and (2,3)
 * with exact Wqf32 accumulation (ZERO shuffles, ZERO V_FP Newton-Raphson, ZERO spills!). */
static __attribute__((noinline)) void oxn_hc_pre_gated_tile(uint16_t * restrict dst,
                                                            const uint16_t * restrict x0,
                                                            size_t x_stride,
                                                            const uint16_t * restrict g0,
                                                            size_t g_stride) {
    const uint16_t *x1 = x0 + x_stride;
    const uint16_t *x2 = x1 + x_stride;
    const uint16_t *x3 = x2 + x_stride;
    const uint16_t *g1 = g0 + g_stride;
    const uint16_t *g2 = g1 + g_stride;
    const uint16_t *g3 = g2 + g_stride;

    /* Preserve amplified negative sigmoid tails (g <= -9.5f or NaN) via exact FP32 fallback:
     * for g > -9.5f, |g|*log2(e) < 13.71 stays strictly above FP16 normal floor with zero flush. */
    const HVX_Vector v_neg9p5 = Q6_Vh_vsplat_R(0xc8c0u); /* -9.5f */
    const HVX_Vector vzero    = Q6_V_vzero();
    const HVX_Vector vones    = Q6_V_vsplat_R(1);
    HVX_VectorPred q_ok       = Q6_Q_vcmp_eq_VbVb(vzero, vzero);
    for (uint32_t v = 0u; v < 16u; v++) {
        const size_t off = (size_t)v * 64u;
        HVX_VectorPred q01 = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VhfVhf(hvx_vmem(g0 + off), v_neg9p5),
                                         Q6_Q_vcmp_gt_VhfVhf(hvx_vmem(g1 + off), v_neg9p5));
        HVX_VectorPred q23 = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VhfVhf(hvx_vmem(g2 + off), v_neg9p5),
                                         Q6_Q_vcmp_gt_VhfVhf(hvx_vmem(g3 + off), v_neg9p5));
        q_ok = Q6_Q_and_QQ(q_ok, Q6_Q_and_QQ(q01, q23));
    }
    uint64_t tail_buf[16] __attribute__((aligned(128)));
    hvx_vmem(tail_buf) = Q6_V_vmux_QVV(q_ok, vzero, vones);
    uint64_t any_tail = 0u;
    for (uint32_t k = 0u; k < 16u; k++) any_tail |= tail_buf[k];

    if (__builtin_expect(any_tail != 0u, 0)) {
        const HVX_Vector c_qtr = hvx_vec_splat_f32(0.25f);
        for (uint32_t v = 0u; v < 16u; v++) {
            const size_t off  = (size_t)v * 64u;
            HVX_Vector acc_lo = Q6_V_vzero();
            HVX_Vector acc_hi = Q6_V_vzero();
            const uint16_t *xp = x0 + off;
            const uint16_t *gp = g0 + off;
            #pragma clang loop unroll(disable)
            for (uint32_t s = 0u; s < 4u; s++) {
                HVX_VectorPair px = hvx_vec_f16_to_f32_shuff(hvx_vmem(xp));
                HVX_VectorPair pg = hvx_vec_f16_to_f32_shuff(hvx_vmem(gp));
                HVX_VectorPair sg = oxn_hc_sigmoid_pair_f32(Q6_V_lo_W(pg), Q6_V_hi_W(pg));
                acc_lo = Q6_Vqf32_vadd_Vqf32Vqf32(acc_lo, Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(px), Q6_V_lo_W(sg)));
                acc_hi = Q6_Vqf32_vadd_Vqf32Vqf32(acc_hi, Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(px), Q6_V_hi_W(sg)));
                xp += x_stride;
                gp += g_stride;
            }
            HVX_Vector out_lo = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(acc_lo), c_qtr));
            HVX_Vector out_hi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(acc_hi), c_qtr));
            hvx_vmem(dst + off) = hvx_vec_f32_to_f16_shuff(out_lo, out_hi);
        }
        return;
    }

    const HVX_Vector c_qtr_q = Q6_Vqf32_vadd_VsfVsf(hvx_vec_splat_f32(0.25f), Q6_V_vzero());
    #pragma clang loop unroll(disable)
    for (uint32_t v = 0u; v < 16u; v++) {
        const size_t off = (size_t)v * 64u;
        HVX_VectorPair s01 = oxn_moe_sigmoid_hf_pair(hvx_vmem(g0 + off), hvx_vmem(g1 + off));
        HVX_VectorPair p0  = Q6_Wqf32_vmpy_VhfVhf(hvx_vmem(x0 + off), Q6_V_lo_W(s01));
        HVX_VectorPair p1  = Q6_Wqf32_vmpy_VhfVhf(hvx_vmem(x1 + off), Q6_V_hi_W(s01));
        HVX_Vector acc_lo  = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0), Q6_V_lo_W(p1));
        HVX_Vector acc_hi  = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(p0), Q6_V_hi_W(p1));
        asm volatile("" ::: "memory");

        HVX_VectorPair s23 = oxn_moe_sigmoid_hf_pair(hvx_vmem(g2 + off), hvx_vmem(g3 + off));
        HVX_VectorPair p2  = Q6_Wqf32_vmpy_VhfVhf(hvx_vmem(x2 + off), Q6_V_lo_W(s23));
        HVX_VectorPair p3  = Q6_Wqf32_vmpy_VhfVhf(hvx_vmem(x3 + off), Q6_V_hi_W(s23));
        acc_lo = Q6_Vqf32_vadd_Vqf32Vqf32(acc_lo, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p2), Q6_V_lo_W(p3)));
        acc_hi = Q6_Vqf32_vadd_Vqf32Vqf32(acc_hi, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(p2), Q6_V_hi_W(p3)));

        acc_lo = Q6_Vqf32_vmpy_Vqf32Vqf32(acc_lo, c_qtr_q);
        acc_hi = Q6_Vqf32_vmpy_Vqf32Vqf32(acc_hi, c_qtr_q);
        hvx_vmem(dst + off) = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(acc_hi, acc_lo));
    }
}

struct hc_w8_deq_job {
    uint16_t *dst;
    const uint8_t *src;
    uint32_t ntiles;
    uint32_t chunk;
    atomic_uint next;
};

static inline uint32_t hc_w8_chunk(uint32_t ntiles) {
    uint32_t c = ntiles >> 4;
    if (c < 1u) c = 1u;
    if (c > 16u) c = 16u;
    return c;
}

static __attribute__((noinline)) void hc_w8_deq_worker(void *arg, uint32_t tid, uint32_t nw) {
    (void)tid;
    (void)nw;
    struct hc_w8_deq_job *j = (struct hc_w8_deq_job *)arg;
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

struct hc_silu_job {
    uint16_t *buf;
    const uint16_t *up_buf; /* non-NULL => SwiGLU(buf, up_buf) in-place into buf */
    uint32_t n_vecs;
    uint32_t scale_bits;
    uint32_t total_nw;
};

static __attribute__((noinline)) void hc_silu_worker(void *arg, uint32_t tid, uint32_t nw_pool) {
    const struct hc_silu_job *j = (const struct hc_silu_job *)arg;
    const uint32_t nw = j->total_nw ? j->total_nw : nw_pool;
    const uint32_t start = (j->n_vecs * tid) / nw;
    const uint32_t end   = (j->n_vecs * (tid + 1u)) / nw;
    if (end > start) {
        if (j->up_buf) {
            oxn_hc_swiglu_inplace_vecs(j->buf + (size_t)start * 64u,
                                       j->up_buf + (size_t)start * 64u,
                                       end - start);
        } else {
            oxn_hc_scale_silu_vecs(j->buf + (size_t)start * 64u, end - start, j->scale_bits);
        }
    }
}

struct hc_pregated_step_job {
    /* Optional HVX hc_pre_gated for previous step */
    uint16_t *mbuf;
    const uint16_t *gbuf;
    const uint16_t *abuf;
    uint32_t R;
    uint32_t Cd;
    uint32_t d0;
    uint32_t nd;
    uint32_t nkt;
    uint32_t n_gate_tiles;
    int      out_act;
    atomic_uint gate_next;

    /* Optional W8 dequant for next step */
    uint16_t *wbuf;
    const uint8_t *sbuf;
    uint32_t n_deq_tiles;
    uint32_t deq_chunk;
    atomic_uint deq_next;
};

static __attribute__((noinline)) void hc_pregated_step_worker(void *arg, uint32_t tid, uint32_t nw) {
    (void)tid;
    (void)nw;
    struct hc_pregated_step_job *j = (struct hc_pregated_step_job *)arg;
    const uint32_t n_gate = j->n_gate_tiles;
    if (n_gate) {
        const uint32_t R        = j->R;
        const uint32_t d0       = j->d0;
        const uint32_t nkt      = j->nkt;
        const size_t x_stride   = (size_t)j->nd * OXN_TILE_ELMS;
        const size_t g_stride   = (size_t)j->Cd * R * OXN_TILE_ELMS;
        for (;;) {
            const uint32_t idx = atomic_fetch_add_explicit(&j->gate_next, 1u, memory_order_relaxed);
            if (idx >= n_gate) break;
            const uint32_t dc     = idx / R;
            const uint32_t r      = idx - dc * R;
            const uint32_t d_tile = d0 + dc;
            const size_t dst_tile = j->out_act ? ((size_t)r * j->Cd + dc) : (size_t)idx;
            uint16_t *dst         = j->mbuf + dst_tile * OXN_TILE_ELMS;
            const uint16_t *g0    = j->gbuf + (size_t)idx * OXN_TILE_ELMS;
            const uint16_t *x0    = j->abuf + ((size_t)r * nkt + d_tile) * OXN_TILE_ELMS;
            oxn_hc_pre_gated_tile(dst, x0, x_stride, g0, g_stride);
        }
    }
    const uint32_t n_deq = j->n_deq_tiles;
    if (n_deq) {
        const uint32_t chunk = j->deq_chunk;
        for (;;) {
            const uint32_t start = atomic_fetch_add_explicit(&j->deq_next, chunk, memory_order_relaxed);
            if (start >= n_deq) break;
            const uint32_t end = (start + chunk < n_deq) ? (start + chunk) : n_deq;
            oxn_w8_dequant_tiles(j->wbuf + (size_t)start * OXN_TILE_ELMS,
                                 j->sbuf + (size_t)start * OXN_W8_TILE_BYTES,
                                 end - start);
        }
    }
}

/* Pipelined W8 projection:
 *   - vtcm_out != NULL: writes into VTCM (Stage 1).
 *       swiglu_nmt == 0: row-major [R][no] directly into vtcm_out.
 *       swiglu_nmt >  0: split [0..swiglu_nmt) -> vtcm_out[R][swiglu_nmt] (gate) and
 *                        [swiglu_nmt..2*swiglu_nmt) -> vtcm_out + R*swiglu_nmt (up).
 *   - ddr_out  != NULL: writes column-major ycol=1 tiles into DDR at row slice r0..r0+R (Stage 3).
 *   - pre_s_cnt (0..2) / pre_s_seq: optional pre-launched UDMA weight strips already targeting sbuf[0..1].
 */
static int hc_run_w8_proj(dma_queue *dq, uint32_t *pushed, uint32_t *popped,
                          struct oxn_hvx_pool *pool, int use_pool, int t0_hvx,
                          const uint16_t *scales, const uint16_t *act_vtcm,
                          const uint8_t *w_ddr, uint32_t nkt, uint32_t no,
                          uint32_t R, uint32_t R_tot, uint32_t r0, uint32_t C_blk,
                          uint8_t *sbuf[2], uint16_t *wbuf[2],
                          uint16_t *vtcm_out, uint32_t swiglu_nmt,
                          uint16_t *obuf[2], uint8_t *ddr_out, int out_act,
                          uint32_t act_seq, int has_act_seq,
                          uint32_t pre_s_cnt, const uint32_t pre_s_seq[2],
                          struct oxn_gemm_stats *st) {
    const uint32_t sk      = nkt * OXN_W8_TILE_BYTES;
    const uint32_t C       = no < C_blk ? no : C_blk;
    const uint32_t n_steps = (no + C - 1u) / C;

    uint32_t s_seq[2]   = { 0, 0 };
    uint32_t out_seq[2] = { 0, 0 };
    struct hc_w8_deq_job job;

#define HPUSH(dst, src, dstr, sstr, rsz, nr) do { \
    if (!dma_queue_push(dq, dma_make_data((dst), (src)), (dstr), (sstr), (rsz), (nr))) { \
        return OXN_GEMM_EDMA; \
    } \
    (*pushed)++; \
} while (0)

    /* Prefetch step 0 (and step 1 if present) W8 weight strips unless already prefetched */
    if (pre_s_cnt >= 1u) {
        s_seq[0] = pre_s_seq[0];
    } else {
        const uint32_t Cb0 = no < C ? no : C;
        HPUSH(sbuf[0], w_ddr, Cb0 * sk, Cb0 * sk, Cb0 * sk, 1);
        s_seq[0] = *pushed - 1u;
    }
    if (n_steps > 1u) {
        if (pre_s_cnt >= 2u) {
            s_seq[1] = pre_s_seq[1];
        } else {
            const uint32_t Cb1 = (no - C) < C ? (no - C) : C;
            HPUSH(sbuf[1], w_ddr + (size_t)C * sk, Cb1 * sk, Cb1 * sk, Cb1 * sk, 1);
            s_seq[1] = *pushed - 1u;
        }
    }

    /* Dequant step 0 across ALL 4 HVX threads (3 pool workers + Thread 0!) */
    st->wait_pcycles += hc_wait(dq, popped, s_seq[0]);
    {
        const uint32_t Cb0 = no < C ? no : C;
        const uint64_t d0  = hc_cycles();
        job.dst    = wbuf[0];
        job.src    = sbuf[0];
        job.ntiles = Cb0 * nkt;
        job.chunk  = hc_w8_chunk(job.ntiles);
        atomic_init(&job.next, 0u);
        if (use_pool) {
            oxn_hvx_pool_submit(pool, hc_w8_deq_worker, &job);
            if (t0_hvx) {
                hc_w8_deq_worker(&job, 0, 1);
                asm volatile("syncht" ::: "memory");
            }
            oxn_hvx_pool_wait(pool);
        } else {
            hc_w8_deq_worker(&job, 0, 1);
            asm volatile("syncht" ::: "memory");
        }
        st->deq_pcycles += hc_cycles() - d0;
    }

    for (uint32_t s = 0; s < n_steps; s++) {
        const uint32_t Cb = (no - s * C) < C ? (no - s * C) : C;

        if (s > 0u && use_pool) {
            const uint64_t d0 = hc_cycles();
            if (t0_hvx) {
                /* Thread 0 joins work-stealing for any remaining W8 tiles after step s-1 HMX */
                hc_w8_deq_worker(&job, 0, 1);
                asm volatile("syncht" ::: "memory");
            }
            oxn_hvx_pool_wait(pool);
            st->deq_pcycles += hc_cycles() - d0;
        }

        /* sbuf[s&1] is free: prefetch step s+2 */
        if (s + 2u < n_steps) {
            const uint32_t ncb = s + 2u;
            const uint32_t nCb = (no - ncb * C) < C ? (no - ncb * C) : C;
            const uint8_t *src = w_ddr + (size_t)ncb * C * sk;
            HPUSH(sbuf[s & 1], src, nCb * sk, nCb * sk, nCb * sk, 1);
            s_seq[s & 1] = *pushed - 1u;
        }

        /* Kick HVX dequant for step s+1 (overlapped with step s HMX when use_pool) */
        if (s + 1u < n_steps) {
            const uint32_t ncb = s + 1u;
            const uint32_t nCb = (no - ncb * C) < C ? (no - ncb * C) : C;
            st->wait_pcycles += hc_wait(dq, popped, s_seq[(s + 1u) & 1]);
            job.dst    = wbuf[(s + 1u) & 1];
            job.src    = sbuf[(s + 1u) & 1];
            job.ntiles = nCb * nkt;
            job.chunk  = hc_w8_chunk(job.ntiles);
            atomic_store_explicit(&job.next, 0u, memory_order_relaxed);
            if (use_pool) {
                oxn_hvx_pool_submit(pool, hc_w8_deq_worker, &job);
            } else {
                const uint64_t d0 = hc_cycles();
                hc_w8_deq_worker(&job, 0, 1);
                asm volatile("syncht" ::: "memory");
                st->deq_pcycles += hc_cycles() - d0;
            }
        }

        if (has_act_seq && s == 0u) {
            st->wait_pcycles += hc_wait(dq, popped, act_seq);
        }
        if (ddr_out && s >= 2u) {
            st->wait_pcycles += hc_wait(dq, popped, out_seq[s & 1]);
        }

        {
            const uint64_t h0 = hc_cycles();
            if (vtcm_out) {
                if (swiglu_nmt) {
                    const uint32_t c0 = s * C;
                    const uint32_t c1 = c0 + Cb;
                    if (c0 < swiglu_nmt) {
                        const uint32_t n0 = (c1 <= swiglu_nmt) ? Cb : (swiglu_nmt - c0);
                        oxn_hmx_dot_block(vtcm_out + (size_t)c0 * OXN_TILE_ELMS, swiglu_nmt, 1u,
                                          act_vtcm, wbuf[s & 1], scales, R, n0, nkt);
                    }
                    if (c1 > swiglu_nmt) {
                        const uint32_t w_off = (c0 < swiglu_nmt) ? (swiglu_nmt - c0) : 0u;
                        const uint32_t u0    = (c0 > swiglu_nmt) ? (c0 - swiglu_nmt) : 0u;
                        const uint32_t n1    = Cb - w_off;
                        oxn_hmx_dot_block(vtcm_out + ((size_t)R * swiglu_nmt + u0) * OXN_TILE_ELMS,
                                          swiglu_nmt, 1u,
                                          act_vtcm, wbuf[s & 1] + (size_t)w_off * nkt * OXN_TILE_ELMS,
                                          scales, R, n1, nkt);
                    }
                } else {
                    /* Row-major [R][no] in VTCM so Stage 3 reads lo_buf directly as HMX activation tiles */
                    oxn_hmx_dot_block(vtcm_out + (size_t)(s * C) * OXN_TILE_ELMS, no, 1u,
                                      act_vtcm, wbuf[s & 1], scales, R, Cb, nkt);
                }
            } else if (out_act) {
                /* Row-major [R][Cb] inside obuf for OXN_HC_F_OUT_ACT activation-tile output */
                oxn_hmx_dot_block(obuf[s & 1], Cb, 1u,
                                  act_vtcm, wbuf[s & 1], scales, R, Cb, nkt);
            } else {
                /* Column-major [Cb][R] inside obuf so each output column is one contiguous 1-D DMA */
                oxn_hmx_dot_block(obuf[s & 1], 1u, R,
                                  act_vtcm, wbuf[s & 1], scales, R, Cb, nkt);
            }
            asm volatile("syncht" ::: "memory");
            st->hmx_pcycles += hc_cycles() - h0;
        }

        if (ddr_out) {
            if (out_act) {
                if (no * OXN_TB <= 65535u) {
                    uint8_t *dst = ddr_out + ((size_t)r0 * no + (size_t)(s * C)) * OXN_TB;
                    HPUSH(dst, obuf[s & 1], no * OXN_TB, Cb * OXN_TB, Cb * OXN_TB, R);
                } else {
                    for (uint32_t r = 0; r < R; r++) {
                        uint8_t *dst       = ddr_out + ((size_t)(r0 + r) * no + (size_t)(s * C)) * OXN_TB;
                        const uint8_t *src = (const uint8_t *)(obuf[s & 1] + (size_t)r * Cb * OXN_TILE_ELMS);
                        HPUSH(dst, src, Cb * OXN_TB, Cb * OXN_TB, Cb * OXN_TB, 1);
                    }
                }
            } else {
                for (uint32_t c = 0; c < Cb; c++) {
                    uint8_t *dst       = ddr_out + ((size_t)(s * C + c) * R_tot + (size_t)r0) * OXN_TB;
                    const uint8_t *src = (const uint8_t *)(obuf[s & 1] + (size_t)c * R * OXN_TILE_ELMS);
                    HPUSH(dst, src, R * OXN_TB, R * OXN_TB, R * OXN_TB, 1);
                }
            }
            out_seq[s & 1] = *pushed - 1u;
        }
        st->steps++;
    }
#undef HPUSH
    return 0;
}

static inline int hc_push_wu_streams(dma_queue *dq, uint32_t *pushed,
                                     uint8_t *sbuf_dst, const uint8_t *wu_ddr,
                                     uint32_t nd, uint32_t d0, uint32_t Cd, uint32_t sk_up) {
    const uint32_t chunk = Cd * sk_up;
    for (uint32_t st = 0; st < 4u; st++) {
        const uint8_t *src = wu_ddr + ((size_t)st * nd + (size_t)d0) * sk_up;
        uint8_t *dst       = sbuf_dst + (size_t)st * chunk;
        if (!dma_queue_push(dq, dma_make_data(dst, src), chunk, chunk, chunk, 1)) {
            return OXN_GEMM_EDMA;
        }
        (*pushed)++;
    }
    return 0;
}

/* Stage 3 for OXN_HC_F_PRE_GATED:
 * Processes C_d d-tiles x 4 streams (C_up = 4*C_d col-tiles/step, zero weight permutation!).
 * Overlaps HVX hc_pre_gated(step s-1) + W8 dequant(step s+1) on the 3 HVX workers with
 * Thread 0's HMX hc_up(step s) + async UDMA weight prefetch(step s+2) & 4x-smaller output DMA! */
static int hc_run_w8_pregated_stage3(dma_queue *dq, uint32_t *pushed, uint32_t *popped,
                                     struct oxn_hvx_pool *pool, int use_pool, int t0_hvx,
                                     const uint16_t *scales, const uint16_t *lo_vtcm,
                                     const uint16_t *abuf_vtcm, const uint8_t *wu_ddr,
                                     uint32_t nkt, uint32_t nmt, uint32_t nd,
                                     uint32_t R, uint32_t R_tot, uint32_t r0, uint32_t C_d,
                                     uint8_t *sbuf[2], uint16_t *wbuf[2],
                                     uint16_t *gbuf[2], uint16_t *mbuf[2],
                                     uint8_t *ddr_out, int out_act,
                                     uint32_t pre_s_cnt, const uint32_t pre_s_seq[2],
                                     struct oxn_gemm_stats *st) {
    const uint32_t sk_up   = nmt * OXN_W8_TILE_BYTES;
    const uint32_t n_steps = (nd + C_d - 1u) / C_d;

    uint32_t s_seq[2]   = { 0, 0 };
    uint32_t out_seq[2] = { 0, 0 };
    struct hc_pregated_step_job job;
    memset(&job, 0, sizeof(job));
    job.out_act = out_act;
    atomic_init(&job.gate_next, 0u);
    atomic_init(&job.deq_next, 0u);

#define HPUSH(dst, src, dstr, sstr, rsz, nr) do { \
    if (!dma_queue_push(dq, dma_make_data((dst), (src)), (dstr), (sstr), (rsz), (nr))) { \
        return OXN_GEMM_EDMA; \
    } \
    (*pushed)++; \
} while (0)

    if (pre_s_cnt >= 1u) {
        s_seq[0] = pre_s_seq[0];
    } else {
        const uint32_t Cd0 = nd < C_d ? nd : C_d;
        int rc = hc_push_wu_streams(dq, pushed, sbuf[0], wu_ddr, nd, 0u, Cd0, sk_up);
        if (rc) return rc;
        s_seq[0] = *pushed - 1u;
    }
    if (n_steps > 1u) {
        if (pre_s_cnt >= 2u) {
            s_seq[1] = pre_s_seq[1];
        } else {
            const uint32_t Cd1 = (nd - C_d) < C_d ? (nd - C_d) : C_d;
            int rc = hc_push_wu_streams(dq, pushed, sbuf[1], wu_ddr, nd, C_d, Cd1, sk_up);
            if (rc) return rc;
            s_seq[1] = *pushed - 1u;
        }
    }

    /* Dequant step 0 across ALL 4 HVX threads (3 pool workers + Thread 0) */
    st->wait_pcycles += hc_wait(dq, popped, s_seq[0]);
    {
        const uint32_t Cd0 = nd < C_d ? nd : C_d;
        const uint64_t t0  = hc_cycles();
        job.n_gate_tiles = 0u;
        job.wbuf         = wbuf[0];
        job.sbuf         = sbuf[0];
        job.n_deq_tiles  = 4u * Cd0 * nmt;
        job.deq_chunk    = hc_w8_chunk(job.n_deq_tiles);
        atomic_store_explicit(&job.deq_next, 0u, memory_order_relaxed);
        if (use_pool) {
            oxn_hvx_pool_submit(pool, hc_pregated_step_worker, &job);
            if (t0_hvx) {
                hc_pregated_step_worker(&job, 0, 1);
                asm volatile("syncht" ::: "memory");
            }
            oxn_hvx_pool_wait(pool);
        } else {
            hc_pregated_step_worker(&job, 0, 1);
            asm volatile("syncht" ::: "memory");
        }
        st->deq_pcycles += hc_cycles() - t0;
    }

    int pool_pending = 0;
    for (uint32_t s = 0; s < n_steps; s++) {
        const uint32_t b   = s & 1u;
        const uint32_t nb  = b ^ 1u;
        const uint32_t d0  = s * C_d;
        const uint32_t Cd  = (nd - d0) < C_d ? (nd - d0) : C_d;
        const uint32_t Cb  = 4u * Cd;

        if (pool_pending) {
            const uint64_t t0 = hc_cycles();
            if (t0_hvx) {
                hc_pregated_step_worker(&job, 0, 1);
                asm volatile("syncht" ::: "memory");
            }
            oxn_hvx_pool_wait(pool);
            pool_pending = 0;
            st->deq_pcycles += hc_cycles() - t0;
        }

        /* Step s-2 HVX hc_pre_gated finished into mbuf[b]: launch async DDR write-back */
        if (s >= 2u) {
            const uint32_t p2_d0 = (s - 2u) * C_d;
            const uint32_t p2_Cd = (nd - p2_d0) < C_d ? (nd - p2_d0) : C_d;
            if (out_act) {
                if (nd * OXN_TB <= 65535u) {
                    uint8_t *dst = ddr_out + ((size_t)r0 * nd + (size_t)p2_d0) * OXN_TB;
                    HPUSH(dst, mbuf[b], nd * OXN_TB, p2_Cd * OXN_TB, p2_Cd * OXN_TB, R);
                } else {
                    for (uint32_t r = 0; r < R; r++) {
                        uint8_t *dst       = ddr_out + ((size_t)(r0 + r) * nd + (size_t)p2_d0) * OXN_TB;
                        const uint8_t *src = (const uint8_t *)(mbuf[b] + (size_t)r * p2_Cd * OXN_TILE_ELMS);
                        HPUSH(dst, src, p2_Cd * OXN_TB, p2_Cd * OXN_TB, p2_Cd * OXN_TB, 1);
                    }
                }
            } else {
                for (uint32_t dc = 0; dc < p2_Cd; dc++) {
                    uint8_t *dst       = ddr_out + ((size_t)(p2_d0 + dc) * R_tot + (size_t)r0) * OXN_TB;
                    const uint8_t *src = (const uint8_t *)(mbuf[b] + (size_t)dc * R * OXN_TILE_ELMS);
                    HPUSH(dst, src, R * OXN_TB, R * OXN_TB, R * OXN_TB, 1);
                }
            }
            out_seq[b] = *pushed - 1u;
        }

        /* sbuf[b] is free: prefetch step s+2 weights (4 contiguous 1-D stream DMAs) */
        if (s + 2u < n_steps) {
            const uint32_t n2_d0 = (s + 2u) * C_d;
            const uint32_t n2_Cd = (nd - n2_d0) < C_d ? (nd - n2_d0) : C_d;
            int rc = hc_push_wu_streams(dq, pushed, sbuf[b], wu_ddr, nd, n2_d0, n2_Cd, sk_up);
            if (rc) return rc;
            s_seq[b] = *pushed - 1u;
        }

        /* Prepare combined HVX job: hc_pre_gated(s-1) into mbuf[nb] + W8 dequant(s+1) into wbuf[nb] */
        const int do_gate = (s >= 1u);
        const int do_deq  = (s + 1u < n_steps);
        if (do_gate || do_deq) {
            if (do_gate) {
                if (s >= 3u) {
                    st->wait_pcycles += hc_wait(dq, popped, out_seq[nb]);
                }
                const uint32_t p_d0 = (s - 1u) * C_d;
                const uint32_t p_Cd = (nd - p_d0) < C_d ? (nd - p_d0) : C_d;
                job.mbuf         = mbuf[nb];
                job.gbuf         = gbuf[nb];
                job.abuf         = abuf_vtcm;
                job.R            = R;
                job.Cd           = p_Cd;
                job.d0           = p_d0;
                job.nd           = nd;
                job.nkt          = nkt;
                job.n_gate_tiles = R * p_Cd;
                atomic_store_explicit(&job.gate_next, 0u, memory_order_relaxed);
            } else {
                job.n_gate_tiles = 0u;
            }
            if (do_deq) {
                const uint32_t n_d0 = (s + 1u) * C_d;
                const uint32_t n_Cd = (nd - n_d0) < C_d ? (nd - n_d0) : C_d;
                st->wait_pcycles += hc_wait(dq, popped, s_seq[nb]);
                job.wbuf         = wbuf[nb];
                job.sbuf         = sbuf[nb];
                job.n_deq_tiles  = 4u * n_Cd * nmt;
                job.deq_chunk    = hc_w8_chunk(job.n_deq_tiles);
                atomic_store_explicit(&job.deq_next, 0u, memory_order_relaxed);
            } else {
                job.n_deq_tiles = 0u;
            }

            if (use_pool) {
                oxn_hvx_pool_submit(pool, hc_pregated_step_worker, &job);
                pool_pending = 1;
            } else {
                const uint64_t t0 = hc_cycles();
                hc_pregated_step_worker(&job, 0, 1);
                asm volatile("syncht" ::: "memory");
                st->deq_pcycles += hc_cycles() - t0;
            }
        }

        /* Thread 0 runs HMX hc_up for step s -> gbuf[b] (overlapped with pool's gate(s-1) + deq(s+1)!) */
        {
            const uint64_t h0 = hc_cycles();
            oxn_hmx_dot_block(gbuf[b], 1u, R, lo_vtcm, wbuf[b], scales, R, Cb, nmt);
            asm volatile("syncht" ::: "memory");
            st->hmx_pcycles += hc_cycles() - h0;
        }
        st->steps++;
    }

    /* Epilogue: finish gate(n_steps - 2) if present, then run 4-thread gate(n_steps - 1) */
    if (pool_pending) {
        const uint64_t t0 = hc_cycles();
        if (t0_hvx) {
            hc_pregated_step_worker(&job, 0, 1);
            asm volatile("syncht" ::: "memory");
        }
        oxn_hvx_pool_wait(pool);
        st->deq_pcycles += hc_cycles() - t0;
    }
    if (n_steps >= 2u) {
        const uint32_t p2    = n_steps - 2u;
        const uint32_t p2_b  = p2 & 1u;
        const uint32_t p2_d0 = p2 * C_d;
        const uint32_t p2_Cd = (nd - p2_d0) < C_d ? (nd - p2_d0) : C_d;
        if (out_act) {
            if (nd * OXN_TB <= 65535u) {
                uint8_t *dst = ddr_out + ((size_t)r0 * nd + (size_t)p2_d0) * OXN_TB;
                HPUSH(dst, mbuf[p2_b], nd * OXN_TB, p2_Cd * OXN_TB, p2_Cd * OXN_TB, R);
            } else {
                for (uint32_t r = 0; r < R; r++) {
                    uint8_t *dst       = ddr_out + ((size_t)(r0 + r) * nd + (size_t)p2_d0) * OXN_TB;
                    const uint8_t *src = (const uint8_t *)(mbuf[p2_b] + (size_t)r * p2_Cd * OXN_TILE_ELMS);
                    HPUSH(dst, src, p2_Cd * OXN_TB, p2_Cd * OXN_TB, p2_Cd * OXN_TB, 1);
                }
            }
        } else {
            for (uint32_t dc = 0; dc < p2_Cd; dc++) {
                uint8_t *dst       = ddr_out + ((size_t)(p2_d0 + dc) * R_tot + (size_t)r0) * OXN_TB;
                const uint8_t *src = (const uint8_t *)(mbuf[p2_b] + (size_t)dc * R * OXN_TILE_ELMS);
                HPUSH(dst, src, R * OXN_TB, R * OXN_TB, R * OXN_TB, 1);
            }
        }
        out_seq[p2_b] = *pushed - 1u;
    }
    {
        const uint32_t last    = n_steps - 1u;
        const uint32_t last_b  = last & 1u;
        const uint32_t last_d0 = last * C_d;
        const uint32_t last_Cd = (nd - last_d0) < C_d ? (nd - last_d0) : C_d;
        if (n_steps >= 3u) {
            st->wait_pcycles += hc_wait(dq, popped, out_seq[last_b]);
        }
        const uint64_t t0 = hc_cycles();
        job.mbuf         = mbuf[last_b];
        job.gbuf         = gbuf[last_b];
        job.abuf         = abuf_vtcm;
        job.R            = R;
        job.Cd           = last_Cd;
        job.d0           = last_d0;
        job.nd           = nd;
        job.nkt          = nkt;
        job.n_gate_tiles = R * last_Cd;
        job.n_deq_tiles  = 0u;
        atomic_store_explicit(&job.gate_next, 0u, memory_order_relaxed);
        if (use_pool) {
            oxn_hvx_pool_submit(pool, hc_pregated_step_worker, &job);
            if (t0_hvx) {
                hc_pregated_step_worker(&job, 0, 1);
                asm volatile("syncht" ::: "memory");
            }
            oxn_hvx_pool_wait(pool);
        } else {
            hc_pregated_step_worker(&job, 0, 1);
            asm volatile("syncht" ::: "memory");
        }
        st->deq_pcycles += hc_cycles() - t0;

        if (out_act) {
            if (nd * OXN_TB <= 65535u) {
                uint8_t *dst = ddr_out + ((size_t)r0 * nd + (size_t)last_d0) * OXN_TB;
                HPUSH(dst, mbuf[last_b], nd * OXN_TB, last_Cd * OXN_TB, last_Cd * OXN_TB, R);
            } else {
                for (uint32_t r = 0; r < R; r++) {
                    uint8_t *dst       = ddr_out + ((size_t)(r0 + r) * nd + (size_t)last_d0) * OXN_TB;
                    const uint8_t *src = (const uint8_t *)(mbuf[last_b] + (size_t)r * last_Cd * OXN_TILE_ELMS);
                    HPUSH(dst, src, last_Cd * OXN_TB, last_Cd * OXN_TB, last_Cd * OXN_TB, 1);
                }
            }
        } else {
            for (uint32_t dc = 0; dc < last_Cd; dc++) {
                uint8_t *dst       = ddr_out + ((size_t)(last_d0 + dc) * R_tot + (size_t)r0) * OXN_TB;
                const uint8_t *src = (const uint8_t *)(mbuf[last_b] + (size_t)dc * R * OXN_TILE_ELMS);
                HPUSH(dst, src, R * OXN_TB, R * OXN_TB, R * OXN_TB, 1);
            }
        }
    }
#undef HPUSH
    return 0;
}

static uint32_t hc_pick_c_up(uint32_t avail3, uint32_t R_cap, uint32_t nmt, uint32_t not_) {
    static const uint32_t cands[5] = { 16u, 8u, 4u, 2u, 1u };
    const uint32_t sk_up = nmt * OXN_W8_TILE_BYTES;
    const uint32_t tk_up = nmt * OXN_TB;
    for (int i = 0; i < 5; i++) {
        const uint32_t c = cands[i] < not_ ? cands[i] : not_;
        const uint64_t need = 2ull * ((uint64_t)hc_au2048(c * sk_up)
                                    + (uint64_t)hc_au2048(c * tk_up)
                                    + (uint64_t)hc_au2048(R_cap * c * OXN_TB));
        if (need <= avail3) return c;
    }
    return 0u;
}

static uint32_t hc_pick_c_d(uint32_t avail3, uint32_t R_cap, uint32_t nmt, uint32_t nd) {
    static const uint32_t cands[3] = { 4u, 2u, 1u };
    const uint32_t sk_up = nmt * OXN_W8_TILE_BYTES;
    const uint32_t tk_up = nmt * OXN_TB;
    for (int i = 0; i < 3; i++) {
        const uint32_t cd = cands[i] < nd ? cands[i] : nd;
        const uint32_t cu = 4u * cd;
        const uint64_t need = 2ull * ((uint64_t)hc_au2048(cu * sk_up)
                                    + (uint64_t)hc_au2048(cu * tk_up)
                                    + (uint64_t)hc_au2048(R_cap * cu * OXN_TB)
                                    + (uint64_t)hc_au2048(R_cap * cd * OXN_TB));
        if (need <= avail3) return cd;
    }
    return 0u;
}

int oxn_hc_chain_run(uint8_t *vtcm, uint32_t vtcm_bytes, dma_queue *dq,
                     struct oxn_hvx_pool *pool,
                     const uint16_t *x_ddr,
                     const uint8_t *wd_ddr,
                     const uint8_t *wu_ddr,
                     uint16_t *y_ddr,
                     uint32_t R_tot, uint32_t K, uint32_t M, uint32_t O,
                     uint32_t scale_f32_bits, uint32_t flags,
                     struct oxn_gemm_stats *st) {
    const uint64_t t_begin = hc_cycles();
    memset(st, 0, sizeof(*st));

    if (!R_tot || R_tot > 2048u || !K || (K % 32u) || K > 16384u ||
        !M || (M % 32u) || M > OXN_HC_MAX_M || !O || (O % 32u) || O > 65536u ||
        (flags & ~OXN_HC_F_KNOWN) != 0u) {
        return OXN_GEMM_EDIM;
    }
    const int pre_gated = (flags & OXN_HC_F_PRE_GATED) != 0u;
    const int swiglu    = (flags & OXN_HC_F_SWIGLU) != 0u;
    const int out_act   = (flags & OXN_HC_F_OUT_ACT) != 0u;
    if (pre_gated && swiglu) return OXN_GEMM_EDIM;
    if (pre_gated && (K != O || (O % 128u) != 0u)) return OXN_GEMM_EDIM;
    if ((((uintptr_t)x_ddr) | ((uintptr_t)wd_ddr) | ((uintptr_t)wu_ddr) | ((uintptr_t)y_ddr)) & 127u) {
        return OXN_GEMM_EALIGN;
    }

    const uint32_t nkt    = K / 32u;
    const uint32_t nmt    = M / 32u;
    const uint32_t lo_nmt = swiglu ? (2u * nmt) : nmt;
    const uint32_t not_   = O / 32u;
    const uint32_t nd     = not_ / 4u;
    const uint32_t y_not  = pre_gated ? nd : not_;
    const uint32_t tk_dn  = nkt * OXN_TB;
    const uint32_t sk_dn  = nkt * OXN_W8_TILE_BYTES;
    const uint32_t tk_up  = nmt * OXN_TB;
    const uint32_t sk_up  = nmt * OXN_W8_TILE_BYTES;
    /* When out_act emits R 1-D row DMAs (stride > 65535), cap R <= 20 so the 64-entry DMA ring never fills. */
    const uint32_t r_dma_cap = (out_act && (y_not * OXN_TB > 65535u)) ? 20u : R_tot;

    /* Choose (C_dn, R_cap, C_up/C_d) minimizing row slices while fitting both VTCM overlays. */
    uint32_t best_slices = 0xffffffffu;
    uint32_t best_C_dn = 0u, best_R = 0u;
    static const uint32_t cdn_cands[3] = { 4u, 2u, 1u };
    for (int i = 0; i < 3; i++) {
        const uint32_t c_dn = cdn_cands[i] < lo_nmt ? cdn_cands[i] : lo_nmt;
        const uint64_t w1 = 2ull * ((uint64_t)hc_au2048(c_dn * sk_dn) + (uint64_t)hc_au2048(c_dn * tk_dn));
        if (2048ull + w1 >= vtcm_bytes) continue;
        const uint64_t per_r = (uint64_t)tk_dn + (uint64_t)lo_nmt * OXN_TB;
        uint32_t r_max = (uint32_t)((vtcm_bytes - 2048ull - w1) / per_r);
        if (r_max > r_dma_cap) r_max = r_dma_cap;
        while (r_max >= 1u) {
            const uint32_t lo_sz = hc_au2048(r_max * lo_nmt * OXN_TB);
            const uint32_t a_sz  = pre_gated ? hc_au2048(r_max * tk_dn) : 0u;
            const uint32_t fix   = 2048u + lo_sz + a_sz;
            const uint32_t avail3 = (fix < vtcm_bytes) ? (vtcm_bytes - fix) : 0u;
            const uint32_t ok3 = pre_gated ? hc_pick_c_d(avail3, r_max, nmt, nd)
                                           : hc_pick_c_up(avail3, r_max, nmt, not_);
            if (ok3 >= 1u) break;
            r_max--;
        }
        if (r_max < 1u) continue;
        const uint32_t n_slices = (R_tot + r_max - 1u) / r_max;
        if (n_slices < best_slices || (n_slices == best_slices && c_dn > best_C_dn)) {
            best_slices = n_slices;
            best_C_dn   = c_dn;
            best_R      = (R_tot + n_slices - 1u) / n_slices;
        }
    }
    if (best_R < 1u || best_C_dn < 1u) return OXN_GEMM_EVTCM;

    const uint32_t R_cap  = best_R;
    const uint32_t C_dn   = best_C_dn;
    const uint32_t lo_sz  = hc_au2048(R_cap * lo_nmt * OXN_TB);
    const uint32_t a_sz   = hc_au2048(R_cap * tk_dn);
    const uint32_t fix_sz = 2048u + lo_sz + (pre_gated ? a_sz : 0u);
    if (fix_sz >= vtcm_bytes) return OXN_GEMM_EVTCM;
    const uint32_t avail3 = vtcm_bytes - fix_sz;
    const uint32_t C_d    = pre_gated ? hc_pick_c_d(avail3, R_cap, nmt, nd) : 0u;
    const uint32_t C_up   = pre_gated ? (4u * C_d) : hc_pick_c_up(avail3, R_cap, nmt, not_);
    if (C_up < 1u) return OXN_GEMM_EVTCM;

    /* Double-buffer abuf[2] in the fixed prefix whenever multi-slice and VTCM permits
     * (matching oxn_moe_ffn.c:462), so next slice's activation UDMA overlaps Stage 2 + Stage 3! */
    const uint32_t ov1_w_sz = 2u * (hc_au2048(C_dn * sk_dn) + hc_au2048(C_dn * tk_dn));
    const uint32_t ov3_sz   = 2u * (hc_au2048(C_up * sk_up)
                                  + hc_au2048(C_up * tk_up)
                                  + hc_au2048(R_cap * C_up * OXN_TB)
                                  + (pre_gated ? hc_au2048(R_cap * C_d * OXN_TB) : 0u));
    const uint32_t fix_dbl  = 2048u + lo_sz + 2u * a_sz;
    const int dbl_abuf = (R_tot > R_cap &&
                          fix_dbl + (ov1_w_sz > ov3_sz ? ov1_w_sz : ov3_sz) <= vtcm_bytes) ? 1 : 0;

    /* Fixed VTCM prefix (live across all 3 stages): scales + lo_buf (+ abuf[0..1] when dbl_abuf, or abuf[0] when pre_gated) */
    uint8_t  *p       = vtcm;
    uint16_t *scales  = (uint16_t *)p; p += 2048u;
    uint16_t *lo_buf  = (uint16_t *)p; p += lo_sz;
    uint16_t *abuf[2] = { NULL, NULL };
    if (dbl_abuf) {
        abuf[0] = (uint16_t *)p; p += a_sz;
        abuf[1] = (uint16_t *)p; p += a_sz;
    } else if (pre_gated) {
        abuf[0] = (uint16_t *)p; p += a_sz;
        abuf[1] = abuf[0];
    }
    uint8_t *ov_base  = p;

    /* Overlay 1 (Stage 1): [abuf[0] if !pre_gated && !dbl_abuf] + sbuf_dn[2] + wbuf_dn[2] */
    uint8_t *p1 = ov_base;
    if (!dbl_abuf && !pre_gated) {
        abuf[0] = (uint16_t *)p1; p1 += a_sz;
        abuf[1] = abuf[0];
    }
    uint8_t  *sbuf_dn[2];
    sbuf_dn[0]          = p1;             p1 += hc_au2048(C_dn * sk_dn);
    sbuf_dn[1]          = p1;             p1 += hc_au2048(C_dn * sk_dn);
    uint16_t *wbuf_dn[2];
    wbuf_dn[0]          = (uint16_t *)p1; p1 += hc_au2048(C_dn * tk_dn);
    wbuf_dn[1]          = (uint16_t *)p1; p1 += hc_au2048(C_dn * tk_dn);

    /* Overlay 3 (Stage 3): sbuf_up[2] + wbuf_up[2] + obuf/gbuf[2] [+ mbuf[2] when pre_gated] */
    uint8_t *p3 = ov_base;
    uint8_t  *sbuf_up[2];
    sbuf_up[0]          = p3;             p3 += hc_au2048(C_up * sk_up);
    sbuf_up[1]          = p3;             p3 += hc_au2048(C_up * sk_up);
    uint16_t *wbuf_up[2];
    wbuf_up[0]          = (uint16_t *)p3; p3 += hc_au2048(C_up * tk_up);
    wbuf_up[1]          = (uint16_t *)p3; p3 += hc_au2048(C_up * tk_up);
    uint16_t *obuf[2];
    obuf[0]             = (uint16_t *)p3; p3 += hc_au2048(R_cap * C_up * OXN_TB);
    obuf[1]             = (uint16_t *)p3; p3 += hc_au2048(R_cap * C_up * OXN_TB);
    uint16_t *mbuf[2]   = { NULL, NULL };
    if (pre_gated) {
        mbuf[0]         = (uint16_t *)p3; p3 += hc_au2048(R_cap * C_d * OXN_TB);
        mbuf[1]         = (uint16_t *)p3; p3 += hc_au2048(R_cap * C_d * OXN_TB);
    }

    const uint32_t used1 = (uint32_t)(p1 - vtcm);
    const uint32_t used3 = (uint32_t)(p3 - vtcm);
    st->vtcm_used = used1 > used3 ? used1 : used3;
    if (st->vtcm_used > vtcm_bytes) return OXN_GEMM_EVTCM;

    /* Populate HMX column scales (fp16 1/64 matching 64x W8 HVX boost, bias 0.0) once */
    {
        volatile uint32_t *s32 = (volatile uint32_t *)scales;
        for (int i = 0; i < 32; i++) s32[i] = OXN_HMX_W_INV_SCALE;
        for (int i = 32; i < 64; i++) s32[i] = 0;
        asm volatile("syncht" ::: "memory");
    }

    int use_pool = 0;
    if (pool && pool->n_workers > 0) {
        if (oxn_hvx_pool_enter(pool) > 0) use_pool = 1;
    }
    int t0_hvx = oxn_hvx_t0_lock(pool);
    if (!use_pool && !t0_hvx) return OXN_GEMM_EVTCM;
    const uint32_t pool_nw  = use_pool ? pool->active_workers : 0u;
    const uint32_t total_nw = pool_nw + (t0_hvx ? 1u : 0u);

    uint32_t pushed = 0, popped = 0;
    uint32_t cur_a       = 0u;
    uint32_t cur_act_seq = 0u;
    int      has_cur_act = 0;
    int rc = 0;

    for (uint32_t r0 = 0; r0 < R_tot && !rc; r0 += R_cap) {
        const uint32_t R       = (R_tot - r0) < R_cap ? (R_tot - r0) : R_cap;
        const uint8_t *x_ptr   = (const uint8_t *)x_ddr + (size_t)r0 * tk_dn;
        const uint32_t x_bytes = R * tk_dn;

        if (!has_cur_act) {
            if (!dma_queue_push(dq, dma_make_data(abuf[cur_a], x_ptr), x_bytes, x_bytes, x_bytes, 1)) {
                rc = OXN_GEMM_EDMA;
                break;
            }
            cur_act_seq = pushed++;
            has_cur_act = 1;
        }

        /* Stage 1: abuf[cur_a] [R, K] x wd_ddr [lo_nmt, K]^T -> lo_buf in VTCM */
        rc = hc_run_w8_proj(dq, &pushed, &popped, pool, use_pool, t0_hvx, scales, abuf[cur_a],
                            wd_ddr, nkt, lo_nmt, R, R_tot, r0, C_dn,
                            sbuf_dn, wbuf_dn, lo_buf, swiglu ? nmt : 0u, NULL, NULL, 0,
                            cur_act_seq, has_cur_act, 0u, NULL, st);
        if (rc) break;
        if (popped < pushed) st->wait_pcycles += hc_wait(dq, &popped, pushed - 1u);

        /* Overlap Stage 3 wu_ddr[0..1] UDMA prefetch (and next slice abuf[cur_a^1] when dbl_abuf!)
         * with Stage 2 HVX activation + Stage 3 HMX/HVX! */
        uint32_t next_act_seq = 0u;
        int      has_next_act = 0;
        if (dbl_abuf && (r0 + R < R_tot)) {
            const uint32_t nR       = (R_tot - (r0 + R)) < R_cap ? (R_tot - (r0 + R)) : R_cap;
            const uint8_t *nx_ptr   = (const uint8_t *)x_ddr + (size_t)(r0 + R) * tk_dn;
            const uint32_t nx_bytes = nR * tk_dn;
            if (!dma_queue_push(dq, dma_make_data(abuf[cur_a ^ 1u], nx_ptr),
                                nx_bytes, nx_bytes, nx_bytes, 1)) {
                rc = OXN_GEMM_EDMA;
                break;
            }
            next_act_seq = pushed++;
            has_next_act = 1;
        }

        uint32_t up_pre_cnt = 0u;
        uint32_t up_pre_seq[2] = { 0u, 0u };
        if (pre_gated) {
            const uint32_t n_steps_up = (nd + C_d - 1u) / C_d;
            const uint32_t Cd0 = nd < C_d ? nd : C_d;
            rc = hc_push_wu_streams(dq, &pushed, sbuf_up[0], wu_ddr, nd, 0u, Cd0, sk_up);
            if (rc) break;
            up_pre_seq[0] = pushed - 1u;
            up_pre_cnt = 1u;
            if (n_steps_up > 1u) {
                const uint32_t Cd1 = (nd - C_d) < C_d ? (nd - C_d) : C_d;
                rc = hc_push_wu_streams(dq, &pushed, sbuf_up[1], wu_ddr, nd, C_d, Cd1, sk_up);
                if (rc) break;
                up_pre_seq[1] = pushed - 1u;
                up_pre_cnt = 2u;
            }
        } else {
            const uint32_t C_u = not_ < C_up ? not_ : C_up;
            const uint32_t n_steps_up = (not_ + C_u - 1u) / C_u;
            const uint32_t Cb0 = not_ < C_u ? not_ : C_u;
            if (!dma_queue_push(dq, dma_make_data(sbuf_up[0], wu_ddr),
                                Cb0 * sk_up, Cb0 * sk_up, Cb0 * sk_up, 1)) {
                rc = OXN_GEMM_EDMA;
                break;
            }
            up_pre_seq[0] = pushed++;
            up_pre_cnt = 1u;
            if (n_steps_up > 1u) {
                const uint32_t Cb1 = (not_ - C_u) < C_u ? (not_ - C_u) : C_u;
                if (!dma_queue_push(dq, dma_make_data(sbuf_up[1], wu_ddr + (size_t)C_u * sk_up),
                                    Cb1 * sk_up, Cb1 * sk_up, Cb1 * sk_up, 1)) {
                    rc = OXN_GEMM_EDMA;
                    break;
                }
                up_pre_seq[1] = pushed++;
                up_pre_cnt = 2u;
            }
        }

        /* Stage 2: In-VTCM 4-thread HVX activation:
         *   swiglu:    lo_buf[0..R*nmt] = SiLU(lo_buf[0..R*nmt]) * lo_buf[R*nmt..2*R*nmt]
         *   otherwise: lo_buf[0..R*nmt] = SiLU(scale * lo_buf[0..R*nmt]) */
        {
            const uint64_t s0 = hc_cycles();
            struct hc_silu_job sj = {
                lo_buf,
                swiglu ? (lo_buf + (size_t)R * nmt * OXN_TILE_ELMS) : NULL,
                R * nmt * 16u,
                scale_f32_bits,
                total_nw ? total_nw : 1u,
            };
            if (use_pool) {
                oxn_hvx_pool_submit(pool, hc_silu_worker, &sj);
                if (t0_hvx) {
                    hc_silu_worker(&sj, pool_nw, sj.total_nw);
                    asm volatile("syncht" ::: "memory");
                }
                oxn_hvx_pool_wait(pool);
            } else {
                hc_silu_worker(&sj, 0, 1);
                asm volatile("syncht" ::: "memory");
            }
            st->deq_pcycles += hc_cycles() - s0;
        }

        /* Stage 3 */
        if (pre_gated) {
            rc = hc_run_w8_pregated_stage3(dq, &pushed, &popped, pool, use_pool, t0_hvx, scales,
                                           lo_buf, abuf[cur_a], wu_ddr, nkt, nmt, nd,
                                           R, R_tot, r0, C_d,
                                           sbuf_up, wbuf_up, obuf, mbuf, (uint8_t *)y_ddr, out_act,
                                           up_pre_cnt, up_pre_seq, st);
        } else {
            rc = hc_run_w8_proj(dq, &pushed, &popped, pool, use_pool, t0_hvx, scales, lo_buf,
                                wu_ddr, nmt, not_, R, R_tot, r0, C_up,
                                sbuf_up, wbuf_up, NULL, 0u, obuf, (uint8_t *)y_ddr, out_act,
                                0u, 0, up_pre_cnt, up_pre_seq, st);
        }
        if (rc) break;

        /* Drain Stage 3 DDR write-backs before the next slice reuses overlay VTCM */
        if (popped < pushed) st->wait_pcycles += hc_wait(dq, &popped, pushed - 1u);

        if (has_next_act) {
            cur_a ^= 1u;
            cur_act_seq = next_act_seq;
            has_cur_act = 1;
        } else {
            has_cur_act = 0;
        }
    }

    if (popped < pushed) st->wait_pcycles += hc_wait(dq, &popped, pushed - 1u);
    if (t0_hvx) oxn_hvx_t0_unlock(pool);
    if (use_pool) oxn_hvx_pool_leave(pool);

    st->rblk    = R_cap;
    st->cblk    = C_up;
    st->pcycles = hc_cycles() - t_begin;
    return rc;
}
