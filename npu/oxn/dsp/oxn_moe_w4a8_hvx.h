/* SPDX-License-Identifier: MIT
 * Wave 12 Coarse-Scale W4A8 INT8xINT8 HMX MoE HVX kernels (OXN_MOE_W_W4A8 = 7).
 *
 * Weight layout (per 32-row strip across K columns, K multiple of 64):
 *   - bytes [0 .. 16*K - 1]     : (K/32) packed 4-bit weight croutons of 512 B each
 *                                 4 HVX vectors P[0..3] per 32x32 tile -> 8 HMX weight.b vectors W[0..7]
 *                                 P[i][b] = ((W[2i][b] + 8) & 0x0f) | (((W[2i+1][b] + 8) & 0x0f) << 4)
 *   - bytes [16*K .. 16*K+127]  : float   scales_f32[32] (per-row coarse scale)
 *   - bytes [16*K+128 .. +255]  : int32_t bias_i32[32]   (-128 * sum_{k=0}^{K-1} q_w[n, k])
 *
 * Zero scalar VTCM accesses on T0: HVX unpack builds ready-to-use 2-pass HMX bias tables
 * (b0, b1 = 512 B/col) and copies wt_sc directly via 1-cycle HVX vmem!
 * Every HVX kernel below is marked noinline -> 0 HVX instructions on T0, 0 HVX stack spills.
 */
#ifndef OXN_MOE_W4A8_HVX_H
#define OXN_MOE_W4A8_HVX_H

#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "hvx-base.h"
#include "oxn_hmx_w8a8.h"
#include "oxn_moe_hvx.h"
#include "../common/oxn_tiles.h"
#include "../common/oxn_moe_check.h"

/* 2-pass shifted 16-bit HMX readout shift for 4-bit weights (q_w in [-7..7], q_a in [-127..127]):
 *   K <= 640  -> shift=2 (range +-131,072, ~69 sigma)
 *   K <= 2560 -> shift=3 (range +-262,144, ~69 sigma)
 *   K <= 4096 -> shift=4 (range +-524,288, ~108 sigma) */
static inline uint32_t w4a8_shift_for_k(uint32_t K) {
    if (K <= 640u)  return 2u;
    if (K <= 2560u) return 3u;
    return 4u;
}

/* =========================================================================
 * 1. Ultra-fast HVX W4 -> int8 HMX weight.b crouton unpack + prebuilt 2-pass
 *    HMX bias tables (b0, b1 = 512 B/col) + wt_sc copy (all 1-cycle vmem!).
 * ========================================================================= */
static __attribute__((noinline)) void moe_w4a8_unpack_col_hvx(
        int8_t * restrict dst_wt,
        float * restrict dst_sc,
        uint32_t * restrict dst_bias2,
        const uint8_t * restrict src_strip,
        uint32_t nkt,
        uint32_t shift) {
    const HVX_Vector mask0f = Q6_Vb_vsplat_R(0x0f);
    const HVX_Vector v8     = Q6_Vb_vsplat_R(8);
    const HVX_Vector *pin   = (const HVX_Vector *)src_strip;
    HVX_Vector       *pout  = (HVX_Vector *)dst_wt;
    const uint32_t n_vec    = nkt * 4u; /* nkt is even -> n_vec multiple of 8 */
    #pragma clang loop unroll(disable)
    for (uint32_t i = 0; i < n_vec; i += 2u) {
        const HVX_Vector p0 = pin[i + 0u];
        const HVX_Vector p1 = pin[i + 1u];
        pout[2u * i + 0u]   = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(p0, mask0f), v8);
        pout[2u * i + 1u]   = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(p0, 4), v8);
        pout[2u * i + 2u]   = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(p1, mask0f), v8);
        pout[2u * i + 3u]   = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(p1, 4), v8);
    }
    /* Copy wt_sc[32] (128 B) and build ready-to-use 256B b0 & b1 HMX bias tables (512 B) */
    const uint32_t sc0     = (uint32_t)(9 - (int32_t)shift + 15) << 10;
    const uint32_t sc1     = (uint32_t)(1 - (int32_t)shift + 15) << 10;
    const HVX_Vector v_sc  = pin[n_vec + 0u];
    const HVX_Vector v_bi  = pin[n_vec + 1u];
    hvx_vmem(dst_sc)       = v_sc;
    HVX_Vector *b2         = (HVX_Vector *)dst_bias2;
    b2[0] = Q6_V_vsplat_R((int32_t)sc0); /* b0.lo */
    b2[1] = v_bi;                         /* b0.hi */
    b2[2] = Q6_V_vsplat_R((int32_t)sc1); /* b1.lo */
    b2[3] = v_bi;                         /* b1.hi */
}

/* =========================================================================
 * 2. Scalar helpers for FP16 per-row activation quantization (no stack arrays)
 * ========================================================================= */
static inline float w4a8_hmax_abs_f16_to_f32(HVX_Vector v_abs_h) {
    v_abs_h = Q6_Vuh_vmax_VuhVuh(v_abs_h, Q6_V_vror_VR(v_abs_h, 64));
    v_abs_h = Q6_Vuh_vmax_VuhVuh(v_abs_h, Q6_V_vror_VR(v_abs_h, 32));
    v_abs_h = Q6_Vuh_vmax_VuhVuh(v_abs_h, Q6_V_vror_VR(v_abs_h, 16));
    v_abs_h = Q6_Vuh_vmax_VuhVuh(v_abs_h, Q6_V_vror_VR(v_abs_h, 8));
    v_abs_h = Q6_Vuh_vmax_VuhVuh(v_abs_h, Q6_V_vror_VR(v_abs_h, 4));
    v_abs_h = Q6_Vuh_vmax_VuhVuh(v_abs_h, Q6_V_vror_VR(v_abs_h, 2));
    const HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(v_abs_h, Q6_Vh_vsplat_R(0x3C00));
    return hvx_vec_get_f32(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p)));
}

/* Truncating positive float32 -> IEEE FP16 (always rounds DOWN so |x * ih| <= 126.9f). */
static inline uint16_t w4a8_f32_to_f16_pos_floor(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    int32_t exp = (int32_t)((u >> 23) & 0xffu) - 127 + 15;
    uint32_t man = (u >> 13) & 0x3ffu;
    if (exp <= 0) return 0u;
    if (exp >= 31) return 0x7bffu;
    return (uint16_t)(((uint32_t)exp << 10) | man);
}

/* Fast IEEE-754 reciprocal for positive normal floats (~6 cycles, 0 libcalls, <1 ULP). */
static inline float w4a8_fast_rcp(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    u = 0x7ef127eau - u;
    float y;
    memcpy(&y, &u, sizeof(y));
    y = y * (2.0f - x * y);
    y = y * (2.0f - x * y);
    y = y * (2.0f - x * y);
    return y;
}

static inline uint16_t w4a8_calc_row_scale(float amax, float *out_sc) {
    if (amax > 1e-30f) {
        float inv_s = 126.8f * w4a8_fast_rcp(amax);
        if (inv_s > 65000.0f) inv_s = 65000.0f;
        const uint16_t ih = w4a8_f32_to_f16_pos_floor(inv_s);
        const float ih_f  = oxn_h2f(ih);
        if (ih_f > 0.0f) {
            *out_sc = w4a8_fast_rcp(ih_f);
            return ih;
        }
    }
    *out_sc = 0.0f;
    return 0u;
}

/* Store 4 float32 scales to 16B-aligned VTCM address using 2x 64-bit stores (half VTCM traffic). */
static inline void w4a8_store_sc4(float * restrict dst, float s0, float s1, float s2, float s3) {
    uint32_t u0, u1, u2, u3;
    memcpy(&u0, &s0, 4); memcpy(&u1, &s1, 4);
    memcpy(&u2, &s2, 4); memcpy(&u3, &s3, 4);
    uint64_t *d = (uint64_t *)dst;
    d[0] = (uint64_t)u0 | ((uint64_t)u1 << 32);
    d[1] = (uint64_t)u2 | ((uint64_t)u3 << 32);
}

/* =========================================================================
 * 3. Zero-scratch 2-pass 64-wide FP16 -> activation.ub quantization workers
 * ========================================================================= */
struct moe_w4a8_quant_job {
    uint8_t        *act_ub;
    float          *act_sc;
    const uint16_t *src;
    const uint16_t *tok_idx;
    uint32_t        R;
    uint32_t        R64;
    uint32_t        K;
    uint32_t        nkt;
    uint32_t        quant_limit;
    atomic_uint     next_quad;
};

static __attribute__((noinline)) void moe_w4a8_quant_tiles_quad(
        uint8_t * restrict dst_cr,
        float * restrict sc4,
        const uint16_t * restrict tbase,
        uint32_t g, uint32_t p0, uint32_t nb64) {
    const HVX_Vector v_abs16 = Q6_Vh_vsplat_R(0x7FFF);
    HVX_Vector vm0 = Q6_V_vzero();
    HVX_Vector vm1 = Q6_V_vzero();
    HVX_Vector vm2 = Q6_V_vzero();
    HVX_Vector vm3 = Q6_V_vzero();

    #pragma clang loop unroll(disable)
    for (uint32_t b = 0; b < nb64; ++b) {
        const uint16_t *t0 = tbase + (size_t)(2u * b) * OXN_TILE_ELMS;
        const uint16_t *t1 = t0 + OXN_TILE_ELMS;
        const HVX_VectorPair d01 = Q6_W_vdeal_VVR(hvx_vmem(t1 + (size_t)p0 * 64u),
                                                  hvx_vmem(t0 + (size_t)p0 * 64u), -2);
        const HVX_VectorPair d23 = Q6_W_vdeal_VVR(hvx_vmem(t1 + (size_t)(p0 + 1u) * 64u),
                                                  hvx_vmem(t0 + (size_t)(p0 + 1u) * 64u), -2);
        vm0 = Q6_Vuh_vmax_VuhVuh(vm0, Q6_V_vand_VV(Q6_V_lo_W(d01), v_abs16));
        vm1 = Q6_Vuh_vmax_VuhVuh(vm1, Q6_V_vand_VV(Q6_V_hi_W(d01), v_abs16));
        vm2 = Q6_Vuh_vmax_VuhVuh(vm2, Q6_V_vand_VV(Q6_V_lo_W(d23), v_abs16));
        vm3 = Q6_Vuh_vmax_VuhVuh(vm3, Q6_V_vand_VV(Q6_V_hi_W(d23), v_abs16));
    }

    float f0, f1, f2, f3;
    const uint16_t ih0 = w4a8_calc_row_scale(w4a8_hmax_abs_f16_to_f32(vm0), &f0);
    const uint16_t ih1 = w4a8_calc_row_scale(w4a8_hmax_abs_f16_to_f32(vm1), &f1);
    const uint16_t ih2 = w4a8_calc_row_scale(w4a8_hmax_abs_f16_to_f32(vm2), &f2);
    const uint16_t ih3 = w4a8_calc_row_scale(w4a8_hmax_abs_f16_to_f32(vm3), &f3);
    w4a8_store_sc4(sc4, f0, f1, f2, f3);

    const HVX_Vector v_128_5_h = Q6_Vh_vsplat_R(0x5804);
    const HVX_Vector s0 = Q6_Vh_vsplat_R(ih0);
    const HVX_Vector s1 = Q6_Vh_vsplat_R(ih1);
    const HVX_Vector s2 = Q6_Vh_vsplat_R(ih2);
    const HVX_Vector s3 = Q6_Vh_vsplat_R(ih3);

    #pragma clang loop unroll(disable)
    for (uint32_t b = 0; b < nb64; ++b) {
        const uint16_t *t0 = tbase + (size_t)(2u * b) * OXN_TILE_ELMS;
        const uint16_t *t1 = t0 + OXN_TILE_ELMS;
        const HVX_VectorPair d01 = Q6_W_vdeal_VVR(hvx_vmem(t1 + (size_t)p0 * 64u),
                                                  hvx_vmem(t0 + (size_t)p0 * 64u), -2);
        const HVX_VectorPair d23 = Q6_W_vdeal_VVR(hvx_vmem(t1 + (size_t)(p0 + 1u) * 64u),
                                                  hvx_vmem(t0 + (size_t)(p0 + 1u) * 64u), -2);
        const HVX_Vector q0 = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(d01), s0), v_128_5_h)));
        const HVX_Vector q1 = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(d01), s1), v_128_5_h)));
        const HVX_Vector q2 = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(d23), s2), v_128_5_h)));
        const HVX_Vector q3 = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(d23), s3), v_128_5_h)));
        const HVX_Vector b01 = Q6_V_vor_VV(q0, Q6_Vh_vasl_VhR(q1, 8));
        const HVX_Vector b23 = Q6_V_vor_VV(q2, Q6_Vh_vasl_VhR(q3, 8));
        const HVX_VectorPair pk = Q6_W_vshuff_VVR(b23, b01, -2);
        ((HVX_Vector *)(dst_cr + (size_t)(2u * b + 0u) * OXN_W8A8_ACT_BYTES))[g] = Q6_V_lo_W(pk);
        ((HVX_Vector *)(dst_cr + (size_t)(2u * b + 1u) * OXN_W8A8_ACT_BYTES))[g] = Q6_V_hi_W(pk);
    }
}

static __attribute__((noinline)) void moe_w4a8_quant_rowmajor_quad(
        uint8_t * restrict dst_cr,
        float * restrict sc4,
        const uint16_t * restrict src_rows,
        const uint16_t * restrict tok_idx,
        uint32_t m0, uint32_t g, uint32_t K, uint32_t nb64) {
    /* Single 64-bit load for 4x u16 tok_idx (1 VTCM read instead of 4!) */
    const uint64_t idx4 = *(const uint64_t *)(tok_idx + m0);
    const int p0 = ((uint16_t)(idx4 >>  0) == OXN_MOE_GATHER_PAD);
    const int p1 = ((uint16_t)(idx4 >> 16) == OXN_MOE_GATHER_PAD);
    const int p2 = ((uint16_t)(idx4 >> 32) == OXN_MOE_GATHER_PAD);
    const int p3 = ((uint16_t)(idx4 >> 48) == OXN_MOE_GATHER_PAD);

    if (p0 && p1 && p2 && p3) {
        w4a8_store_sc4(sc4, 0.0f, 0.0f, 0.0f, 0.0f);
        const HVX_Vector v128 = Q6_Vb_vsplat_R(128);
        const uint32_t nkt = nb64 * 2u;
        for (uint32_t kt = 0; kt < nkt; ++kt) {
            ((HVX_Vector *)(dst_cr + (size_t)kt * OXN_W8A8_ACT_BYTES))[g] = v128;
        }
        return;
    }

    const HVX_Vector *r0 = (const HVX_Vector *)(src_rows + (size_t)(m0 + 0u) * K);
    const HVX_Vector *r1 = (const HVX_Vector *)(src_rows + (size_t)(m0 + 1u) * K);
    const HVX_Vector *r2 = (const HVX_Vector *)(src_rows + (size_t)(m0 + 2u) * K);
    const HVX_Vector *r3 = (const HVX_Vector *)(src_rows + (size_t)(m0 + 3u) * K);
    const HVX_Vector v_abs16 = Q6_Vh_vsplat_R(0x7FFF);
    const HVX_Vector vzero   = Q6_V_vzero();

    uint16_t ih0 = 0u, ih1 = 0u, ih2 = 0u, ih3 = 0u;
    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    if (!p0) {
        HVX_Vector vm = vzero;
        for (uint32_t b = 0; b < nb64; ++b) vm = Q6_Vuh_vmax_VuhVuh(vm, Q6_V_vand_VV(r0[b], v_abs16));
        ih0 = w4a8_calc_row_scale(w4a8_hmax_abs_f16_to_f32(vm), &f0);
    }
    if (!p1) {
        HVX_Vector vm = vzero;
        for (uint32_t b = 0; b < nb64; ++b) vm = Q6_Vuh_vmax_VuhVuh(vm, Q6_V_vand_VV(r1[b], v_abs16));
        ih1 = w4a8_calc_row_scale(w4a8_hmax_abs_f16_to_f32(vm), &f1);
    }
    if (!p2) {
        HVX_Vector vm = vzero;
        for (uint32_t b = 0; b < nb64; ++b) vm = Q6_Vuh_vmax_VuhVuh(vm, Q6_V_vand_VV(r2[b], v_abs16));
        ih2 = w4a8_calc_row_scale(w4a8_hmax_abs_f16_to_f32(vm), &f2);
    }
    if (!p3) {
        HVX_Vector vm = vzero;
        for (uint32_t b = 0; b < nb64; ++b) vm = Q6_Vuh_vmax_VuhVuh(vm, Q6_V_vand_VV(r3[b], v_abs16));
        ih3 = w4a8_calc_row_scale(w4a8_hmax_abs_f16_to_f32(vm), &f3);
    }
    w4a8_store_sc4(sc4, f0, f1, f2, f3);

    const HVX_Vector v_128_5_h = Q6_Vh_vsplat_R(0x5804);
    const HVX_Vector s0 = Q6_Vh_vsplat_R(ih0);
    const HVX_Vector s1 = Q6_Vh_vsplat_R(ih1);
    const HVX_Vector s2 = Q6_Vh_vsplat_R(ih2);
    const HVX_Vector s3 = Q6_Vh_vsplat_R(ih3);

    #pragma clang loop unroll(disable)
    for (uint32_t b = 0; b < nb64; ++b) {
        const HVX_Vector x0 = p0 ? vzero : r0[b];
        const HVX_Vector x1 = p1 ? vzero : r1[b];
        const HVX_Vector x2 = p2 ? vzero : r2[b];
        const HVX_Vector x3 = p3 ? vzero : r3[b];
        const HVX_Vector q0 = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(x0, s0), v_128_5_h)));
        const HVX_Vector q1 = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(x1, s1), v_128_5_h)));
        const HVX_Vector q2 = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(x2, s2), v_128_5_h)));
        const HVX_Vector q3 = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(x3, s3), v_128_5_h)));
        const HVX_Vector b01 = Q6_V_vor_VV(q0, Q6_Vh_vasl_VhR(q1, 8));
        const HVX_Vector b23 = Q6_V_vor_VV(q2, Q6_Vh_vasl_VhR(q3, 8));
        const HVX_VectorPair pk = Q6_W_vshuff_VVR(b23, b01, -2);
        ((HVX_Vector *)(dst_cr + (size_t)(2u * b + 0u) * OXN_W8A8_ACT_BYTES))[g] = Q6_V_lo_W(pk);
        ((HVX_Vector *)(dst_cr + (size_t)(2u * b + 1u) * OXN_W8A8_ACT_BYTES))[g] = Q6_V_hi_W(pk);
    }
}

static __attribute__((noinline)) void moe_w4a8_quant_pad_quad(
        uint8_t * restrict dst_cr, float * restrict sc4, uint32_t g, uint32_t nkt) {
    /* Rows >= R*32 are never read by combine (d1 == NULL on odd R) and INT8xINT8 HMX has
     * zero cross-row interaction or NaN/Inf, so only zeroing act_sc[m0..m0+3] is needed! */
    (void)dst_cr;
    (void)g;
    (void)nkt;
    w4a8_store_sc4(sc4, 0.0f, 0.0f, 0.0f, 0.0f);
}

static __attribute__((noinline)) void moe_w4a8_quant_work(struct moe_w4a8_quant_job *j) {
    const uint32_t limit     = j->quant_limit;
    const uint32_t real_rows = j->R * 32u;
    const uint32_t nkt       = j->nkt;
    const uint32_t nb64      = nkt >> 1;

    for (;;) {
        const uint32_t q = atomic_fetch_add_explicit(&j->next_quad, 1u, memory_order_relaxed);
        if (q >= limit) break;
        const uint32_t r64 = q >> 4;
        const uint32_t g   = q & 15u;
        const uint32_t m0  = r64 * 64u + g * 4u;
        uint8_t *dst_cr    = j->act_ub + (size_t)r64 * nkt * OXN_W8A8_ACT_BYTES;
        float   *sc4       = j->act_sc + m0;

        if (m0 >= real_rows) {
            moe_w4a8_quant_pad_quad(dst_cr, sc4, g, nkt);
            continue;
        }
        if (j->tok_idx) {
            moe_w4a8_quant_rowmajor_quad(dst_cr, sc4, j->src, j->tok_idx, m0, g, j->K, nb64);
        } else {
            const uint32_t r32 = m0 >> 5;
            const uint32_t p0  = (m0 & 31u) >> 1;
            const uint16_t *tbase = j->src + (size_t)r32 * nkt * OXN_TILE_ELMS;
            moe_w4a8_quant_tiles_quad(dst_cr, sc4, tbase, g, p0, nb64);
        }
    }
}

static __attribute__((noinline)) void moe_w4a8_quant_worker(void *arg, uint32_t tid, uint32_t nw) {
    (void)tid;
    (void)nw;
    moe_w4a8_quant_work((struct moe_w4a8_quant_job *)arg);
}

/* =========================================================================
 * 4. 2-pass shifted 16-bit HMX INT8 readout -> FP16 HMX tiles (12 ops/g!)
 *    Uses Q6_R_vextract_VR on v_as_hf -> ZERO stack spills, ZERO scalar VTCM!
 * ========================================================================= */
static inline void w4a8_2pass_4rows_fp16(HVX_Vector v0, HVX_Vector v1,
                                         HVX_Vector v_sw_dup_hf,
                                         HVX_Vector v_as_hf, uint32_t g,
                                         HVX_Vector *out_a, HVX_Vector *out_b) {
    const HVX_VectorPair p01 = Q6_W_vshuff_VVR(v1, v0, -1);
    const HVX_VectorPair d1  = Q6_W_vdeal_VVR(Q6_V_hi_W(p01), Q6_V_lo_W(p01), -2);
    const HVX_Vector vh02    = Q6_Vhf_equals_Vh(Q6_V_lo_W(d1));
    const HVX_Vector vh13    = Q6_Vhf_equals_Vh(Q6_V_hi_W(d1));
    const uint32_t w01       = (uint32_t)Q6_R_vextract_VR(v_as_hf, (int32_t)(8u * g));
    const uint32_t w23       = (uint32_t)Q6_R_vextract_VR(v_as_hf, (int32_t)(8u * g + 4u));
    const uint32_t pa02      = (w01 & 0xffffu) | (w23 << 16);
    const uint32_t pa13      = (w01 >> 16) | (w23 & 0xffff0000u);
    const HVX_Vector vs02    = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vh02, Q6_V_vsplat_R((int32_t)pa02)));
    const HVX_Vector vs13    = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vh13, Q6_V_vsplat_R((int32_t)pa13)));
    const HVX_VectorPair q02 = Q6_Wqf32_vmpy_VhfVhf(vs02, v_sw_dup_hf);
    const HVX_VectorPair q13 = Q6_Wqf32_vmpy_VhfVhf(vs13, v_sw_dup_hf);
    *out_a = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_V_lo_W(q13), Q6_V_lo_W(q02)));
    *out_b = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_V_hi_W(q13), Q6_V_hi_W(q02)));
}

static __attribute__((noinline)) void moe_w4a8_combine_2pass_tiles_hvx(
        uint16_t * restrict dst0_fp16,
        uint16_t * restrict dst1_fp16,
        const uint8_t * restrict out0,
        const uint8_t * restrict out1,
        const float * restrict act_scales_64,
        const float * restrict wt_scales_32,
        uint32_t shift) {
    const float pow2_s       = (float)(1u << shift);
    const HVX_Vector v_sw_qf = Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(wt_scales_32), hvx_vec_splat_f32(pow2_s));
    const HVX_Vector v_sw_hf = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(v_sw_qf, v_sw_qf));
    const HVX_Vector v_z     = Q6_V_vzero();
    const HVX_Vector a_lo    = Q6_Vqf32_vadd_VsfVsf(hvx_vmem(act_scales_64), v_z);
    const HVX_Vector a_hi    = Q6_Vqf32_vadd_VsfVsf(hvx_vmem(act_scales_64 + 32u), v_z);
    const HVX_Vector v_as_hf = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(a_hi, a_lo)));

    const HVX_Vector *p0 = (const HVX_Vector *)out0;
    const HVX_Vector *p1 = (const HVX_Vector *)out1;
    HVX_Vector *d0       = (HVX_Vector *)dst0_fp16;
    HVX_Vector *d1       = (HVX_Vector *)dst1_fp16;

    #pragma clang loop unroll(disable)
    for (uint32_t g = 0; g < 8u; ++g) {
        HVX_Vector oa, ob;
        w4a8_2pass_4rows_fp16(p0[g], p1[g], v_sw_hf, v_as_hf, g, &oa, &ob);
        d0[2u * g + 0u] = oa;
        d0[2u * g + 1u] = ob;
    }
    if (d1) {
        #pragma clang loop unroll(disable)
        for (uint32_t g = 8u; g < 16u; ++g) {
            HVX_Vector oa, ob;
            const uint32_t g2 = g - 8u;
            w4a8_2pass_4rows_fp16(p0[g], p1[g], v_sw_hf, v_as_hf, g, &oa, &ob);
            d1[2u * g2 + 0u] = oa;
            d1[2u * g2 + 1u] = ob;
        }
    }
}

static __attribute__((noinline)) void moe_w4a8_swiglu_2tiles_hvx(
        uint16_t * restrict g0, uint16_t * restrict g1,
        const uint16_t * restrict u0, const uint16_t * restrict u1) {
    oxn_moe_swiglu_vecs(g0, g0, u0, 16u);
    if (g1) {
        oxn_moe_swiglu_vecs(g1, g1, u1, 16u);
    }
}

/* =========================================================================
 * 5. Unified 1-barrier HVX pool job fusing:
 *      (a) 2-pass HMX combine (+ optional fused Q15 SwiGLU) — runs FIRST so
 *          T0 can launch async obuf DDR writeback immediately on comb_workers_done!
 *      (b) W4 -> int8 weight unpack + prebuilt HMX bias + wt_sc copy
 *      (c) Optional next-expert activation quantization
 * ========================================================================= */
struct moe_w4a8_pipe_job {
    /* Subtask A: W4 -> int8 unpack + prebuilt bias + wt_sc */
    int8_t        *unp_wbuf;
    float         *unp_wt_sc;
    uint32_t      *unp_wt_bias2;
    const uint8_t *unp_sbuf;
    uint32_t       unp_cols;
    uint32_t       unp_nkt;
    uint32_t       unp_strip;
    uint32_t       unp_shift;
    atomic_uint    next_unp;

    /* Subtask B: 2-pass combine (+ optional fused SwiGLU in-place into gbuf) */
    const uint8_t *comb_out0;
    const uint8_t *comb_out1;
    const float   *comb_act_sc;
    const float   *comb_wt_sc;
    uint16_t      *comb_dst;
    uint16_t      *swiglu_tmp;
    uint32_t       comb_R;
    uint32_t       comb_R64;
    uint32_t       comb_Cb;
    uint32_t       comb_dst_stride;
    uint32_t       comb_c0;
    uint32_t       comb_shift;
    atomic_uint    next_comb;
    atomic_uint    comb_workers_done;

    /* Subtask C: optional next-expert activation quant */
    struct moe_w4a8_quant_job *quant;
};

static __attribute__((noinline)) void moe_w4a8_pipe_work(struct moe_w4a8_pipe_job *j, uint32_t tid) {
    /* Run combine FIRST so obuf is ready for async DDR writeback before unpack/quant finish! */
    if (j->comb_Cb > 0u) {
        const uint32_t R64    = j->comb_R64;
        const uint32_t R      = j->comb_R;
        const uint32_t total  = j->comb_Cb * R64;
        const uint32_t stride = j->comb_dst_stride;
        const uint32_t c0     = j->comb_c0;
        const uint32_t shift  = j->comb_shift;
        const uint32_t slot   = tid & 7u;
        uint16_t *u_tmp0      = j->swiglu_tmp ? (j->swiglu_tmp + (size_t)slot * 2048u) : NULL;
        uint16_t *u_tmp1      = u_tmp0 ? (u_tmp0 + 1024u) : NULL;

        for (;;) {
            const uint32_t idx = atomic_fetch_add_explicit(&j->next_comb, 1u, memory_order_relaxed);
            if (idx >= total) break;
            const uint32_t c     = idx / R64;
            const uint32_t r64   = idx - c * R64;
            const uint32_t r32_0 = 2u * r64;
            const uint32_t r32_1 = r32_0 + 1u;

            const uint8_t *o0 = j->comb_out0 + (size_t)idx * OXN_W8A8_OUT_BYTES;
            const uint8_t *o1 = j->comb_out1 + (size_t)idx * OXN_W8A8_OUT_BYTES;
            const float   *as = j->comb_act_sc + (size_t)r64 * 64u;
            const float   *ws = j->comb_wt_sc  + (size_t)c * 32u;

            uint16_t *dst0 = j->comb_dst + ((size_t)r32_0 * stride + c0 + c) * OXN_TILE_ELMS;
            uint16_t *dst1 = (r32_1 < R)
                ? (j->comb_dst + ((size_t)r32_1 * stride + c0 + c) * OXN_TILE_ELMS)
                : NULL;

            if (u_tmp0) {
                moe_w4a8_combine_2pass_tiles_hvx(u_tmp0, dst1 ? u_tmp1 : NULL, o0, o1, as, ws, shift);
                moe_w4a8_swiglu_2tiles_hvx(dst0, dst1, u_tmp0, u_tmp1);
            } else {
                moe_w4a8_combine_2pass_tiles_hvx(dst0, dst1, o0, o1, as, ws, shift);
            }
        }
        asm volatile("syncht" ::: "memory");
        atomic_fetch_add_explicit(&j->comb_workers_done, 1u, memory_order_release);
    }

    if (j->unp_cols > 0u) {
        const uint32_t cols  = j->unp_cols;
        const uint32_t nkt   = j->unp_nkt;
        const uint32_t strip = j->unp_strip;
        const uint32_t shift = j->unp_shift;
        const size_t wt_col_b = (size_t)nkt * OXN_W8A8_WT_BYTES;
        for (;;) {
            const uint32_t c = atomic_fetch_add_explicit(&j->next_unp, 1u, memory_order_relaxed);
            if (c >= cols) break;
            moe_w4a8_unpack_col_hvx(j->unp_wbuf + (size_t)c * wt_col_b,
                                    j->unp_wt_sc + (size_t)c * 32u,
                                    j->unp_wt_bias2 + (size_t)c * 128u,
                                    j->unp_sbuf + (size_t)c * strip, nkt, shift);
        }
    }

    if (j->quant) {
        moe_w4a8_quant_work(j->quant);
    }
}

static __attribute__((noinline)) void moe_w4a8_pipe_worker(void *arg, uint32_t tid, uint32_t nw) {
    (void)nw;
    moe_w4a8_pipe_work((struct moe_w4a8_pipe_job *)arg, tid);
}

/* =========================================================================
 * 6. Wave 12B: Fused 1-barrier Up-tail combine + SwiGLU + mid_ub quant
 *    (+ optional Down[0] weight unpack), eliminating the double serial HVX
 *    barrier between Up and Down with ZERO HVX stack spills & ZERO swiglu_tmp!
 * ========================================================================= */
struct moe_w4a8_up_quant_job {
    /* Optional fused Down[0] weight unpack */
    int8_t        *unp_wbuf;
    float         *unp_wt_sc;
    uint32_t      *unp_wt_bias2;
    const uint8_t *unp_sbuf;
    uint32_t       unp_cols;
    uint32_t       unp_nkt;
    uint32_t       unp_strip;
    uint32_t       unp_shift;
    atomic_uint    next_unp;

    /* Deferred Up tail combine + SwiGLU (columns [tail_c0 .. tail_c0 + tail_Cb)) */
    const uint8_t *tail_out0;
    const uint8_t *tail_out1;
    const float   *tail_act_sc;
    const float   *tail_wt_sc;
    uint32_t       tail_c0;
    uint32_t       tail_Cb;
    uint32_t       tail_shift;

    /* Output mid_ub + mid_sc quantization across all nkt_ff columns */
    uint16_t      *gbuf;
    uint8_t       *mid_ub;
    float         *mid_sc;
    uint32_t       R;
    uint32_t       R64;
    uint32_t       nkt_ff;
    atomic_uint    next_quad;
};

static __attribute__((noinline)) void moe_w4a8_up_tail_swiglu_quad(
        uint16_t * restrict gbuf_row,
        const uint8_t * restrict out0,
        const uint8_t * restrict out1,
        const float * restrict act_scales_64,
        const float * restrict wt_scales_base,
        uint32_t r64, uint32_t R64, uint32_t g, uint32_t p0,
        uint32_t c0, uint32_t Cb, uint32_t shift) {
    const HVX_Vector v_z     = Q6_V_vzero();
    const HVX_Vector a_lo    = Q6_Vqf32_vadd_VsfVsf(hvx_vmem(act_scales_64), v_z);
    const HVX_Vector a_hi    = Q6_Vqf32_vadd_VsfVsf(hvx_vmem(act_scales_64 + 32u), v_z);
    const HVX_Vector v_as_hf = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(a_hi, a_lo)));
    const uint32_t w01       = (uint32_t)Q6_R_vextract_VR(v_as_hf, (int32_t)(8u * g));
    const uint32_t w23       = (uint32_t)Q6_R_vextract_VR(v_as_hf, (int32_t)(8u * g + 4u));
    const uint32_t pa02      = (w01 & 0xffffu) | (w23 << 16);
    const uint32_t pa13      = (w01 >> 16) | (w23 & 0xffff0000u);
    const float pow2_s       = (float)(1u << shift);

    #pragma clang loop unroll(disable)
    for (uint32_t c = 0; c < Cb; ++c) {
        const size_t idx         = (size_t)c * R64 + r64;
        const HVX_Vector v0      = ((const HVX_Vector *)(out0 + idx * OXN_W8A8_OUT_BYTES))[g];
        const HVX_Vector v1      = ((const HVX_Vector *)(out1 + idx * OXN_W8A8_OUT_BYTES))[g];
        const HVX_Vector v_sw_qf = Q6_Vqf32_vmpy_VsfVsf(
            hvx_vmem(wt_scales_base + (size_t)c * 32u), hvx_vec_splat_f32(pow2_s));
        const HVX_Vector v_sw_hf = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(v_sw_qf, v_sw_qf));
        const HVX_VectorPair p01 = Q6_W_vshuff_VVR(v1, v0, -1);
        const HVX_VectorPair d1  = Q6_W_vdeal_VVR(Q6_V_hi_W(p01), Q6_V_lo_W(p01), -2);
        const HVX_Vector vs02    = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(
            Q6_Vhf_equals_Vh(Q6_V_lo_W(d1)), Q6_V_vsplat_R((int32_t)pa02)));
        const HVX_Vector vs13    = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(
            Q6_Vhf_equals_Vh(Q6_V_hi_W(d1)), Q6_V_vsplat_R((int32_t)pa13)));
        const HVX_VectorPair q02 = Q6_Wqf32_vmpy_VhfVhf(vs02, v_sw_hf);
        const HVX_VectorPair q13 = Q6_Wqf32_vmpy_VhfVhf(vs13, v_sw_hf);
        const HVX_Vector ua = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_V_lo_W(q13), Q6_V_lo_W(q02)));
        const HVX_Vector ub = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_V_hi_W(q13), Q6_V_hi_W(q02)));

        HVX_Vector *gd          = (HVX_Vector *)(gbuf_row + (size_t)(c0 + c) * OXN_TILE_ELMS + (size_t)p0 * 64u);
        const HVX_Vector ga     = gd[0];
        const HVX_Vector gb     = gd[1];
        const HVX_VectorPair sp = oxn_moe_sigmoid_hf_pair(ga, gb);
        const HVX_Vector sla    = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(ga, Q6_V_lo_W(sp)));
        const HVX_Vector slb    = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(gb, Q6_V_hi_W(sp)));
        gd[0]                   = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(sla, ua));
        gd[1]                   = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(slb, ub));
        asm volatile("" ::: "memory");
    }
}

static __attribute__((noinline)) void moe_w4a8_up_quant_work(struct moe_w4a8_up_quant_job *j) {
    if (j->unp_cols > 0u) {
        const uint32_t cols   = j->unp_cols;
        const uint32_t nkt    = j->unp_nkt;
        const uint32_t strip  = j->unp_strip;
        const uint32_t shift  = j->unp_shift;
        const size_t wt_col_b = (size_t)nkt * OXN_W8A8_WT_BYTES;
        for (;;) {
            const uint32_t c = atomic_fetch_add_explicit(&j->next_unp, 1u, memory_order_relaxed);
            if (c >= cols) break;
            moe_w4a8_unpack_col_hvx(j->unp_wbuf + (size_t)c * wt_col_b,
                                    j->unp_wt_sc + (size_t)c * 32u,
                                    j->unp_wt_bias2 + (size_t)c * 128u,
                                    j->unp_sbuf + (size_t)c * strip, nkt, shift);
        }
    }

    const uint32_t R64       = j->R64;
    const uint32_t limit     = R64 * 16u;
    const uint32_t real_rows = j->R * 32u;
    const uint32_t nkt_ff    = j->nkt_ff;
    const uint32_t nb64      = nkt_ff >> 1;
    const uint32_t tail_c0   = j->tail_c0;
    const uint32_t tail_Cb   = j->tail_Cb;
    const uint32_t t_shift   = j->tail_shift;

    for (;;) {
        const uint32_t q = atomic_fetch_add_explicit(&j->next_quad, 1u, memory_order_relaxed);
        if (q >= limit) break;
        const uint32_t r64 = q >> 4;
        const uint32_t g   = q & 15u;
        const uint32_t m0  = r64 * 64u + g * 4u;
        uint8_t *dst_cr    = j->mid_ub + (size_t)r64 * nkt_ff * OXN_W8A8_ACT_BYTES;
        float   *sc4       = j->mid_sc + m0;

        if (m0 >= real_rows) {
            moe_w4a8_quant_pad_quad(dst_cr, sc4, g, nkt_ff);
            continue;
        }
        const uint32_t r32 = m0 >> 5;
        const uint32_t p0  = (m0 & 31u) >> 1;
        uint16_t *gbuf_row = j->gbuf + (size_t)r32 * nkt_ff * OXN_TILE_ELMS;
        if (tail_Cb > 0u) {
            moe_w4a8_up_tail_swiglu_quad(gbuf_row,
                                         j->tail_out0, j->tail_out1,
                                         j->tail_act_sc + (size_t)r64 * 64u,
                                         j->tail_wt_sc,
                                         r64, R64, g, p0,
                                         tail_c0, tail_Cb, t_shift);
        }
        moe_w4a8_quant_tiles_quad(dst_cr, sc4, gbuf_row, g, p0, nb64);
    }
}

static __attribute__((noinline)) void moe_w4a8_up_quant_worker(void *arg, uint32_t tid, uint32_t nw) {
    (void)tid;
    (void)nw;
    moe_w4a8_up_quant_work((struct moe_w4a8_up_quant_job *)arg);
}

#endif /* OXN_MOE_W4A8_HVX_H */
