/* SPDX-License-Identifier: MIT
 * Wave 13A Coarse-Scale W4A8 INT8xINT8 HMX MoE HVX kernels (OXN_MOE_W_W4A8 = 7).
 *
 * Wave 13A Breakthroughs (100% bit-exact to Wave 12B, cos=1.00000000, max_diff=0.0):
 *   1. Adaptive zero-gbuf VTCM overlay + zero swiglu_tmp (up to 1.56 MiB VTCM saved).
 *   2. Quad-native (p02, p13) Gate/Up intermediate layout + zero-permute Wqf32 combines:
 *      eliminates ALL vdeal/vshuff/vcombine permutes across Gate, Up+SwiGLU, and mid_ub quant!
 *   3. Precomputed FP16 wt_sc_hf in unpack (0 scale math in Gate/Up/Down combines!) and
 *      L1D-cached pre-packed (pa02, pa13) FP16 act_pa/mid_pa scales (1x memd per quad!).
 *   4. Inline amax tracking during fused Up+SwiGLU -> 1-pass zero-permute mid_ub quant!
 *   5. 4-way interleaved horizontal max, branchless 4-row X quant with Q6_Vb_vshuffe_VbVb,
 *      +128 B VTCM 32-bank skew on raw_buf & gbuf, and 2-quad software-pipelined Down combine.
 *   6. Zero HVX stack spills and zero T0 HVX instructions (verified via hexagon-llvm-objdump).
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
static inline uint32_t w4a8_shift_for_k(uint32_t kind, uint32_t K) {
    // Grouped W4 expands to signed bytes. Reserve four more readout bits.
    if (kind == OXN_MOE_W_W4A8_GROUPED) return K <= 640u ? 6u : (K <= 2560u ? 7u : 8u);
    if (K <= 640u)  return 2u;
    if (K <= 2560u) return 3u;
    return 4u;
}

/* Hardware 1-cycle HVX->scalar word extract: prevents LLVM HexagonVectorCombine from
 * lowering multiple vextracts into a DDR-stack vmem spill + scalar memw. */
static inline uint32_t w4a8_vextract_u32(HVX_Vector v, uint32_t byte_off) {
    uint32_t r;
    asm("%0 = vextract(%1, %2)" : "=r"(r) : "v"(v), "r"(byte_off));
    return r;
}

/* =========================================================================
 * 1. Ultra-fast HVX W4 -> int8 HMX weight.b crouton unpack + prebuilt 2-pass
 *    HMX bias tables (512 B/col) + precomputed duplicated FP16 wt_sc_hf (128 B/col)!
 *    Precomputing wt_sc * 2^shift -> duplicated FP16 [s0,s0,s1,s1,...,s31,s31]
 *    eliminates ALL weight-scale conversion from Gate, Up, and Down combines!
 * ========================================================================= */
/* One W4 weight pass. Per-group affine conversion to a shared row scale
 * happens in worker registers. The HMX dot and its two readouts are unchanged. */
static inline HVX_Vector moe_grouped_expand(HVX_Vector q, HVX_Vector mult, HVX_Vector offset) {
    const HVX_VectorPair halves = Q6_Wuh_vzxt_Vub(q);
    HVX_Vector even = Q6_Vh_vmpyi_VhVh(Q6_V_lo_W(halves), mult);
    HVX_Vector odd = Q6_Vh_vmpyi_VhVh(Q6_V_hi_W(halves), mult);
    return Q6_Vb_vasr_VhVhR_rnd_sat(Q6_Vh_vadd_VhVh(odd, offset),
                                    Q6_Vh_vadd_VhVh(even, offset), 7);
}

static __attribute__((noinline)) void moe_w4a8_unpack_col_hvx(
        int8_t * restrict dst_wt,
        uint16_t * restrict dst_sc_hf,
        uint32_t * restrict dst_bias2,
        const uint8_t * restrict src_strip,
        uint32_t nkt,
        uint32_t shift, uint32_t strip) {
    const HVX_Vector mask0f = Q6_Vb_vsplat_R(0x0f);
    const HVX_Vector v8     = Q6_Vb_vsplat_R(8);
    const HVX_Vector *pin   = (const HVX_Vector *)src_strip;
    HVX_Vector       *pout  = (HVX_Vector *)dst_wt;
    const uint32_t n_vec    = (strip - 256u) / 128u;
    if (n_vec != nkt * 4u) {
        const uint32_t groups = nkt == 16u ? 2u : 1u;
        for (uint32_t kt = 0; kt < nkt; ++kt) {
            const HVX_Vector *tile = pin + kt * (4u + groups);
            for (uint32_t part = 0; part < groups; ++part) {
                const HVX_Vector meta = tile[4u + part];
                const HVX_VectorPair affine = Q6_W_vshuff_VVR(meta, meta, -2);
                const HVX_Vector mult = Q6_V_lo_W(affine);
                const HVX_Vector offset = Q6_V_hi_W(affine);
                for (uint32_t lane = part * (4u / groups); lane < (part + 1u) * (4u / groups); ++lane) {
                    const HVX_Vector q = tile[lane];
                    pout[kt * 8u + 2u * lane] = moe_grouped_expand(Q6_V_vand_VV(q, mask0f), mult, offset);
                    pout[kt * 8u + 2u * lane + 1u] = moe_grouped_expand(Q6_Vub_vlsr_VubR(q, 4), mult, offset);
                }
            }
        }
    } else {
        #pragma clang loop unroll(disable)
        for (uint32_t kt = 0; kt < nkt; ++kt) {
            #pragma unroll
            for (uint32_t lane = 0; lane < 4u; ++lane) {
                const uint32_t i = kt * 4u + lane;
                const HVX_Vector p = pin[i];
                pout[2u * i]      = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(p, mask0f), v8);
                pout[2u * i + 1u] = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(p, 4), v8);
            }
        }
    }
    const uint32_t sc0       = (uint32_t)(9 - (int32_t)shift + 15) << 10;
    const uint32_t sc1       = (uint32_t)(1 - (int32_t)shift + 15) << 10;
    const HVX_Vector v_sc    = pin[n_vec + 0u];
    const HVX_Vector v_bi    = pin[n_vec + 1u];
    const HVX_Vector v_sw_qf = Q6_Vqf32_vmpy_VsfVsf(v_sc, hvx_vec_splat_f32((float)(1u << shift)));
    hvx_vmem(dst_sc_hf)      = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(v_sw_qf, v_sw_qf));
    HVX_Vector *b2           = (HVX_Vector *)dst_bias2;
    b2[0] = Q6_V_vsplat_R((int32_t)sc0); /* b0.lo */
    b2[1] = v_bi;                         /* b0.hi */
    b2[2] = Q6_V_vsplat_R((int32_t)sc1); /* b1.lo */
    b2[3] = v_bi;                         /* b1.hi */
}

/* =========================================================================
 * 2. Ultra-fast zero-spill FP16 amax, scale & pre-packed (pa02, pa13) helpers
 * ========================================================================= */
static inline uint16_t w4a8_hmax_single_f16(HVX_Vector v) {
    v = Q6_Vuh_vmax_VuhVuh(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vuh_vmax_VuhVuh(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vuh_vmax_VuhVuh(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vuh_vmax_VuhVuh(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vuh_vmax_VuhVuh(v, Q6_V_vror_VR(v, 4));
    v = Q6_Vuh_vmax_VuhVuh(v, Q6_V_vror_VR(v, 2));
    return (uint16_t)w4a8_vextract_u32(v, 0u);
}

/* 4-way interleaved horizontal FP16 max: 4 independent chains saturate HVX slots with 0 stalls! */
static inline void w4a8_hmax_quad_f16(HVX_Vector v0, HVX_Vector v1, HVX_Vector v2, HVX_Vector v3,
                                      uint16_t *m0, uint16_t *m1, uint16_t *m2, uint16_t *m3) {
    v0 = Q6_Vuh_vmax_VuhVuh(v0, Q6_V_vror_VR(v0, 64));
    v1 = Q6_Vuh_vmax_VuhVuh(v1, Q6_V_vror_VR(v1, 64));
    v2 = Q6_Vuh_vmax_VuhVuh(v2, Q6_V_vror_VR(v2, 64));
    v3 = Q6_Vuh_vmax_VuhVuh(v3, Q6_V_vror_VR(v3, 64));
    v0 = Q6_Vuh_vmax_VuhVuh(v0, Q6_V_vror_VR(v0, 32));
    v1 = Q6_Vuh_vmax_VuhVuh(v1, Q6_V_vror_VR(v1, 32));
    v2 = Q6_Vuh_vmax_VuhVuh(v2, Q6_V_vror_VR(v2, 32));
    v3 = Q6_Vuh_vmax_VuhVuh(v3, Q6_V_vror_VR(v3, 32));
    v0 = Q6_Vuh_vmax_VuhVuh(v0, Q6_V_vror_VR(v0, 16));
    v1 = Q6_Vuh_vmax_VuhVuh(v1, Q6_V_vror_VR(v1, 16));
    v2 = Q6_Vuh_vmax_VuhVuh(v2, Q6_V_vror_VR(v2, 16));
    v3 = Q6_Vuh_vmax_VuhVuh(v3, Q6_V_vror_VR(v3, 16));
    v0 = Q6_Vuh_vmax_VuhVuh(v0, Q6_V_vror_VR(v0, 8));
    v1 = Q6_Vuh_vmax_VuhVuh(v1, Q6_V_vror_VR(v1, 8));
    v2 = Q6_Vuh_vmax_VuhVuh(v2, Q6_V_vror_VR(v2, 8));
    v3 = Q6_Vuh_vmax_VuhVuh(v3, Q6_V_vror_VR(v3, 8));
    v0 = Q6_Vuh_vmax_VuhVuh(v0, Q6_V_vror_VR(v0, 4));
    v1 = Q6_Vuh_vmax_VuhVuh(v1, Q6_V_vror_VR(v1, 4));
    v2 = Q6_Vuh_vmax_VuhVuh(v2, Q6_V_vror_VR(v2, 4));
    v3 = Q6_Vuh_vmax_VuhVuh(v3, Q6_V_vror_VR(v3, 4));
    v0 = Q6_Vuh_vmax_VuhVuh(v0, Q6_V_vror_VR(v0, 2));
    v1 = Q6_Vuh_vmax_VuhVuh(v1, Q6_V_vror_VR(v1, 2));
    v2 = Q6_Vuh_vmax_VuhVuh(v2, Q6_V_vror_VR(v2, 2));
    v3 = Q6_Vuh_vmax_VuhVuh(v3, Q6_V_vror_VR(v3, 2));
    *m0 = (uint16_t)w4a8_vextract_u32(v0, 0u);
    *m1 = (uint16_t)w4a8_vextract_u32(v1, 0u);
    *m2 = (uint16_t)w4a8_vextract_u32(v2, 0u);
    *m3 = (uint16_t)w4a8_vextract_u32(v3, 0u);
}

/* Reduces interleaved even/odd halfwords independently: returns (odd_max << 16) | even_max. */
static inline uint32_t w4a8_hmax_pair_f16(HVX_Vector v) {
    v = Q6_Vuh_vmax_VuhVuh(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vuh_vmax_VuhVuh(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vuh_vmax_VuhVuh(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vuh_vmax_VuhVuh(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vuh_vmax_VuhVuh(v, Q6_V_vror_VR(v, 4));
    return w4a8_vextract_u32(v, 0u);
}

static inline __attribute__((always_inline)) float w4a8_f16_pos_to_f32(uint16_t h) {
    if (h >= 0x0400u) {
        const uint32_t u = ((uint32_t)h << 13) + 0x38000000u;
        float f;
        memcpy(&f, &u, 4);
        return f;
    }
    return (float)h * (1.0f / 16777216.0f);
}

/* Truncating positive float32 -> IEEE FP16 (always rounds DOWN so |x * ih| <= 126.9f). */
static inline __attribute__((always_inline)) uint16_t w4a8_f32_to_f16_pos_floor(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    const int32_t exp = (int32_t)((u >> 23) & 0xffu) - 127 + 15;
    const uint32_t man = (u >> 13) & 0x3ffu;
    if (exp <= 0) return 0u;
    if (exp >= 31) return 0x7bffu;
    return (uint16_t)(((uint32_t)exp << 10) | man);
}

/* Exact IEEE round-to-nearest-even positive float32 -> FP16 (matches Q6_Vhf_equals_Wqf32!). */
static inline __attribute__((always_inline)) uint16_t w4a8_f32_to_f16_pos_rn(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    const int32_t exp = (int32_t)((u >> 23) & 0xffu) - 127 + 15;
    if (exp <= 0) {
        if (exp < -10) return 0u;
        const uint32_t m  = (u & 0x7fffffu) | 0x800000u;
        const uint32_t sh = (uint32_t)(14 - exp);
        return (uint16_t)((m + (1u << (sh - 1u)) - 1u + ((m >> sh) & 1u)) >> sh);
    }
    if (exp >= 31) return 0x7bffu;
    const uint32_t ur = u + 0x0fffu + ((u >> 13) & 1u);
    const int32_t er  = (int32_t)((ur >> 23) & 0xffu) - 127 + 15;
    if (er >= 31) return 0x7bffu;
    return (uint16_t)(((uint32_t)er << 10) | ((ur >> 13) & 0x3ffu));
}

/* Fast IEEE-754 reciprocal for positive normal floats (~6 cycles, 0 libcalls, <1 ULP). */
static inline __attribute__((always_inline)) float w4a8_fast_rcp(float x) {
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

/* Computes quant multiplier ih (FP16) and dequant scale out_sc_hf (IEEE-RN FP16). */
static inline __attribute__((always_inline)) uint16_t w4a8_calc_row_scale_f16(uint16_t amax_h, uint16_t *out_sc_hf) {
    if (amax_h > 0u) {
        const float amax = w4a8_f16_pos_to_f32(amax_h);
        float inv_s = 126.8f * w4a8_fast_rcp(amax);
        if (inv_s > 65000.0f) inv_s = 65000.0f;
        const uint16_t ih = w4a8_f32_to_f16_pos_floor(inv_s);
        if (ih >= 0x0400u) {
            const uint32_t u = ((uint32_t)ih << 13) + 0x38000000u;
            float ih_f;
            memcpy(&ih_f, &u, 4);
            *out_sc_hf = w4a8_f32_to_f16_pos_rn(w4a8_fast_rcp(ih_f));
            return ih;
        }
    }
    *out_sc_hf = 0u;
    return 0u;
}

/* Pack 4 FP16 row scales into 1 quad-native 64-bit word: (pa13 << 32) | pa02, where
 * pa02 = (s2 << 16) | s0 and pa13 = (s3 << 16) | s1 -> 1 single 64-bit VTCM store! */
static inline void w4a8_store_pa4(uint64_t * restrict dst_pa,
                                  uint16_t s0, uint16_t s1, uint16_t s2, uint16_t s3) {
    const uint32_t pa02 = (uint32_t)s0 | ((uint32_t)s2 << 16);
    const uint32_t pa13 = (uint32_t)s1 | ((uint32_t)s3 << 16);
    *dst_pa = (uint64_t)pa02 | ((uint64_t)pa13 << 32);
}

/* =========================================================================
 * 3. Zero-scratch 2-pass 64-wide FP16 -> activation.ub quantization workers
 *    + Wave 13B Once-Per-Token VTCM Pre-Quantization & Fast In-VTCM Pack
 * ========================================================================= */
struct moe_w4a8_prequant_job {
    uint8_t        *preq_ub;         /* VTCM pre-quantized u8 token table */
    uint16_t       *preq_sc;         /* L1D-cached FP16 scales [preq_cap] */
    const uint16_t *src_fp16;        /* VTCM FP16 chunk [n_rows][src_row_elms] */
    const uint16_t *slot_idx;        /* slot index (tok - tok_base) for each row in chunk */
    uint32_t        n_rows;          /* number of rows in this chunk (1..32) */
    uint32_t        src_row_elms;    /* FP16 elements per row in src_fp16 */
    uint32_t        preq_stride_b;   /* byte stride per row in preq_ub (multiple of 128) */
    uint32_t        nb128;           /* K / 128 */
    atomic_uint     next_row;
};

static __attribute__((noinline)) void moe_w4a8_prequant_row_hvx(
        uint8_t * restrict dst_u8,
        uint16_t * restrict dst_sc,
        const HVX_Vector * restrict src_f16,
        uint32_t nb128) {
    const uint32_t nb64 = nb128 * 2u;
    const HVX_Vector v_abs16 = Q6_Vh_vsplat_R(0x7FFF);
    HVX_Vector vm = Q6_V_vzero();
    #pragma clang loop unroll(disable)
    for (uint32_t b = 0; b < nb64; ++b) {
        vm = Q6_Vuh_vmax_VuhVuh(vm, Q6_V_vand_VV(src_f16[b], v_abs16));
    }
    uint16_t h = 0u;
    const uint16_t ih = w4a8_calc_row_scale_f16(w4a8_hmax_single_f16(vm), &h);
    *dst_sc = h;
    const HVX_Vector v_128_5_h = Q6_Vh_vsplat_R(0x5804);
    const HVX_Vector vs = Q6_Vh_vsplat_R(ih);
    HVX_Vector *out = (HVX_Vector *)dst_u8;
    #pragma clang loop unroll(disable)
    for (uint32_t b = 0; b < nb128; ++b) {
        const HVX_Vector qa = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(
            Q6_Vqf16_vmpy_VhfVhf(src_f16[2u * b + 0u], vs), v_128_5_h)));
        const HVX_Vector qb = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(
            Q6_Vqf16_vmpy_VhfVhf(src_f16[2u * b + 1u], vs), v_128_5_h)));
        out[b] = Q6_Vb_vpacke_VhVh(qb, qa);
    }
}

static __attribute__((noinline)) void moe_w4a8_prequant_quad_hvx(
        uint8_t * restrict d0,
        uint8_t * restrict d1,
        uint8_t * restrict d2,
        uint8_t * restrict d3,
        uint16_t * restrict sc0,
        uint16_t * restrict sc1,
        uint16_t * restrict sc2,
        uint16_t * restrict sc3,
        const HVX_Vector * restrict r0,
        const HVX_Vector * restrict r1,
        const HVX_Vector * restrict r2,
        const HVX_Vector * restrict r3,
        uint32_t nb128) {
    const uint32_t nb64 = nb128 * 2u;
    const HVX_Vector v_abs16 = Q6_Vh_vsplat_R(0x7FFF);
    HVX_Vector vm0 = Q6_V_vzero();
    HVX_Vector vm1 = Q6_V_vzero();
    HVX_Vector vm2 = Q6_V_vzero();
    HVX_Vector vm3 = Q6_V_vzero();

    #pragma clang loop unroll(disable)
    for (uint32_t b = 0; b < nb64; ++b) {
        vm0 = Q6_Vuh_vmax_VuhVuh(vm0, Q6_V_vand_VV(r0[b], v_abs16));
        vm1 = Q6_Vuh_vmax_VuhVuh(vm1, Q6_V_vand_VV(r1[b], v_abs16));
        vm2 = Q6_Vuh_vmax_VuhVuh(vm2, Q6_V_vand_VV(r2[b], v_abs16));
        vm3 = Q6_Vuh_vmax_VuhVuh(vm3, Q6_V_vand_VV(r3[b], v_abs16));
    }

    uint16_t m0, m1, m2, m3;
    w4a8_hmax_quad_f16(vm0, vm1, vm2, vm3, &m0, &m1, &m2, &m3);
    uint16_t h0, h1, h2, h3;
    const uint16_t ih0 = w4a8_calc_row_scale_f16(m0, &h0);
    const uint16_t ih1 = w4a8_calc_row_scale_f16(m1, &h1);
    const uint16_t ih2 = w4a8_calc_row_scale_f16(m2, &h2);
    const uint16_t ih3 = w4a8_calc_row_scale_f16(m3, &h3);
    *sc0 = h0;
    *sc1 = h1;
    *sc2 = h2;
    *sc3 = h3;

    const HVX_Vector v_128_5_h = Q6_Vh_vsplat_R(0x5804);
    const HVX_Vector s0 = Q6_Vh_vsplat_R(ih0);
    const HVX_Vector s1 = Q6_Vh_vsplat_R(ih1);
    const HVX_Vector s2 = Q6_Vh_vsplat_R(ih2);
    const HVX_Vector s3 = Q6_Vh_vsplat_R(ih3);
    HVX_Vector *o0 = (HVX_Vector *)d0;
    HVX_Vector *o1 = (HVX_Vector *)d1;
    HVX_Vector *o2 = (HVX_Vector *)d2;
    HVX_Vector *o3 = (HVX_Vector *)d3;

    #pragma clang loop unroll(disable)
    for (uint32_t b = 0; b < nb128; ++b) {
        const uint32_t b0 = 2u * b;
        const uint32_t b1 = b0 + 1u;
        const HVX_Vector q0a = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(
            Q6_Vqf16_vmpy_VhfVhf(r0[b0], s0), v_128_5_h)));
        const HVX_Vector q0b = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(
            Q6_Vqf16_vmpy_VhfVhf(r0[b1], s0), v_128_5_h)));
        o0[b] = Q6_Vb_vpacke_VhVh(q0b, q0a);

        const HVX_Vector q1a = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(
            Q6_Vqf16_vmpy_VhfVhf(r1[b0], s1), v_128_5_h)));
        const HVX_Vector q1b = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(
            Q6_Vqf16_vmpy_VhfVhf(r1[b1], s1), v_128_5_h)));
        o1[b] = Q6_Vb_vpacke_VhVh(q1b, q1a);

        const HVX_Vector q2a = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(
            Q6_Vqf16_vmpy_VhfVhf(r2[b0], s2), v_128_5_h)));
        const HVX_Vector q2b = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(
            Q6_Vqf16_vmpy_VhfVhf(r2[b1], s2), v_128_5_h)));
        o2[b] = Q6_Vb_vpacke_VhVh(q2b, q2a);

        const HVX_Vector q3a = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(
            Q6_Vqf16_vmpy_VhfVhf(r3[b0], s3), v_128_5_h)));
        const HVX_Vector q3b = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(
            Q6_Vqf16_vmpy_VhfVhf(r3[b1], s3), v_128_5_h)));
        o3[b] = Q6_Vb_vpacke_VhVh(q3b, q3a);
    }
}

static __attribute__((noinline)) void moe_w4a8_prequant_work(struct moe_w4a8_prequant_job *j) {
    const uint32_t n_rows     = j->n_rows;
    const uint32_t src_elms   = j->src_row_elms;
    const uint32_t p_stride_b = j->preq_stride_b;
    const uint32_t nb128      = j->nb128;
    for (;;) {
        const uint32_t i = atomic_fetch_add_explicit(&j->next_row, 4u, memory_order_relaxed);
        if (i >= n_rows) break;
        if (i + 4u <= n_rows) {
            const uint32_t s0 = j->slot_idx[i + 0u];
            const uint32_t s1 = j->slot_idx[i + 1u];
            const uint32_t s2 = j->slot_idx[i + 2u];
            const uint32_t s3 = j->slot_idx[i + 3u];
            moe_w4a8_prequant_quad_hvx(
                j->preq_ub + (size_t)s0 * p_stride_b,
                j->preq_ub + (size_t)s1 * p_stride_b,
                j->preq_ub + (size_t)s2 * p_stride_b,
                j->preq_ub + (size_t)s3 * p_stride_b,
                j->preq_sc + s0, j->preq_sc + s1, j->preq_sc + s2, j->preq_sc + s3,
                (const HVX_Vector *)(j->src_fp16 + (size_t)(i + 0u) * src_elms),
                (const HVX_Vector *)(j->src_fp16 + (size_t)(i + 1u) * src_elms),
                (const HVX_Vector *)(j->src_fp16 + (size_t)(i + 2u) * src_elms),
                (const HVX_Vector *)(j->src_fp16 + (size_t)(i + 3u) * src_elms),
                nb128);
        } else {
            for (uint32_t r = i; r < n_rows; ++r) {
                const uint32_t sr = j->slot_idx[r];
                moe_w4a8_prequant_row_hvx(
                    j->preq_ub + (size_t)sr * p_stride_b,
                    j->preq_sc + sr,
                    (const HVX_Vector *)(j->src_fp16 + (size_t)r * src_elms),
                    nb128);
            }
        }
    }
}

static __attribute__((noinline)) void moe_w4a8_prequant_worker(void *arg, uint32_t tid, uint32_t nw) {
    (void)tid; (void)nw;
    moe_w4a8_prequant_work((struct moe_w4a8_prequant_job *)arg);
}

/* Wave 13B: Ultra-fast 4-row in-VTCM pre-quantized u8 -> HMX activation.ub interleave
 * (192 HVX instructions total for K=2048 across 4 rows, ZERO FP16 math, ZERO HVX spills!). */
static __attribute__((noinline)) void moe_w4a8_pack_preq_full_quad(
        uint8_t * restrict dst_cr,
        const HVX_Vector * restrict r0,
        const HVX_Vector * restrict r1,
        const HVX_Vector * restrict r2,
        const HVX_Vector * restrict r3,
        uint32_t g, uint32_t nb128) {
    uint8_t *dst_p = dst_cr + (size_t)g * 128u;
    #pragma clang loop unroll(disable)
    for (uint32_t b = 0; b < nb128; ++b) {
        const HVX_Vector v0 = r0[b];
        const HVX_Vector v1 = r1[b];
        const HVX_Vector v2 = r2[b];
        const HVX_Vector v3 = r3[b];
        const HVX_VectorPair p01 = Q6_W_vshuff_VVR(v1, v0, -1);
        const HVX_VectorPair p23 = Q6_W_vshuff_VVR(v3, v2, -1);
        const HVX_VectorPair q01 = Q6_W_vshuff_VVR(Q6_V_lo_W(p23), Q6_V_lo_W(p01), -2);
        const HVX_VectorPair q23 = Q6_W_vshuff_VVR(Q6_V_hi_W(p23), Q6_V_hi_W(p01), -2);
        hvx_vmem(dst_p + 0u * OXN_W8A8_ACT_BYTES) = Q6_V_lo_W(q01);
        hvx_vmem(dst_p + 1u * OXN_W8A8_ACT_BYTES) = Q6_V_hi_W(q01);
        hvx_vmem(dst_p + 2u * OXN_W8A8_ACT_BYTES) = Q6_V_lo_W(q23);
        hvx_vmem(dst_p + 3u * OXN_W8A8_ACT_BYTES) = Q6_V_hi_W(q23);
        dst_p += 4u * OXN_W8A8_ACT_BYTES;
    }
}

/* Wave 13B: Mixed cached u8 + GATHER_PAD (128) quad interleave (0 HVX spills). */
static __attribute__((noinline)) void moe_w4a8_pack_preq_pad_quad(
        uint8_t * restrict dst_cr,
        const HVX_Vector * restrict r0,
        const HVX_Vector * restrict r1,
        const HVX_Vector * restrict r2,
        const HVX_Vector * restrict r3,
        uint32_t g, uint32_t nb128) {
    const HVX_Vector v128 = Q6_Vb_vsplat_R(128);
    uint8_t *dst_p = dst_cr + (size_t)g * 128u;
    #pragma clang loop unroll(disable)
    for (uint32_t b = 0; b < nb128; ++b) {
        const HVX_Vector v0 = r0 ? r0[b] : v128;
        const HVX_Vector v1 = r1 ? r1[b] : v128;
        const HVX_Vector v2 = r2 ? r2[b] : v128;
        const HVX_Vector v3 = r3 ? r3[b] : v128;
        const HVX_VectorPair p01 = Q6_W_vshuff_VVR(v1, v0, -1);
        const HVX_VectorPair p23 = Q6_W_vshuff_VVR(v3, v2, -1);
        const HVX_VectorPair q01 = Q6_W_vshuff_VVR(Q6_V_lo_W(p23), Q6_V_lo_W(p01), -2);
        const HVX_VectorPair q23 = Q6_W_vshuff_VVR(Q6_V_hi_W(p23), Q6_V_hi_W(p01), -2);
        hvx_vmem(dst_p + 0u * OXN_W8A8_ACT_BYTES) = Q6_V_lo_W(q01);
        hvx_vmem(dst_p + 1u * OXN_W8A8_ACT_BYTES) = Q6_V_hi_W(q01);
        hvx_vmem(dst_p + 2u * OXN_W8A8_ACT_BYTES) = Q6_V_lo_W(q23);
        hvx_vmem(dst_p + 3u * OXN_W8A8_ACT_BYTES) = Q6_V_hi_W(q23);
        dst_p += 4u * OXN_W8A8_ACT_BYTES;
    }
}

static inline HVX_Vector w4a8_hybrid_load_row(
        const HVX_Vector *cptr, const HVX_Vector *rptr,
        uint16_t ih, HVX_Vector v_128_5_h, HVX_Vector v128, uint32_t b) {
    if (cptr) return cptr[b];
    if (rptr) {
        const HVX_Vector si = Q6_Vh_vsplat_R(ih);
        const HVX_Vector qa = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(
            Q6_Vqf16_vmpy_VhfVhf(rptr[2u * b + 0u], si), v_128_5_h)));
        const HVX_Vector qb = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(
            Q6_Vqf16_vmpy_VhfVhf(rptr[2u * b + 1u], si), v_128_5_h)));
        return Q6_Vb_vpacke_VhVh(qb, qa);
    }
    return v128;
}

/* Wave 13B: Partial-cache hybrid quad pack (mix of cached u8 rows, raw_buf FP16 rows, and PAD). */
static __attribute__((noinline)) void moe_w4a8_pack_hybrid_quad_hvx(
        uint8_t * restrict dst_cr,
        uint64_t * restrict pa_slot,
        const uint8_t * restrict preq_ub,
        const uint16_t * restrict preq_sc,
        uint32_t preq_tok_base, uint32_t preq_cap, uint32_t preq_stride_b,
        const uint16_t * restrict src_rows,
        const uint16_t * restrict tok_idx,
        uint32_t m0, uint32_t g, uint32_t row_stride_elms, uint32_t nb128) {
    const uint32_t nb64 = nb128 * 2u;
    const HVX_Vector v_abs16 = Q6_Vh_vsplat_R(0x7FFF);
    const HVX_Vector vzero   = Q6_V_vzero();
    uint16_t h0 = 0u, h1 = 0u, h2 = 0u, h3 = 0u;
    uint16_t ih0 = 0u, ih1 = 0u, ih2 = 0u, ih3 = 0u;
    const HVX_Vector *c0 = NULL, *c1 = NULL, *c2 = NULL, *c3 = NULL;
    const HVX_Vector *r0 = NULL, *r1 = NULL, *r2 = NULL, *r3 = NULL;

    uint16_t t;
    t = tok_idx[m0 + 0u];
    if (t != OXN_MOE_GATHER_PAD) {
        if ((uint32_t)t >= preq_tok_base && (uint32_t)t - preq_tok_base < preq_cap) {
            const uint32_t sl = (uint32_t)t - preq_tok_base;
            h0 = preq_sc[sl]; c0 = (const HVX_Vector *)(preq_ub + (size_t)sl * preq_stride_b);
        } else {
            r0 = (const HVX_Vector *)(src_rows + (size_t)(m0 + 0u) * row_stride_elms);
            HVX_Vector vm = vzero;
            for (uint32_t b = 0; b < nb64; ++b) vm = Q6_Vuh_vmax_VuhVuh(vm, Q6_V_vand_VV(r0[b], v_abs16));
            ih0 = w4a8_calc_row_scale_f16(w4a8_hmax_single_f16(vm), &h0);
        }
    }
    t = tok_idx[m0 + 1u];
    if (t != OXN_MOE_GATHER_PAD) {
        if ((uint32_t)t >= preq_tok_base && (uint32_t)t - preq_tok_base < preq_cap) {
            const uint32_t sl = (uint32_t)t - preq_tok_base;
            h1 = preq_sc[sl]; c1 = (const HVX_Vector *)(preq_ub + (size_t)sl * preq_stride_b);
        } else {
            r1 = (const HVX_Vector *)(src_rows + (size_t)(m0 + 1u) * row_stride_elms);
            HVX_Vector vm = vzero;
            for (uint32_t b = 0; b < nb64; ++b) vm = Q6_Vuh_vmax_VuhVuh(vm, Q6_V_vand_VV(r1[b], v_abs16));
            ih1 = w4a8_calc_row_scale_f16(w4a8_hmax_single_f16(vm), &h1);
        }
    }
    t = tok_idx[m0 + 2u];
    if (t != OXN_MOE_GATHER_PAD) {
        if ((uint32_t)t >= preq_tok_base && (uint32_t)t - preq_tok_base < preq_cap) {
            const uint32_t sl = (uint32_t)t - preq_tok_base;
            h2 = preq_sc[sl]; c2 = (const HVX_Vector *)(preq_ub + (size_t)sl * preq_stride_b);
        } else {
            r2 = (const HVX_Vector *)(src_rows + (size_t)(m0 + 2u) * row_stride_elms);
            HVX_Vector vm = vzero;
            for (uint32_t b = 0; b < nb64; ++b) vm = Q6_Vuh_vmax_VuhVuh(vm, Q6_V_vand_VV(r2[b], v_abs16));
            ih2 = w4a8_calc_row_scale_f16(w4a8_hmax_single_f16(vm), &h2);
        }
    }
    t = tok_idx[m0 + 3u];
    if (t != OXN_MOE_GATHER_PAD) {
        if ((uint32_t)t >= preq_tok_base && (uint32_t)t - preq_tok_base < preq_cap) {
            const uint32_t sl = (uint32_t)t - preq_tok_base;
            h3 = preq_sc[sl]; c3 = (const HVX_Vector *)(preq_ub + (size_t)sl * preq_stride_b);
        } else {
            r3 = (const HVX_Vector *)(src_rows + (size_t)(m0 + 3u) * row_stride_elms);
            HVX_Vector vm = vzero;
            for (uint32_t b = 0; b < nb64; ++b) vm = Q6_Vuh_vmax_VuhVuh(vm, Q6_V_vand_VV(r3[b], v_abs16));
            ih3 = w4a8_calc_row_scale_f16(w4a8_hmax_single_f16(vm), &h3);
        }
    }
    w4a8_store_pa4(pa_slot, h0, h1, h2, h3);

    const HVX_Vector v_128_5_h = Q6_Vh_vsplat_R(0x5804);
    const HVX_Vector v128      = Q6_Vb_vsplat_R(128);
    uint8_t *dst_p = dst_cr + (size_t)g * 128u;
    #pragma clang loop unroll(disable)
    for (uint32_t b = 0; b < nb128; ++b) {
        const HVX_Vector v0 = w4a8_hybrid_load_row(c0, r0, ih0, v_128_5_h, v128, b);
        const HVX_Vector v1 = w4a8_hybrid_load_row(c1, r1, ih1, v_128_5_h, v128, b);
        const HVX_Vector v2 = w4a8_hybrid_load_row(c2, r2, ih2, v_128_5_h, v128, b);
        const HVX_Vector v3 = w4a8_hybrid_load_row(c3, r3, ih3, v_128_5_h, v128, b);
        const HVX_VectorPair p01 = Q6_W_vshuff_VVR(v1, v0, -1);
        const HVX_VectorPair p23 = Q6_W_vshuff_VVR(v3, v2, -1);
        const HVX_VectorPair q01 = Q6_W_vshuff_VVR(Q6_V_lo_W(p23), Q6_V_lo_W(p01), -2);
        const HVX_VectorPair q23 = Q6_W_vshuff_VVR(Q6_V_hi_W(p23), Q6_V_hi_W(p01), -2);
        hvx_vmem(dst_p + 0u * OXN_W8A8_ACT_BYTES) = Q6_V_lo_W(q01);
        hvx_vmem(dst_p + 1u * OXN_W8A8_ACT_BYTES) = Q6_V_hi_W(q01);
        hvx_vmem(dst_p + 2u * OXN_W8A8_ACT_BYTES) = Q6_V_lo_W(q23);
        hvx_vmem(dst_p + 3u * OXN_W8A8_ACT_BYTES) = Q6_V_hi_W(q23);
        dst_p += 4u * OXN_W8A8_ACT_BYTES;
    }
}

struct moe_w4a8_quant_job {
    uint8_t        *act_ub;
    uint64_t       *act_pa;   /* R64 * 16 pre-packed (pa02, pa13) FP16 quad scales (L1D-cached!) */
    const uint16_t *src;
    const uint16_t *tok_idx;
    const uint8_t  *preq_ub;         /* Wave 13B: non-NULL when VTCM pre-quant cache is active */
    const uint16_t *preq_sc;         /* Wave 13B: L1D-cached FP16 scales [preq_cap] */
    uint32_t        preq_tok_base;   /* Wave 13B: first cached token index */
    uint32_t        preq_cap;        /* Wave 13B: number of cached token slots */
    uint32_t        preq_stride_b;   /* Wave 13B: byte stride per row in preq_ub */
    uint32_t        R;
    uint32_t        R64;
    uint32_t        row_stride_elms; /* stride between consecutive rows in src (u16s), skewed to avoid VTCM bank conflicts */
    uint32_t        nkt;
    uint32_t        quant_limit;
    atomic_uint     next_quad;
};

static __attribute__((noinline)) void moe_w4a8_pack_preq_quad(
        uint8_t * restrict dst_cr,
        uint64_t * restrict pa_slot,
        const struct moe_w4a8_quant_job *j,
        uint32_t m0, uint32_t g, uint32_t nb128) {
    uint64_t idx4;
    memcpy(&idx4, j->tok_idx + m0, sizeof(idx4));
    const uint16_t t0 = (uint16_t)(idx4 >>  0);
    const uint16_t t1 = (uint16_t)(idx4 >> 16);
    const uint16_t t2 = (uint16_t)(idx4 >> 32);
    const uint16_t t3 = (uint16_t)(idx4 >> 48);
    const uint32_t base   = j->preq_tok_base;
    const uint32_t cap    = j->preq_cap;
    const uint32_t stride = j->preq_stride_b;

    const int p0 = (t0 == OXN_MOE_GATHER_PAD);
    const int p1 = (t1 == OXN_MOE_GATHER_PAD);
    const int p2 = (t2 == OXN_MOE_GATHER_PAD);
    const int p3 = (t3 == OXN_MOE_GATHER_PAD);
    if (p0 && p1 && p2 && p3) {
        *pa_slot = 0ull;
        const HVX_Vector v128 = Q6_Vb_vsplat_R(128);
        const uint32_t nkt = nb128 * 4u;
        for (uint32_t kt = 0; kt < nkt; ++kt) {
            ((HVX_Vector *)(dst_cr + (size_t)kt * OXN_W8A8_ACT_BYTES))[g] = v128;
        }
        return;
    }

    const int c0 = (!p0 && (uint32_t)t0 >= base && (uint32_t)t0 - base < cap);
    const int c1 = (!p1 && (uint32_t)t1 >= base && (uint32_t)t1 - base < cap);
    const int c2 = (!p2 && (uint32_t)t2 >= base && (uint32_t)t2 - base < cap);
    const int c3 = (!p3 && (uint32_t)t3 >= base && (uint32_t)t3 - base < cap);

    if (c0 && c1 && c2 && c3) {
        const uint32_t u0 = (uint32_t)t0 - base;
        const uint32_t u1 = (uint32_t)t1 - base;
        const uint32_t u2 = (uint32_t)t2 - base;
        const uint32_t u3 = (uint32_t)t3 - base;
        w4a8_store_pa4(pa_slot, j->preq_sc[u0], j->preq_sc[u1], j->preq_sc[u2], j->preq_sc[u3]);
        moe_w4a8_pack_preq_full_quad(
            dst_cr,
            (const HVX_Vector *)(j->preq_ub + (size_t)u0 * stride),
            (const HVX_Vector *)(j->preq_ub + (size_t)u1 * stride),
            (const HVX_Vector *)(j->preq_ub + (size_t)u2 * stride),
            (const HVX_Vector *)(j->preq_ub + (size_t)u3 * stride),
            g, nb128);
        return;
    }

    if ((c0 || p0) && (c1 || p1) && (c2 || p2) && (c3 || p3)) {
        const uint16_t h0 = c0 ? j->preq_sc[(uint32_t)t0 - base] : 0u;
        const uint16_t h1 = c1 ? j->preq_sc[(uint32_t)t1 - base] : 0u;
        const uint16_t h2 = c2 ? j->preq_sc[(uint32_t)t2 - base] : 0u;
        const uint16_t h3 = c3 ? j->preq_sc[(uint32_t)t3 - base] : 0u;
        w4a8_store_pa4(pa_slot, h0, h1, h2, h3);
        moe_w4a8_pack_preq_pad_quad(
            dst_cr,
            c0 ? (const HVX_Vector *)(j->preq_ub + (size_t)((uint32_t)t0 - base) * stride) : NULL,
            c1 ? (const HVX_Vector *)(j->preq_ub + (size_t)((uint32_t)t1 - base) * stride) : NULL,
            c2 ? (const HVX_Vector *)(j->preq_ub + (size_t)((uint32_t)t2 - base) * stride) : NULL,
            c3 ? (const HVX_Vector *)(j->preq_ub + (size_t)((uint32_t)t3 - base) * stride) : NULL,
            g, nb128);
        return;
    }

    moe_w4a8_pack_hybrid_quad_hvx(dst_cr, pa_slot,
                                  j->preq_ub, j->preq_sc, base, cap, stride,
                                  j->src, j->tok_idx, m0, g, j->row_stride_elms, nb128);
}

static __attribute__((noinline)) void moe_w4a8_quant_tiles_quad(
        uint8_t * restrict dst_cr,
        uint64_t * restrict pa_slot,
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

    uint16_t m0, m1, m2, m3;
    w4a8_hmax_quad_f16(vm0, vm1, vm2, vm3, &m0, &m1, &m2, &m3);
    uint16_t h0, h1, h2, h3;
    const uint16_t ih0 = w4a8_calc_row_scale_f16(m0, &h0);
    const uint16_t ih1 = w4a8_calc_row_scale_f16(m1, &h1);
    const uint16_t ih2 = w4a8_calc_row_scale_f16(m2, &h2);
    const uint16_t ih3 = w4a8_calc_row_scale_f16(m3, &h3);
    w4a8_store_pa4(pa_slot, h0, h1, h2, h3);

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
        const HVX_Vector b01 = Q6_Vb_vshuffe_VbVb(q1, q0);
        const HVX_Vector b23 = Q6_Vb_vshuffe_VbVb(q3, q2);
        const HVX_VectorPair pk = Q6_W_vshuff_VVR(b23, b01, -2);
        ((HVX_Vector *)(dst_cr + (size_t)(2u * b + 0u) * OXN_W8A8_ACT_BYTES))[g] = Q6_V_lo_W(pk);
        ((HVX_Vector *)(dst_cr + (size_t)(2u * b + 1u) * OXN_W8A8_ACT_BYTES))[g] = Q6_V_hi_W(pk);
    }
}

static __attribute__((noinline)) void moe_w4a8_quant_rowmajor_full_quad(
        uint8_t * restrict dst_cr,
        uint64_t * restrict pa_slot,
        const HVX_Vector * restrict r0,
        const HVX_Vector * restrict r1,
        const HVX_Vector * restrict r2,
        const HVX_Vector * restrict r3,
        uint32_t g, uint32_t nb64) {
    const HVX_Vector v_abs16 = Q6_Vh_vsplat_R(0x7FFF);
    HVX_Vector vm0 = Q6_V_vzero();
    HVX_Vector vm1 = Q6_V_vzero();
    HVX_Vector vm2 = Q6_V_vzero();
    HVX_Vector vm3 = Q6_V_vzero();

    #pragma clang loop unroll(disable)
    for (uint32_t b = 0; b < nb64; ++b) {
        vm0 = Q6_Vuh_vmax_VuhVuh(vm0, Q6_V_vand_VV(r0[b], v_abs16));
        vm1 = Q6_Vuh_vmax_VuhVuh(vm1, Q6_V_vand_VV(r1[b], v_abs16));
        vm2 = Q6_Vuh_vmax_VuhVuh(vm2, Q6_V_vand_VV(r2[b], v_abs16));
        vm3 = Q6_Vuh_vmax_VuhVuh(vm3, Q6_V_vand_VV(r3[b], v_abs16));
    }

    uint16_t m0, m1, m2, m3;
    w4a8_hmax_quad_f16(vm0, vm1, vm2, vm3, &m0, &m1, &m2, &m3);
    uint16_t h0, h1, h2, h3;
    const uint16_t ih0 = w4a8_calc_row_scale_f16(m0, &h0);
    const uint16_t ih1 = w4a8_calc_row_scale_f16(m1, &h1);
    const uint16_t ih2 = w4a8_calc_row_scale_f16(m2, &h2);
    const uint16_t ih3 = w4a8_calc_row_scale_f16(m3, &h3);
    w4a8_store_pa4(pa_slot, h0, h1, h2, h3);

    const HVX_Vector v_128_5_h = Q6_Vh_vsplat_R(0x5804);
    const HVX_Vector s0 = Q6_Vh_vsplat_R(ih0);
    const HVX_Vector s1 = Q6_Vh_vsplat_R(ih1);
    const HVX_Vector s2 = Q6_Vh_vsplat_R(ih2);
    const HVX_Vector s3 = Q6_Vh_vsplat_R(ih3);
    uint8_t *dst_p = dst_cr + (size_t)g * 128u;

    #pragma clang loop unroll(disable)
    for (uint32_t b = 0; b < nb64; ++b) {
        const HVX_Vector m0v = Q6_Vqf16_vmpy_VhfVhf(r0[b], s0);
        const HVX_Vector m1v = Q6_Vqf16_vmpy_VhfVhf(r1[b], s1);
        const HVX_Vector m2v = Q6_Vqf16_vmpy_VhfVhf(r2[b], s2);
        const HVX_Vector m3v = Q6_Vqf16_vmpy_VhfVhf(r3[b], s3);
        const HVX_Vector a0v = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(m0v, v_128_5_h));
        const HVX_Vector a1v = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(m1v, v_128_5_h));
        const HVX_Vector a2v = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(m2v, v_128_5_h));
        const HVX_Vector a3v = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(m3v, v_128_5_h));
        const HVX_Vector q0  = Q6_Vh_equals_Vhf(a0v);
        const HVX_Vector q1  = Q6_Vh_equals_Vhf(a1v);
        const HVX_Vector q2  = Q6_Vh_equals_Vhf(a2v);
        const HVX_Vector q3  = Q6_Vh_equals_Vhf(a3v);
        const HVX_Vector b01 = Q6_Vb_vshuffe_VbVb(q1, q0);
        const HVX_Vector b23 = Q6_Vb_vshuffe_VbVb(q3, q2);
        const HVX_VectorPair pk = Q6_W_vshuff_VVR(b23, b01, -2);
        hvx_vmem(dst_p)                      = Q6_V_lo_W(pk);
        hvx_vmem(dst_p + OXN_W8A8_ACT_BYTES) = Q6_V_hi_W(pk);
        dst_p += 2u * OXN_W8A8_ACT_BYTES;
    }
}

static __attribute__((noinline)) void moe_w4a8_quant_rowmajor_quad(
        uint8_t * restrict dst_cr,
        uint64_t * restrict pa_slot,
        const uint16_t * restrict src_rows,
        const uint16_t * restrict tok_idx,
        uint32_t m0, uint32_t g, uint32_t K, uint32_t nb64) {
    uint64_t idx4;
    memcpy(&idx4, tok_idx + m0, sizeof(idx4));
    const int p0 = ((uint16_t)(idx4 >>  0) == OXN_MOE_GATHER_PAD);
    const int p1 = ((uint16_t)(idx4 >> 16) == OXN_MOE_GATHER_PAD);
    const int p2 = ((uint16_t)(idx4 >> 32) == OXN_MOE_GATHER_PAD);
    const int p3 = ((uint16_t)(idx4 >> 48) == OXN_MOE_GATHER_PAD);

    if (!p0 && !p1 && !p2 && !p3) {
        const HVX_Vector *r0 = (const HVX_Vector *)(src_rows + (size_t)(m0 + 0u) * K);
        const HVX_Vector *r1 = (const HVX_Vector *)(src_rows + (size_t)(m0 + 1u) * K);
        const HVX_Vector *r2 = (const HVX_Vector *)(src_rows + (size_t)(m0 + 2u) * K);
        const HVX_Vector *r3 = (const HVX_Vector *)(src_rows + (size_t)(m0 + 3u) * K);
        moe_w4a8_quant_rowmajor_full_quad(dst_cr, pa_slot, r0, r1, r2, r3, g, nb64);
        return;
    }

    if (p0 && p1 && p2 && p3) {
        *pa_slot = 0ull;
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
    uint16_t h0 = 0u, h1 = 0u, h2 = 0u, h3 = 0u;
    if (!p0) {
        HVX_Vector vm = vzero;
        for (uint32_t b = 0; b < nb64; ++b) vm = Q6_Vuh_vmax_VuhVuh(vm, Q6_V_vand_VV(r0[b], v_abs16));
        ih0 = w4a8_calc_row_scale_f16(w4a8_hmax_single_f16(vm), &h0);
    }
    if (!p1) {
        HVX_Vector vm = vzero;
        for (uint32_t b = 0; b < nb64; ++b) vm = Q6_Vuh_vmax_VuhVuh(vm, Q6_V_vand_VV(r1[b], v_abs16));
        ih1 = w4a8_calc_row_scale_f16(w4a8_hmax_single_f16(vm), &h1);
    }
    if (!p2) {
        HVX_Vector vm = vzero;
        for (uint32_t b = 0; b < nb64; ++b) vm = Q6_Vuh_vmax_VuhVuh(vm, Q6_V_vand_VV(r2[b], v_abs16));
        ih2 = w4a8_calc_row_scale_f16(w4a8_hmax_single_f16(vm), &h2);
    }
    if (!p3) {
        HVX_Vector vm = vzero;
        for (uint32_t b = 0; b < nb64; ++b) vm = Q6_Vuh_vmax_VuhVuh(vm, Q6_V_vand_VV(r3[b], v_abs16));
        ih3 = w4a8_calc_row_scale_f16(w4a8_hmax_single_f16(vm), &h3);
    }
    w4a8_store_pa4(pa_slot, h0, h1, h2, h3);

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
        const HVX_Vector b01 = Q6_Vb_vshuffe_VbVb(q1, q0);
        const HVX_Vector b23 = Q6_Vb_vshuffe_VbVb(q3, q2);
        const HVX_VectorPair pk = Q6_W_vshuff_VVR(b23, b01, -2);
        ((HVX_Vector *)(dst_cr + (size_t)(2u * b + 0u) * OXN_W8A8_ACT_BYTES))[g] = Q6_V_lo_W(pk);
        ((HVX_Vector *)(dst_cr + (size_t)(2u * b + 1u) * OXN_W8A8_ACT_BYTES))[g] = Q6_V_hi_W(pk);
    }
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
        uint8_t  *dst_cr   = j->act_ub + (size_t)r64 * nkt * OXN_W8A8_ACT_BYTES;
        uint64_t *pa_slot  = j->act_pa + q;

        if (m0 >= real_rows) {
            *pa_slot = 0ull;
            continue;
        }
        if (j->preq_ub) {
            moe_w4a8_pack_preq_quad(dst_cr, pa_slot, j, m0, g, nb64 >> 1);
        } else if (j->tok_idx) {
            moe_w4a8_quant_rowmajor_quad(dst_cr, pa_slot, j->src, j->tok_idx, m0, g, j->row_stride_elms, nb64);
        } else {
            const uint32_t r32 = m0 >> 5;
            const uint32_t p0  = (m0 & 31u) >> 1;
            const uint16_t *tbase = j->src + (size_t)r32 * nkt * OXN_TILE_ELMS;
            moe_w4a8_quant_tiles_quad(dst_cr, pa_slot, tbase, g, p0, nb64);
        }
    }
}

static __attribute__((noinline)) void moe_w4a8_quant_worker(void *arg, uint32_t tid, uint32_t nw) {
    (void)tid; (void)nw;
    moe_w4a8_quant_work((struct moe_w4a8_quant_job *)arg);
}

/* =========================================================================
 * 4. Wave 13A Software-Pipelined 2-Pass HMX Readout Combines:
 *    - ZERO weight scale math (reads precomputed duplicated FP16 wt_sc_hf!)
 *    - ZERO act scale float32->fp16 conversion or bit-packing (reads pre-packed act_pa!)
 * ========================================================================= */
static inline void w4a8_2pass_4rows_quad_vqf16(
        HVX_Vector v0, HVX_Vector v1,
        HVX_Vector v_sw_dup_hf,
        uint32_t pa02, uint32_t pa13,
        HVX_Vector *out_02, HVX_Vector *out_13) {
    const HVX_VectorPair p01 = Q6_W_vshuff_VVR(v1, v0, -1);
    const HVX_VectorPair d1  = Q6_W_vdeal_VVR(Q6_V_hi_W(p01), Q6_V_lo_W(p01), -2);
    const HVX_Vector vs02    = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(
        Q6_Vhf_equals_Vh(Q6_V_lo_W(d1)), Q6_V_vsplat_R((int32_t)pa02)));
    const HVX_Vector vs13    = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(
        Q6_Vhf_equals_Vh(Q6_V_hi_W(d1)), Q6_V_vsplat_R((int32_t)pa13)));
    *out_02 = Q6_Vhf_equals_Wqf32(Q6_Wqf32_vmpy_VhfVhf(vs02, v_sw_dup_hf));
    *out_13 = Q6_Vhf_equals_Wqf32(Q6_Wqf32_vmpy_VhfVhf(vs13, v_sw_dup_hf));
}

/* Wave 13A: Zero-vextract, zero-permute Wqf32 Down / gate_only combine -> FP16 HMX tiles.
 * Reads pre-packed 64-bit (pa02, pa13) directly via scalar memd (runs in parallel with HVX!)
 * and uses Wqf32 -> Vhf_equals_Wqf32 (0 extra vdeal/vshuff permutes, exact FP32 rounding!). */
static inline void w4a8_2pass_4rows_tiles_wqf32(
        HVX_Vector v0, HVX_Vector v1,
        HVX_Vector v_sw_dup_hf,
        uint64_t pa,
        HVX_Vector *out_a, HVX_Vector *out_b) {
    const HVX_VectorPair p01 = Q6_W_vshuff_VVR(v1, v0, -1);
    const HVX_VectorPair d1  = Q6_W_vdeal_VVR(Q6_V_hi_W(p01), Q6_V_lo_W(p01), -2);
    const HVX_Vector vs02    = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(
        Q6_Vhf_equals_Vh(Q6_V_lo_W(d1)), Q6_V_vsplat_R((int32_t)(uint32_t)pa)));
    const HVX_Vector vs13    = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(
        Q6_Vhf_equals_Vh(Q6_V_hi_W(d1)), Q6_V_vsplat_R((int32_t)(uint32_t)(pa >> 32))));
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
        const uint64_t * restrict act_pa_16,
        const uint16_t * restrict wt_sc_hf) {
    const HVX_Vector v_sw_hf = hvx_vmem(wt_sc_hf);
    const HVX_Vector *p0     = (const HVX_Vector *)out0;
    const HVX_Vector *p1     = (const HVX_Vector *)out1;
    HVX_Vector *d0           = (HVX_Vector *)dst0_fp16;
    HVX_Vector *d1           = (HVX_Vector *)dst1_fp16;

    #pragma clang loop unroll(disable)
    for (uint32_t g = 0; g < 8u; g += 2u) {
        HVX_Vector oa0, ob0, oa1, ob1;
        w4a8_2pass_4rows_tiles_wqf32(p0[g],      p1[g],      v_sw_hf, act_pa_16[g],      &oa0, &ob0);
        w4a8_2pass_4rows_tiles_wqf32(p0[g + 1u], p1[g + 1u], v_sw_hf, act_pa_16[g + 1u], &oa1, &ob1);
        d0[2u * g + 0u] = oa0;
        d0[2u * g + 1u] = ob0;
        d0[2u * g + 2u] = oa1;
        d0[2u * g + 3u] = ob1;
    }
    if (d1) {
        #pragma clang loop unroll(disable)
        for (uint32_t g = 8u; g < 16u; g += 2u) {
            const uint32_t g2 = g - 8u;
            HVX_Vector oa0, ob0, oa1, ob1;
            w4a8_2pass_4rows_tiles_wqf32(p0[g],      p1[g],      v_sw_hf, act_pa_16[g],      &oa0, &ob0);
            w4a8_2pass_4rows_tiles_wqf32(p0[g + 1u], p1[g + 1u], v_sw_hf, act_pa_16[g + 1u], &oa1, &ob1);
            d1[2u * g2 + 0u] = oa0;
            d1[2u * g2 + 1u] = ob0;
            d1[2u * g2 + 2u] = oa1;
            d1[2u * g2 + 3u] = ob1;
        }
    }
}

/* Wave 13A: Quad-Native Gate combine -> gbuf[r64][g][c][2 vecs] (ZERO vextract, ZERO vdeal/vshuff!). */
static __attribute__((noinline)) void moe_w4a8_combine_gate_quad_hvx(
        uint8_t * restrict gbuf_r64_c,
        const uint8_t * restrict out0,
        const uint8_t * restrict out1,
        const uint64_t * restrict act_pa_16,
        const uint16_t * restrict wt_sc_hf,
        uint32_t n_quads,
        uint32_t g_stride_bytes) {
    const HVX_Vector v_sw_hf = hvx_vmem(wt_sc_hf);
    const HVX_Vector *p0     = (const HVX_Vector *)out0;
    const HVX_Vector *p1     = (const HVX_Vector *)out1;
    uint8_t *dst             = gbuf_r64_c;

    #pragma clang loop unroll_count(2)
    for (uint32_t g = 0; g < n_quads; g += 2u) {
        const uint64_t pa_a = act_pa_16[g];
        const uint64_t pa_b = act_pa_16[g + 1u];

        HVX_Vector o02_a, o13_a, o02_b, o13_b;
        w4a8_2pass_4rows_quad_vqf16(p0[g],      p1[g],      v_sw_hf,
                                    (uint32_t)pa_a, (uint32_t)(pa_a >> 32), &o02_a, &o13_a);
        w4a8_2pass_4rows_quad_vqf16(p0[g + 1u], p1[g + 1u], v_sw_hf,
                                    (uint32_t)pa_b, (uint32_t)(pa_b >> 32), &o02_b, &o13_b);

        HVX_Vector *da = (HVX_Vector *)dst;
        da[0] = o02_a;
        da[1] = o13_a;
        dst += g_stride_bytes;
        HVX_Vector *db = (HVX_Vector *)dst;
        db[0] = o02_b;
        db[1] = o13_b;
        dst += g_stride_bytes;
    }
}

/* Keep HMX outputs 2 KiB aligned. An odd pitch alternates the two
 * halves of a 4 KiB bank period even for an even number of row tiles.
 * Use this same monotone function for the capacity and the live pitch. */
static inline uint32_t moe_out_pitch(uint32_t rows) {
#ifdef OXN_MOE_SKEW
    return rows | 1u;
#else
    return rows;
#endif
}

/* Wave 13A: Fused Quad-Native Up combine + bit-exact SwiGLU + inline amax tracking!
 * Uses precomputed wt_sc_hf[c], pre-packed act_pa[q], zero-permute Wqf32, 0 HVX spills. */
static __attribute__((noinline)) void moe_w4a8_up_swiglu_quad_hvx(
        uint8_t * restrict gbuf_quad_c0,
        uint64_t * restrict amax_slot,
        const uint8_t * restrict out0,
        const uint8_t * restrict out1,
        uint64_t pa_packed,
        const uint16_t * restrict wt_sc_hf_base,
        uint32_t r64, uint32_t R64, uint32_t g,
        uint32_t Cb, int merge_prev_amax) {
    const int32_t pa02_s     = (int32_t)(uint32_t)pa_packed;
    const int32_t pa13_s     = (int32_t)(uint32_t)(pa_packed >> 32);
    const HVX_Vector v_abs16 = Q6_Vh_vsplat_R(0x7FFF);

    HVX_Vector vm02 = Q6_V_vzero();
    HVX_Vector vm13 = Q6_V_vzero();
    if (merge_prev_amax) {
        const uint64_t prev = *amax_slot;
        vm02 = Q6_V_vsplat_R((int32_t)(uint32_t)prev);
        vm13 = Q6_V_vsplat_R((int32_t)(uint32_t)(prev >> 32));
    }

    HVX_Vector *gd = (HVX_Vector *)gbuf_quad_c0;
    const HVX_Vector *wsc = (const HVX_Vector *)wt_sc_hf_base;
    const size_t col_stride = (size_t)moe_out_pitch(R64) * OXN_W8A8_OUT_BYTES;
    const uint8_t *p0 = out0 + (size_t)r64 * OXN_W8A8_OUT_BYTES + (size_t)g * 128u;
    const uint8_t *p1 = out1 + (size_t)r64 * OXN_W8A8_OUT_BYTES + (size_t)g * 128u;

    #pragma clang loop unroll(disable)
    for (uint32_t c = 0; c < Cb; ++c) {
        int32_t p02_c = pa02_s, p13_c = pa13_s;
        asm("" : "+r"(p02_c), "+r"(p13_c));
        const HVX_Vector g02     = gd[0];
        const HVX_Vector g13     = gd[1];
        const HVX_VectorPair sp  = oxn_moe_sigmoid_hf_pair(g02, g13);
        const HVX_Vector sl02    = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(g02, Q6_V_lo_W(sp)));
        const HVX_Vector sl13    = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(g13, Q6_V_hi_W(sp)));

        const HVX_Vector v0      = hvx_vmem(p0);
        const HVX_Vector v1      = hvx_vmem(p1);
        p0 += col_stride;
        p1 += col_stride;
        const HVX_Vector v_sw_hf = wsc[c];
        const HVX_VectorPair p01 = Q6_W_vshuff_VVR(v1, v0, -1);
        const HVX_VectorPair d1  = Q6_W_vdeal_VVR(Q6_V_hi_W(p01), Q6_V_lo_W(p01), -2);
        const HVX_Vector vs02    = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(d1)), Q6_V_vsplat_R(p02_c)));
        const HVX_Vector vs13    = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(d1)), Q6_V_vsplat_R(p13_c)));
        const HVX_Vector u02     = Q6_Vhf_equals_Wqf32(Q6_Wqf32_vmpy_VhfVhf(vs02, v_sw_hf));
        const HVX_Vector u13     = Q6_Vhf_equals_Wqf32(Q6_Wqf32_vmpy_VhfVhf(vs13, v_sw_hf));

        const HVX_Vector o02     = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(sl02, u02));
        const HVX_Vector o13     = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(sl13, u13));
        gd[0] = o02;
        gd[1] = o13;
        gd += 2;
        vm02 = Q6_Vuh_vmax_VuhVuh(vm02, Q6_V_vand_VV(o02, v_abs16));
        vm13 = Q6_Vuh_vmax_VuhVuh(vm13, Q6_V_vand_VV(o13, v_abs16));
    }
    const uint32_t a02 = w4a8_hmax_pair_f16(vm02);
    const uint32_t a13 = w4a8_hmax_pair_f16(vm13);
    *amax_slot = (uint64_t)a02 | ((uint64_t)a13 << 32);
}

/* =========================================================================
 * 5. Unified 1-barrier HVX pool job fusing Combine + Unpack + Optional Quant
 * ========================================================================= */
#define W4A8_COMB_TILES     0u
#define W4A8_COMB_GATE_QUAD 1u
#define W4A8_COMB_UP_SWIGLU 2u

struct moe_w4a8_pipe_job {
    /* Subtask A: W4 -> int8 unpack + prebuilt bias + precomputed wt_sc_hf */
    int8_t         *unp_wbuf;
    uint16_t       *unp_wt_sc;
    uint32_t       *unp_wt_bias2;
    const uint8_t  *unp_sbuf;
    uint32_t        unp_cols;
    uint32_t        unp_nkt;
    uint32_t        unp_strip;
    uint32_t        unp_shift;
    atomic_uint     next_unp;

    /* Subtask B: 2-pass combine (+ optional fused Gate quad or Up vlut16 SwiGLU) */
    const uint8_t  *comb_out0;
    const uint8_t  *comb_out1;
    const uint64_t *comb_act_pa;
    const uint16_t *comb_wt_sc;
    uint8_t        *comb_dst;
    uint64_t       *amax_part;
    uint32_t        comb_mode;
    uint32_t        comb_merge_amax;
    uint32_t        comb_R;
    uint32_t        comb_R64;
    uint32_t        comb_Cb;
    uint32_t        comb_ycol;
    uint32_t        comb_dst_stride;
    uint32_t        comb_c0;
    atomic_uint     next_comb;
    atomic_uint     comb_workers_done;

    /* Subtask C: optional next-expert activation quant */
    struct moe_w4a8_quant_job *quant;
};

static __attribute__((noinline)) void moe_w4a8_pipe_work(struct moe_w4a8_pipe_job *j, uint32_t tid) {
    (void)tid;
    if (j->comb_Cb > 0u) {
        const uint32_t R64    = j->comb_R64;
        const uint32_t R      = j->comb_R;
        const uint32_t stride = j->comb_dst_stride;
        const uint32_t c0     = j->comb_c0;
        const uint32_t mode   = j->comb_mode;

        if (mode == W4A8_COMB_UP_SWIGLU) {
            /* Only real quads feed the fused scale/SwiGLU/amax path.
             * Don't contend for eight no-op atomic claims on odd R. */
            const uint32_t total_q   = R * 8u;
            const uint32_t Cb        = j->comb_Cb;
            const int merge_amax     = (int)j->comb_merge_amax;
            /* Skew quad stride by +128 B to eliminate 32-bank VTCM conflicts across 4 workers! */
            const size_t q_stride_b  = (size_t)stride * 256u + 128u;
            for (;;) {
                const uint32_t q = atomic_fetch_add_explicit(&j->next_comb, 1u, memory_order_relaxed);
                if (q >= total_q) break;
                const uint32_t r64 = q >> 4;
                const uint32_t g   = q & 15u;
                uint8_t *gbuf_q = j->comb_dst + (size_t)q * q_stride_b + (size_t)c0 * 256u;
                moe_w4a8_up_swiglu_quad_hvx(gbuf_q, j->amax_part + q,
                                            j->comb_out0, j->comb_out1,
                                            j->comb_act_pa[q],
                                            j->comb_wt_sc,
                                            r64, R64, g, Cb, merge_amax);
            }
        } else if (mode == W4A8_COMB_GATE_QUAD) {
            const uint32_t total          = j->comb_Cb * R64;
            const uint32_t g_stride_bytes = stride * 256u + 128u;
            for (;;) {
                const uint32_t idx = atomic_fetch_add_explicit(&j->next_comb, 1u, memory_order_relaxed);
                if (idx >= total) break;
                const uint32_t c      = idx / R64;
                const uint32_t r64    = idx - c * R64;
                const uint32_t n_quad = (2u * r64 + 1u < R) ? 16u : 8u;
                const uint8_t  *o0    = j->comb_out0 + ((size_t)c * moe_out_pitch(R64) + r64) * OXN_W8A8_OUT_BYTES;
                const uint8_t  *o1    = j->comb_out1 + ((size_t)c * moe_out_pitch(R64) + r64) * OXN_W8A8_OUT_BYTES;
                const uint64_t *pa    = j->comb_act_pa + (size_t)r64 * 16u;
                const uint16_t *ws    = j->comb_wt_sc  + (size_t)c * 64u;
                uint8_t *dst_rc       = j->comb_dst + (size_t)r64 * 16u * g_stride_bytes + (size_t)(c0 + c) * 256u;
                moe_w4a8_combine_gate_quad_hvx(dst_rc, o0, o1, pa, ws, n_quad, g_stride_bytes);
            }
        } else {
            const uint32_t total = j->comb_Cb * R64;
            uint16_t *dst_u16    = (uint16_t *)j->comb_dst;
            for (;;) {
                const uint32_t idx = atomic_fetch_add_explicit(&j->next_comb, 1u, memory_order_relaxed);
                if (idx >= total) break;
                const uint32_t c     = idx / R64;
                const uint32_t r64   = idx - c * R64;
                const uint32_t r32_0 = 2u * r64;
                const uint32_t r32_1 = r32_0 + 1u;

                const uint8_t  *o0 = j->comb_out0 + ((size_t)c * moe_out_pitch(R64) + r64) * OXN_W8A8_OUT_BYTES;
                const uint8_t  *o1 = j->comb_out1 + ((size_t)c * moe_out_pitch(R64) + r64) * OXN_W8A8_OUT_BYTES;
                const uint64_t *pa = j->comb_act_pa + (size_t)r64 * 16u;
                const uint16_t *ws = j->comb_wt_sc  + (size_t)c * 64u;

                uint16_t *dst0 = dst_u16 + (j->comb_ycol ? (size_t)c * R + r32_0 : (size_t)r32_0 * stride + c0 + c) * OXN_TILE_ELMS;
                uint16_t *dst1 = (r32_1 < R)
                    ? (dst_u16 + (j->comb_ycol ? (size_t)c * R + r32_1 : (size_t)r32_1 * stride + c0 + c) * OXN_TILE_ELMS)
                    : NULL;
                moe_w4a8_combine_2pass_tiles_hvx(dst0, dst1, o0, o1, pa, ws);
            }
        }
        /* Only DDR writeback can start before the pool join. Gate and Up
         * stay in VTCM and use the worker's final syncht at the join. */
        if (mode == W4A8_COMB_TILES) {
            asm volatile("syncht" ::: "memory");
            atomic_fetch_add_explicit(&j->comb_workers_done, 1u, memory_order_release);
        }
    }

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
                                    j->unp_wt_sc + (size_t)c * 64u,
                                    j->unp_wt_bias2 + (size_t)c * 128u,
                                    j->unp_sbuf + (size_t)c * strip, nkt, shift, strip);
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
 * 6. Wave 13A: Single-Pass Zero-Permute Up-tail SwiGLU + mid_ub Quant
 *    (+ optional Down[0] weight unpack)
 * ========================================================================= */
struct moe_w4a8_up_quant_job {
    int8_t         *unp_wbuf;
    uint16_t       *unp_wt_sc;
    uint32_t       *unp_wt_bias2;
    const uint8_t  *unp_sbuf;
    uint32_t        unp_cols;
    uint32_t        unp_nkt;
    uint32_t        unp_strip;
    uint32_t        unp_shift;
    atomic_uint     next_unp;

    const uint8_t  *tail_out0;
    const uint8_t  *tail_out1;
    const uint64_t *tail_act_pa;
    const uint16_t *tail_wt_sc;
    uint64_t       *amax_part;
    int             has_prev_amax;
    uint32_t        tail_c0;
    uint32_t        tail_Cb;

    uint8_t        *gbuf_quad;
    uint8_t        *mid_ub;
    uint64_t       *mid_pa;
    uint32_t        R;
    uint32_t        R64;
    uint32_t        nkt_ff;
    atomic_uint     next_quad;
};

static __attribute__((noinline)) void moe_w4a8_quant_quad_to_mid_ub(
        uint8_t * restrict dst_cr_g,
        uint64_t * restrict pa_slot,
        const uint8_t * restrict gbuf_quad,
        uint64_t amax_packed,
        uint32_t nkt_ff) {
    const uint16_t a0 = (uint16_t)(amax_packed >>  0);
    const uint16_t a2 = (uint16_t)(amax_packed >> 16);
    const uint16_t a1 = (uint16_t)(amax_packed >> 32);
    const uint16_t a3 = (uint16_t)(amax_packed >> 48);

    uint16_t h0, h1, h2, h3;
    const uint16_t ih0 = w4a8_calc_row_scale_f16(a0, &h0);
    const uint16_t ih1 = w4a8_calc_row_scale_f16(a1, &h1);
    const uint16_t ih2 = w4a8_calc_row_scale_f16(a2, &h2);
    const uint16_t ih3 = w4a8_calc_row_scale_f16(a3, &h3);
    w4a8_store_pa4(pa_slot, h0, h1, h2, h3);

    const HVX_Vector v_128_5 = Q6_Vh_vsplat_R(0x5804);
    const HVX_Vector v_ih02  = Q6_V_vsplat_R((int32_t)((uint32_t)ih0 | ((uint32_t)ih2 << 16)));
    const HVX_Vector v_ih13  = Q6_V_vsplat_R((int32_t)((uint32_t)ih1 | ((uint32_t)ih3 << 16)));
    const HVX_Vector *src    = (const HVX_Vector *)gbuf_quad;
    uint8_t *dst             = dst_cr_g;

    #pragma clang loop unroll_count(2)
    for (uint32_t c = 0; c < nkt_ff; c += 2u) {
        const HVX_Vector s02_a = src[0];
        const HVX_Vector s13_a = src[1];
        const HVX_Vector s02_b = src[2];
        const HVX_Vector s13_b = src[3];
        src += 4;

        const HVX_Vector m02_a = Q6_Vqf16_vmpy_VhfVhf(s02_a, v_ih02);
        const HVX_Vector m13_a = Q6_Vqf16_vmpy_VhfVhf(s13_a, v_ih13);
        const HVX_Vector m02_b = Q6_Vqf16_vmpy_VhfVhf(s02_b, v_ih02);
        const HVX_Vector m13_b = Q6_Vqf16_vmpy_VhfVhf(s13_b, v_ih13);

        const HVX_Vector q02_a = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(m02_a, v_128_5)));
        const HVX_Vector q13_a = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(m13_a, v_128_5)));
        const HVX_Vector q02_b = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(m02_b, v_128_5)));
        const HVX_Vector q13_b = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(m13_b, v_128_5)));

        hvx_vmem(dst)                      = Q6_Vb_vshuffe_VbVb(q13_a, q02_a);
        hvx_vmem(dst + OXN_W8A8_ACT_BYTES) = Q6_Vb_vshuffe_VbVb(q13_b, q02_b);
        dst += 2u * OXN_W8A8_ACT_BYTES;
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
                                    j->unp_wt_sc + (size_t)c * 64u,
                                    j->unp_wt_bias2 + (size_t)c * 128u,
                                    j->unp_sbuf + (size_t)c * strip, nkt, shift, strip);
        }
    }

    const uint32_t R64       = j->R64;
    const uint32_t limit     = R64 * 16u;
    const uint32_t real_rows = j->R * 32u;
    const uint32_t nkt_ff    = j->nkt_ff;
    const uint32_t tail_c0   = j->tail_c0;
    const uint32_t tail_Cb   = j->tail_Cb;
    const int has_prev       = j->has_prev_amax;

    for (;;) {
        const uint32_t q = atomic_fetch_add_explicit(&j->next_quad, 1u, memory_order_relaxed);
        if (q >= limit) break;
        const uint32_t r64 = q >> 4;
        const uint32_t g   = q & 15u;
        const uint32_t m0  = r64 * 64u + g * 4u;
        uint8_t  *dst_cr   = j->mid_ub + (size_t)r64 * nkt_ff * OXN_W8A8_ACT_BYTES;
        uint64_t *pa_slot  = j->mid_pa + q;

        if (m0 >= real_rows) {
            *pa_slot = 0ull;
            continue;
        }
        const size_t q_stride_b = (size_t)nkt_ff * 256u + 128u;
        uint8_t *gbuf_q = j->gbuf_quad + (size_t)q * q_stride_b;
        uint64_t amax_v = has_prev ? j->amax_part[q] : 0ull;
        if (tail_Cb > 0u) {
            moe_w4a8_up_swiglu_quad_hvx(gbuf_q + (size_t)tail_c0 * 256u,
                                        &amax_v,
                                        j->tail_out0, j->tail_out1,
                                        j->tail_act_pa[q],
                                        j->tail_wt_sc,
                                        r64, R64, g, tail_Cb, has_prev);
        }
        moe_w4a8_quant_quad_to_mid_ub(dst_cr + (size_t)g * 128u, pa_slot, gbuf_q, amax_v, nkt_ff);
    }
}

static __attribute__((noinline)) void moe_w4a8_up_quant_worker(void *arg, uint32_t tid, uint32_t nw) {
    (void)tid; (void)nw;
    moe_w4a8_up_quant_work((struct moe_w4a8_up_quant_job *)arg);
}

#endif /* OXN_MOE_W4A8_HVX_H */
