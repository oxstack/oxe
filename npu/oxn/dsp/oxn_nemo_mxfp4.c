/* SPDX-License-Identifier: MIT
 * OXN_OP_NEMO_MXFP4_MOE (op 27): exact in-VTCM HVX E2M1 -> FP16 unpack
 * followed by FP16 HMX systolic W1 -> soft-clamped ReLU^2 -> W2 MoE kernel
 * for NemoChonk-Nano-95B on Hexagon v73.
 *
 * Design notes:
 *   - ZERO host repacking: streams packed MXFP4 directly from DDR via UDMA.
 *   - ZERO weight quantization error: every E2M1 nibble maps to an exact FP16
 *     value via Q6_Wh_vlut16_VbVhI and scales by exact UE8M0 2^(e-127).
 *   - Zero-overflow safety: tracks finite activation magnitude (x_max/h_max) and
 *     per-32-col-tile max UE8M0 exponent (ignoring reserved e=255 -> 0), then
 *     pre-scales activations and/or weights by exact powers of 2 so every W1/W2
 *     dot product stays < 32,768 before HMX FP16 store and restores 2^shift in
 *     FP32 inside ReLU^2 (W1) or Y epilogue (W2).
 *   - Double-buffered packed and expanded column strips. DMA of the next
 *     strip overlaps HVX expansion and HMX consumes the previous tile bank.
 *   - Zero HVX instructions on T0 (enforced by open_abi/audit.py).
 */
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "dma-queue.h"
#include "hvx-base.h"
#include "oxn_hvx_pool.h"
#include "oxn_nemo_mxfp4.h"
#include "../common/oxn_tiles.h"
#include "hmx-utils.h"

static inline uint64_t nemo_cycles(void) {
    uint64_t c;
    __asm__ __volatile__(" %0 = c15:14\n" : "=r"(c));
    return c;
}

static inline uint64_t nemo_wait_seq(dma_queue *dq, uint32_t *popped, uint32_t seq) {
    if (*popped > seq) return 0;
    const uint64_t t0 = nemo_cycles();
    while (*popped <= seq) {
        dma_queue_pop(dq);
        (*popped)++;
    }
    return nemo_cycles() - t0;
}

static inline int nemo_push_1d(dma_queue *dq, uint32_t *pushed, uint32_t *popped,
                               uint64_t *wait_cycles, uint8_t *dst, const uint8_t *src,
                               uint32_t bytes, uint32_t *out_seq) {
    if (bytes == 0u || bytes > 0x00F00000u) return -1;
    const uint32_t cap = dma_queue_capacity(dq);
    if (cap > 4u && (*pushed - *popped) >= cap - 2u) {
        *wait_cycles += nemo_wait_seq(dq, popped, *popped);
    }
    if (!dma_queue_push(dq, dma_make_data(dst, src), bytes, bytes, bytes, 1)) return -1;
    *out_seq = (*pushed)++;
    return 0;
}

/* A packed strip always starts at local column zero. Transposed W2 stores
 * its scales and codes in distinct planes, each with a full-matrix stride.
 * Account for each queued transfer separately so failures drain correctly. */
static inline int nemo_push_strip(dma_queue *dq, uint32_t *pushed, uint32_t *popped,
                                  uint64_t *wait, uint8_t *dst, const uint8_t *src,
                                  uint32_t ot, uint32_t block, uint32_t out_tiles,
                                  uint32_t reduction_tiles, int transpose, uint32_t *seq) {
    const uint32_t count = out_tiles - ot < block ? out_tiles - ot : block;
    const uint32_t width = count * 32u;
    if (!transpose) {
        const uint32_t stride = reduction_tiles * 17u;
        return nemo_push_1d(dq, pushed, popped, wait, dst, src + ot * 32u * stride,
                            width * stride, seq);
    }
    const uint32_t cap = dma_queue_capacity(dq);
    if (cap < 2u) return -1;
    while (*pushed - *popped > cap - 2u)
        *wait += nemo_wait_seq(dq, popped, *popped);
    const uint32_t pitch = out_tiles * 32u;
    if (!dma_queue_push(dq, dma_make_data(dst, src + ot * 32u),
                        width, pitch, width, reduction_tiles)) return -1;
    *seq = (*pushed)++;
    dst += width * reduction_tiles;
    src += pitch * reduction_tiles;
    if (!dma_queue_push(dq, dma_make_data(dst, src + ot * 16u),
                        width / 2u, pitch / 2u, width / 2u, reduction_tiles * 32u)) return -1;
    *seq = (*pushed)++;
    return 0;
}

static inline uint32_t nemo_f32_pow2_bits(uint32_t shift) {
    /* shift in [0..127] -> exact IEEE binary32 2^shift. */
    return (127u + shift) << 23;
}

static inline float nemo_f32_pow2(uint32_t shift) {
    union { uint32_t u; float f; } c = { nemo_f32_pow2_bits(shift) };
    return c.f;
}

static inline uint32_t nemo_hvx_max_h16_abs(HVX_Vector v) {
    v = Q6_Vh_vmax_VhVh(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vh_vmax_VhVh(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vh_vmax_VhVh(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vh_vmax_VhVh(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vh_vmax_VhVh(v, Q6_V_vror_VR(v, 4));
    v = Q6_Vh_vmax_VhVh(v, Q6_V_vror_VR(v, 2));
    return (uint32_t)Q6_R_vextract_VR(v, 0) & 0xffffu;
}

static inline int32_t nemo_act_exp_hi(uint32_t act_max_h) {
    /* Exact integer ceil(log2(act_max)) for finite FP16 magnitude in [1..0x7bff]. */
    const uint32_t exp_f = (act_max_h >> 10) & 0x1fu;
    if (exp_f == 0u) return -14; /* subnormal <= 2^-14 */
    return (int32_t)exp_f - 15 + ((act_max_h & 0x03ffu) ? 1 : 0);
}

static inline uint32_t nemo_red_bits(uint32_t red_len) {
    return (red_len > 1u) ? (uint32_t)(32 - __builtin_clz(red_len - 1u)) : 0u;
}

static inline uint32_t nemo_calc_max_a_shift(uint32_t act_max_h) {
    if (act_max_h == 0u) return 0u;
    const int32_t e = nemo_act_exp_hi(act_max_h);
    return (e > 0) ? (uint32_t)e : 0u;
}

static inline uint32_t nemo_calc_e_cap(uint32_t act_max_h, uint32_t red_len) {
    /* Keep red_len * (act_max * 2^-max_a_shift) * 6 * 2^(e_eff - 127) < 32768.
     * Pre-scaling activations down by up to max_a_shift keeps act_max <= 1.0 (act_e_hi <= 0),
     * and w_shift handles any remaining exponent above e_cap so HMX acc.hf never saturates. */
    if (act_max_h == 0u) return 140u;
    const int32_t eff_act_e = nemo_act_exp_hi(act_max_h) - (int32_t)nemo_calc_max_a_shift(act_max_h);
    int32_t cap = 139 - eff_act_e - (int32_t)nemo_red_bits(red_len);
    if (cap > 140) cap = 140;
    if (cap < 0) cap = 0;
    return (uint32_t)cap;
}

static inline uint32_t nemo_calc_a_shift(uint32_t act_max_h, uint32_t red_len, uint32_t e_eff) {
    /* Minimum activation pre-scale 2^(-a_shift) so |dot| < 32768 inside HMX acc.hf. */
    if (act_max_h == 0u) return 0u;
    int32_t need = nemo_act_exp_hi(act_max_h) + (int32_t)nemo_red_bits(red_len) + (int32_t)e_eff - 139;
    if (need <= 0) return 0u;
    const uint32_t max_a = nemo_calc_max_a_shift(act_max_h);
    return ((uint32_t)need > max_a) ? max_a : (uint32_t)need;
}

struct nemo_scale_tiles_job {
    uint16_t *tiles;
    uint32_t  n_tiles;
    uint32_t  shift;
};

/* Exact IEEE-754 FP16 power-of-2 downscale (2^-shift, shift in 1..=16) before HMX dot. */
static __attribute__((noinline)) void nemo_mxfp4_scale_tiles_worker(void *arg, uint32_t tid, uint32_t nw) {
    struct nemo_scale_tiles_job *j = (struct nemo_scale_tiles_job *)arg;
    const uint16_t h_sc = (j->shift <= 14u)
        ? (uint16_t)((15u - j->shift) << 10)
        : (uint16_t)(1u << (24u - j->shift));
    const HVX_Vector v_sc = Q6_Vh_vsplat_R(h_sc);
    for (uint32_t idx = tid; idx < j->n_tiles; idx += nw) {
        HVX_Vector *d = (HVX_Vector *)(j->tiles + (size_t)idx * OXN_TILE_ELMS);
        for (uint32_t i = 0u; i < 16u; ++i) {
            const HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(d[i], v_sc);
            d[i] = Q6_Vhf_equals_Wqf32(p);
        }
    }
}

static inline int nemo_is_finite_f32(float v) {
    union { float f; uint32_t u; } c = { v };
    return (c.u & 0x7f800000u) != 0x7f800000u;
}

/* =========================================================================
 * Constant tables copied into VTCM header once per op (zero T0 HVX).
 * ========================================================================= */
static const uint16_t nemo_e2m1_lut_src[16] = {
    0x0000u, 0x3800u, 0x3c00u, 0x3e00u, 0x4000u, 0x4200u, 0x4400u, 0x4600u,
    0x8000u, 0xb800u, 0xbc00u, 0xbe00u, 0xc000u, 0xc200u, 0xc400u, 0xc600u,
};

/* Wave E48: 16-bin centered piecewise-quadratic g(x)^2 = (16 * tanh(x/16) / x)^2
 * (max_ulp <= 2 across all 65,536 IEEE FP16 inputs). */
static const uint16_t nemo_r2h_c0_src[16] = {
    0x4100u, 0x4780u, 0x4a40u, 0x4c60u, 0x4da0u, 0x4ee0u, 0x5010u, 0x50b0u,
    0x5150u, 0x51f0u, 0x5290u, 0x5330u, 0x53d0u, 0x5438u, 0x5488u, 0x54d8u,
};
static const uint16_t nemo_r2h_p0_src[16] = {
    0x3bdfu, 0x3af5u, 0x3999u, 0x3843u, 0x365cu, 0x34c3u, 0x333du, 0x319du,
    0x3072u, 0x2f2fu, 0x2de9u, 0x2cf1u, 0x2c30u, 0x2b30u, 0x2a3bu, 0x2974u,
};
static const uint16_t nemo_r2h_p1_src[16] = {
    0xa25cu, 0xa7c4u, 0xa879u, 0xa7d1u, 0xa5fdu, 0xa454u, 0xa228u, 0xa065u,
    0x9e5eu, 0x9cb4u, 0x9b18u, 0x9974u, 0x9845u, 0x96cdu, 0x9580u, 0x9481u,
};
static const uint16_t nemo_r2h_p2_src[16] = {
    0x98dcu, 0x9497u, 0x07d1u, 0x1180u, 0x11dbu, 0x10adu, 0x0eb8u, 0x0ca4u,
    0x0a5du, 0x0866u, 0x062cu, 0x046au, 0x0338u, 0x0264u, 0x01cfu, 0x0164u,
};
/* Exact IEEE-754 FP16 round-to-nearest-even subnormal mantissas for E2M1 nibbles:
 *   m0 (0x0400 >> r): {0.5, 1.0, 2.0, 4.0}
 *   m1 (0x0600 >> r): {1.5, 3.0, 6.0}
 * indexed by r = 1 - new_exp in [1..11] (entries 0 and 12..15 are 0). */
static const uint16_t nemo_sub_m0_src[16] = {
    0x0000u, 0x0200u, 0x0100u, 0x0080u, 0x0040u, 0x0020u, 0x0010u, 0x0008u,
    0x0004u, 0x0002u, 0x0001u, 0x0000u, 0x0000u, 0x0000u, 0x0000u, 0x0000u,
};
static const uint16_t nemo_sub_m1_src[16] = {
    0x0000u, 0x0300u, 0x0180u, 0x00c0u, 0x0060u, 0x0030u, 0x0018u, 0x000cu,
    0x0006u, 0x0003u, 0x0002u, 0x0001u, 0x0000u, 0x0000u, 0x0000u, 0x0000u,
};

static inline void nemo_init_lut64(uint16_t *dst64, const uint16_t *src16) {
    for (uint32_t i = 0; i < 64u; ++i) dst64[i] = 0u;
    for (uint32_t i = 0; i < 16u; ++i) dst64[2u * i] = src16[i];
}

/* Pure-HVX UE8M0 exponent -> duplicated signed exponent delta (e_eff - 127) and
 * active mask (0x0000 for reserved e == 255, else 0xffff). Zero QF16/FP16 rounding:
 * avoids HVX Q6_Vqf16_vmpy_VhfVhf / Q6_Vhf_equals_Vqf16 subnormal flushing and +/-1 ULP
 * artifacts so all 4096 (E2M1, UE8M0) combinations are bit-exact IEEE-754 FP16. */
static inline HVX_Vector nemo_hvx_ue8m0_delta(HVX_Vector v_e_bytes, uint32_t shift,
                                            HVX_Vector *out_active) {
    const HVX_Vector zero   = Q6_V_vzero();
    const HVX_Vector v_255  = Q6_Vh_vsplat_R(255u);
    const HVX_Vector v_127  = Q6_Vh_vsplat_R(127u);
    const HVX_Vector v_sh   = Q6_Vh_vsplat_R(shift);
    const HVX_Vector v_ffff = Q6_Vh_vsplat_R(0xffffu);
    /* Zero-extend bytes [0..31] -> halfwords [0..31] (sequential order). */
    const HVX_VectorPair up = Q6_Wuh_vzxt_Vub(v_e_bytes);
    const HVX_Vector e_h    = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_hi_W(up), Q6_V_lo_W(up), -2));
    const HVX_VectorPred is_255 = Q6_Q_vcmp_eq_VhVh(e_h, v_255);
    const HVX_Vector e_eff      = Q6_Vuh_vsub_VuhVuh_sat(e_h, v_sh);
    const HVX_Vector d_h        = Q6_Vh_vsub_VhVh(e_eff, v_127);
    const HVX_Vector act_h      = Q6_V_vmux_QVV(is_255, zero, v_ffff);
    *out_active = Q6_V_lo_W(Q6_W_vshuff_VVR(act_h, act_h, -2));
    return Q6_V_lo_W(Q6_W_vshuff_VVR(d_h, d_h, -2));
}

/* Exact IEEE-754 FP16 synthesis for E2M1_FP16 * 2^(e_eff - 127) (0-ULP, zero QF16). */
static inline HVX_Vector nemo_hvx_apply_scale(HVX_Vector base,
                                              HVX_Vector v_delta,
                                              HVX_Vector v_delta_sh,
                                              HVX_Vector v_active,
                                              HVX_Vector v_sub_m0,
                                              HVX_Vector v_sub_m1) {
    const HVX_Vector zero  = Q6_V_vzero();
    const HVX_Vector v_abs = Q6_Vh_vsplat_R(0x7fffu);
    const HVX_Vector v_sgn = Q6_Vh_vsplat_R(0x8000u);
    const HVX_Vector v_m1  = Q6_Vh_vsplat_R(0x0200u);
    const HVX_Vector v_one = Q6_Vh_vsplat_R(1u);
    const HVX_Vector v_12  = Q6_Vh_vsplat_R(12u);
    const HVX_Vector sign  = Q6_V_vand_VV(base, v_sgn);
    const HVX_Vector mag   = Q6_V_vand_VV(base, v_abs);
    const HVX_VectorPred is_nz   = Q6_Q_vcmp_gt_VhVh(mag, zero);
    const HVX_VectorPred is_m1   = Q6_Q_vcmp_eq_VhVh(Q6_V_vand_VV(mag, v_m1), v_m1);
    const HVX_Vector exp16       = Q6_Vuh_vlsr_VuhR(mag, 10);
    const HVX_Vector new_e       = Q6_Vh_vadd_VhVh(exp16, v_delta);
    const HVX_VectorPred is_norm = Q6_Q_vcmp_gt_VhVh(new_e, zero);
    const HVX_Vector norm_mag    = Q6_Vh_vadd_VhVh(mag, v_delta_sh);
    const HVX_Vector r = Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(Q6_Vh_vsub_VhVh(v_one, new_e), zero), v_12);
    const HVX_Vector sub0    = Q6_V_lo_W(Q6_Wh_vlut16_VbVhI(r, v_sub_m0, 0));
    const HVX_Vector sub1    = Q6_V_lo_W(Q6_Wh_vlut16_VbVhI(r, v_sub_m1, 0));
    const HVX_Vector sub_mag = Q6_V_vmux_QVV(is_m1, sub1, sub0);
    const HVX_Vector out_mag = Q6_V_vmux_QVV(is_norm, norm_mag, sub_mag);
    const HVX_Vector out_nz  = Q6_V_vmux_QVV(is_nz, Q6_V_vor_VV(sign, out_mag), zero);
    return Q6_V_vand_VV(out_nz, v_active);
}

/* Fast 4-op exact IEEE-754 FP16 synthesis when all lanes satisfy e_eff >= 114
 * (so 1 <= new_exp <= 30 for every nonzero E2M1 nibble; zero carry into sign bit). */
static inline HVX_Vector nemo_hvx_apply_scale_fast(HVX_Vector base,
                                                   HVX_Vector v_delta_sh,
                                                   HVX_Vector v_active) {
    const HVX_Vector zero  = Q6_V_vzero();
    const HVX_Vector v_abs = Q6_Vh_vsplat_R(0x7fffu);
    const HVX_VectorPred is_nz = Q6_Q_vcmp_gt_VhVh(Q6_V_vand_VV(base, v_abs), zero);
    return Q6_V_vand_VV(Q6_V_vmux_QVV(is_nz, Q6_Vh_vadd_VhVh(base, v_delta_sh), zero), v_active);
}

static inline uint32_t nemo_hvx_min_u8_32(HVX_Vector v) {
    v = Q6_Vub_vmin_VubVub(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vub_vmin_VubVub(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vub_vmin_VubVub(v, Q6_V_vror_VR(v, 4));
    v = Q6_Vub_vmin_VubVub(v, Q6_V_vror_VR(v, 2));
    v = Q6_Vub_vmin_VubVub(v, Q6_V_vror_VR(v, 1));
    return (uint32_t)Q6_R_vextract_VR(v, 0) & 0xffu;
}

/* =========================================================================
 * HVX worker helpers (all __attribute__((noinline)), zero T0 HVX).
 * ========================================================================= */
static inline HVX_Vector nemo_hvx_vlut16(HVX_Vector k_b, HVX_Vector tbl) {
    const HVX_VectorPair p = Q6_Wh_vlut16_VbVhI(k_b, tbl, 0);
    return Q6_Vh_vshuffe_VhVh(Q6_V_hi_W(p), Q6_V_lo_W(p));
}

/* Transpose 32 rows x 16 bytes (4 HVX vectors: v[g] = rows 8*g..8*g+7, 16 B/row)
 * into 4 vectors z[0..3] where z[q] holds (n=0..31, k=2*m..2*m+1) for
 * m = 2*q in bytes [0..63] and m = 2*q+1 in bytes [64..127].
 * Emits 8 HMX weight-tile vectors (1024 B = half of a 32x32 FP16 tile). */
static inline void nemo_hvx_emit_rm_half(uint16_t * restrict dst,
                                         HVX_Vector v0, HVX_Vector v1,
                                         HVX_Vector v2, HVX_Vector v3,
                                         HVX_Vector v_lut, HVX_Vector v_delta,
                                         HVX_Vector v_active, HVX_Vector v_sub_m0,
                                         HVX_Vector v_sub_m1, int has_sub) {
    HVX_VectorPair p0, p1;
    p0 = Q6_W_vdeal_VVR(v1, v0, -16);
    p1 = Q6_W_vdeal_VVR(v3, v2, -16);
    HVX_VectorPair q0 = Q6_W_vshuff_VVR(Q6_V_hi_W(p0), Q6_V_lo_W(p0), -2);
    HVX_VectorPair q1 = Q6_W_vshuff_VVR(Q6_V_hi_W(p1), Q6_V_lo_W(p1), -2);
    HVX_VectorPair r0 = Q6_W_vdeal_VVR(Q6_V_hi_W(q0), Q6_V_lo_W(q0), -32);
    HVX_VectorPair r1 = Q6_W_vdeal_VVR(Q6_V_hi_W(q1), Q6_V_lo_W(q1), -32);
    HVX_VectorPair s0 = Q6_W_vshuff_VVR(Q6_V_hi_W(r0), Q6_V_lo_W(r0), -4);
    HVX_VectorPair s1 = Q6_W_vshuff_VVR(Q6_V_hi_W(r1), Q6_V_lo_W(r1), -4);
    HVX_VectorPair t0 = Q6_W_vdeal_VVR(Q6_V_hi_W(s0), Q6_V_lo_W(s0), -64);
    HVX_VectorPair t1 = Q6_W_vdeal_VVR(Q6_V_hi_W(s1), Q6_V_lo_W(s1), -64);
    HVX_VectorPair u0 = Q6_W_vshuff_VVR(Q6_V_hi_W(t0), Q6_V_lo_W(t0), -8);
    HVX_VectorPair u1 = Q6_W_vshuff_VVR(Q6_V_hi_W(t1), Q6_V_lo_W(t1), -8);
    HVX_VectorPair y0 = Q6_W_vshuff_VVR(Q6_V_hi_W(u0), Q6_V_lo_W(u0), -16);
    HVX_VectorPair y1 = Q6_W_vshuff_VVR(Q6_V_hi_W(u1), Q6_V_lo_W(u1), -16);
    HVX_VectorPair z0 = Q6_W_vshuff_VVR(Q6_V_lo_W(y1), Q6_V_lo_W(y0), -32);
    HVX_VectorPair z1 = Q6_W_vshuff_VVR(Q6_V_hi_W(y1), Q6_V_hi_W(y0), -32);

    const HVX_Vector v_delta_sh = Q6_Vh_vasl_VhR(v_delta, 10);
    HVX_Vector *d = (HVX_Vector *)dst;
    const HVX_Vector zs[4] = { Q6_V_lo_W(z0), Q6_V_hi_W(z0), Q6_V_lo_W(z1), Q6_V_hi_W(z1) };
    if (!has_sub) {
        #pragma unroll
        for (uint32_t q = 0; q < 4u; ++q) {
            const HVX_VectorPair vp = Q6_Wh_vlut16_VbVhI(Q6_Vb_vshuff_Vb(zs[q]), v_lut, 0);
            d[2u * q + 0u] = nemo_hvx_apply_scale_fast(Q6_V_lo_W(vp), v_delta_sh, v_active);
            d[2u * q + 1u] = nemo_hvx_apply_scale_fast(Q6_V_hi_W(vp), v_delta_sh, v_active);
        }
    } else {
        #pragma unroll
        for (uint32_t q = 0; q < 4u; ++q) {
            const HVX_VectorPair vp = Q6_Wh_vlut16_VbVhI(Q6_Vb_vshuff_Vb(zs[q]), v_lut, 0);
            d[2u * q + 0u] = nemo_hvx_apply_scale(Q6_V_lo_W(vp), v_delta, v_delta_sh, v_active, v_sub_m0, v_sub_m1);
            d[2u * q + 1u] = nemo_hvx_apply_scale(Q6_V_hi_W(vp), v_delta, v_delta_sh, v_active, v_sub_m0, v_sub_m1);
        }
    }
}

struct nemo_unpack_job {
    const uint8_t *active;
    uint16_t       *dst_wt;       /* w_fp16[buf]: [cb_cnt, nkt] tiles */
    const uint8_t  *src_pbuf;     /* packed MXFP4 matrix in VTCM (+128 B tail pad) */
    const uint16_t *e2m1_lut64;   /* VTCM aligned 128 B */
    const uint16_t *sub_m0_lut64; /* VTCM aligned 128 B */
    const uint16_t *sub_m1_lut64; /* VTCM aligned 128 B */
    uint8_t        *tile_w_shift; /* VTCM [not_]: weight pre-scale shift */
    uint8_t        *tile_emax_w;  /* VTCM [8 * 128]: per-worker max non-255 UE8M0 exponent */
    uint8_t        *worker_tmp;   /* VTCM [8 * 6144] */
    uint32_t       *unpacks;     /* worker 0 counts strip passes between pool fences */
    uint32_t        has_max;      /* supplied tile maxima are checked before dot */
    uint32_t        e_cap;        /* max allowed effective UE8M0 exponent (<= 140) */
    uint32_t        ot0;          /* first output tile */
    uint32_t        cb_cnt;       /* output tiles in this block */
    uint32_t        nkt;          /* K / 32 */
};

static inline uint32_t nemo_hvx_max_u8_32(HVX_Vector v) {
    v = Q6_Vub_vmax_VubVub(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vub_vmax_VubVub(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vub_vmax_VubVub(v, Q6_V_vror_VR(v, 4));
    v = Q6_Vub_vmax_VubVub(v, Q6_V_vror_VR(v, 2));
    v = Q6_Vub_vmax_VubVub(v, Q6_V_vror_VR(v, 1));
    return (uint32_t)Q6_R_vextract_VR(v, 0) & 0xffu;
}

/* Pure-HVX 7-block-batched row-major MXFP4 -> HMX FP16 weight tile unpack.
 * Reads each 17-B block batch ONCE via hvx_vmemu (6x fewer VTCM reads than per-kt),
 * uses binary-tree vlalign, zero stack spills, and one unpack per tile. */
static __attribute__((noinline)) void nemo_mxfp4_unpack_rm_worker(void *arg, uint32_t tid, uint32_t nw) {
    struct nemo_unpack_job *j = (struct nemo_unpack_job *)arg;
    if (tid == 0u) ++*j->unpacks;
    const uint32_t nkt = j->nkt;
    const uint32_t row_stride = nkt * 17u;
    const HVX_Vector v_lut     = hvx_vmem(j->e2m1_lut64);
    const HVX_Vector v_sub_m0  = hvx_vmem(j->sub_m0_lut64);
    const HVX_Vector v_sub_m1  = hvx_vmem(j->sub_m1_lut64);
    const HVX_Vector mask0f    = Q6_Vb_vsplat_R(0x0f);
    const HVX_Vector v_255b    = Q6_Vb_vsplat_R(0xff);
    const HVX_Vector vzero     = Q6_V_vzero();
    /* Per-worker 6144 B scratch: rv_buf[7 * 4] (3584 B) + e_buf[7] (896 B). */
    HVX_Vector *rv_buf = (HVX_Vector *)(j->worker_tmp + tid * 6144u);
    HVX_Vector *e_buf  = rv_buf + 28u;

    for (uint32_t c = tid; c < j->cb_cnt; c += nw) {
        const uint32_t ot = j->ot0 + c;
        const uint8_t *strip = j->src_pbuf + (size_t)(c * 32u) * row_stride;
        /* Legacy row-major descriptors have no trailer. Scan only the
         * scale bytes in the current VTCM strip before emitting weights. */
        if (!j->has_max) {
            uint32_t m = 0;
            for (uint32_t i = 0; i < 32u * nkt; ++i) {
                const uint32_t e = strip[i * 17u];
                if (e != 255u && e > m) m = e;
            }
            j->tile_w_shift[ot] = (uint8_t)(m > j->e_cap ? m - j->e_cap : 0u);
        }
        const uint32_t shift = j->tile_w_shift[ot];
        {
            HVX_Vector vmax = vzero;
            for (uint32_t kt0 = 0u; kt0 < nkt; kt0 += 7u) {
                const uint32_t n_sub = (nkt - kt0 < 7u) ? (nkt - kt0) : 7u;
                const uint8_t *base = strip + kt0 * 17u;
                /* Gather 8 rows at a time from 4 HVX loads per group (reused across all n_sub!). */
                for (uint32_t g = 0u; g < 4u; ++g) {
                    const uint8_t *gb = base + (size_t)(g * 8u) * row_stride;
                    HVX_Vector r0 = hvx_vmemu(gb + 0u * row_stride);
                    HVX_Vector r1 = hvx_vmemu(gb + 1u * row_stride);
                    HVX_Vector r2 = hvx_vmemu(gb + 2u * row_stride);
                    HVX_Vector r3 = hvx_vmemu(gb + 3u * row_stride);
                    HVX_Vector r4 = hvx_vmemu(gb + 4u * row_stride);
                    HVX_Vector r5 = hvx_vmemu(gb + 5u * row_stride);
                    HVX_Vector r6 = hvx_vmemu(gb + 6u * row_stride);
                    HVX_Vector r7 = hvx_vmemu(gb + 7u * row_stride);
                    #pragma clang loop unroll(disable)
                    for (uint32_t sub = 0u; sub < n_sub; ++sub) {
                        /* Binary-tree stitch of 16 code bytes [1..16] into bytes [0..127]. */
                        const HVX_Vector q01 = Q6_V_vlalign_VVR(Q6_V_vror_VR(r1, 1), Q6_V_vror_VR(r0, 17), 16);
                        const HVX_Vector q23 = Q6_V_vlalign_VVR(Q6_V_vror_VR(r3, 1), Q6_V_vror_VR(r2, 17), 16);
                        const HVX_Vector q45 = Q6_V_vlalign_VVR(Q6_V_vror_VR(r5, 1), Q6_V_vror_VR(r4, 17), 16);
                        const HVX_Vector q67 = Q6_V_vlalign_VVR(Q6_V_vror_VR(r7, 1), Q6_V_vror_VR(r6, 17), 16);
                        const HVX_Vector q03 = Q6_V_vlalign_VVR(q23, Q6_V_vror_VR(q01, 32), 32);
                        const HVX_Vector q47 = Q6_V_vlalign_VVR(q67, Q6_V_vror_VR(q45, 32), 32);
                        rv_buf[sub * 4u + g] = Q6_V_vlalign_VVR(q47, Q6_V_vror_VR(q03, 64), 64);

                        /* Gather 8 exponent bytes [0] into bytes [0..7] of e_oct. */
                        HVX_Vector eo = Q6_V_vlalign_VVR(vzero, Q6_V_vror_VR(r7, 1), 1);
                        eo = Q6_V_vlalign_VVR(eo, Q6_V_vror_VR(r6, 1), 1);
                        eo = Q6_V_vlalign_VVR(eo, Q6_V_vror_VR(r5, 1), 1);
                        eo = Q6_V_vlalign_VVR(eo, Q6_V_vror_VR(r4, 1), 1);
                        eo = Q6_V_vlalign_VVR(eo, Q6_V_vror_VR(r3, 1), 1);
                        eo = Q6_V_vlalign_VVR(eo, Q6_V_vror_VR(r2, 1), 1);
                        eo = Q6_V_vlalign_VVR(eo, Q6_V_vror_VR(r1, 1), 1);
                        eo = Q6_V_vlalign_VVR(eo, Q6_V_vror_VR(r0, 1), 1);
                        /* Combine 4 groups of 8 bytes into e_buf[sub] bytes [0..31]. */
                        if (g == 0u) e_buf[sub] = eo;
                        else e_buf[sub] = Q6_V_vlalign_VVR(eo, Q6_V_vror_VR(e_buf[sub], 8u * g), 8u * g);

                        r0 = Q6_V_vror_VR(r0, 17); r1 = Q6_V_vror_VR(r1, 17);
                        r2 = Q6_V_vror_VR(r2, 17); r3 = Q6_V_vror_VR(r3, 17);
                        r4 = Q6_V_vror_VR(r4, 17); r5 = Q6_V_vror_VR(r5, 17);
                        r6 = Q6_V_vror_VR(r6, 17); r7 = Q6_V_vror_VR(r7, 17);
                    }
                }
                /* Emit n_sub tiles with zero register pressure across halves! */
                for (uint32_t sub = 0u; sub < n_sub; ++sub) {
                    const uint32_t kt = kt0 + sub;
                    const HVX_Vector ve = e_buf[sub];
                    {
                        const HVX_Vector ve_clean = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VbVb(ve, v_255b), vzero, ve);
                        vmax = Q6_Vub_vmax_VubVub(vmax, ve_clean);
                    }
                    HVX_Vector v_active;
                    const HVX_Vector v_delta = nemo_hvx_ue8m0_delta(ve, shift, &v_active);
                    const int has_sub = (nemo_hvx_min_u8_32(ve) < 114u + shift);
                    uint16_t *dst_tile = j->dst_wt + ((size_t)c * nkt + kt) * OXN_TILE_ELMS;
                    const HVX_Vector *rp = rv_buf + sub * 4u;
                    nemo_hvx_emit_rm_half(dst_tile,
                        Q6_V_vand_VV(rp[0], mask0f), Q6_V_vand_VV(rp[1], mask0f),
                        Q6_V_vand_VV(rp[2], mask0f), Q6_V_vand_VV(rp[3], mask0f),
                        v_lut, v_delta, v_active, v_sub_m0, v_sub_m1, has_sub);
                    nemo_hvx_emit_rm_half(dst_tile + 512u,
                        Q6_V_vand_VV(Q6_Vub_vlsr_VubR(rp[0], 4), mask0f),
                        Q6_V_vand_VV(Q6_Vub_vlsr_VubR(rp[1], 4), mask0f),
                        Q6_V_vand_VV(Q6_Vub_vlsr_VubR(rp[2], 4), mask0f),
                        Q6_V_vand_VV(Q6_Vub_vlsr_VubR(rp[3], 4), mask0f),
                        v_lut, v_delta, v_active, v_sub_m0, v_sub_m1, has_sub);
                }
            }
            j->tile_emax_w[tid * 128u + ot] = (uint8_t)nemo_hvx_max_u8_32(vmax);
        }
    }
}

/* Pure-HVX transposed nemoexp cache W2 -> HMX FP16 weight tile unpack.
 * Parallelized across kt = 0..nkt-1 (all 4 HVX workers 100% utilized even when cb_cnt=3!).
 * Loads all cb_cnt (<= 4) adjacent output tiles in a SINGLE hvx_vmemu per row! */
static __attribute__((noinline)) void nemo_mxfp4_unpack_w2_tr_worker(void *arg, uint32_t tid, uint32_t nw) {
    struct nemo_unpack_job *j = (struct nemo_unpack_job *)arg;
    if (tid == 0u) ++*j->unpacks;
    const uint32_t nkt = j->nkt;
    const uint32_t O = j->cb_cnt * 32u;
    const uint32_t half_O = O >> 1;
    const uint32_t ot0 = j->ot0;
    const uint32_t cb_cnt = j->cb_cnt;
    const uint8_t *scales_base = j->src_pbuf;
    const uint8_t *codes_base  = j->src_pbuf + (size_t)nkt * O;
    const HVX_Vector v_lut     = hvx_vmem(j->e2m1_lut64);
    const HVX_Vector v_sub_m0  = hvx_vmem(j->sub_m0_lut64);
    const HVX_Vector v_sub_m1  = hvx_vmem(j->sub_m1_lut64);
    const HVX_Vector mask0f    = Q6_Vb_vsplat_R(0x0f);
    const HVX_Vector v_255b    = Q6_Vb_vsplat_R(0xff);
    const HVX_Vector vzero     = Q6_V_vzero();
    uint32_t local_emax[4] = {0u, 0u, 0u, 0u};

    for (uint32_t kt = tid; kt < nkt; kt += nw) {
        const HVX_Vector v_e_all = hvx_vmemu(scales_base + (size_t)kt * O);
        const HVX_Vector v_e_clean = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VbVb(v_e_all, v_255b), vzero, v_e_all);
        HVX_Vector v_dl[4];
        HVX_Vector v_ac[4];
        uint8_t tile_sub[4] = {0, 0, 0, 0};
        for (uint32_t c = 0u; c < cb_cnt; ++c) {
            const HVX_Vector ve_c = c ? Q6_V_vror_VR(v_e_all, c * 32u) : v_e_all;
            const HVX_Vector vc_c = c ? Q6_V_vror_VR(v_e_clean, c * 32u) : v_e_clean;
            const uint32_t sh = j->tile_w_shift[ot0 + c];
            const uint32_t em = nemo_hvx_max_u8_32(vc_c);
            if (em > local_emax[c]) local_emax[c] = em;
            tile_sub[c] = (uint8_t)(nemo_hvx_min_u8_32(ve_c) < 114u + sh);
            v_dl[c] = nemo_hvx_ue8m0_delta(ve_c, sh, &v_ac[c]);
        }

        /* Preserve the dense exponent scan, including skipped K tiles. */
        if (j->active && !j->active[kt]) continue;
        const uint8_t *cp = codes_base + (size_t)(kt * 32u) * half_O;
        #pragma clang loop unroll(disable)
        for (uint32_t g = 0u; g < 4u; ++g) {
            const uint8_t *gp = cp + (size_t)(g * 8u) * half_O;
            /* Shared loads across ALL cb_cnt (<= 4) adjacent output tiles! */
            const HVX_Vector e0 = hvx_vmemu(gp + 0u * half_O);
            const HVX_Vector o0 = hvx_vmemu(gp + 1u * half_O);
            const HVX_Vector e1 = hvx_vmemu(gp + 2u * half_O);
            const HVX_Vector o1 = hvx_vmemu(gp + 3u * half_O);
            const HVX_Vector e2 = hvx_vmemu(gp + 4u * half_O);
            const HVX_Vector o2 = hvx_vmemu(gp + 5u * half_O);
            const HVX_Vector e3 = hvx_vmemu(gp + 6u * half_O);
            const HVX_Vector o3 = hvx_vmemu(gp + 7u * half_O);

            for (uint32_t c = 0u; c < cb_cnt; ++c) {
                const uint32_t r0 = 16u * c;
                const uint32_t r1 = r0 + 16u;
                const HVX_Vector e01 = Q6_V_vlalign_VVR(Q6_V_vror_VR(e1, r0), Q6_V_vror_VR(e0, r1), 16);
                const HVX_Vector e23 = Q6_V_vlalign_VVR(Q6_V_vror_VR(e3, r0), Q6_V_vror_VR(e2, r1), 16);
                const HVX_Vector er  = Q6_V_vlalign_VVR(e23, Q6_V_vror_VR(e01, 32), 32);

                const HVX_Vector o01 = Q6_V_vlalign_VVR(Q6_V_vror_VR(o1, r0), Q6_V_vror_VR(o0, r1), 16);
                const HVX_Vector o23 = Q6_V_vlalign_VVR(Q6_V_vror_VR(o3, r0), Q6_V_vror_VR(o2, r1), 16);
                const HVX_Vector or_ = Q6_V_vlalign_VVR(o23, Q6_V_vror_VR(o01, 32), 32);

                const HVX_VectorPair ep = Q6_W_vshuff_VVR(
                    Q6_V_vand_VV(Q6_Vub_vlsr_VubR(er, 4), mask0f),
                    Q6_V_vand_VV(er, mask0f), -16);
                const HVX_VectorPair op = Q6_W_vshuff_VVR(
                    Q6_V_vand_VV(Q6_Vub_vlsr_VubR(or_, 4), mask0f),
                    Q6_V_vand_VV(or_, mask0f), -16);
                const HVX_VectorPair zp = Q6_W_vshuff_VVR(Q6_V_lo_W(op), Q6_V_lo_W(ep), -1);
                const HVX_VectorPair vp0 = Q6_Wh_vlut16_VbVhI(Q6_Vb_vshuff_Vb(Q6_V_lo_W(zp)), v_lut, 0);
                const HVX_VectorPair vp1 = Q6_Wh_vlut16_VbVhI(Q6_Vb_vshuff_Vb(Q6_V_hi_W(zp)), v_lut, 0);
                const HVX_Vector vd = v_dl[c];
                const HVX_Vector vds = Q6_Vh_vasl_VhR(vd, 10);
                const HVX_Vector va = v_ac[c];
                HVX_Vector *d = (HVX_Vector *)(j->dst_wt + ((size_t)c * nkt + kt) * OXN_TILE_ELMS);
                if (!tile_sub[c]) {
                    d[4u * g + 0u] = nemo_hvx_apply_scale_fast(Q6_V_lo_W(vp0), vds, va);
                    d[4u * g + 1u] = nemo_hvx_apply_scale_fast(Q6_V_hi_W(vp0), vds, va);
                    d[4u * g + 2u] = nemo_hvx_apply_scale_fast(Q6_V_lo_W(vp1), vds, va);
                    d[4u * g + 3u] = nemo_hvx_apply_scale_fast(Q6_V_hi_W(vp1), vds, va);
                } else {
                    d[4u * g + 0u] = nemo_hvx_apply_scale(Q6_V_lo_W(vp0), vd, vds, va, v_sub_m0, v_sub_m1);
                    d[4u * g + 1u] = nemo_hvx_apply_scale(Q6_V_hi_W(vp0), vd, vds, va, v_sub_m0, v_sub_m1);
                    d[4u * g + 2u] = nemo_hvx_apply_scale(Q6_V_lo_W(vp1), vd, vds, va, v_sub_m0, v_sub_m1);
                    d[4u * g + 3u] = nemo_hvx_apply_scale(Q6_V_hi_W(vp1), vd, vds, va, v_sub_m0, v_sub_m1);
                }
            }
        }
    }
    for (uint32_t c = 0u; c < cb_cnt; ++c) {
        if (local_emax[c] > j->tile_emax_w[tid * 128u + ot0 + c]) {
            j->tile_emax_w[tid * 128u + ot0 + c] = (uint8_t)local_emax[c];
        }
    }
}

/* Compute exact per-ot weight shift for W2_tr when e_max > e_cap. */
static __attribute__((noinline)) void nemo_mxfp4_scan_w2_tr_worker(void *arg, uint32_t tid, uint32_t nw) {
    struct nemo_unpack_job *j = (struct nemo_unpack_job *)arg;
    const uint32_t nkt = j->nkt;
    const uint32_t O = j->cb_cnt * 32u;
    const uint8_t *scales_base = j->src_pbuf;
    const HVX_Vector v_255b = Q6_Vb_vsplat_R(0xff);
    const HVX_Vector vzero  = Q6_V_vzero();
    for (uint32_t c = tid; c < j->cb_cnt; c += nw) {
        const uint32_t ot = j->ot0 + c;
        HVX_Vector vmax = vzero;
        for (uint32_t kt = 0u; kt < nkt; ++kt) {
            const HVX_Vector ve = hvx_vmemu(scales_base + (size_t)kt * O + c * 32u);
            vmax = Q6_Vub_vmax_VubVub(vmax, Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VbVb(ve, v_255b), vzero, ve));
        }
        const uint32_t e_max = nemo_hvx_max_u8_32(vmax);
        j->tile_emax_w[tid * 128u + ot] = (uint8_t)e_max;
        j->tile_w_shift[ot] = (uint8_t)((e_max > j->e_cap) ? (e_max - j->e_cap) : 0u);
    }
}

/* =========================================================================
 * In-place soft-clamped ReLU^2: (16 * tanh(x / 16))^2 for x > 0, else 0.
 * Fast path (shift == 0): Wave E48 4-table FP16 vlut16 (max_ulp <= 2).
 * Safe path (shift > 0): widen to Wqf32, restore 2^shift, Pade [7/6] tanh.
 * ========================================================================= */
struct nemo_relu2_job {
    uint8_t *active;
    uint16_t       *h_tiles;
    const uint8_t  *tile_shift;
    const uint16_t *r2h_c0;
    const uint16_t *r2h_p0;
    const uint16_t *r2h_p1;
    const uint16_t *r2h_p2;
    uint32_t       *h_max_w;
    uint32_t        R;
    uint32_t        nff;
};

static inline HVX_Vector nemo_relu2_pair_sf(
        HVX_Vector x0, HVX_Vector x1,
        HVX_Vector zero, HVX_Vector abs_mask, HVX_Vector exp_inf,
        HVX_Vector c_sat, HVX_Vector c_256_qf,
        HVX_Vector n3_q, HVX_Vector n2, HVX_Vector n1_q,
        HVX_Vector d3_q, HVX_Vector d2, HVX_Vector d1_q,
        HVX_Vector one, HVX_Vector two_q, HVX_Vector rcp_magic) {
    const HVX_VectorPred nan0 = Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(x0, abs_mask), exp_inf);
    const HVX_Vector xp0      = Q6_V_vmux_QVV(nan0, zero, Q6_Vw_vmax_VwVw(x0, zero));
    const HVX_VectorPred sat0 = Q6_Q_vcmp_gt_VwVw(xp0, c_sat);
    const HVX_Vector xc0      = Q6_V_vmux_QVV(sat0, zero, xp0);

    const HVX_VectorPred nan1 = Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(x1, abs_mask), exp_inf);
    const HVX_Vector xp1      = Q6_V_vmux_QVV(nan1, zero, Q6_Vw_vmax_VwVw(x1, zero));
    const HVX_VectorPred sat1 = Q6_Q_vcmp_gt_VwVw(xp1, c_sat);
    const HVX_Vector xc1      = Q6_V_vmux_QVV(sat1, zero, xp1);

    const HVX_Vector xq0  = Q6_Vqf32_vadd_VsfVsf(xc0, zero);
    const HVX_Vector xq1  = Q6_Vqf32_vadd_VsfVsf(xc1, zero);
    const HVX_Vector x2_0 = Q6_Vqf32_vmpy_VsfVsf(xc0, xc0);
    const HVX_Vector x2_1 = Q6_Vqf32_vmpy_VsfVsf(xc1, xc1);
    const HVX_Vector x4_0 = Q6_Vqf32_vmpy_Vqf32Vqf32(x2_0, x2_0);
    const HVX_Vector x4_1 = Q6_Vqf32_vmpy_Vqf32Vqf32(x2_1, x2_1);

    const HVX_Vector na0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(n1_q, x2_0), one);
    const HVX_Vector na1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(n1_q, x2_1), one);
    const HVX_Vector nb0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(n3_q, x2_0), n2);
    const HVX_Vector nb1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(n3_q, x2_1), n2);
    const HVX_Vector da0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(d1_q, x2_0), one);
    const HVX_Vector da1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(d1_q, x2_1), one);
    const HVX_Vector db0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(d3_q, x2_0), d2);
    const HVX_Vector db1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(d3_q, x2_1), d2);

    const HVX_Vector num0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(
        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(x4_0, nb0), na0), xq0));
    const HVX_Vector num1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(
        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(x4_1, nb1), na1), xq1));
    const HVX_Vector den0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(x4_0, db0), da0));
    const HVX_Vector den1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(x4_1, db1), da1));

    HVX_Vector r0 = Q6_Vw_vsub_VwVw(rcp_magic, den0);
    HVX_Vector r1 = Q6_Vw_vsub_VwVw(rcp_magic, den1);
    HVX_Vector q0 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(r0, zero),
                        Q6_Vqf32_vsub_Vqf32Vqf32(two_q, Q6_Vqf32_vmpy_VsfVsf(den0, r0)));
    HVX_Vector q1 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(r1, zero),
                        Q6_Vqf32_vsub_Vqf32Vqf32(two_q, Q6_Vqf32_vmpy_VsfVsf(den1, r1)));
    r0 = Q6_Vsf_equals_Vqf32(q0);
    r1 = Q6_Vsf_equals_Vqf32(q1);
    q0 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(r0, zero),
             Q6_Vqf32_vsub_Vqf32Vqf32(two_q, Q6_Vqf32_vmpy_VsfVsf(den0, r0)));
    q1 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(r1, zero),
             Q6_Vqf32_vsub_Vqf32Vqf32(two_q, Q6_Vqf32_vmpy_VsfVsf(den1, r1)));

    const HVX_Vector u0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(num0, zero), q0));
    const HVX_Vector u1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(num1, zero), q1));
    const HVX_Vector o0 = Q6_V_vmux_QVV(sat0, c_256_qf, Q6_Vqf32_vmpy_VsfVsf(u0, u0));
    const HVX_Vector o1 = Q6_V_vmux_QVV(sat1, c_256_qf, Q6_Vqf32_vmpy_VsfVsf(u1, u1));
    return Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(o1, o0));
}

static __attribute__((noinline)) void nemo_mxfp4_relu2_worker(void *arg, uint32_t tid, uint32_t nw) {
    struct nemo_relu2_job *j = (struct nemo_relu2_job *)arg;
    const uint32_t total = j->R * j->nff;
    const HVX_Vector zero   = Q6_V_vzero();
    const HVX_Vector abs_h  = Q6_Vh_vsplat_R(0x7fffu);
    const HVX_Vector exp_h  = Q6_Vh_vsplat_R(0x7c00u);
    const HVX_Vector c_02h  = Q6_Vh_vsplat_R(0x3266u);
    const HVX_Vector c_16h  = Q6_Vh_vsplat_R(0x4c00u);
    const HVX_Vector c_kmax = Q6_Vh_vsplat_R(0x4fffu);
    const HVX_Vector c_256h = Q6_Vh_vsplat_R(0x5c00u);
    const HVX_Vector v_1hf  = Q6_Vh_vsplat_R(0x3c00u);
    const HVX_Vector m_lo   = Q6_V_vsplat_R(0x0000000fu);
    const HVX_Vector m_hi   = Q6_V_vsplat_R(0x000f0000u);
    const HVX_Vector t_c0   = hvx_vmem(j->r2h_c0);
    const HVX_Vector t_p0   = hvx_vmem(j->r2h_p0);
    const HVX_Vector t_p1   = hvx_vmem(j->r2h_p1);
    const HVX_Vector t_p2   = hvx_vmem(j->r2h_p2);
    HVX_Vector vh_max       = zero;

    for (uint32_t idx = tid; idx < total; idx += nw) {
        const uint32_t ot = idx % j->nff;
        const uint32_t shift = j->tile_shift[ot];
        HVX_Vector *d = (HVX_Vector *)(j->h_tiles + (size_t)idx * OXN_TILE_ELMS);

        if (shift == 0u) {
            #pragma clang loop unroll(disable)
            for (uint32_t i = 0u; i < 16u; i += 2u) {
                const HVX_Vector xA  = d[i];
                const HVX_Vector xB  = d[i + 1u];
                const HVX_Vector xpA = Q6_V_vmux_QVV(
                    Q6_Q_vcmp_gt_VhVh(Q6_V_vand_VV(xA, abs_h), exp_h), zero, Q6_Vh_vmax_VhVh(xA, zero));
                const HVX_Vector xpB = Q6_V_vmux_QVV(
                    Q6_Q_vcmp_gt_VhVh(Q6_V_vand_VV(xB, abs_h), exp_h), zero, Q6_Vh_vmax_VhVh(xB, zero));
                const HVX_Vector kfA = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(xpA, c_02h), c_16h));
                const HVX_Vector kfB = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(xpB, c_02h), c_16h));
                const HVX_VectorPred satA = Q6_Q_vcmp_gt_VhVh(kfA, c_kmax);
                const HVX_VectorPred satB = Q6_Q_vcmp_gt_VhVh(kfB, c_kmax);
                const HVX_Vector ksA = Q6_Vuh_vlsr_VuhR(kfA, 6);
                const HVX_Vector ksB = Q6_Vuh_vlsr_VuhR(kfB, 6);
                const HVX_Vector kbA = Q6_V_vor_VV(Q6_V_vand_VV(ksA, m_lo), Q6_Vuw_vlsr_VuwR(Q6_V_vand_VV(ksA, m_hi), 8));
                const HVX_Vector kbB = Q6_V_vor_VV(Q6_V_vand_VV(ksB, m_lo), Q6_Vuw_vlsr_VuwR(Q6_V_vand_VV(ksB, m_hi), 8));
                const HVX_VectorPair xpAw = Q6_Wqf32_vmpy_VhfVhf(xpA, v_1hf);
                const HVX_VectorPair xpBw = Q6_Wqf32_vmpy_VhfVhf(xpB, v_1hf);
                const HVX_VectorPair c0Aw = Q6_Wqf32_vmpy_VhfVhf(nemo_hvx_vlut16(kbA, t_c0), v_1hf);
                const HVX_VectorPair c0Bw = Q6_Wqf32_vmpy_VhfVhf(nemo_hvx_vlut16(kbB, t_c0), v_1hf);
                const HVX_Vector dA0 = Q6_Vqf32_vsub_Vqf32Vqf32(Q6_V_lo_W(xpAw), Q6_V_lo_W(c0Aw));
                const HVX_Vector dA1 = Q6_Vqf32_vsub_Vqf32Vqf32(Q6_V_hi_W(xpAw), Q6_V_hi_W(c0Aw));
                const HVX_Vector dB0 = Q6_Vqf32_vsub_Vqf32Vqf32(Q6_V_lo_W(xpBw), Q6_V_lo_W(c0Bw));
                const HVX_Vector dB1 = Q6_Vqf32_vsub_Vqf32Vqf32(Q6_V_hi_W(xpBw), Q6_V_hi_W(c0Bw));
                const HVX_VectorPair p2Aw = Q6_Wqf32_vmpy_VhfVhf(nemo_hvx_vlut16(kbA, t_p2), v_1hf);
                const HVX_VectorPair p2Bw = Q6_Wqf32_vmpy_VhfVhf(nemo_hvx_vlut16(kbB, t_p2), v_1hf);
                const HVX_VectorPair p1Aw = Q6_Wqf32_vmpy_VhfVhf(nemo_hvx_vlut16(kbA, t_p1), v_1hf);
                const HVX_VectorPair p1Bw = Q6_Wqf32_vmpy_VhfVhf(nemo_hvx_vlut16(kbB, t_p1), v_1hf);
                const HVX_Vector tA0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(dA0, Q6_V_lo_W(p2Aw)), Q6_V_lo_W(p1Aw));
                const HVX_Vector tA1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(dA1, Q6_V_hi_W(p2Aw)), Q6_V_hi_W(p1Aw));
                const HVX_Vector tB0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(dB0, Q6_V_lo_W(p2Bw)), Q6_V_lo_W(p1Bw));
                const HVX_Vector tB1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(dB1, Q6_V_hi_W(p2Bw)), Q6_V_hi_W(p1Bw));
                const HVX_VectorPair p0Aw = Q6_Wqf32_vmpy_VhfVhf(nemo_hvx_vlut16(kbA, t_p0), v_1hf);
                const HVX_VectorPair p0Bw = Q6_Wqf32_vmpy_VhfVhf(nemo_hvx_vlut16(kbB, t_p0), v_1hf);
                const HVX_Vector vA0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(dA0, tA0), Q6_V_lo_W(p0Aw));
                const HVX_Vector vA1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(dA1, tA1), Q6_V_hi_W(p0Aw));
                const HVX_Vector vB0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(dB0, tB0), Q6_V_lo_W(p0Bw));
                const HVX_Vector vB1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(dB1, tB1), Q6_V_hi_W(p0Bw));
                const HVX_Vector x2A0 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(xpAw), Q6_V_lo_W(xpAw));
                const HVX_Vector x2A1 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(xpAw), Q6_V_hi_W(xpAw));
                const HVX_Vector x2B0 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(xpBw), Q6_V_lo_W(xpBw));
                const HVX_Vector x2B1 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(xpBw), Q6_V_hi_W(xpBw));
                const HVX_Vector outA = Q6_V_vmux_QVV(satA, c_256h, Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
                                Q6_Vqf32_vmpy_Vqf32Vqf32(x2A1, vA1), Q6_Vqf32_vmpy_Vqf32Vqf32(x2A0, vA0))));
                const HVX_Vector outB = Q6_V_vmux_QVV(satB, c_256h, Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
                                Q6_Vqf32_vmpy_Vqf32Vqf32(x2B1, vB1), Q6_Vqf32_vmpy_Vqf32Vqf32(x2B0, vB0))));
                d[i]      = outA;
                d[i + 1u] = outB;
                const HVX_Vector mA = Q6_V_vand_VV(outA, abs_h);
                const HVX_Vector mB = Q6_V_vand_VV(outB, abs_h);
                vh_max = Q6_Vh_vmax_VhVh(vh_max, Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(exp_h, mA), mA, zero));
                vh_max = Q6_Vh_vmax_VhVh(vh_max, Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(exp_h, mB), mB, zero));
            }
        } else {
            /* Rare overflow-safe path: widen FP16 -> FP32, multiply by 2^shift, Pade [7/6] ReLU^2. */
            const HVX_Vector abs_mask  = Q6_V_vsplat_R(0x7fffffffu);
            const HVX_Vector exp_inf   = Q6_V_vsplat_R(0x7f800000u);
            const HVX_Vector c_sat     = hvx_vec_splat_f32(80.0f);
            const HVX_Vector c_256_qf  = Q6_Vqf32_vadd_VsfVsf(hvx_vec_splat_f32(256.0f), zero);
            const HVX_Vector n3_q      = Q6_Vqf32_vadd_VsfVsf(hvx_vec_splat_f32(4.410748025e-13f), zero);
            const HVX_Vector n2        = hvx_vec_splat_f32(4.268192910e-08f);
            const HVX_Vector n1_q      = Q6_Vqf32_vadd_VsfVsf(hvx_vec_splat_f32(5.008013104e-04f), zero);
            const HVX_Vector d3_q      = Q6_Vqf32_vadd_VsfVsf(hvx_vec_splat_f32(1.235009491e-11f), zero);
            const HVX_Vector d2        = hvx_vec_splat_f32(3.556827153e-07f);
            const HVX_Vector d1_q      = Q6_Vqf32_vadd_VsfVsf(hvx_vec_splat_f32(1.802884624e-03f), zero);
            const HVX_Vector one       = hvx_vec_splat_f32(1.0f);
            const HVX_Vector two_q     = Q6_Vqf32_vadd_VsfVsf(hvx_vec_splat_f32(2.0f), zero);
            const HVX_Vector rcp_magic = Q6_V_vsplat_R(0x7ef4a300u);
            const uint32_t sa = (shift <= 127u) ? shift : (shift >> 1);
            const uint32_t sb = (shift <= 127u) ? 0u : (shift - sa);
            const HVX_Vector v_ga = Q6_Vqf32_vadd_VsfVsf(hvx_vec_splat_f32(nemo_f32_pow2(sa)), zero);
            const HVX_Vector v_gb = sb ? Q6_Vqf32_vadd_VsfVsf(hvx_vec_splat_f32(nemo_f32_pow2(sb)), zero) : zero;
            for (uint32_t i = 0u; i < 16u; ++i) {
                const HVX_VectorPair xw = Q6_Wqf32_vmpy_VhfVhf(d[i], v_1hf);
                HVX_Vector x0q = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(xw), v_ga);
                HVX_Vector x1q = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(xw), v_ga);
                if (sb) {
                    x0q = Q6_Vqf32_vmpy_Vqf32Vqf32(x0q, v_gb);
                    x1q = Q6_Vqf32_vmpy_Vqf32Vqf32(x1q, v_gb);
                }
                const HVX_Vector x0 = Q6_Vsf_equals_Vqf32(x0q);
                const HVX_Vector x1 = Q6_Vsf_equals_Vqf32(x1q);
                const HVX_Vector outV = nemo_relu2_pair_sf(x0, x1, zero, abs_mask, exp_inf, c_sat, c_256_qf,
                                           n3_q, n2, n1_q, d3_q, d2, d1_q, one, two_q, rcp_magic);
                d[i] = outV;
                const HVX_Vector mV = Q6_V_vand_VV(outV, abs_h);
                vh_max = Q6_Vh_vmax_VhVh(vh_max, Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(exp_h, mV), mV, zero));
            }
        }
        if (j->active) {
            HVX_Vector bits = zero;
            for (uint32_t i = 0; i < 16; ++i) bits = Q6_V_vor_VV(bits, d[i]);
            j->active[ot] = nemo_hvx_max_h16_abs(Q6_V_vand_VV(bits, abs_h)) != 0;
        }
    }
    const uint32_t hmax = nemo_hvx_max_h16_abs(vh_max);
    if (j->h_max_w) j->h_max_w[tid] = hmax;
}

/* =========================================================================
 * X pack (FP32 or FP16 row-major -> HMX FP16 row-paired activation tiles)
 * and Y unpack (HMX FP16 row-paired tiles -> FP32 row-major, optional accum).
 * ========================================================================= */
struct nemo_x_pack_job {
    uint16_t      *x_tiles;   /* dst tile row rt */
    const uint8_t *x_raw;     /* up to 32 rows of K fp32 or fp16 */
    uint32_t      *x_max_w;   /* per-worker max finite FP16 magnitude across packed rows */
    uint32_t       rt;
    uint32_t       valid_rows;/* 1..=32 */
    uint32_t       K;         /* multiple of 64 or 32 */
    uint32_t       is_fp16;
};

static __attribute__((noinline)) void nemo_mxfp4_x_pack_worker(void *arg, uint32_t tid, uint32_t nw) {
    struct nemo_x_pack_job *j = (struct nemo_x_pack_job *)arg;
    const uint32_t nkt = j->K / 32u;
    const uint32_t valid = j->valid_rows;
    const HVX_Vector vzero = Q6_V_vzero();
    const HVX_Vector abs_h = Q6_Vh_vsplat_R(0x7fffu);
    const HVX_Vector exp_h = Q6_Vh_vsplat_R(0x7c00u);
    const HVX_Vector abs_f32 = Q6_V_vsplat_R(0x7fffffffu);
    const HVX_Vector max_f16_in_f32 = Q6_V_vsplat_R(0x477fe000u); /* 65504.0f */
    const HVX_Vector vone = Q6_Vh_vsplat_R(1u);
    HVX_Vector vx_max = vzero;
    HVX_Vector vbad = vzero;
    uint16_t *rt_base = j->x_tiles + (size_t)j->rt * nkt * OXN_TILE_ELMS;

    /* Each worker packs a disjoint set of row-pairs p in [0..15]. */
    for (uint32_t p = tid; p < 16u; p += nw) {
        const uint32_t r0 = 2u * p;
        const uint32_t r1 = r0 + 1u;
        for (uint32_t kt = 0u; kt < nkt; kt += 2u) {
            const uint32_t k_off = kt * 32u;
            HVX_Vector v0 = vzero, v1 = vzero;
            if (j->is_fp16) {
                const uint16_t *s0 = (const uint16_t *)j->x_raw + (size_t)r0 * j->K + k_off;
                const uint16_t *s1 = (const uint16_t *)j->x_raw + (size_t)r1 * j->K + k_off;
                if (kt + 1u < nkt) {
                    if (r0 < valid) v0 = hvx_vmemu(s0);
                    if (r1 < valid) v1 = hvx_vmemu(s1);
                } else {
                    uint16_t tmp0[64] __attribute__((aligned(128))) = {0};
                    uint16_t tmp1[64] __attribute__((aligned(128))) = {0};
                    if (r0 < valid) __builtin_memcpy(tmp0, s0, 64);
                    if (r1 < valid) __builtin_memcpy(tmp1, s1, 64);
                    v0 = hvx_vmem(tmp0);
                    v1 = hvx_vmem(tmp1);
                }
            } else {
                const float *s0 = (const float *)j->x_raw + (size_t)r0 * j->K + k_off;
                const float *s1 = (const float *)j->x_raw + (size_t)r1 * j->K + k_off;
                if (kt + 1u < nkt) {
                    if (r0 < valid) {
                        const HVX_Vector a = hvx_vmemu(s0);
                        const HVX_Vector b = hvx_vmemu(s0 + 32u);
                        vbad = Q6_V_vor_VV(vbad, Q6_V_vmux_QVV(
                            Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(a, abs_f32), max_f16_in_f32), vone, vzero));
                        vbad = Q6_V_vor_VV(vbad, Q6_V_vmux_QVV(
                            Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(b, abs_f32), max_f16_in_f32), vone, vzero));
                        /* Q6_Vhf_equals_Wqf32 interleaves lo/hi halfwords; vdeal_Vh restores sequential order. */
                        v0 = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
                            Q6_Vqf32_vadd_VsfVsf(b, vzero), Q6_Vqf32_vadd_VsfVsf(a, vzero))));
                    }
                    if (r1 < valid) {
                        const HVX_Vector a = hvx_vmemu(s1);
                        const HVX_Vector b = hvx_vmemu(s1 + 32u);
                        vbad = Q6_V_vor_VV(vbad, Q6_V_vmux_QVV(
                            Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(a, abs_f32), max_f16_in_f32), vone, vzero));
                        vbad = Q6_V_vor_VV(vbad, Q6_V_vmux_QVV(
                            Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(b, abs_f32), max_f16_in_f32), vone, vzero));
                        v1 = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
                            Q6_Vqf32_vadd_VsfVsf(b, vzero), Q6_Vqf32_vadd_VsfVsf(a, vzero))));
                    }
                } else {
                    if (r0 < valid) {
                        const HVX_Vector a = hvx_vmemu(s0);
                        vbad = Q6_V_vor_VV(vbad, Q6_V_vmux_QVV(
                            Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(a, abs_f32), max_f16_in_f32), vone, vzero));
                        v0 = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
                            vzero, Q6_Vqf32_vadd_VsfVsf(a, vzero))));
                    }
                    if (r1 < valid) {
                        const HVX_Vector a = hvx_vmemu(s1);
                        vbad = Q6_V_vor_VV(vbad, Q6_V_vmux_QVV(
                            Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(a, abs_f32), max_f16_in_f32), vone, vzero));
                        v1 = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
                            vzero, Q6_Vqf32_vadd_VsfVsf(a, vzero))));
                    }
                }
            }
            const HVX_Vector m0 = Q6_V_vand_VV(v0, abs_h);
            const HVX_Vector m1 = Q6_V_vand_VV(v1, abs_h);
            const HVX_VectorPred fin0 = Q6_Q_vcmp_gt_VhVh(exp_h, m0);
            const HVX_VectorPred fin1 = Q6_Q_vcmp_gt_VhVh(exp_h, m1);
            vbad = Q6_V_vor_VV(vbad, Q6_V_vmux_QVV(fin0, vzero, vone));
            vbad = Q6_V_vor_VV(vbad, Q6_V_vmux_QVV(fin1, vzero, vone));
            vx_max = Q6_Vh_vmax_VhVh(vx_max, Q6_V_vmux_QVV(fin0, m0, vzero));
            vx_max = Q6_Vh_vmax_VhVh(vx_max, Q6_V_vmux_QVV(fin1, m1, vzero));
            const HVX_VectorPair vp = Q6_W_vshuff_VVR(v1, v0, -2);
            ((HVX_Vector *)(rt_base + (size_t)kt * OXN_TILE_ELMS))[p] = Q6_V_lo_W(vp);
            if (kt + 1u < nkt) {
                ((HVX_Vector *)(rt_base + (size_t)(kt + 1u) * OXN_TILE_ELMS))[p] = Q6_V_hi_W(vp);
            }
        }
    }
    const uint32_t xmax = nemo_hvx_max_h16_abs(vbad) ? 0x7c00u : nemo_hvx_max_h16_abs(vx_max);
    if (j->x_max_w && xmax > j->x_max_w[tid]) j->x_max_w[tid] = xmax;
}

struct nemo_y_unpack_job {
    const uint16_t *y_tiles;
    const uint8_t  *tile_shift;
    float          *y_raw;      /* 32 x K FP32 staging in VTCM */
    const struct oxn_nemo_mxfp4_route *routes;
    uint32_t        rt;
    uint32_t        valid_rows;
    uint32_t        K;
    uint32_t        accum;
};

static __attribute__((noinline)) void nemo_mxfp4_y_unpack_worker(void *arg, uint32_t tid, uint32_t nw) {
    struct nemo_y_unpack_job *j = (struct nemo_y_unpack_job *)arg;
    const uint32_t nkt = j->K / 32u;
    const uint32_t valid = j->valid_rows;
    const HVX_Vector v_1hf = Q6_Vh_vsplat_R(0x3c00u);
    const HVX_Vector vzero = Q6_V_vzero();
    const uint16_t *rt_base = j->y_tiles + (size_t)j->rt * nkt * OXN_TILE_ELMS;

    for (uint32_t p = tid; p < 16u; p += nw) {
        const uint32_t r0 = 2u * p;
        const uint32_t r1 = r0 + 1u;
        if (r0 >= valid) break;
        const float w0 = j->routes[r0].weight;
        const float w1 = (r1 < valid) ? j->routes[r1].weight : 0.0f;
        const HVX_Vector vw0 = Q6_Vqf32_vadd_VsfVsf(hvx_vec_splat_f32(w0), vzero);
        const HVX_Vector vw1 = Q6_Vqf32_vadd_VsfVsf(hvx_vec_splat_f32(w1), vzero);

        for (uint32_t ot = 0u; ot < nkt; ++ot) {
            const uint32_t shift = j->tile_shift[ot];
            const uint32_t sa = (shift <= 127u) ? shift : (shift >> 1);
            const uint32_t sb = (shift <= 127u) ? 0u : (shift - sa);
            const HVX_Vector vsa = sa ? Q6_Vqf32_vadd_VsfVsf(hvx_vec_splat_f32(nemo_f32_pow2(sa)), vzero) : vzero;
            const HVX_Vector vsb = sb ? Q6_Vqf32_vadd_VsfVsf(hvx_vec_splat_f32(nemo_f32_pow2(sb)), vzero) : vzero;
            const HVX_Vector g0 = sa ? Q6_Vqf32_vmpy_Vqf32Vqf32(vw0, vsa) : vw0;
            const HVX_Vector g1 = sa ? Q6_Vqf32_vmpy_Vqf32Vqf32(vw1, vsa) : vw1;

            const HVX_Vector vp_pair = ((const HVX_Vector *)(rt_base + (size_t)ot * OXN_TILE_ELMS))[p];
            /* Deinterleave [r0[0], r1[0], r0[1], r1[1], ..., r0[31], r1[31]] -> even=r0, odd=r1. */
            const HVX_VectorPair d = Q6_W_vdeal_VVR(vp_pair, vp_pair, -2);
            const HVX_Vector h0 = Q6_V_lo_W(d); /* low 32 halfwords = r0[0..31] */
            const HVX_Vector h1 = Q6_V_hi_W(d); /* low 32 halfwords = r1[0..31] */

            const HVX_VectorPair f0 = Q6_Wqf32_vmpy_VhfVhf(h0, v_1hf);
            /* If shift > 127, apply 2^sb to the widened dot product and 2^sa to weight so neither overflows. */
            const HVX_Vector f0_lo = sb ? Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(f0), vsb) : Q6_V_lo_W(f0);
            const HVX_Vector f0_hi = sb ? Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(f0), vsb) : Q6_V_hi_W(f0);
            const HVX_Vector s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(f0_lo, g0));
            const HVX_Vector s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(f0_hi, g0));
            const HVX_VectorPair r0_inter = Q6_W_vshuff_VVR(s1, s0, -4);
            float *d0 = j->y_raw + (size_t)r0 * j->K + ot * 32u;
            if (j->accum) {
                hvx_vmemu(d0) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(hvx_vmemu(d0), Q6_V_lo_W(r0_inter)));
            } else {
                hvx_vmemu(d0) = Q6_V_lo_W(r0_inter);
            }
            if (r1 < valid) {
                const HVX_VectorPair f1 = Q6_Wqf32_vmpy_VhfVhf(h1, v_1hf);
                const HVX_Vector f1_lo = sb ? Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(f1), vsb) : Q6_V_lo_W(f1);
                const HVX_Vector f1_hi = sb ? Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(f1), vsb) : Q6_V_hi_W(f1);
                const HVX_Vector t0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(f1_lo, g1));
                const HVX_Vector t1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(f1_hi, g1));
                const HVX_VectorPair r1_inter = Q6_W_vshuff_VVR(t1, t0, -4);
                float *d1 = j->y_raw + (size_t)r1 * j->K + ot * 32u;
                if (j->accum) {
                    hvx_vmemu(d1) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(hvx_vmemu(d1), Q6_V_lo_W(r1_inter)));
                } else {
                    hvx_vmemu(d1) = Q6_V_lo_W(r1_inter);
                }
            }
        }
    }
}

struct nemo_accum_dup_job {
    float          *acc_row;    /* x_raw (reused after W2): old_y[0..K] loaded from DDR */
    const float    *y_raw;      /* cnt x K scaled contributions from current 32-row chunk */
    const struct oxn_nemo_mxfp4_route *routes;
    uint32_t        first_i;    /* first index in 0..cnt matching dst_idx */
    uint32_t        cnt;
    uint32_t        dst_idx;
    uint32_t        K;
};

/* Pure-HVX sequential FP32 accumulation for duplicate dst_idx rows within one 32-row chunk.
 * Preserves exact route order matching the emulator/reference without extra VTCM. */
static __attribute__((noinline)) void nemo_mxfp4_accum_dup_worker(void *arg, uint32_t tid, uint32_t nw) {
    struct nemo_accum_dup_job *j = (struct nemo_accum_dup_job *)arg;
    const uint32_t nkt = j->K / 32u;
    for (uint32_t ot = tid; ot < nkt; ot += nw) {
        HVX_Vector acc = hvx_vmemu(j->acc_row + ot * 32u);
        for (uint32_t r = j->first_i; r < j->cnt; ++r) {
            if (j->routes[r].dst_idx == j->dst_idx) {
                const HVX_Vector addv = hvx_vmemu(j->y_raw + (size_t)r * j->K + ot * 32u);
                acc = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(acc, addv));
            }
        }
        hvx_vmemu(j->acc_row + ot * 32u) = acc;
    }
}

/* =========================================================================
 * T0 HMX systolic FP16 dot (zero HVX). Weight-column-outer for locality.
 * ========================================================================= */
static __attribute__((noinline)) void nemo_mxfp4_dot_block(
        uint16_t * restrict out, uint32_t out_stride_r,
        const uint16_t * restrict act, const uint16_t * restrict wt,
        const uint16_t * restrict scales,
        uint32_t R, uint32_t C, uint32_t nkt, const volatile uint8_t *active) {
    asm volatile(HMX_SET_BIAS("%0") :: "r"((unsigned int)scales));
    const size_t dot_stride = (size_t)nkt * OXN_TILE_ELMS;
    const uint32_t n_loops  = nkt / 32u;
    const uint32_t rem      = nkt % 32u;
    const uint32_t rem_rng  = 2048u * rem - 1u;

    for (uint32_t c = 0; c < C; ++c) {
        const uint16_t *col_base = wt + (size_t)c * dot_stride;
        for (uint32_t r = 0; r < R; ++r) {
            const uint16_t *rt = act + (size_t)r * dot_stride;
            const uint16_t *ct = col_base;
            uint16_t *out_tile = out + ((size_t)r * out_stride_r + c) * OXN_TILE_ELMS;
            asm volatile(HMX_CLRACC_F16());
            if (active) {
                /* Scalar T0 only. Keep one accumulator and original K order.
                 * Each deep packet spans at most 32 consecutive tiles. */
                for (uint32_t k = 0; k < nkt;) {
                    if (!active[k]) { ++k; continue; }
                    const uint32_t first = k++;
                    while (k < nkt && k - first < 32u && active[k]) ++k;
                    const size_t off = (size_t)first * OXN_TILE_ELMS;
                    asm volatile(HMX_LOAD_MPY_DEEP_F16("%1", "%2", "%0") ::
                        "r"(2048u * (k - first) - 1u), "r"(rt + off), "r"(ct + off));
                }
            } else {
                for (uint32_t l = 0; l < n_loops; ++l) {
                    asm volatile(HMX_LOAD_MPY_DEEP_F16("%1", "%2", "%0") :: "r"(65535), "r"(rt), "r"(ct));
                    rt += 32u * OXN_TILE_ELMS;
                    ct += 32u * OXN_TILE_ELMS;
                }
                if (rem) {
                    asm volatile(HMX_LOAD_MPY_DEEP_F16("%1", "%2", "%0") :: "r"(rem_rng), "r"(rt), "r"(ct));
                }
            }
            asm volatile(HMX_STORE_AFTER_F16("%0", "%1") :: "r"(out_tile), "r"(0) : "memory");
        }
    }
}

/* =========================================================================
 * T0 driver: full multi-expert validation + double-buffered pipeline.
 * ========================================================================= */
static inline void nemo_dcinva_range(const void *ptr, uint32_t bytes) {
    const uintptr_t start = (uintptr_t)ptr & ~(uintptr_t)31u;
    const uintptr_t end   = ((uintptr_t)ptr + bytes + 31u) & ~(uintptr_t)31u;
    for (uintptr_t a = start; a < end; a += 32u) {
        asm volatile("dcinva(%0)" :: "r"(a) : "memory");
    }
    asm volatile("syncht" ::: "memory");
}

static __attribute__((noinline)) int nemo_mxfp4_validate_descs(
        const struct oxn_moe_slot *slots, uint32_t n_slots,
        const struct oxn_nemo_mxfp4_desc *descs, uint32_t E,
        const struct oxn_nemo_mxfp4_route *routes, uint32_t total_r,
        uint32_t y_slot, uint32_t y_off, uint64_t y_bytes,
        uint32_t n_x, uint32_t n_y, uint32_t K, uint32_t FF) {
    const uint64_t mat_bytes = oxn_nemo_mxfp4_matrix_bytes(K, FF);
    const uint64_t r_total_bytes = (uint64_t)total_r * sizeof(struct oxn_nemo_mxfp4_route);
    nemo_dcinva_range(descs, E * (uint32_t)sizeof(struct oxn_nemo_mxfp4_desc));
    nemo_dcinva_range(routes, total_r * (uint32_t)sizeof(struct oxn_nemo_mxfp4_route));
    for (uint32_t e = 0; e < E; ++e) {
        const struct oxn_nemo_mxfp4_desc *d = &descs[e];
        if ((d->reserved[0] && d->reserved[0] != OXN_NEMO_EMAX_TAG &&
             d->reserved[0] != OXN_NEMO_EMAX6_TAG) || d->reserved[1]) return -10;
        if (d->m_rows == 0u || d->m_rows > total_r) return -11;
        if (d->w1_slot >= n_slots || !slots[d->w1_slot].va || !slots[d->w1_slot].bytes) return -12;
        if (d->w2_slot >= n_slots || !slots[d->w2_slot].va || !slots[d->w2_slot].bytes) return -13;
        if ((d->w1_off & 127u) || (d->w2_off & 127u)) return -14;
        if (d->w1_off > slots[d->w1_slot].bytes || mat_bytes > (uint64_t)(slots[d->w1_slot].bytes - d->w1_off)) return -15;
        if (d->w2_off > slots[d->w2_slot].bytes || mat_bytes > (uint64_t)(slots[d->w2_slot].bytes - d->w2_off)) return -16;
        if (oxn_nemo_ranges_overlap(y_slot, y_off, y_bytes, d->w1_slot, d->w1_off, mat_bytes)) return -17;
        if (oxn_nemo_ranges_overlap(y_slot, y_off, y_bytes, d->w2_slot, d->w2_off, mat_bytes)) return -18;
        if (d->reserved[0]) {
            const uint64_t span = mat_bytes + (d->reserved[0] == OXN_NEMO_EMAX6_TAG
                ? OXN_NEMO_EMAX6_BYTES : OXN_NEMO_EMAX_BYTES);
            if (span > slots[d->w2_slot].bytes - d->w2_off ||
                oxn_nemo_ranges_overlap(y_slot, y_off, y_bytes, d->w2_slot, d->w2_off, span))
                return -10;
        }
        if ((d->route_off & 15u)) return -19;
        const uint64_t r_need = (uint64_t)d->m_rows * sizeof(struct oxn_nemo_mxfp4_route);
        if ((uint64_t)d->route_off > r_total_bytes || r_need > r_total_bytes - d->route_off) return -20;
        const struct oxn_nemo_mxfp4_route *rp = (const struct oxn_nemo_mxfp4_route *)((const uint8_t *)routes + d->route_off);
        for (uint32_t i = 0; i < d->m_rows; ++i) {
            if (rp[i].reserved || rp[i].src_idx >= n_x || rp[i].dst_idx >= n_y || !nemo_is_finite_f32(rp[i].weight)) {
                return -21;
            }
        }
    }
    return 0;
}

int oxn_nemo_mxfp4_run(uint8_t *vtcm, uint32_t vtcm_bytes, dma_queue *dq,
                       struct oxn_hvx_pool *pool,
                       const struct oxn_moe_slot *slots, uint32_t n_slots,
                       const uint8_t *x_base, uint32_t n_x,
                       uint8_t *y_base, uint32_t n_y,
                       const struct oxn_nemo_mxfp4_desc *descs, uint32_t E,
                       const struct oxn_nemo_mxfp4_route *routes, uint32_t total_r,
                       uint32_t x_slot, uint32_t x_off,
                       uint32_t y_slot, uint32_t y_off,
                       uint32_t K, uint32_t FF, uint32_t flags,
                       struct oxn_gemm_stats *st) {
    (void)x_slot;
    (void)x_off;
    if (!st) return -1;
    memset(st, 0, sizeof(*st));
    if (!vtcm || !dq || !slots || !x_base || !y_base || !descs || !routes) return -1;
    if (!pool || pool->n_workers == 0u) return -2;

    const uint64_t t_start = nemo_cycles();
    const uint64_t y_bytes = (uint64_t)n_y * K * 4ull;
    const int vrc = nemo_mxfp4_validate_descs(slots, n_slots, descs, E, routes, total_r,
                                              y_slot, y_off, y_bytes, n_x, n_y, K, FF);
    if (vrc != 0) return vrc;

    struct oxn_nemo_mxfp4_plan plan;
    if (oxn_nemo_mxfp4_plan_vtcm(K, FF, vtcm_bytes, &plan) != 0) return -3;

    const uint32_t nkt = K / 32u;
    const uint32_t nff = FF / 32u;
    const uint32_t is_x_fp16 = (flags & OXN_NEMO_MOE_F_X_FP16) ? 1u : 0u;
    const uint32_t is_accum  = (flags & OXN_NEMO_MOE_F_Y_ACCUM) ? 1u : 0u;
    const uint32_t is_w2_tr  = (flags & OXN_NEMO_MOE_F_W2_TRANSPOSED) ? 1u : 0u;
    const uint32_t x_row_bytes = K * (is_x_fp16 ? 2u : 4u);
    const uint32_t y_row_bytes = K * 4u;

    /* Partition VTCM (all 2048-B aligned except packed header tables). */
    uint8_t *p = vtcm;
    uint16_t *scales      = (uint16_t *)(p + 0u);
    uint16_t *e2m1_lut64  = (uint16_t *)(p + 256u);
    uint8_t  *tile_shift  = p + 384u;
    uint16_t *r2h_c0      = (uint16_t *)(p + 512u);
    uint16_t *r2h_p0      = (uint16_t *)(p + 640u);
    uint16_t *r2h_p1      = (uint16_t *)(p + 768u);
    uint16_t *r2h_p2      = (uint16_t *)(p + 896u);
    uint16_t *sub_m0_lut64 = (uint16_t *)(p + 1024u);
    uint16_t *sub_m1_lut64 = (uint16_t *)(p + 1152u);
    uint32_t *unpacks     = (uint32_t *)(p + 1280u);
    uint32_t *x_max_w      = (uint32_t *)(p + 1312u); /* 8 * 4 B -> 1344 B */
    uint32_t *h_max_w      = (uint32_t *)(p + 1344u); /* 8 * 4 B -> 1376 B */
    uint8_t  *worker_tmp   = p + 1408u; /* 8 * 6144 = 49152 B -> ends at 50560 B */
    uint8_t  *tile_emax_w  = p + 51200u; /* 8 * 128 B -> 52224 B */
    uint8_t  *tile_w_shift = p + 52224u; /* 128 B -> 52352 B (< 65536 hdr_sz) */
    uint8_t  *decoded_max = p + 52352u; /* 256 B, within the 64 KiB header */
    p += plan.hdr_sz;

    uint8_t  *pbuf[2];
    pbuf[0] = p; p += plan.pbuf_sz;
    pbuf[1] = p; p += plan.pbuf_sz;
    uint8_t  *x_raw = p; p += plan.raw_chunk_sz;
    float    *y_raw = (float *)p; p += plan.raw_chunk_sz;
    uint16_t *x_tiles = (uint16_t *)p; p += plan.x_tiles_sz;
    uint16_t *h_tiles = (uint16_t *)p; p += plan.h_tiles_sz;
    uint16_t *y_tiles = (uint16_t *)p; p += plan.y_tiles_sz;
    uint16_t *w_fp16[2];
    w_fp16[0] = (uint16_t *)p; p += plan.wfp16_sz;
    w_fp16[1] = (uint16_t *)p; p += plan.wfp16_sz;

    st->vtcm_used = (uint32_t)(p - vtcm);
    st->rblk = plan.r_max;
    st->cblk = plan.c1 | (plan.c2 << 16);
    if (st->vtcm_used > vtcm_bytes) return -3;

    /* Initialize HMX identity column scale (1.0h, zero bias) and VTCM LUTs. */
    {
        volatile uint32_t *s32 = (volatile uint32_t *)scales;
        for (uint32_t i = 0; i < 32u; ++i) s32[i] = 0x00003c00u;
        for (uint32_t i = 32u; i < 64u; ++i) s32[i] = 0u;
        nemo_init_lut64(e2m1_lut64, nemo_e2m1_lut_src);
        nemo_init_lut64(r2h_c0, nemo_r2h_c0_src);
        nemo_init_lut64(r2h_p0, nemo_r2h_p0_src);
        nemo_init_lut64(r2h_p1, nemo_r2h_p1_src);
        nemo_init_lut64(r2h_p2, nemo_r2h_p2_src);
        nemo_init_lut64(sub_m0_lut64, nemo_sub_m0_src);
        nemo_init_lut64(sub_m1_lut64, nemo_sub_m1_src);
        asm volatile("syncht" ::: "memory");
    }

    const uint32_t nw = oxn_hvx_pool_enter(pool);
    if (nw == 0u) return -4;

    uint32_t pushed = 0u, popped = 0u;
    uint64_t wait_cycles = 0u, hmx_cycles = 0u, hvx_cycles = 0u;
    uint32_t strip_seq = 0u;
    int rc = 0;
    const uint32_t strip_rows = plan.r_max * 32u;

    for (uint32_t e = 0u; e < E; ++e) {
        const struct oxn_nemo_mxfp4_desc *d = &descs[e];
        const struct oxn_nemo_mxfp4_route *rp =
            (const struct oxn_nemo_mxfp4_route *)((const uint8_t *)routes + d->route_off);

        const uint8_t *w1 = slots[d->w1_slot].va + d->w1_off;
        const uint8_t *w2 = slots[d->w2_slot].va + d->w2_off;

        const uint8_t *emax = NULL;
        const int compact = d->reserved[0] == OXN_NEMO_EMAX6_TAG;
        if (d->reserved[0]) {
            if (!is_w2_tr) { rc = -10; goto out; }
            emax = w2 + oxn_nemo_mxfp4_matrix_bytes(K, FF);
            nemo_dcinva_range(emax, compact ? OXN_NEMO_EMAX6_BYTES : OXN_NEMO_EMAX_BYTES);
            if (compact) {
                /* Four 6-bit W1 exponents per 3 bytes, followed by raw W2.
                 * All maxima are checked against unpacked strips before dot. */
                for (uint32_t i = 0; i < nff; ++i) {
                    const uint32_t b = i * 6u;
                    const uint32_t v = emax[b >> 3] | ((uint32_t)emax[(b >> 3) + 1u] << 8);
                    decoded_max[i] = (uint8_t)(96u + ((v >> (b & 7u)) & 63u));
                }
                for (uint32_t i = 0; i < nkt; ++i) decoded_max[128u + i] = emax[96u + i];
                emax = decoded_max;
            }
        }
        for (uint32_t row0 = 0u; row0 < d->m_rows; row0 += strip_rows) {
            const uint32_t chunk_rows = (d->m_rows - row0 < strip_rows) ? (d->m_rows - row0) : strip_rows;
            const uint32_t R = (chunk_rows + 31u) / 32u;
            if (e == 0u && row0 == 0u && nemo_push_strip(dq, &pushed, &popped, &wait_cycles, pbuf[0], w1,
                                0u, plan.c1, nff, nkt, 0, &strip_seq)) {
                rc = -5;
                goto out;
            }

            /* 1. Gather X rows into x_raw (32 rows at a time) and pack into X_tiles. */
            memset(x_max_w, 0, nw * sizeof(uint32_t));
            for (uint32_t rt = 0u; rt < R; ++rt) {
                const uint32_t base_r = row0 + rt * 32u;
                const uint32_t cnt = (d->m_rows - base_r < 32u) ? (d->m_rows - base_r) : 32u;
                uint32_t last_xseq = 0u;
                uint32_t i = 0u;
                while (i < cnt) {
                    const uint32_t s0 = rp[base_r + i].src_idx;
                    uint32_t run = 1u;
                    while (i + run < cnt && rp[base_r + i + run].src_idx == s0 + run) run++;
                    if (nemo_push_1d(dq, &pushed, &popped, &wait_cycles,
                                     x_raw + i * x_row_bytes, x_base + (size_t)s0 * x_row_bytes,
                                     run * x_row_bytes, &last_xseq) != 0) {
                        rc = -6;
                        goto out;
                    }
                    i += run;
                }
                wait_cycles += nemo_wait_seq(dq, &popped, last_xseq);
                struct nemo_x_pack_job xj = {
                    .x_tiles = x_tiles, .x_raw = x_raw, .x_max_w = x_max_w,
                    .rt = rt, .valid_rows = cnt, .K = K, .is_fp16 = is_x_fp16
                };
                const uint64_t hv0 = nemo_cycles();
                oxn_hvx_pool_submit(pool, nemo_mxfp4_x_pack_worker, &xj);
                oxn_hvx_pool_wait(pool);
                hvx_cycles += nemo_cycles() - hv0;
            }
            uint32_t x_max_h = 0u;
            for (uint32_t t = 0u; t < nw; ++t) {
                if (x_max_w[t] > x_max_h) x_max_h = x_max_w[t];
            }
            if (x_max_h >= 0x7c00u) {
                /* Reject non-finite or >65504 FP32 inputs before HMX W1 matmul. */
                rc = -9;
                goto out;
            }
            const uint32_t w1_e_cap = nemo_calc_e_cap(x_max_h, K);

            wait_cycles += nemo_wait_seq(dq, &popped, strip_seq);

            /* 3. W1 GEMM: double-buffered HVX E2M1->FP16 unpack overlapped with FP16 HMX. */
            *unpacks = 0u;
            memset(tile_w_shift, 0, nff);
            if (emax) {
                for (uint32_t i = 0; i < nff; ++i) {
                    const uint32_t m = emax[i];
                    if (m > w1_e_cap) tile_w_shift[i] = (uint8_t)(m - w1_e_cap);
                }
            }
            memset(tile_shift, 0, nff);
            memset(tile_emax_w, 0, nw * 128u);
            uint32_t x_a_shift = 0u;
            const uint32_t n_cb1 = (nff + plan.c1 - 1u) / plan.c1;
            if (n_cb1 > 1u) {
                if (nemo_push_strip(dq, &pushed, &popped, &wait_cycles, pbuf[1], w1,
                                    plan.c1, plan.c1, nff, nkt, 0, &strip_seq)) {
                    rc = -5;
                    goto out;
                }
            }
            struct nemo_unpack_job uj_cur = {
                .dst_wt = w_fp16[0], .src_pbuf = pbuf[0], .e2m1_lut64 = e2m1_lut64,
                .sub_m0_lut64 = sub_m0_lut64, .sub_m1_lut64 = sub_m1_lut64,
                .tile_w_shift = tile_w_shift, .tile_emax_w = tile_emax_w, .worker_tmp = worker_tmp,
                .unpacks = unpacks, .has_max = emax != NULL, .e_cap = w1_e_cap, .ot0 = 0u, .cb_cnt = (nff < plan.c1) ? nff : plan.c1,
                .nkt = nkt
            };
            {
                const uint64_t hv0 = nemo_cycles();
                oxn_hvx_pool_submit(pool, nemo_mxfp4_unpack_rm_worker, &uj_cur);
                oxn_hvx_pool_wait(pool);
                hvx_cycles += nemo_cycles() - hv0;
            }
            for (uint32_t cb = 0u; cb < n_cb1; ++cb) {
                const uint32_t ot0 = cb * plan.c1;
                const uint32_t cb_cnt = (nff - ot0 < plan.c1) ? (nff - ot0) : plan.c1;
                uint32_t need_a = x_a_shift;
                for (uint32_t c = 0u; c < cb_cnt; ++c) {
                    const uint32_t ot = ot0 + c;
                    uint32_t em = 0u;
                    for (uint32_t t = 0u; t < nw; ++t) {
                        const uint32_t v = tile_emax_w[t * 128u + ot];
                        if (v > em) em = v;
                    }
                    if (emax && em != emax[ot]) { rc = -10; goto out; }
                    const uint32_t ws = tile_w_shift[ot];
                    const uint32_t e_eff = (em > ws) ? (em - ws) : 0u;
                    const uint32_t ash = nemo_calc_a_shift(x_max_h, K, e_eff);
                    if (ash > need_a) need_a = ash;
                }
                if (need_a > x_a_shift) {
                    struct nemo_scale_tiles_job sj = {
                        .tiles = x_tiles, .n_tiles = R * nkt, .shift = need_a - x_a_shift
                    };
                    const uint64_t hv0 = nemo_cycles();
                    oxn_hvx_pool_submit(pool, nemo_mxfp4_scale_tiles_worker, &sj);
                    oxn_hvx_pool_wait(pool);
                    hvx_cycles += nemo_cycles() - hv0;
                    x_a_shift = need_a;
                }
                for (uint32_t c = 0u; c < cb_cnt; ++c) {
                    const uint32_t ot = ot0 + c;
                    tile_shift[ot] = (uint8_t)(tile_w_shift[ot] + x_a_shift);
                }
                const int has_next = (cb + 1u < n_cb1);
                /* The final unpack is complete. Reuse its packed buffer
                 * while HMX consumes the independent FP16 strip. */
                if (!has_next && nemo_push_strip(dq, &pushed, &popped, &wait_cycles, pbuf[0], w2,
                                                0u, plan.c2, nkt, nff, is_w2_tr, &strip_seq)) {
                    rc = -5;
                    goto out;
                }
                struct nemo_unpack_job uj_next;
                if (has_next) {
                    const uint32_t next_ot0 = (cb + 1u) * plan.c1;
                    wait_cycles += nemo_wait_seq(dq, &popped, strip_seq);
                    if (cb + 2u < n_cb1) {
                        if (nemo_push_strip(dq, &pushed, &popped, &wait_cycles, pbuf[cb & 1u], w1,
                                            (cb + 2u) * plan.c1, plan.c1, nff, nkt, 0, &strip_seq)) {
                            rc = -5;
                            goto out;
                        }
                    }
                    uj_next = (struct nemo_unpack_job){
                        .dst_wt = w_fp16[(cb + 1u) & 1u], .src_pbuf = pbuf[(cb + 1u) & 1u], .e2m1_lut64 = e2m1_lut64,
                        .sub_m0_lut64 = sub_m0_lut64, .sub_m1_lut64 = sub_m1_lut64,
                        .tile_w_shift = tile_w_shift, .tile_emax_w = tile_emax_w, .worker_tmp = worker_tmp,
                        .unpacks = unpacks, .has_max = emax != NULL, .e_cap = w1_e_cap, .ot0 = next_ot0,
                        .cb_cnt = (nff - next_ot0 < plan.c1) ? (nff - next_ot0) : plan.c1,
                        .nkt = nkt
                    };
                    oxn_hvx_pool_submit(pool, nemo_mxfp4_unpack_rm_worker, &uj_next);
                }
                const uint64_t h0 = nemo_cycles();
                nemo_mxfp4_dot_block(h_tiles + (size_t)ot0 * OXN_TILE_ELMS, nff,
                                     x_tiles, w_fp16[cb & 1u], scales, R, cb_cnt, nkt, NULL);
                asm volatile("syncht" ::: "memory");
                hmx_cycles += nemo_cycles() - h0;
                if (has_next) {
                    const uint64_t hv0 = nemo_cycles();
                    oxn_hvx_pool_wait(pool);
                    hvx_cycles += nemo_cycles() - hv0;
                }
            }

            /* 4. In-place soft-clamped ReLU^2 on H_tiles (restores W1 tile_shift if > 0). */
            /* One row tile has one writer per K block. Reserve 128 B
             * after decoded_max inside the 64 KiB VTCM header. */
            uint8_t *active = is_w2_tr && R == 1u && nff <= 128u ? vtcm + 52608u : NULL;
            memset(h_max_w, 0, nw * sizeof(uint32_t));
            {
                struct nemo_relu2_job rj = {
                    .active = active, .h_tiles = h_tiles, .tile_shift = tile_shift,
                    .r2h_c0 = r2h_c0, .r2h_p0 = r2h_p0, .r2h_p1 = r2h_p1, .r2h_p2 = r2h_p2,
                    .h_max_w = h_max_w, .R = R, .nff = nff
                };
                const uint64_t hv0 = nemo_cycles();
                oxn_hvx_pool_submit(pool, nemo_mxfp4_relu2_worker, &rj);
                oxn_hvx_pool_wait(pool);
                hvx_cycles += nemo_cycles() - hv0;
            }
            /* A single live channel keeps its entire tile. Avoid rescanning
             * a dense mask for every output tile on the usual dense path. */
            if (active) {
                const volatile uint8_t *mask = active;
                uint32_t i = 0u;
                while (i < nff && mask[i]) ++i;
                if (i == nff) active = NULL;
            }
            uint32_t h_max_h = 0u;
            for (uint32_t t = 0u; t < nw; ++t) {
                if (h_max_w[t] > h_max_h) h_max_h = h_max_w[t];
            }
            const uint32_t w2_e_cap = nemo_calc_e_cap(h_max_h, FF);

            wait_cycles += nemo_wait_seq(dq, &popped, strip_seq);

            /* 6. W2 GEMM: double-buffered HVX E2M1->FP16 unpack overlapped with FP16 HMX. */
            memset(tile_w_shift, 0, nkt);
            if (emax) {
                for (uint32_t i = 0; i < nkt; ++i) {
                    const uint32_t m = emax[128u + i];
                    if (m > w2_e_cap) tile_w_shift[i] = (uint8_t)(m - w2_e_cap);
                }
            }
            memset(tile_shift, 0, nkt);
            memset(tile_emax_w, 0, nw * 128u);
            uint32_t h_a_shift = 0u;
            const oxn_pool_fn w2_fn = is_w2_tr ? nemo_mxfp4_unpack_w2_tr_worker : nemo_mxfp4_unpack_rm_worker;
            const uint32_t n_cb2 = (nkt + plan.c2 - 1u) / plan.c2;
            if (n_cb2 > 1u) {
                if (nemo_push_strip(dq, &pushed, &popped, &wait_cycles, pbuf[1], w2,
                                    plan.c2, plan.c2, nkt, nff, is_w2_tr, &strip_seq)) {
                    rc = -5;
                    goto out;
                }
            }
            uj_cur = (struct nemo_unpack_job){
                .dst_wt = w_fp16[0], .src_pbuf = pbuf[0], .e2m1_lut64 = e2m1_lut64,
                .sub_m0_lut64 = sub_m0_lut64, .sub_m1_lut64 = sub_m1_lut64,
                .tile_w_shift = tile_w_shift, .tile_emax_w = tile_emax_w, .worker_tmp = worker_tmp,
                .unpacks = unpacks, .has_max = emax != NULL, .e_cap = w2_e_cap,
                .ot0 = 0u, .cb_cnt = (nkt < plan.c2) ? nkt : plan.c2,
                .nkt = nff, .active = active
            };
            {
                const uint64_t hv0 = nemo_cycles();
                if (is_w2_tr && !emax) {
                    oxn_hvx_pool_submit(pool, nemo_mxfp4_scan_w2_tr_worker, &uj_cur);
                    oxn_hvx_pool_wait(pool);
                }
                oxn_hvx_pool_submit(pool, w2_fn, &uj_cur);
                oxn_hvx_pool_wait(pool);
                hvx_cycles += nemo_cycles() - hv0;
            }
            for (uint32_t cb = 0u; cb < n_cb2; ++cb) {
                const uint32_t ot0 = cb * plan.c2;
                const uint32_t cb_cnt = (nkt - ot0 < plan.c2) ? (nkt - ot0) : plan.c2;
                uint32_t need_a = h_a_shift;
                for (uint32_t c = 0u; c < cb_cnt; ++c) {
                    const uint32_t ot = ot0 + c;
                    uint32_t em = 0u;
                    for (uint32_t t = 0u; t < nw; ++t) {
                        const uint32_t v = tile_emax_w[t * 128u + ot];
                        if (v > em) em = v;
                    }
                    /* Never trust trailer data to choose an excessive shift. */
                    if (emax && em != emax[128u + ot]) { rc = -10; goto out; }
                    const uint32_t ws = tile_w_shift[ot];
                    const uint32_t e_eff = (em > ws) ? (em - ws) : 0u;
                    const uint32_t ash = nemo_calc_a_shift(h_max_h, FF, e_eff);
                    if (ash > need_a) need_a = ash;
                }
                if (need_a > h_a_shift) {
                    struct nemo_scale_tiles_job sj = {
                        .tiles = h_tiles, .n_tiles = R * nff, .shift = need_a - h_a_shift
                    };
                    const uint64_t hv0 = nemo_cycles();
                    oxn_hvx_pool_submit(pool, nemo_mxfp4_scale_tiles_worker, &sj);
                    oxn_hvx_pool_wait(pool);
                    hvx_cycles += nemo_cycles() - hv0;
                    h_a_shift = need_a;
                }
                for (uint32_t c = 0u; c < cb_cnt; ++c) {
                    const uint32_t ot = ot0 + c;
                    tile_shift[ot] = (uint8_t)(tile_w_shift[ot] + h_a_shift);
                }
                const int has_next = (cb + 1u < n_cb2);
                if (!has_next) {
                    const uint32_t next = row0 + chunk_rows < d->m_rows ? e : e + 1u;
                    if (next < E) {
                        const struct oxn_nemo_mxfp4_desc *nd = &descs[next];
                        const uint8_t *src = slots[nd->w1_slot].va + nd->w1_off;
                        if (nemo_push_strip(dq, &pushed, &popped, &wait_cycles, pbuf[0], src,
                                            0u, plan.c1, nff, nkt, 0, &strip_seq)) {
                            rc = -5;
                            goto out;
                        }
                    }
                }
                struct nemo_unpack_job uj_next;
                if (has_next) {
                    const uint32_t next_ot0 = (cb + 1u) * plan.c2;
                    wait_cycles += nemo_wait_seq(dq, &popped, strip_seq);
                    if (cb + 2u < n_cb2) {
                        if (nemo_push_strip(dq, &pushed, &popped, &wait_cycles, pbuf[cb & 1u], w2,
                                            (cb + 2u) * plan.c2, plan.c2, nkt, nff, is_w2_tr, &strip_seq)) {
                            rc = -5;
                            goto out;
                        }
                    }
                    uj_next = (struct nemo_unpack_job){
                        .dst_wt = w_fp16[(cb + 1u) & 1u], .src_pbuf = pbuf[(cb + 1u) & 1u], .e2m1_lut64 = e2m1_lut64,
                        .sub_m0_lut64 = sub_m0_lut64, .sub_m1_lut64 = sub_m1_lut64,
                        .tile_w_shift = tile_w_shift, .tile_emax_w = tile_emax_w, .worker_tmp = worker_tmp,
                        .unpacks = unpacks, .has_max = emax != NULL, .e_cap = w2_e_cap,
                        .ot0 = next_ot0, .cb_cnt = (nkt - next_ot0 < plan.c2) ? (nkt - next_ot0) : plan.c2,
                        .nkt = nff, .active = active
                    };
                    if (is_w2_tr && !emax) {
                        oxn_hvx_pool_submit(pool, nemo_mxfp4_scan_w2_tr_worker, &uj_next);
                        oxn_hvx_pool_wait(pool);
                    }
                    oxn_hvx_pool_submit(pool, w2_fn, &uj_next);
                }
                const uint64_t h0 = nemo_cycles();
                nemo_mxfp4_dot_block(y_tiles + (size_t)ot0 * OXN_TILE_ELMS, nkt,
                                     h_tiles, w_fp16[cb & 1u], scales, R, cb_cnt, nff, active);
                asm volatile("syncht" ::: "memory");
                hmx_cycles += nemo_cycles() - h0;
                if (has_next) {
                    const uint64_t hv0 = nemo_cycles();
                    oxn_hvx_pool_wait(pool);
                    hvx_cycles += nemo_cycles() - hv0;
                }
            }

            /* A successful command certifies exactly one unpack per strip.
             * Check after the last pool fence and before publishing any rows. */
            const uint32_t retry_shift = *unpacks - (n_cb1 + n_cb2);
            if (retry_shift != 0u) { rc = -10; goto out; }

            /* 7. Scatter/accumulate Y_tiles -> y_raw -> DDR in 32-row chunks. */
            for (uint32_t rt = 0u; rt < R; ++rt) {
                const uint32_t base_r = row0 + rt * 32u;
                const uint32_t cnt = (d->m_rows - base_r < 32u) ? (d->m_rows - base_r) : 32u;
                int has_dup = 0;
                if (is_accum) {
                    for (uint32_t i = 0u; i < cnt && !has_dup; ++i) {
                        const uint32_t di = rp[base_r + i].dst_idx;
                        for (uint32_t j = i + 1u; j < cnt; ++j) {
                            if (rp[base_r + j].dst_idx == di) {
                                has_dup = 1;
                                break;
                            }
                        }
                    }
                }
                if (is_accum && has_dup) {
                    /* Unpack all scaled contributions into y_raw (no overwrite), then reuse
                     * x_raw (dead after step 3) to accumulate each unique dst_idx sequentially. */
                    struct nemo_y_unpack_job yj = {
                        .y_tiles = y_tiles, .tile_shift = tile_shift, .y_raw = y_raw,
                        .routes = rp + base_r, .rt = rt, .valid_rows = cnt, .K = K, .accum = 0u
                    };
                    const uint64_t hv0 = nemo_cycles();
                    oxn_hvx_pool_submit(pool, nemo_mxfp4_y_unpack_worker, &yj);
                    oxn_hvx_pool_wait(pool);
                    hvx_cycles += nemo_cycles() - hv0;

                    for (uint32_t i = 0u; i < cnt; ++i) {
                        const uint32_t d0 = rp[base_r + i].dst_idx;
                        int seen = 0;
                        for (uint32_t prev = 0u; prev < i; ++prev) {
                            if (rp[base_r + prev].dst_idx == d0) { seen = 1; break; }
                        }
                        if (seen) continue;
                        uint32_t seq = 0u;
                        if (nemo_push_1d(dq, &pushed, &popped, &wait_cycles,
                                         x_raw, y_base + (size_t)d0 * y_row_bytes,
                                         y_row_bytes, &seq) != 0) {
                            rc = -7;
                            goto out;
                        }
                        wait_cycles += nemo_wait_seq(dq, &popped, seq);
                        struct nemo_accum_dup_job aj = {
                            .acc_row = (float *)x_raw, .y_raw = y_raw,
                            .routes = rp + base_r, .first_i = i, .cnt = cnt,
                            .dst_idx = d0, .K = K
                        };
                        const uint64_t ah0 = nemo_cycles();
                        oxn_hvx_pool_submit(pool, nemo_mxfp4_accum_dup_worker, &aj);
                        oxn_hvx_pool_wait(pool);
                        hvx_cycles += nemo_cycles() - ah0;
                        if (nemo_push_1d(dq, &pushed, &popped, &wait_cycles,
                                         y_base + (size_t)d0 * y_row_bytes, x_raw,
                                         y_row_bytes, &seq) != 0) {
                            rc = -8;
                            goto out;
                        }
                        wait_cycles += nemo_wait_seq(dq, &popped, seq);
                    }
                    continue;
                }
                if (is_accum) {
                    uint32_t last_rseq = 0u;
                    uint32_t i = 0u;
                    while (i < cnt) {
                        const uint32_t d0 = rp[base_r + i].dst_idx;
                        uint32_t run = 1u;
                        while (i + run < cnt && rp[base_r + i + run].dst_idx == d0 + run) run++;
                        if (nemo_push_1d(dq, &pushed, &popped, &wait_cycles,
                                         ((uint8_t *)y_raw) + i * y_row_bytes,
                                         y_base + (size_t)d0 * y_row_bytes,
                                         run * y_row_bytes, &last_rseq) != 0) {
                            rc = -7;
                            goto out;
                        }
                        i += run;
                    }
                    wait_cycles += nemo_wait_seq(dq, &popped, last_rseq);
                }
                struct nemo_y_unpack_job yj = {
                    .y_tiles = y_tiles, .tile_shift = tile_shift, .y_raw = y_raw,
                    .routes = rp + base_r, .rt = rt, .valid_rows = cnt, .K = K, .accum = is_accum
                };
                const uint64_t hv0 = nemo_cycles();
                oxn_hvx_pool_submit(pool, nemo_mxfp4_y_unpack_worker, &yj);
                oxn_hvx_pool_wait(pool);
                hvx_cycles += nemo_cycles() - hv0;

                uint32_t last_wseq = 0u;
                uint32_t i = 0u;
                while (i < cnt) {
                    const uint32_t d0 = rp[base_r + i].dst_idx;
                    uint32_t run = 1u;
                    while (i + run < cnt && rp[base_r + i + run].dst_idx == d0 + run) run++;
                    if (nemo_push_1d(dq, &pushed, &popped, &wait_cycles,
                                     y_base + (size_t)d0 * y_row_bytes,
                                     ((const uint8_t *)y_raw) + i * y_row_bytes,
                                     run * y_row_bytes, &last_wseq) != 0) {
                        rc = -8;
                        goto out;
                    }
                    i += run;
                }
                wait_cycles += nemo_wait_seq(dq, &popped, last_wseq);
            }
            st->steps += chunk_rows;
        }
    }

out:
    dma_queue_flush(dq);
    dmwait();
    while (popped < pushed) {
        dma_queue_pop(dq);
        popped++;
    }
    oxn_hvx_pool_leave(pool);
    st->wait_pcycles = wait_cycles;
    st->hmx_pcycles  = hmx_cycles;
    st->deq_pcycles  = hvx_cycles;
    st->pcycles      = nemo_cycles() - t_start;
    return rc;
}
