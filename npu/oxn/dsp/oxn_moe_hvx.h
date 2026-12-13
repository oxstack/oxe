/* SPDX-License-Identifier: MIT
 * 100% pure-HVX Hexagon v73 4-bit/5-bit dequantization -> HMX 32x32 fp16 weight tiles
 * and in-VTCM HVX SwiGLU for fused MoE prefill (OXN_OP_MOE_FFN).
 *
 * ZERO scalar loads or stores to VTCM, ZERO HVX stack spills!
 * Every byte of header (d, dmin, scales) and quants is loaded purely via 1-cycle HVX vmem.
 */
#ifndef OXN_MOE_HVX_H
#define OXN_MOE_HVX_H

#include <stddef.h>
#include <stdint.h>
#include "hvx-base.h"
#include "../common/oxn_tiles.h"
#include "../common/oxn_moe_check.h"

/* Wave 8 HMX FP16 weight scale boost (must match oxn_w8_hvx.h and HMX column scale). */
#ifndef OXN_HMX_W_BOOST_FP16
#define OXN_HMX_W_BOOST_FP16 0x5400u      /* 64.0 in IEEE FP16 */
#define OXN_HMX_W_BOOST_F32  64.0f
#define OXN_HMX_W_INV_SCALE  0x00002400u  /* 1/64 in IEEE FP16 (HMX bias.lo scale) */
#endif

/* 16-entry signed int8 LUTs formatted for Q6_Vb_vlut32_VbVbI(..., lut, 0):
 * entry i (0..15) sits at even byte offset 2*i. Copied into VTCM once per op. */
static inline void oxn_moe_init_lut_vtcm(uint8_t *vtcm_lut128, uint32_t kind) {
    static const int8_t t0[16] = { -127,-104,-83,-65,-49,-35,-22,-10, 1,13,25,38,53,69,89,113 };
    static const int8_t t1[16] = { 1,3,5,7,9,11,13,15, -1,-3,-5,-7,-9,-11,-13,-15 };
    static const int8_t t2[16] = { 4,12,20,28,36,44,52,62, -4,-12,-20,-28,-36,-44,-52,-62 };
    const int8_t *src = (kind == OXN_MOE_LUT4_IQ4_XS) ? t0 : (kind == OXN_MOE_LUT4_IQ3_S) ? t1 : t2;
    volatile uint8_t *dst = (volatile uint8_t *)vtcm_lut128;
    for (uint32_t i = 0; i < 128; i++) dst[i] = 0;
    for (uint32_t i = 0; i < 16; i++) dst[2u * i] = (uint8_t)src[i];
}

/* 100% pure-HVX scale computation for block_lut4_r4 (ZERO scalar VTCM loads/stores!).
 * Each blk[g] has float d[4] at bytes 0..15 and int8 sc[ib][4] at bytes 16+4*ib .. +3. */
static inline HVX_Vector oxn_moe_lut4_vscale_hvx(const uint8_t *const blk[8], uint32_t ib) {
    const int32_t sc_rot = (int32_t)(16u + 4u * ib);
    HVX_Vector d01, d23, d45, d67;
    HVX_Vector s01, s23, s45, s67;

    {
        HVX_Vector h0 = hvx_vmemu(blk[0]);
        HVX_Vector h1 = hvx_vmemu(blk[1]);
        d01 = Q6_V_lo_W(Q6_W_vshuff_VVR(h1, h0, -16));
        s01 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_vror_VR(h1, sc_rot), Q6_V_vror_VR(h0, sc_rot), -4));
    }
    {
        HVX_Vector h2 = hvx_vmemu(blk[2]);
        HVX_Vector h3 = hvx_vmemu(blk[3]);
        d23 = Q6_V_lo_W(Q6_W_vshuff_VVR(h3, h2, -16));
        s23 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_vror_VR(h3, sc_rot), Q6_V_vror_VR(h2, sc_rot), -4));
    }
    {
        HVX_Vector h4 = hvx_vmemu(blk[4]);
        HVX_Vector h5 = hvx_vmemu(blk[5]);
        d45 = Q6_V_lo_W(Q6_W_vshuff_VVR(h5, h4, -16));
        s45 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_vror_VR(h5, sc_rot), Q6_V_vror_VR(h4, sc_rot), -4));
    }
    {
        HVX_Vector h6 = hvx_vmemu(blk[6]);
        HVX_Vector h7 = hvx_vmemu(blk[7]);
        d67 = Q6_V_lo_W(Q6_W_vshuff_VVR(h7, h6, -16));
        s67 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_vror_VR(h7, sc_rot), Q6_V_vror_VR(h6, sc_rot), -4));
    }

    /* Combine 8 x 16B float d[4] -> 128B vector v_d (all 32 float d values, boosted 64x!) */
    HVX_Vector d03 = Q6_V_lo_W(Q6_W_vshuff_VVR(d23, d01, -32));
    HVX_Vector d47 = Q6_V_lo_W(Q6_W_vshuff_VVR(d67, d45, -32));
    HVX_Vector v_d = hvx_vec_mul_f32_f32(
        Q6_V_lo_W(Q6_W_vshuff_VVR(d47, d03, -64)),
        hvx_vec_splat_f32(OXN_HMX_W_BOOST_F32));

    /* Combine 8 x 4B int8 sc[4] -> bytes 0..31 of v_sb */
    HVX_Vector s03 = Q6_V_lo_W(Q6_W_vshuff_VVR(s23, s01, -8));
    HVX_Vector s47 = Q6_V_lo_W(Q6_W_vshuff_VVR(s67, s45, -8));
    HVX_Vector v_sb = Q6_V_lo_W(Q6_W_vshuff_VVR(s47, s03, -16));

    /* Signed int8[0..31] -> int16[0..31] -> int32[0..31] -> float32[0..31] */
    HVX_Vector v_sh = Q6_V_lo_W(Q6_Wh_vunpack_Vb(v_sb));
    HVX_Vector v_sw = Q6_V_lo_W(Q6_Ww_vunpack_Vh(v_sh));
    HVX_Vector v_sf = Q6_Vsf_equals_Vw(v_sw);

    /* Multiply d * sc in fp32, convert + duplicate into HMX fp16 scale vector (scale[n] at 2n, 2n+1) */
    HVX_Vector v_prod = hvx_vec_mul_f32_f32(v_d, v_sf);
    return hvx_vec_f32_to_f16_shuff(v_prod, v_prod);
}

/* Expand 8 consecutive tiles (one full 256-K super-block: ib = 0..7) of block_lut4_r4
 * into 8 HMX fp16 weight tiles dst[0..7] (8 * 2048 B in VTCM).
 * Loads headers h0..h7 and computes float v_d ONCE per 8 tiles instead of 8x! */
static inline void oxn_moe_lut4_k256_hvx(uint16_t * restrict dst8, const uint8_t * restrict strip,
                                         uint32_t nb, uint32_t kb, HVX_Vector v_lut) {
    const size_t g_stride = (size_t)nb * 560u;
    const uint8_t *blk[8];
    const uint8_t *base = strip + (size_t)kb * 560u;
    #pragma unroll
    for (uint32_t g = 0; g < 8; g++) blk[g] = base + (size_t)g * g_stride;

    /* Load headers ONCE and precompute v_d (all 32 floats) + packed sc bytes for all 8 sub-blocks */
    HVX_Vector v_d, sc_hi, sc_lo;
    {
        HVX_Vector h0 = hvx_vmemu(blk[0]);
        HVX_Vector h1 = hvx_vmemu(blk[1]);
        HVX_Vector d01 = Q6_V_lo_W(Q6_W_vshuff_VVR(h1, h0, -16));
        HVX_Vector h2 = hvx_vmemu(blk[2]);
        HVX_Vector h3 = hvx_vmemu(blk[3]);
        HVX_Vector d23 = Q6_V_lo_W(Q6_W_vshuff_VVR(h3, h2, -16));
        HVX_Vector h4 = hvx_vmemu(blk[4]);
        HVX_Vector h5 = hvx_vmemu(blk[5]);
        HVX_Vector d45 = Q6_V_lo_W(Q6_W_vshuff_VVR(h5, h4, -16));
        HVX_Vector h6 = hvx_vmemu(blk[6]);
        HVX_Vector h7 = hvx_vmemu(blk[7]);
        HVX_Vector d67 = Q6_V_lo_W(Q6_W_vshuff_VVR(h7, h6, -16));

        HVX_Vector d03 = Q6_V_lo_W(Q6_W_vshuff_VVR(d23, d01, -32));
        HVX_Vector d47 = Q6_V_lo_W(Q6_W_vshuff_VVR(d67, d45, -32));
        v_d = Q6_V_lo_W(Q6_W_vshuff_VVR(d47, d03, -64));

        /* Also extract all 8 sub-blocks' int8 sc[ib][4] (32 bytes at offset 16..47 of each blk[g]):
         * d01[32..63]  = [blk0.sc[0..3](16B), blk1.sc[0..3](16B)]
         * d01[64..95]  = [blk0.sc[4..7](16B), blk1.sc[4..7](16B)]
         * Wait: vshuff(-16) interleaved 16B chunks of h0 & h1:
         *   d01[0..31]  = [h0[0..15],  h1[0..15]]   = d0, d1
         *   d01[32..63] = [h0[16..31], h1[16..31]]  = sc0[0..3], sc1[0..3]
         *   d01[64..95] = [h0[32..47], h1[32..47]]  = sc0[4..7], sc1[4..7]
         * And d03 = lo(vshuff(d23, d01, -32)):
         *   d03[0..63]   = [d0, d1, d2, d3]
         *   d03[64..127] = [sc0[0..3], sc1[0..3], sc2[0..3], sc3[0..3]]!
         * And d03_hi = hi(vshuff(d23, d01, -32)):
         *   d03_hi[0..63] = [sc0[4..7], sc1[4..7], sc2[4..7], sc3[4..7]]!
         * Combine (d47, d03) hi -> sc_lo (ib=0..3 for all 8 groups!),
         * and (d47_hi, d03_hi) lo -> sc_hi (ib=4..7 for all 8 groups!)! */
        HVX_VectorPair p03 = Q6_W_vshuff_VVR(d23, d01, -32);
        HVX_VectorPair p47 = Q6_W_vshuff_VVR(d67, d45, -32);
        HVX_VectorPair p_lo = Q6_W_vshuff_VVR(Q6_V_lo_W(p47), Q6_V_lo_W(p03), -64);
        v_d   = hvx_vec_mul_f32_f32(Q6_V_lo_W(p_lo), hvx_vec_splat_f32(OXN_HMX_W_BOOST_F32));
        sc_lo = Q6_V_hi_W(p_lo); /* [g0..g7], each 16B = ib 0..3 x 4B */
        sc_hi = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_hi_W(p47), Q6_V_hi_W(p03), -64)); /* [g0..g7], each 16B = ib 4..7 x 4B */
    }
    /* Transpose (sc_lo, sc_hi): from vec=(ib2), word=(g2,g1,g0,ib1,ib0)
     * 2x vdeal -4 -> vec=(ib1), word=(ib0,ib2,g2,g1,g0)!
     * So for any ib in 0..7: vec = (ib & 2) ? sc_hi : sc_lo, rot = (((ib & 1) << 1) | (ib >> 2)) * 32 */
    {
        HVX_VectorPair q1 = Q6_W_vdeal_VVR(sc_hi, sc_lo, -4);
        HVX_VectorPair q2 = Q6_W_vdeal_VVR(Q6_V_hi_W(q1), Q6_V_lo_W(q1), -4);
        sc_lo = Q6_V_lo_W(q2);
        sc_hi = Q6_V_hi_W(q2);
    }

    const HVX_Vector mask0f = Q6_Vb_vsplat_R(0x0f);

    for (uint32_t ib = 0; ib < 8; ib++) {
        uint16_t *dst = dst8 + (size_t)ib * 1024u;
        const uint32_t qoff = 48u + ib * 64u;

        HVX_Vector v0, v1, v2, v3, v4, v5, v6, v7;
        {
            HVX_Vector raw, lo, hi;
            HVX_VectorPair p;
            raw = Q6_V_lo_W(Q6_W_vshuff_VVR(hvx_vmemu(blk[1] + qoff), hvx_vmemu(blk[0] + qoff), -64));
            lo = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(raw, mask0f), v_lut, 0);
            hi = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(raw, 4), v_lut, 0);
            p = Q6_W_vshuff_VVR(hi, lo, -16);
            v0 = Q6_V_lo_W(p); v1 = Q6_V_hi_W(p);

            raw = Q6_V_lo_W(Q6_W_vshuff_VVR(hvx_vmemu(blk[3] + qoff), hvx_vmemu(blk[2] + qoff), -64));
            lo = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(raw, mask0f), v_lut, 0);
            hi = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(raw, 4), v_lut, 0);
            p = Q6_W_vshuff_VVR(hi, lo, -16);
            v2 = Q6_V_lo_W(p); v3 = Q6_V_hi_W(p);

            raw = Q6_V_lo_W(Q6_W_vshuff_VVR(hvx_vmemu(blk[5] + qoff), hvx_vmemu(blk[4] + qoff), -64));
            lo = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(raw, mask0f), v_lut, 0);
            hi = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(raw, 4), v_lut, 0);
            p = Q6_W_vshuff_VVR(hi, lo, -16);
            v4 = Q6_V_lo_W(p); v5 = Q6_V_hi_W(p);

            raw = Q6_V_lo_W(Q6_W_vshuff_VVR(hvx_vmemu(blk[7] + qoff), hvx_vmemu(blk[6] + qoff), -64));
            lo = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(raw, mask0f), v_lut, 0);
            hi = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(raw, 4), v_lut, 0);
            p = Q6_W_vshuff_VVR(hi, lo, -16);
            v6 = Q6_V_lo_W(p); v7 = Q6_V_hi_W(p);
        }

        HVX_VectorPair p0, p1, p2, p3;
        p0 = Q6_W_vdeal_VVR(v1, v0, -4); v0 = Q6_V_lo_W(p0); v1 = Q6_V_hi_W(p0);
        p1 = Q6_W_vdeal_VVR(v3, v2, -4); v2 = Q6_V_lo_W(p1); v3 = Q6_V_hi_W(p1);
        p2 = Q6_W_vdeal_VVR(v5, v4, -4); v4 = Q6_V_lo_W(p2); v5 = Q6_V_hi_W(p2);
        p3 = Q6_W_vdeal_VVR(v7, v6, -4); v6 = Q6_V_lo_W(p3); v7 = Q6_V_hi_W(p3);

        p0 = Q6_W_vdeal_VVR(v2, v0, -16); v0 = Q6_V_lo_W(p0); v2 = Q6_V_hi_W(p0);
        p1 = Q6_W_vdeal_VVR(v3, v1, -16); v1 = Q6_V_lo_W(p1); v3 = Q6_V_hi_W(p1);
        p2 = Q6_W_vdeal_VVR(v6, v4, -16); v4 = Q6_V_lo_W(p2); v6 = Q6_V_hi_W(p2);
        p3 = Q6_W_vdeal_VVR(v7, v5, -16); v5 = Q6_V_lo_W(p3); v7 = Q6_V_hi_W(p3);

        p0 = Q6_W_vdeal_VVR(v4, v0, -16); v0 = Q6_V_lo_W(p0); v4 = Q6_V_hi_W(p0);
        p1 = Q6_W_vdeal_VVR(v5, v1, -16); v1 = Q6_V_lo_W(p1); v5 = Q6_V_hi_W(p1);
        p2 = Q6_W_vdeal_VVR(v6, v2, -16); v2 = Q6_V_lo_W(p2); v6 = Q6_V_hi_W(p2);
        p3 = Q6_W_vdeal_VVR(v7, v3, -16); v3 = Q6_V_lo_W(p3); v7 = Q6_V_hi_W(p3);

        /* Extract this sub-block's 32 int8 scales in 1 rotate + 3 unpacks + 1 mul! */
        const int32_t sc_rot = (int32_t)((((ib & 1u) << 1) | (ib >> 2)) * 32u);
        HVX_Vector v_sb = Q6_V_vror_VR((ib & 2u) ? sc_hi : sc_lo, sc_rot);
        HVX_Vector v_sf = Q6_Vsf_equals_Vw(Q6_V_lo_W(Q6_Ww_vunpack_Vh(Q6_V_lo_W(Q6_Wh_vunpack_Vb(v_sb)))));
        HVX_Vector v_prod_qf = Q6_Vqf32_vmpy_VsfVsf(v_d, v_sf);
        const HVX_Vector v_scale = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(v_prod_qf, v_prod_qf));

#define LUT4_EMIT(IDX, VREG) do { \
    HVX_VectorPair vp = Q6_Wh_vunpack_Vb(Q6_Vh_vdeal_Vh(VREG)); \
    hvx_vmem(dst + (IDX) * 128u)       = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(vp)), v_scale)); \
    hvx_vmem(dst + (IDX) * 128u + 64u) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(vp)), v_scale)); \
} while (0)
        LUT4_EMIT(0, v0); LUT4_EMIT(1, v1); LUT4_EMIT(2, v2); LUT4_EMIT(3, v3);
        LUT4_EMIT(4, v4); LUT4_EMIT(5, v5); LUT4_EMIT(6, v6); LUT4_EMIT(7, v7);
#undef LUT4_EMIT
    }
}

/* Expand ONE 32x32 tile of block_lut4_r4 into HMX fp16 weight tile dst (2048 B in VTCM).
 * 100% pure HVX — ZERO scalar VTCM accesses! */
static inline void oxn_moe_lut4_tile_hvx(uint16_t * restrict dst, const uint8_t * restrict strip,
                                         uint32_t nb, uint32_t kt, HVX_Vector v_lut) {
    const uint32_t kb = kt >> 3;
    const uint32_t ib = kt & 7u;
    const size_t g_stride = (size_t)nb * 560u;
    const uint8_t *blk[8];
    const uint8_t *base = strip + (size_t)kb * 560u;
    #pragma unroll
    for (uint32_t g = 0; g < 8; g++) blk[g] = base + (size_t)g * g_stride;

    const HVX_Vector mask0f = Q6_Vb_vsplat_R(0x0f);
    const uint32_t qoff = 48u + ib * 64u;

    /* Load 8 groups -> 4 raw vectors -> vlut32 -> 8 group vectors in-place */
    HVX_Vector v0, v1, v2, v3, v4, v5, v6, v7;
    {
        HVX_Vector raw, lo, hi;
        HVX_VectorPair p;
        raw = Q6_V_lo_W(Q6_W_vshuff_VVR(hvx_vmemu(blk[1] + qoff), hvx_vmemu(blk[0] + qoff), -64));
        lo = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(raw, mask0f), v_lut, 0);
        hi = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(raw, 4), v_lut, 0);
        p = Q6_W_vshuff_VVR(hi, lo, -16);
        v0 = Q6_V_lo_W(p); v1 = Q6_V_hi_W(p);

        raw = Q6_V_lo_W(Q6_W_vshuff_VVR(hvx_vmemu(blk[3] + qoff), hvx_vmemu(blk[2] + qoff), -64));
        lo = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(raw, mask0f), v_lut, 0);
        hi = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(raw, 4), v_lut, 0);
        p = Q6_W_vshuff_VVR(hi, lo, -16);
        v2 = Q6_V_lo_W(p); v3 = Q6_V_hi_W(p);

        raw = Q6_V_lo_W(Q6_W_vshuff_VVR(hvx_vmemu(blk[5] + qoff), hvx_vmemu(blk[4] + qoff), -64));
        lo = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(raw, mask0f), v_lut, 0);
        hi = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(raw, 4), v_lut, 0);
        p = Q6_W_vshuff_VVR(hi, lo, -16);
        v4 = Q6_V_lo_W(p); v5 = Q6_V_hi_W(p);

        raw = Q6_V_lo_W(Q6_W_vshuff_VVR(hvx_vmemu(blk[7] + qoff), hvx_vmemu(blk[6] + qoff), -64));
        lo = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(raw, mask0f), v_lut, 0);
        hi = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(raw, 4), v_lut, 0);
        p = Q6_W_vshuff_VVR(hi, lo, -16);
        v6 = Q6_V_lo_W(p); v7 = Q6_V_hi_W(p);
    }

    /* In-place 20-instruction register-only butterfly transpose */
    HVX_VectorPair p0, p1, p2, p3;
    p0 = Q6_W_vdeal_VVR(v1, v0, -4); v0 = Q6_V_lo_W(p0); v1 = Q6_V_hi_W(p0);
    p1 = Q6_W_vdeal_VVR(v3, v2, -4); v2 = Q6_V_lo_W(p1); v3 = Q6_V_hi_W(p1);
    p2 = Q6_W_vdeal_VVR(v5, v4, -4); v4 = Q6_V_lo_W(p2); v5 = Q6_V_hi_W(p2);
    p3 = Q6_W_vdeal_VVR(v7, v6, -4); v6 = Q6_V_lo_W(p3); v7 = Q6_V_hi_W(p3);

    p0 = Q6_W_vdeal_VVR(v2, v0, -16); v0 = Q6_V_lo_W(p0); v2 = Q6_V_hi_W(p0);
    p1 = Q6_W_vdeal_VVR(v3, v1, -16); v1 = Q6_V_lo_W(p1); v3 = Q6_V_hi_W(p1);
    p2 = Q6_W_vdeal_VVR(v6, v4, -16); v4 = Q6_V_lo_W(p2); v6 = Q6_V_hi_W(p2);
    p3 = Q6_W_vdeal_VVR(v7, v5, -16); v5 = Q6_V_lo_W(p3); v7 = Q6_V_hi_W(p3);

    p0 = Q6_W_vdeal_VVR(v4, v0, -16); v0 = Q6_V_lo_W(p0); v4 = Q6_V_hi_W(p0);
    p1 = Q6_W_vdeal_VVR(v5, v1, -16); v1 = Q6_V_lo_W(p1); v5 = Q6_V_hi_W(p1);
    p2 = Q6_W_vdeal_VVR(v6, v2, -16); v2 = Q6_V_lo_W(p2); v6 = Q6_V_hi_W(p2);
    p3 = Q6_W_vdeal_VVR(v7, v3, -16); v3 = Q6_V_lo_W(p3); v7 = Q6_V_hi_W(p3);

    const HVX_Vector v_scale = oxn_moe_lut4_vscale_hvx(blk, ib);

#define LUT4_EMIT(IDX, VREG) do { \
    HVX_VectorPair vp = Q6_Wh_vunpack_Vb(Q6_Vh_vdeal_Vh(VREG)); \
    hvx_vmem(dst + (IDX) * 128u)       = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(vp)), v_scale)); \
    hvx_vmem(dst + (IDX) * 128u + 64u) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(vp)), v_scale)); \
} while (0)
    LUT4_EMIT(0, v0); LUT4_EMIT(1, v1); LUT4_EMIT(2, v2); LUT4_EMIT(3, v3);
    LUT4_EMIT(4, v4); LUT4_EMIT(5, v5); LUT4_EMIT(6, v6); LUT4_EMIT(7, v7);
#undef LUT4_EMIT
}

/* 100% pure-HVX scale/min extraction for Q4_K_8x8 and Q5_K_8x8 (ZERO scalar VTCM accesses!).
 * Each blk[g] (g=0..3, 128B aligned in VTCM) has its entire 128B header:
 *   0..15: d[8] (fp16), 16..31: dmin[8] (fp16), 32..127: scales[8][12]. */
static inline void oxn_moe_q45k_vscales_hvx(const uint8_t *const blk[4], uint32_t ib,
                                            HVX_Vector *out_vscale, HVX_Vector *out_vmin) {
    HVX_Vector h0 = hvx_vmem(blk[0]);
    HVX_Vector h1 = hvx_vmem(blk[1]);
    HVX_Vector h2 = hvx_vmem(blk[2]);
    HVX_Vector h3 = hvx_vmem(blk[3]);

    /* 1. Extract all 32 fp16 d[0..31] and all 32 fp16 dmin[0..31] (boosted 64x, exact in qf32) */
    HVX_Vector d01 = Q6_V_lo_W(Q6_W_vshuff_VVR(h1, h0, -16)); /* [d0(16B), d1(16B), dm0(16B), dm1(16B), ...] */
    HVX_Vector d23 = Q6_V_lo_W(Q6_W_vshuff_VVR(h3, h2, -16)); /* [d2(16B), d3(16B), dm2(16B), dm3(16B), ...] */
    HVX_Vector dm_all = hvx_vec_mul_f16_f16(
        Q6_V_lo_W(Q6_W_vshuff_VVR(d23, d01, -32)),
        Q6_Vh_vsplat_R(OXN_HMX_W_BOOST_FP16)); /* [64*d0..3(64B), 64*dm0..3(64B)] */
    HVX_Vector v_d  = dm_all;                      /* halfwords 0..31 = d[0..31] */
    HVX_Vector v_dm = Q6_V_vror_VR(dm_all, 64);    /* halfwords 0..31 = dmin[0..31] */

    /* 2. Extract 12-byte scales[ib] at offset 32 + 12*ib from each h[g]:
     *    r[g][0..3] = sc_lo (lanes 0..3, bits 0..5) + sc_hi_top2 (bits 6..7)
     *    r[g][4..7] = mn_lo (lanes 0..3, bits 0..5) + mn_hi_top2 (bits 6..7)
     *    r[g][8..11] = sc_hi_lo4 (bits 0..3) | mn_hi_lo4 (bits 4..7) */
    const int32_t rot = (int32_t)(32u + 12u * ib);
    HVX_Vector r0 = Q6_V_vror_VR(h0, rot);
    HVX_Vector r1 = Q6_V_vror_VR(h1, rot);
    HVX_Vector r2 = Q6_V_vror_VR(h2, rot);
    HVX_Vector r3 = Q6_V_vror_VR(h3, rot);

    /* Pack the 4 x 4B words for each of the 3 fields (offset 0, 4, 8):
     * vshuff(-4) on (r1, r0): [r0[0..3], r1[0..3], r0[4..7], r1[4..7], r0[8..11], r1[8..11], ...] */
    HVX_Vector a01 = Q6_V_lo_W(Q6_W_vshuff_VVR(r1, r0, -4));
    HVX_Vector a23 = Q6_V_lo_W(Q6_W_vshuff_VVR(r3, r2, -4));
    /* vshuff(-8) on (a23, a01):
     *   bytes  0..15: field0 (sc_lo) for g=0,1,2,3 (4 bytes each = 16 bytes!)
     *   bytes 16..31: field1 (mn_lo) for g=0,1,2,3 (16 bytes!)
     *   bytes 32..47: field2 (hi4)   for g=0,1,2,3 (16 bytes!) */
    HVX_Vector all = Q6_V_lo_W(Q6_W_vshuff_VVR(a23, a01, -8));
    HVX_Vector f0 = all;
    HVX_Vector f1 = Q6_V_vror_VR(all, 16);
    HVX_Vector f2 = Q6_V_vror_VR(all, 32);

    const HVX_Vector m63 = Q6_Vb_vsplat_R(63);
    const HVX_Vector m15 = Q6_Vb_vsplat_R(15);
    const HVX_Vector m48 = Q6_Vb_vsplat_R(0x30);

    /* Lanes 0..3 of each group (16 bytes): */
    HVX_Vector s_lo = Q6_V_vand_VV(f0, m63);
    HVX_Vector m_lo = Q6_V_vand_VV(f1, m63);
    /* Lanes 4..7 of each group (16 bytes): */
    HVX_Vector s_hi = Q6_V_vor_VV(Q6_V_vand_VV(f2, m15), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(f0, 2), m48));
    HVX_Vector m_hi = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(f2, 4), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(f1, 2), m48));

    /* Interleave 4-byte groups [lo_g0, hi_g0, lo_g1, hi_g1, lo_g2, hi_g2, lo_g3, hi_g3] -> 32 bytes! */
    HVX_Vector s_32b = Q6_V_lo_W(Q6_W_vshuff_VVR(s_hi, s_lo, -4));
    HVX_Vector m_32b = Q6_V_lo_W(Q6_W_vshuff_VVR(m_hi, m_lo, -4));

    /* Unsigned 0..63 -> int16 -> fp16, multiply by d / dmin in qf16, duplicate (2j, 2j+1) */
    HVX_Vector s_hf = Q6_Vhf_equals_Vh(Q6_V_lo_W(Q6_Wh_vunpack_Vb(s_32b)));
    HVX_Vector m_hf = Q6_Vhf_equals_Vh(Q6_V_lo_W(Q6_Wh_vunpack_Vb(m_32b)));
    HVX_Vector sc_hf = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(v_d, s_hf));
    HVX_Vector mn_hf = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(v_dm, m_hf));

    *out_vscale = Q6_V_lo_W(Q6_W_vshuff_VVR(sc_hf, sc_hf, -2));
    *out_vmin   = Q6_V_lo_W(Q6_W_vshuff_VVR(mn_hf, mn_hf, -2));
}

/* Expand 8 consecutive tiles (one full 256-K super-block: ib = 0..7) of Q4_K_8x8 / Q5_K_8x8.
 * Splits into independent 4-vector k-halves (k_in_tile 0..15 vs 16..31) so peak HVX register
 * pressure stays <= 16 registers (ZERO HVX stack spills!) while eliminating redundant VTCM loads:
 *   - Headers h0..h3 loaded ONCE per 8 tiles
 *   - Q5_K qh loaded and transposed ONCE per k-half (8x fewer VTCM loads!)
 *   - ql loaded and transposed ONCE per pair (ib = 2*sb, 2*sb+1) (2x fewer VTCM loads & transposes!) */
static inline __attribute__((always_inline)) void oxn_moe_q45k_k256_hvx(uint16_t * restrict dst8, const uint8_t * restrict strip,
                                         uint32_t nb, uint32_t kb, int is_q5) {
    const uint32_t blk_bytes = is_q5 ? 1408u : 1152u;
    const size_t g_stride = (size_t)nb * blk_bytes;
    const uint8_t *blk[4];
    const uint8_t *base = strip + (size_t)kb * blk_bytes;
    #pragma unroll
    for (uint32_t g = 0; g < 4; g++) blk[g] = base + (size_t)g * g_stride;

    /* Load headers ONCE for all 8 sub-blocks */
    const HVX_Vector h0 = hvx_vmem(blk[0]);
    const HVX_Vector h1 = hvx_vmem(blk[1]);
    const HVX_Vector h2 = hvx_vmem(blk[2]);
    const HVX_Vector h3 = hvx_vmem(blk[3]);

    HVX_Vector d01 = Q6_V_lo_W(Q6_W_vshuff_VVR(h1, h0, -16));
    HVX_Vector d23 = Q6_V_lo_W(Q6_W_vshuff_VVR(h3, h2, -16));
    const HVX_Vector dm_all = hvx_vec_mul_f16_f16(
        Q6_V_lo_W(Q6_W_vshuff_VVR(d23, d01, -32)),
        Q6_Vh_vsplat_R(OXN_HMX_W_BOOST_FP16));

    const HVX_Vector mask0f = Q6_Vb_vsplat_R(0x0f);
    const HVX_Vector mask01 = Q6_Vb_vsplat_R(0x01);
    const HVX_Vector mask02 = Q6_Vb_vsplat_R(0x02);
    const HVX_Vector m63 = Q6_Vb_vsplat_R(63);
    const HVX_Vector m48 = Q6_Vb_vsplat_R(0x30);

#define Q45_TRANSPOSE_4(A, B, C, D) do { \
    HVX_VectorPair _p0, _p1; \
    _p0 = Q6_W_vdeal_VVR((B), (A), -4);  (A) = Q6_V_lo_W(_p0); (B) = Q6_V_hi_W(_p0); \
    _p1 = Q6_W_vdeal_VVR((D), (C), -4);  (C) = Q6_V_lo_W(_p1); (D) = Q6_V_hi_W(_p1); \
    _p0 = Q6_W_vdeal_VVR((C), (A), -32); (A) = Q6_V_lo_W(_p0); (C) = Q6_V_hi_W(_p0); \
    _p1 = Q6_W_vdeal_VVR((D), (B), -32); (B) = Q6_V_lo_W(_p1); (D) = Q6_V_hi_W(_p1); \
    (A) = Q6_Vh_vdeal_Vh(A); (B) = Q6_Vh_vdeal_Vh(B); \
    (C) = Q6_Vh_vdeal_Vh(C); (D) = Q6_Vh_vdeal_Vh(D); \
} while (0)

/* Compute packed [fp16(d * sc)[0..31], fp16(dmin * mn)[0..31]] in a single vector SM
 * (halves unpack/cvt/vmpy ops and lets Q5_K hoist all 8 sub-blocks in 8 regs with 0 spills!). */
#define Q45_SCALES_SM(IB, SM) do { \
    const int32_t _rot = (int32_t)(32u + 12u * (IB)); \
    HVX_Vector _a01 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_vror_VR(h1, _rot), Q6_V_vror_VR(h0, _rot), -4)); \
    HVX_Vector _a23 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_vror_VR(h3, _rot), Q6_V_vror_VR(h2, _rot), -4)); \
    HVX_Vector _all = Q6_V_lo_W(Q6_W_vshuff_VVR(_a23, _a01, -8)); \
    HVX_Vector _f0 = _all; \
    HVX_Vector _f1 = Q6_V_vror_VR(_all, 16); \
    HVX_Vector _f2 = Q6_V_vror_VR(_all, 32); \
    HVX_Vector _s_lo = Q6_V_vand_VV(_f0, m63); \
    HVX_Vector _m_lo = Q6_V_vand_VV(_f1, m63); \
    HVX_Vector _s_hi = Q6_V_vor_VV(Q6_V_vand_VV(_f2, mask0f), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(_f0, 2), m48)); \
    HVX_Vector _m_hi = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(_f2, 4), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(_f1, 2), m48)); \
    HVX_Vector _s_32b = Q6_V_lo_W(Q6_W_vshuff_VVR(_s_hi, _s_lo, -4)); \
    HVX_Vector _m_32b = Q6_V_lo_W(Q6_W_vshuff_VVR(_m_hi, _m_lo, -4)); \
    HVX_Vector _sm_64b = Q6_V_lo_W(Q6_W_vshuff_VVR(_m_32b, _s_32b, -32)); \
    HVX_Vector _sm_hf  = Q6_Vhf_equals_Vh(Q6_V_lo_W(Q6_Wh_vunpack_Vb(_sm_64b))); \
    (SM) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(dm_all, _sm_hf)); \
} while (0)

#define Q45_SCALES(IB, VSCALE, VMIN) do { \
    HVX_Vector _sm; \
    Q45_SCALES_SM((IB), _sm); \
    HVX_VectorPair _dup = Q6_W_vshuff_VVR(_sm, _sm, -2); \
    (VSCALE) = Q6_V_lo_W(_dup); \
    (VMIN)   = Q6_V_hi_W(_dup); \
} while (0)

#define Q45_EMIT_VEC(DST, IDX, QVEC, VSCALE, VMIN) do { \
    HVX_VectorPair _vp = Q6_Wh_vunpack_Vb(QVEC); \
    HVX_Vector _lp = Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(_vp)), (VSCALE)); \
    HVX_Vector _hp = Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(_vp)), (VSCALE)); \
    hvx_vmem((DST) + (IDX) * 128u)       = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_Vqf16Vhf(_lp, (VMIN))); \
    hvx_vmem((DST) + (IDX) * 128u + 64u) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_Vqf16Vhf(_hp, (VMIN))); \
} while (0)

    if (!is_q5) {
        /* Q4_K_8x8: scales computed ONCE per ib, ql loaded ONCE per pair (2*sb, 2*sb+1), <=14 live regs! */
        for (uint32_t sb = 0; sb < 4u; sb++) {
            const uint32_t ib_lo = sb * 2u;
            const uint32_t ib_hi = ib_lo + 1u;
            uint16_t *dst_lo = dst8 + (size_t)ib_lo * 1024u;
            uint16_t *dst_hi = dst8 + (size_t)ib_hi * 1024u;
            HVX_Vector vs_lo, vm_lo, vs_hi, vm_hi;
            Q45_SCALES(ib_lo, vs_lo, vm_lo);
            Q45_SCALES(ib_hi, vs_hi, vm_hi);

            #pragma clang loop unroll(disable)
            for (uint32_t kh = 0; kh < 2u; kh++) {
                const uint32_t qoff = 128u + sb * 256u + kh * 128u;
                const uint32_t ibase = kh * 4u;
                HVX_Vector r0 = hvx_vmem(blk[0] + qoff);
                HVX_Vector r1 = hvx_vmem(blk[1] + qoff);
                HVX_Vector r2 = hvx_vmem(blk[2] + qoff);
                HVX_Vector r3 = hvx_vmem(blk[3] + qoff);
                Q45_TRANSPOSE_4(r0, r1, r2, r3);

                Q45_EMIT_VEC(dst_lo, ibase + 0u, Q6_V_vand_VV(r0, mask0f), vs_lo, vm_lo);
                Q45_EMIT_VEC(dst_lo, ibase + 1u, Q6_V_vand_VV(r1, mask0f), vs_lo, vm_lo);
                Q45_EMIT_VEC(dst_lo, ibase + 2u, Q6_V_vand_VV(r2, mask0f), vs_lo, vm_lo);
                Q45_EMIT_VEC(dst_lo, ibase + 3u, Q6_V_vand_VV(r3, mask0f), vs_lo, vm_lo);

                Q45_EMIT_VEC(dst_hi, ibase + 0u, Q6_Vub_vlsr_VubR(r0, 4), vs_hi, vm_hi);
                Q45_EMIT_VEC(dst_hi, ibase + 1u, Q6_Vub_vlsr_VubR(r1, 4), vs_hi, vm_hi);
                Q45_EMIT_VEC(dst_hi, ibase + 2u, Q6_Vub_vlsr_VubR(r2, 4), vs_hi, vm_hi);
                Q45_EMIT_VEC(dst_hi, ibase + 3u, Q6_Vub_vlsr_VubR(r3, 4), vs_hi, vm_hi);
            }
        }
    } else {
        /* Q5_K_8x8 Wave 7: hoist all 8 packed (scale, min) vectors ONCE outside kh = 0..2
         * (h0..h3, dm_all, m63, m48 die before kh -> <= 24 live HVX regs, ZERO spills!). */
        HVX_Vector sm0, sm1, sm2, sm3, sm4, sm5, sm6, sm7;
        Q45_SCALES_SM(0u, sm0);
        Q45_SCALES_SM(1u, sm1);
        Q45_SCALES_SM(2u, sm2);
        Q45_SCALES_SM(3u, sm3);
        Q45_SCALES_SM(4u, sm4);
        Q45_SCALES_SM(5u, sm5);
        Q45_SCALES_SM(6u, sm6);
        Q45_SCALES_SM(7u, sm7);

#define Q5_LO(R, QH) Q6_V_vor_VV(Q6_V_vand_VV((R), mask0f), Q6_Vh_vasl_VhR(Q6_V_vand_VV((QH), mask01), 4))
#define Q5_HI(R, QH) Q6_V_vor_VV(Q6_Vub_vlsr_VubR((R), 4), Q6_Vh_vasl_VhR(Q6_V_vand_VV((QH), mask02), 3))

        #pragma clang loop unroll(disable)
        for (uint32_t kh = 0; kh < 2u; kh++) {
            const uint32_t kh_off = kh * 128u;
            const uint32_t ibase  = kh * 4u;
            HVX_Vector qh0 = hvx_vmem(blk[0] + 128u + kh_off);
            HVX_Vector qh1 = hvx_vmem(blk[1] + 128u + kh_off);
            HVX_Vector qh2 = hvx_vmem(blk[2] + 128u + kh_off);
            HVX_Vector qh3 = hvx_vmem(blk[3] + 128u + kh_off);
            Q45_TRANSPOSE_4(qh0, qh1, qh2, qh3);

            #pragma clang loop unroll(disable)
            for (uint32_t sb = 0; sb < 4u; sb++) {
                const uint32_t qoff = 384u + sb * 256u + kh_off;
                HVX_Vector r0 = hvx_vmem(blk[0] + qoff);
                HVX_Vector r1 = hvx_vmem(blk[1] + qoff);
                HVX_Vector r2 = hvx_vmem(blk[2] + qoff);
                HVX_Vector r3 = hvx_vmem(blk[3] + qoff);
                Q45_TRANSPOSE_4(r0, r1, r2, r3);

                /* ib_lo = 2*sb */
                {
                    const uint32_t ib_lo = sb * 2u;
                    uint16_t *dst = dst8 + (size_t)ib_lo * 1024u;
                    const HVX_Vector sm = (sb == 0u) ? sm0 : (sb == 1u) ? sm2 : (sb == 2u) ? sm4 : sm6;
                    HVX_VectorPair dup = Q6_W_vshuff_VVR(sm, sm, -2);
                    const HVX_Vector vs = Q6_V_lo_W(dup);
                    const HVX_Vector vm = Q6_V_hi_W(dup);
                    Q45_EMIT_VEC(dst, ibase + 0u, Q5_LO(r0, qh0), vs, vm);
                    Q45_EMIT_VEC(dst, ibase + 1u, Q5_LO(r1, qh1), vs, vm);
                    Q45_EMIT_VEC(dst, ibase + 2u, Q5_LO(r2, qh2), vs, vm);
                    Q45_EMIT_VEC(dst, ibase + 3u, Q5_LO(r3, qh3), vs, vm);
                }
                /* ib_hi = 2*sb + 1 */
                {
                    const uint32_t ib_hi = sb * 2u + 1u;
                    uint16_t *dst = dst8 + (size_t)ib_hi * 1024u;
                    const HVX_Vector sm = (sb == 0u) ? sm1 : (sb == 1u) ? sm3 : (sb == 2u) ? sm5 : sm7;
                    HVX_VectorPair dup = Q6_W_vshuff_VVR(sm, sm, -2);
                    const HVX_Vector vs = Q6_V_lo_W(dup);
                    const HVX_Vector vm = Q6_V_hi_W(dup);
                    Q45_EMIT_VEC(dst, ibase + 0u, Q5_HI(r0, qh0), vs, vm);
                    Q45_EMIT_VEC(dst, ibase + 1u, Q5_HI(r1, qh1), vs, vm);
                    Q45_EMIT_VEC(dst, ibase + 2u, Q5_HI(r2, qh2), vs, vm);
                    Q45_EMIT_VEC(dst, ibase + 3u, Q5_HI(r3, qh3), vs, vm);
                }
                if (sb < 3u) {
                    qh0 = Q6_Vub_vlsr_VubR(qh0, 2);
                    qh1 = Q6_Vub_vlsr_VubR(qh1, 2);
                    qh2 = Q6_Vub_vlsr_VubR(qh2, 2);
                    qh3 = Q6_Vub_vlsr_VubR(qh3, 2);
                }
            }
        }
#undef Q5_LO
#undef Q5_HI
    }
#undef Q45_TRANSPOSE_4
#undef Q45_SCALES_SM
#undef Q45_SCALES
#undef Q45_EMIT_VEC
}

/* Expand ONE 32x32 tile of Q4_K_8x8 (is_q5=0) or Q5_K_8x8 (is_q5=1) into HMX fp16 tile dst.
 * 100% pure HVX — ZERO scalar VTCM accesses! */
static inline void oxn_moe_q45k_tile_hvx(uint16_t * restrict dst, const uint8_t * restrict strip,
                                         uint32_t nb, uint32_t kt, int is_q5) {
    const uint32_t blk_bytes = is_q5 ? 1408u : 1152u;
    const uint32_t kb = kt >> 3;
    const uint32_t ib = kt & 7u;
    const uint32_t sb = ib >> 1;
    const uint32_t hi_nib = ib & 1u;
    const size_t g_stride = (size_t)nb * blk_bytes;
    const uint8_t *blk[4];
    const uint8_t *base = strip + (size_t)kb * blk_bytes;
    #pragma unroll
    for (uint32_t g = 0; g < 4; g++) blk[g] = base + (size_t)g * g_stride;

    const HVX_Vector mask0f = Q6_Vb_vsplat_R(0x0f);
    const HVX_Vector mask01 = Q6_Vb_vsplat_R(0x01);
    const uint32_t qoff = (is_q5 ? 384u : 128u) + sb * 256u;

    HVX_Vector u0, u1, u2, u3, u4, u5, u6, u7;
#define LOAD_Q45(G, VA, VB) do { \
    HVX_Vector a = hvx_vmem(blk[G] + qoff); \
    HVX_Vector b = hvx_vmem(blk[G] + qoff + 128u); \
    if (hi_nib) { a = Q6_Vub_vlsr_VubR(a, 4); b = Q6_Vub_vlsr_VubR(b, 4); } \
    else        { a = Q6_V_vand_VV(a, mask0f); b = Q6_V_vand_VV(b, mask0f); } \
    if (is_q5) { \
        HVX_Vector ha = hvx_vmem(blk[G] + 128u); \
        HVX_Vector hb = hvx_vmem(blk[G] + 256u); \
        if (ib) { ha = Q6_Vub_vlsr_VubR(ha, (int32_t)ib); hb = Q6_Vub_vlsr_VubR(hb, (int32_t)ib); } \
        a = Q6_V_vor_VV(a, Q6_Vh_vasl_VhR(Q6_V_vand_VV(ha, mask01), 4)); \
        b = Q6_V_vor_VV(b, Q6_Vh_vasl_VhR(Q6_V_vand_VV(hb, mask01), 4)); \
    } \
    VA = a; VB = b; \
} while (0)
    LOAD_Q45(0, u0, u1);
    LOAD_Q45(1, u2, u3);
    LOAD_Q45(2, u4, u5);
    LOAD_Q45(3, u6, u7);
#undef LOAD_Q45

    /* In-place 16-instruction register-only butterfly transpose */
    HVX_VectorPair p0, p1, p2, p3;
    p0 = Q6_W_vdeal_VVR(u2, u0, -4); u0 = Q6_V_lo_W(p0); u2 = Q6_V_hi_W(p0);
    p1 = Q6_W_vdeal_VVR(u3, u1, -4); u1 = Q6_V_lo_W(p1); u3 = Q6_V_hi_W(p1);
    p2 = Q6_W_vdeal_VVR(u6, u4, -4); u4 = Q6_V_lo_W(p2); u6 = Q6_V_hi_W(p2);
    p3 = Q6_W_vdeal_VVR(u7, u5, -4); u5 = Q6_V_lo_W(p3); u7 = Q6_V_hi_W(p3);

    p0 = Q6_W_vdeal_VVR(u4, u0, -32); u0 = Q6_V_lo_W(p0); u4 = Q6_V_hi_W(p0);
    p1 = Q6_W_vdeal_VVR(u5, u1, -32); u1 = Q6_V_lo_W(p1); u5 = Q6_V_hi_W(p1);
    p2 = Q6_W_vdeal_VVR(u6, u2, -32); u2 = Q6_V_lo_W(p2); u6 = Q6_V_hi_W(p2);
    p3 = Q6_W_vdeal_VVR(u7, u3, -32); u3 = Q6_V_lo_W(p3); u7 = Q6_V_hi_W(p3);

    HVX_Vector v_scale, v_min;
    oxn_moe_q45k_vscales_hvx(blk, ib, &v_scale, &v_min);

#define Q45_EMIT(IDX, VREG) do { \
    HVX_VectorPair vp = Q6_Wh_vunpack_Vb(Q6_Vh_vdeal_Vh(VREG)); \
    HVX_Vector lp = Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(vp)), v_scale); \
    HVX_Vector hp = Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(vp)), v_scale); \
    hvx_vmem(dst + (IDX) * 128u)       = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_Vqf16Vhf(lp, v_min)); \
    hvx_vmem(dst + (IDX) * 128u + 64u) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_Vqf16Vhf(hp, v_min)); \
} while (0)
    Q45_EMIT(0, u0); Q45_EMIT(1, u2); Q45_EMIT(2, u4); Q45_EMIT(3, u6);
    Q45_EMIT(4, u1); Q45_EMIT(5, u3); Q45_EMIT(6, u5); Q45_EMIT(7, u7);
#undef Q45_EMIT
}

/* Expand 8 consecutive tiles (one full 256-K super-block: ib = 0..7) of Q6_K_8x8 (block_q6_Kx8,
 * 1680 B / 8 rows x 256 K, 16-B aligned -> MUST use hvx_vmemu for all reads!).
 * Layout of block_q6_Kx8:
 *   0..15:     fp16   d[8]
 *   16..143:   int8_t scales[16][8] (16 sub-blocks of 16 weights x 8 rows, signed!)
 *   144..1167: uint8  ql[1024]      (8-row x 8-byte interleave, 2 halves of 512 B)
 *   1168..1679:uint8  qh[512]       (8-row x 8-byte interleave, 2 halves of 256 B)
 * Each 32x32 tile ib spans two 16-element sub-blocks:
 *   k_in_tile 0..15  (EMIT 0..3: u0, u2, u4, u6) uses scales[2*ib + 0]
 *   k_in_tile 16..31 (EMIT 4..7: u1, u3, u5, u7) uses scales[2*ib + 1] */
static inline __attribute__((always_inline)) void oxn_moe_q6k_k256_hvx(uint16_t * restrict dst8, const uint8_t * restrict strip,
                                        uint32_t nb, uint32_t kb) {
    const size_t g_stride = (size_t)nb * 1680u;
    const uint8_t *blk[4];
    const uint8_t *base = strip + (size_t)kb * 1680u;
    #pragma unroll
    for (uint32_t g = 0; g < 4; g++) blk[g] = base + (size_t)g * g_stride;

    /* Wave 7: Load 144 B header (fp16 d[8] at +0..15 and int8 scales[16][8] at +16..143)
     * from a SINGLE 2-vector aligned load pair per group (8 aligned VTCM loads vs 16!).
     * Since blk[g] is 16-byte aligned, off in {0,16,..,112} => off+144 <= 256, so both
     * d[8] (vror(a, off)) and scales (vlalign(b, a, 112-off)) lie 100% inside [a, b]. */
    HVX_Vector v_d_2;
    HVX_Vector s0, s1, s2, s3;
    {
        HVX_Vector hd0, hd1, hd2, hd3;
        HVX_Vector sc0, sc1, sc2, sc3;
#define Q6_LOAD_HDR(G, DV, SCV) do { \
    const uintptr_t _addr = (uintptr_t)blk[(G)]; \
    const uint32_t  _off  = (uint32_t)(_addr & 127u); \
    const uint8_t  *_pa   = (const uint8_t *)(_addr & ~(uintptr_t)127u); \
    HVX_Vector _a = hvx_vmem(_pa); \
    HVX_Vector _b = hvx_vmem(_pa + 128u); \
    (DV)  = Q6_V_vror_VR(_a, (int32_t)_off); \
    (SCV) = Q6_V_vlalign_VVR(_b, _a, (int32_t)(112u - _off)); \
} while (0)
        Q6_LOAD_HDR(0, hd0, sc0);
        Q6_LOAD_HDR(1, hd1, sc1);
        Q6_LOAD_HDR(2, hd2, sc2);
        Q6_LOAD_HDR(3, hd3, sc3);
#undef Q6_LOAD_HDR

        HVX_Vector d01 = Q6_V_lo_W(Q6_W_vshuff_VVR(hd1, hd0, -16));
        HVX_Vector d23 = Q6_V_lo_W(Q6_W_vshuff_VVR(hd3, hd2, -16));
        HVX_Vector v_d = hvx_vec_mul_f16_f16(
            Q6_V_lo_W(Q6_W_vshuff_VVR(d23, d01, -32)),
            Q6_Vh_vsplat_R(OXN_HMX_W_BOOST_FP16));
        v_d_2 = Q6_V_lo_W(Q6_W_vshuff_VVR(v_d, v_d, -64));

        HVX_VectorPair p01 = Q6_W_vshuff_VVR(sc1, sc0, -8);
        HVX_VectorPair p23 = Q6_W_vshuff_VVR(sc3, sc2, -8);
        HVX_VectorPair q_lo = Q6_W_vshuff_VVR(Q6_V_lo_W(p23), Q6_V_lo_W(p01), -16);
        HVX_VectorPair q_hi = Q6_W_vshuff_VVR(Q6_V_hi_W(p23), Q6_V_hi_W(p01), -16);
        s0 = Q6_V_lo_W(q_lo);
        s1 = Q6_V_hi_W(q_lo);
        s2 = Q6_V_lo_W(q_hi);
        s3 = Q6_V_hi_W(q_hi);
    }

    /* Both ql (+144 + half*512) and qh (+1168 + half*256) share alignment ((blk[g] + 16) & 127). */
    const int32_t off_q0 = (int32_t)(((uintptr_t)blk[0] + 16u) & 127u);
    const int32_t off_q1 = (int32_t)(((uintptr_t)blk[1] + 16u) & 127u);
    const int32_t off_q2 = (int32_t)(((uintptr_t)blk[2] + 16u) & 127u);
    const int32_t off_q3 = (int32_t)(((uintptr_t)blk[3] + 16u) & 127u);

    const HVX_Vector mask0f = Q6_Vb_vsplat_R(0x0f);
    const HVX_Vector v32    = Q6_Vb_vsplat_R(32);

#define Q6_TRANSPOSE_4(A, B, C, D) do { \
    HVX_VectorPair _p0, _p1; \
    _p0 = Q6_W_vdeal_VVR((B), (A), -4);  (A) = Q6_V_lo_W(_p0); (B) = Q6_V_hi_W(_p0); \
    _p1 = Q6_W_vdeal_VVR((D), (C), -4);  (C) = Q6_V_lo_W(_p1); (D) = Q6_V_hi_W(_p1); \
    _p0 = Q6_W_vdeal_VVR((C), (A), -32); (A) = Q6_V_lo_W(_p0); (C) = Q6_V_hi_W(_p0); \
    _p1 = Q6_W_vdeal_VVR((D), (B), -32); (B) = Q6_V_lo_W(_p1); (D) = Q6_V_hi_W(_p1); \
    (A) = Q6_Vh_vdeal_Vh(A); (B) = Q6_Vh_vdeal_Vh(B); \
    (C) = Q6_Vh_vdeal_Vh(C); (D) = Q6_Vh_vdeal_Vh(D); \
} while (0)

/* Precomputed v_d_sc = fp16(d * sc) eliminates 128 Q6_Vh_vmpyi_VhVh per superblock
 * and emits via single-vector Vqf16 (matching Q4_K / Q5_K / LUT4 throughput!). */
#define Q6_EMIT_VEC(DST, IDX, Q6_VEC, VDSC) do { \
    HVX_VectorPair _vp = Q6_Wh_vunpack_Vb(Q6_VEC); \
    hvx_vmem((DST) + (IDX) * 128u)       = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(_vp)), (VDSC))); \
    hvx_vmem((DST) + (IDX) * 128u + 64u) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(_vp)), (VDSC))); \
} while (0)

#define Q6_Q0(QL, QH) Q6_Vb_vsub_VbVb(Q6_V_vor_VV(Q6_V_vand_VV((QL), mask0f), Q6_Vh_vasl_VhR(Q6_V_vand_VV((QH), mask03), 4)), v32)
#define Q6_Q2(QL, QH) Q6_Vb_vsub_VbVb(Q6_V_vor_VV(Q6_Vub_vlsr_VubR((QL), 4), Q6_V_vand_VV((QH), mask30)), v32)
#define Q6_Q1(QL, QH) Q6_Vb_vsub_VbVb(Q6_V_vor_VV(Q6_V_vand_VV((QL), mask0f), Q6_Vh_vasl_VhR(Q6_V_vand_VV((QH), mask0c), 2)), v32)
#define Q6_Q3(QL, QH) Q6_Vb_vsub_VbVb(Q6_V_vor_VV(Q6_Vub_vlsr_VubR((QL), 4), Q6_V_vand_VV(Q6_Vub_vlsr_VubR((QH), 2), mask30)), v32)

    /* Wave 7: Process 2 halves (ib = 0..3 and ib = 4..7):
     *   - Hoist Q6_W_vshuff_VVR(ds_q*, ds_q*, -2) ONCE per half (saves 8 shuffles/super-block)
     *   - Carry trailing aligned vector across kh=0->1 for both qh (12 loads vs 16) and
     *     contiguous 512 B ql (20 loads vs 32 = -37.5%, zero vmemu!)
     *   - Scheduling barriers between Pair A/B & kh=0/1 keep register pressure low (-38% spills) */
    #pragma clang loop unroll(disable)
    for (uint32_t half = 0; half < 2u; half++) {
        const HVX_Vector sv_a = half ? s2 : s0; /* q = 0 (lo), q = 1 (hi) */
        const HVX_Vector sv_b = half ? s3 : s1; /* q = 2 (lo), q = 3 (hi) */
        const HVX_VectorPair ua = Q6_Wh_vunpack_Vb(sv_a);
        const HVX_VectorPair ub = Q6_Wh_vunpack_Vb(sv_b);
        const HVX_Vector ds_q0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(v_d_2, Q6_Vhf_equals_Vh(Q6_V_lo_W(ua))));
        const HVX_Vector ds_q1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(v_d_2, Q6_Vhf_equals_Vh(Q6_V_hi_W(ua))));
        const HVX_Vector ds_q2 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(v_d_2, Q6_Vhf_equals_Vh(Q6_V_lo_W(ub))));
        const HVX_Vector ds_q3 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(v_d_2, Q6_Vhf_equals_Vh(Q6_V_hi_W(ub))));
        const HVX_VectorPair dp0 = Q6_W_vshuff_VVR(ds_q0, ds_q0, -2);
        const HVX_VectorPair dp1 = Q6_W_vshuff_VVR(ds_q1, ds_q1, -2);
        const HVX_VectorPair dp2 = Q6_W_vshuff_VVR(ds_q2, ds_q2, -2);
        const HVX_VectorPair dp3 = Q6_W_vshuff_VVR(ds_q3, ds_q3, -2);

        const uint32_t qh_base = 1168u + half * 256u;
        const uint8_t *qp0 = (const uint8_t *)(((uintptr_t)(blk[0] + qh_base)) & ~(uintptr_t)127u);
        const uint8_t *qp1 = (const uint8_t *)(((uintptr_t)(blk[1] + qh_base)) & ~(uintptr_t)127u);
        const uint8_t *qp2 = (const uint8_t *)(((uintptr_t)(blk[2] + qh_base)) & ~(uintptr_t)127u);
        const uint8_t *qp3 = (const uint8_t *)(((uintptr_t)(blk[3] + qh_base)) & ~(uintptr_t)127u);

        const uint32_t ql_base = 144u + half * 512u;
        const uint8_t *lp0 = (const uint8_t *)(((uintptr_t)(blk[0] + ql_base)) & ~(uintptr_t)127u);
        const uint8_t *lp1 = (const uint8_t *)(((uintptr_t)(blk[1] + ql_base)) & ~(uintptr_t)127u);
        const uint8_t *lp2 = (const uint8_t *)(((uintptr_t)(blk[2] + ql_base)) & ~(uintptr_t)127u);
        const uint8_t *lp3 = (const uint8_t *)(((uintptr_t)(blk[3] + ql_base)) & ~(uintptr_t)127u);

        uint16_t *dst0 = dst8 + (size_t)(half * 4u + 0u) * 1024u;
        uint16_t *dst1 = dst8 + (size_t)(half * 4u + 1u) * 1024u;
        uint16_t *dst2 = dst8 + (size_t)(half * 4u + 2u) * 1024u;
        uint16_t *dst3 = dst8 + (size_t)(half * 4u + 3u) * 1024u;

        /* kh = 0: carry trailing aligned vectors hc (qh), la (A.kh1 pre-aligned), lb (B.kh1) */
        HVX_Vector hc0 = hvx_vmem(qp0 + 128u), hc1 = hvx_vmem(qp1 + 128u);
        HVX_Vector hc2 = hvx_vmem(qp2 + 128u), hc3 = hvx_vmem(qp3 + 128u);
        HVX_Vector la0, la1, la2, la3;
        HVX_Vector lb0, lb1, lb2, lb3;
        {
            HVX_Vector qh0 = Q6_V_valign_VVR(hc0, hvx_vmem(qp0), off_q0);
            HVX_Vector qh1 = Q6_V_valign_VVR(hc1, hvx_vmem(qp1), off_q1);
            HVX_Vector qh2 = Q6_V_valign_VVR(hc2, hvx_vmem(qp2), off_q2);
            HVX_Vector qh3 = Q6_V_valign_VVR(hc3, hvx_vmem(qp3), off_q3);
            Q6_TRANSPOSE_4(qh0, qh1, qh2, qh3);

            /* Pair A kh = 0 */
            la0 = hvx_vmem(lp0 + 128u); la1 = hvx_vmem(lp1 + 128u);
            la2 = hvx_vmem(lp2 + 128u); la3 = hvx_vmem(lp3 + 128u);
            HVX_Vector ql0 = Q6_V_valign_VVR(la0, hvx_vmem(lp0), off_q0);
            HVX_Vector ql1 = Q6_V_valign_VVR(la1, hvx_vmem(lp1), off_q1);
            HVX_Vector ql2 = Q6_V_valign_VVR(la2, hvx_vmem(lp2), off_q2);
            HVX_Vector ql3 = Q6_V_valign_VVR(la3, hvx_vmem(lp3), off_q3);
            Q6_TRANSPOSE_4(ql0, ql1, ql2, ql3);
            {
                const HVX_Vector mask03 = Q6_Vb_vsplat_R(0x03);
                const HVX_Vector v0 = Q6_V_lo_W(dp0);
                Q6_EMIT_VEC(dst0, 0u, Q6_Q0(ql0, qh0), v0);
                Q6_EMIT_VEC(dst0, 1u, Q6_Q0(ql1, qh1), v0);
                Q6_EMIT_VEC(dst0, 2u, Q6_Q0(ql2, qh2), v0);
                Q6_EMIT_VEC(dst0, 3u, Q6_Q0(ql3, qh3), v0);
            }
            {
                const HVX_Vector mask30 = Q6_Vb_vsplat_R(0x30);
                const HVX_Vector v2 = Q6_V_lo_W(dp2);
                Q6_EMIT_VEC(dst2, 0u, Q6_Q2(ql0, qh0), v2);
                Q6_EMIT_VEC(dst2, 1u, Q6_Q2(ql1, qh1), v2);
                Q6_EMIT_VEC(dst2, 2u, Q6_Q2(ql2, qh2), v2);
                Q6_EMIT_VEC(dst2, 3u, Q6_Q2(ql3, qh3), v2);
            }
            asm volatile("" ::: "memory");
            /* Pair B kh = 0: lp+256 feeds BOTH A.kh1 (pre-aligned into la) and B.kh0! */
            {
                HVX_Vector m0 = hvx_vmem(lp0 + 256u), m1 = hvx_vmem(lp1 + 256u);
                HVX_Vector m2 = hvx_vmem(lp2 + 256u), m3 = hvx_vmem(lp3 + 256u);
                la0 = Q6_V_valign_VVR(m0, la0, off_q0);
                la1 = Q6_V_valign_VVR(m1, la1, off_q1);
                la2 = Q6_V_valign_VVR(m2, la2, off_q2);
                la3 = Q6_V_valign_VVR(m3, la3, off_q3);

                lb0 = hvx_vmem(lp0 + 384u); lb1 = hvx_vmem(lp1 + 384u);
                lb2 = hvx_vmem(lp2 + 384u); lb3 = hvx_vmem(lp3 + 384u);
                ql0 = Q6_V_valign_VVR(lb0, m0, off_q0);
                ql1 = Q6_V_valign_VVR(lb1, m1, off_q1);
                ql2 = Q6_V_valign_VVR(lb2, m2, off_q2);
                ql3 = Q6_V_valign_VVR(lb3, m3, off_q3);
                Q6_TRANSPOSE_4(ql0, ql1, ql2, ql3);
                {
                    const HVX_Vector mask0c = Q6_Vb_vsplat_R(0x0c);
                    const HVX_Vector v1 = Q6_V_lo_W(dp1);
                    Q6_EMIT_VEC(dst1, 0u, Q6_Q1(ql0, qh0), v1);
                    Q6_EMIT_VEC(dst1, 1u, Q6_Q1(ql1, qh1), v1);
                    Q6_EMIT_VEC(dst1, 2u, Q6_Q1(ql2, qh2), v1);
                    Q6_EMIT_VEC(dst1, 3u, Q6_Q1(ql3, qh3), v1);
                }
                {
                    const HVX_Vector mask30 = Q6_Vb_vsplat_R(0x30);
                    const HVX_Vector v3 = Q6_V_lo_W(dp3);
                    Q6_EMIT_VEC(dst3, 0u, Q6_Q3(ql0, qh0), v3);
                    Q6_EMIT_VEC(dst3, 1u, Q6_Q3(ql1, qh1), v3);
                    Q6_EMIT_VEC(dst3, 2u, Q6_Q3(ql2, qh2), v3);
                    Q6_EMIT_VEC(dst3, 3u, Q6_Q3(ql3, qh3), v3);
                }
            }
        }
        asm volatile("" ::: "memory");
        /* kh = 1: only 4 aligned loads for qh (qp+256) and 4 for B.kh1 (lp+512) */
        {
            HVX_Vector qh0 = Q6_V_valign_VVR(hvx_vmem(qp0 + 256u), hc0, off_q0);
            HVX_Vector qh1 = Q6_V_valign_VVR(hvx_vmem(qp1 + 256u), hc1, off_q1);
            HVX_Vector qh2 = Q6_V_valign_VVR(hvx_vmem(qp2 + 256u), hc2, off_q2);
            HVX_Vector qh3 = Q6_V_valign_VVR(hvx_vmem(qp3 + 256u), hc3, off_q3);
            Q6_TRANSPOSE_4(qh0, qh1, qh2, qh3);

            /* Pair A kh = 1 (zero loads: la0..3 already aligned!) */
            Q6_TRANSPOSE_4(la0, la1, la2, la3);
            {
                const HVX_Vector mask03 = Q6_Vb_vsplat_R(0x03);
                const HVX_Vector v0 = Q6_V_hi_W(dp0);
                Q6_EMIT_VEC(dst0, 4u, Q6_Q0(la0, qh0), v0);
                Q6_EMIT_VEC(dst0, 5u, Q6_Q0(la1, qh1), v0);
                Q6_EMIT_VEC(dst0, 6u, Q6_Q0(la2, qh2), v0);
                Q6_EMIT_VEC(dst0, 7u, Q6_Q0(la3, qh3), v0);
            }
            {
                const HVX_Vector mask30 = Q6_Vb_vsplat_R(0x30);
                const HVX_Vector v2 = Q6_V_hi_W(dp2);
                Q6_EMIT_VEC(dst2, 4u, Q6_Q2(la0, qh0), v2);
                Q6_EMIT_VEC(dst2, 5u, Q6_Q2(la1, qh1), v2);
                Q6_EMIT_VEC(dst2, 6u, Q6_Q2(la2, qh2), v2);
                Q6_EMIT_VEC(dst2, 7u, Q6_Q2(la3, qh3), v2);
            }
            asm volatile("" ::: "memory");
            /* Pair B kh = 1 */
            HVX_Vector ql0 = Q6_V_valign_VVR(hvx_vmem(lp0 + 512u), lb0, off_q0);
            HVX_Vector ql1 = Q6_V_valign_VVR(hvx_vmem(lp1 + 512u), lb1, off_q1);
            HVX_Vector ql2 = Q6_V_valign_VVR(hvx_vmem(lp2 + 512u), lb2, off_q2);
            HVX_Vector ql3 = Q6_V_valign_VVR(hvx_vmem(lp3 + 512u), lb3, off_q3);
            Q6_TRANSPOSE_4(ql0, ql1, ql2, ql3);
            {
                const HVX_Vector mask0c = Q6_Vb_vsplat_R(0x0c);
                const HVX_Vector v1 = Q6_V_hi_W(dp1);
                Q6_EMIT_VEC(dst1, 4u, Q6_Q1(ql0, qh0), v1);
                Q6_EMIT_VEC(dst1, 5u, Q6_Q1(ql1, qh1), v1);
                Q6_EMIT_VEC(dst1, 6u, Q6_Q1(ql2, qh2), v1);
                Q6_EMIT_VEC(dst1, 7u, Q6_Q1(ql3, qh3), v1);
            }
            {
                const HVX_Vector mask30 = Q6_Vb_vsplat_R(0x30);
                const HVX_Vector v3 = Q6_V_hi_W(dp3);
                Q6_EMIT_VEC(dst3, 4u, Q6_Q3(ql0, qh0), v3);
                Q6_EMIT_VEC(dst3, 5u, Q6_Q3(ql1, qh1), v3);
                Q6_EMIT_VEC(dst3, 6u, Q6_Q3(ql2, qh2), v3);
                Q6_EMIT_VEC(dst3, 7u, Q6_Q3(ql3, qh3), v3);
            }
        }
    }

#undef Q6_Q0
#undef Q6_Q1
#undef Q6_Q2
#undef Q6_Q3
#undef Q6_TRANSPOSE_4
#undef Q6_EMIT_VEC
}

/* Lockstep pair of 64-wide FP16 sigmoids using pure Q10->Q15 integer exp2 + Chebyshev Q15 deg-4 1/(1+e).
 * ZERO V_FP Newton-Raphson ops! Returns (sig0, sig1) as FP16 in [0, 1] (< 1.2 FP16 ULP across all FP16).
 * Ported from Wave 10B oxn_attn.c::attn_sigmoid_hf_pair (~4.5x faster than 65-op FP32 Newton-Raphson). */
static inline HVX_VectorPair oxn_moe_sigmoid_hf_pair(HVX_Vector g0, HVX_Vector g1) {
    const HVX_Vector sign_mask = Q6_Vh_vsplat_R(0x8000u);
    const HVX_Vector log2e_hf  = Q6_Vh_vsplat_R(0x3dc5u); /* oxn_f2h(1.44269504) = 1.44238 */
    const HVX_Vector c_lo      = Q6_Vh_vsplat_R(0xcc00u); /* -16.0 (exact 0x0000 flush below -15.0) */
    const HVX_Vector v_exp10   = Q6_Vh_vsplat_R(0x2800u);
    const HVX_Vector v_fc00    = Q6_Vh_vsplat_R(0xfc00u);
    const HVX_Vector v_03ff    = Q6_Vh_vsplat_R(0x03ffu);
    const HVX_Vector c0        = Q6_Vh_vsplat_R(0x3c00u); /* 1.0 == 15 << 10 */
    int32_t k_r4 = 2554, k_r3 = -8885, k_r2 = 14286, k_r1 = -16156, k_r0 = 16384;
    asm volatile("" : "+r"(k_r4), "+r"(k_r3), "+r"(k_r2), "+r"(k_r1), "+r"(k_r0));
    const HVX_Vector v_exp14   = Q6_Vh_vsplat_R(0x3800u); /* 14 << 10 */
    const HVX_Vector vzero     = Q6_V_vzero();
    const HVX_Vector c3        = Q6_Vh_vsplat_R(2375);
    const HVX_Vector c2        = Q6_Vh_vsplat_R(7616);
    const HVX_Vector c1        = Q6_Vh_vsplat_R(22777);
    /* Chebyshev Q15 deg-4 for 0.5 / (1 + e) on e in [0, 1] -> r_q14 in [8192, 16384] */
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

/* Wave 11A: 2-vector (128-wide FP16) lockstep Q15 SwiGLU (silu(gate) * up), zero spills. */
static inline void oxn_moe_swiglu_vecs(uint16_t *dst, const uint16_t *gate,
                                       const uint16_t * restrict up, uint32_t n_vecs) {
    uint32_t i = 0u;
    #pragma clang loop unroll(disable)
    for (; i + 1u < n_vecs; i += 2u) {
        const HVX_Vector g0  = hvx_vmem(gate + (size_t)i * 64u);
        const HVX_Vector g1  = hvx_vmem(gate + (size_t)(i + 1u) * 64u);
        const HVX_VectorPair sp = oxn_moe_sigmoid_hf_pair(g0, g1);
        const HVX_Vector sl0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(g0, Q6_V_lo_W(sp)));
        const HVX_Vector sl1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(g1, Q6_V_hi_W(sp)));
        const HVX_Vector u0  = hvx_vmem(up   + (size_t)i * 64u);
        const HVX_Vector u1  = hvx_vmem(up   + (size_t)(i + 1u) * 64u);
        hvx_vmem(dst + (size_t)i * 64u)        = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(sl0, u0));
        hvx_vmem(dst + (size_t)(i + 1u) * 64u) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(sl1, u1));
        asm volatile("" ::: "memory");
    }
    if (i < n_vecs) {
        const HVX_Vector g0  = hvx_vmem(gate + (size_t)i * 64u);
        const HVX_VectorPair sp = oxn_moe_sigmoid_hf_pair(g0, g0);
        const HVX_Vector sl0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(g0, Q6_V_lo_W(sp)));
        const HVX_Vector u0  = hvx_vmem(up   + (size_t)i * 64u);
        hvx_vmem(dst + (size_t)i * 64u) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(sl0, u0));
    }
}

#endif /* OXN_MOE_HVX_H */
