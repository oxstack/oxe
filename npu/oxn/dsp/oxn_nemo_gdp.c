/* SPDX-License-Identifier: MIT
 * Strike #12: In-VTCM HVX-vectorized FP32/qf32 NemoChonk-Nano-95B Gated Delta
 * Product (OXN_OP_NEMO_GDP = 28) kernel for Hexagon v73 (8.00 MiB VTCM, 4x HVX).
 *
 * Algebraic exactness (4x fewer VTCM state passes than naive sequential 4-pass):
 *   Given pre-token state S_t[DK, DV], normalized keys (k0, k1, k2, q), values
 *   (v0, v1, v2), decay alpha, and gates (b0, b1, b2):
 *     p_0 = k0^T S_t,  p_1 = k1^T S_t,  p_2 = k2^T S_t,  p_q = q^T S_t
 *     g10 = k1 . k0, g20 = k2 . k0, g21 = k2 . k1,
 *     gq0 = q . k0,  gq1 = q . k1,  gq2 = q . k2
 *     d0  = b0 * (v0 - alpha * p_0)
 *     d1  = b1 * (v1 - (alpha * p_1 + g10 * d0))
 *     d2  = b2 * (v2 - (alpha * p_2 + g20 * d0 + g21 * d1))
 *     out = (alpha * p_q + gq0 * d0 + gq1 * d1 + gq2 * d2) / sqrt(DK)
 *     S_{t+1} = alpha * S_t + k0 * d0^T + k1 * d1^T + k2 * d2^T
 *
 *   For t < ct - 1, S_{t+1} writeback is fused with computing token (t+1)'s
 *   (p_0, p_1, p_2, p_q) in ONE single RMW pass over S[DK, DV] in VTCM!
 *   Each head is completely independent: 24 heads / 4 HVX workers = 6 heads/thread,
 *   ZERO inter-thread synchronization inside the token loop.
 *
 * Strict T0 discipline: zero HVX instructions in oxn_nemo_gdp_run() or helpers.
 */
#include <stdint.h>
#include <string.h>

#include "hvx-base.h"
#include "dma-queue.h"
#include "oxn_hvx_pool.h"
#include "oxn_nemo_gdp.h"
#include "../common/oxn_proto.h"
#include "../common/oxn_nemo_gdp_check.h"

extern float __hexagon_sqrtf(float x);

/* L1D/L2-cached .bss scalar-key staging per worker.
 * Physical Hexagon v73 micro-benchmark showed scalar memw() from VTCM is 11.3x slower
 * than L1D-cached memw() (2,487k vs 219k cycles for 32k ops). Keeping keys packed
 * [k][16] in .bss eliminates VTCM scalar stalls and 512B bank conflicts completely. */
static _Alignas(128) uint32_t g_gdp_k[OXN_NEMO_GDP_MAX_WORKERS][OXN_NEMO_GDP_MAX_DK * 16u];
static _Alignas(128) uint32_t g_gdp_kp[OXN_NEMO_GDP_MAX_WORKERS][OXN_NEMO_GDP_MAX_DK * 16u];
static _Alignas(128) float g_gdp_kw[OXN_NEMO_GDP_MAX_WORKERS][OXN_NEMO_GDP_MAX_DK * 12u];

struct nemo_gdp_ctx {
    float *state;          /* [H, DK, DV] resident in VTCM across all chunks */
    uint8_t *scratch;      /* [MAX_WORKERS][scratch_stride] for double-buffered k_norm */
    uint32_t scratch_stride;
    const float *mixed;    /* [ct, H*(4*DK + 3*DV)] in VTCM */
    const float *alpha;    /* [ct, H] in VTCM (pointer biased by a_lead) */
    const float *beta;     /* [ct, 3*H] in VTCM (pointer biased by b_lead) */
    float *out;            /* [H, ct, DV] or [ct, H, DV] in VTCM */
    uint32_t ct;
    uint32_t H;
    uint32_t DK;
    uint32_t DV;
    uint32_t flags;
    float inv_sqrt_dk;
};

/* =========================================================================
 * Thread-0 scalar helpers (ZERO HVX instructions!)
 * ========================================================================= */
static inline uint64_t gdp_cycles(void) {
    uint64_t c;
    __asm__ __volatile__(" %0 = c15:14\n" : "=r"(c));
    return c;
}

static inline int gdp_push_in_chunk(dma_queue *dq,
                                    uint8_t *vtcm,
                                    const struct oxn_nemo_gdp_vtcm *ly,
                                    uint32_t buf,
                                    const float *mixed_ddr,
                                    const float *alpha_ddr,
                                    const float *beta_ddr,
                                    uint32_t t0,
                                    uint32_t ct,
                                    uint32_t H,
                                    uint32_t DK,
                                    uint32_t DV,
                                    const float **out_alpha_ptr,
                                    const float **out_beta_ptr) {
    const uint32_t n_tok = H * (4u * DK + 3u * DV);
    const uint32_t mixed_bytes = ct * n_tok * 4u;
    const uint8_t *mixed_src = (const uint8_t *)(mixed_ddr + (size_t)t0 * n_tok);
    if (!dma_queue_push_single_1d(dq, dma_make_data(vtcm + ly->mixed_off[buf], mixed_src),
                                  mixed_bytes)) {
        return -1;
    }

    const uint64_t a_byte_off = (uint64_t)t0 * H * 4ull;
    const uint64_t a_base = a_byte_off & ~UINT64_C(127);
    const uint32_t a_lead = (uint32_t)(a_byte_off - a_base);
    const uint32_t a_len = (uint32_t)oxn_gdp_align128((uint64_t)a_lead + (uint64_t)ct * H * 4ull);
    if (!dma_queue_push_single_1d(dq, dma_make_data(vtcm + ly->alpha_off[buf],
                                                    (const uint8_t *)alpha_ddr + a_base),
                                  a_len)) {
        return -2;
    }
    *out_alpha_ptr = (const float *)(vtcm + ly->alpha_off[buf] + a_lead);

    const uint64_t b_byte_off = (uint64_t)t0 * 3ull * H * 4ull;
    const uint64_t b_base = b_byte_off & ~UINT64_C(127);
    const uint32_t b_lead = (uint32_t)(b_byte_off - b_base);
    const uint32_t b_len =
        (uint32_t)oxn_gdp_align128((uint64_t)b_lead + (uint64_t)ct * 3ull * H * 4ull);
    if (!dma_queue_push_single_1d(dq, dma_make_data(vtcm + ly->beta_off[buf],
                                                    (const uint8_t *)beta_ddr + b_base),
                                  b_len)) {
        return -3;
    }
    *out_beta_ptr = (const float *)(vtcm + ly->beta_off[buf] + b_lead);
    return 0;
}

static inline int gdp_push_out_chunk(dma_queue *dq,
                                     const uint8_t *vtcm,
                                     const struct oxn_nemo_gdp_vtcm *ly,
                                     uint32_t buf,
                                     float *out_ddr,
                                     uint32_t t0,
                                     uint32_t ct,
                                     uint32_t T,
                                     uint32_t H,
                                     uint32_t DV,
                                     uint32_t flags) {
    const uint8_t *out_src = vtcm + ly->out_off[buf];
    if (flags & OXN_NEMO_GDP_F_OUT_THD) {
        const uint32_t bytes = ct * H * DV * 4u;
        uint8_t *dst = (uint8_t *)(out_ddr + (size_t)t0 * H * DV);
        if (!dma_queue_push_single_1d(dq, dma_make_data(dst, out_src), bytes)) return -4;
        return 0;
    }
    const uint32_t bytes_h = ct * DV * 4u;
    for (uint32_t h = 0u; h < H; ++h) {
        const uint8_t *src = out_src + (size_t)h * bytes_h;
        uint8_t *dst = (uint8_t *)(out_ddr + ((size_t)h * T + t0) * DV);
        if (!dma_queue_push_single_1d(dq, dma_make_data(dst, src), bytes_h)) return -4;
    }
    return 0;
}

/* =========================================================================
 * HVX helpers & worker (exclusively executed on pool worker threads!)
 * ========================================================================= */
static inline HVX_Vector nemo_gdp_hvx_splat_f32(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    return Q6_V_vsplat_R((int32_t)u);
}

static inline HVX_Vector nemo_gdp_hvx_splat_u32(uint32_t u) {
    return Q6_V_vsplat_R((int32_t)u);
}

static inline float nemo_gdp_hvx_hsum_qf32(HVX_Vector v) {
    v = Q6_Vqf32_vadd_Vqf32Vqf32(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vqf32_vadd_Vqf32Vqf32(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vqf32_vadd_Vqf32Vqf32(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vqf32_vadd_Vqf32Vqf32(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vqf32_vadd_Vqf32Vqf32(v, Q6_V_vror_VR(v, 4));
    v = Q6_Vsf_equals_Vqf32(v);
    uint32_t bits = (uint32_t)Q6_R_vextract_VR(v, 0);
    float out;
    memcpy(&out, &bits, 4);
    return out;
}

static inline float nemo_gdp_hvx_dot_k(const float *a, const float *b, uint32_t nvec_k) {
    HVX_Vector acc = Q6_V_vzero();
    for (uint32_t j = 0u; j < nvec_k; ++j) {
        HVX_Vector va = hvx_vmem(a + j * 32u);
        HVX_Vector vb = hvx_vmem(b + j * 32u);
        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(va, vb));
    }
    return nemo_gdp_hvx_hsum_qf32(acc);
}

static inline void nemo_gdp_hvx_load_keys(const float *qk_row,
                                          uint32_t h,
                                          uint32_t H,
                                          uint32_t DK,
                                          uint32_t pre_norm,
                                          float *dst4) {
    static const uint32_t map[4] = { 1u, 2u, 3u, 0u }; /* k0, k1, k2, q */
    const uint32_t nvec_k = DK / 32u;
    for (uint32_t i = 0u; i < 4u; ++i) {
        const float *src = qk_row + (size_t)(map[i] * H + h) * DK;
        float *dst = dst4 + (size_t)i * DK;
        if (pre_norm) {
            for (uint32_t j = 0u; j < nvec_k; ++j) {
                hvx_vmem(dst + j * 32u) = hvx_vmem(src + j * 32u);
            }
        } else {
            HVX_Vector sum_qf = Q6_V_vzero();
            for (uint32_t j = 0u; j < nvec_k; ++j) {
                HVX_Vector x = hvx_vmem(src + j * 32u);
                sum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(sum_qf, Q6_Vqf32_vmpy_VsfVsf(x, x));
            }
            float sum = nemo_gdp_hvx_hsum_qf32(sum_qf);
            float inv = 1.0f / __hexagon_sqrtf(sum + 1.0e-6f);
            HVX_Vector vinv = nemo_gdp_hvx_splat_f32(inv);
            for (uint32_t j = 0u; j < nvec_k; ++j) {
                HVX_Vector x = hvx_vmem(src + j * 32u);
                hvx_vmem(dst + j * 32u) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x, vinv));
            }
        }
    }
}

static inline float nemo_gdp_hvx_dot_k_stride(const float *k16, uint32_t j, uint32_t l, uint32_t DK) {
    /* Keys stored transposed as [j][DK] in scratch (VTCM) for aligned 128B HVX dot products. */
    return nemo_gdp_hvx_dot_k(k16 + (size_t)j * DK, k16 + (size_t)l * DK, DK / 32u);
}

/* Fast M=4 dual-issue projection: 4 keys x BOTH lo (0..31) and hi (32..63) halves!
 * Shares every L1D-cached memd + vsplat across 2 HVX vectors (0.5 vsplat per vmpy+vadd),
 * hiding scalar load+splat completely in free slots alongside dual-issued vmpy+vadd. */
static __attribute__((noinline)) void nemo_gdp_hvx_m4_proj4_lohi(
    const float * __restrict state_h,
    const uint32_t * __restrict k_pack, /* [DK][16] in L1D .bss */
    uint32_t key_off,
    uint32_t DK,
    HVX_Vector * __restrict p_lo_out,
    HVX_Vector * __restrict p_hi_out) {
    HVX_Vector p0l = Q6_V_vzero(), p0h = Q6_V_vzero();
    HVX_Vector p1l = Q6_V_vzero(), p1h = Q6_V_vzero();
    HVX_Vector p2l = Q6_V_vzero(), p2h = Q6_V_vzero();
    HVX_Vector p3l = Q6_V_vzero(), p3h = Q6_V_vzero();
    const uint32_t *kp = k_pack + key_off;
    const float *row = state_h;
    for (uint32_t k = 0u; k < DK; ++k, row += 64u, kp += 16u) {
        HVX_Vector sl = hvx_vmem(row + 0u);
        HVX_Vector sh = hvx_vmem(row + 32u);
        HVX_Vector v0 = nemo_gdp_hvx_splat_u32(kp[0]);
        HVX_Vector v1 = nemo_gdp_hvx_splat_u32(kp[1]);
        HVX_Vector v2 = nemo_gdp_hvx_splat_u32(kp[2]);
        HVX_Vector v3 = nemo_gdp_hvx_splat_u32(kp[3]);
        p0l = Q6_Vqf32_vadd_Vqf32Vqf32(p0l, Q6_Vqf32_vmpy_VsfVsf(sl, v0));
        p0h = Q6_Vqf32_vadd_Vqf32Vqf32(p0h, Q6_Vqf32_vmpy_VsfVsf(sh, v0));
        p1l = Q6_Vqf32_vadd_Vqf32Vqf32(p1l, Q6_Vqf32_vmpy_VsfVsf(sl, v1));
        p1h = Q6_Vqf32_vadd_Vqf32Vqf32(p1h, Q6_Vqf32_vmpy_VsfVsf(sh, v1));
        p2l = Q6_Vqf32_vadd_Vqf32Vqf32(p2l, Q6_Vqf32_vmpy_VsfVsf(sl, v2));
        p2h = Q6_Vqf32_vadd_Vqf32Vqf32(p2h, Q6_Vqf32_vmpy_VsfVsf(sh, v2));
        p3l = Q6_Vqf32_vadd_Vqf32Vqf32(p3l, Q6_Vqf32_vmpy_VsfVsf(sl, v3));
        p3h = Q6_Vqf32_vadd_Vqf32Vqf32(p3h, Q6_Vqf32_vmpy_VsfVsf(sh, v3));
    }
    p_lo_out[0] = Q6_Vsf_equals_Vqf32(p0l); p_hi_out[0] = Q6_Vsf_equals_Vqf32(p0h);
    p_lo_out[1] = Q6_Vsf_equals_Vqf32(p1l); p_hi_out[1] = Q6_Vsf_equals_Vqf32(p1h);
    p_lo_out[2] = Q6_Vsf_equals_Vqf32(p2l); p_hi_out[2] = Q6_Vsf_equals_Vqf32(p2h);
    p_lo_out[3] = Q6_Vsf_equals_Vqf32(p3l); p_hi_out[3] = Q6_Vsf_equals_Vqf32(p3h);
}

/* Fast M=4 dual-issue update: 6 keys x BOTH lo (0..31) and hi (32..63) halves!
 * Keeps 12 dv vectors + 2 accumulators + 2 state vectors in 16 HVX regs (zero spills)
 * and shares every L1D-cached memw+vsplat across lo and hi (0.5 vsplat per vmpy+vadd). */
static __attribute__((noinline)) void nemo_gdp_hvx_m4_upd6_lohi(
    float * __restrict state_h,
    const uint32_t * __restrict kw_pack, /* [DK][12] in L1D .bss */
    uint32_t k_off,
    const HVX_Vector * __restrict dvl,
    const HVX_Vector * __restrict dvh,
    float gam,
    int use_gam,
    uint32_t DK) {
    const HVX_Vector vg  = nemo_gdp_hvx_splat_f32(gam);
    const HVX_Vector d0l = dvl[0], d1l = dvl[1], d2l = dvl[2], d3l = dvl[3], d4l = dvl[4], d5l = dvl[5];
    const HVX_Vector d0h = dvh[0], d1h = dvh[1], d2h = dvh[2], d3h = dvh[3], d4h = dvh[4], d5h = dvh[5];
    float *row = state_h;
    const uint32_t *kp = kw_pack + k_off;
    if (use_gam) {
        for (uint32_t k = 0u; k < DK; ++k, row += 64u, kp += 12u) {
            HVX_Vector al = Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(row + 0u), vg);
            HVX_Vector ah = Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(row + 32u), vg);
            HVX_Vector v0 = nemo_gdp_hvx_splat_u32(kp[0]);
            HVX_Vector v1 = nemo_gdp_hvx_splat_u32(kp[1]);
            HVX_Vector v2 = nemo_gdp_hvx_splat_u32(kp[2]);
            al = Q6_Vqf32_vadd_Vqf32Vqf32(al, Q6_Vqf32_vmpy_VsfVsf(d0l, v0));
            ah = Q6_Vqf32_vadd_Vqf32Vqf32(ah, Q6_Vqf32_vmpy_VsfVsf(d0h, v0));
            al = Q6_Vqf32_vadd_Vqf32Vqf32(al, Q6_Vqf32_vmpy_VsfVsf(d1l, v1));
            ah = Q6_Vqf32_vadd_Vqf32Vqf32(ah, Q6_Vqf32_vmpy_VsfVsf(d1h, v1));
            al = Q6_Vqf32_vadd_Vqf32Vqf32(al, Q6_Vqf32_vmpy_VsfVsf(d2l, v2));
            ah = Q6_Vqf32_vadd_Vqf32Vqf32(ah, Q6_Vqf32_vmpy_VsfVsf(d2h, v2));
            HVX_Vector v3 = nemo_gdp_hvx_splat_u32(kp[3]);
            HVX_Vector v4 = nemo_gdp_hvx_splat_u32(kp[4]);
            HVX_Vector v5 = nemo_gdp_hvx_splat_u32(kp[5]);
            al = Q6_Vqf32_vadd_Vqf32Vqf32(al, Q6_Vqf32_vmpy_VsfVsf(d3l, v3));
            ah = Q6_Vqf32_vadd_Vqf32Vqf32(ah, Q6_Vqf32_vmpy_VsfVsf(d3h, v3));
            al = Q6_Vqf32_vadd_Vqf32Vqf32(al, Q6_Vqf32_vmpy_VsfVsf(d4l, v4));
            ah = Q6_Vqf32_vadd_Vqf32Vqf32(ah, Q6_Vqf32_vmpy_VsfVsf(d4h, v4));
            al = Q6_Vqf32_vadd_Vqf32Vqf32(al, Q6_Vqf32_vmpy_VsfVsf(d5l, v5));
            ah = Q6_Vqf32_vadd_Vqf32Vqf32(ah, Q6_Vqf32_vmpy_VsfVsf(d5h, v5));
            hvx_vmem(row + 0u)  = Q6_Vsf_equals_Vqf32(al);
            hvx_vmem(row + 32u) = Q6_Vsf_equals_Vqf32(ah);
        }
    } else {
        for (uint32_t k = 0u; k < DK; ++k, row += 64u, kp += 12u) {
            HVX_Vector al = Q6_Vqf32_vadd_VsfVsf(hvx_vmem(row + 0u), Q6_V_vzero());
            HVX_Vector ah = Q6_Vqf32_vadd_VsfVsf(hvx_vmem(row + 32u), Q6_V_vzero());
            HVX_Vector v0 = nemo_gdp_hvx_splat_u32(kp[0]);
            HVX_Vector v1 = nemo_gdp_hvx_splat_u32(kp[1]);
            HVX_Vector v2 = nemo_gdp_hvx_splat_u32(kp[2]);
            al = Q6_Vqf32_vadd_Vqf32Vqf32(al, Q6_Vqf32_vmpy_VsfVsf(d0l, v0));
            ah = Q6_Vqf32_vadd_Vqf32Vqf32(ah, Q6_Vqf32_vmpy_VsfVsf(d0h, v0));
            al = Q6_Vqf32_vadd_Vqf32Vqf32(al, Q6_Vqf32_vmpy_VsfVsf(d1l, v1));
            ah = Q6_Vqf32_vadd_Vqf32Vqf32(ah, Q6_Vqf32_vmpy_VsfVsf(d1h, v1));
            al = Q6_Vqf32_vadd_Vqf32Vqf32(al, Q6_Vqf32_vmpy_VsfVsf(d2l, v2));
            ah = Q6_Vqf32_vadd_Vqf32Vqf32(ah, Q6_Vqf32_vmpy_VsfVsf(d2h, v2));
            HVX_Vector v3 = nemo_gdp_hvx_splat_u32(kp[3]);
            HVX_Vector v4 = nemo_gdp_hvx_splat_u32(kp[4]);
            HVX_Vector v5 = nemo_gdp_hvx_splat_u32(kp[5]);
            al = Q6_Vqf32_vadd_Vqf32Vqf32(al, Q6_Vqf32_vmpy_VsfVsf(d3l, v3));
            ah = Q6_Vqf32_vadd_Vqf32Vqf32(ah, Q6_Vqf32_vmpy_VsfVsf(d3h, v3));
            al = Q6_Vqf32_vadd_Vqf32Vqf32(al, Q6_Vqf32_vmpy_VsfVsf(d4l, v4));
            ah = Q6_Vqf32_vadd_Vqf32Vqf32(ah, Q6_Vqf32_vmpy_VsfVsf(d4h, v4));
            al = Q6_Vqf32_vadd_Vqf32Vqf32(al, Q6_Vqf32_vmpy_VsfVsf(d5l, v5));
            ah = Q6_Vqf32_vadd_Vqf32Vqf32(ah, Q6_Vqf32_vmpy_VsfVsf(d5h, v5));
            hvx_vmem(row + 0u)  = Q6_Vsf_equals_Vqf32(al);
            hvx_vmem(row + 32u) = Q6_Vsf_equals_Vqf32(ah);
        }
    }
}

/* Fast DV=64 path: M=4 dual-issue WY blocks with L1D-cached packed keys + M=1 fused tail. */
static __attribute__((noinline)) void nemo_gdp_hvx_head_dv64(
    const struct nemo_gdp_ctx *ctx,
    uint32_t tid,
    uint32_t h,
    float *state_h,
    float *scratch) {
    const uint32_t ct = ctx->ct;
    const uint32_t H = ctx->H;
    const uint32_t DK = ctx->DK;
    const uint32_t nvec_k = DK / 32u;
    const uint32_t n_tok = H * (4u * DK + 3u * 64u);
    const uint32_t pre_norm = (ctx->flags & OXN_NEMO_GDP_F_PRE_NORM) != 0u;
    const uint32_t out_thd = (ctx->flags & OXN_NEMO_GDP_F_OUT_THD) != 0u;
    const HVX_Vector v_inv_dk = nemo_gdp_hvx_splat_f32(ctx->inv_sqrt_dk);

    float *k16 = scratch;                           /* [16][DK] f32 in VTCM (for HVX dot_k) */
    float *p16 = k16 + 16u * DK;                    /* [16][64] f32 in VTCM */
    float *d12 = p16 + 16u * 64u;                   /* [12][64] f32 in VTCM */
    uint32_t *k_pack = g_gdp_k[tid];                /* [DK][16] u32 in L1D .bss */
    float *kw_pack = g_gdp_kw[tid];                 /* [DK][12] f32 in L1D .bss */
    uint32_t *ukw_pack = (uint32_t *)kw_pack;

    uint32_t t = 0u;
    for (; t + 4u <= ct; t += 4u) {
        /* Precompute decays gam[m] = prod_{u<=m} a_u and dec[tau_l][tau_j]. */
        float a[4], gam[4], dec[4][4];
        for (uint32_t m = 0u; m < 4u; ++m) a[m] = ctx->alpha[(size_t)(t + m) * H + h];
        gam[0] = a[0];
        gam[1] = gam[0] * a[1];
        gam[2] = gam[1] * a[2];
        gam[3] = gam[2] * a[3];
        for (uint32_t l = 0u; l < 4u; ++l) {
            float d = 1.0f;
            for (uint32_t r = l; r < 4u; ++r) {
                if (r > l) d *= a[r];
                dec[l][r] = d;
            }
        }

        /* Load & normalize 4 tokens' keys into VTCM k16[16][DK] (for HVX dot_k). */
        for (uint32_t m = 0u; m < 4u; ++m) {
            const float *qk_row = ctx->mixed + (size_t)(t + m) * n_tok;
            static const uint32_t map[4] = { 1u, 2u, 3u, 0u };
            for (uint32_t i = 0u; i < 4u; ++i) {
                const float *src = qk_row + (size_t)(map[i] * H + h) * DK;
                float *dst = (i < 3u) ? (k16 + (size_t)(3u * m + i) * DK)
                                      : (k16 + (size_t)(12u + m) * DK);
                if (pre_norm) {
                    for (uint32_t j = 0u; j < nvec_k; ++j) {
                        hvx_vmem(dst + j * 32u) = hvx_vmem(src + j * 32u);
                    }
                } else {
                    HVX_Vector sum_qf = Q6_V_vzero();
                    for (uint32_t j = 0u; j < nvec_k; ++j) {
                        HVX_Vector x = hvx_vmem(src + j * 32u);
                        sum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(sum_qf, Q6_Vqf32_vmpy_VsfVsf(x, x));
                    }
                    float sum = nemo_gdp_hvx_hsum_qf32(sum_qf);
                    float inv = 1.0f / __hexagon_sqrtf(sum + 1.0e-6f);
                    HVX_Vector vinv = nemo_gdp_hvx_splat_f32(inv);
                    for (uint32_t j = 0u; j < nvec_k; ++j) {
                        HVX_Vector x = hvx_vmem(src + j * 32u);
                        hvx_vmem(dst + j * 32u) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x, vinv));
                    }
                }
            }
        }

        /* Solve Gram matrix c_w / c_q while keys are in VTCM k16[16][DK] via HVX dot_k. */
        float c_w[12][12];
        float c_q[4][12];
        for (uint32_t j = 0u; j < 12u; ++j) {
            const uint32_t tj = j / 3u;
            for (uint32_t l = 0u; l < j; ++l) {
                const uint32_t tl = l / 3u;
                c_w[j][l] = dec[tl][tj] * nemo_gdp_hvx_dot_k_stride(k16, j, l, DK);
            }
        }
        for (uint32_t m = 0u; m < 4u; ++m) {
            const uint32_t lim = 3u * (m + 1u);
            for (uint32_t l = 0u; l < lim; ++l) {
                const uint32_t tl = l / 3u;
                c_q[m][l] = dec[tl][m] * nemo_gdp_hvx_dot_k_stride(k16, 12u + m, l, DK);
            }
        }

        /* Copy k16[16][DK] from VTCM to L1D .bss g_gdp_k, then pack [DK][16] and scaled [DK][12] in L1D. */
        uint32_t *kp_pack = g_gdp_kp[tid];
        {
            float *dst_l1 = (float *)k_pack;
            const uint32_t total_vecs = (16u * DK) / 32u;
            for (uint32_t v = 0u; v < total_vecs; ++v) {
                hvx_vmem(dst_l1 + v * 32u) = hvx_vmem(k16 + v * 32u);
            }
            asm volatile("syncht" ::: "memory");
        }
        for (uint32_t k = 0u; k < DK; ++k) {
            uint32_t *prow = kp_pack + (size_t)k * 16u;
            float *wrow = kw_pack + (size_t)k * 12u;
            for (uint32_t j = 0u; j < 12u; ++j) {
                uint32_t bits = k_pack[(size_t)j * DK + k];
                prow[j] = bits;
                float val;
                memcpy(&val, &bits, 4u);
                wrow[j] = val * dec[j / 3u][3u];
            }
            for (uint32_t j = 12u; j < 16u; ++j) {
                prow[j] = k_pack[(size_t)j * DK + k];
            }
        }
        /* Pass A: 4 calls x (4 keys x lo+hi) reading L1D-cached contiguous kp_pack[k][16]. */
        HVX_Vector pl[16], ph[16];
        for (uint32_t g = 0u; g < 16u; g += 4u) {
            nemo_gdp_hvx_m4_proj4_lohi(state_h, kp_pack, g, DK, pl + g, ph + g);
        }
        for (uint32_t j = 0u; j < 16u; ++j) {
            hvx_vmem(p16 + (size_t)j * 64u + 0u)  = pl[j];
            hvx_vmem(p16 + (size_t)j * 64u + 32u) = ph[j];
        }

        /* Solve d[0..11] and out[0..3] in registers (lo and hi strips). */
        for (uint32_t half = 0u; half < 2u; ++half) {
            const uint32_t col = half * 32u;
            HVX_Vector dv[12];
            for (uint32_t j = 0u; j < 12u; ++j) {
                const uint32_t m = j / 3u;
                const uint32_t i = j % 3u;
                const float *val = ctx->mixed + (size_t)(t + m) * n_tok + 4u * H * DK;
                const HVX_Vector vv = hvx_vmem(val + (size_t)(i * H + h) * 64u + col);
                const HVX_Vector vb = nemo_gdp_hvx_splat_f32(ctx->beta[(size_t)(t + m) * 3u * H + i * H + h]);
                HVX_Vector pred = Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p16 + (size_t)j * 64u + col),
                                                       nemo_gdp_hvx_splat_f32(gam[m]));
                for (uint32_t l = 0u; l < j; ++l) {
                    pred = Q6_Vqf32_vadd_Vqf32Vqf32(
                        pred, Q6_Vqf32_vmpy_VsfVsf(dv[l], nemo_gdp_hvx_splat_f32(c_w[j][l])));
                }
                HVX_Vector spred = Q6_Vsf_equals_Vqf32(pred);
                dv[j] = Q6_Vsf_equals_Vqf32(
                    Q6_Vqf32_vmpy_VsfVsf(vb, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vv, spred))));
                hvx_vmem(d12 + (size_t)j * 64u + col) = dv[j];
            }
            for (uint32_t m = 0u; m < 4u; ++m) {
                HVX_Vector acc = Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p16 + (size_t)(12u + m) * 64u + col),
                                                      nemo_gdp_hvx_splat_f32(gam[m]));
                const uint32_t lim = 3u * (m + 1u);
                for (uint32_t l = 0u; l < lim; ++l) {
                    acc = Q6_Vqf32_vadd_Vqf32Vqf32(
                        acc, Q6_Vqf32_vmpy_VsfVsf(dv[l], nemo_gdp_hvx_splat_f32(c_q[m][l])));
                }
                float *out_row = out_thd
                    ? (ctx->out + ((size_t)(t + m) * H + h) * 64u)
                    : (ctx->out + ((size_t)h * ct + (t + m)) * 64u);
                hvx_vmem(out_row + col) =
                    Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_inv_dk, Q6_Vsf_equals_Vqf32(acc)));
            }
        }

        /* Pass B: 2 calls x (6 keys x lo+hi) sharing every L1D vsplat across lo & hi! */
        HVX_Vector dvl[12], dvh[12];
        for (uint32_t j = 0u; j < 12u; ++j) {
            dvl[j] = hvx_vmem(d12 + (size_t)j * 64u + 0u);
            dvh[j] = hvx_vmem(d12 + (size_t)j * 64u + 32u);
        }
        nemo_gdp_hvx_m4_upd6_lohi(state_h, ukw_pack, 0u, dvl, dvh, gam[3], 1, DK);
        nemo_gdp_hvx_m4_upd6_lohi(state_h, ukw_pack, 6u, dvl + 6u, dvh + 6u, 1.0f, 0, DK);
    }

    if (t >= ct) return;

    float *kc_vtcm = k16;
    float *kn_vtcm = k16 + 4u * DK;
    float *kc = (float *)g_gdp_k[tid];
    float *kn = kc + 4u * DK;
    nemo_gdp_hvx_load_keys(ctx->mixed + (size_t)t * n_tok, h, H, DK, pre_norm, kc_vtcm);
    for (uint32_t v = 0u; v < (4u * DK) / 32u; ++v) {
        hvx_vmem(kc + v * 32u) = hvx_vmem(kc_vtcm + v * 32u);
    }
    asm volatile("syncht" ::: "memory");

    /* Initial read-only pass over state_h to compute p0, p1, p2, pq for token t. */
    HVX_Vector p0_lo = Q6_V_vzero(), p0_hi = Q6_V_vzero();
    HVX_Vector p1_lo = Q6_V_vzero(), p1_hi = Q6_V_vzero();
    HVX_Vector p2_lo = Q6_V_vzero(), p2_hi = Q6_V_vzero();
    HVX_Vector pq_lo = Q6_V_vzero(), pq_hi = Q6_V_vzero();
    {
        const uint32_t *uk0 = (const uint32_t *)(kc + 0u * DK);
        const uint32_t *uk1 = (const uint32_t *)(kc + 1u * DK);
        const uint32_t *uk2 = (const uint32_t *)(kc + 2u * DK);
        const uint32_t *uq  = (const uint32_t *)(kc + 3u * DK);
        const float *row = state_h;
        for (uint32_t k = 0u; k < DK; ++k, row += 64u) {
            HVX_Vector s_lo = hvx_vmem(row + 0u);
            HVX_Vector s_hi = hvx_vmem(row + 32u);
            HVX_Vector vk0 = nemo_gdp_hvx_splat_u32(uk0[k]);
            HVX_Vector vk1 = nemo_gdp_hvx_splat_u32(uk1[k]);
            HVX_Vector vk2 = nemo_gdp_hvx_splat_u32(uk2[k]);
            HVX_Vector vq  = nemo_gdp_hvx_splat_u32(uq[k]);
            p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(p0_lo, Q6_Vqf32_vmpy_VsfVsf(s_lo, vk0));
            p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(p0_hi, Q6_Vqf32_vmpy_VsfVsf(s_hi, vk0));
            p1_lo = Q6_Vqf32_vadd_Vqf32Vqf32(p1_lo, Q6_Vqf32_vmpy_VsfVsf(s_lo, vk1));
            p1_hi = Q6_Vqf32_vadd_Vqf32Vqf32(p1_hi, Q6_Vqf32_vmpy_VsfVsf(s_hi, vk1));
            p2_lo = Q6_Vqf32_vadd_Vqf32Vqf32(p2_lo, Q6_Vqf32_vmpy_VsfVsf(s_lo, vk2));
            p2_hi = Q6_Vqf32_vadd_Vqf32Vqf32(p2_hi, Q6_Vqf32_vmpy_VsfVsf(s_hi, vk2));
            pq_lo = Q6_Vqf32_vadd_Vqf32Vqf32(pq_lo, Q6_Vqf32_vmpy_VsfVsf(s_lo, vq));
            pq_hi = Q6_Vqf32_vadd_Vqf32Vqf32(pq_hi, Q6_Vqf32_vmpy_VsfVsf(s_hi, vq));
        }
    }

    for (; t < ct; ++t) {
        const float *k0 = kc + 0u * DK;
        const float *k1 = kc + 1u * DK;
        const float *k2 = kc + 2u * DK;
        const float *q  = kc + 3u * DK;
        const float *val = ctx->mixed + (size_t)t * n_tok + 4u * H * DK;
        const float *v0 = val + (size_t)(0u * H + h) * 64u;
        const float *v1 = val + (size_t)(1u * H + h) * 64u;
        const float *v2 = val + (size_t)(2u * H + h) * 64u;

        const float g10 = nemo_gdp_hvx_dot_k(k1, k0, nvec_k);
        const float g20 = nemo_gdp_hvx_dot_k(k2, k0, nvec_k);
        const float g21 = nemo_gdp_hvx_dot_k(k2, k1, nvec_k);
        const float gq0 = nemo_gdp_hvx_dot_k(q,  k0, nvec_k);
        const float gq1 = nemo_gdp_hvx_dot_k(q,  k1, nvec_k);
        const float gq2 = nemo_gdp_hvx_dot_k(q,  k2, nvec_k);

        const float alpha = ctx->alpha[(size_t)t * H + h];
        const float *bt = ctx->beta + (size_t)t * 3u * H;
        const HVX_Vector va  = nemo_gdp_hvx_splat_f32(alpha);
        const HVX_Vector vb0 = nemo_gdp_hvx_splat_f32(bt[0u * H + h]);
        const HVX_Vector vb1 = nemo_gdp_hvx_splat_f32(bt[1u * H + h]);
        const HVX_Vector vb2 = nemo_gdp_hvx_splat_f32(bt[2u * H + h]);
        const HVX_Vector vg10 = nemo_gdp_hvx_splat_f32(g10);
        const HVX_Vector vg20 = nemo_gdp_hvx_splat_f32(g20);
        const HVX_Vector vg21 = nemo_gdp_hvx_splat_f32(g21);
        const HVX_Vector vgq0 = nemo_gdp_hvx_splat_f32(gq0);
        const HVX_Vector vgq1 = nemo_gdp_hvx_splat_f32(gq1);
        const HVX_Vector vgq2 = nemo_gdp_hvx_splat_f32(gq2);

        const HVX_Vector sp0_lo = Q6_Vsf_equals_Vqf32(p0_lo);
        const HVX_Vector sp0_hi = Q6_Vsf_equals_Vqf32(p0_hi);
        const HVX_Vector sp1_lo = Q6_Vsf_equals_Vqf32(p1_lo);
        const HVX_Vector sp1_hi = Q6_Vsf_equals_Vqf32(p1_hi);
        const HVX_Vector sp2_lo = Q6_Vsf_equals_Vqf32(p2_lo);
        const HVX_Vector sp2_hi = Q6_Vsf_equals_Vqf32(p2_hi);
        const HVX_Vector spq_lo = Q6_Vsf_equals_Vqf32(pq_lo);
        const HVX_Vector spq_hi = Q6_Vsf_equals_Vqf32(pq_hi);

        /* d0 = b0 * (v0 - alpha * p0) */
        const HVX_Vector ap0_lo = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(sp0_lo, va));
        const HVX_Vector ap0_hi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(sp0_hi, va));
        const HVX_Vector d0_lo = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
            vb0, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(hvx_vmem(v0 + 0u), ap0_lo))));
        const HVX_Vector d0_hi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
            vb0, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(hvx_vmem(v0 + 32u), ap0_hi))));

        /* d1 = b1 * (v1 - (alpha * p1 + g10 * d0)) */
        const HVX_Vector t1_lo = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(sp1_lo, va), Q6_Vqf32_vmpy_VsfVsf(vg10, d0_lo)));
        const HVX_Vector t1_hi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(sp1_hi, va), Q6_Vqf32_vmpy_VsfVsf(vg10, d0_hi)));
        const HVX_Vector d1_lo = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
            vb1, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(hvx_vmem(v1 + 0u), t1_lo))));
        const HVX_Vector d1_hi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
            vb1, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(hvx_vmem(v1 + 32u), t1_hi))));

        /* d2 = b2 * (v2 - (alpha * p2 + g20 * d0 + g21 * d1)) */
        const HVX_Vector t2_lo = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(sp2_lo, va),
                                     Q6_Vqf32_vmpy_VsfVsf(vg20, d0_lo)),
            Q6_Vqf32_vmpy_VsfVsf(vg21, d1_lo)));
        const HVX_Vector t2_hi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(sp2_hi, va),
                                     Q6_Vqf32_vmpy_VsfVsf(vg20, d0_hi)),
            Q6_Vqf32_vmpy_VsfVsf(vg21, d1_hi)));
        const HVX_Vector d2_lo = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
            vb2, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(hvx_vmem(v2 + 0u), t2_lo))));
        const HVX_Vector d2_hi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
            vb2, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(hvx_vmem(v2 + 32u), t2_hi))));

        /* out_t = (alpha * pq + gq0 * d0 + gq1 * d1 + gq2 * d2) / sqrt(DK) */
        const HVX_Vector o_lo = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
            v_inv_dk,
            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(spq_lo, va),
                                         Q6_Vqf32_vmpy_VsfVsf(vgq0, d0_lo)),
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vgq1, d1_lo),
                                         Q6_Vqf32_vmpy_VsfVsf(vgq2, d2_lo))))));
        const HVX_Vector o_hi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
            v_inv_dk,
            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(spq_hi, va),
                                         Q6_Vqf32_vmpy_VsfVsf(vgq0, d0_hi)),
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vgq1, d1_hi),
                                         Q6_Vqf32_vmpy_VsfVsf(vgq2, d2_hi))))));

        float *out_row = out_thd
            ? (ctx->out + ((size_t)t * H + h) * 64u)
            : (ctx->out + ((size_t)h * ct + t) * 64u);
        hvx_vmem(out_row + 0u) = o_lo;
        hvx_vmem(out_row + 32u) = o_hi;

        const uint32_t *uk0 = (const uint32_t *)k0;
        const uint32_t *uk1 = (const uint32_t *)k1;
        const uint32_t *uk2 = (const uint32_t *)k2;

        if (t + 1u < ct) {
            nemo_gdp_hvx_load_keys(ctx->mixed + (size_t)(t + 1u) * n_tok,
                                   h, H, DK, pre_norm, kn_vtcm);
            for (uint32_t v = 0u; v < (4u * DK) / 32u; ++v) {
                hvx_vmem(kn + v * 32u) = hvx_vmem(kn_vtcm + v * 32u);
            }
            asm volatile("syncht" ::: "memory");
            const uint32_t *nk0 = (const uint32_t *)(kn + 0u * DK);
            const uint32_t *nk1 = (const uint32_t *)(kn + 1u * DK);
            const uint32_t *nk2 = (const uint32_t *)(kn + 2u * DK);
            const uint32_t *nq  = (const uint32_t *)(kn + 3u * DK);

            p0_lo = Q6_V_vzero(); p0_hi = Q6_V_vzero();
            p1_lo = Q6_V_vzero(); p1_hi = Q6_V_vzero();
            p2_lo = Q6_V_vzero(); p2_hi = Q6_V_vzero();
            pq_lo = Q6_V_vzero(); pq_hi = Q6_V_vzero();

            float *row = state_h;
            for (uint32_t k = 0u; k < DK; ++k, row += 64u) {
                HVX_Vector s_lo = hvx_vmem(row + 0u);
                HVX_Vector s_hi = hvx_vmem(row + 32u);
                HVX_Vector vk0 = nemo_gdp_hvx_splat_u32(uk0[k]);
                HVX_Vector vk1 = nemo_gdp_hvx_splat_u32(uk1[k]);
                HVX_Vector vk2 = nemo_gdp_hvx_splat_u32(uk2[k]);

                HVX_Vector u_lo = Q6_Vqf32_vadd_Vqf32Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s_lo, va),
                                             Q6_Vqf32_vmpy_VsfVsf(d0_lo, vk0)),
                    Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(d1_lo, vk1),
                                             Q6_Vqf32_vmpy_VsfVsf(d2_lo, vk2)));
                HVX_Vector u_hi = Q6_Vqf32_vadd_Vqf32Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s_hi, va),
                                             Q6_Vqf32_vmpy_VsfVsf(d0_hi, vk0)),
                    Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(d1_hi, vk1),
                                             Q6_Vqf32_vmpy_VsfVsf(d2_hi, vk2)));

                HVX_Vector sn_lo = Q6_Vsf_equals_Vqf32(u_lo);
                HVX_Vector sn_hi = Q6_Vsf_equals_Vqf32(u_hi);
                hvx_vmem(row + 0u) = sn_lo;
                hvx_vmem(row + 32u) = sn_hi;

                HVX_Vector vnk0 = nemo_gdp_hvx_splat_u32(nk0[k]);
                HVX_Vector vnk1 = nemo_gdp_hvx_splat_u32(nk1[k]);
                HVX_Vector vnk2 = nemo_gdp_hvx_splat_u32(nk2[k]);
                HVX_Vector vnq  = nemo_gdp_hvx_splat_u32(nq[k]);
                p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(p0_lo, Q6_Vqf32_vmpy_VsfVsf(sn_lo, vnk0));
                p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(p0_hi, Q6_Vqf32_vmpy_VsfVsf(sn_hi, vnk0));
                p1_lo = Q6_Vqf32_vadd_Vqf32Vqf32(p1_lo, Q6_Vqf32_vmpy_VsfVsf(sn_lo, vnk1));
                p1_hi = Q6_Vqf32_vadd_Vqf32Vqf32(p1_hi, Q6_Vqf32_vmpy_VsfVsf(sn_hi, vnk1));
                p2_lo = Q6_Vqf32_vadd_Vqf32Vqf32(p2_lo, Q6_Vqf32_vmpy_VsfVsf(sn_lo, vnk2));
                p2_hi = Q6_Vqf32_vadd_Vqf32Vqf32(p2_hi, Q6_Vqf32_vmpy_VsfVsf(sn_hi, vnk2));
                pq_lo = Q6_Vqf32_vadd_Vqf32Vqf32(pq_lo, Q6_Vqf32_vmpy_VsfVsf(sn_lo, vnq));
                pq_hi = Q6_Vqf32_vadd_Vqf32Vqf32(pq_hi, Q6_Vqf32_vmpy_VsfVsf(sn_hi, vnq));
            }
            float *tmp = kc; kc = kn; kn = tmp;
            float *tv = kc_vtcm; kc_vtcm = kn_vtcm; kn_vtcm = tv;
        } else {
            /* Final token in chunk: state update only. */
            float *row = state_h;
            for (uint32_t k = 0u; k < DK; ++k, row += 64u) {
                HVX_Vector s_lo = hvx_vmem(row + 0u);
                HVX_Vector s_hi = hvx_vmem(row + 32u);
                HVX_Vector vk0 = nemo_gdp_hvx_splat_u32(uk0[k]);
                HVX_Vector vk1 = nemo_gdp_hvx_splat_u32(uk1[k]);
                HVX_Vector vk2 = nemo_gdp_hvx_splat_u32(uk2[k]);
                HVX_Vector u_lo = Q6_Vqf32_vadd_Vqf32Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s_lo, va),
                                             Q6_Vqf32_vmpy_VsfVsf(d0_lo, vk0)),
                    Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(d1_lo, vk1),
                                             Q6_Vqf32_vmpy_VsfVsf(d2_lo, vk2)));
                HVX_Vector u_hi = Q6_Vqf32_vadd_Vqf32Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s_hi, va),
                                             Q6_Vqf32_vmpy_VsfVsf(d0_hi, vk0)),
                    Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(d1_hi, vk1),
                                             Q6_Vqf32_vmpy_VsfVsf(d2_hi, vk2)));
                hvx_vmem(row + 0u) = Q6_Vsf_equals_Vqf32(u_lo);
                hvx_vmem(row + 32u) = Q6_Vsf_equals_Vqf32(u_hi);
            }
        }
    }
}

/* General DV % 32 == 0 path (DV in {32, 64, 96, 128}) processed in 32-lane HVX strips. */
static __attribute__((noinline)) void nemo_gdp_hvx_head_gen(
    const struct nemo_gdp_ctx *ctx,
    uint32_t h,
    float *state_h,
    float *kbuf0,
    float *kbuf1) {
    const uint32_t ct = ctx->ct;
    const uint32_t H = ctx->H;
    const uint32_t DK = ctx->DK;
    const uint32_t DV = ctx->DV;
    const uint32_t nvec_k = DK / 32u;
    const uint32_t nvec_v = DV / 32u;
    const uint32_t n_tok = H * (4u * DK + 3u * DV);
    const uint32_t pre_norm = (ctx->flags & OXN_NEMO_GDP_F_PRE_NORM) != 0u;
    const uint32_t out_thd = (ctx->flags & OXN_NEMO_GDP_F_OUT_THD) != 0u;
    const HVX_Vector v_inv_dk = nemo_gdp_hvx_splat_f32(ctx->inv_sqrt_dk);

    for (uint32_t t = 0u; t < ct; ++t) {
        nemo_gdp_hvx_load_keys(ctx->mixed + (size_t)t * n_tok, h, H, DK, pre_norm, kbuf0);
        const float *k0 = kbuf0 + 0u * DK;
        const float *k1 = kbuf0 + 1u * DK;
        const float *k2 = kbuf0 + 2u * DK;
        const float *q  = kbuf0 + 3u * DK;
        const float g10 = nemo_gdp_hvx_dot_k(k1, k0, nvec_k);
        const float g20 = nemo_gdp_hvx_dot_k(k2, k0, nvec_k);
        const float g21 = nemo_gdp_hvx_dot_k(k2, k1, nvec_k);
        const float gq0 = nemo_gdp_hvx_dot_k(q,  k0, nvec_k);
        const float gq1 = nemo_gdp_hvx_dot_k(q,  k1, nvec_k);
        const float gq2 = nemo_gdp_hvx_dot_k(q,  k2, nvec_k);
        const HVX_Vector va  = nemo_gdp_hvx_splat_f32(ctx->alpha[(size_t)t * H + h]);
        const float *bt = ctx->beta + (size_t)t * 3u * H;
        const HVX_Vector vb0 = nemo_gdp_hvx_splat_f32(bt[0u * H + h]);
        const HVX_Vector vb1 = nemo_gdp_hvx_splat_f32(bt[1u * H + h]);
        const HVX_Vector vb2 = nemo_gdp_hvx_splat_f32(bt[2u * H + h]);
        const HVX_Vector vg10 = nemo_gdp_hvx_splat_f32(g10);
        const HVX_Vector vg20 = nemo_gdp_hvx_splat_f32(g20);
        const HVX_Vector vg21 = nemo_gdp_hvx_splat_f32(g21);
        const HVX_Vector vgq0 = nemo_gdp_hvx_splat_f32(gq0);
        const HVX_Vector vgq1 = nemo_gdp_hvx_splat_f32(gq1);
        const HVX_Vector vgq2 = nemo_gdp_hvx_splat_f32(gq2);
        const float *val = ctx->mixed + (size_t)t * n_tok + 4u * H * DK;
        const float *v0 = val + (size_t)(0u * H + h) * DV;
        const float *v1 = val + (size_t)(1u * H + h) * DV;
        const float *v2 = val + (size_t)(2u * H + h) * DV;
        float *out_row = out_thd
            ? (ctx->out + ((size_t)t * H + h) * DV)
            : (ctx->out + ((size_t)h * ct + t) * DV);
        const uint32_t *uk0 = (const uint32_t *)k0;
        const uint32_t *uk1 = (const uint32_t *)k1;
        const uint32_t *uk2 = (const uint32_t *)k2;
        const uint32_t *uq  = (const uint32_t *)q;
        (void)kbuf1;

        for (uint32_t j = 0u; j < nvec_v; ++j) {
            const uint32_t col = j * 32u;
            HVX_Vector p0 = Q6_V_vzero(), p1 = Q6_V_vzero();
            HVX_Vector p2 = Q6_V_vzero(), pq = Q6_V_vzero();
            for (uint32_t k = 0u; k < DK; ++k) {
                HVX_Vector s = hvx_vmem(state_h + (size_t)k * DV + col);
                p0 = Q6_Vqf32_vadd_Vqf32Vqf32(p0, Q6_Vqf32_vmpy_VsfVsf(s, nemo_gdp_hvx_splat_u32(uk0[k])));
                p1 = Q6_Vqf32_vadd_Vqf32Vqf32(p1, Q6_Vqf32_vmpy_VsfVsf(s, nemo_gdp_hvx_splat_u32(uk1[k])));
                p2 = Q6_Vqf32_vadd_Vqf32Vqf32(p2, Q6_Vqf32_vmpy_VsfVsf(s, nemo_gdp_hvx_splat_u32(uk2[k])));
                pq = Q6_Vqf32_vadd_Vqf32Vqf32(pq, Q6_Vqf32_vmpy_VsfVsf(s, nemo_gdp_hvx_splat_u32(uq[k])));
            }
            const HVX_Vector sp0 = Q6_Vsf_equals_Vqf32(p0);
            const HVX_Vector sp1 = Q6_Vsf_equals_Vqf32(p1);
            const HVX_Vector sp2 = Q6_Vsf_equals_Vqf32(p2);
            const HVX_Vector spq = Q6_Vsf_equals_Vqf32(pq);
            const HVX_Vector ap0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(sp0, va));
            const HVX_Vector d0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
                vb0, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(hvx_vmem(v0 + col), ap0))));
            const HVX_Vector t1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(sp1, va), Q6_Vqf32_vmpy_VsfVsf(vg10, d0)));
            const HVX_Vector d1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
                vb1, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(hvx_vmem(v1 + col), t1))));
            const HVX_Vector t2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(sp2, va),
                                         Q6_Vqf32_vmpy_VsfVsf(vg20, d0)),
                Q6_Vqf32_vmpy_VsfVsf(vg21, d1)));
            const HVX_Vector d2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
                vb2, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(hvx_vmem(v2 + col), t2))));
            hvx_vmem(out_row + col) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
                v_inv_dk,
                Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(spq, va),
                                             Q6_Vqf32_vmpy_VsfVsf(vgq0, d0)),
                    Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vgq1, d1),
                                             Q6_Vqf32_vmpy_VsfVsf(vgq2, d2))))));
            for (uint32_t k = 0u; k < DK; ++k) {
                float *p = state_h + (size_t)k * DV + col;
                HVX_Vector s = hvx_vmem(p);
                HVX_Vector u = Q6_Vqf32_vadd_Vqf32Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s, va),
                                             Q6_Vqf32_vmpy_VsfVsf(d0, nemo_gdp_hvx_splat_u32(uk0[k]))),
                    Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(d1, nemo_gdp_hvx_splat_u32(uk1[k])),
                                             Q6_Vqf32_vmpy_VsfVsf(d2, nemo_gdp_hvx_splat_u32(uk2[k]))));
                hvx_vmem(p) = Q6_Vsf_equals_Vqf32(u);
            }
        }
    }
}

static __attribute__((noinline)) void nemo_gdp_worker(void *arg, uint32_t tid, uint32_t nw) {
    const struct nemo_gdp_ctx *ctx = (const struct nemo_gdp_ctx *)arg;
    const uint32_t H = ctx->H;
    const uint32_t h0 = (tid * H) / nw;
    const uint32_t h1 = ((tid + 1u) * H) / nw;
    if (h0 >= h1) return;

    const uint32_t DK = ctx->DK;
    const uint32_t DV = ctx->DV;
    const size_t head_elems = (size_t)DK * DV;
    float *kbuf0 = (float *)(ctx->scratch + (size_t)tid * ctx->scratch_stride);
    float *kbuf1 = kbuf0 + 4u * DK;

    if (DV == 64u) {
        for (uint32_t h = h0; h < h1; ++h) {
            nemo_gdp_hvx_head_dv64(ctx, tid, h, ctx->state + (size_t)h * head_elems, kbuf0);
        }
    } else {
        for (uint32_t h = h0; h < h1; ++h) {
            nemo_gdp_hvx_head_gen(ctx, h, ctx->state + (size_t)h * head_elems, kbuf0, kbuf1);
        }
    }
}

/* =========================================================================
 * Thread-0 driver (ZERO HVX instructions!)
 * ========================================================================= */
__attribute__((noinline)) int oxn_nemo_gdp_run(
    uint8_t *vtcm,
    uint32_t vtcm_bytes,
    dma_queue *dq,
    struct oxn_hvx_pool *pool,
    const float *mixed_ddr,
    const float *alpha_ddr,
    const float *beta_ddr,
    const float *state_in_ddr,
    float *state_out_ddr,
    float *out_ddr,
    uint32_t T,
    uint32_t H,
    uint32_t DK,
    uint32_t DV,
    uint32_t flags,
    struct oxn_nemo_gdp_stats *st) {
    if (!vtcm || !dq || !pool || !mixed_ddr || !alpha_ddr || !beta_ddr ||
        !state_in_ddr || !state_out_ddr || !out_ddr) {
        return -1;
    }
    struct oxn_nemo_gdp_vtcm ly;
    if (!oxn_nemo_gdp_pick_layout(T, H, DK, DV, vtcm_bytes, &ly)) {
        return -2;
    }

    const uint64_t t_start = gdp_cycles();
    uint64_t wait_cyc = 0ull;
    uint64_t comp_cyc = 0ull;

    uint32_t nw = oxn_hvx_pool_enter(pool);
    if (nw == 0u) return -3;

    const float inv_sqrt_dk = 1.0f / __hexagon_sqrtf((float)DK);
    const uint32_t chunk_t = ly.chunk_t;
    const uint32_t nchunks = (T + chunk_t - 1u) / chunk_t;
    const uint32_t state_bytes = (uint32_t)((uint64_t)H * DK * DV * 4ull);
    float *state_vtcm = (float *)(vtcm + ly.state_off);

    int rc = 0;
    /* Load full [H, DK, DV] recurrent state ONCE into VTCM + prefetch chunk 0. */
    uint64_t w0 = gdp_cycles();
    if (!dma_queue_push_single_1d(dq, dma_make_data(state_vtcm, state_in_ddr), state_bytes)) {
        rc = -4;
        goto out;
    }
    const float *alpha_ptr[2] = { 0, 0 };
    const float *beta_ptr[2]  = { 0, 0 };
    const uint32_t ct0 = (T < chunk_t) ? T : chunk_t;
    rc = gdp_push_in_chunk(dq, vtcm, &ly, 0u, mixed_ddr, alpha_ddr, beta_ddr,
                           0u, ct0, H, DK, DV, &alpha_ptr[0], &beta_ptr[0]);
    if (rc) goto out;
    dma_queue_flush(dq);
    wait_cyc += gdp_cycles() - w0;

    struct nemo_gdp_ctx ctx[2];
    for (uint32_t c = 0u; c < nchunks; ++c) {
        const uint32_t cur = c & 1u;
        const uint32_t nxt = cur ^ 1u;
        const uint32_t t0 = c * chunk_t;
        const uint32_t rem = T - t0;
        const uint32_t ct = (rem < chunk_t) ? rem : chunk_t;

        ctx[cur].state = state_vtcm;
        ctx[cur].scratch = vtcm + ly.scratch_off;
        ctx[cur].scratch_stride = ly.scratch_stride;
        ctx[cur].mixed = (const float *)(vtcm + ly.mixed_off[cur]);
        ctx[cur].alpha = alpha_ptr[cur];
        ctx[cur].beta = beta_ptr[cur];
        ctx[cur].out = (float *)(vtcm + ly.out_off[cur]);
        ctx[cur].ct = ct;
        ctx[cur].H = H;
        ctx[cur].DK = DK;
        ctx[cur].DV = DV;
        ctx[cur].flags = flags;
        ctx[cur].inv_sqrt_dk = inv_sqrt_dk;

        const uint64_t cs0 = gdp_cycles();
        oxn_hvx_pool_submit(pool, nemo_gdp_worker, &ctx[cur]);

        /* Overlap chunk c+1 DMA_IN behind chunk c HVX compute (and behind c-1 DMA_OUT). */
        if (c + 1u < nchunks) {
            const uint32_t t1 = (c + 1u) * chunk_t;
            const uint32_t rem1 = T - t1;
            const uint32_t ct1 = (rem1 < chunk_t) ? rem1 : chunk_t;
            rc = gdp_push_in_chunk(dq, vtcm, &ly, nxt, mixed_ddr, alpha_ddr, beta_ddr,
                                   t1, ct1, H, DK, DV, &alpha_ptr[nxt], &beta_ptr[nxt]);
            if (rc) {
                oxn_hvx_pool_wait(pool);
                goto out;
            }
        }

        oxn_hvx_pool_wait(pool);
        comp_cyc += gdp_cycles() - cs0;

        /* Ensure previous chunk's DMA_OUT(out[nxt]) and chunk c+1's DMA_IN(in[nxt]) completed. */
        if (c > 0u || c + 1u < nchunks) {
            w0 = gdp_cycles();
            dma_queue_flush(dq);
            wait_cyc += gdp_cycles() - w0;
        }

        rc = gdp_push_out_chunk(dq, vtcm, &ly, cur, out_ddr, t0, ct, T, H, DV, flags);
        if (rc) goto out;
    }

    /* Wait for final chunk DMA_OUT, then write updated [H, DK, DV] state back ONCE. */
    w0 = gdp_cycles();
    dma_queue_flush(dq);
    if (!dma_queue_push_single_1d(dq, dma_make_data(state_out_ddr, state_vtcm), state_bytes)) {
        rc = -5;
        goto out;
    }
    dma_queue_flush(dq);
    dmwait();
    wait_cyc += gdp_cycles() - w0;

out:
    if (rc) {
        dma_queue_flush(dq);
        dmwait();
    }
    oxn_hvx_pool_leave(pool);
    if (st) {
        st->pcycles = gdp_cycles() - t_start;
        st->wait_pcycles = wait_cyc;
        st->compute_pcycles = comp_cyc;
        st->chunk_t = chunk_t;
        st->nchunks = nchunks;
        st->nw = nw;
        st->vtcm_used = ly.total_bytes;
    }
    return rc;
}
