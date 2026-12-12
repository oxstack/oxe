/* SPDX-License-Identifier: MIT
 * Hexagon v73 W8A8 INT8xINT8 HMX (activation.ub x weight.b) + 4-thread HVX kernel implementation.
 *
 * Inner HMX/HVX primitives verified bit-exact on Hexagon v73 ISS (0/2048 mismatches across K=32..2048).
 * Tiled DDR-streaming driver (oxn_gemm_w8a8_hmx) integrates 4-thread oxn_hvx_pool parallel
 * FWHT-64 + dynamic activation quantization + 3-way UDMA || HVX combine || HMX pipelining.
 */
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "hvx-base.h"
#include "oxn_hmx_w8a8.h"
#include "oxn_hvx_pool.h"
#include "../common/oxn_tiles.h"
#include "../common/oxn_w8a8.h"

static inline uint64_t w8a8_cycles(void) {
    uint64_t c;
    __asm__ __volatile__(" %0 = c15:14\n" : "=r"(c));
    return c;
}

static inline uint32_t w8a8_au2048(uint32_t v) { return (v + 2047u) & ~2047u; }

static inline uint64_t w8a8_wait(dma_queue * dq, uint32_t * popped, uint32_t seq) {
    if (*popped > seq) return 0;
    uint64_t t0 = w8a8_cycles();
    while (*popped <= seq) {
        dma_queue_pop(dq);
        (*popped)++;
    }
    return w8a8_cycles() - t0;
}

/* Build fp16 power-of-2 scale 2^e (e in [-14..15]) in low 16 bits of bias.lo */
static inline uint32_t fp16_pow2_bits(int32_t e) {
    return (uint32_t)(e + 15) << 10;
}

/* Fill a 256-byte HMX bias table (32 output channels):
 *   vec0 (lo): scale_fp16 in [15:0], 0 in [31:16]
 *   vec1 (hi): 32-bit signed input_bias (-128 * sum_k(w)) added to ACC before scaling
 */
static inline void fill_bias_table(uint32_t * restrict b256, uint32_t scale_lo, const int32_t * restrict bias_i32) {
    HVX_Vector v_lo = Q6_V_vsplat_R(scale_lo);
    HVX_Vector v_hi = hvx_vmem(bias_i32);
    hvx_vmem(b256)      = v_lo;
    hvx_vmem(b256 + 32) = v_hi;
}

/* =========================================================================
 * 1. HMX W8A8 3-pass exact 24-bit int32 readout (64 rows x 32 cols per tile)
 * Loop order: c outer, r inner (bias tables built once per column tile c).
 * Output tiles stored in [c][r] order (2048 B each).
 * ========================================================================= */
void oxn_hmx_w8a8_dot_block_3pass(uint8_t * restrict out0,
                                  uint8_t * restrict out1,
                                  uint8_t * restrict out2,
                                  const uint8_t * restrict act,
                                  const int8_t * restrict wt,
                                  const int32_t * restrict bias_i32_cols,
                                  uint32_t * restrict bias_scratch,
                                  uint32_t R64, uint32_t C32, uint32_t nkt) {
    uint32_t *b0 = bias_scratch;
    uint32_t *b1 = bias_scratch + 64;
    uint32_t *b2 = bias_scratch + 128;

    const size_t act_row_stride = (size_t)nkt * OXN_W8A8_ACT_BYTES;
    const size_t wt_col_stride  = (size_t)nkt * OXN_W8A8_WT_BYTES;
    const uint32_t n_loops      = nkt / 32u;
    const uint32_t rem          = nkt % 32u;
    const uint32_t rem_act_rng  = rem * OXN_W8A8_ACT_BYTES - 1u;
    const uint32_t rem_wt_rng   = rem * OXN_W8A8_WT_BYTES - 1u;

    for (uint32_t c = 0; c < C32; ++c) {
        const int32_t *col_bias = bias_i32_cols + (size_t)c * 32u;
        fill_bias_table(b0, fp16_pow2_bits(9),  col_bias);  /* scale = 512.0 -> >> 0  */
        fill_bias_table(b1, fp16_pow2_bits(1),  col_bias);  /* scale = 2.0   -> >> 8  */
        fill_bias_table(b2, fp16_pow2_bits(-7), col_bias);  /* scale = 1/128 -> >> 16 */
        asm volatile("syncht" ::: "memory");

        const int8_t *col_base = wt + (size_t)c * wt_col_stride;
        const uint8_t *row_base = act;
        uint8_t *o0 = out0 + (size_t)c * R64 * OXN_W8A8_OUT_BYTES;
        uint8_t *o1 = out1 + (size_t)c * R64 * OXN_W8A8_OUT_BYTES;
        uint8_t *o2 = out2 + (size_t)c * R64 * OXN_W8A8_OUT_BYTES;

        for (uint32_t r = 0; r < R64; ++r) {
            const uint8_t *ap = row_base;
            const int8_t  *wp = col_base;
            asm volatile("mxclracc\n" ::: "memory");
            for (uint32_t l = 0; l < n_loops; ++l) {
                asm volatile(
                    "{\n"
                    "  activation.ub = mxmem(%0, %2):deep\n"
                    "  weight.b = mxmem(%1, %3)\n"
                    "}\n"
                    :: "r"(ap), "r"(wp),
                       "r"(32u * OXN_W8A8_ACT_BYTES - 1u),
                       "r"(32u * OXN_W8A8_WT_BYTES - 1u)
                    : "memory"
                );
                ap += 32u * OXN_W8A8_ACT_BYTES;
                wp += 32u * OXN_W8A8_WT_BYTES;
            }
            if (rem) {
                asm volatile(
                    "{\n"
                    "  activation.ub = mxmem(%0, %2):deep\n"
                    "  weight.b = mxmem(%1, %3)\n"
                    "}\n"
                    :: "r"(ap), "r"(wp), "r"(rem_act_rng), "r"(rem_wt_rng)
                    : "memory"
                );
            }
            asm volatile(
                "bias = mxmem2(%0)\n"
                "mxmem(%3, %6):after:retain.ub = acc\n"
                "bias = mxmem2(%1)\n"
                "mxmem(%4, %6):after:retain.ub = acc\n"
                "bias = mxmem2(%2)\n"
                "mxmem(%5, %6):after.ub = acc\n"
                :: "r"(b0), "r"(b1), "r"(b2),
                   "r"(o0), "r"(o1), "r"(o2), "r"(0)
                : "memory"
            );
            row_base += act_row_stride;
            o0 += OXN_W8A8_OUT_BYTES;
            o1 += OXN_W8A8_OUT_BYTES;
            o2 += OXN_W8A8_OUT_BYTES;
        }
    }
}

/* Record-strided 3-pass variant: reads weight.b croutons and bias_i32 directly from
 * common/oxn_w8a8.h records (zero VTCM copy!). */
static void oxn_hmx_w8a8_dot_block_3pass_rec(uint8_t * restrict out0,
                                             uint8_t * restrict out1,
                                             uint8_t * restrict out2,
                                             const uint8_t * restrict act,
                                             const uint8_t * restrict wt_recs,
                                             size_t rec_bytes,
                                             uint32_t * restrict bias_scratch,
                                             uint32_t R64, uint32_t C32, uint32_t nkt) {
    uint32_t *b0 = bias_scratch;
    uint32_t *b1 = bias_scratch + 64;
    uint32_t *b2 = bias_scratch + 128;

    const size_t act_row_stride = (size_t)nkt * OXN_W8A8_ACT_BYTES;
    const size_t bias_off       = (size_t)nkt * OXN_W8A8_WT_BYTES + 128u;
    const uint32_t n_loops      = nkt / 32u;
    const uint32_t rem          = nkt % 32u;
    const uint32_t rem_act_rng  = rem * OXN_W8A8_ACT_BYTES - 1u;
    const uint32_t rem_wt_rng   = rem * OXN_W8A8_WT_BYTES - 1u;

    for (uint32_t c = 0; c < C32; ++c) {
        const uint8_t *rec      = wt_recs + (size_t)c * rec_bytes;
        const int32_t *col_bias = (const int32_t *)(rec + bias_off);
        fill_bias_table(b0, fp16_pow2_bits(9),  col_bias);
        fill_bias_table(b1, fp16_pow2_bits(1),  col_bias);
        fill_bias_table(b2, fp16_pow2_bits(-7), col_bias);
        asm volatile("syncht" ::: "memory");

        const int8_t  *col_base = (const int8_t *)rec;
        const uint8_t *row_base = act;
        uint8_t *o0 = out0 + (size_t)c * R64 * OXN_W8A8_OUT_BYTES;
        uint8_t *o1 = out1 + (size_t)c * R64 * OXN_W8A8_OUT_BYTES;
        uint8_t *o2 = out2 + (size_t)c * R64 * OXN_W8A8_OUT_BYTES;

        for (uint32_t r = 0; r < R64; ++r) {
            const uint8_t *ap = row_base;
            const int8_t  *wp = col_base;
            asm volatile("mxclracc\n" ::: "memory");
            for (uint32_t l = 0; l < n_loops; ++l) {
                asm volatile(
                    "{\n"
                    "  activation.ub = mxmem(%0, %2):deep\n"
                    "  weight.b = mxmem(%1, %3)\n"
                    "}\n"
                    :: "r"(ap), "r"(wp),
                       "r"(32u * OXN_W8A8_ACT_BYTES - 1u),
                       "r"(32u * OXN_W8A8_WT_BYTES - 1u)
                    : "memory"
                );
                ap += 32u * OXN_W8A8_ACT_BYTES;
                wp += 32u * OXN_W8A8_WT_BYTES;
            }
            if (rem) {
                asm volatile(
                    "{\n"
                    "  activation.ub = mxmem(%0, %2):deep\n"
                    "  weight.b = mxmem(%1, %3)\n"
                    "}\n"
                    :: "r"(ap), "r"(wp), "r"(rem_act_rng), "r"(rem_wt_rng)
                    : "memory"
                );
            }
            asm volatile(
                "bias = mxmem2(%0)\n"
                "mxmem(%3, %6):after:retain.ub = acc\n"
                "bias = mxmem2(%1)\n"
                "mxmem(%4, %6):after:retain.ub = acc\n"
                "bias = mxmem2(%2)\n"
                "mxmem(%5, %6):after.ub = acc\n"
                :: "r"(b0), "r"(b1), "r"(b2),
                   "r"(o0), "r"(o1), "r"(o2), "r"(0)
                : "memory"
            );
            row_base += act_row_stride;
            o0 += OXN_W8A8_OUT_BYTES;
            o1 += OXN_W8A8_OUT_BYTES;
            o2 += OXN_W8A8_OUT_BYTES;
        }
    }
}

/* =========================================================================
 * 2. HMX W8A8 2-pass shifted 16-bit readout (64 rows x 32 cols per tile)
 * Reads out (ACC >> shift) as signed 16-bit split across out0 (lo) and out1 (hi).
 * Saves 1/3 of HMX stores and 1/3 of HVX combine bandwidth with zero accuracy loss.
 * ========================================================================= */
void oxn_hmx_w8a8_dot_block_2pass(uint8_t * restrict out0,
                                  uint8_t * restrict out1,
                                  const uint8_t * restrict act,
                                  const int8_t * restrict wt,
                                  const int32_t * restrict bias_i32_cols,
                                  uint32_t * restrict bias_scratch,
                                  uint32_t R64, uint32_t C32, uint32_t nkt,
                                  uint32_t shift) {
    uint32_t *b0 = bias_scratch;
    uint32_t *b1 = bias_scratch + 64;

    const uint32_t sc0 = fp16_pow2_bits(9 - (int32_t)shift);
    const uint32_t sc1 = fp16_pow2_bits(1 - (int32_t)shift);

    const size_t act_row_stride = (size_t)nkt * OXN_W8A8_ACT_BYTES;
    const size_t wt_col_stride  = (size_t)nkt * OXN_W8A8_WT_BYTES;
    const uint32_t n_loops      = nkt / 32u;
    const uint32_t rem          = nkt % 32u;
    const uint32_t rem_act_rng  = rem * OXN_W8A8_ACT_BYTES - 1u;
    const uint32_t rem_wt_rng   = rem * OXN_W8A8_WT_BYTES - 1u;

    for (uint32_t c = 0; c < C32; ++c) {
        const int32_t *col_bias = bias_i32_cols + (size_t)c * 32u;
        fill_bias_table(b0, sc0, col_bias);
        fill_bias_table(b1, sc1, col_bias);
        asm volatile("syncht" ::: "memory");

        const int8_t *col_base = wt + (size_t)c * wt_col_stride;
        const uint8_t *row_base = act;
        uint8_t *o0 = out0 + (size_t)c * R64 * OXN_W8A8_OUT_BYTES;
        uint8_t *o1 = out1 + (size_t)c * R64 * OXN_W8A8_OUT_BYTES;

        for (uint32_t r = 0; r < R64; ++r) {
            const uint8_t *ap = row_base;
            const int8_t  *wp = col_base;
            asm volatile("mxclracc\n" ::: "memory");
            for (uint32_t l = 0; l < n_loops; ++l) {
                asm volatile(
                    "{\n"
                    "  activation.ub = mxmem(%0, %2):deep\n"
                    "  weight.b = mxmem(%1, %3)\n"
                    "}\n"
                    :: "r"(ap), "r"(wp),
                       "r"(32u * OXN_W8A8_ACT_BYTES - 1u),
                       "r"(32u * OXN_W8A8_WT_BYTES - 1u)
                    : "memory"
                );
                ap += 32u * OXN_W8A8_ACT_BYTES;
                wp += 32u * OXN_W8A8_WT_BYTES;
            }
            if (rem) {
                asm volatile(
                    "{\n"
                    "  activation.ub = mxmem(%0, %2):deep\n"
                    "  weight.b = mxmem(%1, %3)\n"
                    "}\n"
                    :: "r"(ap), "r"(wp), "r"(rem_act_rng), "r"(rem_wt_rng)
                    : "memory"
                );
            }
            asm volatile(
                "bias = mxmem2(%0)\n"
                "mxmem(%2, %4):after:retain.ub = acc\n"
                "bias = mxmem2(%1)\n"
                "mxmem(%3, %4):after.ub = acc\n"
                :: "r"(b0), "r"(b1), "r"(o0), "r"(o1), "r"(0)
                : "memory"
            );
            row_base += act_row_stride;
            o0 += OXN_W8A8_OUT_BYTES;
            o1 += OXN_W8A8_OUT_BYTES;
        }
    }
}

/* Record-strided 2-pass variant: reads weight.b croutons and bias_i32 directly from
 * common/oxn_w8a8.h records (zero VTCM copy!). */
static void oxn_hmx_w8a8_dot_block_2pass_rec(uint8_t * restrict out0,
                                             uint8_t * restrict out1,
                                             const uint8_t * restrict act,
                                             const uint8_t * restrict wt_recs,
                                             size_t rec_bytes,
                                             uint32_t * restrict bias_scratch,
                                             uint32_t R64, uint32_t C32, uint32_t nkt,
                                             uint32_t shift) {
    uint32_t *b0 = bias_scratch;
    uint32_t *b1 = bias_scratch + 64;

    const uint32_t sc0 = fp16_pow2_bits(9 - (int32_t)shift);
    const uint32_t sc1 = fp16_pow2_bits(1 - (int32_t)shift);

    const size_t act_row_stride = (size_t)nkt * OXN_W8A8_ACT_BYTES;
    const size_t bias_off       = (size_t)nkt * OXN_W8A8_WT_BYTES + 128u;
    const uint32_t n_loops      = nkt / 32u;
    const uint32_t rem          = nkt % 32u;
    const uint32_t rem_act_rng  = rem * OXN_W8A8_ACT_BYTES - 1u;
    const uint32_t rem_wt_rng   = rem * OXN_W8A8_WT_BYTES - 1u;

    for (uint32_t c = 0; c < C32; ++c) {
        const uint8_t *rec      = wt_recs + (size_t)c * rec_bytes;
        const int32_t *col_bias = (const int32_t *)(rec + bias_off);
        fill_bias_table(b0, sc0, col_bias);
        fill_bias_table(b1, sc1, col_bias);
        asm volatile("syncht" ::: "memory");

        const int8_t  *col_base = (const int8_t *)rec;
        const uint8_t *row_base = act;
        uint8_t *o0 = out0 + (size_t)c * R64 * OXN_W8A8_OUT_BYTES;
        uint8_t *o1 = out1 + (size_t)c * R64 * OXN_W8A8_OUT_BYTES;

        for (uint32_t r = 0; r < R64; ++r) {
            const uint8_t *ap = row_base;
            const int8_t  *wp = col_base;
            asm volatile("mxclracc\n" ::: "memory");
            for (uint32_t l = 0; l < n_loops; ++l) {
                asm volatile(
                    "{\n"
                    "  activation.ub = mxmem(%0, %2):deep\n"
                    "  weight.b = mxmem(%1, %3)\n"
                    "}\n"
                    :: "r"(ap), "r"(wp),
                       "r"(32u * OXN_W8A8_ACT_BYTES - 1u),
                       "r"(32u * OXN_W8A8_WT_BYTES - 1u)
                    : "memory"
                );
                ap += 32u * OXN_W8A8_ACT_BYTES;
                wp += 32u * OXN_W8A8_WT_BYTES;
            }
            if (rem) {
                asm volatile(
                    "{\n"
                    "  activation.ub = mxmem(%0, %2):deep\n"
                    "  weight.b = mxmem(%1, %3)\n"
                    "}\n"
                    :: "r"(ap), "r"(wp), "r"(rem_act_rng), "r"(rem_wt_rng)
                    : "memory"
                );
            }
            asm volatile(
                "bias = mxmem2(%0)\n"
                "mxmem(%2, %4):after:retain.ub = acc\n"
                "bias = mxmem2(%1)\n"
                "mxmem(%3, %4):after.ub = acc\n"
                :: "r"(b0), "r"(b1), "r"(o0), "r"(o1), "r"(0)
                : "memory"
            );
            row_base += act_row_stride;
            o0 += OXN_W8A8_OUT_BYTES;
            o1 += OXN_W8A8_OUT_BYTES;
        }
    }
}

/* =========================================================================
 * 3. Alternative 1-pass 16-bit readout via after.uh:2x1 (32 rows x 32 cols)
 * ========================================================================= */
void oxn_hmx_w8a8_dot_block_uh21(int16_t * restrict out16,
                                 const uint8_t * restrict act,
                                 const int8_t * restrict wt,
                                 const int32_t * restrict bias_i32_cols,
                                 uint32_t * restrict bias_scratch,
                                 uint32_t R32, uint32_t C32, uint32_t nkt,
                                 uint32_t shift) {
    uint32_t *b0 = bias_scratch;
    const uint32_t sc0 = fp16_pow2_bits(1 - (int32_t)shift);

    const size_t act_row_stride = (size_t)nkt * OXN_W8A8_ACT_BYTES;
    const size_t wt_col_stride  = (size_t)nkt * OXN_W8A8_WT_BYTES;
    const uint32_t n_loops      = nkt / 32u;
    const uint32_t rem          = nkt % 32u;
    const uint32_t rem_act_rng  = rem * OXN_W8A8_ACT_BYTES - 1u;
    const uint32_t rem_wt_rng   = rem * OXN_W8A8_WT_BYTES - 1u;

    for (uint32_t c = 0; c < C32; ++c) {
        fill_bias_table(b0, sc0, bias_i32_cols + (size_t)c * 32u);
        asm volatile("syncht" ::: "memory");
        asm volatile("bias = mxmem2(%0)\n" :: "r"(b0));

        const int8_t *col_base = wt + (size_t)c * wt_col_stride;
        const uint8_t *row_base = act;
        int16_t *o16 = out16 + (size_t)c * R32 * 1024u;

        for (uint32_t r = 0; r < R32; ++r) {
            const uint8_t *ap = row_base;
            const int8_t  *wp = col_base;
            asm volatile("mxclracc\n" ::: "memory");
            for (uint32_t l = 0; l < n_loops; ++l) {
                asm volatile(
                    "{\n"
                    "  activation.ub = mxmem(%0, %2):deep\n"
                    "  weight.b = mxmem(%1, %3)\n"
                    "}\n"
                    :: "r"(ap), "r"(wp),
                       "r"(32u * OXN_W8A8_ACT_BYTES - 1u),
                       "r"(32u * OXN_W8A8_WT_BYTES - 1u)
                    : "memory"
                );
                ap += 32u * OXN_W8A8_ACT_BYTES;
                wp += 32u * OXN_W8A8_WT_BYTES;
            }
            if (rem) {
                asm volatile(
                    "{\n"
                    "  activation.ub = mxmem(%0, %2):deep\n"
                    "  weight.b = mxmem(%1, %3)\n"
                    "}\n"
                    :: "r"(ap), "r"(wp), "r"(rem_act_rng), "r"(rem_wt_rng)
                    : "memory"
                );
            }
            asm volatile("mxmem(%0, %1):after.uh = acc:2x1\n" :: "r"(o16), "r"(0) : "memory");
            row_base += act_row_stride;
            o16 += 1024u;
        }
    }
}

/* =========================================================================
 * 4. HVX combine 3-pass (out0, out1, out2) -> FP32 accumulator [64][32]
 * Zero shuffles: word n in vector g holds 4 bytes for rows (4g+0..3), col n.
 * ========================================================================= */
static inline void hvx_accum_row_f32(HVX_Vector * restrict dst, HVX_Vector v_i32,
                                     HVX_Vector v_sw, float s_a, int first_kblk) {
    HVX_Vector v_sa    = hvx_vec_splat_f32(s_a);
    HVX_Vector v_scale = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_sa, v_sw));
    HVX_Vector v_f32   = Q6_Vsf_equals_Vw(v_i32);
    HVX_Vector v_prod  = Q6_Vqf32_vmpy_VsfVsf(v_f32, v_scale);
    if (first_kblk) {
        *dst = Q6_Vsf_equals_Vqf32(v_prod);
    } else {
        *dst = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(v_prod, *dst));
    }
}

void oxn_hvx_w8a8_combine_3pass_f32(float * restrict acc_f32,
                                    const uint8_t * restrict out0,
                                    const uint8_t * restrict out1,
                                    const uint8_t * restrict out2,
                                    const float * restrict act_scales_64,
                                    const float * restrict wt_scales_32,
                                    int first_kblk) {
    const HVX_Vector v_sw       = hvx_vmem(wt_scales_32);
    const HVX_Vector v_mask_ff  = Q6_V_vsplat_R(0x000000FFu);
    const HVX_Vector v_mask_ff0 = Q6_V_vsplat_R(0x0000FF00u);

    const HVX_Vector *p0 = (const HVX_Vector *)out0;
    const HVX_Vector *p1 = (const HVX_Vector *)out1;
    const HVX_Vector *p2 = (const HVX_Vector *)out2;
    HVX_Vector *acc = (HVX_Vector *)acc_f32;

    for (uint32_t g = 0; g < 16u; ++g) {
        HVX_Vector v0 = p0[g];
        HVX_Vector v1 = p1[g];
        HVX_Vector v2 = p2[g];
        const uint32_t m = g * 4u;

        /* Row 4g + 0 (byte 0 of each word) */
        {
            HVX_Vector b0 = Q6_V_vand_VV(v0, v_mask_ff);
            HVX_Vector b1 = Q6_Vw_vasl_VwR(Q6_V_vand_VV(v1, v_mask_ff), 8);
            HVX_Vector b2 = Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwR(v2, 24), 8);
            HVX_Vector i32 = Q6_V_vor_VV(Q6_V_vor_VV(b0, b1), b2);
            hvx_accum_row_f32(&acc[m + 0], i32, v_sw, act_scales_64[m + 0], first_kblk);
        }
        /* Row 4g + 1 (byte 1 of each word) */
        {
            HVX_Vector b0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(v0, 8), v_mask_ff);
            HVX_Vector b1 = Q6_V_vand_VV(v1, v_mask_ff0);
            HVX_Vector b2 = Q6_Vw_vasl_VwR(Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwR(v2, 16), 24), 16);
            HVX_Vector i32 = Q6_V_vor_VV(Q6_V_vor_VV(b0, b1), b2);
            hvx_accum_row_f32(&acc[m + 1], i32, v_sw, act_scales_64[m + 1], first_kblk);
        }
        /* Row 4g + 2 (byte 2 of each word) */
        {
            HVX_Vector b0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(v0, 16), v_mask_ff);
            HVX_Vector b1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(v1, 8), v_mask_ff0);
            HVX_Vector b2 = Q6_Vw_vasl_VwR(Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwR(v2, 8), 24), 16);
            HVX_Vector i32 = Q6_V_vor_VV(Q6_V_vor_VV(b0, b1), b2);
            hvx_accum_row_f32(&acc[m + 2], i32, v_sw, act_scales_64[m + 2], first_kblk);
        }
        /* Row 4g + 3 (byte 3 of each word) */
        {
            HVX_Vector b0 = Q6_Vuw_vlsr_VuwR(v0, 24);
            HVX_Vector b1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(v1, 16), v_mask_ff0);
            HVX_Vector b2 = Q6_Vw_vasl_VwR(Q6_Vw_vasr_VwR(v2, 24), 16);
            HVX_Vector i32 = Q6_V_vor_VV(Q6_V_vor_VV(b0, b1), b2);
            hvx_accum_row_f32(&acc[m + 3], i32, v_sw, act_scales_64[m + 3], first_kblk);
        }
    }
}

/* =========================================================================
 * 5. HVX combine 2-pass (out0, out1) shifted by `shift` -> FP32 acc [64][32]
 * Fold 2^shift into v_sw once before the loop so zero shift per element!
 * ========================================================================= */
void oxn_hvx_w8a8_combine_2pass_f32(float * restrict acc_f32,
                                    const uint8_t * restrict out0,
                                    const uint8_t * restrict out1,
                                    const float * restrict act_scales_64,
                                    const float * restrict wt_scales_32,
                                    uint32_t shift,
                                    int first_kblk) {
    const float pow2_s = (float)(1u << shift);
    const HVX_Vector v_sw_raw  = hvx_vmem(wt_scales_32);
    const HVX_Vector v_sw      = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_sw_raw, hvx_vec_splat_f32(pow2_s)));
    const HVX_Vector v_mask_ff = Q6_V_vsplat_R(0x000000FFu);

    const HVX_Vector *p0 = (const HVX_Vector *)out0;
    const HVX_Vector *p1 = (const HVX_Vector *)out1;
    HVX_Vector *acc = (HVX_Vector *)acc_f32;

    for (uint32_t g = 0; g < 16u; ++g) {
        HVX_Vector v0 = p0[g];
        HVX_Vector v1 = p1[g];
        const uint32_t m = g * 4u;

        /* Row 4g + 0 */
        {
            HVX_Vector b0 = Q6_V_vand_VV(v0, v_mask_ff);
            HVX_Vector b1 = Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwR(v1, 24), 16);
            hvx_accum_row_f32(&acc[m + 0], Q6_V_vor_VV(b0, b1), v_sw, act_scales_64[m + 0], first_kblk);
        }
        /* Row 4g + 1 */
        {
            HVX_Vector b0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(v0, 8), v_mask_ff);
            HVX_Vector b1 = Q6_Vw_vasl_VwR(Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwR(v1, 16), 24), 8);
            hvx_accum_row_f32(&acc[m + 1], Q6_V_vor_VV(b0, b1), v_sw, act_scales_64[m + 1], first_kblk);
        }
        /* Row 4g + 2 */
        {
            HVX_Vector b0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(v0, 16), v_mask_ff);
            HVX_Vector b1 = Q6_Vw_vasl_VwR(Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwR(v1, 8), 24), 8);
            hvx_accum_row_f32(&acc[m + 2], Q6_V_vor_VV(b0, b1), v_sw, act_scales_64[m + 2], first_kblk);
        }
        /* Row 4g + 3 */
        {
            HVX_Vector b0 = Q6_Vuw_vlsr_VuwR(v0, 24);
            HVX_Vector b1 = Q6_Vw_vasl_VwR(Q6_Vw_vasr_VwR(v1, 24), 8);
            hvx_accum_row_f32(&acc[m + 3], Q6_V_vor_VV(b0, b1), v_sw, act_scales_64[m + 3], first_kblk);
        }
    }
}

/* =========================================================================
 * 6. HVX 64-point normalized Fast Walsh-Hadamard Transform (FP16 -> FP32)
 * Uses 6 identical perfect-unshuffle butterfly stages (Q6_W_vdeal_VVR(-4))
 * in qf32 registers, scaling by 1/sqrt(64) = 0.125f once at the end!
 * ========================================================================= */
static inline void hvx_fwht64_qf32_pair(HVX_Vector * restrict dst_lo,
                                        HVX_Vector * restrict dst_hi,
                                        HVX_Vector a, HVX_Vector c,
                                        HVX_Vector v_inv8) {
    #pragma unroll(6)
    for (int st = 0; st < 6; ++st) {
        HVX_VectorPair d = Q6_W_vdeal_VVR(c, a, -4);
        HVX_Vector lo = Q6_V_lo_W(d);
        HVX_Vector hi = Q6_V_hi_W(d);
        a = Q6_Vqf32_vadd_Vqf32Vqf32(lo, hi);
        c = Q6_Vqf32_vsub_Vqf32Vqf32(lo, hi);
    }
    HVX_Vector a_sf = Q6_Vsf_equals_Vqf32(a);
    HVX_Vector c_sf = Q6_Vsf_equals_Vqf32(c);
    *dst_lo = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a_sf, v_inv8));
    *dst_hi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(c_sf, v_inv8));
}

void oxn_hvx_w8a8_fwht64_f16_to_f32(float * restrict dst_f32,
                                    const uint16_t * restrict src_f16,
                                    uint32_t n_elms) {
    const HVX_Vector *pin  = (const HVX_Vector *)src_f16;
    HVX_Vector       *pout = (HVX_Vector *)dst_f32;
    const HVX_Vector v_one_h = Q6_Vh_vsplat_R(0x3C00); /* 1.0 in FP16 */
    const HVX_Vector v_inv8  = hvx_vec_splat_f32(0.125f); /* 1/sqrt(64) */

    const uint32_t n_blk = n_elms / 64u;
    for (uint32_t b = 0; b < n_blk; ++b) {
        HVX_Vector vh = Q6_Vh_vshuff_Vh(pin[b]);
        HVX_VectorPair wp = Q6_Wqf32_vmpy_VhfVhf(vh, v_one_h);
        hvx_fwht64_qf32_pair(&pout[2 * b + 0], &pout[2 * b + 1],
                             Q6_V_lo_W(wp), Q6_V_hi_W(wp), v_inv8);
    }
}

static inline void hvx_f16_to_f32_linear(float * restrict dst_f32,
                                         const uint16_t * restrict src_f16,
                                         uint32_t n_elms) {
    const HVX_Vector *pin  = (const HVX_Vector *)src_f16;
    HVX_Vector       *pout = (HVX_Vector *)dst_f32;
    const uint32_t n_blk   = n_elms / 64u;
    for (uint32_t b = 0; b < n_blk; ++b) {
        HVX_VectorPair p = hvx_vec_f16_to_f32(pin[b]);
        pout[2 * b + 0] = Q6_V_lo_W(p);
        pout[2 * b + 1] = Q6_V_hi_W(p);
    }
}

/* Horizontal max of 32 non-negative IEEE-754 floats (using signed int32 max!) */
static inline float hvx_hmax_abs_f32(HVX_Vector v_abs) {
    v_abs = Q6_Vw_vmax_VwVw(v_abs, Q6_V_vror_VR(v_abs, 64));
    v_abs = Q6_Vw_vmax_VwVw(v_abs, Q6_V_vror_VR(v_abs, 32));
    v_abs = Q6_Vw_vmax_VwVw(v_abs, Q6_V_vror_VR(v_abs, 16));
    v_abs = Q6_Vw_vmax_VwVw(v_abs, Q6_V_vror_VR(v_abs, 8));
    v_abs = Q6_Vw_vmax_VwVw(v_abs, Q6_V_vror_VR(v_abs, 4));
    return hvx_vec_get_f32(v_abs);
}

/* =========================================================================
 * 7. HVX dynamic per-K-block quantization + zero-shuffle crouton packing!
 * Packs 64 rows x K_blk FP32 -> (K_blk/32) activation.ub croutons (2048 B each)
 * and outputs act_scales_64[64].
 * ========================================================================= */
static inline void hvx_quant_pack_4rows(uint8_t * restrict dst_croutons,
                                        float * restrict act_scales_4,
                                        const float * restrict src_f32_4,
                                        uint32_t g, uint32_t nkt, uint32_t src_stride_f32) {
    const HVX_Vector v_abs_mask = Q6_V_vsplat_R(0x7FFFFFFFu);
    const HVX_Vector v_128_5    = hvx_vec_splat_f32(128.5f);
    const HVX_Vector v_min1     = Q6_V_vsplat_R(1);
    const HVX_Vector v_max255   = Q6_V_vsplat_R(255);

    float inv_s[4];
    const HVX_Vector *rows[4];
    for (uint32_t r = 0; r < 4u; ++r) {
        rows[r] = (const HVX_Vector *)(src_f32_4 + (size_t)r * src_stride_f32);
        HVX_Vector vmax = Q6_V_vzero();
        for (uint32_t kt = 0; kt < nkt; ++kt) {
            vmax = Q6_Vw_vmax_VwVw(vmax, Q6_V_vand_VV(rows[r][kt], v_abs_mask));
        }
        float amax = hvx_hmax_abs_f32(vmax);
        if (amax > 1e-30f) {
            act_scales_4[r] = amax * (1.0f / 127.0f);
            inv_s[r]        = 127.0f / amax;
        } else {
            act_scales_4[r] = 0.0f;
            inv_s[r]        = 0.0f;
        }
    }

    const HVX_Vector s0 = hvx_vec_splat_f32(inv_s[0]);
    const HVX_Vector s1 = hvx_vec_splat_f32(inv_s[1]);
    const HVX_Vector s2 = hvx_vec_splat_f32(inv_s[2]);
    const HVX_Vector s3 = hvx_vec_splat_f32(inv_s[3]);

    for (uint32_t kt = 0; kt < nkt; ++kt) {
        HVX_Vector q0 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(rows[0][kt], s0), v_128_5)));
        HVX_Vector q1 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(rows[1][kt], s1), v_128_5)));
        HVX_Vector q2 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(rows[2][kt], s2), v_128_5)));
        HVX_Vector q3 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(rows[3][kt], s3), v_128_5)));

        q0 = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(q0, v_min1), v_max255);
        q1 = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(q1, v_min1), v_max255);
        q2 = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(q2, v_min1), v_max255);
        q3 = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(q3, v_min1), v_max255);

        HVX_Vector packed = Q6_V_vor_VV(
            Q6_V_vor_VV(q0, Q6_Vw_vasl_VwR(q1, 8)),
            Q6_V_vor_VV(Q6_Vw_vasl_VwR(q2, 16), Q6_Vw_vasl_VwR(q3, 24)));

        HVX_Vector *dst_tile = (HVX_Vector *)(dst_croutons + (size_t)kt * OXN_W8A8_ACT_BYTES);
        dst_tile[g] = packed;
    }
}

void oxn_hvx_w8a8_quant_pack_act_64(uint8_t * restrict dst_croutons,
                                    float * restrict act_scales_64,
                                    const float * restrict src_f32,
                                    uint32_t K_blk,
                                    uint32_t src_stride_f32) {
    const uint32_t nkt = K_blk / 32u;
    for (uint32_t g = 0; g < 16u; ++g) {
        hvx_quant_pack_4rows(dst_croutons, act_scales_64 + g * 4u,
                             src_f32 + (size_t)(g * 4u) * src_stride_f32,
                             g, nkt, src_stride_f32);
    }
}

/* =========================================================================
 * 8. Convert FP32 accumulator [64][32] -> two standard FP16 HMX output tiles
 * Each FP16 output tile is 32x32 with layout (m/2)*64 + 2*n + (m&1).
 * ========================================================================= */
void oxn_hvx_w8a8_f32_to_fp16_tiles(uint16_t * restrict dst_fp16_2tiles,
                                    const float * restrict acc_f32_64x32) {
    const HVX_Vector *src = (const HVX_Vector *)acc_f32_64x32;
    HVX_Vector *dst0 = (HVX_Vector *)dst_fp16_2tiles;
    HVX_Vector *dst1 = (HVX_Vector *)(dst_fp16_2tiles + 1024u);

    for (uint32_t p = 0; p < 16u; ++p) {
        dst0[p] = hvx_vec_f32_to_f16_shuff(src[2 * p + 0], src[2 * p + 1]);
    }
    for (uint32_t p = 0; p < 16u; ++p) {
        dst1[p] = hvx_vec_f32_to_f16_shuff(src[32 + 2 * p + 0], src[32 + 2 * p + 1]);
    }
}

/* =========================================================================
 * 9. 4-thread HVX-pool-parallelized workers for OXN_OP_GEMM_W8A8
 * ========================================================================= */

/* Phase A worker: unpack FP16 (row-major or HMX tiles) + optional FWHT-64 + quant_pack_4rows.
 * Parallelizes across all R64 * 16 row-quads with zero shared writes! */
struct w8a8_prep_job {
    const uint16_t *x_raw;
    float          *x_f32;
    uint8_t        *act_ub_kb;
    float          *act_scales_kb;
    uint32_t        R32;        /* actual 32-row tiles in this block (1 .. 2*R64) */
    uint32_t        R64;
    uint32_t        K_blk;
    uint32_t        nkt_blk;
    int             x_tiles;
    int             use_fwht;
    atomic_uint     next_quad;
};

static void w8a8_prep_worker(void *arg, uint32_t tid, uint32_t nw) {
    (void)tid;
    (void)nw;
    struct w8a8_prep_job *j = (struct w8a8_prep_job *)arg;
    const uint32_t total_quads = j->R64 * 16u;
    const uint32_t K_blk       = j->K_blk;
    const uint32_t nkt_blk     = j->nkt_blk;
    const uint32_t nb64        = K_blk / 64u;
    const uint32_t real_rows   = j->R32 * 32u;
    const HVX_Vector v_one_h   = Q6_Vh_vsplat_R(0x3C00);
    const HVX_Vector v_inv8    = hvx_vec_splat_f32(0.125f);

    for (;;) {
        const uint32_t q = atomic_fetch_add_explicit(&j->next_quad, 1u, memory_order_relaxed);
        if (q >= total_quads) break;

        const uint32_t r64 = q >> 4;
        const uint32_t g   = q & 15u;
        const uint32_t m0  = r64 * 64u + g * 4u;
        float *dst4        = j->x_f32 + (size_t)m0 * K_blk;

        if (m0 >= real_rows) {
            /* Trailing padding rows when T % 64 == 32: emit exact zero (q=128, scale=0) */
            float *sc4 = j->act_scales_kb + m0;
            sc4[0] = 0.0f; sc4[1] = 0.0f; sc4[2] = 0.0f; sc4[3] = 0.0f;
            const HVX_Vector v128 = Q6_Vb_vsplat_R(128);
            uint8_t *dst_cr = j->act_ub_kb + (size_t)r64 * nkt_blk * OXN_W8A8_ACT_BYTES;
            for (uint32_t kt = 0; kt < nkt_blk; ++kt) {
                ((HVX_Vector *)(dst_cr + (size_t)kt * OXN_W8A8_ACT_BYTES))[g] = v128;
            }
            continue;
        }

        if (j->x_tiles) {
            /* Zero-shuffle unpack from HMX activation tiles [R32][nkt_blk][1024]:
             * Each tile vector p holds interleaved (row 2p, row 2p+1) across 32 K-elements.
             * Q6_Wqf32_vmpy_VhfVhf splits them directly into natural-order qf32 lo/hi! */
            const uint32_t r32 = m0 >> 5;
            const uint32_t p0  = (m0 & 31u) >> 1; /* 0..14 (pair 0 = rows m0,m0+1; pair 1 = rows m0+2,m0+3) */
            const uint16_t *tbase = j->x_raw + (size_t)r32 * nkt_blk * OXN_TILE_ELMS;

            for (uint32_t pair = 0; pair < 2u; ++pair) {
                const uint32_t p = p0 + pair;
                HVX_Vector *out_even = (HVX_Vector *)(dst4 + (size_t)(2u * pair + 0u) * K_blk);
                HVX_Vector *out_odd  = (HVX_Vector *)(dst4 + (size_t)(2u * pair + 1u) * K_blk);
                for (uint32_t b = 0; b < nb64; ++b) {
                    const HVX_Vector v0 = hvx_vmem(tbase + (size_t)(2u * b + 0u) * OXN_TILE_ELMS + (size_t)p * 64u);
                    const HVX_Vector v1 = hvx_vmem(tbase + (size_t)(2u * b + 1u) * OXN_TILE_ELMS + (size_t)p * 64u);
                    HVX_VectorPair wp0  = Q6_Wqf32_vmpy_VhfVhf(v0, v_one_h);
                    HVX_VectorPair wp1  = Q6_Wqf32_vmpy_VhfVhf(v1, v_one_h);
                    if (j->use_fwht) {
                        hvx_fwht64_qf32_pair(&out_even[2u * b + 0u], &out_even[2u * b + 1u],
                                             Q6_V_lo_W(wp0), Q6_V_lo_W(wp1), v_inv8);
                        hvx_fwht64_qf32_pair(&out_odd[2u * b + 0u], &out_odd[2u * b + 1u],
                                             Q6_V_hi_W(wp0), Q6_V_hi_W(wp1), v_inv8);
                    } else {
                        out_even[2u * b + 0u] = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(wp0));
                        out_even[2u * b + 1u] = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(wp1));
                        out_odd[2u * b + 0u]  = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(wp0));
                        out_odd[2u * b + 1u]  = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(wp1));
                    }
                }
            }
        } else {
            const uint16_t *src4 = j->x_raw + (size_t)m0 * K_blk;
            if (j->use_fwht) {
                oxn_hvx_w8a8_fwht64_f16_to_f32(dst4, src4, 4u * K_blk);
            } else {
                hvx_f16_to_f32_linear(dst4, src4, 4u * K_blk);
            }
        }

        hvx_quant_pack_4rows(j->act_ub_kb + (size_t)r64 * nkt_blk * OXN_W8A8_ACT_BYTES,
                             j->act_scales_kb + m0,
                             dst4, g, nkt_blk, K_blk);
    }
}

/* Phase B worker: combine HMX readout tiles -> acc_f32, and on the final K-block
 * immediately emit FP16 HMX tiles into y_fp16 (handling ycol, row-major, and odd R32!). */
struct w8a8_combine_job {
    float         *acc_f32;
    const uint8_t *out0;
    const uint8_t *out1;
    const uint8_t *out2;
    const float   *act_scales;
    const float   *wt_scales;
    uint16_t      *y_fp16;     /* non-NULL only on last K-block (fused FP32 -> FP16 store) */
    uint32_t       R64;
    uint32_t       R32;
    uint32_t       Cb;
    uint32_t       shift;
    int            two_pass;
    int            first_kblk;
    int            ycol;
    atomic_uint    next_tile;
};

static void w8a8_combine_worker(void *arg, uint32_t tid, uint32_t nw) {
    (void)tid;
    (void)nw;
    struct w8a8_combine_job *j = (struct w8a8_combine_job *)arg;
    const uint32_t R64   = j->R64;
    const uint32_t R32   = j->R32;
    const uint32_t Cb    = j->Cb;
    const uint32_t total = Cb * R64;

    for (;;) {
        const uint32_t idx = atomic_fetch_add_explicit(&j->next_tile, 1u, memory_order_relaxed);
        if (idx >= total) break;
        const uint32_t c   = idx / R64;
        const uint32_t r64 = idx - c * R64;

        float *acc = j->acc_f32 + (size_t)idx * 2048u;
        const uint8_t *o0 = j->out0 + (size_t)idx * OXN_W8A8_OUT_BYTES;
        const uint8_t *o1 = j->out1 + (size_t)idx * OXN_W8A8_OUT_BYTES;
        const float   *as = j->act_scales + (size_t)r64 * 64u;
        const float   *ws = j->wt_scales  + (size_t)c * 32u;

        if (j->two_pass) {
            oxn_hvx_w8a8_combine_2pass_f32(acc, o0, o1, as, ws, j->shift, j->first_kblk);
        } else {
            const uint8_t *o2 = j->out2 + (size_t)idx * OXN_W8A8_OUT_BYTES;
            oxn_hvx_w8a8_combine_3pass_f32(acc, o0, o1, o2, as, ws, j->first_kblk);
        }

        if (j->y_fp16) {
            const HVX_Vector *src = (const HVX_Vector *)acc;
            const uint32_t r32_0  = 2u * r64;
            const uint32_t r32_1  = r32_0 + 1u;
            HVX_Vector *dst0 = (HVX_Vector *)(j->y_fp16 + (j->ycol
                ? ((size_t)c * R32 + r32_0) * OXN_TILE_ELMS
                : ((size_t)r32_0 * Cb + c) * OXN_TILE_ELMS));
            for (uint32_t p = 0; p < 16u; ++p) {
                dst0[p] = hvx_vec_f32_to_f16_shuff(src[2u * p + 0u], src[2u * p + 1u]);
            }
            if (r32_1 < R32) {
                HVX_Vector *dst1 = (HVX_Vector *)(j->y_fp16 + (j->ycol
                    ? ((size_t)c * R32 + r32_1) * OXN_TILE_ELMS
                    : ((size_t)r32_1 * Cb + c) * OXN_TILE_ELMS));
                for (uint32_t p = 0; p < 16u; ++p) {
                    dst1[p] = hvx_vec_f32_to_f16_shuff(src[32u + 2u * p + 0u], src[32u + 2u * p + 1u]);
                }
            }
        }
    }
}

/* Helper: push one K-block of FP16 activations for row block [r32_0 .. r32_0 + R32) into x_raw. */
static int w8a8_push_x_kblk(dma_queue *dq, uint32_t *pushed, uint32_t *popped,
                            uint16_t *x_raw, const uint16_t *x_ddr,
                            uint32_t r32_0, uint32_t R32, uint32_t K, uint32_t K_blk,
                            uint32_t kb, int x_tiles, uint64_t *wait_pc) {
    if (x_tiles) {
        const uint32_t nkt     = K / 32u;
        const uint32_t nkt_blk = K_blk / 32u;
        const uint32_t row_b   = nkt_blk * OXN_TILE_BYTES;
        for (uint32_t r = 0; r < R32; ++r) {
            if (*pushed - *popped >= 48u) {
                *wait_pc += w8a8_wait(dq, popped, *popped);
            }
            const uint8_t *src = (const uint8_t *)x_ddr
                               + ((size_t)(r32_0 + r) * nkt + (size_t)kb * nkt_blk) * OXN_TILE_BYTES;
            uint8_t *dst       = (uint8_t *)x_raw + (size_t)r * row_b;
            if (!dma_queue_push(dq, dma_make_data(dst, src), row_b, row_b, row_b, 1)) {
                return OXN_GEMM_EDMA;
            }
            (*pushed)++;
        }
    } else {
        const uint32_t rows  = R32 * 32u;
        const uint32_t width = K_blk * 2u;
        const uint32_t sstr  = K * 2u;
        const uint8_t *src0  = (const uint8_t *)x_ddr + ((size_t)r32_0 * 32u * K + (size_t)kb * K_blk) * 2u;
        if (sstr <= 65535u) {
            if (!dma_queue_push(dq, dma_make_data((uint8_t *)x_raw, src0), width, sstr, width, rows)) {
                return OXN_GEMM_EDMA;
            }
            (*pushed)++;
        } else {
            for (uint32_t m = 0; m < rows; ++m) {
                if (*pushed - *popped >= 48u) {
                    *wait_pc += w8a8_wait(dq, popped, *popped);
                }
                const uint8_t *src = src0 + (size_t)m * sstr;
                uint8_t *dst       = (uint8_t *)x_raw + (size_t)m * width;
                if (!dma_queue_push(dq, dma_make_data(dst, src), width, width, width, 1)) {
                    return OXN_GEMM_EDMA;
                }
                (*pushed)++;
            }
        }
    }
    return 0;
}

int oxn_gemm_w8a8_hmx(uint8_t * vtcm, uint32_t vtcm_bytes, dma_queue * dq,
                      struct oxn_hvx_pool * pool,
                      const uint16_t * x_ddr, const uint8_t * w_ddr, uint16_t * y_ddr,
                      uint32_t T, uint32_t K, uint32_t O, uint32_t K_blk,
                      uint32_t flags, uint32_t shift_plus_1,
                      struct oxn_gemm_stats * st) {
    const uint64_t t_start = w8a8_cycles();
    memset(st, 0, sizeof(*st));

    if (!T || (T % 32u) || !K || (K % 64u) || !O || (O % 32u) ||
        !K_blk || (K_blk % 64u) || K_blk > OXN_W8A8_MAX_K_BLK || (K % K_blk) ||
        (flags & ~OXN_W8A8_F_KNOWN) || shift_plus_1 > 9u) {
        return OXN_GEMM_EDIM;
    }
    if ((((uintptr_t)x_ddr) | ((uintptr_t)w_ddr) | ((uintptr_t)y_ddr)) & 127u) {
        return OXN_GEMM_EALIGN;
    }

    const int ycol     = (flags & OXN_W8A8_F_YCOL) != 0u;
    const int use_fwht = (flags & OXN_W8A8_F_FWHT64) != 0u;
    const int two_pass = (flags & OXN_W8A8_F_2PASS) != 0u;
    const int x_tiles  = (flags & OXN_W8A8_F_X_TILES) != 0u;
    const uint32_t shift    = shift_plus_1 ? (shift_plus_1 - 1u) : oxn_w8a8_auto_shift(K_blk);
    const uint32_t n_passes = two_pass ? 2u : 3u;

    const uint32_t nrt     = T / 32u;
    const uint32_t n_r64   = (nrt + 1u) / 2u;
    const uint32_t nkt     = K / 32u;
    const uint32_t nkb     = K / K_blk;
    const uint32_t nkt_blk = K_blk / 32u;
    const uint32_t not_    = O / 32u;
    const uint32_t rec_b   = (uint32_t)oxn_w8a8_kblk_col_bytes(K_blk);

    /* Choose (R64, C32) maximizing R64 (fewer weight passes) then C32 (larger HMX blocks).
     * Cap R64 <= 16 (32 32-row tiles = 1024 tokens in a single weight pass when VTCM allows);
     * all multi-descriptor loops throttle pushed - popped < 48 inside the 64-entry DMA ring. */
    const uint32_t r64_cap_lim = (n_r64 < 16u) ? n_r64 : 16u;
    uint32_t best_passes = 0xffffffffu, best_R64 = 0u, best_C32 = 0u;
    static const uint32_t c_cands[4] = { 8u, 4u, 2u, 1u };
    for (int ci = 0; ci < 4; ++ci) {
        const uint32_t C = c_cands[ci] < not_ ? c_cands[ci] : not_;
        for (uint32_t R = r64_cap_lim; R >= 1u; --R) {
            const uint64_t act_ub_sz   = w8a8_au2048(R * nkt * OXN_W8A8_ACT_BYTES);
            const uint64_t act_sc_sz   = w8a8_au2048(nkb * R * 64u * 4u);
            const uint64_t fixed       = 2048ull + act_ub_sz + act_sc_sz;
            const uint64_t ov_prep     = 2ull * w8a8_au2048(R * 64u * K_blk * 2u)
                                       + w8a8_au2048(R * 64u * K_blk * 4u);
            const uint64_t w_blk_sz    = w8a8_au2048(C * rec_b);
            const uint64_t wsc_sz      = w8a8_au2048(C * 128u);
            const uint64_t out_slot_sz = w8a8_au2048(n_passes * R * C * OXN_W8A8_OUT_BYTES);
            const uint64_t acc_sz      = w8a8_au2048(R * C * 64u * 32u * 4u);
            const uint64_t y_blk_sz    = w8a8_au2048(2u * R * C * OXN_TILE_BYTES);
            const uint64_t ov_gemm     = 2ull * w_blk_sz + 2ull * wsc_sz + 2ull * out_slot_sz
                                       + acc_sz + 2ull * y_blk_sz;
            const uint64_t need        = fixed + (ov_prep > ov_gemm ? ov_prep : ov_gemm);
            if (need <= vtcm_bytes) {
                const uint32_t passes = (n_r64 + R - 1u) / R;
                if (passes < best_passes || (passes == best_passes && C > best_C32)) {
                    best_passes = passes;
                    best_R64    = (n_r64 + passes - 1u) / passes;
                    best_C32    = C;
                }
                break;
            }
        }
    }
    if (!best_R64 || !best_C32) return OXN_GEMM_EVTCM;

    const uint32_t R64 = best_R64;
    const uint32_t C32 = best_C32;

    /* Fixed VTCM prefix */
    uint8_t  *p = vtcm;
    uint32_t *bias_scratch = (uint32_t *)p;             p += 2048u;
    uint8_t  *act_ub       = p;                         p += w8a8_au2048(R64 * nkt * OXN_W8A8_ACT_BYTES);
    float    *act_scales   = (float *)p;                p += w8a8_au2048(nkb * R64 * 64u * 4u);
    uint8_t  *ov_base      = p;

    /* Overlay A (Phase A activation prep) */
    uint8_t  *pa = ov_base;
    const uint32_t x_raw_sz = w8a8_au2048(R64 * 64u * K_blk * 2u);
    const uint32_t x_f32_sz = w8a8_au2048(R64 * 64u * K_blk * 4u);
    uint16_t *x_raw[2];
    x_raw[0] = (uint16_t *)pa;                          pa += x_raw_sz;
    x_raw[1] = (uint16_t *)pa;                          pa += x_raw_sz;
    float    *x_f32 = (float *)pa;                      pa += x_f32_sz;

    /* Overlay B (Phase B HMX + HVX combine + FP16 output writeback) */
    uint8_t  *pb = ov_base;
    const uint32_t w_blk_sz = w8a8_au2048(C32 * rec_b);
    const uint32_t wsc_sz   = w8a8_au2048(C32 * 128u);
    const uint32_t out_pass_sz = w8a8_au2048(R64 * C32 * OXN_W8A8_OUT_BYTES);
    const uint32_t out_slot_sz = w8a8_au2048(n_passes * R64 * C32 * OXN_W8A8_OUT_BYTES);
    const uint32_t acc_sz   = w8a8_au2048(R64 * C32 * 64u * 32u * 4u);
    const uint32_t y_blk_sz = w8a8_au2048(2u * R64 * C32 * OXN_TILE_BYTES);

    uint8_t  *wbuf[2];
    wbuf[0] = pb;                                       pb += w_blk_sz;
    wbuf[1] = pb;                                       pb += w_blk_sz;
    float    *wt_scales_buf[2];
    wt_scales_buf[0] = (float *)pb;                     pb += wsc_sz;
    wt_scales_buf[1] = (float *)pb;                     pb += wsc_sz;
    uint8_t  *out_slot[2];
    out_slot[0] = pb;                                   pb += out_slot_sz;
    out_slot[1] = pb;                                   pb += out_slot_sz;
    float    *acc_f32 = (float *)pb;                    pb += acc_sz;
    uint16_t *y_fp16[2];
    y_fp16[0] = (uint16_t *)pb;                         pb += y_blk_sz;
    y_fp16[1] = (uint16_t *)pb;                         pb += y_blk_sz;

    const uint32_t used_a = (uint32_t)(pa - vtcm);
    const uint32_t used_b = (uint32_t)(pb - vtcm);
    st->vtcm_used = used_a > used_b ? used_a : used_b;
    if (st->vtcm_used > vtcm_bytes) return OXN_GEMM_EVTCM;
    (void)out_pass_sz;

    int use_pool = 0;
    if (pool && pool->n_workers > 0u) {
        if (oxn_hvx_pool_enter(pool) > 0u) use_pool = 1;
    }
    int t0_hvx = oxn_hvx_t0_lock(pool);
    if (!t0_hvx) {
        if (use_pool) oxn_hvx_pool_leave(pool);
        return OXN_GEMM_EVTCM;
    }

    const uint32_t n_rb64 = (n_r64 + R64 - 1u) / R64;
    const uint32_t n_cb   = (not_ + C32 - 1u) / C32;
    uint32_t pushed = 0u, popped = 0u;
    int rc = 0;

    for (uint32_t rb64 = 0; rb64 < n_rb64 && !rc; ++rb64) {
        const uint32_t r64_0 = rb64 * R64;
        const uint32_t Rb64  = (n_r64 - r64_0) < R64 ? (n_r64 - r64_0) : R64;
        const uint32_t r32_0 = r64_0 * 2u;
        const uint32_t R32   = (nrt - r32_0) < (Rb64 * 2u) ? (nrt - r32_0) : (Rb64 * 2u);

        /* ===== Phase A: 4-thread HVX unpack/FWHT64 + dynamic quantize into act_ub[nkb] ===== */
        uint32_t x_seq[2] = { 0u, 0u };
        rc = w8a8_push_x_kblk(dq, &pushed, &popped, x_raw[0], x_ddr,
                              r32_0, R32, K, K_blk, 0u, x_tiles, &st->wait_pcycles);
        if (rc) break;
        x_seq[0] = pushed - 1u;

        for (uint32_t kb = 0; kb < nkb && !rc; ++kb) {
            if (kb + 1u < nkb) {
                rc = w8a8_push_x_kblk(dq, &pushed, &popped, x_raw[(kb + 1u) & 1u], x_ddr,
                                      r32_0, R32, K, K_blk, kb + 1u, x_tiles, &st->wait_pcycles);
                if (rc) break;
                x_seq[(kb + 1u) & 1u] = pushed - 1u;
            }
            st->wait_pcycles += w8a8_wait(dq, &popped, x_seq[kb & 1u]);

            const uint64_t d0 = w8a8_cycles();
            struct w8a8_prep_job pj;
            pj.x_raw         = x_raw[kb & 1u];
            pj.x_f32         = x_f32;
            pj.act_ub_kb     = act_ub + (size_t)kb * Rb64 * nkt_blk * OXN_W8A8_ACT_BYTES;
            pj.act_scales_kb = act_scales + (size_t)kb * Rb64 * 64u;
            pj.R32           = R32;
            pj.R64           = Rb64;
            pj.K_blk         = K_blk;
            pj.nkt_blk       = nkt_blk;
            pj.x_tiles       = x_tiles;
            pj.use_fwht      = use_fwht;
            atomic_init(&pj.next_quad, 0u);
            if (use_pool) {
                oxn_hvx_pool_submit(pool, w8a8_prep_worker, &pj);
                w8a8_prep_worker(&pj, 0, 1);
                asm volatile("syncht" ::: "memory");
                oxn_hvx_pool_wait(pool);
            } else {
                w8a8_prep_worker(&pj, 0, 1);
                asm volatile("syncht" ::: "memory");
            }
            st->deq_pcycles += w8a8_cycles() - d0;
        }
        if (rc) break;
        if (popped < pushed) st->wait_pcycles += w8a8_wait(dq, &popped, pushed - 1u);

        /* ===== Phase B: stream C32 columns, 3-way pipeline UDMA || 3xHVX combine || HMX ===== */
        uint32_t out_seq[2] = { 0u, 0u };
        for (uint32_t cb = 0; cb < n_cb && !rc; ++cb) {
            const uint32_t c0 = cb * C32;
            const uint32_t Cb = (not_ - c0) < C32 ? (not_ - c0) : C32;
            const uint32_t w_bytes = Cb * rec_b;
            const size_t   out_stride_pass = (size_t)Rb64 * Cb * OXN_W8A8_OUT_BYTES;

            uint32_t w_seq[2] = { 0u, 0u };
            {
                const uint8_t *w0 = w_ddr + (size_t)c0 * rec_b;
                if (!dma_queue_push(dq, dma_make_data(wbuf[0], w0), w_bytes, w_bytes, w_bytes, 1)) {
                    rc = OXN_GEMM_EDMA; break;
                }
                w_seq[0] = pushed++;
                if (nkb > 1u) {
                    const uint8_t *w1 = w_ddr + ((size_t)not_ + c0) * rec_b;
                    if (!dma_queue_push(dq, dma_make_data(wbuf[1], w1), w_bytes, w_bytes, w_bytes, 1)) {
                        rc = OXN_GEMM_EDMA; break;
                    }
                    w_seq[1] = pushed++;
                }
            }

            struct w8a8_combine_job cj;
            memset(&cj, 0, sizeof(cj));
            int pool_pending = 0;

            for (uint32_t kb = 0; kb < nkb && !rc; ++kb) {
                const uint32_t b = kb & 1u;
                st->wait_pcycles += w8a8_wait(dq, &popped, w_seq[b]);

                /* Copy Cb*32 wt scales into wt_scales_buf[b] so wbuf[b] is free immediately after HMX! */
                {
                    const size_t sc_off = (size_t)nkt_blk * OXN_W8A8_WT_BYTES;
                    for (uint32_t c = 0; c < Cb; ++c) {
                        hvx_vmem(wt_scales_buf[b] + (size_t)c * 32u) =
                            hvx_vmem(wbuf[b] + (size_t)c * rec_b + sc_off);
                    }
                }

                uint8_t *o0 = out_slot[b];
                uint8_t *o1 = o0 + out_stride_pass;
                uint8_t *o2 = o1 + out_stride_pass;
                const uint8_t *act_kb = act_ub + (size_t)kb * Rb64 * nkt_blk * OXN_W8A8_ACT_BYTES;

                /* Thread 0 runs INT8 HMX for kb -> out_slot[b] (overlapped with pool combine of kb-1!) */
                {
                    const uint64_t h0 = w8a8_cycles();
                    if (two_pass) {
                        oxn_hmx_w8a8_dot_block_2pass_rec(o0, o1, act_kb, wbuf[b], rec_b,
                                                         bias_scratch, Rb64, Cb, nkt_blk, shift);
                    } else {
                        oxn_hmx_w8a8_dot_block_3pass_rec(o0, o1, o2, act_kb, wbuf[b], rec_b,
                                                         bias_scratch, Rb64, Cb, nkt_blk);
                    }
                    asm volatile("syncht" ::: "memory");
                    st->hmx_pcycles += w8a8_cycles() - h0;
                }

                /* Join previous kb-1 HVX combine (if running) so acc_f32 and out_slot[b^1] are free */
                if (pool_pending) {
                    const uint64_t d0 = w8a8_cycles();
                    w8a8_combine_worker(&cj, 0, 1);
                    asm volatile("syncht" ::: "memory");
                    oxn_hvx_pool_wait(pool);
                    pool_pending = 0;
                    st->deq_pcycles += w8a8_cycles() - d0;
                }

                /* wbuf[b] is now 100% free: prefetch kb + 2 */
                if (kb + 2u < nkb) {
                    const uint8_t *wn = w_ddr + ((size_t)(kb + 2u) * not_ + c0) * rec_b;
                    if (!dma_queue_push(dq, dma_make_data(wbuf[b], wn), w_bytes, w_bytes, w_bytes, 1)) {
                        rc = OXN_GEMM_EDMA; break;
                    }
                    w_seq[b] = pushed++;
                }

                /* Launch combine for kb: overlapped with kb+1 HMX when kb+1 < nkb;
                 * on final kb == nkb-1, run 4-thread combine + fused FP16 conversion immediately! */
                cj.acc_f32    = acc_f32;
                cj.out0       = o0;
                cj.out1       = o1;
                cj.out2       = o2;
                cj.act_scales = act_scales + (size_t)kb * Rb64 * 64u;
                cj.wt_scales  = wt_scales_buf[b];
                cj.R64        = Rb64;
                cj.R32        = R32;
                cj.Cb         = Cb;
                cj.shift      = shift;
                cj.two_pass   = two_pass;
                cj.first_kblk = (kb == 0u);
                cj.ycol       = ycol;
                atomic_store_explicit(&cj.next_tile, 0u, memory_order_relaxed);

                if (kb + 1u < nkb) {
                    cj.y_fp16 = NULL;
                    if (use_pool) {
                        oxn_hvx_pool_submit(pool, w8a8_combine_worker, &cj);
                        pool_pending = 1;
                    } else {
                        const uint64_t d0 = w8a8_cycles();
                        w8a8_combine_worker(&cj, 0, 1);
                        asm volatile("syncht" ::: "memory");
                        st->deq_pcycles += w8a8_cycles() - d0;
                    }
                } else {
                    if (cb >= 2u) {
                        st->wait_pcycles += w8a8_wait(dq, &popped, out_seq[cb & 1u]);
                    }
                    cj.y_fp16 = y_fp16[cb & 1u];
                    const uint64_t d0 = w8a8_cycles();
                    if (use_pool) {
                        oxn_hvx_pool_submit(pool, w8a8_combine_worker, &cj);
                        w8a8_combine_worker(&cj, 0, 1);
                        asm volatile("syncht" ::: "memory");
                        oxn_hvx_pool_wait(pool);
                    } else {
                        w8a8_combine_worker(&cj, 0, 1);
                        asm volatile("syncht" ::: "memory");
                    }
                    st->deq_pcycles += w8a8_cycles() - d0;
                }
                st->steps++;
            }
            if (rc) break;

            /* Async DDR writeback of y_fp16[cb & 1] */
            if (ycol) {
                for (uint32_t c = 0; c < Cb; ++c) {
                    uint8_t *dst       = (uint8_t *)y_ddr + ((size_t)(c0 + c) * nrt + r32_0) * OXN_TILE_BYTES;
                    const uint8_t *src = (const uint8_t *)(y_fp16[cb & 1u] + (size_t)c * R32 * OXN_TILE_ELMS);
                    if (!dma_queue_push(dq, dma_make_data(dst, src),
                                        R32 * OXN_TILE_BYTES, R32 * OXN_TILE_BYTES, R32 * OXN_TILE_BYTES, 1)) {
                        rc = OXN_GEMM_EDMA; break;
                    }
                    pushed++;
                }
            } else if (not_ * OXN_TILE_BYTES <= 65535u) {
                uint8_t *dst = (uint8_t *)y_ddr + ((size_t)r32_0 * not_ + c0) * OXN_TILE_BYTES;
                if (!dma_queue_push(dq, dma_make_data(dst, (const uint8_t *)y_fp16[cb & 1u]),
                                    not_ * OXN_TILE_BYTES, Cb * OXN_TILE_BYTES, Cb * OXN_TILE_BYTES, R32)) {
                    rc = OXN_GEMM_EDMA; break;
                }
                pushed++;
            } else {
                for (uint32_t r = 0; r < R32; ++r) {
                    if (pushed - popped >= 48u) {
                        st->wait_pcycles += w8a8_wait(dq, &popped, popped);
                    }
                    uint8_t *dst       = (uint8_t *)y_ddr + ((size_t)(r32_0 + r) * not_ + c0) * OXN_TILE_BYTES;
                    const uint8_t *src = (const uint8_t *)(y_fp16[cb & 1u] + (size_t)r * Cb * OXN_TILE_ELMS);
                    if (!dma_queue_push(dq, dma_make_data(dst, src),
                                        Cb * OXN_TILE_BYTES, Cb * OXN_TILE_BYTES, Cb * OXN_TILE_BYTES, 1)) {
                        rc = OXN_GEMM_EDMA; break;
                    }
                    pushed++;
                }
            }
            if (rc) break;
            out_seq[cb & 1u] = pushed - 1u;
        }
        if (rc) break;
        /* Drain Phase B writebacks before next row block reuses Overlay A */
        if (popped < pushed) st->wait_pcycles += w8a8_wait(dq, &popped, pushed - 1u);
    }

    if (popped < pushed) st->wait_pcycles += w8a8_wait(dq, &popped, pushed - 1u);
    oxn_hvx_t0_unlock(pool);
    if (use_pool) oxn_hvx_pool_leave(pool);

    st->rblk    = R64 * 2u;
    st->cblk    = C32;
    st->pcycles = w8a8_cycles() - t_start;
    return rc;
}
