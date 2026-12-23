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
#include "hmx-utils.h"
#include "oxn_hmx_w8a8.h"
#include "oxn_hvx_pool.h"
#include "oxn_moe_hvx.h"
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

static inline int w8a8_wait_ready(dma_queue * dq, uint32_t * popped, uint32_t seq) {
    if (*popped > seq) return 1;
    dma_ring *r = dq->ring0;
    dmpoll();
    while (*popped <= seq && r->pop_idx != r->push_idx) {
        volatile dma_descriptor_2d *desc = &r->desc[r->pop_idx];
        if (!desc->done) return 0;
        dma_queue_pop_nowait(dq);
        (*popped)++;
    }
    return (*popped > seq) ? 1 : 0;
}

/* Build fp16 power-of-2 scale 2^e (e in [-14..15]) in low 16 bits of bias.lo */
static inline uint32_t fp16_pow2_bits(int32_t e) {
    return (uint32_t)(e + 15) << 10;
}

/* Fill 128-byte bias.lo scale vector ONCE per dot_block call (pure 64-bit scalar, zero HVX). */
static inline void fill_bias_scale_128(uint32_t * restrict b256, uint32_t scale_lo) {
    uint64_t * restrict d = (uint64_t *)b256;
    const uint64_t s64 = ((uint64_t)scale_lo << 32) | (uint64_t)scale_lo;
    #pragma unroll(4)
    for (uint32_t i = 0; i < 16u; ++i) d[i] = s64;
}

/* Copy 128-byte aligned blocks using inline 64-bit VLIW packets (prevents LLVM loop-idiom
 * from emitting slow PLT libc memcpy calls, and requires zero HVX on T0!). */
static inline void fill_bias_hi_1(uint32_t * restrict b0, const int32_t * restrict col_bias) {
    uint64_t v0, v1;
    const uint8_t *s = (const uint8_t *)col_bias;
    uint8_t *d0 = (uint8_t *)(b0 + 32u);
    asm volatile(
        "loop0(1f, #8)\n"
        "1:\n"
        "  { %0 = memd(%2+#0); %1 = memd(%2+#8) }\n"
        "  { memd(%3+#0) = %0; memd(%3+#8) = %1; %2 = add(%2, #16); %3 = add(%3, #16) } :endloop0\n"
        : "=&r"(v0), "=&r"(v1), "+r"(s), "+r"(d0) :: "lc0", "sa0", "memory"
    );
}

static inline void fill_bias_hi_2(uint32_t * restrict b0, uint32_t * restrict b1,
                                  const int32_t * restrict col_bias) {
    /* Two independent load pairs per iteration. Leave a packet between
     * the VTCM loads and first use, and update all pointers in store slots. */
    uint64_t v0, v1, v2, v3;
    const uint8_t *s = (const uint8_t *)col_bias;
    uint8_t *d0 = (uint8_t *)(b0 + 32u);
    uint8_t *d1 = (uint8_t *)(b1 + 32u);
    asm volatile(
        "loop0(1f, #4)\n"
        "1:\n"
        "  { %0 = memd(%4+#0); %1 = memd(%4+#8) }\n"
        "  { %2 = memd(%4+#16); %3 = memd(%4+#24) }\n"
        "  { memd(%5+#0) = %0; memd(%5+#8) = %1; %4 = add(%4, #32) }\n"
        "  { memd(%6+#0) = %0; memd(%6+#8) = %1 }\n"
        "  { memd(%5+#16) = %2; memd(%5+#24) = %3; %5 = add(%5, #32) }\n"
        "  { memd(%6+#16) = %2; memd(%6+#24) = %3; %6 = add(%6, #32) } :endloop0\n"
        : "=&r"(v0), "=&r"(v1), "=&r"(v2), "=&r"(v3), "+r"(s), "+r"(d0), "+r"(d1)
        :: "lc0", "sa0", "memory"
    );
}

static inline void fill_bias_hi_3(uint32_t * restrict b0, uint32_t * restrict b1,
                                  uint32_t * restrict b2, const int32_t * restrict col_bias) {
    uint64_t v0, v1;
    const uint8_t *s = (const uint8_t *)col_bias;
    uint8_t *d0 = (uint8_t *)(b0 + 32u);
    uint8_t *d1 = (uint8_t *)(b1 + 32u);
    uint8_t *d2 = (uint8_t *)(b2 + 32u);
    asm volatile(
        "loop0(1f, #8)\n"
        "1:\n"
        "  { %0 = memd(%2+#0); %1 = memd(%2+#8); %2 = add(%2, #16) }\n"
        "  { memd(%3+#0) = %0; memd(%3+#8) = %1; %3 = add(%3, #16) }\n"
        "  { memd(%4+#0) = %0; memd(%4+#8) = %1; %4 = add(%4, #16) }\n"
        "  { memd(%5+#0) = %0; memd(%5+#8) = %1; %5 = add(%5, #16) } :endloop0\n"
        : "=&r"(v0), "=&r"(v1), "+r"(s), "+r"(d0), "+r"(d1), "+r"(d2) :: "lc0", "sa0", "memory"
    );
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

    fill_bias_scale_128(b0, fp16_pow2_bits(9));  /* scale = 512.0 -> >> 0  */
    fill_bias_scale_128(b1, fp16_pow2_bits(1));  /* scale = 2.0   -> >> 8  */
    fill_bias_scale_128(b2, fp16_pow2_bits(-7)); /* scale = 1/128 -> >> 16 */

    for (uint32_t c = 0; c < C32; ++c) {
        const int32_t *col_bias = bias_i32_cols + (size_t)c * 32u;
        fill_bias_hi_3(b0, b1, b2, col_bias);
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

/* One-time pure-scalar init of 2x256 B zero bias tables for X_NONNEG | 2PASS (zero HVX). */
static inline void init_zero_bias_2pass(uint32_t * restrict zero_bias2, uint32_t shift) {
    static const int32_t zero_hi[32] __attribute__((aligned(128))) = {0};
    uint32_t *b0 = zero_bias2;
    uint32_t *b1 = zero_bias2 + 64u;
    fill_bias_scale_128(b0, fp16_pow2_bits(9 - (int32_t)shift));
    fill_bias_scale_128(b1, fp16_pow2_bits(1 - (int32_t)shift));
    fill_bias_hi_2(b0, b1, zero_hi);
    asm volatile("syncht" ::: "memory");
}

/* One-time pure-scalar init of 3x256 B zero bias tables for X_NONNEG (zero HVX). */
static inline void init_zero_bias_3pass(uint32_t * restrict zero_bias3) {
    static const int32_t zero_hi[32] __attribute__((aligned(128))) = {0};
    uint32_t *b0 = zero_bias3;
    uint32_t *b1 = zero_bias3 + 64u;
    uint32_t *b2 = zero_bias3 + 128u;
    fill_bias_scale_128(b0, fp16_pow2_bits(9));
    fill_bias_scale_128(b1, fp16_pow2_bits(1));
    fill_bias_scale_128(b2, fp16_pow2_bits(-7));
    fill_bias_hi_3(b0, b1, b2, zero_hi);
    asm volatile("syncht" ::: "memory");
}

/* Pure-scalar batched fallback builder for prebuilt per-column bias tables (zero HVX).
 * Pipelines 4x memd loads before storing across all columns and issues ONE syncht at end
 * (vs 16 serialized fill_bias_hi_3 + syncht stalls inside the HMX column loop). */
static inline void build_bias_strip_scalar(uint32_t * restrict dst_bias,
                                           const uint8_t * restrict wt_recs,
                                           uint32_t cols, uint32_t rec_b, uint32_t bias_off,
                                           int two_pass, uint32_t shift) {
    if (two_pass) {
        const uint32_t sc0 = fp16_pow2_bits(9 - (int32_t)shift);
        const uint32_t sc1 = fp16_pow2_bits(1 - (int32_t)shift);
        const uint64_t s0  = ((uint64_t)sc0 << 32) | (uint64_t)sc0;
        const uint64_t s1  = ((uint64_t)sc1 << 32) | (uint64_t)sc1;
        for (uint32_t c = 0; c < cols; ++c) {
            const uint64_t * restrict src = (const uint64_t *)(wt_recs + (size_t)c * rec_b + bias_off);
            uint64_t * restrict b0 = (uint64_t *)(dst_bias + (size_t)c * 128u);
            uint64_t * restrict b1 = b0 + 32u;
            #pragma unroll(4)
            for (uint32_t i = 0; i < 16u; ++i) { b0[i] = s0; b1[i] = s1; }
            for (uint32_t i = 0; i < 16u; i += 4u) {
                uint64_t v0 = src[i + 0u], v1 = src[i + 1u], v2 = src[i + 2u], v3 = src[i + 3u];
                b0[16u + i + 0u] = v0; b0[16u + i + 1u] = v1; b0[16u + i + 2u] = v2; b0[16u + i + 3u] = v3;
                b1[16u + i + 0u] = v0; b1[16u + i + 1u] = v1; b1[16u + i + 2u] = v2; b1[16u + i + 3u] = v3;
            }
        }
    } else {
        const uint32_t sc0 = fp16_pow2_bits(9);
        const uint32_t sc1 = fp16_pow2_bits(1);
        const uint32_t sc2 = fp16_pow2_bits(-7);
        const uint64_t s0  = ((uint64_t)sc0 << 32) | (uint64_t)sc0;
        const uint64_t s1  = ((uint64_t)sc1 << 32) | (uint64_t)sc1;
        const uint64_t s2  = ((uint64_t)sc2 << 32) | (uint64_t)sc2;
        for (uint32_t c = 0; c < cols; ++c) {
            const uint64_t * restrict src = (const uint64_t *)(wt_recs + (size_t)c * rec_b + bias_off);
            uint64_t * restrict b0 = (uint64_t *)(dst_bias + (size_t)c * 192u);
            uint64_t * restrict b1 = b0 + 32u;
            uint64_t * restrict b2 = b1 + 32u;
            #pragma unroll(4)
            for (uint32_t i = 0; i < 16u; ++i) { b0[i] = s0; b1[i] = s1; b2[i] = s2; }
            for (uint32_t i = 0; i < 16u; i += 4u) {
                uint64_t v0 = src[i + 0u], v1 = src[i + 1u], v2 = src[i + 2u], v3 = src[i + 3u];
                b0[16u + i + 0u] = v0; b0[16u + i + 1u] = v1; b0[16u + i + 2u] = v2; b0[16u + i + 3u] = v3;
                b1[16u + i + 0u] = v0; b1[16u + i + 1u] = v1; b1[16u + i + 2u] = v2; b1[16u + i + 3u] = v3;
                b2[16u + i + 0u] = v0; b2[16u + i + 1u] = v1; b2[16u + i + 2u] = v2; b2[16u + i + 3u] = v3;
            }
        }
    }
    asm volatile("syncht" ::: "memory");
}

/* X_NONNEG 3-pass variant: b0/b1/b2 are hoisted loop-invariant zero-bias tables
 * initialized once before the step loop (zero fill_bias_hi_3, zero per-column syncht!). */
static void oxn_hmx_w8a8_dot_block_3pass_nonneg(uint8_t * restrict out0,
                                                uint8_t * restrict out1,
                                                uint8_t * restrict out2,
                                                const uint8_t * restrict act,
                                                const uint8_t * restrict wt_recs,
                                                size_t rec_bytes,
                                                const uint32_t * restrict zero_bias3,
                                                uint32_t R64, uint32_t C32, uint32_t nkt) {
    const uint32_t *b0 = zero_bias3;
    const uint32_t *b1 = zero_bias3 + 64u;
    const uint32_t *b2 = zero_bias3 + 128u;

    const size_t act_row_stride = (size_t)nkt * OXN_W8A8_ACT_BYTES;
    const uint32_t n_loops      = nkt / 32u;
    const uint32_t rem          = nkt % 32u;
    const uint32_t rem_act_rng  = rem * OXN_W8A8_ACT_BYTES - 1u;
    const uint32_t rem_wt_rng   = rem * OXN_W8A8_WT_BYTES - 1u;

    for (uint32_t c = 0; c < C32; ++c) {
        const int8_t  *col_base = (const int8_t *)(wt_recs + (size_t)c * rec_bytes);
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

/* Record-strided 3-pass prebias variant (modelled on moe_w4a8_dot_block_2pass_prebias):
 * reads distinct 256B-aligned per-column bias triples directly (zero fill_bias, zero syncht!). */
static void oxn_hmx_w8a8_dot_block_3pass_rec_prebias(uint8_t * restrict out0,
                                                     uint8_t * restrict out1,
                                                     uint8_t * restrict out2,
                                                     const uint8_t * restrict act,
                                                     const uint8_t * restrict wt_recs,
                                                     size_t rec_bytes,
                                                     const uint32_t * restrict bias_tbl,
                                                     uint32_t R64, uint32_t C32, uint32_t nkt) {
    const size_t act_row_stride = (size_t)nkt * OXN_W8A8_ACT_BYTES;
    const uint32_t n_loops      = nkt / 32u;
    const uint32_t rem          = nkt % 32u;
    const uint32_t rem_act_rng  = rem * OXN_W8A8_ACT_BYTES - 1u;
    const uint32_t rem_wt_rng   = rem * OXN_W8A8_WT_BYTES - 1u;

    for (uint32_t c = 0; c < C32; ++c) {
        const uint32_t *b0      = bias_tbl + (size_t)c * 192u;
        const uint32_t *b1      = b0 + 64u;
        const uint32_t *b2      = b1 + 64u;
        const int8_t  *col_base = (const int8_t *)(wt_recs + (size_t)c * rec_bytes);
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

    fill_bias_scale_128(b0, sc0);
    fill_bias_scale_128(b1, sc1);

    for (uint32_t c = 0; c < C32; ++c) {
        const int32_t *col_bias = bias_i32_cols + (size_t)c * 32u;
        fill_bias_hi_2(b0, b1, col_bias);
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

/* Record-strided 2-pass prebias variant (modelled on moe_w4a8_dot_block_2pass_prebias):
 * reads distinct 256B-aligned per-column bias pairs directly (zero fill_bias, zero syncht!). */
static void oxn_hmx_w8a8_dot_block_2pass_rec_prebias(uint8_t * restrict out0,
                                                     uint8_t * restrict out1,
                                                     const uint8_t * restrict act,
                                                     const uint8_t * restrict wt_recs,
                                                     size_t rec_bytes,
                                                     const uint32_t * restrict bias_tbl,
                                                     uint32_t R64, uint32_t C32, uint32_t nkt) {
    const size_t act_row_stride = (size_t)nkt * OXN_W8A8_ACT_BYTES;
    const uint32_t n_loops      = nkt / 32u;
    const uint32_t rem          = nkt % 32u;
    const uint32_t rem_act_rng  = rem * OXN_W8A8_ACT_BYTES - 1u;
    const uint32_t rem_wt_rng   = rem * OXN_W8A8_WT_BYTES - 1u;

    for (uint32_t c = 0; c < C32; ++c) {
        const uint32_t *b0      = bias_tbl + (size_t)c * 128u;
        const uint32_t *b1      = b0 + 64u;
        const int8_t  *col_base = (const int8_t *)(wt_recs + (size_t)c * rec_bytes);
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

/* X_NONNEG 2-pass variant: b0/b1 are hoisted loop-invariant zero-bias tables
 * initialized once before Phase B (zero fill_bias, zero per-column syncht!). */
static void oxn_hmx_w8a8_dot_block_2pass_nonneg(uint8_t * restrict out0,
                                                uint8_t * restrict out1,
                                                const uint8_t * restrict act,
                                                const uint8_t * restrict wt_recs,
                                                size_t rec_bytes,
                                                const uint32_t * restrict zero_bias2,
                                                uint32_t R64, uint32_t C32, uint32_t nkt) {
    const uint32_t *b0 = zero_bias2;
    const uint32_t *b1 = zero_bias2 + 64u;

    const size_t act_row_stride = (size_t)nkt * OXN_W8A8_ACT_BYTES;
    const uint32_t n_loops      = nkt / 32u;
    const uint32_t rem          = nkt % 32u;
    const uint32_t rem_act_rng  = rem * OXN_W8A8_ACT_BYTES - 1u;
    const uint32_t rem_wt_rng   = rem * OXN_W8A8_WT_BYTES - 1u;

    for (uint32_t c = 0; c < C32; ++c) {
        const int8_t  *col_base = (const int8_t *)(wt_recs + (size_t)c * rec_bytes);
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
 * 3. Diagnostic after.uh:2x1 readout (32 rows x 32 cols)
 * On v73 with shift zero and positive A[m,n] = 32*(m+1)+n, the 64-row
 * probe yielded out[64*g+2*n+i] = A[r+1,n] + (A[r,n] >> 8), r=4*g+2*i
 * for i=0,1. Adjacent rows interact. Keep the two byte drains for W8A8.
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

    fill_bias_scale_128(b0, sc0);

    for (uint32_t c = 0; c < C32; ++c) {
        fill_bias_hi_1(b0, bias_i32_cols + (size_t)c * 32u);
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
 * 4. HVX combine 2-pass / 3-pass -> qf32 accumulator [64][32] / fused FP16
 *
 * Wave 11B vectorized unpack + branchless qf32 accumulator:
 *   - 2-pass unpack uses 4 HVX ops (vshuff(-1) + vdeal(-2) + 2x vunpack_Vh)
 *     instead of 20 shift/mask ops!
 *   - 3-pass unpack interleaves low halfwords with sign-extended high bytes.
 *   - Internal VTCM accumulator stores native qf32 (24-bit mantissa, IEEE-754 range),
 *     eliminating 4x qf32->sf conversions on every intermediate K-block AND 4x sf->qf32
 *     conversions on the final FP16 store!
 *   - All 4 mode combinations (acc vs fp16, first_kblk vs accum) are split outside the
 *     loop so every inner loop is 100% branchless for full VLIW/HVX dual-issue!
 * ========================================================================= */
static inline void hvx_w8a8_unpack_2pass_4rows(HVX_Vector v0, HVX_Vector v1,
                                               HVX_Vector *i0, HVX_Vector *i1,
                                               HVX_Vector *i2, HVX_Vector *i3) {
    const HVX_VectorPair p01 = Q6_W_vshuff_VVR(v1, v0, -1);
    const HVX_VectorPair d1  = Q6_W_vdeal_VVR(Q6_V_hi_W(p01), Q6_V_lo_W(p01), -2);
    const HVX_VectorPair d2  = Q6_W_vdeal_VVR(Q6_V_hi_W(d1),  Q6_V_lo_W(d1),  -2);
    const HVX_VectorPair w01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(d2));
    const HVX_VectorPair w23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(d2));
    *i0 = Q6_V_lo_W(w01);
    *i1 = Q6_V_hi_W(w01);
    *i2 = Q6_V_lo_W(w23);
    *i3 = Q6_V_hi_W(w23);
}

#include "oxn_unpack24.h"

static const uint32_t w8a8_word_offsets[32] __attribute__((aligned(128))) = {
    0x00000000, 0x04040404, 0x08080808, 0x0c0c0c0c, 0x10101010, 0x14141414, 0x18181818, 0x1c1c1c1c,
    0x20202020, 0x24242424, 0x28282828, 0x2c2c2c2c, 0x30303030, 0x34343434, 0x38383838, 0x3c3c3c3c,
    0x40404040, 0x44444444, 0x48484848, 0x4c4c4c4c, 0x50505050, 0x54545454, 0x58585858, 0x5c5c5c5c,
    0x60606060, 0x64646464, 0x68686868, 0x6c6c6c6c, 0x70707070, 0x74747474, 0x78787878, 0x7c7c7c7c,
};

/* Broadcast the four row scales from one aligned HVX load. Scalar memw
 * from VTCM serializes the combine loop on v73. Keep the same sf rounding
 * boundary between scale multiplication and dot scaling. */
static inline HVX_Vector w8a8_scaled_dot(HVX_Vector dot, HVX_Vector sw,
                                         HVX_Vector scales, HVX_Vector ctl) {
    const HVX_Vector sa = Q6_V_vdelta_VV(scales, ctl);
    const HVX_Vector scale = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(sa, sw));
    return Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(dot), scale);
}

static inline void w8a8_scale_quad(HVX_Vector i0, HVX_Vector i1, HVX_Vector i2, HVX_Vector i3,
                                    HVX_Vector sw, const float *as, uint32_t m,
                                    HVX_Vector *r0, HVX_Vector *r1, HVX_Vector *r2, HVX_Vector *r3) {
    const HVX_Vector scales = hvx_vmem(as + (m & ~31u));
    const HVX_Vector ctl = Q6_V_vxor_VV(hvx_vmem(w8a8_word_offsets), Q6_Vb_vsplat_R((m & 31u) * 4u));
    *r0 = w8a8_scaled_dot(i0, sw, scales, ctl);
    *r1 = w8a8_scaled_dot(i1, sw, scales, Q6_V_vxor_VV(ctl, Q6_Vb_vsplat_R(4)));
    *r2 = w8a8_scaled_dot(i2, sw, scales, Q6_V_vxor_VV(ctl, Q6_Vb_vsplat_R(8)));
    *r3 = w8a8_scaled_dot(i3, sw, scales, Q6_V_vxor_VV(ctl, Q6_Vb_vsplat_R(12)));
}

static inline HVX_Vector hvx_scale_i32_to_qf32(HVX_Vector v_i32, HVX_Vector v_sw, float s_a) {
    const HVX_Vector v_s = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_vec_splat_f32(s_a), v_sw));
    return Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_i32), v_s);
}

#define W8A8_SCALE_4ROWS_QF32(I0, I1, I2, I3, VSW, AS, M, R0, R1, R2, R3) do { \
    (R0) = hvx_scale_i32_to_qf32((I0), (VSW), (AS)[(M) + 0u]); \
    (R1) = hvx_scale_i32_to_qf32((I1), (VSW), (AS)[(M) + 1u]); \
    (R2) = hvx_scale_i32_to_qf32((I2), (VSW), (AS)[(M) + 2u]); \
    (R3) = hvx_scale_i32_to_qf32((I3), (VSW), (AS)[(M) + 3u]); \
} while (0)

static inline void hvx_w8a8_3pass_group_vdelta_qf32(
        HVX_Vector p0, HVX_Vector p1, HVX_Vector p2,
        HVX_Vector v_sw, HVX_Vector as_v,
        HVX_Vector ctl0, HVX_Vector ctl1, HVX_Vector ctl2, HVX_Vector ctl3,
        HVX_Vector vzero, HVX_Vector vneg1,
        HVX_Vector *r0, HVX_Vector *r1, HVX_Vector *r2, HVX_Vector *r3) {
    const HVX_Vector sgn = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VbVb(vzero, p2), vneg1, vzero);
    const HVX_Vector h02 = Q6_Vb_vshuffe_VbVb(sgn, p2);
    const HVX_Vector h13 = Q6_Vb_vshuffo_VbVb(sgn, p2);
    const HVX_Vector d02 = Q6_Vb_vshuffe_VbVb(p1, p0);
    const HVX_Vector d13 = Q6_Vb_vshuffo_VbVb(p1, p0);
    *r0 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vh_vshuffe_VhVh(h02, d02)), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_vdelta_VV(as_v, ctl0), v_sw)));
    *r1 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vh_vshuffe_VhVh(h13, d13)), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_vdelta_VV(as_v, ctl1), v_sw)));
    *r2 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vh_vshuffo_VhVh(h02, d02)), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_vdelta_VV(as_v, ctl2), v_sw)));
    *r3 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vh_vshuffo_VhVh(h13, d13)), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_vdelta_VV(as_v, ctl3), v_sw)));
}

/* All 3-pass writers/readers (combine_3pass_out, combine_3pass_batch_out,
 * combine_3pass_relu2, combine_batch_relu2 !two_pass) use pure [r0, r1, r2, r3]
 * order via zero-shift vshuffe/vshuffo + vcmp.gt/vmux (zero W_vshuff/W_vdeal!). */
static inline void hvx_w8a8_3pass_acc_half_vdelta(
        HVX_Vector * restrict acc,
        const HVX_Vector * restrict p0,
        const HVX_Vector * restrict p1,
        const HVX_Vector * restrict p2,
        HVX_Vector v_sw, HVX_Vector as_v,
        HVX_Vector w_off, HVX_Vector v4, HVX_Vector v8,
        HVX_Vector vzero, HVX_Vector vneg1,
        uint32_t g_base, int first_kblk) {
    if (first_kblk) {
        #pragma clang loop unroll(disable)
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t g = g_base + i;
            const uint32_t m = g * 4u;
            const HVX_Vector ctl0 = Q6_V_vxor_VV(w_off, Q6_Vb_vsplat_R(i * 16u));
            const HVX_Vector ctl1 = Q6_V_vxor_VV(ctl0, v4);
            const HVX_Vector ctl2 = Q6_V_vxor_VV(ctl0, v8);
            const HVX_Vector ctl3 = Q6_V_vxor_VV(ctl1, v8);
            HVX_Vector r0, r1, r2, r3;
            hvx_w8a8_3pass_group_vdelta_qf32(p0[g], p1[g], p2[g], v_sw, as_v,
                                             ctl0, ctl1, ctl2, ctl3, vzero, vneg1,
                                             &r0, &r1, &r2, &r3);
            acc[m + 0u] = r0; acc[m + 1u] = r1; acc[m + 2u] = r2; acc[m + 3u] = r3;
        }
    } else {
        #pragma clang loop unroll(disable)
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t g = g_base + i;
            const uint32_t m = g * 4u;
            const HVX_Vector ctl0 = Q6_V_vxor_VV(w_off, Q6_Vb_vsplat_R(i * 16u));
            const HVX_Vector ctl1 = Q6_V_vxor_VV(ctl0, v4);
            const HVX_Vector ctl2 = Q6_V_vxor_VV(ctl0, v8);
            const HVX_Vector ctl3 = Q6_V_vxor_VV(ctl1, v8);
            HVX_Vector r0, r1, r2, r3;
            hvx_w8a8_3pass_group_vdelta_qf32(p0[g], p1[g], p2[g], v_sw, as_v,
                                             ctl0, ctl1, ctl2, ctl3, vzero, vneg1,
                                             &r0, &r1, &r2, &r3);
            acc[m + 0u] = Q6_Vqf32_vadd_Vqf32Vqf32(r0, acc[m + 0u]);
            acc[m + 1u] = Q6_Vqf32_vadd_Vqf32Vqf32(r1, acc[m + 1u]);
            acc[m + 2u] = Q6_Vqf32_vadd_Vqf32Vqf32(r2, acc[m + 2u]);
            acc[m + 3u] = Q6_Vqf32_vadd_Vqf32Vqf32(r3, acc[m + 3u]);
        }
    }
}

static inline void hvx_w8a8_3pass_fp16_half_vdelta(
        HVX_Vector * restrict d,
        const HVX_Vector * restrict acc,
        const HVX_Vector * restrict p0,
        const HVX_Vector * restrict p1,
        const HVX_Vector * restrict p2,
        HVX_Vector v_sw, HVX_Vector as_v,
        HVX_Vector w_off, HVX_Vector v4, HVX_Vector v8,
        HVX_Vector vzero, HVX_Vector vneg1,
        uint32_t g_base, int first_kblk) {
    if (first_kblk) {
        #pragma clang loop unroll(disable)
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t g = g_base + i;
            const HVX_Vector ctl0 = Q6_V_vxor_VV(w_off, Q6_Vb_vsplat_R(i * 16u));
            const HVX_Vector ctl1 = Q6_V_vxor_VV(ctl0, v4);
            const HVX_Vector ctl2 = Q6_V_vxor_VV(ctl0, v8);
            const HVX_Vector ctl3 = Q6_V_vxor_VV(ctl1, v8);
            HVX_Vector r0, r1, r2, r3;
            hvx_w8a8_3pass_group_vdelta_qf32(p0[g], p1[g], p2[g], v_sw, as_v,
                                             ctl0, ctl1, ctl2, ctl3, vzero, vneg1,
                                             &r0, &r1, &r2, &r3);
            d[2u * i + 0u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(r1, r0));
            d[2u * i + 1u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(r3, r2));
        }
    } else {
        #pragma clang loop unroll(disable)
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t g = g_base + i;
            const uint32_t m = g * 4u;
            const HVX_Vector ctl0 = Q6_V_vxor_VV(w_off, Q6_Vb_vsplat_R(i * 16u));
            const HVX_Vector ctl1 = Q6_V_vxor_VV(ctl0, v4);
            const HVX_Vector ctl2 = Q6_V_vxor_VV(ctl0, v8);
            const HVX_Vector ctl3 = Q6_V_vxor_VV(ctl1, v8);
            HVX_Vector r0, r1, r2, r3;
            hvx_w8a8_3pass_group_vdelta_qf32(p0[g], p1[g], p2[g], v_sw, as_v,
                                             ctl0, ctl1, ctl2, ctl3, vzero, vneg1,
                                             &r0, &r1, &r2, &r3);
            r0 = Q6_Vqf32_vadd_Vqf32Vqf32(r0, acc[m + 0u]);
            r1 = Q6_Vqf32_vadd_Vqf32Vqf32(r1, acc[m + 1u]);
            r2 = Q6_Vqf32_vadd_Vqf32Vqf32(r2, acc[m + 2u]);
            r3 = Q6_Vqf32_vadd_Vqf32Vqf32(r3, acc[m + 3u]);
            d[2u * i + 0u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(r1, r0));
            d[2u * i + 1u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(r3, r2));
        }
    }
}

static __attribute__((noinline)) void oxn_hvx_w8a8_combine_3pass_out(
        float * restrict acc_qf32,
        uint16_t * restrict dst0_fp16,
        uint16_t * restrict dst1_fp16,
        const uint8_t * restrict out0,
        const uint8_t * restrict out1,
        const uint8_t * restrict out2,
        const float * restrict act_scales_64,
        const float * restrict wt_scales_32,
        int first_kblk) {
    const HVX_Vector v_sw  = hvx_vmem(wt_scales_32);
    const HVX_Vector w_off = hvx_vmem(w8a8_word_offsets);
    const HVX_Vector v4    = Q6_Vb_vsplat_R(4);
    const HVX_Vector v8    = Q6_Vb_vsplat_R(8);
    const HVX_Vector vzero = Q6_V_vzero();
    const HVX_Vector vneg1 = Q6_Vb_vsplat_R(-1);
    const HVX_Vector as_lo = hvx_vmem(act_scales_64);
    const HVX_Vector *p0   = (const HVX_Vector *)out0;
    const HVX_Vector *p1   = (const HVX_Vector *)out1;
    const HVX_Vector *p2   = (const HVX_Vector *)out2;
    HVX_Vector *acc        = (HVX_Vector *)acc_qf32;

    if (!dst0_fp16) {
        const HVX_Vector as_hi = hvx_vmem(act_scales_64 + 32);
        hvx_w8a8_3pass_acc_half_vdelta(acc, p0, p1, p2, v_sw, as_lo, w_off, v4, v8, vzero, vneg1, 0u, first_kblk);
        hvx_w8a8_3pass_acc_half_vdelta(acc, p0, p1, p2, v_sw, as_hi, w_off, v4, v8, vzero, vneg1, 8u, first_kblk);
        return;
    }

    HVX_Vector *d0 = (HVX_Vector *)dst0_fp16;
    HVX_Vector *d1 = (HVX_Vector *)dst1_fp16;
    hvx_w8a8_3pass_fp16_half_vdelta(d0, acc, p0, p1, p2, v_sw, as_lo, w_off, v4, v8, vzero, vneg1, 0u, first_kblk);
    if (d1) {
        const HVX_Vector as_hi = hvx_vmem(act_scales_64 + 32);
        hvx_w8a8_3pass_fp16_half_vdelta(d1, acc, p0, p1, p2, v_sw, as_hi, w_off, v4, v8, vzero, vneg1, 8u, first_kblk);
    }
}

void oxn_hvx_w8a8_combine_3pass_f32(float * restrict acc_f32,
                                    const uint8_t * restrict out0,
                                    const uint8_t * restrict out1,
                                    const uint8_t * restrict out2,
                                    const float * restrict act_scales_64,
                                    const float * restrict wt_scales_32,
                                    int first_kblk) {
    const HVX_Vector v_sw = hvx_vmem(wt_scales_32);
    const HVX_Vector *p0  = (const HVX_Vector *)out0;
    const HVX_Vector *p1  = (const HVX_Vector *)out1;
    const HVX_Vector *p2  = (const HVX_Vector *)out2;
    HVX_Vector *acc       = (HVX_Vector *)acc_f32;
    for (uint32_t g = 0; g < 16u; ++g) {
        HVX_Vector i0, i1, i2, i3, r0, r1, r2, r3;
        const uint32_t m = g * 4u;
        hvx_w8a8_unpack_3pass_4rows(p0[g], p1[g], p2[g], &i0, &i1, &i2, &i3);
        W8A8_SCALE_4ROWS_QF32(i0, i1, i2, i3, v_sw, act_scales_64, m, r0, r1, r2, r3);
        if (!first_kblk) {
            r0 = Q6_Vqf32_vadd_Vqf32Vsf(r0, acc[m + 0u]);
            r1 = Q6_Vqf32_vadd_Vqf32Vsf(r1, acc[m + 1u]);
            r2 = Q6_Vqf32_vadd_Vqf32Vsf(r2, acc[m + 2u]);
            r3 = Q6_Vqf32_vadd_Vqf32Vsf(r3, acc[m + 3u]);
        }
        acc[m + 0u] = Q6_Vsf_equals_Vqf32(r0);
        acc[m + 1u] = Q6_Vsf_equals_Vqf32(r1);
        acc[m + 2u] = Q6_Vsf_equals_Vqf32(r2);
        acc[m + 3u] = Q6_Vsf_equals_Vqf32(r3);
    }
}

/* =========================================================================
 * 5. HVX combine 2-pass (out0, out1) shifted by `shift` -> qf32 acc / fused FP16
 *
 * Wave 11B 64-wide Vhf + Wqf32_vmpy_VhfVhf fast path:
 *   - 2-op unpack: vshuff(-1) + vdeal(-2) produces d1.lo = [r0,r2] and d1.hi = [r1,r3] (64 int16 each!)
 *   - 2-op int16->FP16: Q6_Vhf_equals_Vh (128 int16s in 2 ops; exact range [-32768,32767] < 65504!)
 *   - 64-wide row scale * int16 in qf16, then Q6_Wqf32_vmpy_VhfVhf(..., v_sw_dup_hf) directly
 *     into 4 qf32 row vectors (r0, r1, r2, r3) in 2 ops -> 12 HVX ALU ops/g instead of 29!
 * ========================================================================= */
/* Keep row scales in HVX. After the two deals, word g holds rows
 * 4g and 4g+2, word g+16 holds 4g+1 and 4g+3. vdelta broadcasts a
 * whole word by XORing its byte offset with each destination word offset. */
static inline HVX_Vector hvx_w8a8_prep_act_scales_hf(const float *scales) {
    const HVX_Vector z = Q6_V_vzero();
    const HVX_Vector lo = Q6_Vqf32_vadd_VsfVsf(hvx_vmem(scales), z);
    const HVX_Vector hi = Q6_Vqf32_vadd_VsfVsf(hvx_vmem(scales + 32), z);
    return Q6_Vh_vdeal_Vh(Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(hi, lo))));
}

static inline void hvx_w8a8_2pass_4rows_qf32(HVX_Vector v0, HVX_Vector v1,
                                             HVX_Vector v_sw_dup_hf,
                                             HVX_Vector as_hf, uint32_t m,
                                             HVX_Vector *r0, HVX_Vector *r1,
                                             HVX_Vector *r2, HVX_Vector *r3) {
    const HVX_Vector vh02    = Q6_Vhf_equals_Vh(Q6_Vb_vshuffe_VbVb(v1, v0));
    const HVX_Vector vh13    = Q6_Vhf_equals_Vh(Q6_Vb_vshuffo_VbVb(v1, v0));
    const HVX_Vector ctl = Q6_V_vxor_VV(hvx_vmem(w8a8_word_offsets), Q6_Vb_vsplat_R(m));
    const HVX_Vector pa02 = Q6_V_vdelta_VV(as_hf, ctl);
    const HVX_Vector pa13 = Q6_V_vdelta_VV(as_hf, Q6_V_vxor_VV(ctl, Q6_Vb_vsplat_R(64)));
    const HVX_Vector vs02    = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vh02, pa02));
    const HVX_Vector vs13    = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vh13, pa13));
    const HVX_VectorPair q02 = Q6_Wqf32_vmpy_VhfVhf(vs02, v_sw_dup_hf);
    const HVX_VectorPair q13 = Q6_Wqf32_vmpy_VhfVhf(vs13, v_sw_dup_hf);
    *r0 = Q6_V_lo_W(q02);
    *r1 = Q6_V_lo_W(q13);
    *r2 = Q6_V_hi_W(q02);
    *r3 = Q6_V_hi_W(q13);
}

static __attribute__((noinline)) void oxn_hvx_w8a8_combine_2pass_out(
        float * restrict acc_qf32,
        uint16_t * restrict dst0_fp16,
        uint16_t * restrict dst1_fp16,
        const uint8_t * restrict out0,
        const uint8_t * restrict out1,
        const float * restrict act_scales_64,
        const float * restrict wt_scales_32,
        uint32_t shift,
        int first_kblk) {
    /* Keep the pointer ABI across Gate/Up calls. Promoting the two loads
     * to vector arguments forces the caller to spill both across Gate. */
    asm("" : "+r"(act_scales_64));
    const float pow2_s       = (float)(1u << shift);
    const HVX_Vector v_sw_qf = Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(wt_scales_32), hvx_vec_splat_f32(pow2_s));
    const HVX_Vector v_sw_hf = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(v_sw_qf, v_sw_qf));
    const HVX_Vector as_hf = hvx_w8a8_prep_act_scales_hf(act_scales_64);

    const HVX_Vector *p0 = (const HVX_Vector *)out0;
    const HVX_Vector *p1 = (const HVX_Vector *)out1;
    HVX_Vector *acc      = (HVX_Vector *)acc_qf32;

    if (!dst0_fp16) {
        if (first_kblk) {
            #pragma clang loop unroll_count(2)
            for (uint32_t g = 0; g < 16u; ++g) {
                HVX_Vector r0, r1, r2, r3;
                const uint32_t m = g * 4u;
                hvx_w8a8_2pass_4rows_qf32(p0[g], p1[g], v_sw_hf, as_hf, m, &r0, &r1, &r2, &r3);
                acc[m + 0u] = r0;
                acc[m + 1u] = r1;
                acc[m + 2u] = r2;
                acc[m + 3u] = r3;
            }
        } else {
            #pragma clang loop unroll_count(2)
            for (uint32_t g = 0; g < 16u; ++g) {
                HVX_Vector r0, r1, r2, r3;
                const uint32_t m = g * 4u;
                hvx_w8a8_2pass_4rows_qf32(p0[g], p1[g], v_sw_hf, as_hf, m, &r0, &r1, &r2, &r3);
                acc[m + 0u] = Q6_Vqf32_vadd_Vqf32Vqf32(r0, acc[m + 0u]);
                acc[m + 1u] = Q6_Vqf32_vadd_Vqf32Vqf32(r1, acc[m + 1u]);
                acc[m + 2u] = Q6_Vqf32_vadd_Vqf32Vqf32(r2, acc[m + 2u]);
                acc[m + 3u] = Q6_Vqf32_vadd_Vqf32Vqf32(r3, acc[m + 3u]);
            }
        }
        return;
    }

    HVX_Vector *d0 = (HVX_Vector *)dst0_fp16;
    HVX_Vector *d1 = (HVX_Vector *)dst1_fp16;
    if (first_kblk) {
        #pragma clang loop unroll_count(2)
        for (uint32_t g = 0; g < 8u; ++g) {
            HVX_Vector r0, r1, r2, r3;
            hvx_w8a8_2pass_4rows_qf32(p0[g], p1[g], v_sw_hf, as_hf, g * 4u, &r0, &r1, &r2, &r3);
            d0[2u * g + 0u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(r1, r0));
            d0[2u * g + 1u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(r3, r2));
        }
        if (d1) {
            #pragma clang loop unroll_count(2)
            for (uint32_t g = 8u; g < 16u; ++g) {
                HVX_Vector r0, r1, r2, r3;
                const uint32_t g2 = g - 8u;
                hvx_w8a8_2pass_4rows_qf32(p0[g], p1[g], v_sw_hf, as_hf, g * 4u, &r0, &r1, &r2, &r3);
                d1[2u * g2 + 0u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(r1, r0));
                d1[2u * g2 + 1u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(r3, r2));
            }
        }
    } else {
        #pragma clang loop unroll_count(2)
        for (uint32_t g = 0; g < 8u; ++g) {
            HVX_Vector r0, r1, r2, r3;
            const uint32_t m = g * 4u;
            hvx_w8a8_2pass_4rows_qf32(p0[g], p1[g], v_sw_hf, as_hf, m, &r0, &r1, &r2, &r3);
            r0 = Q6_Vqf32_vadd_Vqf32Vqf32(r0, acc[m + 0u]);
            r1 = Q6_Vqf32_vadd_Vqf32Vqf32(r1, acc[m + 1u]);
            r2 = Q6_Vqf32_vadd_Vqf32Vqf32(r2, acc[m + 2u]);
            r3 = Q6_Vqf32_vadd_Vqf32Vqf32(r3, acc[m + 3u]);
            d0[2u * g + 0u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(r1, r0));
            d0[2u * g + 1u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(r3, r2));
        }
        if (d1) {
            #pragma clang loop unroll_count(2)
            for (uint32_t g = 8u; g < 16u; ++g) {
                HVX_Vector r0, r1, r2, r3;
                const uint32_t m  = g * 4u;
                const uint32_t g2 = g - 8u;
                hvx_w8a8_2pass_4rows_qf32(p0[g], p1[g], v_sw_hf, as_hf, m, &r0, &r1, &r2, &r3);
                r0 = Q6_Vqf32_vadd_Vqf32Vqf32(r0, acc[m + 0u]);
                r1 = Q6_Vqf32_vadd_Vqf32Vqf32(r1, acc[m + 1u]);
                r2 = Q6_Vqf32_vadd_Vqf32Vqf32(r2, acc[m + 2u]);
                r3 = Q6_Vqf32_vadd_Vqf32Vqf32(r3, acc[m + 3u]);
                d1[2u * g2 + 0u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(r1, r0));
                d1[2u * g2 + 1u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(r3, r2));
            }
        }
    }
}

static __attribute__((noinline)) void oxn_hvx_w8a8_combine_2pass_batch_asm(
        HVX_Vector *acc,
        HVX_Vector *d0,
        HVX_Vector *d1,
        uint32_t g0,
        const uint8_t *p0_base,
        const uint8_t *p1_base,
        const HVX_Vector *as_hf_base,
        const HVX_Vector *ws_hf_base,
        uint32_t out_kb_stride,
        uint32_t as_hf_stride_b,
        uint32_t ws_hf_stride_b,
        uint32_t kb_cnt,
        int first_batch,
        HVX_Vector ctl02a, HVX_Vector ctl13a, HVX_Vector ctl02b, HVX_Vector ctl13b) {
    const uint32_t m0 = g0 * 4u;
    /* 16-packet / K_blk 2-stage software-pipelined HVX loop0 (writes straight to
     * acc/d0/d1 with zero av[8] stack buffer so the kb_cnt < 24 C path has 0 spills). */
    register const uint8_t *r_p0 asm("r1") = p0_base;
    register const uint8_t *r_p1 asm("r2") = p1_base;
    register const HVX_Vector *r_ap asm("r3") = as_hf_base;
    register const HVX_Vector *r_wp asm("r4") = ws_hf_base;
    register uint32_t r_okb asm("r5") = out_kb_stride;
    register uint32_t r_asb asm("r6") = as_hf_stride_b;
    register uint32_t r_wsb asm("r7") = ws_hf_stride_b;
    register uint32_t r_cnt asm("r8") = kb_cnt - 2u;
    register HVX_Vector r_a0 asm("v0") = first_batch ? Q6_V_vzero() : acc[m0 + 0u];
    register HVX_Vector r_a1 asm("v1") = first_batch ? Q6_V_vzero() : acc[m0 + 1u];
    register HVX_Vector r_a2 asm("v2") = first_batch ? Q6_V_vzero() : acc[m0 + 2u];
    register HVX_Vector r_a3 asm("v3") = first_batch ? Q6_V_vzero() : acc[m0 + 3u];
    register HVX_Vector r_a4 asm("v4") = first_batch ? Q6_V_vzero() : acc[m0 + 4u];
    register HVX_Vector r_a5 asm("v5") = first_batch ? Q6_V_vzero() : acc[m0 + 5u];
    register HVX_Vector r_a6 asm("v6") = first_batch ? Q6_V_vzero() : acc[m0 + 6u];
    register HVX_Vector r_a7 asm("v7") = first_batch ? Q6_V_vzero() : acc[m0 + 7u];
    register HVX_Vector r_c0 asm("v8")  = ctl02a;
    register HVX_Vector r_c1 asm("v9")  = ctl13a;
    register HVX_Vector r_c2 asm("v10") = ctl02b;
    register HVX_Vector r_c3 asm("v11") = ctl13b;
    asm volatile(
        "{ v19 = vmem(%[p0]+#0) }\n\t"
        "{ v20 = vmem(%[p1]+#0) }\n\t"
        "{ v21 = vmem(%[p0]+#1); %[p0] = add(%[p0],%[okb]) }\n\t"
        "{ v22 = vmem(%[p1]+#1); %[p1] = add(%[p1],%[okb]) }\n\t"
        "{ v14 = vmem(%[ap]+#0); %[ap] = add(%[ap],%[asb]) }\n\t"
        "{ v12 = vmem(%[wp]+#0); %[wp] = add(%[wp],%[wsb]) }\n\t"
        "{ v30.b = vshuffe(v20.b,v19.b); v23 = vdelta(v14,v8) }\n\t"
        "{ v20.b = vshuffo(v20.b,v19.b); v24 = vdelta(v14,v9) }\n\t"
        "{ v31.b = vshuffe(v22.b,v21.b); v25 = vdelta(v14,v10) }\n\t"
        "{ v22.b = vshuffo(v22.b,v21.b); v13 = vdelta(v14,v11) }\n\t"
        "{ v30.hf = v30.h; v19 = vmem(%[p0]+#0) }\n\t"
        "{ v20.hf = v20.h; v21 = vmem(%[p0]+#1); %[p0] = add(%[p0],%[okb]) }\n\t"
        "{ v31.hf = v31.h; v14 = vmem(%[ap]+#0); %[ap] = add(%[ap],%[asb]) }\n\t"
        "{ v22.hf = v22.h; p0 = cmp.eq(%[cnt],#0) }\n\t"
        "{ v15.qf16 = vmpy(v30.hf,v23.hf); v23 = vmem(%[p1]+#0) }\n\t"
        "{ v16.qf16 = vmpy(v20.hf,v24.hf); v24 = vmem(%[p1]+#1); %[p1] = add(%[p1],%[okb]) }\n\t"
        "{ v17.qf16 = vmpy(v31.hf,v25.hf); v30.b = vshuffe(v23.b,v19.b) }\n\t"
        "{ v18.qf16 = vmpy(v22.hf,v13.hf); v20.b = vshuffo(v23.b,v19.b) }\n\t"
        "{ v15.hf = v15.qf16; v31.b = vshuffe(v24.b,v21.b) }\n\t"
        "{ v16.hf = v16.qf16; v22.b = vshuffo(v24.b,v21.b) }\n\t"
        "{ v17.hf = v17.qf16; loop0(1f,%[cnt]) }\n\t"
        "{ v18.hf = v18.qf16; if (p0) jump:nt 2f }\n\t"
        ".p2align 4\n\t"
        "1:\n\t"
        "{ v30.hf = v30.h; v27:26.qf32 = vmpy(v15.hf,v12.hf); v23 = vdelta(v14,v8) }\n\t"
        "{ v20.hf = v20.h; v29:28.qf32 = vmpy(v16.hf,v12.hf); v24 = vdelta(v14,v9) }\n\t"
        "{ v31.hf = v31.h; v15.qf16 = vmpy(v30.hf,v23.hf); v25 = vdelta(v14,v10) }\n\t"
        "{ v22.hf = v22.h; v16.qf16 = vmpy(v20.hf,v24.hf); v13 = vdelta(v14,v11) }\n\t"
        "{ v0.qf32 = vadd(v26.qf32,v0.qf32); v19 = vmem(%[p0]+#0) }\n\t"
        "{ v2.qf32 = vadd(v27.qf32,v2.qf32); v21 = vmem(%[p0]+#1) }\n\t"
        "{ v1.qf32 = vadd(v28.qf32,v1.qf32); v27:26.qf32 = vmpy(v17.hf,v12.hf); v20 = vmem(%[p1]+#0) }\n\t"
        "{ v3.qf32 = vadd(v29.qf32,v3.qf32); v14 = vmem(%[ap]+#0); %[p0] = add(%[p0],%[okb]) }\n\t"
        "{ v15.hf = v15.qf16; v29:28.qf32 = vmpy(v18.hf,v12.hf); %[ap] = add(%[ap],%[asb]) }\n\t"
        "{ v16.hf = v16.qf16; v17.qf16 = vmpy(v31.hf,v25.hf); v12 = vmem(%[wp]+#0) }\n\t"
        "{ v4.qf32 = vadd(v26.qf32,v4.qf32); v18.qf16 = vmpy(v22.hf,v13.hf) }\n\t"
        "{ v6.qf32 = vadd(v27.qf32,v6.qf32); v30.b = vshuffe(v20.b,v19.b); v22 = vmem(%[p1]+#1) }\n\t"
        "{ v5.qf32 = vadd(v28.qf32,v5.qf32); v20.b = vshuffo(v20.b,v19.b); %[p1] = add(%[p1],%[okb]) }\n\t"
        "{ v7.qf32 = vadd(v29.qf32,v7.qf32); v31.b = vshuffe(v22.b,v21.b); %[wp] = add(%[wp],%[wsb]) }\n\t"
        "{ v17.hf = v17.qf16; v22.b = vshuffo(v22.b,v21.b) }\n\t"
        "{ v18.hf = v18.qf16 } :endloop0\n\t"
        "2:\n\t"
        "{ v30.hf = v30.h; v27:26.qf32 = vmpy(v15.hf,v12.hf); v23 = vdelta(v14,v8) }\n\t"
        "{ v20.hf = v20.h; v29:28.qf32 = vmpy(v16.hf,v12.hf); v24 = vdelta(v14,v9) }\n\t"
        "{ v31.hf = v31.h; v15.qf16 = vmpy(v30.hf,v23.hf); v25 = vdelta(v14,v10) }\n\t"
        "{ v22.hf = v22.h; v16.qf16 = vmpy(v20.hf,v24.hf); v13 = vdelta(v14,v11) }\n\t"
        "{ v0.qf32 = vadd(v26.qf32,v0.qf32) }\n\t"
        "{ v2.qf32 = vadd(v27.qf32,v2.qf32) }\n\t"
        "{ v1.qf32 = vadd(v28.qf32,v1.qf32); v27:26.qf32 = vmpy(v17.hf,v12.hf) }\n\t"
        "{ v3.qf32 = vadd(v29.qf32,v3.qf32) }\n\t"
        "{ v15.hf = v15.qf16; v29:28.qf32 = vmpy(v18.hf,v12.hf) }\n\t"
        "{ v16.hf = v16.qf16; v17.qf16 = vmpy(v31.hf,v25.hf); v12 = vmem(%[wp]+#0) }\n\t"
        "{ v4.qf32 = vadd(v26.qf32,v4.qf32); v18.qf16 = vmpy(v22.hf,v13.hf) }\n\t"
        "{ v6.qf32 = vadd(v27.qf32,v6.qf32); v25:24.qf32 = vmpy(v15.hf,v12.hf) }\n\t"
        "{ v5.qf32 = vadd(v28.qf32,v5.qf32); v31:30.qf32 = vmpy(v16.hf,v12.hf) }\n\t"
        "{ v7.qf32 = vadd(v29.qf32,v7.qf32) }\n\t"
        "{ v17.hf = v17.qf16 }\n\t"
        "{ v18.hf = v18.qf16 }\n\t"
        "{ v0.qf32 = vadd(v24.qf32,v0.qf32) }\n\t"
        "{ v2.qf32 = vadd(v25.qf32,v2.qf32); v23:22.qf32 = vmpy(v17.hf,v12.hf) }\n\t"
        "{ v1.qf32 = vadd(v30.qf32,v1.qf32); v21:20.qf32 = vmpy(v18.hf,v12.hf) }\n\t"
        "{ v3.qf32 = vadd(v31.qf32,v3.qf32) }\n\t"
        "{ v4.qf32 = vadd(v22.qf32,v4.qf32) }\n\t"
        "{ v6.qf32 = vadd(v23.qf32,v6.qf32) }\n\t"
        "{ v5.qf32 = vadd(v20.qf32,v5.qf32) }\n\t"
        "{ v7.qf32 = vadd(v21.qf32,v7.qf32) }\n\t"
        : [p0]"+r"(r_p0), [p1]"+r"(r_p1), [ap]"+r"(r_ap), [wp]"+r"(r_wp),
          [a0]"+v"(r_a0), [a1]"+v"(r_a1), [a2]"+v"(r_a2), [a3]"+v"(r_a3),
          [a4]"+v"(r_a4), [a5]"+v"(r_a5), [a6]"+v"(r_a6), [a7]"+v"(r_a7)
        : [okb]"r"(r_okb), [asb]"r"(r_asb), [wsb]"r"(r_wsb), [cnt]"r"(r_cnt),
          [c0]"v"(r_c0), [c1]"v"(r_c1), [c2]"v"(r_c2), [c3]"v"(r_c3)
        : "v12","v13","v14","v15","v16","v17","v18","v19",
          "v20","v21","v22","v23","v24","v25","v26","v27","v28","v29",
          "v30","v31","p0","lc0","sa0","memory"
    );
    if (!d0) {
        acc[m0 + 0u] = r_a0; acc[m0 + 1u] = r_a1; acc[m0 + 2u] = r_a2; acc[m0 + 3u] = r_a3;
        acc[m0 + 4u] = r_a4; acc[m0 + 5u] = r_a5; acc[m0 + 6u] = r_a6; acc[m0 + 7u] = r_a7;
    } else if (g0 < 8u) {
        d0[2u * g0 + 0u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(r_a1, r_a0));
        d0[2u * g0 + 1u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(r_a3, r_a2));
        d0[2u * g0 + 2u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(r_a5, r_a4));
        d0[2u * g0 + 3u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(r_a7, r_a6));
    } else {
        const uint32_t g2 = g0 - 8u;
        d1[2u * g2 + 0u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(r_a1, r_a0));
        d1[2u * g2 + 1u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(r_a3, r_a2));
        d1[2u * g2 + 2u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(r_a5, r_a4));
        d1[2u * g2 + 3u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(r_a7, r_a6));
    }
}

static __attribute__((noinline)) void oxn_hvx_w8a8_combine_2pass_batch_out(
        float * restrict acc_qf32,
        uint16_t * restrict dst0_fp16,
        uint16_t * restrict dst1_fp16,
        const uint8_t * restrict out_base,
        size_t out_kb_stride,
        size_t out_pass_stride,
        const float * restrict act_scales_base,
        size_t act_sc_stride,
        const float * restrict wt_scales_base,
        size_t wt_sc_stride,
        uint32_t kb_cnt,
        uint32_t shift,
        int first_batch,
        const HVX_Vector * restrict as_hf_base,
        size_t as_hf_stride,
        const HVX_Vector * restrict ws_hf_base,
        size_t ws_hf_stride) {
    HVX_Vector *acc = (HVX_Vector *)acc_qf32;
    HVX_Vector *d0  = (HVX_Vector *)dst0_fp16;
    HVX_Vector *d1  = (HVX_Vector *)dst1_fp16;
    const uint32_t g_end = (dst0_fp16 && !dst1_fp16) ? 8u : 16u;

    if (as_hf_base && ws_hf_base) {
        (void)act_scales_base; (void)act_sc_stride;
        (void)wt_scales_base;  (void)wt_sc_stride;
        (void)shift;
        if (kb_cnt >= 25u) {
            const HVX_Vector w_off = hvx_vmem(w8a8_word_offsets);
            const HVX_Vector v64   = Q6_Vb_vsplat_R(64);
            for (uint32_t g0 = 0u; g0 < g_end; g0 += 2u) {
                const uint32_t m0 = g0 * 4u;
                const HVX_Vector ctl02a = Q6_V_vxor_VV(w_off, Q6_Vb_vsplat_R(m0 + 0u));
                const HVX_Vector ctl13a = Q6_V_vxor_VV(ctl02a, v64);
                const HVX_Vector ctl02b = Q6_V_vxor_VV(w_off, Q6_Vb_vsplat_R(m0 + 4u));
                const HVX_Vector ctl13b = Q6_V_vxor_VV(ctl02b, v64);
                oxn_hvx_w8a8_combine_2pass_batch_asm(
                    acc, d0, d1, g0,
                    out_base + (size_t)g0 * 128u,
                    out_base + out_pass_stride + (size_t)g0 * 128u,
                    as_hf_base, ws_hf_base, (uint32_t)out_kb_stride,
                    (uint32_t)(as_hf_stride * sizeof(HVX_Vector)),
                    (uint32_t)(ws_hf_stride * sizeof(HVX_Vector)),
                    kb_cnt, first_batch, ctl02a, ctl13a, ctl02b, ctl13b);
            }
            return;
        }
        const HVX_Vector w_off = hvx_vmem(w8a8_word_offsets);
        const HVX_Vector v64   = Q6_Vb_vsplat_R(64);
        for (uint32_t g0 = 0u; g0 < g_end; g0 += 2u) {
            const uint32_t m0 = g0 * 4u;
            const HVX_Vector ctl02a = Q6_V_vxor_VV(w_off, Q6_Vb_vsplat_R(m0 + 0u));
            const HVX_Vector ctl13a = Q6_V_vxor_VV(ctl02a, v64);
            const HVX_Vector ctl02b = Q6_V_vxor_VV(w_off, Q6_Vb_vsplat_R(m0 + 4u));
            const HVX_Vector ctl13b = Q6_V_vxor_VV(ctl02b, v64);
            HVX_Vector a0, a1, a2, a3, a4, a5, a6, a7;
            const uint8_t *ob = out_base;
            const HVX_Vector *ap = as_hf_base;
            const HVX_Vector *wp = ws_hf_base;
            {
                const HVX_Vector v_sw_hf = *wp;
                const HVX_Vector as_hf   = *ap;
                const HVX_Vector *p0     = (const HVX_Vector *)ob;
                const HVX_Vector *p1     = (const HVX_Vector *)(ob + out_pass_stride);
                HVX_Vector vs02a = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_Vb_vshuffe_VbVb(p1[g0 + 0u], p0[g0 + 0u])), Q6_V_vdelta_VV(as_hf, ctl02a)));
                HVX_Vector vs13a = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_Vb_vshuffo_VbVb(p1[g0 + 0u], p0[g0 + 0u])), Q6_V_vdelta_VV(as_hf, ctl13a)));
                HVX_Vector vs02b = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_Vb_vshuffe_VbVb(p1[g0 + 1u], p0[g0 + 1u])), Q6_V_vdelta_VV(as_hf, ctl02b)));
                HVX_Vector vs13b = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_Vb_vshuffo_VbVb(p1[g0 + 1u], p0[g0 + 1u])), Q6_V_vdelta_VV(as_hf, ctl13b)));
                HVX_VectorPair q02a = Q6_Wqf32_vmpy_VhfVhf(vs02a, v_sw_hf);
                HVX_VectorPair q13a = Q6_Wqf32_vmpy_VhfVhf(vs13a, v_sw_hf);
                HVX_VectorPair q02b = Q6_Wqf32_vmpy_VhfVhf(vs02b, v_sw_hf);
                HVX_VectorPair q13b = Q6_Wqf32_vmpy_VhfVhf(vs13b, v_sw_hf);
                a0 = Q6_V_lo_W(q02a); a1 = Q6_V_lo_W(q13a); a2 = Q6_V_hi_W(q02a); a3 = Q6_V_hi_W(q13a);
                a4 = Q6_V_lo_W(q02b); a5 = Q6_V_lo_W(q13b); a6 = Q6_V_hi_W(q02b); a7 = Q6_V_hi_W(q13b);
                if (!first_batch) {
                    a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, acc[m0 + 0u]);
                    a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, acc[m0 + 1u]);
                    a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, acc[m0 + 2u]);
                    a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, acc[m0 + 3u]);
                    a4 = Q6_Vqf32_vadd_Vqf32Vqf32(a4, acc[m0 + 4u]);
                    a5 = Q6_Vqf32_vadd_Vqf32Vqf32(a5, acc[m0 + 5u]);
                    a6 = Q6_Vqf32_vadd_Vqf32Vqf32(a6, acc[m0 + 6u]);
                    a7 = Q6_Vqf32_vadd_Vqf32Vqf32(a7, acc[m0 + 7u]);
                }
                ob += out_kb_stride;
                ap += as_hf_stride;
                wp += ws_hf_stride;
                #pragma clang loop unroll_count(2)
                for (uint32_t m = 1u; m < kb_cnt; ++m) {
                    const HVX_Vector v_sw_m = *wp;
                    const HVX_Vector as_m   = *ap;
                    const HVX_Vector *p0m   = (const HVX_Vector *)ob;
                    const HVX_Vector *p1m   = (const HVX_Vector *)(ob + out_pass_stride);
                    HVX_Vector vs02am = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_Vb_vshuffe_VbVb(p1m[g0 + 0u], p0m[g0 + 0u])), Q6_V_vdelta_VV(as_m, ctl02a)));
                    HVX_Vector vs13am = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_Vb_vshuffo_VbVb(p1m[g0 + 0u], p0m[g0 + 0u])), Q6_V_vdelta_VV(as_m, ctl13a)));
                    HVX_Vector vs02bm = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_Vb_vshuffe_VbVb(p1m[g0 + 1u], p0m[g0 + 1u])), Q6_V_vdelta_VV(as_m, ctl02b)));
                    HVX_Vector vs13bm = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_Vb_vshuffo_VbVb(p1m[g0 + 1u], p0m[g0 + 1u])), Q6_V_vdelta_VV(as_m, ctl13b)));
                    HVX_VectorPair q02am = Q6_Wqf32_vmpy_VhfVhf(vs02am, v_sw_m);
                    HVX_VectorPair q13am = Q6_Wqf32_vmpy_VhfVhf(vs13am, v_sw_m);
                    HVX_VectorPair q02bm = Q6_Wqf32_vmpy_VhfVhf(vs02bm, v_sw_m);
                    HVX_VectorPair q13bm = Q6_Wqf32_vmpy_VhfVhf(vs13bm, v_sw_m);
                    a0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(q02am), a0);
                    a1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(q13am), a1);
                    a2 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(q02am), a2);
                    a3 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(q13am), a3);
                    a4 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(q02bm), a4);
                    a5 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(q13bm), a5);
                    a6 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(q02bm), a6);
                    a7 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(q13bm), a7);
                    ob += out_kb_stride;
                    ap += as_hf_stride;
                    wp += ws_hf_stride;
                }
            }
            if (!dst0_fp16) {
                acc[m0 + 0u] = a0; acc[m0 + 1u] = a1; acc[m0 + 2u] = a2; acc[m0 + 3u] = a3;
                acc[m0 + 4u] = a4; acc[m0 + 5u] = a5; acc[m0 + 6u] = a6; acc[m0 + 7u] = a7;
            } else if (g0 < 8u) {
                d0[2u * g0 + 0u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(a1, a0));
                d0[2u * g0 + 1u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(a3, a2));
                d0[2u * g0 + 2u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(a5, a4));
                d0[2u * g0 + 3u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(a7, a6));
            } else {
                const uint32_t g2 = g0 - 8u;
                d1[2u * g2 + 0u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(a1, a0));
                d1[2u * g2 + 1u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(a3, a2));
                d1[2u * g2 + 2u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(a5, a4));
                d1[2u * g2 + 3u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(a7, a6));
            }
        }
        return;
    }

    const HVX_Vector v_pow2 = hvx_vec_splat_f32((float)(1u << shift));

    for (uint32_t g0 = 0u; g0 < g_end; g0 += 2u) {
        const uint32_t m0 = g0 * 4u;
        HVX_Vector a0, a1, a2, a3, a4, a5, a6, a7;
        const uint8_t *ob = out_base;
        const float *as_p = act_scales_base;
        const float *ws_p = wt_scales_base;

        {
            const HVX_Vector v_sw_qf = Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(ws_p), v_pow2);
            const HVX_Vector v_sw_hf = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(v_sw_qf, v_sw_qf));
            const HVX_Vector as_hf   = hvx_w8a8_prep_act_scales_hf(as_p);
            const HVX_Vector *p0     = (const HVX_Vector *)ob;
            const HVX_Vector *p1     = (const HVX_Vector *)(ob + out_pass_stride);
            hvx_w8a8_2pass_4rows_qf32(p0[g0 + 0u], p1[g0 + 0u], v_sw_hf, as_hf, m0 + 0u, &a0, &a1, &a2, &a3);
            hvx_w8a8_2pass_4rows_qf32(p0[g0 + 1u], p1[g0 + 1u], v_sw_hf, as_hf, m0 + 4u, &a4, &a5, &a6, &a7);
            if (!first_batch) {
                a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, acc[m0 + 0u]);
                a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, acc[m0 + 1u]);
                a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, acc[m0 + 2u]);
                a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, acc[m0 + 3u]);
                a4 = Q6_Vqf32_vadd_Vqf32Vqf32(a4, acc[m0 + 4u]);
                a5 = Q6_Vqf32_vadd_Vqf32Vqf32(a5, acc[m0 + 5u]);
                a6 = Q6_Vqf32_vadd_Vqf32Vqf32(a6, acc[m0 + 6u]);
                a7 = Q6_Vqf32_vadd_Vqf32Vqf32(a7, acc[m0 + 7u]);
            }
            ob   += out_kb_stride;
            as_p += act_sc_stride;
            ws_p += wt_sc_stride;
        }

        #pragma clang loop unroll(disable)
        for (uint32_t m = 1u; m < kb_cnt; ++m) {
            const HVX_Vector v_sw_qf = Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(ws_p), v_pow2);
            const HVX_Vector v_sw_hf = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(v_sw_qf, v_sw_qf));
            const HVX_Vector as_hf   = hvx_w8a8_prep_act_scales_hf(as_p);
            const HVX_Vector *p0     = (const HVX_Vector *)ob;
            const HVX_Vector *p1     = (const HVX_Vector *)(ob + out_pass_stride);
            HVX_Vector r0, r1, r2, r3, r4, r5, r6, r7;
            hvx_w8a8_2pass_4rows_qf32(p0[g0 + 0u], p1[g0 + 0u], v_sw_hf, as_hf, m0 + 0u, &r0, &r1, &r2, &r3);
            hvx_w8a8_2pass_4rows_qf32(p0[g0 + 1u], p1[g0 + 1u], v_sw_hf, as_hf, m0 + 4u, &r4, &r5, &r6, &r7);
            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(r0, a0);
            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(r1, a1);
            a2 = Q6_Vqf32_vadd_Vqf32Vqf32(r2, a2);
            a3 = Q6_Vqf32_vadd_Vqf32Vqf32(r3, a3);
            a4 = Q6_Vqf32_vadd_Vqf32Vqf32(r4, a4);
            a5 = Q6_Vqf32_vadd_Vqf32Vqf32(r5, a5);
            a6 = Q6_Vqf32_vadd_Vqf32Vqf32(r6, a6);
            a7 = Q6_Vqf32_vadd_Vqf32Vqf32(r7, a7);
            ob   += out_kb_stride;
            as_p += act_sc_stride;
            ws_p += wt_sc_stride;
        }

        if (!dst0_fp16) {
            acc[m0 + 0u] = a0; acc[m0 + 1u] = a1; acc[m0 + 2u] = a2; acc[m0 + 3u] = a3;
            acc[m0 + 4u] = a4; acc[m0 + 5u] = a5; acc[m0 + 6u] = a6; acc[m0 + 7u] = a7;
        } else if (g0 < 8u) {
            d0[2u * g0 + 0u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(a1, a0));
            d0[2u * g0 + 1u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(a3, a2));
            d0[2u * g0 + 2u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(a5, a4));
            d0[2u * g0 + 3u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(a7, a6));
        } else {
            const uint32_t g2 = g0 - 8u;
            d1[2u * g2 + 0u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(a1, a0));
            d1[2u * g2 + 1u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(a3, a2));
            d1[2u * g2 + 2u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(a5, a4));
            d1[2u * g2 + 3u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(a7, a6));
        }
    }
}

static __attribute__((noinline)) void oxn_hvx_w8a8_combine_3pass_batch_out(
        float * restrict acc_qf32,
        uint16_t * restrict dst0_fp16,
        uint16_t * restrict dst1_fp16,
        const uint8_t * restrict out_base,
        size_t out_kb_stride,
        size_t out_pass_stride,
        const float * restrict act_scales_base,
        size_t act_sc_stride,
        const float * restrict wt_scales_base,
        size_t wt_sc_stride,
        uint32_t kb_cnt,
        int first_batch) {
    HVX_Vector *acc = (HVX_Vector *)acc_qf32;
    HVX_Vector *d0  = (HVX_Vector *)dst0_fp16;
    HVX_Vector *d1  = (HVX_Vector *)dst1_fp16;
    const uint32_t g_end = (dst0_fp16 && !dst1_fp16) ? 8u : 16u;
    if (first_batch && dst0_fp16) {
        const HVX_Vector w_off = hvx_vmem(w8a8_word_offsets);
        const HVX_Vector v4_c  = Q6_Vb_vsplat_R(4);
        const HVX_Vector v8_c  = Q6_Vb_vsplat_R(8);
        const HVX_Vector vzero = Q6_V_vzero();
        const HVX_Vector vneg1 = Q6_Vb_vsplat_R(-1);
        for (uint32_t g = 0u; g < g_end; ++g) {
            const uint32_t m0 = g * 4u;
            const uint32_t sc_off = m0 & ~31u;
            const HVX_Vector ctl0 = Q6_V_vxor_VV(w_off, Q6_Vb_vsplat_R((m0 & 31u) * 4u));
            const HVX_Vector ctl1 = Q6_V_vxor_VV(ctl0, v4_c);
            const HVX_Vector ctl2 = Q6_V_vxor_VV(ctl0, v8_c);
            const HVX_Vector ctl3 = Q6_V_vxor_VV(ctl1, v8_c);
            HVX_Vector a0, a1, a2, a3;
            const uint8_t *ob = out_base;
            const float *as_p = act_scales_base + sc_off;
            const float *ws_p = wt_scales_base;
            uint32_t m_start = 0u;
            if (kb_cnt >= 4u && (kb_cnt & 1u) == 0u) {
                /* 24-packet / 2-K_blk 3-stage software-pipelined HVX loop0 (96/96 slots
                 * per pair: 24 shift, 16 mpy, 8 xlane, 10 load, 20 unpack ALU — hits the
                 * exact Hexagon v73 (shift)-pipe limit with 0 spills and 0 OOB reads!). */
                const uint32_t n_pairs = (kb_cnt - 2u) >> 1;
                register const uint8_t *r_p2 asm("r1") = ob + 2u * out_pass_stride + (size_t)g * 128u;
                register const uint8_t *r_p1 asm("r2") = ob + out_pass_stride + (size_t)g * 128u;
                register const uint8_t *r_p0 asm("r3") = ob + (size_t)g * 128u;
                register const float   *r_as asm("r4") = as_p + act_sc_stride;
                register const float   *r_ws asm("r5") = ws_p + wt_sc_stride;
                register uint32_t r_okb asm("r6") = (uint32_t)out_kb_stride;
                register uint32_t r_asb asm("r7") = (uint32_t)(act_sc_stride * sizeof(float));
                register uint32_t r_wsb asm("r8") = (uint32_t)(wt_sc_stride * sizeof(float));
                register uint32_t r_cnt asm("r9") = n_pairs;
                register HVX_Vector r_a0  asm("v0");
                register HVX_Vector r_a1  asm("v1");
                register HVX_Vector r_a2  asm("v2");
                register HVX_Vector r_a3  asm("v3");
                register HVX_Vector r_c0  asm("v4")  = ctl0;
                register HVX_Vector r_c1  asm("v5")  = ctl1;
                register HVX_Vector r_c2  asm("v6")  = ctl2;
                register HVX_Vector r_c3  asm("v7")  = ctl3;
                register HVX_Vector r_vz  asm("v8")  = vzero;
                register HVX_Vector r_vn  asm("v9")  = vneg1;
                register HVX_Vector r_as0 asm("v14") = hvx_vmem(as_p);
                register HVX_Vector r_ws0 asm("v15") = hvx_vmem(ws_p);
                asm volatile(
                    "{ v0 = v8; v1 = v8; v2 = v8; v3 = v8 }\n\t"
                    "{ v10 = v8; v11 = v8; v12 = v8; v13 = v8 }\n\t"
                    "{ v16 = v8; v17 = v8; v18 = v8; v19 = v8 }\n\t"
                    "{ v20 = v8; v21 = v8; v22 = v8; v23 = v8 }\n\t"
                    "{ v24 = v8; v25 = v8; v26 = v8 }\n\t"
                    "{ v27 = v8; loop0(1f, %[cnt]) }\n\t"
                    "1:\n\t"
                    "{ v17.qf32 = vmpy(v17.sf,v20.sf); v20.sf = v24.qf32; v28 = vmem(%[p2]+#0); %[p2] = add(%[p2],%[okb]) }\n\t"
                    "{ v18.qf32 = vmpy(v18.sf,v21.sf); v21.sf = v25.qf32; v29 = vmem(%[p1]+#0); %[p1] = add(%[p1],%[okb]) }\n\t"
                    "{ v19.qf32 = vmpy(v19.sf,v22.sf); v22.sf = v26.qf32; v30 = vmem(%[p0]+#0); %[p0] = add(%[p0],%[okb]) }\n\t"
                    "{ v16.qf32 = vmpy(v16.sf,v23.sf); v23.sf = v27.qf32; q0 = vcmp.gt(v8.b,v28.b) }\n\t"
                    "{ v24 = vdelta(v14,v4); v3.qf32 = vadd(v16.qf32,v3.qf32); v16 = vmem(%[ws]+#0); v31 = vmux(q0,v9,v8) }\n\t"
                    "{ v25 = vdelta(v14,v5); v0.qf32 = vadd(v17.qf32,v0.qf32); v29.b = vshuffe(v29.b,v30.b); v30.b = vshuffo(v29.b,v30.b) }\n\t"
                    "{ v26 = vdelta(v14,v6); v1.qf32 = vadd(v18.qf32,v1.qf32); v28.b = vshuffe(v31.b,v28.b); v31.b = vshuffo(v31.b,v28.b) }\n\t"
                    "{ v27 = vdelta(v14,v7); v2.qf32 = vadd(v19.qf32,v2.qf32); v14 = vmem(%[as]+#0); %[as] = add(%[as],%[asb]) }\n\t"
                    "{ v24.qf32 = vmpy(v24.sf,v15.sf); v17.sf = v10.w; v10.h = vshuffe(v28.h,v29.h); %[ws] = add(%[ws],%[wsb]) }\n\t"
                    "{ v25.qf32 = vmpy(v25.sf,v15.sf); v18.sf = v11.w; v11.h = vshuffe(v31.h,v30.h) }\n\t"
                    "{ v26.qf32 = vmpy(v26.sf,v15.sf); v19.sf = v12.w; v12.h = vshuffo(v28.h,v29.h) }\n\t"
                    "{ v27.qf32 = vmpy(v27.sf,v15.sf); v15.sf = v13.w; v13.h = vshuffo(v31.h,v30.h) }\n\t"
                    "{ v17.qf32 = vmpy(v17.sf,v20.sf); v20.sf = v24.qf32; v28 = vmem(%[p2]+#0); %[p2] = add(%[p2],%[okb]) }\n\t"
                    "{ v18.qf32 = vmpy(v18.sf,v21.sf); v21.sf = v25.qf32; v29 = vmem(%[p1]+#0); %[p1] = add(%[p1],%[okb]) }\n\t"
                    "{ v19.qf32 = vmpy(v19.sf,v22.sf); v22.sf = v26.qf32; v30 = vmem(%[p0]+#0); %[p0] = add(%[p0],%[okb]) }\n\t"
                    "{ v15.qf32 = vmpy(v15.sf,v23.sf); v23.sf = v27.qf32; q0 = vcmp.gt(v8.b,v28.b) }\n\t"
                    "{ v24 = vdelta(v14,v4); v3.qf32 = vadd(v15.qf32,v3.qf32); v15 = vmem(%[ws]+#0); v31 = vmux(q0,v9,v8) }\n\t"
                    "{ v25 = vdelta(v14,v5); v0.qf32 = vadd(v17.qf32,v0.qf32); v29.b = vshuffe(v29.b,v30.b); v30.b = vshuffo(v29.b,v30.b) }\n\t"
                    "{ v26 = vdelta(v14,v6); v1.qf32 = vadd(v18.qf32,v1.qf32); v28.b = vshuffe(v31.b,v28.b); v31.b = vshuffo(v31.b,v28.b) }\n\t"
                    "{ v27 = vdelta(v14,v7); v2.qf32 = vadd(v19.qf32,v2.qf32); v14 = vmem(%[as]+#0); %[as] = add(%[as],%[asb]) }\n\t"
                    "{ v24.qf32 = vmpy(v24.sf,v16.sf); v17.sf = v10.w; v10.h = vshuffe(v28.h,v29.h); %[ws] = add(%[ws],%[wsb]) }\n\t"
                    "{ v25.qf32 = vmpy(v25.sf,v16.sf); v18.sf = v11.w; v11.h = vshuffe(v31.h,v30.h) }\n\t"
                    "{ v26.qf32 = vmpy(v26.sf,v16.sf); v19.sf = v12.w; v12.h = vshuffo(v28.h,v29.h) }\n\t"
                    "{ v27.qf32 = vmpy(v27.sf,v16.sf); v16.sf = v13.w; v13.h = vshuffo(v31.h,v30.h) } :endloop0\n\t"
                    /* Tail step m = kb_cnt - 2 (loads p(kb_cnt-2), as(kb_cnt-1), ws(kb_cnt-1) — all in bounds!) */
                    "{ v17.qf32 = vmpy(v17.sf,v20.sf); v20.sf = v24.qf32; v28 = vmem(%[p2]+#0); %[p2] = add(%[p2],%[okb]) }\n\t"
                    "{ v18.qf32 = vmpy(v18.sf,v21.sf); v21.sf = v25.qf32; v29 = vmem(%[p1]+#0); %[p1] = add(%[p1],%[okb]) }\n\t"
                    "{ v19.qf32 = vmpy(v19.sf,v22.sf); v22.sf = v26.qf32; v30 = vmem(%[p0]+#0); %[p0] = add(%[p0],%[okb]) }\n\t"
                    "{ v16.qf32 = vmpy(v16.sf,v23.sf); v23.sf = v27.qf32; q0 = vcmp.gt(v8.b,v28.b) }\n\t"
                    "{ v24 = vdelta(v14,v4); v3.qf32 = vadd(v16.qf32,v3.qf32); v16 = vmem(%[ws]+#0); v31 = vmux(q0,v9,v8) }\n\t"
                    "{ v25 = vdelta(v14,v5); v0.qf32 = vadd(v17.qf32,v0.qf32); v29.b = vshuffe(v29.b,v30.b); v30.b = vshuffo(v29.b,v30.b) }\n\t"
                    "{ v26 = vdelta(v14,v6); v1.qf32 = vadd(v18.qf32,v1.qf32); v28.b = vshuffe(v31.b,v28.b); v31.b = vshuffo(v31.b,v28.b) }\n\t"
                    "{ v27 = vdelta(v14,v7); v2.qf32 = vadd(v19.qf32,v2.qf32); v14 = vmem(%[as]+#0) }\n\t"
                    "{ v24.qf32 = vmpy(v24.sf,v15.sf); v17.sf = v10.w; v10.h = vshuffe(v28.h,v29.h) }\n\t"
                    "{ v25.qf32 = vmpy(v25.sf,v15.sf); v18.sf = v11.w; v11.h = vshuffe(v31.h,v30.h) }\n\t"
                    "{ v26.qf32 = vmpy(v26.sf,v15.sf); v19.sf = v12.w; v12.h = vshuffo(v28.h,v29.h) }\n\t"
                    "{ v27.qf32 = vmpy(v27.sf,v15.sf); v15.sf = v13.w; v13.h = vshuffo(v31.h,v30.h) }\n\t"
                    /* Tail step m = kb_cnt - 1 (loads ONLY p(kb_cnt-1); NO as/ws past end!) */
                    "{ v17.qf32 = vmpy(v17.sf,v20.sf); v20.sf = v24.qf32; v28 = vmem(%[p2]+#0) }\n\t"
                    "{ v18.qf32 = vmpy(v18.sf,v21.sf); v21.sf = v25.qf32; v29 = vmem(%[p1]+#0) }\n\t"
                    "{ v19.qf32 = vmpy(v19.sf,v22.sf); v22.sf = v26.qf32; v30 = vmem(%[p0]+#0) }\n\t"
                    "{ v15.qf32 = vmpy(v15.sf,v23.sf); v23.sf = v27.qf32; q0 = vcmp.gt(v8.b,v28.b) }\n\t"
                    "{ v24 = vdelta(v14,v4); v3.qf32 = vadd(v15.qf32,v3.qf32); v31 = vmux(q0,v9,v8) }\n\t"
                    "{ v25 = vdelta(v14,v5); v0.qf32 = vadd(v17.qf32,v0.qf32); v29.b = vshuffe(v29.b,v30.b); v30.b = vshuffo(v29.b,v30.b) }\n\t"
                    "{ v26 = vdelta(v14,v6); v1.qf32 = vadd(v18.qf32,v1.qf32); v28.b = vshuffe(v31.b,v28.b); v31.b = vshuffo(v31.b,v28.b) }\n\t"
                    "{ v27 = vdelta(v14,v7); v2.qf32 = vadd(v19.qf32,v2.qf32) }\n\t"
                    "{ v24.qf32 = vmpy(v24.sf,v16.sf); v17.sf = v10.w; v10.h = vshuffe(v28.h,v29.h) }\n\t"
                    "{ v25.qf32 = vmpy(v25.sf,v16.sf); v18.sf = v11.w; v11.h = vshuffe(v31.h,v30.h) }\n\t"
                    "{ v26.qf32 = vmpy(v26.sf,v16.sf); v19.sf = v12.w; v12.h = vshuffo(v28.h,v29.h) }\n\t"
                    "{ v27.qf32 = vmpy(v27.sf,v16.sf); v16.sf = v13.w; v13.h = vshuffo(v31.h,v30.h) }\n\t"
                    /* Drain final two K_blks (kb_cnt - 2, kb_cnt - 1) in 16 tight packets */
                    "{ v17.qf32 = vmpy(v17.sf,v20.sf); v20.sf = v24.qf32 }\n\t"
                    "{ v18.qf32 = vmpy(v18.sf,v21.sf); v21.sf = v25.qf32 }\n\t"
                    "{ v19.qf32 = vmpy(v19.sf,v22.sf); v22.sf = v26.qf32 }\n\t"
                    "{ v16.qf32 = vmpy(v16.sf,v23.sf); v23.sf = v27.qf32 }\n\t"
                    "{ v3.qf32 = vadd(v16.qf32,v3.qf32) }\n\t"
                    "{ v0.qf32 = vadd(v17.qf32,v0.qf32) }\n\t"
                    "{ v1.qf32 = vadd(v18.qf32,v1.qf32) }\n\t"
                    "{ v2.qf32 = vadd(v19.qf32,v2.qf32) }\n\t"
                    "{ v17.sf = v10.w }\n\t"
                    "{ v18.sf = v11.w }\n\t"
                    "{ v19.sf = v12.w; v24.qf32 = vmpy(v17.sf,v20.sf) }\n\t"
                    "{ v16.sf = v13.w; v25.qf32 = vmpy(v18.sf,v21.sf) }\n\t"
                    "{ v0.qf32 = vadd(v24.qf32,v0.qf32); v26.qf32 = vmpy(v19.sf,v22.sf) }\n\t"
                    "{ v1.qf32 = vadd(v25.qf32,v1.qf32); v27.qf32 = vmpy(v16.sf,v23.sf) }\n\t"
                    "{ v2.qf32 = vadd(v26.qf32,v2.qf32) }\n\t"
                    "{ v3.qf32 = vadd(v27.qf32,v3.qf32) }\n\t"
                    : [p2]"+r"(r_p2), [p1]"+r"(r_p1), [p0]"+r"(r_p0),
                      [as]"+r"(r_as), [ws]"+r"(r_ws),
                      [a0]"=v"(r_a0), [a1]"=v"(r_a1), [a2]"=v"(r_a2), [a3]"=v"(r_a3),
                      [as0]"+v"(r_as0), [ws0]"+v"(r_ws0)
                    : [okb]"r"(r_okb), [asb]"r"(r_asb), [wsb]"r"(r_wsb), [cnt]"r"(r_cnt),
                      [c0]"v"(r_c0), [c1]"v"(r_c1), [c2]"v"(r_c2), [c3]"v"(r_c3),
                      [vz]"v"(r_vz), [vn]"v"(r_vn)
                    : "v10","v11","v12","v13","v16","v17","v18","v19",
                      "v20","v21","v22","v23","v24","v25","v26","v27","v28","v29",
                      "v30","v31","q0","lc0","sa0","memory"
                );
                a0 = r_a0; a1 = r_a1; a2 = r_a2; a3 = r_a3;
                m_start = kb_cnt;
            } else {
                const HVX_Vector v_sw = hvx_vmem(ws_p);
                const HVX_Vector as_v = hvx_vmem(as_p);
                const HVX_Vector *p0  = (const HVX_Vector *)ob;
                const HVX_Vector *p1  = (const HVX_Vector *)(ob + out_pass_stride);
                const HVX_Vector *p2  = (const HVX_Vector *)(ob + 2u * out_pass_stride);
                const HVX_Vector p2v  = p2[g];
                const HVX_Vector sgn  = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VbVb(vzero, p2v), vneg1, vzero);
                const HVX_Vector h02  = Q6_Vb_vshuffe_VbVb(sgn, p2v);
                const HVX_Vector h13  = Q6_Vb_vshuffo_VbVb(sgn, p2v);
                const HVX_Vector d02  = Q6_Vb_vshuffe_VbVb(p1[g], p0[g]);
                const HVX_Vector d13  = Q6_Vb_vshuffo_VbVb(p1[g], p0[g]);
                a0 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vh_vshuffe_VhVh(h02, d02)), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_vdelta_VV(as_v, ctl0), v_sw)));
                a1 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vh_vshuffe_VhVh(h13, d13)), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_vdelta_VV(as_v, ctl1), v_sw)));
                a2 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vh_vshuffo_VhVh(h02, d02)), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_vdelta_VV(as_v, ctl2), v_sw)));
                a3 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vh_vshuffo_VhVh(h13, d13)), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_vdelta_VV(as_v, ctl3), v_sw)));
                ob += out_kb_stride; as_p += act_sc_stride; ws_p += wt_sc_stride;
                m_start = 1u;
            }
            #pragma clang loop unroll(disable)
            for (uint32_t m = m_start; m < kb_cnt; ++m) {
                const HVX_Vector v_sw = hvx_vmem(ws_p);
                const HVX_Vector as_v = hvx_vmem(as_p);
                const HVX_Vector *p0  = (const HVX_Vector *)ob;
                const HVX_Vector *p1  = (const HVX_Vector *)(ob + out_pass_stride);
                const HVX_Vector *p2  = (const HVX_Vector *)(ob + 2u * out_pass_stride);
                const HVX_Vector p2v  = p2[g];
                const HVX_Vector sgn  = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VbVb(vzero, p2v), vneg1, vzero);
                const HVX_Vector h02  = Q6_Vb_vshuffe_VbVb(sgn, p2v);
                const HVX_Vector h13  = Q6_Vb_vshuffo_VbVb(sgn, p2v);
                const HVX_Vector d02  = Q6_Vb_vshuffe_VbVb(p1[g], p0[g]);
                const HVX_Vector d13  = Q6_Vb_vshuffo_VbVb(p1[g], p0[g]);
                a0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vh_vshuffe_VhVh(h02, d02)), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_vdelta_VV(as_v, ctl0), v_sw))), a0);
                a1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vh_vshuffe_VhVh(h13, d13)), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_vdelta_VV(as_v, ctl1), v_sw))), a1);
                a2 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vh_vshuffo_VhVh(h02, d02)), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_vdelta_VV(as_v, ctl2), v_sw))), a2);
                a3 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vh_vshuffo_VhVh(h13, d13)), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_vdelta_VV(as_v, ctl3), v_sw))), a3);
                ob += out_kb_stride; as_p += act_sc_stride; ws_p += wt_sc_stride;
            }
            if (g < 8u) {
                d0[2u * g + 0u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(a1, a0));
                d0[2u * g + 1u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(a3, a2));
            } else {
                const uint32_t g2 = g - 8u;
                d1[2u * g2 + 0u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(a1, a0));
                d1[2u * g2 + 1u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(a3, a2));
            }
        }
        return;
    }
    const HVX_Vector w_off = hvx_vmem(w8a8_word_offsets);
    const HVX_Vector v4    = Q6_Vb_vsplat_R(4);
    const HVX_Vector v8    = Q6_Vb_vsplat_R(8);
    const HVX_Vector vzero = Q6_V_vzero();
    const HVX_Vector vneg1 = Q6_Vb_vsplat_R(-1);

    for (uint32_t g = 0u; g < g_end; ++g) {
        const uint32_t m0 = g * 4u;
        const uint32_t sc_off = m0 & ~31u;
        const HVX_Vector ctl0 = Q6_V_vxor_VV(w_off, Q6_Vb_vsplat_R((m0 & 31u) * 4u));
        const HVX_Vector ctl1 = Q6_V_vxor_VV(ctl0, v4);
        const HVX_Vector ctl2 = Q6_V_vxor_VV(ctl0, v8);
        const HVX_Vector ctl3 = Q6_V_vxor_VV(ctl1, v8);
        HVX_Vector a0, a1, a2, a3;
        const uint8_t *ob = out_base;
        const float *as_p = act_scales_base + sc_off;
        const float *ws_p = wt_scales_base;

        {
            const HVX_Vector v_sw = hvx_vmem(ws_p);
            const HVX_Vector as_v = hvx_vmem(as_p);
            const HVX_Vector *p0  = (const HVX_Vector *)ob;
            const HVX_Vector *p1  = (const HVX_Vector *)(ob + out_pass_stride);
            const HVX_Vector *p2  = (const HVX_Vector *)(ob + 2u * out_pass_stride);
            hvx_w8a8_3pass_group_vdelta_qf32(p0[g], p1[g], p2[g], v_sw, as_v,
                                             ctl0, ctl1, ctl2, ctl3, vzero, vneg1,
                                             &a0, &a1, &a2, &a3);
            if (!first_batch) {
                a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, acc[m0 + 0u]);
                a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, acc[m0 + 1u]);
                a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, acc[m0 + 2u]);
                a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, acc[m0 + 3u]);
            }
            ob += out_kb_stride; as_p += act_sc_stride; ws_p += wt_sc_stride;
        }

        #pragma clang loop unroll(disable)
        for (uint32_t m = 1u; m < kb_cnt; ++m) {
            const HVX_Vector v_sw = hvx_vmem(ws_p);
            const HVX_Vector as_v = hvx_vmem(as_p);
            const HVX_Vector *p0  = (const HVX_Vector *)ob;
            const HVX_Vector *p1  = (const HVX_Vector *)(ob + out_pass_stride);
            const HVX_Vector *p2  = (const HVX_Vector *)(ob + 2u * out_pass_stride);
            HVX_Vector r0, r1, r2, r3;
            hvx_w8a8_3pass_group_vdelta_qf32(p0[g], p1[g], p2[g], v_sw, as_v,
                                             ctl0, ctl1, ctl2, ctl3, vzero, vneg1,
                                             &r0, &r1, &r2, &r3);
            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(r0, a0);
            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(r1, a1);
            a2 = Q6_Vqf32_vadd_Vqf32Vqf32(r2, a2);
            a3 = Q6_Vqf32_vadd_Vqf32Vqf32(r3, a3);
            ob += out_kb_stride; as_p += act_sc_stride; ws_p += wt_sc_stride;
        }

        if (!dst0_fp16) {
            acc[m0 + 0u] = a0; acc[m0 + 1u] = a1; acc[m0 + 2u] = a2; acc[m0 + 3u] = a3;
        } else if (g < 8u) {
            d0[2u * g + 0u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(a1, a0));
            d0[2u * g + 1u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(a3, a2));
        } else {
            const uint32_t g2 = g - 8u;
            d1[2u * g2 + 0u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(a1, a0));
            d1[2u * g2 + 1u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(a3, a2));
        }
    }
}

void oxn_hvx_w8a8_combine_2pass_f32(float * restrict acc_f32,
                                    const uint8_t * restrict out0,
                                    const uint8_t * restrict out1,
                                    const float * restrict act_scales_64,
                                    const float * restrict wt_scales_32,
                                    uint32_t shift,
                                    int first_kblk) {
    const float pow2_s   = (float)(1u << shift);
    const HVX_Vector v_sw = Q6_Vsf_equals_Vqf32(
        Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(wt_scales_32), hvx_vec_splat_f32(pow2_s)));
    const HVX_Vector *p0 = (const HVX_Vector *)out0;
    const HVX_Vector *p1 = (const HVX_Vector *)out1;
    HVX_Vector *acc      = (HVX_Vector *)acc_f32;
    for (uint32_t g = 0; g < 16u; ++g) {
        HVX_Vector i0, i1, i2, i3, r0, r1, r2, r3;
        const uint32_t m = g * 4u;
        hvx_w8a8_unpack_2pass_4rows(p0[g], p1[g], &i0, &i1, &i2, &i3);
        W8A8_SCALE_4ROWS_QF32(i0, i1, i2, i3, v_sw, act_scales_64, m, r0, r1, r2, r3);
        if (!first_kblk) {
            r0 = Q6_Vqf32_vadd_Vqf32Vsf(r0, acc[m + 0u]);
            r1 = Q6_Vqf32_vadd_Vqf32Vsf(r1, acc[m + 1u]);
            r2 = Q6_Vqf32_vadd_Vqf32Vsf(r2, acc[m + 2u]);
            r3 = Q6_Vqf32_vadd_Vqf32Vsf(r3, acc[m + 3u]);
        }
        acc[m + 0u] = Q6_Vsf_equals_Vqf32(r0);
        acc[m + 1u] = Q6_Vsf_equals_Vqf32(r1);
        acc[m + 2u] = Q6_Vsf_equals_Vqf32(r2);
        acc[m + 3u] = Q6_Vsf_equals_Vqf32(r3);
    }
}

/* =========================================================================
 * 5b. Hyperdrive D4: Fast hoisted-constant Q15 SwiGLU combine (0 extra VTCM).
 * Shares as_hf/pow2_s across Gate and Up with unroll_count(2) tight loops (keeping
 * zero sigmoid constants live during unpack/scale), then runs a single flat 32-vector
 * Q15 SwiGLU pass using tuned Chebyshev Q15 constants (sig_abs <= 0.00060, >1 ULP cut
 * 10.4x vs baseline oxn_moe_sigmoid_hf_pair). Hoisting all 17 constants (8 constant
 * slots spilled once in the prologue, read from L1 stack) beat 0-spill remat on v73.
 * ========================================================================= */
static __attribute__((noinline)) void oxn_hvx_w8a8_swiglu_2tiles_fast(
        uint16_t * restrict dst0_fp16, uint16_t * restrict dst1_fp16,
        const uint16_t * restrict up0_fp16, const uint16_t * restrict up1_fp16) {
    const HVX_Vector sign_mask = Q6_Vh_vsplat_R(0x8000u);
    const HVX_Vector log2e_hf  = Q6_Vh_vsplat_R(0x3dc5u);
    const HVX_Vector c_lo      = Q6_Vh_vsplat_R(0xcc00u);
    const HVX_Vector v_exp10   = Q6_Vh_vsplat_R(0x2800u);
    const HVX_Vector v_fc00    = Q6_Vh_vsplat_R(0xfc00u);
    const HVX_Vector v_03ff    = Q6_Vh_vsplat_R(0x03ffu);
    const HVX_Vector c0        = Q6_Vh_vsplat_R(0x3c00u);
    const HVX_Vector vzero     = Q6_V_vzero();
    /* Tuned Chebyshev Q15 coefficients: 2^f - 1 on [0,1] and 16384/(1+e) on [0,1].
     * Cuts max sigmoid abs error 1.9x (0.00113 -> 0.00060) and >1 ULP count 10.4x. */
    const HVX_Vector c3        = Q6_Vh_vsplat_R(2591);
    const HVX_Vector c2        = Q6_Vh_vsplat_R(7357);
    const HVX_Vector c1        = Q6_Vh_vsplat_R(22819);
    const HVX_Vector r4        = Q6_Vh_vsplat_R(2570);
    const HVX_Vector r3        = Q6_Vh_vsplat_R(-8885);
    const HVX_Vector r2        = Q6_Vh_vsplat_R(14286);
    const HVX_Vector r1        = Q6_Vh_vsplat_R(-16156);
    const HVX_Vector r0        = Q6_Vh_vsplat_R(16380);
    const HVX_Vector v_exp14   = Q6_Vh_vsplat_R(0x3800u);

    for (uint32_t t = 0; t < (dst1_fp16 ? 2u : 1u); ++t) {
        HVX_Vector * restrict d       = (HVX_Vector *)(t ? dst1_fp16 : dst0_fp16);
        const HVX_Vector * restrict u = (const HVX_Vector *)(t ? up1_fp16 : up0_fp16);
        #pragma clang loop unroll(disable)
        for (uint32_t i = 0; i < 16u; i += 2u) {
            const HVX_Vector g0  = d[i + 0u];
            const HVX_Vector g1  = d[i + 1u];
            const HVX_Vector y0  = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_vor_VV(g0, sign_mask), log2e_hf)), c_lo);
            const HVX_Vector y1  = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_vor_VV(g1, sign_mask), log2e_hf)), c_lo);
            const HVX_Vector q0  = Q6_Vh_equals_Vhf(Q6_Vh_vadd_VhVh(y0, v_exp10));
            const HVX_Vector q1  = Q6_Vh_equals_Vhf(Q6_Vh_vadd_VhVh(y1, v_exp10));
            const HVX_Vector eh0 = Q6_Vh_vadd_VhVh(Q6_V_vand_VV(q0, v_fc00), c0);
            const HVX_Vector eh1 = Q6_Vh_vadd_VhVh(Q6_V_vand_VV(q1, v_fc00), c0);
            const HVX_Vector f0  = Q6_Vh_vasl_VhR(Q6_V_vand_VV(q0, v_03ff), 5);
            const HVX_Vector f1  = Q6_Vh_vasl_VhR(Q6_V_vand_VV(q1, v_03ff), 5);
            HVX_Vector p0        = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(c3, f0), c2);
            HVX_Vector p1        = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(c3, f1), c2);
            p0                   = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(p0, f0), c1);
            p1                   = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(p1, f1), c1);
            const HVX_Vector m0  = Q6_Vuh_vlsr_VuhR(Q6_Vh_vmpy_VhVh_s1_rnd_sat(p0, f0), 5);
            const HVX_Vector m1  = Q6_Vuh_vlsr_VuhR(Q6_Vh_vmpy_VhVh_s1_rnd_sat(p1, f1), 5);
            const HVX_Vector e0  = Q6_Vh_vmax_VhVh(Q6_Vh_vadd_VhVh(eh0, m0), vzero);
            const HVX_Vector e1  = Q6_Vh_vmax_VhVh(Q6_Vh_vadd_VhVh(eh1, m1), vzero);
            const HVX_Vector uq0 = Q6_Vh_equals_Vhf(Q6_Vh_vadd_VhVh(e0, c0));
            const HVX_Vector uq1 = Q6_Vh_equals_Vhf(Q6_Vh_vadd_VhVh(e1, c0));
            HVX_Vector rp0       = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(r4, uq0), r3);
            HVX_Vector rp1       = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(r4, uq1), r3);
            rp0                  = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(rp0, uq0), r2);
            rp1                  = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(rp1, uq1), r2);
            rp0                  = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(rp0, uq0), r1);
            rp1                  = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(rp1, uq1), r1);
            rp0                  = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(rp0, uq0), r0);
            rp1                  = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(rp1, uq1), r0);
            const HVX_Vector rh0 = Q6_Vh_vsub_VhVh(Q6_Vhf_equals_Vh(rp0), v_exp14);
            const HVX_Vector rh1 = Q6_Vh_vsub_VhVh(Q6_Vhf_equals_Vh(rp1), v_exp14);
            const HVX_Vector n0  = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhfVhf(vzero, g0), e0, c0);
            const HVX_Vector n1  = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhfVhf(vzero, g1), e1, c0);
            const HVX_Vector s0  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(rh0, n0));
            const HVX_Vector s1  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(rh1, n1));
            const HVX_Vector sl0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(g0, s0));
            const HVX_Vector sl1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(g1, s1));
            d[i + 0u]            = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(sl0, u[i + 0u]));
            d[i + 1u]            = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(sl1, u[i + 1u]));
        }
    }
}

static __attribute__((noinline)) void oxn_hvx_w8a8_combine_3pass_swiglu(
        float * restrict acc_g, float * restrict acc_u,
        uint16_t * restrict dst0_fp16, uint16_t * restrict dst1_fp16,
        uint8_t *og0, uint8_t *og1, const uint8_t * restrict og2,
        const uint8_t * restrict ou0, const uint8_t * restrict ou1, const uint8_t * restrict ou2,
        const float * restrict act_scales_64,
        const float * restrict wt_scales_g, const float * restrict wt_scales_u,
        int first_kblk) {
    oxn_hvx_w8a8_combine_3pass_out(acc_g, dst0_fp16, dst1_fp16,
                                   og0, og1, og2, act_scales_64, wt_scales_g, first_kblk);
    oxn_hvx_w8a8_combine_3pass_out(acc_u, (uint16_t *)og0,
                                   dst1_fp16 ? (uint16_t *)og1 : NULL,
                                   ou0, ou1, ou2, act_scales_64, wt_scales_u, first_kblk);
    oxn_hvx_w8a8_swiglu_2tiles_fast(dst0_fp16, dst1_fp16, (const uint16_t *)og0, (const uint16_t *)og1);
}

static __attribute__((noinline)) void oxn_hvx_w8a8_combine_2pass_swiglu(
        float * restrict acc_g, float * restrict acc_u,
        uint16_t * restrict dst0_fp16, uint16_t * restrict dst1_fp16,
        uint8_t *og0, uint8_t *og1,
        const uint8_t * restrict ou0, const uint8_t * restrict ou1,
        const float * restrict act_scales_64,
        const float * restrict wt_scales_g, const float * restrict wt_scales_u,
        uint32_t shift, int first_kblk) {
    /* Inline both tight unroll_count(2) passes sharing pow2_s + as_hf (zero extra VTCM,
     * zero duplicate prep_act_scales_hf, zero sigmoid constants live during unpack/scale). */
    const HVX_Vector pow2_s = hvx_vec_splat_f32((float)(1u << shift));
    const HVX_Vector sg_qf  = Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(wt_scales_g), pow2_s);
    const HVX_Vector su_qf  = Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(wt_scales_u), pow2_s);
    const HVX_Vector v_sw_g = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(sg_qf, sg_qf));
    const HVX_Vector v_sw_u = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(su_qf, su_qf));
    const HVX_Vector as_hf  = hvx_w8a8_prep_act_scales_hf(act_scales_64);

    const HVX_Vector *pg0 = (const HVX_Vector *)og0;
    const HVX_Vector *pg1 = (const HVX_Vector *)og1;
    const HVX_Vector *pu0 = (const HVX_Vector *)ou0;
    const HVX_Vector *pu1 = (const HVX_Vector *)ou1;
    const HVX_Vector *ag  = (const HVX_Vector *)acc_g;
    const HVX_Vector *au  = (const HVX_Vector *)acc_u;
    HVX_Vector *d0 = (HVX_Vector *)dst0_fp16;
    HVX_Vector *d1 = (HVX_Vector *)dst1_fp16;
    HVX_Vector *u0 = (HVX_Vector *)og0;
    HVX_Vector *u1 = (HVX_Vector *)og1;

    if (first_kblk) {
        #pragma clang loop unroll_count(2)
        for (uint32_t g = 0; g < 8u; ++g) {
            HVX_Vector r0, r1, r2, r3;
            hvx_w8a8_2pass_4rows_qf32(pg0[g], pg1[g], v_sw_g, as_hf, g * 4u, &r0, &r1, &r2, &r3);
            d0[2u * g + 0u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(r1, r0));
            d0[2u * g + 1u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(r3, r2));
        }
        if (d1) {
            #pragma clang loop unroll_count(2)
            for (uint32_t g = 8u; g < 16u; ++g) {
                HVX_Vector r0, r1, r2, r3;
                const uint32_t g2 = g - 8u;
                hvx_w8a8_2pass_4rows_qf32(pg0[g], pg1[g], v_sw_g, as_hf, g * 4u, &r0, &r1, &r2, &r3);
                d1[2u * g2 + 0u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(r1, r0));
                d1[2u * g2 + 1u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(r3, r2));
            }
        }
        #pragma clang loop unroll_count(2)
        for (uint32_t g = 0; g < 8u; ++g) {
            HVX_Vector r0, r1, r2, r3;
            hvx_w8a8_2pass_4rows_qf32(pu0[g], pu1[g], v_sw_u, as_hf, g * 4u, &r0, &r1, &r2, &r3);
            u0[2u * g + 0u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(r1, r0));
            u0[2u * g + 1u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(r3, r2));
        }
        if (d1) {
            #pragma clang loop unroll_count(2)
            for (uint32_t g = 8u; g < 16u; ++g) {
                HVX_Vector r0, r1, r2, r3;
                const uint32_t g2 = g - 8u;
                hvx_w8a8_2pass_4rows_qf32(pu0[g], pu1[g], v_sw_u, as_hf, g * 4u, &r0, &r1, &r2, &r3);
                u1[2u * g2 + 0u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(r1, r0));
                u1[2u * g2 + 1u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(r3, r2));
            }
        }
    } else {
        #pragma clang loop unroll_count(2)
        for (uint32_t g = 0; g < 8u; ++g) {
            HVX_Vector r0, r1, r2, r3;
            const uint32_t m = g * 4u;
            hvx_w8a8_2pass_4rows_qf32(pg0[g], pg1[g], v_sw_g, as_hf, m, &r0, &r1, &r2, &r3);
            r0 = Q6_Vqf32_vadd_Vqf32Vqf32(r0, ag[m + 0u]);
            r1 = Q6_Vqf32_vadd_Vqf32Vqf32(r1, ag[m + 1u]);
            r2 = Q6_Vqf32_vadd_Vqf32Vqf32(r2, ag[m + 2u]);
            r3 = Q6_Vqf32_vadd_Vqf32Vqf32(r3, ag[m + 3u]);
            d0[2u * g + 0u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(r1, r0));
            d0[2u * g + 1u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(r3, r2));
        }
        if (d1) {
            #pragma clang loop unroll_count(2)
            for (uint32_t g = 8u; g < 16u; ++g) {
                HVX_Vector r0, r1, r2, r3;
                const uint32_t m  = g * 4u;
                const uint32_t g2 = g - 8u;
                hvx_w8a8_2pass_4rows_qf32(pg0[g], pg1[g], v_sw_g, as_hf, m, &r0, &r1, &r2, &r3);
                r0 = Q6_Vqf32_vadd_Vqf32Vqf32(r0, ag[m + 0u]);
                r1 = Q6_Vqf32_vadd_Vqf32Vqf32(r1, ag[m + 1u]);
                r2 = Q6_Vqf32_vadd_Vqf32Vqf32(r2, ag[m + 2u]);
                r3 = Q6_Vqf32_vadd_Vqf32Vqf32(r3, ag[m + 3u]);
                d1[2u * g2 + 0u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(r1, r0));
                d1[2u * g2 + 1u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(r3, r2));
            }
        }
        #pragma clang loop unroll_count(2)
        for (uint32_t g = 0; g < 8u; ++g) {
            HVX_Vector r0, r1, r2, r3;
            const uint32_t m = g * 4u;
            hvx_w8a8_2pass_4rows_qf32(pu0[g], pu1[g], v_sw_u, as_hf, m, &r0, &r1, &r2, &r3);
            r0 = Q6_Vqf32_vadd_Vqf32Vqf32(r0, au[m + 0u]);
            r1 = Q6_Vqf32_vadd_Vqf32Vqf32(r1, au[m + 1u]);
            r2 = Q6_Vqf32_vadd_Vqf32Vqf32(r2, au[m + 2u]);
            r3 = Q6_Vqf32_vadd_Vqf32Vqf32(r3, au[m + 3u]);
            u0[2u * g + 0u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(r1, r0));
            u0[2u * g + 1u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(r3, r2));
        }
        if (d1) {
            #pragma clang loop unroll_count(2)
            for (uint32_t g = 8u; g < 16u; ++g) {
                HVX_Vector r0, r1, r2, r3;
                const uint32_t m  = g * 4u;
                const uint32_t g2 = g - 8u;
                hvx_w8a8_2pass_4rows_qf32(pu0[g], pu1[g], v_sw_u, as_hf, m, &r0, &r1, &r2, &r3);
                r0 = Q6_Vqf32_vadd_Vqf32Vqf32(r0, au[m + 0u]);
                r1 = Q6_Vqf32_vadd_Vqf32Vqf32(r1, au[m + 1u]);
                r2 = Q6_Vqf32_vadd_Vqf32Vqf32(r2, au[m + 2u]);
                r3 = Q6_Vqf32_vadd_Vqf32Vqf32(r3, au[m + 3u]);
                u1[2u * g2 + 0u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(r1, r0));
                u1[2u * g2 + 1u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(r3, r2));
            }
        }
    }
    oxn_hvx_w8a8_swiglu_2tiles_fast(dst0_fp16, dst1_fp16, (const uint16_t *)og0, (const uint16_t *)og1);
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

/* Unscaled FWHT-64 butterfly: outputs 8 * FWHT64(x) in SF and folds |val| into *vmax.
 * Folding the exact 1/8 factor into act_scale saves 4 HVX ops per 64 elements AND eliminates
 * the separate amax re-read pass over dst4! */
static inline void hvx_fwht64_qf32_pair_unscaled(HVX_Vector * restrict dst_lo,
                                                 HVX_Vector * restrict dst_hi,
                                                 HVX_Vector * restrict vmax,
                                                 HVX_Vector a, HVX_Vector c,
                                                 HVX_Vector v_abs_mask) {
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
    *dst_lo = a_sf;
    *dst_hi = c_sf;
    HVX_Vector vm = Q6_Vw_vmax_VwVw(*vmax, Q6_V_vand_VV(a_sf, v_abs_mask));
    *vmax = Q6_Vw_vmax_VwVw(vm, Q6_V_vand_VV(c_sf, v_abs_mask));
}

static inline void hvx_quant_pack_4rows_inv(uint8_t * restrict dst_croutons,
                                            const float * restrict src_f32_4,
                                            const float inv_s[4],
                                            uint32_t g, uint32_t nkt, uint32_t src_stride_f32) {
    /* inv_s[r] = 127.0f / amax guarantees |val * inv_s| <= 127.0f, so +128.5f lies strictly
     * inside [1.5f, 255.5f] and truncates into [1, 255] with zero vmin/vmax clamps needed! */
    const HVX_Vector v_128_5 = hvx_vec_splat_f32(128.5f);
    const HVX_Vector *r0 = (const HVX_Vector *)(src_f32_4 + (size_t)0u * src_stride_f32);
    const HVX_Vector *r1 = (const HVX_Vector *)(src_f32_4 + (size_t)1u * src_stride_f32);
    const HVX_Vector *r2 = (const HVX_Vector *)(src_f32_4 + (size_t)2u * src_stride_f32);
    const HVX_Vector *r3 = (const HVX_Vector *)(src_f32_4 + (size_t)3u * src_stride_f32);
    const HVX_Vector s0 = hvx_vec_splat_f32(inv_s[0]);
    const HVX_Vector s1 = hvx_vec_splat_f32(inv_s[1]);
    const HVX_Vector s2 = hvx_vec_splat_f32(inv_s[2]);
    const HVX_Vector s3 = hvx_vec_splat_f32(inv_s[3]);

    for (uint32_t kt = 0; kt < nkt; ++kt) {
        HVX_Vector q0 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(r0[kt], s0), v_128_5)));
        HVX_Vector q1 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(r1[kt], s1), v_128_5)));
        HVX_Vector q2 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(r2[kt], s2), v_128_5)));
        HVX_Vector q3 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(r3[kt], s3), v_128_5)));

        HVX_Vector packed = Q6_V_vor_VV(
            Q6_V_vor_VV(q0, Q6_Vw_vasl_VwR(q1, 8)),
            Q6_V_vor_VV(Q6_Vw_vasl_VwR(q2, 16), Q6_Vw_vasl_VwR(q3, 24)));

        HVX_Vector *dst_tile = (HVX_Vector *)(dst_croutons + (size_t)kt * OXN_W8A8_ACT_BYTES);
        dst_tile[g] = packed;
    }
}

/* Phase A worker: unpack FP16 (row-major or HMX tiles) + optional FWHT-64 + quant_pack_4rows.
 * Parallelizes across all R64 * 16 row-quads with zero shared writes!
 * Computes per-row amax on the fly (eliminating the second pass over dst4) and folds the
 * 1/8 FWHT-64 factor directly into act_scales! */
struct w8a8_prep_job {
    const uint16_t *x_raw;
    uint32_t x_stride_tiles;
    float          *x_f32;
    uint8_t        *act_ub_kb;
    float          *act_scales_kb;
    uint32_t       *bias_dst;
    const uint8_t  *bias_wt;
    uint32_t        bias_cols;
    uint32_t        bias_rec_b;
    uint32_t        bias_off;
    int             bias_two_pass;
    uint32_t        bias_shift;
    uint32_t        R32;        /* actual 32-row tiles in this block (1 .. 2*R64) */
    uint32_t        R64;
    uint32_t        K_blk;
    uint32_t        nkt_blk;
    uint32_t        n_slots;    /* number of per-thread x_f32 slots */
    int             x_tiles;
    int             nonneg;
    int             use_fwht;
    int             static_split;
    atomic_uint     next_quad;
    atomic_uint     next_bias;
};

/* Prebuild 256B-aligned per-column HMX bias tables via 1-cycle HVX vmem stores. */
static inline void oxn_hvx_w8a8_build_bias_cols(uint32_t * restrict dst_bias,
                                                const uint8_t * restrict wt_recs,
                                                uint32_t cols, uint32_t rec_b, uint32_t bias_off,
                                                int two_pass, uint32_t shift,
                                                uint32_t tid, uint32_t nw,
                                                atomic_uint *next_col) {
    if (two_pass) {
        const HVX_Vector s0 = Q6_V_vsplat_R((int32_t)fp16_pow2_bits(9 - (int32_t)shift));
        const HVX_Vector s1 = Q6_V_vsplat_R((int32_t)fp16_pow2_bits(1 - (int32_t)shift));
        for (uint32_t idx = tid;; idx += nw) {
            const uint32_t c = next_col
                ? atomic_fetch_add_explicit(next_col, 1u, memory_order_relaxed)
                : idx;
            if (c >= cols) break;
            const HVX_Vector bi = hvx_vmem(wt_recs + (size_t)c * rec_b + bias_off);
            HVX_Vector *b = (HVX_Vector *)(dst_bias + (size_t)c * 128u);
            b[0] = s0; b[1] = bi;
            b[2] = s1; b[3] = bi;
        }
    } else {
        const HVX_Vector s0 = Q6_V_vsplat_R((int32_t)fp16_pow2_bits(9));
        const HVX_Vector s1 = Q6_V_vsplat_R((int32_t)fp16_pow2_bits(1));
        const HVX_Vector s2 = Q6_V_vsplat_R((int32_t)fp16_pow2_bits(-7));
        for (uint32_t idx = tid;; idx += nw) {
            const uint32_t c = next_col
                ? atomic_fetch_add_explicit(next_col, 1u, memory_order_relaxed)
                : idx;
            if (c >= cols) break;
            const HVX_Vector bi = hvx_vmem(wt_recs + (size_t)c * rec_b + bias_off);
            HVX_Vector *b = (HVX_Vector *)(dst_bias + (size_t)c * 192u);
            b[0] = s0; b[1] = bi;
            b[2] = s1; b[3] = bi;
            b[4] = s2; b[5] = bi;
        }
    }
}

struct w8a8_bias_job {
    uint32_t      *dst;
    const uint8_t *wt_recs;
    uint32_t       cols;
    uint32_t       rec_b;
    uint32_t       bias_off;
    int            two_pass;
    uint32_t       shift;
    int            static_split;
    atomic_uint    next_col;
};

static __attribute__((noinline)) void oxn_hvx_w8a8_build_bias_worker(void *arg, uint32_t tid, uint32_t nw) {
    struct w8a8_bias_job *j = (struct w8a8_bias_job *)arg;
    oxn_hvx_w8a8_build_bias_cols(j->dst, j->wt_recs, j->cols, j->rec_b, j->bias_off,
                                 j->two_pass, j->shift, tid, nw,
                                 j->static_split ? NULL : &j->next_col);
}

/* Wave 11B 64-wide Vhf/qf16 FWHT-64 + 2-K-tile quantize-pack (2.5x faster Phase A!):
 *   - Butterflies TWO rows x 64 FP16 elements simultaneously via 7-bit cyclic vdeal(-2)!
 *   - Scales by 1/8 = 0.125 at stage 3 (prevents FP16 overflow AND normalizes 1/sqrt(64)).
 *   - Packs 4 rows x 64 elements -> 2 activation.ub croutons in 21 HVX ops (vs 60 in FP32)! */
static inline float hvx_hmax_abs_f16_to_f32(HVX_Vector v_abs_h) {
    v_abs_h = Q6_Vuh_vmax_VuhVuh(v_abs_h, Q6_V_vror_VR(v_abs_h, 64));
    v_abs_h = Q6_Vuh_vmax_VuhVuh(v_abs_h, Q6_V_vror_VR(v_abs_h, 32));
    v_abs_h = Q6_Vuh_vmax_VuhVuh(v_abs_h, Q6_V_vror_VR(v_abs_h, 16));
    v_abs_h = Q6_Vuh_vmax_VuhVuh(v_abs_h, Q6_V_vror_VR(v_abs_h, 8));
    v_abs_h = Q6_Vuh_vmax_VuhVuh(v_abs_h, Q6_V_vror_VR(v_abs_h, 4));
    v_abs_h = Q6_Vuh_vmax_VuhVuh(v_abs_h, Q6_V_vror_VR(v_abs_h, 2));
    const HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(v_abs_h, Q6_Vh_vsplat_R(0x3C00));
    return hvx_vec_get_f32(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p)));
}

static inline uint16_t f32_to_f16_scalar_pos(float x) {
    /* Fast IEEE-754 float32 -> positive normal FP16 (used only for 4 scalar inv_s per quad) */
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    int32_t exp = (int32_t)((u >> 23) & 0xffu) - 127 + 15;
    uint32_t man = (u >> 13) & 0x3ffu;
    if (exp <= 0) return 0u;
    if (exp >= 31) return 0x7bffu;
    return (uint16_t)(((uint32_t)exp << 10) | man);
}

/* Interleave pairs of positive f32 divisions across independent chains (p2, p3). */
static inline void w8a8_f32_div2_pos(float num0, float num1, float den0, float den1,
                                     float *out0, float *out1) {
    uint32_t nb0, nb1, db0, db1, y0, y1;
    memcpy(&nb0, &num0, 4); memcpy(&nb1, &num1, 4);
    memcpy(&db0, &den0, 4); memcpy(&db1, &den1, 4);
    uint32_t one = 0x3f800000u;
    uint32_t q0, q1, ud0, ud1, un0, un1, e0, e1, t0, t1, r0, r1;
    asm(
        "{\n\t"
        "  %0, p2 = sfrecipa(%[n0], %[d0])\n\t"
        "  %1, p3 = sfrecipa(%[n1], %[d1])\n\t"
        "}\n\t"
        "{\n\t"
        "  %2 = sffixupd(%[n0], %[d0])\n\t"
        "  %3 = sffixupd(%[n1], %[d1])\n\t"
        "}\n\t"
        "{\n\t"
        "  %4 = sffixupn(%[n0], %[d0])\n\t"
        "  %5 = sffixupn(%[n1], %[d1])\n\t"
        "  %6 = %[one]\n\t"
        "  %7 = %[one]\n\t"
        "}\n\t"
        "{\n\t"
        "  %6 -= sfmpy(%2, %0):lib\n\t"
        "  %7 -= sfmpy(%3, %1):lib\n\t"
        "  %8 = %[one]\n\t"
        "  %9 = %[one]\n\t"
        "}\n\t"
        "{\n\t"
        "  %0 += sfmpy(%6, %0):lib\n\t"
        "  %1 += sfmpy(%7, %1):lib\n\t"
        "  %[y0] = #0\n\t"
        "  %[y1] = #0\n\t"
        "}\n\t"
        "{\n\t"
        "  %[y0] += sfmpy(%4, %0):lib\n\t"
        "  %[y1] += sfmpy(%5, %1):lib\n\t"
        "}\n\t"
        "{\n\t"
        "  %8 -= sfmpy(%2, %0):lib\n\t"
        "  %9 -= sfmpy(%3, %1):lib\n\t"
        "}\n\t"
        "{\n\t"
        "  %0 += sfmpy(%8, %0):lib\n\t"
        "  %1 += sfmpy(%9, %1):lib\n\t"
        "  %10 = %4\n\t"
        "  %11 = %5\n\t"
        "}\n\t"
        "{\n\t"
        "  %10 -= sfmpy(%2, %[y0]):lib\n\t"
        "  %11 -= sfmpy(%3, %[y1]):lib\n\t"
        "}\n\t"
        "{\n\t"
        "  %[y0] += sfmpy(%10, %0):lib\n\t"
        "  %[y1] += sfmpy(%11, %1):lib\n\t"
        "}\n\t"
        "{\n\t"
        "  %4 -= sfmpy(%[y0], %2):lib\n\t"
        "  %5 -= sfmpy(%[y1], %3):lib\n\t"
        "}\n\t"
        "{\n\t"
        "  %[y0] += sfmpy(%4, %0, p2):scale\n\t"
        "  %[y1] += sfmpy(%5, %1, p3):scale\n\t"
        "}\n\t"
        : "=&r"(q0), "=&r"(q1), "=&r"(ud0), "=&r"(ud1), "=&r"(un0), "=&r"(un1),
          "=&r"(e0), "=&r"(e1), "=&r"(t0), "=&r"(t1), "=&r"(r0), "=&r"(r1),
          [y0] "=&r"(y0), [y1] "=&r"(y1)
        : [n0] "r"(nb0), [n1] "r"(nb1), [d0] "r"(db0), [d1] "r"(db1), [one] "r"(one)
        : "p2", "p3"
    );
    memcpy(out0, &y0, 4);
    memcpy(out1, &y1, 4);
}

static inline __attribute__((always_inline)) void oxn_hvx_w8a8_compute_4_scales_hf(
        HVX_Vector vm0, HVX_Vector vm1, HVX_Vector vm2, HVX_Vector vm3,
        int nonneg, uint16_t inv_s_hf[4], float sc4[4]) {
    /* 4-way interleaved horizontal max over 64 FP16 magnitude lanes */
    vm0 = Q6_Vuh_vmax_VuhVuh(vm0, Q6_V_vror_VR(vm0, 64));
    vm1 = Q6_Vuh_vmax_VuhVuh(vm1, Q6_V_vror_VR(vm1, 64));
    vm2 = Q6_Vuh_vmax_VuhVuh(vm2, Q6_V_vror_VR(vm2, 64));
    vm3 = Q6_Vuh_vmax_VuhVuh(vm3, Q6_V_vror_VR(vm3, 64));
    vm0 = Q6_Vuh_vmax_VuhVuh(vm0, Q6_V_vror_VR(vm0, 32));
    vm1 = Q6_Vuh_vmax_VuhVuh(vm1, Q6_V_vror_VR(vm1, 32));
    vm2 = Q6_Vuh_vmax_VuhVuh(vm2, Q6_V_vror_VR(vm2, 32));
    vm3 = Q6_Vuh_vmax_VuhVuh(vm3, Q6_V_vror_VR(vm3, 32));
    vm0 = Q6_Vuh_vmax_VuhVuh(vm0, Q6_V_vror_VR(vm0, 16));
    vm1 = Q6_Vuh_vmax_VuhVuh(vm1, Q6_V_vror_VR(vm1, 16));
    vm2 = Q6_Vuh_vmax_VuhVuh(vm2, Q6_V_vror_VR(vm2, 16));
    vm3 = Q6_Vuh_vmax_VuhVuh(vm3, Q6_V_vror_VR(vm3, 16));
    vm0 = Q6_Vuh_vmax_VuhVuh(vm0, Q6_V_vror_VR(vm0, 8));
    vm1 = Q6_Vuh_vmax_VuhVuh(vm1, Q6_V_vror_VR(vm1, 8));
    vm2 = Q6_Vuh_vmax_VuhVuh(vm2, Q6_V_vror_VR(vm2, 8));
    vm3 = Q6_Vuh_vmax_VuhVuh(vm3, Q6_V_vror_VR(vm3, 8));
    vm0 = Q6_Vuh_vmax_VuhVuh(vm0, Q6_V_vror_VR(vm0, 4));
    vm1 = Q6_Vuh_vmax_VuhVuh(vm1, Q6_V_vror_VR(vm1, 4));
    vm2 = Q6_Vuh_vmax_VuhVuh(vm2, Q6_V_vror_VR(vm2, 4));
    vm3 = Q6_Vuh_vmax_VuhVuh(vm3, Q6_V_vror_VR(vm3, 4));
    vm0 = Q6_Vuh_vmax_VuhVuh(vm0, Q6_V_vror_VR(vm0, 2));
    vm1 = Q6_Vuh_vmax_VuhVuh(vm1, Q6_V_vror_VR(vm1, 2));
    vm2 = Q6_Vuh_vmax_VuhVuh(vm2, Q6_V_vror_VR(vm2, 2));
    vm3 = Q6_Vuh_vmax_VuhVuh(vm3, Q6_V_vror_VR(vm3, 2));

    /* Pack [m0,m0,m1,m1,m2,m2,m3,m3] -> single vmpy+Vsf gives [m0,m1,m2,m3] in FP32 lanes 0..3 */
    const HVX_Vector v01 = Q6_V_lo_W(Q6_W_vshuff_VVR(vm1, vm0, -4));
    const HVX_Vector v23 = Q6_V_lo_W(Q6_W_vshuff_VVR(vm3, vm2, -4));
    const HVX_Vector v0123 = Q6_V_lo_W(Q6_W_vshuff_VVR(v23, v01, -8));
    const HVX_VectorPair mp = Q6_Wqf32_vmpy_VhfVhf(v0123, Q6_Vh_vsplat_R(0x3C00));
    const HVX_Vector v_amax = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(mp));
    float __attribute__((aligned(128))) abuf[32];
    *((HVX_Vector *)abuf) = v_amax;
    const float amax[4] = { abuf[0], abuf[1], abuf[2], abuf[3] };
    const float num = nonneg ? 254.9f : 126.9f;
    float den[4], inv_s[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        den[r] = (amax[r] > 1e-30f) ? amax[r] : 1.0f;
    }
    w8a8_f32_div2_pos(num, num, den[0], den[1], &inv_s[0], &inv_s[1]);
    w8a8_f32_div2_pos(num, num, den[2], den[3], &inv_s[2], &inv_s[3]);
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (inv_s[r] > 65000.0f) inv_s[r] = 65000.0f;
    }
    float rec[4];
    w8a8_f32_div2_pos(1.0f, 1.0f, inv_s[0], inv_s[1], &rec[0], &rec[1]);
    w8a8_f32_div2_pos(1.0f, 1.0f, inv_s[2], inv_s[3], &rec[2], &rec[3]);
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (amax[r] > 1e-30f) {
            inv_s_hf[r] = f32_to_f16_scalar_pos(inv_s[r]);
            sc4[r] = rec[r];
        } else {
            inv_s_hf[r] = 0u;
            sc4[r] = 0.0f;
        }
    }
}

static inline void hvx_fwht64_hf_2rows(HVX_Vector * restrict out_even,
                                       HVX_Vector * restrict out_odd,
                                       HVX_Vector * restrict vm_e,
                                       HVX_Vector * restrict vm_o,
                                       HVX_Vector v0, HVX_Vector v1,
                                       HVX_Vector v_inv8_h, HVX_Vector v_abs16) {
    /* v0=[e0,o0,...,e31,o31], v1=[e32,o32,...,e63,o63] -> vdeal(-2) gives lo=e[0..63], hi=o[0..63] */
    HVX_VectorPair d = Q6_W_vdeal_VVR(v1, v0, -2);
    /* Stage 0 (Vhf -> Vqf16) */
    d = Q6_W_vdeal_VVR(Q6_V_hi_W(d), Q6_V_lo_W(d), -2);
    HVX_Vector a = Q6_Vqf16_vadd_VhfVhf(Q6_V_lo_W(d), Q6_V_hi_W(d));
    HVX_Vector c = Q6_Vqf16_vsub_VhfVhf(Q6_V_lo_W(d), Q6_V_hi_W(d));
    /* Stages 1..2 (Vqf16) */
    #pragma unroll(2)
    for (int st = 0; st < 2; ++st) {
        d = Q6_W_vdeal_VVR(c, a, -2);
        a = Q6_Vqf16_vadd_Vqf16Vqf16(Q6_V_lo_W(d), Q6_V_hi_W(d));
        c = Q6_Vqf16_vsub_Vqf16Vqf16(Q6_V_lo_W(d), Q6_V_hi_W(d));
    }
    /* Mid-stage 1/8 normalization (exact 1/sqrt(64) and prevents FP16 overflow!) */
    a = Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vqf16(a), v_inv8_h);
    c = Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vqf16(c), v_inv8_h);
    /* Stages 3..5 (Vqf16) */
    #pragma unroll(3)
    for (int st = 0; st < 3; ++st) {
        d = Q6_W_vdeal_VVR(c, a, -2);
        a = Q6_Vqf16_vadd_Vqf16Vqf16(Q6_V_lo_W(d), Q6_V_hi_W(d));
        c = Q6_Vqf16_vsub_Vqf16Vqf16(Q6_V_lo_W(d), Q6_V_hi_W(d));
    }
    /* Final vdeal(-2) restores lo=fwht64(e)[0..63], hi=fwht64(o)[0..63] */
    d = Q6_W_vdeal_VVR(Q6_Vhf_equals_Vqf16(c), Q6_Vhf_equals_Vqf16(a), -2);
    const HVX_Vector ve = Q6_V_lo_W(d);
    const HVX_Vector vo = Q6_V_hi_W(d);
    *out_even = ve;
    *out_odd  = vo;
    *vm_e = Q6_Vuh_vmax_VuhVuh(*vm_e, Q6_V_vand_VV(ve, v_abs16));
    *vm_o = Q6_Vuh_vmax_VuhVuh(*vm_o, Q6_V_vand_VV(vo, v_abs16));
}

static inline void hvx_quant_pack_4rows_hf_inv(uint8_t * restrict dst_croutons,
                                               const uint16_t * restrict src_hf_4,
                                               const uint16_t inv_s_hf[4],
                                               uint32_t g, uint32_t nb64, uint32_t K_blk, int nonneg) {
    /* FP16 zero point plus 0.5 for conversion by truncation. */
    const HVX_Vector offset = Q6_Vh_vsplat_R(nonneg ? 0x3800 : 0x5804);
    const HVX_Vector *r0 = (const HVX_Vector *)(src_hf_4 + (size_t)0u * K_blk);
    const HVX_Vector *r1 = (const HVX_Vector *)(src_hf_4 + (size_t)1u * K_blk);
    const HVX_Vector *r2 = (const HVX_Vector *)(src_hf_4 + (size_t)2u * K_blk);
    const HVX_Vector *r3 = (const HVX_Vector *)(src_hf_4 + (size_t)3u * K_blk);
    const HVX_Vector s0 = Q6_Vh_vsplat_R(inv_s_hf[0]);
    const HVX_Vector s1 = Q6_Vh_vsplat_R(inv_s_hf[1]);
    const HVX_Vector s2 = Q6_Vh_vsplat_R(inv_s_hf[2]);
    const HVX_Vector s3 = Q6_Vh_vsplat_R(inv_s_hf[3]);

    uint32_t b = 0;
    for (; b + 1u < nb64; b += 2u) {
        const HVX_Vector a0 = Q6_Vqf16_vmpy_VhfVhf(r0[b], s0);
        const HVX_Vector a1 = Q6_Vqf16_vmpy_VhfVhf(r1[b], s1);
        const HVX_Vector a2 = Q6_Vqf16_vmpy_VhfVhf(r2[b], s2);
        const HVX_Vector a3 = Q6_Vqf16_vmpy_VhfVhf(r3[b], s3);
        const HVX_Vector c0 = Q6_Vqf16_vmpy_VhfVhf(r0[b + 1u], s0);
        const HVX_Vector c1 = Q6_Vqf16_vmpy_VhfVhf(r1[b + 1u], s1);
        const HVX_Vector c2 = Q6_Vqf16_vmpy_VhfVhf(r2[b + 1u], s2);
        const HVX_Vector c3 = Q6_Vqf16_vmpy_VhfVhf(r3[b + 1u], s3);
        const HVX_Vector qa0 = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(a0, offset)));
        const HVX_Vector qa1 = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(a1, offset)));
        const HVX_Vector qa2 = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(a2, offset)));
        const HVX_Vector qa3 = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(a3, offset)));
        const HVX_Vector qc0 = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(c0, offset)));
        const HVX_Vector qc1 = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(c1, offset)));
        const HVX_Vector qc2 = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(c2, offset)));
        const HVX_Vector qc3 = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(c3, offset)));
        const HVX_VectorPair pka = Q6_W_vshuff_VVR(Q6_Vb_vshuffe_VbVb(qa3, qa2), Q6_Vb_vshuffe_VbVb(qa1, qa0), -2);
        const HVX_VectorPair pkc = Q6_W_vshuff_VVR(Q6_Vb_vshuffe_VbVb(qc3, qc2), Q6_Vb_vshuffe_VbVb(qc1, qc0), -2);
        ((HVX_Vector *)(dst_croutons + (size_t)(2u * b + 0u) * OXN_W8A8_ACT_BYTES))[g] = Q6_V_lo_W(pka);
        ((HVX_Vector *)(dst_croutons + (size_t)(2u * b + 1u) * OXN_W8A8_ACT_BYTES))[g] = Q6_V_hi_W(pka);
        ((HVX_Vector *)(dst_croutons + (size_t)(2u * b + 2u) * OXN_W8A8_ACT_BYTES))[g] = Q6_V_lo_W(pkc);
        ((HVX_Vector *)(dst_croutons + (size_t)(2u * b + 3u) * OXN_W8A8_ACT_BYTES))[g] = Q6_V_hi_W(pkc);
    }
    for (; b < nb64; ++b) {
        const HVX_Vector q0 = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(r0[b], s0), offset)));
        const HVX_Vector q1 = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(r1[b], s1), offset)));
        const HVX_Vector q2 = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(r2[b], s2), offset)));
        const HVX_Vector q3 = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(r3[b], s3), offset)));
        const HVX_VectorPair pk = Q6_W_vshuff_VVR(Q6_Vb_vshuffe_VbVb(q3, q2), Q6_Vb_vshuffe_VbVb(q1, q0), -2);
        ((HVX_Vector *)(dst_croutons + (size_t)(2u * b + 0u) * OXN_W8A8_ACT_BYTES))[g] = Q6_V_lo_W(pk);
        ((HVX_Vector *)(dst_croutons + (size_t)(2u * b + 1u) * OXN_W8A8_ACT_BYTES))[g] = Q6_V_hi_W(pk);
    }
}

static __attribute__((noinline)) void w8a8_prep_worker(void *arg, uint32_t tid, uint32_t nw) {
    struct w8a8_prep_job *j = (struct w8a8_prep_job *)arg;
    if (j->bias_dst) {
        oxn_hvx_w8a8_build_bias_cols(j->bias_dst, j->bias_wt, j->bias_cols,
                                     j->bias_rec_b, j->bias_off, j->bias_two_pass, j->bias_shift,
                                     tid, nw, j->static_split ? NULL : &j->next_bias);
    }
    const uint32_t total_quads = j->R64 * 16u;
    const uint32_t K_blk       = j->K_blk;
    const uint32_t nkt_blk     = j->nkt_blk;
    const uint32_t nb64        = K_blk / 64u;
    const uint32_t real_rows   = j->R32 * 32u;
    const HVX_Vector v_one_h    = Q6_Vh_vsplat_R(0x3C00);
    const HVX_Vector v_inv8_h   = Q6_Vh_vsplat_R(0x3000); /* 0.125 in FP16 */
    const HVX_Vector v_abs16    = Q6_Vh_vsplat_R(0x7FFF);
    const HVX_Vector v_abs_mask = Q6_V_vsplat_R(0x7FFFFFFFu);
    const float scale_mul       = j->use_fwht ? (1.0f / (127.0f * 8.0f)) : (1.0f / 127.0f);
    /* Per-thread 4-row scratch (reused as 4*K_blk FP16 on the 64-wide Vhf fast path!) */
    const uint32_t slot = (tid < j->n_slots) ? tid : (j->n_slots - 1u);
    float *dst4         = j->x_f32 + (size_t)slot * 4u * K_blk;

    /* Dedicated workers have equal-cost quads. T0 participation still
     * needs dynamic assignment because it joins after issuing DMA. */
    for (uint32_t idx = tid;; idx += nw) {
        const uint32_t q = j->static_split ? idx
            : atomic_fetch_add_explicit(&j->next_quad, 1u, memory_order_relaxed);
        if (q >= total_quads) break;

        const uint32_t r64 = q >> 4;
        const uint32_t g   = q & 15u;
        const uint32_t m0  = r64 * 64u + g * 4u;

        if (m0 >= real_rows) {
            /* Trailing padding rows when T % 64 == 32: emit the activation zero point */
            float *sc4 = j->act_scales_kb + m0;
            sc4[0] = 0.0f; sc4[1] = 0.0f; sc4[2] = 0.0f; sc4[3] = 0.0f;
            const HVX_Vector padding = Q6_Vb_vsplat_R(j->nonneg ? 0 : 128);
            uint8_t *dst_cr = j->act_ub_kb + (size_t)r64 * nkt_blk * OXN_W8A8_ACT_BYTES;
            for (uint32_t kt = 0; kt < nkt_blk; ++kt) {
                ((HVX_Vector *)(dst_cr + (size_t)kt * OXN_W8A8_ACT_BYTES))[g] = padding;
            }
            continue;
        }

        if (j->x_tiles) {
            if (!j->use_fwht && nb64 == 1u) {
                /* Fast register-resident K_blk=64 path (zero VTCM round-trip via x_f32!). */
                const uint32_t r32 = m0 >> 5;
                const uint32_t p0  = (m0 & 31u) >> 1;
                const uint16_t *tbase = j->x_raw + (size_t)r32 * j->x_stride_tiles * OXN_TILE_ELMS;
                const HVX_Vector zero = Q6_V_vzero();
                const HVX_VectorPair d0 = Q6_W_vdeal_VVR(
                    hvx_vmem(tbase + 1u * OXN_TILE_ELMS + (size_t)p0 * 64u),
                    hvx_vmem(tbase + 0u * OXN_TILE_ELMS + (size_t)p0 * 64u), -2);
                const HVX_VectorPair d1 = Q6_W_vdeal_VVR(
                    hvx_vmem(tbase + 1u * OXN_TILE_ELMS + (size_t)(p0 + 1u) * 64u),
                    hvx_vmem(tbase + 0u * OXN_TILE_ELMS + (size_t)(p0 + 1u) * 64u), -2);
                HVX_Vector r0 = Q6_V_lo_W(d0), r1 = Q6_V_hi_W(d0);
                HVX_Vector r2 = Q6_V_lo_W(d1), r3 = Q6_V_hi_W(d1);
                if (j->nonneg) {
                    r0 = Q6_Vh_vmax_VhVh(r0, zero); r1 = Q6_Vh_vmax_VhVh(r1, zero);
                    r2 = Q6_Vh_vmax_VhVh(r2, zero); r3 = Q6_Vh_vmax_VhVh(r3, zero);
                }
                const HVX_Vector vm0 = Q6_V_vand_VV(r0, v_abs16);
                const HVX_Vector vm1 = Q6_V_vand_VV(r1, v_abs16);
                const HVX_Vector vm2 = Q6_V_vand_VV(r2, v_abs16);
                const HVX_Vector vm3 = Q6_V_vand_VV(r3, v_abs16);
                uint16_t inv_s_hf[4];
                float *sc4 = j->act_scales_kb + m0;
                oxn_hvx_w8a8_compute_4_scales_hf(vm0, vm1, vm2, vm3, j->nonneg, inv_s_hf, sc4);
                const HVX_Vector offset = Q6_Vh_vsplat_R(j->nonneg ? 0x3800 : 0x5804);
                const HVX_Vector q0 = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(r0, Q6_Vh_vsplat_R(inv_s_hf[0])), offset)));
                const HVX_Vector q1 = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(r1, Q6_Vh_vsplat_R(inv_s_hf[1])), offset)));
                const HVX_Vector q2 = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(r2, Q6_Vh_vsplat_R(inv_s_hf[2])), offset)));
                const HVX_Vector q3 = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(r3, Q6_Vh_vsplat_R(inv_s_hf[3])), offset)));
                const HVX_VectorPair pk = Q6_W_vshuff_VVR(Q6_Vb_vshuffe_VbVb(q3, q2), Q6_Vb_vshuffe_VbVb(q1, q0), -2);
                uint8_t *dst_cr = j->act_ub_kb + (size_t)r64 * nkt_blk * OXN_W8A8_ACT_BYTES;
                ((HVX_Vector *)(dst_cr + 0u * OXN_W8A8_ACT_BYTES))[g] = Q6_V_lo_W(pk);
                ((HVX_Vector *)(dst_cr + 1u * OXN_W8A8_ACT_BYTES))[g] = Q6_V_hi_W(pk);
                continue;
            }
            if (!j->use_fwht && nb64 == 2u) {
                /* Fast register-resident K_blk=128 path (zero VTCM round-trip via x_f32!). */
                const uint32_t r32 = m0 >> 5;
                const uint32_t p0  = (m0 & 31u) >> 1;
                const uint16_t *tbase = j->x_raw + (size_t)r32 * j->x_stride_tiles * OXN_TILE_ELMS;
                const HVX_Vector zero = Q6_V_vzero();
                HVX_Vector r0_0, r0_1, r1_0, r1_1, r2_0, r2_1, r3_0, r3_1;
                HVX_Vector vmh[4];
                {
                    const HVX_VectorPair d0 = Q6_W_vdeal_VVR(
                        hvx_vmem(tbase + 1u * OXN_TILE_ELMS + (size_t)p0 * 64u),
                        hvx_vmem(tbase + 0u * OXN_TILE_ELMS + (size_t)p0 * 64u), -2);
                    const HVX_VectorPair d1 = Q6_W_vdeal_VVR(
                        hvx_vmem(tbase + 3u * OXN_TILE_ELMS + (size_t)p0 * 64u),
                        hvx_vmem(tbase + 2u * OXN_TILE_ELMS + (size_t)p0 * 64u), -2);
                    r0_0 = Q6_V_lo_W(d0); r1_0 = Q6_V_hi_W(d0);
                    r0_1 = Q6_V_lo_W(d1); r1_1 = Q6_V_hi_W(d1);
                    if (j->nonneg) {
                        r0_0 = Q6_Vh_vmax_VhVh(r0_0, zero); r1_0 = Q6_Vh_vmax_VhVh(r1_0, zero);
                        r0_1 = Q6_Vh_vmax_VhVh(r0_1, zero); r1_1 = Q6_Vh_vmax_VhVh(r1_1, zero);
                    }
                    vmh[0] = Q6_Vuh_vmax_VuhVuh(Q6_V_vand_VV(r0_0, v_abs16), Q6_V_vand_VV(r0_1, v_abs16));
                    vmh[1] = Q6_Vuh_vmax_VuhVuh(Q6_V_vand_VV(r1_0, v_abs16), Q6_V_vand_VV(r1_1, v_abs16));
                }
                {
                    const uint32_t p1 = p0 + 1u;
                    const HVX_VectorPair d0 = Q6_W_vdeal_VVR(
                        hvx_vmem(tbase + 1u * OXN_TILE_ELMS + (size_t)p1 * 64u),
                        hvx_vmem(tbase + 0u * OXN_TILE_ELMS + (size_t)p1 * 64u), -2);
                    const HVX_VectorPair d1 = Q6_W_vdeal_VVR(
                        hvx_vmem(tbase + 3u * OXN_TILE_ELMS + (size_t)p1 * 64u),
                        hvx_vmem(tbase + 2u * OXN_TILE_ELMS + (size_t)p1 * 64u), -2);
                    r2_0 = Q6_V_lo_W(d0); r3_0 = Q6_V_hi_W(d0);
                    r2_1 = Q6_V_lo_W(d1); r3_1 = Q6_V_hi_W(d1);
                    if (j->nonneg) {
                        r2_0 = Q6_Vh_vmax_VhVh(r2_0, zero); r3_0 = Q6_Vh_vmax_VhVh(r3_0, zero);
                        r2_1 = Q6_Vh_vmax_VhVh(r2_1, zero); r3_1 = Q6_Vh_vmax_VhVh(r3_1, zero);
                    }
                    vmh[2] = Q6_Vuh_vmax_VuhVuh(Q6_V_vand_VV(r2_0, v_abs16), Q6_V_vand_VV(r2_1, v_abs16));
                    vmh[3] = Q6_Vuh_vmax_VuhVuh(Q6_V_vand_VV(r3_0, v_abs16), Q6_V_vand_VV(r3_1, v_abs16));
                }
                uint16_t inv_s_hf[4];
                float *sc4 = j->act_scales_kb + m0;
                oxn_hvx_w8a8_compute_4_scales_hf(vmh[0], vmh[1], vmh[2], vmh[3], j->nonneg, inv_s_hf, sc4);
                const HVX_Vector offset = Q6_Vh_vsplat_R(j->nonneg ? 0x3800 : 0x5804);
                const HVX_Vector s0 = Q6_Vh_vsplat_R(inv_s_hf[0]);
                const HVX_Vector s1 = Q6_Vh_vsplat_R(inv_s_hf[1]);
                const HVX_Vector s2 = Q6_Vh_vsplat_R(inv_s_hf[2]);
                const HVX_Vector s3 = Q6_Vh_vsplat_R(inv_s_hf[3]);
                uint8_t *dst_cr = j->act_ub_kb + (size_t)r64 * nkt_blk * OXN_W8A8_ACT_BYTES;
                {
                    const HVX_Vector q0 = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(r0_0, s0), offset)));
                    const HVX_Vector q1 = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(r1_0, s1), offset)));
                    const HVX_Vector q2 = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(r2_0, s2), offset)));
                    const HVX_Vector q3 = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(r3_0, s3), offset)));
                    const HVX_VectorPair pk = Q6_W_vshuff_VVR(Q6_Vb_vshuffe_VbVb(q3, q2), Q6_Vb_vshuffe_VbVb(q1, q0), -2);
                    ((HVX_Vector *)(dst_cr + 0u * OXN_W8A8_ACT_BYTES))[g] = Q6_V_lo_W(pk);
                    ((HVX_Vector *)(dst_cr + 1u * OXN_W8A8_ACT_BYTES))[g] = Q6_V_hi_W(pk);
                }
                {
                    const HVX_Vector q0 = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(r0_1, s0), offset)));
                    const HVX_Vector q1 = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(r1_1, s1), offset)));
                    const HVX_Vector q2 = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(r2_1, s2), offset)));
                    const HVX_Vector q3 = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(r3_1, s3), offset)));
                    const HVX_VectorPair pk = Q6_W_vshuff_VVR(Q6_Vb_vshuffe_VbVb(q3, q2), Q6_Vb_vshuffe_VbVb(q1, q0), -2);
                    ((HVX_Vector *)(dst_cr + 2u * OXN_W8A8_ACT_BYTES))[g] = Q6_V_lo_W(pk);
                    ((HVX_Vector *)(dst_cr + 3u * OXN_W8A8_ACT_BYTES))[g] = Q6_V_hi_W(pk);
                }
                continue;
            }
            if (!j->use_fwht && nb64 == 4u) {
                /* Register-resident K_blk=256 path (16 HVX vectors, zero VTCM dst4_h round-trip!). */
                const uint32_t r32 = m0 >> 5;
                const uint32_t p0  = (m0 & 31u) >> 1;
                const uint16_t *tbase = j->x_raw + (size_t)r32 * j->x_stride_tiles * OXN_TILE_ELMS;
                const int nn = j->nonneg;
                const HVX_Vector zero = Q6_V_vzero();
                HVX_Vector r0[4], r1[4], r2[4], r3[4];
                HVX_Vector vm0 = zero, vm1 = zero, vm2 = zero, vm3 = zero;
                if (nn) {
                    #pragma unroll
                    for (uint32_t b = 0; b < 4u; ++b) {
                        const HVX_VectorPair d0 = Q6_W_vdeal_VVR(
                            hvx_vmem(tbase + (size_t)(2u * b + 1u) * OXN_TILE_ELMS + (size_t)p0 * 64u),
                            hvx_vmem(tbase + (size_t)(2u * b + 0u) * OXN_TILE_ELMS + (size_t)p0 * 64u), -2);
                        const HVX_VectorPair d1 = Q6_W_vdeal_VVR(
                            hvx_vmem(tbase + (size_t)(2u * b + 1u) * OXN_TILE_ELMS + (size_t)(p0 + 1u) * 64u),
                            hvx_vmem(tbase + (size_t)(2u * b + 0u) * OXN_TILE_ELMS + (size_t)(p0 + 1u) * 64u), -2);
                        r0[b] = Q6_Vh_vmax_VhVh(Q6_V_lo_W(d0), zero);
                        r1[b] = Q6_Vh_vmax_VhVh(Q6_V_hi_W(d0), zero);
                        r2[b] = Q6_Vh_vmax_VhVh(Q6_V_lo_W(d1), zero);
                        r3[b] = Q6_Vh_vmax_VhVh(Q6_V_hi_W(d1), zero);
                        /* Sign bit is guaranteed 0 after signed vmax with 0! */
                        vm0 = Q6_Vuh_vmax_VuhVuh(vm0, r0[b]);
                        vm1 = Q6_Vuh_vmax_VuhVuh(vm1, r1[b]);
                        vm2 = Q6_Vuh_vmax_VuhVuh(vm2, r2[b]);
                        vm3 = Q6_Vuh_vmax_VuhVuh(vm3, r3[b]);
                    }
                } else {
                    #pragma unroll
                    for (uint32_t b = 0; b < 4u; ++b) {
                        const HVX_VectorPair d0 = Q6_W_vdeal_VVR(
                            hvx_vmem(tbase + (size_t)(2u * b + 1u) * OXN_TILE_ELMS + (size_t)p0 * 64u),
                            hvx_vmem(tbase + (size_t)(2u * b + 0u) * OXN_TILE_ELMS + (size_t)p0 * 64u), -2);
                        const HVX_VectorPair d1 = Q6_W_vdeal_VVR(
                            hvx_vmem(tbase + (size_t)(2u * b + 1u) * OXN_TILE_ELMS + (size_t)(p0 + 1u) * 64u),
                            hvx_vmem(tbase + (size_t)(2u * b + 0u) * OXN_TILE_ELMS + (size_t)(p0 + 1u) * 64u), -2);
                        r0[b] = Q6_V_lo_W(d0); r1[b] = Q6_V_hi_W(d0);
                        r2[b] = Q6_V_lo_W(d1); r3[b] = Q6_V_hi_W(d1);
                        vm0 = Q6_Vuh_vmax_VuhVuh(vm0, Q6_V_vand_VV(r0[b], v_abs16));
                        vm1 = Q6_Vuh_vmax_VuhVuh(vm1, Q6_V_vand_VV(r1[b], v_abs16));
                        vm2 = Q6_Vuh_vmax_VuhVuh(vm2, Q6_V_vand_VV(r2[b], v_abs16));
                        vm3 = Q6_Vuh_vmax_VuhVuh(vm3, Q6_V_vand_VV(r3[b], v_abs16));
                    }
                }
                uint16_t inv_s_hf[4];
                float *sc4 = j->act_scales_kb + m0;
                oxn_hvx_w8a8_compute_4_scales_hf(vm0, vm1, vm2, vm3, nn, inv_s_hf, sc4);
                const HVX_Vector offset = Q6_Vh_vsplat_R(nn ? 0x3800 : 0x5804);
                const HVX_Vector s0 = Q6_Vh_vsplat_R(inv_s_hf[0]);
                const HVX_Vector s1 = Q6_Vh_vsplat_R(inv_s_hf[1]);
                const HVX_Vector s2 = Q6_Vh_vsplat_R(inv_s_hf[2]);
                const HVX_Vector s3 = Q6_Vh_vsplat_R(inv_s_hf[3]);
                uint8_t *dst_cr = j->act_ub_kb + (size_t)r64 * nkt_blk * OXN_W8A8_ACT_BYTES;
                #pragma unroll
                for (uint32_t b = 0; b < 4u; ++b) {
                    const HVX_Vector q0 = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(r0[b], s0), offset)));
                    const HVX_Vector q1 = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(r1[b], s1), offset)));
                    const HVX_Vector q2 = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(r2[b], s2), offset)));
                    const HVX_Vector q3 = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(r3[b], s3), offset)));
                    const HVX_VectorPair pk = Q6_W_vshuff_VVR(Q6_Vb_vshuffe_VbVb(q3, q2), Q6_Vb_vshuffe_VbVb(q1, q0), -2);
                    ((HVX_Vector *)(dst_cr + (size_t)(2u * b + 0u) * OXN_W8A8_ACT_BYTES))[g] = Q6_V_lo_W(pk);
                    ((HVX_Vector *)(dst_cr + (size_t)(2u * b + 1u) * OXN_W8A8_ACT_BYTES))[g] = Q6_V_hi_W(pk);
                }
                continue;
            }
            /* Fast 64-wide Vhf path: 2 rows x 64 FP16 elements in lockstep! */
            uint16_t *dst4_h = (uint16_t *)dst4;
            const uint32_t r32 = m0 >> 5;
            const uint32_t p0  = (m0 & 31u) >> 1;
            const uint16_t *tbase = j->x_raw + (size_t)r32 * j->x_stride_tiles * OXN_TILE_ELMS;
            HVX_Vector vmh[4];

            #pragma unroll
            for (uint32_t pair = 0; pair < 2u; ++pair) {
                const uint32_t p = p0 + pair;
                HVX_Vector *out_even = (HVX_Vector *)(dst4_h + (size_t)(2u * pair + 0u) * K_blk);
                HVX_Vector *out_odd  = (HVX_Vector *)(dst4_h + (size_t)(2u * pair + 1u) * K_blk);
                HVX_Vector vm_e = Q6_V_vzero();
                HVX_Vector vm_o = Q6_V_vzero();
                if (j->use_fwht) {
                    #pragma clang loop unroll_count(4)
                    for (uint32_t b = 0; b < nb64; ++b) {
                        const HVX_Vector v0 = hvx_vmem(tbase + (size_t)(2u * b + 0u) * OXN_TILE_ELMS + (size_t)p * 64u);
                        const HVX_Vector v1 = hvx_vmem(tbase + (size_t)(2u * b + 1u) * OXN_TILE_ELMS + (size_t)p * 64u);
                        hvx_fwht64_hf_2rows(&out_even[b], &out_odd[b], &vm_e, &vm_o, v0, v1, v_inv8_h, v_abs16);
                    }
                } else if (j->nonneg) {
                    const HVX_Vector zero = Q6_V_vzero();
                    #pragma clang loop unroll_count(2)
                    for (uint32_t b = 0; b < nb64; ++b) {
                        const HVX_Vector v0 = hvx_vmem(tbase + (size_t)(2u * b + 0u) * OXN_TILE_ELMS + (size_t)p * 64u);
                        const HVX_Vector v1 = hvx_vmem(tbase + (size_t)(2u * b + 1u) * OXN_TILE_ELMS + (size_t)p * 64u);
                        const HVX_VectorPair d = Q6_W_vdeal_VVR(v1, v0, -2);
                        const HVX_Vector ve = Q6_Vh_vmax_VhVh(Q6_V_lo_W(d), zero);
                        const HVX_Vector vo = Q6_Vh_vmax_VhVh(Q6_V_hi_W(d), zero);
                        out_even[b] = ve;
                        out_odd[b]  = vo;
                        vm_e = Q6_Vuh_vmax_VuhVuh(vm_e, ve);
                        vm_o = Q6_Vuh_vmax_VuhVuh(vm_o, vo);
                    }
                } else {
                    #pragma clang loop unroll_count(2)
                    for (uint32_t b = 0; b < nb64; ++b) {
                        const HVX_Vector v0 = hvx_vmem(tbase + (size_t)(2u * b + 0u) * OXN_TILE_ELMS + (size_t)p * 64u);
                        const HVX_Vector v1 = hvx_vmem(tbase + (size_t)(2u * b + 1u) * OXN_TILE_ELMS + (size_t)p * 64u);
                        const HVX_VectorPair d = Q6_W_vdeal_VVR(v1, v0, -2);
                        const HVX_Vector ve = Q6_V_lo_W(d);
                        const HVX_Vector vo = Q6_V_hi_W(d);
                        out_even[b] = ve;
                        out_odd[b]  = vo;
                        vm_e = Q6_Vuh_vmax_VuhVuh(vm_e, Q6_V_vand_VV(ve, v_abs16));
                        vm_o = Q6_Vuh_vmax_VuhVuh(vm_o, Q6_V_vand_VV(vo, v_abs16));
                    }
                }
                vmh[2u * pair + 0u] = vm_e;
                vmh[2u * pair + 1u] = vm_o;
            }

            uint16_t inv_s_hf[4];
            float *sc4 = j->act_scales_kb + m0;
            oxn_hvx_w8a8_compute_4_scales_hf(vmh[0], vmh[1], vmh[2], vmh[3], j->nonneg, inv_s_hf, sc4);

            hvx_quant_pack_4rows_hf_inv(j->act_ub_kb + (size_t)r64 * nkt_blk * OXN_W8A8_ACT_BYTES,
                                        dst4_h, inv_s_hf, g, nb64, K_blk, j->nonneg);
            continue;
        }

        HVX_Vector vmax4[4];
        {
            const uint16_t *src4 = j->x_raw + (size_t)m0 * K_blk;
            for (uint32_t r = 0; r < 4u; ++r) {
                const HVX_Vector *pin = (const HVX_Vector *)(src4 + (size_t)r * K_blk);
                HVX_Vector *pout      = (HVX_Vector *)(dst4 + (size_t)r * K_blk);
                HVX_Vector vm         = Q6_V_vzero();
                if (j->use_fwht) {
                    for (uint32_t b = 0; b < nb64; ++b) {
                        HVX_Vector vh = Q6_Vh_vshuff_Vh(pin[b]);
                        HVX_VectorPair wp = Q6_Wqf32_vmpy_VhfVhf(vh, v_one_h);
                        hvx_fwht64_qf32_pair_unscaled(&pout[2u * b + 0u], &pout[2u * b + 1u], &vm,
                                                      Q6_V_lo_W(wp), Q6_V_hi_W(wp), v_abs_mask);
                    }
                } else {
                    for (uint32_t b = 0; b < nb64; ++b) {
                        HVX_VectorPair p = hvx_vec_f16_to_f32(pin[b]);
                        HVX_Vector lo = Q6_V_lo_W(p);
                        HVX_Vector hi = Q6_V_hi_W(p);
                        pout[2u * b + 0u] = lo;
                        pout[2u * b + 1u] = hi;
                        vm = Q6_Vw_vmax_VwVw(vm, Q6_V_vand_VV(lo, v_abs_mask));
                        vm = Q6_Vw_vmax_VwVw(vm, Q6_V_vand_VV(hi, v_abs_mask));
                    }
                }
                vmax4[r] = vm;
            }
        }

        float amax4[4], inv_s[4];
        float *sc4 = j->act_scales_kb + m0;
        #pragma unroll
        for (uint32_t r = 0; r < 4u; ++r) amax4[r] = hvx_hmax_abs_f32(vmax4[r]);
        w8a8_f32_div2_pos(127.0f, 127.0f, amax4[0], amax4[1], &inv_s[0], &inv_s[1]);
        w8a8_f32_div2_pos(127.0f, 127.0f, amax4[2], amax4[3], &inv_s[2], &inv_s[3]);
        #pragma unroll
        for (uint32_t r = 0; r < 4u; ++r) {
            if (amax4[r] > 1e-30f) {
                sc4[r] = amax4[r] * scale_mul;
            } else {
                sc4[r]   = 0.0f;
                inv_s[r] = 0.0f;
            }
        }

        hvx_quant_pack_4rows_inv(j->act_ub_kb + (size_t)r64 * nkt_blk * OXN_W8A8_ACT_BYTES,
                                 dst4, inv_s, g, nkt_blk, K_blk);
    }
}

/* Phase B worker: combine HMX readout tiles -> acc_f32, and on the final K-block
 * immediately emit FP16 HMX tiles into y_fp16 without touching acc_f32 when nkb == 1! */
/* Land compressed records against the end of each expanded VTCM record.
 * Forward expansion never overwrites an unread vector. Metadata lands at
 * its final address, so both HMX readout paths keep their existing stride. */
static inline int dense_weight_dma(dma_queue *dq, uint8_t *dst, const uint8_t *src,
                                   uint32_t count, uint32_t rec, uint32_t wire) {
    if (wire == rec) {
        uint32_t bytes = count * rec;
        return dma_queue_push(dq, dma_make_data(dst, src), bytes, bytes, bytes, 1);
    }
    return dma_queue_push(dq, dma_make_data(dst + (rec - wire), src), rec, wire, wire, count);
}

struct dense_unpack { uint8_t *base; uint32_t count, rec; };
static __attribute__((noinline)) void dense_unpack_worker(void *arg, uint32_t tid, uint32_t nw) {
    const struct dense_unpack *job = arg;
    const uint32_t half = (job->rec - 256u) / 256u;
    const HVX_Vector mask = Q6_Vb_vsplat_R(15), eight = Q6_Vb_vsplat_R(8);
    for (uint32_t i = tid; i < job->count; i += nw) {
        HVX_Vector *v = (HVX_Vector *)(job->base + i * job->rec);
        for (uint32_t j = 0; j < half; ++j) {
            HVX_Vector x = v[half + j];
            v[2*j] = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(x, mask), eight);
            v[2*j+1] = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(x, 4), eight);
        }
    }
}

/* Final W4 group, four rows at a time. Keep the original half conversions
 * before sigmoid and both multiplies, but bypass VTCM gate/up temporaries. */
static inline HVX_VectorPair oxn_hvx_w8a8_dense_final_four(const float *acc, const uint8_t *lo,
        const uint8_t *hi, HVX_Vector ws, HVX_Vector as, uint32_t g) {
    const uint32_t m = 4u * g;
    HVX_Vector a, b, c, d;
    hvx_w8a8_2pass_4rows_qf32(hvx_vmem(lo + 128u*g), hvx_vmem(hi + 128u*g),
                              ws, as, m, &a, &b, &c, &d);
    const HVX_Vector *sum = (const HVX_Vector *)acc + m;
    a = Q6_Vqf32_vadd_Vqf32Vqf32(a, sum[0]);
    b = Q6_Vqf32_vadd_Vqf32Vqf32(b, sum[1]);
    c = Q6_Vqf32_vadd_Vqf32Vqf32(c, sum[2]);
    d = Q6_Vqf32_vadd_Vqf32Vqf32(d, sum[3]);
    return Q6_W_vcombine_VV(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(d, c)),
                            Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(b, a)));
}

static __attribute__((noinline)) void oxn_hvx_w8a8_dense_w4_swiglu(
        const float *acc_g, const float *acc_u, uint16_t *dst0, uint16_t *dst1,
        const uint8_t *og0, const uint8_t *og1, const uint8_t *ou0, const uint8_t *ou1,
        const float *act, const float *wg, const float *wu, uint32_t shift) {
    const HVX_Vector scale = hvx_vec_splat_f32((float)(1u << shift));
    const HVX_Vector sg = Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(wg), scale);
    const HVX_Vector su = Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(wu), scale);
    const HVX_Vector gs = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(sg, sg));
    const HVX_Vector us = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(su, su));
    const HVX_Vector as = hvx_w8a8_prep_act_scales_hf(act);
    #pragma clang loop unroll(disable)
    for (uint32_t g = 0; g < (dst1 ? 16u : 8u); ++g) {
        const HVX_VectorPair gate = oxn_hvx_w8a8_dense_final_four(acc_g, og0, og1, gs, as, g);
        const HVX_Vector a = Q6_V_lo_W(gate), b = Q6_V_hi_W(gate);
        const HVX_VectorPair sig = oxn_moe_sigmoid_hf_pair(a, b);
        const HVX_Vector x = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(a, Q6_V_lo_W(sig)));
        const HVX_Vector y = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(b, Q6_V_hi_W(sig)));
        const HVX_VectorPair up = oxn_hvx_w8a8_dense_final_four(acc_u, ou0, ou1, us, as, g);
        HVX_Vector *dst = (HVX_Vector *)(g < 8u ? dst0 : dst1) + 2u * (g & 7u);
        dst[0] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(x, Q6_V_lo_W(up)));
        dst[1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(y, Q6_V_hi_W(up)));
    }
}

static __attribute__((noinline)) void oxn_hvx_w8a8_w4_swiglu_exact_16vecs(
        uint16_t * restrict dst, const uint16_t * restrict up) {
    register HVX_Vector r_sgn  asm("v0")  = Q6_Vh_vsplat_R(0x8000u);
    register HVX_Vector r_l2e  asm("v1")  = Q6_Vh_vsplat_R(0x3dc5u);
    register HVX_Vector r_clo  asm("v2")  = Q6_Vh_vsplat_R(0xcc00u);
    register HVX_Vector r_e10  asm("v3")  = Q6_Vh_vsplat_R(0x2800u);
    register HVX_Vector r_fc00 asm("v4")  = Q6_Vh_vsplat_R(0xfc00u);
    register HVX_Vector r_03ff asm("v5")  = Q6_Vh_vsplat_R(0x03ffu);
    register HVX_Vector r_c0   asm("v6")  = Q6_Vh_vsplat_R(0x3c00u);
    register HVX_Vector r_e14  asm("v7")  = Q6_Vh_vsplat_R(0x3800u);
    register HVX_Vector r_vz   asm("v8")  = Q6_V_vzero();
    register HVX_Vector r_c3   asm("v9")  = Q6_Vh_vsplat_R(2375);
    register HVX_Vector r_c2   asm("v10") = Q6_Vh_vsplat_R(7616);
    register HVX_Vector r_c1   asm("v11") = Q6_Vh_vsplat_R(22777);
    register HVX_Vector r_r4   asm("v12") = Q6_Vh_vsplat_R(2554);
    register HVX_Vector r_r3   asm("v13") = Q6_Vh_vsplat_R(-8885);
    register HVX_Vector r_r2   asm("v14") = Q6_Vh_vsplat_R(14286);
    register HVX_Vector r_r1   asm("v15") = Q6_Vh_vsplat_R(-16156);
    register int32_t    r_r0   asm("r1")  = 16384;
    register uint32_t   r_sh   asm("r5")  = 5u;
    register uint32_t   r_cnt  asm("r6")  = 3u;
    register uint16_t  *r_gp   asm("r2")  = dst;
    register const uint16_t *r_up asm("r3") = up;
    register uint16_t  *r_dp   asm("r4")  = dst;
#define W4_SW_HALF(ag0, ag1, ae0, ae1, au0, au1, ap0, ap1, bg0, bg1, be0, be1, bu0, bu1, br0, br1) \
    "{ " br0 ".h = vmpy(v12.h," bu0 ".h):<<1:rnd:sat; " br1 ".h = vmpy(v12.h," bu1 ".h):<<1:rnd:sat; " ag0 " = vmem(%[gp]+#0) }\n\t" \
    "{ " br0 ".h = vadd(" br0 ".h,v13.h); " br1 ".h = vadd(" br1 ".h,v13.h); q0 = vcmp.gt(v8.hf," bg0 ".hf); " ag1 " = vmem(%[gp]+#1) }\n\t" \
    "{ " be0 " = vmux(q0," be0 ",v6); " ae0 " = vor(" ag0 ",v0); " ae1 " = vor(" ag1 ",v0); %[gp] = add(%[gp],#256) }\n\t" \
    "{ " ae0 ".qf16 = vmpy(" ae0 ".hf,v1.hf); q0 = vcmp.gt(v8.hf," bg1 ".hf) }\n\t" \
    "{ " ae1 ".qf16 = vmpy(" ae1 ".hf,v1.hf); " be1 " = vmux(q0," be1 ",v6) }\n\t" \
    "{ " br0 ".h = vmpy(" br0 ".h," bu0 ".h):<<1:rnd:sat; " br1 ".h = vmpy(" br1 ".h," bu1 ".h):<<1:rnd:sat; " ae0 ".hf = " ae0 ".qf16 }\n\t" \
    "{ " br0 ".h = vadd(" br0 ".h,v14.h); " br1 ".h = vadd(" br1 ".h,v14.h); " ae1 ".hf = " ae1 ".qf16; " ae0 ".hf = vmax(" ae0 ".hf,v2.hf) }\n\t" \
    "{ " br0 ".h = vmpy(" br0 ".h," bu0 ".h):<<1:rnd:sat; " br1 ".h = vmpy(" br1 ".h," bu1 ".h):<<1:rnd:sat; " ae1 ".hf = vmax(" ae1 ".hf,v2.hf); " ae0 ".h = vadd(" ae0 ".h,v3.h) }\n\t" \
    "{ " br0 ".h = vadd(" br0 ".h,v15.h); " br1 ".h = vadd(" br1 ".h,v15.h); " ae0 ".h = " ae0 ".hf; " ae1 ".h = vadd(" ae1 ".h,v3.h) }\n\t" \
    "{ " br0 ".h = vmpy(" br0 ".h," bu0 ".h):<<1:rnd:sat; " br1 ".h = vmpy(" br1 ".h," bu1 ".h):<<1:rnd:sat; " ae1 ".h = " ae1 ".hf; " au0 " = vand(" ae0 ",v5) }\n\t" \
    "{ " bu0 ".h = vsplat(%[r0]); " au0 ".h = vasl(" au0 ".h,%[sh]); " ae0 " = vand(" ae0 ",v4); " au1 " = vand(" ae1 ",v5) }\n\t" \
    "{ " br0 ".h = vadd(" br0 ".h," bu0 ".h); " br1 ".h = vadd(" br1 ".h," bu0 ".h); " au1 ".h = vasl(" au1 ".h,%[sh]); " ae1 " = vand(" ae1 ",v4) }\n\t" \
    "{ " ap0 ".h = vmpy(v9.h," au0 ".h):<<1:rnd:sat; " ap1 ".h = vmpy(v9.h," au1 ".h):<<1:rnd:sat; " br0 ".hf = " br0 ".h; " ae0 ".h = vadd(" ae0 ".h,v6.h) }\n\t" \
    "{ " ap0 ".h = vadd(" ap0 ".h,v10.h); " ap1 ".h = vadd(" ap1 ".h,v10.h); " br1 ".hf = " br1 ".h; " bu0 " = vmem(%[up]+#0) }\n\t" \
    "{ " ap0 ".h = vmpy(" ap0 ".h," au0 ".h):<<1:rnd:sat; " ap1 ".h = vmpy(" ap1 ".h," au1 ".h):<<1:rnd:sat; " br0 ".h = vsub(" br0 ".h,v7.h); " bu1 " = vmem(%[up]+#1) }\n\t" \
    "{ " ap0 ".h = vadd(" ap0 ".h,v11.h); " ap1 ".h = vadd(" ap1 ".h,v11.h); " br1 ".h = vsub(" br1 ".h,v7.h); " ae1 ".h = vadd(" ae1 ".h,v6.h) }\n\t" \
    "{ " ap0 ".h = vmpy(" ap0 ".h," au0 ".h):<<1:rnd:sat; " ap1 ".h = vmpy(" ap1 ".h," au1 ".h):<<1:rnd:sat; %[up] = add(%[up],#256) }\n\t" \
    "{ " br0 ".qf16 = vmpy(" br0 ".hf," be0 ".hf); " ap0 ".uh = vlsr(" ap0 ".uh,%[sh]) }\n\t" \
    "{ " br1 ".qf16 = vmpy(" br1 ".hf," be1 ".hf); " ap1 ".uh = vlsr(" ap1 ".uh,%[sh]) }\n\t" \
    "{ " ae0 ".h = vadd(" ae0 ".h," ap0 ".h); " ae1 ".h = vadd(" ae1 ".h," ap1 ".h); " br0 ".hf = " br0 ".qf16 }\n\t" \
    "{ " br0 ".qf16 = vmpy(" bg0 ".hf," br0 ".hf); " br1 ".hf = " br1 ".qf16 }\n\t" \
    "{ " br1 ".qf16 = vmpy(" bg1 ".hf," br1 ".hf); " ae0 ".h = vmax(" ae0 ".h,v8.h); " ae1 ".h = vmax(" ae1 ".h,v8.h) }\n\t" \
    "{ " br0 ".hf = " br0 ".qf16; " au0 ".h = vadd(" ae0 ".h,v6.h); " au1 ".h = vadd(" ae1 ".h,v6.h) }\n\t" \
    "{ " br0 ".qf16 = vmpy(" br0 ".hf," bu0 ".hf); " br1 ".hf = " br1 ".qf16 }\n\t" \
    "{ " br1 ".qf16 = vmpy(" br1 ".hf," bu1 ".hf); " au0 ".h = " au0 ".hf }\n\t" \
    "{ " br0 ".hf = " br0 ".qf16 }\n\t" \
    "{ " br1 ".hf = " br1 ".qf16; vmem(%[dp]+#0) = " br0 " }\n\t" \
    "{ " au1 ".h = " au1 ".hf; vmem(%[dp]+#1) = " br1 "; %[dp] = add(%[dp],#256) }\n\t"
    asm volatile(
        /* Prologue: exp2 for pair 0 (vectors 0,1) into B = (v24,v25=g, v26,v27=e, v28,v29=u) */
        "{ v24 = vmem(%[gp]+#0) }\n\t"
        "{ v25 = vmem(%[gp]+#1); %[gp] = add(%[gp],#256) }\n\t"
        "{ v26 = vor(v24,v0); v27 = vor(v25,v0) }\n\t"
        "{ v26.qf16 = vmpy(v26.hf,v1.hf) }\n\t"
        "{ v27.qf16 = vmpy(v27.hf,v1.hf) }\n\t"
        "{ v26.hf = v26.qf16 }\n\t"
        "{ v27.hf = v27.qf16; v26.hf = vmax(v26.hf,v2.hf) }\n\t"
        "{ v27.hf = vmax(v27.hf,v2.hf); v26.h = vadd(v26.h,v3.h) }\n\t"
        "{ v26.h = v26.hf; v27.h = vadd(v27.h,v3.h) }\n\t"
        "{ v27.h = v27.hf; v28 = vand(v26,v5) }\n\t"
        "{ v28.h = vasl(v28.h,%[sh]); v26 = vand(v26,v4); v29 = vand(v27,v5) }\n\t"
        "{ v29.h = vasl(v29.h,%[sh]); v27 = vand(v27,v4) }\n\t"
        "{ v30.h = vmpy(v9.h,v28.h):<<1:rnd:sat; v31.h = vmpy(v9.h,v29.h):<<1:rnd:sat; v26.h = vadd(v26.h,v6.h) }\n\t"
        "{ v30.h = vadd(v30.h,v10.h); v31.h = vadd(v31.h,v10.h); v27.h = vadd(v27.h,v6.h) }\n\t"
        "{ v30.h = vmpy(v30.h,v28.h):<<1:rnd:sat; v31.h = vmpy(v31.h,v29.h):<<1:rnd:sat }\n\t"
        "{ v30.h = vadd(v30.h,v11.h); v31.h = vadd(v31.h,v11.h) }\n\t"
        "{ v30.h = vmpy(v30.h,v28.h):<<1:rnd:sat; v31.h = vmpy(v31.h,v29.h):<<1:rnd:sat }\n\t"
        "{ v30.uh = vlsr(v30.uh,%[sh]) }\n\t"
        "{ v31.uh = vlsr(v31.uh,%[sh]) }\n\t"
        "{ v26.h = vadd(v26.h,v30.h); v27.h = vadd(v27.h,v31.h) }\n\t"
        "{ v26.h = vmax(v26.h,v8.h); v27.h = vmax(v27.h,v8.h) }\n\t"
        "{ v28.h = vadd(v26.h,v6.h); v29.h = vadd(v27.h,v6.h) }\n\t"
        "{ v28.h = v28.hf; loop0(1f,%[cnt]) }\n\t"
        "{ v29.h = v29.hf }\n\t"
        ".p2align 4\n\t"
        "1:\n\t"
        W4_SW_HALF("v16","v17","v18","v19","v20","v21","v22","v23",
                   "v24","v25","v26","v27","v28","v29","v30","v31")
        W4_SW_HALF("v24","v25","v26","v27","v28","v29","v30","v31",
                   "v16","v17","v18","v19","v20","v21","v22","v23")
        "{ nop } :endloop0\n\t"
        /* Tail half: exp2 pair 7 -> A, rcp/swiglu pair 6 from B */
        W4_SW_HALF("v16","v17","v18","v19","v20","v21","v22","v23",
                   "v24","v25","v26","v27","v28","v29","v30","v31")
        /* Epilogue: rcp/swiglu pair 7 from A */
        "{ v22.h = vmpy(v12.h,v20.h):<<1:rnd:sat; v23.h = vmpy(v12.h,v21.h):<<1:rnd:sat }\n\t"
        "{ v22.h = vadd(v22.h,v13.h); v23.h = vadd(v23.h,v13.h); q0 = vcmp.gt(v8.hf,v16.hf) }\n\t"
        "{ v18 = vmux(q0,v18,v6) }\n\t"
        "{ v22.h = vmpy(v22.h,v20.h):<<1:rnd:sat; v23.h = vmpy(v23.h,v21.h):<<1:rnd:sat; q0 = vcmp.gt(v8.hf,v17.hf) }\n\t"
        "{ v22.h = vadd(v22.h,v14.h); v23.h = vadd(v23.h,v14.h); v19 = vmux(q0,v19,v6) }\n\t"
        "{ v22.h = vmpy(v22.h,v20.h):<<1:rnd:sat; v23.h = vmpy(v23.h,v21.h):<<1:rnd:sat }\n\t"
        "{ v22.h = vadd(v22.h,v15.h); v23.h = vadd(v23.h,v15.h) }\n\t"
        "{ v22.h = vmpy(v22.h,v20.h):<<1:rnd:sat; v23.h = vmpy(v23.h,v21.h):<<1:rnd:sat }\n\t"
        "{ v20.h = vsplat(%[r0]) }\n\t"
        "{ v22.h = vadd(v22.h,v20.h); v23.h = vadd(v23.h,v20.h); v20 = vmem(%[up]+#0) }\n\t"
        "{ v22.hf = v22.h; v21 = vmem(%[up]+#1) }\n\t"
        "{ v23.hf = v23.h }\n\t"
        "{ v22.h = vsub(v22.h,v7.h); v23.h = vsub(v23.h,v7.h) }\n\t"
        "{ v22.qf16 = vmpy(v22.hf,v18.hf) }\n\t"
        "{ v23.qf16 = vmpy(v23.hf,v19.hf) }\n\t"
        "{ v22.hf = v22.qf16 }\n\t"
        "{ v22.qf16 = vmpy(v16.hf,v22.hf); v23.hf = v23.qf16 }\n\t"
        "{ v23.qf16 = vmpy(v17.hf,v23.hf) }\n\t"
        "{ v22.hf = v22.qf16 }\n\t"
        "{ v22.qf16 = vmpy(v22.hf,v20.hf); v23.hf = v23.qf16 }\n\t"
        "{ v23.qf16 = vmpy(v23.hf,v21.hf) }\n\t"
        "{ v22.hf = v22.qf16 }\n\t"
        "{ v23.hf = v23.qf16; vmem(%[dp]+#0) = v22 }\n\t"
        "{ vmem(%[dp]+#1) = v23 }\n\t"
        : [gp]"+r"(r_gp), [up]"+r"(r_up), [dp]"+r"(r_dp)
        : [r0]"r"(r_r0), [sh]"r"(r_sh), [cnt]"r"(r_cnt),
          "v"(r_sgn), "v"(r_l2e), "v"(r_clo), "v"(r_e10), "v"(r_fc00), "v"(r_03ff),
          "v"(r_c0), "v"(r_e14), "v"(r_vz), "v"(r_c3), "v"(r_c2), "v"(r_c1),
          "v"(r_r4), "v"(r_r3), "v"(r_r2), "v"(r_r1)
        : "v16","v17","v18","v19","v20","v21","v22","v23",
          "v24","v25","v26","v27","v28","v29","v30","v31",
          "q0","lc0","sa0","memory"
    );
#undef W4_SW_HALF
}

static __attribute__((noinline)) void oxn_hvx_w8a8_combine_2pass_batch_swiglu(
        float * restrict acc_g, float * restrict acc_u,
        uint16_t * restrict dst0_fp16, uint16_t * restrict dst1_fp16,
        uint8_t * restrict out_g_base, const uint8_t * restrict out_u_base,
        size_t out_kb_stride, size_t out_pass_stride,
        const float * restrict act_scales_base, size_t act_sc_stride,
        const float * restrict wt_scales_g_base, const float * restrict wt_scales_u_base,
        size_t wt_sc_stride, uint32_t kb_cnt, uint32_t shift,
        int first_batch, int w4_exact_sig,
        const HVX_Vector * restrict as_hf_base, size_t as_hf_stride,
        const HVX_Vector * restrict ws_hf_g_base, const HVX_Vector * restrict ws_hf_u_base,
        size_t ws_hf_stride) {
    oxn_hvx_w8a8_combine_2pass_batch_out(acc_g, dst0_fp16, dst1_fp16,
                                         out_g_base, out_kb_stride, out_pass_stride,
                                         act_scales_base, act_sc_stride,
                                         wt_scales_g_base, wt_sc_stride,
                                         kb_cnt, shift, first_batch,
                                         as_hf_base, as_hf_stride, ws_hf_g_base, ws_hf_stride);
    uint16_t *u0 = (uint16_t *)out_g_base;
    uint16_t *u1 = dst1_fp16 ? (uint16_t *)(out_g_base + out_pass_stride) : NULL;
    oxn_hvx_w8a8_combine_2pass_batch_out(acc_u, u0, u1,
                                         out_u_base, out_kb_stride, out_pass_stride,
                                         act_scales_base, act_sc_stride,
                                         wt_scales_u_base, wt_sc_stride,
                                         kb_cnt, shift, first_batch,
                                         as_hf_base, as_hf_stride, ws_hf_u_base, ws_hf_stride);
    if (w4_exact_sig) {
        oxn_hvx_w8a8_w4_swiglu_exact_16vecs(dst0_fp16, u0);
        if (dst1_fp16) oxn_hvx_w8a8_w4_swiglu_exact_16vecs(dst1_fp16, u1);
    } else {
        oxn_hvx_w8a8_swiglu_2tiles_fast(dst0_fp16, dst1_fp16, u0, u1);
    }
}

static __attribute__((noinline)) void oxn_hvx_w8a8_combine_3pass_batch_swiglu(
        float * restrict acc_g, float * restrict acc_u,
        uint16_t * restrict dst0_fp16, uint16_t * restrict dst1_fp16,
        uint8_t * restrict out_g_base, const uint8_t * restrict out_u_base,
        size_t out_kb_stride, size_t out_pass_stride,
        const float * restrict act_scales_base, size_t act_sc_stride,
        const float * restrict wt_scales_g_base, const float * restrict wt_scales_u_base,
        size_t wt_sc_stride, uint32_t kb_cnt, int first_batch) {
    oxn_hvx_w8a8_combine_3pass_batch_out(acc_g, dst0_fp16, dst1_fp16,
                                         out_g_base, out_kb_stride, out_pass_stride,
                                         act_scales_base, act_sc_stride,
                                         wt_scales_g_base, wt_sc_stride,
                                         kb_cnt, first_batch);
    uint16_t *u0 = (uint16_t *)out_g_base;
    uint16_t *u1 = dst1_fp16 ? (uint16_t *)(out_g_base + out_pass_stride) : NULL;
    oxn_hvx_w8a8_combine_3pass_batch_out(acc_u, u0, u1,
                                         out_u_base, out_kb_stride, out_pass_stride,
                                         act_scales_base, act_sc_stride,
                                         wt_scales_u_base, wt_sc_stride,
                                         kb_cnt, first_batch);
    oxn_hvx_w8a8_swiglu_2tiles_fast(dst0_fp16, dst1_fp16, u0, u1);
}

static __attribute__((noinline)) void oxn_hvx_w8a8_relu2_pairs(
        HVX_Vector * restrict dst_hf, const HVX_Vector * restrict src_sf, uint32_t n_pairs);

static __attribute__((noinline)) void oxn_hvx_w8a8_3pass_batch_sf_range(
        HVX_Vector *dst,
        const HVX_Vector *acc,
        const uint8_t *out_base,
        size_t out_kb_stride,
        size_t out_pass_stride,
        const float *act_scales_base,
        size_t act_sc_stride,
        const float *wt_scales_base,
        size_t wt_sc_stride,
        uint32_t kb_cnt,
        uint32_t g_start, uint32_t g_cnt, int first_batch) {
    const HVX_Vector w_off = hvx_vmem(w8a8_word_offsets);
    const HVX_Vector v4    = Q6_Vb_vsplat_R(4);
    const HVX_Vector v8    = Q6_Vb_vsplat_R(8);
    const HVX_Vector vzero = Q6_V_vzero();
    const HVX_Vector vneg1 = Q6_Vb_vsplat_R(-1);
    for (uint32_t i = 0u; i < g_cnt; ++i) {
        const uint32_t g = g_start + i;
        const uint32_t m0 = g * 4u;
        const uint32_t sc_off = m0 & ~31u;
        const HVX_Vector ctl0 = Q6_V_vxor_VV(w_off, Q6_Vb_vsplat_R((m0 & 31u) * 4u));
        const HVX_Vector ctl1 = Q6_V_vxor_VV(ctl0, v4);
        const HVX_Vector ctl2 = Q6_V_vxor_VV(ctl0, v8);
        const HVX_Vector ctl3 = Q6_V_vxor_VV(ctl1, v8);
        HVX_Vector a0, a1, a2, a3;
        const uint8_t *ob = out_base;
        const float *as_p = act_scales_base + sc_off;
        const float *ws_p = wt_scales_base;
        {
            const HVX_Vector *p0 = (const HVX_Vector *)ob;
            const HVX_Vector *p1 = (const HVX_Vector *)(ob + out_pass_stride);
            const HVX_Vector *p2 = (const HVX_Vector *)(ob + 2u * out_pass_stride);
            hvx_w8a8_3pass_group_vdelta_qf32(p0[g], p1[g], p2[g], hvx_vmem(ws_p), hvx_vmem(as_p),
                                             ctl0, ctl1, ctl2, ctl3, vzero, vneg1,
                                             &a0, &a1, &a2, &a3);
            if (!first_batch) {
                a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, acc[m0 + 0u]);
                a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, acc[m0 + 1u]);
                a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, acc[m0 + 2u]);
                a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, acc[m0 + 3u]);
            }
            ob += out_kb_stride; as_p += act_sc_stride; ws_p += wt_sc_stride;
        }
        #pragma clang loop unroll(disable)
        for (uint32_t m = 1u; m < kb_cnt; ++m) {
            const HVX_Vector *p0 = (const HVX_Vector *)ob;
            const HVX_Vector *p1 = (const HVX_Vector *)(ob + out_pass_stride);
            const HVX_Vector *p2 = (const HVX_Vector *)(ob + 2u * out_pass_stride);
            HVX_Vector r0, r1, r2, r3;
            hvx_w8a8_3pass_group_vdelta_qf32(p0[g], p1[g], p2[g], hvx_vmem(ws_p), hvx_vmem(as_p),
                                             ctl0, ctl1, ctl2, ctl3, vzero, vneg1,
                                             &r0, &r1, &r2, &r3);
            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(r0, a0);
            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(r1, a1);
            a2 = Q6_Vqf32_vadd_Vqf32Vqf32(r2, a2);
            a3 = Q6_Vqf32_vadd_Vqf32Vqf32(r3, a3);
            ob += out_kb_stride; as_p += act_sc_stride; ws_p += wt_sc_stride;
        }
        dst[4u * i + 0u] = Q6_Vsf_equals_Vqf32(a0);
        dst[4u * i + 1u] = Q6_Vsf_equals_Vqf32(a1);
        dst[4u * i + 2u] = Q6_Vsf_equals_Vqf32(a2);
        dst[4u * i + 3u] = Q6_Vsf_equals_Vqf32(a3);
    }
}

static __attribute__((noinline)) void oxn_hvx_w8a8_combine_batch_relu2(
        float * restrict acc_qf32,
        uint16_t * restrict dst0,
        uint16_t * restrict dst1,
        const uint8_t * restrict out_base,
        size_t out_kb_stride,
        size_t out_pass_stride,
        const float * restrict act_scales_base,
        size_t act_sc_stride,
        const float * restrict wt_scales_base,
        size_t wt_sc_stride,
        uint32_t kb_cnt,
        int two_pass,
        uint32_t shift,
        int first_batch) {
    HVX_Vector *acc = (HVX_Vector *)acc_qf32;
    const uint32_t g_end = dst1 ? 16u : 8u;
    HVX_Vector _Alignas(128) tmp[8];

    if (!two_pass) {
        if (first_batch) {
            HVX_Vector *d0 = (HVX_Vector *)dst0;
            HVX_Vector *d1 = (HVX_Vector *)dst1;
            if (d1) {
                oxn_hvx_w8a8_3pass_batch_sf_range(d0, NULL, out_base, out_kb_stride, out_pass_stride, act_scales_base, act_sc_stride, wt_scales_base, wt_sc_stride, kb_cnt, 0u, 4u, 1);
                oxn_hvx_w8a8_3pass_batch_sf_range(d1, NULL, out_base, out_kb_stride, out_pass_stride, act_scales_base, act_sc_stride, wt_scales_base, wt_sc_stride, kb_cnt, 4u, 4u, 1);
                oxn_hvx_w8a8_relu2_pairs(d0, d0, 8u);
                oxn_hvx_w8a8_relu2_pairs(d0 + 8u, d1, 8u);
                oxn_hvx_w8a8_3pass_batch_sf_range(d1, NULL, out_base, out_kb_stride, out_pass_stride, act_scales_base, act_sc_stride, wt_scales_base, wt_sc_stride, kb_cnt, 8u, 4u, 1);
                oxn_hvx_w8a8_relu2_pairs(d1, d1, 8u);
                HVX_Vector *s0 = (HVX_Vector *)out_base;
                HVX_Vector *s1 = (HVX_Vector *)(out_base + out_pass_stride);
                oxn_hvx_w8a8_3pass_batch_sf_range(s0, NULL, out_base, out_kb_stride, out_pass_stride, act_scales_base, act_sc_stride, wt_scales_base, wt_sc_stride, kb_cnt, 12u, 3u, 1);
                oxn_hvx_w8a8_3pass_batch_sf_range(s1, NULL, out_base, out_kb_stride, out_pass_stride, act_scales_base, act_sc_stride, wt_scales_base, wt_sc_stride, kb_cnt, 15u, 1u, 1);
                oxn_hvx_w8a8_relu2_pairs(d1 + 8u, s0, 6u);
                oxn_hvx_w8a8_relu2_pairs(d1 + 14u, s1, 2u);
            } else {
                oxn_hvx_w8a8_3pass_batch_sf_range(d0, NULL, out_base, out_kb_stride, out_pass_stride, act_scales_base, act_sc_stride, wt_scales_base, wt_sc_stride, kb_cnt, 0u, 4u, 1);
                oxn_hvx_w8a8_relu2_pairs(d0, d0, 8u);
                HVX_Vector *s0 = (HVX_Vector *)out_base + 8u;
                HVX_Vector *s1 = (HVX_Vector *)(out_base + out_pass_stride) + 8u;
                oxn_hvx_w8a8_3pass_batch_sf_range(s0, NULL, out_base, out_kb_stride, out_pass_stride, act_scales_base, act_sc_stride, wt_scales_base, wt_sc_stride, kb_cnt, 4u, 2u, 1);
                oxn_hvx_w8a8_3pass_batch_sf_range(s1, NULL, out_base, out_kb_stride, out_pass_stride, act_scales_base, act_sc_stride, wt_scales_base, wt_sc_stride, kb_cnt, 6u, 2u, 1);
                oxn_hvx_w8a8_relu2_pairs(d0 + 8u, s0, 4u);
                oxn_hvx_w8a8_relu2_pairs(d0 + 12u, s1, 4u);
            }
            return;
        }
        oxn_hvx_w8a8_3pass_batch_sf_range(acc, acc, out_base, out_kb_stride, out_pass_stride, act_scales_base, act_sc_stride, wt_scales_base, wt_sc_stride, kb_cnt, 0u, 8u, 0);
        if (dst1)
            oxn_hvx_w8a8_3pass_batch_sf_range(acc + 32u, acc, out_base, out_kb_stride, out_pass_stride, act_scales_base, act_sc_stride, wt_scales_base, wt_sc_stride, kb_cnt, 8u, 8u, 0);
        oxn_hvx_w8a8_relu2_pairs((HVX_Vector *)dst0, acc, 16u);
        if (dst1) oxn_hvx_w8a8_relu2_pairs((HVX_Vector *)dst1, acc + 32u, 16u);
        return;
    }

    const HVX_Vector v_pow2 = hvx_vec_splat_f32((float)(1u << shift));
    for (uint32_t g0 = 0u; g0 < g_end; g0 += 2u) {
        const uint32_t m0 = g0 * 4u;
        HVX_Vector a0, a1, a2, a3, a4, a5, a6, a7;
        const uint8_t *ob = out_base;
        const float *as_p = act_scales_base;
        const float *ws_p = wt_scales_base;
        for (uint32_t m = 0u; m < kb_cnt; ++m) {
            const HVX_Vector *p0 = (const HVX_Vector *)ob;
            const HVX_Vector *p1 = (const HVX_Vector *)(ob + out_pass_stride);
            const HVX_Vector v_sw_qf = Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(ws_p), v_pow2);
            const HVX_Vector v_sw_hf = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(v_sw_qf, v_sw_qf));
            const HVX_Vector as_hf   = hvx_w8a8_prep_act_scales_hf(as_p);
            HVX_Vector r0, r1, r2, r3, r4, r5, r6, r7;
            hvx_w8a8_2pass_4rows_qf32(p0[g0 + 0u], p1[g0 + 0u], v_sw_hf, as_hf, m0 + 0u, &r0, &r1, &r2, &r3);
            hvx_w8a8_2pass_4rows_qf32(p0[g0 + 1u], p1[g0 + 1u], v_sw_hf, as_hf, m0 + 4u, &r4, &r5, &r6, &r7);
            if (m == 0u) {
                if (first_batch) {
                    a0 = r0; a1 = r1; a2 = r2; a3 = r3;
                    a4 = r4; a5 = r5; a6 = r6; a7 = r7;
                } else {
                    a0 = Q6_Vqf32_vadd_Vqf32Vqf32(r0, acc[m0 + 0u]);
                    a1 = Q6_Vqf32_vadd_Vqf32Vqf32(r1, acc[m0 + 1u]);
                    a2 = Q6_Vqf32_vadd_Vqf32Vqf32(r2, acc[m0 + 2u]);
                    a3 = Q6_Vqf32_vadd_Vqf32Vqf32(r3, acc[m0 + 3u]);
                    a4 = Q6_Vqf32_vadd_Vqf32Vqf32(r4, acc[m0 + 4u]);
                    a5 = Q6_Vqf32_vadd_Vqf32Vqf32(r5, acc[m0 + 5u]);
                    a6 = Q6_Vqf32_vadd_Vqf32Vqf32(r6, acc[m0 + 6u]);
                    a7 = Q6_Vqf32_vadd_Vqf32Vqf32(r7, acc[m0 + 7u]);
                }
            } else {
                a0 = Q6_Vqf32_vadd_Vqf32Vqf32(r0, a0);
                a1 = Q6_Vqf32_vadd_Vqf32Vqf32(r1, a1);
                a2 = Q6_Vqf32_vadd_Vqf32Vqf32(r2, a2);
                a3 = Q6_Vqf32_vadd_Vqf32Vqf32(r3, a3);
                a4 = Q6_Vqf32_vadd_Vqf32Vqf32(r4, a4);
                a5 = Q6_Vqf32_vadd_Vqf32Vqf32(r5, a5);
                a6 = Q6_Vqf32_vadd_Vqf32Vqf32(r6, a6);
                a7 = Q6_Vqf32_vadd_Vqf32Vqf32(r7, a7);
            }
            ob   += out_kb_stride;
            as_p += act_sc_stride;
            ws_p += wt_sc_stride;
        }
        tmp[0] = Q6_Vsf_equals_Vqf32(a0); tmp[1] = Q6_Vsf_equals_Vqf32(a1);
        tmp[2] = Q6_Vsf_equals_Vqf32(a2); tmp[3] = Q6_Vsf_equals_Vqf32(a3);
        tmp[4] = Q6_Vsf_equals_Vqf32(a4); tmp[5] = Q6_Vsf_equals_Vqf32(a5);
        tmp[6] = Q6_Vsf_equals_Vqf32(a6); tmp[7] = Q6_Vsf_equals_Vqf32(a7);
        HVX_Vector *dst = (g0 < 8u) ? ((HVX_Vector *)dst0 + 2u * g0)
                                    : ((HVX_Vector *)dst1 + 2u * (g0 - 8u));
        oxn_hvx_w8a8_relu2_pairs(dst, tmp, 4u);
    }
}

struct w8a8_combine_job {
    int block_rne;
    int w4;
    struct dense_unpack unpack;
    uint32_t       kb_cnt;
    uint32_t       w_blk_sz;
    uint32_t       bias_blk_sz;
    size_t         out_kb_stride;
    size_t         out_pass_stride;
    size_t         act_sc_stride;
    size_t         wt_sc_stride;
    const HVX_Vector *act_scales_hf;
    size_t         as_hf_stride;
    const HVX_Vector *wt_scales_hf;
    size_t         ws_hf_stride;
    HVX_Vector    *unpack_ws_hf;
    uint32_t       unpack_kb_cnt;
    uint8_t       *unpack_base;
    uint32_t       unpack_cols;
    uint32_t       unpack_rec_b;
    uint32_t       unpack_w_blk_sz;
    uint32_t      *bias_dst;
    const uint8_t *bias_wt;
    uint32_t       bias_cols;
    uint32_t       bias_rec_b;
    uint32_t       bias_off;
    float         *acc_f32;    /* may be NULL when first_kblk && y_fp16 != NULL (nkb == 1 or M == nkb) */
    const uint8_t *out0;
    const uint8_t *out1;
    const uint8_t *out2;
    const float   *act_scales;
    const float   *wt_scales;
    uint32_t       scale_stride; /* floats between adjacent packed records */
    uint16_t      *y_fp16;     /* non-NULL only on last K-block / batch (fused FP32 -> FP16 store) */
    uint32_t       R64;
    uint32_t       R32;
    uint32_t       Cb;
    uint32_t       shift;
    int            two_pass;
    int            first_kblk;
    int            ycol;
    int            swiglu;
    int            relu2;
    uint32_t       h_stride_tiles;
    int            static_split;
    atomic_uint    next_tile;
};

/* Dedicated v73 workers stripe complete rounds. The first worker to
 * finish its stripe can take any unclaimed tail tile, with no intermediate
 * join. When T0 joins late all work stays dynamic (its nw differs). */
static inline uint32_t w8a8_striped_tiles(int dedicated, uint32_t nw, uint32_t total) {
    if (!dedicated) return 0u;
    return nw == 4u ? total & ~3u : total;
}

static inline uint32_t w8a8_claim_tile(atomic_uint *next, uint32_t idx,
                                      uint32_t striped, uint32_t total) {
    if (idx < striped || striped == total) return idx;
    return striped + atomic_fetch_add_explicit(next, 1u, memory_order_relaxed);
}

/* Branchless register-only squared_relu(x) = (16 * tanh(x / 16))^2 in HVX qf32
 * via Lambert continued fraction [7/6] + Estrin + IEEE reciprocal bit-hack + 2 NR:
 *   z = x/16 (folded into coeffs on x^2), num/den, r0 = 0x7ef4a300 - bits(den),
 *   2 Newton-Raphson steps -> u = num * r, o = u * u.
 *   - x <= 0 or NaN  -> 0.0 (explicit NaN mask since v73 vcmp_gt treats 0x7fffffff > 0)
 *   - 0 < x <= 80    -> Lambert [7/6] (<= 1 ULP across all 65,536 FP16 bit patterns)
 *   - finite x > 80  -> 256.0 (0x5c00); xc clamped to 0 so den = 1.0 never overflows
 * Note: Hexagon v73 qf32 ops do NOT renormalize mantissas across chained multiplies;
 * calling Q6_Vsf_equals_Vqf32 before vmpy_VsfVsf keeps full 24-bit precision (avoiding
 * the 17-bit leading-zero drain seen with chained vmpy_Vqf32Vqf32). */
static inline HVX_Vector oxn_hvx_w8a8_relu2_pair_sf(
        HVX_Vector x0, HVX_Vector x1,
        HVX_Vector zero, HVX_Vector abs_mask, HVX_Vector exp_inf,
        HVX_Vector c_sat, HVX_Vector c_256_qf,
        HVX_Vector n3_q, HVX_Vector n2, HVX_Vector n1_q,
        HVX_Vector d3_q, HVX_Vector d2, HVX_Vector d1_q,
        HVX_Vector one, HVX_Vector two_q, HVX_Vector rcp_magic) {
    /* Signed-int32 trick: negative IEEE floats (incl. -0.0 and -inf) are < 0 as int32,
     * and non-negative IEEE floats (incl. +inf) are strictly monotonic in int32 order.
     * That collapses NaN + sign + sat clamping to 4 ops/vec and keeps only sat0/sat1 in Q0/Q1. */
    const HVX_VectorPred nan0 = Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(x0, abs_mask), exp_inf);
    const HVX_Vector xp0      = Q6_V_vmux_QVV(nan0, zero, Q6_Vw_vmax_VwVw(x0, zero));
    const HVX_VectorPred sat0 = Q6_Q_vcmp_gt_VwVw(xp0, c_sat);
    const HVX_Vector xc0      = Q6_V_vmux_QVV(sat0, zero, xp0);

    const HVX_VectorPred nan1 = Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(x1, abs_mask), exp_inf);
    const HVX_Vector xp1      = Q6_V_vmux_QVV(nan1, zero, Q6_Vw_vmax_VwVw(x1, zero));
    const HVX_VectorPred sat1 = Q6_Q_vcmp_gt_VwVw(xp1, c_sat);
    const HVX_Vector xc1      = Q6_V_vmux_QVV(sat1, zero, xp1);

    /* Normalize only where leading-zero accumulation could drop below ~20 bits:
     *   x2 (1z) -> x4 (3z) -> num/den (Vsf -> 0z) -> r1 (Vsf -> 0z) -> r2 (2z) -> u (Vsf -> 0z) -> o (1z).
     * That keeps full FP16 precision (<= 1 ULP across all 65,536 FP16s) with only 4 Vsf_equals/vec. */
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

/* dst_hf may equal src_sf. Load each group before packing it in place. */
static __attribute__((noinline)) void oxn_hvx_w8a8_relu2_pairs(
        HVX_Vector *dst_hf,
        const HVX_Vector *src_sf,
        uint32_t n_pairs) {
    const HVX_Vector zero      = Q6_V_vzero();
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

    /* Unroll 2 pairs when n_pairs is even to hide 4-cycle qf32/Vsf_equals RAW latency. */
    uint32_t i = 0;
    for (; i + 1u < n_pairs; i += 2u) {
        const HVX_Vector a0 = src_sf[2u * i + 0u];
        const HVX_Vector a1 = src_sf[2u * i + 1u];
        const HVX_Vector b0 = src_sf[2u * i + 2u];
        const HVX_Vector b1 = src_sf[2u * i + 3u];
        dst_hf[i + 0u] = oxn_hvx_w8a8_relu2_pair_sf(
            a0, a1, zero, abs_mask, exp_inf, c_sat, c_256_qf,
            n3_q, n2, n1_q, d3_q, d2, d1_q, one, two_q, rcp_magic);
        dst_hf[i + 1u] = oxn_hvx_w8a8_relu2_pair_sf(
            b0, b1, zero, abs_mask, exp_inf, c_sat, c_256_qf,
            n3_q, n2, n1_q, d3_q, d2, d1_q, one, two_q, rcp_magic);
    }
    if (i < n_pairs) {
        const HVX_Vector a0 = src_sf[2u * i + 0u];
        const HVX_Vector a1 = src_sf[2u * i + 1u];
        dst_hf[i] = oxn_hvx_w8a8_relu2_pair_sf(
            a0, a1,
            zero, abs_mask, exp_inf, c_sat, c_256_qf,
            n3_q, n2, n1_q, d3_q, d2, d1_q, one, two_q, rcp_magic);
    }
}

static __attribute__((noinline)) void oxn_hvx_w8a8_3pass_sf_range(
        HVX_Vector *dst,
        const HVX_Vector * restrict p0,
        const HVX_Vector * restrict p1,
        const HVX_Vector * restrict p2,
        const HVX_Vector *acc,
        const float * restrict act_scales_64,
        const float * restrict wt_scales_32,
        uint32_t g_start, uint32_t g_cnt, int first_kblk) {
    const HVX_Vector v_sw  = hvx_vmem(wt_scales_32);
    const HVX_Vector w_off = hvx_vmem(w8a8_word_offsets);
    const HVX_Vector v4    = Q6_Vb_vsplat_R(4);
    const HVX_Vector v8    = Q6_Vb_vsplat_R(8);
    const HVX_Vector vzero = Q6_V_vzero();
    const HVX_Vector vneg1 = Q6_Vb_vsplat_R(-1);
    const HVX_Vector as_v  = hvx_vmem(act_scales_64 + ((g_start * 4u) & ~31u));
    if (first_kblk) {
        #pragma clang loop unroll(disable)
        for (uint32_t i = 0u; i < g_cnt; ++i) {
            const uint32_t g = g_start + i;
            const uint32_t m = g * 4u;
            const HVX_Vector ctl0 = Q6_V_vxor_VV(w_off, Q6_Vb_vsplat_R((m & 31u) * 4u));
            const HVX_Vector ctl1 = Q6_V_vxor_VV(ctl0, v4);
            const HVX_Vector ctl2 = Q6_V_vxor_VV(ctl0, v8);
            const HVX_Vector ctl3 = Q6_V_vxor_VV(ctl1, v8);
            HVX_Vector r0, r1, r2, r3;
            hvx_w8a8_3pass_group_vdelta_qf32(p0[g], p1[g], p2[g], v_sw, as_v,
                                             ctl0, ctl1, ctl2, ctl3, vzero, vneg1,
                                             &r0, &r1, &r2, &r3);
            dst[4u * i + 0u] = Q6_Vsf_equals_Vqf32(r0);
            dst[4u * i + 1u] = Q6_Vsf_equals_Vqf32(r1);
            dst[4u * i + 2u] = Q6_Vsf_equals_Vqf32(r2);
            dst[4u * i + 3u] = Q6_Vsf_equals_Vqf32(r3);
        }
    } else {
        #pragma clang loop unroll(disable)
        for (uint32_t i = 0u; i < g_cnt; ++i) {
            const uint32_t g = g_start + i;
            const uint32_t m = g * 4u;
            const HVX_Vector ctl0 = Q6_V_vxor_VV(w_off, Q6_Vb_vsplat_R((m & 31u) * 4u));
            const HVX_Vector ctl1 = Q6_V_vxor_VV(ctl0, v4);
            const HVX_Vector ctl2 = Q6_V_vxor_VV(ctl0, v8);
            const HVX_Vector ctl3 = Q6_V_vxor_VV(ctl1, v8);
            HVX_Vector r0, r1, r2, r3;
            hvx_w8a8_3pass_group_vdelta_qf32(p0[g], p1[g], p2[g], v_sw, as_v,
                                             ctl0, ctl1, ctl2, ctl3, vzero, vneg1,
                                             &r0, &r1, &r2, &r3);
            dst[4u * i + 0u] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(r0, acc[m + 0u]));
            dst[4u * i + 1u] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(r1, acc[m + 1u]));
            dst[4u * i + 2u] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(r2, acc[m + 2u]));
            dst[4u * i + 3u] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(r3, acc[m + 3u]));
        }
    }
}

static __attribute__((noinline)) void oxn_hvx_w8a8_combine_3pass_relu2(
        float * restrict acc_qf32,
        uint16_t * restrict dst0,
        uint16_t * restrict dst1,
        uint8_t * restrict out0,
        uint8_t * restrict out1,
        const uint8_t * restrict out2,
        const float * restrict act_scales_64,
        const float * restrict wt_scales_32,
        int first_kblk) {
    const HVX_Vector *p0 = (const HVX_Vector *)out0;
    const HVX_Vector *p1 = (const HVX_Vector *)out1;
    const HVX_Vector *p2 = (const HVX_Vector *)out2;
    HVX_Vector *acc      = (HVX_Vector *)acc_qf32;

    if (first_kblk) {
        HVX_Vector *d0 = (HVX_Vector *)dst0;
        HVX_Vector *d1 = (HVX_Vector *)dst1;
        if (d1) {
            /* Tile 0: write 16 sf vectors into d0 and 16 into d1 (non-contiguous tiles). */
            oxn_hvx_w8a8_3pass_sf_range(d0, p0, p1, p2, NULL, act_scales_64, wt_scales_32, 0u, 4u, 1);
            oxn_hvx_w8a8_3pass_sf_range(d1, p0, p1, p2, NULL, act_scales_64, wt_scales_32, 4u, 4u, 1);
            oxn_hvx_w8a8_relu2_pairs(d0, d0, 8u);
            oxn_hvx_w8a8_relu2_pairs(d0 + 8u, d1, 8u);
            /* Tile 1: g=8..11 -> d1[0..15]; g=12..15 -> dead out0[0..11] + out1[0..3] (disjoint from [12..15]). */
            oxn_hvx_w8a8_3pass_sf_range(d1, p0, p1, p2, NULL, act_scales_64, wt_scales_32, 8u, 4u, 1);
            oxn_hvx_w8a8_relu2_pairs(d1, d1, 8u);
            HVX_Vector *s0 = (HVX_Vector *)out0;
            HVX_Vector *s1 = (HVX_Vector *)out1;
            oxn_hvx_w8a8_3pass_sf_range(s0, p0, p1, p2, NULL, act_scales_64, wt_scales_32, 12u, 3u, 1);
            oxn_hvx_w8a8_3pass_sf_range(s1, p0, p1, p2, NULL, act_scales_64, wt_scales_32, 15u, 1u, 1);
            oxn_hvx_w8a8_relu2_pairs(d1 + 8u, s0, 6u);
            oxn_hvx_w8a8_relu2_pairs(d1 + 14u, s1, 2u);
        } else {
            /* Tail 32-row tile (d1 == NULL): g=0..3 -> d0; g=4..7 -> unused out0[8..15] + out1[8..15]. */
            oxn_hvx_w8a8_3pass_sf_range(d0, p0, p1, p2, NULL, act_scales_64, wt_scales_32, 0u, 4u, 1);
            oxn_hvx_w8a8_relu2_pairs(d0, d0, 8u);
            HVX_Vector *s0 = (HVX_Vector *)out0 + 8u;
            HVX_Vector *s1 = (HVX_Vector *)out1 + 8u;
            oxn_hvx_w8a8_3pass_sf_range(s0, p0, p1, p2, NULL, act_scales_64, wt_scales_32, 4u, 2u, 1);
            oxn_hvx_w8a8_3pass_sf_range(s1, p0, p1, p2, NULL, act_scales_64, wt_scales_32, 6u, 2u, 1);
            oxn_hvx_w8a8_relu2_pairs(d0 + 8u, s0, 4u);
            oxn_hvx_w8a8_relu2_pairs(d0 + 12u, s1, 4u);
        }
    } else {
        /* acc_qf32 is dead after the final K-block combine: materialize sf there with 0 extra VTCM. */
        oxn_hvx_w8a8_3pass_sf_range(acc, p0, p1, p2, acc, act_scales_64, wt_scales_32, 0u, 8u, 0);
        if (dst1)
            oxn_hvx_w8a8_3pass_sf_range(acc + 32u, p0, p1, p2, acc, act_scales_64, wt_scales_32, 8u, 8u, 0);
        oxn_hvx_w8a8_relu2_pairs((HVX_Vector *)dst0, acc, 16u);
        if (dst1) oxn_hvx_w8a8_relu2_pairs((HVX_Vector *)dst1, acc + 32u, 16u);
    }
}

/* 2-pass fused combine + register-only RELU2T16 (zero extra VTCM).
 * In first_kblk mode, materializes sf in dst0/dst1 and dead out0/out1 (disjoint from unread p0/p1).
 * In accum mode, materializes sf into dead acc_qf32 and runs relu2_pairs into dst0/dst1. */
static __attribute__((noinline)) void oxn_hvx_w8a8_combine_2pass_relu2(
        float * restrict acc_qf32,
        uint16_t * restrict dst0,
        uint16_t * restrict dst1,
        uint8_t * restrict out0,
        uint8_t * restrict out1,
        const float * restrict act_scales_64,
        const float * restrict wt_scales_32,
        uint32_t shift,
        int first_kblk) {
    const float pow2_s       = (float)(1u << shift);
    const HVX_Vector v_sw_qf = Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(wt_scales_32), hvx_vec_splat_f32(pow2_s));
    const HVX_Vector v_sw_hf = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(v_sw_qf, v_sw_qf));
    const HVX_Vector as_hf   = hvx_w8a8_prep_act_scales_hf(act_scales_64);
    const HVX_Vector *p0     = (const HVX_Vector *)out0;
    const HVX_Vector *p1     = (const HVX_Vector *)out1;
    HVX_Vector *acc          = (HVX_Vector *)acc_qf32;

    if (first_kblk) {
        HVX_Vector *d0 = (HVX_Vector *)dst0;
        HVX_Vector *d1 = (HVX_Vector *)dst1;
        if (d1) {
            #pragma clang loop unroll(disable)
            for (uint32_t g = 0; g < 4u; ++g) {
                HVX_Vector r0, r1, r2, r3;
                hvx_w8a8_2pass_4rows_qf32(p0[g], p1[g], v_sw_hf, as_hf, g * 4u, &r0, &r1, &r2, &r3);
                d0[4u * g + 0u] = Q6_Vsf_equals_Vqf32(r0);
                d0[4u * g + 1u] = Q6_Vsf_equals_Vqf32(r1);
                d0[4u * g + 2u] = Q6_Vsf_equals_Vqf32(r2);
                d0[4u * g + 3u] = Q6_Vsf_equals_Vqf32(r3);
            }
            #pragma clang loop unroll(disable)
            for (uint32_t g = 4u; g < 8u; ++g) {
                HVX_Vector r0, r1, r2, r3;
                const uint32_t o = (g - 4u) * 4u;
                hvx_w8a8_2pass_4rows_qf32(p0[g], p1[g], v_sw_hf, as_hf, g * 4u, &r0, &r1, &r2, &r3);
                d1[o + 0u] = Q6_Vsf_equals_Vqf32(r0);
                d1[o + 1u] = Q6_Vsf_equals_Vqf32(r1);
                d1[o + 2u] = Q6_Vsf_equals_Vqf32(r2);
                d1[o + 3u] = Q6_Vsf_equals_Vqf32(r3);
            }
            oxn_hvx_w8a8_relu2_pairs(d0, d0, 8u);
            oxn_hvx_w8a8_relu2_pairs(d0 + 8u, d1, 8u);
            #pragma clang loop unroll(disable)
            for (uint32_t g = 8u; g < 12u; ++g) {
                HVX_Vector r0, r1, r2, r3;
                const uint32_t o = (g - 8u) * 4u;
                hvx_w8a8_2pass_4rows_qf32(p0[g], p1[g], v_sw_hf, as_hf, g * 4u, &r0, &r1, &r2, &r3);
                d1[o + 0u] = Q6_Vsf_equals_Vqf32(r0);
                d1[o + 1u] = Q6_Vsf_equals_Vqf32(r1);
                d1[o + 2u] = Q6_Vsf_equals_Vqf32(r2);
                d1[o + 3u] = Q6_Vsf_equals_Vqf32(r3);
            }
            oxn_hvx_w8a8_relu2_pairs(d1, d1, 8u);
            HVX_Vector *s0 = (HVX_Vector *)out0;
            HVX_Vector *s1 = (HVX_Vector *)out1;
            #pragma clang loop unroll(disable)
            for (uint32_t g = 12u; g < 15u; ++g) {
                HVX_Vector r0, r1, r2, r3;
                const uint32_t o = (g - 12u) * 4u;
                hvx_w8a8_2pass_4rows_qf32(p0[g], p1[g], v_sw_hf, as_hf, g * 4u, &r0, &r1, &r2, &r3);
                s0[o + 0u] = Q6_Vsf_equals_Vqf32(r0);
                s0[o + 1u] = Q6_Vsf_equals_Vqf32(r1);
                s0[o + 2u] = Q6_Vsf_equals_Vqf32(r2);
                s0[o + 3u] = Q6_Vsf_equals_Vqf32(r3);
            }
            {
                HVX_Vector r0, r1, r2, r3;
                hvx_w8a8_2pass_4rows_qf32(p0[15], p1[15], v_sw_hf, as_hf, 60u, &r0, &r1, &r2, &r3);
                s1[0] = Q6_Vsf_equals_Vqf32(r0);
                s1[1] = Q6_Vsf_equals_Vqf32(r1);
                s1[2] = Q6_Vsf_equals_Vqf32(r2);
                s1[3] = Q6_Vsf_equals_Vqf32(r3);
            }
            oxn_hvx_w8a8_relu2_pairs(d1 + 8u, s0, 6u);
            oxn_hvx_w8a8_relu2_pairs(d1 + 14u, s1, 2u);
        } else {
            #pragma clang loop unroll(disable)
            for (uint32_t g = 0; g < 4u; ++g) {
                HVX_Vector r0, r1, r2, r3;
                hvx_w8a8_2pass_4rows_qf32(p0[g], p1[g], v_sw_hf, as_hf, g * 4u, &r0, &r1, &r2, &r3);
                d0[4u * g + 0u] = Q6_Vsf_equals_Vqf32(r0);
                d0[4u * g + 1u] = Q6_Vsf_equals_Vqf32(r1);
                d0[4u * g + 2u] = Q6_Vsf_equals_Vqf32(r2);
                d0[4u * g + 3u] = Q6_Vsf_equals_Vqf32(r3);
            }
            oxn_hvx_w8a8_relu2_pairs(d0, d0, 8u);
            HVX_Vector *s0 = (HVX_Vector *)out0 + 8u;
            HVX_Vector *s1 = (HVX_Vector *)out1 + 8u;
            #pragma clang loop unroll(disable)
            for (uint32_t g = 4u; g < 6u; ++g) {
                HVX_Vector r0, r1, r2, r3;
                const uint32_t o = (g - 4u) * 4u;
                hvx_w8a8_2pass_4rows_qf32(p0[g], p1[g], v_sw_hf, as_hf, g * 4u, &r0, &r1, &r2, &r3);
                s0[o + 0u] = Q6_Vsf_equals_Vqf32(r0);
                s0[o + 1u] = Q6_Vsf_equals_Vqf32(r1);
                s0[o + 2u] = Q6_Vsf_equals_Vqf32(r2);
                s0[o + 3u] = Q6_Vsf_equals_Vqf32(r3);
            }
            #pragma clang loop unroll(disable)
            for (uint32_t g = 6u; g < 8u; ++g) {
                HVX_Vector r0, r1, r2, r3;
                const uint32_t o = (g - 6u) * 4u;
                hvx_w8a8_2pass_4rows_qf32(p0[g], p1[g], v_sw_hf, as_hf, g * 4u, &r0, &r1, &r2, &r3);
                s1[o + 0u] = Q6_Vsf_equals_Vqf32(r0);
                s1[o + 1u] = Q6_Vsf_equals_Vqf32(r1);
                s1[o + 2u] = Q6_Vsf_equals_Vqf32(r2);
                s1[o + 3u] = Q6_Vsf_equals_Vqf32(r3);
            }
            oxn_hvx_w8a8_relu2_pairs(d0 + 8u, s0, 4u);
            oxn_hvx_w8a8_relu2_pairs(d0 + 12u, s1, 4u);
        }
    } else {
        const uint32_t nq = dst1 ? 16u : 8u;
        #pragma clang loop unroll(disable)
        for (uint32_t g = 0; g < nq; ++g) {
            HVX_Vector r0, r1, r2, r3;
            const uint32_t m = g * 4u;
            hvx_w8a8_2pass_4rows_qf32(p0[g], p1[g], v_sw_hf, as_hf, m, &r0, &r1, &r2, &r3);
            acc[m + 0u] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(r0, acc[m + 0u]));
            acc[m + 1u] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(r1, acc[m + 1u]));
            acc[m + 2u] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(r2, acc[m + 2u]));
            acc[m + 3u] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(r3, acc[m + 3u]));
        }
        oxn_hvx_w8a8_relu2_pairs((HVX_Vector *)dst0, acc, 16u);
        if (dst1) oxn_hvx_w8a8_relu2_pairs((HVX_Vector *)dst1, acc + 32u, 16u);
    }
}

struct w8a8_prep_as_hf_job {
    const float *act_scales;
    HVX_Vector  *act_scales_hf;
    uint32_t     count;
};

static __attribute__((noinline)) void oxn_hvx_w8a8_prep_as_hf_worker(void *arg, uint32_t tid, uint32_t nw) {
    const struct w8a8_prep_as_hf_job *j = (const struct w8a8_prep_as_hf_job *)arg;
    for (uint32_t i = tid; i < j->count; i += nw) {
        j->act_scales_hf[i] = hvx_w8a8_prep_act_scales_hf(j->act_scales + (size_t)i * 64u);
    }
}

static __attribute__((noinline)) void oxn_hvx_w8a8_unpack_bias_batch(
        uint8_t * restrict w_base, uint32_t * restrict bias_base,
        HVX_Vector * restrict ws_hf_base,
        uint32_t kb_cnt, uint32_t cols, uint32_t rec_b,
        uint32_t w_blk_sz, uint32_t bias_blk_sz,
        uint32_t bias_off, int do_w4, int do_bias,
        int two_pass, uint32_t shift, uint32_t tid, uint32_t nw) {
    const uint32_t total = kb_cnt * cols;
    if (tid >= total) return;
    const uint32_t sc_off = bias_off - 128u;
    const int pow2_c = (cols != 0u && (cols & (cols - 1u)) == 0u);
    const uint32_t c_sh = pow2_c ? (uint32_t)__builtin_ctz(cols) : 0u;
    const uint32_t c_mk = cols - 1u;
    const uint32_t half = (rec_b - 256u) / 256u;
    const HVX_Vector mask = Q6_Vb_vsplat_R(15), eight = Q6_Vb_vsplat_R(8);
    if (do_w4 && pow2_c) {
        const uint32_t h4 = half >> 2;
        const uint32_t hrem = half & 3u;
        if (do_bias && two_pass && ws_hf_base) {
            const HVX_Vector v_pow2 = hvx_vec_splat_f32((float)(1u << shift));
            const HVX_Vector s0 = Q6_V_vsplat_R((int32_t)fp16_pow2_bits(9 - (int32_t)shift));
            const HVX_Vector s1 = Q6_V_vsplat_R((int32_t)fp16_pow2_bits(1 - (int32_t)shift));
            for (uint32_t k = tid; k < total; k += nw) {
                const uint32_t m = k >> c_sh;
                const uint32_t c = k & c_mk;
                uint8_t *rec = w_base + (size_t)m * w_blk_sz + (size_t)c * rec_b;
                HVX_Vector *v = (HVX_Vector *)rec;
                HVX_Vector *src = v + half;
                HVX_Vector *dst = v;
                for (uint32_t j = 0u; j < h4; ++j) {
                    const HVX_Vector x0 = src[0], x1 = src[1], x2 = src[2], x3 = src[3];
                    src += 4;
                    dst[0] = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(x0, mask), eight);
                    dst[1] = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(x0, 4), eight);
                    dst[2] = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(x1, mask), eight);
                    dst[3] = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(x1, 4), eight);
                    dst[4] = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(x2, mask), eight);
                    dst[5] = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(x2, 4), eight);
                    dst[6] = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(x3, mask), eight);
                    dst[7] = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(x3, 4), eight);
                    dst += 8;
                }
                for (uint32_t j = 0u; j < hrem; ++j) {
                    const HVX_Vector x = src[j];
                    dst[2u * j + 0u] = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(x, mask), eight);
                    dst[2u * j + 1u] = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(x, 4), eight);
                }
                const HVX_Vector v_sw_qf = Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(rec + sc_off), v_pow2);
                ws_hf_base[m * cols + c] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(v_sw_qf, v_sw_qf));
                const HVX_Vector bi = hvx_vmem(rec + bias_off);
                HVX_Vector *b = (HVX_Vector *)((uint8_t *)bias_base + (size_t)m * bias_blk_sz + (size_t)c * 512u);
                b[0] = s0; b[1] = bi;
                b[2] = s1; b[3] = bi;
            }
            return;
        }
        if (do_bias && !two_pass && !ws_hf_base) {
            const HVX_Vector s0 = Q6_V_vsplat_R((int32_t)fp16_pow2_bits(9));
            const HVX_Vector s1 = Q6_V_vsplat_R((int32_t)fp16_pow2_bits(1));
            const HVX_Vector s2 = Q6_V_vsplat_R((int32_t)fp16_pow2_bits(-7));
            for (uint32_t k = tid; k < total; k += nw) {
                const uint32_t m = k >> c_sh;
                const uint32_t c = k & c_mk;
                uint8_t *rec = w_base + (size_t)m * w_blk_sz + (size_t)c * rec_b;
                HVX_Vector *v = (HVX_Vector *)rec;
                HVX_Vector *src = v + half;
                HVX_Vector *dst = v;
                for (uint32_t j = 0u; j < h4; ++j) {
                    const HVX_Vector x0 = src[0], x1 = src[1], x2 = src[2], x3 = src[3];
                    src += 4;
                    dst[0] = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(x0, mask), eight);
                    dst[1] = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(x0, 4), eight);
                    dst[2] = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(x1, mask), eight);
                    dst[3] = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(x1, 4), eight);
                    dst[4] = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(x2, mask), eight);
                    dst[5] = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(x2, 4), eight);
                    dst[6] = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(x3, mask), eight);
                    dst[7] = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(x3, 4), eight);
                    dst += 8;
                }
                for (uint32_t j = 0u; j < hrem; ++j) {
                    const HVX_Vector x = src[j];
                    dst[2u * j + 0u] = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(x, mask), eight);
                    dst[2u * j + 1u] = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(x, 4), eight);
                }
                const HVX_Vector bi = hvx_vmem(rec + bias_off);
                HVX_Vector *b = (HVX_Vector *)((uint8_t *)bias_base + (size_t)m * bias_blk_sz + (size_t)c * 768u);
                b[0] = s0; b[1] = bi;
                b[2] = s1; b[3] = bi;
                b[4] = s2; b[5] = bi;
            }
            return;
        }
    }
    const HVX_Vector v_pow2 = hvx_vec_splat_f32((float)(1u << shift));
    const HVX_Vector s0 = Q6_V_vsplat_R((int32_t)fp16_pow2_bits(9 - (int32_t)(two_pass ? shift : 0u)));
    const HVX_Vector s1 = Q6_V_vsplat_R((int32_t)fp16_pow2_bits(1 - (int32_t)(two_pass ? shift : 0u)));
    const HVX_Vector s2 = Q6_V_vsplat_R((int32_t)fp16_pow2_bits(-7));
    for (uint32_t k = tid; k < total; k += nw) {
        const uint32_t m = pow2_c ? (k >> c_sh) : (k / cols);
        const uint32_t c = pow2_c ? (k & c_mk) : (k - m * cols);
        uint8_t *rec = w_base + (size_t)m * w_blk_sz + (size_t)c * rec_b;
        if (do_w4) {
            HVX_Vector *v = (HVX_Vector *)rec;
            for (uint32_t j = 0u; j < half; ++j) {
                HVX_Vector x = v[half + j];
                v[2u * j + 0u] = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(x, mask), eight);
                v[2u * j + 1u] = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(x, 4), eight);
            }
        }
        if (ws_hf_base) {
            const HVX_Vector v_sw_qf = Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(rec + sc_off), v_pow2);
            ws_hf_base[m * cols + c] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(v_sw_qf, v_sw_qf));
        }
        if (do_bias) {
            const HVX_Vector bi = hvx_vmem(rec + bias_off);
            if (two_pass) {
                HVX_Vector *b = (HVX_Vector *)((uint8_t *)bias_base + (size_t)m * bias_blk_sz + (size_t)c * 512u);
                b[0] = s0; b[1] = bi;
                b[2] = s1; b[3] = bi;
            } else {
                HVX_Vector *b = (HVX_Vector *)((uint8_t *)bias_base + (size_t)m * bias_blk_sz + (size_t)c * 768u);
                b[0] = s0; b[1] = bi;
                b[2] = s1; b[3] = bi;
                b[4] = s2; b[5] = bi;
            }
        }
    }
}

struct w8a8_unpack_bias_job {
    uint8_t    *w_base;
    uint32_t   *bias_base;
    HVX_Vector *ws_hf_base;
    uint32_t    kb_cnt;
    uint32_t    cols;
    uint32_t    rec_b;
    uint32_t    w_blk_sz;
    uint32_t    bias_blk_sz;
    uint32_t    bias_off;
    int         do_w4;
    int         do_bias;
    int         two_pass;
    uint32_t    shift;
};

static __attribute__((noinline)) void w8a8_unpack_bias_worker(void *arg, uint32_t tid, uint32_t nw) {
    const struct w8a8_unpack_bias_job *j = (const struct w8a8_unpack_bias_job *)arg;
    oxn_hvx_w8a8_unpack_bias_batch(j->w_base, j->bias_base, j->ws_hf_base, j->kb_cnt, j->cols, j->rec_b,
                                   j->w_blk_sz, j->bias_blk_sz, j->bias_off, j->do_w4, j->do_bias,
                                   j->two_pass, j->shift, tid, nw);
}

/* The two-byte HMX readout has already discarded the guard and sticky
 * bits. For the opt-in rounded readout keep all three bytes until the
 * owning HVX worker can resolve ties. Adding (half - 1 + retained_bit)
 * before masking is symmetric even for negative two's-complement dots.
 * Each vector lane is one dot, with the same lane order in all passes. */
static __attribute__((noinline)) void oxn_hvx_w8a8_round_tile(
        const struct w8a8_combine_job *j, uint32_t idx, uint32_t col) {
    const uint32_t count = j->kb_cnt ? j->kb_cnt : 1u;
    const HVX_Vector one = Q6_Vb_vsplat_R(1);
    for (uint32_t k = 0; k < count; ++k) {
        const float *ws = j->wt_scales + (size_t)col * j->scale_stride + k * j->wt_sc_stride;
        unsigned s = *(const uint8_t *)ws & 15u;
        if (!s) continue;
        if (s > 8u) s = 8u;
        const size_t off = (size_t)idx * OXN_W8A8_OUT_BYTES + k * j->out_kb_stride;
        HVX_Vector *lo = (HVX_Vector *)(j->out0 + off);
        HVX_Vector *mid = (HVX_Vector *)(j->out1 + off);
        HVX_Vector *hi = (HVX_Vector *)(j->out2 + off);
        const HVX_Vector base = Q6_Vb_vsplat_R((1u << (s-1u)) - 1u);
        const HVX_Vector mask = Q6_Vb_vsplat_R(256u - (1u << s));
        for (unsigned g = 0; g < 16u; ++g) {
            const HVX_Vector l = lo[g], m = mid[g];
            const HVX_Vector bit = Q6_V_vand_VV(one, s == 8u ? m : Q6_Vub_vlsr_VubR(l,s));
            const HVX_Vector a = Q6_Vb_vadd_VbVb(l, Q6_Vb_vadd_VbVb(base,bit));
            const HVX_Vector b = Q6_Vb_condacc_QVbVb(Q6_Q_vcmp_gt_VubVub(l,a),m,one);
            hi[g] = Q6_Vb_condacc_QVbVb(Q6_Q_vcmp_gt_VubVub(m,b),hi[g],one);
            mid[g] = b;
            lo[g] = Q6_V_vand_VV(a,mask);
        }
    }
}

static __attribute__((noinline)) void w8a8_combine_worker(void *arg, uint32_t tid, uint32_t nw) {
    struct w8a8_combine_job *j = (struct w8a8_combine_job *)arg;
    if (j->unpack.count) dense_unpack_worker(&j->unpack, tid, nw);
    if (j->bias_dst) {
        oxn_hvx_w8a8_build_bias_cols(j->bias_dst, j->bias_wt, j->bias_cols,
                                     j->bias_rec_b, j->bias_off, j->two_pass, j->shift,
                                     tid, nw, NULL);
    }
    const uint32_t R64 = j->R64;
    const uint32_t R32 = j->R32;
    const uint32_t Cb  = j->Cb;
    const int use_static = j->static_split;

    if (j->y_fp16 && j->swiglu) {
        const uint32_t Ch    = Cb >> 1;
        const uint32_t total = Ch * R64;
        const uint32_t striped = w8a8_striped_tiles(use_static, nw, total);
        uint32_t s_idx = tid;
        for (;;) {
            const uint32_t idx = w8a8_claim_tile(&j->next_tile, s_idx, striped, total);
            if (idx >= total) break;
            s_idx += nw;
            const uint32_t p     = idx / R64;
            const uint32_t r64   = idx - p * R64;
            const uint32_t cg    = 2u * p;
            const uint32_t cu    = cg + 1u;
            const uint32_t idx_g = cg * R64 + r64;
            const uint32_t idx_u = cu * R64 + r64;
            if (j->block_rne) {
                oxn_hvx_w8a8_round_tile(j, idx_g, cg);
                oxn_hvx_w8a8_round_tile(j, idx_u, cu);
            }

            float *acc_g   = j->acc_f32 ? (j->acc_f32 + (size_t)idx_g * 2048u) : NULL;
            float *acc_u   = j->acc_f32 ? (j->acc_f32 + (size_t)idx_u * 2048u) : NULL;
            uint8_t *og0         = (uint8_t *)(j->out0 + (size_t)idx_g * OXN_W8A8_OUT_BYTES);
            uint8_t *og1         = (uint8_t *)(j->out1 + (size_t)idx_g * OXN_W8A8_OUT_BYTES);
            const uint8_t *ou0   = j->out0 + (size_t)idx_u * OXN_W8A8_OUT_BYTES;
            const uint8_t *ou1   = j->out1 + (size_t)idx_u * OXN_W8A8_OUT_BYTES;
            const float   *as    = j->act_scales + (size_t)r64 * 64u;
            const float   *ws_g  = j->wt_scales  + (size_t)cg * j->scale_stride;
            const float   *ws_u  = j->wt_scales  + (size_t)cu * j->scale_stride;

            const uint32_t r32_0 = 2u * r64;
            const uint32_t r32_1 = r32_0 + 1u;
            uint16_t *dst0 = j->y_fp16 + (j->ycol
                ? ((size_t)p * R32 + r32_0) * OXN_TILE_ELMS
                : ((size_t)r32_0 * j->h_stride_tiles + p) * OXN_TILE_ELMS);
            uint16_t *dst1 = NULL;
            if (r32_1 < R32) {
                dst1 = j->y_fp16 + (j->ycol
                    ? ((size_t)p * R32 + r32_1) * OXN_TILE_ELMS
                    : ((size_t)r32_1 * j->h_stride_tiles + p) * OXN_TILE_ELMS);
            }

            if (j->w4 && j->two_pass && !j->first_kblk) {
                oxn_hvx_w8a8_dense_w4_swiglu(acc_g, acc_u, dst0, dst1, og0, og1, ou0, ou1,
                                         as, ws_g, ws_u, j->shift);
            } else if (j->two_pass) {
                oxn_hvx_w8a8_combine_2pass_swiglu(acc_g, acc_u, dst0, dst1,
                                                  og0, og1, ou0, ou1,
                                                  as, ws_g, ws_u, j->shift, j->first_kblk);
            } else {
                const uint8_t *og2 = j->out2 + (size_t)idx_g * OXN_W8A8_OUT_BYTES;
                const uint8_t *ou2 = j->out2 + (size_t)idx_u * OXN_W8A8_OUT_BYTES;
                oxn_hvx_w8a8_combine_3pass_swiglu(acc_g, acc_u, dst0, dst1,
                                                  og0, og1, og2, ou0, ou1, ou2,
                                                  as, ws_g, ws_u, j->first_kblk);
            }
        }
        return;
    }

    const uint32_t total = Cb * R64;
    const uint32_t striped = w8a8_striped_tiles(use_static, nw, total);
    uint32_t s_idx = tid;
    for (;;) {
        const uint32_t idx = w8a8_claim_tile(&j->next_tile, s_idx, striped, total);
        if (idx >= total) break;
        s_idx += nw;
        const uint32_t c   = idx / R64;
        const uint32_t r64 = idx - c * R64;
        if (j->block_rne) oxn_hvx_w8a8_round_tile(j, idx, c);

        float *acc = j->acc_f32 ? (j->acc_f32 + (size_t)idx * 2048u) : NULL;
        const uint8_t *o0 = j->out0 + (size_t)idx * OXN_W8A8_OUT_BYTES;
        const uint8_t *o1 = j->out1 + (size_t)idx * OXN_W8A8_OUT_BYTES;
        const float   *as = j->act_scales + (size_t)r64 * 64u;
        const float   *ws = j->wt_scales  + (size_t)c * j->scale_stride;

        uint16_t *dst0 = NULL;
        uint16_t *dst1 = NULL;
        if (j->y_fp16) {
            const uint32_t r32_0 = 2u * r64;
            const uint32_t r32_1 = r32_0 + 1u;
            dst0 = j->y_fp16 + (j->ycol
                ? ((size_t)c * R32 + r32_0) * OXN_TILE_ELMS
                : ((size_t)r32_0 * j->h_stride_tiles + c) * OXN_TILE_ELMS);
            if (r32_1 < R32) {
                dst1 = j->y_fp16 + (j->ycol
                    ? ((size_t)c * R32 + r32_1) * OXN_TILE_ELMS
                    : ((size_t)r32_1 * j->h_stride_tiles + c) * OXN_TILE_ELMS);
            }
        }

        if (j->two_pass) {
            if (j->relu2 && dst0)
                oxn_hvx_w8a8_combine_2pass_relu2(acc, dst0, dst1, (uint8_t *)o0, (uint8_t *)o1,
                                                 as, ws, j->shift, j->first_kblk);
            else
                oxn_hvx_w8a8_combine_2pass_out(acc, dst0, dst1, o0, o1, as, ws, j->shift, j->first_kblk);
        } else {
            const uint8_t *o2 = j->out2 + (size_t)idx * OXN_W8A8_OUT_BYTES;
            if (j->relu2 && dst0)
                oxn_hvx_w8a8_combine_3pass_relu2(acc, dst0, dst1, (uint8_t *)o0, (uint8_t *)o1, o2, as, ws, j->first_kblk);
            else
                oxn_hvx_w8a8_combine_3pass_out(acc, dst0, dst1, o0, o1, o2, as, ws, j->first_kblk);
        }
    }
}

static __attribute__((noinline)) void w8a8_combine_batch_worker(void *arg, uint32_t tid, uint32_t nw) {
    struct w8a8_combine_job *j = (struct w8a8_combine_job *)arg;
    if (j->unpack_kb_cnt) {
        oxn_hvx_w8a8_unpack_bias_batch(j->unpack_base, j->bias_dst, j->unpack_ws_hf,
                                       j->unpack_kb_cnt, j->unpack_cols, j->unpack_rec_b,
                                       j->unpack_w_blk_sz, j->bias_blk_sz, j->bias_off,
                                       j->w4, j->bias_dst != NULL, j->two_pass, j->shift, tid, nw);
    }
    const uint32_t R64 = j->R64;
    const uint32_t R32 = j->R32;
    const uint32_t Cb  = j->Cb;
    const uint32_t kb_cnt = j->kb_cnt ? j->kb_cnt : 1u;
    const int use_static = j->static_split;

    if (j->y_fp16 && j->swiglu) {
        const uint32_t Ch    = Cb >> 1;
        const uint32_t total = Ch * R64;
        const uint32_t striped = w8a8_striped_tiles(use_static, nw, total);
        uint32_t s_idx = tid;
        for (;;) {
            const uint32_t idx = w8a8_claim_tile(&j->next_tile, s_idx, striped, total);
            if (idx >= total) break;
            s_idx += nw;
            const uint32_t p     = idx / R64;
            const uint32_t r64   = idx - p * R64;
            const uint32_t cg    = 2u * p;
            const uint32_t cu    = cg + 1u;
            const uint32_t idx_g = cg * R64 + r64;
            const uint32_t idx_u = cu * R64 + r64;
            if (j->block_rne) {
                oxn_hvx_w8a8_round_tile(j, idx_g, cg);
                oxn_hvx_w8a8_round_tile(j, idx_u, cu);
            }

            float *acc_g   = j->acc_f32 ? (j->acc_f32 + (size_t)idx_g * 2048u) : NULL;
            float *acc_u   = j->acc_f32 ? (j->acc_f32 + (size_t)idx_u * 2048u) : NULL;
            uint8_t *og0   = (uint8_t *)(j->out0 + (size_t)idx_g * OXN_W8A8_OUT_BYTES);
            const uint8_t *ou0 = j->out0 + (size_t)idx_u * OXN_W8A8_OUT_BYTES;
            const float   *as  = j->act_scales + (size_t)r64 * 64u;
            const float   *ws_g = j->wt_scales + (size_t)cg * j->scale_stride;
            const float   *ws_u = j->wt_scales + (size_t)cu * j->scale_stride;

            const uint32_t r32_0 = 2u * r64;
            const uint32_t r32_1 = r32_0 + 1u;
            uint16_t *dst0 = j->y_fp16 + (j->ycol
                ? ((size_t)p * R32 + r32_0) * OXN_TILE_ELMS
                : ((size_t)r32_0 * j->h_stride_tiles + p) * OXN_TILE_ELMS);
            uint16_t *dst1 = NULL;
            if (r32_1 < R32) {
                dst1 = j->y_fp16 + (j->ycol
                    ? ((size_t)p * R32 + r32_1) * OXN_TILE_ELMS
                    : ((size_t)r32_1 * j->h_stride_tiles + p) * OXN_TILE_ELMS);
            }

            if (j->two_pass) {
                const HVX_Vector *as_hf   = j->act_scales_hf ? (j->act_scales_hf + r64) : NULL;
                const HVX_Vector *ws_g_hf = j->wt_scales_hf  ? (j->wt_scales_hf + cg)   : NULL;
                const HVX_Vector *ws_u_hf = j->wt_scales_hf  ? (j->wt_scales_hf + cu)   : NULL;
                oxn_hvx_w8a8_combine_2pass_batch_swiglu(
                    acc_g, acc_u, dst0, dst1, og0, ou0,
                    j->out_kb_stride, j->out_pass_stride,
                    as, j->act_sc_stride, ws_g, ws_u, j->wt_sc_stride,
                    kb_cnt, j->shift, j->first_kblk, j->w4,
                    as_hf, j->as_hf_stride, ws_g_hf, ws_u_hf, j->ws_hf_stride);
            } else {
                oxn_hvx_w8a8_combine_3pass_batch_swiglu(
                    acc_g, acc_u, dst0, dst1, og0, ou0,
                    j->out_kb_stride, j->out_pass_stride,
                    as, j->act_sc_stride, ws_g, ws_u, j->wt_sc_stride,
                    kb_cnt, j->first_kblk);
            }
        }
        return;
    }

    const uint32_t total = Cb * R64;
    const uint32_t striped = w8a8_striped_tiles(use_static, nw, total);
    uint32_t s_idx = tid;
    for (;;) {
        const uint32_t idx = w8a8_claim_tile(&j->next_tile, s_idx, striped, total);
        if (idx >= total) break;
        s_idx += nw;
        const uint32_t c   = idx / R64;
        const uint32_t r64 = idx - c * R64;
        if (j->block_rne) oxn_hvx_w8a8_round_tile(j, idx, c);

        float *acc = j->acc_f32 ? (j->acc_f32 + (size_t)idx * 2048u) : NULL;
        const uint8_t *o0 = j->out0 + (size_t)idx * OXN_W8A8_OUT_BYTES;
        const float   *as = j->act_scales + (size_t)r64 * 64u;
        const float   *ws = j->wt_scales  + (size_t)c * j->scale_stride;

        uint16_t *dst0 = NULL;
        uint16_t *dst1 = NULL;
        if (j->y_fp16) {
            const uint32_t r32_0 = 2u * r64;
            const uint32_t r32_1 = r32_0 + 1u;
            dst0 = j->y_fp16 + (j->ycol
                ? ((size_t)c * R32 + r32_0) * OXN_TILE_ELMS
                : ((size_t)r32_0 * j->h_stride_tiles + c) * OXN_TILE_ELMS);
            if (r32_1 < R32) {
                dst1 = j->y_fp16 + (j->ycol
                    ? ((size_t)c * R32 + r32_1) * OXN_TILE_ELMS
                    : ((size_t)r32_1 * j->h_stride_tiles + c) * OXN_TILE_ELMS);
            }
        }

        if (j->relu2 && dst0) {
            oxn_hvx_w8a8_combine_batch_relu2(acc, dst0, dst1, o0,
                                             j->out_kb_stride, j->out_pass_stride,
                                             as, j->act_sc_stride, ws, j->wt_sc_stride,
                                             kb_cnt, j->two_pass, j->shift, j->first_kblk);
        } else if (j->two_pass) {
            const HVX_Vector *as_hf = j->act_scales_hf ? (j->act_scales_hf + r64) : NULL;
            const HVX_Vector *ws_hf = j->wt_scales_hf  ? (j->wt_scales_hf + c)   : NULL;
            oxn_hvx_w8a8_combine_2pass_batch_out(acc, dst0, dst1, o0,
                                                 j->out_kb_stride, j->out_pass_stride,
                                                 as, j->act_sc_stride, ws, j->wt_sc_stride,
                                                 kb_cnt, j->shift, j->first_kblk,
                                                 as_hf, j->as_hf_stride, ws_hf, j->ws_hf_stride);
        } else {
            oxn_hvx_w8a8_combine_3pass_batch_out(acc, dst0, dst1, o0,
                                                 j->out_kb_stride, j->out_pass_stride,
                                                 as, j->act_sc_stride, ws, j->wt_sc_stride,
                                                 kb_cnt, j->first_kblk);
        }
    }
}

/* Async DDR writeback of y_vtcm [R32 x Cb] FP16 HMX tiles to y_ddr. */
static int w8a8_push_y_block(dma_queue *dq, uint32_t *pushed, uint32_t *popped,
                             uint16_t *y_ddr, const uint16_t *y_vtcm,
                             uint32_t r32_0, uint32_t R32, uint32_t c0, uint32_t Cb,
                             uint32_t nrt, uint32_t not_, int ycol, uint64_t *wait_pc) {
    if (ycol) {
        for (uint32_t c = 0; c < Cb; ++c) {
            if (*pushed - *popped >= 48u) {
                *wait_pc += w8a8_wait(dq, popped, *popped);
            }
            uint8_t *dst       = (uint8_t *)y_ddr + ((size_t)(c0 + c) * nrt + r32_0) * OXN_TILE_BYTES;
            const uint8_t *src = (const uint8_t *)(y_vtcm + (size_t)c * R32 * OXN_TILE_ELMS);
            if (!dma_queue_push(dq, dma_make_data(dst, src),
                                R32 * OXN_TILE_BYTES, R32 * OXN_TILE_BYTES, R32 * OXN_TILE_BYTES, 1)) {
                return OXN_GEMM_EDMA;
            }
            (*pushed)++;
        }
    } else if (not_ * OXN_TILE_BYTES <= 65535u) {
        if (*pushed - *popped >= 48u) {
            *wait_pc += w8a8_wait(dq, popped, *popped);
        }
        uint8_t *dst = (uint8_t *)y_ddr + ((size_t)r32_0 * not_ + c0) * OXN_TILE_BYTES;
        if (!dma_queue_push(dq, dma_make_data(dst, (const uint8_t *)y_vtcm),
                            not_ * OXN_TILE_BYTES, Cb * OXN_TILE_BYTES, Cb * OXN_TILE_BYTES, R32)) {
            return OXN_GEMM_EDMA;
        }
        (*pushed)++;
    } else {
        for (uint32_t r = 0; r < R32; ++r) {
            if (*pushed - *popped >= 48u) {
                *wait_pc += w8a8_wait(dq, popped, *popped);
            }
            uint8_t *dst       = (uint8_t *)y_ddr + ((size_t)(r32_0 + r) * not_ + c0) * OXN_TILE_BYTES;
            const uint8_t *src = (const uint8_t *)(y_vtcm + (size_t)r * Cb * OXN_TILE_ELMS);
            if (!dma_queue_push(dq, dma_make_data(dst, src),
                                Cb * OXN_TILE_BYTES, Cb * OXN_TILE_BYTES, Cb * OXN_TILE_BYTES, 1)) {
                return OXN_GEMM_EDMA;
            }
            (*pushed)++;
        }
    }
    return 0;
}

/* Push all nkb weight records for column block [c0 .. c0 + Cb) into contiguous wbuf_full. */
static int w8a8_push_w_cb_full(dma_queue *dq, uint32_t *pushed, uint32_t *popped,
                               uint8_t *wbuf_full, const uint8_t *w_ddr,
                               uint32_t c0, uint32_t Cb, uint32_t not_, uint32_t nkb,
                               uint32_t rec_b, uint32_t wire, uint64_t *wait_pc) {
    const uint32_t w_bytes = Cb * rec_b;
    for (uint32_t kb = 0; kb < nkb; ++kb) {
        if (*pushed - *popped >= 48u) {
            *wait_pc += w8a8_wait(dq, popped, *popped);
        }
        const uint8_t *src = w_ddr + ((size_t)kb * not_ + c0) * wire;
        uint8_t *dst       = wbuf_full + (size_t)kb * w_bytes;
        if (!dense_weight_dma(dq, dst, src, Cb, rec_b, wire)) {
            return OXN_GEMM_EDMA;
        }
        (*pushed)++;
    }
    return 0;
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

/* =========================================================================
 * Wave E45: Combine-free FP16 HMX fast path for W4 (and K_blk <= 128).
 *
 * Unpacks W4 (or W8 K_blk <= 128) records directly into FP16 HMX weight.hf
 * tiles (q_w * ws_f32 * boost_col, per-column power-of-2 guard in [-14..14])
 * and runs activation.hf x weight.hf -> after.hf across all K in one shot:
 *   - 0 activation quantization error (uses raw FP16 X tiles directly)
 *   - 0 K_blk combine loop (eliminates the 75-79% combine wall completely!)
 *   - 0-diff parity between W4 and expanded W8 records (identical math)
 *   - Supports ycol=0/1, local_x, local_y, swiglu, small T, odd nrt.
 * ========================================================================= */
static inline uint32_t w8a8_hor_u32(HVX_Vector v) {
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 64));
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 32));
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 16));
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 8));
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 4));
    return (uint32_t)Q6_R_vextract_VR(v, 0);
}

/* Wave E48: 16-bin centered piecewise-quadratic g(x)^2 = (16 * tanh(x / 16) / x)^2.
 * 4 FP16 vlut16 tables (c0, p0, p1, p2) promoted to Wqf32 via vmpy(., 1.0h)
 * (even/odd layout matches Wqf32(xp) natively: zero vshuff/vdeal, zero Vhf=Vqf16 output jam,
 * full FP16 subnormal precision). Standalone max_ulp <= 2 across all 65,536 IEEE FP16 inputs;
 * end-to-end with HMX: max_ulp <= 4, relL2 ~ 5.8e-04 (~8x tighter than INT8). */
static const uint16_t oxn_r2h_c0[64] __attribute__((aligned(128))) = {
    0x4100, 0, 0x4780, 0, 0x4a40, 0, 0x4c60, 0, 0x4da0, 0, 0x4ee0, 0, 0x5010, 0, 0x50b0, 0,
    0x5150, 0, 0x51f0, 0, 0x5290, 0, 0x5330, 0, 0x53d0, 0, 0x5438, 0, 0x5488, 0, 0x54d8, 0,
};
static const uint16_t oxn_r2h_p0[64] __attribute__((aligned(128))) = {
    0x3bdf, 0, 0x3af5, 0, 0x3999, 0, 0x3843, 0, 0x365c, 0, 0x34c3, 0, 0x333d, 0, 0x319d, 0,
    0x3072, 0, 0x2f2f, 0, 0x2de9, 0, 0x2cf1, 0, 0x2c30, 0, 0x2b30, 0, 0x2a3b, 0, 0x2974, 0,
};
static const uint16_t oxn_r2h_p1[64] __attribute__((aligned(128))) = {
    0xa25c, 0, 0xa7c4, 0, 0xa879, 0, 0xa7d1, 0, 0xa5fd, 0, 0xa454, 0, 0xa228, 0, 0xa065, 0,
    0x9e5e, 0, 0x9cb4, 0, 0x9b18, 0, 0x9974, 0, 0x9845, 0, 0x96cd, 0, 0x9580, 0, 0x9481, 0,
};
static const uint16_t oxn_r2h_p2[64] __attribute__((aligned(128))) = {
    0x98dc, 0, 0x9497, 0, 0x07d1, 0, 0x1180, 0, 0x11db, 0, 0x10ad, 0, 0x0eb8, 0, 0x0ca4, 0,
    0x0a5d, 0, 0x0866, 0, 0x062c, 0, 0x046a, 0, 0x0338, 0, 0x0264, 0, 0x01cf, 0, 0x0164, 0,
};

static inline HVX_Vector oxn_r2h_lut(HVX_Vector k_b, HVX_Vector tbl) {
    const HVX_VectorPair p = Q6_Wh_vlut16_VbVhI(k_b, tbl, 0);
    return Q6_Vh_vshuffe_VhVh(Q6_V_hi_W(p), Q6_V_lo_W(p));
}

static __attribute__((noinline)) void oxn_hvx_w8a8_relu2_hf_tile(
        uint16_t *dst_hf, const uint16_t *src_hf) {
    const HVX_Vector zero   = Q6_V_vzero();
    const HVX_Vector abs_h  = Q6_Vh_vsplat_R(0x7fffu);
    const HVX_Vector exp_h  = Q6_Vh_vsplat_R(0x7c00u);
    const HVX_Vector c_02h  = Q6_Vh_vsplat_R(0x3266u); /* 0.2h */
    const HVX_Vector c_16h  = Q6_Vh_vsplat_R(0x4c00u); /* 16.0h */
    const HVX_Vector c_kmax = Q6_Vh_vsplat_R(0x4fffu); /* < 32.0h (x < 80.0h) */
    const HVX_Vector c_256h = Q6_Vh_vsplat_R(0x5c00u); /* 256.0 in IEEE FP16 */
    const HVX_Vector v_1hf  = Q6_Vh_vsplat_R(0x3c00u);
    const HVX_Vector m_lo   = Q6_V_vsplat_R(0x0000000fu);
    const HVX_Vector m_hi   = Q6_V_vsplat_R(0x000f0000u);
    const HVX_Vector t_c0   = hvx_vmem(oxn_r2h_c0);
    const HVX_Vector t_p0   = hvx_vmem(oxn_r2h_p0);
    const HVX_Vector t_p1   = hvx_vmem(oxn_r2h_p1);
    const HVX_Vector t_p2   = hvx_vmem(oxn_r2h_p2);
    const HVX_Vector *s = (const HVX_Vector *)src_hf;
    HVX_Vector *d = (HVX_Vector *)dst_hf;
    #pragma clang loop unroll(disable)
    for (uint32_t i = 0u; i < 16u; i += 2u) {
        const HVX_Vector xA  = s[i];
        const HVX_Vector xB  = s[i + 1u];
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
        /* Look up 4 FP16 tables (c0, p2, p1, p0) and promote to Wqf32 (matching Wqf32(xp) layout!). */
        const HVX_VectorPair xpAw = Q6_Wqf32_vmpy_VhfVhf(xpA, v_1hf);
        const HVX_VectorPair xpBw = Q6_Wqf32_vmpy_VhfVhf(xpB, v_1hf);
        const HVX_VectorPair c0Aw = Q6_Wqf32_vmpy_VhfVhf(oxn_r2h_lut(kbA, t_c0), v_1hf);
        const HVX_VectorPair c0Bw = Q6_Wqf32_vmpy_VhfVhf(oxn_r2h_lut(kbB, t_c0), v_1hf);
        const HVX_Vector dA0 = Q6_Vqf32_vsub_Vqf32Vqf32(Q6_V_lo_W(xpAw), Q6_V_lo_W(c0Aw));
        const HVX_Vector dA1 = Q6_Vqf32_vsub_Vqf32Vqf32(Q6_V_hi_W(xpAw), Q6_V_hi_W(c0Aw));
        const HVX_Vector dB0 = Q6_Vqf32_vsub_Vqf32Vqf32(Q6_V_lo_W(xpBw), Q6_V_lo_W(c0Bw));
        const HVX_Vector dB1 = Q6_Vqf32_vsub_Vqf32Vqf32(Q6_V_hi_W(xpBw), Q6_V_hi_W(c0Bw));
        const HVX_VectorPair p2Aw = Q6_Wqf32_vmpy_VhfVhf(oxn_r2h_lut(kbA, t_p2), v_1hf);
        const HVX_VectorPair p2Bw = Q6_Wqf32_vmpy_VhfVhf(oxn_r2h_lut(kbB, t_p2), v_1hf);
        const HVX_VectorPair p1Aw = Q6_Wqf32_vmpy_VhfVhf(oxn_r2h_lut(kbA, t_p1), v_1hf);
        const HVX_VectorPair p1Bw = Q6_Wqf32_vmpy_VhfVhf(oxn_r2h_lut(kbB, t_p1), v_1hf);
        const HVX_Vector tA0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(dA0, Q6_V_lo_W(p2Aw)), Q6_V_lo_W(p1Aw));
        const HVX_Vector tA1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(dA1, Q6_V_hi_W(p2Aw)), Q6_V_hi_W(p1Aw));
        const HVX_Vector tB0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(dB0, Q6_V_lo_W(p2Bw)), Q6_V_lo_W(p1Bw));
        const HVX_Vector tB1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(dB1, Q6_V_hi_W(p2Bw)), Q6_V_hi_W(p1Bw));
        const HVX_VectorPair p0Aw = Q6_Wqf32_vmpy_VhfVhf(oxn_r2h_lut(kbA, t_p0), v_1hf);
        const HVX_VectorPair p0Bw = Q6_Wqf32_vmpy_VhfVhf(oxn_r2h_lut(kbB, t_p0), v_1hf);
        const HVX_Vector vA0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(dA0, tA0), Q6_V_lo_W(p0Aw));
        const HVX_Vector vA1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(dA1, tA1), Q6_V_hi_W(p0Aw));
        const HVX_Vector vB0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(dB0, tB0), Q6_V_lo_W(p0Bw));
        const HVX_Vector vB1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(dB1, tB1), Q6_V_hi_W(p0Bw));
        const HVX_Vector x2A0 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(xpAw), Q6_V_lo_W(xpAw));
        const HVX_Vector x2A1 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(xpAw), Q6_V_hi_W(xpAw));
        const HVX_Vector x2B0 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(xpBw), Q6_V_lo_W(xpBw));
        const HVX_Vector x2B1 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(xpBw), Q6_V_hi_W(xpBw));
        d[i]      = Q6_V_vmux_QVV(satA, c_256h, Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
                        Q6_Vqf32_vmpy_Vqf32Vqf32(x2A1, vA1), Q6_Vqf32_vmpy_Vqf32Vqf32(x2A0, vA0))));
        d[i + 1u] = Q6_V_vmux_QVV(satB, c_256h, Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
                        Q6_Vqf32_vmpy_Vqf32Vqf32(x2B1, vB1), Q6_Vqf32_vmpy_Vqf32Vqf32(x2B0, vB0))));
    }
}

static __attribute__((noinline)) void oxn_hvx_w8a8_hf_unpack_col(
        uint16_t * restrict dst_col,
        uint32_t * restrict bias_col,
        const uint8_t * restrict src_col,
        uint32_t nkb, uint32_t nkt_blk, uint32_t kb_stride, uint32_t sc_off, int do_w4) {
    const HVX_Vector v_abs_mask = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector v_zero     = Q6_V_vzero();
    const HVX_Vector v_pos_inf  = Q6_V_vsplat_R(0x7f800000);
    const HVX_Vector v_one_f    = hvx_vec_splat_f32(1.0f);

    /* Scan per-column max(|ws|) and min_nz(|ws|) across all nkb K-blocks. */
    HVX_Vector vmax = v_zero;
    HVX_Vector vmin = v_pos_inf;
    for (uint32_t kb = 0u; kb < nkb; ++kb) {
        const HVX_Vector s = Q6_V_vand_VV(hvx_vmem(src_col + (size_t)kb * kb_stride + sc_off), v_abs_mask);
        vmax = Q6_Vsf_vmax_VsfVsf(vmax, s);
        const HVX_VectorPred nz = Q6_Q_vcmp_gt_VsfVsf(s, v_zero);
        vmin = Q6_Vsf_vmin_VsfVsf(vmin, Q6_V_vmux_QVV(nz, s, v_pos_inf));
    }

    const float max_ok = do_w4 ? 4096.0f : 256.0f;
    const HVX_Vector v_max_ok = hvx_vec_splat_f32(max_ok);
    const HVX_Vector v_min_ok = hvx_vec_splat_f32(2.0e-4f);
    const HVX_Vector v_bad = Q6_V_vand_QV(
        Q6_Q_or_QQ(Q6_Q_vcmp_gt_VuwVuw(vmax, v_max_ok), Q6_Q_vcmp_gt_VuwVuw(v_min_ok, vmin)),
        Q6_V_vsplat_R(1));

    int any_scaled = 0;
    HVX_Vector v_boost_f = v_one_f;
    if (__builtin_expect(w8a8_hor_u32(v_bad) == 0u, 1)) {
        hvx_vmem(bias_col)      = Q6_V_vsplat_R(0x3c00);
        hvx_vmem(bias_col + 32) = v_zero;
    } else {
        float boost_arr[32] __attribute__((aligned(128)));
        uint32_t bias_arr[32] __attribute__((aligned(128)));
        float max_arr[32] __attribute__((aligned(128)));
        float min_arr[32] __attribute__((aligned(128)));
        hvx_vmem(max_arr) = vmax;
        hvx_vmem(min_arr) = vmin;
        for (uint32_t nl = 0u; nl < 32u; ++nl) {
            float mx = max_arr[nl];
            float mn = min_arr[nl];
            uint32_t mb; memcpy(&mb, &mx, 4);
            if ((mb & 0x7f800000u) == 0x7f800000u || mx == 0.0f || (mx <= max_ok && mn >= 2.0e-4f)) {
                boost_arr[nl] = 1.0f;
                bias_arr[nl]  = 0x3c00u;
            } else {
                int32_t exp_b = (int32_t)((mb >> 23) & 0xffu) - 127;
                int32_t target = do_w4 ? 7 : 3;
                int32_t e = target - exp_b;
                if (e > 14) e = 14;
                if (e < -14) e = -14;
                uint32_t bf_bits = (uint32_t)(127 + e) << 23;
                float bf; memcpy(&bf, &bf_bits, 4);
                boost_arr[nl] = bf;
                bias_arr[nl]  = fp16_pow2_bits(-e);
                any_scaled = 1;
            }
        }
        hvx_vmem(bias_col)      = hvx_vmem(bias_arr);
        hvx_vmem(bias_col + 32) = v_zero;
        if (any_scaled) v_boost_f = hvx_vmem(boost_arr);
    }

    const HVX_Vector mask15  = Q6_Vb_vsplat_R(15);
    const HVX_Vector eight   = Q6_Vb_vsplat_R(8);
    const uint32_t half_vecs = nkt_blk * 4u; /* packed 128B vectors per W4 K_blk */
    uint16_t *dst_p = dst_col;

    for (uint32_t kb = 0u; kb < nkb; ++kb) {
        const uint8_t *rec = src_col + (size_t)kb * kb_stride;
        HVX_Vector v_sc_q = any_scaled
            ? Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(rec + sc_off), v_boost_f)
            : Q6_Vqf32_vadd_VsfVsf(hvx_vmem(rec + sc_off), v_zero);
        HVX_Vector v_sc   = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(v_sc_q, v_sc_q));

        const HVX_Vector *vp_in = (const HVX_Vector *)rec;
        if (do_w4) {
            for (uint32_t j = 0u; j < half_vecs; ++j) {
                const HVX_Vector x  = vp_in[j];
                const HVX_Vector b0 = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(x, mask15), eight);
                const HVX_Vector b1 = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(x, 4), eight);
                const HVX_VectorPair u0 = Q6_Wh_vunpack_Vb(Q6_Vh_vdeal_Vh(b0));
                const HVX_VectorPair u1 = Q6_Wh_vunpack_Vb(Q6_Vh_vdeal_Vh(b1));
                hvx_vmem(dst_p +   0u) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(u0)), v_sc));
                hvx_vmem(dst_p +  64u) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(u0)), v_sc));
                hvx_vmem(dst_p + 128u) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(u1)), v_sc));
                hvx_vmem(dst_p + 192u) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(u1)), v_sc));
                dst_p += 256u;
            }
        } else {
            const uint32_t n_vec = half_vecs * 2u;
            for (uint32_t j = 0u; j + 1u < n_vec; j += 2u) {
                const HVX_VectorPair u0 = Q6_Wh_vunpack_Vb(Q6_Vh_vdeal_Vh(vp_in[j + 0u]));
                const HVX_VectorPair u1 = Q6_Wh_vunpack_Vb(Q6_Vh_vdeal_Vh(vp_in[j + 1u]));
                hvx_vmem(dst_p +   0u) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(u0)), v_sc));
                hvx_vmem(dst_p +  64u) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(u0)), v_sc));
                hvx_vmem(dst_p + 128u) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(u1)), v_sc));
                hvx_vmem(dst_p + 192u) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(u1)), v_sc));
                dst_p += 256u;
            }
        }
    }
}

struct w8a8_hf_aux_job {
    uint32_t       total_slots; /* consistent stride across pool + optional T0 */
    /* Optional in-place FP16 X_NONNEG clamp (x >= 0) */
    HVX_Vector    *clamp_x;
    uint32_t       clamp_vecs;
    /* Optional unpack of next cb weights */
    uint16_t      *dst_hf;
    uint32_t      *bias_hf;
    const uint8_t *src_w;
    uint32_t       Cb_u;
    uint32_t       nkb;
    uint32_t       nkt_blk;
    uint32_t       wire;
    uint32_t       sc_off;
    int            do_w4;
    /* Optional SwiGLU of previous cb gate+up FP16 tiles */
    const uint16_t *gu_src;
    uint16_t       *y_dst;
    uint32_t        R_sw;
    uint32_t        Cb_sw;
    uint32_t        h_stride_tiles;
    int             ycol;
    /* Optional in-place RELU2T16 of previous cb FP16 tiles */
    uint16_t       *r2_tiles;
    uint32_t        R_r2;
    uint32_t        Cb_r2;
    uint32_t        r2_stride_r;
    uint32_t        r2_stride_c;
};

static __attribute__((noinline)) void oxn_hvx_w8a8_hf_aux_worker(void *arg, uint32_t tid, uint32_t nw) {
    const struct w8a8_hf_aux_job *j = (const struct w8a8_hf_aux_job *)arg;
    const uint32_t stride = j->total_slots ? j->total_slots : nw;
    if (tid >= stride) return;
    if (j->clamp_x) {
        const HVX_Vector zero = Q6_V_vzero();
        HVX_Vector *x = j->clamp_x;
        const uint32_t nv = j->clamp_vecs;
        for (uint32_t i = tid; i < nv; i += stride) {
            x[i] = Q6_Vh_vmax_VhVh(x[i], zero);
        }
    }
    if (j->gu_src) {
        const uint32_t Ch = j->Cb_sw >> 1;
        const uint32_t R  = j->R_sw;
        const uint32_t total = Ch * R;
        for (uint32_t idx = tid; idx < total; idx += stride) {
            const uint32_t p = idx / R;
            const uint32_t r = idx - p * R;
            const uint16_t *g_src = j->gu_src + ((size_t)(2u * p) * R + r) * OXN_TILE_ELMS;
            const uint16_t *u_src = j->gu_src + ((size_t)(2u * p + 1u) * R + r) * OXN_TILE_ELMS;
            uint16_t *dst = j->y_dst + (j->ycol
                ? ((size_t)p * R + r) * OXN_TILE_ELMS
                : ((size_t)r * j->h_stride_tiles + p) * OXN_TILE_ELMS);
            HVX_Vector *d = (HVX_Vector *)dst;
            const HVX_Vector *g = (const HVX_Vector *)g_src;
            for (uint32_t i = 0u; i < 16u; ++i) d[i] = g[i];
            oxn_hvx_w8a8_swiglu_2tiles_fast(dst, NULL, u_src, NULL);
        }
    }
    if (j->r2_tiles) {
        const uint32_t C = j->Cb_r2;
        const uint32_t R = j->R_r2;
        const uint32_t total = C * R;
        for (uint32_t idx = tid; idx < total; idx += stride) {
            const uint32_t c = idx / R;
            const uint32_t r = idx - c * R;
            uint16_t *tile = j->r2_tiles + ((size_t)c * j->r2_stride_c + (size_t)r * j->r2_stride_r) * OXN_TILE_ELMS;
            oxn_hvx_w8a8_relu2_hf_tile(tile, tile);
        }
    }
    if (j->dst_hf) {
        const size_t col_hf_elms = (size_t)j->nkb * j->nkt_blk * OXN_TILE_ELMS;
        const uint32_t kb_stride = j->Cb_u * j->wire;
        for (uint32_t c = tid; c < j->Cb_u; c += stride) {
            oxn_hvx_w8a8_hf_unpack_col(
                j->dst_hf + (size_t)c * col_hf_elms,
                j->bias_hf + (size_t)c * 64u,
                j->src_w + (size_t)c * j->wire,
                j->nkb, j->nkt_blk, kb_stride, j->sc_off, j->do_w4);
        }
    }
}

/* Pure T0 HMX FP16 dot block (ZERO HVX!): out is [R, C] (ycol=0) or [C, R] (ycol=1). */
static void oxn_hmx_w8a8_dot_block_hf(uint16_t * restrict out,
                                      uint32_t out_stride_r, uint32_t out_stride_c,
                                      const uint16_t * restrict act,
                                      const uint16_t * restrict wt,
                                      const uint32_t * restrict bias_cols,
                                      uint32_t R, uint32_t C, uint32_t nkt) {
    const size_t dot_stride = (size_t)nkt * OXN_TILE_ELMS;
    const uint32_t n_loops  = nkt / 32u;
    const uint32_t rem      = nkt % 32u;
    const uint32_t rem_rng  = 2048u * rem - 1u;
    for (uint32_t c = 0u; c < C; ++c) {
        asm volatile(HMX_SET_BIAS("%0") :: "r"((unsigned int)(bias_cols + (size_t)c * 64u)));
        const uint16_t *col_base = wt + (size_t)c * dot_stride;
        const uint16_t *row_base = act;
        uint16_t *out_tile = out + (size_t)c * out_stride_c * OXN_TILE_ELMS;
        for (uint32_t r = 0u; r < R; ++r) {
            const uint16_t *rt = row_base;
            const uint16_t *ct = col_base;
            asm volatile(HMX_CLRACC_F16());
            for (uint32_t l = 0u; l < n_loops; ++l) {
                asm volatile(HMX_LOAD_MPY_DEEP_F16("%1", "%2", "%0")
                             :: "r"(65535u), "r"(rt), "r"(ct));
                rt += 32u * OXN_TILE_ELMS;
                ct += 32u * OXN_TILE_ELMS;
            }
            if (rem) {
                asm volatile(HMX_LOAD_MPY_DEEP_F16("%1", "%2", "%0")
                             :: "r"(rem_rng), "r"(rt), "r"(ct));
            }
            asm volatile(HMX_STORE_AFTER_F16("%0", "%1")
                         :: "r"(out_tile), "r"(0) : "memory");
            row_base += dot_stride;
            out_tile += out_stride_r * OXN_TILE_ELMS;
        }
    }
}

/* Returns 1 if handled via FP16 HMX, 0 to fall through to INT8 path (e.g. tiny vtcm_cap). */
static int oxn_hmx_w8a8_dot_block_fp16(
        uint8_t * vtcm, uint32_t vtcm_bytes, dma_queue * dq,
        struct oxn_hvx_pool * pool, int use_pool, int t0_hvx, uint32_t prep_slots,
        const uint16_t * x_ddr, const uint8_t * w_ddr, uint16_t * y_ddr,
        uint32_t T, uint32_t K, uint32_t O, uint32_t K_blk,
        int ycol, int swiglu, int relu2, int nonneg, int w4, int local_x, int local_y,
        struct oxn_gemm_stats * st) {
    const uint32_t nrt     = T / 32u;
    const uint32_t nkt     = K / 32u;
    const uint32_t nkb     = K / K_blk;
    const uint32_t nkt_blk = K_blk / 32u;
    const uint32_t not_    = O / 32u;
    const uint32_t not_out = swiglu ? (not_ >> 1) : not_;
    const uint32_t wire    = w4 ? (16u * K_blk + 256u) : (uint32_t)oxn_w8a8_kblk_col_bytes(K_blk);
    const uint32_t sc_off  = w4 ? (16u * K_blk) : (nkt_blk * OXN_W8A8_WT_BYTES);
    const uint32_t c_min   = swiglu ? 2u : 1u;
    const uint32_t qcap    = dma_queue_capacity(dq);
    const uint32_t dma_lim = (qcap > 64u) ? ((qcap - 32u < 256u) ? (qcap - 32u) : 256u) : 48u;
    const uint32_t total_slots = use_pool ? (t0_hvx ? prep_slots : pool->active_workers) : 1u;

    /* Pick largest R (<= 16) and C in {8, 4, 2, 1} with depth=3 preferred (beats d=2 on v73). */
    static const uint32_t c_cands[] = { 8u, 4u, 2u, 1u };
    const uint32_t r_lim = (nrt < 16u) ? nrt : 16u;
    uint32_t R = 0u, C = 0u, depth = 0u, best_passes = 0xffffffffu;
    for (uint32_t rc = r_lim; rc >= 1u; --rc) {
        const uint32_t passes = (nrt + rc - 1u) / rc;
        if (passes > best_passes) break;
        const uint64_t act_sz = local_x ? 0ull : w8a8_au2048((uint64_t)rc * nkt * OXN_TILE_BYTES);
        if (act_sz >= vtcm_bytes) continue;
        const uint64_t avail = vtcm_bytes - act_sz;
        for (size_t ci = 0; ci < sizeof(c_cands) / sizeof(c_cands[0]); ++ci) {
            const uint32_t cc = c_cands[ci] < not_ ? c_cands[ci] : not_;
            if (ci > 0 && cc == (c_cands[ci - 1] < not_ ? c_cands[ci - 1] : not_)) continue;
            if (swiglu && (cc < c_min || (cc & 1u))) continue;
            const uint32_t n_cb = (not_ + cc - 1u) / cc;
            const uint32_t dmin = (n_cb >= 3u && cc != 4u) ? 3u : (n_cb > 1u ? 2u : 1u);
            const uint32_t cc_out = swiglu ? (cc >> 1) : cc;
            const uint64_t wraw_sz = w8a8_au2048((uint64_t)cc * nkb * wire);
            const uint64_t whf_sz  = w8a8_au2048((uint64_t)cc * nkt * OXN_TILE_BYTES);
            const uint64_t bi_sz   = w8a8_au2048((uint64_t)cc * 256u);
            const uint64_t gu_sz   = swiglu ? w8a8_au2048((uint64_t)rc * cc * OXN_TILE_BYTES) : 0ull;
            const uint64_t y_sz    = local_y ? 0ull : w8a8_au2048((uint64_t)rc * cc_out * OXN_TILE_BYTES);
            const uint64_t n_ybuf  = (n_cb > 1u) ? 2ull : 1ull;
            const uint64_t n_gu    = (swiglu && n_cb > 1u) ? 2ull : (swiglu ? 1ull : 0ull);
            const uint64_t need    = (uint64_t)dmin * (wraw_sz + whf_sz + bi_sz) + n_gu * gu_sz + n_ybuf * y_sz;
            if (need <= avail) {
                R = (nrt + passes - 1u) / passes;
                C = cc;
                depth = dmin;
                if (depth < 3u && n_cb >= 3u && (uint64_t)(depth + 1u) * (wraw_sz + whf_sz + bi_sz) + n_gu * gu_sz + n_ybuf * y_sz <= avail) {
                    depth = 3u;
                }
                best_passes = passes;
                goto found_plan;
            }
        }
    }
    return 0;

found_plan:;
    const uint32_t n_cb    = (not_ + C - 1u) / C;
    const uint32_t C_out   = swiglu ? (C >> 1) : C;
    const uint32_t n_ybuf  = (n_cb > 1u) ? 2u : 1u;
    const uint32_t n_gu    = (swiglu && n_cb > 1u) ? 2u : (swiglu ? 1u : 0u);
    const uint32_t act_sz  = local_x ? 0u : w8a8_au2048(R * nkt * OXN_TILE_BYTES);
    const uint32_t wraw_sz = w8a8_au2048(C * nkb * wire);
    const uint32_t whf_sz  = w8a8_au2048(C * nkt * OXN_TILE_BYTES);
    const uint32_t bi_sz   = w8a8_au2048(C * 256u);
    const uint32_t gu_sz   = swiglu ? w8a8_au2048(R * C * OXN_TILE_BYTES) : 0u;
    const uint32_t y_sz    = local_y ? 0u : w8a8_au2048(R * C_out * OXN_TILE_BYTES);

    uint8_t *p = vtcm;
    uint16_t *act_vtcm = local_x ? NULL : (uint16_t *)p;
    p += act_sz;
    uint8_t *wraw_buf[3] = { NULL, NULL, NULL };
    uint16_t *whf_buf[3] = { NULL, NULL, NULL };
    uint32_t *bi_buf[3]  = { NULL, NULL, NULL };
    for (uint32_t i = 0u; i < depth; ++i) {
        wraw_buf[i] = p; p += wraw_sz;
        whf_buf[i]  = (uint16_t *)p; p += whf_sz;
        bi_buf[i]   = (uint32_t *)p; p += bi_sz;
    }
    uint16_t *gu_buf[2] = { NULL, NULL };
    if (swiglu) {
        gu_buf[0] = (uint16_t *)p; p += gu_sz;
        gu_buf[1] = (n_gu > 1u) ? (uint16_t *)p : gu_buf[0];
        if (n_gu > 1u) p += gu_sz;
    }
    uint16_t *y_buf[2] = { NULL, NULL };
    if (!local_y) {
        y_buf[0] = (uint16_t *)p; p += y_sz;
        y_buf[1] = (n_ybuf > 1u) ? (uint16_t *)p : y_buf[0];
        if (n_ybuf > 1u) p += y_sz;
    }
    st->vtcm_used = (uint32_t)(p - vtcm);
    if (st->vtcm_used > vtcm_bytes) return 0;
    st->rblk = R;
    st->cblk = C;

    uint32_t pushed = 0u, popped = 0u;
    const uint32_t n_rb = (nrt + R - 1u) / R;
    const int has_epi = swiglu || relu2;
    for (uint32_t rb = 0u; rb < n_rb; ++rb) {
        const uint32_t r0 = rb * R;
        const uint32_t Rb = (nrt - r0) < R ? (nrt - r0) : R;
        const uint16_t *x_act = local_x ? (x_ddr + (size_t)r0 * nkt * OXN_TILE_ELMS) : act_vtcm;
        uint32_t w_seq[3] = { 0u, 0u, 0u };
        uint8_t  w_unp[3] = { 0u, 0u, 0u };
        uint32_t y_seq[2] = { 0u, 0u };
        int      y_val[2] = { 0, 0 };

        /* Push w[0] BEFORE x_ddr so w[0] lands early and unpacks in parallel with x_ddr DMA! */
        if (n_cb > 0u) {
            const uint32_t Cb0 = not_ < C ? not_ : C;
            const uint32_t row_b = Cb0 * wire;
            for (uint32_t kb = 0u; kb < nkb; ++kb) {
                if (pushed - popped >= dma_lim) st->wait_pcycles += w8a8_wait(dq, &popped, popped);
                const uint8_t *wsrc = w_ddr + (size_t)kb * not_ * wire;
                uint8_t *wdst = wraw_buf[0] + (size_t)kb * row_b;
                if (!dma_queue_push(dq, dma_make_data(wdst, wsrc), row_b, row_b, row_b, 1)) {
                    return OXN_GEMM_EDMA;
                }
                pushed++;
            }
            w_seq[0] = pushed - 1u;
        }
        uint32_t xseq = 0u;
        int need_x_wait = 0;
        if (!local_x) {
            const uint32_t xb = Rb * nkt * OXN_TILE_BYTES;
            if (!dma_queue_push(dq, dma_make_data(act_vtcm, x_ddr + (size_t)r0 * nkt * OXN_TILE_ELMS), xb, xb, xb, 1)) {
                return OXN_GEMM_EDMA;
            }
            xseq = pushed++;
            need_x_wait = 1;
        }
        for (uint32_t i = 1u; i < depth && i < n_cb; ++i) {
            const uint32_t c0 = i * C;
            const uint32_t Cb = (not_ - c0) < C ? (not_ - c0) : C;
            const uint32_t row_b = Cb * wire;
            for (uint32_t kb = 0u; kb < nkb; ++kb) {
                if (pushed - popped >= dma_lim) st->wait_pcycles += w8a8_wait(dq, &popped, popped);
                const uint8_t *wsrc = w_ddr + ((size_t)kb * not_ + c0) * wire;
                uint8_t *wdst = wraw_buf[i] + (size_t)kb * row_b;
                if (!dma_queue_push(dq, dma_make_data(wdst, wsrc), row_b, row_b, row_b, 1)) {
                    return OXN_GEMM_EDMA;
                }
                pushed++;
            }
            w_seq[i] = pushed - 1u;
        }

        struct w8a8_hf_aux_job aj = {0};
        int aux_pending = 0;
        int need_x_clamp = (nonneg && !local_x);
        /* Overlap w[0] unpack right under x_ddr DMA! */
        if (n_cb > 0u && use_pool && !t0_hvx) {
            st->wait_pcycles += w8a8_wait(dq, &popped, w_seq[0]);
            const uint32_t Cb0 = not_ < C ? not_ : C;
            memset(&aj, 0, sizeof(aj));
            aj.total_slots = total_slots;
            aj.dst_hf = whf_buf[0]; aj.bias_hf = bi_buf[0]; aj.src_w = wraw_buf[0];
            aj.Cb_u = Cb0; aj.nkb = nkb; aj.nkt_blk = nkt_blk; aj.wire = wire; aj.sc_off = sc_off; aj.do_w4 = w4;
            w_unp[0] = 1u;
            oxn_hvx_pool_submit(pool, oxn_hvx_w8a8_hf_aux_worker, &aj);
            aux_pending = 1;
        }
        if (need_x_wait) st->wait_pcycles += w8a8_wait(dq, &popped, xseq);
        uint32_t pend_c0 = 0u, pend_Cb = 0u, pend_yb = 0u;
        int pend_has_y = 0;

        for (uint32_t cb = 0u; cb < n_cb; ++cb) {
            const uint32_t c0 = cb * C;
            const uint32_t Cb = (not_ - c0) < C ? (not_ - c0) : C;
            const uint32_t wb = cb % depth;
            const uint32_t yb = cb & 1u;
            const uint32_t Cb_out = swiglu ? (Cb >> 1) : Cb;

            if (!w_unp[wb] || need_x_clamp || aux_pending) {
                if (aux_pending) {
                    const uint64_t d0 = w8a8_cycles();
                    oxn_hvx_pool_wait(pool);
                    aux_pending = 0;
                    st->deq_pcycles += w8a8_cycles() - d0;
                    if (pend_has_y && !local_y) {
                        const int rc = w8a8_push_y_block(dq, &pushed, &popped, y_ddr, y_buf[pend_yb],
                                                         r0, Rb, pend_c0, pend_Cb, nrt, not_out, ycol, &st->wait_pcycles);
                        if (rc) return rc;
                        y_seq[pend_yb] = pushed - 1u;
                        y_val[pend_yb] = 1;
                        pend_has_y = 0;
                    }
                }
                if (!w_unp[wb] || need_x_clamp) {
                    memset(&aj, 0, sizeof(aj));
                    aj.total_slots = total_slots;
                    if (need_x_clamp) {
                        aj.clamp_x = (HVX_Vector *)act_vtcm;
                        aj.clamp_vecs = Rb * nkt * 16u;
                        need_x_clamp = 0;
                    }
                    if (!w_unp[wb]) {
                        st->wait_pcycles += w8a8_wait(dq, &popped, w_seq[wb]);
                        aj.dst_hf = whf_buf[wb];
                        aj.bias_hf = bi_buf[wb];
                        aj.src_w = wraw_buf[wb];
                        aj.Cb_u = Cb; aj.nkb = nkb; aj.nkt_blk = nkt_blk; aj.wire = wire; aj.sc_off = sc_off; aj.do_w4 = w4;
                        w_unp[wb] = 1u;
                    }
                    const uint64_t d0 = w8a8_cycles();
                    if (use_pool) {
                        oxn_hvx_pool_submit(pool, oxn_hvx_w8a8_hf_aux_worker, &aj);
                        if (t0_hvx) oxn_hvx_w8a8_hf_aux_worker(&aj, pool->active_workers, total_slots);
                        oxn_hvx_pool_wait(pool);
                    } else {
                        oxn_hvx_w8a8_hf_aux_worker(&aj, 0u, 1u);
                    }
                    st->deq_pcycles += w8a8_cycles() - d0;
                }
            }

            if (!has_epi && !local_y && y_val[yb]) {
                st->wait_pcycles += w8a8_wait(dq, &popped, y_seq[yb]);
                y_val[yb] = 0;
            }

            uint16_t *hmx_out = swiglu
                ? gu_buf[yb]
                : (local_y
                    ? (y_ddr + (ycol ? ((size_t)c0 * nrt + r0) : ((size_t)r0 * not_out + c0)) * OXN_TILE_ELMS)
                    : y_buf[yb]);
            const uint32_t os_r = swiglu ? 1u : (ycol ? 1u : (local_y ? not_out : Cb));
            const uint32_t os_c = swiglu ? Rb : (ycol ? (local_y ? nrt : Rb) : 1u);

            int submitted = 0;
            const int need_prev_epi = (has_epi && cb > 0u);
            const uint32_t ncb = cb + 1u;
            const int can_unp_next = (use_pool && !t0_hvx && depth >= 2u && ncb < n_cb && !w_unp[ncb % depth]);
            if (use_pool && !t0_hvx && (need_prev_epi || can_unp_next)) {
                memset(&aj, 0, sizeof(aj));
                aj.total_slots = total_slots;
                if (can_unp_next) {
                    const uint32_t nwb = ncb % depth;
                    const uint32_t nc0 = ncb * C;
                    const uint32_t nCb = (not_ - nc0) < C ? (not_ - nc0) : C;
                    if (w8a8_wait_ready(dq, &popped, w_seq[nwb]) || !need_prev_epi) {
                        st->wait_pcycles += w8a8_wait(dq, &popped, w_seq[nwb]);
                        aj.dst_hf = whf_buf[nwb]; aj.bias_hf = bi_buf[nwb]; aj.src_w = wraw_buf[nwb];
                        aj.Cb_u = nCb; aj.nkb = nkb; aj.nkt_blk = nkt_blk; aj.wire = wire; aj.sc_off = sc_off; aj.do_w4 = w4;
                        w_unp[nwb] = 1u;
                    }
                }
                if (need_prev_epi) {
                    const uint32_t pyb = (cb - 1u) & 1u;
                    const uint32_t pc0 = (cb - 1u) * C;
                    const uint32_t pCb = (not_ - pc0) < C ? (not_ - pc0) : C;
                    if (swiglu) {
                        if (!local_y && y_val[pyb]) {
                            st->wait_pcycles += w8a8_wait(dq, &popped, y_seq[pyb]);
                            y_val[pyb] = 0;
                        }
                        aj.gu_src = gu_buf[pyb];
                        aj.y_dst  = local_y
                            ? (y_ddr + (ycol ? ((size_t)(pc0 >> 1) * nrt + r0) : ((size_t)r0 * not_out + (pc0 >> 1))) * OXN_TILE_ELMS)
                            : y_buf[pyb];
                        aj.R_sw = Rb; aj.Cb_sw = pCb;
                        aj.h_stride_tiles = local_y ? not_out : (pCb >> 1);
                        aj.ycol = ycol;
                        pend_yb = pyb; pend_c0 = pc0 >> 1; pend_Cb = pCb >> 1; pend_has_y = 1;
                    } else {
                        aj.r2_tiles = local_y
                            ? (y_ddr + (ycol ? ((size_t)pc0 * nrt + r0) : ((size_t)r0 * not_out + pc0)) * OXN_TILE_ELMS)
                            : y_buf[pyb];
                        aj.R_r2 = Rb; aj.Cb_r2 = pCb;
                        aj.r2_stride_r = ycol ? 1u : (local_y ? not_out : pCb);
                        aj.r2_stride_c = ycol ? (local_y ? nrt : Rb) : 1u;
                        pend_yb = pyb; pend_c0 = pc0; pend_Cb = pCb; pend_has_y = 1;
                    }
                }
                if (aj.dst_hf || aj.gu_src || aj.r2_tiles) {
                    oxn_hvx_pool_submit(pool, oxn_hvx_w8a8_hf_aux_worker, &aj);
                    aux_pending = 1;
                    submitted = 1;
                }
            }

            if (relu2 && !local_y && y_val[yb]) {
                st->wait_pcycles += w8a8_wait(dq, &popped, y_seq[yb]);
                y_val[yb] = 0;
            }
            const uint64_t h0 = w8a8_cycles();
            oxn_hmx_w8a8_dot_block_hf(hmx_out, os_r, os_c, x_act, whf_buf[wb], bi_buf[wb], Rb, Cb, nkt);
            asm volatile("syncht" ::: "memory");
            st->hmx_pcycles += w8a8_cycles() - h0;
            st->steps += Rb * Cb;

            if (submitted && aux_pending) {
                const uint64_t d0 = w8a8_cycles();
                oxn_hvx_pool_wait(pool);
                aux_pending = 0;
                st->deq_pcycles += w8a8_cycles() - d0;
                if (pend_has_y && !local_y) {
                    const int rc = w8a8_push_y_block(dq, &pushed, &popped, y_ddr, y_buf[pend_yb],
                                                     r0, Rb, pend_c0, pend_Cb, nrt, not_out, ycol, &st->wait_pcycles);
                    if (rc) return rc;
                    y_seq[pend_yb] = pushed - 1u;
                    y_val[pend_yb] = 1;
                    pend_has_y = 0;
                }
            }

            /* Refill weight slot just consumed by cb into cb + depth (after syncht & pool wait
             * so DMA queue pushes never stall or contend with active HMX execution). */
            const uint32_t ref_cb = cb + depth;
            if (ref_cb < n_cb) {
                const uint32_t rc0 = ref_cb * C;
                const uint32_t rCb = (not_ - rc0) < C ? (not_ - rc0) : C;
                const uint32_t row_b = rCb * wire;
                for (uint32_t kb = 0u; kb < nkb; ++kb) {
                    if (pushed - popped >= dma_lim) st->wait_pcycles += w8a8_wait(dq, &popped, popped);
                    const uint8_t *wsrc = w_ddr + ((size_t)kb * not_ + rc0) * wire;
                    uint8_t *wdst = wraw_buf[wb] + (size_t)kb * row_b;
                    if (!dma_queue_push(dq, dma_make_data(wdst, wsrc), row_b, row_b, row_b, 1)) {
                        return OXN_GEMM_EDMA;
                    }
                    pushed++;
                }
                w_seq[wb] = pushed - 1u;
                w_unp[wb] = 0u;
            }

            /* Synchronous in-loop epilogue for !use_pool || t0_hvx (never drop blocks 0..n_cb-2!). */
            if (has_epi && (!use_pool || t0_hvx)) {
                if (swiglu && !local_y && y_val[yb]) {
                    st->wait_pcycles += w8a8_wait(dq, &popped, y_seq[yb]);
                    y_val[yb] = 0;
                }
                memset(&aj, 0, sizeof(aj));
                aj.total_slots = total_slots;
                if (swiglu) {
                    aj.gu_src = gu_buf[yb];
                    aj.y_dst  = local_y
                        ? (y_ddr + (ycol ? ((size_t)(c0 >> 1) * nrt + r0) : ((size_t)r0 * not_out + (c0 >> 1))) * OXN_TILE_ELMS)
                        : y_buf[yb];
                    aj.R_sw = Rb; aj.Cb_sw = Cb;
                    aj.h_stride_tiles = local_y ? not_out : (Cb >> 1);
                    aj.ycol = ycol;
                } else {
                    aj.r2_tiles = hmx_out;
                    aj.R_r2 = Rb; aj.Cb_r2 = Cb;
                    aj.r2_stride_r = os_r; aj.r2_stride_c = os_c;
                }
                const uint64_t d0 = w8a8_cycles();
                if (use_pool) {
                    oxn_hvx_pool_submit(pool, oxn_hvx_w8a8_hf_aux_worker, &aj);
                    oxn_hvx_w8a8_hf_aux_worker(&aj, pool->active_workers, total_slots);
                    oxn_hvx_pool_wait(pool);
                } else {
                    oxn_hvx_w8a8_hf_aux_worker(&aj, 0u, 1u);
                }
                st->deq_pcycles += w8a8_cycles() - d0;
                if (!local_y) {
                    const int rc = w8a8_push_y_block(dq, &pushed, &popped, y_ddr, y_buf[yb],
                                                     r0, Rb, swiglu ? (c0 >> 1) : c0, Cb_out,
                                                     nrt, not_out, ycol, &st->wait_pcycles);
                    if (rc) return rc;
                    y_seq[yb] = pushed - 1u;
                    y_val[yb] = 1;
                }
            } else if (!has_epi && !local_y) {
                const int rc = w8a8_push_y_block(dq, &pushed, &popped, y_ddr, y_buf[yb],
                                                 r0, Rb, c0, Cb_out, nrt, not_out, ycol, &st->wait_pcycles);
                if (rc) return rc;
                y_seq[yb] = pushed - 1u;
                y_val[yb] = 1;
            }
        }

        if (has_epi && use_pool && !t0_hvx) {
            const uint32_t lcb = n_cb - 1u;
            const uint32_t lyb = lcb & 1u;
            const uint32_t lc0 = lcb * C;
            const uint32_t lCb = (not_ - lc0) < C ? (not_ - lc0) : C;
            if (swiglu && !local_y && y_val[lyb]) {
                st->wait_pcycles += w8a8_wait(dq, &popped, y_seq[lyb]);
                y_val[lyb] = 0;
            }
            memset(&aj, 0, sizeof(aj));
            aj.total_slots = total_slots;
            if (swiglu) {
                aj.gu_src = gu_buf[lyb];
                aj.y_dst  = local_y
                    ? (y_ddr + (ycol ? ((size_t)(lc0 >> 1) * nrt + r0) : ((size_t)r0 * not_out + (lc0 >> 1))) * OXN_TILE_ELMS)
                    : y_buf[lyb];
                aj.R_sw = Rb; aj.Cb_sw = lCb;
                aj.h_stride_tiles = local_y ? not_out : (lCb >> 1);
                aj.ycol = ycol;
            } else {
                aj.r2_tiles = local_y
                    ? (y_ddr + (ycol ? ((size_t)lc0 * nrt + r0) : ((size_t)r0 * not_out + lc0)) * OXN_TILE_ELMS)
                    : y_buf[lyb];
                aj.R_r2 = Rb; aj.Cb_r2 = lCb;
                aj.r2_stride_r = ycol ? 1u : (local_y ? not_out : lCb);
                aj.r2_stride_c = ycol ? (local_y ? nrt : Rb) : 1u;
            }
            const uint64_t d0 = w8a8_cycles();
            oxn_hvx_pool_submit(pool, oxn_hvx_w8a8_hf_aux_worker, &aj);
            oxn_hvx_pool_wait(pool);
            st->deq_pcycles += w8a8_cycles() - d0;
            if (!local_y) {
                const int rc = w8a8_push_y_block(dq, &pushed, &popped, y_ddr, y_buf[lyb],
                                                 r0, Rb, swiglu ? (lc0 >> 1) : lc0, swiglu ? (lCb >> 1) : lCb,
                                                 nrt, not_out, ycol, &st->wait_pcycles);
                if (rc) return rc;
                y_seq[lyb] = pushed - 1u;
                y_val[lyb] = 1;
            }
        }
        if (popped < pushed) st->wait_pcycles += w8a8_wait(dq, &popped, pushed - 1u);
    }
    return 1;
}

int oxn_gemm_w8a8_hmx(uint8_t * vtcm, uint32_t vtcm_bytes, dma_queue * dq,
                      struct oxn_hvx_pool * pool,
                      const uint16_t * x_ddr, const uint8_t * w_ddr, uint16_t * y_ddr,
                      uint32_t T, uint32_t K, uint32_t O, uint32_t K_blk,
                      uint32_t flags, uint32_t shift_plus_1,
                      int resident_edge, const uint8_t *lut_ddr,
                      struct oxn_w8a8_input *prev, struct oxn_gemm_stats * st) {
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

    /* Layout, zero point and rotation determine packing. Readout, output order and
     * SwiGLU affect only the epilogue, so mixed siblings may share X. */
    const uint32_t pack_flags = flags & (OXN_W8A8_F_FWHT64 | OXN_W8A8_F_X_TILES | OXN_W8A8_F_X_NONNEG);
    const int same_input = prev && prev->x == x_ddr && prev->t == T &&
                           prev->k == K && prev->k_blk == K_blk && prev->flags == pack_flags;
    if (prev) prev->x = NULL; /* Path B and multi-strip plans overwrite the prefix. */

    const int ycol     = (flags & OXN_W8A8_F_YCOL) != 0u;
    const int use_fwht = (flags & OXN_W8A8_F_FWHT64) != 0u;
    const int two_pass = (flags & OXN_W8A8_F_2PASS) != 0u;
    const int nonneg   = (flags & OXN_W8A8_F_X_NONNEG) != 0u;
    const int x_tiles  = (flags & OXN_W8A8_F_X_TILES) != 0u;
    const int swiglu   = (flags & OXN_W8A8_F_SWIGLU) != 0u;
    const uint32_t shift = oxn_w8a8_eff_shift(K_blk, flags, shift_plus_1);
    if (nonneg) {
        if (!x_tiles || use_fwht) return OXN_GEMM_EDIM;
        if (two_pass) {
            if (K_blk > 1024u || (K_blk > 512u && shift < 5u) || (K_blk > 256u && shift < 4u)) {
                return OXN_GEMM_EDIM;
            }
        } else if (K_blk > 256u) {
            return OXN_GEMM_EDIM;
        }
    }
    if (swiglu && (O % 64u)) return OXN_GEMM_EDIM;
    const int block_rne = use_fwht && !two_pass && shift_plus_1 == 1u &&
                          (K_blk == 256u || K_blk == 512u);
    const uint32_t n_passes = two_pass ? 2u : 3u;

    const uint32_t nrt     = T / 32u;
    const uint32_t n_r64   = (nrt + 1u) / 2u;
    const uint32_t nkt     = K / 32u;
    const uint32_t nkb     = K / K_blk;
    const uint32_t nkt_blk = K_blk / 32u;
    const uint32_t not_    = O / 32u;
    /* A resident pair retains the original FP16 boundary. HVX workers
     * address the full activation directly, bypassing both UDMA queues. */
    const int relu2 = (flags & OXN_W8A8_F_RELU2T16) != 0u;
    const int local_y = resident_edge && (swiglu || relu2);
    const int local_x = resident_edge && !local_y;
    (void)lut_ddr;
    if (relu2 && swiglu) return OXN_GEMM_EDIM;
    const uint32_t not_out = swiglu ? (not_ >> 1) : not_;
    const uint32_t rec_b   = (uint32_t)oxn_w8a8_kblk_col_bytes(K_blk);
    const int w4 = (flags & OXN_W8A8_F_W4) != 0u;
    const uint32_t wire = w4 ? 16u * K_blk + 256u : rec_b;
    const size_t   sc_off  = (size_t)nkt_blk * OXN_W8A8_WT_BYTES;
    const uint32_t bias_off = (uint32_t)sc_off + 128u;

    /* Acquire HVX pool first so VTCM scratch sizing knows exact thread slot count
     * (4 dedicated HVX workers + non-HVX T0 on v73; up to 7+T0 on v81). */
    int use_pool = 0;
    if (pool && pool->n_workers > 0u) {
        if (oxn_hvx_pool_enter(pool) > 0u) use_pool = 1;
    }
    int t0_hvx = oxn_hvx_t0_lock(pool);
    if (!use_pool && !t0_hvx) {
        return OXN_GEMM_EVTCM;
    }
    const uint32_t prep_slots = (use_pool ? pool->active_workers : 0u) + (t0_hvx ? 1u : 0u);
    const uint32_t t0_tid     = use_pool ? pool->active_workers : 0u;
    const uint32_t x_f32_sz   = w8a8_au2048(prep_slots * 4u * K_blk * 4u);

    if (x_tiles && !use_fwht && (w4 || K_blk <= 256u || (relu2 && !two_pass))) {
        const int hf_rc = oxn_hmx_w8a8_dot_block_fp16(
            vtcm, vtcm_bytes, dq, pool, use_pool, t0_hvx, prep_slots,
            x_ddr, w_ddr, y_ddr, T, K, O, K_blk,
            ycol, swiglu, relu2, nonneg, w4, local_x, local_y, st);
        if (hf_rc != 0) {
            if (t0_hvx) oxn_hvx_t0_unlock(pool);
            if (use_pool) oxn_hvx_pool_leave(pool);
            st->pcycles = w8a8_cycles() - t_start;
            return (hf_rc > 0) ? 0 : hf_rc;
        }
    }

    /* ---- Plan Path A: rb64-outer (single-pass activation prep + cross-cb 4-way pipeline) ----
     * With per-thread x_f32 scratch, R_prep chunking, and acc_sz = 0 when nkb == 1,
     * K_blk = 1024/2048 fits at full R64 even in 1 MB VTCM. */
    const uint32_t r64_cap_lim = (n_r64 < 16u) ? n_r64 : 16u;
    uint32_t best_passes_a = 0xffffffffu, best_R64_a = 0u, best_C32_a = 0u, best_Rprep_a = 0u;
    /* Try 12 columns before halving a 16-column strip. This keeps four
     * workers balanced when a full row pass fits at 12 but not at 16. */
    static const uint32_t c_cands[] = { 16u, 12u, 8u, 4u, 2u, 1u };
    for (size_t ci = 0; ci < sizeof(c_cands) / sizeof(c_cands[0]); ++ci) {
        const uint32_t C = c_cands[ci] < not_ ? c_cands[ci] : not_;
        if (swiglu && (C < 2u || (C & 1u))) continue;
        const uint32_t C_out  = swiglu ? (C >> 1) : C;
        const uint32_t n_cb_c = (not_ + C - 1u) / C;
        const uint32_t n_wbuf = ((uint64_t)n_cb_c * nkb > 1ull) ? 2u : 1u;
        const uint32_t n_ybuf = (n_cb_c > 1u) ? 2u : 1u;
        for (uint32_t R = r64_cap_lim; R >= 1u; --R) {
            const uint64_t act_ub_sz   = w8a8_au2048(R * nkt * OXN_W8A8_ACT_BYTES);
            const uint64_t act_sc_sz   = w8a8_au2048(nkb * R * 64u * 4u);
            const uint64_t fixed       = (nonneg ? 2048ull : 0ull) + act_ub_sz + act_sc_sz;
            if (fixed >= vtcm_bytes) continue;
            const uint64_t avail       = vtcm_bytes - fixed;

            const uint64_t w_blk_sz    = w8a8_au2048(C * rec_b);
            const uint64_t bias_buf_sz = nonneg ? 0ull : w8a8_au2048(C * n_passes * 256u);
            const uint64_t out_slot_sz = w8a8_au2048(n_passes * R * C * OXN_W8A8_OUT_BYTES);
            const uint64_t acc_sz      = (nkb > 1u) ? (uint64_t)w8a8_au2048(R * C * 64u * 32u * 4u) : 0ull;
            const uint64_t y_blk_sz    = local_y ? 0u : w8a8_au2048(2u * R * C_out * OXN_TILE_BYTES);
            const uint64_t ov_gemm     = (uint64_t)n_wbuf * (w_blk_sz + bias_buf_sz)
                                       + 2ull * out_slot_sz + acc_sz + (uint64_t)n_ybuf * y_blk_sz;
            if (ov_gemm > avail) continue;

            /* Find largest Phase A prep chunk R_prep in 1..R that fits in avail */
            uint32_t rprep = 0u;
            for (uint32_t rp = R; rp >= 1u; --rp) {
                const uint64_t x_raw_sz = local_x ? 0u : w8a8_au2048(rp * 64u * K_blk * 2u);
                const uint64_t n_xbuf   = (nkb > 1u || rp < R) ? 2ull : 1ull;
                if (n_xbuf * x_raw_sz + (uint64_t)x_f32_sz <= avail) {
                    rprep = rp;
                    break;
                }
            }
            if (!rprep) continue;

            const uint32_t passes = (n_r64 + R - 1u) / R;
            const uint32_t steps_c    = n_cb_c * nkb;
            const uint32_t steps_best = best_C32_a ? (((not_ + best_C32_a - 1u) / best_C32_a) * nkb) : 0u;
            const int c_has_pipe    = (steps_c >= 2u);
            const int best_has_pipe = (steps_best >= 2u);
            if (passes < best_passes_a ||
                (passes == best_passes_a &&
                 (c_has_pipe > best_has_pipe || (c_has_pipe == best_has_pipe && C > best_C32_a)))) {
                best_passes_a = passes;
                best_R64_a    = (n_r64 + passes - 1u) / passes;
                best_C32_a    = C;
                best_Rprep_a  = (rprep < best_R64_a) ? rprep : best_R64_a;
            }
            break;
        }
    }

    /* ---- Plan Path B: Weight-Stationary cb-outer / rb64-inner (each cb weight read ONCE!) ----
     * Holds all nkb records of column block cb in VTCM across all rb64 row blocks, and only
     * buffers 1 K_blk of quantized activations at a time (huge VTCM savings when K >> K_blk). */
    uint32_t best_ncb_b = 0xffffffffu, best_R64_b = 0u, best_C32_b = 0u;
    if (best_R64_a == 0u || best_passes_a > 1u) {
        for (size_t ci = 0; ci < sizeof(c_cands) / sizeof(c_cands[0]); ++ci) {
            const uint32_t C = c_cands[ci] < not_ ? c_cands[ci] : not_;
            if (swiglu && (C < 2u || (C & 1u))) continue;
            if (ci > 0 && C == (c_cands[ci - 1] < not_ ? c_cands[ci - 1] : not_)) continue;
            const uint32_t C_out    = swiglu ? (C >> 1) : C;
            const uint32_t n_cb_c   = (not_ + C - 1u) / C;
            const uint32_t n_wbuf   = (n_cb_c > 1u) ? 2u : 1u;
            const uint64_t wfull_sz    = w8a8_au2048(nkb * C * rec_b);
            const uint64_t bias_buf_sz = nonneg ? 0ull : w8a8_au2048(C * n_passes * 256u);
            const uint64_t w_fixed     = (nonneg ? 2048ull : 0ull) + (uint64_t)n_wbuf * wfull_sz + bias_buf_sz + (uint64_t)x_f32_sz;
            if (w_fixed >= vtcm_bytes) continue;
            const uint64_t avail    = vtcm_bytes - w_fixed;

            for (uint32_t R = r64_cap_lim; R >= 1u; --R) {
                const uint32_t n_rb_c      = (n_r64 + R - 1u) / R;
                const uint32_t n_xbuf      = ((uint64_t)n_rb_c * nkb > 1ull) ? 2u : 1u;
                const uint32_t n_ybuf      = (n_rb_c > 1u) ? 2u : 1u;
                const uint64_t x_raw_sz    = local_x ? 0u : w8a8_au2048(R * 64u * K_blk * 2u);
                const uint64_t act_ub_sz   = w8a8_au2048(R * nkt_blk * OXN_W8A8_ACT_BYTES);
                const uint64_t act_sc_sz   = w8a8_au2048(R * 64u * 4u);
                const uint64_t out_slot_sz = w8a8_au2048(n_passes * R * C * OXN_W8A8_OUT_BYTES);
                const uint64_t acc_sz      = (nkb > 1u) ? (uint64_t)w8a8_au2048(R * C * 64u * 32u * 4u) : 0ull;
                const uint64_t y_blk_sz    = local_y ? 0u : w8a8_au2048(2u * R * C_out * OXN_TILE_BYTES);
                const uint64_t need_r      = (uint64_t)n_xbuf * x_raw_sz + act_ub_sz + act_sc_sz
                                           + out_slot_sz + acc_sz + (uint64_t)n_ybuf * y_blk_sz;
                if (need_r <= avail) {
                    if (n_cb_c < best_ncb_b || (n_cb_c == best_ncb_b && R > best_R64_b)) {
                        best_ncb_b = n_cb_c;
                        best_R64_b = (n_r64 + n_rb_c - 1u) / n_rb_c;
                        best_C32_b = C;
                    }
                    break;
                }
            }
        }
    }

    /* Choose Path B (cb-outer weight-stationary) when Path A fails to fit OR when Path A
     * would re-read weights across multiple rb64 passes and Path B's weight DDR savings
     * outweigh its extra activation prep (strictly better when best_ncb_b == 1!). */
    int use_cb_outer = 0;
    if (best_R64_a == 0u) {
        if (best_R64_b == 0u) {
            if (t0_hvx) oxn_hvx_t0_unlock(pool);
            if (use_pool) oxn_hvx_pool_leave(pool);
            return OXN_GEMM_EVTCM;
        }
        use_cb_outer = 1;
    } else if (best_R64_b > 0u && best_passes_a > 1u) {
        if ((flags & OXN_W8A8_F_WEIGHT_OUTER) || best_ncb_b == 1u ||
            (uint64_t)(best_passes_a - 1u) * O > (uint64_t)(best_ncb_b - 1u) * 4ull * T) {
            use_cb_outer = 1;
        }
    }

    uint32_t pushed = 0u, popped = 0u;
    int rc = 0;

    if (use_cb_outer) {
        /* =====================================================================
         * Path B: Weight-Stationary cb-outer / rb64-inner
         * Each weight column block cb (all nkb records) is read from DDR ONCE!
         * ===================================================================== */
        const uint32_t R64    = best_R64_b;
        const uint32_t C32    = best_C32_b;
        const uint32_t n_cb   = (not_ + C32 - 1u) / C32;
        const uint32_t n_rb64 = (n_r64 + R64 - 1u) / R64;
        const uint32_t n_wbuf = (n_cb > 1u) ? 2u : 1u;
        const uint32_t n_xbuf = ((uint64_t)n_rb64 * nkb > 1ull) ? 2u : 1u;
        const uint32_t n_ybuf = (n_rb64 > 1u) ? 2u : 1u;

        uint8_t *p = vtcm;
        uint32_t *zero_bias3 = NULL;
        if (nonneg) { zero_bias3 = (uint32_t *)p;           p += 2048u; }
        const uint32_t bias_buf_sz = nonneg ? 0u : w8a8_au2048(C32 * n_passes * 256u);
        uint32_t *bias_buf = nonneg ? zero_bias3 : (uint32_t *)p;
        p += bias_buf_sz;
        const uint32_t wfull_sz = w8a8_au2048(nkb * C32 * rec_b);
        uint8_t *wbuf_full[2];
        wbuf_full[0] = p;                                   p += wfull_sz;
        wbuf_full[1] = (n_wbuf > 1u) ? p : wbuf_full[0];    if (n_wbuf > 1u) p += wfull_sz;
        float *x_f32        = (float *)p;                   p += x_f32_sz;
        const uint32_t x_raw_sz = local_x ? 0u : w8a8_au2048(R64 * 64u * K_blk * 2u);
        uint16_t *x_raw[2];
        x_raw[0] = (uint16_t *)p;                           p += x_raw_sz;
        x_raw[1] = (n_xbuf > 1u) ? (uint16_t *)p : x_raw[0]; if (n_xbuf > 1u) p += x_raw_sz;
        uint8_t  *act_ub_blk  = p;                          p += w8a8_au2048(R64 * nkt_blk * OXN_W8A8_ACT_BYTES);
        float    *act_sc_blk  = (float *)p;                 p += w8a8_au2048(R64 * 64u * 4u);
        uint8_t  *out_buf     = p;                          p += w8a8_au2048(n_passes * R64 * C32 * OXN_W8A8_OUT_BYTES);
        const uint32_t acc_sz = (nkb > 1u) ? w8a8_au2048(R64 * C32 * 64u * 32u * 4u) : 0u;
        float    *acc_f32     = acc_sz ? (float *)p : NULL; p += acc_sz;
        const uint32_t C32_out  = swiglu ? (C32 >> 1) : C32;
        const uint32_t y_blk_sz = local_y ? 0u : w8a8_au2048(2u * R64 * C32_out * OXN_TILE_BYTES);
        uint16_t *y_fp16[2];
        y_fp16[0] = (uint16_t *)p;                          p += y_blk_sz;
        y_fp16[1] = (n_ybuf > 1u) ? (uint16_t *)p : y_fp16[0]; if (n_ybuf > 1u) p += y_blk_sz;

        st->vtcm_used = (uint32_t)(p - vtcm);
        if (st->vtcm_used > vtcm_bytes) {
            if (t0_hvx) oxn_hvx_t0_unlock(pool);
            if (use_pool) oxn_hvx_pool_leave(pool);
            return OXN_GEMM_EVTCM;
        }
        if (nonneg) {
            if (two_pass) init_zero_bias_2pass(zero_bias3, shift);
            else          init_zero_bias_3pass(zero_bias3);
        }

        uint32_t w_seq[2] = { 0u, 0u };
        {
            const uint32_t Cb0 = (not_ < C32) ? not_ : C32;
            rc = w8a8_push_w_cb_full(dq, &pushed, &popped, wbuf_full[0], w_ddr,
                                     0u, Cb0, not_, nkb, rec_b, wire, &st->wait_pcycles);
            if (!rc) w_seq[0] = pushed - 1u;
        }

        const uint32_t total_rk = n_rb64 * nkb;
        uint32_t out_seq[2] = { 0u, 0u };
        int out_valid[2] = { 0, 0 };

        for (uint32_t cb = 0; cb < n_cb && !rc; ++cb) {
            const uint32_t c0 = cb * C32;
            const uint32_t Cb = (not_ - c0) < C32 ? (not_ - c0) : C32;
            const uint32_t wb = cb & 1u;

            /* Wait for cb weights, then immediately start prefetching cb + 1 */
            st->wait_pcycles += w8a8_wait(dq, &popped, w_seq[wb]);
            if (cb + 1u < n_cb) {
                const uint32_t c1  = (cb + 1u) * C32;
                const uint32_t Cb1 = (not_ - c1) < C32 ? (not_ - c1) : C32;
                rc = w8a8_push_w_cb_full(dq, &pushed, &popped, wbuf_full[wb ^ 1u], w_ddr,
                                         c1, Cb1, not_, nkb, rec_b, wire, &st->wait_pcycles);
                if (rc) break;
                w_seq[wb ^ 1u] = pushed - 1u;
            }

            if (w4) {
                struct dense_unpack job = {wbuf_full[wb], Cb * nkb, rec_b};
                if (use_pool) {
                    oxn_hvx_pool_submit(pool, dense_unpack_worker, &job);
                    oxn_hvx_pool_wait(pool);
                } else {
                    dense_unpack_worker(&job, 0, 1);
                    asm volatile("syncht" ::: "memory");
                }
            }
            /* Kick off first activation K-block prefetch for (rb64=0, kb=0) */
            uint32_t x_seq[2] = { 0u, 0u };
            if (!local_x) {
                const uint32_t Rb0  = (n_r64 < R64) ? n_r64 : R64;
                const uint32_t R32_0 = (nrt < Rb0 * 2u) ? nrt : (Rb0 * 2u);
                rc = w8a8_push_x_kblk(dq, &pushed, &popped, x_raw[0], x_ddr,
                                      0u, R32_0, K, K_blk, 0u, x_tiles, &st->wait_pcycles);
                if (rc) break;
                x_seq[0] = pushed - 1u;
            }

            for (uint32_t step = 0; step < total_rk && !rc; ++step) {
                const uint32_t rb64  = step / nkb;
                const uint32_t kb    = step - rb64 * nkb;
                const uint32_t r64_0 = rb64 * R64;
                const uint32_t Rb64  = (n_r64 - r64_0) < R64 ? (n_r64 - r64_0) : R64;
                const uint32_t r32_0 = r64_0 * 2u;
                const uint32_t R32   = (nrt - r32_0) < (Rb64 * 2u) ? (nrt - r32_0) : (Rb64 * 2u);
                const uint32_t xb    = step & 1u;

                /* Prefetch next activation (rb64, kb) while prepping current step */
                if (!local_x && step + 1u < total_rk) {
                    const uint32_t nrb   = (step + 1u) / nkb;
                    const uint32_t nkb_i = (step + 1u) - nrb * nkb;
                    const uint32_t nr64_0 = nrb * R64;
                    const uint32_t nRb64  = (n_r64 - nr64_0) < R64 ? (n_r64 - nr64_0) : R64;
                    const uint32_t nr32_0 = nr64_0 * 2u;
                    const uint32_t nR32   = (nrt - nr32_0) < (nRb64 * 2u) ? (nrt - nr32_0) : (nRb64 * 2u);
                    rc = w8a8_push_x_kblk(dq, &pushed, &popped, x_raw[xb ^ 1u], x_ddr,
                                          nr32_0, nR32, K, K_blk, nkb_i, x_tiles, &st->wait_pcycles);
                    if (rc) break;
                    x_seq[xb ^ 1u] = pushed - 1u;
                }

                if (!local_x) st->wait_pcycles += w8a8_wait(dq, &popped, x_seq[xb]);

                const uint8_t *w_kb = wbuf_full[wb] + (size_t)kb * Cb * rec_b;

                /* HVX activation prep (1 K_blk -> act_ub_blk) + prebuilt per-column bias table */
                {
                    const uint64_t d0 = w8a8_cycles();
                    struct w8a8_prep_job pj;
                    pj.x_stride_tiles = local_x ? nkt : nkt_blk;
                    pj.x_raw = local_x
                        ? x_ddr + ((size_t)r32_0 * nkt + kb * nkt_blk) * OXN_TILE_ELMS
                        : x_raw[xb];
                    pj.x_f32         = x_f32;
                    pj.act_ub_kb     = act_ub_blk;
                    pj.act_scales_kb = act_sc_blk;
                    pj.bias_dst      = nonneg ? NULL : bias_buf;
                    pj.bias_wt       = w_kb;
                    pj.bias_cols     = Cb;
                    pj.bias_rec_b    = rec_b;
                    pj.bias_off      = bias_off;
                    pj.bias_two_pass = two_pass;
                    pj.bias_shift    = shift;
                    pj.R32           = R32;
                    pj.R64           = Rb64;
                    pj.K_blk         = K_blk;
                    pj.nkt_blk       = nkt_blk;
                    pj.n_slots       = prep_slots;
                    pj.x_tiles       = x_tiles;
                    pj.nonneg        = nonneg;
                    pj.use_fwht      = use_fwht;
                    pj.static_split  = (use_pool && !t0_hvx);
                    atomic_init(&pj.next_quad, 0u);
                    atomic_init(&pj.next_bias, 0u);
                    if (use_pool) {
                        oxn_hvx_pool_submit(pool, w8a8_prep_worker, &pj);
                        if (t0_hvx) {
                            w8a8_prep_worker(&pj, t0_tid, prep_slots);
                            asm volatile("syncht" ::: "memory");
                        }
                        oxn_hvx_pool_wait(pool);
                    } else {
                        w8a8_prep_worker(&pj, 0u, 1u);
                        asm volatile("syncht" ::: "memory");
                    }
                    st->deq_pcycles += w8a8_cycles() - d0;
                }

                /* HMX INT8 dot against stationary wbuf_full[wb][kb] */
                const size_t out_stride_pass = (size_t)Rb64 * Cb * OXN_W8A8_OUT_BYTES;
                uint8_t *o0 = out_buf;
                uint8_t *o1 = o0 + out_stride_pass;
                uint8_t *o2 = o1 + out_stride_pass;
                {
                    const uint64_t h0 = w8a8_cycles();
                    if (two_pass) {
                        if (nonneg) {
                            oxn_hmx_w8a8_dot_block_2pass_nonneg(o0, o1, act_ub_blk, w_kb, rec_b,
                                                                zero_bias3, Rb64, Cb, nkt_blk);
                        } else {
                            oxn_hmx_w8a8_dot_block_2pass_rec_prebias(o0, o1, act_ub_blk, w_kb, rec_b,
                                                                     bias_buf, Rb64, Cb, nkt_blk);
                        }
                    } else if (nonneg) {
                        oxn_hmx_w8a8_dot_block_3pass_nonneg(o0, o1, o2, act_ub_blk, w_kb, rec_b,
                                                            zero_bias3, Rb64, Cb, nkt_blk);
                    } else {
                        oxn_hmx_w8a8_dot_block_3pass_rec_prebias(o0, o1, o2, act_ub_blk, w_kb, rec_b,
                                                                 bias_buf, Rb64, Cb, nkt_blk);
                    }
                    asm volatile("syncht" ::: "memory");
                    st->hmx_pcycles += w8a8_cycles() - h0;
                }

                /* HVX combine (and fused FP16 store on final kb) */
                const int is_last_kb = (kb + 1u == nkb);
                const uint32_t yb    = rb64 & 1u;
                if (is_last_kb && out_valid[yb]) {
                    st->wait_pcycles += w8a8_wait(dq, &popped, out_seq[yb]);
                    out_valid[yb] = 0;
                }
                {
                    const uint64_t d0 = w8a8_cycles();
                    struct w8a8_combine_job cj = {0};
                    cj.acc_f32    = acc_f32;
                    cj.out0       = o0;
                    cj.out1       = o1;
                    cj.out2       = o2;
                    cj.act_scales = act_sc_blk;
                    cj.wt_scales  = (const float *)(w_kb + sc_off);
                    cj.scale_stride = rec_b / sizeof(float);
                    cj.h_stride_tiles = local_y ? not_out : (swiglu ? Cb >> 1 : Cb);
                    cj.y_fp16 = !is_last_kb ? NULL : local_y
                        ? y_ddr + ((size_t)r32_0 * not_out + (swiglu ? c0 >> 1 : c0)) * OXN_TILE_ELMS
                        : y_fp16[yb];
                    cj.R64        = Rb64;
                    cj.R32        = R32;
                    cj.Cb         = Cb;
                    cj.shift      = shift;
                    cj.block_rne = block_rne;
                    cj.two_pass   = two_pass;
                    cj.first_kblk = (kb == 0u);
                    cj.ycol         = ycol;
                    cj.w4           = w4;
                    cj.swiglu       = swiglu;
                    cj.relu2        = relu2;
                    cj.static_split = (use_pool && !t0_hvx);
                    atomic_init(&cj.next_tile, 0u);
                    if (use_pool) {
                        oxn_hvx_pool_submit(pool, w8a8_combine_worker, &cj);
                        if (t0_hvx) {
                            w8a8_combine_worker(&cj, t0_tid, prep_slots);
                            asm volatile("syncht" ::: "memory");
                        }
                        oxn_hvx_pool_wait(pool);
                    } else {
                        w8a8_combine_worker(&cj, 0u, 1u);
                        asm volatile("syncht" ::: "memory");
                    }
                    st->deq_pcycles += w8a8_cycles() - d0;
                }

                if (is_last_kb && !local_y) {
                    rc = w8a8_push_y_block(dq, &pushed, &popped, y_ddr, y_fp16[yb],
                                           r32_0, R32,
                                           swiglu ? (c0 >> 1) : c0,
                                           swiglu ? (Cb >> 1) : Cb,
                                           nrt, not_out, ycol, &st->wait_pcycles);
                    if (rc) break;
                    out_seq[yb]   = pushed - 1u;
                    out_valid[yb] = 1;
                }
                st->steps++;
            }
        }
        st->rblk = R64 * 2u;
        st->cblk = C32;
    } else {
        /* =====================================================================
         * Path A: rb64-outer with R_prep chunking + cross-cb 4-way pipelining
         * (UDMA weight prefetch || HMX || HVX fused combine+FP16 || UDMA Y writeback)
         * Hyperdrive Wave E8: M-way batched K_blk combine eliminates acc_f32 VTCM
         * round-trips (0 bytes when M == nkb!) with 0-ULP bitwise exact parity.
         * ===================================================================== */
        uint32_t R64    = best_R64_a;
        uint32_t C32    = best_C32_a;
        uint32_t R_prep = best_Rprep_a;
        uint32_t M_bat  = 1u;
        uint32_t bat_depth = 0u;
        if (((w4 && !nonneg) || (!w4 && nonneg && K_blk <= 256u)) &&
            nkb >= 2u && use_pool && !t0_hvx) {
            const uint64_t act_ub_sz_b = w8a8_au2048(R64 * nkt * OXN_W8A8_ACT_BYTES);
            const uint64_t act_sc_sz_b = w8a8_au2048(nkb * R64 * 64u * 4u);
            const uint64_t as_hf_sz_b  = two_pass ? w8a8_au2048(nkb * R64 * 128u) : 0ull;
            const uint64_t fixed_b     = (nonneg ? 2048ull : 0ull) + act_ub_sz_b + act_sc_sz_b + as_hf_sz_b;
            if (fixed_b < vtcm_bytes) {
                const uint64_t avail_b = vtcm_bytes - fixed_b;
                uint32_t best_nb = nkb;
                uint32_t best_c  = 0u;
                uint32_t best_m  = 1u;
                uint32_t best_d  = 0u;
                for (size_t ci = 0; ci < sizeof(c_cands) / sizeof(c_cands[0]); ++ci) {
                    const uint32_t C2 = c_cands[ci] < not_ ? c_cands[ci] : not_;
                    if (swiglu && (C2 < 2u || (C2 & 1u))) continue;
                    if (ci > 0 && C2 == (c_cands[ci - 1] < not_ ? c_cands[ci - 1] : not_)) continue;
                    const uint32_t C2_out  = swiglu ? (C2 >> 1) : C2;
                    const uint32_t n_cb2   = (not_ + C2 - 1u) / C2;
                    const uint64_t wb2_sz  = w8a8_au2048(C2 * rec_b);
                    const uint64_t bb2_sz  = nonneg ? 0ull : w8a8_au2048(C2 * n_passes * 256u);
                    const uint64_t wsh2_sz = two_pass ? w8a8_au2048(C2 * 128u) : 0ull;
                    const uint64_t yb2_sz  = local_y ? 0ull : w8a8_au2048(2u * R64 * C2_out * OXN_TILE_BYTES);
                    const uint64_t n_yb2   = (n_cb2 > 1u) ? 2ull : 1ull;
                    for (uint32_t m = nkb; m >= 2u; --m) {
                        if (m < nkb && (nkb % m) != 0u && m > nkb / 2u) continue;
                        const uint32_t nb   = (nkb + m - 1u) / m;
                        const uint64_t nbat = (uint64_t)n_cb2 * nb;
                        const uint32_t dmin = (nbat >= 3ull) ? 3u : (nbat > 1ull ? 2u : 1u);
                        const uint64_t os2  = w8a8_au2048((uint64_t)m * n_passes * R64 * C2 * OXN_W8A8_OUT_BYTES);
                        const uint64_t ac2  = (nb == 1u) ? 0ull : w8a8_au2048(R64 * C2 * 64u * 32u * 4u);
                        const uint64_t need = (uint64_t)dmin * m * (wb2_sz + bb2_sz + wsh2_sz) + 2ull * os2 + ac2 + n_yb2 * yb2_sz;
                        if (need <= avail_b) {
                            /* Check Phase A R_prep still fits in avail_b (always >= 1). */
                            uint32_t rp_ok = 0u;
                            for (uint32_t rp = R_prep; rp >= 1u; --rp) {
                                const uint64_t xrs = local_x ? 0ull : w8a8_au2048(rp * 64u * K_blk * 2u);
                                const uint64_t nxb = (nkb > 1u || rp < R64) ? 2ull : 1ull;
                                if (nxb * xrs + (uint64_t)x_f32_sz <= avail_b) { rp_ok = rp; break; }
                            }
                            if (!rp_ok) continue;
                            if (nb < best_nb || (nb == best_nb && C2 > best_c)) {
                                best_nb = nb;
                                best_c  = C2;
                                best_m  = m;
                                best_d  = dmin;
                                while (best_d < 4u && (uint64_t)n_cb2 * nb >= (uint64_t)(best_d + 1u) &&
                                       (uint64_t)(best_d + 1u) * m * (wb2_sz + bb2_sz + wsh2_sz) + 2ull * os2 + ac2 + n_yb2 * yb2_sz <= avail_b) {
                                    ++best_d;
                                }
                            }
                            break;
                        }
                    }
                }
                if (best_m >= 2u && best_nb < nkb) {
                    C32       = best_c;
                    M_bat     = best_m;
                    bat_depth = best_d;
                }
            }
        }
        const uint32_t n_rb64 = (n_r64 + R64 - 1u) / R64;
        const uint32_t n_cb   = (not_ + C32 - 1u) / C32;
        const uint32_t n_kb_bat = (nkb + M_bat - 1u) / M_bat;
        const uint32_t n_wbuf = (M_bat >= 2u) ? bat_depth : (((uint64_t)n_cb * nkb > 1ull) ? 2u : 1u);
        const uint32_t n_ybuf = (n_cb > 1u) ? 2u : 1u;

        /* Fixed VTCM prefix */
        uint8_t  *p = vtcm;
        uint32_t *zero_bias3 = NULL;
        if (nonneg) { zero_bias3 = (uint32_t *)p;           p += 2048u; }
        uint8_t    *act_ub       = p;                         p += w8a8_au2048(R64 * nkt * OXN_W8A8_ACT_BYTES);
        float      *act_scales   = (float *)p;                p += w8a8_au2048(nkb * R64 * 64u * 4u);
        HVX_Vector *act_sc_hf    = NULL;
        if (M_bat >= 2u && two_pass) {
            act_sc_hf = (HVX_Vector *)p;
            p += w8a8_au2048(nkb * R64 * 128u);
        }
        uint8_t    *ov_base      = p;

        /* Overlay A (Phase A activation prep with R_prep chunking + per-thread x_f32) */
        uint8_t  *pa = ov_base;
        const uint32_t x_raw_sz = local_x ? 0u : w8a8_au2048(R_prep * 64u * K_blk * 2u);
        const uint32_t n_xbuf   = (nkb > 1u || R_prep < R64) ? 2u : 1u;
        uint16_t *x_raw[2];
        x_raw[0] = (uint16_t *)pa;                          pa += x_raw_sz;
        x_raw[1] = (n_xbuf > 1u) ? (uint16_t *)pa : x_raw[0]; if (n_xbuf > 1u) pa += x_raw_sz;
        float    *x_f32 = (float *)pa;                      pa += x_f32_sz;

        /* Overlay B (Phase B HMX + fused HVX combine + FP16 output writeback) */
        uint8_t  *pb = ov_base;
        const uint32_t w_blk_sz    = w8a8_au2048(C32 * rec_b);
        const uint32_t w_bat_sz    = M_bat * w_blk_sz;
        const uint32_t out_slot_sz = w8a8_au2048((uint64_t)M_bat * n_passes * R64 * C32 * OXN_W8A8_OUT_BYTES);
        const uint32_t acc_sz      = (n_kb_bat > 1u) ? w8a8_au2048(R64 * C32 * 64u * 32u * 4u) : 0u;
        const uint32_t C32_out     = swiglu ? (C32 >> 1) : C32;
        const uint32_t y_blk_sz    = local_y ? 0u : w8a8_au2048(2u * R64 * C32_out * OXN_TILE_BYTES);

        uint8_t  *out_slot[2];
        out_slot[0] = pb;                                   pb += out_slot_sz;
        out_slot[1] = pb;                                   pb += out_slot_sz;
        float    *acc_f32 = acc_sz ? (float *)pb : NULL;    pb += acc_sz;
        uint16_t *y_fp16[2];
        y_fp16[0] = (uint16_t *)pb;                         pb += y_blk_sz;
        y_fp16[1] = (n_ybuf > 1u) ? (uint16_t *)pb : y_fp16[0]; if (n_ybuf > 1u) pb += y_blk_sz;

        /* Put strip zero at the high end so its DMA can run alongside
         * the last ping-pong X preparation without growing either overlay. */
        const uint32_t bias_buf_sz = nonneg ? 0u : w8a8_au2048(C32 * n_passes * 256u);
        const uint32_t bias_bat_sz = M_bat * bias_buf_sz;
        const uint32_t ws_hf_bat_sz = (M_bat >= 2u && two_pass) ? w8a8_au2048(M_bat * C32 * 128u) : 0u;
        uint8_t *ws_hf_base = pb;
        pb += n_wbuf * ws_hf_bat_sz;
        uint8_t *bias_base = pb;
        pb += n_wbuf * bias_bat_sz;
        uint8_t *weight_base = pb;
        pb += n_wbuf * w_bat_sz;
        const uint32_t used_a = (uint32_t)(pa - vtcm);
        /* A record stays live until the previous HVX combine has read its
         * scales. Use spare overlay space for up to 4 strips so non-blocking
         * ahead prebias building stays 100% hidden behind HMX + combine. */
        uint32_t depth = n_wbuf;
        const uint32_t max_depth = (!nonneg && !w4) ? 4u : 3u;
        while (M_bat == 1u && depth < max_depth && (uint64_t)n_cb * nkb >= (uint64_t)(depth + 1u) &&
               (uint64_t)(pb - vtcm) + w_blk_sz + bias_buf_sz <= vtcm_bytes) {
            ++depth;
            pb += w_blk_sz + bias_buf_sz;
        }
        HVX_Vector *ws_hf_buf[4] = { NULL, NULL, NULL, NULL };
        uint32_t   *bias_buf[4]  = { NULL, NULL, NULL, NULL };
        uint8_t    *wbuf[4]      = { NULL, NULL, NULL, NULL };
        weight_base = bias_base + depth * bias_bat_sz;
        for (uint32_t i = 0; i < depth; ++i) {
            ws_hf_buf[i] = ws_hf_bat_sz ? (HVX_Vector *)(ws_hf_base + i * ws_hf_bat_sz) : NULL;
            bias_buf[i]  = nonneg ? zero_bias3 : (uint32_t *)(bias_base + i * bias_bat_sz);
            wbuf[i]      = weight_base + (depth - 1u - i) * w_bat_sz;
        }
        const uint32_t used_b = (uint32_t)(pb - vtcm);
        st->vtcm_used = used_a > used_b ? used_a : used_b;
        if (st->vtcm_used > vtcm_bytes) {
            if (t0_hvx) oxn_hvx_t0_unlock(pool);
            if (use_pool) oxn_hvx_pool_leave(pool);
            return OXN_GEMM_EVTCM;
        }
        if (nonneg) {
            if (two_pass) init_zero_bias_2pass(zero_bias3, shift);
            else          init_zero_bias_3pass(zero_bias3);
        }

        const uint32_t total_steps   = n_cb * nkb;
        const uint32_t total_batches = n_cb * n_kb_bat;

        /* With one row block both act_ub and act_scales have fixed offsets
         * independent of the output width and the Phase A scratch plan. */
        const int reuse = same_input && n_rb64 == 1u;
        for (uint32_t rb64 = 0; rb64 < n_rb64 && !rc; ++rb64) {
            const uint32_t r64_0 = rb64 * R64;
            const uint32_t Rb64  = (n_r64 - r64_0) < R64 ? (n_r64 - r64_0) : R64;
            const uint32_t r32_0 = r64_0 * 2u;
            const uint32_t R32   = (nrt - r32_0) < (Rb64 * 2u) ? (nrt - r32_0) : (Rb64 * 2u);

            /* ===== Phase A: HVX unpack/FWHT64 + dynamic quantize into act_ub[nkb] ===== */
            const uint32_t n_chunks = (Rb64 + R_prep - 1u) / R_prep;
            uint32_t w_seq[4] = { 0u };
            uint8_t  bias_ready[4] = { 0u };
            uint32_t primed = 0u;
            const uint32_t total_pk = reuse ? 0u : n_chunks * nkb;
            uint32_t x_seq[2] = { 0u, 0u };
            if (!local_x && !reuse) {
                const uint32_t rp_cnt0 = (Rb64 < R_prep) ? Rb64 : R_prep;
                const uint32_t rp_R320 = (R32 < rp_cnt0 * 2u) ? R32 : (rp_cnt0 * 2u);
                rc = w8a8_push_x_kblk(dq, &pushed, &popped, x_raw[0], x_ddr,
                                      r32_0, rp_R320, K, K_blk, 0u, x_tiles, &st->wait_pcycles);
                if (rc) break;
                x_seq[0] = pushed - 1u;
            }

            for (uint32_t pk = 0; pk < total_pk && !rc; ++pk) {
                const uint32_t ch      = pk / nkb;
                const uint32_t kb      = pk - ch * nkb;
                const uint32_t rp      = ch * R_prep;
                const uint32_t rp_cnt  = (Rb64 - rp) < R_prep ? (Rb64 - rp) : R_prep;
                const uint32_t rp_R32  = (R32 - rp * 2u) < (rp_cnt * 2u) ? (R32 - rp * 2u) : (rp_cnt * 2u);
                const uint32_t xb      = pk & 1u;

                if (!local_x && pk + 1u < total_pk) {
                    const uint32_t nch     = (pk + 1u) / nkb;
                    const uint32_t nkb_i   = (pk + 1u) - nch * nkb;
                    const uint32_t nrp     = nch * R_prep;
                    const uint32_t nrp_cnt = (Rb64 - nrp) < R_prep ? (Rb64 - nrp) : R_prep;
                    const uint32_t nrp_R32 = (R32 - nrp * 2u) < (nrp_cnt * 2u) ? (R32 - nrp * 2u) : (nrp_cnt * 2u);
                    rc = w8a8_push_x_kblk(dq, &pushed, &popped, x_raw[xb ^ 1u], x_ddr,
                                          r32_0 + nrp * 2u, nrp_R32, K, K_blk, nkb_i, x_tiles, &st->wait_pcycles);
                    if (rc) break;
                    x_seq[xb ^ 1u] = pushed - 1u;
                }
                if (!local_x) st->wait_pcycles += w8a8_wait(dq, &popped, x_seq[xb]);

                if (M_bat == 1u && pk + 1u == total_pk && wbuf[0] >= pa) {
                    if (!dense_weight_dma(dq, wbuf[0], w_ddr, C32, rec_b, wire)) {
                        rc = OXN_GEMM_EDMA;
                        break;
                    }
                    w_seq[0] = pushed++;
                    primed = 1u;
                }
                const uint64_t d0 = w8a8_cycles();
                struct w8a8_prep_job pj;
                pj.x_stride_tiles = local_x ? nkt : nkt_blk;
                pj.x_raw = local_x
                    ? x_ddr + ((size_t)(r32_0 + rp * 2u) * nkt + kb * nkt_blk) * OXN_TILE_ELMS
                    : x_raw[xb];
                pj.x_f32         = x_f32;
                pj.act_ub_kb     = act_ub + ((size_t)kb * Rb64 + rp) * nkt_blk * OXN_W8A8_ACT_BYTES;
                pj.act_scales_kb = act_scales + ((size_t)kb * Rb64 + rp) * 64u;
                pj.bias_dst      = NULL;
                pj.R32           = rp_R32;
                pj.R64           = rp_cnt;
                pj.K_blk         = K_blk;
                pj.nkt_blk       = nkt_blk;
                pj.n_slots       = prep_slots;
                pj.x_tiles       = x_tiles;
                pj.nonneg        = nonneg;
                pj.use_fwht      = use_fwht;
                pj.static_split  = (use_pool && !t0_hvx);
                atomic_init(&pj.next_quad, 0u);
                atomic_init(&pj.next_bias, 0u);
                if (use_pool) {
                    oxn_hvx_pool_submit(pool, w8a8_prep_worker, &pj);
                    if (t0_hvx) {
                        w8a8_prep_worker(&pj, t0_tid, prep_slots);
                        asm volatile("syncht" ::: "memory");
                    }
                    oxn_hvx_pool_wait(pool);
                } else {
                    w8a8_prep_worker(&pj, 0u, 1u);
                    asm volatile("syncht" ::: "memory");
                }
                st->deq_pcycles += w8a8_cycles() - d0;
            }
            if (rc) break;

            if (M_bat >= 2u) {
                if (act_sc_hf) {
                    const uint64_t d0 = w8a8_cycles();
                    struct w8a8_prep_as_hf_job ahj = { act_scales, act_sc_hf, nkb * Rb64 };
                    oxn_hvx_pool_submit(pool, oxn_hvx_w8a8_prep_as_hf_worker, &ahj);
                    oxn_hvx_pool_wait(pool);
                    st->deq_pcycles += w8a8_cycles() - d0;
                }
                /* ===== Phase B (Wave E8 M-way batched K_blk combine) =====
                 * Overlaps UDMA(b+3) || HMX(b) || HVX(combine(b-1) + unpack+bias(b+1)) || UDMA Y!
                 * Precomputed act_sc_hf & ws_hf_buf eliminate all scale-packing inside combine. */
                uint32_t out_seq[2] = { 0u, 0u };
                int out_valid[2]    = { 0, 0 };
                for (uint32_t pb_i = 0u; pb_i < depth && pb_i < total_batches; ++pb_i) {
                    const uint32_t pcb    = pb_i / n_kb_bat;
                    const uint32_t pmb    = pb_i - pcb * n_kb_bat;
                    const uint32_t pkb0   = pmb * M_bat;
                    const uint32_t pkbc   = (nkb - pkb0 < M_bat) ? (nkb - pkb0) : M_bat;
                    const uint32_t pc0    = pcb * C32;
                    const uint32_t pCb    = (not_ - pc0) < C32 ? (not_ - pc0) : C32;
                    for (uint32_t m = 0u; m < pkbc; ++m) {
                        if (pushed - popped >= 48u) {
                            st->wait_pcycles += w8a8_wait(dq, &popped, popped);
                        }
                        const uint8_t *wsrc = w_ddr + ((size_t)(pkb0 + m) * not_ + pc0) * wire;
                        if (!dense_weight_dma(dq, wbuf[pb_i] + (size_t)m * w_blk_sz, wsrc, pCb, rec_b, wire)) {
                            rc = OXN_GEMM_EDMA; break;
                        }
                        pushed++;
                    }
                    if (rc) break;
                    w_seq[pb_i] = pushed - 1u;
                }
                if (rc) break;

                struct w8a8_combine_job cj = {0};
                int      pool_pending    = 0;
                int      pending_is_last = 0;
                uint32_t pending_cb      = 0u;
                uint32_t pending_c0      = 0u;
                uint32_t pending_Cb      = 0u;

                for (uint32_t b_idx = 0u; b_idx < total_batches && !rc; ++b_idx) {
                    const uint32_t cb    = b_idx / n_kb_bat;
                    const uint32_t mb    = b_idx - cb * n_kb_bat;
                    const uint32_t kb0   = mb * M_bat;
                    const uint32_t kbc   = (nkb - kb0 < M_bat) ? (nkb - kb0) : M_bat;
                    const uint32_t c0    = cb * C32;
                    const uint32_t Cb    = (not_ - c0) < C32 ? (not_ - c0) : C32;
                    const uint32_t oslot = b_idx & 1u;
                    const uint32_t wb    = b_idx % depth;
                    const size_t out_pass_stride = (size_t)Rb64 * Cb * OXN_W8A8_OUT_BYTES;
                    const size_t out_kb_stride   = (size_t)n_passes * out_pass_stride;

                    if (!bias_ready[wb]) {
                        if (pool_pending) {
                            const uint64_t d0 = w8a8_cycles();
                            oxn_hvx_pool_wait(pool);
                            pool_pending = 0;
                            st->deq_pcycles += w8a8_cycles() - d0;
                            if (pending_is_last && !local_y) {
                                const uint32_t pyb = pending_cb & 1u;
                                rc = w8a8_push_y_block(dq, &pushed, &popped, y_ddr, y_fp16[pyb],
                                                       r32_0, R32,
                                                       swiglu ? (pending_c0 >> 1) : pending_c0,
                                                       swiglu ? (pending_Cb >> 1) : pending_Cb,
                                                       nrt, not_out, ycol, &st->wait_pcycles);
                                if (rc) break;
                                out_seq[pyb]   = pushed - 1u;
                                out_valid[pyb] = 1;
                            }
                        }
                        st->wait_pcycles += w8a8_wait(dq, &popped, w_seq[wb]);
                        struct w8a8_unpack_bias_job ubj = {
                            wbuf[wb], nonneg ? NULL : bias_buf[wb], ws_hf_buf[wb],
                            kbc, Cb, rec_b, w_blk_sz, bias_buf_sz, bias_off,
                            w4, !nonneg, two_pass, shift
                        };
                        if (w4 || !nonneg || ws_hf_buf[wb]) {
                            oxn_hvx_pool_submit(pool, w8a8_unpack_bias_worker, &ubj);
                            oxn_hvx_pool_wait(pool);
                        }
                        bias_ready[wb] = 1u;
                    }
                    int ubj1_pending = 0;
                    struct w8a8_unpack_bias_job ubj1;
                    if (b_idx == 0u && depth >= 3u && total_batches > 1u && !bias_ready[1]) {
                        if (w4 || !nonneg || ws_hf_buf[1]) {
                            if (w8a8_wait_ready(dq, &popped, w_seq[1])) {
                                const uint32_t cb1  = 1u / n_kb_bat;
                                const uint32_t mb1  = 1u - cb1 * n_kb_bat;
                                const uint32_t kb1  = mb1 * M_bat;
                                const uint32_t kbc1 = (nkb - kb1 < M_bat) ? (nkb - kb1) : M_bat;
                                const uint32_t c1_0 = cb1 * C32;
                                const uint32_t Cb1  = (not_ - c1_0) < C32 ? (not_ - c1_0) : C32;
                                ubj1.w_base      = wbuf[1];
                                ubj1.bias_base   = nonneg ? NULL : bias_buf[1];
                                ubj1.ws_hf_base  = ws_hf_buf[1];
                                ubj1.kb_cnt      = kbc1;
                                ubj1.cols        = Cb1;
                                ubj1.rec_b       = rec_b;
                                ubj1.w_blk_sz    = w_blk_sz;
                                ubj1.bias_blk_sz = bias_buf_sz;
                                ubj1.bias_off    = bias_off;
                                ubj1.do_w4       = w4;
                                ubj1.do_bias     = !nonneg;
                                ubj1.two_pass    = two_pass;
                                ubj1.shift       = shift;
                                oxn_hvx_pool_submit(pool, w8a8_unpack_bias_worker, &ubj1);
                                ubj1_pending = 1;
                                bias_ready[1] = 1u;
                            }
                        }
                    }

                    /* Thread 0 runs all kbc HMX dots back-to-back into out_slot[oslot] */
                    {
                        const uint64_t h0 = w8a8_cycles();
                        for (uint32_t m = 0u; m < kbc; ++m) {
                            uint8_t *o0 = out_slot[oslot] + (size_t)m * out_kb_stride;
                            uint8_t *o1 = o0 + out_pass_stride;
                            uint8_t *o2 = o1 + out_pass_stride;
                            const uint8_t *act_kb = act_ub + (size_t)(kb0 + m) * Rb64 * nkt_blk * OXN_W8A8_ACT_BYTES;
                            const uint8_t *wm     = wbuf[wb] + (size_t)m * w_blk_sz;
                            const uint32_t *bm    = nonneg ? zero_bias3
                                : (const uint32_t *)((const uint8_t *)bias_buf[wb] + (size_t)m * bias_buf_sz);
                            if (two_pass) {
                                if (nonneg) {
                                    oxn_hmx_w8a8_dot_block_2pass_nonneg(o0, o1, act_kb, wm, rec_b,
                                                                        zero_bias3, Rb64, Cb, nkt_blk);
                                } else {
                                    oxn_hmx_w8a8_dot_block_2pass_rec_prebias(o0, o1, act_kb, wm, rec_b,
                                                                             bm, Rb64, Cb, nkt_blk);
                                }
                            } else if (nonneg) {
                                oxn_hmx_w8a8_dot_block_3pass_nonneg(o0, o1, o2, act_kb, wm, rec_b,
                                                                    zero_bias3, Rb64, Cb, nkt_blk);
                            } else {
                                oxn_hmx_w8a8_dot_block_3pass_rec_prebias(o0, o1, o2, act_kb, wm, rec_b,
                                                                         bm, Rb64, Cb, nkt_blk);
                            }
                            st->steps++;
                        }
                        asm volatile("syncht" ::: "memory");
                        st->hmx_pcycles += w8a8_cycles() - h0;
                    }
                    if (ubj1_pending) {
                        const uint64_t d0 = w8a8_cycles();
                        oxn_hvx_pool_wait(pool);
                        st->deq_pcycles += w8a8_cycles() - d0;
                    }

                    /* Join previous batch combine (+ ahead unpack/bias) */
                    if (pool_pending) {
                        const uint64_t d0 = w8a8_cycles();
                        oxn_hvx_pool_wait(pool);
                        pool_pending = 0;
                        st->deq_pcycles += w8a8_cycles() - d0;
                        if (pending_is_last && !local_y) {
                            const uint32_t pyb = pending_cb & 1u;
                            rc = w8a8_push_y_block(dq, &pushed, &popped, y_ddr, y_fp16[pyb],
                                                   r32_0, R32,
                                                   swiglu ? (pending_c0 >> 1) : pending_c0,
                                                   swiglu ? (pending_Cb >> 1) : pending_Cb,
                                                   nrt, not_out, ycol, &st->wait_pcycles);
                            if (rc) break;
                            out_seq[pyb]   = pushed - 1u;
                            out_valid[pyb] = 1;
                        }
                    }

                    /* Refill slot released by batch b_idx - 1 */
                    const uint32_t next_b = b_idx + depth - 1u;
                    if (b_idx > 0u && next_b < total_batches) {
                        const uint32_t nwb   = next_b % depth;
                        const uint32_t ncb   = next_b / n_kb_bat;
                        const uint32_t nmb   = next_b - ncb * n_kb_bat;
                        const uint32_t nkb0  = nmb * M_bat;
                        const uint32_t nkbc  = (nkb - nkb0 < M_bat) ? (nkb - nkb0) : M_bat;
                        const uint32_t nc0   = ncb * C32;
                        const uint32_t nCb   = (not_ - nc0) < C32 ? (not_ - nc0) : C32;
                        for (uint32_t m = 0u; m < nkbc; ++m) {
                            if (pushed - popped >= 48u) {
                                st->wait_pcycles += w8a8_wait(dq, &popped, popped);
                            }
                            const uint8_t *wn = w_ddr + ((size_t)(nkb0 + m) * not_ + nc0) * wire;
                            if (!dense_weight_dma(dq, wbuf[nwb] + (size_t)m * w_blk_sz, wn, nCb, rec_b, wire)) {
                                rc = OXN_GEMM_EDMA; break;
                            }
                            pushed++;
                        }
                        if (rc) break;
                        w_seq[nwb]      = pushed - 1u;
                        bias_ready[nwb] = 0u;
                    }

                    const int is_last_batch = (mb + 1u == n_kb_bat);
                    const uint32_t yb       = cb & 1u;
                    if (is_last_batch && out_valid[yb]) {
                        st->wait_pcycles += w8a8_wait(dq, &popped, out_seq[yb]);
                        out_valid[yb] = 0;
                    }

                    memset(&cj, 0, sizeof(cj));
                    cj.acc_f32         = acc_f32;
                    cj.out0            = out_slot[oslot];
                    cj.out1            = out_slot[oslot] + out_pass_stride;
                    cj.out2            = cj.out1 + out_pass_stride;
                    cj.act_scales      = act_scales + (size_t)kb0 * Rb64 * 64u;
                    cj.wt_scales       = (const float *)(wbuf[wb] + sc_off);
                    cj.scale_stride    = rec_b / sizeof(float);
                    cj.out_kb_stride   = out_kb_stride;
                    cj.out_pass_stride = out_pass_stride;
                    cj.act_sc_stride   = (size_t)Rb64 * 64u;
                    cj.wt_sc_stride    = w_blk_sz / sizeof(float);
                    cj.act_scales_hf   = act_sc_hf ? (act_sc_hf + (size_t)kb0 * Rb64) : NULL;
                    cj.as_hf_stride    = Rb64;
                    cj.wt_scales_hf    = ws_hf_buf[wb];
                    cj.ws_hf_stride    = Cb;
                    cj.kb_cnt          = kbc;
                    cj.h_stride_tiles  = local_y ? not_out : (swiglu ? Cb >> 1 : Cb);
                    cj.y_fp16 = !is_last_batch ? NULL : local_y
                        ? y_ddr + ((size_t)r32_0 * not_out + (swiglu ? c0 >> 1 : c0)) * OXN_TILE_ELMS
                        : y_fp16[yb];
                    cj.R64          = Rb64;
                    cj.R32          = R32;
                    cj.Cb           = Cb;
                    cj.shift        = shift;
                    cj.block_rne = block_rne;
                    cj.two_pass     = two_pass;
                    cj.first_kblk   = (mb == 0u);
                    cj.ycol         = ycol;
                    cj.w4           = w4;
                    cj.swiglu       = swiglu;
                    cj.relu2        = relu2;
                    cj.static_split = 1;
                    atomic_store_explicit(&cj.next_tile, 0u, memory_order_relaxed);

                    /* Overlap unpack+bias of batch b_idx + 2 (disjoint from HMX(b+1) and combine(b)!).
                     * Joined unconditionally at end of HMX(b+1), strictly before HMX(b+2) reads it. */
                    if (depth >= 3u && (w4 || !nonneg || ws_hf_buf[0]) && b_idx + 2u < total_batches) {
                        const uint32_t ab   = b_idx + 2u;
                        const uint32_t awb  = ab % depth;
                        if (!bias_ready[awb] && (depth >= 4u || w8a8_wait_ready(dq, &popped, w_seq[awb]))) {
                            if (!w8a8_wait_ready(dq, &popped, w_seq[awb])) {
                                st->wait_pcycles += w8a8_wait(dq, &popped, w_seq[awb]);
                            }
                            const uint32_t acb  = ab / n_kb_bat;
                            const uint32_t amb  = ab - acb * n_kb_bat;
                            const uint32_t akb0 = amb * M_bat;
                            const uint32_t akbc = (nkb - akb0 < M_bat) ? (nkb - akb0) : M_bat;
                            const uint32_t ac0  = acb * C32;
                            const uint32_t aCb  = (not_ - ac0) < C32 ? (not_ - ac0) : C32;
                            cj.unpack_kb_cnt   = akbc;
                            cj.unpack_base     = wbuf[awb];
                            cj.unpack_cols     = aCb;
                            cj.unpack_rec_b    = rec_b;
                            cj.unpack_w_blk_sz = w_blk_sz;
                            cj.unpack_ws_hf    = ws_hf_buf[awb];
                            cj.bias_dst        = nonneg ? NULL : bias_buf[awb];
                            cj.bias_blk_sz     = bias_buf_sz;
                            cj.bias_off        = bias_off;
                            bias_ready[awb]    = 1u;
                        }
                    }

                    if (b_idx + 1u < total_batches) {
                        oxn_hvx_pool_submit(pool, w8a8_combine_batch_worker, &cj);
                        pool_pending    = 1;
                        pending_is_last = is_last_batch;
                        pending_cb      = cb;
                        pending_c0      = c0;
                        pending_Cb      = Cb;
                    } else {
                        const uint64_t d0 = w8a8_cycles();
                        oxn_hvx_pool_submit(pool, w8a8_combine_batch_worker, &cj);
                        oxn_hvx_pool_wait(pool);
                        st->deq_pcycles += w8a8_cycles() - d0;
                        if (is_last_batch && !local_y) {
                            rc = w8a8_push_y_block(dq, &pushed, &popped, y_ddr, y_fp16[yb],
                                                   r32_0, R32,
                                                   swiglu ? (c0 >> 1) : c0,
                                                   swiglu ? (Cb >> 1) : Cb,
                                                   nrt, not_out, ycol, &st->wait_pcycles);
                            if (rc) break;
                            out_seq[yb]   = pushed - 1u;
                            out_valid[yb] = 1;
                        }
                    }
                }
                if (pool_pending) {
                    oxn_hvx_pool_wait(pool);
                    pool_pending = 0;
                }
                if (rc) break;
                if (popped < pushed) st->wait_pcycles += w8a8_wait(dq, &popped, pushed - 1u);
                continue;
            }
            /* All X transfers were joined at x_seq. Leave the speculative
             * weight transfer in flight until the normal w_seq consumer. */

            /* ===== Phase B: flattened cross-cb 4-way pipeline =====
             * Overlaps UDMA weight prefetch, HMX INT8 dot, HVX fused combine+FP16,
             * and UDMA output writeback continuously across all (cb, kb) steps! */
            uint32_t out_seq[2] = { 0u, 0u };
            int out_valid[2]    = { 0, 0 };

            /* Prime every live weight strip. */
            for (uint32_t ps = primed; ps < depth; ++ps) {
                const uint32_t pcb     = ps / nkb;
                const uint32_t pkb     = ps - pcb * nkb;
                const uint32_t pc0     = pcb * C32;
                const uint32_t pCb     = (not_ - pc0) < C32 ? (not_ - pc0) : C32;
                const uint8_t *wsrc    = w_ddr + ((size_t)pkb * not_ + pc0) * wire;
                if (!dense_weight_dma(dq, wbuf[ps], wsrc, pCb, rec_b, wire)) {
                    rc = OXN_GEMM_EDMA; break;
                }
                w_seq[ps] = pushed++;
            }
            if (rc) break;

            struct w8a8_combine_job cj = {0};

            int      pool_pending    = 0;
            int      pending_is_last = 0;
            uint32_t pending_cb      = 0u;
            uint32_t pending_c0      = 0u;
            uint32_t pending_Cb      = 0u;

            for (uint32_t step = 0; step < total_steps && !rc; ++step) {
                const uint32_t cb  = step / nkb;
                const uint32_t kb  = step - cb * nkb;
                const uint32_t c0  = cb * C32;
                const uint32_t Cb  = (not_ - c0) < C32 ? (not_ - c0) : C32;
                const uint32_t b   = step & 1u;
                const size_t out_stride_pass = (size_t)Rb64 * Cb * OXN_W8A8_OUT_BYTES;

                const uint32_t wb = (depth > 2u) ? (step % depth) : b;
                st->wait_pcycles += w8a8_wait(dq, &popped, w_seq[wb]);

                /* With three strips, combine s expands s+2 while T0 runs
                 * HMX s+1. The join before refill publishes both results. */
                const int pipeline = w4 && depth >= 3u && use_pool && !t0_hvx;
                if (w4 && (!pipeline || step < 2u)) {
                    struct dense_unpack job = {wbuf[wb], Cb, rec_b};
                    if (use_pool) {
                        if (pool_pending) oxn_hvx_pool_wait(pool);
                        oxn_hvx_pool_submit(pool, dense_unpack_worker, &job);
                        oxn_hvx_pool_wait(pool);
                    } else {
                        dense_unpack_worker(&job, 0, 1);
                        asm volatile("syncht" ::: "memory");
                    }
                }
                if (!nonneg && !bias_ready[wb]) {
                    if (use_pool) {
                        if (pool_pending) {
                            const uint64_t d0 = w8a8_cycles();
                            if (t0_hvx) {
                                w8a8_combine_worker(&cj, t0_tid, prep_slots);
                                asm volatile("syncht" ::: "memory");
                            }
                            oxn_hvx_pool_wait(pool);
                            pool_pending = 0;
                            st->deq_pcycles += w8a8_cycles() - d0;
                            if (pending_is_last && !local_y) {
                                const uint32_t pyb = pending_cb & 1u;
                                rc = w8a8_push_y_block(dq, &pushed, &popped, y_ddr, y_fp16[pyb],
                                                       r32_0, R32,
                                                       swiglu ? (pending_c0 >> 1) : pending_c0,
                                                       swiglu ? (pending_Cb >> 1) : pending_Cb,
                                                       nrt, not_out, ycol, &st->wait_pcycles);
                                if (rc) break;
                                out_seq[pyb]   = pushed - 1u;
                                out_valid[pyb] = 1;
                            }
                        }
                        struct w8a8_bias_job bj;
                        bj.dst          = bias_buf[wb];
                        bj.wt_recs      = wbuf[wb];
                        bj.cols         = Cb;
                        bj.rec_b        = rec_b;
                        bj.bias_off     = bias_off;
                        bj.two_pass     = two_pass;
                        bj.shift        = shift;
                        bj.static_split = !t0_hvx;
                        atomic_init(&bj.next_col, 0u);
                        oxn_hvx_pool_submit(pool, oxn_hvx_w8a8_build_bias_worker, &bj);
                        if (t0_hvx) {
                            oxn_hvx_w8a8_build_bias_worker(&bj, t0_tid, prep_slots);
                            asm volatile("syncht" ::: "memory");
                        }
                        oxn_hvx_pool_wait(pool);
                    } else {
                        build_bias_strip_scalar(bias_buf[wb], wbuf[wb], Cb, rec_b, bias_off, two_pass, shift);
                    }
                    bias_ready[wb] = 1u;
                }
                uint8_t *o0 = out_slot[b];
                uint8_t *o1 = o0 + out_stride_pass;
                uint8_t *o2 = o1 + out_stride_pass;
                const uint8_t *act_kb = act_ub + (size_t)kb * Rb64 * nkt_blk * OXN_W8A8_ACT_BYTES;

                /* Thread 0 runs INT8 HMX for step -> out_slot[b] (overlapped with pool combine of step-1!) */
                {
                    const uint64_t h0 = w8a8_cycles();
                    if (two_pass) {
                        if (nonneg) {
                            oxn_hmx_w8a8_dot_block_2pass_nonneg(o0, o1, act_kb, wbuf[wb], rec_b,
                                                                zero_bias3, Rb64, Cb, nkt_blk);
                        } else {
                            oxn_hmx_w8a8_dot_block_2pass_rec_prebias(o0, o1, act_kb, wbuf[wb], rec_b,
                                                                     bias_buf[wb], Rb64, Cb, nkt_blk);
                        }
                    } else if (nonneg) {
                        oxn_hmx_w8a8_dot_block_3pass_nonneg(o0, o1, o2, act_kb, wbuf[wb], rec_b,
                                                            zero_bias3, Rb64, Cb, nkt_blk);
                    } else {
                        oxn_hmx_w8a8_dot_block_3pass_rec_prebias(o0, o1, o2, act_kb, wbuf[wb], rec_b,
                                                                 bias_buf[wb], Rb64, Cb, nkt_blk);
                    }
                    asm volatile("syncht" ::: "memory");
                    st->hmx_pcycles += w8a8_cycles() - h0;
                }

                /* Join previous step-1 HVX combine so acc_f32 and out_slot[b^1] are free */
                if (pool_pending) {
                    const uint64_t d0 = w8a8_cycles();
                    if (t0_hvx) {
                        w8a8_combine_worker(&cj, t0_tid, prep_slots);
                        asm volatile("syncht" ::: "memory");
                    }
                    oxn_hvx_pool_wait(pool);
                    pool_pending = 0;
                    st->deq_pcycles += w8a8_cycles() - d0;

                    if (pending_is_last && !local_y) {
                        const uint32_t pyb = pending_cb & 1u;
                        rc = w8a8_push_y_block(dq, &pushed, &popped, y_ddr, y_fp16[pyb],
                                               r32_0, R32,
                                               swiglu ? (pending_c0 >> 1) : pending_c0,
                                               swiglu ? (pending_Cb >> 1) : pending_Cb,
                                               nrt, not_out, ycol, &st->wait_pcycles);
                        if (rc) break;
                        out_seq[pyb]   = pushed - 1u;
                        out_valid[pyb] = 1;
                    }
                }

                /* The pool is now idle; ensure step+1's bias table is built before HMX(step+1)
                 * (e.g. step 0 or depth==3 where ahead DMA was just pushed in step-1). */
                if (!nonneg && use_pool && !t0_hvx && step + 1u < total_steps) {
                    const uint32_t s1_wb = (depth > 2u) ? ((step + 1u) % depth) : ((step + 1u) & 1u);
                    if (!bias_ready[s1_wb]) {
                        const uint32_t c1_cb = (step + 1u) / nkb;
                        const uint32_t c1_c0 = c1_cb * C32;
                        const uint32_t c1_Cb = (not_ - c1_c0) < C32 ? (not_ - c1_c0) : C32;
                        st->wait_pcycles += w8a8_wait(dq, &popped, w_seq[s1_wb]);
                        struct w8a8_bias_job bj;
                        bj.dst          = bias_buf[s1_wb];
                        bj.wt_recs      = wbuf[s1_wb];
                        bj.cols         = c1_Cb;
                        bj.rec_b        = rec_b;
                        bj.bias_off     = bias_off;
                        bj.two_pass     = two_pass;
                        bj.shift        = shift;
                        bj.static_split = 1;
                        atomic_init(&bj.next_col, 0u);
                        oxn_hvx_pool_submit(pool, oxn_hvx_w8a8_build_bias_worker, &bj);
                        oxn_hvx_pool_wait(pool);
                        bias_ready[s1_wb] = 1u;
                    }
                }

                /* Refill the strip released by the step-1 join. */
                const uint32_t next = step + depth - 1u;
                if (step && next < total_steps) {
                    const uint32_t next_wb = (depth > 2u) ? (next % depth) : (wb ^ 1u);
                    const uint32_t ncb  = next / nkb;
                    const uint32_t nkb2 = next - ncb * nkb;
                    const uint32_t nc0  = ncb * C32;
                    const uint32_t nCb  = (not_ - nc0) < C32 ? (not_ - nc0) : C32;
                    const uint8_t *wn   = w_ddr + ((size_t)nkb2 * not_ + nc0) * wire;
                    if (pushed - popped >= 48u) {
                        st->wait_pcycles += w8a8_wait(dq, &popped, popped);
                    }
                    if (!dense_weight_dma(dq, wbuf[next_wb], wn, nCb, rec_b, wire)) {
                        rc = OXN_GEMM_EDMA; break;
                    }
                    w_seq[next_wb] = pushed++;
                    bias_ready[next_wb] = 0u;
                }

                /* Launch combine for step: overlapped with step+1 HMX even across cb boundaries! */
                const int is_last_kb = (kb + 1u == nkb);
                const uint32_t yb    = cb & 1u;
                if (is_last_kb && out_valid[yb]) {
                    st->wait_pcycles += w8a8_wait(dq, &popped, out_seq[yb]);
                    out_valid[yb] = 0;
                }

                cj.acc_f32    = acc_f32;
                cj.out0       = o0;
                cj.out1       = o1;
                cj.out2       = o2;
                cj.act_scales = act_scales + (size_t)kb * Rb64 * 64u;
                cj.wt_scales  = (const float *)(wbuf[wb] + sc_off);
                cj.scale_stride = rec_b / sizeof(float);
                cj.h_stride_tiles = local_y ? not_out : (swiglu ? Cb >> 1 : Cb);
                cj.y_fp16 = !is_last_kb ? NULL : local_y
                    ? y_ddr + ((size_t)r32_0 * not_out + (swiglu ? c0 >> 1 : c0)) * OXN_TILE_ELMS
                    : y_fp16[yb];
                cj.R64        = Rb64;
                cj.R32        = R32;
                cj.Cb         = Cb;
                cj.shift      = shift;
                cj.block_rne = block_rne;
                cj.two_pass   = two_pass;
                cj.first_kblk = (kb == 0u);
                cj.ycol         = ycol;
                cj.w4           = w4;
                cj.swiglu       = swiglu;
                cj.relu2        = relu2;
                cj.static_split = (use_pool && !t0_hvx);
                atomic_store_explicit(&cj.next_tile, 0u, memory_order_relaxed);

                cj.unpack.count = 0;
                cj.bias_dst = NULL;
                if (pipeline && step + 2u < total_steps) {
                    uint32_t ahead = (step + 2u) % depth;
                    uint32_t left = not_ - ((step + 2u) / nkb) * C32;
                    uint32_t a_cb = left < C32 ? left : C32;
                    st->wait_pcycles += w8a8_wait(dq, &popped, w_seq[ahead]);
                    cj.unpack = (struct dense_unpack){wbuf[ahead], a_cb, rec_b};
                    if (!nonneg && !bias_ready[ahead]) {
                        cj.bias_dst   = bias_buf[ahead];
                        cj.bias_wt    = wbuf[ahead];
                        cj.bias_cols  = a_cb;
                        cj.bias_rec_b = rec_b;
                        cj.bias_off   = bias_off;
                        bias_ready[ahead] = 1u;
                    }
                } else if (!nonneg && depth >= 3u && use_pool && !t0_hvx && step + 2u < total_steps) {
                    uint32_t ahead = (step + 2u) % depth;
                    if (!bias_ready[ahead] && w8a8_wait_ready(dq, &popped, w_seq[ahead])) {
                        uint32_t left = not_ - ((step + 2u) / nkb) * C32;
                        cj.bias_dst   = bias_buf[ahead];
                        cj.bias_wt    = wbuf[ahead];
                        cj.bias_cols  = left < C32 ? left : C32;
                        cj.bias_rec_b = rec_b;
                        cj.bias_off   = bias_off;
                        bias_ready[ahead] = 1u;
                    }
                }
                if (use_pool && step + 1u < total_steps) {
                    oxn_hvx_pool_submit(pool, w8a8_combine_worker, &cj);
                    pool_pending    = 1;
                    pending_is_last = is_last_kb;
                    pending_cb      = cb;
                    pending_c0      = c0;
                    pending_Cb      = Cb;
                } else {
                    const uint64_t d0 = w8a8_cycles();
                    if (use_pool) {
                        oxn_hvx_pool_submit(pool, w8a8_combine_worker, &cj);
                        if (t0_hvx) {
                            w8a8_combine_worker(&cj, t0_tid, prep_slots);
                            asm volatile("syncht" ::: "memory");
                        }
                        oxn_hvx_pool_wait(pool);
                    } else {
                        w8a8_combine_worker(&cj, 0u, 1u);
                        asm volatile("syncht" ::: "memory");
                    }
                    st->deq_pcycles += w8a8_cycles() - d0;

                    if (is_last_kb && !local_y) {
                        rc = w8a8_push_y_block(dq, &pushed, &popped, y_ddr, y_fp16[yb],
                                               r32_0, R32,
                                               swiglu ? (c0 >> 1) : c0,
                                               swiglu ? (Cb >> 1) : Cb,
                                               nrt, not_out, ycol, &st->wait_pcycles);
                        if (rc) break;
                        out_seq[yb]   = pushed - 1u;
                        out_valid[yb] = 1;
                    }
                }
                st->steps++;
            }
            if (pool_pending) {
                oxn_hvx_pool_wait(pool);
                pool_pending = 0;
            }
            if (rc) break;
            /* Drain Phase B writebacks before next row block reuses Overlay A */
            if (popped < pushed) st->wait_pcycles += w8a8_wait(dq, &popped, pushed - 1u);
        }
        if (prev && !rc && n_rb64 == 1u) {
            *prev = (struct oxn_w8a8_input){ x_ddr, T, K, K_blk, pack_flags };
        }
        st->rblk = R64 * 2u;
        st->cblk = C32;
    }

    if (popped < pushed) st->wait_pcycles += w8a8_wait(dq, &popped, pushed - 1u);
    if (t0_hvx) oxn_hvx_t0_unlock(pool);
    if (use_pool) oxn_hvx_pool_leave(pool);

    st->pcycles = w8a8_cycles() - t_start;
    return rc;
}

/* Scale-separated Q4_K probe. Four rows at a time, 32 columns per vector.
 * Eight-lane input masks all but four K positions per row, bounding the
 * signed dot by 4096. The unmasked path needs 24 bits (+32768 is legal). */
void oxn_q4k_worker(void *ctx, uint32_t tid, uint32_t nw) {
    uint8_t *v = ctx;
    HVX_Vector *y = (HVX_Vector *)(v + 81920);
    for (uint32_t g = tid; g < 16; g += nw) {
        HVX_Vector sum[4], min[4];
        for (int l = 0; l < 4; ++l) sum[l] = min[l] = Q6_V_vzero();
        for (int s = 0; s < 8; ++s) {
            HVX_Vector *p = (HVX_Vector *)(v + 32768 + s*6144) + g;
            HVX_Vector *meta = (HVX_Vector *)(v + 18432 + s*1408 + 1152);
            HVX_Vector d[4];
            if (*(uint32_t *)(v + 99328) == 8)
                hvx_w8a8_unpack_2pass_4rows(p[0],p[16],&d[0],&d[1],&d[2],&d[3]);
            else
                hvx_w8a8_unpack_3pass_4rows(p[0],p[16],p[32],&d[0],&d[1],&d[2],&d[3]);
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                int32_t a = ((int32_t *)(v + 16384))[64*s+4*g+l];
                HVX_Vector dot = Q6_Vw_vadd_VwVw(d[l], Q6_V_vsplat_R((uint32_t)a * 8u));
                sum[l] = Q6_Vw_vmpyieacc_VwVwVuh(sum[l], dot, meta[0]);
                min[l] = Q6_Vw_vmpyieacc_VwVwVuh(min[l], Q6_V_vsplat_R(a), meta[1]);
            }
        }
        for (int l = 0; l < 4; ++l) {
            y[4*g+l] = sum[l];
            y[64+4*g+l] = min[l];
        }
    }
}

/* One signed 24-bit partial per row and column, no scale or half conversion. */
void oxn_hvx_w8a8_cert_worker(void *ctx, uint32_t tid, uint32_t nw) {
    uint8_t *v = ctx;
    HVX_Vector *p = (HVX_Vector *)(v + 4096);
    HVX_Vector *y = (HVX_Vector *)(v + 10240);
    for (uint32_t i = tid; i < 16; i += nw) {
        HVX_Vector a, b, c, d;
        hvx_w8a8_unpack_3pass_4rows(p[i], p[16+i], p[32+i], &a, &b, &c, &d);
        y[i*4] = a;
        y[i*4+1] = b;
        y[i*4+2] = c;
        y[i*4+3] = d;
    }
}

struct rms_job {
    HVX_Vector *tiles;
    const HVX_Vector *gamma;
    unsigned pairs, chunks;
};

// K is a power of two. Reduce each row independently before rounding to
// FP16. The consuming W8A8 prep worker performs the dynamic INT8 pack.
static inline HVX_Vector rms_inverse(float sum, unsigned chunks) {
    union { float f; uint32_t u; } x = {.f=sum}, scale;
    if ((x.u & 0x7fffffffu) >= 0x7f800000u)
        return Q6_V_vsplat_R((x.u & 0x007fffffu) ? 0x7fc00000u : 0);
    scale.u = (127u - 5u - __builtin_ctz(chunks)) << 23;
    x.f = x.f * scale.f + 1e-6f;
    // Match two separately rounded FP32 operations, sqrt then reciprocal.
    // Epsilon and finite half inputs keep the mean square normal. Compute
    // the root one base-four digit at a time, retaining the remainder.
    int e = (int)(x.u >> 23) - 127;
    uint32_t mant = (x.u & 0x7fffffu) | 0x800000u;
    uint64_t rad = (uint64_t)mant << (23 + (e & 1));
    uint32_t root = 0, rem = 0;
    for (int i = 46; i >= 0; i -= 2) {
        rem = (rem << 2) | ((rad >> i) & 3);
        root <<= 1;
        unsigned trial = 2*root + 1;
        if (rem >= trial) { rem -= trial; ++root; }
    }
    root += rem > root;
    // Round 2^47 / root. A halfway tie would require an odd divisor
    // of a power of two, so there is no tie in this mantissa range.
    uint32_t q = 0;
    rem = 1u << 23;
    for (unsigned i = 0; i < 25; ++i) {
        q <<= 1;
        if (rem >= root) { rem -= root; ++q; }
        rem <<= 1;
    }
    q += rem > root;
    return Q6_V_vsplat_R(((125u - (e >> 1)) << 23) + q);
}

static inline float rms_half_magnitude(uint32_t u) {
    // Widening by adding the bias maps half exponent 31 to a normal FP32
    // exponent. Decode those lanes explicitly before the sum of squares.
    if (u >= (143u << 23)) {
        uint16_t v = (u - (112u << 23)) >> 13;
        return oxn_h2f(v);
    }
    union { uint32_t u; float f; } x = {u};
    return u < (113u << 23) ? x.f + x.f - 0x1p-14f : x.f;
}

static inline HVX_VectorPred rms_subnormal(HVX_Vector v) {
    HVX_Vector mag = Q6_V_vand_VV(v, Q6_V_vsplat_R(0x7fffffff));
    HVX_Vector exp = Q6_V_vand_VV(mag, Q6_V_vsplat_R(0x7f800000));
    return Q6_Q_and_QQ(Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R(113u << 23), exp),
                       Q6_Q_vcmp_gt_VwVw(mag, Q6_V_vzero()));
}

static inline uint16_t rms_to_half(float v) {
    uint16_t h = oxn_f2h(v);
    // Keep the private edge's NaN encoding independent of FP32 NaN propagation.
    return (h & 0x7fff) > 0x7c00 ? 0x7e00 : h;
}

static __attribute__((noinline)) void w8a8_rms_worker(void *arg, uint32_t tid, uint32_t nw) {
    struct rms_job *j = arg;
    for (unsigned r = tid; r < j->pairs; r += nw) {
        HVX_Vector *p = j->tiles + (r/16)*16*j->chunks + r%16;
        // Quantization boundaries amplify even a single reduction-order
        // difference. Match the host's ascending FP32 accumulation.
        float even = 0, odd = 0;
        for (unsigned k = 0; k < j->chunks; ++k) {
            // Widen the magnitude bits before squaring. Multiplying
            // half lanes in qfloat shifts some half rounding boundaries.
            HVX_Vector v = Q6_V_vand_VV(p[16*k], Q6_Vh_vsplat_R(0x7fff));
            HVX_Vector bias = Q6_V_vsplat_R(112 << 23);
            union { HVX_Vector v; uint32_t u[32]; } l, h;
            l.v = Q6_Vw_vadd_VwVw(bias,Q6_Vw_vasl_VwR(Q6_V_vand_VV(v,Q6_V_vsplat_R(32767)),13));
            h.v = Q6_Vw_vadd_VwVw(bias,Q6_Vuw_vlsr_VuwR(Q6_V_vand_VV(v,Q6_V_vsplat_R(0x7fff0000)),3));
            for (unsigned i = 0; i < 32; ++i) {
                float x = rms_half_magnitude(l.u[i]), y = rms_half_magnitude(h.u[i]);
                even += x*x;
                odd += y*y;
            }
        }
        HVX_Vector a = rms_inverse(even, j->chunks);
        HVX_Vector b = rms_inverse(odd, j->chunks);
        union { float f; uint32_t u; } ea = {even}, eb = {odd};
        int nonfinite = (ea.u & 0x7fffffffu) >= 0x7f800000u ||
                        (eb.u & 0x7fffffffu) >= 0x7f800000u;
        for (unsigned k = 0; k < j->chunks; ++k) {
            HVX_Vector input = p[16*k];
            // A non-finite row always uses the exact scalar path.
            if (!nonfinite) {
                HVX_VectorPair v = Q6_Wqf32_vmpy_VhfVhf(input, Q6_Vh_vsplat_R(0x3c00));
                HVX_Vector lo = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(v)), a);
                HVX_Vector hi = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(v)), b);
                lo = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(lo), j->gamma[k]);
                hi = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(hi), j->gamma[k]);
                // Replay near half midpoints, for half subnormals and for input -0.
                HVX_Vector l = Q6_Vsf_equals_Vqf32(lo), h = Q6_Vsf_equals_Vqf32(hi);
                HVX_Vector mask = Q6_V_vsplat_R(8191), mid = Q6_V_vsplat_R(4096);
                HVX_Vector dl = Q6_Vw_vabs_Vw(Q6_Vw_vsub_VwVw(Q6_V_vand_VV(l,mask),mid));
                HVX_Vector dh = Q6_Vw_vabs_Vw(Q6_Vw_vsub_VwVw(Q6_V_vand_VV(h,mask),mid));
                HVX_Vector dist = Q6_Vw_vmin_VwVw(dl,dh);
                dist = Q6_V_vmux_QVV(Q6_Q_or_QQ(rms_subnormal(l), rms_subnormal(h)), Q6_V_vzero(), dist);
                HVX_Vector mag = Q6_V_vand_VV(input, Q6_Vh_vsplat_R(0x7fff));
                HVX_VectorPred tiny = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VhVh(Q6_Vh_vsplat_R(0x400), mag),
                                                 Q6_Q_not_Q(Q6_Q_vcmp_eq_VhVh(input, Q6_V_vzero())));
                HVX_Vector force = Q6_V_vand_QR(tiny, -1);
                dist = Q6_V_vand_VV(dist, Q6_V_vnot_V(Q6_V_vor_VV(force, Q6_V_vror_VR(force, 2))));
                for (unsigned i = 64; i >= 4; i >>= 1)
                    dist = Q6_Vw_vmin_VwVw(dist,Q6_V_vror_VR(dist,i));
                if (Q6_R_vextract_VR(dist,0) > 8) {
                    p[16*k] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(hi, lo));
                    continue;
                }
            }
            union { HVX_Vector v; uint16_t bits[64]; } tmp = {input};
            union { HVX_Vector v; float f[32]; } g = {j->gamma[k]}, u = {a}, w = {b};
            for (unsigned i = 0; i < 32; ++i) {
                tmp.bits[2*i] = rms_to_half(oxn_h2f(tmp.bits[2*i])*u.f[0]*g.f[i]);
                tmp.bits[2*i+1] = rms_to_half(oxn_h2f(tmp.bits[2*i+1])*w.f[0]*g.f[i]);
            }
            p[16*k] = tmp.v;
        }
    }
}

int oxn_rms_quant(struct oxn_hvx_pool *pool, dma_queue *dq, uint8_t *base, uint8_t *edge,
                  const uint8_t *x, const uint8_t *gamma, unsigned t, unsigned k, unsigned verify) {
    unsigned bytes = 2*t*k;
    if (!dma_queue_push(dq, dma_make_data(edge, x), bytes, bytes, bytes, 1)) return OXN_GEMM_EDMA;
    dma_queue_pop(dq);
    if (!dma_queue_push(dq, dma_make_data(base, gamma), 4*k, 4*k, 4*k, 1)) return OXN_GEMM_EDMA;
    dma_queue_pop(dq);
    asm volatile("syncht" ::: "memory");
    struct rms_job job = {(HVX_Vector *)edge, (HVX_Vector *)base, t/2, k/32};
    oxn_hvx_pool_submit(pool, w8a8_rms_worker, &job);
    oxn_hvx_pool_wait(pool);
    asm volatile("syncht" ::: "memory");
    if (verify) {
        // Gamma is dead. Reuse the head for the host's FP16 reference.
        if (!dma_queue_push(dq, dma_make_data(base, gamma+4*k), bytes, bytes, bytes, 1))
            return OXN_GEMM_EDMA;
        dma_queue_pop(dq);
        asm volatile("syncht" ::: "memory");
        for (unsigned i = 0; i < bytes/2; ++i)
            if (((uint16_t *)edge)[i] != ((uint16_t *)base)[i]) return OXN_GEMM_EDIM;
    }
    return 0;
}
