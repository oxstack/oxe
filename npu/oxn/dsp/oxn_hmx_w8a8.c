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

/* Record-strided 3-pass variant: reads weight.b croutons and bias_i32 directly from
 * common/oxn_w8a8.h records (zero VTCM copy!). */
static void oxn_hmx_w8a8_dot_block_3pass_rec(uint8_t * restrict out0,
                                             uint8_t * restrict out1,
                                             uint8_t * restrict out2,
                                             const uint8_t * restrict act,
                                             const uint8_t * restrict wt_recs,
                                             size_t rec_bytes,
                                             uint32_t * restrict bias_scratch,
                                             uint32_t R64, uint32_t C32, uint32_t nkt, int nonneg) {
    static const int32_t zero_bias[32] __attribute__((aligned(128))) = {0};
    uint32_t *b0 = bias_scratch;
    uint32_t *b1 = bias_scratch + 64;
    uint32_t *b2 = bias_scratch + 128;

    const size_t act_row_stride = (size_t)nkt * OXN_W8A8_ACT_BYTES;
    const size_t bias_off       = (size_t)nkt * OXN_W8A8_WT_BYTES + 128u;
    const uint32_t n_loops      = nkt / 32u;
    const uint32_t rem          = nkt % 32u;
    const uint32_t rem_act_rng  = rem * OXN_W8A8_ACT_BYTES - 1u;
    const uint32_t rem_wt_rng   = rem * OXN_W8A8_WT_BYTES - 1u;

    fill_bias_scale_128(b0, fp16_pow2_bits(9));
    fill_bias_scale_128(b1, fp16_pow2_bits(1));
    fill_bias_scale_128(b2, fp16_pow2_bits(-7));

    for (uint32_t c = 0; c < C32; ++c) {
        const uint8_t *rec      = wt_recs + (size_t)c * rec_bytes;
        const int32_t *col_bias = (const int32_t *)(rec + bias_off);
        fill_bias_hi_3(b0, b1, b2, nonneg ? zero_bias : col_bias);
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

    fill_bias_scale_128(b0, sc0);
    fill_bias_scale_128(b1, sc1);

    for (uint32_t c = 0; c < C32; ++c) {
        const uint8_t *rec      = wt_recs + (size_t)c * rec_bytes;
        const int32_t *col_bias = (const int32_t *)(rec + bias_off);
        fill_bias_hi_2(b0, b1, col_bias);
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

static inline void hvx_w8a8_unpack_3pass_4rows(HVX_Vector v0, HVX_Vector v1, HVX_Vector v2,
                                               HVX_Vector *i0, HVX_Vector *i1,
                                               HVX_Vector *i2, HVX_Vector *i3) {
    const HVX_VectorPair p01 = Q6_W_vshuff_VVR(v1, v0, -1);
    const HVX_VectorPair d1  = Q6_W_vdeal_VVR(Q6_V_hi_W(p01), Q6_V_lo_W(p01), -2);
    const HVX_VectorPair d2  = Q6_W_vdeal_VVR(Q6_V_hi_W(d1),  Q6_V_lo_W(d1),  -2);
    /* d2 holds unsigned low halfwords in row order. Sign-extend only the
     * top byte, then interleave the two halves of each signed 24-bit dot.
     * No per-row word widening, shift or OR is needed. */
    const HVX_Vector v2d = Q6_Vb_vdeal_Vb(Q6_Vb_vdeal_Vb(v2));
    const HVX_VectorPair h2 = Q6_Wh_vunpack_Vb(v2d);
    const HVX_VectorPair rows01 = Q6_W_vshuff_VVR(Q6_V_lo_W(h2), Q6_V_lo_W(d2), -2);
    const HVX_VectorPair rows23 = Q6_W_vshuff_VVR(Q6_V_hi_W(h2), Q6_V_hi_W(d2), -2);
    *i0 = Q6_V_lo_W(rows01);
    *i1 = Q6_V_hi_W(rows01);
    *i2 = Q6_V_lo_W(rows23);
    *i3 = Q6_V_hi_W(rows23);
}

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
    const HVX_Vector v_sw = hvx_vmem(wt_scales_32);
    const HVX_Vector *p0  = (const HVX_Vector *)out0;
    const HVX_Vector *p1  = (const HVX_Vector *)out1;
    const HVX_Vector *p2  = (const HVX_Vector *)out2;
    HVX_Vector *acc       = (HVX_Vector *)acc_qf32;

    if (!dst0_fp16) {
        if (first_kblk) {
            #pragma clang loop unroll(disable)
            for (uint32_t g = 0; g < 16u; ++g) {
                HVX_Vector i0, i1, i2, i3, r0, r1, r2, r3;
                hvx_w8a8_unpack_3pass_4rows(p0[g], p1[g], p2[g], &i0, &i1, &i2, &i3);
                w8a8_scale_quad(i0, i1, i2, i3, v_sw, act_scales_64, g * 4u, &r0, &r1, &r2, &r3);
                acc[g * 4u + 0u] = r0;
                acc[g * 4u + 1u] = r1;
                acc[g * 4u + 2u] = r2;
                acc[g * 4u + 3u] = r3;
            }
        } else {
            #pragma clang loop unroll(disable)
            for (uint32_t g = 0; g < 16u; ++g) {
                HVX_Vector i0, i1, i2, i3, r0, r1, r2, r3;
                const uint32_t m = g * 4u;
                hvx_w8a8_unpack_3pass_4rows(p0[g], p1[g], p2[g], &i0, &i1, &i2, &i3);
                w8a8_scale_quad(i0, i1, i2, i3, v_sw, act_scales_64, m, &r0, &r1, &r2, &r3);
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
        #pragma clang loop unroll(disable)
        for (uint32_t g = 0; g < 8u; ++g) {
            HVX_Vector i0, i1, i2, i3, r0, r1, r2, r3;
            hvx_w8a8_unpack_3pass_4rows(p0[g], p1[g], p2[g], &i0, &i1, &i2, &i3);
            w8a8_scale_quad(i0, i1, i2, i3, v_sw, act_scales_64, g * 4u, &r0, &r1, &r2, &r3);
            d0[2u * g + 0u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(r1, r0));
            d0[2u * g + 1u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(r3, r2));
        }
        if (d1) {
            #pragma clang loop unroll(disable)
            for (uint32_t g = 8u; g < 16u; ++g) {
                HVX_Vector i0, i1, i2, i3, r0, r1, r2, r3;
                const uint32_t g2 = g - 8u;
                hvx_w8a8_unpack_3pass_4rows(p0[g], p1[g], p2[g], &i0, &i1, &i2, &i3);
                w8a8_scale_quad(i0, i1, i2, i3, v_sw, act_scales_64, g * 4u, &r0, &r1, &r2, &r3);
                d1[2u * g2 + 0u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(r1, r0));
                d1[2u * g2 + 1u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(r3, r2));
            }
        }
    } else {
        #pragma clang loop unroll(disable)
        for (uint32_t g = 0; g < 8u; ++g) {
            HVX_Vector i0, i1, i2, i3, r0, r1, r2, r3;
            const uint32_t m = g * 4u;
            hvx_w8a8_unpack_3pass_4rows(p0[g], p1[g], p2[g], &i0, &i1, &i2, &i3);
            w8a8_scale_quad(i0, i1, i2, i3, v_sw, act_scales_64, m, &r0, &r1, &r2, &r3);
            r0 = Q6_Vqf32_vadd_Vqf32Vqf32(r0, acc[m + 0u]);
            r1 = Q6_Vqf32_vadd_Vqf32Vqf32(r1, acc[m + 1u]);
            r2 = Q6_Vqf32_vadd_Vqf32Vqf32(r2, acc[m + 2u]);
            r3 = Q6_Vqf32_vadd_Vqf32Vqf32(r3, acc[m + 3u]);
            d0[2u * g + 0u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(r1, r0));
            d0[2u * g + 1u] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(r3, r2));
        }
        if (d1) {
            #pragma clang loop unroll(disable)
            for (uint32_t g = 8u; g < 16u; ++g) {
                HVX_Vector i0, i1, i2, i3, r0, r1, r2, r3;
                const uint32_t m  = g * 4u;
                const uint32_t g2 = g - 8u;
                hvx_w8a8_unpack_3pass_4rows(p0[g], p1[g], p2[g], &i0, &i1, &i2, &i3);
                w8a8_scale_quad(i0, i1, i2, i3, v_sw, act_scales_64, m, &r0, &r1, &r2, &r3);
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
    const HVX_VectorPair p01 = Q6_W_vshuff_VVR(v1, v0, -1);
    const HVX_VectorPair d1  = Q6_W_vdeal_VVR(Q6_V_hi_W(p01), Q6_V_lo_W(p01), -2);
    const HVX_Vector vh02    = Q6_Vhf_equals_Vh(Q6_V_lo_W(d1));
    const HVX_Vector vh13    = Q6_Vhf_equals_Vh(Q6_V_hi_W(d1));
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
 * 5b. Wave 11B: Fused Q15 SwiGLU combine (silu(gate) * up -> FP16 HMX tiles)
 * Runs on final K-block directly inside w8a8_combine_worker:
 *   Pass 1 combines Gate directly into dst0/dst1 (in VTCM, 0 extra buffers!),
 *   Pass 2 combines Up and applies 128-wide Q15 SwiGLU in-place -> 0 spills!
 * ========================================================================= */
static __attribute__((noinline)) void oxn_hvx_w8a8_swiglu_2tiles(
        uint16_t * restrict dst0_fp16, uint16_t * restrict dst1_fp16,
        const uint16_t * restrict up0_fp16, const uint16_t * restrict up1_fp16) {
    oxn_moe_swiglu_vecs(dst0_fp16, dst0_fp16, up0_fp16, 16u);
    if (dst1_fp16) {
        oxn_moe_swiglu_vecs(dst1_fp16, dst1_fp16, up1_fp16, 16u);
    }
}

static __attribute__((noinline)) void oxn_hvx_w8a8_combine_3pass_swiglu(
        const float * restrict acc_g, const float * restrict acc_u,
        uint16_t * restrict dst0_fp16, uint16_t * restrict dst1_fp16,
        uint8_t * restrict og0, uint8_t * restrict og1, const uint8_t * restrict og2,
        const uint8_t * restrict ou0, const uint8_t * restrict ou1, const uint8_t * restrict ou2,
        const float * restrict act_scales_64,
        const float * restrict wt_scales_g, const float * restrict wt_scales_u,
        int first_kblk) {
    /* Pass 1: Gate -> dst0/dst1 (og0/og1 are exclusive to this tile and dead after Pass 1!).
     * Pass 2: Up -> og0/og1 in VTCM (0 extra VTCM, 0 spills, full software pipelining!).
     * Pass 3: 128-wide Q15 SwiGLU in-place (dst = silu(dst) * up, 0 spills!). */
    oxn_hvx_w8a8_combine_3pass_out((float *)acc_g, dst0_fp16, dst1_fp16,
                                   og0, og1, og2, act_scales_64, wt_scales_g, first_kblk);
    oxn_hvx_w8a8_combine_3pass_out((float *)acc_u, (uint16_t *)og0,
                                   dst1_fp16 ? (uint16_t *)og1 : NULL,
                                   ou0, ou1, ou2, act_scales_64, wt_scales_u, first_kblk);
    oxn_hvx_w8a8_swiglu_2tiles(dst0_fp16, dst1_fp16, (const uint16_t *)og0, (const uint16_t *)og1);
}

static __attribute__((noinline)) void oxn_hvx_w8a8_combine_2pass_swiglu(
        const float * restrict acc_g, const float * restrict acc_u,
        uint16_t * restrict dst0_fp16, uint16_t * restrict dst1_fp16,
        uint8_t * restrict og0, uint8_t * restrict og1,
        const uint8_t * restrict ou0, const uint8_t * restrict ou1,
        const float * restrict act_scales_64,
        const float * restrict wt_scales_g, const float * restrict wt_scales_u,
        uint32_t shift, int first_kblk) {
    /* Pass 1: Gate -> dst0/dst1; Pass 2: Up -> dead VTCM og0/og1; Pass 3: Q15 SwiGLU (0 spills!). */
    oxn_hvx_w8a8_combine_2pass_out((float *)acc_g, dst0_fp16, dst1_fp16,
                                   og0, og1, act_scales_64, wt_scales_g, shift, first_kblk);
    oxn_hvx_w8a8_combine_2pass_out((float *)acc_u, (uint16_t *)og0,
                                   dst1_fp16 ? (uint16_t *)og1 : NULL,
                                   ou0, ou1, act_scales_64, wt_scales_u, shift, first_kblk);
    oxn_hvx_w8a8_swiglu_2tiles(dst0_fp16, dst1_fp16, (const uint16_t *)og0, (const uint16_t *)og1);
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
};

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

    #pragma clang loop unroll(disable)
    for (uint32_t b = 0; b < nb64; ++b) {
        const HVX_Vector q0 = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(r0[b], s0), offset)));
        const HVX_Vector q1 = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(r1[b], s1), offset)));
        const HVX_Vector q2 = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(r2[b], s2), offset)));
        const HVX_Vector q3 = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(r3[b], s3), offset)));
        const HVX_Vector b01 = Q6_V_vor_VV(q0, Q6_Vh_vasl_VhR(q1, 8));
        const HVX_Vector b23 = Q6_V_vor_VV(q2, Q6_Vh_vasl_VhR(q3, 8));
        const HVX_VectorPair pk = Q6_W_vshuff_VVR(b23, b01, -2);
        ((HVX_Vector *)(dst_croutons + (size_t)(2u * b + 0u) * OXN_W8A8_ACT_BYTES))[g] = Q6_V_lo_W(pk);
        ((HVX_Vector *)(dst_croutons + (size_t)(2u * b + 1u) * OXN_W8A8_ACT_BYTES))[g] = Q6_V_hi_W(pk);
    }
}

static __attribute__((noinline)) void w8a8_prep_worker(void *arg, uint32_t tid, uint32_t nw) {
    struct w8a8_prep_job *j = (struct w8a8_prep_job *)arg;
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
                } else {
                    #pragma clang loop unroll(disable)
                    for (uint32_t b = 0; b < nb64; ++b) {
                        const HVX_Vector v0 = hvx_vmem(tbase + (size_t)(2u * b + 0u) * OXN_TILE_ELMS + (size_t)p * 64u);
                        const HVX_Vector v1 = hvx_vmem(tbase + (size_t)(2u * b + 1u) * OXN_TILE_ELMS + (size_t)p * 64u);
                        const HVX_VectorPair d = Q6_W_vdeal_VVR(v1, v0, -2);
                        HVX_Vector ve = Q6_V_lo_W(d);
                        HVX_Vector vo = Q6_V_hi_W(d);
                        if (j->nonneg) {
                            ve = Q6_Vh_vmax_VhVh(ve, Q6_V_vzero());
                            vo = Q6_Vh_vmax_VhVh(vo, Q6_V_vzero());
                        }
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
            #pragma unroll
            for (uint32_t r = 0; r < 4u; ++r) {
                const float amax = hvx_hmax_abs_f16_to_f32(vmh[r]);
                if (amax > 1e-30f) {
                    float inv_s = (j->nonneg ? 254.9f : 126.9f) / amax;
                    if (inv_s > 65000.0f) inv_s = 65000.0f;
                    const uint16_t ih = f32_to_f16_scalar_pos(inv_s);
                    inv_s_hf[r] = ih;
                    /* Use exact reciprocal of inv_s so q * sc4[r] has zero scale bias */
                    sc4[r] = 1.0f / inv_s;
                } else {
                    inv_s_hf[r] = 0u;
                    sc4[r]      = 0.0f;
                }
            }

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

        float inv_s[4];
        float *sc4 = j->act_scales_kb + m0;
        for (uint32_t r = 0; r < 4u; ++r) {
            const float amax = hvx_hmax_abs_f32(vmax4[r]);
            if (amax > 1e-30f) {
                sc4[r]   = amax * scale_mul;
                inv_s[r] = 127.0f / amax;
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

struct w8a8_combine_job {
    int w4;
    struct dense_unpack unpack;
    float         *acc_f32;    /* may be NULL when first_kblk && y_fp16 != NULL (nkb == 1) */
    const uint8_t *out0;
    const uint8_t *out1;
    const uint8_t *out2;
    const float   *act_scales;
    const float   *wt_scales;
    uint32_t       scale_stride; /* floats between adjacent packed records */
    uint16_t      *y_fp16;     /* non-NULL only on last K-block (fused FP32 -> FP16 store) */
    uint32_t       R64;
    uint32_t       R32;
    uint32_t       Cb;
    uint32_t       shift;
    int            two_pass;
    int            first_kblk;
    int            ycol;
    int            swiglu;
    const uint8_t *relu2_lut;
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

/* Gather from the final register value. Do not stage pre-activations in the edge. */
static inline void gather_relu2(HVX_Vector *d, HVX_Vector h, const uint8_t *lut) {
    const HVX_Vector off = Q6_Vh_vasl_VhR(Q6_Vh_vmax_VhVh(h, Q6_V_vzero()), 1);
    Q6_vgather_ARMVh(d, (uintptr_t)lut, OXN_W8A8_LUT_BYTES - 1u, off);
}

static __attribute__((noinline)) void oxn_hvx_w8a8_combine_3pass_relu2(
        float * restrict acc_qf32,
        uint16_t * restrict dst0,
        uint16_t * restrict dst1,
        const uint8_t * restrict out0,
        const uint8_t * restrict out1,
        const uint8_t * restrict out2,
        const float * restrict act_scales_64,
        const float * restrict wt_scales_32,
        int first_kblk, const uint8_t *lut) {
    const HVX_Vector v_sw = hvx_vmem(wt_scales_32);
    const HVX_Vector *p0  = (const HVX_Vector *)out0;
    const HVX_Vector *p1  = (const HVX_Vector *)out1;
    const HVX_Vector *p2  = (const HVX_Vector *)out2;
    HVX_Vector *acc       = (HVX_Vector *)acc_qf32;

    for (uint32_t tile = 0; tile < (dst1 ? 2u : 1u); ++tile) {
        HVX_Vector *d = (HVX_Vector *)(tile ? dst1 : dst0);
        #pragma clang loop unroll(disable)
        for (uint32_t g = 0; g < 8u; ++g) {
            HVX_Vector i0, i1, i2, i3, r0, r1, r2, r3;
            const uint32_t q = tile * 8u + g;
            const uint32_t m = q * 4u;
            hvx_w8a8_unpack_3pass_4rows(p0[q], p1[q], p2[q], &i0, &i1, &i2, &i3);
            w8a8_scale_quad(i0, i1, i2, i3, v_sw, act_scales_64, m, &r0, &r1, &r2, &r3);
            if (!first_kblk) {
                r0 = Q6_Vqf32_vadd_Vqf32Vqf32(r0, acc[m + 0u]);
                r1 = Q6_Vqf32_vadd_Vqf32Vqf32(r1, acc[m + 1u]);
                r2 = Q6_Vqf32_vadd_Vqf32Vqf32(r2, acc[m + 2u]);
                r3 = Q6_Vqf32_vadd_Vqf32Vqf32(r3, acc[m + 3u]);
            }
            gather_relu2(&d[2u * g], Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(r1, r0)), lut);
            gather_relu2(&d[2u * g + 1u], Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(r3, r2)), lut);
        }
    }
    hvx_gather_sync(dst1 ? dst1 : dst0);
}

static __attribute__((noinline)) void w8a8_combine_worker(void *arg, uint32_t tid, uint32_t nw) {
    struct w8a8_combine_job *j = (struct w8a8_combine_job *)arg;
    if (j->unpack.count) dense_unpack_worker(&j->unpack, tid, nw);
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

            const float *acc_g   = j->acc_f32 ? (j->acc_f32 + (size_t)idx_g * 2048u) : NULL;
            const float *acc_u   = j->acc_f32 ? (j->acc_f32 + (size_t)idx_u * 2048u) : NULL;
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
            oxn_hvx_w8a8_combine_2pass_out(acc, dst0, dst1, o0, o1, as, ws, j->shift, j->first_kblk);
        } else {
            const uint8_t *o2 = j->out2 + (size_t)idx * OXN_W8A8_OUT_BYTES;
            if (j->relu2_lut && dst0)
                oxn_hvx_w8a8_combine_3pass_relu2(acc, dst0, dst1, o0, o1, o2, as, ws, j->first_kblk, j->relu2_lut);
            else
                oxn_hvx_w8a8_combine_3pass_out(acc, dst0, dst1, o0, o1, o2, as, ws, j->first_kblk);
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
    if (nonneg && (!x_tiles || two_pass || use_fwht || K_blk > 256u)) return OXN_GEMM_EDIM;
    if (swiglu && (O % 64u)) return OXN_GEMM_EDIM;
    const uint32_t shift    = shift_plus_1 ? (shift_plus_1 - 1u) : oxn_w8a8_auto_shift(K_blk);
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
    uint8_t *lut = NULL;
    uint32_t lut_reserved = 0;
    if (relu2) {
        if (!lut_ddr || swiglu || use_fwht || two_pass) return OXN_GEMM_EDIM;
        /* Keep the gather region inside a single VTCM mapping page even
         * for a partial edge or a caller-specified, unaligned cap. */
        const uint32_t pad = ((uintptr_t)vtcm + vtcm_bytes) & (OXN_W8A8_LUT_BYTES - 1u);
        lut_reserved = OXN_W8A8_LUT_BYTES + pad;
        if (vtcm_bytes < lut_reserved) return OXN_GEMM_EVTCM;
        vtcm_bytes -= lut_reserved;
        lut = vtcm + vtcm_bytes;
        const uint32_t n = OXN_W8A8_LUT_BYTES;
        if (!dma_queue_push(dq, dma_make_data(lut, lut_ddr), n, n, n, 1)) return OXN_GEMM_EDMA;
        dma_queue_pop(dq);
    }
    const uint32_t not_out = swiglu ? (not_ >> 1) : not_;
    const uint32_t rec_b   = (uint32_t)oxn_w8a8_kblk_col_bytes(K_blk);
    const int w4 = (flags & OXN_W8A8_F_W4) != 0u;
    const uint32_t wire = w4 ? 16u * K_blk + 256u : rec_b;
    const size_t   sc_off  = (size_t)nkt_blk * OXN_W8A8_WT_BYTES;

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
            const uint64_t fixed       = 2048ull + act_ub_sz + act_sc_sz;
            if (fixed >= vtcm_bytes) continue;
            const uint64_t avail       = vtcm_bytes - fixed;

            const uint64_t w_blk_sz    = w8a8_au2048(C * rec_b);
            const uint64_t out_slot_sz = w8a8_au2048(n_passes * R * C * OXN_W8A8_OUT_BYTES);
            const uint64_t acc_sz      = (nkb > 1u) ? (uint64_t)w8a8_au2048(R * C * 64u * 32u * 4u) : 0ull;
            const uint64_t y_blk_sz    = local_y ? 0u : w8a8_au2048(2u * R * C_out * OXN_TILE_BYTES);
            const uint64_t ov_gemm     = (uint64_t)n_wbuf * w_blk_sz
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
            const uint64_t wfull_sz = w8a8_au2048(nkb * C * rec_b);
            const uint64_t w_fixed  = 2048ull + (uint64_t)n_wbuf * wfull_sz + (uint64_t)x_f32_sz;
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
        if (best_ncb_b == 1u ||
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
        uint32_t *bias_scratch = (uint32_t *)p;             p += 2048u;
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

                /* HVX activation prep (1 K_blk -> act_ub_blk) */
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
                const uint8_t *w_kb = wbuf_full[wb] + (size_t)kb * Cb * rec_b;
                {
                    const uint64_t h0 = w8a8_cycles();
                    if (two_pass) {
                        oxn_hmx_w8a8_dot_block_2pass_rec(o0, o1, act_ub_blk, w_kb, rec_b,
                                                         bias_scratch, Rb64, Cb, nkt_blk, shift);
                    } else {
                        oxn_hmx_w8a8_dot_block_3pass_rec(o0, o1, o2, act_ub_blk, w_kb, rec_b,
                                                         bias_scratch, Rb64, Cb, nkt_blk, nonneg);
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
                    cj.two_pass   = two_pass;
                    cj.first_kblk = (kb == 0u);
                    cj.ycol         = ycol;
                    cj.w4           = w4;
                    cj.swiglu       = swiglu;
                    cj.relu2_lut    = lut;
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
         * ===================================================================== */
        const uint32_t R64    = best_R64_a;
        const uint32_t C32    = best_C32_a;
        const uint32_t R_prep = best_Rprep_a;
        const uint32_t n_rb64 = (n_r64 + R64 - 1u) / R64;
        const uint32_t n_cb   = (not_ + C32 - 1u) / C32;
        const uint32_t n_wbuf = ((uint64_t)n_cb * nkb > 1ull) ? 2u : 1u;
        const uint32_t n_ybuf = (n_cb > 1u) ? 2u : 1u;

        /* Fixed VTCM prefix */
        uint8_t  *p = vtcm;
        uint32_t *bias_scratch = (uint32_t *)p;             p += 2048u;
        uint8_t  *act_ub       = p;                         p += w8a8_au2048(R64 * nkt * OXN_W8A8_ACT_BYTES);
        float    *act_scales   = (float *)p;                p += w8a8_au2048(nkb * R64 * 64u * 4u);
        uint8_t  *ov_base      = p;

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
        const uint32_t out_slot_sz = w8a8_au2048(n_passes * R64 * C32 * OXN_W8A8_OUT_BYTES);
        const uint32_t acc_sz      = (nkb > 1u) ? w8a8_au2048(R64 * C32 * 64u * 32u * 4u) : 0u;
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
        uint8_t *wbuf[3];
        uint8_t *weight_base = pb;
        pb += n_wbuf * w_blk_sz;
        const uint32_t used_a = (uint32_t)(pa - vtcm);
        /* A record stays live until the previous HVX combine has read its
         * scales. Use spare overlay space for a third strip when available. */
        uint32_t depth = n_wbuf;
        if ((uint64_t)n_cb * nkb >= 3u && (uint64_t)(pb - vtcm) + w_blk_sz <= vtcm_bytes) {
            ++depth;
            pb += w_blk_sz;
        }
        for (uint32_t i = 0; i < depth; ++i)
            wbuf[i] = weight_base + (depth - 1u - i) * w_blk_sz;
        const uint32_t used_b = (uint32_t)(pb - vtcm);
        st->vtcm_used = used_a > used_b ? used_a : used_b;
        if (st->vtcm_used > vtcm_bytes) {
            if (t0_hvx) oxn_hvx_t0_unlock(pool);
            if (use_pool) oxn_hvx_pool_leave(pool);
            return OXN_GEMM_EVTCM;
        }

        const uint32_t total_steps = n_cb * nkb;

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
            uint32_t w_seq[3] = { 0u };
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

                if (pk + 1u == total_pk && wbuf[0] >= pa) {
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

                const uint32_t wb = depth == 3u ? step % 3u : b;
                st->wait_pcycles += w8a8_wait(dq, &popped, w_seq[wb]);

                /* With three strips, combine s expands s+2 while T0 runs
                 * HMX s+1. The join before refill publishes both results. */
                const int pipeline = w4 && depth == 3u && use_pool && !t0_hvx;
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
                uint8_t *o0 = out_slot[b];
                uint8_t *o1 = o0 + out_stride_pass;
                uint8_t *o2 = o1 + out_stride_pass;
                const uint8_t *act_kb = act_ub + (size_t)kb * Rb64 * nkt_blk * OXN_W8A8_ACT_BYTES;

                /* Thread 0 runs INT8 HMX for step -> out_slot[b] (overlapped with pool combine of step-1!) */
                {
                    const uint64_t h0 = w8a8_cycles();
                    if (two_pass) {
                        oxn_hmx_w8a8_dot_block_2pass_rec(o0, o1, act_kb, wbuf[wb], rec_b,
                                                         bias_scratch, Rb64, Cb, nkt_blk, shift);
                    } else {
                        oxn_hmx_w8a8_dot_block_3pass_rec(o0, o1, o2, act_kb, wbuf[wb], rec_b,
                                                         bias_scratch, Rb64, Cb, nkt_blk, nonneg);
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

                /* Refill the strip released by the step-1 join. */
                const uint32_t next = step + depth - 1u;
                if (step && next < total_steps) {
                    const uint32_t next_wb = wb ? wb - 1u : depth - 1u;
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
                cj.two_pass   = two_pass;
                cj.first_kblk = (kb == 0u);
                cj.ycol         = ycol;
                cj.w4           = w4;
                cj.swiglu       = swiglu;
                cj.relu2_lut    = lut;
                cj.static_split = (use_pool && !t0_hvx);
                atomic_store_explicit(&cj.next_tile, 0u, memory_order_relaxed);

                cj.unpack.count = 0;
                if (pipeline && step + 2u < total_steps) {
                    uint32_t ahead = (step + 2u) % 3u;
                    uint32_t left = not_ - ((step + 2u) / nkb) * C32;
                    st->wait_pcycles += w8a8_wait(dq, &popped, w_seq[ahead]);
                    cj.unpack = (struct dense_unpack){wbuf[ahead], left < C32 ? left : C32, rec_b};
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

    st->vtcm_used += lut_reserved;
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
