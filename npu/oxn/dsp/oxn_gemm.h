/* SPDX-License-Identifier: MIT
 * oxn fp16 HMX GEMM (Hexagon v73). Y[T,O] = X[T,K] * W[O,K]^T, all operands in the
 * HMX tile layouts of common/oxn_tiles.h, living in DDR (FastRPC-mapped buffers).
 * The kernel streams them through VTCM with the UDMA engine (double-buffered weight
 * and output blocks) and runs the HMX array on the calling thread.
 *
 * Caller contract: VTCM acquired together with HMX (HAP_compute_res, hmx_param 1),
 * HMX locked on the calling thread, DMA queue initialised for the calling thread.
 */
#ifndef OXN_GEMM_H
#define OXN_GEMM_H

#include <stdint.h>
#include "dma-queue.h"

struct oxn_gemm_stats {
    uint64_t pcycles;       /* total */
    uint64_t wait_pcycles;  /* blocked in DMA waits */
    uint64_t hmx_pcycles;   /* inside the HMX compute loops */
    uint64_t deq_pcycles;   /* W8 only: inside the W8 -> fp16 expansion (oxn_w8_dequant_tiles) */
    uint32_t steps;
    uint32_t rblk;          /* row tiles per block (R) */
    uint32_t cblk;          /* column tiles per block (C) */
    uint32_t vtcm_used;
};

/* error codes (negative) */
#define OXN_GEMM_EDIM   (-1)  /* T, K or O not a positive multiple of 32 */
#define OXN_GEMM_EVTCM  (-2)  /* VTCM too small for even R=1, C=1 */
#define OXN_GEMM_EDMA   (-3)  /* DMA ring full (should not happen) */
#define OXN_GEMM_EALIGN (-4)  /* a DDR operand is not 128-byte aligned */

/* options for oxn_gemm_hmx2 (the OXN_GEMM_FLAGS / _R / _C arguments of OXN_OP_GEMM).
 * flags: OXN_GF_* bits (common/oxn_proto.h). R: row tiles per block, C: column tiles per
 * block; 0 = automatic. All zero = the baseline kernel. */
struct oxn_gemm_opts {
    uint32_t flags;
    uint32_t R;
    uint32_t C;
};

int oxn_gemm_hmx(uint8_t * vtcm, uint32_t vtcm_bytes, dma_queue * dq,
                 const uint16_t * xt, const uint16_t * wt, uint16_t * yt,
                 uint32_t T, uint32_t K, uint32_t O, struct oxn_gemm_stats * st);

struct oxn_hvx_pool;

int oxn_gemm_hmx2(uint8_t * vtcm, uint32_t vtcm_bytes, dma_queue * dq,
                  const uint16_t * xt, const uint16_t * wt, uint16_t * yt,
                  uint32_t T, uint32_t K, uint32_t O, const struct oxn_gemm_opts * opt,
                  struct oxn_gemm_stats * st);

int oxn_gemm_hmx3(uint8_t * vtcm, uint32_t vtcm_bytes, dma_queue * dq,
                  const uint16_t * xt, const uint16_t * wt, uint16_t * yt,
                  uint32_t T, uint32_t K, uint32_t O, const struct oxn_gemm_opts * opt,
                  struct oxn_hvx_pool * pool, struct oxn_gemm_stats * st);

void oxn_hmx_dot_block(uint16_t *restrict out,uint32_t out_stride_r,uint32_t out_stride_c,
 const uint16_t *restrict act,const uint16_t *restrict wt,const uint16_t *restrict scales,
 uint32_t R,uint32_t C,uint32_t nkt);
#endif
