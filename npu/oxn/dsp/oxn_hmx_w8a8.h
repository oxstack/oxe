/* SPDX-License-Identifier: MIT
 * Hexagon v73 W8A8 INT8xINT8 HMX (activation.ub x weight.b) kernel API.
 *
 * Tile geometry (verified bit-exact on Hexagon v73 ISS):
 *   - Activation crouton (2048 B, 2KB-aligned): 64 rows (M) x 32 K x uint8
 *       act_idx(m, k) = (m >> 2) * 128 + k * 4 + (m & 3),  val = (uint8_t)(q_a + 128)
 *   - Weight crouton     (1024 B, 128B-aligned): 32 K x 32 cols (N) x int8
 *       wt_idx(k, n)  = (k >> 2) * 128 + n * 4 + (k & 3),  val = q_w in [-127, 127]
 *   - Output tile        (2048 B, 2KB-aligned): 64 rows (M) x 32 cols (N) x uint8 per pass
 *       out_idx(m, n) = (m >> 2) * 128 + n * 4 + (m & 3)
 *   - Hardware bias register (256 B, 256B-aligned, 32 output channels):
 *       lo[n] = (fp16_scale),  hi[n] = (int32_t)(-128 * sum_{k in K_blk} q_w[n, k])
 *       after.ub computes exact floor((ACC + hi[n]) * scale / 512) mod 256 (non-saturating).
 *
 * Readout modes:
 *   - 3-pass exact 24-bit int32 (scales 512.0, 2.0, 1/128 -> bits [7:0], [15:8], [23:16])
 *   - 2-pass shifted 16-bit int (scales 512/2^s, 2/2^s -> bits [s+7:s], [s+15:s+8], zero quality loss for K_blk<=512)
 */
#ifndef OXN_HMX_W8A8_H
#define OXN_HMX_W8A8_H

#include <stddef.h>
#include <stdint.h>

#include "dma-queue.h"
#include "oxn_gemm.h"

#define OXN_W8A8_M_TILE     64u
#define OXN_W8A8_N_TILE     32u
#define OXN_W8A8_K_TILE     32u
#define OXN_W8A8_ACT_BYTES  2048u
#define OXN_W8A8_WT_BYTES   1024u
#define OXN_W8A8_OUT_BYTES  2048u

static inline size_t oxn_w8a8_act_idx(uint32_t m, uint32_t k) {
    return (size_t)(m >> 2) * 128u + (size_t)k * 4u + (m & 3u);
}

static inline size_t oxn_w8a8_wt_idx(uint32_t k, uint32_t n) {
    return (size_t)(k >> 2) * 128u + (size_t)n * 4u + (k & 3u);
}

static inline size_t oxn_w8a8_out_idx(uint32_t m, uint32_t n) {
    return (size_t)(m >> 2) * 128u + (size_t)n * 4u + (m & 3u);
}

/* Pre-packed W8A8 weight K-block metadata (per 32-col tile per K-block):
 *   scales_f32[32] : per-output-channel dequant scale (amax / 127.0f)
 *   bias_i32[32]   : -128 * sum_{k in K_blk} q_w[n, k] (hardware HMX bias.hi)
 */
struct oxn_w8a8_kblk_meta {
    float   scales_f32[32];
    int32_t bias_i32[32];
} __attribute__((aligned(128)));

/* HMX inner compute loops (VTCM-resident pointers, 2KB-aligned act/out, 128B-aligned wt, 256B-aligned bias) */

void oxn_hmx_w8a8_dot_block_3pass(uint8_t * restrict out0,
                                  uint8_t * restrict out1,
                                  uint8_t * restrict out2,
                                  const uint8_t * restrict act,
                                  const int8_t * restrict wt,
                                  const int32_t * restrict bias_i32_cols,
                                  uint32_t * restrict bias_scratch,
                                  uint32_t R64, uint32_t C32, uint32_t nkt);

void oxn_hmx_w8a8_dot_block_2pass(uint8_t * restrict out0,
                                  uint8_t * restrict out1,
                                  const uint8_t * restrict act,
                                  const int8_t * restrict wt,
                                  const int32_t * restrict bias_i32_cols,
                                  uint32_t * restrict bias_scratch,
                                  uint32_t R64, uint32_t C32, uint32_t nkt,
                                  uint32_t shift);

void oxn_hmx_w8a8_dot_block_uh21(int16_t * restrict out16,
                                 const uint8_t * restrict act,
                                 const int8_t * restrict wt,
                                 const int32_t * restrict bias_i32_cols,
                                 uint32_t * restrict bias_scratch,
                                 uint32_t R32, uint32_t C32, uint32_t nkt,
                                 uint32_t shift);

/* HVX helper kernels (VTCM-resident, 128B-aligned) */

void oxn_hvx_w8a8_combine_3pass_f32(float * restrict acc_f32,
                                    const uint8_t * restrict out0,
                                    const uint8_t * restrict out1,
                                    const uint8_t * restrict out2,
                                    const float * restrict act_scales_64,
                                    const float * restrict wt_scales_32,
                                    int first_kblk);

void oxn_hvx_w8a8_combine_2pass_f32(float * restrict acc_f32,
                                    const uint8_t * restrict out0,
                                    const uint8_t * restrict out1,
                                    const float * restrict act_scales_64,
                                    const float * restrict wt_scales_32,
                                    uint32_t shift,
                                    int first_kblk);

void oxn_hvx_w8a8_fwht64_f16_to_f32(float * restrict dst_f32,
                                    const uint16_t * restrict src_f16,
                                    uint32_t n_elms);

void oxn_hvx_w8a8_quant_pack_act_64(uint8_t * restrict dst_croutons,
                                    float * restrict act_scales_64,
                                    const float * restrict src_f32,
                                    uint32_t K_blk,
                                    uint32_t src_stride_f32);

void oxn_hvx_w8a8_f32_to_fp16_tiles(uint16_t * restrict dst_fp16_2tiles,
                                    const float * restrict acc_f32_64x32);

/* Full VTCM-tiled, 4-thread HVX-pool-parallelized W8A8 INT8xINT8 HMX GEMM driver (OXN_OP_GEMM_W8A8). */
struct oxn_hvx_pool;
int oxn_rms_quant(struct oxn_hvx_pool *, dma_queue *, uint8_t *, uint8_t *,
                  const uint8_t *, const uint8_t *, unsigned, unsigned, unsigned);

/* Only valid between adjacent W8A8 commands under one batch HMX lock.
 * A non-null x identifies the complete, immutable packed VTCM prefix. */
struct oxn_w8a8_input {
    const uint16_t *x;
    uint32_t t, k, k_blk, flags;
};

int oxn_gemm_w8a8_hmx(uint8_t * vtcm, uint32_t vtcm_bytes, dma_queue * dq,
                      struct oxn_hvx_pool * pool,
                      const uint16_t * x_ddr, const uint8_t * w_ddr, uint16_t * y_ddr,
                      uint32_t T, uint32_t K, uint32_t O, uint32_t K_blk,
                      uint32_t flags, uint32_t shift_plus_1,
                      int resident_edge, const uint8_t *lut_ddr,
                      struct oxn_w8a8_input *prev, struct oxn_gemm_stats * st);

#endif /* OXN_HMX_W8A8_H */
