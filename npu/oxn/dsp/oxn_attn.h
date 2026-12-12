/* SPDX-License-Identifier: MIT
 * Wave 10 Hexagon v73 HMX FlashAttention-2 DSP kernel (OXN_OP_ATTN = 19).
 *
 * Caller contract: VTCM acquired together with HMX, HMX locked on the calling thread,
 * DMA queue initialized for the calling thread, arguments validated by oxn_attn_check().
 */
#ifndef OXN_ATTN_H
#define OXN_ATTN_H

#include <stdint.h>
#include "dma-queue.h"
#include "oxn_gemm.h"
#include "oxn_hvx_pool.h"

int oxn_attn_run(uint8_t * vtcm, uint32_t vtcm_bytes, dma_queue * dq,
                 struct oxn_hvx_pool * pool,
                 const uint16_t * q_ddr,
                 const uint16_t * gate_ddr,
                 const uint16_t * k_ddr,
                 const uint16_t * v_ddr,
                 uint16_t * o_ddr,
                 uint32_t nq, uint32_t nkv,
                 uint32_t hq, uint32_t hkv,
                 uint32_t q_pos0,
                 uint32_t kv_head_stride_elems,
                 uint32_t scale_f32_bits,
                 uint32_t flags,
                 uint32_t head_dim,
                 struct oxn_gemm_stats * st);

#endif /* OXN_ATTN_H */
