/* SPDX-License-Identifier: MIT
 * Phase 5G Hexagon v73 VTCM-resident FP16 HMX DeepSeek Sparse Attention (OXN_OP_DSA = 25).
 *
 * Fixed NemoChonk-Nano-95B DSA geometry:
 *   Hq = 16, Hkv = 1, D = 256, ih = 4, d_idx = 128, top_k = 2048, nkv <= 4096.
 *
 * Caller contract: VTCM acquired together with HMX, HMX locked on the calling thread,
 * DMA queue initialized for the calling thread, arguments validated by oxn_dsa_check().
 */
#ifndef OXN_HMX_DSA_H
#define OXN_HMX_DSA_H

#include <stdint.h>
#include "dma-queue.h"
#include "oxn_gemm.h"
#include "oxn_hvx_pool.h"

int oxn_dsa_run(uint8_t * vtcm, uint32_t vtcm_bytes, dma_queue * dq,
                struct oxn_hvx_pool * pool,
                const uint16_t * q_ddr,
                const uint16_t * k_ddr,
                const uint16_t * v_ddr,
                const uint16_t * idxk_ddr,
                const uint16_t * idxq_ddr,
                const float    * proj_ddr,
                uint16_t       * o_ddr,
                uint32_t nq, uint32_t nkv,
                uint32_t q_pos0, uint32_t top_k,
                uint32_t flags,
                struct oxn_gemm_stats * st);

#endif /* OXN_HMX_DSA_H */
