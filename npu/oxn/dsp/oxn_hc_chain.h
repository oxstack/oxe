/* SPDX-License-Identifier: MIT
 * Fused in-VTCM HyperConnections chain (hc_down -> scale -> HVX SiLU -> hc_up)
 * on Hexagon v73 (OXN_OP_HC_CHAIN = 16).
 */
#ifndef OXN_HC_CHAIN_H
#define OXN_HC_CHAIN_H

#include <stdint.h>
#include "dma-queue.h"
#include "oxn_gemm.h"
#include "oxn_hvx_pool.h"
#include "../common/oxn_hc_check.h"

int oxn_hc_chain_run(uint8_t *vtcm, uint32_t vtcm_bytes, dma_queue *dq,
                     struct oxn_hvx_pool *pool,
                     const uint16_t *x_ddr,
                     const uint8_t *wd_ddr,
                     const uint8_t *wu_ddr,
                     uint16_t *y_ddr,
                     uint32_t R_tot, uint32_t K, uint32_t M, uint32_t O,
                     uint32_t scale_f32_bits, uint32_t flags,
                     struct oxn_gemm_stats *st);

#endif /* OXN_HC_CHAIN_H */
