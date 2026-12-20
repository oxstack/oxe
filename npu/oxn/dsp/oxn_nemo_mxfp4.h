/* SPDX-License-Identifier: MIT */
#ifndef OXN_NEMO_MXFP4_H
#define OXN_NEMO_MXFP4_H

#include <stdint.h>
#include "dma-queue.h"
#include "oxn_gemm.h"
#include "oxn_moe_ffn.h"
#include "../common/oxn_nemo_mxfp4_check.h"

struct oxn_hvx_pool;

int oxn_nemo_mxfp4_run(uint8_t *vtcm, uint32_t vtcm_bytes, dma_queue *dq,
                       struct oxn_hvx_pool *pool,
                       const struct oxn_moe_slot *slots, uint32_t n_slots,
                       const uint8_t *x_base, uint32_t n_x,
                       uint8_t *y_base, uint32_t n_y,
                       const struct oxn_nemo_mxfp4_desc *descs, uint32_t E,
                       const struct oxn_nemo_mxfp4_route *routes, uint32_t total_r,
                       uint32_t x_slot, uint32_t x_off,
                       uint32_t y_slot, uint32_t y_off,
                       uint32_t K, uint32_t FF, uint32_t flags,
                       struct oxn_gemm_stats *st);

#endif /* OXN_NEMO_MXFP4_H */
