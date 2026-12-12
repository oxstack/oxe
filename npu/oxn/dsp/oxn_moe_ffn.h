/* SPDX-License-Identifier: MIT */
#ifndef OXN_MOE_FFN_H
#define OXN_MOE_FFN_H

#include <stdint.h>
#include "dma-queue.h"
#include "oxn_gemm.h"
#include "../common/oxn_moe_check.h"

struct oxn_hvx_pool;

struct oxn_moe_slot {
    const uint8_t *va;
    uint32_t       bytes;
};

int oxn_moe_ffn_run(uint8_t *vtcm, uint32_t vtcm_bytes, dma_queue *dq,
                    struct oxn_hvx_pool *pool,
                    const uint8_t *x_base, uint32_t x_cap,
                    const uint8_t *w_base, uint32_t w_cap,
                    const struct oxn_moe_slot *slots, uint32_t n_slots,
                    uint8_t *y_base, uint32_t y_cap,
                    const uint8_t *desc_ddr, uint32_t d_cap,
                    uint32_t K, uint32_t FF, uint32_t E,
                    uint32_t gate_kind, uint32_t down_kind, uint32_t flags,
                    struct oxn_gemm_stats *st);

#endif /* OXN_MOE_FFN_H */
