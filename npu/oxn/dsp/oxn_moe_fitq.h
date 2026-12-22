/* SPDX-License-Identifier: MIT */
#pragma once
#include "oxn_hmx_fitq.h"

struct fitq_mid {
    float *gate, *up;
    uint8_t *panel, *sign;
    unsigned width, blocks, relaxed;
    atomic_uint next;
    const uint8_t *history;
    const int32_t *sums;
    int32_t delta[2];
    const float *alpha;
    float *scales;
    unsigned refine_cycles[OXN_POOL_MAX_WORKERS];
    unsigned refined[OXN_POOL_MAX_WORKERS];
};
void oxn_hvx_w8a8_fitq_mid(void *, uint32_t, uint32_t);
int oxn_moe_fitq_run(uint8_t *, uint32_t, dma_queue *, struct oxn_hvx_pool *, const uint8_t *,
                     const uint8_t *, uint8_t *, const uint32_t *, uint32_t *, unsigned, unsigned, unsigned);
