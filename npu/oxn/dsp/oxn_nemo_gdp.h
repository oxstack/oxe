/* SPDX-License-Identifier: MIT
 * Strike #12: In-VTCM HVX-vectorized NemoChonk-Nano-95B Gated Delta Product
 * (OXN_OP_NEMO_GDP = 28) DSP driver interface.
 */
#ifndef OXN_NEMO_GDP_H
#define OXN_NEMO_GDP_H

#include <stdint.h>
#include "dma-queue.h"
#include "oxn_hvx_pool.h"

struct oxn_nemo_gdp_stats {
    uint64_t pcycles;
    uint64_t wait_pcycles;
    uint64_t compute_pcycles;
    uint32_t chunk_t;
    uint32_t nchunks;
    uint32_t nw;
    uint32_t vtcm_used;
};

int oxn_nemo_gdp_run(uint8_t *vtcm,
                     uint32_t vtcm_bytes,
                     dma_queue *dq,
                     struct oxn_hvx_pool *pool,
                     const float *mixed_ddr,
                     const float *alpha_ddr,
                     const float *beta_ddr,
                     const float *state_in_ddr,
                     float *state_out_ddr,
                     float *out_ddr,
                     uint32_t T,
                     uint32_t H,
                     uint32_t DK,
                     uint32_t DV,
                     uint32_t flags,
                     struct oxn_nemo_gdp_stats *st);

#endif /* OXN_NEMO_GDP_H */
