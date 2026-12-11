/* SPDX-License-Identifier: MIT
 * oxn DMA self-test: copies DDR -> VTCM -> DDR with the UDMA engine, no HMX.
 * Separates DMA/mapping faults from HMX faults and measures DMA speed in cycles.
 * Behaviour and return codes are documented in oxn_dmatest.c.
 */
#ifndef OXN_DMATEST_H
#define OXN_DMATEST_H

#include <stdint.h>
#include "dma-queue.h"

struct oxn_dmatest_out { uint32_t sum_vtcm; uint32_t chunks; uint64_t pcycles_in, pcycles_out; };

/* returns 0, -1 bad args, -3 DMA push failed */
int oxn_dmatest(uint8_t * vtcm, uint32_t vtcm_bytes, dma_queue * dq, const uint8_t * src, uint8_t * dst,
                uint32_t bytes, uint32_t chunk, struct oxn_dmatest_out * o);

#endif
