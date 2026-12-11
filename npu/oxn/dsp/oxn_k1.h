/* SPDX-License-Identifier: MIT */
#ifndef OXN_K1_H
#define OXN_K1_H
#include <stdint.h>
#include "dma-queue.h"
#include "oxn_k1_check.h"
struct oxn_k1_view {uint8_t*ptr;uint32_t bytes;};
struct oxn_k1_stats {uint64_t weight_bytes,logical_bytes,wait_cycles,compute_cycles;uint32_t threads,jobs;};
int oxn_k1_run(uint8_t*vtcm,uint32_t vtcm_bytes,dma_queue*parent_q,
               const struct oxn_k1_view*slots,const uint32_t*a,struct oxn_k1_stats*stats);
#endif
