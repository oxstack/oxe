/* SPDX-License-Identifier: MIT */
#pragma once
#include "oxn_hvx_pool.h"
#include "dma-queue.h"

#define FITQ_MIN_VTCM (512u * 1024u)
int oxn_fitq_run(uint8_t *v, uint32_t bytes, dma_queue *dq, struct oxn_hvx_pool *pool, const uint8_t *x,
                 const uint8_t *w, uint8_t *y, const uint32_t *a, uint32_t *stats,
                 const uint8_t *resident_scale, unsigned write_rows, int32_t *dots);
