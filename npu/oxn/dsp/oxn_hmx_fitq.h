/* SPDX-License-Identifier: MIT */
#pragma once
#include "oxn_hvx_pool.h"
#include "dma-queue.h"

#define FITQ_MIN_VTCM (512u * 1024u)
static inline int32_t fitq_delta(unsigned code) {
    /* T1p5 uses 256ths: (128 - 126.35546875) * 256. */
    return code == 3 ? 421 : code <= 5 ? -45 : code == 6 ? -38 : code == 7 ? -42 : code == 8 ? -57 : 0;
}

/* M64 pipeline handoff. The first compressed bank survives the transition
 * to the next projection, row panel or expert. */
struct fitq_prefetch {
    const uint8_t *stream;
    unsigned k, n, code, ready, metadata_pending;
};
int oxn_fitq_run(uint8_t *v, uint32_t bytes, dma_queue *dq, struct oxn_hvx_pool *pool, const uint8_t *x,
                 const uint8_t *w, uint8_t *y, const uint32_t *a, uint32_t *stats,
                 const uint8_t *resident_scale, unsigned write_rows, uint8_t *history,
                 struct fitq_prefetch *next);
int oxn_bf16_run(uint8_t *, unsigned, dma_queue *, struct oxn_hvx_pool *, const uint16_t *,
                 const uint16_t *, uint8_t *, const uint32_t *, uint32_t *);
