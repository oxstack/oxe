/* SPDX-License-Identifier: MIT
 * oxn DMA self-test, see oxn_dmatest.h.
 * For each chunk: DMA DDR src -> VTCM, sum the words in VTCM, DMA VTCM -> DDR dst.
 * Cycle counts cover only the push+pop of each DMA transfer.
 */
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "dma-queue.h"
#include "oxn_dmatest.h"

static inline uint64_t oxn_cycles(void) {
    uint64_t c;
    __asm__ __volatile__(" %0 = c15:14\n" : "=r"(c));
    return c;
}

int oxn_dmatest(uint8_t * vtcm, uint32_t vtcm_bytes, dma_queue * dq, const uint8_t * src, uint8_t * dst,
                uint32_t bytes, uint32_t chunk, struct oxn_dmatest_out * o) {
    if (!o) return -1;
    memset(o, 0, sizeof *o);

    if (!vtcm || !dq || !src || !dst) return -1;
    if (!bytes || !chunk) return -1;
    if (bytes % 128 || chunk % 128) return -1;
    if (chunk > vtcm_bytes || chunk > 0x00F00000u) return -1;
    if ((((uintptr_t) src) | ((uintptr_t) dst) | ((uintptr_t) vtcm)) & 127) return -1;

    for (uint32_t off = 0; off < bytes; off += chunk) {
        const uint32_t n = (bytes - off) < chunk ? (bytes - off) : chunk;
        uint64_t t0;

        /* DDR -> VTCM */
        t0 = oxn_cycles();
        if (!dma_queue_push(dq, dma_make_data(vtcm, src + off), n, n, n, 1)) return -3;
        dma_queue_pop(dq);
        o->pcycles_in += oxn_cycles() - t0;

        /* checksum of the chunk as it sits in VTCM */
        const uint32_t * w = (const uint32_t *) vtcm;
        for (uint32_t i = 0; i < n / 4; i++) o->sum_vtcm += w[i];

        /* VTCM -> DDR */
        t0 = oxn_cycles();
        if (!dma_queue_push(dq, dma_make_data(dst + off, vtcm), n, n, n, 1)) return -3;
        dma_queue_pop(dq);
        o->pcycles_out += oxn_cycles() - t0;

        o->chunks++;
    }
    return 0;
}
