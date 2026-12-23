/* SPDX-License-Identifier: MIT */
#include "oxn_moe_fitq.h"
#include "oxn_fitq_decode.h"
#include "HAP_perf.h"

static int load(dma_queue *dq, void *dst, const void *src, unsigned len) {
    if (!dma_queue_push(dq, dma_make_data(dst, (void *)src), len, len, len, 1)) return 0;
    dma_queue_pop(dq);
    return 1;
}

/* An expert can exceed the grant. Stream weights in the existing ping/pong
 * banks; keep all intermediates resident, recycling x for the down panel. */
int oxn_moe_fitq_run(uint8_t *v, uint32_t bytes, dma_queue *dq, struct oxn_hvx_pool *pool, const uint8_t *x,
                     const uint8_t *w, uint8_t *y, const uint32_t *a, uint32_t *stats, unsigned xb,
                     unsigned wb, unsigned yb) {
    unsigned elem = a[7] & 2 ? 2 : 4;
    unsigned count = a[3], k = a[4], ff = a[5], panel = 68 * k;
    /* Preserve sums and alpha for replay. Align HMX bases to 2 KiB.
     * Two projections x K/128 blocks x 64 rows x FF x three bytes. */
    unsigned down_off = 68 * ff > 64 * k ? (panel + 2047) & ~2047u : 0;
    unsigned cap = ((down_off ? down_off + 68 * ff : panel) + 2047) & ~2047u;
    unsigned full = FITQ_MIN_VTCM + cap + 512 * ff + 3 * k * ff;
    unsigned need = (a[7] & 8) ? full - 3 * k * ff : full;
    if (bytes < need) return 1;
    /* Snapshot untrusted descriptors once. All sums are bounded by 32
     * experts x 2048 rows x 2048 columns x 4 bytes. */
    uint32_t desc[64];
    if (!load(dq, v, x, 256)) return 4;
    unsigned nx = 256, nw = 0, ny = 0;
    for (unsigned e = 0; e < count; e++) {
        unsigned m = desc[2 * e] = ((const uint32_t *)v)[2 * e];
        unsigned codes = desc[2 * e + 1] = ((const uint32_t *)v)[2 * e + 1];
        if (!m || m > 2048 || codes >> 24) return 2;
        nx += ((m + 63) / 64) * panel;
        ny += m * k * 4;
        nw += ff / 8;
        for (unsigned p = 0; p < 3; p++) {
            unsigned c = (codes >> (8 * p)) & 255, n = p == 2 ? k : ff;
            if (!((c >= 3 && c <= 8) || c == 12 || c == 16)) return 2;
            nw += k * ff / 16 * c + 4 + 4 * n + n / 8;
        }
    }
    if (nx > xb || nw > wb || ny > yb || nx > (64u << 20) || nw > (64u << 20) || ny > (64u << 20)) return 2;
    unsigned workers = oxn_hvx_pool_enter(pool);
    if (workers < 4) {
        if (workers) oxn_hvx_pool_leave(pool);
        return 3;
    }
    uint64_t start = HAP_perf_get_qtimer_count(), cycles = HAP_perf_get_pcycles();
    uint8_t *act = v + FITQ_MIN_VTCM, *gate = act + cap, *up = gate + 256 * ff;
    /* Only bank one is free: bank zero holds prefetched down weights. */
    uint8_t *idle = v + sizeof(struct fitq_bank);
    uint8_t *history = (a[7] & 8) ? 0 : up + 256 * ff;
    struct fitq_mid mid = {.relaxed = a[7] & 8, .gate = (float *)gate,
                           .up = (float *)up,
                           .panel = act + down_off,
                           .blocks = k / 128,
                           .history = history,
                           .sums = (const int32_t *)(act + 64 * k),
                           .alpha = (const float *)(act + 66 * k),
                           .scales = (float *)(idle + 16384),
                           .sign = idle + 8192,
                           .width = ff};
    unsigned vectors = 0, refined = 0, refine_cycles = 0;
    unsigned dma = 0, hmx = 0, store = 0, combine = 0, middle = 0;
    stats[8] = stats[9] = stats[10] = 0;
    int rc = 4;
    struct fitq_prefetch next = {0};
    x += 256;
    for (unsigned e = 0; e < count; e++) {
        unsigned m = desc[2 * e], codes = desc[2 * e + 1];
        const uint8_t *stream[3], *scale[3];
        for (unsigned p = 0; p < 3; p++) {
            unsigned n = p == 2 ? k : ff;
            if (p < 2) mid.delta[p] = fitq_delta((codes >> (8 * p)) & 255);
            stream[p] = w;
            scale[p] = w + k * ff / 16 * ((codes >> (8 * p)) & 255);
            w = scale[p] + 4 + n * 4 + n / 8;
        }
        const uint8_t *in_sign = w;
        w += ff / 8;
        for (unsigned r = 0; r < m; r += 64) {
        reload:
            if (!load(dq, act, x, panel)) goto done;
            x += panel;
            unsigned rows = m - r < 64 ? m - r : 64;
            for (unsigned p = 0; p < 3; p++) {
                /* For narrow up streams the second compressed bank has
                 * room above the last DMA. Queue metadata during up setup.
                 * Wider streams must release the bank before it is reused. */
                unsigned early = ((codes >> 8) & 255) <= 8 && ff <= 1024;
                if (p == (early ? 1 : 2)) {
                    mid.sign = idle + (early ? 28672 : 8192);
                    unsigned len = 4 + 4 * ff, signs = ff / 8;
                    void *dst[] = {mid.scales, mid.scales + ff + 1, mid.sign,
                                   mid.sign + signs, mid.sign + 2 * signs};
                    const void *src[] = {scale[0], scale[1], in_sign, scale[0] + len, scale[1] + len};
                    unsigned queued = 0;
                    for (; queued < 5; queued++) {
                        unsigned size = queued < 2 ? len : signs;
                        if (!dma_queue_push(dq, dma_make_data(dst[queued], (void *)src[queued]),
                                            size, size, size, 1)) break;
                    }
                    if (queued != 5 || !early) {
                        for (unsigned i = 0; i < queued; i++) dma_queue_pop(dq);
                        if (queued != 5) goto done;
                    } else {
                        next.metadata_pending = queued;
                    }
                }
                if (p == 2) {
                    atomic_init(&mid.next, 0);
                    unsigned stamp = HAP_perf_get_pcycles();
                    oxn_hvx_pool_submit(pool, oxn_hvx_w8a8_fitq_mid, &mid);
                    oxn_hvx_pool_wait(pool);
                    middle += (unsigned)HAP_perf_get_pcycles() - stamp;
                    unsigned longest = 0;
                    for (unsigned t = 0; t < workers; t++) {
                        if (mid.refined[t] == ~0u) {
                            if (history || bytes < full) goto done;
                            need = full;
                            history = up + 256 * ff;
                            mid.history = history;
                            next.ready = 0;
                            x -= panel;
                            goto reload;
                        }
                        refined += mid.refined[t];
                        if (mid.refine_cycles[t] > longest) longest = mid.refine_cycles[t];
                    }
                    refine_cycles += longest;
                }
                uint32_t args[8] = {
                    a[7], 0, 0, 64, p == 2 ? ff : k, p == 2 ? k : ff, (codes >> (8 * p)) & 255, (a[7] & 8) ? 3 : 1};
                uint32_t st[10];
                next.k = p == 1 ? ff : k;
                next.n = p == 1 ? k : ff;
                if (p < 2) {
                    next.stream = stream[p + 1];
                    next.code = (codes >> (8 * (p + 1))) & 255;
                } else if (r + 64 < m) {
                    next.stream = stream[0];
                    next.code = codes & 255;
                } else if (e + 1 < count) {
                    next.stream = w;
                    next.code = desc[2 * (e + 1) + 1] & 255;
                } else
                    next.stream = 0;
                if (oxn_fitq_run(v, FITQ_MIN_VTCM, dq, pool, p == 2 ? mid.panel : act, stream[p],
                                 p == 0   ? gate
                                 : p == 1 ? up
                                          : y,
                                 args, st, scale[p], p == 2 ? rows : 0,
                                 p == 2 || !history ? 0 : history + p * (3 * k * ff / 2), &next))
                    goto done;
                vectors += st[4];
                stats[8 + p] += st[2];
                combine += st[3];
                dma += st[7];
                hmx += st[8];
                store += st[9];
            }
            y += rows * k * elem;
        }
    }
    rc = 0;
done:
    /* Setup can fail before the projection takes over the FIFO. */
    for (unsigned i = 0; i < next.metadata_pending; i++) dma_queue_pop(dq);
    stats[1] = HAP_perf_get_pcycles() - cycles;
    stats[0] = HAP_perf_qtimer_count_to_us(HAP_perf_get_qtimer_count() - start);
    stats[4] = vectors;
    stats[5] = workers;
    stats[6] = need;
    stats[7] = refined;
    stats[2] = dma;
    stats[3] = hmx;
    stats[11] = middle;
    if (a[7] & 1) {
        stats[4] = combine;
        stats[5] = store;
        stats[6] = refine_cycles;
    }
    oxn_hvx_pool_leave(pool);
    return rc;
}
