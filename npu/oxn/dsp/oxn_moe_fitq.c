/* SPDX-License-Identifier: MIT */
#include "oxn_moe_fitq.h"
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
    unsigned count = a[3], k = a[4], ff = a[5], panel = 68 * k;
    /* Retain the two sets of exact M64 centred dots through A8 rounding.
     * Per projection: K/128 blocks x 64 rows x FF columns x sizeof(i32).
     * Recycle x unless down would clobber its alpha tail. */
    /* Both HMX activation bases must be 2 KiB aligned. */
    unsigned down_off = 68 * ff > 66 * k ? (panel + 2047) & ~2047u : 0;
    unsigned cap = down_off ? down_off + 68 * ff : panel;
    unsigned need = FITQ_MIN_VTCM + cap + 512 * ff + 4 * k * ff;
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
            if (!((c >= 4 && c <= 8) || c == 12 || c == 16)) return 2;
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
    /* 1 KiB of refinement scratch per worker in the inactive weight banks.
     * Keep the sign masks beyond all worker scratch, not on the T0 stack. */
    _Static_assert(OXN_POOL_MAX_WORKERS * 1024 <= 8192, "FITQ mid scratch");
    int32_t *dots = (int32_t *)(up + 256 * ff);
    struct fitq_mid mid = {.gate = (float *)gate,
                           .up = (float *)up,
                           .panel = act + down_off,
                           .blocks = k / 128,
                           .dots = dots,
                           .alpha = (const float *)(act + 66 * k),
                           .scales = (float *)(v + 16384),
                           .sign = v + 8192,
                           .width = ff,
                           .scratch = (float *)v};
    unsigned vectors = 0, refined = 0;
    int rc = 4;
    x += 256;
    for (unsigned e = 0; e < count; e++) {
        unsigned m = desc[2 * e], codes = desc[2 * e + 1];
        const uint8_t *stream[3], *scale[3];
        for (unsigned p = 0; p < 3; p++) {
            unsigned n = p == 2 ? k : ff;
            stream[p] = w;
            scale[p] = w + k * ff / 16 * ((codes >> (8 * p)) & 255);
            w = scale[p] + 4 + n * 4 + n / 8;
        }
        const uint8_t *in_sign = w;
        w += ff / 8;
        for (unsigned r = 0; r < m; r += 64) {
            if (!load(dq, act, x, panel)) goto done;
            x += panel;
            unsigned rows = m - r < 64 ? m - r : 64;
            for (unsigned p = 0; p < 3; p++) {
                if (p == 2) {
                    /* Mid owns the now idle projection banks. */
                    if (!load(dq, mid.scales, scale[0], 4 + 4 * ff) ||
                        !load(dq, mid.scales + ff + 1, scale[1], 4 + 4 * ff) ||
                        !load(dq, mid.sign, in_sign, ff / 8) ||
                        !load(dq, mid.sign + ff / 8, scale[0] + 4 + ff * 4, ff / 8) ||
                        !load(dq, mid.sign + 2 * ff / 8, scale[1] + 4 + ff * 4, ff / 8))
                        goto done;
                    oxn_hvx_pool_submit(pool, oxn_hvx_w8a8_fitq_mid, &mid);
                    oxn_hvx_pool_wait(pool);
                    for (unsigned t = 0; t < workers; t++)
                        refined += mid.refined[t];
                }
                uint32_t args[8] = {0, 0, 0, 64, p == 2 ? ff : k, p == 2 ? k : ff, (codes >> (8 * p)) & 255,
                                    1};
                uint32_t st[7];
                if (oxn_fitq_run(v, FITQ_MIN_VTCM, dq, pool, p == 2 ? mid.panel : act, stream[p],
                                 p == 0   ? gate
                                 : p == 1 ? up
                                          : y,
                                 args, st, scale[p], p == 2 ? rows : 0, p == 2 ? 0 : dots + p * (k * ff / 2)))
                    goto done;
                vectors += st[4];
            }
            y += rows * k * 4;
        }
    }
    rc = 0;
done:
    stats[1] = HAP_perf_get_pcycles() - cycles;
    stats[0] = HAP_perf_qtimer_count_to_us(HAP_perf_get_qtimer_count() - start);
    stats[4] = vectors;
    stats[5] = workers;
    stats[6] = need;
    stats[7] = refined;
    oxn_hvx_pool_leave(pool);
    return rc;
}
