/* SPDX-License-Identifier: MIT
 * Attended microbenchmarks only. Called with cmd_mu held. */
static __attribute__((noinline)) int op_echo_loop(const struct oxn_cmd *c, struct oxn_rsp *r) {
    if (!c->a[0] || c->a[0] > 64) return fail(r, OXN_E_MODE_ARGS, 0);
    volatile uint32_t *echo = r->v;
    for (uint32_t i = 1; i <= c->a[0]; ++i) *echo = i;
    return 0;
}

/* Single producer, single consumer. Separate cache lines per direction.
 * Stop is acknowledged before returning from the one blocking RPC. */
static __attribute__((noinline)) int op_doorbell(const struct oxn_cmd *c, struct oxn_rsp *r) {
    uint32_t slot = c->a[0];
    if (slot >= OXN_MAX_SLOTS || g.slot[slot].bytes != 16384)
        return fail(r, OXN_E_MODE_ARGS, slot);
    volatile uint32_t *base = (void *)(uintptr_t)g.slot[slot].va;
    uint64_t start = HAP_perf_get_qtimer_count(), last = start;
    for (uint32_t seq = 1; seq <= 65536; ++seq) {
        volatile uint32_t *req = base + ((seq - 1) & 63) * 64;
        volatile uint32_t *ack = req + 32;
        for (;;) {
            uint64_t now = HAP_perf_get_qtimer_count();
            // 19.2 MHz timer. 50 ms idle, two seconds absolute.
            if (now - last > 960000 || now - start > 38400000) return 0;
            asm volatile("dccleaninva(%0)\n syncht" :: "r"(req) : "memory");
            uint32_t value = *req;
            if (value != seq && value != UINT32_MAX) continue;
            *ack = value;
            asm volatile("dccleaninva(%0)\n syncht" :: "r"(ack) : "memory");
            r->v[0] = value;
            if (value == UINT32_MAX) return 0;
            last = now;
            break;
        }
    }
    return 0;
}

void oxn_q4k_worker(void *, uint32_t, uint32_t);

static int probe_copy(void *dst, const void *src, uint32_t size) {
    if (!dma_queue_push(g.dq, dma_make_data(dst, src), size, size, size, 1)) return -1;
    dma_queue_pop(g.dq);
    return 0;
}

/* Per 256-K block: X = 8 croutons + 8x64 lane sums, W = 8 records
 * (1024 codes + 128 bias + 128 scales + 128 minima), Y = two int32 tiles.
 * Scratch offsets from the VTCM base are shared with oxn_q4k_worker. */
static __attribute__((noinline)) int op_q4k_probe(const struct oxn_cmd *c, struct oxn_rsp *r) {
    const uint32_t *a = c->a;
    uint32_t rows = a[3], cols = a[4], blocks = a[5], lanes = a[6];
    if (!g.started || g.perop || !g.res.rctx || !g.dq || !g.res.vtcm || g.res.vtcm_bytes < 100352)
        return fail(r, OXN_E_RES_NOT_HELD, 0);
    if (rows < 1 || rows > 8 || cols != 16 || blocks != 8 || (lanes != 1 && lanes != 8))
        return fail(r, OXN_E_MODE_ARGS, 3);
    uint32_t sizes[] = {rows*blocks*18432, cols*blocks*11264, rows*cols*blocks*16384};
    for (int i = 0; i < 3; ++i)
        if (a[i] >= OXN_MAX_SLOTS || g.slot[a[i]].bytes < sizes[i])
            return fail(r, OXN_E_MODE_ARGS, i);
    if (g.slot[a[2]].fd == g.slot[a[0]].fd || g.slot[a[2]].fd == g.slot[a[1]].fd)
        return fail(r, OXN_E_MODE_ARGS, 2);
    uint8_t *x = (void *)(uintptr_t)g.slot[a[0]].va;
    uint8_t *w = (void *)(uintptr_t)g.slot[a[1]].va;
    uint8_t *y = (void *)(uintptr_t)g.slot[a[2]].va;
    uint8_t *v = g.res.vtcm;
    int rc = HAP_compute_res_hmx_lock(g.res.rctx);
    if (rc) return fail(r, OXN_E_HMX_LOCK, rc);
    if (!oxn_hvx_pool_enter(&g.pool)) {
        HAP_compute_res_hmx_unlock(g.res.rctx);
        return fail(r, OXN_E_RES_NOT_HELD, 1);
    }
    uint64_t start = HAP_perf_get_pcycles(), hmx = 0, hvx = 0;
    g.vdraft_loaded = 0; g.vdraft_crc = 0;
    *(uint32_t *)(v + 99328) = lanes;
    for (uint32_t i = 0; i < rows; ++i)
    for (uint32_t j = 0; j < cols; ++j)
    for (uint32_t b = 0; b < blocks; ++b) {
        if (probe_copy(v, x + (i*blocks+b)*18432, 18432) ||
            probe_copy(v+18432, w + (j*blocks+b)*11264, 11264)) goto failed;
        uint64_t t = HAP_perf_get_pcycles();
        for (int s = 0; s < 8; ++s) {
            int8_t *q = (int8_t *)(v + 18432 + s*1408);
            uint8_t *out = v + 32768 + s*6144;
            if (lanes == 8)
                oxn_hmx_w8a8_dot_block_2pass(out, out+2048, v+s*2048, q,
                    (int32_t *)(q+1024), (uint32_t *)(v+98304), 1, 1, 1, 0);
            else
                oxn_hmx_w8a8_dot_block_3pass(out, out+2048, out+4096, v+s*2048, q,
                    (int32_t *)(q+1024), (uint32_t *)(v+98304), 1, 1, 1);
        }
        uint64_t u = HAP_perf_get_pcycles();
        hmx += u-t;
        oxn_hvx_pool_submit(&g.pool, oxn_q4k_worker, v);
        oxn_hvx_pool_wait(&g.pool);
        hvx += HAP_perf_get_pcycles()-u;
        if (probe_copy(y, v+81920, 16384)) goto failed;
        y += 16384;
    }
    r->v[0] = HAP_perf_get_pcycles()-start;
    r->v[1] = hmx;
    r->v[2] = hvx;
    goto done;
failed:
    rc = fail(r, OXN_E_DMATEST_FAIL, 0);
done:
    oxn_hvx_pool_leave(&g.pool);
    HAP_compute_res_hmx_unlock(g.res.rctx);
    return rc;
}
