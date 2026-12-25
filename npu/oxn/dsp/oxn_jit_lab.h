// SPDX-License-Identifier: MIT
// Attended lab skeleton only. Load fixed names from a private DSP_LIBRARY_PATH.
extern void *dlopen(const char *, int);
extern void *dlsym(void *, const char *);
extern int dlclose(void *);
typedef void (*jit_leaf)(uint16_t *, const uint16_t *, const uint16_t *, const uint16_t *);

static __attribute__((noinline)) int op_jit_lab(const struct oxn_cmd *cmd, struct oxn_rsp *r) {
    static const struct {
        const char *file, *symbol;
        uint32_t m, n, k, reps;
    } shapes[] = {
#define SHAPE(m,n,k,count) {"liboxn_jit_oxn_fp16_" #m "x" #n "x" #k ".so", \
                            "oxn_fp16_" #m "x" #n "x" #k, m,n,k,count}
        SHAPE(64,32,64,4096),
        SHAPE(64,256,2048,256),
        SHAPE(128,512,2048,64),
        SHAPE(32,256,2048,512),
#undef SHAPE
    };
    const uint32_t i = cmd->a[0], slot = cmd->a[1];
    if (i >= sizeof(shapes)/sizeof(shapes[0]) || slot >= OXN_MAX_SLOTS)
        return fail(r, OXN_E_MODE_ARGS, 1);
    const uint32_t m = shapes[i].m, n = shapes[i].n, k = shapes[i].k;
    if (!g.started || g.perop || !g.res.rctx || !g.res.vtcm ||
        g.res.vtcm_bytes < 4096 + 2*((m+n)*k + m*n) || g.slot[slot].bytes < 4*m*n)
        return fail(r, OXN_E_RES_NOT_HELD, 2);

    uint64_t start = HAP_perf_get_qtimer_count();
    void *handle = dlopen(shapes[i].file, 2);
    if (!handle) return fail(r, OXN_E_MODE_ARGS, 3);
    jit_leaf leaf = (jit_leaf)dlsym(handle, shapes[i].symbol);
    r->v[0] = HAP_perf_get_qtimer_count() - start;
    if (!leaf) {
        dlclose(handle);
        return fail(r, OXN_E_MODE_ARGS, 4);
    }
    int le = HAP_compute_res_hmx_lock(g.res.rctx);
    if (le) {
        dlclose(handle);
        return fail(r, OXN_E_HMX_LOCK, le);
    }
    uint16_t *scale = (uint16_t *)g.res.vtcm;
    uint16_t *a = scale + 2048, *w = a + m*k, *y = w + n*k;
    volatile uint32_t *bias = (volatile uint32_t *)scale;
    for (unsigned j = 0; j < 64; ++j) bias[j] = j < 32 ? 0x3c00 : 0;
    uint32_t seed = 17;
    for (unsigned j = 0; j < (m+n)*k; ++j) {
        seed = seed * 1664525u + 1013904223u;
        ((volatile uint16_t *)a)[j] = 0x3000 | ((seed >> 16) & 0x83ff);
    }
    r->v[1] = shapes[i].reps;
    for (unsigned pass = 0; pass < 2; ++pass) {
        memset(y, 0xff, 2*m*n);
        asm volatile("syncht" ::: "memory");
        for (unsigned rep = 0; rep <= shapes[i].reps; ++rep) {
            if (rep == 1) start = HAP_perf_get_qtimer_count();
            if (pass) leaf(y, a, w, scale);
            else oxn_hmx_dot_block(y, n/32, 1, a, w, scale, m/32, n/32, k/32);
        }
        asm volatile("syncht" ::: "memory");
        r->v[2+pass] = HAP_perf_get_qtimer_count() - start;
        const size_t out_bytes = (size_t)2u * (size_t)m * (size_t)n;
        uint8_t *out = (uint8_t *)(uintptr_t)g.slot[slot].va + pass * out_bytes;
        memcpy(out, y, out_bytes);
        if (out_bytes > 0) {
            const uintptr_t line_start = (uintptr_t)out & ~(uintptr_t)31u;
            const uintptr_t line_end = (uintptr_t)out + out_bytes;
            for (uintptr_t line = line_start; line < line_end; line += 32u)
                asm volatile("dccleaninva(%0)" :: "r"((void *)line) : "memory");
        }
        asm volatile("syncht" ::: "memory");
    }
    HAP_compute_res_hmx_unlock(g.res.rctx);
    return dlclose(handle) ? fail(r, OXN_E_MODE_ARGS, 5) : 0;
}
