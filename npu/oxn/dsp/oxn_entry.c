/* SPDX-License-Identifier: MIT
 * liboxn_skel_v73.so: oxn cDSP module (Hexagon v73, unsigned PD), hand-written FastRPC
 * entry point (no qaic). Protocol: common/oxn_proto.h.
 *
 * One session per process: OXN_OP_START sets the power votes, acquires VTCM together with
 * HMX (cacheable, then acquire_cached, then an HMX lock probe; see oxn_res.h) and every
 * later op runs directly in the FastRPC invoke thread. close() releases everything that
 * START/MMAP took. Every failure returns its own OXN_E_* code with the detail value in
 * r->v[OXN_V_DETAIL] (common/oxn_proto.h).
 *
 * VTCM/HMX acquisition and power votes follow llama.cpp ggml-hexagon htp/main.c
 * (vtcm_alloc, htp_iface_start; MIT, Copyright (c) 2023-2026 The ggml authors).
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <AEEStdErr.h>
#include <HAP_compute_res.h>
#include <HAP_farf.h>
#include <HAP_mem.h>
#include <HAP_perf.h>
#include <HAP_power.h>
#include <qurt.h>
#include <qurt_memory.h>

#include "../common/oxn_proto.h"
#include "dma-queue.h"
#include "hvx-base.h"
#include "oxn_gemm.h"
#include "oxn_hvx_pool.h"
#include "oxn_res.h"
#include "../common/oxn_check.h"
#include "oxn_dmatest.h"
#include "oxn_k1.h"
#include "oxn_native.h"
#include "oxn_moe_ffn.h"
#include "oxn_hc_chain.h"
#include "oxn_hmx_w8a8.h"
#include "oxn_moe_fitq.h"
#include "oxn_attn.h"
#include "oxn_hmx_dsa.h"
#include "oxn_vtcm_draft.h"
#include "oxn_nemo_mxfp4.h"
#include "oxn_nemo_gdp.h"
#include "../common/oxn_native_check.h"
#include "../common/oxn_moe_check.h"
#include "../common/oxn_hc_check.h"
#include "../common/oxn_w8a8.h"
#include "../common/oxn_attn_check.h"
#include "../common/oxn_dsa_check.h"
#include "../common/oxn_vtcm_draft_v2_check.h"
#include "../common/oxn_nemo_mxfp4_check.h"
#include "../common/oxn_nemo_gdp_check.h"
#include "../common/oxn_reduce.h"

#define EXPORT __attribute__((visibility("default")))

typedef union {
    struct { void * pv; uint32_t nLen; } buf;
    uint64_t h64;
} oxn_remote_arg;

_Static_assert(sizeof(void *) == 4, "Hexagon DSP is ILP32");
_Static_assert(sizeof(oxn_remote_arg) == 8, "remote_arg is 8 bytes on the DSP");

#define SC_NOATTR(sc) ((sc) & 0x1fffffffu)
#define SC_METHOD(sc) (((sc) >> 24) & 0x1fu)
#define SC_OPEN       0x00020001u
#define SC_CLOSE      0x01000010u

EXPORT const char oxn_skel_handle_invoke_uri[] = OXN_MODULE_URI;

struct oxn_slot { uint32_t va, bytes; int32_t fd; };

#define OXN_DMA_RING_CAP 512u

static struct {
    uint32_t queue_epoch, queue_next, queue_slot;
    uint32_t queue_values[OXN_QUEUE_DEPTH]; /* protected by cmd_mu */
    int        started;
    struct oxn_res res;
    int        perop;       /* OXN_RES_PEROP: cached resources are held only inside an op */
    int        power_mode;
    void     * dma_mem;
    dma_queue * dq;
    struct oxn_hvx_pool pool;
    int        power_voted;
    struct oxn_slot slot[OXN_MAX_SLOTS];
    struct oxn_cmd  batch_cmds[OXN_FULL_PASS_MAX];
    qurt_mutex_t cmd_mu;    /* W9-2: serializes concurrent 2-deep FastRPC threads on VTCM/HMX/UDMA */
    int        mu_init;
    int        opened;
    int        vdraft_loaded;
    uint32_t   vdraft_crc;
} g;

/* error return that also reports the detail value in the response */
static int fail(struct oxn_rsp * r, int code, uint32_t detail) { r->v[OXN_V_DETAIL] = detail; return code; }

static int power_vote(int mode) {
    if (mode == OXN_PWR_NONE) return 0;
    HAP_power_request_t r;
    int err;

    memset(&r, 0, sizeof(r));
    r.type    = HAP_power_set_apptype;
    r.apptype = HAP_POWER_COMPUTE_CLIENT_CLASS;
    if ((err = HAP_power_set((void *) &g, &r)) != 0) return err;
    g.power_voted = 1;  /* from here on power_release() undoes whatever else gets voted */

    memset(&r, 0, sizeof(r));
    r.type                              = HAP_power_set_DCVS_v3;
    r.dcvs_v3.set_dcvs_enable           = TRUE;
    r.dcvs_v3.dcvs_enable               = FALSE;
    r.dcvs_v3.set_bus_params            = TRUE;
    r.dcvs_v3.set_core_params           = TRUE;
    if (mode == OXN_PWR_BURST) {
        r.dcvs_v3.bus_params.min_corner     = HAP_DCVS_VCORNER_MAX;
        r.dcvs_v3.bus_params.max_corner     = HAP_DCVS_VCORNER_MAX;
        r.dcvs_v3.bus_params.target_corner  = HAP_DCVS_VCORNER_MAX;
        r.dcvs_v3.core_params.min_corner    = HAP_DCVS_VCORNER_MAX;
        r.dcvs_v3.core_params.max_corner    = HAP_DCVS_VCORNER_MAX;
        r.dcvs_v3.core_params.target_corner = HAP_DCVS_VCORNER_MAX;
    } else {  /* HIGH: upstream HTP_POWER_MODE_HIGH_PERFORMANCE corners */
        r.dcvs_v3.bus_params.min_corner     = HAP_DCVS_VCORNER_TURBO;
        r.dcvs_v3.bus_params.max_corner     = HAP_DCVS_VCORNER_TURBO_PLUS;
        r.dcvs_v3.bus_params.target_corner  = HAP_DCVS_VCORNER_TURBO_PLUS;
        r.dcvs_v3.core_params.min_corner    = HAP_DCVS_VCORNER_TURBO;
        r.dcvs_v3.core_params.max_corner    = HAP_DCVS_VCORNER_TURBO_PLUS;
        r.dcvs_v3.core_params.target_corner = HAP_DCVS_VCORNER_TURBO_PLUS;
    }
    r.dcvs_v3.set_sleep_disable = TRUE;
    r.dcvs_v3.sleep_disable     = TRUE;
    if ((err = HAP_power_set((void *) &g, &r)) != 0) return err;

    memset(&r, 0, sizeof(r));
    r.type         = HAP_power_set_HVX;
    r.hvx.power_up = TRUE;
    if ((err = HAP_power_set((void *) &g, &r)) != 0) return err;

    memset(&r, 0, sizeof(r));
    r.type         = HAP_power_set_HMX;  /* v73: power only (HMX_v2 clock vote is v75+) */
    r.hmx.power_up = TRUE;
    if ((err = HAP_power_set((void *) &g, &r)) != 0) return err;

    return 0;
}

static void power_release(void) {
    if (!g.power_voted) return;
    HAP_power_request_t r;
    memset(&r, 0, sizeof(r));
    r.type                    = HAP_power_set_DCVS_v3;
    r.dcvs_v3.set_dcvs_enable = TRUE;
    r.dcvs_v3.dcvs_enable     = TRUE;
    r.dcvs_v3.set_sleep_disable = TRUE;
    r.dcvs_v3.sleep_disable     = FALSE;
    HAP_power_set((void *) &g, &r);
    memset(&r, 0, sizeof(r));
    r.type         = HAP_power_set_HMX;
    r.hmx.power_up = FALSE;
    HAP_power_set((void *) &g, &r);
    memset(&r, 0, sizeof(r));
    r.type         = HAP_power_set_HVX;
    r.hvx.power_up = FALSE;
    HAP_power_set((void *) &g, &r);
    g.power_voted = 0;
}

static void unmap_all(void) {
    for (int i = 0; i < OXN_MAX_SLOTS; i++) {
        if (g.slot[i].bytes) {
            HAP_munmap((void *) (uintptr_t) g.slot[i].va, (int) g.slot[i].bytes);
            memset(&g.slot[i], 0, sizeof(g.slot[i]));
        }
    }
}

static void session_stop(void) {
    oxn_hvx_pool_destroy(&g.pool);
    unmap_all();
    oxn_res_release(&g.res);  /* safe when nothing is held */
    power_release();
    if (g.dma_mem) { free(g.dma_mem); g.dma_mem = NULL; g.dq = NULL; }
    g.vdraft_loaded = 0;
    g.vdraft_crc = 0;
    g.started = 0;
}

static int op_start(const struct oxn_cmd * c, struct oxn_rsp * r) {
    if (g.started) return fail(r, OXN_E_ALREADY_STARTED, 0);
    int err = power_vote((int) c->a[0]);
    if (err) { power_release(); return fail(r, OXN_E_POWER, (uint32_t) err); }
    uint32_t detail = 0;
    int e = oxn_res_acquire(&g.res, c->a[1], &detail);
    if (e) { session_stop(); return fail(r, e, detail); }
    size_t dsz = dma_queue_sizeof(OXN_DMA_RING_CAP);
    g.dma_mem = memalign(128, dsz);
    if (!g.dma_mem) { session_stop(); return fail(r, OXN_E_DMA_ALLOC, 0); }
    g.dq = dma_queue_init(g.dma_mem, OXN_DMA_RING_CAP, NULL);
    oxn_hvx_pool_init(&g.pool, OXN_POOL_MAX_WORKERS);
    g.power_mode = (int) c->a[0];
    g.perop = 0;
    if (c->a[2] == OXN_RES_PEROP) { oxn_res_op_end(&g.res); g.perop = 1; }
    else if (c->a[2] != OXN_RES_HOLD) { session_stop(); return fail(r, OXN_E_MODE_ARGS, c->a[2]); }
    g.queue_epoch = 0;
    g.started = 1;
    r->v[0] = g.res.vtcm_bytes;
    r->v[1] = 1;  /* HMX lock probe inside oxn_res_acquire passed */
    { qurt_sysenv_max_hthreads_t mh; mh.max_hthreads = 0; qurt_sysenv_get_max_hw_threads(&mh); r->v[2] = mh.max_hthreads; }
    r->v[3] = OXN_PROTO_VER;
    r->v[4] = (uint32_t) g.res.v1;
    r->v[5] = (uint32_t) (uintptr_t) g.res.vtcm;
    r->v[6] = OXN_CAPS_ALL;
    r->v[7] = OXN_CAP2_ALL;
    return 0;
}

static int op_mmap(const struct oxn_cmd * c, struct oxn_rsp * r) {
    uint32_t fd = c->a[0], bytes = c->a[1], s = c->a[2];
    if (!g.started) return fail(r, OXN_E_NOT_STARTED, 0);
    if (s >= OXN_MAX_SLOTS || g.slot[s].bytes || !bytes || bytes > (1u << 30)) return fail(r, OXN_E_MMAP_ARGS, s);
    void * va = HAP_mmap(NULL, (int) bytes, HAP_PROT_READ | HAP_PROT_WRITE, 0, (int) fd, 0);
    if (va == (void *) -1 || va == NULL) return fail(r, OXN_E_MMAP_FAIL, fd);
    g.slot[s].va = (uint32_t) (uintptr_t) va; g.slot[s].bytes = bytes; g.slot[s].fd = (int32_t) fd;
    r->v[0] = g.slot[s].va;
    return 0;
}

static int op_munmap(const struct oxn_cmd * c, struct oxn_rsp * r) {
    uint32_t s = c->a[0];
    if (s >= OXN_MAX_SLOTS || !g.slot[s].bytes) return fail(r, OXN_E_MUNMAP_ARGS, s);
    int rc=HAP_munmap((void *) (uintptr_t) g.slot[s].va, (int) g.slot[s].bytes);
    if(rc) return fail(r,OXN_E_MUNMAP_FAIL,(uint32_t)rc);
    if (s == g.queue_slot) g.queue_slot = OXN_MAX_SLOTS; /* require a fresh epoch */
    memset(&g.slot[s], 0, sizeof(g.slot[s]));
    return 0;
}

static int exec_gemm_locked(const struct oxn_cmd * c, struct oxn_gemm_stats * st) {
    const uint16_t * x = (const uint16_t *) (uintptr_t) (g.slot[c->a[OXN_GEMM_X_SLOT]].va + c->a[OXN_GEMM_X_OFF]);
    const uint16_t * w = (const uint16_t *) (uintptr_t) (g.slot[c->a[OXN_GEMM_W_SLOT]].va + c->a[OXN_GEMM_W_OFF]);
    uint16_t * y       = (uint16_t *)       (uintptr_t) (g.slot[c->a[OXN_GEMM_Y_SLOT]].va + c->a[OXN_GEMM_Y_OFF]);
    const uint32_t T = c->a[OXN_GEMM_T], K = c->a[OXN_GEMM_K], O = c->a[OXN_GEMM_O];
    uint32_t cap = c->a[OXN_GEMM_VTCM_CAP];
    if (!cap || cap > g.res.vtcm_bytes) cap = g.res.vtcm_bytes;
    struct oxn_gemm_opts opt = { c->a[OXN_GEMM_FLAGS], c->a[OXN_GEMM_R], c->a[OXN_GEMM_C] };
    g.vdraft_loaded = 0; g.vdraft_crc = 0;
    return oxn_gemm_hmx3(g.res.vtcm, cap, g.dq, x, w, y, T, K, O, &opt, &g.pool, st);
}

static int exec_moe_ffn_locked(const struct oxn_cmd * c, struct oxn_gemm_stats * st) {
    const uint32_t E = c->a[10];
    const uint8_t *d_ptr  = (const uint8_t *)(uintptr_t)(g.slot[c->a[6]].va + c->a[7]);
    const uint32_t d_cap  = g.slot[c->a[6]].bytes - c->a[7];
    const uint8_t *x_base = (const uint8_t *)(uintptr_t)(g.slot[c->a[0]].va + c->a[1]);
    const uint32_t x_cap  = g.slot[c->a[0]].bytes - c->a[1];
    const uint8_t *w_base = (const uint8_t *)(uintptr_t)(g.slot[c->a[2]].va + c->a[3]);
    const uint32_t w_cap  = g.slot[c->a[2]].bytes - c->a[3];
    uint8_t       *y_base = (uint8_t *)(uintptr_t)(g.slot[c->a[4]].va + c->a[5]);
    const uint32_t y_cap  = g.slot[c->a[4]].bytes - c->a[5];

    struct oxn_moe_slot mslots[OXN_MAX_SLOTS];
    for (unsigned i = 0; i < OXN_MAX_SLOTS; i++) {
        mslots[i].va    = g.slot[i].bytes ? (const uint8_t *)(uintptr_t)g.slot[i].va : NULL;
        mslots[i].bytes = g.slot[i].bytes;
    }
    g.vdraft_loaded = 0; g.vdraft_crc = 0;
    return oxn_moe_ffn_run(g.res.vtcm, g.res.vtcm_bytes, g.dq, &g.pool,
                           x_base, x_cap, w_base, w_cap, mslots, OXN_MAX_SLOTS, y_base, y_cap,
                           d_ptr, d_cap, c->a[8], c->a[9], E, c->a[11], c->a[12], c->a[13], st);
}

static int exec_hc_chain_locked(const struct oxn_cmd * c, struct oxn_gemm_stats * st) {
    const uint16_t *x  = (const uint16_t *)(uintptr_t)(g.slot[c->a[OXN_HC_X_SLOT]].va  + c->a[OXN_HC_X_OFF]);
    const uint8_t  *wd = (const uint8_t  *)(uintptr_t)(g.slot[c->a[OXN_HC_WD_SLOT]].va + c->a[OXN_HC_WD_OFF]);
    const uint8_t  *wu = (const uint8_t  *)(uintptr_t)(g.slot[c->a[OXN_HC_WU_SLOT]].va + c->a[OXN_HC_WU_OFF]);
    uint16_t       *y  = (uint16_t       *)(uintptr_t)(g.slot[c->a[OXN_HC_Y_SLOT]].va  + c->a[OXN_HC_Y_OFF]);
    g.vdraft_loaded = 0; g.vdraft_crc = 0;
    return oxn_hc_chain_run(g.res.vtcm, g.res.vtcm_bytes, g.dq, &g.pool,
                            x, wd, wu, y,
                            c->a[OXN_HC_RTOT], c->a[OXN_HC_K], c->a[OXN_HC_M], c->a[OXN_HC_O],
                            c->a[OXN_HC_SCALE_BITS], c->a[OXN_HC_FLAGS], st);
}

static int exec_native_batch_locked(const struct oxn_cmd * c, struct oxn_gemm_stats * st) {
    uint32_t cap = c->a[11] ? c->a[11] : g.res.vtcm_bytes;
    if (cap > g.res.vtcm_bytes) cap = g.res.vtcm_bytes;
    if (!oxn_hvx_t0_lock(&g.pool)) return OXN_E_RES_NOT_HELD;
    g.vdraft_loaded = 0; g.vdraft_crc = 0;
    int rc = oxn_native_batch(g.res.vtcm, cap, g.dq,
                            (const uint16_t *)(uintptr_t)(g.slot[c->a[0]].va + c->a[1]),
                            (const uint8_t  *)(uintptr_t)(g.slot[c->a[2]].va + c->a[3]),
                            (uint16_t       *)(uintptr_t)(g.slot[c->a[4]].va + c->a[5]),
                            c->a[6], c->a[7], c->a[8], c->a[9], c->a[10], st);
    oxn_hvx_t0_unlock(&g.pool);
    return rc;
}

static int exec_gemm_w8a8_locked(const struct oxn_cmd * c, struct oxn_gemm_stats * st,
                                  struct oxn_w8a8_input *prev, uint32_t edge_bytes) {
    /* oxn_w8a8_check rejects overlapping X/Y in a slot. Also invalidate
     * across distinct mappings of the same backing fd. */
    const uint32_t xs = c->a[OXN_W8A8_X_SLOT], ys = c->a[OXN_W8A8_Y_SLOT];
    if (prev && xs != ys && g.slot[xs].fd == g.slot[ys].fd) {
        prev->x = NULL;
        prev = NULL;
    }
    const uint16_t *x = (const uint16_t *)(uintptr_t)(g.slot[c->a[OXN_W8A8_X_SLOT]].va + c->a[OXN_W8A8_X_OFF]);
    const uint8_t  *w = (const uint8_t  *)(uintptr_t)(g.slot[c->a[OXN_W8A8_W_SLOT]].va + c->a[OXN_W8A8_W_OFF]);
    uint16_t       *y = (uint16_t       *)(uintptr_t)(g.slot[c->a[OXN_W8A8_Y_SLOT]].va + c->a[OXN_W8A8_Y_OFF]);
    uint32_t cap = c->a[OXN_W8A8_VTCM_CAP];
    if (!cap || cap > g.res.vtcm_bytes) cap = g.res.vtcm_bytes;
    const uint8_t *lut = NULL;
    if (c->a[OXN_W8A8_FLAGS] & OXN_W8A8_F_RELU2T16)
        lut = (const uint8_t *)(uintptr_t)(g.slot[c->a[OXN_W8A8_W_SLOT]].va + c->a[OXN_W8A8_AUX_OFF]);
    if (edge_bytes) {
        /* Only the validated pair reaches here. Preserve the tail across
         * both plans, even if they select different row and column strips. */
        cap = (cap - edge_bytes) & ~2047u;
        uint16_t *edge = (uint16_t *)((uint8_t *)g.res.vtcm + cap);
        if (c->a[OXN_W8A8_FLAGS] & (OXN_W8A8_F_SWIGLU | OXN_W8A8_F_RELU2T16)) y = edge;
        else x = edge;
        prev = NULL;
    }
    g.vdraft_loaded = 0; g.vdraft_crc = 0;
    return oxn_gemm_w8a8_hmx(g.res.vtcm, cap, g.dq, &g.pool, x, w, y,
                             c->a[OXN_W8A8_T], c->a[OXN_W8A8_K], c->a[OXN_W8A8_O],
                             c->a[OXN_W8A8_K_BLK], c->a[OXN_W8A8_FLAGS],
                             c->a[OXN_W8A8_SHIFT_PLUS_1], edge_bytes != 0u, lut, prev, st);
}

static int exec_attn_locked(const struct oxn_cmd * c, struct oxn_gemm_stats * st) {
    const uint32_t flags = c->a[OXN_ATTN_FLAGS];
    const uint16_t * q = (const uint16_t *)(uintptr_t)(g.slot[c->a[OXN_ATTN_Q_SLOT]].va + c->a[OXN_ATTN_Q_OFF]);
    const uint16_t * gate = (flags & OXN_ATTN_F_GATED)
        ? (const uint16_t *)(uintptr_t)(g.slot[c->a[OXN_ATTN_Q_SLOT]].va + c->a[OXN_ATTN_GATE_OFF])
        : NULL;
    const uint16_t * k = (const uint16_t *)(uintptr_t)(g.slot[c->a[OXN_ATTN_KV_SLOT]].va + c->a[OXN_ATTN_K_OFF]);
    const uint16_t * v = (const uint16_t *)(uintptr_t)(g.slot[c->a[OXN_ATTN_KV_SLOT]].va + c->a[OXN_ATTN_V_OFF]);
    uint16_t       * o = (uint16_t       *)(uintptr_t)(g.slot[c->a[OXN_ATTN_O_SLOT]].va  + c->a[OXN_ATTN_O_OFF]);
    const uint32_t nq     = c->a[OXN_ATTN_NQ_NKV] & 0xffffu;
    const uint32_t nkv    = c->a[OXN_ATTN_NQ_NKV] >> 16;
    const uint32_t hq     = c->a[OXN_ATTN_HEADS_POS0] & 0xffu;
    const uint32_t hkv    = (c->a[OXN_ATTN_HEADS_POS0] >> 8) & 0xffu;
    const uint32_t q_pos0 = c->a[OXN_ATTN_HEADS_POS0] >> 16;
    g.vdraft_loaded = 0; g.vdraft_crc = 0;
    return oxn_attn_run(g.res.vtcm, g.res.vtcm_bytes, g.dq, &g.pool,
                        q, gate, k, v, o,
                        nq, nkv, hq, hkv, q_pos0,
                        c->a[OXN_ATTN_KV_STRIDE], c->a[OXN_ATTN_SCALE_BITS],
                        flags, c->a[OXN_ATTN_HEAD_DIM], st);
}

static int exec_dsa_locked(const struct oxn_cmd * c, struct oxn_gemm_stats * st) {
    const uint16_t * q    = (const uint16_t *)(uintptr_t)(g.slot[c->a[OXN_DSA_Q_SLOT]].va   + c->a[OXN_DSA_Q_OFF]);
    const uint16_t * k    = (const uint16_t *)(uintptr_t)(g.slot[c->a[OXN_DSA_KV_SLOT]].va  + c->a[OXN_DSA_K_OFF]);
    const uint16_t * v    = (const uint16_t *)(uintptr_t)(g.slot[c->a[OXN_DSA_KV_SLOT]].va  + c->a[OXN_DSA_V_OFF]);
    const uint16_t * idxk = (const uint16_t *)(uintptr_t)(g.slot[c->a[OXN_DSA_KV_SLOT]].va  + c->a[OXN_DSA_IDXK_OFF]);
    const uint16_t * idxq = (const uint16_t *)(uintptr_t)(g.slot[c->a[OXN_DSA_IDX_SLOT]].va + c->a[OXN_DSA_IDXQ_OFF]);
    const float    * proj = (const float    *)(uintptr_t)(g.slot[c->a[OXN_DSA_IDX_SLOT]].va + c->a[OXN_DSA_PROJ_OFF]);
    uint16_t       * o    = (uint16_t       *)(uintptr_t)(g.slot[c->a[OXN_DSA_O_SLOT]].va   + c->a[OXN_DSA_O_OFF]);
    const uint32_t nq     = c->a[OXN_DSA_NQ_NKV] & 0xffffu;
    const uint32_t nkv    = c->a[OXN_DSA_NQ_NKV] >> 16;
    const uint32_t q_pos0 = c->a[OXN_DSA_POS0_TOPK] & 0xffffu;
    const uint32_t top_k  = c->a[OXN_DSA_POS0_TOPK] >> 16;
    g.vdraft_loaded = 0; g.vdraft_crc = 0;
    return oxn_dsa_run(g.res.vtcm, g.res.vtcm_bytes, g.dq, &g.pool,
                       q, k, v, idxk, idxq, proj, o,
                       nq, nkv, q_pos0, top_k, c->a[OXN_DSA_FLAGS], st);
}

static int op_dsa(const struct oxn_cmd * c, struct oxn_rsp * r) {
    if (!g.started) return fail(r, OXN_E_NOT_STARTED, 0);
    if (!g.res.rctx || !g.res.vtcm || !g.dq) return fail(r, OXN_E_RES_NOT_HELD, 0);

    struct oxn_slot_view sv[OXN_MAX_SLOTS];
    for (int i = 0; i < OXN_MAX_SLOTS; i++) sv[i].bytes = g.slot[i].bytes;
    uint32_t detail = 0;
    int e = oxn_dsa_check(c->a, sv, g.res.vtcm_bytes, &detail);
    if (e) return fail(r, e, detail);

    uint64_t q0 = HAP_perf_get_qtimer_count();
    if (g.perop) {
        uint32_t d2 = 0;
        int pe = oxn_res_op_begin(&g.res, &d2);
        if (pe) return fail(r, pe, d2);
    }
    int le = HAP_compute_res_hmx_lock(g.res.rctx);
    if (le != 0) { if (g.perop) oxn_res_op_end(&g.res); return fail(r, OXN_E_HMX_LOCK, (uint32_t) le); }
    struct oxn_gemm_stats st;
    int rc = exec_dsa_locked(c, &st);
    HAP_compute_res_hmx_unlock(g.res.rctx);
    if (g.perop) oxn_res_op_end(&g.res);
    uint64_t q1 = HAP_perf_get_qtimer_count();
    if (rc) return fail(r, OXN_E_DSA_KERNEL, (uint32_t) rc);

    r->v[OXN_GV_PCYCLES]         = (uint32_t) st.pcycles;
    r->v[OXN_GV_PCYCLES_HI]      = (uint32_t) (st.pcycles >> 32);
    r->v[OXN_GV_WAIT_PCYCLES]    = (uint32_t) st.wait_pcycles;
    r->v[OXN_GV_WAIT_PCYCLES_HI] = (uint32_t) (st.wait_pcycles >> 32);
    r->v[OXN_GV_QTIMER_US]       = (uint32_t) HAP_perf_qtimer_count_to_us(q1 - q0);
    r->v[OXN_GV_STEPS]           = st.steps;
    r->v[OXN_GV_ROWBLK_TILES]    = st.rblk;
    r->v[OXN_GV_COLBLK_TILES]    = st.cblk;
    r->v[8]                      = st.vtcm_used;
    r->v[9]                      = (uint32_t) st.hmx_pcycles;
    r->v[10]                     = (uint32_t) (st.hmx_pcycles >> 32);
    r->v[OXN_V_DETAIL]           = (uint32_t) st.deq_pcycles;
    return 0;
}

static int op_vtcm_draft(const struct oxn_cmd * c, struct oxn_rsp * r, int * used_dma) {
    if (!g.started) return fail(r, OXN_E_NOT_STARTED, 0);
    if (g.perop || !g.res.rctx || !g.res.vtcm || !g.dq) {
        return fail(r, OXN_E_VDRAFT_KERNEL, (uint32_t) g.perop);
    }

    struct oxn_slot_view sv[OXN_MAX_SLOTS];
    for (int i = 0; i < OXN_MAX_SLOTS; i++) sv[i].bytes = g.slot[i].bytes;
    uint32_t detail = 0;
    const uint32_t action = c->a[OXN_VDRAFT_SUB];
    const int load = action == OXN_VDRAFT_LOAD;
    const int step = action == OXN_VDRAFT_STEP;
    if ((c->a[OXN_VDRAFT_FLAGS] & OXN_VDRAFT_F_INT4) || (!load && g.vdraft_loaded == VD2_ABI_VER)) {
        int err = oxn_vdraft_v2_check(c->a, sv, g.res.vtcm_bytes, &detail);
        if (err || (!load && g.vdraft_loaded != VD2_ABI_VER)) return fail(r, OXN_E_VDRAFT_ARGS, detail);
        const uint8_t *src = NULL;
        if (load || step) {
            src = (const uint8_t *)(uintptr_t)(g.slot[c->a[OXN_VDRAFT_SLOT]].va + c->a[OXN_VDRAFT_OFF]);
            *used_dma = 1;
        }
        if (load) g.vdraft_loaded = 0;
        uint64_t start = HAP_perf_get_qtimer_count();
        err = oxn_vdraft_v2(g.res.vtcm, g.dq, &g.pool, src, c->a, g.vdraft_crc, r->v);
        if (err) {
            if (err != OXN_E_VDRAFT_ARGS) g.vdraft_loaded = 0;
            return fail(r, err, action);
        }
        if (load) { g.vdraft_loaded = VD2_ABI_VER; g.vdraft_crc = r->v[0]; }
        r->v[9] = (uint32_t)HAP_perf_qtimer_count_to_us(HAP_perf_get_qtimer_count() - start);
        return 0;
    }
    int e = oxn_vdraft_check(c->a, sv, g.res.vtcm_bytes, &detail);
    if (e) return fail(r, e, detail);

    const uint32_t sub = c->a[OXN_VDRAFT_SUB];
    uint64_t q0 = HAP_perf_get_qtimer_count();
    int rc = 0;

    switch (sub) {
        case OXN_VDRAFT_LOAD: {
            const uint8_t * payload = (const uint8_t *)(uintptr_t)(g.slot[c->a[OXN_VDRAFT_SLOT]].va + c->a[OXN_VDRAFT_OFF]);
            const int check_crc = (c->a[OXN_VDRAFT_FLAGS] & OXN_VDRAFT_F_CHECK_CRC) != 0u;
            uint32_t crc = 0, pcycles = 0;
            g.vdraft_loaded = 0;
            g.vdraft_crc = 0;
            *used_dma = 1;
            rc = oxn_vdraft_load(g.res.vtcm, g.res.vtcm_bytes, g.dq,
                                 payload, c->a[OXN_VDRAFT_BYTES],
                                 c->a[OXN_VDRAFT_EXPECTED_CRC], check_crc,
                                 &crc, &pcycles);
            uint64_t q1 = HAP_perf_get_qtimer_count();
            if (rc) return fail(r, OXN_E_VDRAFT_KERNEL, rc == -4 ? crc : (uint32_t)rc);
            g.vdraft_loaded = 1;
            g.vdraft_crc = crc;
            r->v[0]  = crc;
            r->v[1]  = OXN_VDRAFT_PAYLOAD_BYTES;
            r->v[2]  = OXN_VDRAFT_VTCM_MIN_BYTES;
            r->v[8]  = 0u;
            r->v[9]  = (uint32_t) HAP_perf_qtimer_count_to_us(q1 - q0);
            r->v[10] = pcycles;
            r->v[11] = OXN_VDRAFT_MAGIC;
            return 0;
        }
        case OXN_VDRAFT_RESET_KV: {
            if (!g.vdraft_loaded) return fail(r, OXN_E_VDRAFT_KERNEL, 0u);
            uint32_t kv_pos = 0;
            rc = oxn_vdraft_reset_kv(g.res.vtcm, g.res.vtcm_bytes, g.vdraft_crc, &kv_pos);
            uint64_t q1 = HAP_perf_get_qtimer_count();
            if (rc) { g.vdraft_loaded = 0; g.vdraft_crc = 0; return fail(r, OXN_E_VDRAFT_KERNEL, (uint32_t)rc); }
            r->v[0]  = g.vdraft_crc;
            r->v[8]  = kv_pos;
            r->v[9]  = (uint32_t) HAP_perf_qtimer_count_to_us(q1 - q0);
            r->v[11] = OXN_VDRAFT_MAGIC;
            return 0;
        }
        case OXN_VDRAFT_REWIND_KV: {
            if (!g.vdraft_loaded) return fail(r, OXN_E_VDRAFT_KERNEL, 0u);
            uint32_t kv_pos = 0;
            rc = oxn_vdraft_rewind_kv(g.res.vtcm, g.res.vtcm_bytes, g.vdraft_crc,
                                      c->a[OXN_VDRAFT_NEW_POS], &kv_pos);
            uint64_t q1 = HAP_perf_get_qtimer_count();
            if (rc == -2) return fail(r, OXN_E_VDRAFT_ARGS, c->a[OXN_VDRAFT_NEW_POS]);
            if (rc) { g.vdraft_loaded = 0; g.vdraft_crc = 0; return fail(r, OXN_E_VDRAFT_KERNEL, (uint32_t)rc); }
            r->v[0]  = g.vdraft_crc;
            r->v[8]  = kv_pos;
            r->v[9]  = (uint32_t) HAP_perf_qtimer_count_to_us(q1 - q0);
            r->v[11] = OXN_VDRAFT_MAGIC;
            return 0;
        }
        case OXN_VDRAFT_CRC: {
            if (!g.vdraft_loaded) return fail(r, OXN_E_VDRAFT_KERNEL, 0u);
            uint32_t live = 0, kv_pos = 0, ok = 0;
            rc = oxn_vdraft_crc(g.res.vtcm, g.res.vtcm_bytes, g.vdraft_crc, &live, &kv_pos, &ok);
            uint64_t q1 = HAP_perf_get_qtimer_count();
            if (rc) return fail(r, OXN_E_VDRAFT_KERNEL, live);
            r->v[0]  = live;
            r->v[1]  = g.vdraft_crc;
            r->v[2]  = ok;
            r->v[8]  = kv_pos;
            r->v[9]  = (uint32_t) HAP_perf_qtimer_count_to_us(q1 - q0);
            r->v[11] = OXN_VDRAFT_MAGIC;
            return 0;
        }
        case OXN_VDRAFT_STEP: {
            if (!g.vdraft_loaded) return fail(r, OXN_E_VDRAFT_KERNEL, 0u);
            const uint16_t * target_h = (const uint16_t *)(uintptr_t)(g.slot[c->a[OXN_VDRAFT_SLOT]].va + c->a[OXN_VDRAFT_OFF]);
            uint32_t toks[4] = {0, 0, 0, 0};
            float logits[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            uint32_t kv_pos = 0, pcycles = 0;
            *used_dma = 1;
            rc = oxn_vdraft_step(g.res.vtcm, g.res.vtcm_bytes, g.dq, &g.pool,
                                 target_h, c->a[OXN_VDRAFT_STEPS], c->a[OXN_VDRAFT_SEED_TOK],
                                 g.vdraft_crc, toks, logits, &kv_pos, &pcycles);
            uint64_t q1 = HAP_perf_get_qtimer_count();
            if (rc == -4) return fail(r, OXN_E_VDRAFT_ARGS, c->a[OXN_VDRAFT_STEPS]);
            if (rc) {
                if (rc == -1) { g.vdraft_loaded = 0; g.vdraft_crc = 0; }
                return fail(r, OXN_E_VDRAFT_KERNEL, (uint32_t)rc);
            }
            for (uint32_t i = 0u; i < 4u; ++i) {
                uint32_t lb = 0u;
                memcpy(&lb, &logits[i], 4u);
                r->v[i]      = toks[i];
                r->v[4u + i] = lb;
            }
            r->v[8]  = kv_pos;
            r->v[9]  = (uint32_t) HAP_perf_qtimer_count_to_us(q1 - q0);
            r->v[10] = g.vdraft_crc;
            r->v[11] = OXN_VDRAFT_MAGIC;
            return 0;
        }
        default:
            return fail(r, OXN_E_VDRAFT_ARGS, sub);
    }
}

/* Draft state includes the KV rewind journal and the end sentinel. Only
 * the aligned suffix beyond the complete allocation can be borrowed. */
static uint32_t draft_reserved_bytes(void) {
    if (!g.vdraft_loaded) return 0;
    return g.vdraft_loaded == VD2_ABI_VER ? VD2_MIN : OXN_VDRAFT_VTCM_MIN_BYTES;
}

/* Standalone ordered combine for complete 2048-wide, top-eight layers.
 * DMA snapshots the route table before validating offsets. The kernel
 * only borrows the free suffix, including on failed submissions. */
static int op_moe_full_layer(const struct oxn_cmd *c, struct oxn_rsp *r) {
    if (!g.started) return fail(r, OXN_E_NOT_STARTED, 0);
    if (g.perop || !g.res.vtcm || !g.dq) return fail(r, OXN_E_RES_NOT_HELD, 0);
    const uint32_t *a = c->a;
    struct oxn_slot_view sv[OXN_MAX_SLOTS];
    for (int i = 0; i < OXN_MAX_SLOTS; ++i) sv[i].bytes = g.slot[i].bytes;
    if (!oxn_reduce_valid(a, sv) || g.slot[a[2]].fd == g.slot[a[0]].fd ||
        g.slot[a[2]].fd == g.slot[a[1]].fd) return fail(r, OXN_E_BATCH_ARGS, 0);
    uint32_t start = draft_reserved_bytes(), bytes = a[3]*128;
    if (start + bytes + 16384 > g.res.vtcm_bytes) return fail(r, OXN_E_GEMM_VTCM_CAP, start);
    struct oxn_routes *routes = (void *)(g.res.vtcm + start);
    uint16_t *pair = (void *)(routes + a[3]);
    float *acc = (void *)(pair + 4096);
    const uint8_t *y = (void *)(uintptr_t)g.slot[a[0]].va;
    uint8_t *out = (void *)(uintptr_t)g.slot[a[2]].va;
    if (!dma_queue_push(g.dq, dma_make_data(routes, (void *)(uintptr_t)g.slot[a[1]].va),
                        bytes, bytes, bytes, 1)) goto dma_error;
    dma_queue_pop(g.dq);
    for (unsigned t = 0; t < a[3]; t++) {
        for (unsigned j = 0; j < 8; j++) {
            uint32_t off = routes[t].pair[j] & ~1u;
            if ((off & 127) || off > sv[a[0]].bytes - (63*2048 + 128) ||
                !__builtin_isfinite(routes[t].weight[j])) return fail(r, OXN_E_BATCH_ARGS, t);
        }
    }
    for (unsigned t = 0; t < a[3]; t++) {
        int first = 1;
        for (unsigned j = 0; j < 8; j++) {
            float w = routes[t].weight[j];
            if (w == 0) continue;
            uint32_t pos = routes[t].pair[j];
            if (!dma_queue_push(g.dq, dma_make_data(pair, y + (pos & ~1u)), 128, 2048, 128, 64))
                goto dma_error;
            dma_queue_pop(g.dq);
            for (unsigned i = 0; i < 2048; i++) {
                uint32_t h = pair[2*i + (pos & 1)];
                if ((h & 0x7c00) == 0x7c00) return fail(r, OXN_E_GEMM_KERNEL, t);
                /* Exact half expansion, including subnormal significands. */
                uint32_t bits = ((h & 0x8000) << 16) | (((h & 0x7fff) + 0x1c000) << 13);
                float x;
                memcpy(&x, &bits, 4);
                if (!(h & 0x7c00)) x = (float)(h & 1023) * ((h & 0x8000) ? -0x1p-24f : 0x1p-24f);
                volatile float product = x * w;
                acc[i] = first ? product : acc[i] + product;
            }
            first = 0;
        }
        if (first) memset(acc, 0, 8192);
        if (!dma_queue_push(g.dq, dma_make_data(out + t*8192, acc), 8192, 8192, 8192, 1))
            goto dma_error;
        dma_queue_pop(g.dq);
    }
    r->v[0] = a[3];
    return 0;
dma_error:
    return fail(r, OXN_E_GEMM_KERNEL, OXN_GEMM_EDMA);
}

static int op_nemo_gdp(const struct oxn_cmd * c, struct oxn_rsp * r) {
    if (!g.started) return fail(r, OXN_E_NOT_STARTED, 0);
    if (!g.res.rctx || !g.res.vtcm || !g.dq) return fail(r, OXN_E_RES_NOT_HELD, 0);

    struct oxn_slot_view sv[OXN_MAX_SLOTS];
    for (int i = 0; i < OXN_MAX_SLOTS; i++) sv[i].bytes = g.slot[i].bytes;
    uint32_t detail = 0;
    int e = oxn_nemo_gdp_check(c->a, sv, g.res.vtcm_bytes, &detail);
    if (e) return fail(r, e, detail);

    const float * mixed_ddr =
        (const float *)(uintptr_t)(g.slot[c->a[OXN_GDP_MIXED_SLOT]].va + c->a[OXN_GDP_MIXED_OFF]);
    const float * alpha_ddr =
        (const float *)(uintptr_t)(g.slot[c->a[OXN_GDP_AB_SLOT]].va + c->a[OXN_GDP_ALPHA_OFF]);
    const float * beta_ddr =
        (const float *)(uintptr_t)(g.slot[c->a[OXN_GDP_AB_SLOT]].va + c->a[OXN_GDP_BETA_OFF]);
    const float * si_ddr =
        (const float *)(uintptr_t)(g.slot[c->a[OXN_GDP_STATE_IN_SLOT]].va + c->a[OXN_GDP_STATE_IN_OFF]);
    float * so_ddr =
        (float *)(uintptr_t)(g.slot[c->a[OXN_GDP_STATE_OUT_SLOT]].va + c->a[OXN_GDP_STATE_OUT_OFF]);
    float * out_ddr =
        (float *)(uintptr_t)(g.slot[c->a[OXN_GDP_OUT_SLOT]].va + c->a[OXN_GDP_OUT_OFF]);

    const uint32_t T     = c->a[OXN_GDP_T_H] & 0xffffu;
    const uint32_t H     = c->a[OXN_GDP_T_H] >> 16;
    const uint32_t DK    = c->a[OXN_GDP_DK_DV] & 0xffffu;
    const uint32_t DV    = c->a[OXN_GDP_DK_DV] >> 16;
    const uint32_t flags = c->a[OXN_GDP_FLAGS];

    uint64_t q0 = HAP_perf_get_qtimer_count();
    if (g.perop) {
        uint32_t d2 = 0;
        int pe = oxn_res_op_begin(&g.res, &d2);
        if (pe) return fail(r, pe, d2);
    }
    uint32_t reserved = draft_reserved_bytes();
    if (reserved && (reserved >= g.res.vtcm_bytes ||
        !oxn_nemo_gdp_pick_layout(T, H, DK, DV, g.res.vtcm_bytes - reserved, 0))) {
        /* A full-size state still needs exclusive use of the arena. */
        g.vdraft_loaded = 0;
        g.vdraft_crc = 0;
        reserved = 0;
    }
    struct oxn_nemo_gdp_stats st;
    int rc = oxn_nemo_gdp_run(g.res.vtcm + reserved, g.res.vtcm_bytes - reserved, g.dq, &g.pool,
                              mixed_ddr, alpha_ddr, beta_ddr, si_ddr, so_ddr, out_ddr,
                              T, H, DK, DV, flags, &st);
    if (g.perop) oxn_res_op_end(&g.res);
    uint64_t q1 = HAP_perf_get_qtimer_count();
    if (rc) return fail(r, OXN_E_NEMO_GDP_KERNEL, (uint32_t)rc);

    r->v[0]  = (uint32_t)st.pcycles;
    r->v[1]  = (uint32_t)(st.pcycles >> 32);
    r->v[2]  = (uint32_t)st.wait_pcycles;
    r->v[3]  = (uint32_t)(st.wait_pcycles >> 32);
    r->v[4]  = (uint32_t)HAP_perf_qtimer_count_to_us(q1 - q0);
    r->v[5]  = st.chunk_t;
    r->v[6]  = st.nchunks;
    r->v[7]  = st.nw;
    r->v[8]  = st.vtcm_used;
    r->v[9]  = (uint32_t)st.compute_pcycles;
    r->v[10] = (uint32_t)(st.compute_pcycles >> 32);
    r->v[11] = 0u;
    return 0;
}

static int op_attn(const struct oxn_cmd * c, struct oxn_rsp * r) {
    if (!g.started) return fail(r, OXN_E_NOT_STARTED, 0);
    if (!g.res.rctx || !g.res.vtcm || !g.dq) return fail(r, OXN_E_RES_NOT_HELD, 0);

    struct oxn_slot_view sv[OXN_MAX_SLOTS];
    for (int i = 0; i < OXN_MAX_SLOTS; i++) sv[i].bytes = g.slot[i].bytes;
    uint32_t detail = 0;
    int e = oxn_attn_check(c->a, sv, g.res.vtcm_bytes, &detail);
    if (e) return fail(r, e, detail);

    uint64_t q0 = HAP_perf_get_qtimer_count();
    if (g.perop) {
        uint32_t d2 = 0;
        int pe = oxn_res_op_begin(&g.res, &d2);
        if (pe) return fail(r, pe, d2);
    }
    int le = HAP_compute_res_hmx_lock(g.res.rctx);
    if (le != 0) { if (g.perop) oxn_res_op_end(&g.res); return fail(r, OXN_E_HMX_LOCK, (uint32_t) le); }
    struct oxn_gemm_stats st;
    int rc = exec_attn_locked(c, &st);
    HAP_compute_res_hmx_unlock(g.res.rctx);
    if (g.perop) oxn_res_op_end(&g.res);
    uint64_t q1 = HAP_perf_get_qtimer_count();
    if (rc) return fail(r, OXN_E_ATTN_KERNEL, (uint32_t) rc);

    r->v[OXN_GV_PCYCLES]         = (uint32_t) st.pcycles;
    r->v[OXN_GV_PCYCLES_HI]      = (uint32_t) (st.pcycles >> 32);
    r->v[OXN_GV_WAIT_PCYCLES]    = (uint32_t) st.wait_pcycles;
    r->v[OXN_GV_WAIT_PCYCLES_HI] = (uint32_t) (st.wait_pcycles >> 32);
    r->v[OXN_GV_QTIMER_US]       = (uint32_t) HAP_perf_qtimer_count_to_us(q1 - q0);
    r->v[OXN_GV_STEPS]           = st.steps;
    r->v[OXN_GV_ROWBLK_TILES]    = st.rblk;
    r->v[OXN_GV_COLBLK_TILES]    = st.cblk;
    r->v[8]                      = st.vtcm_used;
    r->v[9]                      = (uint32_t) st.hmx_pcycles;
    r->v[10]                     = (uint32_t) (st.hmx_pcycles >> 32);
    r->v[OXN_V_DETAIL]           = (uint32_t) st.deq_pcycles;
    return 0;
}

static int op_gemm_w8a8(const struct oxn_cmd * c, struct oxn_rsp * r) {
    if (!g.started) return fail(r, OXN_E_NOT_STARTED, 0);
    if (!g.res.rctx || !g.res.vtcm || !g.dq) return fail(r, OXN_E_RES_NOT_HELD, 0);

    struct oxn_slot_view sv[OXN_MAX_SLOTS];
    for (int i = 0; i < OXN_MAX_SLOTS; i++) sv[i].bytes = g.slot[i].bytes;
    uint32_t detail = 0;
    int e = oxn_w8a8_check(c->a, sv, g.res.vtcm_bytes, &detail);
    if (e) return fail(r, e, detail);

    uint64_t q0 = HAP_perf_get_qtimer_count();
    if (g.perop) {
        uint32_t d2 = 0;
        int pe = oxn_res_op_begin(&g.res, &d2);
        if (pe) return fail(r, pe, d2);
    }
    int le = HAP_compute_res_hmx_lock(g.res.rctx);
    if (le != 0) { if (g.perop) oxn_res_op_end(&g.res); return fail(r, OXN_E_HMX_LOCK, (uint32_t) le); }
    struct oxn_gemm_stats st;
    int rc = exec_gemm_w8a8_locked(c, &st, NULL, 0u);
    HAP_compute_res_hmx_unlock(g.res.rctx);
    if (g.perop) oxn_res_op_end(&g.res);
    uint64_t q1 = HAP_perf_get_qtimer_count();
    if (rc) return fail(r, OXN_E_GEMM_KERNEL, (uint32_t) rc);

    r->v[OXN_GV_PCYCLES]         = (uint32_t) st.pcycles;
    r->v[OXN_GV_PCYCLES_HI]      = (uint32_t) (st.pcycles >> 32);
    r->v[OXN_GV_WAIT_PCYCLES]    = (uint32_t) st.wait_pcycles;
    r->v[OXN_GV_WAIT_PCYCLES_HI] = (uint32_t) (st.wait_pcycles >> 32);
    r->v[OXN_GV_QTIMER_US]       = (uint32_t) HAP_perf_qtimer_count_to_us(q1 - q0);
    r->v[OXN_GV_STEPS]           = st.steps;
    r->v[OXN_GV_ROWBLK_TILES]    = st.rblk;
    r->v[OXN_GV_COLBLK_TILES]    = st.cblk;
    r->v[8]                      = st.vtcm_used;
    r->v[9]                      = (uint32_t) st.hmx_pcycles;
    r->v[10]                     = (uint32_t) (st.hmx_pcycles >> 32);
    r->v[OXN_V_DETAIL]           = (uint32_t) st.deq_pcycles;
    return 0;
}

static __attribute__((noinline)) int check_fitq2(const struct oxn_cmd *c, struct oxn_rsp *r) {
    const uint32_t *a = c->a;
    uint32_t m = a[3], k = a[4], n = a[5], code = a[6], mode = a[7];
    if (!g.started || !g.res.rctx || !g.dq || !g.res.vtcm || g.res.vtcm_bytes < FITQ_MIN_VTCM)
        return fail(r, OXN_E_RES_NOT_HELD, 0);
    int moe = c->op == OXN_OP_FITQ2_MOE;
    unsigned need[3];
    int bf = c->op == OXN_OP_BF16_GEMM;
    if (bf) {
        if (!m || m > 2048 || !k || k > 8192 || !n || n > 8192 || ((m | k | n) & 31) ||
            k * n > (32u << 20) || (code & 127) || code > (64u << 20) - n * k * 2 || mode > 3)
            return fail(r, OXN_E_MODE_ARGS, 3);
        need[0] = m * k * 4;
        need[1] = code + n * k * 2;
        need[2] = m * n * 4;
    } else if (moe) {
        if (!m || m > 32 || !k || k > 2048 || (k & 127) || !n || n > 512 || (n & 127) ||
            (code & 3) || code >= (64u << 20) || mode > 15)
            return fail(r, OXN_E_MODE_ARGS, 3);
        need[0] = 256;
        need[1] = code + 1;
        need[2] = 1;
    } else {
        /* Bounds also keep twice the centred raw result within signed 32 bits. */
        if (!m || (m & 63) || m > 2048 || !k || (k & 127) || k > 8192 || !n || (n & 31) || n > 8192 ||
            !((code >= 3 && code <= 8) || code == 12 || code == 16) || mode > 3 || ((mode & 1) && (n & 127)))
            return fail(r, OXN_E_MODE_ARGS, 3);
        need[0] = m * k + m * k / 32 + ((mode & 1) ? m * k / 32 + 4 + 4 * n + n / 8 : 0);
        need[1] = k * n * code / 16;
        need[2] = m * n * 4;
    }
    for (unsigned i = 8; i < OXN_NARGS; ++i)
        if (a[i]) return fail(r, OXN_E_MODE_ARGS, i);
    for (unsigned i = 0; i < 3; ++i) {
        if (a[i] >= OXN_MAX_SLOTS || need[i] > g.slot[a[i]].bytes || !g.slot[a[i]].va)
            return fail(r, OXN_E_MODE_ARGS, i);
        for (unsigned j = 0; j < i; ++j)
            if (g.slot[a[i]].fd == g.slot[a[j]].fd) return fail(r, OXN_E_MODE_ARGS, i);
    }
    return 0;
}

/* Both callers already own the HMX lock. The MoE kernel snapshots and
 * checks its variable-length descriptors before accessing any payload. */
static __attribute__((noinline)) int exec_fitq2_locked(const struct oxn_cmd *c, uint32_t *stats) {
    const uint32_t *a = c->a;
    unsigned code = a[6];
    int rc;
    g.vdraft_loaded = 0;
    g.vdraft_crc = 0;
    if (c->op == OXN_OP_BF16_GEMM) {
        rc = oxn_bf16_run(g.res.vtcm, g.res.vtcm_bytes, g.dq, &g.pool,
                          (const uint16_t *)(uintptr_t)g.slot[a[0]].va,
                          (const uint16_t *)(uintptr_t)g.slot[a[1]].va + code / 2,
                          (uint8_t *)(uintptr_t)g.slot[a[2]].va, a, stats);
    } else if (c->op == OXN_OP_FITQ2_MOE) {
        rc = oxn_moe_fitq_run(
            g.res.vtcm, g.res.vtcm_bytes, g.dq, &g.pool, (const uint8_t *)(uintptr_t)g.slot[a[0]].va,
            (const uint8_t *)(uintptr_t)g.slot[a[1]].va + code, (uint8_t *)(uintptr_t)g.slot[a[2]].va, a, stats,
            g.slot[a[0]].bytes, g.slot[a[1]].bytes - code, g.slot[a[2]].bytes);
    } else {
        rc = oxn_fitq_run(g.res.vtcm, g.res.vtcm_bytes, g.dq, &g.pool,
                          (const uint8_t *)(uintptr_t)g.slot[a[0]].va,
                          (const uint8_t *)(uintptr_t)g.slot[a[1]].va, (uint8_t *)(uintptr_t)g.slot[a[2]].va,
                          a, stats, 0, 0, 0, 0);
    }
    return rc;
}

static int op_nemo_mxfp4_moe(const struct oxn_cmd *, struct oxn_rsp *);

static int op_batch(const struct oxn_cmd * c, struct oxn_rsp * r) {
    if (!g.started) return fail(r, OXN_E_NOT_STARTED, 0);
    if (!g.res.rctx || !g.res.vtcm || !g.dq) return fail(r, OXN_E_RES_NOT_HELD, 0);

    struct oxn_slot_view sv[OXN_MAX_SLOTS];
    for (int i = 0; i < OXN_MAX_SLOTS; i++) sv[i].bytes = g.slot[i].bytes;
    uint32_t detail = 0;
    int rc = oxn_batch_check(c->a, sv, &detail);
    if (rc) return fail(r, rc, detail);

    const uint32_t n_cmds = c->a[OXN_BATCH_COUNT];
    const uint8_t * cmd_ddr = (const uint8_t *)(uintptr_t)(g.slot[c->a[OXN_BATCH_CMD_SLOT]].va + c->a[OXN_BATCH_CMD_OFF]);
    const uint32_t dma_bytes = ((n_cmds * (uint32_t)sizeof(struct oxn_cmd)) + 127u) & ~127u;

    uint64_t q0 = HAP_perf_get_qtimer_count();
    if (g.perop) {
        rc = oxn_res_op_begin(&g.res, &detail);
        if (rc) return fail(r, rc, detail);
    }

    /* Never destroy resident weights just to inspect an unvalidated list.
     * Kernels that actually reuse the bank invalidate it at execution. */
    const uint32_t resident = draft_reserved_bytes();
    if (resident > g.res.vtcm_bytes || dma_bytes > g.res.vtcm_bytes - resident) {
        if (g.perop) oxn_res_op_end(&g.res);
        return fail(r, OXN_E_BATCH_ARGS, dma_bytes);
    }
    uint8_t * cmd_vtcm = g.res.vtcm + resident;
    if (!dma_queue_push(g.dq, dma_make_data(cmd_vtcm, cmd_ddr), dma_bytes, dma_bytes, dma_bytes, 1)) {
        if (g.perop) oxn_res_op_end(&g.res);
        return fail(r, OXN_E_GEMM_KERNEL, (uint32_t)OXN_GEMM_EDMA);
    }
    dma_queue_pop(g.dq);
    memcpy(g.batch_cmds, cmd_vtcm, (size_t)n_cmds * sizeof(struct oxn_cmd));

    /* Pre-validate every sub-op BEFORE acquiring HMX/HVX or executing op 0. */
    /* Nano kernels manage their own HVX pool and HMX lock. Keep these
     * command lists separate from the locked GEMM executor. */
    const int nano = g.batch_cmds[0].op == OXN_OP_NEMO_GDP ||
                     g.batch_cmds[0].op == OXN_OP_NEMO_MXFP4_MOE;
    int has_native_batch = 0;
    for (uint32_t i = 0; i < n_cmds; i++) {
        const struct oxn_cmd * sub = &g.batch_cmds[i];
        if (sub->ver != OXN_PROTO_VER) {
            if (g.perop) oxn_res_op_end(&g.res);
            r->v[6] = i;
            return fail(r, OXN_E_PROTO_VER, sub->ver);
        }
        uint32_t sub_detail = 0;
        int chk = 0;
        if (nano != (sub->op == OXN_OP_NEMO_GDP || sub->op == OXN_OP_NEMO_MXFP4_MOE) ||
            (nano && (c->a[OXN_BATCH_FLAGS] & ~OXN_BATCH_F_FULL_PASS))) {
            if (g.perop) oxn_res_op_end(&g.res);
            r->v[6] = i;
            return fail(r, OXN_E_BATCH_ARGS, sub->op);
        }
        switch (sub->op) {
            case OXN_OP_BF16_GEMM:
            case OXN_OP_FITQ2_GEMM:
            case OXN_OP_FITQ2_MOE: {
                struct oxn_rsp probe = {0};
                if (c->a[OXN_BATCH_FLAGS] || check_fitq2(sub, &probe) ||
                    g.slot[sub->a[2]].fd == g.slot[c->a[OXN_BATCH_CMD_SLOT]].fd) {
                    chk = OXN_E_BATCH_ARGS;
                    sub_detail = probe.v[OXN_V_DETAIL];
                }
                break;
            }
            case OXN_OP_NEMO_GDP:
                chk = oxn_nemo_gdp_check(sub->a, sv, g.res.vtcm_bytes, &sub_detail);
                if (!chk && g.slot[sub->a[OXN_GDP_STATE_OUT_SLOT]].fd == g.slot[c->a[OXN_BATCH_CMD_SLOT]].fd)
                    chk = OXN_E_BATCH_ARGS;
                break;
            case OXN_OP_NEMO_MXFP4_MOE:
                chk = oxn_nemo_mxfp4_check(sub->a, sv, g.res.vtcm_bytes, &sub_detail);
                break;
            case OXN_OP_ECHO:         chk = c->a[OXN_BATCH_FLAGS] ? OXN_E_BATCH_ARGS : 0; break;
            case OXN_OP_GEMM:         chk = oxn_gemm_check(sub->a, sv, g.res.vtcm_bytes, &sub_detail); break;
            case OXN_OP_NATIVE_BATCH: has_native_batch = 1; chk = oxn_native_batch_check(sub->a, sv, g.res.vtcm_bytes, &sub_detail); break;
            case OXN_OP_MOE_FFN:      chk = oxn_moe_ffn_check(sub->a, sv, g.res.vtcm_bytes, &sub_detail); break;
            case OXN_OP_HC_CHAIN:     chk = oxn_hc_chain_check(sub->a, sv, g.res.vtcm_bytes, &sub_detail); break;
            case OXN_OP_RMS_QUANT:
                chk = oxn_rms_check(sub->a, sv, c->a[OXN_BATCH_FLAGS]);
                if (!chk) {
                    for (unsigned j = 0; j < 4; j += 2) {
                        unsigned slot = sub->a[j];
                        if (!g.slot[slot].va || g.slot[slot].va > UINT32_MAX - sv[slot].bytes ||
                            g.slot[slot].fd == g.slot[c->a[OXN_BATCH_CMD_SLOT]].fd)
                            chk = OXN_E_BATCH_ARGS;
                    }
                }
                if ((uintptr_t)g.res.vtcm & 2047u) chk = OXN_E_BATCH_ARGS;
                break;
            case OXN_OP_GEMM_W8A8:    chk = oxn_w8a8_check(sub->a, sv, g.res.vtcm_bytes, &sub_detail); break;
            case OXN_OP_ATTN:         chk = oxn_attn_check(sub->a, sv, g.res.vtcm_bytes, &sub_detail); break;
            case OXN_OP_DSA:          chk = oxn_dsa_check(sub->a, sv, g.res.vtcm_bytes, &sub_detail); break;
            default:                  chk = OXN_E_BATCH_ARGS; sub_detail = sub->op; break;
        }
        if (!chk && (nano || c->a[OXN_BATCH_FLAGS])) {
            /* A replay must not rewrite its own command store. */
            const uint32_t y = sub->op == OXN_OP_NEMO_GDP ? sub->a[OXN_GDP_OUT_SLOT] :
                               sub->op == OXN_OP_NEMO_MXFP4_MOE ? sub->a[OXN_NEMO_MOE_Y_SLOT] :
                               sub->op == OXN_OP_DSA ? sub->a[OXN_DSA_O_SLOT] :
                               sub->op == OXN_OP_ATTN ? sub->a[OXN_ATTN_O_SLOT] :
                               sub->op == OXN_OP_HC_CHAIN ? sub->a[OXN_HC_Y_SLOT] : sub->a[4];
            if (y >= OXN_MAX_SLOTS || g.slot[y].fd == g.slot[c->a[OXN_BATCH_CMD_SLOT]].fd) {
                chk = OXN_E_BATCH_ARGS;
                sub_detail = y;
            }
        }
        if (chk) {
            if (g.perop) oxn_res_op_end(&g.res);
            r->v[6] = i;
            return fail(r, chk, sub_detail);
        }
    }

    uint32_t edge_bytes = 0;
    if (c->a[OXN_BATCH_FLAGS] & (OXN_BATCH_F_VTCM_FFN | OXN_BATCH_F_MULTI_FFN)) {
        /* Reserve one common tail. Each synchronous W8A8 call drains
         * its DMA queue before the next producer can overwrite it. */
        for (uint32_t i = 0; i < n_cmds; i += 2) {
            uint32_t bytes = oxn_ffn_edge_bytes(g.batch_cmds + i, g.res.vtcm_bytes);
            if (!bytes) {
                if (g.perop) oxn_res_op_end(&g.res);
                r->v[6] = i;
                return fail(r, OXN_E_BATCH_ARGS, i / 2);
            }
            if (bytes > edge_bytes) edge_bytes = bytes;
        }
    }

    int le = nano ? 0 : HAP_compute_res_hmx_lock(g.res.rctx);
    if (le != 0) {
        if (g.perop) oxn_res_op_end(&g.res);
        return fail(r, OXN_E_HMX_LOCK, (uint32_t) le);
    }

    /* Acquire HVX worker pool and Thread-0 HVX ONCE for the entire batch!
     * When all hardware HVX units are owned by pool workers (dedicated non-HVX T0 mode),
     * oxn_hvx_t0_lock returns 0 unless OXN_OP_NATIVE_BATCH requires direct T0 HVX. */
    int batch_pool = (!nano && !has_native_batch && oxn_hvx_pool_enter(&g.pool) > 0u) ? 1 : 0;
    int batch_t0   = nano ? 0 : oxn_hvx_t0_lock(&g.pool);

    if (nano && g.perop) oxn_res_op_end(&g.res);
    uint64_t tot_pc = 0, tot_wait = 0, tot_hmx = 0, tot_deq = 0;
    uint32_t tot_steps = 0, max_vtcm = 0, last_rblk = 0;
    uint32_t fail_idx = 0;
    int run_rc = 0;

    struct oxn_w8a8_input prev = {0};
    for (uint32_t i = 0; i < n_cmds; i++) {
        const struct oxn_cmd * sub = &g.batch_cmds[i];
        if (sub->op != OXN_OP_GEMM_W8A8) prev.x = NULL;
        struct oxn_gemm_stats st;
        memset(&st, 0, sizeof(st));
        switch (sub->op) {
            case OXN_OP_BF16_GEMM:
            case OXN_OP_FITQ2_GEMM:
            case OXN_OP_FITQ2_MOE: {
                uint32_t stats[12] = {0};
                run_rc = exec_fitq2_locked(sub, stats);
                st.steps = 1;
                st.pcycles = stats[1];
                st.rblk = sub->a[3];
                st.vtcm_used = sub->op == OXN_OP_BF16_GEMM ||
                               (sub->op == OXN_OP_FITQ2_MOE && (sub->a[7] & 1))
                                   ? g.res.vtcm_bytes : stats[6];
                break;
            }
            case OXN_OP_NEMO_GDP:
            case OXN_OP_NEMO_MXFP4_MOE: {
                struct oxn_rsp one = {0};
                const int gdp = sub->op == OXN_OP_NEMO_GDP;
                int err = gdp ? op_nemo_gdp(sub, &one) : op_nemo_mxfp4_moe(sub, &one);
                // The batch has passed validation and may already have written outputs.
                if (err) {
                    run_rc = err;
                    break;
                }
                st.pcycles = one.v[0] | ((uint64_t)one.v[1] << 32);
                st.wait_pcycles = one.v[2] | ((uint64_t)one.v[3] << 32);
                st.steps = one.v[gdp ? 6 : 5];
                st.rblk = one.v[gdp ? 5 : 6];
                st.vtcm_used = one.v[8];
                if (!gdp) {
                    st.hmx_pcycles = one.v[9] | ((uint64_t)one.v[10] << 32);
                    st.deq_pcycles = one.v[11];
                }
                break;
            }
            case OXN_OP_ECHO:         st.steps = 1; st.rblk = sub->a[0]; break;
            case OXN_OP_GEMM:         run_rc = exec_gemm_locked(sub, &st); break;
            case OXN_OP_NATIVE_BATCH: run_rc = exec_native_batch_locked(sub, &st); break;
            case OXN_OP_MOE_FFN:      run_rc = exec_moe_ffn_locked(sub, &st); break;
            case OXN_OP_HC_CHAIN:     run_rc = exec_hc_chain_locked(sub, &st); break;
            case OXN_OP_RMS_QUANT: {
                const uint32_t *a = sub->a;
                g.vdraft_loaded = 0; g.vdraft_crc = 0;
                uint8_t *base = g.res.vtcm;
                uint8_t *edge = base + ((g.res.vtcm_bytes - edge_bytes) & ~2047u);
                run_rc = batch_pool ? oxn_rms_quant(&g.pool, g.dq, base, edge,
                    (const uint8_t *)(uintptr_t)(g.slot[a[0]].va + a[1]),
                    (const uint8_t *)(uintptr_t)(g.slot[a[2]].va + a[3]), a[6], a[7], a[8]) : OXN_GEMM_EDIM;
                st.steps = 1;
                st.vtcm_used = a[8] ? 2*a[6]*a[7] : 4*a[7];
                break;
            }
            case OXN_OP_GEMM_W8A8:    run_rc = exec_gemm_w8a8_locked(sub, &st, &prev, edge_bytes); break;
            case OXN_OP_ATTN:         run_rc = exec_attn_locked(sub, &st); break;
            case OXN_OP_DSA:          run_rc = exec_dsa_locked(sub, &st); break;
            default:                  run_rc = OXN_GEMM_EDIM; break;
        }
        if (run_rc) {
            fail_idx = i;
            break;
        }
        tot_pc    += st.pcycles;
        tot_wait  += st.wait_pcycles;
        tot_hmx   += st.hmx_pcycles;
        tot_deq   += st.deq_pcycles;
        tot_steps = st.steps > UINT32_MAX - tot_steps ? UINT32_MAX : tot_steps + st.steps;
        last_rblk  = st.rblk;
        st.vtcm_used += edge_bytes;
        if (st.vtcm_used > max_vtcm) max_vtcm = st.vtcm_used;
    }

    if (batch_t0) oxn_hvx_t0_unlock(&g.pool);
    if (batch_pool) oxn_hvx_pool_leave(&g.pool);
    if (!nano) HAP_compute_res_hmx_unlock(g.res.rctx);
    if (!nano && g.perop) oxn_res_op_end(&g.res);
    uint64_t q1 = HAP_perf_get_qtimer_count();

    if (run_rc) {
        r->v[6] = fail_idx;
        return fail(r, OXN_E_GEMM_KERNEL, (uint32_t) run_rc);
    }

    r->v[OXN_GV_PCYCLES]         = (uint32_t) tot_pc;
    r->v[OXN_GV_PCYCLES_HI]      = (uint32_t) (tot_pc >> 32);
    r->v[OXN_GV_WAIT_PCYCLES]    = (uint32_t) tot_wait;
    r->v[OXN_GV_WAIT_PCYCLES_HI] = (uint32_t) (tot_wait >> 32);
    r->v[OXN_GV_QTIMER_US]       = (uint32_t) HAP_perf_qtimer_count_to_us(q1 - q0);
    r->v[OXN_GV_STEPS]           = tot_steps;
    r->v[OXN_GV_ROWBLK_TILES]    = n_cmds;
    r->v[OXN_GV_COLBLK_TILES]    = last_rblk;
    r->v[8]                      = max_vtcm;
    r->v[9]                      = (uint32_t) tot_hmx;
    r->v[10]                     = (uint32_t) (tot_hmx >> 32);
    r->v[OXN_V_DETAIL]           = tot_deq > UINT32_MAX ? UINT32_MAX : (uint32_t)tot_deq;
    return 0;
}

static int op_gemm(const struct oxn_cmd * c, struct oxn_rsp * r) {
    if (!g.started) return fail(r, OXN_E_NOT_STARTED, 0);
    if (!g.res.rctx || !g.res.vtcm || !g.dq) return fail(r, OXN_E_RES_NOT_HELD, 0);

    struct oxn_slot_view sv[OXN_MAX_SLOTS];
    for (int i = 0; i < OXN_MAX_SLOTS; i++) sv[i].bytes = g.slot[i].bytes;
    uint32_t detail = 0;
    int e = oxn_gemm_check(c->a, sv, g.res.vtcm_bytes, &detail);
    if (e) return fail(r, e, detail);

    /* the check above has proven every slot and bound, so the pointers are direct */
    const uint16_t * x = (const uint16_t *) (uintptr_t) (g.slot[c->a[OXN_GEMM_X_SLOT]].va + c->a[OXN_GEMM_X_OFF]);
    const uint16_t * w = (const uint16_t *) (uintptr_t) (g.slot[c->a[OXN_GEMM_W_SLOT]].va + c->a[OXN_GEMM_W_OFF]);
    uint16_t * y       = (uint16_t *)       (uintptr_t) (g.slot[c->a[OXN_GEMM_Y_SLOT]].va + c->a[OXN_GEMM_Y_OFF]);
    const uint32_t T = c->a[OXN_GEMM_T], K = c->a[OXN_GEMM_K], O = c->a[OXN_GEMM_O];
    uint32_t cap = c->a[OXN_GEMM_VTCM_CAP];
    if (!cap || cap > g.res.vtcm_bytes) cap = g.res.vtcm_bytes;

    struct oxn_gemm_opts opt = { c->a[OXN_GEMM_FLAGS], c->a[OXN_GEMM_R], c->a[OXN_GEMM_C] };

    uint64_t q0 = HAP_perf_get_qtimer_count();
    if (g.perop) {
        uint32_t d2 = 0;
        int pe = oxn_res_op_begin(&g.res, &d2);
        if (pe) return fail(r, pe, d2);
    }
    int le = HAP_compute_res_hmx_lock(g.res.rctx);
    if (le != 0) { if (g.perop) oxn_res_op_end(&g.res); return fail(r, OXN_E_HMX_LOCK, (uint32_t) le); }
    struct oxn_gemm_stats st;
    g.vdraft_loaded = 0; g.vdraft_crc = 0;
    int rc = oxn_gemm_hmx3(g.res.vtcm, cap, g.dq, x, w, y, T, K, O, &opt, &g.pool, &st);
    HAP_compute_res_hmx_unlock(g.res.rctx);
    if (g.perop) oxn_res_op_end(&g.res);
    uint64_t q1 = HAP_perf_get_qtimer_count();
    if (rc) return fail(r, OXN_E_GEMM_KERNEL, (uint32_t) rc);

    r->v[OXN_GV_PCYCLES]         = (uint32_t) st.pcycles;
    r->v[OXN_GV_PCYCLES_HI]      = (uint32_t) (st.pcycles >> 32);
    r->v[OXN_GV_WAIT_PCYCLES]    = (uint32_t) st.wait_pcycles;
    r->v[OXN_GV_WAIT_PCYCLES_HI] = (uint32_t) (st.wait_pcycles >> 32);
    r->v[OXN_GV_QTIMER_US]       = (uint32_t) HAP_perf_qtimer_count_to_us(q1 - q0);
    r->v[OXN_GV_STEPS]           = st.steps;
    r->v[OXN_GV_ROWBLK_TILES]    = st.rblk;
    r->v[OXN_GV_COLBLK_TILES]    = st.cblk;
    r->v[8]                      = st.vtcm_used;
    r->v[9]                      = (uint32_t) st.hmx_pcycles;
    r->v[10]                     = (uint32_t) (st.hmx_pcycles >> 32);
    r->v[OXN_V_DETAIL]           = (uint32_t) st.deq_pcycles;  /* on success: W8 expansion cycles (0 for fp16) */
    return 0;
}

static int op_nemo_mxfp4_moe(const struct oxn_cmd *c, struct oxn_rsp *r) {
    if (!g.started) return fail(r, OXN_E_NOT_STARTED, 0);
    if (!g.res.rctx || !g.res.vtcm || !g.dq) return fail(r, OXN_E_RES_NOT_HELD, 0);
    struct oxn_slot_view sv[OXN_MAX_SLOTS];
    for (unsigned i = 0; i < OXN_MAX_SLOTS; i++) sv[i].bytes = g.slot[i].bytes;
    uint32_t detail = 0;
    int rc = oxn_nemo_mxfp4_check(c->a, sv, g.res.vtcm_bytes, &detail);
    if (rc) return fail(r, rc, detail);

    struct oxn_moe_slot mslots[OXN_MAX_SLOTS];
    for (unsigned i = 0; i < OXN_MAX_SLOTS; i++) {
        mslots[i].va = g.slot[i].bytes ? (const uint8_t *)(uintptr_t)g.slot[i].va : NULL;
        mslots[i].bytes = g.slot[i].bytes;
    }
    const uint8_t *x_base = (const uint8_t *)(uintptr_t)(g.slot[c->a[OXN_NEMO_MOE_X_SLOT]].va + c->a[OXN_NEMO_MOE_X_OFF]);
    uint8_t       *y_base = (uint8_t *)(uintptr_t)(g.slot[c->a[OXN_NEMO_MOE_Y_SLOT]].va + c->a[OXN_NEMO_MOE_Y_OFF]);
    const struct oxn_nemo_mxfp4_desc  *descs  = (const struct oxn_nemo_mxfp4_desc *)(uintptr_t)(g.slot[c->a[OXN_NEMO_MOE_D_SLOT]].va + c->a[OXN_NEMO_MOE_D_OFF]);
    const struct oxn_nemo_mxfp4_route *routes = (const struct oxn_nemo_mxfp4_route *)(uintptr_t)(g.slot[c->a[OXN_NEMO_MOE_R_SLOT]].va + c->a[OXN_NEMO_MOE_R_OFF]);
    const uint32_t n_x = c->a[OXN_NEMO_MOE_N_XY] & 0xffffu;
    const uint32_t n_y = c->a[OXN_NEMO_MOE_N_XY] >> 16;

    uint64_t q0 = HAP_perf_get_qtimer_count();
    if (g.perop) {
        rc = oxn_res_op_begin(&g.res, &detail);
        if (rc) return fail(r, rc, detail);
    }
    rc = HAP_compute_res_hmx_lock(g.res.rctx);
    if (rc) {
        if (g.perop) oxn_res_op_end(&g.res);
        return fail(r, OXN_E_HMX_LOCK, (uint32_t)rc);
    }
    g.vdraft_loaded = 0; g.vdraft_crc = 0;
    struct oxn_gemm_stats st;
    rc = oxn_nemo_mxfp4_run(g.res.vtcm, g.res.vtcm_bytes, g.dq, &g.pool,
                            mslots, OXN_MAX_SLOTS,
                            x_base, n_x, y_base, n_y,
                            descs, c->a[OXN_NEMO_MOE_E],
                            routes, c->a[OXN_NEMO_MOE_TOTAL_R],
                            c->a[OXN_NEMO_MOE_X_SLOT], c->a[OXN_NEMO_MOE_X_OFF],
                            c->a[OXN_NEMO_MOE_Y_SLOT], c->a[OXN_NEMO_MOE_Y_OFF],
                            c->a[OXN_NEMO_MOE_K], c->a[OXN_NEMO_MOE_FF],
                            c->a[OXN_NEMO_MOE_FLAGS], &st);
    HAP_compute_res_hmx_unlock(g.res.rctx);
    if (g.perop) oxn_res_op_end(&g.res);
    if (rc) return fail(r, OXN_E_NEMO_MOE_KERNEL, (uint32_t)rc);

    uint64_t us = HAP_perf_qtimer_count_to_us(HAP_perf_get_qtimer_count() - q0);
    r->v[0]  = (uint32_t)st.pcycles;
    r->v[1]  = (uint32_t)(st.pcycles >> 32);
    r->v[2]  = (uint32_t)st.wait_pcycles;
    r->v[3]  = (uint32_t)(st.wait_pcycles >> 32);
    r->v[4]  = (uint32_t)us;
    r->v[5]  = st.steps;
    r->v[6]  = st.rblk;
    r->v[7]  = st.cblk;
    r->v[8]  = st.vtcm_used;
    r->v[9]  = (uint32_t)st.hmx_pcycles;
    r->v[10] = (uint32_t)(st.hmx_pcycles >> 32);
    r->v[11] = (uint32_t)st.deq_pcycles;
    return 0;
}

static int op_moe_ffn(const struct oxn_cmd *c, struct oxn_rsp *r) {
    if (!g.started) return fail(r, OXN_E_NOT_STARTED, 0);
    if (!g.res.rctx || !g.res.vtcm || !g.dq) return fail(r, OXN_E_RES_NOT_HELD, 0);
    struct oxn_slot_view sv[OXN_MAX_SLOTS];
    for (unsigned i = 0; i < OXN_MAX_SLOTS; i++) sv[i].bytes = g.slot[i].bytes;
    uint32_t detail = 0;
    int rc = oxn_moe_ffn_check(c->a, sv, g.res.vtcm_bytes, &detail);
    if (rc) return fail(r, rc, detail);

    const uint32_t E = c->a[10];
    const uint8_t *d_ptr = (const uint8_t *)(uintptr_t)(g.slot[c->a[6]].va + c->a[7]);
    const uint32_t d_cap = g.slot[c->a[6]].bytes - c->a[7];

    const uint8_t *x_base = (const uint8_t *)(uintptr_t)(g.slot[c->a[0]].va + c->a[1]);
    const uint32_t x_cap  = g.slot[c->a[0]].bytes - c->a[1];
    const uint8_t *w_base = (const uint8_t *)(uintptr_t)(g.slot[c->a[2]].va + c->a[3]);
    const uint32_t w_cap  = g.slot[c->a[2]].bytes - c->a[3];
    uint8_t       *y_base = (uint8_t *)(uintptr_t)(g.slot[c->a[4]].va + c->a[5]);
    const uint32_t y_cap  = g.slot[c->a[4]].bytes - c->a[5];

    struct oxn_moe_slot mslots[OXN_MAX_SLOTS];
    for (unsigned i = 0; i < OXN_MAX_SLOTS; i++) {
        mslots[i].va = g.slot[i].bytes ? (const uint8_t *)(uintptr_t)g.slot[i].va : NULL;
        mslots[i].bytes = g.slot[i].bytes;
    }
    uint64_t q0 = HAP_perf_get_qtimer_count();
    if (g.perop) {
        rc = oxn_res_op_begin(&g.res, &detail);
        if (rc) return fail(r, rc, detail);
    }
    rc = HAP_compute_res_hmx_lock(g.res.rctx);
    if (rc) {
        if (g.perop) oxn_res_op_end(&g.res);
        return fail(r, OXN_E_HMX_LOCK, (uint32_t)rc);
    }
    g.vdraft_loaded = 0; g.vdraft_crc = 0;
    struct oxn_gemm_stats st;
    g.vdraft_loaded = 0; g.vdraft_crc = 0;
    rc = oxn_moe_ffn_run(g.res.vtcm, g.res.vtcm_bytes, g.dq, &g.pool,
                         x_base, x_cap, w_base, w_cap, mslots, OXN_MAX_SLOTS, y_base, y_cap,
                         d_ptr, d_cap, c->a[8], c->a[9], E, c->a[11], c->a[12], c->a[13], &st);
    HAP_compute_res_hmx_unlock(g.res.rctx);
    if (g.perop) oxn_res_op_end(&g.res);
    if (rc) return fail(r, OXN_E_GEMM_KERNEL, (uint32_t)rc);

    uint64_t us = HAP_perf_qtimer_count_to_us(HAP_perf_get_qtimer_count() - q0);
    r->v[0]  = (uint32_t)st.pcycles;
    r->v[1]  = (uint32_t)(st.pcycles >> 32);
    r->v[2]  = (uint32_t)st.wait_pcycles;
    r->v[3]  = (uint32_t)(st.wait_pcycles >> 32);
    r->v[4]  = (uint32_t)us;
    r->v[5]  = st.steps;
    r->v[6]  = st.rblk;
    r->v[7]  = st.cblk;
    r->v[8]  = st.vtcm_used;
    r->v[9]  = (uint32_t)st.hmx_pcycles;
    r->v[10] = (uint32_t)(st.hmx_pcycles >> 32);
    r->v[11] = (uint32_t)st.deq_pcycles;
    return 0;
}

static int op_hc_chain(const struct oxn_cmd *c, struct oxn_rsp *r) {
    if (!g.started) return fail(r, OXN_E_NOT_STARTED, 0);
    if (!g.res.rctx || !g.res.vtcm || !g.dq) return fail(r, OXN_E_RES_NOT_HELD, 0);
    struct oxn_slot_view sv[OXN_MAX_SLOTS];
    for (unsigned i = 0; i < OXN_MAX_SLOTS; i++) sv[i].bytes = g.slot[i].bytes;
    uint32_t detail = 0;
    int rc = oxn_hc_chain_check(c->a, sv, g.res.vtcm_bytes, &detail);
    if (rc) return fail(r, rc, detail);

    const uint16_t *x  = (const uint16_t *)(uintptr_t)(g.slot[c->a[OXN_HC_X_SLOT]].va  + c->a[OXN_HC_X_OFF]);
    const uint8_t  *wd = (const uint8_t  *)(uintptr_t)(g.slot[c->a[OXN_HC_WD_SLOT]].va + c->a[OXN_HC_WD_OFF]);
    const uint8_t  *wu = (const uint8_t  *)(uintptr_t)(g.slot[c->a[OXN_HC_WU_SLOT]].va + c->a[OXN_HC_WU_OFF]);
    uint16_t       *y  = (uint16_t       *)(uintptr_t)(g.slot[c->a[OXN_HC_Y_SLOT]].va  + c->a[OXN_HC_Y_OFF]);

    uint64_t q0 = HAP_perf_get_qtimer_count();
    if (g.perop) {
        rc = oxn_res_op_begin(&g.res, &detail);
        if (rc) return fail(r, rc, detail);
    }
    rc = HAP_compute_res_hmx_lock(g.res.rctx);
    if (rc) {
        if (g.perop) oxn_res_op_end(&g.res);
        return fail(r, OXN_E_HMX_LOCK, (uint32_t)rc);
    }
    g.vdraft_loaded = 0; g.vdraft_crc = 0;
    struct oxn_gemm_stats st;
    g.vdraft_loaded = 0; g.vdraft_crc = 0;
    rc = oxn_hc_chain_run(g.res.vtcm, g.res.vtcm_bytes, g.dq, &g.pool,
                          x, wd, wu, y,
                          c->a[OXN_HC_RTOT], c->a[OXN_HC_K], c->a[OXN_HC_M], c->a[OXN_HC_O],
                          c->a[OXN_HC_SCALE_BITS], c->a[OXN_HC_FLAGS], &st);
    HAP_compute_res_hmx_unlock(g.res.rctx);
    if (g.perop) oxn_res_op_end(&g.res);
    if (rc) return fail(r, OXN_E_GEMM_KERNEL, (uint32_t)rc);

    uint64_t us = HAP_perf_qtimer_count_to_us(HAP_perf_get_qtimer_count() - q0);
    r->v[0]  = (uint32_t)st.pcycles;
    r->v[1]  = (uint32_t)(st.pcycles >> 32);
    r->v[2]  = (uint32_t)st.wait_pcycles;
    r->v[3]  = (uint32_t)(st.wait_pcycles >> 32);
    r->v[4]  = (uint32_t)us;
    r->v[5]  = st.steps;
    r->v[6]  = st.rblk;
    r->v[7]  = st.cblk;
    r->v[8]  = st.vtcm_used;
    r->v[9]  = (uint32_t)st.hmx_pcycles;
    r->v[10] = (uint32_t)(st.hmx_pcycles >> 32);
    r->v[11] = (uint32_t)st.deq_pcycles;
    return 0;
}

static int op_native_batch(const struct oxn_cmd*c,struct oxn_rsp*r){
 if(!g.started)return fail(r,OXN_E_NOT_STARTED,0);
 if(!g.res.rctx||!g.res.vtcm||!g.dq)return fail(r,OXN_E_RES_NOT_HELD,0);
 struct oxn_slot_view sv[OXN_MAX_SLOTS];
 for(unsigned i=0;i<OXN_MAX_SLOTS;i++)sv[i].bytes=g.slot[i].bytes;
 uint32_t detail=0;int rc=oxn_native_batch_check(c->a,sv,g.res.vtcm_bytes,&detail);
 if(rc)return fail(r,rc,detail);
 uint64_t q0=HAP_perf_get_qtimer_count();
 if(g.perop){rc=oxn_res_op_begin(&g.res,&detail);if(rc)return fail(r,rc,detail);}
 rc=HAP_compute_res_hmx_lock(g.res.rctx);
 if(rc){if(g.perop)oxn_res_op_end(&g.res);return fail(r,OXN_E_HMX_LOCK,(uint32_t)rc);}
 struct oxn_gemm_stats st;
 rc=exec_native_batch_locked(c,&st);
 HAP_compute_res_hmx_unlock(g.res.rctx);if(g.perop)oxn_res_op_end(&g.res);
 if(rc)return fail(r,OXN_E_GEMM_KERNEL,(uint32_t)rc);
 uint64_t us=HAP_perf_qtimer_count_to_us(HAP_perf_get_qtimer_count()-q0);
 r->v[0]=(uint32_t)st.pcycles;r->v[1]=(uint32_t)(st.pcycles>>32);
 r->v[2]=(uint32_t)st.wait_pcycles;r->v[3]=(uint32_t)(st.wait_pcycles>>32);
 r->v[4]=(uint32_t)us;r->v[5]=st.steps;r->v[6]=st.rblk;r->v[7]=st.cblk;
 r->v[8]=st.vtcm_used;r->v[9]=(uint32_t)st.hmx_pcycles;r->v[10]=(uint32_t)(st.hmx_pcycles>>32);
 r->v[11]=(uint32_t)st.deq_pcycles;return 0;
}

/* K1 owns its worker queues and joins every worker before releasing resources.
 * The response counts padded weight bytes, not a read-only copy proxy. */
static int op_k1(const struct oxn_cmd *c, struct oxn_rsp *r) {
    if (!g.started) return fail(r, OXN_E_NOT_STARTED, 0);
    if (!g.res.rctx || !g.res.vtcm || !g.dq) return fail(r, OXN_E_RES_NOT_HELD, 0);
    struct oxn_slot_view sv[OXN_MAX_SLOTS];
    struct oxn_k1_view slots[OXN_MAX_SLOTS];
    for (unsigned i=0;i<OXN_MAX_SLOTS;i++) {
        sv[i].bytes=g.slot[i].bytes;
        slots[i].bytes=g.slot[i].bytes;
        slots[i].ptr=(uint8_t *)(uintptr_t)g.slot[i].va;
    }
    struct oxn_k1_plan plan; uint32_t detail=0;
    int e=oxn_k1_check(c->a,sv,g.res.vtcm_bytes,&plan,&detail);
    if(e) return fail(r,OXN_E_K1_ARGS,(uint32_t)e);
    uint64_t q0=HAP_perf_get_qtimer_count();
    if(g.perop) {
        e=oxn_res_op_begin(&g.res,&detail);
        if(e) return fail(r,e,detail);
    }
    struct oxn_k1_stats st;
    g.vdraft_loaded = 0; g.vdraft_crc = 0;
    int rc=oxn_k1_run(g.res.vtcm,g.res.vtcm_bytes,g.dq,slots,c->a,&st);
    if(g.perop) oxn_res_op_end(&g.res);
    uint64_t q1=HAP_perf_get_qtimer_count();
    if(rc) return fail(r,OXN_E_K1_KERNEL,(uint32_t)rc);
    r->v[0]=(uint32_t)st.weight_bytes; r->v[1]=(uint32_t)(st.weight_bytes>>32);
    r->v[2]=(uint32_t)st.wait_cycles; r->v[3]=(uint32_t)(st.wait_cycles>>32);
    r->v[4]=(uint32_t)st.compute_cycles; r->v[5]=(uint32_t)(st.compute_cycles>>32);
    r->v[6]=(uint32_t)HAP_perf_qtimer_count_to_us(q1-q0);
    r->v[7]=st.threads; r->v[8]=st.jobs;
    return 0;
}

/* DMATEST (no HMX): a[0] src slot, a[1] src off, a[2] dst slot, a[3] dst off, a[4] bytes,
 * a[5] chunk. Errors carry the index of the first bad a[] entry as detail. */
static int op_dmatest(const struct oxn_cmd * c, struct oxn_rsp * r) {
    const uint32_t * a = c->a;
    if (!g.started) return fail(r, OXN_E_NOT_STARTED, 0);
    if (!g.res.rctx || !g.res.vtcm || !g.dq) return fail(r, OXN_E_RES_NOT_HELD, 0);

    if (a[0] >= OXN_MAX_SLOTS || !g.slot[a[0]].bytes) return fail(r, OXN_E_DMATEST_ARGS, 0);
    if (a[2] >= OXN_MAX_SLOTS || !g.slot[a[2]].bytes) return fail(r, OXN_E_DMATEST_ARGS, 2);
    if (a[4] == 0 || (a[4] & 127u)) return fail(r, OXN_E_DMATEST_ARGS, 4);
    if (a[5] == 0 || (a[5] & 127u) || a[5] > g.res.vtcm_bytes) return fail(r, OXN_E_DMATEST_ARGS, 5);
    if (a[1] & 127u) return fail(r, OXN_E_DMATEST_ARGS, 1);
    if (a[3] & 127u) return fail(r, OXN_E_DMATEST_ARGS, 3);
    if ((uint64_t) a[1] + a[4] > g.slot[a[0]].bytes) return fail(r, OXN_E_DMATEST_ARGS, 1);
    if ((uint64_t) a[3] + a[4] > g.slot[a[2]].bytes) return fail(r, OXN_E_DMATEST_ARGS, 3);
    if (a[0] == a[2] &&
        (uint64_t) a[1] < (uint64_t) a[3] + a[4] && (uint64_t) a[3] < (uint64_t) a[1] + a[4]) {
        return fail(r, OXN_E_DMATEST_ARGS, 3);
    }

    const uint8_t * src = (const uint8_t *) (uintptr_t) (g.slot[a[0]].va + a[1]);
    uint8_t       * dst = (uint8_t *)       (uintptr_t) (g.slot[a[2]].va + a[3]);
    uint64_t q0 = HAP_perf_get_qtimer_count();
    struct oxn_dmatest_out o;
    if (g.perop) {
        uint32_t d2 = 0;
        int pe = oxn_res_op_begin(&g.res, &d2);
        if (pe) return fail(r, pe, d2);
    }
    g.vdraft_loaded = 0; g.vdraft_crc = 0;
    int rc = oxn_dmatest(g.res.vtcm, g.res.vtcm_bytes, g.dq, src, dst, a[4], a[5], &o);
    if (g.perop) oxn_res_op_end(&g.res);
    uint64_t q1 = HAP_perf_get_qtimer_count();
    if (rc) return fail(r, OXN_E_DMATEST_FAIL, (uint32_t) rc);

    r->v[0] = o.sum_vtcm;
    r->v[1] = o.chunks;
    r->v[2] = (uint32_t) o.pcycles_in;
    r->v[3] = (uint32_t) (o.pcycles_in >> 32);
    r->v[4] = (uint32_t) o.pcycles_out;
    r->v[5] = (uint32_t) (o.pcycles_out >> 32);
    r->v[6] = (uint32_t) HAP_perf_qtimer_count_to_us(q1 - q0);
    return 0;
}

/* Power query: not part of the tracked sources. A private build may provide it from
 * npu/oxn/local/ (git-ignored); the tracked skel answers "not available". */
#ifdef OXN_LOCAL_PWRINFO
#include "../local/oxn_pwrinfo.inc"
#else
static int op_pwrinfo(struct oxn_rsp * r) { r->v[7] = 0; return 0; }
#endif

#include "oxn_probes.h"

static __attribute__((noinline)) int op_fitq2(const struct oxn_cmd *c, struct oxn_rsp *r) {
    int chk = check_fitq2(c, r);
    if (chk) return chk;
    uint32_t detail = 0;
    int rc = g.perop ? oxn_res_op_begin(&g.res, &detail) : 0;
    if (rc) return fail(r, rc, detail);
    rc = HAP_compute_res_hmx_lock(g.res.rctx);
    if (rc) {
        if (g.perop) oxn_res_op_end(&g.res);
        return fail(r, OXN_E_HMX_LOCK, (uint32_t)rc);
    }
    rc = exec_fitq2_locked(c, r->v);
    HAP_compute_res_hmx_unlock(g.res.rctx);
    if (g.perop) oxn_res_op_end(&g.res);
    return rc ? fail(r, OXN_E_GEMM_KERNEL, rc) : 0;
}

void oxn_hvx_w8a8_cert_worker(void *, uint32_t, uint32_t);

/* K32 bounds the raw unsigned dot by 32*255*128, even at the signed
 * extremes. Each record carries the exact -128*column_sum correction. */
static __attribute__((noinline)) int op_cert_int(const struct oxn_cmd *c, struct oxn_rsp *r) {
    uint32_t x = c->a[0], y = c->a[1], n = c->a[2];
    if (!g.started || g.perop || !g.res.rctx || !g.dq || !g.res.vtcm || g.res.vtcm_bytes < 18432)
        return fail(r, OXN_E_RES_NOT_HELD, 0);
    if (!n || n > 64 || x >= OXN_MAX_SLOTS || y >= OXN_MAX_SLOTS ||
        g.slot[x].bytes < n*3200 || g.slot[y].bytes < n*8192 || g.slot[x].fd == g.slot[y].fd)
        return fail(r, OXN_E_MODE_ARGS, n);
    uint8_t *v = g.res.vtcm;
    const uint8_t *in = (const uint8_t *)(uintptr_t)g.slot[x].va;
    uint8_t *out = (uint8_t *)(uintptr_t)g.slot[y].va;
    int rc = HAP_compute_res_hmx_lock(g.res.rctx);
    if (rc) return fail(r, OXN_E_HMX_LOCK, rc);
    if (!oxn_hvx_pool_enter(&g.pool)) {
        HAP_compute_res_hmx_unlock(g.res.rctx);
        return fail(r, OXN_E_RES_NOT_HELD, 1);
    }
    g.vdraft_loaded = 0;
    g.vdraft_crc = 0;
    for (uint32_t i = 0; i < n; i++) {
        if (probe_copy(v, in + 3200*i, 3200)) {
            rc = fail(r, OXN_E_DMATEST_FAIL, i);
            break;
        }
        oxn_hmx_w8a8_dot_block_3pass(v+4096, v+6144, v+8192, v, (int8_t *)(v+2048),
            (int32_t *)(v+3072), (uint32_t *)(v+3328), 1, 1, 1);
        oxn_hvx_pool_submit(&g.pool, oxn_hvx_w8a8_cert_worker, v);
        oxn_hvx_pool_wait(&g.pool);
        if (probe_copy(out + 8192*i, v+10240, 8192)) {
            rc = fail(r, OXN_E_DMATEST_FAIL, i);
            break;
        }
    }
    oxn_hvx_pool_leave(&g.pool);
    HAP_compute_res_hmx_unlock(g.res.rctx);
    return rc;
}

/* Fixed-work, register/VTCM-only INT8 throughput probe. The pool owns HVX. */
enum { ROOF_GROUPS = 32768, ROOF_VECTORS = 3 << 20 };

static __attribute__((noinline)) void roof_worker(void *ctx, uint32_t tid, uint32_t nw) {
    (void)nw;
    HVX_Vector *sink = ctx;
    HVX_Vector x = Q6_V_vsplat_R(0x01010101 + tid);
    HVX_Vector a[8];
    for (int i = 0; i < 8; ++i) a[i] = Q6_V_vsplat_R(i);
    for (int j = 0; j < ROOF_VECTORS / 8; ++j) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            asm("" : "+v"(a[i]));
            a[i] = Q6_Vw_vrmpyacc_VwVbVb(a[i], x, x);
        }
    }
    for (int i = 0; i < 8; ++i) sink[8 * tid + i] = a[i];
}

#ifdef OXN_JIT_LAB
#include "oxn_jit_lab.h"
#endif

int oxn_vae_band(uint8_t *, struct oxn_hvx_pool *, dma_queue *, uint8_t *, uint8_t *, uint8_t *, unsigned, unsigned);
void oxn_vae_conv(uint8_t *, struct oxn_hvx_pool *, uint32_t *, dma_queue *, uint8_t *);

static __attribute__((noinline)) int op_roof(const struct oxn_cmd *c, struct oxn_rsp *r) {
    uint32_t mode = c->a[0];
    if (!mode || mode > 6) return fail(r, OXN_E_MODE_ARGS, mode);
    if (!g.started || g.perop || !g.res.rctx || !g.res.vtcm || g.res.vtcm_bytes < (mode >= 4 ? 8u << 20 : 131072u))
        return fail(r, OXN_E_RES_NOT_HELD, 0);
    uint8_t *buf[3];
    if (mode==6) {
        uint32_t bytes[3];
        if (((uintptr_t)g.res.vtcm & 2047u) || !g.dq || !oxn_vae_layout(c->a[4],c->a[5],bytes)) return fail(r,OXN_E_MODE_ARGS,mode);
        for (unsigned i=0;i<3;++i) {
            unsigned slot=c->a[i+1];
            if (slot>=OXN_MAX_SLOTS || g.slot[slot].bytes<bytes[i] ||
                !g.slot[slot].va || g.slot[slot].va>UINT32_MAX-bytes[i]) return fail(r,OXN_E_MODE_ARGS,i);
            for (unsigned j=0;j<i;++j) if (g.slot[slot].fd==g.slot[c->a[j+1]].fd) return fail(r,OXN_E_MODE_ARGS,i);
            buf[i]=(uint8_t *)(uintptr_t)g.slot[slot].va;
        }
    }
    uint8_t *io = NULL;
    if (mode == 5) {
        uint32_t slot = c->a[1];
        if (!g.dq || slot >= OXN_MAX_SLOTS || g.slot[slot].bytes != (384u << 20) ||
            !g.slot[slot].va || g.slot[slot].va > UINT32_MAX - (384u << 20))
            return fail(r, OXN_E_MODE_ARGS, slot);
        io = (uint8_t *)(uintptr_t)g.slot[slot].va;
    }
    int le = HAP_compute_res_hmx_lock(g.res.rctx);
    if (le) return fail(r, OXN_E_HMX_LOCK, le);
    uint8_t *a = g.res.vtcm, *w = a + 65536;
    g.vdraft_loaded = 0; g.vdraft_crc = 0;
    if (mode==6) {
        uint64_t start=HAP_perf_get_qtimer_count();
        int rc=oxn_vae_band(a,&g.pool,g.dq,buf[0],buf[1],buf[2],c->a[4],c->a[5]);
        r->v[0]=HAP_perf_qtimer_count_to_us(HAP_perf_get_qtimer_count()-start);
        HAP_compute_res_hmx_unlock(g.res.rctx);
        return rc ? fail(r,OXN_E_DMATEST_FAIL,mode) : 0;
    }
    if (mode >= 4) {
        oxn_vae_conv(a, &g.pool, r->v, g.dq, io);
        HAP_compute_res_hmx_unlock(g.res.rctx);
        return 0;
    }
    memset(a, 1, 98304);
    memset(a + 98304, 0, 256);
    asm volatile("syncht" ::: "memory");
    uint32_t nw = (mode & 2) ? oxn_hvx_pool_enter(&g.pool) : 0;
    uint64_t start = HAP_perf_get_qtimer_count();
    if (nw) oxn_hvx_pool_submit(&g.pool, roof_worker, a + 102400);
    if (mode & 1) {
        asm volatile("mxclracc" ::: "memory");
        for (int i = 0; i < ROOF_GROUPS; ++i)
            asm volatile("{ activation.ub = mxmem(%0, %2):deep\n weight.b = mxmem(%1, %3) }"
                         :: "r"(a), "r"(w), "r"(65535), "r"(32767) : "memory");
        asm volatile("bias = mxmem2(%0)\n mxmem(%1, %2):after.ub = acc\n syncht"
                     :: "r"(a + 98304), "r"(a + 100352), "r"(0) : "memory");
    }
    if (nw) oxn_hvx_pool_wait(&g.pool);
    uint64_t end = HAP_perf_get_qtimer_count();
    if (nw) oxn_hvx_pool_leave(&g.pool);
    HAP_compute_res_hmx_unlock(g.res.rctx);
    r->v[0] = HAP_perf_qtimer_count_to_us(end - start);
    r->v[1] = nw;
    r->v[2] = (mode & 1) ? ROOF_GROUPS * 32 : 0;
    r->v[3] = nw ? ROOF_VECTORS : 0;
    return 0;
}

/* HMX clock vote in the form upstream ggml-hexagon uses on newer DSPs (htp/main.c, MIT): power on
 * plus an explicit clock request at the highest corner. The result of the vote is data (v[0]),
 * not an op failure: a DSP that has no separate HMX clock refuses it. a[0] = 0 goes back to the
 * plain HMX power-on vote that START uses. */
static int op_hmxclk(const struct oxn_cmd * c, struct oxn_rsp * r) {
    if (!g.started) return fail(r, OXN_E_NOT_STARTED, 0);
    HAP_power_request_t rq;
    memset(&rq, 0, sizeof(rq));
    if (c->a[0] == 0) {
        rq.type         = HAP_power_set_HMX;
        rq.hmx.power_up = TRUE;
    } else {
        rq.type                 = HAP_power_set_HMX_v2;
        rq.hmx_v2.set_power     = TRUE;
        rq.hmx_v2.power_up      = TRUE;
        rq.hmx_v2.set_clock     = TRUE;
        rq.hmx_v2.target_corner = HAP_DCVS_EXP_VCORNER_MAX;
        rq.hmx_v2.min_corner    = HAP_DCVS_EXP_VCORNER_MAX;
        rq.hmx_v2.max_corner    = HAP_DCVS_EXP_VCORNER_MAX;
        rq.hmx_v2.perf_mode     = HAP_CLK_PERF_HIGH;
    }
    r->v[0] = (uint32_t) HAP_power_set((void *) &g, &rq);
    r->v[1] = 1;
    return 0;
}

/* re-vote the power mode inside a started session */
static int op_power(const struct oxn_cmd * c, struct oxn_rsp * r) {
    if (!g.started) return fail(r, OXN_E_NOT_STARTED, 0);
    const uint32_t m = c->a[0];
    if (m == OXN_PWR_NONE) {
        /* Keep the session and mappings live. Firmware may reject HMX v2. */
        HAP_power_request_t rq;
        memset(&rq, 0, sizeof(rq));
        rq.type = HAP_power_set_HMX_v2;
        rq.hmx_v2.set_clock = TRUE;
        r->v[1] = (uint32_t) HAP_power_set((void *)&g, &rq);
        memset(&rq, 0, sizeof(rq));
        rq.type = HAP_power_set_DCVS_v3;
        rq.dcvs_v3.set_dcvs_enable = TRUE;
        rq.dcvs_v3.dcvs_enable = TRUE;
        if (c->op == OXN_OP_POWER_PROFILE) {
            rq.dcvs_v3.set_bus_params = TRUE;
            rq.dcvs_v3.set_core_params = TRUE;
        }
        rq.dcvs_v3.set_sleep_disable = TRUE;
        rq.dcvs_v3.sleep_disable = FALSE;
        r->v[0] = (uint32_t) HAP_power_set((void *)&g, &rq);
        return 0;
    }
    if (m != OXN_PWR_HIGH && m != OXN_PWR_BURST) return fail(r, OXN_E_MODE_ARGS, m);
    int err = power_vote((int) m);
    if (err) return fail(r, OXN_E_POWER, (uint32_t) err);
    g.power_mode = (int) m;
    r->v[0] = m;
    return 0;
}

/* switch between holding VTCM+HMX for the session and acquiring them per op */
static int op_resmode(const struct oxn_cmd * c, struct oxn_rsp * r) {
    if (!g.started) return fail(r, OXN_E_NOT_STARTED, 0);
    const uint32_t m = c->a[0];
    if (m == OXN_RES_PEROP) { g.vdraft_loaded = 0; g.vdraft_crc = 0; oxn_res_op_end(&g.res); g.perop = 1; }
    else if (m == OXN_RES_HOLD) {
        uint32_t d2 = 0;
        int pe = oxn_res_op_begin(&g.res, &d2);
        if (pe) return fail(r, pe, d2);
        g.perop = 0;
    } else return fail(r, OXN_E_MODE_ARGS, m);
    r->v[0] = m;
    return 0;
}

/* One producer per session. The RPC holds cmd_mu for the entire burst.
 * Snapshot the command before validation and keep all DMA under this T0. */
static __attribute__((noinline)) int op_stream(const struct oxn_cmd *c, struct oxn_rsp *r) {
    if (!g.started || !c->a[1]) return fail(r, OXN_E_MODE_ARGS, 0);
    struct oxn_mail *ring = HAP_mmap(NULL, OXN_RING_BYTES, HAP_PROT_READ | HAP_PROT_WRITE,
                                    0, (int)c->a[0], 0);
    if (!ring || ring == (void *)-1) return fail(r, OXN_E_MMAP_FAIL, c->a[0]);
    for (uint32_t seq = c->a[1]; seq; ++seq) {
        struct oxn_mail *m = &ring[seq & 63];
        uint64_t last = HAP_perf_get_qtimer_count();
        do {
            if (HAP_perf_get_qtimer_count() - last > 960000) goto park;
            asm volatile("dccleaninva(%0)\n syncht" :: "r"(&m->req) : "memory");
        } while (m->req != seq);
        asm volatile("dccleaninva(%0)\n syncht" :: "r"(&m->cmd) : "memory");
        struct oxn_cmd cmd = m->cmd;
        struct oxn_rsp rsp = { .magic = OXN_MAGIC, .op = cmd.op };
        if (cmd.ver != OXN_PROTO_VER) rsp.status = OXN_E_PROTO_VER;
        else switch (cmd.op) {
            case OXN_OP_STOP: break;
            case OXN_OP_GEMM: rsp.status = op_gemm(&cmd, &rsp); break;
            case OXN_OP_GEMM_W8A8: rsp.status = op_gemm_w8a8(&cmd, &rsp); break;
            case OXN_OP_MOE_FFN: rsp.status = op_moe_ffn(&cmd, &rsp); break;
            case OXN_OP_HC_CHAIN: rsp.status = op_hc_chain(&cmd, &rsp); break;
            case OXN_OP_BATCH: rsp.status = op_batch(&cmd, &rsp); break;
            case OXN_OP_ATTN: rsp.status = op_attn(&cmd, &rsp); break;
            case OXN_OP_DSA: rsp.status = op_dsa(&cmd, &rsp); break;
            case OXN_OP_VTCM_DRAFT: { int dummy_dma = 0; rsp.status = op_vtcm_draft(&cmd, &rsp, &dummy_dma); break; }
            case OXN_OP_NEMO_MXFP4_MOE: rsp.status = op_nemo_mxfp4_moe(&cmd, &rsp); break;
            case OXN_OP_NEMO_GDP: rsp.status = op_nemo_gdp(&cmd, &rsp); break;
            case OXN_OP_BF16_GEMM:
            case OXN_OP_FITQ2_MOE:
            case OXN_OP_FITQ2_GEMM: rsp.status = op_fitq2(&cmd, &rsp); break;
            default: rsp.status = OXN_E_BAD_OP;
        }
        if (g.dq) { dma_queue_flush(g.dq); dmwait(); }
        m->rsp = rsp;
        asm volatile("dccleaninva(%0)\n syncht" :: "r"(&m->rsp) : "memory");
        m->ack = seq;
        asm volatile("dccleaninva(%0)\n syncht" :: "r"(&m->ack) : "memory");
        r->v[0] = seq;
        if (cmd.op == OXN_OP_STOP || rsp.status) break;
    }
park:
    if (HAP_munmap(ring, OXN_RING_BYTES)) return fail(r, OXN_E_MUNMAP_ARGS, 0);
    return 0;
}

static int op_profile(const struct oxn_cmd *c, struct oxn_rsp *r) {
    if (!g.started) return fail(r, OXN_E_NOT_STARTED, 0);
    if (c->a[0] == OXN_POWER_DECODE_QUIET) {
        int rc = op_power(c, r);
        if (!rc && !r->v[0]) g.power_mode = OXN_PWR_NONE;
        return rc;
    }
    if (c->a[0] != OXN_POWER_PREFILL_BURST) return fail(r, OXN_E_MODE_ARGS, c->a[0]);
    int vote = power_vote(OXN_PWR_BURST);
    if (!vote) g.power_mode = OXN_PWR_BURST;
    op_hmxclk(c, r);
    r->v[1] = r->v[0];
    r->v[0] = (uint32_t)vote;
    return 0;
}

static int op_cap_info(const struct oxn_cmd *c, struct oxn_rsp *r) {
    if (c->a[0] != 1 || c->a[1] > 1) return fail(r, OXN_E_MODE_ARGS, c->a[1]);
    const struct oxn_cap_info info = {
        1, sizeof(info), {OXN_CAPS_ALL, OXN_CAP2_ALL},
        g.res.vtcm_bytes, ((uint32_t)qurt_hvx_get_units() >> 8) & 255u,
        g.started, OXN_MAX_SLOTS, 1, DMA_MAX_2D_STRIDE, 3584, {0}
    };
    _Static_assert(sizeof(info) == 64, "cap ABI");
    memcpy(r->v, (const uint8_t *)&info + 32*c->a[1], 32);
    return 0;
}

static inline void queue_sync(void *p) {
    asm volatile("dccleaninva(%0)\n syncht" :: "r"(p) : "memory");
}

static int op_ring_drain(const struct oxn_cmd *c, struct oxn_rsp *r) {
    const uint32_t slot = c->a[0], epoch = c->a[1], first = c->a[2];
    const uint32_t count = c->a[3], cancel = c->a[4];
    _Static_assert(sizeof(struct oxn_entry) == 64, "ring ABI");
    _Static_assert(sizeof(struct oxn_queue) == 256 + 16384, "counter separation");
    if (!g.started || !g.dq || slot >= OXN_MAX_SLOTS ||
        g.slot[slot].bytes < sizeof(struct oxn_queue) || !g.slot[slot].va || (g.slot[slot].va & 127u) ||
        !epoch || !count || count > OXN_QUEUE_DEPTH || cancel > 1 ||
        first > 0xffffffffu - count || epoch < g.queue_epoch ||
        (epoch == g.queue_epoch ? first != g.queue_next || slot != g.queue_slot : first != 0))
        return fail(r, OXN_E_MODE_ARGS, first);
    struct oxn_queue *q = (void *)(uintptr_t)g.slot[slot].va;
    queue_sync(&q->producer);
    queue_sync(&q->consumer);
    if (q->producer != first + count || q->consumer != first)
        return fail(r, OXN_E_MODE_ARGS, count);

    /* Validate the entire turn before publishing anything. Snapshot only
     * ECHO payloads. No descriptor can supply a pointer or a DMA length. */
    for (uint32_t i = 0; i < count; ++i) {
        struct oxn_entry *e = &q->entries[(first+i) % OXN_QUEUE_DEPTH];
        queue_sync(e);
        if (e->epoch != epoch || e->seq != first+i || e->op != OXN_OP_ECHO || e->done)
            return fail(r, OXN_E_MODE_ARGS, i);
        g.queue_values[i] = e->value;
    }
    dma_queue_flush(g.dq);
    dmwait();
    for (uint32_t i = 0; i < count; ++i) {
        struct oxn_entry *e = &q->entries[(first+i) % OXN_QUEUE_DEPTH];
        e->result = cancel ? 0 : g.queue_values[i];
        e->done = cancel ? 2 : 1;
        queue_sync(e);
    }
    g.queue_slot = slot;
    g.queue_epoch = epoch;
    g.queue_next = first + count;
    q->consumer = g.queue_next;
    queue_sync(&q->consumer);
    r->v[0] = count;
    return 0;
}

static int do_cmd(oxn_remote_arg * pra) {
    if (pra[0].buf.nLen != sizeof(struct oxn_cmd) || pra[1].buf.nLen != sizeof(struct oxn_rsp) ||
        !pra[0].buf.pv || !pra[1].buf.pv) {
        /* no usable response unless the rsp buffer itself is there and sized right */
        if (pra[1].buf.pv && pra[1].buf.nLen == sizeof(struct oxn_rsp)) {
            struct oxn_rsp * er = (struct oxn_rsp *) pra[1].buf.pv;
            memset(er, 0, sizeof(*er));
            er->magic = OXN_MAGIC;
            er->status = OXN_E_PROTO_ARGS;
            er->v[OXN_V_DETAIL] = pra[0].buf.nLen;
        }
        return OXN_E_PROTO_ARGS;
    }
    const struct oxn_cmd * c = (const struct oxn_cmd *) pra[0].buf.pv;
    struct oxn_rsp * r = (struct oxn_rsp *) pra[1].buf.pv;
    memset(r, 0, sizeof(*r));
    r->op = c->op;
    r->magic = OXN_MAGIC;
    if (c->ver != OXN_PROTO_VER) { r->status = fail(r, OXN_E_PROTO_VER, c->ver); return r->status; }
    if (g.mu_init) qurt_mutex_lock(&g.cmd_mu);
    int rc;
    int used_dma = 0;
    switch (c->op) {
        case OXN_OP_ECHO:   r->v[0] = c->a[0]; r->v[1] = OXN_MAGIC; rc = 0; break;
#ifdef OXN_JIT_LAB
        case 0x4a49: rc = op_jit_lab(c, r); break;
#endif
        case OXN_OP_START:  rc = op_start(c, r); break;
        case OXN_OP_STOP:   session_stop(); rc = 0; break;
        case OXN_OP_MMAP:   rc = op_mmap(c, r); break;
        case OXN_OP_MUNMAP: rc = op_munmap(c, r); break;
        case OXN_OP_GEMM:   rc = op_gemm(c, r); used_dma = 1; break;
        case OXN_OP_K1:     rc = op_k1(c, r); used_dma = 1; break;
        case OXN_OP_NATIVE_BATCH: rc = op_native_batch(c, r); used_dma = 1; break;
        case OXN_OP_MOE_FFN:      rc = op_moe_ffn(c, r); used_dma = 1; break;
        case OXN_OP_HC_CHAIN:     rc = op_hc_chain(c, r); used_dma = 1; break;
        case OXN_OP_BATCH:        rc = op_batch(c, r); used_dma = 1; break;
        case OXN_OP_GEMM_W8A8:    rc = op_gemm_w8a8(c, r); used_dma = 1; break;
        case OXN_OP_ATTN:         rc = op_attn(c, r); used_dma = 1; break;
        case OXN_OP_DSA:          rc = op_dsa(c, r); used_dma = 1; break;
        case OXN_OP_VTCM_DRAFT:   rc = op_vtcm_draft(c, r, &used_dma); break;
        case OXN_OP_NEMO_MXFP4_MOE: rc = op_nemo_mxfp4_moe(c, r); used_dma = 1; break;
        case OXN_OP_MOE_FULL_LAYER: rc = op_moe_full_layer(c, r); used_dma = 1; break;
        case OXN_OP_NEMO_GDP:     rc = op_nemo_gdp(c, r); used_dma = 1; break;
        case OXN_OP_DMATEST: rc = op_dmatest(c, r); used_dma = 1; break;
        case OXN_OP_POWER:  rc = op_power(c, r); break;
        case OXN_OP_RESMODE: rc = op_resmode(c, r); break;
        case OXN_OP_PWRINFO: rc = op_pwrinfo(r); break;
        case OXN_OP_HMXCLK:  rc = op_hmxclk(c, r); break;
        case OXN_OP_STREAM: rc = op_stream(c, r); break;
        case OXN_OP_DOORBELL: rc = op_doorbell(c, r); break;
        case OXN_OP_ECHO_LOOP: rc = op_echo_loop(c, r); break;
        case OXN_OP_BF16_GEMM:
        case OXN_OP_FITQ2_MOE:
        case OXN_OP_FITQ2_GEMM: rc = op_fitq2(c, r); used_dma = 1; break;
        case OXN_OP_CERT_INT: rc = op_cert_int(c, r); used_dma = 1; break;
        case OXN_OP_Q4K_PROBE: rc = op_q4k_probe(c, r); used_dma = 1; break;
        case OXN_OP_ROOF:    rc = op_roof(c, r); used_dma = c->a[0]>=5; break;
        case OXN_OP_RING_DRAIN: rc = op_ring_drain(c, r); break;
        case OXN_OP_POWER_PROFILE: rc = op_profile(c, r); break;
        case OXN_OP_CAP_INFO: rc = op_cap_info(c, r); break;
        case OXN_OP_INFO: {
            uint32_t n = 0;
            for (int i = 0; i < OXN_MAX_SLOTS; i++) n += g.slot[i].bytes ? 1u : 0u;
            r->v[0] = g.res.vtcm_bytes; r->v[1] = (uint32_t) g.started; r->v[2] = n; r->v[3] = OXN_PROTO_VER;
            r->v[4] = OXN_CAPS_ALL; r->v[5] = OXN_VAE_BAND_V1;
            r->v[6] = OXN_VAE_RESBLOCK_V1; r->v[7] = OXN_VAE_GRAPH_V1;
            rc = 0; break;
        }
        default: rc = fail(r, OXN_E_BAD_OP, c->op); break;
    }
    /* Ensure calling DSP thread's UDMA hardware engine is completely idle before
     * releasing cmd_mu so another FastRPC thread can safely take over g.dq / VTCM. */
    if (used_dma && g.started && g.dq) {
        dma_queue_flush(g.dq);
        dmwait();
    }
    if (g.mu_init) qurt_mutex_unlock(&g.cmd_mu);
    r->status = rc;
    return rc;
}

EXPORT int oxn_skel_handle_invoke(uint64_t h, uint32_t sc, oxn_remote_arg * pra) {
    switch (SC_METHOD(sc)) {
        case 0:
            if (SC_NOATTR(sc) != SC_OPEN || !pra) return AEE_EBADPARM;
            if (g.opened) return AEE_EITEMBUSY;  /* one handle per process */
            if (!g.mu_init) {
                qurt_mutex_init(&g.cmd_mu);
                g.mu_init = 1;
            }
            g.opened = 1;
            pra[2].h64 = OXN_HANDLE;
            return AEE_SUCCESS;
        case 1:
            if (SC_NOATTR(sc) != SC_CLOSE || !pra) return AEE_EBADPARM;
            if (pra[0].h64 != OXN_HANDLE) return AEE_EBADPARM;
            if (g.mu_init) qurt_mutex_lock(&g.cmd_mu);
            session_stop();
            g.opened = 0;
            if (g.mu_init) {
                qurt_mutex_unlock(&g.cmd_mu);
                qurt_mutex_destroy(&g.cmd_mu);
                g.mu_init = 0;
            }
            return AEE_SUCCESS;
        case 3:
            return h == OXN_HANDLE && SC_NOATTR(sc) == OXN_SC_EMPTY ? AEE_SUCCESS : AEE_EBADPARM;
        case OXN_METHOD_CMD:
            if (h != OXN_HANDLE || SC_NOATTR(sc) != OXN_SC_CMD || !pra) return AEE_EBADPARM;
            return do_cmd(pra);
        default:
            return AEE_EUNSUPPORTED;
    }
}
