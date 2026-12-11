/* SPDX-License-Identifier: MIT
 * oxn VTCM + HMX acquisition, shared by the skel and the simulator test so the simulator
 * runs the exact device sequence (NPU-1b).
 *
 * NPU-1 root cause (measured, then reproduced in the simulator): the context was created in
 * cacheable mode and the skel never took the cached resources before use, so the first HMX lock
 * in GEMM failed and the op returned an error. Upstream ggml-hexagon (htp/main.c vtcm_alloc +
 * vtcm_acquire, MIT) acquires the cached resources before every op batch; oxn does the same.
 *
 * Sequence here: query VTCM -> acquire (cacheable, VTCM single page + HMX) -> VTCM pointer ->
 * acquire_cached (resources now held for the whole session) -> HMX lock/unlock probe so START
 * fails, with its own code, if GEMM could not lock HMX. Release: release_cached -> release.
 */
#ifndef OXN_RES_H
#define OXN_RES_H

#include <stdint.h>
#include <HAP_compute_res.h>
#include "../common/oxn_proto.h"

struct oxn_res {
    uint32_t  rctx;
    uint8_t * vtcm;
    uint32_t  vtcm_bytes;
    int       cached_held;  /* acquire_cached succeeded */
    int       v1;           /* 1 if the single-page VTCM request was refused (then acquisition fails) */
};

#define OXN_RES_TIMEOUT_US 1000000u

static inline void oxn_res_release(struct oxn_res * r) {
    if (r->rctx) {
        if (r->cached_held) HAP_compute_res_release_cached(r->rctx);
        HAP_compute_res_release(r->rctx);
    }
    r->rctx = 0; r->vtcm = 0; r->vtcm_bytes = 0; r->cached_held = 0;
}

/* skip_cached: test hook that reproduces the NPU-1 bug (simulator res-probe only). */
static inline int oxn_res_acquire_ex(struct oxn_res * r, uint32_t want, uint32_t * detail, int skip_cached) {
    r->rctx = 0; r->vtcm = 0; r->vtcm_bytes = 0; r->cached_held = 0;
    unsigned int size = 8u << 20, avail = 0;
    compute_res_vtcm_page_t total_layout, avail_layout;
    HAP_compute_res_query_VTCM(0, &size, &total_layout, &avail, &avail_layout);
    if (!size) size = 4u << 20;
    if (want && want < size) size = want;

    compute_res_attr_t attr;
    HAP_compute_res_attr_init(&attr);
    HAP_compute_res_attr_set_serialize(&attr, 0);
    HAP_compute_res_attr_set_cache_mode(&attr, 1);
    r->v1 = HAP_compute_res_attr_set_vtcm_param_v2(&attr, size, size, size) != 0;  /* single page */
    if (r->v1) { *detail = size; return OXN_E_RES_ACQUIRE; }
    HAP_compute_res_attr_set_hmx_param(&attr, 1);
    uint32_t rctx = HAP_compute_res_acquire(&attr, OXN_RES_TIMEOUT_US);
    if (!rctx) { *detail = size; return OXN_E_RES_ACQUIRE; }
    r->rctx = rctx;

    void * ptr = 0;
    unsigned int got = 0;
    if (!r->v1) {
        int e = HAP_compute_res_attr_get_vtcm_ptr_v2(&attr, &ptr, &got);
        if (e != 0 || !ptr) { *detail = (uint32_t) e; oxn_res_release(r); return OXN_E_VTCM_PTR; }
    }
    r->vtcm = (uint8_t *) ptr; r->vtcm_bytes = got;

    if (!skip_cached) {
        int e = HAP_compute_res_acquire_cached(rctx, OXN_RES_TIMEOUT_US);
        if (e != 0) { *detail = (uint32_t) e; oxn_res_release(r); return OXN_E_RES_CACHED; }
        r->cached_held = 1;
    }

    int e = HAP_compute_res_hmx_lock(rctx);
    if (e != 0) { *detail = (uint32_t) e; oxn_res_release(r); return OXN_E_HMX_PROBE; }
    HAP_compute_res_hmx_unlock(rctx);
    *detail = 0;
    return OXN_OK;
}

/* Per-op holding (OXN_RES_PEROP): give the cached resources back between ops so another
 * session can use the HMX unit, and take them again before the next op. The VTCM pointer and
 * size stay valid for the context; the VTCM content is not preserved across a release. */
static inline int oxn_res_op_begin(struct oxn_res * r, uint32_t * detail) {
    if (r->cached_held) return OXN_OK;
    int e = HAP_compute_res_acquire_cached(r->rctx, OXN_RES_TIMEOUT_US);
    if (e != 0) { *detail = (uint32_t) e; return OXN_E_RES_PEROP; }
    r->cached_held = 1;
    return OXN_OK;
}
static inline void oxn_res_op_end(struct oxn_res * r) {
    if (r->cached_held) { HAP_compute_res_release_cached(r->rctx); r->cached_held = 0; }
}

static inline int oxn_res_acquire(struct oxn_res * r, uint32_t want, uint32_t * detail) {
    return oxn_res_acquire_ex(r, want, detail, 0);
}

#endif
