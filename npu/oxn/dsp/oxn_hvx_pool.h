/* SPDX-License-Identifier: MIT
 * Persistent QuRT HVX worker thread pool for overlapping HVX dequantization
 * with HMX matrix multiply and UDMA streaming on Hexagon v73.
 */
#ifndef OXN_HVX_POOL_H
#define OXN_HVX_POOL_H

#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <qurt.h>
#include <qurt_hvx.h>

#define OXN_POOL_MAX_WORKERS 7u
#define OXN_POOL_SIG_RUN     1u
#define OXN_POOL_SIG_EXIT    2u

typedef void (*oxn_pool_fn)(void *ctx, uint32_t tid, uint32_t nthreads);

struct oxn_hvx_pool;

struct oxn_hvx_worker {
    struct oxn_hvx_pool *pool;
    uint32_t tid;
    void *stack;
    qurt_thread_t thread;
    qurt_anysignal_t sig;
    atomic_int exited;
    atomic_int parked;
    int hvx_ok;
};

struct oxn_hvx_pool {
    uint32_t n_workers;
    uint32_t active_workers;
    uint32_t hvx_units;
    uint32_t hw_threads;
    uint32_t enter_depth;
    uint32_t t0_hvx_depth;
    atomic_uint gen;
    atomic_uint done;
    atomic_int active;
    atomic_int hvx_ready;
    oxn_pool_fn fn;
    void *ctx;
    struct oxn_hvx_worker w[OXN_POOL_MAX_WORKERS];
};

static inline void oxn_hvx_worker_main(void *arg) {
    struct oxn_hvx_worker *w = (struct oxn_hvx_worker *)arg;
    struct oxn_hvx_pool *p = w->pool;
    uint32_t seen_gen = 0;

    for (;;) {
        atomic_store_explicit(&w->parked, 1, memory_order_release);
        unsigned int sigs = qurt_anysignal_wait(&w->sig, OXN_POOL_SIG_RUN | OXN_POOL_SIG_EXIT);
        qurt_anysignal_clear(&w->sig, sigs);
        if (sigs & OXN_POOL_SIG_EXIT) break;
        atomic_store_explicit(&w->parked, 0, memory_order_release);

        int locked = (qurt_hvx_lock(QURT_HVX_MODE_128B) == 0);
        w->hvx_ok = locked;
        seen_gen = atomic_load_explicit(&p->gen, memory_order_acquire);
        atomic_fetch_add_explicit(&p->hvx_ready, 1, memory_order_release);

        if (locked) {
            while (atomic_load_explicit(&p->active, memory_order_acquire)) {
                uint32_t g = atomic_load_explicit(&p->gen, memory_order_acquire);
                if (g != seen_gen) {
                    seen_gen = g;
                    oxn_pool_fn fn = p->fn;
                    void *ctx = p->ctx;
                    uint32_t nw = p->active_workers;
                    if (fn && w->tid < nw) {
                        fn(ctx, w->tid, nw);
                        asm volatile("syncht" ::: "memory");
                    }
                    atomic_fetch_add_explicit(&p->done, 1, memory_order_release);
                } else {
                    asm volatile("pause(#255)");
                }
            }
            qurt_hvx_unlock();
        } else {
            while (atomic_load_explicit(&p->active, memory_order_acquire)) {
                uint32_t g = atomic_load_explicit(&p->gen, memory_order_acquire);
                if (g != seen_gen) {
                    seen_gen = g;
                    atomic_fetch_add_explicit(&p->done, 1, memory_order_release);
                } else {
                    asm volatile("pause(#255)");
                }
            }
        }
    }

    atomic_store_explicit(&w->exited, 1, memory_order_release);
    qurt_thread_exit(0);
}

static inline int oxn_hvx_pool_init(struct oxn_hvx_pool *p, uint32_t max_workers) {
    memset(p, 0, sizeof(*p));
    qurt_sysenv_max_hthreads_t mh;
    mh.max_hthreads = 1;
    qurt_sysenv_get_max_hw_threads(&mh);
    uint32_t hvx_u = ((uint32_t)qurt_hvx_get_units() >> 8) & 0xffu;
    if (hvx_u == 0u) hvx_u = 4u; /* safe v73+ default */
    p->hw_threads = mh.max_hthreads;
    p->hvx_units  = hvx_u;

    /* Spawn up to min(max_hw_threads - 1, hvx_units, max_workers, OXN_POOL_MAX_WORKERS):
     * - 4-thread / 4-HVX v73: 3 HVX workers + T0 HVX (4 HVX total, 0 oversubscription).
     * - 6-thread / 4-HVX v73: 4 HVX workers + dedicated non-HVX HMX/DMA T0 (all 4 HVX units
     *   dequantize concurrently while T0 drives HMX+UDMA!).
     * - 8-thread / 8-HVX v81: 7 HVX workers + T0 HVX (8 HVX total). */
    uint32_t want = mh.max_hthreads > 1u ? mh.max_hthreads - 1u : 0u;
    if (want > hvx_u) want = hvx_u;
    if (want > max_workers) want = max_workers;
    if (want > OXN_POOL_MAX_WORKERS) want = OXN_POOL_MAX_WORKERS;

    atomic_init(&p->gen, 0);
    atomic_init(&p->done, 0);
    atomic_init(&p->active, 0);
    atomic_init(&p->hvx_ready, 0);

    int prio = qurt_thread_get_priority(qurt_thread_get_id());
    for (uint32_t i = 0; i < want; i++) {
        struct oxn_hvx_worker *w = &p->w[i];
        w->pool = p;
        w->tid = i;
        atomic_init(&w->exited, 0);
        atomic_init(&w->parked, 0);
        w->stack = memalign(128, 16384);
        if (!w->stack) break;
        qurt_anysignal_init(&w->sig);
        qurt_thread_attr_t attr;
        qurt_thread_attr_init(&attr);
        qurt_thread_attr_set_stack_addr(&attr, w->stack);
        qurt_thread_attr_set_stack_size(&attr, 16384);
        qurt_thread_attr_set_priority(&attr, prio);
        if (qurt_thread_create(&w->thread, &attr, oxn_hvx_worker_main, w) != 0) {
            qurt_anysignal_destroy(&w->sig);
            free(w->stack);
            w->stack = NULL;
            break;
        }
        p->n_workers++;
    }
    return (int)p->n_workers;
}

static inline void oxn_hvx_pool_destroy(struct oxn_hvx_pool *p) {
    if (!p || !p->n_workers) return;
    for (uint32_t i = 0; i < p->n_workers; i++) {
        qurt_anysignal_set(&p->w[i].sig, OXN_POOL_SIG_EXIT);
    }
    for (uint32_t i = 0; i < p->n_workers; i++) {
        int st = 0;
        int joined = qurt_thread_join(p->w[i].thread, &st);
        if (joined && (joined != QURT_ENOTHREAD || !atomic_load_explicit(&p->w[i].exited, memory_order_acquire))) {
            abort();
        }
        qurt_anysignal_destroy(&p->w[i].sig);
        free(p->w[i].stack);
        p->w[i].stack = NULL;
    }
    p->n_workers = 0;
}

/* Lock HVX on all worker threads for the duration of an op (or batch). Re-entrant via enter_depth.
 * Returns active worker count. */
static inline uint32_t oxn_hvx_pool_enter(struct oxn_hvx_pool *p) {
    if (!p || !p->n_workers) return 0;
    if (p->enter_depth > 0u) {
        p->enter_depth++;
        return p->active_workers;
    }
    atomic_store_explicit(&p->hvx_ready, 0, memory_order_relaxed);
    atomic_store_explicit(&p->active, 1, memory_order_release);
    for (uint32_t i = 0; i < p->n_workers; i++) {
        qurt_anysignal_set(&p->w[i].sig, OXN_POOL_SIG_RUN);
    }
    while (atomic_load_explicit(&p->hvx_ready, memory_order_acquire) < (int)p->n_workers) {
    }
    uint32_t ok = 0;
    for (uint32_t i = 0; i < p->n_workers; i++) {
        if (p->w[i].hvx_ok) ok++;
        else break;
    }
    p->active_workers = ok;
    if (ok == 0u) {
        /* Park workers cleanly so they never spin idle on active==1. */
        atomic_store_explicit(&p->active, 0, memory_order_release);
        for (uint32_t i = 0; i < p->n_workers; i++) {
            while (!atomic_load_explicit(&p->w[i].parked, memory_order_acquire)) {
            }
        }
        return 0u;
    }
    p->enter_depth = 1u;
    return ok;
}

static inline void oxn_hvx_pool_submit(struct oxn_hvx_pool *p, oxn_pool_fn fn, void *ctx) {
    p->fn = fn;
    p->ctx = ctx;
    atomic_store_explicit(&p->done, 0, memory_order_relaxed);
    /* Complete writes to the job and VTCM before publishing a new generation. */
    asm volatile("syncht" ::: "memory");
    atomic_fetch_add_explicit(&p->gen, 1, memory_order_release);
}

static inline void oxn_hvx_pool_wait(struct oxn_hvx_pool *p) {
    while (atomic_load_explicit(&p->done, memory_order_acquire) < p->n_workers) {
        asm volatile("pause(#255)");
    }
    asm volatile("syncht" ::: "memory");
}

static inline void oxn_hvx_pool_leave(struct oxn_hvx_pool *p) {
    if (!p || !p->n_workers || p->enter_depth == 0u) return;
    if (--p->enter_depth > 0u) return;
    p->fn = NULL;
    p->ctx = NULL;
    atomic_store_explicit(&p->active, 0, memory_order_release);
    for (uint32_t i = 0; i < p->n_workers; i++) {
        while (!atomic_load_explicit(&p->w[i].parked, memory_order_acquire)) {
        }
    }
    p->active_workers = 0;
}

/* Re-entrant Thread-0 HVX lock so OXN_OP_BATCH holds HVX once across all sub-ops.
 * In dedicated non-HVX T0 mode (active pool workers already own all hardware HVX units,
 * e.g. 4 HVX workers on 6-thread/4-HVX Hexagon v73), returns 0 so T0 avoids oversubscribing
 * HVX and drives HMX+UDMA uninterrupted while all hardware HVX units dequantize. */
static inline int oxn_hvx_t0_lock(struct oxn_hvx_pool *p) {
    if (p && p->t0_hvx_depth > 0u) {
        p->t0_hvx_depth++;
        return 1;
    }
    if (p && p->enter_depth > 0u && p->hvx_units > 0u && p->active_workers >= p->hvx_units) {
        return 0;
    }
    if (qurt_hvx_lock(QURT_HVX_MODE_128B) == 0) {
        if (p) p->t0_hvx_depth = 1u;
        return 1;
    }
    return 0;
}

static inline void oxn_hvx_t0_unlock(struct oxn_hvx_pool *p) {
    if (p) {
        if (p->t0_hvx_depth == 0u) return;
        if (--p->t0_hvx_depth > 0u) return;
    }
    qurt_hvx_unlock();
}

#endif /* OXN_HVX_POOL_H */
