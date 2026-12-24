#include "oxe_silicon_abi.h"
#include <sched.h>
#define CHECK(name, expr) typedef char check_##name[(expr) ? 1 : -1]
CHECK(ring, sizeof(OxeBurstRing) == 4480 && __alignof__(OxeBurstRing) == 128);
CHECK(entries, offsetof(OxeBurstRing, entries) == 384);
CHECK(request, sizeof(OxeBurstRequest) == 48);
CHECK(stats, sizeof(OxeBurstStats) == 16);
CHECK(caps, sizeof(OxeSiliconCaps) == 40);
#if __GCC_ATOMIC_INT_LOCK_FREE != 2
#error "requires lock-free 32-bit atomics"
#endif

int32_t oxe_reference_step_burst(void *ctx, const OxeBurstRequest *q,
                                 OxeBurstRing *r, OxeBurstStats *s) {
    const OxeSiliconCaps *c = ctx;
    *s = (OxeBurstStats){q->fast_taint_pos, 0, 0};
    if (c->version != OXE_ABI_VERSION || q->count < 16 || q->count > 64 ||
        q->count > c->max_burst || q->mode > OXE_TURBO ||
        q->start_pos > UINT64_MAX - q->count ||
        q->identity.backend != c->identity.backend ||
        q->identity.kv_layout != c->identity.kv_layout ||
        q->identity.arithmetic != c->identity.arithmetic ||
        (q->mode == OXE_STRICT && q->start_pos > q->fast_taint_pos)) {
        __atomic_store_n(&r->error_code, OXE_INVALID, __ATOMIC_RELEASE);
        return OXE_INVALID;
    }
    uint32_t w = __atomic_load_n(&r->write_idx, __ATOMIC_RELAXED);
    while (s->emitted < q->count) {
        if (__atomic_load_n(&r->stop_flag, __ATOMIC_ACQUIRE)) return OXE_CANCELLED;
        if (w - __atomic_load_n(&r->read_idx, __ATOMIC_ACQUIRE) >= OXE_RING_CAPACITY) {
            sched_yield();
            continue;
        }
        uint64_t pos = q->start_pos + s->emitted;
        if (q->mode && pos < s->fast_taint_pos) s->fast_taint_pos = pos;
        r->entries[w % OXE_RING_CAPACITY] =
            (OxeToken){(uint32_t)pos, -(float)(pos % 256), q->mode, 1};
        ++s->emitted;
        __atomic_store_n(&r->write_idx, ++w, __ATOMIC_RELEASE);
    }
    return 0;
}
