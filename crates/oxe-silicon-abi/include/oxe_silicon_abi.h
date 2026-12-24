#ifndef OXE_SILICON_ABI_H
#define OXE_SILICON_ABI_H
#include <stdint.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
#define OXE_ABI_VERSION 1
#define OXE_RING_CAPACITY 256
#define OXE_CLEAN UINT64_MAX
#define OXE_STRICT 0
#define OXE_FAST 1
#define OXE_TURBO 2
#define OXE_CANCELLED 1
#define OXE_INVALID (-1)
typedef struct { uint64_t backend, kv_layout, arithmetic; } OxeBackendIdentity;
typedef struct {
    OxeBackendIdentity identity;
    uint32_t version, max_burst;
    uint64_t features;
} OxeSiliconCaps;
typedef struct {
    OxeBackendIdentity identity;
    uint64_t start_pos, fast_taint_pos;
    uint32_t count, mode;
} OxeBurstRequest;
typedef struct {
    uint64_t fast_taint_pos;
    uint32_t emitted, silent_fallbacks;
} OxeBurstStats;
typedef struct {
    uint32_t token_id;
    float logprob;
    uint32_t taint_flags, step_us;
} OxeToken;

/* GCC/Clang C99. Zero before sharing. Access control words only via
 * __atomic builtins. One writer per cursor, monotone modulo 2^32.
 * Publish entries with release, acquire before consuming or reusing. */
typedef struct __attribute__((aligned(128))) {
    uint32_t write_idx, pad0[31];
    uint32_t read_idx, pad1[31];
    uint32_t stop_flag;
    int32_t error_code;
    uint32_t pad2[30];
    OxeToken entries[OXE_RING_CAPACITY];
} OxeBurstRing;

/* Borrow all pointers until return. Engine owns KV and verification.
 * A nonzero fallback count invalidates the burst. Strict engines truncate
 * reuse at fast_taint_pos and must replay missing prefix before decoding.
 * Cancellation is sticky and may race one last publication. */
int32_t oxe_silicon_step_burst(void *engine, const OxeBurstRequest *request,
                               OxeBurstRing *ring, OxeBurstStats *stats);
/* Deterministic test engine, using caps as its engine context. */
int32_t oxe_reference_step_burst(void *, const OxeBurstRequest *, OxeBurstRing *, OxeBurstStats *);
#ifdef __cplusplus
}
#endif
#endif
