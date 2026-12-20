/* SPDX-License-Identifier: MIT
 * oxn pre-op validation, shared by the host bench and the DSP skel (NPU-1b).
 * Pure C, no SDK material. The skel is authoritative; the host runs the same check before
 * every invoke so a host-side bug never reaches the device.
 */
#ifndef OXN_CHECK_H
#define OXN_CHECK_H

#include <stdint.h>
#include "oxn_proto.h"

/* GEMM working set: header + 1 row tile set + 2 weight blocks + 2 output tiles at R=C=1
 * (or R=1, C=2 when OXN_GF_SWIGLU is set, since gate/up tiles come in pairs).
 * Must stay >= the oxn_gemm.c minimum need (checked against the kernel in the simulator). */
static inline uint32_t oxn_gemm_vtcm_min(uint32_t K) {
    const uint32_t nkt = K / 32;
    return 4096u + 2048u * nkt /* act */ + 2u * 2048u * nkt /* weights x2 */ + 2u * 2048u /* out x2 */;
}

static inline uint32_t oxn_gemm_vtcm_min_flags(uint32_t K, uint32_t flags) {
    const uint32_t nkt = K / 32u;
    const uint32_t c_min = (flags & OXN_GF_SWIGLU) ? 2u : 1u;
    return 4096u + 2048u * nkt /* act */ + 2u * c_min * 2048u * nkt /* weights x2 */ + 2u * c_min * 2048u /* out/hbuf */;
}

struct oxn_slot_view { uint32_t bytes; };  /* 0 = not mapped */

static inline uint32_t oxn_sat_kib(uint64_t v) { v = (v + 1023) >> 10; return v > 0xffffffffu ? 0xffffffffu : (uint32_t) v; }

/* a[] as in OXN_GEMM_*; vtcm_bytes = acquired VTCM. Returns OXN_OK or an OXN_E_GEMM_* code. */
static inline int oxn_gemm_check(const uint32_t * a, const struct oxn_slot_view * slots, uint32_t vtcm_bytes,
                                 uint32_t * detail) {
    uint32_t d = 0;
    const uint32_t T = a[OXN_GEMM_T], K = a[OXN_GEMM_K], O = a[OXN_GEMM_O];
    const uint32_t dims[3] = { T, K, O };
    for (int i = 0; i < 3; i++)
        if (!dims[i] || dims[i] % 32 || dims[i] > 65536) { *detail = dims[i]; return OXN_E_GEMM_DIMS; }

    const uint32_t flags = a[OXN_GEMM_FLAGS];
    if (flags & ~OXN_GF_KNOWN) { *detail = flags; return OXN_E_GEMM_FLAGS; }
    const uint32_t wf = flags & OXN_GF_WFMT_MASK;
    if (wf & (wf - 1u)) { *detail = flags; return OXN_E_GEMM_FLAGS; }
    if ((wf & OXN_GF_NATIVE_MASK) && (K % 256u)) { *detail = K; return OXN_E_GEMM_DIMS; }
    const uint32_t swiglu = (flags & OXN_GF_SWIGLU) != 0u;
    if (swiglu && (O % 64u)) { *detail = O; return OXN_E_GEMM_DIMS; }
    if (a[OXN_GEMM_R] > 255u) { *detail = a[OXN_GEMM_R]; return OXN_E_GEMM_FLAGS; }
    if (a[OXN_GEMM_C] > 255u) { *detail = a[OXN_GEMM_C]; return OXN_E_GEMM_FLAGS; }
    if (swiglu && a[OXN_GEMM_C] && (a[OXN_GEMM_C] & 1u)) { *detail = a[OXN_GEMM_C]; return OXN_E_GEMM_FLAGS; }

    const uint32_t sl[3]  = { a[OXN_GEMM_X_SLOT], a[OXN_GEMM_W_SLOT], a[OXN_GEMM_Y_SLOT] };
    const uint32_t off[3] = { a[OXN_GEMM_X_OFF],  a[OXN_GEMM_W_OFF],  a[OXN_GEMM_Y_OFF] };
    uint64_t wlen;
    if (wf == 0u) {
        wlen = 2ull * O * K;
    } else if (wf == OXN_GF_W8) {
        wlen = (uint64_t) (O / 32u) * (K / 32u) * 1152u;
    } else if (wf == OXN_GF_Q4K) {
        wlen = (uint64_t) (O / 32u) * 4ull * (K / 256u) * 1152u;
    } else if (wf == OXN_GF_Q5K) {
        wlen = (uint64_t) (O / 32u) * 4ull * (K / 256u) * 1408u;
    } else if (wf == OXN_GF_Q6K) {
        wlen = (uint64_t) (O / 32u) * 4ull * (K / 256u) * 1680u;
    } else {
        /* OXN_GF_LUT4_IQ4_XS / IQ3_S / IQ3_XXS */
        wlen = (uint64_t) (O / 32u) * 8ull * (K / 256u) * 560u;
    }
    const uint64_t ylen = swiglu ? ((uint64_t) T * O) : (2ull * T * O);
    const uint64_t len[3] = { 2ull * T * K, wlen, ylen };
    for (int i = 0; i < 3; i++)
        if (sl[i] >= OXN_MAX_SLOTS || !slots[sl[i]].bytes) { *detail = sl[i]; return OXN_E_GEMM_SLOT_X + i; }
    for (int i = 0; i < 3; i++) {
        const uint64_t end = (uint64_t) off[i] + len[i];
        if (end > slots[sl[i]].bytes) { *detail = oxn_sat_kib(end - slots[sl[i]].bytes); return OXN_E_GEMM_BOUNDS_X + i; }
    }
    for (int i = 0; i < 3; i++)
        if (off[i] & 127u) { *detail = off[i]; return OXN_E_GEMM_ALIGN; }
    for (int i = 0; i < 2; i++)
        if (sl[i] == sl[2] && (uint64_t) off[i] < (uint64_t) off[2] + len[2] && (uint64_t) off[2] < (uint64_t) off[i] + len[i]) {
            *detail = (uint32_t) i; return OXN_E_GEMM_OVERLAP;
        }
    uint32_t cap = a[OXN_GEMM_VTCM_CAP];
    if (!cap || cap > vtcm_bytes) cap = vtcm_bytes;
    const uint32_t vmin = oxn_gemm_vtcm_min_flags(K, flags);
    if (cap < vmin) { *detail = vmin; return OXN_E_GEMM_VTCM_CAP; }
    *detail = d;
    return OXN_OK;
}

static inline int oxn_batch_check(const uint32_t * a, const struct oxn_slot_view * slots, uint32_t * detail) {
    if (!a || !slots || !detail) return OXN_E_BATCH_ARGS;
    *detail = 0;
    const uint32_t slot  = a[OXN_BATCH_CMD_SLOT];
    const uint32_t off   = a[OXN_BATCH_CMD_OFF];
    const uint32_t count = a[OXN_BATCH_COUNT];
    const uint32_t flags = a[OXN_BATCH_FLAGS];
    if (slot >= OXN_MAX_SLOTS || !slots[slot].bytes) { *detail = slot; return OXN_E_BATCH_ARGS; }
    if (off & 127u) { *detail = off; return OXN_E_BATCH_ARGS; }
    const uint32_t limit = flags & OXN_BATCH_F_FULL_PASS ? OXN_FULL_PASS_MAX : OXN_BATCH_MAX;
    if (!count || count > limit) { *detail = count; return OXN_E_BATCH_ARGS; }
    if (flags & ~OXN_BATCH_F_KNOWN) { *detail = flags; return OXN_E_BATCH_ARGS; }
    if ((flags & OXN_BATCH_F_VTCM_FFN) && (count != 2u || flags != OXN_BATCH_F_VTCM_FFN))
        return OXN_E_BATCH_ARGS;
    if ((flags & OXN_BATCH_F_MULTI_FFN) &&
        (flags != OXN_BATCH_F_MULTI_FFN || count < 4u || (count & 1u)))
        return OXN_E_BATCH_ARGS;
    /* UDMA reads a whole final 128-byte line even for odd counts. */
    const uint64_t bytes = ((uint64_t)count * sizeof(struct oxn_cmd) + 127u) & ~UINT64_C(127);
    if ((uint64_t) off + bytes > slots[slot].bytes) {
        *detail = oxn_sat_kib((uint64_t) off + bytes - slots[slot].bytes);
        return OXN_E_BATCH_ARGS;
    }
    return OXN_OK;
}

static inline const char * oxn_strerror(int e) {
    switch (e) {
        case OXN_OK:                return "ok";
        case OXN_E_PROTO_ARGS:      return "PROTO_ARGS: remote_arg count/size mismatch (host/skel ABI)";
        case OXN_E_PROTO_VER:       return "PROTO_VER: host and skel protocol versions differ";
        case OXN_E_BAD_OP:          return "BAD_OP: unknown op";
        case OXN_E_ALREADY_STARTED: return "ALREADY_STARTED: START twice";
        case OXN_E_NOT_STARTED:     return "NOT_STARTED: op before START";
        case OXN_E_RES_ACQUIRE:     return "RES_ACQUIRE: HAP_compute_res_acquire (VTCM+HMX) failed";
        case OXN_E_VTCM_PTR:        return "VTCM_PTR: no VTCM pointer from compute_res";
        case OXN_E_RES_CACHED:      return "RES_CACHED: HAP_compute_res_acquire_cached failed (resources not held)";
        case OXN_E_HMX_PROBE:       return "HMX_PROBE: HMX lock probe at START failed";
        case OXN_E_DMA_ALLOC:       return "DMA_ALLOC: DMA ring allocation failed";
        case OXN_E_POWER:           return "POWER: HAP_power_set failed";
        case OXN_E_RES_NOT_HELD:    return "RES_NOT_HELD: GEMM while VTCM/HMX not held";
        case OXN_E_RES_PEROP:       return "RES_PEROP: per-op acquire_cached failed (HMX/VTCM busy in another session?)";
        case OXN_E_MODE_ARGS:       return "MODE_ARGS: bad power or resource mode";
        case OXN_E_MMAP_ARGS:       return "MMAP_ARGS: bad slot, slot busy or bad size";
        case OXN_E_MMAP_FAIL:       return "MMAP_FAIL: HAP_mmap of the fd failed";
        case OXN_E_MUNMAP_ARGS:     return "MUNMAP_ARGS: slot not mapped";
        case OXN_E_MUNMAP_FAIL:     return "MUNMAP_FAIL: unmap API failed; slot remains owned";
        case OXN_E_GEMM_DIMS:       return "GEMM_DIMS: T/K/O zero, not a multiple of 32 or > 65536";
        case OXN_E_GEMM_SLOT_X:     return "GEMM_SLOT_X: X slot bad or not mapped";
        case OXN_E_GEMM_SLOT_W:     return "GEMM_SLOT_W: W slot bad or not mapped";
        case OXN_E_GEMM_SLOT_Y:     return "GEMM_SLOT_Y: Y slot bad or not mapped";
        case OXN_E_GEMM_BOUNDS_X:   return "GEMM_BOUNDS_X: X runs past its slot (detail KiB)";
        case OXN_E_GEMM_BOUNDS_W:   return "GEMM_BOUNDS_W: W runs past its slot (detail KiB)";
        case OXN_E_GEMM_BOUNDS_Y:   return "GEMM_BOUNDS_Y: Y runs past its slot (detail KiB)";
        case OXN_E_GEMM_ALIGN:      return "GEMM_ALIGN: operand offset not 128-byte aligned";
        case OXN_E_GEMM_OVERLAP:    return "GEMM_OVERLAP: Y overlaps X (0) or W (1)";
        case OXN_E_GEMM_VTCM_CAP:   return "GEMM_VTCM_CAP: VTCM cap below the R=C=1 minimum (detail bytes)";
        case OXN_E_GEMM_FLAGS:      return "GEMM_FLAGS: unknown flag bit or R/C override out of range";
        case OXN_E_HMX_LOCK:        return "HMX_LOCK: HAP_compute_res_hmx_lock failed in GEMM";
        case OXN_E_GEMM_KERNEL:     return "GEMM_KERNEL: kernel error (detail -1 dim, -2 vtcm, -3 dma ring, -4 align)";
        case OXN_E_DMATEST_ARGS:    return "DMATEST_ARGS: bad slot, bounds, size, alignment or overlap (detail: arg index)";
        case OXN_E_DMATEST_FAIL:    return "DMATEST_FAIL: DMA test kernel error (detail rc)";
        case OXN_E_K1_ARGS:         return "K1_ARGS: synthetic matvec bounds rejected";
        case OXN_E_K1_KERNEL:       return "K1_KERNEL: synthetic matvec worker failed";
        case OXN_E_BATCH_ARGS:      return "BATCH_ARGS: bad batch slot, bounds, count, flags, or sub-op";
        case OXN_E_ATTN_ARGS:       return "ATTN_ARGS: bad attention dims, slots, bounds, alignment, overlap, or flags";
        case OXN_E_ATTN_KERNEL:     return "ATTN_KERNEL: attention DSP kernel error";
        case OXN_E_DSA_ARGS:        return "DSA_ARGS: bad DSA dims, slots, bounds, alignment, overlap, or flags";
        case OXN_E_DSA_KERNEL:      return "DSA_KERNEL: DSA DSP kernel error";
        case OXN_E_VDRAFT_ARGS:     return "VDRAFT_ARGS: bad VTCM micro-drafter sub-op, slot, offset, bounds, or args";
        case OXN_E_VDRAFT_KERNEL:   return "VDRAFT_KERNEL: micro-drafter not loaded, CRC/magic mismatch, PEROP, or kernel error";
        case OXN_E_NEMO_MOE_ARGS:   return "NEMO_MOE_ARGS: bad Nemo MXFP4 MoE dims, slots, bounds, alignment, flags, or descriptors";
        case OXN_E_NEMO_MOE_KERNEL: return "NEMO_MOE_KERNEL: Nemo MXFP4 MoE DSP kernel failed";
        case OXN_E_NEMO_GDP_ARGS:   return "NEMO_GDP_ARGS: bad Nemo GDP dims, slots, bounds, alignment, overlap, flags, or VTCM";
        case OXN_E_NEMO_GDP_KERNEL: return "NEMO_GDP_KERNEL: Nemo GDP DSP kernel error";
        default:                    return (uint32_t) e >= 0x80000400u && (uint32_t) e < 0x80000600u
                                           ? "remote framework error (raw code retained)" : "unknown";
    }
}

#endif
