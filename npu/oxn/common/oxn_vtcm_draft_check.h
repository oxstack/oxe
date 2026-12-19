/* SPDX-License-Identifier: MIT
 * oxn Phase 5F.2 100%-VTCM-resident INT8 micro-drafter (OXN_OP_VTCM_DRAFT = 26)
 * pre-op validation, layout offsets, and FNV-1a-32 helper shared by host and DSP.
 * Matches tools/vtcm_drafter_distill.py (OXVD01) byte-for-byte. Pure C, no SDK material.
 */
#ifndef OXN_VTCM_DRAFT_CHECK_H
#define OXN_VTCM_DRAFT_CHECK_H

#include <stdint.h>
#include "oxn_proto.h"
#include "oxn_check.h"

#define OXN_VDRAFT_MAGIC          0x5654434du /* "VTCM" */
#define OXN_VDRAFT_TAIL_MAGIC     0x31445658u /* "XVD1" */
#define OXN_VDRAFT_ABI_VER        1u

#define OXN_VDRAFT_H              3072u
#define OXN_VDRAFT_D              384u
#define OXN_VDRAFT_LAYERS         2u
#define OXN_VDRAFT_Q_HEADS        6u
#define OXN_VDRAFT_KV_HEADS       2u
#define OXN_VDRAFT_HEAD_DIM       64u
#define OXN_VDRAFT_QKV_OUT        640u        /* (6 + 2 * 2) * 64 */
#define OXN_VDRAFT_FF             1024u
#define OXN_VDRAFT_VOCAB          8192u
#define OXN_VDRAFT_WINDOW         512u
#define OXN_VDRAFT_MAX_STEPS      4u
#define OXN_VDRAFT_ROLLBACK_SLOTS OXN_VDRAFT_MAX_STEPS
#define OXN_VDRAFT_NORMS          5u
#define OXN_VDRAFT_TILE_O         32u
#define OXN_VDRAFT_TILE_K         4u

/* Matrix parameter counts & packed sizes (u8 [O/32][K/4][32][4] + f32 scale[O]). */
#define OXN_VDRAFT_PROJ_IN_K      (OXN_VDRAFT_H + OXN_VDRAFT_D)              /* 3456 */
#define OXN_VDRAFT_PROJ_IN_W      (OXN_VDRAFT_D * OXN_VDRAFT_PROJ_IN_K)      /* 1327104 */
#define OXN_VDRAFT_PROJ_IN_S      (OXN_VDRAFT_D * 4u)                        /* 1536 */
#define OXN_VDRAFT_QKV_W          (OXN_VDRAFT_QKV_OUT * OXN_VDRAFT_D)        /* 245760 */
#define OXN_VDRAFT_QKV_S          (OXN_VDRAFT_QKV_OUT * 4u)                  /* 2560 */
#define OXN_VDRAFT_OPROJ_W        (OXN_VDRAFT_D * OXN_VDRAFT_D)              /* 147456 */
#define OXN_VDRAFT_OPROJ_S        (OXN_VDRAFT_D * 4u)                        /* 1536 */
#define OXN_VDRAFT_FFUP_W         (OXN_VDRAFT_FF * OXN_VDRAFT_D)             /* 393216 */
#define OXN_VDRAFT_FFUP_S         (OXN_VDRAFT_FF * 4u)                       /* 4096 */
#define OXN_VDRAFT_FFDN_W         (OXN_VDRAFT_D * OXN_VDRAFT_FF)             /* 393216 */
#define OXN_VDRAFT_FFDN_S         (OXN_VDRAFT_D * 4u)                        /* 1536 */
#define OXN_VDRAFT_EMB_W          (OXN_VDRAFT_VOCAB * OXN_VDRAFT_D)          /* 3145728 */
#define OXN_VDRAFT_EMB_S          (OXN_VDRAFT_VOCAB * 4u)                    /* 32768 */

#define OXN_VDRAFT_MATRIX_PARAMS  6832128u
#define OXN_VDRAFT_PACKED_BYTES   6885888u    /* MATRIX_PARAMS + 53760 scale bytes */
#define OXN_VDRAFT_NORM_BYTES     (OXN_VDRAFT_NORMS * OXN_VDRAFT_D * 4u)     /* 7680 */
#define OXN_VDRAFT_NORM_PAD_BYTES 8192u       /* padded to 8 KiB in VTCM */
#define OXN_VDRAFT_PAYLOAD_BYTES  (OXN_VDRAFT_PACKED_BYTES + OXN_VDRAFT_NORM_BYTES) /* 6893568 */
#define OXN_VDRAFT_TARGET_H_BYTES (OXN_VDRAFT_H * 2u)                        /* 6144 */
#define OXN_VDRAFT_KV_BYTES       524288u     /* 2 layers * 2 hk * (K_T + V) * 64 * 512 * 2 */
#define OXN_VDRAFT_SCRATCH_BYTES  524288u     /* RoPE + header + activation + logits + reduction */
#define OXN_VDRAFT_VTCM_MIN_BYTES (OXN_VDRAFT_PACKED_BYTES + OXN_VDRAFT_NORM_PAD_BYTES + OXN_VDRAFT_KV_BYTES + OXN_VDRAFT_SCRATCH_BYTES) /* 7942656 */

/* Exact byte offsets inside the OXVD01 payload (0..6,893,568). */
#define OXN_VDRAFT_OFF_PROJ_IN_W  0u
#define OXN_VDRAFT_OFF_PROJ_IN_S  (OXN_VDRAFT_OFF_PROJ_IN_W + OXN_VDRAFT_PROJ_IN_W)
#define OXN_VDRAFT_OFF_L0_QKV_W   (OXN_VDRAFT_OFF_PROJ_IN_S + OXN_VDRAFT_PROJ_IN_S)
#define OXN_VDRAFT_OFF_L0_QKV_S   (OXN_VDRAFT_OFF_L0_QKV_W + OXN_VDRAFT_QKV_W)
#define OXN_VDRAFT_OFF_L0_OPR_W   (OXN_VDRAFT_OFF_L0_QKV_S + OXN_VDRAFT_QKV_S)
#define OXN_VDRAFT_OFF_L0_OPR_S   (OXN_VDRAFT_OFF_L0_OPR_W + OXN_VDRAFT_OPROJ_W)
#define OXN_VDRAFT_OFF_L0_FFU_W   (OXN_VDRAFT_OFF_L0_OPR_S + OXN_VDRAFT_OPROJ_S)
#define OXN_VDRAFT_OFF_L0_FFU_S   (OXN_VDRAFT_OFF_L0_FFU_W + OXN_VDRAFT_FFUP_W)
#define OXN_VDRAFT_OFF_L0_FFD_W   (OXN_VDRAFT_OFF_L0_FFU_S + OXN_VDRAFT_FFUP_S)
#define OXN_VDRAFT_OFF_L0_FFD_S   (OXN_VDRAFT_OFF_L0_FFD_W + OXN_VDRAFT_FFDN_W)
#define OXN_VDRAFT_OFF_L1_QKV_W   (OXN_VDRAFT_OFF_L0_FFD_S + OXN_VDRAFT_FFDN_S)
#define OXN_VDRAFT_OFF_L1_QKV_S   (OXN_VDRAFT_OFF_L1_QKV_W + OXN_VDRAFT_QKV_W)
#define OXN_VDRAFT_OFF_L1_OPR_W   (OXN_VDRAFT_OFF_L1_QKV_S + OXN_VDRAFT_QKV_S)
#define OXN_VDRAFT_OFF_L1_OPR_S   (OXN_VDRAFT_OFF_L1_OPR_W + OXN_VDRAFT_OPROJ_W)
#define OXN_VDRAFT_OFF_L1_FFU_W   (OXN_VDRAFT_OFF_L1_OPR_S + OXN_VDRAFT_OPROJ_S)
#define OXN_VDRAFT_OFF_L1_FFU_S   (OXN_VDRAFT_OFF_L1_FFU_W + OXN_VDRAFT_FFUP_W)
#define OXN_VDRAFT_OFF_L1_FFD_W   (OXN_VDRAFT_OFF_L1_FFU_S + OXN_VDRAFT_FFUP_S)
#define OXN_VDRAFT_OFF_L1_FFD_S   (OXN_VDRAFT_OFF_L1_FFD_W + OXN_VDRAFT_FFDN_W)
#define OXN_VDRAFT_OFF_EMB_W      (OXN_VDRAFT_OFF_L1_FFD_S + OXN_VDRAFT_FFDN_S)
#define OXN_VDRAFT_OFF_EMB_S      (OXN_VDRAFT_OFF_EMB_W + OXN_VDRAFT_EMB_W)
#define OXN_VDRAFT_OFF_NORMS      (OXN_VDRAFT_OFF_EMB_S + OXN_VDRAFT_EMB_S) /* 6885888 */

#define OXN_VDRAFT_OFF_KV         (OXN_VDRAFT_PACKED_BYTES + OXN_VDRAFT_NORM_PAD_BYTES) /* 6894080 */
#define OXN_VDRAFT_OFF_SCRATCH    (OXN_VDRAFT_OFF_KV + OXN_VDRAFT_KV_BYTES)             /* 7418368 */

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(OXN_VDRAFT_OFF_NORMS == OXN_VDRAFT_PACKED_BYTES, "vdraft packed bytes mismatch");
_Static_assert(OXN_VDRAFT_OFF_NORMS + OXN_VDRAFT_NORM_BYTES == OXN_VDRAFT_PAYLOAD_BYTES, "vdraft payload bytes mismatch");
_Static_assert(OXN_VDRAFT_OFF_SCRATCH + OXN_VDRAFT_SCRATCH_BYTES == OXN_VDRAFT_VTCM_MIN_BYTES, "vdraft vtcm size mismatch");
_Static_assert(OXN_VDRAFT_VTCM_MIN_BYTES == 7942656u, "vdraft vtcm min bytes");
_Static_assert((OXN_VDRAFT_PAYLOAD_BYTES & 127u) == 0u, "vdraft payload 128B aligned");
_Static_assert((OXN_VDRAFT_TARGET_H_BYTES & 127u) == 0u, "vdraft target_h 128B aligned");
#endif

static inline uint32_t oxn_vdraft_fnv1a32(const uint8_t * data, uint32_t len) {
    uint32_t h = 2166136261u;
    for (uint32_t i = 0u; i < len; ++i) {
        h ^= (uint32_t)data[i];
        h *= 16777619u;
    }
    return h;
}

/* Shared pre-op validation for OXN_OP_VTCM_DRAFT = 26 (host and DSP).
 * Returns OXN_OK or OXN_E_VDRAFT_ARGS with failing value in *detail. */
static inline int oxn_vdraft_check(const uint32_t * a, const struct oxn_slot_view * slots,
                                   uint32_t vtcm_bytes, uint32_t * detail) {
    if (!a || !slots || !detail) return OXN_E_VDRAFT_ARGS;
    *detail = 0u;

    const uint32_t sub   = a[OXN_VDRAFT_SUB];
    const uint32_t slot  = a[OXN_VDRAFT_SLOT];
    const uint32_t off   = a[OXN_VDRAFT_OFF];
    const uint32_t bytes = a[OXN_VDRAFT_BYTES];
    const uint32_t steps = a[OXN_VDRAFT_STEPS];
    const uint32_t seed  = a[OXN_VDRAFT_SEED_TOK];
    const uint32_t flags = a[OXN_VDRAFT_FLAGS];

    if (sub == OXN_VDRAFT_LOAD) {
        if (flags & ~OXN_VDRAFT_F_CHECK_CRC) { *detail = flags; return OXN_E_VDRAFT_ARGS; }
    } else if (flags != 0u) {
        *detail = flags;
        return OXN_E_VDRAFT_ARGS;
    }
    if (vtcm_bytes < OXN_VDRAFT_VTCM_MIN_BYTES) {
        *detail = OXN_VDRAFT_VTCM_MIN_BYTES;
        return OXN_E_VDRAFT_ARGS;
    }

    switch (sub) {
        case OXN_VDRAFT_LOAD:
            if (slot >= OXN_MAX_SLOTS || !slots[slot].bytes) { *detail = slot; return OXN_E_VDRAFT_ARGS; }
            if (off & 127u) { *detail = off; return OXN_E_VDRAFT_ARGS; }
            if (bytes != OXN_VDRAFT_PAYLOAD_BYTES) { *detail = bytes; return OXN_E_VDRAFT_ARGS; }
            if ((uint64_t)off + (uint64_t)bytes > (uint64_t)slots[slot].bytes) {
                *detail = oxn_sat_kib((uint64_t)off + (uint64_t)bytes - (uint64_t)slots[slot].bytes);
                return OXN_E_VDRAFT_ARGS;
            }
            return OXN_OK;

        case OXN_VDRAFT_RESET_KV:
        case OXN_VDRAFT_REWIND_KV:
        case OXN_VDRAFT_CRC:
            return OXN_OK;

        case OXN_VDRAFT_STEP:
            if (slot >= OXN_MAX_SLOTS || !slots[slot].bytes) { *detail = slot; return OXN_E_VDRAFT_ARGS; }
            if (off & 127u) { *detail = off; return OXN_E_VDRAFT_ARGS; }
            if (bytes != OXN_VDRAFT_TARGET_H_BYTES) { *detail = bytes; return OXN_E_VDRAFT_ARGS; }
            if ((uint64_t)off + (uint64_t)bytes > (uint64_t)slots[slot].bytes) {
                *detail = oxn_sat_kib((uint64_t)off + (uint64_t)bytes - (uint64_t)slots[slot].bytes);
                return OXN_E_VDRAFT_ARGS;
            }
            if (steps == 0u || steps > OXN_VDRAFT_MAX_STEPS) { *detail = steps; return OXN_E_VDRAFT_ARGS; }
            if (seed >= OXN_VDRAFT_VOCAB) { *detail = seed; return OXN_E_VDRAFT_ARGS; }
            return OXN_OK;

        default:
            *detail = sub;
            return OXN_E_VDRAFT_ARGS;
    }
}

#endif /* OXN_VTCM_DRAFT_CHECK_H */
