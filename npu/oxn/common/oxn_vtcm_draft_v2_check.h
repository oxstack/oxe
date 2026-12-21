/* SPDX-License-Identifier: MIT */
#ifndef OXN_VTCM_DRAFT_V2_CHECK_H
#define OXN_VTCM_DRAFT_V2_CHECK_H
#include "oxn_vtcm_draft_check.h"

/* OXVD02-B. Only the payload is DMA'd. Norm padding is resident only. */
#define VD2_ABI_VER 2u
#define VD2_H 2048u
#define VD2_D 512u
#define VD2_Q 8u
#define VD2_KV 2u
#define VD2_HD 64u
#define VD2_FF 1024u
#define VD2_V 12800u
#define VD2_WINDOW 512u
#define VD2_W(o, k) ((o) * (k) / 2u)
#define VD2_S(o, k) ((o) * (k) / 16u)
#define VD2_SIZE(o, k) (VD2_W(o, k) + VD2_S(o, k))
#define VD2_PROJ VD2_SIZE(VD2_D, VD2_H + VD2_D)
#define VD2_QKV VD2_SIZE((VD2_Q + 2 * VD2_KV) * VD2_HD, VD2_D)
#define VD2_O VD2_SIZE(VD2_D, VD2_D)
#define VD2_UP VD2_SIZE(VD2_FF, VD2_D)
#define VD2_LAYER (VD2_QKV + VD2_O + 2 * VD2_UP)
#define VD2_EMBED (VD2_PROJ + 2 * VD2_LAYER)
#define VD2_PACKED (VD2_EMBED + VD2_SIZE(VD2_V, VD2_D))
#define VD2_PAYLOAD (VD2_PACKED + 5 * VD2_D * 4)
#define VD2_KV_OFF (VD2_PACKED + 12288u)
#define VD2_SCRATCH (VD2_KV_OFF + 2 * 2 * VD2_KV * VD2_HD * VD2_WINDOW * 2)
#define VD2_MIN (VD2_SCRATCH + 524288u)
#define VD2_ASSERT(o, k, w, s)                                                                          \
    _Static_assert(VD2_W(o, k) == (w) && VD2_S(o, k) == (s), "INT4 group layout")
VD2_ASSERT(VD2_D, VD2_H + VD2_D, 655360, 81920);
VD2_ASSERT((VD2_Q + 2 * VD2_KV) * VD2_HD, VD2_D, 196608, 24576);
VD2_ASSERT(VD2_D, VD2_D, 131072, 16384);
VD2_ASSERT(VD2_FF, VD2_D, 262144, 32768);
VD2_ASSERT(VD2_D, VD2_FF, 262144, 32768);
VD2_ASSERT(VD2_V, VD2_D, 3276800, 409600);
_Static_assert(VD2_PACKED == 6340608 && VD2_PACKED % 128 == 0, "packed");
_Static_assert(VD2_PAYLOAD == 6350848 && VD2_MIN == 7401472, "payload and resident");
_Static_assert((8u << 20) - VD2_MIN == 964u * 1024, "headroom");

static inline int oxn_vdraft_v2_check(const uint32_t *a, const struct oxn_slot_view *slots,
                                      uint32_t bytes, uint32_t *detail) {
    if (!a || !slots || !detail)
        return OXN_E_VDRAFT_ARGS;
    const uint32_t op = a[OXN_VDRAFT_SUB], slot = a[OXN_VDRAFT_SLOT], off = a[OXN_VDRAFT_OFF];
    const uint32_t len = op == OXN_VDRAFT_LOAD ? VD2_PAYLOAD : VD2_H * 2;
    *detail = op;
    if (bytes < VD2_MIN)
        return OXN_E_VDRAFT_ARGS;
    if (op == OXN_VDRAFT_CRC || op == OXN_VDRAFT_RESET_KV || op == OXN_VDRAFT_REWIND_KV)
        return a[OXN_VDRAFT_FLAGS] ? OXN_E_VDRAFT_ARGS : OXN_OK;
    if (op != OXN_VDRAFT_LOAD && op != OXN_VDRAFT_STEP)
        return OXN_E_VDRAFT_ARGS;
    if (a[OXN_VDRAFT_FLAGS] !=
        (OXN_VDRAFT_F_INT4 | (op == OXN_VDRAFT_LOAD ? OXN_VDRAFT_F_CHECK_CRC : 0)))
        return OXN_E_VDRAFT_ARGS;
    if (slot >= OXN_MAX_SLOTS || (off & 127u) || a[OXN_VDRAFT_BYTES] != len ||
        (uint64_t)off + len > slots[slot].bytes)
        return OXN_E_VDRAFT_ARGS;
    if (op == OXN_VDRAFT_STEP &&
        (!a[OXN_VDRAFT_STEPS] || a[OXN_VDRAFT_STEPS] > 4 || a[OXN_VDRAFT_SEED_TOK] >= VD2_V))
        return OXN_E_VDRAFT_ARGS;
    return OXN_OK;
}

/* Reject forbidden -8 codes, non-positive/nonfinite half scales and nonfinite norms. */
static inline int vd2_valid(const uint8_t *p) {
    const uint32_t sizes[] = {VD2_PROJ, VD2_QKV, VD2_O,  VD2_UP, VD2_UP,
                              VD2_QKV,  VD2_O,   VD2_UP, VD2_UP, VD2_SIZE(VD2_V, VD2_D)};
    for (unsigned m = 0; m < 10; m++) {
        uint32_t w = sizes[m] / 9 * 8;
        for (uint32_t i = 0; i < w; i++)
            if (!(p[i] & 15) || !(p[i] >> 4))
                return 0;
        for (uint32_t i = w; i < sizes[m]; i += 2) {
            unsigned h = p[i] + 256u * p[i + 1];
            if (!h || h >= 0x7c00)
                return 0;
        }
        p += sizes[m];
    }
    for (unsigned i = 0; i < 5 * VD2_D; i++, p += 4)
        if ((p[3] & 127) == 127 && (p[2] & 128))
            return 0;
    return 1;
}
#endif
