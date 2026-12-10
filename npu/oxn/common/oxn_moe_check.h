/* SPDX-License-Identifier: MIT
 * Fused routed-MoE FFN (gate + up + HVX SwiGLU + down) wire contract (OXN_OP_MOE_FFN = 15).
 * Supports native block_lut4_r4 (IQ4_XS, IQ3_S, IQ3_XXS), Q4_K_8x8, Q5_K_8x8, and Q6_K_8x8 directly
 * in the exact gate|up|down sidecar layout with variable padded row tiles R_e per expert.
 */
#ifndef OXN_MOE_CHECK_H
#define OXN_MOE_CHECK_H

#include <stddef.h>
#include <stdint.h>
#include "oxn_proto.h"
#include "oxn_check.h"

#define OXN_OP_MOE_FFN      15u
#define OXN_MOE_NARGS       14

/* Expert weight format kinds (gate_kind / down_kind) */
enum oxn_moe_kind {
    OXN_MOE_LUT4_IQ4_XS  = 0u,  /* block_lut4_r4 (560 B / 4 rows x 256 K) */
    OXN_MOE_LUT4_IQ3_S   = 1u,  /* block_lut4_r4 (560 B / 4 rows x 256 K) */
    OXN_MOE_LUT4_IQ3_XXS = 2u,  /* block_lut4_r4 (560 B / 4 rows x 256 K) */
    OXN_MOE_Q4K_8X8      = 4u,  /* block_q4_Kx8  (1152 B / 8 rows x 256 K) */
    OXN_MOE_Q5K_8X8      = 5u,  /* block_q5_Kx8  (1408 B / 8 rows x 256 K) */
    OXN_MOE_Q6K_8X8      = 6u,  /* block_q6_Kx8  (1680 B / 8 rows x 256 K) */
};

/* Flags (a[13]) */
#define OXN_MOE_F_FULL             0u  /* gate + up + SwiGLU + down -> Y[R_e*32, K] */
#define OXN_MOE_F_GATE_ONLY        1u  /* probe/test: gate only -> Y[R_e*32, FF] */
#define OXN_MOE_F_PER_EXPERT_WSLOT 2u  /* high 16 bits of desc.r_tiles carry per-expert w_slot */
#define OXN_MOE_F_KNOWN            (OXN_MOE_F_GATE_ONLY | OXN_MOE_F_PER_EXPERT_WSLOT)

/* Per-expert descriptor (16 bytes, array of E entries in desc_slot + desc_off).
 * When OXN_MOE_F_PER_EXPERT_WSLOT is clear: r_tiles is R_e (1..16) and w_off is relative to a[2]/a[3].
 * When OXN_MOE_F_PER_EXPERT_WSLOT is set:   low 16 bits = R_e (1..16), high 16 bits = w_slot (0..31),
 *                                           and w_off is relative to slot[w_slot].va (a[3] ignored). */
struct oxn_moe_desc {
    uint32_t x_off;    /* byte offset from x_base to expert X tiles [R_e][K/32], 128B aligned */
    uint32_t w_off;    /* byte offset from w_base (or slot[w_slot].va) to [gate|up|down], 128B aligned */
    uint32_t y_off;    /* byte offset from y_base to expert Y tiles [R_e][O/32], 128B aligned */
    uint32_t r_tiles;  /* padded row tiles R_e = ceil(T_e / 32), 1..16 (plus optional w_slot << 16) */
};

static inline uint32_t oxn_moe_desc_rtiles(uint32_t raw, uint32_t flags) {
    return (flags & OXN_MOE_F_PER_EXPERT_WSLOT) ? (raw & 0xffffu) : raw;
}
static inline uint32_t oxn_moe_desc_wslot(uint32_t raw, uint32_t flags, uint32_t fallback_slot) {
    return (flags & OXN_MOE_F_PER_EXPERT_WSLOT) ? (raw >> 16) : fallback_slot;
}

static inline uint32_t oxn_moe_kind_valid(uint32_t kind) {
    return kind == OXN_MOE_LUT4_IQ4_XS || kind == OXN_MOE_LUT4_IQ3_S ||
           kind == OXN_MOE_LUT4_IQ3_XXS || kind == OXN_MOE_Q4K_8X8 ||
           kind == OXN_MOE_Q5K_8X8 || kind == OXN_MOE_Q6K_8X8;
}

/* Bytes for 32 output rows across K columns (K multiple of 256) */
static inline uint32_t oxn_moe_strip32_bytes(uint32_t kind, uint32_t K) {
    const uint32_t nb = K / 256u;
    switch (kind) {
        case OXN_MOE_LUT4_IQ4_XS:
        case OXN_MOE_LUT4_IQ3_S:
        case OXN_MOE_LUT4_IQ3_XXS:
            return 8u * nb * 560u;    /* 8 groups of 4 rows */
        case OXN_MOE_Q4K_8X8:
            return 4u * nb * 1152u;   /* 4 groups of 8 rows */
        case OXN_MOE_Q5K_8X8:
            return 4u * nb * 1408u;   /* 4 groups of 8 rows */
        case OXN_MOE_Q6K_8X8:
            return 4u * nb * 1680u;   /* 4 groups of 8 rows */
        default:
            return 0u;
    }
}

static inline size_t oxn_moe_matrix_bytes(uint32_t kind, uint32_t O, uint32_t K) {
    return (size_t)(O / 32u) * oxn_moe_strip32_bytes(kind, K);
}

/* a[]:
 *  0: x_slot, 1: x_off
 *  2: w_slot, 3: w_off
 *  4: y_slot, 5: y_off
 *  6: d_slot, 7: d_off
 *  8: K (multiple of 256, e.g. 2048)
 *  9: FF (multiple of 256, e.g. 512)
 * 10: E (1..256)
 * 11: gate_kind
 * 12: down_kind
 * 13: flags (0 = full, 1 = gate_only)
 */
static inline int oxn_moe_ffn_check(const uint32_t *a, const struct oxn_slot_view *s,
                                    uint32_t vtcm, uint32_t *detail) {
    if (!a || !s || !detail) return OXN_E_GEMM_DIMS;
    *detail = 0;
    const uint32_t K = a[8], FF = a[9], E = a[10];
    const uint32_t gk = a[11], dk = a[12], flags = a[13];
    if (!K || (K % 256u) || K > 4096u || !FF || (FF % 256u) || FF > 4096u ||
        !E || E > 256u || !oxn_moe_kind_valid(gk) || !oxn_moe_kind_valid(dk) ||
        (flags & ~OXN_MOE_F_KNOWN) != 0u) {
        *detail = K;
        return OXN_E_GEMM_DIMS;
    }
    for (unsigned i = 0; i < 4; i++) {
        const uint32_t slot = a[2 * i], off = a[2 * i + 1];
        if (slot >= OXN_MAX_SLOTS || !s[slot].bytes) {
            *detail = slot;
            return OXN_E_GEMM_SLOT_X + (i < 3 ? i : 0);
        }
        if (off & 127u) {
            *detail = off;
            return OXN_E_GEMM_ALIGN;
        }
        if (off > s[slot].bytes) {
            *detail = off;
            return OXN_E_GEMM_BOUNDS_X + (i < 3 ? i : 0);
        }
    }
    const uint64_t desc_bytes = (uint64_t)E * sizeof(struct oxn_moe_desc);
    if (desc_bytes > s[a[6]].bytes - a[7]) {
        *detail = (uint32_t)desc_bytes;
        return OXN_E_GEMM_BOUNDS_X;
    }
    if (vtcm < (4u << 20)) {
        *detail = vtcm;
        return OXN_E_GEMM_VTCM_CAP;
    }
    return 0;
}

#endif /* OXN_MOE_CHECK_H */
