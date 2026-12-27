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
    OXN_MOE_W_W4A8_GROUPED   = 8u,  /* 32x32 nibbles + Q7 affine coefficients per group, then strip scale and bias */
    OXN_MOE_W_W4A8       = 7u,  /* Wave 12 W4A8  (512 B nibbles / 32x32 tile + 256 B f32 scales & i32 bias / strip) */
};

/* Flags (a[13]) */
#define OXN_MOE_F_FULL             0u  /* gate + up + SwiGLU + down -> Y[R_e*32, K] */
#define OXN_MOE_F_GATE_ONLY        1u  /* probe/test: gate only -> Y[R_e*32, FF] */
#define OXN_MOE_F_PER_EXPERT_WSLOT 2u  /* high 16 bits of desc.r_tiles carry per-expert w_slot */
#define OXN_MOE_F_GATHER_ROWS      4u  /* W9-1: X is row-major fp16 [T, K]; desc.x_off -> u16 tok_idx[R_e*32] in d_slot */
#define OXN_MOE_F_YCOL             8u  /* Down Y tiles [K/32][R_e], per descriptor */
#define OXN_MOE_F_KNOWN            (OXN_MOE_F_GATE_ONLY | OXN_MOE_F_PER_EXPERT_WSLOT | OXN_MOE_F_GATHER_ROWS | OXN_MOE_F_YCOL)

/* Sentinel token index in u16 tok_idx[R_e*32] for OXN_MOE_F_GATHER_ROWS: emits exact 0.0 row without DDR read. */
#define OXN_MOE_GATHER_PAD         0xffffu

/* Per-expert descriptor (16 bytes, array of E entries in desc_slot + desc_off).
 * When OXN_MOE_F_PER_EXPERT_WSLOT is clear: r_tiles is R_e (1..16) and w_off is relative to a[2]/a[3].
 * When OXN_MOE_F_PER_EXPERT_WSLOT is set:   low 16 bits = R_e (1..16), high 16 bits = w_slot (0..31),
 *                                           and w_off is relative to slot[w_slot].va (a[3] ignored).
 * When OXN_MOE_F_GATHER_ROWS is clear:      x_off is byte offset from x_base to pre-tiled X [R_e][K/32], 128B aligned.
 * When OXN_MOE_F_GATHER_ROWS is set:        x_base is shared row-major fp16 [T, K]; x_off is 64B-aligned byte offset
 *                                           from desc_ddr (d_slot + d_off) to uint16_t tok_idx[R_e * 32] (R_e * 64 B);
 *                                           optional host-side fp32 routing weights may live elsewhere in d_slot. */
struct oxn_moe_desc {
    uint32_t x_off;    /* pre-tiled X byte offset (128B aligned), or tok_idx byte offset in d_slot (64B aligned) */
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

static inline int oxn_moe_is_w4a8(uint32_t kind) {
    return kind == OXN_MOE_W_W4A8 || kind == OXN_MOE_W_W4A8_GROUPED;
}

static inline uint32_t oxn_moe_kind_valid(uint32_t kind) {
    return kind == OXN_MOE_LUT4_IQ4_XS || kind == OXN_MOE_LUT4_IQ3_S ||
           kind == OXN_MOE_LUT4_IQ3_XXS || kind == OXN_MOE_Q4K_8X8 ||
           kind == OXN_MOE_Q5K_8X8 || kind == OXN_MOE_Q6K_8X8 ||
           oxn_moe_is_w4a8(kind);
}

/* Bytes for 32 output rows across K columns (K multiple of 256 for k-quants/LUT4, multiple of 64 for W4A8) */
static inline uint32_t oxn_moe_strip32_bytes(uint32_t kind, uint32_t K) {
    if (kind == OXN_MOE_W_W4A8_GROUPED) return (K / 32u) * (K == 512u ? 768u : 640u) + 256u;
    if (kind == OXN_MOE_W_W4A8) {
        return (K / 32u) * 512u + 256u; /* (K/32) x 512 B packed int4 croutons + 128 B f32 scales + 128 B i32 bias */
    }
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

static inline uint32_t oxn_moe_au2048(uint32_t v) { return (v + 2047u) & ~2047u; }

/* Wave 13A W4A8 VTCM planner (zero swiglu_tmp, packed 128B/r64 FP16 scales, adaptive gbuf/raw_buf overlay):
 *   8192 B hdr (256 B 2-vec vlut16 sigmoid LUTs + 1024 B amax_part + 2048 B idx_buf[2] + 4096 B descs)
 *   + (dbl_abuf ? 2 : 1) * (act_ub + act_sc_pa) + (overlay_rg ? max(raw_buf, gbuf_quad) : raw_buf + gbuf_quad)
 *   + mid_ub + mid_sc_pa + 2*sbuf + 2*wbuf + 3*wt_sc_hf + 2*wt_bias2(512B/col) + 2*out_slot + 2*obuf */
static inline uint64_t oxn_moe_ffn_vtcm_need_w4a8_ex(uint32_t kind, uint32_t K, uint32_t FF,
                                                     uint32_t R_cap, uint32_t C_gu, uint32_t C_dn,
                                                     int dbl_abuf, int overlay_rg) {
    const uint32_t r64_cap  = (R_cap + 1u) >> 1;
    const uint32_t nkt_k    = K / 32u;
    const uint32_t nkt_ff   = FF / 32u;
    const uint32_t c_max    = C_dn > C_gu ? C_dn : C_gu;
    const uint32_t gu_strip = oxn_moe_strip32_bytes(kind, K);
    const uint32_t dn_strip = oxn_moe_strip32_bytes(kind, FF);
    const uint32_t act_ub   = oxn_moe_au2048(r64_cap * nkt_k * 2048u);
    const uint32_t raw_row  = ((2u * K) & 4095u) == 0u ? (2u * K + 128u) : (2u * K);
    const uint32_t raw_sz   = oxn_moe_au2048(R_cap * 32u * raw_row);
    const uint32_t gbuf_sz  = oxn_moe_au2048(r64_cap * (nkt_ff * 4096u + 2048u));
    const uint64_t rg_sz    = overlay_rg
        ? (uint64_t)(raw_sz > gbuf_sz ? raw_sz : gbuf_sz)
        : ((uint64_t)raw_sz + (uint64_t)gbuf_sz);
    const uint32_t mid_ub   = oxn_moe_au2048(r64_cap * nkt_ff * 2048u);
    const uint32_t s_max    = (C_gu * gu_strip > C_dn * dn_strip) ? (C_gu * gu_strip) : (C_dn * dn_strip);
    const uint32_t s_blk_sz = oxn_moe_au2048(s_max + 128u);
    const uint32_t w_gu     = C_gu * nkt_k * 1024u;
    const uint32_t w_dn     = C_dn * nkt_ff * 1024u;
    const uint32_t w_blk_sz = oxn_moe_au2048(w_gu > w_dn ? w_gu : w_dn);
    const uint32_t sc_sz    = oxn_moe_au2048(c_max * 128u);
    const uint32_t bias2_sz = oxn_moe_au2048(c_max * 512u);
    const uint32_t out_slot = oxn_moe_au2048(2u * r64_cap * c_max * 2048u);
    const uint32_t o_blk_sz = oxn_moe_au2048(R_cap * c_max * 2048u);
    const uint64_t n_act    = dbl_abuf ? 2ull : 1ull;
    return 8192ull
         + n_act * (uint64_t)act_ub
         + rg_sz + (uint64_t)mid_ub
         + 2ull * s_blk_sz + 2ull * w_blk_sz
         + 3ull * sc_sz + 2ull * bias2_sz
         + 2ull * out_slot + 2ull * o_blk_sz;
}

static inline uint64_t oxn_moe_ffn_vtcm_need_w4a8(uint32_t kind, uint32_t K, uint32_t FF,
                                                  uint32_t R_cap, uint32_t C_gu, uint32_t C_dn,
                                                  int dbl_abuf) {
    return oxn_moe_ffn_vtcm_need_w4a8_ex(kind, K, FF, R_cap, C_gu, C_dn, dbl_abuf, 1);
}

/* Exact VTCM bytes needed by oxn_moe_ffn_run for (K, FF, gate_kind, down_kind, R_cap, C_gu, C_dn, flags, dbl_abuf).
 * Matches Wave 11A oxn_moe_ffn.c layout:
 *   8192 B hdr + act_bytes + gbuf + max(ubuf, 2*obuf) + 2*sbuf + 2*wbuf,
 * where ubuf and obuf[0..1] have disjoint lifetimes and share one overlaid region! */
static inline uint64_t oxn_moe_ffn_vtcm_need_ex(uint32_t K, uint32_t FF, uint32_t gate_kind, uint32_t down_kind,
                                                uint32_t R_cap, uint32_t C_gu, uint32_t C_dn,
                                                uint32_t flags, int dbl_abuf) {
    if (oxn_moe_is_w4a8(gate_kind) || oxn_moe_is_w4a8(down_kind)) {
        return oxn_moe_ffn_vtcm_need_w4a8(gate_kind, K, FF, R_cap, C_gu, C_dn, dbl_abuf);
    }
    const uint32_t nkt_k  = K / 32u;
    const uint32_t nkt_ff = FF / 32u;
    const uint32_t gu_strip = oxn_moe_strip32_bytes(gate_kind, K);
    const uint32_t dn_strip = oxn_moe_strip32_bytes(down_kind, FF);
    const uint32_t a_blk_sz  = oxn_moe_au2048(R_cap * nkt_k * 2048u);
    const uint32_t gu_act_sz = oxn_moe_au2048(R_cap * nkt_ff * 2048u);
    const uint32_t s_max     = (C_gu * gu_strip > C_dn * dn_strip) ? (C_gu * gu_strip) : (C_dn * dn_strip);
    const uint32_t s_blk_sz  = oxn_moe_au2048(s_max + 128u);
    const uint32_t w_gu      = C_gu * nkt_k * 2048u;
    const uint32_t w_dn      = C_dn * nkt_ff * 2048u;
    const uint32_t w_blk_sz  = oxn_moe_au2048(w_gu > w_dn ? w_gu : w_dn);
    const uint32_t o_blk_sz  = oxn_moe_au2048(R_cap * (C_dn > C_gu ? C_dn : C_gu) * 2048u);
    const uint64_t uo_blk_sz = (2ull * o_blk_sz > (uint64_t)gu_act_sz) ? (2ull * o_blk_sz) : (uint64_t)gu_act_sz;
    const uint64_t act_bytes = (flags & OXN_MOE_F_GATHER_ROWS)
        ? ((dbl_abuf ? 3ull : 2ull) * a_blk_sz) /* abuf[0..1] + raw_buf, or abuf[0] + raw_buf */
        : ((dbl_abuf ? 2ull : 1ull) * a_blk_sz);
    return 8192ull + act_bytes + (uint64_t)gu_act_sz + uo_blk_sz + 2ull * s_blk_sz + 2ull * w_blk_sz;
}

static inline uint64_t oxn_moe_ffn_vtcm_need(uint32_t K, uint32_t FF, uint32_t gate_kind, uint32_t down_kind,
                                             uint32_t R_cap, uint32_t C_gu, uint32_t flags, int dbl_abuf) {
    const uint32_t nkt_k = K / 32u;
    const uint32_t C_dn  = (K >= 512u && FF <= 512u && nkt_k >= 16u) ? 16u
                         : (nkt_k < 4u ? nkt_k : 4u);
    return oxn_moe_ffn_vtcm_need_ex(K, FF, gate_kind, down_kind, R_cap, C_gu, C_dn, flags, dbl_abuf);
}

static inline uint64_t oxn_moe_ffn_vtcm_min(uint32_t K, uint32_t FF, uint32_t gate_kind, uint32_t down_kind,
                                            uint32_t flags) {
    const uint32_t nkt_ff = FF / 32u;
    const uint32_t nkt_k  = K / 32u;
    const uint32_t c_min  = nkt_ff < 4u ? nkt_ff : 4u;
    if (oxn_moe_is_w4a8(gate_kind) || oxn_moe_is_w4a8(down_kind)) {
        const uint32_t c_dn_min = nkt_k < 4u ? nkt_k : 4u;
        return oxn_moe_ffn_vtcm_need_w4a8(gate_kind, K, FF, 1u, c_min, c_dn_min, 0);
    }
    return oxn_moe_ffn_vtcm_need(K, FF, gate_kind, down_kind, 1u, c_min, flags, 0);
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
    const int is_w4a8 = (oxn_moe_is_w4a8(gk) || oxn_moe_is_w4a8(dk));
    const uint32_t dim_align = is_w4a8 ? 64u : 256u;
    if (!K || (K % dim_align) || K > 4096u || !FF || (FF % dim_align) || FF > 4096u ||
        !E || E > 256u || !oxn_moe_kind_valid(gk) || !oxn_moe_kind_valid(dk) ||
        (is_w4a8 && gk != dk) ||
        ((flags & OXN_MOE_F_YCOL) && (flags & OXN_MOE_F_GATE_ONLY)) ||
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
    const uint64_t vtcm_min = oxn_moe_ffn_vtcm_min(K, FF, gk, dk, flags);
    if (vtcm < (4u << 20) || (uint64_t)vtcm < vtcm_min) {
        *detail = (vtcm_min > 0xffffffffull) ? 0xffffffffu : (uint32_t)vtcm_min;
        return OXN_E_GEMM_VTCM_CAP;
    }
    return 0;
}

#endif /* OXN_MOE_CHECK_H */
