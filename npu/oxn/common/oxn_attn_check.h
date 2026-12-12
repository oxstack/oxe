/* SPDX-License-Identifier: MIT
 * oxn Wave 10 FlashAttention-2 (OXN_OP_ATTN = 19) pre-op validation & VTCM sizing,
 * shared by the host (oxn_host.c) and the Hexagon v73 DSP skel (oxn_entry.c, oxn_attn.c).
 * Pure C, no SDK material.
 */
#ifndef OXN_ATTN_CHECK_H
#define OXN_ATTN_CHECK_H

#include <stdint.h>
#include "oxn_proto.h"
#include "oxn_check.h"

#define OXN_ATTN_HEAD_DIM_SUPPORTED 128u
#define OXN_ATTN_BK                 128u
#define OXN_ATTN_KV_BLK_BYTES       32768u /* 128 * 128 * 2 = 16 HMX tiles (4 x 4) */

static inline uint32_t oxn_attn_au2048(uint32_t v) {
    return (v + 2047u) & ~2047u;
}

/* Working-set VTCM bytes excluding K/V weight storage (includes double-buffered Q_raw,
 * SP/PV tiles, FP32 O_acc, online softmax state, double-buffered O_out, optional gate_raw,
 * and 4*32 KiB double-buffered K/V raw DMA staging). */
static inline uint64_t oxn_attn_vtcm_work(uint32_t bq_tok, uint32_t gqa, uint32_t flags) {
    const uint64_t M     = (uint64_t)bq_tok * (uint64_t)gqa;
    const uint64_t R     = (M + 31ull) / 32ull;
    const uint64_t hdr       = 4096ull;
    const uint64_t q_raw_sz  = R * 8192ull;
    const uint64_t q_tile_sz = R * 8192ull;
    const uint64_t sp_sz     = R * 8192ull;
    const uint64_t pv_sz     = R * 8192ull;
    const uint64_t o_acc_sz  = R * 16384ull;
    const uint64_t ml_sz     = ((8ull * R * 128ull) + 2047ull) & ~2047ull;
    const uint64_t o_rows    = ((flags & OXN_ATTN_F_OUT_HMX_TILES) && bq_tok < 32u) ? 32ull : (uint64_t)bq_tok;
    const uint64_t o_out_sz  = ((o_rows * (uint64_t)gqa * 256ull) + 2047ull) & ~2047ull;
    const uint64_t gate_sz   = (flags & OXN_ATTN_F_GATED) ? q_raw_sz : 0ull;
    const uint64_t kv_stage  = 4ull * OXN_ATTN_KV_BLK_BYTES; /* k_raw[2] + v_raw[2] */
    return hdr + 2ull * q_raw_sz + q_tile_sz + 2ull * sp_sz + 2ull * pv_sz
         + o_acc_sz + ml_sz + 2ull * o_out_sz + gate_sz + kv_stage;
}

/* Minimum VTCM bytes for streaming KV mode (double-buffered k_wt[2] + v_wt[2]). */
static inline uint64_t oxn_attn_vtcm_stream_need(uint32_t bq_tok, uint32_t gqa, uint32_t flags) {
    return oxn_attn_vtcm_work(bq_tok, gqa, flags) + 4ull * OXN_ATTN_KV_BLK_BYTES;
}

/* VTCM bytes for whole-KV-head resident mode (all n_kblk K_wt + V_wt tiles in VTCM). */
static inline uint64_t oxn_attn_vtcm_resident_need(uint32_t bq_tok, uint32_t gqa, uint32_t flags, uint32_t n_kblk) {
    return oxn_attn_vtcm_work(bq_tok, gqa, flags) + 2ull * (uint64_t)n_kblk * OXN_ATTN_KV_BLK_BYTES;
}

/* Choose Bq_tok in {2, 4, 8, 16, 32, 64, 128, 256} (always even, always divides 32 or is a multiple of 32).
 * Returns 0 if even Bq_tok = 2 does not fit in vtcm_bytes. */
static inline uint32_t oxn_attn_choose_bq_tok(uint32_t gqa, uint32_t nq, uint32_t flags, uint32_t vtcm_bytes) {
    static const uint32_t cands[8] = { 256u, 128u, 64u, 32u, 16u, 8u, 4u, 2u };
    const uint32_t nq_up32 = (nq + 31u) & ~31u;

    /* Pass 1: exact multiple-of-32 rows with R a multiple of 4 (<= 12) for 100% 4-HVX balance,
     * falling back to R <= 8. */
    for (int i = 0; i < 8; i++) {
        const uint32_t b = cands[i];
        if (b > 32u && b > nq_up32) continue;
        const uint32_t m = b * gqa;
        if ((m & 31u) != 0u) continue;
        const uint32_t r = m >> 5;
        if (r == 0u || r > 12u || (r & 3u) != 0u) continue;
        if (oxn_attn_vtcm_stream_need(b, gqa, flags) <= (uint64_t)vtcm_bytes) return b;
    }
    for (int i = 0; i < 8; i++) {
        const uint32_t b = cands[i];
        if (b > 32u && b > nq_up32) continue;
        const uint32_t m = b * gqa;
        if ((m & 31u) != 0u) continue;
        const uint32_t r = m >> 5;
        if (r == 0u || r > 8u) continue;
        if (oxn_attn_vtcm_stream_need(b, gqa, flags) <= (uint64_t)vtcm_bytes) return b;
    }

    /* Pass 2: general GQA (e.g. odd/large GQA) with R <= 12. */
    for (int i = 3; i < 8; i++) {
        const uint32_t b = cands[i];
        const uint32_t r = (b * gqa + 31u) >> 5;
        if (r == 0u || r > 12u) continue;
        if (oxn_attn_vtcm_stream_need(b, gqa, flags) <= (uint64_t)vtcm_bytes) return b;
    }

    /* Pass 3: fallback for extreme GQA (up to 255) or small VTCM. */
    for (int i = 3; i < 8; i++) {
        const uint32_t b = cands[i];
        if (oxn_attn_vtcm_stream_need(b, gqa, flags) <= (uint64_t)vtcm_bytes) return b;
    }
    return 0u;
}

static inline int oxn_attn_ranges_overlap(uint32_t s0, uint32_t off0, uint64_t len0,
                                          uint32_t s1, uint32_t off1, uint64_t len1) {
    if (s0 != s1) return 0;
    return (uint64_t)off0 < (uint64_t)off1 + len1 && (uint64_t)off1 < (uint64_t)off0 + len0;
}

/* Pre-op validation for OXN_OP_ATTN = 19, shared by host and DSP.
 * Returns OXN_OK on success, or OXN_E_ATTN_ARGS with offending value in *detail. */
static inline int oxn_attn_check(const uint32_t * a, const struct oxn_slot_view * slots,
                                 uint32_t vtcm_bytes, uint32_t * detail) {
    if (!a || !slots || !detail) return OXN_E_ATTN_ARGS;
    *detail = 0;

    const uint32_t q_slot     = a[OXN_ATTN_Q_SLOT];
    const uint32_t q_off      = a[OXN_ATTN_Q_OFF];
    const uint32_t kv_slot    = a[OXN_ATTN_KV_SLOT];
    const uint32_t k_off      = a[OXN_ATTN_K_OFF];
    const uint32_t v_off      = a[OXN_ATTN_V_OFF];
    const uint32_t o_slot     = a[OXN_ATTN_O_SLOT];
    const uint32_t o_off      = a[OXN_ATTN_O_OFF];
    const uint32_t gate_off   = a[OXN_ATTN_GATE_OFF];
    const uint32_t nq         = a[OXN_ATTN_NQ_NKV] & 0xffffu;
    const uint32_t nkv        = a[OXN_ATTN_NQ_NKV] >> 16;
    const uint32_t hq         = a[OXN_ATTN_HEADS_POS0] & 0xffu;
    const uint32_t hkv        = (a[OXN_ATTN_HEADS_POS0] >> 8) & 0xffu;
    const uint32_t q_pos0     = a[OXN_ATTN_HEADS_POS0] >> 16;
    const uint32_t kv_stride  = a[OXN_ATTN_KV_STRIDE];
    const uint32_t scale_bits = a[OXN_ATTN_SCALE_BITS];
    const uint32_t flags      = a[OXN_ATTN_FLAGS];
    const uint32_t head_dim   = a[OXN_ATTN_HEAD_DIM];

    if (head_dim != OXN_ATTN_HEAD_DIM_SUPPORTED) { *detail = head_dim; return OXN_E_ATTN_ARGS; }
    if (nq == 0u)  { *detail = nq;  return OXN_E_ATTN_ARGS; }
    if (nkv == 0u) { *detail = nkv; return OXN_E_ATTN_ARGS; }
    if (hq == 0u || hkv == 0u || (hq % hkv) != 0u) { *detail = a[OXN_ATTN_HEADS_POS0]; return OXN_E_ATTN_ARGS; }
    if (flags & ~OXN_ATTN_F_KNOWN) { *detail = flags; return OXN_E_ATTN_ARGS; }
    if ((scale_bits & 0x7f800000u) == 0x7f800000u) { *detail = scale_bits; return OXN_E_ATTN_ARGS; }

    const int causal    = (flags & OXN_ATTN_F_CAUSAL) != 0u;
    const int gated     = (flags & OXN_ATTN_F_GATED) != 0u;
    const int out_tiles = (flags & OXN_ATTN_F_OUT_HMX_TILES) != 0u;

    if (causal && ((uint64_t)q_pos0 + (uint64_t)nq > (uint64_t)nkv)) {
        *detail = q_pos0 + nq;
        return OXN_E_ATTN_ARGS;
    }

    const uint64_t kv_head_min = (uint64_t)nkv * (uint64_t)head_dim;
    if ((uint64_t)kv_stride < kv_head_min || (kv_stride & 63u) != 0u) {
        *detail = kv_stride;
        return OXN_E_ATTN_ARGS;
    }

    if (q_slot >= OXN_MAX_SLOTS || !slots[q_slot].bytes)   { *detail = q_slot;  return OXN_E_ATTN_ARGS; }
    if (kv_slot >= OXN_MAX_SLOTS || !slots[kv_slot].bytes) { *detail = kv_slot; return OXN_E_ATTN_ARGS; }
    if (o_slot >= OXN_MAX_SLOTS || !slots[o_slot].bytes)   { *detail = o_slot;  return OXN_E_ATTN_ARGS; }

    if (q_off & 127u) { *detail = q_off; return OXN_E_ATTN_ARGS; }
    if (k_off & 127u) { *detail = k_off; return OXN_E_ATTN_ARGS; }
    if (v_off & 127u) { *detail = v_off; return OXN_E_ATTN_ARGS; }
    if (o_off & 127u) { *detail = o_off; return OXN_E_ATTN_ARGS; }
    if (gated && (gate_off & 127u)) { *detail = gate_off; return OXN_E_ATTN_ARGS; }

    const uint64_t q_bytes  = (uint64_t)nq * (uint64_t)hq * (uint64_t)head_dim * 2ull;
    const uint64_t kv_elems = (uint64_t)(hkv - 1u) * (uint64_t)kv_stride + kv_head_min;
    const uint64_t kv_bytes = kv_elems * 2ull;
    const uint64_t t_out    = out_tiles ? (((uint64_t)nq + 31ull) & ~31ull) : (uint64_t)nq;
    const uint64_t o_bytes  = t_out * (uint64_t)hq * (uint64_t)head_dim * 2ull;

    if ((uint64_t)q_off + q_bytes > slots[q_slot].bytes) {
        *detail = oxn_sat_kib((uint64_t)q_off + q_bytes - slots[q_slot].bytes);
        return OXN_E_ATTN_ARGS;
    }
    if (gated && ((uint64_t)gate_off + q_bytes > slots[q_slot].bytes)) {
        *detail = oxn_sat_kib((uint64_t)gate_off + q_bytes - slots[q_slot].bytes);
        return OXN_E_ATTN_ARGS;
    }
    if ((uint64_t)k_off + kv_bytes > slots[kv_slot].bytes) {
        *detail = oxn_sat_kib((uint64_t)k_off + kv_bytes - slots[kv_slot].bytes);
        return OXN_E_ATTN_ARGS;
    }
    if ((uint64_t)v_off + kv_bytes > slots[kv_slot].bytes) {
        *detail = oxn_sat_kib((uint64_t)v_off + kv_bytes - slots[kv_slot].bytes);
        return OXN_E_ATTN_ARGS;
    }
    if ((uint64_t)o_off + o_bytes > slots[o_slot].bytes) {
        *detail = oxn_sat_kib((uint64_t)o_off + o_bytes - slots[o_slot].bytes);
        return OXN_E_ATTN_ARGS;
    }

    if (oxn_attn_ranges_overlap(o_slot, o_off, o_bytes, q_slot, q_off, q_bytes)) {
        *detail = 0u;
        return OXN_E_ATTN_ARGS;
    }
    if (gated && oxn_attn_ranges_overlap(o_slot, o_off, o_bytes, q_slot, gate_off, q_bytes)) {
        *detail = 1u;
        return OXN_E_ATTN_ARGS;
    }
    if (oxn_attn_ranges_overlap(o_slot, o_off, o_bytes, kv_slot, k_off, kv_bytes)) {
        *detail = 2u;
        return OXN_E_ATTN_ARGS;
    }
    if (oxn_attn_ranges_overlap(o_slot, o_off, o_bytes, kv_slot, v_off, kv_bytes)) {
        *detail = 3u;
        return OXN_E_ATTN_ARGS;
    }

    const uint32_t gqa = hq / hkv;
    if (oxn_attn_choose_bq_tok(gqa, nq, flags, vtcm_bytes) == 0u) {
        const uint64_t vmin = oxn_attn_vtcm_stream_need(2u, gqa, flags);
        *detail = vmin > 0xffffffffull ? 0xffffffffu : (uint32_t)vmin;
        return OXN_E_ATTN_ARGS;
    }

    return OXN_OK;
}

#endif /* OXN_ATTN_CHECK_H */
