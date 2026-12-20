/* SPDX-License-Identifier: MIT
 * oxn Phase 5G DeepSeek Sparse Attention (OXN_OP_DSA = 25) pre-op validation & VTCM sizing,
 * shared by the host (oxn_host.c) and the Hexagon v73 DSP skel (oxn_entry.c, oxn_hmx_dsa.c).
 * Pure C, no SDK material.
 */
#ifndef OXN_DSA_CHECK_H
#define OXN_DSA_CHECK_H

#include <stdint.h>
#include "oxn_proto.h"
#include "oxn_check.h"

#define OXN_DSA_HQ                16u
#define OXN_DSA_HKV               1u
#define OXN_DSA_D                 256u
#define OXN_DSA_ND                8u    /* D / 32 */
#define OXN_DSA_IH                4u
#define OXN_DSA_D_IDX             128u
#define OXN_DSA_NI                4u    /* d_idx / 32 */
#define OXN_DSA_TOPK              2048u
#define OXN_DSA_MAX_N             4096u
#define OXN_DSA_STREAM_MAX_N      65535u
#define OXN_DSA_STR_CHUNK_BK      8u    /* 2048 keys per streaming chunk */
#define OXN_DSA_STR_CHUNK_K       2048u
#define OXN_DSA_STR_MAX_KBLK      256u  /* ceil(65535 / 256) */
#define OXN_DSA_STR_MASK_BYTES    8192u /* 1 bit/key for up to 65536 keys */
#define OXN_DSA_BQ_TOK            16u
#define OXN_DSA_R                 8u    /* BQ_TOK * HQ / 32 */
#define OXN_DSA_BK                256u
#define OXN_DSA_CK                8u    /* BK / 32 */
#define OXN_DSA_R_IDX             2u    /* BQ_TOK * IH / 32 */
#define OXN_DSA_MAX_TOPK_WORKERS  7u    /* matches OXN_POOL_MAX_WORKERS */
#define OXN_DSA_IDX_SCORE_STRIDE  (OXN_DSA_MAX_N * 6u) /* 24576 B/worker: 128 int32 + 64 int16 HVX vecs */

/* VTCM layout sizing (bytes, every region 2048-byte aligned).
 * Matches oxn_hmx_dsa.c byte-for-byte. At nkv=4096 (n_kblk=16, need_idx=1):
 *   8,331,264 B (7.945 MiB <= 8.00 MiB). */
static inline uint64_t oxn_dsa_vtcm_bytes(uint32_t n_kblk, int need_idx) {
    const uint64_t hdr          = 4096ull;
    const uint64_t q_raw_sz     = (uint64_t)OXN_DSA_R * OXN_DSA_ND * 2048ull;     /* 131072 */
    const uint64_t q_tile_sz    = (uint64_t)OXN_DSA_R * OXN_DSA_ND * 2048ull;     /* 131072 */
    const uint64_t sp_sz        = (uint64_t)OXN_DSA_R * OXN_DSA_CK * 2048ull;     /* 131072 */
    const uint64_t pv_sz        = (uint64_t)OXN_DSA_R * OXN_DSA_ND * 2048ull;     /* 131072 */
    const uint64_t o_acc_sz     = (uint64_t)OXN_DSA_R * OXN_DSA_ND * 4096ull;     /* 262144 */
    const uint64_t ml_sz        = 12288ull; /* 12 * R * 128 = 12288 */
    const uint64_t m_hf_sz      = (uint64_t)OXN_DSA_R * 16ull * 128ull;           /* 16384 */
    const uint64_t o_out_sz     = (uint64_t)OXN_DSA_BQ_TOK * OXN_DSA_HQ * OXN_DSA_D * 2ull; /* 131072 */
    const uint64_t mask_sz      = (uint64_t)OXN_DSA_BQ_TOK * OXN_DSA_MAX_N;       /* 65536 (1B/key, single-buf) */
    const uint64_t kv_wt_blk    = (uint64_t)OXN_DSA_CK * OXN_DSA_ND * 2048ull;    /* 131072 */
    const uint64_t idxk_wt_blk  = (uint64_t)OXN_DSA_CK * OXN_DSA_NI * 2048ull;    /* 65536 */
    const uint64_t idx_q_raw_sz = (uint64_t)OXN_DSA_BQ_TOK * OXN_DSA_IH * OXN_DSA_D_IDX * 2ull; /* 16384 */
    const uint64_t idx_q_tl_sz  = (uint64_t)OXN_DSA_R_IDX * OXN_DSA_NI * 2048ull; /* 16384 */
    const uint64_t idx_s_sz     = (uint64_t)n_kblk * OXN_DSA_R_IDX * OXN_DSA_CK * 2048ull;
    const uint64_t idx_scr_sz   = (uint64_t)OXN_DSA_MAX_TOPK_WORKERS * OXN_DSA_IDX_SCORE_STRIDE; /* 172032 */

    uint64_t total = hdr
                   + 2ull * q_raw_sz
                   + q_tile_sz
                   + 2ull * sp_sz
                   + 2ull * pv_sz
                   + 2ull * o_acc_sz
                   + ml_sz
                   + m_hf_sz
                   + 2ull * o_out_sz
                   + mask_sz
                   + 2ull * (uint64_t)n_kblk * kv_wt_blk;
    if (need_idx) {
        total += 2ull * idx_q_raw_sz
               + 2ull * idx_q_tl_sz
               + 2ull * idx_s_sz
               + idx_scr_sz
               + (uint64_t)n_kblk * idxk_wt_blk;
    }
    return total;
}

/* Streaming VTCM layout sizing for nkv_eff > OXN_DSA_MAX_N (up to 65535 keys).
 * Fixed across all nkv in (4096, 65535]: 8,228,864 B (7.848 MiB <= 8.00 MiB).
 * Phase 1 (2048-key idx_K streaming + exact Top-2048 merge) and Phase 2
 * (double-buffered 2048-key active K/V streaming) share a 6.00 MiB union. */
static inline uint64_t oxn_dsa_stream_vtcm_bytes(void) {
    const uint64_t hdr          = 4096ull;
    const uint64_t q_raw_sz     = (uint64_t)OXN_DSA_R * OXN_DSA_ND * 2048ull;     /* 131072 */
    const uint64_t q_tile_sz    = (uint64_t)OXN_DSA_R * OXN_DSA_ND * 2048ull;     /* 131072 */
    const uint64_t sp_sz        = (uint64_t)OXN_DSA_R * OXN_DSA_CK * 2048ull;     /* 131072 */
    const uint64_t pv_sz        = (uint64_t)OXN_DSA_R * OXN_DSA_ND * 2048ull;     /* 131072 */
    const uint64_t o_acc_sz     = (uint64_t)OXN_DSA_R * OXN_DSA_ND * 4096ull;     /* 262144 */
    const uint64_t ml_sz        = 12288ull;
    const uint64_t m_hf_sz      = (uint64_t)OXN_DSA_R * 16ull * 128ull;           /* 16384 */
    const uint64_t o_out_sz     = (uint64_t)OXN_DSA_BQ_TOK * OXN_DSA_HQ * OXN_DSA_D * 2ull; /* 131072 */
    const uint64_t idx_q_raw_sz = (uint64_t)OXN_DSA_BQ_TOK * OXN_DSA_IH * OXN_DSA_D_IDX * 2ull; /* 16384 */
    const uint64_t idx_q_tl_sz  = (uint64_t)OXN_DSA_R_IDX * OXN_DSA_NI * 2048ull; /* 16384 */
    const uint64_t mask_bits_sz = (uint64_t)OXN_DSA_BQ_TOK * OXN_DSA_STR_MASK_BYTES; /* 131072 */
    const uint64_t blk_st_sz    = (uint64_t)OXN_DSA_BQ_TOK * OXN_DSA_STR_MAX_KBLK;   /* 4096 */
    const uint64_t union_sz     = 6ull * 1024ull * 1024ull;                       /* 6291456 */
    return hdr
         + 2ull * q_raw_sz
         + q_tile_sz
         + 2ull * sp_sz
         + 2ull * pv_sz
         + 2ull * o_acc_sz
         + ml_sz
         + m_hf_sz
         + 2ull * o_out_sz
         + 2ull * idx_q_raw_sz
         + 2ull * idx_q_tl_sz
         + mask_bits_sz
         + blk_st_sz
         + union_sz;
}

static inline int oxn_dsa_ranges_overlap(uint32_t s0, uint32_t off0, uint64_t len0,
                                         uint32_t s1, uint32_t off1, uint64_t len1) {
    if (s0 != s1) return 0;
    return (uint64_t)off0 < (uint64_t)off1 + len1 && (uint64_t)off1 < (uint64_t)off0 + len0;
}

/* Pre-op validation for OXN_OP_DSA = 25, shared by host and DSP.
 * Returns OXN_OK on success, or OXN_E_DSA_ARGS with the failing value in *detail. */
static inline int oxn_dsa_check(const uint32_t * a, const struct oxn_slot_view * slots,
                                uint32_t vtcm_bytes, uint32_t * detail) {
    if (!a || !slots || !detail) return OXN_E_DSA_ARGS;
    *detail = 0u;

    const uint32_t q_slot   = a[OXN_DSA_Q_SLOT];
    const uint32_t q_off    = a[OXN_DSA_Q_OFF];
    const uint32_t kv_slot  = a[OXN_DSA_KV_SLOT];
    const uint32_t k_off    = a[OXN_DSA_K_OFF];
    const uint32_t v_off    = a[OXN_DSA_V_OFF];
    const uint32_t idxk_off = a[OXN_DSA_IDXK_OFF];
    const uint32_t idx_slot = a[OXN_DSA_IDX_SLOT];
    const uint32_t idxq_off = a[OXN_DSA_IDXQ_OFF];
    const uint32_t proj_off = a[OXN_DSA_PROJ_OFF];
    const uint32_t o_slot   = a[OXN_DSA_O_SLOT];
    const uint32_t o_off    = a[OXN_DSA_O_OFF];
    const uint32_t nq       = a[OXN_DSA_NQ_NKV] & 0xffffu;
    const uint32_t nkv      = a[OXN_DSA_NQ_NKV] >> 16;
    const uint32_t q_pos0   = a[OXN_DSA_POS0_TOPK] & 0xffffu;
    const uint32_t top_k    = a[OXN_DSA_POS0_TOPK] >> 16;
    const uint32_t flags    = a[OXN_DSA_FLAGS];

    if (nq == 0u || nq > OXN_DSA_MAX_N) { *detail = nq; return OXN_E_DSA_ARGS; }
    if (nkv == 0u || nkv > OXN_DSA_STREAM_MAX_N) { *detail = nkv; return OXN_E_DSA_ARGS; }
    if ((uint64_t)q_pos0 + (uint64_t)nq > (uint64_t)nkv) {
        *detail = q_pos0 + nq;
        return OXN_E_DSA_ARGS;
    }
    if (top_k != OXN_DSA_TOPK) { *detail = top_k; return OXN_E_DSA_ARGS; }
    if ((flags & ~OXN_DSA_F_KNOWN) || !(flags & OXN_DSA_F_CAUSAL)) {
        *detail = flags;
        return OXN_E_DSA_ARGS;
    }

    if (q_slot >= OXN_MAX_SLOTS || !slots[q_slot].bytes)     { *detail = q_slot;   return OXN_E_DSA_ARGS; }
    if (kv_slot >= OXN_MAX_SLOTS || !slots[kv_slot].bytes)   { *detail = kv_slot;  return OXN_E_DSA_ARGS; }
    if (idx_slot >= OXN_MAX_SLOTS || !slots[idx_slot].bytes) { *detail = idx_slot; return OXN_E_DSA_ARGS; }
    if (o_slot >= OXN_MAX_SLOTS || !slots[o_slot].bytes)     { *detail = o_slot;   return OXN_E_DSA_ARGS; }

    if (q_off & 127u)    { *detail = q_off;    return OXN_E_DSA_ARGS; }
    if (k_off & 127u)    { *detail = k_off;    return OXN_E_DSA_ARGS; }
    if (v_off & 127u)    { *detail = v_off;    return OXN_E_DSA_ARGS; }
    if (idxk_off & 127u) { *detail = idxk_off; return OXN_E_DSA_ARGS; }
    if (idxq_off & 127u) { *detail = idxq_off; return OXN_E_DSA_ARGS; }
    if (proj_off & 127u) { *detail = proj_off; return OXN_E_DSA_ARGS; }
    if (o_off & 127u)    { *detail = o_off;    return OXN_E_DSA_ARGS; }

    const uint64_t q_bytes    = (uint64_t)nq * OXN_DSA_HQ * OXN_DSA_D * 2ull;
    const uint64_t kv_bytes   = (uint64_t)nkv * OXN_DSA_D * 2ull;
    const uint64_t idxk_bytes = (uint64_t)nkv * OXN_DSA_D_IDX * 2ull;
    const uint64_t idxq_bytes = (uint64_t)nq * OXN_DSA_IH * OXN_DSA_D_IDX * 2ull;
    /* UDMA reads whole 128-byte lines for proj[nq, 4] f32. */
    const uint64_t proj_bytes = ((uint64_t)nq * OXN_DSA_IH * 4ull + 127ull) & ~UINT64_C(127);
    const uint64_t o_bytes    = q_bytes;

    if ((uint64_t)q_off + q_bytes > slots[q_slot].bytes) {
        *detail = oxn_sat_kib((uint64_t)q_off + q_bytes - slots[q_slot].bytes);
        return OXN_E_DSA_ARGS;
    }
    if ((uint64_t)k_off + kv_bytes > slots[kv_slot].bytes) {
        *detail = oxn_sat_kib((uint64_t)k_off + kv_bytes - slots[kv_slot].bytes);
        return OXN_E_DSA_ARGS;
    }
    if ((uint64_t)v_off + kv_bytes > slots[kv_slot].bytes) {
        *detail = oxn_sat_kib((uint64_t)v_off + kv_bytes - slots[kv_slot].bytes);
        return OXN_E_DSA_ARGS;
    }
    if ((uint64_t)idxk_off + idxk_bytes > slots[kv_slot].bytes) {
        *detail = oxn_sat_kib((uint64_t)idxk_off + idxk_bytes - slots[kv_slot].bytes);
        return OXN_E_DSA_ARGS;
    }
    if ((uint64_t)idxq_off + idxq_bytes > slots[idx_slot].bytes) {
        *detail = oxn_sat_kib((uint64_t)idxq_off + idxq_bytes - slots[idx_slot].bytes);
        return OXN_E_DSA_ARGS;
    }
    if ((uint64_t)proj_off + proj_bytes > slots[idx_slot].bytes) {
        *detail = oxn_sat_kib((uint64_t)proj_off + proj_bytes - slots[idx_slot].bytes);
        return OXN_E_DSA_ARGS;
    }
    if ((uint64_t)o_off + o_bytes > slots[o_slot].bytes) {
        *detail = oxn_sat_kib((uint64_t)o_off + o_bytes - slots[o_slot].bytes);
        return OXN_E_DSA_ARGS;
    }

    if (oxn_dsa_ranges_overlap(o_slot, o_off, o_bytes, q_slot, q_off, q_bytes))          { *detail = 0u; return OXN_E_DSA_ARGS; }
    if (oxn_dsa_ranges_overlap(o_slot, o_off, o_bytes, kv_slot, k_off, kv_bytes))        { *detail = 1u; return OXN_E_DSA_ARGS; }
    if (oxn_dsa_ranges_overlap(o_slot, o_off, o_bytes, kv_slot, v_off, kv_bytes))        { *detail = 2u; return OXN_E_DSA_ARGS; }
    if (oxn_dsa_ranges_overlap(o_slot, o_off, o_bytes, kv_slot, idxk_off, idxk_bytes))   { *detail = 3u; return OXN_E_DSA_ARGS; }
    if (oxn_dsa_ranges_overlap(o_slot, o_off, o_bytes, idx_slot, idxq_off, idxq_bytes))  { *detail = 4u; return OXN_E_DSA_ARGS; }
    if (oxn_dsa_ranges_overlap(o_slot, o_off, o_bytes, idx_slot, proj_off, proj_bytes))  { *detail = 5u; return OXN_E_DSA_ARGS; }

    const uint32_t nkv_eff  = q_pos0 + nq;
    const uint32_t n_kblk   = (nkv_eff + OXN_DSA_BK - 1u) / OXN_DSA_BK;
    const int need_idx      = (nkv_eff > OXN_DSA_TOPK) ? 1 : 0;
    const uint64_t vtcm_req = (nkv_eff > OXN_DSA_MAX_N)
        ? oxn_dsa_stream_vtcm_bytes()
        : oxn_dsa_vtcm_bytes(n_kblk, need_idx);
    if (vtcm_req > (uint64_t)vtcm_bytes) {
        *detail = vtcm_req > 0xffffffffull ? 0xffffffffu : (uint32_t)vtcm_req;
        return OXN_E_DSA_ARGS;
    }
    return OXN_OK;
}

#endif /* OXN_DSA_CHECK_H */
