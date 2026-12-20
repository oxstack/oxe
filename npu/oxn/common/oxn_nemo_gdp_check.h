/* SPDX-License-Identifier: MIT
 * oxn Strike #12 NemoChonk-Nano-95B Gated Delta Product (OXN_OP_NEMO_GDP = 28)
 * pre-op validation & VTCM layout sizing, shared by host (oxn_host.c) and
 * Hexagon v73 DSP skel (oxn_entry.c, oxn_nemo_gdp.c). Pure C, no SDK material.
 */
#ifndef OXN_NEMO_GDP_CHECK_H
#define OXN_NEMO_GDP_CHECK_H

#include <stdint.h>
#include "oxn_proto.h"
#include "oxn_check.h"

#define OXN_NEMO_GDP_MAX_WORKERS 7u /* matches OXN_POOL_MAX_WORKERS */

static inline uint64_t oxn_gdp_align128(uint64_t n) {
    return (n + 127ull) & ~UINT64_C(127);
}

static inline int oxn_gdp_ranges_overlap(uint32_t s0, uint32_t off0, uint64_t len0,
                                         uint32_t s1, uint32_t off1, uint64_t len1) {
    if (s0 != s1) return 0;
    return (uint64_t)off0 < (uint64_t)off1 + len1 && (uint64_t)off1 < (uint64_t)off0 + len0;
}

struct oxn_nemo_gdp_vtcm {
    uint32_t chunk_t;
    uint32_t n_bufs;
    uint32_t state_off;
    uint32_t state_bytes;
    uint32_t scratch_off;
    uint32_t scratch_stride;
    uint32_t mixed_off[2];
    uint32_t mixed_bytes;
    uint32_t alpha_off[2];
    uint32_t alpha_bytes;
    uint32_t beta_off[2];
    uint32_t beta_bytes;
    uint32_t out_off[2];
    uint32_t out_bytes;
    uint32_t total_bytes;
};

static inline uint64_t oxn_gdp_layout_for_ct(uint32_t T, uint32_t H, uint32_t DK, uint32_t DV,
                                             uint32_t ct, struct oxn_nemo_gdp_vtcm *out) {
    const uint32_t n_bufs = (T <= ct) ? 1u : 2u;
    const uint64_t state_bytes = oxn_gdp_align128((uint64_t)H * DK * DV * 4ull);
    const uint64_t scratch_stride = oxn_gdp_align128(16ull * DK * 4ull + 28ull * DV * 4ull);
    const uint64_t scratch_bytes = (uint64_t)OXN_NEMO_GDP_MAX_WORKERS * scratch_stride;
    const uint64_t mixed_tok = (uint64_t)H * (4ull * DK + 3ull * DV) * 4ull;
    const uint64_t mixed_bytes = oxn_gdp_align128((uint64_t)ct * mixed_tok);
    /* Extra 128 B allows rounding alpha/beta DMA start down to 128 B for unaligned chunk starts. */
    const uint64_t alpha_bytes = oxn_gdp_align128((uint64_t)ct * H * 4ull + 128ull);
    const uint64_t beta_bytes = oxn_gdp_align128((uint64_t)ct * 3ull * H * 4ull + 128ull);
    const uint64_t out_bytes = oxn_gdp_align128((uint64_t)ct * H * DV * 4ull);

    uint64_t off = 0ull;
    const uint64_t state_off = off;   off += state_bytes;
    const uint64_t scratch_off = off; off += scratch_bytes;
    uint64_t mixed_off[2] = {0ull, 0ull};
    uint64_t alpha_off[2] = {0ull, 0ull};
    uint64_t beta_off[2]  = {0ull, 0ull};
    uint64_t out_off[2]   = {0ull, 0ull};
    for (uint32_t b = 0u; b < n_bufs; ++b) {
        mixed_off[b] = off; off += mixed_bytes;
        alpha_off[b] = off; off += alpha_bytes;
        beta_off[b]  = off; off += beta_bytes;
        out_off[b]   = off; off += out_bytes;
    }
    if (out) {
        out->chunk_t = ct;
        out->n_bufs = n_bufs;
        out->state_off = (uint32_t)state_off;
        out->state_bytes = (uint32_t)state_bytes;
        out->scratch_off = (uint32_t)scratch_off;
        out->scratch_stride = (uint32_t)scratch_stride;
        for (uint32_t b = 0u; b < 2u; ++b) {
            out->mixed_off[b] = (uint32_t)mixed_off[b];
            out->alpha_off[b] = (uint32_t)alpha_off[b];
            out->beta_off[b]  = (uint32_t)beta_off[b];
            out->out_off[b]   = (uint32_t)out_off[b];
        }
        out->mixed_bytes = (uint32_t)mixed_bytes;
        out->alpha_bytes = (uint32_t)alpha_bytes;
        out->beta_bytes  = (uint32_t)beta_bytes;
        out->out_bytes   = (uint32_t)out_bytes;
        out->total_bytes = (uint32_t)off;
    }
    return off;
}

static inline int oxn_nemo_gdp_pick_layout(uint32_t T, uint32_t H, uint32_t DK, uint32_t DV,
                                           uint32_t vtcm_bytes, struct oxn_nemo_gdp_vtcm *out) {
    static const uint32_t cands[9] = { 48u, 32u, 24u, 16u, 12u, 8u, 4u, 2u, 1u };
    /* Prefer a single chunk when T fits in 1 buffer (zero inter-chunk sync on decode/verify). */
    if (T <= 64u) {
        const uint64_t single = oxn_gdp_layout_for_ct(T, H, DK, DV, T, out);
        if (single <= (uint64_t)vtcm_bytes) return 1;
    }
    for (unsigned i = 0u; i < 9u; ++i) {
        uint32_t ct = cands[i];
        if (ct > T) ct = T;
        if (oxn_gdp_layout_for_ct(T, H, DK, DV, ct, out) <= (uint64_t)vtcm_bytes) {
            return 1;
        }
    }
    return 0;
}

/* Pre-op validation for OXN_OP_NEMO_GDP = 28, shared by host and DSP.
 * Returns OXN_OK on success, or OXN_E_NEMO_GDP_ARGS with detail. */
static inline int oxn_nemo_gdp_check(const uint32_t *a, const struct oxn_slot_view *slots,
                                     uint32_t vtcm_bytes, uint32_t *detail) {
    if (!a || !slots || !detail) return OXN_E_NEMO_GDP_ARGS;
    *detail = 0u;

    const uint32_t mixed_slot = a[OXN_GDP_MIXED_SLOT];
    const uint32_t mixed_off  = a[OXN_GDP_MIXED_OFF];
    const uint32_t ab_slot    = a[OXN_GDP_AB_SLOT];
    const uint32_t alpha_off  = a[OXN_GDP_ALPHA_OFF];
    const uint32_t beta_off   = a[OXN_GDP_BETA_OFF];
    const uint32_t si_slot    = a[OXN_GDP_STATE_IN_SLOT];
    const uint32_t si_off     = a[OXN_GDP_STATE_IN_OFF];
    const uint32_t so_slot    = a[OXN_GDP_STATE_OUT_SLOT];
    const uint32_t so_off     = a[OXN_GDP_STATE_OUT_OFF];
    const uint32_t o_slot     = a[OXN_GDP_OUT_SLOT];
    const uint32_t o_off      = a[OXN_GDP_OUT_OFF];
    const uint32_t T          = a[OXN_GDP_T_H] & 0xffffu;
    const uint32_t H          = a[OXN_GDP_T_H] >> 16;
    const uint32_t DK         = a[OXN_GDP_DK_DV] & 0xffffu;
    const uint32_t DV         = a[OXN_GDP_DK_DV] >> 16;
    const uint32_t flags      = a[OXN_GDP_FLAGS];

    if (T == 0u || T > OXN_NEMO_GDP_MAX_T) { *detail = T; return OXN_E_NEMO_GDP_ARGS; }
    if (H == 0u || H > OXN_NEMO_GDP_MAX_H) { *detail = H; return OXN_E_NEMO_GDP_ARGS; }
    if (DK == 0u || (DK % 32u) || DK > OXN_NEMO_GDP_MAX_DK) { *detail = DK; return OXN_E_NEMO_GDP_ARGS; }
    if (DV == 0u || (DV % 32u) || DV > OXN_NEMO_GDP_MAX_DV) { *detail = DV; return OXN_E_NEMO_GDP_ARGS; }
    if (flags & ~OXN_NEMO_GDP_F_KNOWN) { *detail = flags; return OXN_E_NEMO_GDP_ARGS; }

    const uint64_t state_bytes = (uint64_t)H * DK * DV * 4ull;
    if (state_bytes > OXN_NEMO_GDP_MAX_STATE_BYTES) {
        *detail = (uint32_t)state_bytes;
        return OXN_E_NEMO_GDP_ARGS;
    }

    if (mixed_slot >= OXN_MAX_SLOTS || !slots[mixed_slot].bytes) { *detail = mixed_slot; return OXN_E_NEMO_GDP_ARGS; }
    if (ab_slot >= OXN_MAX_SLOTS || !slots[ab_slot].bytes)       { *detail = ab_slot;    return OXN_E_NEMO_GDP_ARGS; }
    if (si_slot >= OXN_MAX_SLOTS || !slots[si_slot].bytes)       { *detail = si_slot;    return OXN_E_NEMO_GDP_ARGS; }
    if (so_slot >= OXN_MAX_SLOTS || !slots[so_slot].bytes)       { *detail = so_slot;    return OXN_E_NEMO_GDP_ARGS; }
    if (o_slot >= OXN_MAX_SLOTS || !slots[o_slot].bytes)         { *detail = o_slot;     return OXN_E_NEMO_GDP_ARGS; }

    if (mixed_off & 127u) { *detail = mixed_off; return OXN_E_NEMO_GDP_ARGS; }
    if (alpha_off & 127u) { *detail = alpha_off; return OXN_E_NEMO_GDP_ARGS; }
    if (beta_off & 127u)  { *detail = beta_off;  return OXN_E_NEMO_GDP_ARGS; }
    if (si_off & 127u)    { *detail = si_off;    return OXN_E_NEMO_GDP_ARGS; }
    if (so_off & 127u)    { *detail = so_off;    return OXN_E_NEMO_GDP_ARGS; }
    if (o_off & 127u)     { *detail = o_off;     return OXN_E_NEMO_GDP_ARGS; }

    const uint64_t mixed_bytes = (uint64_t)T * H * (4ull * DK + 3ull * DV) * 4ull;
    const uint64_t alpha_bytes = oxn_gdp_align128((uint64_t)T * H * 4ull);
    const uint64_t beta_bytes  = oxn_gdp_align128((uint64_t)T * 3ull * H * 4ull);
    const uint64_t out_bytes   = (uint64_t)T * H * DV * 4ull;

    if ((uint64_t)mixed_off + mixed_bytes > slots[mixed_slot].bytes) {
        *detail = oxn_sat_kib((uint64_t)mixed_off + mixed_bytes - slots[mixed_slot].bytes);
        return OXN_E_NEMO_GDP_ARGS;
    }
    if ((uint64_t)alpha_off + alpha_bytes > slots[ab_slot].bytes) {
        *detail = oxn_sat_kib((uint64_t)alpha_off + alpha_bytes - slots[ab_slot].bytes);
        return OXN_E_NEMO_GDP_ARGS;
    }
    if ((uint64_t)beta_off + beta_bytes > slots[ab_slot].bytes) {
        *detail = oxn_sat_kib((uint64_t)beta_off + beta_bytes - slots[ab_slot].bytes);
        return OXN_E_NEMO_GDP_ARGS;
    }
    if ((uint64_t)si_off + state_bytes > slots[si_slot].bytes) {
        *detail = oxn_sat_kib((uint64_t)si_off + state_bytes - slots[si_slot].bytes);
        return OXN_E_NEMO_GDP_ARGS;
    }
    if ((uint64_t)so_off + state_bytes > slots[so_slot].bytes) {
        *detail = oxn_sat_kib((uint64_t)so_off + state_bytes - slots[so_slot].bytes);
        return OXN_E_NEMO_GDP_ARGS;
    }
    if ((uint64_t)o_off + out_bytes > slots[o_slot].bytes) {
        *detail = oxn_sat_kib((uint64_t)o_off + out_bytes - slots[o_slot].bytes);
        return OXN_E_NEMO_GDP_ARGS;
    }

    /* alpha and beta must not overlap each other when in the same slot. */
    if (oxn_gdp_ranges_overlap(ab_slot, alpha_off, alpha_bytes, ab_slot, beta_off, beta_bytes)) {
        *detail = 0u;
        return OXN_E_NEMO_GDP_ARGS;
    }
    /* state_out may equal state_in exactly (in-place update), never partially overlap. */
    if (!(so_slot == si_slot && so_off == si_off) &&
        oxn_gdp_ranges_overlap(so_slot, so_off, state_bytes, si_slot, si_off, state_bytes)) {
        *detail = 1u;
        return OXN_E_NEMO_GDP_ARGS;
    }
    if (oxn_gdp_ranges_overlap(so_slot, so_off, state_bytes, mixed_slot, mixed_off, mixed_bytes)) {
        *detail = 2u;
        return OXN_E_NEMO_GDP_ARGS;
    }
    if (oxn_gdp_ranges_overlap(so_slot, so_off, state_bytes, ab_slot, alpha_off, alpha_bytes) ||
        oxn_gdp_ranges_overlap(so_slot, so_off, state_bytes, ab_slot, beta_off, beta_bytes)) {
        *detail = 3u;
        return OXN_E_NEMO_GDP_ARGS;
    }
    if (oxn_gdp_ranges_overlap(o_slot, o_off, out_bytes, mixed_slot, mixed_off, mixed_bytes) ||
        oxn_gdp_ranges_overlap(o_slot, o_off, out_bytes, ab_slot, alpha_off, alpha_bytes) ||
        oxn_gdp_ranges_overlap(o_slot, o_off, out_bytes, ab_slot, beta_off, beta_bytes) ||
        oxn_gdp_ranges_overlap(o_slot, o_off, out_bytes, si_slot, si_off, state_bytes) ||
        oxn_gdp_ranges_overlap(o_slot, o_off, out_bytes, so_slot, so_off, state_bytes)) {
        *detail = 4u;
        return OXN_E_NEMO_GDP_ARGS;
    }

    if (!oxn_nemo_gdp_pick_layout(T, H, DK, DV, vtcm_bytes, 0)) {
        const uint64_t need = oxn_gdp_layout_for_ct(T, H, DK, DV, 1u, 0);
        *detail = need > 0xffffffffull ? 0xffffffffu : (uint32_t)need;
        return OXN_E_NEMO_GDP_ARGS;
    }
    return OXN_OK;
}

#endif /* OXN_NEMO_GDP_CHECK_H */
