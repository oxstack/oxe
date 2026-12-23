/* SPDX-License-Identifier: MIT
 * Wire contract & shared validation for OXN_OP_NEMO_MXFP4_MOE (op 27).
 *
 * Exact in-VTCM HVX E2M1 -> FP16 unpack + FP16 HMX systolic ReLU^2 MoE kernel
 * for NemoChonk-Nano-95B (and arbitrary K in 32..=1024, FF in 32..=4096, %32).
 *
 * Executes E active routed experts in one synchronous DSP call:
 *   for e in 0..E:
 *     for r in routes[e]:
 *       h = soft_clamped_relu2(W1_e @ x[r.src_idx])     // (16 * tanh(z/16))^2, z > 0
 *       o = W2_e @ h
 *       if Y_ACCUM: y[r.dst_idx] += r.weight * o
 *       else:       y[r.dst_idx]  = r.weight * o
 *
 * Weight formats (ZERO host repacking):
 *   - W1: GGML MXFP4 row-major [FF, K/32, 17 B] (1 B UE8M0 scale + 16 B E2M1 nibbles).
 *   - W2 (default, W2_TRANSPOSED == 0): GGML MXFP4 row-major [K, FF/32, 17 B].
 *   - W2 (W2_TRANSPOSED != 0): nemoexp cache layout:
 *       scales [FF/32, K] bytes followed immediately by codes [FF, K/2] bytes.
 *       For block b = k/32, j = k%32, output lane n:
 *         e = scales[b * K + n]
 *         byte = codes[(b * 32 + j) * (K / 2) + (n / 32) * 16 + (n % 16)]
 *         nibble = (byte >> (4 * ((n / 16) % 2))) & 15
 */
#ifndef OXN_NEMO_MXFP4_CHECK_H
#define OXN_NEMO_MXFP4_CHECK_H

#include <stdint.h>
#include "oxn_proto.h"
#include "oxn_check.h"

#define OXN_NEMO_MOE_MAX_K        1024u
#define OXN_NEMO_MOE_MAX_FF       4096u
#define OXN_NEMO_MOE_MAX_E        512u
#define OXN_NEMO_MOE_MAX_ROUTES   65535u
#define OXN_NEMO_MOE_MAX_R_TILES  16u     /* up to 512 tokens per pass without re-reading W1/W2 */

/* Flags (OXN_NEMO_MOE_FLAGS). */
#define OXN_NEMO_MOE_F_X_FP16        (1u << 0) /* X rows are IEEE FP16 instead of FP32 */
#define OXN_NEMO_MOE_F_Y_ACCUM       (1u << 1) /* y[dst] += w * o (FP32); default overwrites */
#define OXN_NEMO_MOE_F_W2_TRANSPOSED (1u << 2) /* W2 is nemoexp cache transposed [scales, codes] */
#define OXN_NEMO_MOE_F_KNOWN         (OXN_NEMO_MOE_F_X_FP16 | OXN_NEMO_MOE_F_Y_ACCUM | OXN_NEMO_MOE_F_W2_TRANSPOSED)

/* Argument indices for OXN_OP_NEMO_MXFP4_MOE (14 words). */
enum {
    OXN_NEMO_MOE_X_SLOT = 0,
    OXN_NEMO_MOE_X_OFF,
    OXN_NEMO_MOE_Y_SLOT,
    OXN_NEMO_MOE_Y_OFF,
    OXN_NEMO_MOE_D_SLOT,    /* array of E struct oxn_nemo_mxfp4_desc (32 B each) */
    OXN_NEMO_MOE_D_OFF,
    OXN_NEMO_MOE_R_SLOT,    /* array of TOTAL_R struct oxn_nemo_mxfp4_route (16 B each) */
    OXN_NEMO_MOE_R_OFF,
    OXN_NEMO_MOE_N_XY,      /* (N_x & 0xffff) | ((N_y & 0xffff) << 16) */
    OXN_NEMO_MOE_K,         /* hidden/latent dim, multiple of 32, 32..=1024 (Nano: 768) */
    OXN_NEMO_MOE_FF,        /* intermediate dim, multiple of 32, 32..=4096 (Nano: 4096) */
    OXN_NEMO_MOE_E,         /* number of active experts (1..=512) */
    OXN_NEMO_MOE_FLAGS,     /* OXN_NEMO_MOE_F_* */
    OXN_NEMO_MOE_TOTAL_R,   /* total route entries in R buffer (1..=65535) */
    OXN_NEMO_MOE_NARGS
};

/* Per-expert descriptor (32 B, little-endian). */
/* Optional trailer immediately after W2. EMAX has two 128-byte planes.
 * EMAX6 packs four W1 maxima minus 96 into three little-endian bytes
 * and places up to 32 raw W2 maxima at offset 96. */
#define OXN_NEMO_EMAX_TAG 0x454d4158u
#define OXN_NEMO_EMAX_BYTES 256u
#define OXN_NEMO_EMAX6_TAG 0x364d4158u
#define OXN_NEMO_EMAX6_BYTES 128u
struct oxn_nemo_mxfp4_desc {
    uint32_t w1_slot;       /* mapped slot containing W1 */
    uint32_t w1_off;        /* byte offset (128-B aligned) */
    uint32_t w2_slot;       /* mapped slot containing W2 */
    uint32_t w2_off;        /* byte offset (128-B aligned) */
    uint32_t route_off;     /* byte offset relative to R_OFF (multiple of 16 B) */
    uint32_t m_rows;        /* routes assigned to this expert (>= 1) */
    uint32_t reserved[2];   /* {0,0} or {OXN_NEMO_EMAX_TAG / OXN_NEMO_EMAX6_TAG,0} */
};

/* Per-route entry (16 B, little-endian). */
struct oxn_nemo_mxfp4_route {
    uint32_t src_idx;       /* row index in X [0..N_x) */
    uint32_t dst_idx;       /* row index in Y [0..N_y) */
    float    weight;        /* finite routing weight applied in FP32 epilogue */
    uint32_t reserved;      /* must be 0 */
};

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(OXN_NEMO_MOE_NARGS == OXN_NARGS, "nemo mxfp4 arg count");
_Static_assert(sizeof(struct oxn_nemo_mxfp4_desc) == 32, "oxn_nemo_mxfp4_desc size");
_Static_assert(sizeof(struct oxn_nemo_mxfp4_route) == 16, "oxn_nemo_mxfp4_route size");
#endif

static inline uint32_t oxn_nemo_au2048(uint32_t v) { return (v + 2047u) & ~2047u; }

/* Exact byte size of W1 or W2 (both formats occupy identical byte counts). */
static inline uint64_t oxn_nemo_mxfp4_matrix_bytes(uint32_t K, uint32_t FF) {
    return (uint64_t)FF * (uint64_t)(K / 32u) * 17ull;
}

struct oxn_nemo_mxfp4_plan {
    uint32_t r_max;         /* 32-row strips per chunk (1..=16) */
    uint32_t c1;            /* W1 output col-tiles per double buffer (1..=16) */
    uint32_t c2;            /* W2 output col-tiles per double buffer (1..=4) */
    uint32_t pbuf_sz;       /* bytes per packed MXFP4 ping-pong slot (2048-B aligned) */
    uint32_t wfp16_sz;      /* bytes per unpacked FP16 weight ping-pong slot (2048-B aligned) */
    uint32_t raw_chunk_sz;  /* bytes for 32 x K FP32 staging (2048-B aligned) */
    uint32_t x_tiles_sz;    /* bytes for X_tiles[r_max, nkt] */
    uint32_t h_tiles_sz;    /* bytes for H_tiles[r_max, nff] */
    uint32_t y_tiles_sz;    /* bytes for Y_tiles[r_max, nkt] */
    uint32_t hdr_sz;        /* 65536 B: HMX scales + LUT + shifts + per-worker scratch */
    uint32_t total_vtcm;    /* total bytes consumed */
};

/* Compute exact VTCM layout; returns 0 on fit, -1 if vtcm_bytes is too small.
 * Prioritizes r_max up to 16 (512 rows) to avoid re-unpacking weights, then widens (c1, c2). */
static inline int oxn_nemo_mxfp4_plan_vtcm(uint32_t K, uint32_t FF, uint32_t vtcm_bytes,
                                           struct oxn_nemo_mxfp4_plan *out) {
    const uint32_t nkt = K / 32u;
    const uint32_t nff = FF / 32u;
    const uint64_t mat_bytes = oxn_nemo_mxfp4_matrix_bytes(K, FF);
    if (mat_bytes == 0 || mat_bytes > 0x00F00000ull) return -1;
    const uint32_t raw_chunk_sz = oxn_nemo_au2048(32u * K * 4u);
    const uint32_t hdr_sz = 65536u; /* tables + unpack count + 8 x 6 KiB worker scratch */
    const uint64_t base = (uint64_t)hdr_sz + 2ull * raw_chunk_sz;
    if (base >= vtcm_bytes) return -1;
    const uint32_t rem_after_base = vtcm_bytes - (uint32_t)base;
    const uint32_t per_r = (nkt + nff + nkt) * 2048u;

    /* Candidate (c1_cap, c2_cap) tiers from widest to minimal. */
    static const uint8_t c1_tiers[4] = { 16, 8, 4, 1 };
    static const uint8_t c2_tiers[4] = {  4, 3, 2, 1 };

    /* At 8 MiB, cap Nano at 384 rows to fit four W2 tiles per pass.
     * Other shapes retain the full row budget. */
    const uint32_t row_cap = K == 768u && FF == 4096u ? 12u : OXN_NEMO_MOE_MAX_R_TILES;
    for (uint32_t r = row_cap; r >= 1u; --r) {
        const uint64_t act_need = (uint64_t)r * per_r;
        if (act_need >= rem_after_base) continue;
        const uint32_t rem_w = rem_after_base - (uint32_t)act_need;
        for (uint32_t t = 0; t < 4u; ++t) {
            const uint32_t c1 = (nff < c1_tiers[t]) ? nff : c1_tiers[t];
            const uint32_t c2 = (nkt < c2_tiers[t]) ? nkt : c2_tiers[t];
            const uint32_t w1_s = c1 * nkt * 2048u;
            const uint32_t w2_s = c2 * nff * 2048u;
            const uint32_t wfp16_sz = oxn_nemo_au2048(w1_s > w2_s ? w1_s : w2_s);
            /* Both formats use 17 bytes per 32 packed values. The larger
             * FP16 strip also bounds any independent c1/c2 upgrade. */
            const uint32_t pbuf_sz = oxn_nemo_au2048(wfp16_sz / 64u * 17u + 128u);
            if (2ull * (wfp16_sz + pbuf_sz) <= rem_w) {
                /* Upgrade c1/c2 independently within the chosen wfp16_sz! */
                uint32_t c1_opt = wfp16_sz / (nkt * 2048u);
                if (c1_opt > nff) c1_opt = nff;
                if (c1_opt > 16u) c1_opt = 16u;
                uint32_t c2_opt = wfp16_sz / (nff * 2048u);
                if (c2_opt > nkt) c2_opt = nkt;
                if (c2_opt > 4u) c2_opt = 4u;
                out->r_max        = r;
                out->c1           = c1_opt;
                out->c2           = c2_opt;
                out->pbuf_sz      = pbuf_sz;
                out->wfp16_sz     = wfp16_sz;
                out->raw_chunk_sz = raw_chunk_sz;
                out->x_tiles_sz   = r * nkt * 2048u;
                out->h_tiles_sz   = r * nff * 2048u;
                out->y_tiles_sz   = r * nkt * 2048u;
                out->hdr_sz       = hdr_sz;
                out->total_vtcm   = (uint32_t)base + (uint32_t)act_need + 2u * (wfp16_sz + pbuf_sz);
                return 0;
            }
        }
    }
    return -1;
}

static inline uint64_t oxn_nemo_mxfp4_vtcm_min(uint32_t K, uint32_t FF) {
    const uint32_t nkt = K / 32u;
    const uint32_t nff = FF / 32u;
    const uint64_t pbuf_sz = oxn_nemo_au2048((nkt > nff ? nkt : nff) * 32u * 17u + 128u);
    const uint64_t raw_chunk_sz = oxn_nemo_au2048(32u * K * 4u);
    const uint64_t w1_s = (uint64_t)nkt * 2048ull;
    const uint64_t w2_s = (uint64_t)nff * 2048ull;
    const uint64_t wfp16_sz = oxn_nemo_au2048((uint32_t)(w1_s > w2_s ? w1_s : w2_s));
    return 65536ull + 2ull * pbuf_sz + 2ull * raw_chunk_sz + (uint64_t)(nkt + nff + nkt) * 2048ull + 2ull * wfp16_sz;
}

static inline int oxn_nemo_ranges_overlap(uint32_t s0, uint32_t o0, uint64_t n0,
                                          uint32_t s1, uint32_t o1, uint64_t n1) {
    if (s0 != s1 || n0 == 0 || n1 == 0) return 0;
    const uint64_t e0 = (uint64_t)o0 + n0;
    const uint64_t e1 = (uint64_t)o1 + n1;
    return ((uint64_t)o0 < e1) && ((uint64_t)o1 < e0);
}

static inline int oxn_nemo_mxfp4_check(const uint32_t *a, const struct oxn_slot_view *s,
                                       uint32_t vtcm, uint32_t *detail) {
    if (!a || !s || !detail) return OXN_E_NEMO_MOE_ARGS;
    *detail = 0;
    const uint32_t n_x     = a[OXN_NEMO_MOE_N_XY] & 0xffffu;
    const uint32_t n_y     = a[OXN_NEMO_MOE_N_XY] >> 16;
    const uint32_t K       = a[OXN_NEMO_MOE_K];
    const uint32_t FF      = a[OXN_NEMO_MOE_FF];
    const uint32_t E       = a[OXN_NEMO_MOE_E];
    const uint32_t flags   = a[OXN_NEMO_MOE_FLAGS];
    const uint32_t total_r = a[OXN_NEMO_MOE_TOTAL_R];

    if (!K || (K % 32u) || K > OXN_NEMO_MOE_MAX_K) { *detail = K; return OXN_E_NEMO_MOE_ARGS; }
    if ((flags & OXN_NEMO_MOE_F_X_FP16) && (K % 64u)) { *detail = K; return OXN_E_NEMO_MOE_ARGS; }
    if (!FF || (FF % 32u) || FF > OXN_NEMO_MOE_MAX_FF) { *detail = FF; return OXN_E_NEMO_MOE_ARGS; }
    if (!E || E > OXN_NEMO_MOE_MAX_E) { *detail = E; return OXN_E_NEMO_MOE_ARGS; }
    if (!n_x || !n_y) { *detail = a[OXN_NEMO_MOE_N_XY]; return OXN_E_NEMO_MOE_ARGS; }
    if (!total_r || total_r > OXN_NEMO_MOE_MAX_ROUTES) { *detail = total_r; return OXN_E_NEMO_MOE_ARGS; }
    if (flags & ~OXN_NEMO_MOE_F_KNOWN) { *detail = flags; return OXN_E_NEMO_MOE_ARGS; }

    const uint32_t x_slot = a[OXN_NEMO_MOE_X_SLOT], x_off = a[OXN_NEMO_MOE_X_OFF];
    const uint32_t y_slot = a[OXN_NEMO_MOE_Y_SLOT], y_off = a[OXN_NEMO_MOE_Y_OFF];
    const uint32_t d_slot = a[OXN_NEMO_MOE_D_SLOT], d_off = a[OXN_NEMO_MOE_D_OFF];
    const uint32_t r_slot = a[OXN_NEMO_MOE_R_SLOT], r_off = a[OXN_NEMO_MOE_R_OFF];

    const uint32_t slots[4] = { x_slot, y_slot, d_slot, r_slot };
    const uint32_t offs[4]  = { x_off,  y_off,  d_off,  r_off };
    const uint64_t x_elem   = (flags & OXN_NEMO_MOE_F_X_FP16) ? 2ull : 4ull;
    const uint64_t lens[4]  = {
        (uint64_t)n_x * K * x_elem,
        (uint64_t)n_y * K * 4ull,
        (uint64_t)E * sizeof(struct oxn_nemo_mxfp4_desc),
        (uint64_t)total_r * sizeof(struct oxn_nemo_mxfp4_route)
    };
    for (unsigned i = 0; i < 4u; ++i) {
        if (slots[i] >= OXN_MAX_SLOTS || !s[slots[i]].bytes) {
            *detail = slots[i];
            return OXN_E_NEMO_MOE_ARGS;
        }
        if (offs[i] & 127u) {
            *detail = offs[i];
            return OXN_E_NEMO_MOE_ARGS;
        }
        if (offs[i] > s[slots[i]].bytes || lens[i] > (uint64_t)(s[slots[i]].bytes - offs[i])) {
            *detail = (uint32_t)(lens[i] > 0xffffffffull ? 0xffffffffull : lens[i]);
            return OXN_E_NEMO_MOE_ARGS;
        }
    }
    /* Output Y must not overlap X, D, or R. */
    for (unsigned i = 0; i < 4u; ++i) {
        if (i == 1u) continue;
        if (oxn_nemo_ranges_overlap(y_slot, y_off, lens[1], slots[i], offs[i], lens[i])) {
            *detail = i;
            return OXN_E_NEMO_MOE_ARGS;
        }
    }
    struct oxn_nemo_mxfp4_plan plan;
    if (oxn_nemo_mxfp4_plan_vtcm(K, FF, vtcm, &plan) != 0) {
        const uint64_t vmin = oxn_nemo_mxfp4_vtcm_min(K, FF);
        *detail = (vmin > 0xffffffffull) ? 0xffffffffu : (uint32_t)vmin;
        return OXN_E_GEMM_VTCM_CAP;
    }
    return 0;
}

#endif /* OXN_NEMO_MXFP4_CHECK_H */
