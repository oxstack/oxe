/* SPDX-License-Identifier: MIT
 * Fused in-VTCM HyperConnections chain (hc_down -> scale -> HVX SiLU -> hc_up)
 * wire contract (OXN_OP_HC_CHAIN = 16).
 *
 * Computes:
 *   lo_raw[T, M] = X[T, K] * W_down[M, K]^T        (in VTCM, fp16 tiles)
 *   lo[T, M]     = SiLU(scale * lo_raw[T, M])      (in-place VTCM HVX fp32 -> fp16)
 *   Y[T, O]      = lo[T, M] * W_up[O, M]^T         (DDR, fp16 ycol=1 tiles matching NpuOut)
 *
 * W_down and W_up are W8 records (common/oxn_w8.h, 1152 B per 32x32 tile).
 */
#ifndef OXN_HC_CHECK_H
#define OXN_HC_CHECK_H

#include <stdint.h>
#include "oxn_proto.h"
#include "oxn_check.h"
#include "oxn_w8.h"

#ifndef OXN_OP_HC_CHAIN
#define OXN_OP_HC_CHAIN 16u
#endif

#define OXN_HC_NARGS    14
#define OXN_HC_MAX_M    512u
#define OXN_HC_F_YCOL   0u
#define OXN_HC_F_KNOWN  0u

/* Capability bit in OXN_OP_INFO rsp.v[4] */
#define OXN_CAP_HC_CHAIN 0x04u

/* Argument indices into oxn_cmd.a[] */
enum {
    OXN_HC_X_SLOT = 0,
    OXN_HC_X_OFF,
    OXN_HC_WD_SLOT,
    OXN_HC_WD_OFF,
    OXN_HC_WU_SLOT,
    OXN_HC_WU_OFF,
    OXN_HC_Y_SLOT,
    OXN_HC_Y_OFF,
    OXN_HC_RTOT,
    OXN_HC_K,
    OXN_HC_M,
    OXN_HC_O,
    OXN_HC_SCALE_BITS,
    OXN_HC_FLAGS,
};

static inline uint32_t oxn_hc_au2048(uint32_t v) {
    return (v + 2047u) & ~2047u;
}

/* Minimum VTCM bytes for R_cap = 1, double-buffered Stage 1 (C_dn = 1) or Stage 3 (C_up = 1). */
static inline uint32_t oxn_hc_chain_vtcm_min(uint32_t K, uint32_t M) {
    const uint32_t nkt = K / 32u;
    const uint32_t nmt = M / 32u;
    const uint32_t hdr = 2048u + oxn_hc_au2048(nmt * 2048u);
    const uint32_t s1  = oxn_hc_au2048(nkt * 2048u)
                       + 2u * (oxn_hc_au2048(nkt * OXN_W8_TILE_BYTES) + oxn_hc_au2048(nkt * 2048u));
    const uint32_t s3  = 2u * (oxn_hc_au2048(nmt * OXN_W8_TILE_BYTES) + oxn_hc_au2048(nmt * 2048u) + 2048u);
    return hdr + (s1 > s3 ? s1 : s3);
}

static inline int oxn_hc_chain_check(const uint32_t *a, const struct oxn_slot_view *s,
                                     uint32_t vtcm, uint32_t *detail) {
    if (!a || !s || !detail) return OXN_E_GEMM_DIMS;
    *detail = 0;

    const uint32_t r_tot = a[OXN_HC_RTOT];
    const uint32_t K     = a[OXN_HC_K];
    const uint32_t M     = a[OXN_HC_M];
    const uint32_t O     = a[OXN_HC_O];
    const uint32_t sb    = a[OXN_HC_SCALE_BITS];
    const uint32_t flags = a[OXN_HC_FLAGS];

    if (!r_tot || r_tot > 2048u) { *detail = r_tot; return OXN_E_GEMM_DIMS; }
    if (!K || (K % 32u) || K > 16384u) { *detail = K; return OXN_E_GEMM_DIMS; }
    if (!M || (M % 32u) || M > OXN_HC_MAX_M) { *detail = M; return OXN_E_GEMM_DIMS; }
    if (!O || (O % 32u) || O > 65536u) { *detail = O; return OXN_E_GEMM_DIMS; }
    if ((sb & 0x7f800000u) == 0x7f800000u) { *detail = sb; return OXN_E_GEMM_DIMS; }
    if ((flags & ~OXN_HC_F_KNOWN) != 0u) { *detail = flags; return OXN_E_GEMM_FLAGS; }

    const uint32_t sl[4]  = { a[0], a[2], a[4], a[6] };
    const uint32_t off[4] = { a[1], a[3], a[5], a[7] };
    const uint64_t nkt = K / 32u, nmt = M / 32u, not_ = O / 32u;
    const uint64_t len[4] = {
        (uint64_t)r_tot * nkt * 2048ull,
        nmt * nkt * (uint64_t)OXN_W8_TILE_BYTES,
        not_ * nmt * (uint64_t)OXN_W8_TILE_BYTES,
        (uint64_t)r_tot * not_ * 2048ull,
    };
    const int slot_err[4]   = { OXN_E_GEMM_SLOT_X,   OXN_E_GEMM_SLOT_W,   OXN_E_GEMM_SLOT_W,   OXN_E_GEMM_SLOT_Y };
    const int bounds_err[4] = { OXN_E_GEMM_BOUNDS_X, OXN_E_GEMM_BOUNDS_W, OXN_E_GEMM_BOUNDS_W, OXN_E_GEMM_BOUNDS_Y };

    for (int i = 0; i < 4; i++) {
        if (sl[i] >= OXN_MAX_SLOTS || !s[sl[i]].bytes) {
            *detail = sl[i];
            return slot_err[i];
        }
    }
    for (int i = 0; i < 4; i++) {
        const uint64_t end = (uint64_t)off[i] + len[i];
        if (end > s[sl[i]].bytes) {
            *detail = oxn_sat_kib(end - s[sl[i]].bytes);
            return bounds_err[i];
        }
    }
    for (int i = 0; i < 4; i++) {
        if (off[i] & 127u) {
            *detail = off[i];
            return OXN_E_GEMM_ALIGN;
        }
    }
    for (int i = 0; i < 3; i++) {
        if (sl[i] == sl[3] &&
            (uint64_t)off[i] < (uint64_t)off[3] + len[3] &&
            (uint64_t)off[3] < (uint64_t)off[i] + len[i]) {
            *detail = (uint32_t)i;
            return OXN_E_GEMM_OVERLAP;
        }
    }
    const uint32_t vmin = oxn_hc_chain_vtcm_min(K, M);
    if (vtcm < vmin) {
        *detail = vmin;
        return OXN_E_GEMM_VTCM_CAP;
    }
    return OXN_OK;
}

#endif /* OXN_HC_CHECK_H */
