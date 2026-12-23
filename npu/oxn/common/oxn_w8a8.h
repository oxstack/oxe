/* SPDX-License-Identifier: MIT
 * W8A8 HMX weight format & wire contract (OXN_OP_GEMM_W8A8 = 18):
 * int8 weights packed into Hexagon v73 weight.b croutons (32K x 32N = 1024 B)
 * with K-block per-output-channel FP32 scale and precomputed hardware bias (-128 * sum_k(q_w)).
 * Optional offline FWHT-64 rotation along K eliminates activation outlier quantization error.
 *
 * Portable scalar C (host + DSP). DSP HMX/HVX kernels live in dsp/oxn_hmx_w8a8.c.
 *
 * Layout per K-block (K_blk must be a multiple of 64, e.g. 256 or 512) and column tile (32 cols):
 *   Tile order: [kb][ot] where kb in [0..K/K_blk-1], ot in [0..O/32-1].
 *   Record size = oxn_w8a8_kblk_col_bytes(K_blk) = (K_blk / 32) * 1024 + 256 bytes (128B-aligned):
 *     bytes 0 .. (K_blk/32)*1024 - 1 : (K_blk/32) weight.b croutons of 1024 B each
 *                                      byte offset in crouton kt: (kl >> 2)*128 + nl*4 + (kl & 3)
 *     next 128 B                     : float   scales_f32[32] (per-output-channel amax/127.0f)
 *     next 128 B                     : int32_t bias_i32[32]   (-128 * sum_{k in K_blk} q_w[n, k])
 */
#ifndef OXN_W8A8_H
#define OXN_W8A8_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "oxn_proto.h"
#include "oxn_check.h"

#define OXN_W8A8_WT_TILE_BYTES 1024u
#define OXN_W8A8_META_BYTES    256u
#define OXN_W8A8_MAX_K_BLK     2048u

/* OXN_OP_GEMM_W8A8 argument indices into oxn_cmd.a[] */
enum {
    OXN_W8A8_X_SLOT = 0,
    OXN_W8A8_X_OFF,
    OXN_W8A8_W_SLOT,
    OXN_W8A8_W_OFF,
    OXN_W8A8_Y_SLOT,
    OXN_W8A8_Y_OFF,
    OXN_W8A8_T,            /* multiple of 32, 32..65536 */
    OXN_W8A8_K,            /* multiple of K_blk, 64..65536 */
    OXN_W8A8_O,            /* multiple of 32, 32..65536 */
    OXN_W8A8_K_BLK,        /* multiple of 64, 64..2048, divides K */
    OXN_W8A8_FLAGS,        /* OXN_W8A8_F_* */
    OXN_W8A8_SHIFT_PLUS_1, /* 0 = auto shift for 2-pass; 1..9 = explicit shift (a[11]-1 in 0..8) */
    OXN_W8A8_VTCM_CAP,     /* 0 = use all acquired VTCM */
    OXN_W8A8_AUX_OFF = 13, /* RELU2T16 LUT byte offset from W slot base */
    OXN_W8A8_NARGS
};

/* OXN_OP_GEMM_W8A8 flags */
#define OXN_W8A8_F_YCOL    0x01u /* Y in column-major HMX fp16 tiles [O/32][T/32] (else row-major [T/32][O/32]) */
#define OXN_W8A8_F_FWHT64  0x02u /* apply HVX FWHT-64 rotation along K on activations X */
#define OXN_W8A8_F_2PASS   0x04u /* 2-pass shifted 16-bit HMX readout (else 3-pass exact 24-bit) */
#define OXN_W8A8_F_X_TILES 0x08u /* X in standard HMX fp16 activation tiles [T/32][K/32] (else row-major fp16 [T][K]) */
#define OXN_W8A8_F_SWIGLU  0x10u /* Wave 11B: fused gate+up HVX SwiGLU (interleaved [g_j,u_j] -> half-width Y[T,O/2]) */
/* Pairs of consecutive 128-byte HMX vectors share a byte per lane,
 * low vector first, signed q stored as q+8. FP32 scales and i32 bias unchanged. */
#define OXN_W8A8_F_W4      0x20u
#define OXN_W8A8_F_RELU2T16 0x40u
#define OXN_W8A8_F_X_NONNEG 0x80u /* unsigned tiled X with zero point 0 */
#define OXN_W8A8_F_WEIGHT_OUTER 0x100u
#define OXN_W8A8_F_KNOWN    0x1ffu
#define OXN_W8A8_LUT_PAD    63488u /* worst 64 KiB alignment gap in 2 KiB tiles */
#define OXN_W8A8_LUT_BYTES  65536u

static inline size_t oxn_w8a8_wt_byte_idx(uint32_t kl, uint32_t nl) {
    return (size_t)(kl >> 2) * 128u + (size_t)nl * 4u + (kl & 3u);
}

static inline size_t oxn_w8a8_kblk_col_bytes(uint32_t K_blk) {
    return (size_t)(K_blk / 32u) * OXN_W8A8_WT_TILE_BYTES + OXN_W8A8_META_BYTES;
}

static inline size_t oxn_w8a8_weight_bytes(uint32_t O, uint32_t K, uint32_t K_blk) {
    return (size_t)(K / K_blk) * (size_t)(O / 32u) * oxn_w8a8_kblk_col_bytes(K_blk);
}

static inline uint32_t oxn_w8a8_au2048(uint32_t v) {
    return (v + 2047u) & ~2047u;
}

static inline uint32_t oxn_w8a8_auto_shift(uint32_t K_blk) {
    if (K_blk <= 512u) return 3u;
    if (K_blk <= 1024u) return 4u;
    return 5u;
}

static inline uint32_t oxn_w8a8_eff_shift(uint32_t K_blk, uint32_t flags, uint32_t sh1) {
    if (sh1) return sh1 - 1u;
    uint32_t sh = oxn_w8a8_auto_shift(K_blk);
    if ((flags & (OXN_W8A8_F_X_NONNEG | OXN_W8A8_F_2PASS)) ==
        (OXN_W8A8_F_X_NONNEG | OXN_W8A8_F_2PASS)) {
        sh += 1u;
    }
    return sh;
}

/* Minimum VTCM bytes for R64 = 1 (64 rows), C32 = 1 (or C32 = 2 for OXN_W8A8_F_SWIGLU). */
static inline uint32_t oxn_w8a8_vtcm_min(uint32_t K, uint32_t K_blk, uint32_t flags) {
    const uint32_t nkt = K / 32u;
    const uint32_t nkb = K / K_blk;
    const uint32_t rec = (uint32_t)oxn_w8a8_kblk_col_bytes(K_blk);
    const uint32_t n_passes = (flags & OXN_W8A8_F_2PASS) ? 2u : 3u;
    const uint32_t c_min    = (flags & OXN_W8A8_F_SWIGLU) ? 2u : 1u;
    const uint32_t nonneg   = (flags & OXN_W8A8_F_X_NONNEG) != 0u;
    const uint32_t fixed    = (nonneg ? 2048u : 0u)
                            + oxn_w8a8_au2048(nkt * 2048u)
                            + oxn_w8a8_au2048(nkb * 64u * 4u);
    const uint32_t bias_buf = nonneg ? 0u : oxn_w8a8_au2048(c_min * n_passes * 256u);
    const uint32_t ov_prep = 2u * oxn_w8a8_au2048(64u * K_blk * 2u)
                           + oxn_w8a8_au2048(64u * K_blk * 4u);
    const uint32_t ov_gemm = 2u * oxn_w8a8_au2048(c_min * rec)
                           + 2u * bias_buf
                           + 2u * oxn_w8a8_au2048(c_min * 128u)
                           + 2u * oxn_w8a8_au2048(n_passes * c_min * 2048u)
                           + oxn_w8a8_au2048(c_min * 64u * 32u * 4u)
                           + 2u * oxn_w8a8_au2048(2u * 2048u);
    return fixed + (ov_prep > ov_gemm ? ov_prep : ov_gemm);
}

/* Pre-op validation for OXN_OP_GEMM_W8A8, shared by host and DSP. */
static inline int oxn_w8a8_check(const uint32_t * a, const struct oxn_slot_view * slots,
                                 uint32_t vtcm_bytes, uint32_t * detail) {
    if (!a || !slots || !detail) return OXN_E_GEMM_DIMS;
    *detail = 0;

    const uint32_t T     = a[OXN_W8A8_T];
    const uint32_t K     = a[OXN_W8A8_K];
    const uint32_t O     = a[OXN_W8A8_O];
    const uint32_t K_blk = a[OXN_W8A8_K_BLK];
    const uint32_t flags = a[OXN_W8A8_FLAGS];
    const uint32_t sh1   = a[OXN_W8A8_SHIFT_PLUS_1];

    if (!T || (T % 32u) || T > 65536u) { *detail = T; return OXN_E_GEMM_DIMS; }
    if (!K || (K % 64u) || K > 65536u) { *detail = K; return OXN_E_GEMM_DIMS; }
    if (!O || (O % 32u) || O > 65536u) { *detail = O; return OXN_E_GEMM_DIMS; }
    if (!K_blk || (K_blk % 64u) || K_blk > OXN_W8A8_MAX_K_BLK || (K % K_blk)) {
        *detail = K_blk;
        return OXN_E_GEMM_DIMS;
    }
    if ((flags & OXN_W8A8_F_W4) && (K_blk != 64u && K_blk != 128u)) { *detail = K_blk; return OXN_E_GEMM_DIMS; }
    if ((flags & ~OXN_W8A8_F_KNOWN) || ((flags & OXN_W8A8_F_WEIGHT_OUTER) &&
        (K_blk != 512 || !(flags & OXN_W8A8_F_FWHT64) || (flags & OXN_W8A8_F_RELU2T16)))) { *detail = flags; return OXN_E_GEMM_FLAGS; }
    if (sh1 > 9u) { *detail = sh1; return OXN_E_GEMM_FLAGS; }
    /* X_NONNEG (q_a in [0, 255], zero point 0):
     *   - 3-pass: K_blk <= 256 fits worst-case signed 24-bit readout (255*127*256 = 8,290,560 < 2^23).
     *   - 2-pass: K_blk <= 256 at shift == 8 fits worst-case signed 16-bit (32,385 <= 32,767).
     *     For sparse RELU2T16 activations, K_blk <= 512 (shift >= 4, cap 524,272 = 3.16% of 16,581,120)
     *     and K_blk <= 1024 (shift >= 5, cap 1,048,544 = 3.16% of 33,162,240) match signed 2-pass headroom;
     *     auto-shift adds +1 for X_NONNEG | 2PASS (4 for <=512, 5 for <=1024). */
    if (flags & OXN_W8A8_F_X_NONNEG) {
        if (!(flags & OXN_W8A8_F_X_TILES) || (flags & OXN_W8A8_F_FWHT64)) {
            *detail = flags;
            return OXN_E_GEMM_FLAGS;
        }
        if (flags & OXN_W8A8_F_2PASS) {
            const uint32_t eff_sh = oxn_w8a8_eff_shift(K_blk, flags, sh1);
            if (K_blk > 1024u || (K_blk > 512u && eff_sh < 5u) || (K_blk > 256u && eff_sh < 4u)) {
                *detail = flags;
                return OXN_E_GEMM_FLAGS;
            }
        } else if (K_blk > 256u) {
            *detail = flags;
            return OXN_E_GEMM_FLAGS;
        }
    }
    const uint32_t relu2 = flags & OXN_W8A8_F_RELU2T16;
    if (relu2 && (flags & OXN_W8A8_F_SWIGLU)) {
        *detail = flags;
        return OXN_E_GEMM_FLAGS;
    }
    const uint32_t swiglu = (flags & OXN_W8A8_F_SWIGLU) != 0u;
    if (swiglu && (O % 64u)) { *detail = O; return OXN_E_GEMM_DIMS; }

    const uint32_t sl[3]  = { a[OXN_W8A8_X_SLOT], a[OXN_W8A8_W_SLOT], a[OXN_W8A8_Y_SLOT] };
    const uint32_t off[3] = { a[OXN_W8A8_X_OFF],  a[OXN_W8A8_W_OFF],  a[OXN_W8A8_Y_OFF] };
    const uint64_t len[3] = {
        2ull * T * K,
        (uint64_t)(K / K_blk) * (uint64_t)(O / 32u) * ((flags & OXN_W8A8_F_W4) ? 16u * K_blk + 256u : oxn_w8a8_kblk_col_bytes(K_blk)),
        swiglu ? ((uint64_t)T * O) : (2ull * T * O),
    };
    for (int i = 0; i < 3; i++) {
        if (sl[i] >= OXN_MAX_SLOTS || !slots[sl[i]].bytes) {
            *detail = sl[i];
            return OXN_E_GEMM_SLOT_X + i;
        }
    }
    for (int i = 0; i < 3; i++) {
        const uint64_t end = (uint64_t)off[i] + len[i];
        if (end > slots[sl[i]].bytes) {
            *detail = oxn_sat_kib(end - slots[sl[i]].bytes);
            return OXN_E_GEMM_BOUNDS_X + i;
        }
    }
    for (int i = 0; i < 3; i++) {
        if (off[i] & 127u) {
            *detail = off[i];
            return OXN_E_GEMM_ALIGN;
        }
    }
    for (int i = 0; i < 2; i++) {
        if (sl[i] == sl[2] &&
            (uint64_t)off[i] < (uint64_t)off[2] + len[2] &&
            (uint64_t)off[2] < (uint64_t)off[i] + len[i]) {
            *detail = (uint32_t)i;
            return OXN_E_GEMM_OVERLAP;
        }
    }
    if (relu2) {
        const uint32_t aux = a[OXN_W8A8_AUX_OFF];
        const uint64_t end = (uint64_t)aux + OXN_W8A8_LUT_BYTES;
        if (aux & 127u) { *detail = aux; return OXN_E_GEMM_ALIGN; }
        if (end > slots[sl[1]].bytes) {
            *detail = oxn_sat_kib(end - slots[sl[1]].bytes);
            return OXN_E_GEMM_BOUNDS_W;
        }
        if (sl[1] == sl[2] && aux < off[2] + len[2] && off[2] < end) {
            *detail = 1;
            return OXN_E_GEMM_OVERLAP;
        }
    }
    uint32_t cap = a[OXN_W8A8_VTCM_CAP];
    if (!cap || cap > vtcm_bytes) cap = vtcm_bytes;
    const uint32_t vmin = oxn_w8a8_vtcm_min(K, K_blk, flags);
    if (cap < vmin) {
        *detail = vmin;
        return OXN_E_GEMM_VTCM_CAP;
    }
    return OXN_OK;
}

static inline void oxn_w8a8_fwht64_inplace(float *v) {
    for (uint32_t h = 1u; h < 64u; h <<= 1) {
        for (uint32_t i = 0u; i < 64u; i += (h << 1)) {
            for (uint32_t j = i; j < i + h; ++j) {
                float a = v[j], b = v[j + h];
                v[j]     = a + b;
                v[j + h] = a - b;
            }
        }
    }
    for (uint32_t i = 0u; i < 64u; ++i) v[i] *= 0.125f;
}

/* Pack row-major FP32 weights W[O][K] into W8A8 HMX records.
 * If apply_fwht64 != 0, applies normalized FWHT-64 along K before quantization.
 * dst must be at least oxn_w8a8_weight_bytes(O, K, K_blk) bytes, 128B-aligned.
 */
static inline void oxn_w8a8_pack_wt_from_f32(uint8_t * dst, const float * w,
                                             uint32_t O, uint32_t K, uint32_t K_blk,
                                             int apply_fwht64) {
    const uint32_t nkb = K / K_blk;
    const uint32_t not_ = O / 32u;
    const uint32_t nkt_blk = K_blk / 32u;
    const size_t rec_bytes = oxn_w8a8_kblk_col_bytes(K_blk);
    const size_t wt_bytes  = (size_t)nkt_blk * OXN_W8A8_WT_TILE_BYTES;

    memset(dst, 0, oxn_w8a8_weight_bytes(O, K, K_blk));

    float blk_buf[OXN_W8A8_MAX_K_BLK]; /* supports K_blk <= 2048 */
    for (uint32_t kb = 0u; kb < nkb; ++kb) {
        for (uint32_t ot = 0u; ot < not_; ++ot) {
            uint8_t *rec   = dst + ((size_t)kb * not_ + ot) * rec_bytes;
            int8_t  *wt_c  = (int8_t *)rec;
            float   *sc_c  = (float *)(rec + wt_bytes);
            int32_t *bi_c  = (int32_t *)(rec + wt_bytes + 128u);

            for (uint32_t nl = 0u; nl < 32u; ++nl) {
                const uint32_t n = ot * 32u + nl;
                const float *src = w + (size_t)n * K + (size_t)kb * K_blk;
                memcpy(blk_buf, src, (size_t)K_blk * sizeof(float));
                if (apply_fwht64) {
                    for (uint32_t k = 0u; k < K_blk; k += 64u) {
                        oxn_w8a8_fwht64_inplace(blk_buf + k);
                    }
                }
                float amax = 0.0f;
                for (uint32_t k = 0u; k < K_blk; ++k) {
                    float a = blk_buf[k] < 0.0f ? -blk_buf[k] : blk_buf[k];
                    if (a > amax) amax = a;
                }
                float scale = amax * (1.0f / 127.0f);
                float inv_scale = amax > 0.0f ? (127.0f / amax) : 0.0f;
                sc_c[nl] = scale;

                int32_t sum = 0;
                for (uint32_t k = 0u; k < K_blk; ++k) {
                    float x = blk_buf[k] * inv_scale;
                    int32_t q = (int32_t)(x >= 0.0f ? x + 0.5f : x - 0.5f);
                    if (q > 127) q = 127;
                    if (q < -127) q = -127;
                    sum += q;
                    wt_c[(size_t)(k / 32u) * OXN_W8A8_WT_TILE_BYTES + oxn_w8a8_wt_byte_idx(k % 32u, nl)] = (int8_t)q;
                }
                bi_c[nl] = -128 * sum;
            }
        }
    }
}

/* X is tiled FP16. Gamma is K FP32 values. The X mapping serves as
 * the logical edge identifier but is never overwritten. */
static inline int oxn_rms_check(const uint32_t *a, const struct oxn_slot_view *sv, uint32_t flags) {
    if (flags != OXN_BATCH_F_VTCM_FFN && flags != OXN_BATCH_F_MULTI_FFN) return OXN_E_BATCH_ARGS;
    if (a[0] >= OXN_MAX_SLOTS || a[2] >= OXN_MAX_SLOTS || a[0] != a[4] || a[1] != a[5] ||
        ((a[1] | a[3]) & 127) || !a[6] || a[6] > 512 || a[6] % 64 ||
        !a[7] || a[7] > 8192 || (a[7] & (a[7]-1)) || a[7] < 64 ||
        a[1] + 2ull*a[6]*a[7] > sv[a[0]].bytes || a[3] + 4ull*a[7] > sv[a[2]].bytes)
        return OXN_E_BATCH_ARGS;
    // Optional parity check reads reference tiles immediately after gamma.
    if (a[8] > 1 || (a[8] && a[3]+4ull*a[7]+2ull*a[6]*a[7] > sv[a[2]].bytes)) return OXN_E_BATCH_ARGS;
    for (unsigned i = 9; i < 14; ++i) if (a[i]) return OXN_E_BATCH_ARGS;
    return 0;
}

/* Wave 18. Call after checking both records. The shared edge is private
 * scratch, never observable in the mapped slot. Keep 2 MiB for either
 * strip planner, including double buffers and per-worker scratch. */
static inline uint32_t oxn_ffn_edge_bytes(const struct oxn_cmd *pair, uint32_t vtcm) {
    const uint32_t *g = pair[0].a, *d = pair[1].a;
    const uint32_t activations = OXN_W8A8_F_SWIGLU | OXN_W8A8_F_RELU2T16;
    const uint32_t producer = g[OXN_W8A8_FLAGS] & (activations | OXN_W8A8_F_YCOL);
    if (pair[0].op == OXN_OP_RMS_QUANT) {
        if (pair[1].op != OXN_OP_GEMM_W8A8 || g[4] != d[0] || g[5] != d[1] ||
            g[6] != d[6] || g[7] != d[7] || d[12] || d[7] > 8192 || d[6] > 512 ||
            (d[10] & (activations | OXN_W8A8_F_X_TILES | OXN_W8A8_F_X_NONNEG)) != OXN_W8A8_F_X_TILES)
            return 0;
        uint32_t bytes = 2*g[6]*g[7];
        return bytes <= (2u<<20) && bytes + (2u<<20) <= vtcm ? bytes : 0;
    }
    const int relu2 = producer == OXN_W8A8_F_RELU2T16;
    if (pair[0].op != OXN_OP_GEMM_W8A8 || pair[1].op != OXN_OP_GEMM_W8A8 ||
        (!relu2 && (producer != OXN_W8A8_F_SWIGLU || (d[OXN_W8A8_FLAGS] & OXN_W8A8_F_X_NONNEG))) ||
        (d[OXN_W8A8_FLAGS] & (activations | OXN_W8A8_F_X_TILES)) != OXN_W8A8_F_X_TILES ||
        g[OXN_W8A8_Y_SLOT] != d[OXN_W8A8_X_SLOT] || g[OXN_W8A8_Y_OFF] != d[OXN_W8A8_X_OFF] ||
        g[OXN_W8A8_T] != d[OXN_W8A8_T] || g[OXN_W8A8_O] != (relu2 ? 1ull : 2ull) * d[OXN_W8A8_K] ||
        g[OXN_W8A8_K] > 8192u || d[OXN_W8A8_K] > 8192u ||
        g[OXN_W8A8_VTCM_CAP] || d[OXN_W8A8_VTCM_CAP]) return 0;
    const uint64_t bytes = 2ull * g[OXN_W8A8_T] * d[OXN_W8A8_K];
    return bytes <= (2u << 20) && bytes + (2u << 20) <= vtcm ? (uint32_t)bytes : 0;
}

#endif /* OXN_W8A8_H */
