/* SPDX-License-Identifier: MIT
 * Phase 5F.2 Hexagon v73 100%-VTCM-resident INT8 2-layer Transformer micro-drafter
 * (OXN_OP_VTCM_DRAFT = 26).
 *
 * Matches tools/vtcm_drafter_distill.py (OXVD01) byte-for-byte:
 *   - proj_in: [384, 3456]  (concat target_h[3072], embed(tok)[384])
 *   - 2 layers: d=384, 6q/2kv, head_dim=64, squared-ReLU ff=1024
 *   - tied embed/lm_head: [8192, 384]
 *   - INT8 per-row-scale packed as u8 (q_i8 + 128) in [O/32][K/4][32][4] + f32 scale[O]
 *   - Sliding KV cache W=512: K_T[layer][hk][64][512] + V[layer][hk][512][64] in FP16
 *   - Zero DDR weight reads during STEP; single oxn_hvx_pool_submit for 1..=4 steps
 *   - Lock-free L2 .bss per-worker barrier (zero memw_locked on VTCM)
 *   - Zero HVX instructions in T0 driver functions
 */
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "hvx-base.h"
#include "hex-utils.h"
#include "dma-queue.h"
#include "oxn_hvx_pool.h"
#include "oxn_vtcm_draft.h"
#include "../common/oxn_proto.h"
#include "../common/oxn_vtcm_draft_check.h"

#define VD_NEGINF       (-1.0e30f)
#define VD_LOG2E        1.4426950408889634f
#define VD_ATTN_SCALE   0.125f            /* 1 / sqrt(64) exact power of 2 */
#define VD_RMS_EPS      1.0e-6f
#define VD_K_CHUNK      64u
#define VD_N_CHUNKS     (OXN_VDRAFT_WINDOW / VD_K_CHUNK) /* 8 */
#define VD_TILE_BYTES   128u              /* 32 rows * 4 K */

/* Scratch slab layout inside [OXN_VDRAFT_OFF_SCRATCH .. OXN_VDRAFT_VTCM_MIN_BYTES) (524,288 B). */
struct vdraft_hdr {
    uint32_t magic;
    uint32_t abi_ver;
    uint32_t crc;
    uint32_t tail_magic;
    uint32_t kv_pos;
    uint32_t step_count;
    uint32_t kv_floor; /* oldest recoverable cursor since LOAD/RESET */
    uint32_t pad[25];
};

struct vdraft_max_slot {
    float val;
    uint32_t idx;
    uint32_t pad[30];
};

struct vdraft_attn_part {
    float o[OXN_VDRAFT_HEAD_DIM]; /* 256 B */
    float m;
    float l;
    uint32_t pad[30];             /* 128 B */
};

struct vdraft_scratch {
    struct vdraft_hdr hdr;                                                       /* 128 B */
    float rope_hi_cos[32], rope_hi_sin[32];                                      /* 256 B */
    uint32_t cached_rope_hi;                                                     /* 4 B */
    uint8_t pad_hdr[3708];                                                       /* -> 4,096 B */
    float rope_cos[OXN_VDRAFT_WINDOW][32];                                       /* 65,536 B */
    float rope_sin[OXN_VDRAFT_WINDOW][32];                                       /* 65,536 B */
    uint16_t target_h_f16[OXN_VDRAFT_H];                                         /* 6,144 B */
    uint8_t pad_th[2048];                                                        /* -> 8,192 B */
    float h[OXN_VDRAFT_D];                                                       /* 1,536 B */
    uint8_t pad_h[512];                                                          /* -> 2,048 B */
    float base_h[OXN_VDRAFT_D];                                                  /* 1,536 B (W_th @ target_h) */
    uint8_t pad_bh[512];                                                         /* -> 2,048 B */
    float qkv[OXN_VDRAFT_QKV_OUT];                                               /* 2,560 B */
    uint8_t pad_qkv[1536];                                                       /* -> 4,096 B */
    float attn_out[OXN_VDRAFT_D];                                                /* 1,536 B */
    uint8_t pad_ao[512];                                                         /* -> 2,048 B */
    float ff[OXN_VDRAFT_FF];                                                     /* 4,096 B */
    struct vdraft_attn_part attn_part[OXN_POOL_MAX_WORKERS][OXN_VDRAFT_Q_HEADS]; /* 16,128 B */
    uint8_t pad_ap[256];                                                         /* -> 16,384 B */
    struct vdraft_max_slot worker_max[OXN_POOL_MAX_WORKERS];                     /* 896 B */
    uint8_t pad_wm[128];                                                         /* -> 1,024 B */
    uint32_t out_toks[OXN_VDRAFT_MAX_STEPS];                                     /* 16 B */
    float out_logits[OXN_VDRAFT_MAX_STEPS];                                      /* 16 B */
    uint32_t pad_out[24];                                                        /* -> 128 B */
    uint16_t rollback[OXN_VDRAFT_ROLLBACK_SLOTS][OXN_VDRAFT_LAYERS * OXN_VDRAFT_KV_HEADS]
                     [2][OXN_VDRAFT_HEAD_DIM];                                   /* 4,096 B */
    uint16_t k_ring[OXN_VDRAFT_LAYERS * OXN_VDRAFT_KV_HEADS]
                   [OXN_VDRAFT_WINDOW][OXN_VDRAFT_HEAD_DIM];                     /* 262,144 B */
    int8_t _Alignas(128) emb_xq[OXN_VDRAFT_D];                                   /* 384 B */
    int32_t emb_sum[OXN_POOL_MAX_WORKERS];                                       /* 32 B */
};

_Static_assert(sizeof(struct vdraft_hdr) == 128u, "vdraft_hdr 128B");
_Static_assert(offsetof(struct vdraft_scratch, rope_hi_cos) % 128u == 0u, "rope_hi_cos 128B aligned");
_Static_assert(offsetof(struct vdraft_scratch, rope_hi_sin) % 128u == 0u, "rope_hi_sin 128B aligned");
_Static_assert(offsetof(struct vdraft_scratch, rope_cos) == 4096u, "rope_cos at 4KiB");
_Static_assert(sizeof(struct vdraft_max_slot) == 128u, "vdraft_max_slot 128B");
_Static_assert(sizeof(struct vdraft_attn_part) == 384u, "vdraft_attn_part 384B");
_Static_assert(offsetof(struct vdraft_scratch, rollback) % 128u == 0u, "rollback 128B aligned");
_Static_assert(offsetof(struct vdraft_scratch, k_ring) % 128u == 0u, "k_ring 128B aligned");
_Static_assert(sizeof(struct vdraft_scratch) <= OXN_VDRAFT_SCRATCH_BYTES, "vdraft_scratch fits 512 KiB");

struct vdraft_bar_slot {
    atomic_uint phase;
    uint8_t pad[124];
};

static _Alignas(128) struct vdraft_bar_slot g_vdraft_bar[OXN_POOL_MAX_WORKERS];

struct vdraft_step_ctx {
    uint8_t * vtcm;
    uint32_t steps;
    uint32_t seed_tok;
    uint32_t kv_pos0;
};

/* =========================================================================
 * Thread-0 scalar helpers (ZERO HVX instructions!)
 * ========================================================================= */
static inline uint64_t vdraft_cycles(void) {
    uint64_t c;
    __asm__ __volatile__(" %0 = c15:14\n" : "=r"(c));
    return c;
}

static inline void vdraft_bar_reset(uint32_t nw) {
    for (uint32_t i = 0u; i < nw; ++i) {
        atomic_init(&g_vdraft_bar[i].phase, 0u);
    }
}

static inline struct vdraft_scratch * vdraft_sc(uint8_t * vtcm) {
    return (struct vdraft_scratch *)(vtcm + OXN_VDRAFT_OFF_SCRATCH);
}

static inline uint32_t * vdraft_tail_canary(uint8_t * vtcm) {
    return (uint32_t *)(vtcm + OXN_VDRAFT_OFF_NORMS + OXN_VDRAFT_NORM_BYTES);
}

static int oxn_vdraft_vtcm_valid(uint8_t * vtcm, uint32_t vtcm_bytes, uint32_t saved_crc) {
    if (!vtcm || vtcm_bytes < OXN_VDRAFT_VTCM_MIN_BYTES) return 0;
    const struct vdraft_hdr * hdr = &vdraft_sc(vtcm)->hdr;
    if (hdr->magic != OXN_VDRAFT_MAGIC) return 0;
    if (hdr->abi_ver != OXN_VDRAFT_ABI_VER) return 0;
    if (hdr->crc != saved_crc) return 0;
    if (hdr->tail_magic != OXN_VDRAFT_TAIL_MAGIC) return 0;
    if (*vdraft_tail_canary(vtcm) != OXN_VDRAFT_TAIL_MAGIC) return 0;
    return 1;
}

/* Pure-scalar double-precision Cody-Waite sin/cos for absolute RoPE positions.
 * Zero libm sinf/cosf imports required (open_abi/imports.txt clean). */
static void vdraft_sincos_f64(double x, double * out_s, double * out_c) {
    const double inv_pi2 = 0.63661977236758134307553505349006;
    /* 21 significant bits keep q * pi2_hi exact even for a 32-bit quadrant. */
    const double pi2_hi  = 1.57079601287841796875;
    const double pi2_lo  = 3.139164786504813216916397514E-7;

    double qd = x * inv_pi2;
    int64_t q = (qd >= 0.0) ? (int64_t)(qd + 0.5) : (int64_t)(qd - 0.5);
    double r = (x - (double)q * pi2_hi) - (double)q * pi2_lo;
    double r2 = r * r;

    /* sin(r) degree-11 minimax-grade Taylor on [-pi/4, pi/4] */
    double s = 1.0 - r2 * (1.0 / 110.0);
    s = 1.0 - r2 * (1.0 / 72.0) * s;
    s = 1.0 - r2 * (1.0 / 42.0) * s;
    s = 1.0 - r2 * (1.0 / 20.0) * s;
    s = 1.0 - r2 * (1.0 / 6.0) * s;
    s *= r;

    /* cos(r) degree-10 Taylor on [-pi/4, pi/4] */
    double c = 1.0 - r2 * (1.0 / 90.0);
    c = 1.0 - r2 * (1.0 / 56.0) * c;
    c = 1.0 - r2 * (1.0 / 30.0) * c;
    c = 1.0 - r2 * (1.0 / 12.0) * c;
    c = 1.0 - r2 * (1.0 / 2.0) * c;

    switch ((int)(q & 3)) {
        case 0:  *out_s =  s; *out_c =  c; break;
        case 1:  *out_s =  c; *out_c = -s; break;
        case 2:  *out_s = -s; *out_c = -c; break;
        default: *out_s = -c; *out_c =  s; break;
    }
}

static void vdraft_rope_row(uint32_t pos, float * cos_row, float * sin_row) {
    double freq = 1.0;
    for (uint32_t j = 0; j < 32u; ++j) {
        double s, c;
        vdraft_sincos_f64((double)pos * freq, &s, &c);
        sin_row[j] = (float)s;
        cos_row[j] = (float)c;
        freq *= 0.74989420933245585118; /* 10000^(-1/32) */
    }
}

static __attribute__((noinline)) void oxn_vdraft_init_rope(struct vdraft_scratch * sc) {
    for (uint32_t pos = 0; pos < OXN_VDRAFT_WINDOW; ++pos)
        vdraft_rope_row(pos, sc->rope_cos[pos], sc->rope_sin[pos]);
}

static inline uint32_t vdraft_kt_offset(uint32_t slot) {
    return (slot & ~63u) + ((slot & 31u) << 1) + ((slot >> 5) & 1u);
}

/* Write p evicts p-W. Contiguous writes make p % depth an implicit tag for
 * max(W, kv_floor) <= p < kv_pos. Volatile halfwords keep T0 restore scalar;
 * STEP backups run in parallel across HVX workers via vdraft_hvx_backup_slot. */
static void vdraft_transfer_slot(struct vdraft_scratch * sc, volatile uint16_t * kv,
                                 uint32_t p) {
    const uint32_t slot = p & (OXN_VDRAFT_WINDOW - 1u);
    const uint32_t col = vdraft_kt_offset(slot);
    const uint32_t plane = OXN_VDRAFT_WINDOW * OXN_VDRAFT_HEAD_DIM;
    for (uint32_t h = 0; h < OXN_VDRAFT_LAYERS * OXN_VDRAFT_KV_HEADS; ++h) {
        volatile uint16_t * k = kv + h * 2u * plane + col;
        volatile uint16_t * v = kv + (h * 2u + 1u) * plane + slot * OXN_VDRAFT_HEAD_DIM;
        volatile uint16_t (*backup)[OXN_VDRAFT_HEAD_DIM] = sc->rollback[p % OXN_VDRAFT_ROLLBACK_SLOTS][h];
        volatile uint16_t * kr = sc->k_ring[h][slot];
        for (uint32_t d = 0; d < OXN_VDRAFT_HEAD_DIM; ++d) {
            uint16_t kd = backup[0][d];
            k[d * OXN_VDRAFT_WINDOW] = kd;
            kr[d] = kd;
            v[d] = backup[1][d];
        }
    }
}

__attribute__((noinline)) int oxn_vdraft_load(
    uint8_t * vtcm, uint32_t vtcm_bytes, dma_queue * dq,
    const uint8_t * payload_ddr, uint32_t payload_bytes,
    uint32_t expected_crc, int check_crc,
    uint32_t * out_crc, uint32_t * out_pcycles)
{
    if (!vtcm || !dq || !payload_ddr || vtcm_bytes < OXN_VDRAFT_VTCM_MIN_BYTES) return -1;
    if (payload_bytes != OXN_VDRAFT_PAYLOAD_BYTES) return -2;

    uint64_t t0 = vdraft_cycles();
    struct vdraft_scratch * sc = vdraft_sc(vtcm);
    sc->hdr.magic = 0u;

    /* Copy full 6,893,568 B OXVD01 payload DDR -> VTCM via UDMA (100% ARM64-coherent). */
    if (!dma_queue_push(dq, dma_make_data(vtcm, payload_ddr),
                        payload_bytes, payload_bytes, payload_bytes, 1)) {
        return -3;
    }
    dma_queue_pop(dq);

    /* Zero norm padding [6893568..6894080) and sliding KV cache [6894080..7418368). */
    memset(vtcm + OXN_VDRAFT_PAYLOAD_BYTES, 0, OXN_VDRAFT_NORM_PAD_BYTES - OXN_VDRAFT_NORM_BYTES);
    memset(vtcm + OXN_VDRAFT_OFF_KV, 0, OXN_VDRAFT_KV_BYTES);
    memset(&sc->hdr, 0, sizeof(sc->hdr));
    sc->cached_rope_hi = 0u;
    memset(sc->out_toks, 0, sizeof(sc->out_toks));
    memset(sc->out_logits, 0, sizeof(sc->out_logits));

    oxn_vdraft_init_rope(sc);

    uint32_t crc = oxn_vdraft_fnv1a32(vtcm, OXN_VDRAFT_PAYLOAD_BYTES);
    if (out_crc) *out_crc = crc;
    if (check_crc && crc != expected_crc) {
        return -4;
    }

    *vdraft_tail_canary(vtcm) = OXN_VDRAFT_TAIL_MAGIC;
    sc->hdr.crc        = crc;
    sc->hdr.abi_ver    = OXN_VDRAFT_ABI_VER;
    sc->hdr.tail_magic = OXN_VDRAFT_TAIL_MAGIC;
    sc->hdr.kv_pos     = 0u;
    sc->hdr.step_count = 0u;
    sc->hdr.magic      = OXN_VDRAFT_MAGIC;
    asm volatile("syncht" ::: "memory");

    if (out_pcycles) *out_pcycles = (uint32_t)(vdraft_cycles() - t0);
    return 0;
}

__attribute__((noinline)) int oxn_vdraft_reset_kv(
    uint8_t * vtcm, uint32_t vtcm_bytes, uint32_t saved_crc, uint32_t * out_kv_pos)
{
    if (!oxn_vdraft_vtcm_valid(vtcm, vtcm_bytes, saved_crc)) return -1;
    struct vdraft_hdr * hdr = &vdraft_sc(vtcm)->hdr;
    hdr->kv_floor = 0u;
    hdr->kv_pos = 0u;
    if (out_kv_pos) *out_kv_pos = 0u;
    return 0;
}

__attribute__((noinline)) int oxn_vdraft_rewind_kv(
    uint8_t * vtcm, uint32_t vtcm_bytes, uint32_t saved_crc,
    uint32_t new_pos, uint32_t * out_kv_pos)
{
    if (!oxn_vdraft_vtcm_valid(vtcm, vtcm_bytes, saved_crc)) return -1;
    struct vdraft_hdr * hdr = &vdraft_sc(vtcm)->hdr;
    if (new_pos > hdr->kv_pos || new_pos < hdr->kv_floor) return -2;
    for (uint32_t p = hdr->kv_pos; p > new_pos && p > OXN_VDRAFT_WINDOW; --p)
        vdraft_transfer_slot(vdraft_sc(vtcm), (uint16_t *)(vtcm + OXN_VDRAFT_OFF_KV), p - 1u);
    hdr->kv_pos = new_pos;
    if (out_kv_pos) *out_kv_pos = new_pos;
    return 0;
}

__attribute__((noinline)) int oxn_vdraft_crc(
    uint8_t * vtcm, uint32_t vtcm_bytes, uint32_t saved_crc,
    uint32_t * out_live_crc, uint32_t * out_kv_pos, uint32_t * out_ok)
{
    if (!vtcm || vtcm_bytes < OXN_VDRAFT_VTCM_MIN_BYTES) return -1;
    const struct vdraft_hdr * hdr = &vdraft_sc(vtcm)->hdr;
    uint32_t live = oxn_vdraft_fnv1a32(vtcm, OXN_VDRAFT_PAYLOAD_BYTES);
    if (out_live_crc) *out_live_crc = live;
    if (out_kv_pos) *out_kv_pos = hdr->kv_pos;
    int ok = (live == saved_crc)
          && (hdr->magic == OXN_VDRAFT_MAGIC)
          && (hdr->abi_ver == OXN_VDRAFT_ABI_VER)
          && (hdr->crc == saved_crc)
          && (hdr->tail_magic == OXN_VDRAFT_TAIL_MAGIC)
          && (*vdraft_tail_canary(vtcm) == OXN_VDRAFT_TAIL_MAGIC);
    if (out_ok) *out_ok = ok ? 1u : 0u;
    return ok ? 0 : -4;
}

/* =========================================================================
 * HVX helper routines (run exclusively inside pool worker threads!)
 * ========================================================================= */
static inline void vdraft_hvx_bar_sync(uint32_t tid, uint32_t nw, uint32_t * my_phase) {
    asm volatile("syncht" ::: "memory");
    uint32_t next = ++(*my_phase);
    atomic_store_explicit(&g_vdraft_bar[tid].phase, next, memory_order_release);
    for (uint32_t w = 0u; w < nw; ++w) {
        if (w != tid) {
            while ((int32_t)(atomic_load_explicit(&g_vdraft_bar[w].phase, memory_order_acquire) - next) < 0) {
                /* Back off briefly so waiting SMT threads do not steal issue slots from lagging workers. */
                asm volatile("pause(#3)");
            }
        }
    }
}

static inline HVX_Vector vdraft_hvx_hsum_splat_qf32(HVX_Vector v) {
    v = Q6_Vqf32_vadd_Vqf32Vqf32(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vqf32_vadd_Vqf32Vqf32(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vqf32_vadd_Vqf32Vqf32(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vqf32_vadd_Vqf32Vqf32(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vqf32_vadd_Vqf32Vqf32(v, Q6_V_vror_VR(v, 4));
    return v;
}

static inline float vdraft_hvx_hsum_qf32(HVX_Vector v) {
    v = Q6_Vsf_equals_Vqf32(vdraft_hvx_hsum_splat_qf32(v));
    uint32_t bits = (uint32_t)Q6_R_vextract_VR(v, 0);
    float out;
    memcpy(&out, &bits, 4);
    return out;
}

static inline HVX_Vector vdraft_hvx_hmax_splat_f32(HVX_Vector v) {
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 4));
    return v;
}

static inline float vdraft_hvx_hsum_f32(HVX_Vector v) {
    return vdraft_hvx_hsum_qf32(Q6_Vqf32_vadd_VsfVsf(v, Q6_V_vzero()));
}

static inline float vdraft_hvx_hmax_f32(HVX_Vector v) {
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 4));
    uint32_t bits = (uint32_t)Q6_R_vextract_VR(v, 0);
    float out;
    memcpy(&out, &bits, 4);
    return out;
}

static inline float vdraft_hvx_hmax_hf(HVX_Vector v) {
    v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, 4));
    /* Extract two half-words via qf32 conversion of lane 0/1 */
    HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(v, Q6_Vh_vsplat_R(0x3c00));
    HVX_Vector m = Q6_Vsf_vmax_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p)),
                                      Q6_Vsf_equals_Vqf32(Q6_V_hi_W(p)));
    uint32_t bits = (uint32_t)Q6_R_vextract_VR(m, 0);
    float out;
    memcpy(&out, &bits, 4);
    return out;
}

static inline float vdraft_scalar_rsqrt(float x) {
    /* Fast IEEE bit-hack + 3 Newton-Raphson iterations -> full FP32 accuracy. */
    uint32_t i;
    memcpy(&i, &x, 4);
    i = 0x5f375a86u - (i >> 1);
    float y;
    memcpy(&y, &i, 4);
    float xhalf = 0.5f * x;
    y = y * (1.5f - xhalf * y * y);
    y = y * (1.5f - xhalf * y * y);
    y = y * (1.5f - xhalf * y * y);
    return y;
}

static inline float vdraft_scalar_exp2_neg(float y) {
    if (y <= -126.0f) return 0.0f;
    float t = y + 12582912.0f;
    float nf = t - 12582912.0f;
    uint32_t ti;
    memcpy(&ti, &t, 4);
    int32_t ni = (int32_t)(ti - 0x4b400000u);
    float f = y - nf;
    float p = 0.0013333558f * f + 0.0096181291f;
    p = p * f + 0.0555041087f;
    p = p * f + 0.2402265070f;
    p = p * f + 0.6931471806f;
    p = p * f + 1.0f;
    uint32_t sb = (uint32_t)(ni + 127) << 23;
    float s;
    memcpy(&s, &sb, 4);
    return p * s;
}

static inline float vdraft_scalar_rcp_pos(float d) {
    if (!(d > 0.0f)) return 0.0f;
    uint32_t di;
    memcpy(&di, &d, 4);
    uint32_t yi = 0x7ef311c3u - di;
    float y;
    memcpy(&y, &yi, 4);
    float nd = -d;
    y = y * (nd * y + 2.0f);
    y = y * (nd * y + 2.0f);
    y = y * (nd * y + 2.0f);
    return y;
}

static inline void vdraft_hvx_exp2_neg_pair(
    HVX_Vector y0, HVX_Vector y1, HVX_Vector * e0_out, HVX_Vector * e1_out)
{
    const HVX_Vector c_lo    = hvx_vec_splat_f32(-126.0f);
    const HVX_Vector zero    = Q6_V_vzero();
    const HVX_VectorPred ok0 = Q6_Q_vcmp_gt_VsfVsf(y0, c_lo);
    const HVX_VectorPred ok1 = Q6_Q_vcmp_gt_VsfVsf(y1, c_lo);
    y0 = Q6_V_vmux_QVV(ok0, y0, c_lo);
    y1 = Q6_V_vmux_QVV(ok1, y1, c_lo);

    const HVX_Vector magic   = hvx_vec_splat_f32(12582912.0f);
    const HVX_Vector magic_i = Q6_V_vsplat_R(0x4b400000u);
    HVX_Vector t0  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(y0, magic));
    HVX_Vector t1  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(y1, magic));
    HVX_Vector nf0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(t0, magic));
    HVX_Vector nf1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(t1, magic));
    HVX_Vector ni0 = Q6_Vw_vsub_VwVw(t0, magic_i);
    HVX_Vector ni1 = Q6_Vw_vsub_VwVw(t1, magic_i);
    HVX_Vector f0  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(y0, nf0));
    HVX_Vector f1  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(y1, nf1));

    const HVX_Vector c5 = hvx_vec_splat_f32(0.0013333558f);
    const HVX_Vector c4 = hvx_vec_splat_f32(0.0096181291f);
    const HVX_Vector c3 = hvx_vec_splat_f32(0.0555041087f);
    const HVX_Vector c2 = hvx_vec_splat_f32(0.2402265070f);
    const HVX_Vector c1 = hvx_vec_splat_f32(0.6931471806f);
    const HVX_Vector c0 = hvx_vec_splat_f32(1.0f);
    const HVX_Vector b127 = Q6_V_vsplat_R(127);

    HVX_Vector p0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(c5, f0), c4));
    HVX_Vector p1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(c5, f1), c4));
    p0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p0, f0), c3));
    p1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p1, f1), c3));
    p0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p0, f0), c2));
    p1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p1, f1), c2));
    p0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p0, f0), c1));
    p1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p1, f1), c1));
    p0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p0, f0), c0));
    p1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p1, f1), c0));

    HVX_Vector e0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(p0, Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(ni0, b127), 23)));
    HVX_Vector e1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(p1, Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(ni1, b127), 23)));
    *e0_out = Q6_V_vmux_QVV(ok0, e0, zero);
    *e1_out = Q6_V_vmux_QVV(ok1, e1, zero);
}

/* Quantize n_vec*32 floats into signed i8 in [-127, 127], round-to-nearest-even via 12582912.0f.
 * Returns x_scale and writes bias_term = -128 * sum(xq_i8) to *out_neg128_sum. */
static __attribute__((noinline)) float vdraft_hvx_quant_f32_to_i8(
    const float * src, uint32_t n_vec, int8_t * dst_i8, int32_t * out_neg128_sum)
{
    const HVX_Vector abs_m = Q6_V_vsplat_R(0x7fffffffu);
    HVX_Vector vmax = Q6_V_vzero();
    for (uint32_t i = 0u; i < n_vec; ++i) {
        HVX_Vector v = hvx_vmem(src + i * 32u);
        vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vand_VV(v, abs_m));
    }
    float max_abs = vdraft_hvx_hmax_f32(vmax);
    if (max_abs <= 0.0f) {
        for (uint32_t i = 0u; i < n_vec * 32u / 128u; ++i) {
            hvx_vmem(dst_i8 + i * 128u) = Q6_V_vzero();
        }
        *out_neg128_sum = 0;
        return 1.0f;
    }
    float x_scale = max_abs * (1.0f / 127.0f);
    HVX_Vector vinv = hvx_vec_splat_f32(127.0f / max_abs);
    const HVX_Vector magic   = hvx_vec_splat_f32(12582912.0f);
    const HVX_Vector magic_i = Q6_V_vsplat_R(0x4b400000u);
    const HVX_Vector vmin_i  = Q6_V_vsplat_R((uint32_t)(-127));
    const HVX_Vector vmax_i  = Q6_V_vsplat_R(127u);
    HVX_Vector vsum = Q6_V_vzero();

    for (uint32_t i = 0u; i < n_vec; i += 4u) {
        HVX_Vector q0 = Q6_Vw_vsub_VwVw(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(src + (i + 0u) * 32u), vinv), magic)), magic_i);
        HVX_Vector q1 = Q6_Vw_vsub_VwVw(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(src + (i + 1u) * 32u), vinv), magic)), magic_i);
        HVX_Vector q2 = Q6_Vw_vsub_VwVw(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(src + (i + 2u) * 32u), vinv), magic)), magic_i);
        HVX_Vector q3 = Q6_Vw_vsub_VwVw(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(src + (i + 3u) * 32u), vinv), magic)), magic_i);
        q0 = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(q0, vmin_i), vmax_i);
        q1 = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(q1, vmin_i), vmax_i);
        q2 = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(q2, vmin_i), vmax_i);
        q3 = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(q3, vmin_i), vmax_i);
        vsum = Q6_Vw_vadd_VwVw(vsum, Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(q0, q1), Q6_Vw_vadd_VwVw(q2, q3)));
        HVX_Vector h01 = Q6_Vh_vpacke_VwVw(q1, q0);
        HVX_Vector h23 = Q6_Vh_vpacke_VwVw(q3, q2);
        hvx_vmem(dst_i8 + i * 32u) = Q6_Vb_vpacke_VhVh(h23, h01);
    }
    /* Horizontal int32 sum */
    vsum = Q6_Vw_vadd_VwVw(vsum, Q6_V_vror_VR(vsum, 64));
    vsum = Q6_Vw_vadd_VwVw(vsum, Q6_V_vror_VR(vsum, 32));
    vsum = Q6_Vw_vadd_VwVw(vsum, Q6_V_vror_VR(vsum, 16));
    vsum = Q6_Vw_vadd_VwVw(vsum, Q6_V_vror_VR(vsum, 8));
    vsum = Q6_Vw_vadd_VwVw(vsum, Q6_V_vror_VR(vsum, 4));
    *out_neg128_sum = -128 * (int32_t)Q6_R_vextract_VR(vsum, 0);
    return x_scale;
}

/* Fused RMSNorm(x[384], w[384]) -> quant_i8 in L1 (n_vec = 12, 384 B).
 * Keeps all 12 normalized vectors in HVX registers (zero L1 tmp buffer bounce!). */
static __attribute__((noinline)) float vdraft_hvx_rmsnorm_quant384(
    const float * x, const float * norm_w, int8_t * dst_i8, int32_t * out_neg128_sum)
{
    HVX_Vector x0 = hvx_vmem(x +  0u), x1 = hvx_vmem(x +  32u), x2 = hvx_vmem(x +  64u), x3 = hvx_vmem(x +  96u);
    HVX_Vector x4 = hvx_vmem(x + 128u), x5 = hvx_vmem(x + 160u), x6 = hvx_vmem(x + 192u), x7 = hvx_vmem(x + 224u);
    HVX_Vector x8 = hvx_vmem(x + 256u), x9 = hvx_vmem(x + 288u), x10 = hvx_vmem(x + 320u), x11 = hvx_vmem(x + 352u);
    HVX_Vector vss0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x0, x0), Q6_Vqf32_vmpy_VsfVsf(x1, x1));
    HVX_Vector vss1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x2, x2), Q6_Vqf32_vmpy_VsfVsf(x3, x3));
    HVX_Vector vss2 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x4, x4), Q6_Vqf32_vmpy_VsfVsf(x5, x5));
    HVX_Vector vss3 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x6, x6), Q6_Vqf32_vmpy_VsfVsf(x7, x7));
    vss0 = Q6_Vqf32_vadd_Vqf32Vqf32(vss0, Q6_Vqf32_vmpy_VsfVsf(x8, x8));
    vss1 = Q6_Vqf32_vadd_Vqf32Vqf32(vss1, Q6_Vqf32_vmpy_VsfVsf(x9, x9));
    vss2 = Q6_Vqf32_vadd_Vqf32Vqf32(vss2, Q6_Vqf32_vmpy_VsfVsf(x10, x10));
    vss3 = Q6_Vqf32_vadd_Vqf32Vqf32(vss3, Q6_Vqf32_vmpy_VsfVsf(x11, x11));
    HVX_Vector vss = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(vss0, vss1), Q6_Vqf32_vadd_Vqf32Vqf32(vss2, vss3));
    float mean_sq = vdraft_hvx_hsum_f32(Q6_Vsf_equals_Vqf32(vss)) * (1.0f / (float)OXN_VDRAFT_D);
    HVX_Vector vinv_rms = hvx_vec_splat_f32(vdraft_scalar_rsqrt(mean_sq + VD_RMS_EPS));
    const HVX_Vector abs_m = Q6_V_vsplat_R(0x7fffffffu);

    x0  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x0,  vinv_rms)), hvx_vmem(norm_w +   0u)));
    x1  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x1,  vinv_rms)), hvx_vmem(norm_w +  32u)));
    x2  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x2,  vinv_rms)), hvx_vmem(norm_w +  64u)));
    x3  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x3,  vinv_rms)), hvx_vmem(norm_w +  96u)));
    x4  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x4,  vinv_rms)), hvx_vmem(norm_w + 128u)));
    x5  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x5,  vinv_rms)), hvx_vmem(norm_w + 160u)));
    x6  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x6,  vinv_rms)), hvx_vmem(norm_w + 192u)));
    x7  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x7,  vinv_rms)), hvx_vmem(norm_w + 224u)));
    x8  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x8,  vinv_rms)), hvx_vmem(norm_w + 256u)));
    x9  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x9,  vinv_rms)), hvx_vmem(norm_w + 288u)));
    x10 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x10, vinv_rms)), hvx_vmem(norm_w + 320u)));
    x11 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x11, vinv_rms)), hvx_vmem(norm_w + 352u)));

    HVX_Vector m0 = Q6_Vsf_vmax_VsfVsf(Q6_V_vand_VV(x0, abs_m), Q6_V_vand_VV(x1, abs_m));
    HVX_Vector m1 = Q6_Vsf_vmax_VsfVsf(Q6_V_vand_VV(x2, abs_m), Q6_V_vand_VV(x3, abs_m));
    HVX_Vector m2 = Q6_Vsf_vmax_VsfVsf(Q6_V_vand_VV(x4, abs_m), Q6_V_vand_VV(x5, abs_m));
    HVX_Vector m3 = Q6_Vsf_vmax_VsfVsf(Q6_V_vand_VV(x6, abs_m), Q6_V_vand_VV(x7, abs_m));
    m0 = Q6_Vsf_vmax_VsfVsf(m0, Q6_V_vand_VV(x8, abs_m));
    m1 = Q6_Vsf_vmax_VsfVsf(m1, Q6_V_vand_VV(x9, abs_m));
    m2 = Q6_Vsf_vmax_VsfVsf(m2, Q6_V_vand_VV(x10, abs_m));
    m3 = Q6_Vsf_vmax_VsfVsf(m3, Q6_V_vand_VV(x11, abs_m));
    HVX_Vector vmax = Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmax_VsfVsf(m0, m1), Q6_Vsf_vmax_VsfVsf(m2, m3));

    float max_abs = vdraft_hvx_hmax_f32(vmax);
    if (max_abs <= 0.0f) {
        hvx_vmem(dst_i8 +   0u) = Q6_V_vzero();
        hvx_vmem(dst_i8 + 128u) = Q6_V_vzero();
        hvx_vmem(dst_i8 + 256u) = Q6_V_vzero();
        *out_neg128_sum = 0;
        return 1.0f;
    }
    float x_scale = max_abs * (1.0f / 127.0f);
    HVX_Vector vinv = hvx_vec_splat_f32(127.0f / max_abs);
    const HVX_Vector magic   = hvx_vec_splat_f32(12582912.0f);
    const HVX_Vector magic_i = Q6_V_vsplat_R(0x4b400000u);
    const HVX_Vector vmin_i  = Q6_V_vsplat_R((uint32_t)(-127));
    const HVX_Vector vmax_i  = Q6_V_vsplat_R(127u);

    #define VD_QUANT_1(vx_) \
        Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(Q6_Vw_vsub_VwVw(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf((vx_), vinv), magic)), magic_i), vmin_i), vmax_i)
    HVX_Vector q0 = VD_QUANT_1(x0), q1 = VD_QUANT_1(x1), q2 = VD_QUANT_1(x2), q3 = VD_QUANT_1(x3);
    HVX_Vector vsum = Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(q0, q1), Q6_Vw_vadd_VwVw(q2, q3));
    hvx_vmem(dst_i8 + 0u) = Q6_Vb_vpacke_VhVh(Q6_Vh_vpacke_VwVw(q3, q2), Q6_Vh_vpacke_VwVw(q1, q0));
    q0 = VD_QUANT_1(x4); q1 = VD_QUANT_1(x5); q2 = VD_QUANT_1(x6); q3 = VD_QUANT_1(x7);
    vsum = Q6_Vw_vadd_VwVw(vsum, Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(q0, q1), Q6_Vw_vadd_VwVw(q2, q3)));
    hvx_vmem(dst_i8 + 128u) = Q6_Vb_vpacke_VhVh(Q6_Vh_vpacke_VwVw(q3, q2), Q6_Vh_vpacke_VwVw(q1, q0));
    q0 = VD_QUANT_1(x8); q1 = VD_QUANT_1(x9); q2 = VD_QUANT_1(x10); q3 = VD_QUANT_1(x11);
    vsum = Q6_Vw_vadd_VwVw(vsum, Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(q0, q1), Q6_Vw_vadd_VwVw(q2, q3)));
    hvx_vmem(dst_i8 + 256u) = Q6_Vb_vpacke_VhVh(Q6_Vh_vpacke_VwVw(q3, q2), Q6_Vh_vpacke_VwVw(q1, q0));
    #undef VD_QUANT_1

    vsum = Q6_Vw_vadd_VwVw(vsum, Q6_V_vror_VR(vsum, 64));
    vsum = Q6_Vw_vadd_VwVw(vsum, Q6_V_vror_VR(vsum, 32));
    vsum = Q6_Vw_vadd_VwVw(vsum, Q6_V_vror_VR(vsum, 16));
    vsum = Q6_Vw_vadd_VwVw(vsum, Q6_V_vror_VR(vsum, 8));
    vsum = Q6_Vw_vadd_VwVw(vsum, Q6_V_vror_VR(vsum, 4));
    *out_neg128_sum = -128 * (int32_t)Q6_R_vextract_VR(vsum, 0);
    return x_scale;
}

/* Compute max |target_h_f16[0..3072]| once per STEP call using HVX. */
static __attribute__((noinline)) float vdraft_hvx_max_abs_hf3072(const uint16_t * src_hf) {
    const HVX_Vector mask = Q6_Vh_vsplat_R(0x7fffu);
    HVX_Vector vmax = Q6_V_vzero();
    for (uint32_t i = 0u; i < 48u; ++i) {
        HVX_Vector v = Q6_V_vand_VV(hvx_vmem(src_hf + i * 64u), mask);
        vmax = Q6_Vhf_vmax_VhfVhf(vmax, v);
    }
    return vdraft_hvx_hmax_hf(vmax);
}

/* Quantize target_h_f16[3072] ONCE per STEP call into L1 int8_t[3072] using Q6_Wqf32_vmpy_VhfVhf. */
static __attribute__((noinline)) float vdraft_hvx_quant_target_h(
    const uint16_t * target_h_f16, float max_abs_th,
    int8_t * dst_i8, int32_t * out_neg128_sum)
{
    if (max_abs_th <= 0.0f) {
        for (uint32_t i = 0u; i < 24u; ++i) hvx_vmem(dst_i8 + i * 128u) = Q6_V_vzero();
        *out_neg128_sum = 0;
        return 1.0f;
    }
    float x_scale = max_abs_th * (1.0f / 127.0f);
    HVX_Vector vinv   = hvx_vec_splat_f32(127.0f / max_abs_th);
    HVX_Vector vinv_q = Q6_Vqf32_vadd_VsfVsf(vinv, Q6_V_vzero());
    const HVX_Vector one_hf  = Q6_Vh_vsplat_R(0x3c00u);
    const HVX_Vector magic   = hvx_vec_splat_f32(12582912.0f);
    const HVX_Vector magic_i = Q6_V_vsplat_R(0x4b400000u);
    const HVX_Vector vmin_i  = Q6_V_vsplat_R((uint32_t)(-127));
    const HVX_Vector vmax_i  = Q6_V_vsplat_R(127u);
    HVX_Vector vsum = Q6_V_vzero();

    for (uint32_t i = 0u; i < 48u; i += 2u) {
        HVX_VectorPair p0 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(hvx_vmem(target_h_f16 + (i + 0u) * 64u)), one_hf);
        HVX_VectorPair p1 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(hvx_vmem(target_h_f16 + (i + 1u) * 64u)), one_hf);
        HVX_Vector q0 = Q6_Vw_vsub_VwVw(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(p0), vinv_q), magic)), magic_i);
        HVX_Vector q1 = Q6_Vw_vsub_VwVw(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(p0), vinv_q), magic)), magic_i);
        HVX_Vector q2 = Q6_Vw_vsub_VwVw(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(p1), vinv_q), magic)), magic_i);
        HVX_Vector q3 = Q6_Vw_vsub_VwVw(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(p1), vinv_q), magic)), magic_i);
        q0 = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(q0, vmin_i), vmax_i);
        q1 = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(q1, vmin_i), vmax_i);
        q2 = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(q2, vmin_i), vmax_i);
        q3 = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(q3, vmin_i), vmax_i);
        vsum = Q6_Vw_vadd_VwVw(vsum, Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(q0, q1), Q6_Vw_vadd_VwVw(q2, q3)));
        hvx_vmem(dst_i8 + i * 64u) = Q6_Vb_vpacke_VhVh(Q6_Vh_vpacke_VwVw(q3, q2), Q6_Vh_vpacke_VwVw(q1, q0));
    }
    vsum = Q6_Vw_vadd_VwVw(vsum, Q6_V_vror_VR(vsum, 64));
    vsum = Q6_Vw_vadd_VwVw(vsum, Q6_V_vror_VR(vsum, 32));
    vsum = Q6_Vw_vadd_VwVw(vsum, Q6_V_vror_VR(vsum, 16));
    vsum = Q6_Vw_vadd_VwVw(vsum, Q6_V_vror_VR(vsum, 8));
    vsum = Q6_Vw_vadd_VwVw(vsum, Q6_V_vror_VR(vsum, 4));
    *out_neg128_sum = -128 * (int32_t)Q6_R_vextract_VR(vsum, 0);
    return x_scale;
}

/* Fast embed(tok)[384] -> L1 int8_t[384] using 32-bit packed loads (already quantized in VTCM!).
 * Because embed rows are ALREADY stored as u8 = q_i8 + 128 with one shared per-row scale `emb_s[tok]`,
 * converting u8 -> i8 is literally XOR 0x80808080u — ZERO float conversion, ZERO max-abs scan! */
static inline void vdraft_range(uint32_t total, uint32_t tid, uint32_t nw,
                                uint32_t * beg, uint32_t * end);

/* Parallel XOR-0x80 embed(tok)[384] -> sc->emb_xq[384] across workers.
 * Eliminates 4-way colliding scalar memw reads at 128B VTCM bank stride! */
static __attribute__((noinline)) void vdraft_hvx_embed_to_sc(
    const uint8_t * emb_w, uint32_t tok,
    int8_t * dst_i8, int32_t * out_sum, uint32_t tid, uint32_t nw)
{
    const uint32_t rt = tok >> 5;
    const uint32_t rl = tok & 31u;
    uint32_t beg, end;
    vdraft_range(96u, tid, nw, &beg, &end);
    const uint32_t * row_u32 = (const uint32_t *)(emb_w + (size_t)rt * (96u * VD_TILE_BYTES) + rl * 4u) + beg * 32u;
    uint32_t * dst_u32 = (uint32_t *)dst_i8 + beg;
    uint32_t s0 = 0u, s1 = 0u;
    uint32_t bm = 0x00ff00ffu;
    uint32_t xm = 0x80808080u;
    asm("" : "+r"(bm), "+r"(xm));
    uint32_t k = beg;
    for (; k + 4u <= end; k += 4u) {
        uint32_t w0 = row_u32[0u * 32u];
        uint32_t w1 = row_u32[1u * 32u];
        uint32_t w2 = row_u32[2u * 32u];
        uint32_t w3 = row_u32[3u * 32u];
        row_u32 += 4u * 32u;
        dst_u32[0] = w0 ^ xm;
        dst_u32[1] = w1 ^ xm;
        dst_u32[2] = w2 ^ xm;
        dst_u32[3] = w3 ^ xm;
        dst_u32 += 4u;
        s0 += (w0 & bm) + ((w0 >> 8) & bm) + (w1 & bm) + ((w1 >> 8) & bm);
        s1 += (w2 & bm) + ((w2 >> 8) & bm) + (w3 & bm) + ((w3 >> 8) & bm);
    }
    for (; k < end; ++k) {
        uint32_t w0 = *row_u32;
        row_u32 += 32u;
        *dst_u32++ = w0 ^ xm;
        s0 += (w0 & bm) + ((w0 >> 8) & bm);
    }
    uint32_t sum_u8 = (s0 & 0xffffu) + (s0 >> 16) + (s1 & 0xffffu) + (s1 >> 16);
    out_sum[tid] = (int32_t)sum_u8;
}

/* Pure 1.00 packet/vector INT8 vrmpyacc kernels (4-row-tile and 3-row-tile).
 * Overlaps scalar xq load with the last vrmpy of each kt (zero load-to-use stall,
 * zero address-add immext packets!). Preserves exact bitwise int32 sum. */
static inline void vdraft_kloop_4t(
    HVX_Vector * a0, HVX_Vector * a1, HVX_Vector * a2, HVX_Vector * a3,
    const uint8_t * p0, const uint8_t * p1, const uint8_t * p2, const uint8_t * p3,
    const uint32_t * xq, uint32_t k_tiles)
{
    if (!k_tiles) return;
    HVX_Vector v0 = *a0, v1 = *a1, v2 = *a2, v3 = *a3;
    HVX_Vector w0, w1, w2, w3;
    int32_t xr = (int32_t)*xq++;
    if (k_tiles == 1u) {
        w0 = hvx_vmem(p0); w1 = hvx_vmem(p1); w2 = hvx_vmem(p2); w3 = hvx_vmem(p3);
        *a0 = Q6_Vw_vrmpyacc_VwVubRb(v0, w0, xr);
        *a1 = Q6_Vw_vrmpyacc_VwVubRb(v1, w1, xr);
        *a2 = Q6_Vw_vrmpyacc_VwVubRb(v2, w2, xr);
        *a3 = Q6_Vw_vrmpyacc_VwVubRb(v3, w3, xr);
        return;
    }
    asm volatile(
        "{\n"
        "  %4 = vmem(%8++#1)\n"
        "}\n"
        "{\n"
        "  %5 = vmem(%9++#1)\n"
        "}\n"
        "{\n"
        "  %6 = vmem(%10++#1)\n"
        "}\n"
        "{\n"
        "  %7 = vmem(%11++#1)\n"
        "}\n"
        "loop0(1f, %14)\n"
        ".falign\n"
        "1:\n"
        "{\n"
        "  %0.w += vrmpy(%4.ub, %13.b)\n"
        "  %4 = vmem(%8++#1)\n"
        "}\n"
        "{\n"
        "  %1.w += vrmpy(%5.ub, %13.b)\n"
        "  %5 = vmem(%9++#1)\n"
        "}\n"
        "{\n"
        "  %2.w += vrmpy(%6.ub, %13.b)\n"
        "  %6 = vmem(%10++#1)\n"
        "}\n"
        "{\n"
        "  %3.w += vrmpy(%7.ub, %13.b)\n"
        "  %7 = vmem(%11++#1)\n"
        "  %13 = memw(%12++#4)\n"
        "}:endloop0\n"
        "{\n"
        "  %0.w += vrmpy(%4.ub, %13.b)\n"
        "}\n"
        "{\n"
        "  %1.w += vrmpy(%5.ub, %13.b)\n"
        "}\n"
        "{\n"
        "  %2.w += vrmpy(%6.ub, %13.b)\n"
        "}\n"
        "{\n"
        "  %3.w += vrmpy(%7.ub, %13.b)\n"
        "}\n"
        : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3),
          "=&v"(w0), "=&v"(w1), "=&v"(w2), "=&v"(w3),
          "+r"(p0), "+r"(p1), "+r"(p2), "+r"(p3),
          "+r"(xq), "+r"(xr)
        : "r"(k_tiles - 1u)
        : "lc0", "sa0", "memory"
    );
    *a0 = v0; *a1 = v1; *a2 = v2; *a3 = v3;
}

static inline void vdraft_kloop_3t(
    HVX_Vector * a0, HVX_Vector * a1, HVX_Vector * a2,
    const uint8_t * p0, const uint8_t * p1, const uint8_t * p2,
    const uint32_t * xq, uint32_t k_tiles)
{
    if (!k_tiles) return;
    HVX_Vector v0 = *a0, v1 = *a1, v2 = *a2;
    HVX_Vector w0, w1, w2;
    int32_t xr = (int32_t)*xq++;
    if (k_tiles == 1u) {
        w0 = hvx_vmem(p0); w1 = hvx_vmem(p1); w2 = hvx_vmem(p2);
        *a0 = Q6_Vw_vrmpyacc_VwVubRb(v0, w0, xr);
        *a1 = Q6_Vw_vrmpyacc_VwVubRb(v1, w1, xr);
        *a2 = Q6_Vw_vrmpyacc_VwVubRb(v2, w2, xr);
        return;
    }
    asm volatile(
        "{\n"
        "  %3 = vmem(%6++#1)\n"
        "}\n"
        "{\n"
        "  %4 = vmem(%7++#1)\n"
        "}\n"
        "{\n"
        "  %5 = vmem(%8++#1)\n"
        "}\n"
        "loop0(1f, %11)\n"
        ".falign\n"
        "1:\n"
        "{\n"
        "  %0.w += vrmpy(%3.ub, %10.b)\n"
        "  %3 = vmem(%6++#1)\n"
        "}\n"
        "{\n"
        "  %1.w += vrmpy(%4.ub, %10.b)\n"
        "  %4 = vmem(%7++#1)\n"
        "}\n"
        "{\n"
        "  %2.w += vrmpy(%5.ub, %10.b)\n"
        "  %5 = vmem(%8++#1)\n"
        "  %10 = memw(%9++#4)\n"
        "}:endloop0\n"
        "{\n"
        "  %0.w += vrmpy(%3.ub, %10.b)\n"
        "}\n"
        "{\n"
        "  %1.w += vrmpy(%4.ub, %10.b)\n"
        "}\n"
        "{\n"
        "  %2.w += vrmpy(%5.ub, %10.b)\n"
        "}\n"
        : "+v"(v0), "+v"(v1), "+v"(v2),
          "=&v"(w0), "=&v"(w1), "=&v"(w2),
          "+r"(p0), "+r"(p1), "+r"(p2),
          "+r"(xq), "+r"(xr)
        : "r"(k_tiles - 1u)
        : "lc0", "sa0", "memory"
    );
    *a0 = v0; *a1 = v1; *a2 = v2;
}

static inline void vdraft_kloop_1t(
    HVX_Vector * a0,
    const uint8_t * p0,
    const uint32_t * xq, uint32_t k_tiles)
{
    if (!k_tiles) return;
    HVX_Vector v0 = *a0;
    HVX_Vector w0;
    int32_t xr = (int32_t)*xq++;
    if (k_tiles == 1u) {
        w0 = hvx_vmem(p0);
        *a0 = Q6_Vw_vrmpyacc_VwVubRb(v0, w0, xr);
        return;
    }
    asm volatile(
        "{\n"
        "  %1 = vmem(%2++#1)\n"
        "}\n"
        "loop0(1f, %5)\n"
        ".falign\n"
        "1:\n"
        "{\n"
        "  %0.w += vrmpy(%1.ub, %4.b)\n"
        "  %1 = vmem(%2++#1)\n"
        "  %4 = memw(%3++#4)\n"
        "}:endloop0\n"
        "{\n"
        "  %0.w += vrmpy(%1.ub, %4.b)\n"
        "}\n"
        : "+v"(v0), "=&v"(w0), "+r"(p0), "+r"(xq), "+r"(xr)
        : "r"(k_tiles - 1u)
        : "lc0", "sa0", "memory"
    );
    *a0 = v0;
}

/* Strided INT8 per-row-scale matvec for split proj_in (k_start..k_start+k_len inside k_total_tiles). */
static __attribute__((noinline)) void vdraft_hvx_matvec_slice(
    const uint8_t * w_base, const float * s_base,
    const uint32_t * xq_u32, uint32_t k_off_tiles, uint32_t k_len_tiles, uint32_t k_total_tiles,
    int32_t neg128_sum, float x_scale,
    const float * base_y, float * y, uint32_t rt_begin, uint32_t rt_end)
{
    const HVX_Vector vbias = Q6_V_vsplat_R((uint32_t)neg128_sum);
    const HVX_Vector vxs   = hvx_vec_splat_f32(x_scale);
    const uint32_t tile_stride_bytes = k_total_tiles * VD_TILE_BYTES;
    const uint32_t k_byte_off = k_off_tiles * VD_TILE_BYTES;

    uint32_t rt = rt_begin;
    for (; rt + 4u <= rt_end; rt += 4u) {
        const uint8_t * p0 = w_base + (size_t)(rt + 0u) * tile_stride_bytes + k_byte_off;
        const uint8_t * p1 = p0 + tile_stride_bytes;
        const uint8_t * p2 = p1 + tile_stride_bytes;
        const uint8_t * p3 = p2 + tile_stride_bytes;
        HVX_Vector a0 = vbias, a1 = vbias, a2 = vbias, a3 = vbias;
        vdraft_kloop_4t(&a0, &a1, &a2, &a3, p0, p1, p2, p3, xq_u32, k_len_tiles);
        HVX_Vector o0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(a0), hvx_vmem(s_base + (rt + 0u) * 32u))), vxs));
        HVX_Vector o1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(a1), hvx_vmem(s_base + (rt + 1u) * 32u))), vxs));
        HVX_Vector o2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(a2), hvx_vmem(s_base + (rt + 2u) * 32u))), vxs));
        HVX_Vector o3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(a3), hvx_vmem(s_base + (rt + 3u) * 32u))), vxs));
        if (base_y) {
            o0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(hvx_vmem(base_y + (rt + 0u) * 32u), o0));
            o1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(hvx_vmem(base_y + (rt + 1u) * 32u), o1));
            o2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(hvx_vmem(base_y + (rt + 2u) * 32u), o2));
            o3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(hvx_vmem(base_y + (rt + 3u) * 32u), o3));
        }
        hvx_vmem(y + (rt + 0u) * 32u) = o0;
        hvx_vmem(y + (rt + 1u) * 32u) = o1;
        hvx_vmem(y + (rt + 2u) * 32u) = o2;
        hvx_vmem(y + (rt + 3u) * 32u) = o3;
    }
    if (rt + 3u <= rt_end) {
        const uint8_t * p0 = w_base + (size_t)(rt + 0u) * tile_stride_bytes + k_byte_off;
        const uint8_t * p1 = p0 + tile_stride_bytes;
        const uint8_t * p2 = p1 + tile_stride_bytes;
        HVX_Vector a0 = vbias, a1 = vbias, a2 = vbias;
        vdraft_kloop_3t(&a0, &a1, &a2, p0, p1, p2, xq_u32, k_len_tiles);
        HVX_Vector o0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(a0), hvx_vmem(s_base + (rt + 0u) * 32u))), vxs));
        HVX_Vector o1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(a1), hvx_vmem(s_base + (rt + 1u) * 32u))), vxs));
        HVX_Vector o2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(a2), hvx_vmem(s_base + (rt + 2u) * 32u))), vxs));
        if (base_y) {
            o0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(hvx_vmem(base_y + (rt + 0u) * 32u), o0));
            o1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(hvx_vmem(base_y + (rt + 1u) * 32u), o1));
            o2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(hvx_vmem(base_y + (rt + 2u) * 32u), o2));
        }
        hvx_vmem(y + (rt + 0u) * 32u) = o0;
        hvx_vmem(y + (rt + 1u) * 32u) = o1;
        hvx_vmem(y + (rt + 2u) * 32u) = o2;
        rt += 3u;
    }
    for (; rt < rt_end; ++rt) {
        const HVX_Vector * p0 = (const HVX_Vector *)(w_base + (size_t)rt * tile_stride_bytes + k_byte_off);
        HVX_Vector a0 = vbias;
        for (uint32_t kt = 0u; kt < k_len_tiles; ++kt) {
            a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, *p0++, (int32_t)xq_u32[kt]);
        }
        HVX_Vector o0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(a0), hvx_vmem(s_base + rt * 32u))), vxs));
        if (base_y) {
            o0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(hvx_vmem(base_y + rt * 32u), o0));
        }
        hvx_vmem(y + rt * 32u) = o0;
    }
}

/* INT8 per-row-scale matvec over row-tile range [rt_begin, rt_end).
 * Mode: 0 = store, 1 = residual add (y += out), 2 = sqReLU (max(out,0)^2). */
static __attribute__((noinline)) void vdraft_hvx_matvec(
    const uint8_t * w_base, const float * s_base,
    const uint32_t * xq_u32, uint32_t k_tiles,
    int32_t neg128_sum, float x_scale,
    float * y, uint32_t rt_begin, uint32_t rt_end, int mode)
{
    const HVX_Vector vbias = Q6_V_vsplat_R((uint32_t)neg128_sum);
    const HVX_Vector vxs   = hvx_vec_splat_f32(x_scale);
    const HVX_Vector vzero = Q6_V_vzero();
    const uint32_t tile_stride_bytes = k_tiles * VD_TILE_BYTES;

    uint32_t rt = rt_begin;
    for (; rt + 4u <= rt_end; rt += 4u) {
        const uint8_t * p0 = w_base + (size_t)(rt + 0u) * tile_stride_bytes;
        const uint8_t * p1 = p0 + tile_stride_bytes;
        const uint8_t * p2 = p1 + tile_stride_bytes;
        const uint8_t * p3 = p2 + tile_stride_bytes;
        HVX_Vector a0 = vbias, a1 = vbias, a2 = vbias, a3 = vbias;
        vdraft_kloop_4t(&a0, &a1, &a2, &a3, p0, p1, p2, p3, xq_u32, k_tiles);
        HVX_Vector o0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(a0), hvx_vmem(s_base + (rt + 0u) * 32u))), vxs));
        HVX_Vector o1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(a1), hvx_vmem(s_base + (rt + 1u) * 32u))), vxs));
        HVX_Vector o2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(a2), hvx_vmem(s_base + (rt + 2u) * 32u))), vxs));
        HVX_Vector o3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(a3), hvx_vmem(s_base + (rt + 3u) * 32u))), vxs));
        if (mode == 1) {
            o0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(hvx_vmem(y + (rt + 0u) * 32u), o0));
            o1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(hvx_vmem(y + (rt + 1u) * 32u), o1));
            o2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(hvx_vmem(y + (rt + 2u) * 32u), o2));
            o3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(hvx_vmem(y + (rt + 3u) * 32u), o3));
        } else if (mode == 2) {
            o0 = Q6_Vsf_vmax_VsfVsf(o0, vzero);
            o1 = Q6_Vsf_vmax_VsfVsf(o1, vzero);
            o2 = Q6_Vsf_vmax_VsfVsf(o2, vzero);
            o3 = Q6_Vsf_vmax_VsfVsf(o3, vzero);
            o0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(o0, o0));
            o1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(o1, o1));
            o2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(o2, o2));
            o3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(o3, o3));
        }
        hvx_vmem(y + (rt + 0u) * 32u) = o0;
        hvx_vmem(y + (rt + 1u) * 32u) = o1;
        hvx_vmem(y + (rt + 2u) * 32u) = o2;
        hvx_vmem(y + (rt + 3u) * 32u) = o3;
    }
    if (rt + 3u <= rt_end) {
        const uint8_t * p0 = w_base + (size_t)(rt + 0u) * tile_stride_bytes;
        const uint8_t * p1 = p0 + tile_stride_bytes;
        const uint8_t * p2 = p1 + tile_stride_bytes;
        HVX_Vector a0 = vbias, a1 = vbias, a2 = vbias;
        vdraft_kloop_3t(&a0, &a1, &a2, p0, p1, p2, xq_u32, k_tiles);
        HVX_Vector o0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(a0), hvx_vmem(s_base + (rt + 0u) * 32u))), vxs));
        HVX_Vector o1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(a1), hvx_vmem(s_base + (rt + 1u) * 32u))), vxs));
        HVX_Vector o2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(a2), hvx_vmem(s_base + (rt + 2u) * 32u))), vxs));
        if (mode == 1) {
            o0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(hvx_vmem(y + (rt + 0u) * 32u), o0));
            o1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(hvx_vmem(y + (rt + 1u) * 32u), o1));
            o2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(hvx_vmem(y + (rt + 2u) * 32u), o2));
        } else if (mode == 2) {
            o0 = Q6_Vsf_vmax_VsfVsf(o0, vzero);
            o1 = Q6_Vsf_vmax_VsfVsf(o1, vzero);
            o2 = Q6_Vsf_vmax_VsfVsf(o2, vzero);
            o0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(o0, o0));
            o1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(o1, o1));
            o2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(o2, o2));
        }
        hvx_vmem(y + (rt + 0u) * 32u) = o0;
        hvx_vmem(y + (rt + 1u) * 32u) = o1;
        hvx_vmem(y + (rt + 2u) * 32u) = o2;
        rt += 3u;
    }
    for (; rt < rt_end; ++rt) {
        const uint8_t * p0 = w_base + (size_t)rt * tile_stride_bytes;
        HVX_Vector a0 = vbias;
        vdraft_kloop_1t(&a0, p0, xq_u32, k_tiles);
        HVX_Vector o0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(a0), hvx_vmem(s_base + rt * 32u))), vxs));
        if (mode == 1) {
            o0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(hvx_vmem(y + rt * 32u), o0));
        } else if (mode == 2) {
            o0 = Q6_Vsf_vmax_VsfVsf(o0, vzero);
            o0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(o0, o0));
        }
        hvx_vmem(y + rt * 32u) = o0;
    }
}

/* Fused 8192x384 tied LM head + inline argmax (strict lowest-index tie-break).
 * Uses pure 1.00 packet/vector 4-tile vrmpyacc loop. */
static __attribute__((noinline)) void vdraft_hvx_head_argmax(
    const uint8_t * emb_w, const float * emb_s,
    const uint32_t * xq_u32, int32_t neg128_sum, float x_scale,
    uint32_t rt_begin, uint32_t rt_end,
    struct vdraft_max_slot * out_slot)
{
    const HVX_Vector vbias = Q6_V_vsplat_R((uint32_t)neg128_sum);
    const HVX_Vector vxs   = hvx_vec_splat_f32(x_scale);
    const HVX_Vector v32   = Q6_V_vsplat_R(32u);
    static const uint32_t _Alignas(128) lane_iota[32] = {
        0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,
        16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
    };
    const HVX_Vector viota = hvx_vmem(lane_iota);

    HVX_Vector best_v = hvx_vec_splat_f32(VD_NEGINF);
    HVX_Vector best_i = Q6_V_vzero();
    uint32_t rt = rt_begin;

    for (; rt + 4u <= rt_end; rt += 4u) {
        const uint8_t * p0 = emb_w + (size_t)(rt + 0u) * (96u * VD_TILE_BYTES);
        const uint8_t * p1 = p0 + (96u * VD_TILE_BYTES);
        const uint8_t * p2 = p1 + (96u * VD_TILE_BYTES);
        const uint8_t * p3 = p2 + (96u * VD_TILE_BYTES);
        HVX_Vector a0 = vbias, a1 = vbias, a2 = vbias, a3 = vbias;
        vdraft_kloop_4t(&a0, &a1, &a2, &a3, p0, p1, p2, p3, xq_u32, 96u);
        HVX_Vector o0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(a0), hvx_vmem(emb_s + (rt + 0u) * 32u))), vxs));
        HVX_Vector o1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(a1), hvx_vmem(emb_s + (rt + 1u) * 32u))), vxs));
        HVX_Vector o2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(a2), hvx_vmem(emb_s + (rt + 2u) * 32u))), vxs));
        HVX_Vector o3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(a3), hvx_vmem(emb_s + (rt + 3u) * 32u))), vxs));

        HVX_Vector idx0 = Q6_Vw_vadd_VwVw(viota, Q6_V_vsplat_R((rt + 0u) * 32u));
        HVX_VectorPred g0 = Q6_Q_vcmp_gt_VsfVsf(o0, best_v);
        best_v = Q6_V_vmux_QVV(g0, o0, best_v);
        best_i = Q6_V_vmux_QVV(g0, idx0, best_i);

        HVX_Vector idx1 = Q6_Vw_vadd_VwVw(idx0, v32);
        HVX_VectorPred g1 = Q6_Q_vcmp_gt_VsfVsf(o1, best_v);
        best_v = Q6_V_vmux_QVV(g1, o1, best_v);
        best_i = Q6_V_vmux_QVV(g1, idx1, best_i);

        HVX_Vector idx2 = Q6_Vw_vadd_VwVw(idx1, v32);
        HVX_VectorPred g2 = Q6_Q_vcmp_gt_VsfVsf(o2, best_v);
        best_v = Q6_V_vmux_QVV(g2, o2, best_v);
        best_i = Q6_V_vmux_QVV(g2, idx2, best_i);

        HVX_Vector idx3 = Q6_Vw_vadd_VwVw(idx2, v32);
        HVX_VectorPred g3 = Q6_Q_vcmp_gt_VsfVsf(o3, best_v);
        best_v = Q6_V_vmux_QVV(g3, o3, best_v);
        best_i = Q6_V_vmux_QVV(g3, idx3, best_i);
    }
    for (; rt < rt_end; ++rt) {
        const uint8_t * p0 = emb_w + (size_t)rt * (96u * VD_TILE_BYTES);
        HVX_Vector a0 = vbias;
        for (uint32_t kt = 0u; kt < 96u; ++kt) {
            a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, hvx_vmem(p0 + kt * VD_TILE_BYTES), (int32_t)xq_u32[kt]);
        }
        HVX_Vector o0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(a0), hvx_vmem(emb_s + rt * 32u))), vxs));
        HVX_Vector idx0 = Q6_Vw_vadd_VwVw(viota, Q6_V_vsplat_R(rt * 32u));
        HVX_VectorPred g0 = Q6_Q_vcmp_gt_VsfVsf(o0, best_v);
        best_v = Q6_V_vmux_QVV(g0, o0, best_v);
        best_i = Q6_V_vmux_QVV(g0, idx0, best_i);
    }

    /* Reduce 32 lanes with strict (higher value, else lower index) tie-break. */
    float _Alignas(128) vals[32];
    uint32_t _Alignas(128) idxs[32];
    hvx_vmem(vals) = best_v;
    hvx_vmem(idxs) = best_i;
    float bv = vals[0];
    uint32_t bi = idxs[0];
    for (uint32_t j = 1u; j < 32u; ++j) {
        if (vals[j] > bv || (vals[j] == bv && idxs[j] < bi)) {
            bv = vals[j];
            bi = idxs[j];
        }
    }
    out_slot->val = bv;
    out_slot->idx = bi;
}

/* Parallel KV rollback backup executed inside STEP pool workers (1 (layer, hk) pair per worker).
 * Preserves the exact layout restored by scalar T0 vdraft_transfer_slot during REWIND_KV. */
static __attribute__((noinline)) void vdraft_hvx_backup_slot(
    struct vdraft_scratch * sc, const uint16_t * kv,
    uint32_t p, uint32_t tid, uint32_t nw)
{
    const uint32_t slot = p & (OXN_VDRAFT_WINDOW - 1u);
    const uint32_t plane = OXN_VDRAFT_WINDOW * OXN_VDRAFT_HEAD_DIM;
    for (uint32_t h = tid; h < OXN_VDRAFT_LAYERS * OXN_VDRAFT_KV_HEADS; h += nw) {
        const uint16_t * v = kv + (h * 2u + 1u) * plane + slot * OXN_VDRAFT_HEAD_DIM;
        uint16_t (*backup)[OXN_VDRAFT_HEAD_DIM] = sc->rollback[p % OXN_VDRAFT_ROLLBACK_SLOTS][h];
        hvx_vmem(backup[0]) = hvx_vmem(sc->k_ring[h][slot]);
        hvx_vmem(backup[1]) = hvx_vmem(v);
    }
}

static __attribute__((noinline)) void vdraft_hvx_qkv_rope_fused(
    struct vdraft_scratch * sc, const uint8_t * w_qkv, const float * s_qkv,
    const uint32_t * xq_u32, int32_t neg128_sum, float x_scale,
    uint16_t * kv_layer, uint32_t layer, uint32_t pos, uint32_t tid)
{
    const HVX_Vector vbias = Q6_V_vsplat_R((uint32_t)neg128_sum);
    const HVX_Vector vxs   = hvx_vec_splat_f32(x_scale);
    const uint32_t k_tiles = OXN_VDRAFT_D / 4u;
    const uint32_t ts      = k_tiles * VD_TILE_BYTES;
    const uint32_t pos_slot = pos & (OXN_VDRAFT_WINDOW - 1u);
    HVX_Vector vcos = hvx_vmem(sc->rope_cos[pos_slot]);
    HVX_Vector vsin = hvx_vmem(sc->rope_sin[pos_slot]);
    if (pos >= OXN_VDRAFT_WINDOW) {
        const HVX_Vector hcos = hvx_vmem(sc->rope_hi_cos);
        const HVX_Vector hsin = hvx_vmem(sc->rope_hi_sin);
        const HVX_Vector c = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(hcos, vcos), Q6_Vqf32_vmpy_VsfVsf(hsin, vsin)));
        const HVX_Vector s = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(hsin, vcos), Q6_Vqf32_vmpy_VsfVsf(hcos, vsin)));
        vcos = c;
        vsin = s;
    }

    if (tid < 2u) {
        /* tid 0 computes & RoPE-rotates Q heads 0..2 (tiles 0..5); tid 1 does Q heads 3..5 (tiles 6..11).
         * Run two 1.00 pkt/vec 3-tile vrmpyacc loops instead of three 2-tile C loops! */
        const uint32_t qh0 = tid * 3u;
        const uint32_t rt0 = tid * 6u;
        HVX_Vector a0 = vbias, a1 = vbias, a2 = vbias;
        HVX_Vector a3 = vbias, a4 = vbias, a5 = vbias;
        vdraft_kloop_3t(&a0, &a1, &a2,
                        w_qkv + (size_t)(rt0 + 0u) * ts, w_qkv + (size_t)(rt0 + 1u) * ts, w_qkv + (size_t)(rt0 + 2u) * ts,
                        xq_u32, k_tiles);
        vdraft_kloop_3t(&a3, &a4, &a5,
                        w_qkv + (size_t)(rt0 + 3u) * ts, w_qkv + (size_t)(rt0 + 4u) * ts, w_qkv + (size_t)(rt0 + 5u) * ts,
                        xq_u32, k_tiles);
        const HVX_Vector av[6] = { a0, a1, a2, a3, a4, a5 };
        #pragma unroll
        for (uint32_t g = 0u; g < 3u; ++g) {
            const uint32_t rt = rt0 + g * 2u;
            const HVX_Vector o0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(av[2u * g + 0u]), hvx_vmem(s_qkv + (rt + 0u) * 32u))), vxs));
            const HVX_Vector o1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(av[2u * g + 1u]), hvx_vmem(s_qkv + (rt + 1u) * 32u))), vxs));
            const HVX_VectorPair d = Q6_W_vdeal_VVR(o1, o0, -4);
            const HVX_Vector even = Q6_V_lo_W(d);
            const HVX_Vector odd  = Q6_V_hi_W(d);
            const HVX_Vector re = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(even, vcos), Q6_Vqf32_vmpy_VsfVsf(odd, vsin)));
            const HVX_Vector ro = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(odd, vcos), Q6_Vqf32_vmpy_VsfVsf(even, vsin)));
            const HVX_VectorPair s = Q6_W_vshuff_VVR(ro, re, -4);
            float * qp = sc->qkv + (qh0 + g) * OXN_VDRAFT_HEAD_DIM;
            hvx_vmem(qp)       = Q6_V_lo_W(s);
            hvx_vmem(qp + 32u) = Q6_V_hi_W(s);
        }
    } else {
        /* tid 2 computes K0/V0 (tiles 12,13,16,17) and writes kv_layer[hk=0];
         * tid 3 computes K1/V1 (tiles 14,15,18,19) and writes kv_layer[hk=1]. */
        const uint32_t hk = tid - 2u;
        const uint32_t kt_off = vdraft_kt_offset(pos_slot);
        const uint32_t rtk = 12u + hk * 2u;
        const uint32_t rtv = 16u + hk * 2u;
        HVX_Vector ak0 = vbias, ak1 = vbias, av0 = vbias, av1 = vbias;
        vdraft_kloop_4t(&ak0, &ak1, &av0, &av1,
                        w_qkv + (size_t)(rtk + 0u) * ts, w_qkv + (size_t)(rtk + 1u) * ts,
                        w_qkv + (size_t)(rtv + 0u) * ts, w_qkv + (size_t)(rtv + 1u) * ts,
                        xq_u32, k_tiles);
        const HVX_Vector k0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(ak0), hvx_vmem(s_qkv + (rtk + 0u) * 32u))), vxs));
        const HVX_Vector k1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(ak1), hvx_vmem(s_qkv + (rtk + 1u) * 32u))), vxs));
        const HVX_Vector v0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(av0), hvx_vmem(s_qkv + (rtv + 0u) * 32u))), vxs));
        const HVX_Vector v1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(av1), hvx_vmem(s_qkv + (rtv + 1u) * 32u))), vxs));

        uint16_t * kt_base = kv_layer + hk * (2u * 64u * OXN_VDRAFT_WINDOW);
        uint16_t * v_base  = kt_base + (64u * OXN_VDRAFT_WINDOW);
        const HVX_VectorPair d = Q6_W_vdeal_VVR(k1, k0, -4);
        const HVX_Vector even = Q6_V_lo_W(d);
        const HVX_Vector odd  = Q6_V_hi_W(d);
        const HVX_Vector re_q = Q6_Vqf32_vsub_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(even, vcos), Q6_Vqf32_vmpy_VsfVsf(odd, vsin));
        const HVX_Vector ro_q = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(odd, vcos), Q6_Vqf32_vmpy_VsfVsf(even, vsin));
        const HVX_Vector k_vec = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(ro_q, re_q));
        uint16_t _Alignas(128) k_hf[64];
        hvx_vmem(k_hf) = k_vec;
        hvx_vmem(sc->k_ring[layer * OXN_VDRAFT_KV_HEADS + hk][pos_slot]) = k_vec;
        for (uint32_t dim = 0u; dim < OXN_VDRAFT_HEAD_DIM; ++dim) {
            kt_base[dim * OXN_VDRAFT_WINDOW + kt_off] = k_hf[dim];
        }
        const HVX_Vector zero = Q6_V_vzero();
        hvx_vmem(v_base + pos_slot * OXN_VDRAFT_HEAD_DIM) =
            Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vadd_VsfVsf(v1, zero), Q6_Vqf32_vadd_VsfVsf(v0, zero)));
    }
}

/* Parallel RoPE + KV write across workers (zero idle spin while tid 0 writes K_T). */
static __attribute__((noinline)) void vdraft_hvx_rope_kv_write(
    struct vdraft_scratch * sc, uint16_t * kv_layer, uint32_t layer,
    uint32_t pos, uint32_t tid, uint32_t nw)
{
    const uint32_t pos_slot = pos & (OXN_VDRAFT_WINDOW - 1u);
    const uint32_t kt_off = vdraft_kt_offset(pos_slot);
    HVX_Vector vcos = hvx_vmem(sc->rope_cos[pos_slot]);
    HVX_Vector vsin = hvx_vmem(sc->rope_sin[pos_slot]);
    if (pos >= OXN_VDRAFT_WINDOW) {
        const HVX_Vector hcos = hvx_vmem(sc->rope_hi_cos);
        const HVX_Vector hsin = hvx_vmem(sc->rope_hi_sin);
        const HVX_Vector c = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(hcos, vcos), Q6_Vqf32_vmpy_VsfVsf(hsin, vsin)));
        const HVX_Vector s = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(hsin, vcos), Q6_Vqf32_vmpy_VsfVsf(hcos, vsin)));
        vcos = c;
        vsin = s;
    }

    const HVX_Vector zero = Q6_V_vzero();
    for (uint32_t qh = tid; qh < OXN_VDRAFT_Q_HEADS; qh += nw) {
        float * qp = sc->qkv + qh * OXN_VDRAFT_HEAD_DIM;
        HVX_Vector q0 = hvx_vmem(qp);
        HVX_Vector q1 = hvx_vmem(qp + 32u);
        HVX_VectorPair d = Q6_W_vdeal_VVR(q1, q0, -4);
        HVX_Vector even = Q6_V_lo_W(d);
        HVX_Vector odd  = Q6_V_hi_W(d);
        HVX_Vector re = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(even, vcos), Q6_Vqf32_vmpy_VsfVsf(odd, vsin)));
        HVX_Vector ro = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(odd, vcos), Q6_Vqf32_vmpy_VsfVsf(even, vsin)));
        HVX_VectorPair s = Q6_W_vshuff_VVR(ro, re, -4);
        hvx_vmem(qp)       = Q6_V_lo_W(s);
        hvx_vmem(qp + 32u) = Q6_V_hi_W(s);
    }

    /* Assign K0/V0 and K1/V1 to disjoint workers (when nw >= 4, tid 2 and 3 avoid K_T scatter!). */
    const uint32_t kv_start = (nw >= 4u) ? (tid == 2u ? 0u : (tid == 3u ? 1u : 2u)) : tid;
    const uint32_t kv_step  = (nw >= 4u) ? 2u : nw;
    for (uint32_t hk = kv_start; hk < OXN_VDRAFT_KV_HEADS; hk += kv_step) {
        uint16_t * kt_base = kv_layer + hk * (2u * 64u * OXN_VDRAFT_WINDOW);
        uint16_t * v_base  = kt_base + (64u * OXN_VDRAFT_WINDOW);

        const float * kp = sc->qkv + OXN_VDRAFT_D + hk * OXN_VDRAFT_HEAD_DIM;
        HVX_VectorPair d = Q6_W_vdeal_VVR(hvx_vmem(kp + 32u), hvx_vmem(kp), -4);
        HVX_Vector even = Q6_V_lo_W(d);
        HVX_Vector odd  = Q6_V_hi_W(d);
        HVX_Vector re_q = Q6_Vqf32_vsub_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(even, vcos), Q6_Vqf32_vmpy_VsfVsf(odd, vsin));
        HVX_Vector ro_q = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(odd, vcos), Q6_Vqf32_vmpy_VsfVsf(even, vsin));
        HVX_Vector k_vec = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(ro_q, re_q));
        uint16_t _Alignas(128) k_hf[64];
        hvx_vmem(k_hf) = k_vec;
        hvx_vmem(sc->k_ring[layer * OXN_VDRAFT_KV_HEADS + hk][pos_slot]) = k_vec;
        for (uint32_t dim = 0u; dim < OXN_VDRAFT_HEAD_DIM; ++dim) {
            kt_base[dim * OXN_VDRAFT_WINDOW + kt_off] = k_hf[dim];
        }

        const float * vp = sc->qkv + OXN_VDRAFT_D + OXN_VDRAFT_KV_HEADS * OXN_VDRAFT_HEAD_DIM + hk * OXN_VDRAFT_HEAD_DIM;
        HVX_Vector v0_q = Q6_Vqf32_vadd_VsfVsf(hvx_vmem(vp), zero);
        HVX_Vector v1_q = Q6_Vqf32_vadd_VsfVsf(hvx_vmem(vp + 32u), zero);
        hvx_vmem(v_base + pos_slot * OXN_VDRAFT_HEAD_DIM) =
            Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(v1_q, v0_q));
    }
}

/* Zero-spill noinline helpers for GQA 3-head fused attention (Wqf32 exact QK^T/PV, FP16 exp2 softmax). */
static inline void vdraft_hvx_gqa_dot3_asm(
    const uint16_t * p, const uint16_t w[3][64], uint32_t n, uint32_t stride_bytes,
    HVX_Vector * io0, HVX_Vector * io1, HVX_Vector * io2,
    HVX_Vector * io3, HVX_Vector * io4, HVX_Vector * io5)
{
    if (n == 0u) return;
    register HVX_Vector s0l asm("v0") = *io0;
    register HVX_Vector s0h asm("v1") = *io1;
    register HVX_Vector s1l asm("v2") = *io2;
    register HVX_Vector s1h asm("v3") = *io3;
    register HVX_Vector s2l asm("v4") = *io4;
    register HVX_Vector s2h asm("v5") = *io5;
    const uint16_t * wp = &w[0][0];
    if (n == 1u) {
        asm volatile(
            "{ v10 = vmem(%[p]+#0); r11 = memuh(%[w]+#0) }\n\t"
            "{ r12 = memuh(%[w]+#128) }\n\t"
            "{ r13 = memuh(%[w]+#256) }\n\t"
            "{ v11.h = vsplat(r11); v12.h = vsplat(r12) }\n\t"
            "{ v13.h = vsplat(r13) }\n\t"
            "{ v15:14.qf32 = vmpy(v10.hf, v11.hf) }\n\t"
            "{ v17:16.qf32 = vmpy(v10.hf, v12.hf) }\n\t"
            "{ v19:18.qf32 = vmpy(v10.hf, v13.hf) }\n\t"
            "{ v0.qf32 = vadd(v0.qf32, v14.qf32) }\n\t"
            "{ v1.qf32 = vadd(v1.qf32, v15.qf32) }\n\t"
            "{ v2.qf32 = vadd(v2.qf32, v16.qf32) }\n\t"
            "{ v3.qf32 = vadd(v3.qf32, v17.qf32) }\n\t"
            "{ v4.qf32 = vadd(v4.qf32, v18.qf32) }\n\t"
            "{ v5.qf32 = vadd(v5.qf32, v19.qf32) }\n\t"
            : "+v"(s0l), "+v"(s0h), "+v"(s1l), "+v"(s1h), "+v"(s2l), "+v"(s2h)
            : [p]"r"(p), [w]"r"(wp)
            : "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19",
              "r11", "r12", "r13", "memory"
        );
    } else {
        /* Handle even tail cleanly: peel 1st iter if n is odd (>=3), leaving n_even >= 2. */
        uint32_t rem = n;
        if (rem & 1u) {
            asm volatile(
                "{ v10 = vmem(%[p]+#0); r11 = memuh(%[w]+#0) }\n\t"
                "{ r12 = memuh(%[w]+#128) }\n\t"
                "{ r13 = memuh(%[w]+#256) }\n\t"
                "{ v11.h = vsplat(r11); v12.h = vsplat(r12) }\n\t"
                "{ v13.h = vsplat(r13) }\n\t"
                "{ v15:14.qf32 = vmpy(v10.hf, v11.hf) }\n\t"
                "{ v17:16.qf32 = vmpy(v10.hf, v12.hf) }\n\t"
                "{ v19:18.qf32 = vmpy(v10.hf, v13.hf) }\n\t"
                "{ v0.qf32 = vadd(v0.qf32, v14.qf32) }\n\t"
                "{ v1.qf32 = vadd(v1.qf32, v15.qf32) }\n\t"
                "{ v2.qf32 = vadd(v2.qf32, v16.qf32) }\n\t"
                "{ v3.qf32 = vadd(v3.qf32, v17.qf32) }\n\t"
                "{ v4.qf32 = vadd(v4.qf32, v18.qf32) }\n\t"
                "{ v5.qf32 = vadd(v5.qf32, v19.qf32) }\n\t"
                : "+v"(s0l), "+v"(s0h), "+v"(s1l), "+v"(s1h), "+v"(s2l), "+v"(s2h)
                : [p]"r"(p), [w]"r"(wp)
                : "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19",
                  "r11", "r12", "r13", "memory"
            );
            p  += (stride_bytes >> 1);
            wp += 1u;
            rem -= 1u;
        }
        /* rem is even and >= 2. Run 2-iter software-pipelined 12-pkt loop (6 pkts/iter, ZERO aliasing!). */
        uint32_t pairs = (rem >> 1) - 1u;
        asm volatile(
            "m0 = %[st]\n\t"
            "{ v10 = vmem(%[p]++m0); r11 = memuh(%[w]+#0) }\n\t"
            "{ r12 = memuh(%[w]+#128) }\n\t"
            "{ r13 = memuh(%[w]+#256) }\n\t"
            "{ v11.h = vsplat(r11); v12.h = vsplat(r12); r11 = memuh(%[w]+#2) }\n\t"
            "{ v13.h = vsplat(r13); r12 = memuh(%[w]+#130) }\n\t"
            "{ v15:14.qf32 = vmpy(v10.hf, v11.hf); r13 = memuh(%[w]+#258) }\n\t"
            "{ v17:16.qf32 = vmpy(v10.hf, v12.hf); %[w] = add(%[w], #4) }\n\t"
            "{ v19:18.qf32 = vmpy(v10.hf, v13.hf) }\n\t"
            "{ v11.h = vsplat(r11); v12.h = vsplat(r12); v10 = vmem(%[p]++m0) }\n\t"
            "{ v13.h = vsplat(r13); p0 = cmp.eq(%[np], #0) }\n\t"
            "{ if (p0) jump:nt 2f }\n\t"
            "loop0(1f, %[np])\n\t"
            ".falign\n\t"
            "1:\n\t"
            "{ v21:20.qf32 = vmpy(v10.hf, v11.hf); v0.qf32 = vadd(v0.qf32, v14.qf32); r11 = memuh(%[w]+#0) }\n\t"
            "{ v23:22.qf32 = vmpy(v10.hf, v12.hf); v1.qf32 = vadd(v1.qf32, v15.qf32); r12 = memuh(%[w]+#128) }\n\t"
            "{ v25:24.qf32 = vmpy(v10.hf, v13.hf); v2.qf32 = vadd(v2.qf32, v16.qf32); r13 = memuh(%[w]+#256) }\n\t"
            "{ v3.qf32 = vadd(v3.qf32, v17.qf32); v11.h = vsplat(r11); v10 = vmem(%[p]++m0) }\n\t"
            "{ v4.qf32 = vadd(v4.qf32, v18.qf32); v12.h = vsplat(r12); %[w] = add(%[w], #2) }\n\t"
            "{ v5.qf32 = vadd(v5.qf32, v19.qf32); v13.h = vsplat(r13) }\n\t"
            "{ v15:14.qf32 = vmpy(v10.hf, v11.hf); v0.qf32 = vadd(v0.qf32, v20.qf32); r11 = memuh(%[w]+#0) }\n\t"
            "{ v17:16.qf32 = vmpy(v10.hf, v12.hf); v1.qf32 = vadd(v1.qf32, v21.qf32); r12 = memuh(%[w]+#128) }\n\t"
            "{ v19:18.qf32 = vmpy(v10.hf, v13.hf); v2.qf32 = vadd(v2.qf32, v22.qf32); r13 = memuh(%[w]+#256) }\n\t"
            "{ v3.qf32 = vadd(v3.qf32, v23.qf32); v11.h = vsplat(r11); v10 = vmem(%[p]++m0) }\n\t"
            "{ v4.qf32 = vadd(v4.qf32, v24.qf32); v12.h = vsplat(r12); %[w] = add(%[w], #2) }\n\t"
            "{ v5.qf32 = vadd(v5.qf32, v25.qf32); v13.h = vsplat(r13) }:endloop0\n\t"
            "2:\n\t"
            "{ v21:20.qf32 = vmpy(v10.hf, v11.hf); v0.qf32 = vadd(v0.qf32, v14.qf32) }\n\t"
            "{ v23:22.qf32 = vmpy(v10.hf, v12.hf); v1.qf32 = vadd(v1.qf32, v15.qf32) }\n\t"
            "{ v25:24.qf32 = vmpy(v10.hf, v13.hf); v2.qf32 = vadd(v2.qf32, v16.qf32) }\n\t"
            "{ v3.qf32 = vadd(v3.qf32, v17.qf32) }\n\t"
            "{ v4.qf32 = vadd(v4.qf32, v18.qf32) }\n\t"
            "{ v5.qf32 = vadd(v5.qf32, v19.qf32) }\n\t"
            "{ v0.qf32 = vadd(v0.qf32, v20.qf32) }\n\t"
            "{ v1.qf32 = vadd(v1.qf32, v21.qf32) }\n\t"
            "{ v2.qf32 = vadd(v2.qf32, v22.qf32) }\n\t"
            "{ v3.qf32 = vadd(v3.qf32, v23.qf32) }\n\t"
            "{ v4.qf32 = vadd(v4.qf32, v24.qf32) }\n\t"
            "{ v5.qf32 = vadd(v5.qf32, v25.qf32) }\n\t"
            : "+v"(s0l), "+v"(s0h), "+v"(s1l), "+v"(s1h), "+v"(s2l), "+v"(s2h),
              [p]"+r"(p), [w]"+r"(wp)
            : [st]"r"(stride_bytes), [np]"r"(pairs)
            : "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19",
              "v20", "v21", "v22", "v23", "v24", "v25",
              "r11", "r12", "r13", "p0", "m0", "lc0", "sa0", "memory"
        );
    }
    *io0 = s0l; *io1 = s0h; *io2 = s1l; *io3 = s1h; *io4 = s2l; *io5 = s2h;
}

static __attribute__((noinline)) void vdraft_hvx_gqa_qk_chunk(
    const uint16_t * kt_p, const uint16_t q_hf[3][64],
    HVX_Vector s_out[6])
{
    const HVX_Vector vzero = Q6_V_vzero();
    HVX_Vector s0l = vzero, s0h = vzero, s1l = vzero, s1h = vzero, s2l = vzero, s2h = vzero;
    vdraft_hvx_gqa_dot3_asm(kt_p, q_hf, OXN_VDRAFT_HEAD_DIM, OXN_VDRAFT_WINDOW * 2u,
                            &s0l, &s0h, &s1l, &s1h, &s2l, &s2h);
    s_out[0] = Q6_Vsf_equals_Vqf32(s0l);
    s_out[1] = Q6_Vsf_equals_Vqf32(s0h);
    s_out[2] = Q6_Vsf_equals_Vqf32(s1l);
    s_out[3] = Q6_Vsf_equals_Vqf32(s1h);
    s_out[4] = Q6_Vsf_equals_Vqf32(s2l);
    s_out[5] = Q6_Vsf_equals_Vqf32(s2h);
}

static __attribute__((noinline)) void vdraft_hvx_gqa_qk_chunk_lo32(
    const uint16_t * kt_p, const uint16_t q_hf[3][64],
    HVX_Vector s_out[6])
{
    const HVX_Vector vzero = Q6_V_vzero();
    register HVX_Vector s0l asm("v0") = vzero;
    register HVX_Vector s1l asm("v1") = vzero;
    register HVX_Vector s2l asm("v2") = vzero;
    const uint16_t * wp = &q_hf[0][0];
    uint32_t stride_bytes = OXN_VDRAFT_WINDOW * 2u;
    uint32_t pairs = 31u; /* 64 dims = 32 pairs: 1 prologue pair? No: 1+30*2+1 = 62 -> peel 0, 31 pairs */
    /* Peel 0 -> 63 dims left (odd): simpler: 64 = 1 prologue + 31*2? No, 1+31*2+1=64 -> pairs=31! */
    asm volatile(
        "m0 = %[st]\n\t"
        "{ v10 = vmem(%[p]++m0); r11 = memuh(%[w]+#0) }\n\t"
        "{ r12 = memuh(%[w]+#128) }\n\t"
        "{ r13 = memuh(%[w]+#256) }\n\t"
        "{ v11.h = vsplat(r11); v12.h = vsplat(r12); r11 = memuh(%[w]+#2) }\n\t"
        "{ v13.h = vsplat(r13); r12 = memuh(%[w]+#130) }\n\t"
        "{ v15:14.qf32 = vmpy(v10.hf, v11.hf); r13 = memuh(%[w]+#258) }\n\t"
        "{ v17:16.qf32 = vmpy(v10.hf, v12.hf); %[w] = add(%[w], #4) }\n\t"
        "{ v19:18.qf32 = vmpy(v10.hf, v13.hf) }\n\t"
        "{ v11.h = vsplat(r11); v12.h = vsplat(r12); v10 = vmem(%[p]++m0) }\n\t"
        "{ v13.h = vsplat(r13) }\n\t"
        "loop0(1f, %[np])\n\t"
        ".falign\n\t"
        "1:\n\t"
        "{ v21:20.qf32 = vmpy(v10.hf, v11.hf); v0.qf32 = vadd(v0.qf32, v14.qf32); r11 = memuh(%[w]+#0) }\n\t"
        "{ v23:22.qf32 = vmpy(v10.hf, v12.hf); v1.qf32 = vadd(v1.qf32, v16.qf32); r12 = memuh(%[w]+#128) }\n\t"
        "{ v25:24.qf32 = vmpy(v10.hf, v13.hf); r13 = memuh(%[w]+#256) }\n\t"
        "{ v2.qf32 = vadd(v2.qf32, v18.qf32); v11.h = vsplat(r11); v12.h = vsplat(r12); v10 = vmem(%[p]++m0) }\n\t"
        "{ v13.h = vsplat(r13); %[w] = add(%[w], #2) }\n\t"
        "{ v15:14.qf32 = vmpy(v10.hf, v11.hf); v0.qf32 = vadd(v0.qf32, v20.qf32); r11 = memuh(%[w]+#0) }\n\t"
        "{ v17:16.qf32 = vmpy(v10.hf, v12.hf); v1.qf32 = vadd(v1.qf32, v22.qf32); r12 = memuh(%[w]+#128) }\n\t"
        "{ v19:18.qf32 = vmpy(v10.hf, v13.hf); r13 = memuh(%[w]+#256) }\n\t"
        "{ v2.qf32 = vadd(v2.qf32, v24.qf32); v11.h = vsplat(r11); v12.h = vsplat(r12); v10 = vmem(%[p]++m0) }\n\t"
        "{ v13.h = vsplat(r13); %[w] = add(%[w], #2) }:endloop0\n\t"
        "{ v21:20.qf32 = vmpy(v10.hf, v11.hf); v0.qf32 = vadd(v0.qf32, v14.qf32) }\n\t"
        "{ v23:22.qf32 = vmpy(v10.hf, v12.hf); v1.qf32 = vadd(v1.qf32, v16.qf32) }\n\t"
        "{ v25:24.qf32 = vmpy(v10.hf, v13.hf); v2.qf32 = vadd(v2.qf32, v18.qf32) }\n\t"
        "{ v0.qf32 = vadd(v0.qf32, v20.qf32) }\n\t"
        "{ v1.qf32 = vadd(v1.qf32, v22.qf32) }\n\t"
        "{ v2.qf32 = vadd(v2.qf32, v24.qf32) }\n\t"
        : "+v"(s0l), "+v"(s1l), "+v"(s2l), [p]"+r"(kt_p), [w]"+r"(wp)
        : [st]"r"(stride_bytes), [np]"r"(pairs)
        : "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19",
          "v20", "v21", "v22", "v23", "v24", "v25",
          "r11", "r12", "r13", "m0", "lc0", "sa0", "memory"
    );
    s_out[0] = Q6_Vsf_equals_Vqf32(s0l);
    s_out[1] = vzero;
    s_out[2] = Q6_Vsf_equals_Vqf32(s1l);
    s_out[3] = vzero;
    s_out[4] = Q6_Vsf_equals_Vqf32(s2l);
    s_out[5] = vzero;
}

static __attribute__((noinline)) void vdraft_hvx_gqa_pv_chunk(
    const uint16_t * vp_h, const uint16_t p_hf[3][64],
    uint32_t k_end, HVX_Vector o_acc[6], const float corr[3])
{
    const HVX_Vector vzero = Q6_V_vzero();
    HVX_Vector o0_lo = o_acc[0], o0_hi = o_acc[1];
    HVX_Vector o1_lo = o_acc[2], o1_hi = o_acc[3];
    HVX_Vector o2_lo = o_acc[4], o2_hi = o_acc[5];
    uint32_t c0b, c1b, c2b;
    memcpy(&c0b, &corr[0], 4); memcpy(&c1b, &corr[1], 4); memcpy(&c2b, &corr[2], 4);
    if (((c0b ^ 0x3f800000u) | (c1b ^ 0x3f800000u) | (c2b ^ 0x3f800000u)) != 0u) {
        if (c0b != 0x3f800000u) {
            HVX_Vector cq = Q6_Vqf32_vadd_VsfVsf(Q6_V_vsplat_R((int32_t)c0b), vzero);
            o0_lo = Q6_Vqf32_vmpy_Vqf32Vqf32(o0_lo, cq);
            o0_hi = Q6_Vqf32_vmpy_Vqf32Vqf32(o0_hi, cq);
        }
        if (c1b != 0x3f800000u) {
            HVX_Vector cq = Q6_Vqf32_vadd_VsfVsf(Q6_V_vsplat_R((int32_t)c1b), vzero);
            o1_lo = Q6_Vqf32_vmpy_Vqf32Vqf32(o1_lo, cq);
            o1_hi = Q6_Vqf32_vmpy_Vqf32Vqf32(o1_hi, cq);
        }
        if (c2b != 0x3f800000u) {
            HVX_Vector cq = Q6_Vqf32_vadd_VsfVsf(Q6_V_vsplat_R((int32_t)c2b), vzero);
            o2_lo = Q6_Vqf32_vmpy_Vqf32Vqf32(o2_lo, cq);
            o2_hi = Q6_Vqf32_vmpy_Vqf32Vqf32(o2_hi, cq);
        }
    }
    vdraft_hvx_gqa_dot3_asm(vp_h, p_hf, k_end, 128u,
                            &o0_lo, &o0_hi, &o1_lo, &o1_hi, &o2_lo, &o2_hi);
    o_acc[0] = o0_lo; o_acc[1] = o0_hi;
    o_acc[2] = o1_lo; o_acc[3] = o1_hi;
    o_acc[4] = o2_lo; o_acc[5] = o2_hi;
}

static __attribute__((noinline)) void vdraft_hvx_gqa_softmax_lo32(
    const HVX_Vector s_buf[6], uint32_t rem,
    float m_cur[3], float l_cur[3],
    float corr_out[3], uint16_t p_hf[3][64])
{
    const HVX_Vector vscale_log2e = hvx_vec_splat_f32(VD_ATTN_SCALE * VD_LOG2E);
    const HVX_Vector vneg_inf     = hvx_vec_splat_f32(VD_NEGINF);
    const HVX_Vector vzero        = Q6_V_vzero();
    HVX_Vector sf0l = s_buf[0], sf1l = s_buf[2], sf2l = s_buf[4];
    if (rem < 32u) {
        static const uint32_t _Alignas(128) iota32[32] = {
            0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,
            16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
        };
        const HVX_VectorPred m_lo = Q6_Q_vcmp_gt_VuwVuw(Q6_V_vsplat_R(rem), hvx_vmem(iota32));
        sf0l = Q6_V_vmux_QVV(m_lo, sf0l, vneg_inf);
        sf1l = Q6_V_vmux_QVV(m_lo, sf1l, vneg_inf);
        sf2l = Q6_V_vmux_QVV(m_lo, sf2l, vneg_inf);
    }
    HVX_Vector x0 = vdraft_hvx_hmax_splat_f32(sf0l);
    HVX_Vector x1 = vdraft_hvx_hmax_splat_f32(sf1l);
    HVX_Vector x2 = vdraft_hvx_hmax_splat_f32(sf2l);
    uint32_t b0 = (uint32_t)Q6_R_vextract_VR(x0, 0);
    uint32_t b1 = (uint32_t)Q6_R_vextract_VR(x1, 0);
    uint32_t b2 = (uint32_t)Q6_R_vextract_VR(x2, 0);
    float mb[3];
    memcpy(&mb[0], &b0, 4); memcpy(&mb[1], &b1, 4); memcpy(&mb[2], &b2, 4);
    HVX_Vector vm[3];
    #pragma unroll
    for (uint32_t g = 0u; g < 3u; ++g) {
        float m_new = (mb[g] > m_cur[g]) ? mb[g] : m_cur[g];
        float corr = 1.0f;
        if (l_cur[g] > 0.0f && m_new > m_cur[g]) {
            corr = vdraft_scalar_exp2_neg((m_cur[g] - m_new) * (VD_ATTN_SCALE * VD_LOG2E));
            l_cur[g] *= corr;
        }
        corr_out[g] = corr;
        m_cur[g] = m_new;
        vm[g] = hvx_vec_splat_f32(m_new);
    }
    HVX_Vector e0l, e1l, e2l, dummy;
    vdraft_hvx_exp2_neg_pair(
        Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(sf0l, vm[0])), vscale_log2e)),
        Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(sf1l, vm[1])), vscale_log2e)),
        &e0l, &e1l);
    vdraft_hvx_exp2_neg_pair(
        Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(sf2l, vm[2])), vscale_log2e)),
        vneg_inf, &e2l, &dummy);
    HVX_Vector ps0 = Q6_Vqf32_vadd_VsfVsf(e0l, vzero);
    HVX_Vector ps1 = Q6_Vqf32_vadd_VsfVsf(e1l, vzero);
    HVX_Vector ps2 = Q6_Vqf32_vadd_VsfVsf(e2l, vzero);
    hvx_vmem(p_hf[0]) = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(vzero, ps0)));
    hvx_vmem(p_hf[1]) = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(vzero, ps1)));
    hvx_vmem(p_hf[2]) = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(vzero, ps2)));
    ps0 = Q6_Vqf32_vadd_Vqf32Vqf32(ps0, Q6_V_vror_VR(ps0, 64));
    ps1 = Q6_Vqf32_vadd_Vqf32Vqf32(ps1, Q6_V_vror_VR(ps1, 64));
    ps2 = Q6_Vqf32_vadd_Vqf32Vqf32(ps2, Q6_V_vror_VR(ps2, 64));
    ps0 = Q6_Vqf32_vadd_Vqf32Vqf32(ps0, Q6_V_vror_VR(ps0, 32));
    ps1 = Q6_Vqf32_vadd_Vqf32Vqf32(ps1, Q6_V_vror_VR(ps1, 32));
    ps2 = Q6_Vqf32_vadd_Vqf32Vqf32(ps2, Q6_V_vror_VR(ps2, 32));
    ps0 = Q6_Vqf32_vadd_Vqf32Vqf32(ps0, Q6_V_vror_VR(ps0, 16));
    ps1 = Q6_Vqf32_vadd_Vqf32Vqf32(ps1, Q6_V_vror_VR(ps1, 16));
    ps2 = Q6_Vqf32_vadd_Vqf32Vqf32(ps2, Q6_V_vror_VR(ps2, 16));
    ps0 = Q6_Vqf32_vadd_Vqf32Vqf32(ps0, Q6_V_vror_VR(ps0, 8));
    ps1 = Q6_Vqf32_vadd_Vqf32Vqf32(ps1, Q6_V_vror_VR(ps1, 8));
    ps2 = Q6_Vqf32_vadd_Vqf32Vqf32(ps2, Q6_V_vror_VR(ps2, 8));
    ps0 = Q6_Vqf32_vadd_Vqf32Vqf32(ps0, Q6_V_vror_VR(ps0, 4));
    ps1 = Q6_Vqf32_vadd_Vqf32Vqf32(ps1, Q6_V_vror_VR(ps1, 4));
    ps2 = Q6_Vqf32_vadd_Vqf32Vqf32(ps2, Q6_V_vror_VR(ps2, 4));
    uint32_t s0 = (uint32_t)Q6_R_vextract_VR(Q6_Vsf_equals_Vqf32(ps0), 0);
    uint32_t s1 = (uint32_t)Q6_R_vextract_VR(Q6_Vsf_equals_Vqf32(ps1), 0);
    uint32_t s2 = (uint32_t)Q6_R_vextract_VR(Q6_Vsf_equals_Vqf32(ps2), 0);
    float lf0, lf1, lf2;
    memcpy(&lf0, &s0, 4); memcpy(&lf1, &s1, 4); memcpy(&lf2, &s2, 4);
    l_cur[0] += lf0; l_cur[1] += lf1; l_cur[2] += lf2;
}

static __attribute__((noinline)) void vdraft_hvx_gqa_softmax_chunk(
    const HVX_Vector s_buf[6], uint32_t rem,
    float m_cur[3], float l_cur[3],
    float corr_out[3], uint16_t p_hf[3][64])
{
    const HVX_Vector vscale_log2e = hvx_vec_splat_f32(VD_ATTN_SCALE * VD_LOG2E);
    const HVX_Vector vneg_inf     = hvx_vec_splat_f32(VD_NEGINF);
    const HVX_Vector vzero        = Q6_V_vzero();
    HVX_Vector sf0l = s_buf[0], sf0h = s_buf[1];
    HVX_Vector sf1l = s_buf[2], sf1h = s_buf[3];
    HVX_Vector sf2l = s_buf[4], sf2h = s_buf[5];
    if (rem < VD_K_CHUNK) {
        static const uint32_t _Alignas(128) iota32[32] = {
            0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,
            16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
        };
        const HVX_Vector viota = hvx_vmem(iota32);
        const HVX_Vector vrem  = Q6_V_vsplat_R(rem);
        const HVX_VectorPred m_hi = Q6_Q_vcmp_gt_VuwVuw(vrem, Q6_Vw_vadd_VwVw(viota, Q6_V_vsplat_R(32u)));
        sf0h = Q6_V_vmux_QVV(m_hi, sf0h, vneg_inf);
        sf1h = Q6_V_vmux_QVV(m_hi, sf1h, vneg_inf);
        sf2h = Q6_V_vmux_QVV(m_hi, sf2h, vneg_inf);
    }
    HVX_Vector x0 = vdraft_hvx_hmax_splat_f32(Q6_Vsf_vmax_VsfVsf(sf0l, sf0h));
    HVX_Vector x1 = vdraft_hvx_hmax_splat_f32(Q6_Vsf_vmax_VsfVsf(sf1l, sf1h));
    HVX_Vector x2 = vdraft_hvx_hmax_splat_f32(Q6_Vsf_vmax_VsfVsf(sf2l, sf2h));
    uint32_t b0 = (uint32_t)Q6_R_vextract_VR(x0, 0);
    uint32_t b1 = (uint32_t)Q6_R_vextract_VR(x1, 0);
    uint32_t b2 = (uint32_t)Q6_R_vextract_VR(x2, 0);
    float mb[3];
    memcpy(&mb[0], &b0, 4); memcpy(&mb[1], &b1, 4); memcpy(&mb[2], &b2, 4);
    HVX_Vector vm[3];
    #pragma unroll
    for (uint32_t g = 0u; g < 3u; ++g) {
        float m_new = (mb[g] > m_cur[g]) ? mb[g] : m_cur[g];
        float corr = 1.0f;
        if (l_cur[g] > 0.0f && m_new > m_cur[g]) {
            corr = vdraft_scalar_exp2_neg((m_cur[g] - m_new) * (VD_ATTN_SCALE * VD_LOG2E));
            l_cur[g] *= corr;
        }
        corr_out[g] = corr;
        m_cur[g] = m_new;
        vm[g] = hvx_vec_splat_f32(m_new);
    }
    HVX_Vector e0l, e0h, e1l, e1h, e2l, e2h;
    vdraft_hvx_exp2_neg_pair(
        Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(sf0l, vm[0])), vscale_log2e)),
        Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(sf0h, vm[0])), vscale_log2e)),
        &e0l, &e0h);
    HVX_Vector q0l = Q6_Vqf32_vadd_VsfVsf(e0l, vzero);
    HVX_Vector q0h = Q6_Vqf32_vadd_VsfVsf(e0h, vzero);
    hvx_vmem(p_hf[0]) = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q0h, q0l)));
    HVX_Vector ps0 = Q6_Vqf32_vadd_Vqf32Vqf32(q0l, q0h);
    vdraft_hvx_exp2_neg_pair(
        Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(sf1l, vm[1])), vscale_log2e)),
        Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(sf1h, vm[1])), vscale_log2e)),
        &e1l, &e1h);
    HVX_Vector q1l = Q6_Vqf32_vadd_VsfVsf(e1l, vzero);
    HVX_Vector q1h = Q6_Vqf32_vadd_VsfVsf(e1h, vzero);
    hvx_vmem(p_hf[1]) = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1h, q1l)));
    HVX_Vector ps1 = Q6_Vqf32_vadd_Vqf32Vqf32(q1l, q1h);
    vdraft_hvx_exp2_neg_pair(
        Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(sf2l, vm[2])), vscale_log2e)),
        Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(sf2h, vm[2])), vscale_log2e)),
        &e2l, &e2h);
    HVX_Vector q2l = Q6_Vqf32_vadd_VsfVsf(e2l, vzero);
    HVX_Vector q2h = Q6_Vqf32_vadd_VsfVsf(e2h, vzero);
    hvx_vmem(p_hf[2]) = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q2h, q2l)));
    HVX_Vector ps2 = Q6_Vqf32_vadd_Vqf32Vqf32(q2l, q2h);
    ps0 = Q6_Vqf32_vadd_Vqf32Vqf32(ps0, Q6_V_vror_VR(ps0, 64));
    ps1 = Q6_Vqf32_vadd_Vqf32Vqf32(ps1, Q6_V_vror_VR(ps1, 64));
    ps2 = Q6_Vqf32_vadd_Vqf32Vqf32(ps2, Q6_V_vror_VR(ps2, 64));
    ps0 = Q6_Vqf32_vadd_Vqf32Vqf32(ps0, Q6_V_vror_VR(ps0, 32));
    ps1 = Q6_Vqf32_vadd_Vqf32Vqf32(ps1, Q6_V_vror_VR(ps1, 32));
    ps2 = Q6_Vqf32_vadd_Vqf32Vqf32(ps2, Q6_V_vror_VR(ps2, 32));
    ps0 = Q6_Vqf32_vadd_Vqf32Vqf32(ps0, Q6_V_vror_VR(ps0, 16));
    ps1 = Q6_Vqf32_vadd_Vqf32Vqf32(ps1, Q6_V_vror_VR(ps1, 16));
    ps2 = Q6_Vqf32_vadd_Vqf32Vqf32(ps2, Q6_V_vror_VR(ps2, 16));
    ps0 = Q6_Vqf32_vadd_Vqf32Vqf32(ps0, Q6_V_vror_VR(ps0, 8));
    ps1 = Q6_Vqf32_vadd_Vqf32Vqf32(ps1, Q6_V_vror_VR(ps1, 8));
    ps2 = Q6_Vqf32_vadd_Vqf32Vqf32(ps2, Q6_V_vror_VR(ps2, 8));
    ps0 = Q6_Vqf32_vadd_Vqf32Vqf32(ps0, Q6_V_vror_VR(ps0, 4));
    ps1 = Q6_Vqf32_vadd_Vqf32Vqf32(ps1, Q6_V_vror_VR(ps1, 4));
    ps2 = Q6_Vqf32_vadd_Vqf32Vqf32(ps2, Q6_V_vror_VR(ps2, 4));
    uint32_t s0 = (uint32_t)Q6_R_vextract_VR(Q6_Vsf_equals_Vqf32(ps0), 0);
    uint32_t s1 = (uint32_t)Q6_R_vextract_VR(Q6_Vsf_equals_Vqf32(ps1), 0);
    uint32_t s2 = (uint32_t)Q6_R_vextract_VR(Q6_Vsf_equals_Vqf32(ps2), 0);
    float lf0, lf1, lf2;
    memcpy(&lf0, &s0, 4); memcpy(&lf1, &s1, 4); memcpy(&lf2, &s2, 4);
    l_cur[0] += lf0; l_cur[1] += lf1; l_cur[2] += lf2;
}

/* GQA-fused split-K causal attention across workers (zero register spills!). */
static __attribute__((noinline)) void vdraft_hvx_attn_chunks(
    const struct vdraft_scratch * sc, const uint16_t * kv_layer,
    uint32_t n_valid, uint32_t tid, uint32_t nw,
    struct vdraft_attn_part out_parts[OXN_VDRAFT_Q_HEADS])
{
    const uint32_t n_chunks = (n_valid + VD_K_CHUNK - 1u) / VD_K_CHUNK;
    const HVX_Vector vzero  = Q6_V_vzero();
    const int pair_split    = (nw == 4u && n_chunks >= 2u);
    const uint32_t hk_b     = pair_split ? (tid >> 1) : 0u;
    const uint32_t hk_e     = pair_split ? (hk_b + 1u) : OXN_VDRAFT_KV_HEADS;
    const uint32_t c_start  = pair_split ? (tid & 1u) : tid;
    const uint32_t c_step   = pair_split ? 2u : nw;

    HVX_Vector s_buf[6];
    HVX_Vector o_acc[6];
    uint16_t _Alignas(128) q_hf[3][64];
    uint16_t _Alignas(128) p_hf[3][64];

    for (uint32_t hk = hk_b; hk < hk_e; ++hk) {
        const uint16_t * kt_base = kv_layer + hk * (2u * 64u * OXN_VDRAFT_WINDOW);
        const uint16_t * v_base  = kt_base + (64u * OXN_VDRAFT_WINDOW);
        const uint32_t qh0 = hk * 3u;

        for (uint32_t g = 0u; g < 3u; ++g) {
            const float * qp = sc->qkv + (qh0 + g) * OXN_VDRAFT_HEAD_DIM;
            hvx_vmem(q_hf[g]) = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
                Q6_Vqf32_vadd_VsfVsf(hvx_vmem(qp + 32u), vzero),
                Q6_Vqf32_vadd_VsfVsf(hvx_vmem(qp), vzero))));
        }

        float m_cur[3] = { VD_NEGINF, VD_NEGINF, VD_NEGINF };
        float l_cur[3] = { 0.0f, 0.0f, 0.0f };
        for (uint32_t i = 0u; i < 6u; ++i) o_acc[i] = vzero;

        for (uint32_t c = c_start; c < n_chunks; c += c_step) {
            const uint32_t k0 = c * VD_K_CHUNK;
            const uint32_t k_end = (k0 + VD_K_CHUNK <= n_valid) ? VD_K_CHUNK : (n_valid - k0);
            float corr[3];
            if (k_end <= 32u) {
                vdraft_hvx_gqa_qk_chunk_lo32(kt_base + k0, q_hf, s_buf);
                vdraft_hvx_gqa_softmax_lo32(s_buf, k_end, m_cur, l_cur, corr, p_hf);
            } else {
                vdraft_hvx_gqa_qk_chunk(kt_base + k0, q_hf, s_buf);
                vdraft_hvx_gqa_softmax_chunk(s_buf, k_end, m_cur, l_cur, corr, p_hf);
            }
            vdraft_hvx_gqa_pv_chunk(v_base + k0 * OXN_VDRAFT_HEAD_DIM, p_hf, k_end, o_acc, corr);
        }

        for (uint32_t g = 0u; g < 3u; ++g) {
            hvx_vmem(out_parts[qh0 + g].o)       = Q6_Vsf_equals_Vqf32(o_acc[2u * g + 0u]);
            hvx_vmem(out_parts[qh0 + g].o + 32u) = Q6_Vsf_equals_Vqf32(o_acc[2u * g + 1u]);
            out_parts[qh0 + g].m = m_cur[g];
            out_parts[qh0 + g].l = l_cur[g];
        }
    }
}

/* Fused attention merge into worker L1 buffer (scalar exp2 + scalar rcp!),
 * eliminating an entire syncht barrier per layer before o_proj! */
static __attribute__((noinline)) float vdraft_hvx_attn_merge_quant(
    const struct vdraft_scratch * sc, uint32_t n_valid, uint32_t nw,
    int8_t * dst_i8, int32_t * out_neg128_sum)
{
    const uint32_t n_chunks = (n_valid + VD_K_CHUNK - 1u) / VD_K_CHUNK;
    const HVX_Vector abs_m = Q6_V_vsplat_R(0x7fffffffu);
    HVX_Vector ao[12];
    HVX_Vector vmax = Q6_V_vzero();
    if (n_chunks == 1u) {
        for (uint32_t qh = 0u; qh < OXN_VDRAFT_Q_HEADS; ++qh) {
            const struct vdraft_attn_part * p = &sc->attn_part[0][qh];
            HVX_Vector vinv_l = hvx_vec_splat_f32(vdraft_scalar_rcp_pos(p->l));
            HVX_Vector x0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p->o),       vinv_l));
            HVX_Vector x1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p->o + 32u), vinv_l));
            ao[2u * qh + 0u] = x0;
            ao[2u * qh + 1u] = x1;
            vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vand_VV(x0, abs_m));
            vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vand_VV(x1, abs_m));
        }
    } else if (nw == 4u && n_chunks >= 2u) {
        for (uint32_t qh = 0u; qh < OXN_VDRAFT_Q_HEADS; qh += 2u) {
            const uint32_t w0 = (qh / 3u) * 2u;
            const uint32_t w1 = ((qh + 1u) / 3u) * 2u;
            const struct vdraft_attn_part * pa0 = &sc->attn_part[w0][qh];
            const struct vdraft_attn_part * pb0 = &sc->attn_part[w0 + 1u][qh];
            const struct vdraft_attn_part * pa1 = &sc->attn_part[w1][qh + 1u];
            const struct vdraft_attn_part * pb1 = &sc->attn_part[w1 + 1u][qh + 1u];
            const float la0 = pa0->l, lb0 = pb0->l, ma0 = pa0->m, mb0 = pb0->m;
            const float la1 = pa1->l, lb1 = pb1->l, ma1 = pa1->m, mb1 = pb1->m;
            const int b0 = (la0 > 0.0f && lb0 > 0.0f);
            const int b1 = (la1 > 0.0f && lb1 > 0.0f);
            const int g0 = (ma0 >= mb0), g1 = (ma1 >= mb1);
            const float y0 = (g0 ? (mb0 - ma0) : (ma0 - mb0)) * (VD_ATTN_SCALE * VD_LOG2E);
            const float y1 = (g1 ? (mb1 - ma1) : (ma1 - mb1)) * (VD_ATTN_SCALE * VD_LOG2E);
            const int o0 = (y0 > -126.0f), o1 = (y1 > -126.0f);
            float t0 = (o0 ? y0 : -126.0f) + 12582912.0f;
            float t1 = (o1 ? y1 : -126.0f) + 12582912.0f;
            float nf0 = t0 - 12582912.0f, nf1 = t1 - 12582912.0f;
            uint32_t ti0, ti1; memcpy(&ti0, &t0, 4); memcpy(&ti1, &t1, 4);
            uint32_t sb0 = (uint32_t)((int32_t)(ti0 - 0x4b400000u) + 127) << 23;
            uint32_t sb1 = (uint32_t)((int32_t)(ti1 - 0x4b400000u) + 127) << 23;
            float s0, s1; memcpy(&s0, &sb0, 4); memcpy(&s1, &sb1, 4);
            float f0 = y0 - nf0, f1 = y1 - nf1;
            float p0 = 0.0013333558f * f0 + 0.0096181291f, p1 = 0.0013333558f * f1 + 0.0096181291f;
            p0 = p0 * f0 + 0.0555041087f; p1 = p1 * f1 + 0.0555041087f;
            p0 = p0 * f0 + 0.2402265070f; p1 = p1 * f1 + 0.2402265070f;
            p0 = p0 * f0 + 0.6931471806f; p1 = p1 * f1 + 0.6931471806f;
            p0 = p0 * f0 + 1.0f;          p1 = p1 * f1 + 1.0f;
            const float e0 = o0 ? (p0 * s0) : 0.0f;
            const float e1 = o1 ? (p1 * s1) : 0.0f;
            const float ca0 = b0 ? (g0 ? 1.0f : e0) : (lb0 <= 0.0f ? 1.0f : 0.0f);
            const float cb0 = b0 ? (g0 ? e0 : 1.0f) : (lb0 <= 0.0f ? 0.0f : 1.0f);
            const float ca1 = b1 ? (g1 ? 1.0f : e1) : (lb1 <= 0.0f ? 1.0f : 0.0f);
            const float cb1 = b1 ? (g1 ? e1 : 1.0f) : (lb1 <= 0.0f ? 0.0f : 1.0f);
            const float d0 = b0 ? (la0 * ca0 + lb0 * cb0) : (lb0 <= 0.0f ? la0 : lb0);
            const float d1 = b1 ? (la1 * ca1 + lb1 * cb1) : (lb1 <= 0.0f ? la1 : lb1);
            const int r0 = (d0 > 0.0f), r1 = (d1 > 0.0f);
            const float dv0 = r0 ? d0 : 1.0f, dv1 = r1 ? d1 : 1.0f;
            uint32_t di0, di1; memcpy(&di0, &dv0, 4); memcpy(&di1, &dv1, 4);
            uint32_t yi0 = 0x7ef311c3u - di0, yi1 = 0x7ef311c3u - di1;
            float ry0, ry1; memcpy(&ry0, &yi0, 4); memcpy(&ry1, &yi1, 4);
            const float nd0 = -dv0, nd1 = -dv1;
            ry0 = ry0 * (nd0 * ry0 + 2.0f); ry1 = ry1 * (nd1 * ry1 + 2.0f);
            ry0 = ry0 * (nd0 * ry0 + 2.0f); ry1 = ry1 * (nd1 * ry1 + 2.0f);
            ry0 = ry0 * (nd0 * ry0 + 2.0f); ry1 = ry1 * (nd1 * ry1 + 2.0f);
            const float inv0 = r0 ? ry0 : 0.0f, inv1 = r1 ? ry1 : 0.0f;
            HVX_Vector va0 = hvx_vec_splat_f32(ca0 * inv0), vb0 = hvx_vec_splat_f32(cb0 * inv0);
            HVX_Vector va1 = hvx_vec_splat_f32(ca1 * inv1), vb1 = hvx_vec_splat_f32(cb1 * inv1);
            HVX_Vector x0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(pa0->o),       va0), Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(pb0->o),       vb0)));
            HVX_Vector x1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(pa0->o + 32u), va0), Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(pb0->o + 32u), vb0)));
            HVX_Vector x2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(pa1->o),       va1), Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(pb1->o),       vb1)));
            HVX_Vector x3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(pa1->o + 32u), va1), Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(pb1->o + 32u), vb1)));
            ao[2u * qh + 0u] = x0;
            ao[2u * qh + 1u] = x1;
            ao[2u * qh + 2u] = x2;
            ao[2u * qh + 3u] = x3;
            vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vand_VV(x0, abs_m));
            vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vand_VV(x1, abs_m));
            vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vand_VV(x2, abs_m));
            vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vand_VV(x3, abs_m));
        }
    } else {
        const HVX_Vector zero = Q6_V_vzero();
        for (uint32_t qh = 0u; qh < OXN_VDRAFT_Q_HEADS; ++qh) {
            float m_glob = VD_NEGINF;
            for (uint32_t w = 0u; w < nw; ++w) {
                if (sc->attn_part[w][qh].l > 0.0f && sc->attn_part[w][qh].m > m_glob) {
                    m_glob = sc->attn_part[w][qh].m;
                }
            }
            HVX_Vector o0 = zero, o1 = zero;
            float l_glob = 0.0f;
            for (uint32_t w = 0u; w < nw; ++w) {
                float lw = sc->attn_part[w][qh].l;
                if (lw <= 0.0f) continue;
                float c = vdraft_scalar_exp2_neg((sc->attn_part[w][qh].m - m_glob) * (VD_ATTN_SCALE * VD_LOG2E));
                HVX_Vector cv = hvx_vec_splat_f32(c);
                l_glob += lw * c;
                o0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                    Q6_Vqf32_vadd_VsfVsf(o0, zero),
                    Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(sc->attn_part[w][qh].o), cv)));
                o1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                    Q6_Vqf32_vadd_VsfVsf(o1, zero),
                    Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(sc->attn_part[w][qh].o + 32u), cv)));
            }
            HVX_Vector vinv_l = hvx_vec_splat_f32(vdraft_scalar_rcp_pos(l_glob));
            HVX_Vector x0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(o0, vinv_l));
            HVX_Vector x1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(o1, vinv_l));
            ao[2u * qh + 0u] = x0;
            ao[2u * qh + 1u] = x1;
            vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vand_VV(x0, abs_m));
            vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vand_VV(x1, abs_m));
        }
    }
    float max_abs = vdraft_hvx_hmax_f32(vmax);
    if (max_abs <= 0.0f) {
        hvx_vmem(dst_i8 +   0u) = Q6_V_vzero();
        hvx_vmem(dst_i8 + 128u) = Q6_V_vzero();
        hvx_vmem(dst_i8 + 256u) = Q6_V_vzero();
        *out_neg128_sum = 0;
        return 1.0f;
    }
    float x_scale = max_abs * (1.0f / 127.0f);
    HVX_Vector vinv = hvx_vec_splat_f32(127.0f / max_abs);
    const HVX_Vector magic   = hvx_vec_splat_f32(12582912.0f);
    const HVX_Vector magic_i = Q6_V_vsplat_R(0x4b400000u);
    const HVX_Vector vmin_i  = Q6_V_vsplat_R((uint32_t)(-127));
    const HVX_Vector vmax_i  = Q6_V_vsplat_R(127u);
    HVX_Vector vsum = Q6_V_vzero();
    for (uint32_t i = 0u; i < 12u; i += 4u) {
        HVX_Vector q0 = Q6_Vw_vsub_VwVw(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(ao[i + 0u], vinv), magic)), magic_i);
        HVX_Vector q1 = Q6_Vw_vsub_VwVw(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(ao[i + 1u], vinv), magic)), magic_i);
        HVX_Vector q2 = Q6_Vw_vsub_VwVw(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(ao[i + 2u], vinv), magic)), magic_i);
        HVX_Vector q3 = Q6_Vw_vsub_VwVw(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(ao[i + 3u], vinv), magic)), magic_i);
        q0 = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(q0, vmin_i), vmax_i);
        q1 = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(q1, vmin_i), vmax_i);
        q2 = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(q2, vmin_i), vmax_i);
        q3 = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(q3, vmin_i), vmax_i);
        vsum = Q6_Vw_vadd_VwVw(vsum, Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(q0, q1), Q6_Vw_vadd_VwVw(q2, q3)));
        hvx_vmem(dst_i8 + i * 32u) = Q6_Vb_vpacke_VhVh(Q6_Vh_vpacke_VwVw(q3, q2), Q6_Vh_vpacke_VwVw(q1, q0));
    }
    vsum = Q6_Vw_vadd_VwVw(vsum, Q6_V_vror_VR(vsum, 64));
    vsum = Q6_Vw_vadd_VwVw(vsum, Q6_V_vror_VR(vsum, 32));
    vsum = Q6_Vw_vadd_VwVw(vsum, Q6_V_vror_VR(vsum, 16));
    vsum = Q6_Vw_vadd_VwVw(vsum, Q6_V_vror_VR(vsum, 8));
    vsum = Q6_Vw_vadd_VwVw(vsum, Q6_V_vror_VR(vsum, 4));
    *out_neg128_sum = -128 * (int32_t)Q6_R_vextract_VR(vsum, 0);
    return x_scale;
}

static inline void vdraft_range(uint32_t total, uint32_t tid, uint32_t nw,
                                uint32_t * beg, uint32_t * end)
{
    if (__builtin_expect(nw == 4u, 1)) {
        const uint32_t base = total >> 2;
        const uint32_t rem  = total & 3u;
        *beg = tid * base + (tid < rem ? tid : rem);
        *end = *beg + base + (tid < rem ? 1u : 0u);
        return;
    }
    uint32_t base = total / nw;
    uint32_t rem  = total % nw;
    *beg = tid * base + (tid < rem ? tid : rem);
    *end = *beg + base + (tid < rem ? 1u : 0u);
}

/* Single persistent pool worker job running 1..=4 full autoregressive draft steps. */
static __attribute__((noinline)) void vdraft_step_worker(void * arg, uint32_t tid, uint32_t nw) {
    const struct vdraft_step_ctx * ctx = (const struct vdraft_step_ctx *)arg;
    uint8_t * vtcm = ctx->vtcm;
    struct vdraft_scratch * sc = vdraft_sc(vtcm);

    const uint8_t * w_proj_in = vtcm + OXN_VDRAFT_OFF_PROJ_IN_W;
    const float   * s_proj_in = (const float *)(vtcm + OXN_VDRAFT_OFF_PROJ_IN_S);
    const uint8_t * w_qkv[2]  = { vtcm + OXN_VDRAFT_OFF_L0_QKV_W, vtcm + OXN_VDRAFT_OFF_L1_QKV_W };
    const float   * s_qkv[2]  = { (const float *)(vtcm + OXN_VDRAFT_OFF_L0_QKV_S), (const float *)(vtcm + OXN_VDRAFT_OFF_L1_QKV_S) };
    const uint8_t * w_opr[2]  = { vtcm + OXN_VDRAFT_OFF_L0_OPR_W, vtcm + OXN_VDRAFT_OFF_L1_OPR_W };
    const float   * s_opr[2]  = { (const float *)(vtcm + OXN_VDRAFT_OFF_L0_OPR_S), (const float *)(vtcm + OXN_VDRAFT_OFF_L1_OPR_S) };
    const uint8_t * w_ffu[2]  = { vtcm + OXN_VDRAFT_OFF_L0_FFU_W, vtcm + OXN_VDRAFT_OFF_L1_FFU_W };
    const float   * s_ffu[2]  = { (const float *)(vtcm + OXN_VDRAFT_OFF_L0_FFU_S), (const float *)(vtcm + OXN_VDRAFT_OFF_L1_FFU_S) };
    const uint8_t * w_ffd[2]  = { vtcm + OXN_VDRAFT_OFF_L0_FFD_W, vtcm + OXN_VDRAFT_OFF_L1_FFD_W };
    const float   * s_ffd[2]  = { (const float *)(vtcm + OXN_VDRAFT_OFF_L0_FFD_S), (const float *)(vtcm + OXN_VDRAFT_OFF_L1_FFD_S) };
    const uint8_t * w_emb     = vtcm + OXN_VDRAFT_OFF_EMB_W;
    const float   * s_emb     = (const float *)(vtcm + OXN_VDRAFT_OFF_EMB_S);
    const float   * norms     = (const float *)(vtcm + OXN_VDRAFT_OFF_NORMS);
    uint16_t      * kv_base   = (uint16_t *)(vtcm + OXN_VDRAFT_OFF_KV);

    uint32_t my_phase = 0u;
    uint32_t cur_tok  = ctx->seed_tok;
    const float max_abs_th = vdraft_hvx_max_abs_hf3072(sc->target_h_f16);

    uint32_t rt_d_b, rt_d_e, rt_qkv_b, rt_qkv_e, rt_ff_b, rt_ff_e, rt_v_b, rt_v_e;
    vdraft_range(OXN_VDRAFT_D / 32u,       tid, nw, &rt_d_b,   &rt_d_e);   /* 12 */
    vdraft_range(OXN_VDRAFT_QKV_OUT / 32u, tid, nw, &rt_qkv_b, &rt_qkv_e); /* 20 */
    vdraft_range(OXN_VDRAFT_FF / 32u,      tid, nw, &rt_ff_b,  &rt_ff_e);  /* 32 */
    vdraft_range(OXN_VDRAFT_VOCAB / 32u,   tid, nw, &rt_v_b,   &rt_v_e);   /* 256 */

    int8_t _Alignas(128) xq_l1[OXN_VDRAFT_PROJ_IN_K]; /* 3,456 B on worker L1 stack */

    /* Precompute base_h[384] = W_th @ target_h_f16[3072] ONCE per STEP call!
     * Each worker only computes its own disjoint row tiles [rt_d_b, rt_d_e) -> zero extra barrier! */
    int32_t th_neg128 = 0;
    float th_xs = vdraft_hvx_quant_target_h(sc->target_h_f16, max_abs_th, xq_l1, &th_neg128);
    vdraft_hvx_matvec_slice(w_proj_in, s_proj_in, (const uint32_t *)xq_l1,
                            0u, OXN_VDRAFT_H / 4u, OXN_VDRAFT_PROJ_IN_K / 4u,
                            th_neg128, th_xs, NULL, sc->base_h, rt_d_b, rt_d_e);

    for (uint32_t step = 0u; step < ctx->steps; ++step) {
        const uint32_t pos      = ctx->kv_pos0 + step;
        if (pos >= OXN_VDRAFT_WINDOW) {
            if (tid == 0u) {
                const uint32_t hi = pos >> 9;
                if (hi != sc->cached_rope_hi) {
                    vdraft_rope_row(hi << 9, sc->rope_hi_cos, sc->rope_hi_sin);
                    sc->cached_rope_hi = hi;
                }
                if (pos >= OXN_VDRAFT_WINDOW + OXN_VDRAFT_ROLLBACK_SLOTS) {
                    const uint32_t floor = pos + 1u - OXN_VDRAFT_ROLLBACK_SLOTS;
                    if (floor > sc->hdr.kv_floor) sc->hdr.kv_floor = floor;
                }
            }
            vdraft_hvx_backup_slot(sc, kv_base, pos, tid, nw);
        }
        const uint32_t n_valid  = (pos + 1u < OXN_VDRAFT_WINDOW) ? (pos + 1u) : OXN_VDRAFT_WINDOW;

        /* 1. Parallel XOR-0x80 embed(cur_tok)[384] -> W_emb slice + base_h -> h[384] */
        int32_t neg128 = 0;
        float xs = s_emb[cur_tok];
        vdraft_hvx_embed_to_sc(w_emb, cur_tok, sc->emb_xq, sc->emb_sum, tid, nw);
        vdraft_hvx_bar_sync(tid, nw, &my_phase);
        {
            int32_t tot_u8 = 0;
            for (uint32_t w = 0u; w < nw; ++w) tot_u8 += sc->emb_sum[w];
            neg128 = -128 * (tot_u8 - (int32_t)(OXN_VDRAFT_D * 128u));
        }
        hvx_vmem(xq_l1 +   0u) = hvx_vmem(sc->emb_xq +   0u);
        hvx_vmem(xq_l1 + 128u) = hvx_vmem(sc->emb_xq + 128u);
        hvx_vmem(xq_l1 + 256u) = hvx_vmem(sc->emb_xq + 256u);
        vdraft_hvx_matvec_slice(w_proj_in, s_proj_in, (const uint32_t *)xq_l1,
                                OXN_VDRAFT_H / 4u, OXN_VDRAFT_D / 4u, OXN_VDRAFT_PROJ_IN_K / 4u,
                                neg128, xs, sc->base_h, sc->h, rt_d_b, rt_d_e);
        vdraft_hvx_bar_sync(tid, nw, &my_phase);

        /* 2. Two Transformer layers */
        for (uint32_t l = 0u; l < OXN_VDRAFT_LAYERS; ++l) {
            uint16_t * kv_layer = kv_base + l * (OXN_VDRAFT_KV_HEADS * 2u * 64u * OXN_VDRAFT_WINDOW);

            /* 2a+2b. attn_norm + quant -> qkv + RoPE + KV write (fused when nw==4: saves 1 barrier/layer!). */
            xs = vdraft_hvx_rmsnorm_quant384(sc->h, norms + (l * 2u + 0u) * OXN_VDRAFT_D, xq_l1, &neg128);
            if (__builtin_expect(nw == 4u, 1)) {
                vdraft_hvx_qkv_rope_fused(sc, w_qkv[l], s_qkv[l], (const uint32_t *)xq_l1,
                                          neg128, xs, kv_layer, l, pos, tid);
                vdraft_hvx_bar_sync(tid, nw, &my_phase);
            } else {
                vdraft_hvx_matvec(w_qkv[l], s_qkv[l], (const uint32_t *)xq_l1,
                                  OXN_VDRAFT_D / 4u, neg128, xs, sc->qkv, rt_qkv_b, rt_qkv_e, 0);
                vdraft_hvx_bar_sync(tid, nw, &my_phase);
                vdraft_hvx_rope_kv_write(sc, kv_layer, l, pos, tid, nw);
                vdraft_hvx_bar_sync(tid, nw, &my_phase);
            }

            /* 2c. Split-K GQA attention + fused L1 merge -> quant(attn_out) -> o_proj + residual */
            vdraft_hvx_attn_chunks(sc, kv_layer, n_valid, tid, nw, sc->attn_part[tid]);
            vdraft_hvx_bar_sync(tid, nw, &my_phase);
            /* 2c+2d fused: merge + max_abs + quant -> o_proj + residual */
            xs = vdraft_hvx_attn_merge_quant(sc, n_valid, nw, xq_l1, &neg128);
            vdraft_hvx_matvec(w_opr[l], s_opr[l], (const uint32_t *)xq_l1,
                              OXN_VDRAFT_D / 4u, neg128, xs, sc->h, rt_d_b, rt_d_e, 1);
            vdraft_hvx_bar_sync(tid, nw, &my_phase);

            /* 2e. ff_norm + quant -> ff_up + sqReLU */
            xs = vdraft_hvx_rmsnorm_quant384(sc->h, norms + (l * 2u + 1u) * OXN_VDRAFT_D, xq_l1, &neg128);
            vdraft_hvx_matvec(w_ffu[l], s_ffu[l], (const uint32_t *)xq_l1,
                              OXN_VDRAFT_D / 4u, neg128, xs, sc->ff, rt_ff_b, rt_ff_e, 2);
            vdraft_hvx_bar_sync(tid, nw, &my_phase);

            /* 2f. quant(ff) -> ff_down + residual */
            xs = vdraft_hvx_quant_f32_to_i8(sc->ff, OXN_VDRAFT_FF / 32u, xq_l1, &neg128);
            vdraft_hvx_matvec(w_ffd[l], s_ffd[l], (const uint32_t *)xq_l1,
                              OXN_VDRAFT_FF / 4u, neg128, xs, sc->h, rt_d_b, rt_d_e, 1);
            vdraft_hvx_bar_sync(tid, nw, &my_phase);
        }

        /* 3. final_norm + quant -> tied 8192x384 head + inline argmax */
        xs = vdraft_hvx_rmsnorm_quant384(sc->h, norms + 4u * OXN_VDRAFT_D, xq_l1, &neg128);
        vdraft_hvx_head_argmax(w_emb, s_emb, (const uint32_t *)xq_l1, neg128, xs,
                               rt_v_b, rt_v_e, &sc->worker_max[tid]);
        vdraft_hvx_bar_sync(tid, nw, &my_phase);

        /* All workers reduce worker_max[0..nw] redundantly so next step needs zero extra barrier. */
        float bv = sc->worker_max[0].val;
        uint32_t bi = sc->worker_max[0].idx;
        for (uint32_t w = 1u; w < nw; ++w) {
            float wv = sc->worker_max[w].val;
            uint32_t wi = sc->worker_max[w].idx;
            if (wv > bv || (wv == bv && wi < bi)) {
                bv = wv;
                bi = wi;
            }
        }
        cur_tok = bi;
        if (tid == 0u) {
            sc->out_toks[step] = bi;
            sc->out_logits[step] = bv;
        }
    }
}

__attribute__((noinline)) int oxn_vdraft_step(
    uint8_t * vtcm, uint32_t vtcm_bytes, dma_queue * dq,
    struct oxn_hvx_pool * pool,
    const uint16_t * target_h_ddr,
    uint32_t steps, uint32_t seed_tok, uint32_t saved_crc,
    uint32_t out_toks[4], float out_logits[4],
    uint32_t * out_kv_pos, uint32_t * out_pcycles)
{
    if (!oxn_vdraft_vtcm_valid(vtcm, vtcm_bytes, saved_crc)) return -1;
    if (!dq || !pool || !target_h_ddr) return -2;
    if (steps == 0u || steps > OXN_VDRAFT_MAX_STEPS || seed_tok >= OXN_VDRAFT_VOCAB) return -3;

    struct vdraft_scratch * sc = vdraft_sc(vtcm);
    if (sc->hdr.kv_pos > UINT32_MAX - steps) return -4;

    uint64_t t0 = vdraft_cycles();

    /* Push 6 KiB FP16 target_h DDR->VTCM BEFORE worker wakeup so UDMA overlaps pool_enter! */
    if (!dma_queue_push(dq, dma_make_data(sc->target_h_f16, target_h_ddr),
                        OXN_VDRAFT_TARGET_H_BYTES, OXN_VDRAFT_TARGET_H_BYTES,
                        OXN_VDRAFT_TARGET_H_BYTES, 1)) {
        return -5;
    }

    uint32_t nw = oxn_hvx_pool_enter(pool);
    dma_queue_pop(dq);
    if (nw == 0u) return -6;
    if (nw > OXN_POOL_MAX_WORKERS) nw = OXN_POOL_MAX_WORKERS;

    vdraft_bar_reset(nw);
    struct vdraft_step_ctx ctx = {
        .vtcm     = vtcm,
        .steps    = steps,
        .seed_tok = seed_tok,
        .kv_pos0  = sc->hdr.kv_pos,
    };
    oxn_hvx_pool_submit(pool, vdraft_step_worker, &ctx);
    oxn_hvx_pool_wait(pool);
    oxn_hvx_pool_leave(pool);

    sc->hdr.kv_pos     = ctx.kv_pos0 + steps;
    sc->hdr.step_count += steps;

    for (uint32_t s = 0u; s < 4u; ++s) {
        out_toks[s]   = (s < steps) ? sc->out_toks[s]   : 0u;
        out_logits[s] = (s < steps) ? sc->out_logits[s] : 0.0f;
    }
    if (out_kv_pos) *out_kv_pos = sc->hdr.kv_pos;
    if (out_pcycles) *out_pcycles = (uint32_t)(vdraft_cycles() - t0);
    return 0;
}
#include "oxn_vtcm_draft_v2.inc"
