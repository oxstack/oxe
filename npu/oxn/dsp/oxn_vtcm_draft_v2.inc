/* SPDX-License-Identifier: MIT
 * Included by oxn_vtcm_draft.c to share pool, DMA, RoPE and scalar math.
 * Worker zero publishes position and tokens. Workers own disjoint output tiles. No HVX in the command driver.
 */
#include "../common/oxn_vtcm_draft_v2_check.h"
#include "../common/oxn_tiles.h"

struct vd2_lane {
    float scores[512];
    _Alignas(128) unsigned bases[32];
    _Alignas(128) int32_t exact[32];
    unsigned winner;
};

struct vd2_frame {
    _Alignas(128) uint16_t target[VD2_H];
    uint32_t crc, pos, floor, magic, seed, steps, tokens[4];
    float logits[4];
    uint16_t saved[4][2][2][128];
    _Alignas(128) float input[2560], h[512], norm[512], qkv[768], tmp[1024], attn[512];
    float head[12800], cs[32], sn[32];
    _Alignas(128) int8_t even[80][128], odd[80][128];
    int bias[80];
    struct vd2_lane lanes[OXN_POOL_MAX_WORKERS];
};
_Static_assert(sizeof(struct vd2_frame) + 4 <= 524288, "VD2 scratch overflow");
typedef uint16_t vd2_slot[2][2][128];

static inline HVX_Vector vd2_mul(HVX_Vector a, HVX_Vector b) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a, b));
}

static inline HVX_VectorPair vd2_half(const uint16_t *x) {
    return Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(hvx_vmem(x)), Q6_Vh_vsplat_R(0x3c00));
}

static void vd2_norm(const float *x, const float *w, float *y) {
    HVX_Vector squares = Q6_V_vzero();
    for (unsigned i = 0; i < 512; i += 32) {
        HVX_Vector v = hvx_vmem(x + i);
        squares = Q6_Vqf32_vadd_Vqf32Vqf32(squares, Q6_Vqf32_vmpy_VsfVsf(v, v));
    }
    float ss = vdraft_hvx_hsum_qf32(squares);
    HVX_Vector inv = hvx_vec_splat_f32(vdraft_scalar_rsqrt(ss / 512 + VD_RMS_EPS));
    for (unsigned i = 0; i < 512; i += 32)
        hvx_vmem(y + i) = vd2_mul(vd2_mul(hvx_vmem(x + i), inv), hvx_vmem(w + i));
}

/* Pair adjacent lanes across two vectors, preserving row order. */
static inline HVX_Vector vd2_pairs(HVX_Vector a, HVX_Vector b) {
    HVX_VectorPair d = Q6_W_vdeal_VVR(b, a, -4);
    return Q6_Vw_vadd_VwVw(Q6_V_lo_W(d), Q6_V_hi_W(d));
}

static inline HVX_Vector vd2_dot(const uint8_t *p, HVX_Vector a, HVX_Vector b) {
    HVX_Vector u = hvx_vmem(p);
    HVX_Vector lo = Q6_V_vand_VV(u, Q6_V_vsplat_R(0x0f0f0f0f));
    return Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(lo, a), Q6_Vub_vlsr_VubR(u, 4), b);
}

/* Each vector holds eight rows of sixteen nibble pairs. Reduce the four
 * vrmpy lanes per row, subtract the unsigned bias before scaling. */
static __attribute__((noinline)) void vd2_mv(struct vd2_frame *f, unsigned tid, unsigned nw, uint32_t *phase,
                                             const uint8_t *p, unsigned rows, unsigned cols, const float *x,
                                             float *y) {
    HVX_Vector vmax = Q6_V_vzero();
    for (unsigned i = 0; i < cols; i += 32)
        vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vand_VV(hvx_vmem(x + i), Q6_V_vsplat_R(0x7fffffff)));
    float peak = vdraft_hvx_hmax_f32(vmax);
    float xs = peak > 0 ? peak / 127.f : 1.f;
    float inv = 1.f / xs;
    /* Each group is packed once for all row owners. The post-matvec
     * barrier protects the shared packs from the following projection. */
    for (unsigned group = tid; group < cols / 32; group += nw) {
        HVX_Vector q = vd2_mul(hvx_vmem(x + 32 * group), hvx_vec_splat_f32(inv));
        HVX_Vector magic = hvx_vec_splat_f32(12582912.f);
        HVX_Vector rounded = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(q, magic));
        HVX_Vector ints = Q6_Vw_vsub_VwVw(rounded, magic);
        HVX_Vector diff = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(q, Q6_Vsf_equals_Vw(ints)));
        HVX_Vector abs = Q6_V_vand_VV(diff, Q6_V_vsplat_R(0x7fffffff));
        /* Fall back as a group near rounding ties. Integer comparisons also
         * catch non-finite differences before narrowing to signed bytes. */
        HVX_VectorPred uncertain = Q6_Q_vcmp_gt_VuwVuw(abs, hvx_vec_splat_f32(0.4999f));
        uncertain = Q6_Q_or_QQ(uncertain, Q6_Q_vcmp_gt_VuwVuw(
            Q6_Vw_vadd_VwVw(ints, Q6_V_vsplat_R(127)), Q6_V_vsplat_R(254)));
        HVX_Vector mask = Q6_V_vand_QR(uncertain, -1);
        for (unsigned shift = 64; shift >= 4; shift >>= 1)
            mask = Q6_V_vor_VV(mask, Q6_V_vror_VR(mask, shift));
        if (Q6_R_vextract_VR(mask, 0)) {
            int32_t *exact = f->lanes[tid].exact;
            for (unsigned i = 0; i < 32; i++) {
                float v = x[group * 32 + i] / xs;
                exact[i] = v >= 127    ? 127
                           : v <= -127 ? -127
                                       : (v >= -127 && v <= 127 ? (int)(v + (v < 0 ? -0.5f : 0.5f)) : 0);
            }
            ints = hvx_vmem(exact);
        }
        HVX_VectorPair pairs = Q6_W_vdeal_VVR(ints, ints, -4);
        HVX_Vector ev = Q6_Vh_vpacke_VwVw(Q6_V_lo_W(pairs), Q6_V_lo_W(pairs));
        HVX_Vector od = Q6_Vh_vpacke_VwVw(Q6_V_hi_W(pairs), Q6_V_hi_W(pairs));
        hvx_vmem(f->even[group]) = Q6_Vb_vpacke_VhVh(ev, ev);
        hvx_vmem(f->odd[group]) = Q6_Vb_vpacke_VhVh(od, od);
        for (unsigned shift = 64; shift >= 4; shift >>= 1)
            ints = Q6_Vw_vadd_VwVw(ints, Q6_V_vror_VR(ints, shift));
        f->bias[group] = 8 * (int32_t)Q6_R_vextract_VR(ints, 0);
    }
    vdraft_hvx_bar_sync(tid, nw, phase);
    const uint16_t *sc = (const uint16_t *)(p + rows * cols / 2);
    unsigned begin = rows / 32 * tid / nw * 32;
    unsigned end = rows / 32 * (tid + 1) / nw * 32;
    for (unsigned i = begin; i < end; i++)
        y[i] = 0;
    for (unsigned k = 0; k < cols; k += 32) {
        int bias = f->bias[k / 32];
        HVX_Vector a = hvx_vmem(f->even[k / 32]), b = hvx_vmem(f->odd[k / 32]);
        for (unsigned r = begin; r < end; r += 32) {
            unsigned g = r / 32 * cols + k;
            const uint8_t *tile = p + 16 * g;
            HVX_Vector d0 = vd2_pairs(vd2_dot(tile, a, b), vd2_dot(tile + 128, a, b));
            HVX_Vector d1 = vd2_pairs(vd2_dot(tile + 256, a, b), vd2_dot(tile + 384, a, b));
            HVX_Vector dot = Q6_Vw_vsub_VwVw(vd2_pairs(d0, d1), Q6_V_vsplat_R(bias));
            HVX_VectorPair scales = vd2_half(sc + (g & ~63u));
            HVX_Vector scale = Q6_Vsf_equals_Vqf32(g & 32 ? Q6_V_hi_W(scales) : Q6_V_lo_W(scales));
            HVX_Vector term = vd2_mul(Q6_Vsf_equals_Vw(dot), vd2_mul(hvx_vec_splat_f32(xs), scale));
            hvx_vmem(y + r) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(hvx_vmem(y + r), term));
        }
    }
}

static void vd2_attention(struct vd2_frame *f, vd2_slot *ring, unsigned l, unsigned tid, unsigned nw,
                          uint32_t *phase) {
    unsigned pos = f->pos & 511, n = f->pos >= 511 ? 512 : f->pos + 1;
    for (unsigned h = tid; h < 10; h += nw) {
        float *q = f->qkv + 64 * h;
        for (unsigned j = 0; j < 32; j++) {
            float a = q[2 * j], b = q[2 * j + 1];
            q[2 * j] = a * f->cs[j] - b * f->sn[j];
            q[2 * j + 1] = a * f->sn[j] + b * f->cs[j];
        }
    }
    vdraft_hvx_bar_sync(tid, nw, phase);
    for (unsigned i = tid; i < 128; i += nw) {
        ring[pos][l][0][i] = oxn_f2h(f->qkv[512 + i]);
        ring[pos][l][1][i] = oxn_f2h(f->qkv[640 + i]);
    }
    vdraft_hvx_bar_sync(tid, nw, phase);
    float *scores = f->lanes[tid].scores;
    for (unsigned h = tid; h < 8; h += nw) {
        unsigned base = h / 4 * 64;
        float max = VD_NEGINF;
        for (unsigned t = 0; t < n; t++) {
            HVX_VectorPair key = vd2_half(&ring[t][l][0][base]);
            HVX_Vector lo =
                Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(f->qkv + 64 * h), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(key)));
            HVX_Vector hi =
                Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(f->qkv + 64 * h + 32), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(key)));
            float dot = vdraft_hvx_hsum_qf32(Q6_Vqf32_vadd_Vqf32Vqf32(lo, hi));
            scores[t] = dot * VD_ATTN_SCALE;
            if (scores[t] > max)
                max = scores[t];
        }
        float sum = 0;
        for (unsigned t = 0; t < n; t++) {
            float z = (scores[t] - max) * VD_LOG2E;
            scores[t] = z <= 0 ? vdraft_scalar_exp2_neg(z) : 0;
            sum += scores[t];
        }
        float inv = vdraft_scalar_rcp_pos(sum);
        HVX_Vector vl = Q6_V_vzero(), vh = vl;
        for (unsigned t = 0; t < n; t++) {
            HVX_Vector wt = hvx_vec_splat_f32(scores[t] * inv);
            HVX_VectorPair v = vd2_half(&ring[t][l][1][base]);
            vl =
                Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vl, vd2_mul(wt, Q6_Vsf_equals_Vqf32(Q6_V_lo_W(v)))));
            vh =
                Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vh, vd2_mul(wt, Q6_Vsf_equals_Vqf32(Q6_V_hi_W(v)))));
        }
        hvx_vmem(f->attn + 64 * h) = vl;
        hvx_vmem(f->attn + 64 * h + 32) = vh;
    }
}

static __attribute__((noinline)) void vd2_worker(void *arg, uint32_t tid, uint32_t nw) {
    uint32_t phase = 0;
    uint8_t *p = arg;
    struct vd2_frame *f = (void *)(p + VD2_SCRATCH);
    vd2_slot *ring = (void *)(p + VD2_KV_OFF);
    const float *norm = (const float *)(p + VD2_PACKED);
    const uint8_t *emb = p + VD2_EMBED;
    const uint16_t *scale = (const uint16_t *)(emb + VD2_W(VD2_V, VD2_D));
    for (unsigned i = tid; i < VD2_H; i += nw)
        f->input[i] = oxn_h2f(f->target[i]);

    for (unsigned s = 0; s < f->steps; s++) {
        unsigned tok = s ? f->tokens[s - 1] : f->seed;
        if (!tid) {
            if (f->pos >= 512) {
                memcpy(f->saved[f->pos % 4], ring[f->pos % 512], sizeof(vd2_slot));
                if (f->pos >= 516)
                    f->floor = f->pos - 3;
            }
            vdraft_rope_row(f->pos, f->cs, f->sn);
        }
        for (unsigned i = tid; i < 512; i += nw) {
            unsigned g = tok / 32 * 512 + i / 32 * 32 + tok % 32;
            int code = (emb[16 * g + i % 32 / 2] >> (4 * (i & 1))) & 15;
            f->input[VD2_H + i] = (code - 8) * oxn_h2f(scale[g]);
        }
        vdraft_hvx_bar_sync(tid, nw, &phase);
        vd2_mv(f, tid, nw, &phase, p, 512, 2560, f->input, f->h);
        for (unsigned l = 0; l < 2; l++) {
            const uint8_t *layer = p + VD2_PROJ + l * VD2_LAYER;
            vdraft_hvx_bar_sync(tid, nw, &phase);
            if (!tid)
                vd2_norm(f->h, norm + 1024 * l, f->norm);
            vdraft_hvx_bar_sync(tid, nw, &phase);
            vd2_mv(f, tid, nw, &phase, layer, 768, 512, f->norm, f->qkv);
            vdraft_hvx_bar_sync(tid, nw, &phase);
            vd2_attention(f, ring, l, tid, nw, &phase);
            vdraft_hvx_bar_sync(tid, nw, &phase);
            vd2_mv(f, tid, nw, &phase, layer + VD2_QKV, 512, 512, f->attn, f->tmp);
            vdraft_hvx_bar_sync(tid, nw, &phase);
            for (unsigned i = tid; i < 512; i += nw)
                f->h[i] += f->tmp[i];
            vdraft_hvx_bar_sync(tid, nw, &phase);
            if (!tid)
                vd2_norm(f->h, norm + 1024 * l + 512, f->norm);
            vdraft_hvx_bar_sync(tid, nw, &phase);
            vd2_mv(f, tid, nw, &phase, layer + VD2_QKV + VD2_O, 1024, 512, f->norm, f->tmp);
            vdraft_hvx_bar_sync(tid, nw, &phase);
            for (unsigned i = tid; i < 1024; i += nw) {
                float a = f->tmp[i];
                f->tmp[i] = a > 0 ? a * a : 0;
            }
            vdraft_hvx_bar_sync(tid, nw, &phase);
            vd2_mv(f, tid, nw, &phase, layer + VD2_QKV + VD2_O + VD2_UP, 512, 1024, f->tmp, f->norm);
            vdraft_hvx_bar_sync(tid, nw, &phase);
            for (unsigned i = tid; i < 512; i += nw)
                f->h[i] += f->norm[i];
        }
        vdraft_hvx_bar_sync(tid, nw, &phase);
        if (!tid)
            vd2_norm(f->h, norm + 2048, f->norm);
        vdraft_hvx_bar_sync(tid, nw, &phase);
        vd2_mv(f, tid, nw, &phase, emb, VD2_V, 512, f->norm, f->head);
        /* The head projection has written this worker's contiguous tiles.
         * Strict greater-than in increasing tile order keeps the first tie. */
        unsigned begin = VD2_V / 32 * tid / nw * 32;
        unsigned end = VD2_V / 32 * (tid + 1) / nw * 32;
        HVX_Vector values = hvx_vmem(f->head + begin);
        HVX_Vector bases = Q6_V_vsplat_R(begin);
        for (unsigned i = begin + 32; i < end; i += 32) {
            HVX_Vector next = hvx_vmem(f->head + i);
            HVX_VectorPred better = Q6_Q_vcmp_gt_VsfVsf(next, values);
            values = Q6_V_vmux_QVV(better, next, values);
            bases = Q6_V_vmux_QVV(better, Q6_V_vsplat_R(i), bases);
        }
        hvx_vmem(f->lanes[tid].bases) = bases;
        unsigned best = f->lanes[tid].bases[0];
        for (unsigned j = 1; j < 32; j++) {
            unsigned i = f->lanes[tid].bases[j] + j;
            if (f->head[i] > f->head[best] || (f->head[i] == f->head[best] && i < best))
                best = i;
        }
        f->lanes[tid].winner = best;
        vdraft_hvx_bar_sync(tid, nw, &phase);
        if (!tid) {
            tok = f->lanes[0].winner;
            for (unsigned w = 1; w < nw; w++) {
                unsigned candidate = f->lanes[w].winner;
                if (f->head[candidate] > f->head[tok])
                    tok = candidate;
            }
            f->tokens[s] = tok;
            f->logits[s] = f->head[tok];
            f->pos++;
        }
        vdraft_hvx_bar_sync(tid, nw, &phase);
    }
}

__attribute__((noinline)) int oxn_vdraft_v2(uint8_t *p, dma_queue *dq, struct oxn_hvx_pool *pool,
                                            const uint8_t *src, const uint32_t *a, uint32_t crc,
                                            uint32_t *v) {
    struct vd2_frame *f = (void *)(p + VD2_SCRATCH);
    uint32_t *tail = (uint32_t *)(p + VD2_MIN - 4);
    unsigned op = a[OXN_VDRAFT_SUB];
    if (op != OXN_VDRAFT_LOAD &&
        (f->magic != VD2_ABI_VER || f->crc != crc || *tail != ~crc || f->floor > f->pos))
        return OXN_E_VDRAFT_KERNEL;
    if (op == OXN_VDRAFT_LOAD || op == OXN_VDRAFT_STEP) {
        unsigned size = a[OXN_VDRAFT_BYTES];
        void *dst = op == OXN_VDRAFT_LOAD ? (void *)p : (void *)f->target;
        if (!dma_queue_push(dq, dma_make_data(dst, src), size, size, size, 1))
            return OXN_E_VDRAFT_KERNEL;
        dma_queue_pop(dq);
    }
    v[0] = crc;
    if (op == OXN_VDRAFT_LOAD) {
        crc = oxn_vdraft_fnv1a32(p, VD2_PAYLOAD);
        if (crc != a[OXN_VDRAFT_EXPECTED_CRC] || !vd2_valid(p))
            return OXN_E_VDRAFT_ARGS;
        f->magic = VD2_ABI_VER;
        f->crc = crc;
        *tail = ~crc;
        f->floor = f->pos = 0;
        v[0] = crc;
        v[1] = VD2_PAYLOAD;
        v[2] = VD2_MIN;
    } else if (op == OXN_VDRAFT_RESET_KV) {
        f->pos = f->floor = 0;
    } else if (op == OXN_VDRAFT_REWIND_KV) {
        unsigned next = a[OXN_VDRAFT_NEW_POS];
        if (next > f->pos || next < f->floor)
            return OXN_E_VDRAFT_ARGS;
        vd2_slot *ring = (void *)(p + VD2_KV_OFF);
        while (f->pos > next && f->pos > 512) {
            unsigned i = --f->pos;
            memcpy(ring[i % 512], f->saved[i % 4], sizeof(vd2_slot));
        }
        f->pos = next;
    } else if (op == OXN_VDRAFT_CRC) {
        if (oxn_vdraft_fnv1a32(p, VD2_PAYLOAD) != crc)
            return OXN_E_VDRAFT_KERNEL;
        v[1] = crc;
        v[2] = 1;
    } else {
        f->steps = a[OXN_VDRAFT_STEPS];
        f->seed = a[OXN_VDRAFT_SEED_TOK];
        if (f->pos > UINT32_MAX - f->steps)
            return OXN_E_VDRAFT_ARGS;
        unsigned nw = oxn_hvx_pool_enter(pool);
        if (!nw)
            return OXN_E_VDRAFT_KERNEL;
        vdraft_bar_reset(nw);
        oxn_hvx_pool_submit(pool, vd2_worker, p);
        oxn_hvx_pool_wait(pool);
        oxn_hvx_pool_leave(pool);
        for (unsigned i = 0; i < f->steps; i++) {
            v[i] = f->tokens[i];
            memcpy(v + 4 + i, f->logits + i, 4);
        }
        v[10] = crc;
    }
    v[8] = f->pos;
    v[11] = OXN_VDRAFT_MAGIC;
    return 0;
}
