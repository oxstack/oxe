/* SPDX-License-Identifier: MIT
 * Included by oxn_vtcm_draft.c to share pool, DMA, RoPE and scalar math.
 * One pool worker owns the entire ring. No HVX in the command driver. */
#include "../common/oxn_vtcm_draft_v2_check.h"
#include "../common/oxn_tiles.h"

struct vd2_frame {
    _Alignas(128) uint16_t target[VD2_H];
    uint32_t crc, pos, floor, magic, seed, steps, tokens[4];
    float logits[4];
    uint16_t saved[4][2][2][128];
    float input[2560], h[512], norm[512], qkv[768], tmp[1024], attn[512];
    float scores[512], head[12800], cs[32], sn[32];
    _Alignas(128) int8_t quant[2560], even[128], odd[128];
    _Alignas(128) int32_t partial[32];
};
_Static_assert(sizeof(struct vd2_frame) + 4 <= 524288, "VD2 scratch overflow");
typedef uint16_t vd2_slot[2][2][128];

static void vd2_norm(const float *x, const float *w, float *y) {
    float ss = 0;
    for (unsigned i = 0; i < 512; i++)
        ss += x[i] * x[i];
    float inv = vdraft_scalar_rsqrt(ss / 512 + VD_RMS_EPS);
    for (unsigned i = 0; i < 512; i++)
        y[i] = x[i] * inv * w[i];
}

/* Each vector holds eight rows of sixteen nibble pairs. Reduce the four
 * vrmpy lanes per row, subtract the unsigned bias before scaling. */
static __attribute__((noinline)) void vd2_mv(struct vd2_frame *f, const uint8_t *p, unsigned rows,
                                             unsigned cols, const float *x, float *y) {
    float peak = 0;
    for (unsigned i = 0; i < cols; i++) {
        float a = __builtin_fabsf(x[i]);
        if (a > peak)
            peak = a;
    }
    float xs = peak > 0 ? peak / 127.f : 1.f;
    for (unsigned i = 0; i < cols; i++) {
        float q = x[i] / xs;
        f->quant[i] = q >= 127    ? 127
                      : q <= -127 ? -127
                                  : (q >= -127 && q <= 127 ? (int)(q + (q < 0 ? -0.5f : 0.5f)) : 0);
    }
    const uint16_t *sc = (const uint16_t *)(p + rows * cols / 2);
    for (unsigned i = 0; i < rows; i++)
        y[i] = 0;
    for (unsigned k = 0; k < cols; k += 32) {
        int bias = 0;
        for (unsigned i = 0; i < 32; i++)
            bias += 8 * f->quant[k + i];
        for (unsigned i = 0; i < 128; i++) {
            f->even[i] = f->quant[k + (i % 16) * 2];
            f->odd[i] = f->quant[k + (i % 16) * 2 + 1];
        }
        HVX_Vector a = *(HVX_Vector *)f->even, b = *(HVX_Vector *)f->odd;
        for (unsigned r = 0; r < rows; r += 8) {
            unsigned g = (r / 32 * cols + k) + r % 32;
            HVX_Vector u = *(const HVX_Vector *)(p + 16 * g);
            HVX_Vector lo = Q6_V_vand_VV(u, Q6_V_vsplat_R(0x0f0f0f0f));
            HVX_Vector hi = Q6_Vub_vlsr_VubR(u, 4);
            *(HVX_Vector *)f->partial = Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(lo, a), hi, b);
            for (unsigned i = 0; i < 8; i++) {
                const int32_t *d = f->partial + 4 * i;
                y[r + i] += (d[0] + d[1] + d[2] + d[3] - bias) * (xs * oxn_h2f(sc[g + i]));
            }
        }
    }
}

static void vd2_attention(struct vd2_frame *f, vd2_slot *ring, unsigned l) {
    unsigned pos = f->pos & 511, n = f->pos >= 511 ? 512 : f->pos + 1;
    for (unsigned h = 0; h < 10; h++) {
        float *q = f->qkv + 64 * h;
        for (unsigned j = 0; j < 32; j++) {
            float a = q[2 * j], b = q[2 * j + 1];
            q[2 * j] = a * f->cs[j] - b * f->sn[j];
            q[2 * j + 1] = a * f->sn[j] + b * f->cs[j];
        }
    }
    for (unsigned i = 0; i < 128; i++) {
        ring[pos][l][0][i] = oxn_f2h(f->qkv[512 + i]);
        ring[pos][l][1][i] = oxn_f2h(f->qkv[640 + i]);
    }
    for (unsigned h = 0; h < 8; h++) {
        unsigned base = h / 4 * 64;
        float max = VD_NEGINF;
        for (unsigned t = 0; t < n; t++) {
            float dot = 0;
            for (unsigned i = 0; i < 64; i++)
                dot += f->qkv[64 * h + i] * oxn_h2f(ring[t][l][0][base + i]);
            f->scores[t] = dot * VD_ATTN_SCALE;
            if (f->scores[t] > max)
                max = f->scores[t];
        }
        float sum = 0;
        for (unsigned t = 0; t < n; t++) {
            float z = (f->scores[t] - max) * VD_LOG2E;
            f->scores[t] = z <= 0 ? vdraft_scalar_exp2_neg(z) : 0;
            sum += f->scores[t];
        }
        float inv = vdraft_scalar_rcp_pos(sum);
        for (unsigned i = 0; i < 64; i++) {
            float v = 0;
            for (unsigned t = 0; t < n; t++)
                v += f->scores[t] * inv * oxn_h2f(ring[t][l][1][base + i]);
            f->attn[64 * h + i] = v;
        }
    }
}

static __attribute__((noinline)) void vd2_worker(void *arg, uint32_t tid, uint32_t nw) {
    (void)nw;
    if (tid)
        return;
    uint8_t *p = arg;
    struct vd2_frame *f = (void *)(p + VD2_SCRATCH);
    vd2_slot *ring = (void *)(p + VD2_KV_OFF);
    const float *norm = (const float *)(p + VD2_PACKED);
    const uint8_t *emb = p + VD2_EMBED;
    const uint16_t *scale = (const uint16_t *)(emb + VD2_W(VD2_V, VD2_D));
    for (unsigned i = 0; i < VD2_H; i++)
        f->input[i] = oxn_h2f(f->target[i]);
    unsigned tok = f->seed;
    for (unsigned s = 0; s < f->steps; s++, f->pos++) {
        if (f->pos >= 512) {
            memcpy(f->saved[f->pos % 4], ring[f->pos % 512], sizeof(vd2_slot));
            if (f->pos >= 516)
                f->floor = f->pos - 3;
        }
        vdraft_rope_row(f->pos, f->cs, f->sn);
        for (unsigned i = 0; i < 512; i++) {
            unsigned g = tok / 32 * 512 + i / 32 * 32 + tok % 32;
            int code = (emb[16 * g + i % 32 / 2] >> (4 * (i & 1))) & 15;
            f->input[VD2_H + i] = (code - 8) * oxn_h2f(scale[g]);
        }
        vd2_mv(f, p, 512, 2560, f->input, f->h);
        for (unsigned l = 0; l < 2; l++) {
            const uint8_t *layer = p + VD2_PROJ + l * VD2_LAYER;
            vd2_norm(f->h, norm + 1024 * l, f->norm);
            vd2_mv(f, layer, 768, 512, f->norm, f->qkv);
            vd2_attention(f, ring, l);
            vd2_mv(f, layer + VD2_QKV, 512, 512, f->attn, f->tmp);
            for (unsigned i = 0; i < 512; i++)
                f->h[i] += f->tmp[i];
            vd2_norm(f->h, norm + 1024 * l + 512, f->norm);
            vd2_mv(f, layer + VD2_QKV + VD2_O, 1024, 512, f->norm, f->tmp);
            for (unsigned i = 0; i < 1024; i++) {
                float a = f->tmp[i];
                f->tmp[i] = a > 0 ? a * a : 0;
            }
            vd2_mv(f, layer + VD2_QKV + VD2_O + VD2_UP, 512, 1024, f->tmp, f->norm);
            for (unsigned i = 0; i < 512; i++)
                f->h[i] += f->norm[i];
        }
        vd2_norm(f->h, norm + 2048, f->norm);
        vd2_mv(f, emb, VD2_V, 512, f->norm, f->head);
        tok = 0;
        for (unsigned i = 1; i < VD2_V; i++)
            if (f->head[i] > f->head[tok])
                tok = i;
        f->tokens[s] = tok;
        f->logits[s] = f->head[tok];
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
        if (!oxn_hvx_pool_enter(pool))
            return OXN_E_VDRAFT_KERNEL;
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
