/* SPDX-License-Identifier: MIT
 * Fixed-shape roof probe. All-one unsigned inputs and signed weights,
 * zero padding. Optional DDR mode streams packed input and both result bytes.
 * Three VTCM planes hold center and +/-1 views, each 18 x 1024 x 128.
 */
#include "dma-queue.h"
#include "hvx-base.h"
#include "oxn_hvx_pool.h"
#include "oxn_proto.h"
#include <HAP_perf.h>

enum { ROW = 1024 * 128, PLANE = 18 * ROW, TILE = 64 * 128 };
struct stripe {
    uint8_t *base;
    unsigned width, channels, rows, zero;
    uint8_t *views;
};

static __attribute__((noinline)) void vae_shift_worker(void *arg, uint32_t tid, uint32_t nw) {
    const struct stripe *s = arg;
    HVX_Vector *a = (HVX_Vector *)s->base;
    HVX_Vector *views = (HVX_Vector *)s->views;
    unsigned tiles = s->width / 64, groups = s->channels / 32;
    const unsigned pitch = tiles * groups * 16, stride = s->rows * pitch;
    const unsigned jump = groups * 16 - 15;
    for (unsigned row = tid; row < s->rows; row += nw) {

        HVX_Vector zero = Q6_V_vsplat_R(s->zero);
        for (unsigned x = 0; x < tiles; ++x) {
            for (unsigned k = 0; k < groups; ++k) {
                unsigned p = row * pitch + x * groups * 16 + k * 16;
                HVX_Vector prev = x ? a[p - jump] : zero;
                for (unsigned i = p; i < p + 16; ++i) {
                    HVX_Vector cur = a[i];
                    HVX_Vector next = i != p + 15 ? a[i + 1] : x + 1 != tiles ? a[i + jump] : zero;
                    views[stride + i] = Q6_V_vor_VV(Q6_Vw_vasl_VwR(cur, 8), Q6_Vuw_vlsr_VuwR(prev, 24));
                    views[2 * stride + i] = Q6_V_vor_VV(Q6_Vuw_vlsr_VuwR(cur, 8), Q6_Vw_vasl_VwR(next, 24));
                    prev = cur;
                }
            }
        }
    }
}

void oxn_vae_conv(uint8_t *base, struct oxn_hvx_pool *pool, uint32_t *v, dma_queue *dq, uint8_t *io) {
    uint8_t *w = base + 3 * PLANE, *result = w + 9 * 128 * 128;
    _Static_assert(3 * PLANE + 9 * 128 * 128 + 2 * ROW + 512 <= (8u << 20), "VTCM overflow");
    uint32_t *bias = (uint32_t *)(result + 2 * ROW);
    memset(base, 1, PLANE);
    memset(w, 1, 9 * 128 * 128);
    memset(bias, 0, 512);
    for (unsigned i = 0; i < 32; ++i) {
        bias[i] = 0x6000;      // fp16 512
        bias[i + 64] = 0x4000; // fp16 2
    }
    asm volatile("syncht" ::: "memory");
    v[1] = oxn_hvx_pool_enter(pool);
    if (!v[1])
        return;
    uint64_t start = HAP_perf_get_qtimer_count(), shifts = 0;
    unsigned errors = 0;
    for (unsigned band = 0; band < 64; ++band) {
        if (io) {
            unsigned skip = !band, count = (18 - skip - (band == 63)) * ROW;
            uint8_t *src = io + (band * 16 + skip - 1) * ROW;
            if (!dma_queue_push(dq, dma_make_data(base + skip * ROW, src), count, count, count, 1))
                goto failed;
            dma_queue_pop(dq);
        }
        struct stripe s = {base, 1024, 128, 18, 0, base};
        uint64_t t = HAP_perf_get_qtimer_count();
        oxn_hvx_pool_submit(pool, vae_shift_worker, &s);
        oxn_hvx_pool_wait(pool);
        shifts += HAP_perf_get_qtimer_count() - t;
        for (unsigned y = 0; y < 16; ++y) {
            for (unsigned x = 0; x < 16; ++x) {
                for (unsigned c = 0; c < 4; ++c) {
                    uint8_t *out = result + (4 * x + c) * 4096;
                    asm volatile("mxclracc" ::: "memory");
                    for (unsigned tap = 0; tap < 9; ++tap) {
                        unsigned row = y + tap / 3;
                        if ((!band && !row) || (band == 63 && row == 17))
                            continue;
                        unsigned plane = tap % 3 == 0 ? 1 : tap % 3 == 2 ? 2 : 0;
                        uint8_t *a = base + plane * PLANE + row * ROW + x * TILE;
                        asm volatile(
                            "{ activation.ub = mxmem(%0, %2):deep\n weight.b = mxmem(%1, %3) }" ::"r"(a),
                            "r"(w + (c * 9 + tap) * 4096), "r"(8191), "r"(4095)
                            : "memory");
                    }
                    // Two bytes are exact for the fixture's maximum dot of 1152.
                    asm volatile("bias = mxmem2(%0)\n mxmem(%2, %4):after:retain.ub = acc\n"
                                 "bias = mxmem2(%1)\n mxmem(%3, %4):after.ub = acc" ::"r"(bias),
                                 "r"(bias + 64), "r"(out), "r"(out + 2048), "r"(0)
                                 : "memory");
                }
                if (!x || x == 15) {
                    asm volatile("syncht" ::: "memory");
                    uint8_t *out = result + (4 * x + 3) * 4096;
                    unsigned rows = ((!band && !y) || (band == 63 && y == 15)) ? 2 : 3;
                    for (unsigned m = 0; m < 64; ++m) {
                        unsigned i = (m / 4) * 128 + m % 4;
                        unsigned cols = (!x && !m) || (x == 15 && m == 63) ? 2 : 3;
                        errors += (out[i] + 256u * out[2048 + i] != rows * cols * 128);
                    }
                }
            }
            if (io) {
                uint8_t *dst = io + (128u << 20) + (band * 16 + y) * 2 * ROW;
                asm volatile("syncht" ::: "memory");
                if (!dma_queue_push(dq, dma_make_data(dst, result), 2 * ROW, 2 * ROW, 2 * ROW, 1))
                    goto failed;
                dma_queue_pop(dq);
            }
        }
    }
    asm volatile("syncht" ::: "memory");
    v[0] = HAP_perf_qtimer_count_to_us(HAP_perf_get_qtimer_count() - start);
    v[2] = HAP_perf_qtimer_count_to_us(shifts);
    v[3] = errors;
    oxn_hvx_pool_leave(pool);
    return;
failed:
    v[0] = 0;
    oxn_hvx_pool_leave(pool);
}

#include "oxn_unpack24.h"

#include "oxn_moe_hvx.h"

// The two shifted views are scratch until the packed center is ready.
struct resblock {
    HVX_Vector *raw, *packed, *params;
    unsigned pitch, k, padding, inv, wide;
    unsigned peak[OXN_POOL_MAX_WORKERS];
};

// Channel pairs are stored even lanes first, then odd lanes.
static inline HVX_Vector affine32(HVX_Vector v, const HVX_Vector *a, const HVX_Vector *b) {
    HVX_VectorPair x = Q6_Wqf32_vmpy_VhfVhf(v, Q6_Vh_vsplat_R(0x3c00));
    HVX_Vector lo = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(x)), a[0]);
    HVX_Vector hi = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(x)), a[1]);
    return Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vadd_Vqf32Vsf(hi, b[1]),
                                                Q6_Vqf32_vadd_Vqf32Vsf(lo, b[0])));
}

static __attribute__((noinline)) void vae_norm_worker(void *arg, uint32_t tid, uint32_t nw) {
    struct resblock *s = arg;
    unsigned stride = s->pitch / 64, groups = s->k / 64;
    const HVX_Vector *a = s->params + s->k / 16, *b = a + groups * (1 + s->wide);
    HVX_Vector peak = Q6_V_vzero();
    for (unsigned row = tid; row < 10; row += nw) {
        int pad = (!row && (s->padding & 1)) || (row == 9 && (s->padding & 2));
        for (unsigned j = 0; j < stride; j += 2) {
            HVX_Vector *p = s->raw + row * stride + j;
            if (pad) {
                p[0] = p[1] = Q6_V_vzero();
                continue;
            }
            unsigned c = j % groups;
            HVX_Vector x = s->wide ? affine32(p[0], a + 2*c, b + 2*c) : Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(p[0], a[c]), b[c]));
            HVX_Vector y = s->wide ? affine32(p[1], a + 2*c+2, b + 2*c+2) : Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(p[1], a[c+1]), b[c+1]));
            HVX_VectorPair sig = oxn_moe_sigmoid_hf_pair(x, y);
            p[0] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(x, Q6_V_lo_W(sig)));
            p[1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(y, Q6_V_hi_W(sig)));
            HVX_Vector mag = Q6_Vh_vsplat_R(0x7fff);
            peak = Q6_Vh_vmax_VhVh(peak, Q6_Vh_vmax_VhVh(Q6_V_vand_VV(p[0], mag), Q6_V_vand_VV(p[1], mag)));
        }
    }
    for (unsigned i = 64; i >= 2; i >>= 1)
        peak = Q6_Vh_vmax_VhVh(peak, Q6_V_vror_VR(peak, i));
    s->peak[tid] = Q6_R_vextract_VR(peak, 0) & 65535;
}

static __attribute__((noinline)) void vae_pack_worker(void *arg, uint32_t tid, uint32_t nw) {
    const struct resblock *s = arg;
    // Round before applying the unsigned zero point. Adding a large half
    // offset in qfloat first biases zero and small negatives by one code.
    HVX_Vector inv = Q6_Vh_vsplat_R(s->inv), offset = Q6_Vh_vsplat_R(128);
    unsigned groups = s->k / 64;
    for (unsigned t = tid; t < 10 * s->pitch / 4096; t += nw) {
        unsigned c = t % groups, tile = t / groups;
        const HVX_Vector *p = s->raw + tile * 64 * groups + c;
        HVX_Vector *dst = s->packed + t * 32;
        for (unsigned j = 0; j < 16; ++j, p += 4 * groups) {
            HVX_Vector v[4];
            for (unsigned r = 0; r < 4; ++r) {
                HVX_Vector x = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(p[r*groups], inv));
                HVX_Vector sign = Q6_Vh_vasr_VhR(x, 15);
                HVX_Vector exponent = Q6_Vuh_vlsr_VuhR(Q6_V_vand_VV(x, Q6_Vh_vsplat_R(0x7c00)), 10);
                HVX_Vector mant = Q6_V_vor_VV(Q6_V_vand_VV(x, Q6_Vh_vsplat_R(1023)), Q6_Vh_vsplat_R(1024));
                // Retain one fractional bit, then round magnitude and restore sign.
                HVX_Vector shift = Q6_Vh_vsub_VhVh(Q6_Vh_vsplat_R(24), exponent);
                HVX_Vector twice = Q6_Vh_vlsr_VhVh(mant, Q6_Vh_vmin_VhVh(shift, Q6_Vh_vsplat_R(15)));
                HVX_Vector q = Q6_Vh_vavg_VhVh_rnd(twice, Q6_V_vzero());
                q = Q6_Vh_vmin_VhVh(q, Q6_Vh_vsplat_R(127));
                v[r] = Q6_V_vxor_VV(Q6_Vh_vsub_VhVh(Q6_V_vxor_VV(q, sign), sign), offset);
            }
            HVX_Vector lo = Q6_Vb_vshuffe_VbVb(v[1], v[0]);
            HVX_Vector hi = Q6_Vb_vshuffe_VbVb(v[3], v[2]);
            HVX_VectorPair pair = Q6_W_vshuff_VVR(hi, lo, -2);
            dst[j] = Q6_V_lo_W(pair);
            dst[j+16] = Q6_V_hi_W(pair);
        }
    }
}

struct readout {
    const HVX_Vector *src, *scale, *bias;
    HVX_Vector *dst;
    unsigned tiles, groups, residual, interleave;
};

// Each task converts two adjacent channel tiles into 64 complete NHWC
// channel lanes. The half conversion interleaves the two pixel rows.
static __attribute__((noinline)) void vae_readout_worker(void *arg, uint32_t tid, uint32_t nw) {
    const struct readout *s = arg;
    for (unsigned t = tid; t < s->tiles; t += nw) {
        unsigned c = 2 * t % s->groups, x = 2 * t / s->groups;
        for (unsigned m = 0; m < 16; ++m) {
            HVX_Vector pairs[2][2];
            for (unsigned g = 0; g < 2; ++g) {
                const HVX_Vector *p = s->src + (2 * t + g) * 48 + m;
                HVX_Vector d[4];
                hvx_w8a8_unpack_3pass_4rows(p[0], p[16], p[32], &d[0], &d[1], &d[2], &d[3]);
                for (unsigned i = 0; i < 4; ++i)
                    d[i] = Q6_Vqf32_vadd_Vqf32Vsf(
                        Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(d[i]), s->scale[c + g]), s->bias[c + g]);
                for (unsigned i = 0; i < 2; ++i)
                    pairs[g][i] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(d[2*i+1], d[2*i]));
            }
            for (unsigned i = 0; i < 2; ++i) {
                HVX_VectorPair rows = Q6_W_vdeal_VVR(pairs[1][i], pairs[0][i], -2);
                unsigned off = ((64*x + 4*m + 2*i) * s->groups + c) / 2;
                if (s->interleave)
                    off = (64*x + 4*m + 2*i) * s->groups + c/2;
                if (s->residual) {
                    HVX_Vector lo = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(Q6_V_lo_W(rows), s->dst[off]));
                    HVX_Vector hi = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(Q6_V_hi_W(rows), s->dst[off + s->groups/2]));
                    rows = Q6_W_vcombine_VV(hi, lo);
                }
                s->dst[off] = Q6_V_lo_W(rows);
                s->dst[off + (s->interleave ? s->groups : s->groups/2)] = Q6_V_hi_W(rows);
            }
        }
    }
}

struct moments {
    HVX_Vector *row, *dst;
    unsigned width, groups;
};

// The row is still live in VTCM. Emit FP32 channel sums followed by
// sums of squares, without reloading the intermediate from DDR.
static __attribute__((noinline)) void vae_stats_worker(void *arg, uint32_t tid, uint32_t nw) {
    const struct moments *s = arg;
    HVX_Vector one = Q6_Vh_vsplat_R(0x3c00);
    if (s->groups < nw) {
        // Give sums and squares separate tasks when there are fewer channel
        // groups than workers. Each task keeps the ascending pixel order.
        for (unsigned t = tid; t < 2 * s->groups; t += nw) {
            unsigned c = t % s->groups;
            int square = t >= s->groups;
            HVX_Vector a = Q6_V_vzero(), b = a;
            for (unsigned x = 0; x < s->width; ++x) {
                HVX_Vector v = Q6_Vh_vshuff_Vh(s->row[x*s->groups+c]);
                HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(v, square ? v : one);
                a = Q6_Vqf32_vadd_Vqf32Vqf32(a, Q6_V_lo_W(p));
                b = Q6_Vqf32_vadd_Vqf32Vqf32(b, Q6_V_hi_W(p));
            }
            s->dst[2*t] = Q6_Vsf_equals_Vqf32(a);
            s->dst[2*t+1] = Q6_Vsf_equals_Vqf32(b);
        }
        return;
    }
    for (unsigned c = tid; c < s->groups; c += nw) {
        HVX_Vector a = Q6_V_vzero(), b = a, aa = a, bb = a;
        for (unsigned x = 0; x < s->width; ++x) {
            HVX_Vector v = Q6_Vh_vshuff_Vh(s->row[x*s->groups+c]);
            HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(v, one);
            HVX_VectorPair sq = Q6_Wqf32_vmpy_VhfVhf(v, v);
            a = Q6_Vqf32_vadd_Vqf32Vqf32(a, Q6_V_lo_W(p));
            b = Q6_Vqf32_vadd_Vqf32Vqf32(b, Q6_V_hi_W(p));
            aa = Q6_Vqf32_vadd_Vqf32Vqf32(aa, Q6_V_lo_W(sq));
            bb = Q6_Vqf32_vadd_Vqf32Vqf32(bb, Q6_V_hi_W(sq));
        }
        s->dst[2*c] = Q6_Vsf_equals_Vqf32(a);
        s->dst[2*c+1] = Q6_Vsf_equals_Vqf32(b);
        s->dst[2*(c+s->groups)] = Q6_Vsf_equals_Vqf32(aa);
        s->dst[2*(c+s->groups)+1] = Q6_Vsf_equals_Vqf32(bb);
    }
}

// Four or eight output rows, two halos. Host packs zero as 128 and supplies
// three signed readout tables per output tile with -128*sum(w) correction.
int oxn_vae_band(uint8_t *base, struct oxn_hvx_pool *pool, dma_queue *dq, uint8_t *input, uint8_t *weights,
                 uint8_t *output, unsigned width, unsigned shape) {
    unsigned half = (shape >> 23) & 1, kind = (shape >> 16) & 127, count = 1 + (shape >> 24), k = shape & 65535;
    unsigned interleave = kind == 6, wide = kind >= 7, stats = wide ? 8*k : 0;
    if (interleave) kind = 3;
    if (wide) kind -= 3;
    unsigned n = kind == 1 || kind == 2 ? k / 2 : k;
    unsigned phases = kind == 3 ? 4 : 1, taps = kind == 3 ? 4 : kind == 2 ? 1 : 9;
    unsigned out_pitch = width * n;
    unsigned pitch = width * k, rows = pitch > 131072 || kind == 3 ? 4 : 8;
    unsigned plane = (rows + 2) * pitch, groups = n / 32;
    _Static_assert(3 * 6 * 262144 + 9 * 512 * 512 + 16 * 768 + 3 * 262144 <= OXN_VAE_VTCM_BYTES,
                   "wide VAE band overflow");
    _Static_assert(30 * 131072 + 9 * 512 * 512 + 16 * 768 + 3 * 131072 +
                   2 * (2 * 131072 + 8 * 512) + 5 * 2048 <= OXN_VAE_VTCM_BYTES,
                   "FP32 affine VAE band overflow");
    _Static_assert(4 * 6 * 131072 + 16 * 512 * 512 + 64 * 768 + 7 * 131072 +
                   32 * 512 <= OXN_VAE_VTCM_BYTES, "interleaved VAE band overflow");
    unsigned wb = phases * taps * k * n, bb = phases * groups * 768, bytes = wb + bb;
    unsigned skip = kind == 2 ? pitch : 0, load = plane - 2 * skip;
    int fused = kind >= 4, residual = kind == 5;
    unsigned meta = fused ? (12 + 4*wide) * k + 128 : half * phases * n * 8, wire = (3 - half) * out_pitch;
    unsigned transfer = wire * (1 + interleave) + stats;
    struct oxn_vae_vtcm v;
    if (!oxn_vae_vtcm_layout(&v, plane, wb, bb, half ? 3 * out_pitch : 0, transfer,
                             meta, interleave, fused))
        return -1;
    uint8_t *w = base + 3 * plane, *bias = w + wb, *result = base + v.result;
    uint8_t *params = base + v.params, *extra = base + v.extra;
    // Keep the filter resident across the entire mapped batch.
    for (unsigned off = 0; off < bytes;) {
        unsigned chunk = bytes - off > (2u << 20) ? (2u << 20) : bytes - off;
        if (!dma_queue_push(dq, dma_make_data(w + off, weights + off), chunk, chunk, chunk, 1))
            return -1;
        dma_queue_pop(dq);
        off += chunk;
    }
    int workers = half || kind != 2;
    unsigned nw = workers ? oxn_hvx_pool_enter(pool) : 0;
    if (workers && !nw)
        return -1;
    for (unsigned band = 0; band < count; ++band) {
        uint8_t *center = v.overlap && (band & 1) ? extra : base;
        unsigned span = fused ? 2 * plane : plane;
        if (fused) {
            if (!dma_queue_push(dq, dma_make_data(base + plane, input), span, span, span, 1))
                goto failed;
            dma_queue_pop(dq);
        } else if (!v.overlap || !band) {
            if (!dma_queue_push(dq, dma_make_data(center + skip, input + skip), load, load, load, 1))
                goto failed;
            dma_queue_pop(dq);
        }
        if (half) {
            if (!dma_queue_push(dq, dma_make_data(params, input + span), meta, meta, meta, 1))
                goto failed;
            dma_queue_pop(dq);
            asm volatile("syncht" ::: "memory");
        }
        if (fused) {
            struct resblock job = {(HVX_Vector *)(base + plane), (HVX_Vector *)base, (HVX_Vector *)params,
                                   pitch, k, params[meta-128], 0, wide, {0}};
            oxn_hvx_pool_submit(pool, vae_norm_worker, &job);
            oxn_hvx_pool_wait(pool);
            unsigned peak = 0x1c00; // floor 1/256 keeps the reciprocal finite
            for (unsigned t = 0; t < nw; ++t)
                if (job.peak[t] > peak) peak = job.peak[t];
            if (peak >= 0x7c00)
                goto failed;
            float step = oxn_h2f(peak) * (1.0f / 127.0f);
            union { float f; uint32_t u; } a = {step}, inv;
            inv.u = 0x7ef311c3u - a.u;
            for (unsigned t = 0; t < 3; ++t)
                inv.f *= 2.0f - step * inv.f;
            job.inv = oxn_f2h(inv.f);
            for (unsigned c = 0; c < k; ++c)
                ((float *)params)[c] *= step;
            oxn_hvx_pool_submit(pool, vae_pack_worker, &job);
            oxn_hvx_pool_wait(pool);
        }
        if (kind == 2) {
            // A completed descriptor can bypass the hardware wait in dma_queue_pop.
            asm volatile("syncht" ::: "memory");
        } else {
            struct stripe s = {center, width, k, rows + 2, 0x80808080u, base};
            oxn_hvx_pool_submit(pool, vae_shift_worker, &s);
            oxn_hvx_pool_wait(pool);
        }
        int prefetch = v.overlap && band + 1 < count;
        uint8_t *next = center == base ? extra : base;
        if (prefetch && !dma_queue_push(dq, dma_make_data(next + skip, input + plane + meta + skip),
                                        load, load, load, 1))
            goto failed;
        for (unsigned i = 0; i < rows * phases; ++i) {
            // Both horizontal phases write different pixels in one DMA row.
            unsigned out_row = i >> interleave;
            uint8_t *row = base + v.output + (v.pingpong && (out_row & 1) ? v.slot : 0);
            unsigned y = i / phases, phase = i % phases;
            for (unsigned x = 0; x < width / 64; ++x) {
                for (unsigned c = 0; c < groups; ++c) {
                    uint8_t *out = (half ? result : row) + (x * groups + c) * 6144, *b = bias + (phase * groups + c) * 768;
                    asm volatile("mxclracc" ::: "memory");
                    for (unsigned tap = 0; tap < taps; ++tap) {
                        unsigned dy = taps == 4 ? phase / 2 + tap / 2 : taps == 1 ? 1 : tap / 3;
                        unsigned dx = taps == 4 ? phase % 2 + tap % 2 : taps == 1 ? 1 : tap % 3;
                        unsigned view = dx == 0 ? 1 : dx == 2 ? 2 : 0;
                        uint8_t *a = (view ? base + view * plane : center) + (y + dy) * pitch + x * 64 * k;
                        asm volatile("{ activation.ub = mxmem(%0, %2):deep\n weight.b = mxmem(%1, %3) }" ::"r"(a),
                                     "r"(w + ((phase * groups + c) * taps + tap) * 32 * k), "r"(64 * k - 1), "r"(32 * k - 1)
                                     : "memory");
                    }
                    asm volatile("bias = mxmem2(%0)\n mxmem(%3, %6):after:retain.ub = acc\n"
                                 "bias = mxmem2(%1)\n mxmem(%4, %6):after:retain.ub = acc\n"
                                 "bias = mxmem2(%2)\n mxmem(%5, %6):after.ub = acc" ::"r"(b),
                                 "r"(b + 256), "r"(b + 512), "r"(out), "r"(out + 2048), "r"(out + 4096), "r"(0)
                                 : "memory");
                }
            }
            asm volatile("syncht" ::: "memory");
            if (!i && prefetch) {
                dma_queue_pop(dq);
                asm volatile("syncht" ::: "memory");
            }
            if (residual) {
                if (v.pingpong && i) {
                    dma_queue_pop(dq);
                    asm volatile("syncht" ::: "memory");
                }
                if (!dma_queue_push(dq, dma_make_data(row, input + span + meta + i * wire), wire, wire, wire, 1))
                    goto failed;
                dma_queue_pop(dq);
                asm volatile("syncht" ::: "memory");
            }
            if (half) {
                HVX_Vector *sc = (HVX_Vector *)params + phase * groups;
                struct readout job = {(HVX_Vector *)result, sc, sc + phases * groups,
                                      (HVX_Vector *)(row + (interleave && (i & 1) ? 2*n : 0)), width / 64 * groups / 2, groups, residual, interleave};
                oxn_hvx_pool_submit(pool, vae_readout_worker, &job);
                oxn_hvx_pool_wait(pool);
            }
            if (interleave && !(i & 1)) continue;
            if (stats) {
                struct moments m = {(HVX_Vector *)row, (HVX_Vector *)(row + wire), width, k/64};
                oxn_hvx_pool_submit(pool, vae_stats_worker, &m);
                oxn_hvx_pool_wait(pool);
            }
            // Prefetch retired during row zero. Drain the prior write before
            // reusing its slot, leaving one DMA in flight during compute.
            if (v.pingpong && out_row && !residual) {
                dma_queue_pop(dq);
                asm volatile("syncht" ::: "memory");
            }
            if (!dma_queue_push(dq, dma_make_data(output + out_row * transfer, row),
                                transfer, transfer, transfer, 1))
                goto failed;
            if (!v.pingpong || i + 1 == rows * phases) {
                dma_queue_pop(dq);
                asm volatile("syncht" ::: "memory");
            }
        }
        input += span + meta + residual * rows * wire;
        output += rows * phases * (wire + stats);
    }
    if (workers)
        oxn_hvx_pool_leave(pool);
    return 0;
failed:
    if (workers)
        oxn_hvx_pool_leave(pool);
    return -1;
}
