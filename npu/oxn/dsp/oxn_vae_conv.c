/* SPDX-License-Identifier: MIT
 * Fixed-shape roof probe. All-one unsigned inputs and signed weights,
 * zero padding. Optional DDR mode streams packed input and both result bytes.
 * Three VTCM planes hold center and +/-1 views, each 18 x 1024 x 128.
 */
#include "dma-queue.h"
#include "hvx-base.h"
#include "oxn_hvx_pool.h"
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

struct readout {
    const HVX_Vector *src, *scale, *bias;
    HVX_Vector *dst;
    unsigned tiles, groups;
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
                s->dst[off] = Q6_V_lo_W(rows);
                s->dst[off + s->groups/2] = Q6_V_hi_W(rows);
            }
        }
    }
}

// Four or eight output rows, two halos. Host packs zero as 128 and supplies
// three signed readout tables per output tile with -128*sum(w) correction.
int oxn_vae_band(uint8_t *base, struct oxn_hvx_pool *pool, dma_queue *dq, uint8_t *input, uint8_t *weights,
                 uint8_t *output, unsigned width, unsigned shape) {
    unsigned half = (shape >> 23) & 1, kind = (shape >> 16) & 127, count = 1 + (shape >> 24), k = shape & 65535;
    unsigned n = kind == 1 || kind == 2 ? k / 2 : k;
    unsigned phases = kind == 3 ? 4 : 1, taps = kind == 3 ? 4 : kind == 2 ? 1 : 9;
    unsigned out_pitch = width * n;
    unsigned pitch = width * k, rows = pitch > 131072 || kind == 3 ? 4 : 8;
    unsigned plane = (rows + 2) * pitch, groups = n / 32;
    _Static_assert(3 * 6 * 262144 + 9 * 512 * 512 + 16 * 768 + 3 * 262144 <= (8u << 20),
                   "wide VAE band overflow");
    _Static_assert(3 * 6 * 131072 + 16 * 512 * 512 + 64 * 768 + 3 * 131072 <= (8u << 20),
                   "folded VAE band overflow");
    unsigned wb = phases * taps * k * n, bytes = wb + phases * groups * 768;
    uint8_t *w = base + 3 * plane, *bias = w + wb, *result;
    // Align the readout row even for four bias tiles.
    result = bias + ((phases * groups * 768 + 2047) & ~2047u);
    for (unsigned off = 0; off < bytes;) {
        unsigned chunk = bytes - off > (2u << 20) ? (2u << 20) : bytes - off;
        if (!dma_queue_push(dq, dma_make_data(w + off, weights + off), chunk, chunk, chunk, 1))
            return -1;
        dma_queue_pop(dq);
        off += chunk;
    }
    // Keep the filter resident across the entire mapped batch.
    unsigned skip = kind == 2 ? pitch : 0, load = plane - 2 * skip;
    // Alternate center planes. Both shifted planes are rebuilt in place.
    unsigned meta = half * phases * n * 8, wire = (3 - half) * out_pitch;
    if ((unsigned)(result - base) + (3 + 2*half)*out_pitch + meta > (8u << 20))
        return -1;
    uint8_t *converted = result + 3 * out_pitch;
    uint8_t *params = converted + half * 2 * out_pitch;
    uint8_t *extra = params + ((meta + 2047u) & ~2047u);
    int overlap = (unsigned)(extra - base) + plane <= (8u << 20);
    for (unsigned band = 0; band < count; ++band) {
        uint8_t *center = overlap && (band & 1) ? extra : base;
        if (!overlap || !band) {
            if (!dma_queue_push(dq, dma_make_data(center + skip, input + skip), load, load, load, 1))
                return -1;
            dma_queue_pop(dq);
        }
        if (half) {
            if (!dma_queue_push(dq, dma_make_data(params, input + plane), meta, meta, meta, 1))
                return -1;
            dma_queue_pop(dq);
            asm volatile("syncht" ::: "memory");
        }
        if (kind == 2) {
            // A completed descriptor can bypass the hardware wait in dma_queue_pop.
            asm volatile("syncht" ::: "memory");
        } else {
            struct stripe s = {center, width, k, rows + 2, 0x80808080u, base};
            if (!oxn_hvx_pool_enter(pool))
                return -1;
            oxn_hvx_pool_submit(pool, vae_shift_worker, &s);
            oxn_hvx_pool_wait(pool);
            oxn_hvx_pool_leave(pool);
        }
        int prefetch = overlap && band + 1 < count;
        uint8_t *next = center == base ? extra : base;
        if (prefetch && !dma_queue_push(dq, dma_make_data(next + skip, input + plane + meta + skip),
                                        load, load, load, 1))
            return -1;
        for (unsigned i = 0; i < rows * phases; ++i) {
            unsigned y = i / phases, phase = i % phases;
            for (unsigned x = 0; x < width / 64; ++x) {
                for (unsigned c = 0; c < groups; ++c) {
                    uint8_t *out = result + (x * groups + c) * 6144, *b = bias + (phase * groups + c) * 768;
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
            if (half) {
                HVX_Vector *sc = (HVX_Vector *)params + phase * groups;
                struct readout job = {(HVX_Vector *)result, sc, sc + phases * groups,
                                      (HVX_Vector *)converted, width / 64 * groups / 2, groups};
                if (!oxn_hvx_pool_enter(pool))
                    return -1;
                oxn_hvx_pool_submit(pool, vae_readout_worker, &job);
                oxn_hvx_pool_wait(pool);
                oxn_hvx_pool_leave(pool);
                asm volatile("syncht" ::: "memory");
            }
            if (!dma_queue_push(dq, dma_make_data(output + i * wire, half ? converted : result),
                                wire, wire, wire, 1))
                return -1;
            dma_queue_pop(dq);
        }
        input += plane + meta;
        output += rows * phases * wire;
    }
    return 0;
}
