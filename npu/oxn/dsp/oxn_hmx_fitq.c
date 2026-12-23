/* SPDX-License-Identifier: MIT */
#include "oxn_hmx_fitq.h"
#include "oxn_fitq_decode.h"
#include "../common/oxn_fitq_panels.h"
#include "oxn_gemm.h"
#include "HAP_perf.h"

/* Carve the fixed VTCM prefix before selecting how many M64 panels fit.
 * Gather destinations must themselves be in VTCM, not worker stacks. */
struct fitq_prefix {
    struct fitq_bank banks[2];
    struct fitq_meta meta[3];
    uint32_t indices[4 * 5 * 32];
    uint32_t gather[OXN_POOL_MAX_WORKERS * 12 * 32];
    int32_t totals[2048];
    float scale[256];
    uint8_t sign[32];
    float unit;
} __attribute__((aligned(2048)));

_Static_assert(sizeof(struct fitq_prefix) + 64 * FITQ_ROW_BYTES <= FITQ_MIN_VTCM, "FITQ2 VTCM minimum");

/* Lane addresses, not a decoded weight table. The coarse stream is MSB-first
 * within each little-endian word, with an independent ring per 16x16 tile. */
static void addresses(uint32_t *ptr, unsigned code) {
    unsigned b = code == 5 ? 10 : (code == 3 || code == 7) ? 6 : 8;
    /* Only native FQ3.5 gathers fine words. */
    for (unsigned p = 0; p < 4; p++, ptr += 160)
        for (unsigned l = 0; l < 32; l++) {
            unsigned t = (l % 16) * 4 + p, end = (t + 1) * b, w = (end - 1) / 32, base = (l / 16) * code * 16;
            ptr[l] = code == 16 ? 128 * l + 4 * p : base + 4 * w;
            ptr[32 + l] = base + 4 * (w ? w - 1 : 2 * b - 1);
            ptr[64 + l] = 32 * (w + 1) - end;
            ptr[96 + l] = base + 8 * b + 4 * (t / 4);
            ptr[128 + l] = 2 * t % 8;
        }
}

static int push(dma_queue *dq, unsigned *pending, void *dst, const void *src, unsigned ds, unsigned ss,
                unsigned width, unsigned height) {
    if (!dma_queue_push(dq, dma_make_data(dst, (void *)src), ds, ss, width, height)) return 0;
    ++*pending;
    return 1;
}
static int fetch_weights(dma_queue *dq, unsigned *pending, struct fitq_bank *banks, const uint8_t *w,
                         unsigned code, unsigned i, unsigned col, unsigned cols, unsigned k, unsigned n) {
    uint8_t *dst = banks[i & 1].compressed;
    if (code == 16) return push(dq, pending, dst, w + col * k + i * 128, 128, k, 128, cols);
    const uint8_t *src = w + (i * 8 * n + col) * code;
    unsigned width = cols * code, stride = n * code;
    if (stride <= DMA_MAX_2D_STRIDE) return push(dq, pending, dst, src, width, stride, width, 8);
    /* The previous batch has drained. At most three activation/metadata
     * descriptors plus eight stripes occupy the 512-entry primary ring. */
    for (unsigned h = 0; h < 8; h++)
        if (!push(dq, pending, dst + h * width, src + h * stride, width, width, width, 1)) return 0;
    return 1;
}
static void drain(dma_queue *dq, unsigned *pending) {
    while (*pending) {
        dma_queue_pop(dq);
        --*pending;
    }
}

/* Prepacked three-pass bias from HVX. Keep raw HMX words in a separate
 * audited scalar symbol; upstream objdump does not yet name these opcodes. */
static __attribute__((noinline)) void oxn_hmx_fitq_dot(const struct fitq_bank *b, const uint8_t *a0,
                                                       uint8_t *o, unsigned rows, unsigned cols) {
    for (unsigned c = 0; c < cols / 32; c++) {
        const int32_t (*bias)[32] = b->bias[c];
        for (unsigned r = 0; r < rows; r += 64) {
            uint8_t *dst = o + (c * rows + r) * 32;
            asm volatile("mxclracc\n"
                         "{ activation.ub = mxmem(%0, %2):deep\n"
                         "  weight.b = mxmem(%1, %3) }\n"
                         "bias = mxmem2(%4)\n"
                         "mxmem(%7, %10):after:retain.ub = acc\n"
                         "bias = mxmem2(%5)\n"
                         "mxmem(%8, %10):after:retain.ub = acc\n"
                         "bias = mxmem2(%6)\n"
                         "mxmem(%9, %10):after.ub = acc\n" ::"r"(a0 + r * 128),
                         "r"(b->weights + c * 4096), "r"(8191), "r"(4095), "r"(bias[0]), "r"(bias[2]),
                         "r"(bias[4]), "r"(dst), "r"(dst + rows * cols), "r"(dst + 2 * rows * cols), "r"(0)
                         : "memory");
        }
    }
}

int oxn_fitq_run(uint8_t *v, uint32_t bytes, dma_queue *dq, struct oxn_hvx_pool *pool, const uint8_t *x,
                 const uint8_t *w, uint8_t *y, const uint32_t *a, uint32_t *stats,
                 const uint8_t *resident_scale, unsigned write_rows, uint8_t *history,
                 struct fitq_prefetch *next) {
    unsigned m = a[3], k = a[4], n = a[5], code = a[6], mode = a[7], pending = 0;
    unsigned elem = write_rows && (a[0] & 2) ? 2 : 4;
    unsigned fixed = sizeof(struct fitq_prefix);
    /* Per row: ping/pong 128-byte activations, two 3-pass 256-column
     * readouts, and a 256-column int32/FP32 accumulator. */
    unsigned limit = 2048;
    while (limit && (fixed + limit * FITQ_ROW_BYTES > bytes || limit / 2 >= m)) limit /= 2;
    if (limit < 64) return 1;
    unsigned panels = resident_scale ? m / 64 : 1;
    if (panels > 1 && ((mode != 1 && mode != 3) || elem != 4 || limit != m)) {
        return 1;
    }
    unsigned workers = oxn_hvx_pool_enter(pool);
    if (!workers) return 2;
    /* The first scale fence also retires any queued MoE metadata. */
    if (next) {
        pending = next->metadata_pending;
        next->metadata_pending = 0;
    }
    struct fitq_prefix *p = (void *)v;
    struct fitq_bank *banks = p->banks;
    struct fitq_meta *meta = p->meta;
    /* Populate a block-major activation panel during the first strip when it
     * fits in VTCM without shrinking row depth (repeating weight DMA). */
    unsigned blocks = k / 128;
    unsigned panel = limit * blocks;
    unsigned packed_bytes = (panel * 136 + 2047) & ~2047u;
    unsigned pin = !resident_scale && n > 256 &&
                   fixed + limit * (FITQ_ROW_BYTES - 256) + packed_bytes <= bytes;
    unsigned act_bytes = pin ? packed_bytes : limit * 256;
    uint8_t *act = v + fixed, *out = act + act_bytes;
    int32_t *cached_sums = (void *)(act + (pin ? panel * 128 : 0));
    float *cached_alpha = (void *)(act + (pin ? panel * 132 : 0));
    int32_t *acc = (void *)(out + 6 * limit * 256);
    struct fitq_job job = {.code = code,
                           .mode = mode,
                           .packed = resident_scale && (a[0] & 4) && (code == 3 || code == 5 || code == 7),
                           /* Fused jobs read sums/alpha directly from the resident
                            * panel. The unused metadata ring fits 64x256 halves. */
                           .half = elem == 2 ? (uint16_t *)meta : 0,
                           .fused = resident_scale ? (write_rows ? 2 : 1) : 0,
                           .indices = p->indices,
                           .gather = p->gather,
                           .scale = p->scale,
                           .sign = p->sign,
                           .acc = acc,
                           .totals = p->totals,
                           .out = out,
                           .repeats = 1,
                           .centre_delta2 = code == 3 && !(mode & 1) ? 0 : fitq_delta(code)};
    /* The caller reserves full-width scratch for the entire resident group.
     * Each HMX readout stays in its original M64 layout. */
    /* With replay enabled each M64 owns both complete projection histories.
     * Match replay_dot's existing (projection, block, column) indexing. */
    struct fitq_panels group = {&job, panels, 68 * k, 64 * n, history ? 3 * k * n : 0};
    stats[4] = 0;
    unsigned dma = 0, hmx = 0, store = 0;
    uint64_t start = HAP_perf_get_qtimer_count(), cycles = HAP_perf_get_pcycles();
    stats[5] = workers;
    stats[6] = fixed + limit * (FITQ_ROW_BYTES - 256) + act_bytes;
    if (!job.packed && (code == 3 || code == 5 || code == 7 || code == 16)) addresses(job.indices, code);
    unsigned pitch = resident_scale ? 64 : m;
    const uint8_t *sums = x + pitch * k, *alpha = sums + pitch * k / 32, *unit = (mode & 1) ? alpha + pitch * k / 32 : 0;
#define COPY(dst, src, len) push(dq, &pending, dst, src, len, len, len, 1)
    /* For a fused M64 panel, x already lives in VTCM. Gate/up use the
     * destination panel as their accumulator. Only down has a DDR write. */
    if (resident_scale) unit = resident_scale;
    for (unsigned row = 0; row < m; row += limit) {
        unsigned rows = m - row < limit ? m - row : limit;
        job.rows = rows / panels;
        for (unsigned col = 0; col < n; col += 256) {
            unsigned cols = job.cols = n - col < 256 ? n - col : 256;
            if (resident_scale && !write_rows) job.acc = (int32_t *)y + col * pitch;
            if (mode & 1) {
                if (!COPY(&p->unit, unit, 4) || !COPY(job.scale, unit + 4 + col * 4, cols * 4) ||
                    (job.fused != 1 && !COPY(job.sign, unit + 4 + n * 4 + col / 8, cols / 8)))
                    goto bad;
                drain(dq, &pending);
                job.unit = p->unit;
            }
            if ((!next || !next->ready) && !fetch_weights(dq, &pending, banks, w, code, 0, col, cols, k, n))
                goto bad;
            for (unsigned i = 0; i < blocks + 2; i++) {
                /* Weight/activation and HMX output banks alternate. Sums and
                 * alphas live one stage longer, through the HVX combine. */
                job.decode = i < blocks;
                /* Ordered T1p5 gate/up consume the raw HMX history in mid.
                 * Avoid materializing a QFloat projection that would be discarded. */
                job.combine = i >= 2 && !(history && code == 3 && mode == 1);
                struct fitq_meta *readout = meta + (i + 1) % 3;
                job.sums =
                    resident_scale && job.combine ? (const int32_t *)sums + (i - 2) * 64 : readout->sums;
                job.alpha =
                    resident_scale && job.combine ? (const float *)alpha + (i - 2) * 64 : readout->alpha;
                if (pin && job.combine) {
                    job.sums = cached_sums + (i - 2) * limit;
                    if (mode & 1) job.alpha = cached_alpha + (i - 2) * limit;
                }
                job.out = out + (i & 1) * 3 * rows * cols;
                /* Gate/up retain HMX's three byte planes directly. At
                 * iteration i the workers consume i-2 while HMX writes i-1. */
                if (history && job.combine) job.out = history + ((i - 2) * n + col) * 64 * 3;
                job.first = i == 2;
                job.last = i == blocks + 1;
                unsigned stamp = HAP_perf_get_pcycles();
                drain(dq, &pending);
                dma += (unsigned)HAP_perf_get_pcycles() - stamp;
                /* No decoder still reads bank zero. Overlap the next panel's
                 * first DMA with the final HMX tile and both combine jobs. */
                if (i == blocks && next) {
                    unsigned more = col + cols < n;
                    next->ready = more || next->stream;
                    if (next->ready) {
                        unsigned width = more ? n - col - cols : next->n;
                        if (!fetch_weights(dq, &pending, banks, more ? w : next->stream,
                                           more ? code : next->code, 0, more ? col + cols : 0,
                                           width < 256 ? width : 256, more ? k : next->k, more ? n : next->n))
                            goto bad;
                    }
                }
                if (i < blocks) {
                    unsigned offset = i * m + row;
                    struct fitq_bank *b = banks + (i & 1);
                    if (!resident_scale && (!pin || !col)) {
                        unsigned base = i * limit;
                        uint8_t *dst = act + (pin ? base : (i & 1) * limit) * 128;
                        int32_t *sd = pin ? cached_sums + base : meta[i % 3].sums;
                        float *ad = pin ? cached_alpha + base : meta[i % 3].alpha;
                        if (!COPY(dst, x + offset * 128, rows * 128) ||
                            !COPY(sd, sums + offset * 4, rows * 4) ||
                            ((mode & 1) && !COPY(ad, alpha + offset * 4, rows * 4)))
                            goto bad;
                    }
                    job.bank = b;
                    if (job.packed && code == 3) {
                        atomic_init(&job.completed[0], 0);
                        atomic_init(&job.completed[1], 0);
                    }
                    if (mode == 2 && !i && !row && !col) {
                        drain(dq, &pending);
                        job.repeats = 128;
                        uint64_t probe = HAP_perf_get_pcycles();
                        oxn_hvx_pool_submit(pool, oxn_hvx_w8a8_fitq_decode, &job);
                        oxn_hvx_pool_wait(pool);
                        stats[2] = HAP_perf_get_pcycles() - probe;
                        stats[3] = cols * job.repeats;
                        job.repeats = 1;
                        start = HAP_perf_get_qtimer_count();
                        cycles = HAP_perf_get_pcycles();
                    }
                    /* i-1 uses expanded weights only. Refill its compressed bank
                     * with i+1 while HVX decodes i and HMX consumes i-1. */
                    if (i + 1 < blocks &&
                        !fetch_weights(dq, &pending, banks, w, code, i + 1, col, cols, k, n))
                        goto bad;
                    stats[4] += cols;
                }
                if (job.decode || job.combine) {
                    if (panels > 1) oxn_hvx_pool_submit(pool, oxn_hvx_w8a8_fitq_panels, &group);
                    else oxn_hvx_pool_submit(pool, oxn_hvx_w8a8_fitq_worker, &job);
                }
                if (i && i <= blocks) {
                    unsigned prev = (i - 1) & 1;
                    struct fitq_bank *b = banks + prev;
                    uint8_t *o = out + prev * 3 * rows * cols;
                    if (history) o = history + ((i - 1) * n + col) * 64 * 3;
                    stamp = HAP_perf_get_pcycles();
                    const uint8_t *a0 = resident_scale ? x + (i - 1) * 8192 : act + (pin ? i - 1 : prev) * limit * 128;
                    unsigned out_stride = history ? group.history_bytes : 3 * job.rows * cols;
                    for (unsigned t = 0; t < panels; ++t)
                        oxn_hmx_fitq_dot(b, a0 + t * group.input_bytes, o + t * out_stride,
                                         job.rows, cols);
                    hmx += (unsigned)HAP_perf_get_pcycles() - stamp;
                }
                if (job.decode || job.combine) oxn_hvx_pool_wait(pool);
            }
            unsigned stamp = HAP_perf_get_pcycles();
            if ((!resident_scale || write_rows) &&
                !push(dq, &pending, y + (row * n + col) * elem, job.half ? (void *)job.half : (void *)acc,
                      n * elem, cols * elem, cols * elem, resident_scale ? write_rows : rows))
                goto bad;
            drain(dq, &pending);
            if (write_rows) store += (unsigned)HAP_perf_get_pcycles() - stamp;
        }
    }
    if (resident_scale) {
        stats[2] = job.decode_cycles;
        stats[3] = job.combine_cycles;
        stats[7] = dma;
        stats[8] = hmx;
        stats[9] = store;
    }
    stats[1] = HAP_perf_get_pcycles() - cycles;
    stats[0] = HAP_perf_qtimer_count_to_us(HAP_perf_get_qtimer_count() - start);
    oxn_hvx_pool_leave(pool);
    return 0;
bad:
    drain(dq, &pending);
    oxn_hvx_pool_leave(pool);
    return 3;
}

/* Keep a row panel resident while prefetching the next 32 columns.
 * The output DMA scatters contiguous row segments to their final stride. */
int oxn_bf16_run(uint8_t *v, unsigned bytes, dma_queue *dq, struct oxn_hvx_pool *pool,
                 const uint16_t *x, const uint16_t *w, uint8_t *y, const uint32_t *a, uint32_t *stats) {
    unsigned m = a[3], k = a[4], n = a[5], mode = a[7], pending = 0;
    /* Mode 3 supplies complete paired-row HMX tiles from the host. */
    unsigned packed = mode == 3;
    if (packed) mode = 2;
    unsigned wb = k * 64, limit = m, count = mode == 2 ? 3 : 2;
    /* Prioritize resident rows, then group whole column panels. Each
     * HMX panel needs three weight banks and two half output banks. */
    unsigned row_bytes = (packed ? 2 : mode == 2 ? 6 : 4) * k;
    if (bytes < 2048 + count * wb) return 1;
    unsigned capacity = ((bytes - 2048 - count * wb) / (row_bytes + 128)) & ~31u;
    if (capacity < 32) return 1;
    if (limit > capacity) limit = capacity;
    unsigned group = 1;
    if (mode == 2) {
        for (unsigned c = 8; c > 1; c -= 2)
            if (n % (32 * c) == 0 &&
                2048 + limit * row_bytes + c * (count * wb + 192 * limit) <= bytes) {
                group = c;
                break;
            }
    }
    wb *= group;
    if (!oxn_hvx_pool_enter(pool)) return 2;
    uint64_t start = HAP_perf_get_qtimer_count();
    volatile uint32_t *sc = (void *)v;
    for (unsigned i = 0; i < 64; i++) sc[i] = i < 32 ? 0x3c00 : 0;
    uint16_t *banks = (void *)(v + 2048), *act = banks + count * (wb / 2);
    uint32_t *input = (void *)(act + (mode == 2 ? limit * k : 0));
    uint32_t *out = packed ? input : input + limit * k;
    struct bf16_job job = {.k = k, .mode = mode, .panels = group, .act = act, .x = input};
    for (unsigned r = 0; r < m; r += limit) {
        unsigned rows = job.rows = m - r < limit ? m - r : limit, xb = rows * k * (packed ? 2 : 4);
        if (!push(dq, &pending, packed ? (void *)act : (void *)input,
                  x + (packed ? 1 : 2) * r * k, xb, xb, xb, 1)) goto bad_bf;
        drain(dq, &pending);
        if (!push(dq, &pending, banks, w, wb, wb, wb, 1)) goto bad_bf;
        if (mode != 2) {
            job.out = out;
            for (unsigned c = 0; c < n; c += 32) {
                drain(dq, &pending);
                if (c + 32 < n && !push(dq, &pending, banks + ((c + 32) & 32) * k,
                                        w + (c + 32) * k, wb, wb, wb, 1)) goto bad_bf;
                job.w = banks + (c & 32) * k;
                oxn_hvx_pool_submit(pool, oxn_hvx_w8a8_bf16, &job);
                oxn_hvx_pool_wait(pool);
                if (!push(dq, &pending, y + (r * n + c) * 4, out, n * 4, 128, 128, rows)) goto bad_bf;
            }
        } else {
            if (!packed) {
                oxn_hvx_pool_submit(pool, oxn_hvx_w8a8_bf16_act, &job);
                oxn_hvx_pool_wait(pool);
            }
            /* Tick i converts panel i, computes i-1 and drains i-2. The
             * DMA engine fills bank i+1 while HVX and HMX are busy. */
            unsigned panels = n / (32 * group), span = wb / 2;
            unsigned bank_words = group * rows * 16;
            /* DMA reads the row-major scratch while HMX rotates output banks.
             * The next drain protects it before HVX can overwrite it. */
            job.linear = group > 1 ? out + 2 * bank_words : 0;
            for (unsigned i = 0; i < panels + 2; i++) {
                drain(dq, &pending);
                if (i + 1 < panels && !push(dq, &pending, banks + (i + 1) % 3 * span,
                                            w + (i + 1) * span, wb, wb, wb, 1)) goto bad_bf;
                job.w = i < panels ? banks + i % 3 * span : 0;
                job.out = i >= 2 ? out + (i % 2) * bank_words : 0;
                oxn_hvx_pool_submit(pool, oxn_hvx_w8a8_bf16_panel, &job);
                if (i && i <= panels)
                    oxn_hmx_dot_block((uint16_t *)(out + ((i - 1) % 2) * bank_words), 1, rows / 32, act,
                                      banks + (i - 1) % 3 * span, (uint16_t *)v, rows / 32, group, k / 32);
                oxn_hvx_pool_wait(pool);
                if (i >= 2 && !push(dq, &pending, y + r * n * 2 + (i - 2) * group * 64,
                                    job.linear ? job.linear : job.out, n * 2, group * 64,
                                    group * 64, rows)) goto bad_bf;
            }
        }
        drain(dq, &pending);
    }
    stats[0] = HAP_perf_qtimer_count_to_us(HAP_perf_get_qtimer_count() - start);
    oxn_hvx_pool_leave(pool);
    return 0;
bad_bf:
    drain(dq, &pending);
    oxn_hvx_pool_leave(pool);
    return 3;
}
