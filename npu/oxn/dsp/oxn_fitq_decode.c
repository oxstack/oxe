/* SPDX-License-Identifier: MIT */
#include "hvx-base.h"
#include "oxn_fitq_decode.h"

typedef HVX_Vector V;
static inline V mul32(V x, uint32_t k) {
    /* Modulo 2^32: multiply by the upper half first, discard bits above 15. */
    V high = Q6_Vw_vmpyie_VwVuh(x, Q6_V_vsplat_R(k >> 16));
    return Q6_Vw_vmpyieacc_VwVwVuh(Q6_Vw_vasl_VwR(high, 16), x, Q6_V_vsplat_R(k));
}
static inline V nib(V x) {
    return (x & Q6_V_vsplat_R(0x0f0f0f0f)) + (Q6_Vuw_vlsr_VuwR(x, 4) & Q6_V_vsplat_R(0x0f0f0f0f));
}

void oxn_hvx_w8a8_fitq_decode(void *ctx, uint32_t tid, uint32_t nw) {
    struct fitq_job *j = ctx;
    unsigned code = j->code;
    const uint32_t k0[] = {0xa4b0a0d3, 0x56a38bfb, 0x67bc822d, 0xed744423};
    const uint32_t k1[] = {0xca260199, 0xe0a3bae7, 0x30541ca5, 0x6764aa37};
    V *tmp = (V *)j->gather + tid * 12;
    const V *ix = (V *)j->indices;
    for (unsigned rep = 0; rep < j->repeats; rep++)
        for (unsigned tile = tid; tile < j->cols / 32; tile += nw) {
            V sum = Q6_V_vzero();
            V *dst = (V *)j->bank->weights + 32 * tile;
            for (unsigned h = 0; h < 8; h++) {
                /* Gather the two ring words and planar fine word for each lane.
                 * Issue four independent stripes before consuming the first. */
                uint8_t *base =
                    j->bank->compressed +
                    (code == 16 ? tile * 4096 + h * 16 : (h * j->cols / 16 + tile * 2) * code * 16);
                for (unsigned p = 0; p < 4; p++) {
                    Q6_vgather_ARMVw(tmp + p, (int)base, code == 16 ? 4095 - h * 16 : code * 32 - 1, ix[5 * p]);
                    if (code != 16) Q6_vgather_ARMVw(tmp + 4 + p, (int)base, code * 32 - 1, ix[5 * p + 1]);
                    if (code > 5 && code != 16)
                        Q6_vgather_ARMVw(tmp + 8 + p, (int)base, code * 32 - 1, ix[5 * p + 3]);
                }
                hvx_gather_sync(tmp);
                for (unsigned p = 0; p < 4; p++) {
                    V q = tmp[p];
                    if (code == 16)
                        q ^= Q6_V_vsplat_R(0x80808080);
                    else {
                        V s = ix[5 * p + 2];
                        /* Variable vasl interprets 32 as -32 (sign fill). Split off
                         * one bit so an exactly aligned ring window contributes zero. */
                        V x = Q6_Vw_vlsr_VwVw(q, s) |
                              Q6_Vw_vasl_VwVw(Q6_Vw_vasl_VwR(tmp[4 + p], 1), Q6_V_vsplat_R(31) - s);
                        if (code == 7) x &= Q6_V_vsplat_R(0xffffff);
                        q = nib(mul32(x, k0[p]));
                        if (code != 6 && code != 7) {
                            V b = mul32(x, k1[p]);
                            q += code == 12 ? nib(b) : b & Q6_V_vsplat_R(0x0f0f0f0f);
                        }
                        if (code == 12) q = Q6_Vb_vadd_VbVb(q, Q6_Vb_vadd_VbVb(q, q));
                        if (code > 5) {
                            V f = Q6_Vw_vlsr_VwVw(tmp[8 + p], ix[5 * p + 4]) &
                                  Q6_V_vsplat_R(code == 6    ? 0x01010101
                                                : code == 12 ? 0x0f0f0f0f
                                                             : 0x03030303);
                            q = Q6_Vb_vadd_VbVb(q, Q6_Vw_vasl_VwR(f, code == 6 ? 3 : 2));
                        }
                        if (code == 12) q = Q6_Vb_vsub_VbVb(q, Q6_V_vsplat_R(0x78787878));
                    }
                    dst[4 * h + p] = q;
                    sum = Q6_Vw_vrmpyacc_VwVbVb(sum, q, Q6_V_vsplat_R(0x01010101));
                }
            }
            ((V *)j->bank->bias)[tile] = Q6_V_vzero() - Q6_Vw_vasl_VwR(sum, 7);
        }
}
/* Each pass interleaves four rows. Separate even/odd bytes then even/odd
 * halfwords to avoid serial vdeal chains. Sign-extend only the high byte. */
static inline void unpack(V lo, V mid, V hi, V *a, V *b, V *c, V *d) {
    V z = Q6_V_vzero();
    V sign = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VbVb(z, hi), Q6_V_vsplat_R(-1), z);
    V h02 = Q6_Vb_vshuffe_VbVb(sign, hi), h13 = Q6_Vb_vshuffo_VbVb(sign, hi);
    V l02 = Q6_Vb_vshuffe_VbVb(mid, lo), l13 = Q6_Vb_vshuffo_VbVb(mid, lo);
    *a = Q6_Vh_vshuffe_VhVh(h02, l02);
    *b = Q6_Vh_vshuffe_VhVh(h13, l13);
    *c = Q6_Vh_vshuffo_VhVh(h02, l02);
    *d = Q6_Vh_vshuffo_VhVh(h13, l13);
}
static inline void rotate(float *row, const uint8_t *sign) {
    for (unsigned d = 1; d < 128; d *= 2)
        for (unsigned i = 0; i < 128; i += 2 * d)
            for (unsigned l = 0; l < d; l++) {
                float a = row[i + l], b = row[i + l + d];
                row[i + l] = a + b;
                row[i + l + d] = a - b;
            }
    for (unsigned i = 0; i < 128; i++)
        row[i] *= (sign[i / 8] >> (i % 8)) & 1 ? -0.08838834764831845f : 0.08838834764831845f;
}
/* Keep the integer path independent of the FP32 butterfly. In particular,
 * the four unpacked vectors must never escape to a scalar stack array. */
static __attribute__((noinline)) void oxn_hvx_w8a8_fitq_raw(struct fitq_job *j, unsigned tid, unsigned nw) {
    const unsigned cols = j->cols, rows = j->rows, stride = rows * cols / 128;
    const V *out = (V *)j->out;
    const unsigned step = cols / 32, first = j->first;
    V *restrict acc = (V *)j->acc;
    for (unsigned m = tid * 4; m < rows; m += nw * 4) {
        const int32_t *s = j->meta->sums + m;
        const int32_t *prior = j->totals + m;
        const uint32_t delta = j->centre_delta2;
        V b0 = Q6_V_vsplat_R(delta * ((uint32_t)s[0] + (first ? 0 : prior[0]))),
          b1 = Q6_V_vsplat_R(delta * ((uint32_t)s[1] + (first ? 0 : prior[1])));
        V b2 = Q6_V_vsplat_R(delta * ((uint32_t)s[2] + (first ? 0 : prior[2]))),
          b3 = Q6_V_vsplat_R(delta * ((uint32_t)s[3] + (first ? 0 : prior[3])));
#pragma unroll 2
        for (unsigned n = 0; n < step; n++) {
            unsigned i = (n * rows + m) / 4;
            V x0, x1, x2, x3;
            unpack(out[i], out[stride + i], out[2 * stride + i], &x0, &x1, &x2, &x3);
            V *y = acc + m * step + n;
            if (!first) {
                x0 += y[0];
                x1 += y[step];
                x2 += y[2 * step];
                x3 += y[3 * step];
            }
            x0 = x0 + x0 + b0;
            x1 = x1 + x1 + b1;
            x2 = x2 + x2 + b2;
            x3 = x3 + x3 + b3;
            y[0] = x0;
            y[step] = x1;
            y[2 * step] = x2;
            y[3 * step] = x3;
        }
    }
}
/* Intermediate blocks and all blocks with d == c need no row correction. */
static __attribute__((noinline)) void oxn_hvx_w8a8_fitq_centred(struct fitq_job *j, unsigned tid,
                                                                unsigned nw) {
    const unsigned rows = j->rows, step = j->cols / 32, stride = rows * step / 4;
    const V *restrict out = (V *)j->out;
    V *restrict acc = (V *)j->acc;
    const unsigned first = j->first, last = j->last;
    for (unsigned m = tid * 4; m < rows; m += nw * 4) {
#pragma unroll 2
        for (unsigned n = 0; n < step; n++) {
            unsigned i = (n * rows + m) / 4;
            V x0, x1, x2, x3;
            unpack(out[i], out[stride + i], out[2 * stride + i], &x0, &x1, &x2, &x3);
            V *y = acc + m * step + n;
            if (!first) {
                x0 += y[0];
                x1 += y[step];
                x2 += y[2 * step];
                x3 += y[3 * step];
            }
            if (last) {
                x0 += x0;
                x1 += x1;
                x2 += x2;
                x3 += x3;
            }
            y[0] = x0;
            y[step] = x1;
            y[2 * step] = x2;
            y[3 * step] = x3;
        }
    }
}
void oxn_hvx_w8a8_fitq_combine(void *ctx, uint32_t tid, uint32_t nw) {
    struct fitq_job *j = ctx;
    if (j->mode != 1) {
        /* Raw dots share a single scale across K. Sum the row metadata once
         * per block and apply the centre term only at the final readout.
         * The pool completion barrier publishes totals to the next job. */
        if (j->centre_delta2 && j->last) {
            oxn_hvx_w8a8_fitq_raw(j, tid, nw);
            return;
        }
        if (j->centre_delta2) {
            V *totals = (V *)j->totals;
            for (unsigned i = tid; i < j->rows / 32; i += nw) {
                V block = ((V *)j->meta->sums)[i];
                totals[i] = j->first ? block : totals[i] + block;
            }
        }
        oxn_hvx_w8a8_fitq_centred(j, tid, nw);
        return;
    }
    unsigned cols = j->cols, rows = j->rows, stride = rows * cols / 128;
    V *out = (V *)j->out;
    for (unsigned m = tid * 4; m < rows; m += nw * 4) {
        for (unsigned n = 0; n < cols; n += 32) {
            unsigned i = (n / 32 * rows + m) / 4;
            V dots[4];
            unpack(out[i], out[stride + i], out[2 * stride + i], dots, dots + 1, dots + 2, dots + 3);
            for (unsigned r = 0; r < 4; r++) {
                V dot = dots[r] + dots[r] + Q6_V_vsplat_R((uint32_t)j->centre_delta2 * j->meta->sums[m + r]);
                float *y = (float *)(j->acc + (m + r) * cols + n);
                for (unsigned l = 0; l < 32; l++) {
                    float val = (float)((int32_t *)&dot)[l] * (0.5f * j->meta->alpha[m + r]);
                    y[l] = (j->first ? 0.0f : y[l]) + val;
                    if (j->last) y[l] = (y[l] * j->unit) * j->scale[n + l];
                }
            }
        }
        if (j->last)
            for (unsigned r = 0; r < 4; r++)
                for (unsigned n = 0; n < cols; n += 128)
                    rotate((float *)j->acc + (m + r) * cols + n, j->sign + n / 8);
    }
}

void oxn_hvx_w8a8_fitq_worker(void *ctx, uint32_t tid, uint32_t nw) {
    struct fitq_job *j = ctx;
    if (j->decode) oxn_hvx_w8a8_fitq_decode(ctx, tid, nw);
    if (j->combine) oxn_hvx_w8a8_fitq_combine(ctx, tid, nw);
}
