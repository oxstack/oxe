/* SPDX-License-Identifier: MIT */
#include "hvx-base.h"
#include "HAP_perf.h"
#include "oxn_fitq_decode.h"
#include "oxn_moe_fitq.h"
#include "../common/oxn_fitq_panels.h"

typedef HVX_Vector V;
static const int32_t lanes[32]
    __attribute__((aligned(128))) = {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15,
                                     16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31};
static inline V mul32(V x, uint32_t k) {
    /* Modulo 2^32: multiply by the upper half first, discard bits above 15. */
    V high = Q6_Vw_vmpyie_VwVuh(x, Q6_V_vsplat_R(k >> 16));
    return Q6_Vw_vmpyieacc_VwVwVuh(Q6_Vw_vasl_VwR(high, 16), x, Q6_V_vsplat_R(k));
}
/* The trellis recurrence wraps across bytes within each 32-bit word. */
static inline V trellis(V x, unsigned p) {
    const uint32_t syav[] = {0x229c08b7, 0x1721c301, 0x1cbe79b1, 0xef93fded};
    V r = mul32(x, syav[p]);
    V low = r & Q6_V_vsplat_R(0x87878787);
    return (r + low + Q6_Vw_vasl_VwR(low, 4)) ^ Q6_V_vsplat_R(0x80808080);
}
static inline V nib(V x) {
    return (x & Q6_V_vsplat_R(0x0f0f0f0f)) + (Q6_Vuw_vlsr_VuwR(x, 4) & Q6_V_vsplat_R(0x0f0f0f0f));
}

static inline void finish_tile(struct fitq_job *j, unsigned tile, V sum) {
    V *bias = (V *)j->bank->bias[tile];
    bias[0] = Q6_V_vsplat_R(24 << 10);
    bias[2] = Q6_V_vsplat_R(16 << 10);
    bias[4] = Q6_V_vsplat_R(8 << 10);
    bias[1] = bias[3] = bias[5] = Q6_V_vzero() - Q6_Vw_vasl_VwR(sum, 7);
}

/* Native FQ2/3/4/6 use adjacent ring pairs. For resident T1p5/FQ2.5/3.5,
 * 128-column groups have one byte plane, four low words (two
 * paired halfword vectors for T1p5/FQ3.5), then four optional fine planes.
 * Rotate the previous column into each lane, swapping the two wrap lanes
 * to preserve independent 16-column rings. No gather or expanded DDR. */
static inline __attribute__((always_inline)) void decode_packed(struct fitq_job *j, unsigned tid, unsigned nw,
                                                                unsigned code) {
    const uint32_t k0[] = {0xa4b0a0d3, 0x56a38bfb, 0x67bc822d, 0xed744423};
    const uint32_t k1[] = {0xca260199, 0xe0a3bae7, 0x30541ca5, 0x6764aa37};
    static const uint32_t wrap[32] __attribute__((aligned(128))) = {[0] = 0x40404040, [16] = 0x40404040};
    if (code == 3) {
        /* Stripe K across workers within each four-tile group. Each
         * high plane is loaded once and supplies all four phases. */
        /* Resident MoE requires at least four workers and at most two groups. */
        unsigned groups = j->cols / 128;
        unsigned group = tid % groups;
        unsigned peers = (nw + groups - 1 - group) / groups;
        V sums[4] = {0};
        for (unsigned h = tid / groups; h < 8; h += peers) {
            const V *src = (const V *)j->bank->compressed + 3 * (h * (j->cols / 128) + group);
            V high = src[0], even = src[1], odd = src[2];
#pragma unroll
            for (unsigned t = 0; t < 4; ++t) {
                V hi = Q6_Vuw_vlsr_VuwR(high, 8 * t) & Q6_V_vsplat_R(255);
                V lo = Q6_Vuw_vlsr_VuwR(t < 2 ? even : odd, 16 * (t % 2)) & Q6_V_vsplat_R(65535);
                lo |= Q6_Vw_vasl_VwR(hi, 16);
                V prev = Q6_V_vdelta_VV(Q6_V_vror_VR(lo, 124), *(const V *)wrap);
                V *dst = (V *)j->bank->weights + 32 * (4 * group + t) + 4 * h;
#pragma unroll
                for (unsigned p = 0; p < 4; ++p) {
                    unsigned shift = 6 * (3 - p);
                    V x = (Q6_Vuw_vlsr_VuwR(lo, shift) | Q6_Vw_vasl_VwR(prev, 24 - shift)) &
                          Q6_V_vsplat_R(0xffffff);
                    dst[p] = trellis(x, p);
                    sums[t] = Q6_Vw_vrmpyacc_VwVbVb(sums[t], dst[p], Q6_V_vsplat_R(0x01010101));
                }
            }
        }
        /* Packed decode leaves the gather scratch free. The last
         * contributor publishes all four biases without a pool barrier. */
        V *partial = (V *)j->gather;
        for (unsigned t = 0; t < 4; ++t) partial[4 * tid + t] = sums[t];
        if (atomic_fetch_add_explicit(&j->completed[group], 1, memory_order_acq_rel) + 1 == peers) {
            for (unsigned t = 0; t < 4; ++t) {
                V total = partial[4 * group + t];
                for (unsigned w = group + groups; w < nw; w += groups) total += partial[4 * w + t];
                finish_tile(j, group * 4 + t, total);
            }
        }
        return;
    }
    for (unsigned tile = tid; tile < j->cols / 32; tile += nw) {
        unsigned t = tile % 4;
        V sum = Q6_V_vzero();
        V *dst = (V *)j->bank->weights + 32 * tile;
        for (unsigned h = 0; h < 8; h++) {
            V hi = Q6_V_vzero(), lo, fine = Q6_V_vzero(), odd = Q6_V_vzero();
            unsigned index = h * (j->cols / 32) + tile;
            const V *stream = (const V *)j->bank->compressed;
            if (code == 4) {
                lo = stream[index];
            } else if (code == 8) {
                V a = stream[2 * index], b = stream[2 * index + 1];
                lo = Q6_V_vmux_QVV(Q6_Q_vsetq_R(64), a, Q6_V_vror_VR(b, 64));
                fine = Q6_V_vmux_QVV(Q6_Q_vsetq_R(64), Q6_V_vror_VR(a, 64), b);
            } else if (code == 6) {
                /* Two 96-byte rings. View the first and last 128 bytes,
                 * then duplicate each fine word for its two columns. */
                const V *src = stream + 3 * index / 2;
                V mid = Q6_V_valign_VVR(src[1], src[0], 64);
                V a = index & 1 ? mid : src[0], b = index & 1 ? src[1] : mid;
                lo = Q6_V_vmux_QVV(Q6_Q_vsetq_R(64), a, Q6_V_vror_VR(b, 96));
                V f = Q6_V_vmux_QVV(Q6_Q_vsetq_R(32), b, Q6_V_vror_VR(b, 64));
                fine = Q6_V_lo_W(Q6_W_vshuff_VVR(f, f, -4));
                fine = Q6_Vw_vlsr_VwVw(fine, Q6_Vw_vasl_VwR(*(const V *)lanes, 2) & Q6_V_vsplat_R(4));
            } else if (code == 12) {
                /* Native FQ6 has two 192-byte rings per tile. Splice the
                 * two 64-byte coarse halves and deinterleave fine words.
                 * No gather scratch or resident wire-format change. */
                const V *pair = stream + 3 * index;
                lo = Q6_V_vmux_QVV(Q6_Q_vsetq_R(64), pair[0], pair[1]);
                HVX_VectorPair planes = Q6_W_vdeal_VVR(pair[2], Q6_V_valign_VVR(pair[1], pair[0], 64), -4);
                fine = Q6_V_lo_W(planes);
                odd = Q6_V_hi_W(planes);
            } else {
                const V *src = (const V *)j->bank->compressed + (h * (j->cols / 128) + tile / 4) * code;
                hi = Q6_Vuw_vlsr_VuwR(src[0], 8 * t) & Q6_V_vsplat_R(255);
                lo = src[1 + (code == 5 ? t : t / 2)];
                if (code == 7) {
                    lo = (Q6_Vuw_vlsr_VuwR(lo, 16 * (t % 2)) & Q6_V_vsplat_R(65535)) | Q6_Vw_vasl_VwR(hi, 16);
                    fine = src[3 + t];
                }
            }
            V prev = Q6_V_vdelta_VV(Q6_V_vror_VR(lo, 124), *(const V *)wrap);
#pragma unroll
            for (unsigned p = 0; p < 4; p++) {
                V x = lo;
                if (p != 3) {
                    if (code != 5 && code != 7) {
                        unsigned shift = 8 * (3 - p);
                        x = Q6_Vuw_vlsr_VuwR(lo, shift) | Q6_Vw_vasl_VwR(prev, 32 - shift);
                    } else if (code == 5) {
                        unsigned shift = 10 * (3 - p);
                        x = Q6_Vuw_vlsr_VuwR(lo, shift) | Q6_Vw_vasl_VwR(hi, 32 - shift) |
                            Q6_Vw_vasl_VwR(prev, 40 - shift);
                    } else {
                        unsigned shift = 6 * (3 - p);
                        x = (Q6_Vuw_vlsr_VuwR(lo, shift) | Q6_Vw_vasl_VwR(prev, 24 - shift)) &
                            Q6_V_vsplat_R(0xffffff);
                    }
                }
                V q = nib(mul32(x, k0[p]));
                if (code == 12) {
                    q += nib(mul32(x, k1[p]));
                    V f = Q6_Vuw_vlsr_VuwR(p < 2 ? fine : odd, 4 * (p % 2)) & Q6_V_vsplat_R(0x0f0f0f0f);
                    q = Q6_Vb_vadd_VbVb(q, Q6_Vb_vadd_VbVb(q, q));
                    q = Q6_Vb_vsub_VbVb(Q6_Vb_vadd_VbVb(q, Q6_Vw_vasl_VwR(f, 2)), Q6_V_vsplat_R(0x78787878));
                } else {
                    if (code != 6 && code != 7) q += mul32(x, k1[p]) & Q6_V_vsplat_R(0x0f0f0f0f);
                    if (code == 6)
                        q += Q6_Vw_vasl_VwR(Q6_Vuw_vlsr_VuwR(fine, p) & Q6_V_vsplat_R(0x01010101), 3);
                    else if (code == 7 || code == 8)
                        q += Q6_Vw_vasl_VwR(Q6_Vuw_vlsr_VuwR(fine, 2 * p) & Q6_V_vsplat_R(0x03030303), 2);
                }
                dst[4 * h + p] = q;
                sum = Q6_Vw_vrmpyacc_VwVbVb(sum, q, Q6_V_vsplat_R(0x01010101));
            }
        }
        finish_tile(j, tile, sum);
    }
}
static inline __attribute__((always_inline)) void decode_stripes(struct fitq_job *j, uint32_t tid,
                                                                 uint32_t nw, unsigned code) {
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
                    Q6_vgather_ARMVw(tmp + p, (int)base, code == 16 ? 4095 - h * 16 : code * 32 - 1,
                                     ix[5 * p]);
                    if (code != 16) Q6_vgather_ARMVw(tmp + 4 + p, (int)base, code * 32 - 1, ix[5 * p + 1]);
                    if (code == 7)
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
                        if (code == 3 || code == 7) x &= Q6_V_vsplat_R(0xffffff);
                        if (code == 3) {
                            q = trellis(x, p);
                        } else q = nib(mul32(x, k0[p]));
                        if (code == 5) {
                            V b = mul32(x, k1[p]);
                            q += b & Q6_V_vsplat_R(0x0f0f0f0f);
                        }
                        if (code == 7) {
                            V f = Q6_Vw_vlsr_VwVw(tmp[8 + p], ix[5 * p + 4]) &
                                  Q6_V_vsplat_R(0x03030303);
                            q = Q6_Vb_vadd_VbVb(q, Q6_Vw_vasl_VwR(f, 2));
                        }
                    }
                    dst[4 * h + p] = q;
                    sum = Q6_Vw_vrmpyacc_VwVbVb(sum, q, Q6_V_vsplat_R(0x01010101));
                }
            }
            /* Emit all three scale/bias pairs in the decode bank. T0 can
             * feed mxmem2 directly without a per-tile scalar VTCM copy. */
            finish_tile(j, tile, sum);
        }
}
/* Constant codes eliminate per-stripe mode branches, exposing the two
 * independent products to the packet scheduler. */
void oxn_hvx_w8a8_fitq_decode(void *ctx, uint32_t tid, uint32_t nw) {
    struct fitq_job *j = ctx;
    if (j->packed) {
        if (j->code == 3)
            decode_packed(j, tid, nw, 3);
        else if (j->code == 5)
            decode_packed(j, tid, nw, 5);
        else
            decode_packed(j, tid, nw, 7);
        return;
    }
    switch (j->code) {
    case 3:
        decode_stripes(j, tid, nw, 3);
        break;
    case 5:
        decode_stripes(j, tid, nw, 5);
        break;
    case 7:
        decode_stripes(j, tid, nw, 7);
        break;
    case 12:
        for (unsigned rep = 0; rep < j->repeats; rep++) decode_packed(j, tid, nw, 12);
        break;
    case 4:
        for (unsigned rep = 0; rep < j->repeats; rep++) decode_packed(j, tid, nw, 4);
        break;
    case 6:
        for (unsigned rep = 0; rep < j->repeats; rep++) decode_packed(j, tid, nw, 6);
        break;
    case 8:
        for (unsigned rep = 0; rep < j->repeats; rep++) decode_packed(j, tid, nw, 8);
        break;
    case 16:
        decode_stripes(j, tid, nw, 16);
        break;
    }
}
/* Each pass interleaves four rows. Separate even/odd bytes then even/odd
 * halfwords to avoid serial vdeal chains. Sign-extend only the high byte. */
static inline void unpack(V lo, V mid, V hi, V *a, V *b, V *c, V *d) {
    HVX_VectorPair high = Q6_Wh_vsxt_Vb(hi);
    HVX_VectorPair low = Q6_Wb_vshuffoe_VbVb(mid, lo);
    HVX_VectorPair even = Q6_Wh_vshuffoe_VhVh(Q6_V_lo_W(high), Q6_V_lo_W(low));
    HVX_VectorPair odd = Q6_Wh_vshuffoe_VhVh(Q6_V_hi_W(high), Q6_V_hi_W(low));
    *a = Q6_V_lo_W(even);
    *b = Q6_V_lo_W(odd);
    *c = Q6_V_hi_W(even);
    *d = Q6_V_hi_W(odd);
}
static inline V fp(float f) { return Q6_V_vsplat_R(__builtin_bit_cast(int, f)); }
static inline V mul(V a, V b) { return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a, b)); }
static inline V add(V a, V b) { return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a, b)); }
static inline V sub(V a, V b) { return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(a, b)); }
static inline V signs(const uint8_t *bits) {
    V lanes_v = *(const V *)lanes;
    return Q6_Vw_vasl_VwR(Q6_Vw_vlsr_VwVw(Q6_V_vsplat_R(*(const int32_t *)bits), lanes_v), 31);
}
/* QFloat uses a signed significand. Select sum or reversed difference
 * explicitly instead of flipping the IEEE sign bit between stages. */
static inline __attribute__((always_inline)) void oxn_hvx_w8a8_fitq_rotate(V *v, const uint8_t *sign) {
    V q[4];
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        V mask = Q6_Vw_vasl_VwR(*(const V *)lanes, 31);
        V x = Q6_Vqf32_vadd_VsfVsf(v[i] ^ mask, Q6_V_vdelta_VV(v[i], Q6_Vb_vsplat_R(4)));
#pragma unroll
        for (unsigned l = 1; l < 5; ++l) {
            V other = Q6_V_vdelta_VV(x, Q6_Vb_vsplat_R(4 << l));
            x = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(Q6_V_vzero(), Q6_Vw_vasl_VwR(*(const V *)lanes, 31 - l)),
                              Q6_Vqf32_vsub_Vqf32Vqf32(other, x), Q6_Vqf32_vadd_Vqf32Vqf32(x, other));
        }
        q[i] = x;
    }
#pragma unroll
    for (unsigned d = 1; d <= 2; d *= 2)
        for (unsigned i = 0; i < 4; ++i)
            if (!(i & d)) {
                V a = q[i], b = q[i + d];
                q[i] = Q6_Vqf32_vadd_Vqf32Vqf32(a, b);
                q[i + d] = Q6_Vqf32_vsub_Vqf32Vqf32(a, b);
            }
    for (unsigned i = 0; i < 4; ++i)
        v[i] = mul(Q6_Vsf_equals_Vqf32(q[i]), fp(0.08838834764831845f)) ^
               (sign ? signs(sign + 4 * i) : Q6_V_vzero());
}
/* Preserve every intermediate rounding in default MoE. */
static inline __attribute__((always_inline)) void rotate_rounded(V *v, const uint8_t *sign) {
    V a = v[0], b = v[1], c = v[2], d = v[3];
    /* XOR exchange pairs at each distance. Upper lanes negate their own
     * operand; lower lanes take the sum. Finish across four registers. */
#pragma unroll
    for (unsigned l = 0; l < 5; l++) {
        V perm = Q6_Vb_vsplat_R(4 << l);
        V mask = Q6_Vw_vasl_VwR(*(const V *)lanes, 31 - l) & Q6_V_vsplat_R(0x80000000);
        a = add(a ^ mask, Q6_V_vdelta_VV(a, perm));
        b = add(b ^ mask, Q6_V_vdelta_VV(b, perm));
        c = add(c ^ mask, Q6_V_vdelta_VV(c, perm));
        d = add(d ^ mask, Q6_V_vdelta_VV(d, perm));
    }
    V x = add(a, b), y = sub(a, b), z = add(c, d), t = sub(c, d);
    V norm = fp(0.08838834764831845f);
    v[0] = mul(add(x, z), norm) ^ (sign ? signs(sign) : Q6_V_vzero());
    v[1] = mul(add(y, t), norm) ^ (sign ? signs(sign + 4) : Q6_V_vzero());
    v[2] = mul(sub(x, z), norm) ^ (sign ? signs(sign + 8) : Q6_V_vzero());
    v[3] = mul(sub(y, t), norm) ^ (sign ? signs(sign + 12) : Q6_V_vzero());
}
/* Keep the integer path independent of the FP32 butterfly. In particular,
 * the four unpacked vectors must never escape to a scalar stack array. */
static __attribute__((noinline)) void oxn_hvx_w8a8_fitq_raw(struct fitq_job *j, unsigned tid, unsigned nw) {
    const unsigned cols = j->cols, rows = j->rows, stride = rows * cols / 128;
    const V *out = (V *)j->out;
    const unsigned step = cols / 32, first = j->first;
    V *restrict acc = (V *)j->acc;
    for (unsigned m = tid * 4; m < rows; m += nw * 4) {
        const int32_t *s = j->sums + m;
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
static inline void rotate_exact(float *row, const uint8_t *sign) {
    for (unsigned d = 1; d < 128; d *= 2)
        for (unsigned i = 0; i < 128; i += 2 * d)
            for (unsigned l = 0; l < d; l++) {
                float a = row[i + l], b = row[i + l + d];
                row[i + l] = a + b;
                row[i + l + d] = a - b;
            }
    for (unsigned i = 0; i < 128; i++)
        row[i] *= sign && ((sign[i / 8] >> (i % 8)) & 1) ? -0.08838834764831845f : 0.08838834764831845f;
}
static inline void store_half(struct fitq_job *j, V *acc, unsigned m) {
    if (j->half) {
        V z = Q6_V_vzero();
        for (unsigned i = m * j->cols; i < (m + 4) * j->cols; i += 64) {
            V a = Q6_Vqf32_vadd_VsfVsf(acc[i / 32], z);
            V b = Q6_Vqf32_vadd_VsfVsf(acc[i / 32 + 1], z);
            *(V *)(j->half + i) = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(b, a)));
        }
    }
}

static inline __attribute__((always_inline)) void
scaled_combine(struct fitq_job *j, unsigned tid, unsigned nw, unsigned first, unsigned last, unsigned cols) {
    /* Use panel-local rows for both M64 and larger panels. Between K blocks
     * acc holds QFloat words. Only the final pass exposes IEEE data. */
    const unsigned rows = j->rows, stride = rows * cols / 128;
    const V *restrict out = (const V *)j->out;
    V *restrict acc = (V *)j->acc;
    const V *restrict weights = (const V *)j->scale;
    const unsigned step = cols / 32;
    V unit = fp(j->unit);
    /* Scalar loads out of VTCM serialize the four workers. Fetch the whole
     * row group once and broadcast individual corrections with vdelta. */
    const V lane_bytes = Q6_Vw_vmpyie_VwVuh(*(const V *)lanes, Q6_V_vsplat_R(0x0404));
    const V ctl = lane_bytes | Q6_Vw_vasl_VwR(lane_bytes, 16);
    for (unsigned m = tid * 4; m < rows; m += nw * 4) {
        V bias[4], scale[4];
        V correction = mul32(((const V *)j->sums)[m / 32], (uint32_t)j->centre_delta2);
        V alpha = mul(((const V *)j->alpha)[m / 32], fp(j->code == 3 ? 1.f / 256 : .5f));
#pragma unroll
        for (unsigned r = 0; r < 4; r++) {
            V perm = ctl ^ Q6_Vb_vsplat_R(((m + r) % 32) * 4);
            bias[r] = Q6_V_vdelta_VV(correction, perm);
            scale[r] = Q6_V_vdelta_VV(alpha, perm);
        }
#pragma unroll 2
        for (unsigned n = 0; n < step; n++) {
            unsigned i = n * (rows / 4) + m / 4;
            V dots[4];
            unpack(out[i], out[stride + i], out[2 * stride + i], dots, dots + 1, dots + 2, dots + 3);
#pragma unroll
            for (unsigned r = 0; r < 4; r++) {
                V dot = (j->code == 3 ? Q6_Vw_vasl_VwR(dots[r], 8) : dots[r] + dots[r]) + bias[r];
                unsigned offset = (m + r) * step + n;
                V *y = acc + offset;
                V val = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(dot), scale[r]);
                V result = first ? val : Q6_Vqf32_vadd_Vqf32Vqf32(*y, val);
                if (last) result = mul(mul(Q6_Vsf_equals_Vqf32(result), unit), weights[n]);
                *y = result;
            }
        }
        if (last && j->fused != 1)
            for (unsigned r = 0; r < 4; r++)
                for (unsigned n = 0; n < cols; n += 128) {
                    if (j->mode == 3)
                        oxn_hvx_w8a8_fitq_rotate(acc + (m + r) * step + n / 32, j->sign + n / 8);
                    else
                        rotate_rounded(acc + (m + r) * step + n / 32, j->sign + n / 8);
                }
        if (last) store_half(j, acc, m);
    }
}

static void oxn_hvx_w8a8_fitq_scaled(struct fitq_job *j, unsigned tid, unsigned nw);

void oxn_hvx_w8a8_fitq_combine(void *ctx, uint32_t tid, uint32_t nw) {
    struct fitq_job *j = ctx;
    if (!(j->mode & 1)) {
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
                V block = ((V *)j->sums)[i];
                totals[i] = j->first ? block : totals[i] + block;
            }
        }
        oxn_hvx_w8a8_fitq_centred(j, tid, nw);
        return;
    }
    /* Mode 3 shares the mode 1 layout and explicitly opts into QFloat. */
    if (j->mode == 1 && (!j->fused || (j->fused == 2 && j->code == 3))) {
        oxn_hvx_w8a8_fitq_scaled(j, tid, nw);
        return;
    }
    if (!j->last && !j->first && j->cols == 256) {
        scaled_combine(j, tid, nw, 0, 0, 256);
        return;
    }
    if (j->last && j->first)
        scaled_combine(j, tid, nw, 1, 1, j->cols);
    else if (j->last)
        scaled_combine(j, tid, nw, 0, 1, j->cols);
    else if (j->first)
        scaled_combine(j, tid, nw, 1, 0, j->cols);
    else
        scaled_combine(j, tid, nw, 0, 0, j->cols);
}

void oxn_hvx_w8a8_fitq_worker(void *ctx, uint32_t tid, uint32_t nw) {
    struct fitq_job *j = ctx;
    unsigned start = HAP_perf_get_pcycles();
    if (j->decode) oxn_hvx_w8a8_fitq_decode(ctx, tid, nw);
    unsigned mid = HAP_perf_get_pcycles();
    if (j->combine) oxn_hvx_w8a8_fitq_combine(ctx, tid, nw);
    if (!tid) {
        if (j->combine) j->combine_cycles += (unsigned)HAP_perf_get_pcycles() - mid;
        if (j->decode) j->decode_cycles += mid - start;
    }
}

/* Decode one compressed bank, then combine each independent M64 readout.
 * Only the decoder touches the shared completion counters. */
void oxn_hvx_w8a8_fitq_panels(void *ctx, uint32_t tid, uint32_t nw) {
    const struct fitq_panels *group = ctx;
    struct fitq_job *j = group->job;
    unsigned start = HAP_perf_get_pcycles();
    if (j->decode) oxn_hvx_w8a8_fitq_decode(j, tid, nw);
    unsigned mid = HAP_perf_get_pcycles();
    if (j->combine) {
        struct fitq_job local = {.rows = 64, .cols = j->cols, .mode = j->mode, .code = j->code,
                                 .centre_delta2 = j->centre_delta2, .first = j->first, .last = j->last,
                                 .unit = j->unit, .scale = j->scale, .sign = j->sign, .fused = j->fused};
        unsigned out_stride = group->history_bytes ? group->history_bytes : 3 * 64 * j->cols;
        for (unsigned t = 0; t < group->count; ++t) {
            local.sums = j->sums + t * (group->input_bytes / 4);
            local.alpha = j->alpha + t * (group->input_bytes / 4);
            local.out = j->out + t * out_stride;
            local.acc = j->acc + t * (j->fused == 1 ? group->output_words : 64 * j->cols);
            oxn_hvx_w8a8_fitq_combine(&local, tid, nw);
        }
    }
    if (!tid) {
        if (j->combine) j->combine_cycles += (unsigned)HAP_perf_get_pcycles() - mid;
        if (j->decode) j->decode_cycles += mid - start;
    }
}

/* exp(-|g|) via nearest ln2 range reduction, then Newton reciprocal on [1,2]. */
static inline V swiglu(V g, V u, unsigned relaxed) {
    V a = Q6_Vsf_vmin_VsfVsf(g & Q6_V_vsplat_R(0x7fffffff), fp(relaxed ? 104 : 80));
    V t = Q6_Vw_equals_Vsf(add(mul(a, fp(1.44269504f)), fp(.5f)));
    V n = Q6_Vsf_equals_Vw(t);
    V r = add(sub(mul(n, fp(0.693359375f)), a), mul(n, fp(-0.00021219444f)));
    V p = fp(1.f / 5040);
    p = add(mul(p, r), fp(1.f / 720));
    p = add(mul(p, r), fp(1.f / 120));
    p = add(mul(p, r), fp(1.f / 24));
    p = add(mul(p, r), fp(1.f / 6));
    p = add(mul(p, r), fp(.5f));
    p = add(mul(p, r), fp(1));
    p = add(mul(p, r), fp(1));
    /* Keep exp in normal range by splitting off 2^-32 in the tail.
     * For |g| > 80 the reciprocal rounds to one. */
    HVX_VectorPred tail = Q6_Q_vcmp_gt_VwVw(t, Q6_V_vsplat_R(115));
    V shift = Q6_V_vmux_QVV(tail, t - Q6_V_vsplat_R(32), t);
    V e = mul(p, fp(1) - Q6_Vw_vasl_VwR(shift, 23));
    V factor = Q6_V_vzero();
    if (relaxed) {
        V tiny = mul(mul(g, e), mul(u, fp(0x1p-32f)));
        tiny = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VuwVuw(g, fp(-104)), Q6_V_vzero(), tiny);
        factor = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(Q6_V_vzero(), g), tiny, mul(g, u));
    }
    V d = add(e, fp(1)), inv = Q6_V_vsplat_R(0x7ef311c3) - d;
    for (unsigned i = 0; i < 3; i++) inv = mul(inv, sub(fp(2), mul(d, inv)));
    V result = mul(mul(g, Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(Q6_V_vzero(), g), mul(e, inv), inv)), u);
    return relaxed ? Q6_V_vmux_QVV(tail, factor, result) : result;
}
/* A tiny FP difference across an A8 half-step changes every down output.
 * Refine ambiguous blocks on the owning worker with IEEE arithmetic. This
 * is part of quantization, not a second projection or host dispatch. The
 * range reduction keeps the polynomial argument within +/- ln(2)/2. */
static inline float exp_small(float x) {
    if (!(x >= -104.f)) return 0;
    if (!(x <= 88.722839f)) return __builtin_inff();
    /* 32-way reduction makes the degree-five truncation error below
     * 3e-15 over the reduced interval. Evaluate the tail in FP32 and
     * scale in double so finite binary32 results up to ln(FLT_MAX)
     * round cleanly without overflowing an intermediate float factor. */
    static const double exp2_tab[32] = {
        0x1.0000000000000p+0, 0x1.059b0d3158574p+0, 0x1.0b5586cf9890fp+0, 0x1.11301d0125b51p+0,
        0x1.172b83c7d517bp+0, 0x1.1d4873168b9aap+0, 0x1.2387a6e756238p+0, 0x1.29e9df51fdee1p+0,
        0x1.306fe0a31b715p+0, 0x1.371a7373aa9cbp+0, 0x1.3dea64c123422p+0, 0x1.44e086061892dp+0,
        0x1.4bfdad5362a27p+0, 0x1.5342b569d4f82p+0, 0x1.5ab07dd485429p+0, 0x1.6247eb03a5585p+0,
        0x1.6a09e667f3bcdp+0, 0x1.71f75e8ec5f74p+0, 0x1.7a11473eb0187p+0, 0x1.82589994cce13p+0,
        0x1.8ace5422aa0dbp+0, 0x1.93737b0cdc5e5p+0, 0x1.9c49182a3f090p+0, 0x1.a5503b23e255dp+0,
        0x1.ae89f995ad3adp+0, 0x1.b7f76f2fb5e47p+0, 0x1.c199bdd85529cp+0, 0x1.cb720dcef9069p+0,
        0x1.d5818dcfba487p+0, 0x1.dfc97337b9b5fp+0, 0x1.ea4afa2a490dap+0, 0x1.f50765b6e4540p+0,
    };
    int n = (int)(x * 46.1662413f + (x < 0 ? -.5f : .5f));
    double r = (double)x - (double)n * (0.6931471805599453094 / 32);
    float t = (float)r;
    float tail = ((t * (1.f / 120) + 1.f / 24) * t + 1.f / 6) * t + .5f;
    double p = 1.0 + r * (1.0 + r * (double)tail);
    double scale = __builtin_bit_cast(double, (uint64_t)((n >> 5) + 1023) << 52);
    return (float)(p * exp2_tab[n & 31] * scale);
}
/* Replay uses integer HVX for round-to-nearest-even binary32. Qfloat
 * conversion loses low bits even on a single product. Each lane carries
 * an exception flag so unusual exponents can take the scalar path. */
static inline V fraction(V x) { return (x & Q6_V_vsplat_R(0x7fffff)) | Q6_V_vsplat_R(0x800000); }
static inline V exponent(V x) { return Q6_Vuw_vlsr_VuwR(x & Q6_V_vsplat_R(0x7fffffff), 23); }
static inline V nonzero(V x) {
    return Q6_V_vand_QnR(Q6_Q_vcmp_eq_VwVw(x, Q6_V_vzero()), -1);
}
static inline V checked_input(V x, V *bad) {
    V mag = x & Q6_V_vsplat_R(0x7fffffff);
    *bad |= nonzero(mag) &
            Q6_V_vand_QR(Q6_Q_vcmp_gt_VuwVuw(mag - Q6_V_vsplat_R(0x800000), Q6_V_vsplat_R(0x7effffff)), -1);
    return x;
}
/* Bit 31 is the leading one. The low byte contains guard and sticky bits. */
static inline V rounded(V sig, V exp, V sign, V *bad) {
    /* Drop the leading bit before adding the RNE bias so the addition
     * cannot wrap. A carry into bit 23 increments the exponent. */
    V one = Q6_V_vsplat_R(1);
    V mant = sig & Q6_V_vsplat_R(0x7fffffff);
    V bias = Q6_V_vsplat_R(127) + (Q6_Vuw_vlsr_VuwR(sig, 8) & one);
    V mag = Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(exp, 23), Q6_Vuw_vlsr_VuwR(mant + bias, 8));
    HVX_VectorPred zero = Q6_Q_vcmp_eq_VwVw(sig, Q6_V_vzero());
    HVX_VectorPred range = Q6_Q_vcmp_gt_VuwVuw(exp - one, Q6_V_vsplat_R(253));
    HVX_VectorPred overflow = Q6_Q_vcmp_gt_VuwVuw(mag, Q6_V_vsplat_R(0x7f7fffff));
    *bad |= Q6_V_vand_QR(Q6_Q_and_QQn(Q6_Q_or_QQ(range, overflow), zero), -1);
    return Q6_V_vmux_QVV(zero, Q6_V_vzero(), mag) | (sign & Q6_V_vsplat_R(0x80000000));
}
static inline V replay_mul(V a, V b, V *bad) {
    /* 24 by 24 product via 16-bit partial products. Keep the
     * upper 32 bits and jam the bottom 16 into the sticky bit. */
    V x = fraction(a), y = fraction(b);
    V lo = Q6_Vw_vmpyie_VwVuh(x & Q6_V_vsplat_R(65535), y);
    V hi = Q6_Vw_vmpyieacc_VwVwVuh(Q6_Vuw_vlsr_VuwR(lo, 16), Q6_Vuw_vlsr_VuwR(x, 16), y);
    hi = Q6_Vw_vmpyieacc_VwVwVuh(hi, x, Q6_Vuw_vlsr_VuwR(y, 16));
    V shift = Q6_Vuw_vcl0_Vuw(hi);
    V sig = Q6_Vw_vasl_VwVw(hi, shift) | (nonzero(lo & Q6_V_vsplat_R(65535)) & Q6_V_vsplat_R(1));
    V ea = exponent(a), eb = exponent(b);
    return rounded(sig & nonzero(ea) & nonzero(eb), ea + eb - Q6_V_vsplat_R(126) - shift, a ^ b, bad);
}
static inline V replay_add(V a, V b, V *bad) {
    V mask = Q6_V_vsplat_R(0x7fffffff);
    HVX_VectorPred swap = Q6_Q_vcmp_gt_VwVw(b & mask, a & mask);
    V x = Q6_V_vmux_QVV(swap, b, a), y = Q6_V_vmux_QVV(swap, a, b);
    /* Keep four extra fraction bits. At a gap of 28 or more only
     * the sticky bit can affect rounding. Cancellation at close
     * exponents is exact before left normalization. */
    V ex = exponent(x), ey = exponent(y);
    V delta = Q6_Vw_vmin_VwVw(ex - ey, Q6_V_vsplat_R(28));
    V lhs = Q6_Vw_vasl_VwR(fraction(x), 4) & nonzero(ex);
    V rhs = Q6_Vw_vasl_VwR(fraction(y), 4) & nonzero(ey);
    V aligned = Q6_Vw_vlsr_VwVw(rhs, delta);
    aligned |= nonzero(rhs ^ Q6_Vw_vasl_VwVw(aligned, delta)) & Q6_V_vsplat_R(1);
    V sum = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(Q6_V_vzero(), x ^ y), lhs - aligned, lhs + aligned);
    V shift = Q6_Vuw_vcl0_Vuw(sum);
    return rounded(Q6_Vw_vasl_VwVw(sum, shift), ex + Q6_V_vsplat_R(4) - shift, (x & nonzero(sum)) | (a & b), bad);
}
static inline int exceptional(V bad) {
    for (unsigned i = 64; i >= 4; i /= 2) bad |= Q6_V_vror_VR(bad, i);
    return bad[0];
}
/* A replay needs just one of the four interleaved rows. Restore
 * sign extension and the row correction before converting to float. */
static inline V replay_dot(struct fitq_mid *j, unsigned p, unsigned b, unsigned col, unsigned row,
                           unsigned l) {
    unsigned start = col & ~255u;
    unsigned width = j->width - start < 256 ? j->width - start : 256;
    const V *base = (const V *)(j->history + ((p * j->blocks + b) * j->width + start) * 64 * 3);
    unsigned i = ((col - start) / 32 + l) * 16 + row / 4;
    unsigned shift = (row % 4) * 8, stride = width / 2;
    V mask = Q6_V_vsplat_R(255);
    V lo = Q6_Vuw_vlsr_VuwR(base[i], shift) & mask;
    V mid = Q6_Vuw_vlsr_VuwR(base[i + stride], shift) & mask;
    V hi = Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwR(base[i + 2 * stride], 24 - shift), 24);
    V dot = lo | Q6_Vw_vasl_VwR(mid, 8) | Q6_Vw_vasl_VwR(hi, 16);
    return (j->delta[p] == 421 ? Q6_Vw_vasl_VwR(dot, 8) : dot + dot) + Q6_V_vsplat_R((uint32_t)j->delta[p] * j->sums[b * 64 + row]);
}
static __attribute__((noinline)) int oxn_hvx_w8a8_replay_projection(struct fitq_mid *j, unsigned p,
                                                                    unsigned col, unsigned row, float *acc) {
    const float *meta = j->scales + p * (j->width + 1);
    V bad = Q6_V_vzero(), zero = Q6_V_vzero();
    V y[4] = {zero, zero, zero, zero};
    for (unsigned b = 0; b < j->blocks; b++) {
        V a = checked_input(fp((j->delta[p] == 421 ? 1.f / 256 : .5f) * j->alpha[b * 64 + row]), &bad);
#pragma unroll 1
        for (unsigned l = 0; l < 4; l++) {
            V prod = replay_mul(Q6_Vsf_equals_Vw(replay_dot(j, p, b, col, row, l)), a, &bad);
            y[l] = replay_add(y[l], prod, &bad);
        }
    }
    V unit = checked_input(fp(meta[0]), &bad);
    for (unsigned l = 0; l < 4; l++) {
        V weight = checked_input(*(const HVX_UVector *)(meta + 1 + col + 32 * l), &bad);
        V value = replay_mul(y[l], unit, &bad);
        ((V *)acc)[l] = replay_mul(value, weight, &bad);
    }
    return !exceptional(bad);
}
static __attribute__((noinline)) void oxn_hvx_w8a8_replay_rotate(float *row, const uint8_t *sign) {
    V bad = Q6_V_vzero(), v[4];
    for (unsigned i = 0; i < 4; i++) v[i] = checked_input(((V *)row)[i], &bad);
    for (unsigned l = 0; l < 5; l++) {
        V perm = Q6_Vb_vsplat_R(4 << l);
        V mask = Q6_Vw_vasl_VwR(*(const V *)lanes, 31 - l) & Q6_V_vsplat_R(0x80000000);
#pragma unroll
        for (unsigned i = 0; i < 4; i++) v[i] = replay_add(v[i] ^ mask, Q6_V_vdelta_VV(v[i], perm), &bad);
    }
    for (unsigned d = 1; d <= 2; d *= 2)
        for (unsigned i = 0; i < 4; i++)
            if (!(i & d)) {
                V a = v[i], b = v[i + d];
                v[i] = replay_add(a, b, &bad);
                v[i + d] = replay_add(a, b ^ Q6_V_vsplat_R(0x80000000), &bad);
            }
    for (unsigned i = 0; i < 4; i++)
        v[i] = replay_mul(v[i], fp(0.08838834764831845f), &bad) ^ (sign ? signs(sign + i * 4) : Q6_V_vzero());
    if (exceptional(bad)) {
        rotate_exact(row, sign);
        return;
    }
    for (unsigned i = 0; i < 4; i++) ((V *)row)[i] = v[i];
}
/* Mode 1 must round after each FP32 operation. Reuse the integer HVX
 * replay arithmetic, including its fallback for exceptional exponents. */
static __attribute__((noinline)) void oxn_hvx_w8a8_fitq_scaled(struct fitq_job *j, unsigned tid,
                                                               unsigned nw) {
    unsigned rows = j->rows, step = j->cols / 32, stride = rows * step / 4;
    const V *out = (const V *)j->out;
    V *acc = (V *)j->acc;
    V lane_bytes = Q6_Vw_vmpyie_VwVuh(*(const V *)lanes, Q6_V_vsplat_R(0x0404));
    V ctl = lane_bytes | Q6_Vw_vasl_VwR(lane_bytes, 16);
    for (unsigned m = tid * 4; m < rows; m += nw * 4) {
        V correction = mul32(((const V *)j->sums)[m / 32], (uint32_t)j->centre_delta2);
        V alpha = ((const V *)j->alpha)[m / 32];
        /* A power-of-two rescale is exact for an ordinary A8 exponent.
         * Guard the four broadcasts and all previous accumulators together,
         * before overwriting any lane. In this range nonzero products have
         * biased exponent [64, 181] for FQ6. For corrected dots the
         * conservative range is [56, 191] including the T1p5 shift.
         * Keep both binary32 roundings and signed zero, eliding only
         * range checks on the interior blocks. */
        if (!j->last && (j->code == 12 || j->code == 3 || j->code == 5 || j->code == 7)) {
            V bad = Q6_V_vzero();
            V factor[4], bias[4];
            for (unsigned r = 0; r < 4; ++r) {
                V perm = ctl ^ Q6_Vb_vsplat_R(((m + r) % 32) * 4);
                V a = Q6_V_vdelta_VV(alpha, perm);
                V e = exponent(a);
                bad |= Q6_V_vand_QR(Q6_Q_vcmp_gt_VuwVuw(e - Q6_V_vsplat_R(64), Q6_V_vsplat_R(96)), -1);
                factor[r] = a - Q6_V_vsplat_R((j->code == 3 ? 8 : 1) << 23);
                bias[r] = Q6_V_vdelta_VV(correction, perm);
            }
            if (!j->first)
                for (unsigned t = m * step; t < (m + 4) * step; ++t) checked_input(acc[t], &bad);
            if (!exceptional(bad)) {
                for (unsigned n = 0; n < step; ++n) {
                    unsigned i = n * (rows / 4) + m / 4;
                    V dots[4];
                    unpack(out[i], out[stride + i], out[2 * stride + i], dots, dots + 1, dots + 2, dots + 3);
                    for (unsigned r = 0; r < 4; ++r) {
                        V *y = acc + (m + r) * step + n;
                        V prev = j->first ? Q6_V_vzero() : *y;
                        V dot = (j->code == 3 ? Q6_Vw_vasl_VwR(dots[r], 8) : dots[r] + dots[r]) + bias[r];
                        V val = replay_mul(Q6_Vsf_equals_Vw(dot), factor[r], &bad);
                        *y = replay_add(prev, val, &bad);
                    }
                }
                continue;
            }
        }
        V bias[4], scale[4], flags[4];
#pragma unroll
        for (unsigned r = 0; r < 4; r++) {
            V perm = ctl ^ Q6_Vb_vsplat_R(((m + r) % 32) * 4);
            bias[r] = Q6_V_vdelta_VV(correction, perm);
            V bad = Q6_V_vzero();
            V a = checked_input(Q6_V_vdelta_VV(alpha, perm), &bad);
            scale[r] = replay_mul(a, fp(j->code == 3 ? 1.f / 256 : .5f), &bad);
            flags[r] = bad;
        }
        for (unsigned n = 0; n < step; n++) {
            unsigned i = n * (rows / 4) + m / 4;
            V dots[4];
            unpack(out[i], out[stride + i], out[2 * stride + i], dots, dots + 1, dots + 2, dots + 3);
            for (unsigned r = 0; r < 4; r++) {
                V dot = (j->code == 3 ? Q6_Vw_vasl_VwR(dots[r], 8) : dots[r] + dots[r]) + bias[r];
                V *y = acc + (m + r) * step + n;
                V bad = flags[r];
                V prev = j->first ? Q6_V_vzero() : checked_input(*y, &bad);
                V val = replay_mul(Q6_Vsf_equals_Vw(dot), scale[r], &bad);
                V result = replay_add(prev, val, &bad);
                if (j->last) {
                    V unit = checked_input(fp(j->unit), &bad);
                    V weight = checked_input(((const V *)j->scale)[n], &bad);
                    result = replay_mul(result, unit, &bad);
                    result = replay_mul(result, weight, &bad);
                }
                if (exceptional(bad)) {
                    float *dst = (float *)y;
                    for (unsigned l = 0; l < 32; l++) {
                        float v = (float)((int32_t *)&dot)[l] * ((j->code == 3 ? 1.f / 256 : .5f) * j->alpha[m + r]);
                        dst[l] = (j->first ? 0.f : dst[l]) + v;
                        if (j->last) dst[l] = (dst[l] * j->unit) * j->scale[n * 32 + l];
                    }
                } else {
                    *y = result;
                }
            }
        }
        if (j->last)
            for (unsigned r = 0; r < 4; r++)
                for (unsigned n = 0; n < step; n += 4)
                    oxn_hvx_w8a8_replay_rotate((float *)(acc + (m + r) * step + n), j->sign + n * 4);
        if (j->last) store_half(j, acc, m);
    }
}
static __attribute__((noinline)) float oxn_hvx_w8a8_refine(float *tmp, const uint8_t *sign, unsigned step,
                                                           int32_t *dst, int32_t *sum) {
    float *up = tmp + 128;
    oxn_hvx_w8a8_replay_rotate(tmp, sign + step);
    oxn_hvx_w8a8_replay_rotate(up, sign + 2 * step);
    for (unsigned i = 0; i < 128; i++) {
        float g = tmp[i], u = up[i];
        if (!__builtin_isfinite(g) || !__builtin_isfinite(u)) goto zero_block;
        float e = exp_small(-g);
        float x = __builtin_isinf(e) ? 0.f : (g / (1.f + e)) * u;
        tmp[i] = (sign[i / 8] >> (i % 8)) & 1 ? -x : x;
    }
    oxn_hvx_w8a8_replay_rotate(tmp, 0);
    float peak = 0;
    for (unsigned i = 0; i < 128; i++) {
        if (!__builtin_isfinite(tmp[i])) goto zero_block;
        if (__builtin_fabsf(tmp[i]) > peak) peak = __builtin_fabsf(tmp[i]);
    }
    if (!(peak >= 127.f * __FLT_MIN__)) goto zero_block;
    float scale = peak / 127.f, inv = 127.f / peak;
    int total = 0;
    for (unsigned i = 0; i < 128; i++) {
        float x = tmp[i] * inv;
        int q = x >= 127.f ? 127 : x <= -127.f ? -127 : (int)(x + (x < 0 ? -.5f : .5f));
        dst[i] = q;
        total += q;
    }
    *sum = total;
    return scale;
zero_block:
    for (unsigned i = 0; i < 128; i += 32) *(V *)(dst + i) = Q6_V_vzero();
    *sum = 0;
    return 0;
}
static __attribute__((noinline)) float oxn_hvx_w8a8_replay_block(struct fitq_mid *j, unsigned col,
                                                                 unsigned row_id, float *dst, int32_t *sum) {
    /* Match the separate product and sum rounding of the scalar oracle. */
#pragma clang fp contract(off)
    _Alignas(128) float tmp[256];
    const unsigned ff = j->width;
    for (unsigned p = 0; p < 2; p++) {
        const float *meta = j->scales + p * (ff + 1);
        float *acc = tmp + 128 * p;
        if (oxn_hvx_w8a8_replay_projection(j, p, col, row_id, acc)) continue;
        for (unsigned l = 0; l < 128; l += 32) *(V *)(acc + l) = Q6_V_vzero();
        for (unsigned b = 0; b < j->blocks; b++) {
            float a = (j->delta[p] == 421 ? 1.f / 256 : .5f) * j->alpha[b * 64 + row_id];
            _Alignas(128) int32_t dot[128];
            for (unsigned l = 0; l < 128; l += 32) *(V *)(dot + l) = replay_dot(j, p, b, col, row_id, l / 32);
#pragma unroll 8
            for (unsigned l = 0; l < 128; l++) acc[l] += (float)dot[l] * a;
        }
        float unit = meta[0];
        _Alignas(128) float row[128];
        for (unsigned l = 0; l < 128; l += 32) *(V *)(row + l) = *(const HVX_UVector *)(meta + 1 + col + l);
#pragma unroll 8
        for (unsigned l = 0; l < 128; l++) acc[l] = acc[l] * unit * row[l];
    }
    _Alignas(128) int32_t rounded[128];
    uint64_t masks[6];
    for (unsigned p = 0; p < 3; p++) {
        const uint64_t *bits = (const uint64_t *)(j->sign + (col + p * ff) / 8);
        masks[2 * p] = bits[0];
        masks[2 * p + 1] = bits[1];
    }
    float scale = oxn_hvx_w8a8_refine(tmp, (uint8_t *)masks, 16, rounded, sum);
    for (unsigned l = 0; l < 128; l += 32) *(V *)(dst + l) = *(V *)(rounded + l);
    return scale;
}

static inline __attribute__((always_inline)) void fitq_mid(void *ctx, unsigned tid, unsigned nw, unsigned relaxed) {
    struct fitq_mid *j = ctx;
    (void)nw;
    unsigned ff = j->width;
    int32_t *sums = (int32_t *)(j->panel + 64 * ff);
    float *alpha = (float *)(sums + ff / 2);
    unsigned refined = 0, refine_cycles = 0;
    /* Each ticket owns four interleaved rows of a 128-column block.
     * Workers finishing easy blocks can pick up more while peers replay. */
    for (;;) {
        unsigned ticket = atomic_fetch_add_explicit(&j->next, 1, memory_order_relaxed);
        if (ticket >= ff / 8) break;
        unsigned m = (ticket % 16) * 4, col = (ticket / 16) * 128;
        unsigned start = col & ~255u, width = ff - start < 256 ? ff - start : 256;
        V packed[4] = {0};
        for (unsigned r = 0; r < 4; r++) {
            unsigned off = start * 64 + (m + r) * width + col - start;
            /* The fractional T1p5 centre exceeds the integer precision of
             * FP32 in a block. Round each projection in the reference order. */
            if (!relaxed && (j->delta[0] == 421 || j->delta[1] == 421)) {
                unsigned stamp = HAP_perf_get_pcycles();
                alpha[col / 128 * 64 + m + r] =
                    oxn_hvx_w8a8_replay_block(j, col, m + r, j->gate + off, sums + col / 128 * 64 + m + r);
                refined++;
                refine_cycles += (unsigned)HAP_perf_get_pcycles() - stamp;
                continue;
            }
            V g[4], u[4];
#pragma unroll
            for (unsigned l = 0; l < 128; l += 32) {
                g[l / 32] = *(const V *)(j->gate + off + l);
                u[l / 32] = *(const V *)(j->up + off + l);
            }
            if (relaxed) {
                oxn_hvx_w8a8_fitq_rotate(g, j->sign + ff / 8 + col / 8);
                oxn_hvx_w8a8_fitq_rotate(u, j->sign + 2 * ff / 8 + col / 8);
            } else {
                rotate_rounded(g, j->sign + ff / 8 + col / 8);
                rotate_rounded(u, j->sign + 2 * ff / 8 + col / 8);
            }
            /* Replay exceptional lanes and gates outside the vector exp range.
             * Qfloat can saturate instead of producing infinity. Allow headroom
             * for all seven butterfly stages before the normalization. */
            V bad = Q6_V_vzero();
            for (unsigned i = 0; i < 4; i++) {
                checked_input(g[i], &bad);
                checked_input(u[i], &bad);
                if (!relaxed) bad |= Q6_V_vand_QR(Q6_Q_vcmp_gt_VuwVuw(g[i], fp(-80)), -1);
                g[i] = swiglu(g[i], u[i], relaxed) ^ signs(j->sign + col / 8 + i * 4);
                V mag = g[i] & Q6_V_vsplat_R(0x7fffffff);
                bad |= Q6_V_vand_QR(Q6_Q_vcmp_gt_VuwVuw(mag, fp(__FLT_MAX__ / 128.f)), -1);
            }
            if (relaxed) oxn_hvx_w8a8_fitq_rotate(g, 0);
            else rotate_rounded(g, 0);
            V mx = Q6_V_vzero();
            for (unsigned i = 0; i < 4; i++)
                mx = Q6_Vw_vmax_VwVw(mx, g[i] & Q6_V_vsplat_R(0x7fffffff));
            for (unsigned i = 64; i >= 4; i /= 2) mx = Q6_Vw_vmax_VwVw(mx, Q6_V_vror_VR(mx, i));
            float max = __builtin_bit_cast(float, mx[0]);
            int replay = exceptional(bad) || !__builtin_isfinite(max);
            if (replay && !j->history) {
                /* T0 will reload this panel and retry with history. */
                j->refined[tid] = ~0u;
                return;
            }
            if (!replay && !(max >= 127.f * __FLT_MIN__)) {
                if (!relaxed)
                    for (unsigned l = 0; l < 128; l += 32) *(V *)(j->gate + off + l) = Q6_V_vzero();
                sums[col / 128 * 64 + m + r] = 0;
                alpha[col / 128 * 64 + m + r] = 0;
                continue;
            }
            float scale = replay ? 0 : max / 127.f, inv = replay ? 0 : 127.f / max;
            V sum = Q6_V_vzero(), err = Q6_V_vzero();
#pragma unroll
            for (unsigned l = 0; l < 128; l += 32) {
                V x = mul(g[l / 32], fp(inv));
                V q = Q6_Vw_equals_Vsf(add(x, fp(.5f) | (x & Q6_V_vsplat_R(0x80000000))));
                q = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(q, Q6_V_vsplat_R(-127)), Q6_V_vsplat_R(127));
                err = Q6_Vw_vmax_VwVw(err, sub(x, Q6_Vsf_equals_Vw(q)) & Q6_V_vsplat_R(0x7fffffff));
                sum += q;
                if (relaxed)
                    packed[l / 32] |= Q6_Vw_vasl_VwR(q & Q6_V_vsplat_R(255), 8 * r);
                else
                    *(V *)(j->gate + off + l) = q;
            }
            for (unsigned i = 64; i >= 4; i /= 2) sum += Q6_V_vror_VR(sum, i);
            for (unsigned i = 64; i >= 4; i /= 2) err = Q6_Vw_vmax_VwVw(err, Q6_V_vror_VR(err, i));
            /* The measured peak error nearly spans the original
             * half-step guard. Do not narrow it on fixture statistics. */
            if (replay || (!relaxed && !(__builtin_bit_cast(float, err[0]) <= .4999f))) {
                unsigned stamp = HAP_perf_get_pcycles();
                scale =
                    oxn_hvx_w8a8_replay_block(j, col, m + r, j->gate + off, sums + col / 128 * 64 + m + r);
                if (relaxed)
                    for (unsigned l = 0; l < 4; ++l)
                        packed[l] |= Q6_Vw_vasl_VwR(*(V *)(j->gate + off + 32 * l) & Q6_V_vsplat_R(255), 8 * r);
                refined++;
                refine_cycles += (unsigned)HAP_perf_get_pcycles() - stamp;
            } else
                sums[col / 128 * 64 + m + r] = sum[0];
            alpha[col / 128 * 64 + m + r] = scale;
        }
        if (relaxed) {
            for (unsigned l = 0; l < 4; ++l)
                *(V *)(j->panel + col * 64 + l * 2048 + m / 4 * 128) = packed[l] ^ Q6_V_vsplat_R(0x80808080);
            continue;
        }
        V *q = (V *)(j->gate + start * 64 + m * width + col - start);
        for (unsigned l = 0; l < 4; l++) {
            V lo = Q6_Vb_vshuffe_VbVb(q[l + width / 32], q[l]);
            V hi = Q6_Vb_vshuffe_VbVb(q[l + 3 * width / 32], q[l + 2 * width / 32]);
            *(V *)(j->panel + col * 64 + l * 2048 + m / 4 * 128) =
                Q6_Vh_vshuffe_VhVh(hi, lo) ^ Q6_V_vsplat_R(0x80808080);
        }
    }
    j->refined[tid] = refined;
    j->refine_cycles[tid] = refine_cycles;
}

/* Each worker interleaves two activation rows during FP32 to FP16 conversion. */
void oxn_hvx_w8a8_fitq_mid(void *ctx, uint32_t tid, uint32_t nw) {
    if (((struct fitq_mid *)ctx)->relaxed) fitq_mid(ctx, tid, nw, 1);
    else fitq_mid(ctx, tid, nw, 0);
}

void oxn_hvx_w8a8_bf16_act(void *ctx, uint32_t tid, uint32_t nw) {
    const struct bf16_job *j = ctx;
    const unsigned rows = j->rows, k = j->k;
    for (unsigned m = tid * 2; m < rows; m += 2 * nw) {
        const V *a = (const V *)(j->x + m * k);
        V *dst = (V *)(j->act + (m / 32) * 32 * k + (m % 32) * 32);
#pragma unroll 4
        for (unsigned i = 0; i < k / 32; i++) {
            V lo = Q6_Vqf32_vadd_VsfVsf(a[i], Q6_V_vzero());
            V hi = Q6_Vqf32_vadd_VsfVsf(a[i + k / 32], Q6_V_vzero());
            dst[i * 16] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(hi, lo));
        }
    }
}

/* HMX works on disjoint banks. Convert the next weight panel in place
 * and undo paired rows in the previous output in one pool submission. */
void oxn_hvx_w8a8_bf16_panel(void *ctx, uint32_t tid, uint32_t nw) {
    const struct bf16_job *j = ctx;
    const unsigned rows = j->rows, k = j->k;
    /* Snapshot the loop bounds before in-place vector stores. The
     * freestanding build cannot otherwise rule out aliasing with j. */
    const unsigned panels = j->panels;
    if (j->w) {
        V *tile = (V *)j->w;
#pragma unroll 4
        for (unsigned i = tid; i < panels * k / 2; i += nw) {
            V a = tile[i], z = Q6_V_vzero();
            V lo = Q6_Vqf32_vadd_VsfVsf(Q6_Vw_vasl_VwR(a, 16), z);
            V hi = Q6_Vqf32_vadd_VsfVsf(a & Q6_V_vsplat_R(0xffff0000), z);
            tile[i] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(hi, lo));
        }
    }
    if (j->out && j->linear) {
        /* Join adjacent 32-column tiles into contiguous row segments. */
        const V *out = (const V *)j->out;
        V *dst = (V *)j->linear;
        for (unsigned i = tid; i < rows / 2; i += nw)
            for (unsigned c = 0; c < panels; c += 2) {
                V a = Q6_Vh_vdeal_Vh(out[c * (rows / 2) + i]);
                V b = Q6_Vh_vdeal_Vh(out[(c + 1) * (rows / 2) + i]);
                HVX_VectorPair pair = Q6_W_vshuff_VVR(b, a, -64);
                dst[i * panels + c / 2] = Q6_V_lo_W(pair);
                dst[i * panels + (panels + c) / 2] = Q6_V_hi_W(pair);
            }
    } else if (j->out) {
        V *out = (V *)j->out;
        for (unsigned i = tid; i < panels * rows / 2; i += nw) out[i] = Q6_Vh_vdeal_Vh(out[i]);
    }
}

/* A 24-bit activation significand times an 8-bit BF16 significand
 * fits one word exactly. Normalize before the single RNE step. */
static inline V bf16_product(V a, V b, V *bad) {
    V product = Q6_Vw_vmpyie_VwVuh(fraction(a), Q6_Vuw_vlsr_VuwR(fraction(b), 16));
    V shift = Q6_Vuw_vcl0_Vuw(product);
    V ea = exponent(a), eb = exponent(b);
    V sig = Q6_Vw_vasl_VwVw(product, shift) & nonzero(ea) & nonzero(eb);
    return rounded(sig, ea + eb - Q6_V_vsplat_R(126) - shift, a ^ b, bad);
}

void oxn_hvx_w8a8_bf16(void *ctx, uint32_t tid, uint32_t nw) {
    struct bf16_job *j = ctx;
    const V mask = Q6_V_vsplat_R(0xffff0000);
    const V bytes = Q6_Vw_vmpyie_VwVuh(*(const V *)lanes, Q6_V_vsplat_R(0x0404));
    const V ctl = bytes | Q6_Vw_vasl_VwR(bytes, 16);
    if (j->mode == 1) {
        /* Reuse each weight vector across four independent accumulators.
         * Broadcast from registers so scalar VTCM loads cannot serialize
         * the worker threads at each K step. */
        for (unsigned m = tid * 4; m < j->rows; m += nw * 4) {
            V sums[4];
            for (unsigned k = 0; k < j->k; k += 32) {
                V rows[4];
#pragma unroll
                for (unsigned r = 0; r < 4; r++)
                    rows[r] = *(const V *)(j->x + (m + r) * j->k + k);
                for (unsigned i = 0; i < 32; i += 2) {
                    V pair = ((V *)j->w)[(k + i) / 2];
#pragma unroll
                    for (unsigned p = 0; p < 2; p++) {
                        V perm = ctl ^ Q6_Vb_vsplat_R((i + p) * 4);
                        V b = p ? pair & mask : Q6_Vw_vasl_VwR(pair, 16);
#pragma unroll
                        for (unsigned r = 0; r < 4; r++) {
                            V prod = Q6_Vqf32_vmpy_VsfVsf(Q6_V_vdelta_VV(rows[r], perm), b);
                            sums[r] = k || i || p ? Q6_Vqf32_vadd_Vqf32Vqf32(sums[r], prod) : prod;
                        }
                    }
                }
            }
#pragma unroll
            for (unsigned r = 0; r < 4; r++)
                ((V *)j->out)[m + r] = Q6_Vsf_equals_Vqf32(sums[r]);
        }
        return;
    }
    /* Exact panels are multiples of 32 rows. Preserve the increasing K
     * replay sequence and a separate exceptional-lane mask for each row. */
    for (unsigned m = tid * 4; m < j->rows; m += nw * 4) {
        V sum[4] = {0}, bad[4] = {0};
        for (unsigned k = 0; k < j->k; k += 32) {
            V rows[4];
#pragma unroll
            for (unsigned r = 0; r < 4; r++)
                rows[r] = *(const V *)(j->x + (m + r) * j->k + k);
            for (unsigned i = 0; i < 32; i += 2) {
                V pair = ((V *)j->w)[(k + i) / 2];
#pragma unroll
                for (unsigned p = 0; p < 2; p++) {
                    V perm = ctl ^ Q6_Vb_vsplat_R((i + p) * 4);
                    V b = p ? pair & mask : Q6_Vw_vasl_VwR(pair, 16);
                    V invalid = Q6_V_vzero();
                    checked_input(b, &invalid);
                    /* Two rows at a time keep the integer replay temporaries
                     * live for a shorter interval on v73. */
#pragma unroll 2
                    for (unsigned r = 0; r < 4; r++) {
                        V a = Q6_V_vdelta_VV(rows[r], perm);
                        bad[r] |= invalid;
                        checked_input(a, &bad[r]);
                        V prod = bf16_product(a, b, &bad[r]);
                        sum[r] = replay_add(sum[r], prod, &bad[r]);
                    }
                }
            }
        }
#pragma unroll
        for (unsigned r = 0; r < 4; r++)
            ((V *)j->out)[m + r] = sum[r] | bad[r];
    }
}
