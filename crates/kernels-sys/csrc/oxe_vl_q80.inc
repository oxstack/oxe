// oxe_vl_q80.inc: lane GEMV for Q8_0 4x8 (see oxe_vl.inc for the contract and the lane layout).
// Reference: ggml_gemv_q8_0_4x8_q8_0, NEON + DOTPROD branch (the one compiled with
// -march=armv8.6-a+dotprod+i8mm+fp16+bf16+nosve+nosme: __ARM_FEATURE_SVE undefined, so the SVE
// branch is out; the i8mm flag does not change this function). Per (lane, row r), per 32-weight
// block b, with isum = the exact int32 dot of the 32 weight codes of row r with the 32 activation
// codes of the lane, and d_w = f32(block_q8_0x4.d[r]), d_x = f32(block_q8_0.d) of the lane:
//     acc = vfmaq_f32(acc, f32(isum), d_x * d_w)      (acc starts at +0, blocks in order)
// The reference's vdotq/vpaddq integer tree is only an exact integer grouping of isum.
//
// Weight layout (block_q8_0x4): qs[32 k + 8 j + i] = code i of 8-group k of row j (k = 0..3).
// Per 8-group k, rows 2q and 2q+1 are the 16 contiguous bytes qs[32 k + 16 q ..], which is the
// W operand of vmmlaq_s32: W = [row 2q: 8 codes | row 2q+1: 8 codes]. The activation 8-group k of
// lane pair (a, b) is X = [a: qs[8 k ..] | b: qs[8 k ..]]. SMMLA then gives the 8-code dots
// [r.a, r.b, r'.a, r'.b] and summing the 4 groups gives the 32-code isum per (lane, row).
// Float side per (lane, row pair): prod = [d_w(r) d_x(a), d_w(r) d_x(b), d_w(r') d_x(a), d_w(r') d_x(b)]
// computed as vmulq_f32(xd, wd) with xd = [d_a, d_b, d_a, d_b] (same operand order as the
// reference's vmulq_f32(vcvt(ad), vcvt(bd))), then one vfmaq_f32 per block.

namespace {

// Dedicated 1-lane Q8_0 4x8 GEMV: K-tiles hoisted duplicated 8-byte activation pairs + f16->f32
// scales in strips of MAX_PRE_NB blocks (<= 8.5 KiB in L1), uses 8 SDOT + 1 VPADD per
// block_q8_0x4 (half the MACs of self-paired SMMLA), streams cold weights 4 blocks (~544 B) ahead
// via PRFM PLDL1STRM, and is bit-identical to ggml_gemv_q8_0_4x8_q8_0 for all K.
static void oxe_vl_q80_1lane_impl(int n, float * s0, const void * vx, const void * vy0, int nc) {
    const int          nb = n / QK8_0;
    const int          ng = nc / 4;
    if (ng <= 0 || nb <= 0) {
        return;
    }
    const int32x4_t      vz     = vdupq_n_s32(0);
    const block_q8_0 *   y0     = (const block_q8_0 *) vy0;
    const block_q8_0x4 * w_base = (const block_q8_0x4 *) vx;

    constexpr int MAX_PRE_NB = 128;
    alignas(64) int8_t q8_pre[MAX_PRE_NB][4][16];
    alignas(64) float  xd_pre[MAX_PRE_NB];

    for (int b0 = 0; b0 < nb; b0 += MAX_PRE_NB) {
        const int tile_nb = (b0 + MAX_PRE_NB <= nb) ? MAX_PRE_NB : (nb - b0);
        for (int bt = 0; bt < tile_nb; bt++) {
            const int b = b0 + bt;
            __fp16 dh;
            memcpy(&dh, &y0[b].d, 2);
            xd_pre[bt] = (float) dh;
            const int8_t * qb = y0[b].qs;
            for (int k = 0; k < 4; k++) {
                vst1q_s8(q8_pre[bt][k], vreinterpretq_s8_s64(vld1q_dup_s64((const int64_t *) (qb + 8 * k))));
            }
        }
        for (int p = 1; p < 4 && p < tile_nb; p++) {
            oxe_vl_prfm_block_strm<sizeof(block_q8_0x4), 128>(w_base + b0 + p);
        }
        for (int x = 0; x < ng; x++) {
            const block_q8_0x4 * w = w_base + (size_t) x * nb + b0;
            float32x4_t acc = (b0 == 0) ? vdupq_n_f32(0) : vld1q_f32(s0 + 4 * x);
            for (int bt = 0; bt < tile_nb; bt++) {
                if (bt + 4 < tile_nb) {
                    oxe_vl_prfm_block_strm<sizeof(block_q8_0x4), 128>(w + bt + 4);
                } else if (x + 1 < ng) {
                    const int spill = bt + 4 - tile_nb;
                    if (spill < tile_nb) {
                        oxe_vl_prfm_block_strm<sizeof(block_q8_0x4), 128>(w_base + (size_t) (x + 1) * nb + b0 + spill);
                    }
                }
                const int8x16_t   x0 = vld1q_s8(q8_pre[bt][0]);
                const int8x16_t   x1 = vld1q_s8(q8_pre[bt][1]);
                const int8x16_t   x2 = vld1q_s8(q8_pre[bt][2]);
                const int8x16_t   x3 = vld1q_s8(q8_pre[bt][3]);
                const float32x4_t xd = vdupq_n_f32(xd_pre[bt]);

                const int8_t * qs = w[bt].qs;
                int32x4_t d01 = vdotq_s32(vz,  vld1q_s8(qs +   0), x0);
                int32x4_t d23 = vdotq_s32(vz,  vld1q_s8(qs +  16), x0);
                d01           = vdotq_s32(d01, vld1q_s8(qs +  32), x1);
                d23           = vdotq_s32(d23, vld1q_s8(qs +  48), x1);
                d01           = vdotq_s32(d01, vld1q_s8(qs +  64), x2);
                d23           = vdotq_s32(d23, vld1q_s8(qs +  80), x2);
                d01           = vdotq_s32(d01, vld1q_s8(qs +  96), x3);
                d23           = vdotq_s32(d23, vld1q_s8(qs + 112), x3);

                const int32x4_t   isum = vpaddq_s32(d01, d23);
                const float32x4_t wd   = vcvt_f32_f16(vld1_f16((const __fp16 *) w[bt].d));
                const float32x4_t prod = vmulq_f32(xd, wd);
                acc                    = vfmaq_f32(acc, vcvtq_f32_s32(isum), prod);
            }
            vst1q_f32(s0 + 4 * x, acc);
        }
    }
}

template <int NP>
static void oxe_vl_q80_run(int n, float * const * s, const void * vx, const void * const * vy, int nl, int nc) {
    const int nb = n / QK8_0;
    const int ng = nc / 4;
    if (ng <= 0 || nb <= 0) {
        return;
    }
    const block_q8_0 * ya[NP];
    const block_q8_0 * yb[NP];
    float *            oa[NP];
    float *            ob[NP];
    for (int p = 0; p < NP; p++) {
        const int la = 2 * p, lb = 2 * p + 1;
        ya[p] = (const block_q8_0 *) vy[la];
        yb[p] = (const block_q8_0 *) vy[lb < nl ? lb : la];
        oa[p] = s[la];
        ob[p] = lb < nl ? s[lb] : nullptr;
    }
    // K-tile activation-pair interleaving + FP16->FP32 scale zips in strips of MAX_PRE_NB blocks
    // (<= 40 KiB L1D-resident at NP=4), eliminating redundant per-row-group packing for K > 4096
    // while preserving the exact sequential FP32 accumulation order across blocks b = 0..nb-1.
    constexpr int MAX_PRE_NB = 128;
    alignas(64) int8_t      x_pre[MAX_PRE_NB][NP][4][16];
    alignas(64) float32x4_t xd_pre[MAX_PRE_NB][NP];
    const block_q8_0x4 * w_base = (const block_q8_0x4 *) vx;

    for (int b0 = 0; b0 < nb; b0 += MAX_PRE_NB) {
        const int tile_nb = (b0 + MAX_PRE_NB <= nb) ? MAX_PRE_NB : (nb - b0);
        for (int bt = 0; bt < tile_nb; bt++) {
            const int b = b0 + bt;
            for (int p = 0; p < NP; p++) {
                const float32x4_t dA = vcvt_f32_f16(vld1_dup_f16((const __fp16 *) &ya[p][b].d));
                const float32x4_t dB = vcvt_f32_f16(vld1_dup_f16((const __fp16 *) &yb[p][b].d));
                xd_pre[bt][p]        = vzip1q_f32(dA, dB);   // [d_a, d_b, d_a, d_b]
                for (int k = 0; k < 4; k++) {
                    vst1q_s8(x_pre[bt][p][k], oxe_vl_x(ya[p][b].qs + 8 * k, yb[p][b].qs + 8 * k));
                }
            }
        }
        for (int pr = 1; pr < 4 && pr < tile_nb; pr++) {
            oxe_vl_prfm_block_strm<sizeof(block_q8_0x4), 128>(w_base + b0 + pr);
        }
        for (int x = 0; x < ng; x++) {
            const block_q8_0x4 * w = w_base + (size_t) x * nb + b0;
            float32x4_t accf[NP][2];
            if (b0 == 0) {
                for (int p = 0; p < NP; p++) {
                    accf[p][0] = vdupq_n_f32(0);
                    accf[p][1] = vdupq_n_f32(0);
                }
            } else {
                for (int p = 0; p < NP; p++) {
                    const float32x4_t va = vld1q_f32(oa[p] + 4 * x);
                    const float32x4_t vb = ob[p] ? vld1q_f32(ob[p] + 4 * x) : va;
                    accf[p][0] = vzip1q_f32(va, vb);
                    accf[p][1] = vzip2q_f32(va, vb);
                }
            }
            for (int bt = 0; bt < tile_nb; bt++) {
                if (bt + 4 < tile_nb) {
                    oxe_vl_prfm_block_strm<sizeof(block_q8_0x4), 128>(w + bt + 4);
                } else if (x + 1 < ng) {
                    const int spill = bt + 4 - tile_nb;
                    if (spill < tile_nb) {
                        oxe_vl_prfm_block_strm<sizeof(block_q8_0x4), 128>(w_base + (size_t) (x + 1) * nb + b0 + spill);
                    }
                }
                const float32x4_t wd0    = vcvt_f32_f16(vld1_f16((const __fp16 *) w[bt].d));
                const float32x4_t wdq[2] = { oxe_vl_rr_lo(wd0), oxe_vl_rr_hi(wd0) };
                int8x16_t         W[2][4];
                for (int q = 0; q < 2; q++) {
                    for (int k = 0; k < 4; k++) {
                        W[q][k] = vld1q_s8(w[bt].qs + 32 * k + 16 * q);
                    }
                }
                for (int p = 0; p < NP; p++) {
                    const float32x4_t xd = xd_pre[bt][p];
                    const int8x16_t   x0 = vld1q_s8(x_pre[bt][p][0]);
                    const int8x16_t   x1 = vld1q_s8(x_pre[bt][p][1]);
                    const int8x16_t   x2 = vld1q_s8(x_pre[bt][p][2]);
                    const int8x16_t   x3 = vld1q_s8(x_pre[bt][p][3]);
                    for (int q = 0; q < 2; q++) {
                        int32x4_t isum = vmmlaq_s32(vdupq_n_s32(0), W[q][0], x0);
                        isum           = vmmlaq_s32(isum, W[q][1], x1);
                        isum           = vmmlaq_s32(isum, W[q][2], x2);
                        isum           = vmmlaq_s32(isum, W[q][3], x3);
                        const float32x4_t prod = vmulq_f32(xd, wdq[q]);
                        accf[p][q]             = vfmaq_f32(accf[p][q], vcvtq_f32_s32(isum), prod);
                    }
                }
            }
            // f[q] = [r(2q).a, r(2q).b, r(2q+1).a, r(2q+1).b]
            for (int p = 0; p < NP; p++) {
                vst1q_f32(oa[p] + 4 * x, vuzp1q_f32(accf[p][0], accf[p][1]));
                if (ob[p]) {
                    vst1q_f32(ob[p] + 4 * x, vuzp2q_f32(accf[p][0], accf[p][1]));
                }
            }
        }
    }
}

}  // namespace

static void oxe_vl_gemv_q8_0(int n, float * const * s, const void * vx, const void * const * vy, int nl, int nc) {
    if (nl == 1) {
        oxe_vl_q80_1lane_impl(n, s[0], vx, vy[0], nc);
    } else if (nl <= 2) {
        oxe_vl_q80_run<1>(n, s, vx, vy, nl, nc);
    } else if (nl <= 4) {
        oxe_vl_q80_run<2>(n, s, vx, vy, nl, nc);
    } else if (nl <= 6) {
        oxe_vl_q80_run<3>(n, s, vx, vy, nl, nc);
    } else {
        oxe_vl_q80_run<4>(n, s, vx, vy, nl, nc);
    }
}
