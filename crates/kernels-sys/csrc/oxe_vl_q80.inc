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

#ifdef KERNELS_SYS_Q4K_ASM
#include "oxe_vl_q80_asm.inc"
#else
namespace {

// Dedicated 1-lane Q8_0 4x8 GEMV: hoists duplicated 8-byte activation pairs + f16->f32 scales
// once per call (<= 10 KiB in L1 for K <= 4096; noinline large-K split up to K <= 12288 / nb <= 384
// with zero stack bloat on nb <= 128), uses 8 SDOT + 1 VPADD per block_q8_0x4 (half the MACs of
// self-paired SMMLA), streams cold weights 4 blocks ahead via PRFM PLDL1STRM, and is bit-identical
// to ggml_gemv_q8_0_4x8_q8_0.
template <int MAX_PRE_NB, bool USE_PRE>
OXE_VL_INLINE void oxe_vl_q80_1lane_body(int n, float * s0, const void * vx, const void * vy0, int nc) {
    const int          nb = n / QK8_0;
    const int32x4_t    vz = vdupq_n_s32(0);
    const block_q8_0 * y0 = (const block_q8_0 *) vy0;

    struct EmptyPre {};
    struct HoistedPre {
        alignas(64) int8_t q8[MAX_PRE_NB][4][16];
        alignas(64) float  xd[MAX_PRE_NB];
    };
    typename std::conditional<USE_PRE, HoistedPre, EmptyPre>::type pre;
    if constexpr (USE_PRE) {
        for (int b = 0; b < nb; b++) {
            __fp16 dh;
            memcpy(&dh, &y0[b].d, 2);
            pre.xd[b] = (float) dh;
            const int8_t * qb = y0[b].qs;
            for (int k = 0; k < 4; k++) {
                vst1q_s8(pre.q8[b][k], vreinterpretq_s8_s64(vld1q_dup_s64((const int64_t *) (qb + 8 * k))));
            }
        }
    }

    const int ng = nc / 4;
    const block_q8_0x4 * w_base = (const block_q8_0x4 *) vx;
    const size_t total_blocks = (size_t) ng * nb;
    for (size_t p = 1; p < 4 && p < total_blocks; p++) {
        oxe_vl_prfm_block_strm<sizeof(block_q8_0x4), 128>(w_base + p);
    }
    for (int x = 0; x < ng; x++) {
        const block_q8_0x4 * w = w_base + (size_t) x * nb;
        float32x4_t acc = vdupq_n_f32(0);
        for (int b = 0; b < nb; b++) {
            const size_t idx = (size_t) x * nb + b;
            if (idx + 4 < total_blocks) {
                oxe_vl_prfm_block_strm<sizeof(block_q8_0x4), 128>(w_base + idx + 4);
            }
            int8x16_t x0, x1, x2, x3;
            float32x4_t xd;
            if constexpr (USE_PRE) {
                x0 = vld1q_s8(pre.q8[b][0]);
                x1 = vld1q_s8(pre.q8[b][1]);
                x2 = vld1q_s8(pre.q8[b][2]);
                x3 = vld1q_s8(pre.q8[b][3]);
                xd = vdupq_n_f32(pre.xd[b]);
            } else {
                const int8_t * qb = y0[b].qs;
                x0 = vreinterpretq_s8_s64(vld1q_dup_s64((const int64_t *) (qb +  0)));
                x1 = vreinterpretq_s8_s64(vld1q_dup_s64((const int64_t *) (qb +  8)));
                x2 = vreinterpretq_s8_s64(vld1q_dup_s64((const int64_t *) (qb + 16)));
                x3 = vreinterpretq_s8_s64(vld1q_dup_s64((const int64_t *) (qb + 24)));
                xd = vcvt_f32_f16(vld1_dup_f16((const __fp16 *) &y0[b].d));
            }
            const int8_t * qs = w[b].qs;
            int32x4_t d01 = vdotq_s32(vz,  vld1q_s8(qs +   0), x0);
            int32x4_t d23 = vdotq_s32(vz,  vld1q_s8(qs +  16), x0);
            d01           = vdotq_s32(d01, vld1q_s8(qs +  32), x1);
            d23           = vdotq_s32(d23, vld1q_s8(qs +  48), x1);
            d01           = vdotq_s32(d01, vld1q_s8(qs +  64), x2);
            d23           = vdotq_s32(d23, vld1q_s8(qs +  80), x2);
            d01           = vdotq_s32(d01, vld1q_s8(qs +  96), x3);
            d23           = vdotq_s32(d23, vld1q_s8(qs + 112), x3);

            const int32x4_t   isum = vpaddq_s32(d01, d23);
            const float32x4_t wd   = vcvt_f32_f16(vld1_f16((const __fp16 *) w[b].d));
            const float32x4_t prod = vmulq_f32(xd, wd);
            acc                    = vfmaq_f32(acc, vcvtq_f32_s32(isum), prod);
        }
        vst1q_f32(s0 + 4 * x, acc);
    }
}

static __attribute__((noinline)) void oxe_vl_q80_1lane_small(int n, float * s0, const void * vx, const void * vy0, int nc) {
    oxe_vl_q80_1lane_body<128, true>(n, s0, vx, vy0, nc);
}

static __attribute__((noinline)) void oxe_vl_q80_1lane_large_k(int n, float * s0, const void * vx, const void * vy0, int nc) {
    oxe_vl_q80_1lane_body<384, true>(n, s0, vx, vy0, nc);
}

static __attribute__((noinline)) void oxe_vl_q80_1lane_fallback(int n, float * s0, const void * vx, const void * vy0, int nc) {
    oxe_vl_q80_1lane_body<1, false>(n, s0, vx, vy0, nc);
}

static void oxe_vl_q80_1lane_impl(int n, float * s0, const void * vx, const void * vy0, int nc) {
    const int nb = n / QK8_0;
    if (nb <= 128) {
        oxe_vl_q80_1lane_small(n, s0, vx, vy0, nc);
    } else if (nb <= 384) {
        oxe_vl_q80_1lane_large_k(n, s0, vx, vy0, nc);
    } else {
        oxe_vl_forbid_fallback("oxe_vl_q80_1lane_fallback");
        oxe_vl_q80_1lane_fallback(n, s0, vx, vy0, nc);
    }
}

template <int NP, int MAX_PRE_NB>
OXE_VL_INLINE void oxe_vl_q80_run_pre(int n, float * const * s, const void * vx, const void * const * vy, int nl, int nc) {
    const int nb = n / QK8_0;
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
    alignas(64) int8_t      x_pre[MAX_PRE_NB][NP][4][16];
    alignas(64) float32x4_t xd_pre[MAX_PRE_NB][NP];
    for (int b = 0; b < nb; b++) {
        for (int p = 0; p < NP; p++) {
            const float32x4_t dA = vcvt_f32_f16(vld1_dup_f16((const __fp16 *) &ya[p][b].d));
            const float32x4_t dB = vcvt_f32_f16(vld1_dup_f16((const __fp16 *) &yb[p][b].d));
            xd_pre[b][p]         = vzip1q_f32(dA, dB);   // [d_a, d_b, d_a, d_b]
            for (int k = 0; k < 4; k++) {
                vst1q_s8(x_pre[b][p][k], oxe_vl_x(ya[p][b].qs + 8 * k, yb[p][b].qs + 8 * k));
            }
        }
    }
    const int ng = nc / 4;
    const block_q8_0x4 * w_base = (const block_q8_0x4 *) vx;
    const size_t total_blocks = (size_t) ng * nb;
    for (size_t pr = 1; pr < 4 && pr < total_blocks; pr++) {
        oxe_vl_prfm_block_strm<sizeof(block_q8_0x4), 128>(w_base + pr);
    }
    constexpr bool ACCF_IN_MEM = (NP >= 5);
    for (int x = 0; x < ng; x++) {
        const block_q8_0x4 * w = w_base + (size_t) x * nb;
        float32x4_t accf[!ACCF_IN_MEM ? NP : 1][2];
        alignas(64) float accf_mem[ACCF_IN_MEM ? NP : 1][2][4];
        if constexpr (ACCF_IN_MEM) {
            for (int p = 0; p < NP; p++) {
                vst1q_f32(accf_mem[p][0], vdupq_n_f32(0));
                vst1q_f32(accf_mem[p][1], vdupq_n_f32(0));
            }
        } else {
            for (int p = 0; p < NP; p++) {
                accf[p][0] = vdupq_n_f32(0);
                accf[p][1] = vdupq_n_f32(0);
            }
        }
        for (int b = 0; b < nb; b++) {
            const size_t idx = (size_t) x * nb + b;
            if (idx + 4 < total_blocks) {
                oxe_vl_prfm_block_strm<sizeof(block_q8_0x4), 128>(w_base + idx + 4);
            }
            if constexpr (ACCF_IN_MEM) {
                asm volatile("" : "+m"(accf_mem));
            }
            const float32x4_t wd0    = vcvt_f32_f16(vld1_f16((const __fp16 *) w[b].d));
            const float32x4_t wdq[2] = { oxe_vl_rr_lo(wd0), oxe_vl_rr_hi(wd0) };
            int8x16_t         W[2][4];
            for (int q = 0; q < 2; q++) {
                for (int k = 0; k < 4; k++) {
                    W[q][k] = vld1q_s8(w[b].qs + 32 * k + 16 * q);
                }
            }
            for (int p = 0; p < NP; p++) {
                const float32x4_t xd = xd_pre[b][p];
                const int8x16_t   x0 = vld1q_s8(x_pre[b][p][0]);
                const int8x16_t   x1 = vld1q_s8(x_pre[b][p][1]);
                const int8x16_t   x2 = vld1q_s8(x_pre[b][p][2]);
                const int8x16_t   x3 = vld1q_s8(x_pre[b][p][3]);
                for (int q = 0; q < 2; q++) {
#ifdef M1_PACKED_TILES
                    // Accumulate all four 8-code groups before the horizontal
                    // fold. Each half holds two exact partial sums per lane.
                    int32x4_t lo = vdupq_n_s32(0), hi = vdupq_n_s32(0);
                    auto dot = [&](int k, int8x16_t x) {
                        const auto w = vreinterpretq_s64_s8(W[q][k]);
                        lo = vdotq_s32(lo, vreinterpretq_s8_s64(vdupq_laneq_s64(w, 0)), x);
                        hi = vdotq_s32(hi, vreinterpretq_s8_s64(vdupq_laneq_s64(w, 1)), x);
                    };
                    dot(0, x0);
                    dot(1, x1);
                    dot(2, x2);
                    dot(3, x3);
                    const int32x4_t isum = vpaddq_s32(lo, hi);
#else
                    int32x4_t isum = vmmlaq_s32(vdupq_n_s32(0), W[q][0], x0);
                    isum           = vmmlaq_s32(isum, W[q][1], x1);
                    isum           = vmmlaq_s32(isum, W[q][2], x2);
                    isum           = vmmlaq_s32(isum, W[q][3], x3);
#endif
                    const float32x4_t prod = vmulq_f32(xd, wdq[q]);
                    if constexpr (ACCF_IN_MEM) {
                        float32x4_t a = vld1q_f32(accf_mem[p][q]);
                        a             = vfmaq_f32(a, vcvtq_f32_s32(isum), prod);
                        vst1q_f32(accf_mem[p][q], a);
                    } else {
                        accf[p][q] = vfmaq_f32(accf[p][q], vcvtq_f32_s32(isum), prod);
                    }
                }
            }
        }
        for (int p = 0; p < NP; p++) {
            float32x4_t a0, a1;
            if constexpr (ACCF_IN_MEM) {
                a0 = vld1q_f32(accf_mem[p][0]);
                a1 = vld1q_f32(accf_mem[p][1]);
            } else {
                a0 = accf[p][0];
                a1 = accf[p][1];
            }
            vst1q_f32(oa[p] + 4 * x, vuzp1q_f32(a0, a1));
            if (ob[p]) {
                vst1q_f32(ob[p] + 4 * x, vuzp2q_f32(a0, a1));
            }
        }
    }
}

template <int NP>
static __attribute__((noinline)) void oxe_vl_q80_run_small(int n, float * const * s, const void * vx, const void * const * vy, int nl, int nc) {
    oxe_vl_q80_run_pre<NP, 128>(n, s, vx, vy, nl, nc);
}

template <int NP>
static __attribute__((noinline)) void oxe_vl_q80_run_large_k(int n, float * const * s, const void * vx, const void * const * vy, int nl, int nc) {
    oxe_vl_q80_run_pre<NP, 384>(n, s, vx, vy, nl, nc);
}

template <int NP>
static __attribute__((noinline)) void oxe_vl_q80_run_fallback(int n, float * const * s, const void * vx, const void * const * vy, int nl, int nc) {
    const int nb = n / QK8_0;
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
    const int ng = nc / 4;
    const block_q8_0x4 * w_base = (const block_q8_0x4 *) vx;
    const size_t total_blocks = (size_t) ng * nb;
    for (size_t pr = 1; pr < 4 && pr < total_blocks; pr++) {
        oxe_vl_prfm_block_strm<sizeof(block_q8_0x4), 128>(w_base + pr);
    }
    constexpr bool ACCF_IN_MEM = (NP >= 5);
    for (int x = 0; x < ng; x++) {
        const block_q8_0x4 * w = w_base + (size_t) x * nb;
        float32x4_t accf[!ACCF_IN_MEM ? NP : 1][2];
        alignas(64) float accf_mem[ACCF_IN_MEM ? NP : 1][2][4];
        if constexpr (ACCF_IN_MEM) {
            for (int p = 0; p < NP; p++) {
                vst1q_f32(accf_mem[p][0], vdupq_n_f32(0));
                vst1q_f32(accf_mem[p][1], vdupq_n_f32(0));
            }
        } else {
            for (int p = 0; p < NP; p++) {
                accf[p][0] = vdupq_n_f32(0);
                accf[p][1] = vdupq_n_f32(0);
            }
        }
        for (int b = 0; b < nb; b++) {
            const size_t idx = (size_t) x * nb + b;
            if (idx + 4 < total_blocks) {
                oxe_vl_prfm_block_strm<sizeof(block_q8_0x4), 128>(w_base + idx + 4);
            }
            if constexpr (ACCF_IN_MEM) {
                asm volatile("" : "+m"(accf_mem));
            }
            // weight side, shared by all lane pairs: d of rows 0..3, codes of rows (2q, 2q+1) per group k
            const float32x4_t wd0 = vcvt_f32_f16(vld1_f16((const __fp16 *) w[b].d));
            const float32x4_t wdq[2] = { oxe_vl_rr_lo(wd0), oxe_vl_rr_hi(wd0) };
            int8x16_t         W[2][4];
            for (int q = 0; q < 2; q++) {
                for (int k = 0; k < 4; k++) {
                    W[q][k] = vld1q_s8(w[b].qs + 32 * k + 16 * q);
                }
            }
            for (int p = 0; p < NP; p++) {
                // activation side of lane pair p
                const float32x4_t dA = vcvt_f32_f16(vld1_dup_f16((const __fp16 *) &ya[p][b].d));
                const float32x4_t dB = vcvt_f32_f16(vld1_dup_f16((const __fp16 *) &yb[p][b].d));
                const float32x4_t xd = vzip1q_f32(dA, dB);   // [d_a, d_b, d_a, d_b]
                int8x16_t X[4];
                for (int k = 0; k < 4; k++) {
                    X[k] = oxe_vl_x(ya[p][b].qs + 8 * k, yb[p][b].qs + 8 * k);
                }
                for (int q = 0; q < 2; q++) {
                    int32x4_t isum = vdupq_n_s32(0);
                    for (int k = 0; k < 4; k++) {
                        isum = vmmlaq_s32(isum, W[q][k], X[k]);
                    }
                    const float32x4_t prod = vmulq_f32(xd, wdq[q]);
                    if constexpr (ACCF_IN_MEM) {
                        float32x4_t a = vld1q_f32(accf_mem[p][q]);
                        a             = vfmaq_f32(a, vcvtq_f32_s32(isum), prod);
                        vst1q_f32(accf_mem[p][q], a);
                    } else {
                        accf[p][q] = vfmaq_f32(accf[p][q], vcvtq_f32_s32(isum), prod);
                    }
                }
            }
        }
        // f[q] = [r(2q).a, r(2q).b, r(2q+1).a, r(2q+1).b]
        for (int p = 0; p < NP; p++) {
            float32x4_t a0, a1;
            if constexpr (ACCF_IN_MEM) {
                a0 = vld1q_f32(accf_mem[p][0]);
                a1 = vld1q_f32(accf_mem[p][1]);
            } else {
                a0 = accf[p][0];
                a1 = accf[p][1];
            }
            vst1q_f32(oa[p] + 4 * x, vuzp1q_f32(a0, a1));
            if (ob[p]) {
                vst1q_f32(ob[p] + 4 * x, vuzp2q_f32(a0, a1));
            }
        }
    }
}

template <int NP>
static void oxe_vl_q80_run(int n, float * const * s, const void * vx, const void * const * vy, int nl, int nc) {
    const int nb = n / QK8_0;
    if (nb <= 128) {
        oxe_vl_q80_run_small<NP>(n, s, vx, vy, nl, nc);
    } else if (nb <= 384) {
        oxe_vl_q80_run_large_k<NP>(n, s, vx, vy, nl, nc);
    } else {
        oxe_vl_forbid_fallback("oxe_vl_q80_run_fallback");
        oxe_vl_q80_run_fallback<NP>(n, s, vx, vy, nl, nc);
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
    } else if (nl <= 8) {
        oxe_vl_q80_run<4>(n, s, vx, vy, nl, nc);
    } else if (nl <= 10) {
        oxe_vl_q80_run<5>(n, s, vx, vy, nl, nc);
    } else if (nl <= 12) {
        oxe_vl_q80_run<6>(n, s, vx, vy, nl, nc);
    } else if (nl <= 14) {
        oxe_vl_q80_run<7>(n, s, vx, vy, nl, nc);
    } else {
        oxe_vl_q80_run<8>(n, s, vx, vy, nl, nc);
    }
}
#endif  // KERNELS_SYS_Q4K_ASM
