#include "oxe_vl_pairs_asm.inc"

#ifdef KERNELS_SYS_WAVE2
extern "C" void oxe_w6_q80_eight(const void *, const void *, float *, int, const void *);
extern "C" void oxe_w6_q80_one(const void *, const void *, float *, int);
extern "C" void oxe_w6_q80_four(const void *, const void *, float *const *, int, int);
extern "C" void oxe_w4_decode8(const void *, const float *, const void *, float *, int, int);
#endif
namespace {
static_assert(sizeof(block_q8_0x4) == 136 && sizeof(block_q8_0) == 34);

// Hoist repeated activation broadcasts for long row scans. Keep the scratch
// out of the direct tail frame, bounded to 10 KiB even for large K.
#ifdef KERNELS_SYS_WAVE2
static __attribute__((noinline)) void oxe_vl_q80_decode_pre(
        const block_q8_0x4 *w, const block_q8_0 *y, float *s, int nb, int panels, bool wave6 = false) {
    if (wave6) {
        struct Activation { int8x16_t q[4]; float32x4_t d; };
        static_assert(sizeof(Activation) == 80);
        Activation a[128];
        for (int b = 0; b < nb; ++b) {
            oxe_vl_pack2(a[b].q, y[b].qs, y[b].qs);
            oxe_vl_pack2(a[b].q + 2, y[b].qs + 16, y[b].qs + 16);
            a[b].d = vcvt_f32_f16(vld1_dup_f16((const __fp16 *)&y[b].d));
        }
        int x = 0;
        for (; panels <= 64 && x + 1 < panels; x += 2) {
            const auto *base = w + size_t(x) * nb;
            oxe_w6_q80_eight(base, a, s + 4 * x, nb, base + nb);
        }
        for (; x < panels; ++x) oxe_w6_q80_one(w + size_t(x) * nb, a, s + 4 * x, nb);
        return;
    }
    alignas(64) int8x16_t q[128][4];
    alignas(64) float scales[128];
    for (int b = 0; b < nb; ++b) {
        oxe_vl_pack2(q[b], y[b].qs, y[b].qs);
        oxe_vl_pack2(q[b] + 2, y[b].qs + 16, y[b].qs + 16);
        __fp16 scale;
        memcpy(&scale, &y[b].d, sizeof(scale));
        scales[b] = (float)scale;
    }
    oxe_w4_decode8(w, scales, q, s, nb, panels);
}
#endif
static void oxe_vl_q80_1lane_impl(int n, float *s, const void *vx, const void *vy, int nc) {
    if (n < QK8_0) return oxe_vl_zero(&s, 1, nc/4*4);
    const int nb = n / QK8_0;
#ifdef KERNELS_SYS_WAVE2
    if (nb <= 128 && (nb & 1) == 0 && nc >= 8) {
        oxe_vl_q80_decode_pre((const block_q8_0x4 *)vx, (const block_q8_0 *)vy, s, nb, nc/4);
        return;
    }
#endif
    for (int x = 0; x < nc / 4; ++x) {
        const auto *w = (const block_q8_0x4 *)vx + size_t(x) * nb;
        const auto *a = (const block_q8_0 *)vy;
        int count = nb;
        float32x4_t sum;
        asm volatile(R"(
            movi %0.4s, #0
        1:
            ldr d0, [%[w]], #8
            ld1r {v1.4h}, [%[a]], #2
            ldp q2, q3, [%[w]]
            ldp q4, q5, [%[w], #32]
            ld1r {v6.2d}, [%[a]], #8
            ld1r {v7.2d}, [%[a]], #8
            movi v16.4s, #0
            movi v17.4s, #0
            fcvtl v0.4s, v0.4h
            fcvtl v1.4s, v1.4h
            sdot v16.4s, v2.16b, v6.16b
            sdot v17.4s, v3.16b, v6.16b
            ldp q2, q3, [%[w], #64]
            ld1r {v6.2d}, [%[a]], #8
            sdot v16.4s, v4.16b, v7.16b
            sdot v17.4s, v5.16b, v7.16b
            ldp q4, q5, [%[w], #96]
            ld1r {v7.2d}, [%[a]], #8
            fmul v0.4s, v1.4s, v0.4s
            sdot v16.4s, v2.16b, v6.16b
            sdot v17.4s, v3.16b, v6.16b
            prfm pldl1strm, [%[w], #536]
            prfm pldl1strm, [%[w], #664]
            sdot v16.4s, v4.16b, v7.16b
            sdot v17.4s, v5.16b, v7.16b
            add %[w], %[w], #128
            addp v16.4s, v16.4s, v17.4s
            subs %w[count], %w[count], #1
            scvtf v16.4s, v16.4s
            fmla %0.4s, v16.4s, v0.4s
            b.ne 1b
        )" : "=&w"(sum), [w] "+&r"(w), [a] "+&r"(a), [count] "+&r"(count)
           : : "v0","v1","v2","v3","v4","v5","v6","v7","v16","v17","memory","cc");
        vst1q_f32(s + 4*x, sum);
    }
}

#ifdef KERNELS_SYS_WAVE14
extern "C" void oxe_w14_q80_four(int, float *const *, const void *, const void *, int);
extern "C" void oxe_w14_q80_eight(int, float *const *, const void *, const void *, int);
#endif

#ifdef KERNELS_SYS_WAVE14
using Q80Stream = void(int, float *const *, const void *, const void *const *, int);
extern "C" Q80Stream oxe_w14_q80_1lane, oxe_w14_q80_2lane, oxe_w14_q80_3lane, oxe_w14_q80_4lane,
                     oxe_w14_q80_5lane, oxe_w14_q80_6lane, oxe_w14_q80_7lane, oxe_w14_q80_8lane;
#ifdef __linux__
extern "C" Q80Stream oxe_w14_q80_1lane_oryon, oxe_w14_q80_2lane_oryon, oxe_w14_q80_3lane_oryon,
                     oxe_w14_q80_4lane_oryon, oxe_w14_q80_5lane_oryon, oxe_w14_q80_6lane_oryon,
                     oxe_w14_q80_7lane_oryon, oxe_w14_q80_8lane_oryon;
#endif
#endif

// Full packs 128 blocks for two or four pairs (20 or 40 KiB). Keeping
// the whole reduction in one tile avoids a second pass over the panels.
template<int NP, bool Wave6 = false, bool Full = false>
static __attribute__((noinline)) void oxe_vl_q80_run(int n, float *const *s, const void *vx,
                                                     const void *const *vy, int nl, int nc) {
    constexpr int tile = Full ? 128 : 64;
    struct Pair { int8x16_t x[4]; float32x4_t d; };
    static_assert(sizeof(Pair) == 80);
    static_assert(tile * NP * sizeof(Pair) <= 40 * 1024);
    Pair pre[tile][NP];
    const int nb = n / QK8_0;
    for (int start = 0; start < nb; start += tile) {
        int len = nb - start < tile ? nb - start : tile;
        for (int b = 0; b < len; ++b) {
            for (int p = 0; p < NP; ++p) {
                const auto &a = ((const block_q8_0 *)vy[2*p])[start+b];
                const auto &c = ((const block_q8_0 *)vy[2*p+1 < nl ? 2*p+1 : 2*p])[start+b];
                for (int i = 0; i < 4; i += 2)
                    oxe_vl_pack2(pre[b][p].x+i, a.qs + 8*i, c.qs + 8*i);
                pre[b][p].d = vcvt_f32_f16(vzip1_f16(vld1_dup_f16((const __fp16 *)&a.d),
                                                      vld1_dup_f16((const __fp16 *)&c.d)));
            }
        }
#ifdef KERNELS_SYS_WAVE14
        if constexpr (Full) {
            static_assert(NP == 2 || NP == 4);
            auto kernel = NP == 2 ? oxe_w14_q80_four : oxe_w14_q80_eight;
            kernel(len, s, vx, pre, nc / 4);
            return;
        }
#endif
#ifdef KERNELS_SYS_WAVE2
        if constexpr (Wave6) {
            // oxe_w6_q80 bounds K to one complete tile of even length.
            static_assert(NP == 2);
            oxe_w6_q80_four(vx, pre, s, len, nc / 4);
            return;
        }
#endif
        for (int x = 0; x < nc / 4; ++x) {
            const auto *w = (const block_q8_0x4 *)vx + size_t(x)*nb + start;
            const auto *a = pre;
            float32x4_t acc[NP][2];
            if (start) {
                for (int p = 0; p < NP; ++p) {
                    auto lo = vld1q_f32(s[2*p] + 4*x);
                    auto hi = 2*p+1 < nl ? vld1q_f32(s[2*p+1] + 4*x) : lo;
                    acc[p][0] = vzip1q_f32(lo, hi);
                    acc[p][1] = vzip2q_f32(lo, hi);
                }
            }
            int count = len;
            asm volatile(OXE_VL_PAIRS_ASM R"(
                .macro clear p, l, h
                movi v\l\().4s, #0
                movi v\h\().4s, #0
                .endm
                .macro restore p, l, h
                ldp q\l, q\h, [%[acc], #(32*\p)]
                .endm
                .macro save p, l, h
                stp q\l, q\h, [%[acc], #(32*\p)]
                .endm
                .macro dot p, l, h
                // Independent addresses avoid a writeback chain across pairs.
                .if \p < 7
                ldp q10, q11, [%[a], #(80*\p)]
                .else
                ldr q10, [%[a], #(80*\p)]
                ldr q11, [%[a], #(80*\p+16)]
                .endif
                ldr q12, [%[a], #(80*\p+32)]
                movi v13.4s, #0
                movi v14.4s, #0
                smmla v13.4s, v0.16b, v10.16b
                smmla v14.4s, v1.16b, v10.16b
                .if \p < 6
                ldp q10, q15, [%[a], #(80*\p+48)]
                .else
                ldr q10, [%[a], #(80*\p+48)]
                ldr q15, [%[a], #(80*\p+64)]
                .endif
                smmla v13.4s, v2.16b, v11.16b
                smmla v14.4s, v3.16b, v11.16b
                fmul v11.4s, v15.4s, v8.4s
                smmla v13.4s, v4.16b, v12.16b
                smmla v14.4s, v5.16b, v12.16b
                fmul v15.4s, v15.4s, v9.4s
                smmla v13.4s, v6.16b, v10.16b
                smmla v14.4s, v7.16b, v10.16b
                scvtf v13.4s, v13.4s
                scvtf v14.4s, v14.4s
                fmla v\l\().4s, v13.4s, v11.4s
                fmla v\h\().4s, v14.4s, v15.4s
                .endm
                .if %c[np] == 3 || %c[np] == 4
                movi v7.4s, #0
                .endif
                cbnz %w[start], 2f
                pairs clear
                b 1f
            2:
                pairs restore
            1:
                .if %c[np] == 3 || %c[np] == 4
                ldr d8, [%[w]]
                ldur q0, [%[w], #8]
                ldur q1, [%[w], #24]
                ldur q2, [%[w], #40]
                ldur q3, [%[w], #56]
                fcvtl v8.4s, v8.4h
                ldur q4, [%[w], #72]
                ldur q5, [%[w], #88]
                .else
                ldr d8, [%[w]], #8
                ldp q0, q1, [%[w]]
                ldp q2, q3, [%[w], #32]
                fcvtl v8.4s, v8.4h
                ldp q4, q5, [%[w], #64]
                ldp q6, q7, [%[w], #96]
                .endif
                zip2 v9.4s, v8.4s, v8.4s
                zip1 v8.4s, v8.4s, v8.4s
                .if %c[np] == 3 || %c[np] == 4
                prfm pldl1strm, [%[w], #544]
                prfm pldl1strm, [%[w], #672]
                .else
                prfm pldl1strm, [%[w], #536]
                prfm pldl1strm, [%[w], #664]
                .endif
                .if %c[np] == 3 || %c[np] == 4
                // Keep all six or eight integer chains independent. Weight
                // registers are free for scales once the final pair retires.
                .macro stage p,lo,hi,a,b,off
                ldp q22, q23, [%[a], #(80*\p+\off)]
                .if \off == 0
                mov v\lo\().16b, v7.16b
                mov v\hi\().16b, v7.16b
                .endif
                smmla v\lo\().4s, v\a\().16b, v22.16b
                smmla v\hi\().4s, v\b\().16b, v22.16b
                .if \off == 0
                smmla v\lo\().4s, v2.16b, v23.16b
                smmla v\hi\().4s, v3.16b, v23.16b
                .else
                smmla v\lo\().4s, v6.16b, v23.16b
                smmla v\hi\().4s, v7.16b, v23.16b
                .endif
                .endm
                .macro group a,b,off
                stage 0,10,11,\a,\b,\off
                stage 1,12,13,\a,\b,\off
                stage 2,14,15,\a,\b,\off
                .if %c[np] == 4
                stage 3,20,21,\a,\b,\off
                .endif
                .endm
                group 0,1,0
                ldur q6, [%[w], #104]
                ldur q7, [%[w], #120]
                group 4,5,32
                movi v7.4s, #0
                .macro finish_pair p,lo,hi,l,h
                ldr q0, [%[a], #(80*\p+64)]
                scvtf v\lo\().4s, v\lo\().4s
                scvtf v\hi\().4s, v\hi\().4s
                fmul v1.4s, v0.4s, v8.4s
                fmul v2.4s, v0.4s, v9.4s
                fmla v\l\().4s, v\lo\().4s, v1.4s
                fmla v\h\().4s, v\hi\().4s, v2.4s
                .endm
                finish_pair 0,10,11,24,16
                finish_pair 1,12,13,25,17
                finish_pair 2,14,15,26,18
                .if %c[np] == 4
                finish_pair 3,20,21,27,19
                .endif
                .purgem stage
                .purgem group
                .purgem finish_pair
                .else
                pairs dot
                .endif
                add %[a], %[a], #(80*%c[np])
                .if %c[np] == 3 || %c[np] == 4
                add %[w], %[w], #136
                .else
                add %[w], %[w], #128
                .endif
                subs %w[count], %w[count], #1
                b.ne 1b
                pairs save
                .purgem clear
                .purgem restore
                .purgem save
                .purgem dot
                .purgem pairs
            )" : [w] "+&r"(w), [a] "+&r"(a), [count] "+&r"(count)
               : [np] "i"(NP), [acc] "r"(acc), [start] "r"(start)
               : OXE_VL_ALL_VREGS, "cc", "memory");
            for (int p = 0; p < NP; ++p) {
                vst1q_f32(s[2*p] + 4*x, vuzp1q_f32(acc[p][0], acc[p][1]));
                if (2*p+1 < nl)
                    vst1q_f32(s[2*p+1] + 4*x, vuzp2q_f32(acc[p][0], acc[p][1]));
            }
        }
    }
}
} // namespace
#ifdef KERNELS_SYS_WAVE14
extern "C" void oxe_w14_q80_packed(int, float *const *, const void *, const void *const *, int, void *);

// Keep the 9 KiB worker frame off all other dispatch paths.
static __attribute__((noinline)) void oxe_w14_q80_pairs(
        int n, float *const *s, const void *vx, const void *const *vy, int nc) {
    alignas(16) unsigned char pairs[128][72];
    oxe_w14_q80_packed(n, s, vx, vy, nc, pairs);
}
#endif
static void oxe_vl_gemv_q8_0(int n, float * const * s, const void * vx, const void * const * vy, int nl, int nc) {
    if (n < QK8_0) return oxe_vl_zero(s, nl, nc/4*4);
#ifdef KERNELS_SYS_WAVE14
#ifdef __linux__
    // On M2, amortize the paired tile over long row scans. Short strips
    // retain the direct reader so they need no activation staging.
    if (nl == 7 && nc >= 2048 && nc % 4 == 0 && n >= 512 && n <= 4096 && oxe_m2_linux())
        return oxe_vl_q80_run<4>(n, s, vx, vy, nl, nc);
#endif
    if (nc > 0 && nc % 4 == 0 && nl >= 1 && nl <= 8 && (n > 4096 || nl == 7)) {
        static constexpr Q80Stream *stream[] = {
            oxe_w14_q80_1lane, oxe_w14_q80_2lane, oxe_w14_q80_3lane, oxe_w14_q80_4lane,
            oxe_w14_q80_5lane, oxe_w14_q80_6lane, oxe_w14_q80_7lane, oxe_w14_q80_8lane
        };
#ifdef __linux__
        static constexpr Q80Stream *stream_oryon[] = {
            oxe_w14_q80_1lane_oryon, oxe_w14_q80_2lane_oryon, oxe_w14_q80_3lane_oryon,
            oxe_w14_q80_4lane_oryon, oxe_w14_q80_5lane_oryon, oxe_w14_q80_6lane_oryon,
            oxe_w14_q80_7lane_oryon, oxe_w14_q80_8lane_oryon
        };
        const auto *tbl = oxe_snapdragon() ? stream_oryon : stream;
#else
        const auto *tbl = stream;
#endif
        const void *lanes[8];
        for (int i = 0; i < nl; ++i) lanes[i] = vy[i];
        if (nl & 1) lanes[nl] = vy[nl-1];
        return tbl[nl-1](n/32, s, vx, lanes, nc/4);
    }
    // MiniCPM5's 2048-wide projections fit the same whole-K activation tile.
    if (nc == 2048 && (n == 2048 || n == 2560 || n == 3072 || n == 4096)) {
        if (nl == 2) return oxe_w14_q80_pairs(n, s, vx, vy, nc);
        if (nl == 4) return oxe_vl_q80_run<2,false,true>(n, s, vx, vy, nl, nc);
        if (nl == 8) return oxe_vl_q80_run<4,false,true>(n, s, vx, vy, nl, nc);
    }
#endif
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

#ifdef KERNELS_SYS_WAVE2
extern "C" bool oxe_w6_q80(int n, float *const *s, const void *vx, const void *const *vy, int nl, int nc) {
    if (n <= 0 || n % 64 || n > 2048 || nc <= 0 || nc % 4) return false;
    if (nl == 1)
        oxe_vl_q80_decode_pre((const block_q8_0x4 *)vx, (const block_q8_0 *)vy[0], s[0], n/32, nc/4, true);
    else if (nl == 4)
        oxe_vl_q80_run<2,true>(n, s, vx, vy, nl, nc);
    else return false;
    return true;
}
#endif
