#include "oxe_vl_pairs_asm.inc"

#ifdef KERNELS_SYS_WAVE2
extern "C" void oxe_w4_decode8(const void *, const void *, const void *, float *, int);
#endif
namespace {
static_assert(sizeof(block_q8_0x4) == 136 && sizeof(block_q8_0) == 34);

// Direct decode. Keep the two row chains independent and stream 8-byte
// activation chunks without materializing a duplicated copy of the input.
static void oxe_vl_q80_1lane_impl(int n, float *s, const void *vx, const void *vy, int nc) {
    if (n < QK8_0) return oxe_vl_zero(&s, 1, nc/4*4);
    const int nb = n / QK8_0;
    int x = 0;
#ifdef KERNELS_SYS_WAVE2
    for (; x + 1 < nc / 4; x += 2) {
        const auto *w = (const block_q8_0x4 *)vx + size_t(x) * nb;
        oxe_w4_decode8(w, w + nb, vy, s + 4*x, nb);
    }
#endif
    for (; x < nc / 4; ++x) {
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

// One tile holds at most 40 KiB, including both codes and scale products'
// activation factors. Keep all 16 running vectors live across the K loop.
template<int NP>
static __attribute__((noinline)) void oxe_vl_q80_run(int n, float *const *s, const void *vx,
                                                     const void *const *vy, int nl, int nc) {
    constexpr int tile = 64;
    struct Pair { int8x16_t x[4]; float32x4_t d; };
    static_assert(sizeof(Pair) == 80);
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
                // Stream each 80-byte pair in two post-index loads.
                // v12 holds X2 until the first SMMLA pair consumes X0.
                ld1 {v10.16b-v12.16b}, [%[a]], #48
                movi v13.4s, #0
                movi v14.4s, #0
                smmla v13.4s, v0.16b, v10.16b
                smmla v14.4s, v1.16b, v10.16b
                ldp q10, q15, [%[a]], #32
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
                cbnz %w[start], 2f
                pairs clear
                b 1f
            2:
                pairs restore
            1:
                ldr d8, [%[w]], #8
                ldp q0, q1, [%[w]]
                ldp q2, q3, [%[w], #32]
                fcvtl v8.4s, v8.4h
                ldp q4, q5, [%[w], #64]
                ldp q6, q7, [%[w], #96]
                zip2 v9.4s, v8.4s, v8.4s
                zip1 v8.4s, v8.4s, v8.4s
                prfm pldl1strm, [%[w], #536]
                prfm pldl1strm, [%[w], #664]
                pairs dot
                add %[w], %[w], #128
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
static void oxe_vl_gemv_q8_0(int n, float * const * s, const void * vx, const void * const * vy, int nl, int nc) {
    if (n < QK8_0) return oxe_vl_zero(s, nl, nc/4*4);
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
