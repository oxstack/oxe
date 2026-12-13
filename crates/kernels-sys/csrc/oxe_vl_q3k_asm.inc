#include "oxe_vl_pairs_asm.inc"

namespace {
struct OxeQ3 {
    using Block = block_q3_Kx8;
    static constexpr bool bias = false;
    template<int NP> static constexpr int passes = NP == 1 ? 1 : 4;
    static_assert(sizeof(Block) == 880);

    // One activation pair fits alongside all eight rows. Load each X
    // vector once and use it for four triples before advancing. TBL
    // duplicates each signed scale for the two lanes. Each triple
    // produces four independent dots in v16..19 before widening the
    // scaled sums into v20..23. v24..27 stay live across the K tile.
    static inline __attribute__((always_inline)) void narrow(const Block *w, const OxeKTile<1,false> &pre,
                                                            int count, float32x4_t *acc) {
        const auto *a = pre.x;
        const auto *d = pre.d;
        alignas(16) static constexpr uint8_t index[4][16] = {
            {0,0,1,1,8,8,9,9,16,16,17,17,24,24,25,25},
            {2,2,3,3,10,10,11,11,18,18,19,19,26,26,27,27},
            {4,4,5,5,12,12,13,13,20,20,21,21,28,28,29,29},
            {6,6,7,7,14,14,15,15,22,22,23,23,30,30,31,31}
        };
        asm volatile(R"(
            .macro triple off, sum, idx
            ldp q8, q9, [x10, #\off]
            ldr q10, [x10, #(\off+32)]
            ldr q30, [%[idx], #\idx]
            movi v16.4s, #0
            movi v17.4s, #0
            shl v11.16b, v8.16b, #5
            shl v12.16b, v9.16b, #4
            tbl v30.16b, {v28.16b,v29.16b}, v30.16b
            movi v18.4s, #0
            movi v19.4s, #0
            sli v11.16b, v9.16b, #7
            sli v12.16b, v10.16b, #6
            sshr v13.16b, v8.16b, #5
            sshr v14.16b, v9.16b, #5
            sshr v15.16b, v10.16b, #5
            shl v8.16b, v8.16b, #3
            shl v9.16b, v9.16b, #3
            shl v10.16b, v10.16b, #3
            smmla v16.4s, v13.16b, v0.16b
            smmla v17.4s, v14.16b, v2.16b
            smmla v18.4s, v15.16b, v4.16b
            sshr v11.16b, v11.16b, #5
            sshr v12.16b, v12.16b, #5
            sshr v8.16b, v8.16b, #5
            sshr v9.16b, v9.16b, #5
            sshr v10.16b, v10.16b, #5
            smmla v19.4s, v11.16b, v6.16b
            sshll v13.8h, v30.8b, #0
            sshll2 v14.8h, v30.16b, #0
            smmla v16.4s, v8.16b, v1.16b
            smmla v17.4s, v9.16b, v3.16b
            smmla v18.4s, v10.16b, v5.16b
            smmla v19.4s, v12.16b, v7.16b
            // Each 16-code dot fits a signed halfword (16*4*128).
            uzp1 v16.8h, v16.8h, v17.8h
            uzp1 v18.8h, v18.8h, v19.8h
            smlal v\sum\().4s, v16.4h, v13.4h
            smlal v\sum\().4s, v18.4h, v14.4h
            smlal2 v\sum\().4s, v16.8h, v13.8h
            smlal2 v\sum\().4s, v18.8h, v14.8h
            .endm
            // The low nibbles alternate between two 32-byte planes.
            // Four consecutive 2-bit fields share the same high plane.
            .macro segment off, shift
            ldp q28, q29, [%[w], #\off]
            ldp q8, q9, [%[w], #80]
            ldp q0, q1, [%[a]]
            ldp q2, q3, [%[a], #32]
            .if \shift >= 4
            ushr v28.16b, v28.16b, #4
            ushr v29.16b, v29.16b, #4
            .endif
            .if \shift
            ushr v8.16b, v8.16b, #\shift
            ushr v9.16b, v9.16b, #\shift
            .endif
            and v8.16b, v8.16b, v31.16b
            and v9.16b, v9.16b, v31.16b
            movi v10.16b, #32
            ldp q4, q5, [%[a], #64]
            ldp q6, q7, [%[a], #96]
            sli v28.16b, v8.16b, #4
            sli v29.16b, v9.16b, #4
            add %[a], %[a], #128
            sub v28.16b, v28.16b, v10.16b
            sub v29.16b, v29.16b, v10.16b
            triple 0,20,0
            prfm pldl1strm, [x10, #880]
            triple 48,21,16
            triple 96,22,32
            prfm pldl1strm, [x10, #976]
            triple 144,23,48
            add x10, x10, #192
            .endm
            ldp q24, q25, [%[acc]]
            ldp q26, q27, [%[acc], #32]
            movi v31.16b, #3
        1:
            movi v20.4s, #0
            movi v21.4s, #0
            movi v22.4s, #0
            movi v23.4s, #0
            add x10, %[w], #112
            segment 16,0
            segment 48,2
            segment 16,4
            segment 48,6
            ldr q0, [%[w]]
            add %[w], %[w], #880
            ldr q1, [%[d]], #16
            zip1 v2.8h, v0.8h, v0.8h
            zip2 v3.8h, v0.8h, v0.8h
            scvtf v20.4s, v20.4s
            scvtf v21.4s, v21.4s
            scvtf v22.4s, v22.4s
            scvtf v23.4s, v23.4s
            fcvtl v4.4s, v2.4h
            fcvtl2 v5.4s, v2.8h
            fcvtl v6.4s, v3.4h
            fcvtl2 v7.4s, v3.8h
            fmul v4.4s, v1.4s, v4.4s
            fmul v5.4s, v1.4s, v5.4s
            fmul v6.4s, v1.4s, v6.4s
            fmul v7.4s, v1.4s, v7.4s
            subs %w[count], %w[count], #1
            fmla v24.4s, v20.4s, v4.4s
            fmla v25.4s, v21.4s, v5.4s
            fmla v26.4s, v22.4s, v6.4s
            fmla v27.4s, v23.4s, v7.4s
            b.ne 1b
            stp q24, q25, [%[acc]]
            stp q26, q27, [%[acc], #32]
            .purgem triple
            .purgem segment
        )" : [w] "+&r"(w), [a] "+&r"(a), [d] "+&r"(d), [count] "+&r"(count)
           : [idx] "r"(index), [acc] "r"(acc)
           : OXE_VL_ALL_VREGS, "x10","cc","memory");
    }

    // Multiple activation pairs. Four triples at stride 192 per row pair. TBL gathers just the two
    // scales needed from each group of eight. Integer partials v16..23
    // live for all four triples, float partials v24..31 for the entire tile.
    template<int NP>
    static inline __attribute__((always_inline)) void run(const Block *w, const OxeKTile<NP,false> &pre,
                                                         int count, int q, float32x4_t *acc) {
        if constexpr (NP == 1) return narrow(w, pre, count, acc);
        const auto *a = pre.x;
        const auto *d = pre.d;
        const auto *weights = w->qs + 48*q;
        const auto *sc = w->scales;
        const auto *wd = w->d + 2*q;
        const uint8x16_t index[] = {
            vaddq_u8(uint8x16_t{0,1,8,9,16,17,24,25,32,33,40,41,48,49,56,57}, vdupq_n_u8(2*q)),
            {0,0,0,0,0,0,0,0,254,254,254,254,254,254,254,254}
        };
        // With <= 3 pairs keep all 32 signed scales in two vectors and
        // unroll the four triples. Wider tiles rotate packed fields in
        // integer registers to keep the instruction footprint bounded.
        asm volatile(OXE_VL_PAIRS_ASM R"(
            .macro restore p, f, i
            ldr q\f, [%[acc], #(64*\p)]
            .endm
            .macro save p, f, i
            str q\f, [%[acc], #(64*\p)]
            .endm
            .macro clear p, f, i
            movi v\i\().4s, #0
            .endm
            .macro dot p, f, i
            ldp q12, q13, [%[a], #(128*\p)]
            movi v14.4s, #0
            movi v15.4s, #0
            smmla v14.4s, v0.16b, v12.16b
            smmla v14.4s, v1.16b, v13.16b
            ldp q12, q13, [%[a], #(128*\p+32)]
            smmla v15.4s, v2.16b, v12.16b
            smmla v15.4s, v3.16b, v13.16b
            ldp q12, q13, [%[a], #(128*\p+64)]
            mla v\i\().4s, v14.4s, v8.4s
            movi v14.4s, #0
            smmla v14.4s, v4.16b, v12.16b
            smmla v14.4s, v5.16b, v13.16b
            mla v\i\().4s, v15.4s, v9.4s
            ldp q12, q13, [%[a], #(128*\p+96)]
            movi v15.4s, #0
            smmla v15.4s, v6.16b, v12.16b
            smmla v15.4s, v7.16b, v13.16b
            mla v\i\().4s, v14.4s, v10.4s
            mla v\i\().4s, v15.4s, v11.4s
            .endm
            .macro update p, f, i
            ldr q1, [%[d], #(16*\p)]
            scvtf v\i\().4s, v\i\().4s
            fmul v1.4s, v1.4s, v0.4s
            fmla v\f\().4s, v\i\().4s, v1.4s
            .endm
            .macro triple
            ldp q12, q13, [%[w]]
            ldr q14, [%[w], #32]
            shl v6.16b, v12.16b, #5
            shl v7.16b, v13.16b, #4
            sli v6.16b, v13.16b, #7
            sli v7.16b, v14.16b, #6
            shl v1.16b, v12.16b, #3
            shl v3.16b, v13.16b, #3
            shl v5.16b, v14.16b, #3
            sshr v0.16b, v12.16b, #5
            sshr v2.16b, v13.16b, #5
            sshr v4.16b, v14.16b, #5
            sshll v12.8h, v8.8b, #0
            sshll2 v13.8h, v8.16b, #0
            sshr v1.16b, v1.16b, #5
            sshr v3.16b, v3.16b, #5
            sshr v5.16b, v5.16b, #5
            sshr v6.16b, v6.16b, #5
            sshr v7.16b, v7.16b, #5
            sshll v8.4s, v12.4h, #0
            sshll2 v9.4s, v12.8h, #0
            sshll v10.4s, v13.4h, #0
            sshll2 v11.4s, v13.8h, #0
            prfm pldl1strm, [%[w], #880]
            pairs dot
            add %[a], %[a], #(128*%c[np])
            add %[w], %[w], #192
            .endm
            pairs restore
            .if %c[np] <= 3
            ldp q20, q21, [%[idx]]
            movi v19.16b, #3
            movi v27.16b, #32
            .endif
        1:
            pairs clear
            .if %c[np] <= 3
            ldp q0, q1, [%[sc]]
            ldp q2, q3, [%[sc], #32]
            ldp q4, q5, [%[sc], #64]
            tbl v22.16b, {v0.16b-v3.16b}, v20.16b
            tbl v6.8b, {v4.16b,v5.16b}, v20.8b
            dup v6.2d, v6.d[0]
            ushl v6.16b, v6.16b, v21.16b
            ushr v23.16b, v22.16b, #4
            ushr v7.16b, v6.16b, #4
            and v6.16b, v6.16b, v19.16b
            and v7.16b, v7.16b, v19.16b
            sli v22.16b, v6.16b, #4
            sli v23.16b, v7.16b, #4
            sub v22.16b, v22.16b, v27.16b
            sub v23.16b, v23.16b, v27.16b
            zip1 v8.16b, v22.16b, v22.16b
            triple
            zip2 v8.16b, v22.16b, v22.16b
            triple
            zip1 v8.16b, v23.16b, v23.16b
            triple
            zip2 v8.16b, v23.16b, v23.16b
            triple
            .else
            ldr d15, [%[idx]]
            ldp q0, q1, [%[sc], #64]
            ldp q2, q3, [%[sc]]
            ldp q4, q5, [%[sc], #32]
            tbl v6.8b, {v0.16b,v1.16b}, v15.8b
            tbl v7.8b, {v2.16b,v3.16b}, v15.8b
            tbl v5.8b, {v4.16b,v5.16b}, v15.8b
            fmov x10, d6
            fmov x11, d7
            fmov x12, d5
            mov w9, #4
        2:
            fmov d8, x11
            fmov d9, x10
            movi v10.8b, #3
            movi v11.8b, #32
            lsr x13, x11, #4
            mov x11, x12
            mov x12, x13
            lsr x10, x10, #2
            and v9.8b, v9.8b, v10.8b
            sli v8.8b, v9.8b, #4
            sub v8.8b, v8.8b, v11.8b
            zip1 v8.16b, v8.16b, v8.16b
            triple
            subs w9, w9, #1
            b.ne 2b
            .endif
            ldr s0, [%[wd]]
            add %[wd], %[wd], #880
            zip1 v0.4h, v0.4h, v0.4h
            fcvtl v0.4s, v0.4h
            pairs update
            add %[d], %[d], #(16*%c[np])
            add %[w], %[w], #112
            add %[sc], %[sc], #880
            subs %w[count], %w[count], #1
            b.ne 1b
            pairs save
            .purgem pairs
            .purgem restore
            .purgem save
            .purgem clear
            .purgem triple
            .purgem dot
            .purgem update
        )" : [w] "+&r"(weights), [sc] "+&r"(sc), [wd] "+&r"(wd), [a] "+&r"(a),
             [d] "+&r"(d), [count] "+&r"(count)
           : [np] "i"(NP), [idx] "r"(&index), [acc] "r"(acc)
           : OXE_VL_ALL_VREGS, "x9","x10","x11","x12","x13","cc","memory");
    }
};
} // namespace

static void oxe_vl_gemv_q3_K(int n, float *const *s, const void *vx, const void *const *vy, int nl, int nc) {
    oxe_vl_k_dispatch<OxeQ3>(n, s, vx, vy, nl, nc);
}
