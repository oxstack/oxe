// One row pair x 9..16 tokens, all 256 weights. Inline so the compiler can
// hand us up to eight running sums and d_w*d_x products in registers,
// and emit its own vmlsq (fused on Clang, separate on GCC) for the bias.
// v16..23 are independent integer dots, v24..29 packed/unpacked weights,
// v30..31 X for low nibbles, v28..31 X for high nibbles. Each k step visits all active dots before reusing any.
// X is [4 sub-block pairs][8 k steps][NP token pairs][16 bytes].
template <int NP>
OXE_VL_INLINE void oxe_q4k_dot_wide(const uint8_t *w, const int8_t *x, const int16_t *sc,
                                float32x4_t (&acc)[NP], const float (&d)[NP][4]) {
    static_assert(NP >= 5 && NP <= 8);
    // Fixed operand list. The assembler drops inactive pairs, including
    // their loads. Duplicate d[0] for unused inputs to avoid extra loads.
    float32x4_t a[8] = {};
    for (int p = 0; p < NP; ++p) a[p] = acc[p];
    asm volatile(R"(
        .macro dots weight, offset
        ldp q30, q31, [%[x], #(\offset + 0)]
        smmla v16.4s, \weight, v30.16b
        smmla v17.4s, \weight, v31.16b
        ldp q30, q31, [%[x], #(\offset + 32)]
        smmla v18.4s, \weight, v30.16b
        smmla v19.4s, \weight, v31.16b
        .if %c[np] == 5
        ldr q30, [%[x], #(\offset + 64)]
        .else
        ldp q30, q31, [%[x], #(\offset + 64)]
        .endif
        smmla v20.4s, \weight, v30.16b
        .if %c[np] >= 6
        smmla v21.4s, \weight, v31.16b
        .endif
        .if %c[np] == 7
        ldr q30, [%[x], #(\offset + 96)]
        smmla v22.4s, \weight, v30.16b
        .elseif %c[np] == 8
        ldp q30, q31, [%[x], #(\offset + 96)]
        smmla v22.4s, \weight, v30.16b
        smmla v23.4s, \weight, v31.16b
        .endif
        .endm
        // Once all low nibbles have retired, four consecutive
        // registers are available for the next four activation pairs.
        .macro high weight
        ld1 {v28.16b-v31.16b}, [%[x]], #64
        smmla v16.4s, \weight, v28.16b
        smmla v17.4s, \weight, v29.16b
        smmla v18.4s, \weight, v30.16b
        smmla v19.4s, \weight, v31.16b
        .if %c[np] == 5
        ldr q28, [%[x]], #16
        .elseif %c[np] == 6
        ldp q28, q29, [%[x]], #32
        .elseif %c[np] == 7
        ld1 {v28.16b-v30.16b}, [%[x]], #48
        .else
        ld1 {v28.16b-v31.16b}, [%[x]], #64
        .endif
        smmla v20.4s, \weight, v28.16b
        .if %c[np] >= 6
        smmla v21.4s, \weight, v29.16b
        .endif
        .if %c[np] >= 7
        smmla v22.4s, \weight, v30.16b
        .endif
        .if %c[np] == 8
        smmla v23.4s, \weight, v31.16b
        .endif
        .endm
        .macro active op, reg, idx
        .if \idx < %c[np]
        .ifc \op,movi
        movi \reg, #0
        .else
        .ifc \op,mul
        mul \reg, \reg, v29.4s
        .else
        scvtf \reg, \reg
        .endif
        .endif
        .endif
        .endm
        .macro each_dot op
        active \op, v16.4s, 0
        active \op, v17.4s, 1
        active \op, v18.4s, 2
        active \op, v19.4s, 3
        active \op, v20.4s, 4
        active \op, v21.4s, 5
        active \op, v22.4s, 6
        active \op, v23.4s, 7
        .endm
        .macro accumulate
        ldr d29, [x10], #8
        sshll v29.4s, v29.4h, #0
        each_dot mul
        each_dot scvtf
        fmla %0.4s, %[d0].4s, v16.4s
        fmla %1.4s, %[d1].4s, v17.4s
        fmla %2.4s, %[d2].4s, v18.4s
        fmla %3.4s, %[d3].4s, v19.4s
        fmla %4.4s, %[d4].4s, v20.4s
        .if %c[np] > 5
        fmla %5.4s, %[d5].4s, v21.4s
        .endif
        .if %c[np] > 6
        fmla %6.4s, %[d6].4s, v22.4s
        .endif
        .if %c[np] > 7
        fmla %7.4s, %[d7].4s, v23.4s
        .endif
        .endm
        mov x10, %[sc]
        mov w9, #4
    1:
        ldr q24, [%[w]]
        ldr q25, [%[w], #64]
        movi v30.16b, #15
        ldr q26, [%[w], #128]
        ldr q27, [%[w], #192]
        and v28.16b, v24.16b, v30.16b
        and v29.16b, v25.16b, v30.16b
        each_dot movi
        dots v28.16b, 0
        dots v29.16b, (16 * %c[np])
        movi v30.16b, #15
        and v28.16b, v26.16b, v30.16b
        and v29.16b, v27.16b, v30.16b
        ushr v25.16b, v25.16b, #4
        ushr v26.16b, v26.16b, #4
        ushr v27.16b, v27.16b, #4
        dots v28.16b, (32 * %c[np])
        dots v29.16b, (48 * %c[np])
        ushr v24.16b, v24.16b, #4
        add %[x], %[x], #(64 * %c[np])
        accumulate
        each_dot movi
        high v24.16b
        high v25.16b
        high v26.16b
        high v27.16b
        accumulate
        add %[w], %[w], #256
        subs w9, w9, #1
        b.ne 1b
        .purgem high
        .purgem dots
        .purgem active
        .purgem each_dot
        .purgem accumulate
    )"
        : "+&w"(a[0]), "+&w"(a[1]), "+&w"(a[2]), "+&w"(a[3]),
          "+&w"(a[4]), "+&w"(a[5]), "+&w"(a[6]), "+&w"(a[7]),
          [x] "+&r"(x), [w] "+&r"(w)
        : [sc] "r"(sc), [np] "i"(NP), [d0] "w"(vld1q_f32(d[0])), [d1] "w"(vld1q_f32(d[1])),
          [d2] "w"(vld1q_f32(d[2])), [d3] "w"(vld1q_f32(d[3])),
          [d4] "w"(vld1q_f32(d[4])), [d5] "w"(vld1q_f32(d[NP > 5 ? 5 : 0])),
          [d6] "w"(vld1q_f32(d[NP > 6 ? 6 : 0])), [d7] "w"(vld1q_f32(d[NP > 7 ? 7 : 0]))
        : "x9", "x10", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
          "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "cc", "memory");
    for (int p = 0; p < NP; ++p) acc[p] = a[p];
}

#ifdef KERNELS_SYS_Q4K_PAIR
// The narrow leaf handles all four q groups as two adjacent pairs.
extern "C" {
using NarrowDot = void(const uint8_t *, const void *, const void *, void *,
                       const float32x4_t *, const float32x4_t *);
NarrowDot oxe_q4k_narrow1, oxe_q4k_narrow2, oxe_q4k_narrow3, oxe_q4k_narrow4;
#ifdef __linux__
NarrowDot oxe_q4k_narrow1_oryon, oxe_q4k_narrow2_oryon, oxe_q4k_narrow3_oryon, oxe_q4k_narrow4_oryon;
#endif
}
template <int NP>
OXE_VL_INLINE void oxe_q4k_dot_narrow(const uint8_t *w, const int8_t (*x)[NP*8][16],
        const int16_t (*sc)[8][4], float (&acc)[NP][4][4],
        const float32x4_t *wd, const float32x4_t *xd) {
    static_assert(NP >= 1 && NP <= 4);
#ifdef __linux__
    if (oxe_snapdragon()) {
        constexpr NarrowDot *oryon[] = {
            oxe_q4k_narrow1_oryon, oxe_q4k_narrow2_oryon,
            oxe_q4k_narrow3_oryon, oxe_q4k_narrow4_oryon
        };
        oryon[NP-1](w, x, sc, acc, wd, xd);
        return;
    }
#endif
    constexpr NarrowDot *leaves[] = {oxe_q4k_narrow1, oxe_q4k_narrow2, oxe_q4k_narrow3, oxe_q4k_narrow4};
    leaves[NP-1](w, x, sc, acc, wd, xd);
}
#else
// 2..8 tokens. v16..19 and v20..23 hold low and high dots in parallel.
// Each LDP feeds both chains. Only the final two FMLAs are dependent.
template <int NP>
OXE_VL_INLINE void oxe_q4k_dot_narrow(const uint8_t *w, const int8_t *x, const int16_t *sc,
                                    float32x4_t (&acc)[NP], const float (&d)[NP][4]) {
    static_assert(NP >= 1 && NP <= 4);
    float32x4_t a[4] = {};
    for (int p = 0; p < NP; ++p) a[p] = acc[p];
    asm volatile(R"(
        // Keep the next three packed weights in v8..10 while the
        // current low/high SMMLA chains consume paired activations.
        .macro pair i, lo, hi, next_lo, next_hi
        .if \i < %c[np]
        .if \i + 1 < %c[np]
        // Four pairs (7-8 lanes) on Oryon benefit from two independent
        // loads per 64 bytes. Advance x once, keeping SMMLA order intact.
        .if %c[np] == 4
        ldp q12, q13, [%[x]]
        ldp q14, q15, [%[x], #32]
        add %[x], %[x], #64
        .else
        ld1 {v12.16b-v15.16b}, [%[x]], #64
        .endif
        .else
        ldp q12, q13, [%[x]], #32
        .endif
        smmla \lo, v25.16b, v12.16b
        smmla \hi, v24.16b, v13.16b
        .if \i + 1 < %c[np]
        smmla \next_lo, v25.16b, v14.16b
        smmla \next_hi, v24.16b, v15.16b
        .endif
        .endif
        .endm
        .macro step packed
        and v25.16b, \packed, v26.16b
        ushr v24.16b, \packed, #4
        pair 0, v16.4s, v20.4s, v17.4s, v21.4s
        pair 2, v18.4s, v22.4s, v19.4s, v23.4s
        .endm
        movi v26.16b, #15
        mov w9, #4
    1:
        ldr q24, [%[w]]
        ldr q29, [%[sc]], #16
        ldr q8, [%[w], #64]
        .irp i,16,17,18,19,20,21,22,23
        .if ((\i - 16) & 3) < %c[np]
        movi v\i\().4s, #0
        .endif
        .endr
        step v24.16b
        ldr q9, [%[w], #128]
        sshll v30.4s, v29.4h, #0
        step v8.16b
        ldr q10, [%[w], #192]
        sshll2 v31.4s, v29.8h, #0
        step v9.16b
        step v10.16b
        .macro scale i, lo, hi
        .if \i < %c[np]
        mul \lo, \lo, v30.4s
        mul \hi, \hi, v31.4s
        .endif
        .endm
        scale 0, v16.4s, v20.4s
        scale 1, v17.4s, v21.4s
        scale 2, v18.4s, v22.4s
        scale 3, v19.4s, v23.4s
        .irp i,16,17,18,19,20,21,22,23
        .if ((\i - 16) & 3) < %c[np]
        scvtf v\i\().4s, v\i\().4s
        .endif
        .endr
        fmla %0.4s, %[d0].4s, v16.4s
        .if %c[np] >= 2
        fmla %1.4s, %[d1].4s, v17.4s
        .endif
        .if %c[np] >= 3
        fmla %2.4s, %[d2].4s, v18.4s
        .endif
        .if %c[np] >= 4
        fmla %3.4s, %[d3].4s, v19.4s
        .endif
        add %[w], %[w], #256
        fmla %0.4s, %[d0].4s, v20.4s
        .if %c[np] >= 2
        fmla %1.4s, %[d1].4s, v21.4s
        .endif
        .if %c[np] >= 3
        fmla %2.4s, %[d2].4s, v22.4s
        .endif
        .if %c[np] >= 4
        fmla %3.4s, %[d3].4s, v23.4s
        .endif
        subs w9, w9, #1
        b.ne 1b
        .purgem pair
        .purgem step
        .purgem scale
    )"
        : "+&w"(a[0]), "+&w"(a[1]), "+&w"(a[2]), "+&w"(a[3]),
          [x] "+&r"(x), [w] "+&r"(w), [sc] "+&r"(sc)
        : [np] "i"(NP), [d0] "w"(vld1q_f32(d[0])), [d1] "w"(vld1q_f32(d[NP > 1 ? 1 : 0])),
          [d2] "w"(vld1q_f32(d[NP > 2 ? 2 : 0])), [d3] "w"(vld1q_f32(d[NP > 3 ? 3 : 0]))
        : "x9", "v8", "v9", "v10", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
          "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "cc", "memory");
    for (int p = 0; p < NP; ++p) acc[p] = a[p];
}
#endif
