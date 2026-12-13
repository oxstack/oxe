#pragma once

#if defined(__linux__) && defined(__AARCH64EL__) && defined(__ARM_NEON) && defined(__GNUC__)
#define FG_TSUNAMI_D_ASM 1

// build.rs gives only the pf archive a preprocessor switch. Its hidden decode
// symbol is present only with OXE_ASM_KERNELS != off. Never call it here.
// A link omitting the entire LUT4 backend also takes the intrinsics path.
extern "C" void fg_lut4_asm_marker() __asm__("pf_lut4_decode") __attribute__((weak, visibility("hidden")));
static inline bool fg_tsunami_d_enabled() {
    static const bool enabled = [] {
        const char * mode = std::getenv("OXE_ASM_KERNELS");
        return fg_lut4_asm_marker != nullptr && (!mode || std::strcmp(mode, "off") != 0);
    }();
    return enabled;
}

// One P3 linear decode head. Two independent four-channel chains in lockstep.
// LD3 gives [s0,s1,s2], so ST3 starting one register later commits [s1,s2,x].
// Keep the sigmoid sequence in sync with fg_neon_sigmoid_f32x4 (including
// both reciprocal refinements). All constants stay live across the backedge.
static inline void fg_gdn_decode_128(float * state, const float * weights,
                                     const float * x, float * y) {
    static constexpr float constants[] = {
        -80.f, 80.f, 1.4426950408889634f, 0.693145751953125f,
        1.428606765330187e-6f, 1.f / 120, 1.f / 24, 1.f / 6,
    };
    const float * table = constants;
    unsigned pairs = 16;
    float * dst = state;
    asm volatile(R"(
        ld4r {v24.4s-v27.4s}, [%[table]], #16
        ld4r {v28.4s-v31.4s}, [%[table]]
    1:
        ld4 {v0.4s-v3.4s}, [%[w]], #64
        ld3 {v16.4s-v18.4s}, [%[s]], #48
        ld4 {v4.4s-v7.4s}, [%[w]], #64
        ld3 {v20.4s-v22.4s}, [%[s]], #48
        fmul v0.4s, v16.4s, v0.4s
        ldr q19, [%[x]], #16
        fmul v4.4s, v20.4s, v4.4s
        ldr q23, [%[x]], #16
        fmla v0.4s, v17.4s, v1.4s
        fmla v4.4s, v21.4s, v5.4s
        st3 {v17.4s-v19.4s}, [%[dst]], #48
        fmla v0.4s, v18.4s, v2.4s
        fmla v4.4s, v22.4s, v6.4s
        st3 {v21.4s-v23.4s}, [%[dst]], #48
        fmla v0.4s, v19.4s, v3.4s
        fmla v4.4s, v23.4s, v7.4s
        mov v3.16b, v30.16b
        mov v7.16b, v30.16b
        fneg v1.4s, v0.4s
        fneg v5.4s, v4.4s
        fmax v1.4s, v1.4s, v24.4s
        fmax v5.4s, v5.4s, v24.4s
        fmin v1.4s, v1.4s, v25.4s
        fmin v5.4s, v5.4s, v25.4s
        fmul v2.4s, v1.4s, v26.4s
        fmul v6.4s, v5.4s, v26.4s
        mov v16.16b, v31.16b
        mov v20.16b, v31.16b
        frintn v2.4s, v2.4s
        frintn v6.4s, v6.4s
        fmov v17.4s, #0.5
        fmov v21.4s, #0.5
        fmls v1.4s, v2.4s, v27.4s
        fmls v5.4s, v6.4s, v27.4s
        movi v18.4s, #127
        fmov v22.4s, #1.0
        fmls v1.4s, v2.4s, v28.4s
        fmls v5.4s, v6.4s, v28.4s
        fcvtzs v2.4s, v2.4s
        fcvtzs v6.4s, v6.4s
        fmla v3.4s, v29.4s, v1.4s
        fmla v7.4s, v29.4s, v5.4s
        add v2.4s, v2.4s, v18.4s
        add v6.4s, v6.4s, v18.4s
        fmov v18.4s, #1.0
        fmla v16.4s, v3.4s, v1.4s
        fmla v20.4s, v7.4s, v5.4s
        shl v2.4s, v2.4s, #23
        shl v6.4s, v6.4s, #23
        fmla v17.4s, v16.4s, v1.4s
        fmla v21.4s, v20.4s, v5.4s
        fmov v19.4s, #1.0
        fmov v23.4s, #1.0
        fmla v18.4s, v17.4s, v1.4s
        fmla v22.4s, v21.4s, v5.4s
        fmov v3.4s, #1.0
        fmov v7.4s, #1.0
        fmla v19.4s, v18.4s, v1.4s
        fmla v23.4s, v22.4s, v5.4s
        subs %w[n], %w[n], #1
        fmla v3.4s, v19.4s, v2.4s
        fmla v7.4s, v23.4s, v6.4s
        frecpe v1.4s, v3.4s
        frecpe v5.4s, v7.4s
        frecps v2.4s, v3.4s, v1.4s
        frecps v6.4s, v7.4s, v5.4s
        fmul v1.4s, v1.4s, v2.4s
        fmul v5.4s, v5.4s, v6.4s
        frecps v2.4s, v3.4s, v1.4s
        frecps v6.4s, v7.4s, v5.4s
        fmul v1.4s, v1.4s, v2.4s
        fmul v5.4s, v5.4s, v6.4s
        fmul v0.4s, v0.4s, v1.4s
        fmul v4.4s, v4.4s, v5.4s
        stp q0, q4, [%[y]], #32
        b.ne 1b
    )" : [s] "+&r"(state), [dst] "+&r"(dst), [w] "+&r"(weights),
          [x] "+&r"(x), [y] "+&r"(y), [n] "+&r"(pairs), [table] "+&r"(table)
        :
        : "cc", "memory", "v0","v1","v2","v3","v4","v5","v6","v7",
          "v16","v17","v18","v19","v20","v21","v22","v23",
          "v24","v25","v26","v27","v28","v29","v30","v31");
}

#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
// Each bit selects one padded eight-key block in a 32-key fold. Start on the
// first selected key with FMUL (signed zero matters), then use FMLA in key
// order. By-element FP16 sources must be in v0..v15. Keep all 16 sums in
// v16..v31 until the fold boundary, including across holes in the mask.
static inline void fg_qsa_pv_half(float16x8_t (&out)[8][2], const float16_t * v,
                                  const float16_t * p, unsigned mask) {
    // Caller guarantees 1..15. A pair of keys consumes 32 B of V and 64 B of P.
    unsigned count;
    asm volatile(R"(
        .macro pv_key%= op, a, b, values
        \op v16.8h, \a\().8h, \values\().h[0]
        \op v17.8h, \b\().8h, \values\().h[0]
        \op v18.8h, \a\().8h, \values\().h[1]
        \op v19.8h, \b\().8h, \values\().h[1]
        \op v20.8h, \a\().8h, \values\().h[2]
        \op v21.8h, \b\().8h, \values\().h[2]
        \op v22.8h, \a\().8h, \values\().h[3]
        \op v23.8h, \b\().8h, \values\().h[3]
        \op v24.8h, \a\().8h, \values\().h[4]
        \op v25.8h, \b\().8h, \values\().h[4]
        \op v26.8h, \a\().8h, \values\().h[5]
        \op v27.8h, \b\().8h, \values\().h[5]
        \op v28.8h, \a\().8h, \values\().h[6]
        \op v29.8h, \b\().8h, \values\().h[6]
        \op v30.8h, \a\().8h, \values\().h[7]
        \op v31.8h, \b\().8h, \values\().h[7]
        .endm
        rbit %w[n], %w[m]
        clz %w[n], %w[n]
        add %[v], %[v], %x[n], lsl #7
        add %[p], %[p], %x[n], lsl #8
        lsr %w[m], %w[m], %w[n]
        ldp q0, q1, [%[v]], #32
        ldp q2, q3, [%[p]], #32
        ldp q4, q5, [%[p]], #32
        mov %w[n], #4
        pv_key%= fmul, v2, v3, v0
        b 3f
    1:
        add %[v], %[v], #128
        add %[p], %[p], #256
    2:
        lsr %w[m], %w[m], #1
        cbz %w[m], 4f
        tbz %w[m], #0, 1b
        mov %w[n], #4
    5:
        ldp q0, q1, [%[v]], #32
        ldp q2, q3, [%[p]], #32
        ldp q4, q5, [%[p]], #32
        pv_key%= fmla, v2, v3, v0
    3:
        subs %w[n], %w[n], #1
        pv_key%= fmla, v4, v5, v1
        b.ne 5b
        b 2b
    4:
        stp q16, q17, [%[out]]
        stp q18, q19, [%[out], #32]
        stp q20, q21, [%[out], #64]
        stp q22, q23, [%[out], #96]
        stp q24, q25, [%[out], #128]
        stp q26, q27, [%[out], #160]
        stp q28, q29, [%[out], #192]
        stp q30, q31, [%[out], #224]
        .purgem pv_key%=
    )" : [v] "+&r"(v), [p] "+&r"(p), [m] "+&r"(mask), [n] "=&r"(count)
        : [out] "r"(out)
        : "cc", "memory", "v0","v1","v2","v3","v4","v5",
          "v16","v17","v18","v19","v20","v21","v22","v23",
          "v24","v25","v26","v27","v28","v29","v30","v31");
}
#endif
#endif
