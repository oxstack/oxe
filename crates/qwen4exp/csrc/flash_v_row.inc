// Expand one quantized V row for all active heads and query lanes.
// Signed byte codes are exactly representable in half, including -128.
// Convert eight integers at once, then widen BEFORE the FP32 multiply.
// The intermediate product can be outside the half range.
#ifdef FG_WAVE4
template<bool Q4, bool Shift>
static inline void fg_expand_v_asm(const uint8_t *src, float *dst, int blocks) {
    asm volatile(R"(
        .if %c[q4]
        movi v6.16b, #15
        movi v7.16b, #8
        .endif
    1:
        ldr h0, [%[src]]
        .if %c[q4]
        ldur q1, [%[src], #2]
        add %[src], %[src], #18
        ushr v2.16b, v1.16b, #4
        and v1.16b, v1.16b, v6.16b
        sub v2.16b, v2.16b, v7.16b
        sub v1.16b, v1.16b, v7.16b
        .else
        ldur q1, [%[src], #2]
        ldur q2, [%[src], #18]
        add %[src], %[src], #34
        .endif
        .if %c[shift]
        // Rotate the byte codes so lanes 1..28 land in seven aligned vectors.
        // The final vector then holds lanes 29, 30, 31, 0.
        ext v3.16b, v1.16b, v2.16b, #1
        ext v2.16b, v2.16b, v1.16b, #1
        mov v1.16b, v3.16b
        .endif
        fcvt s0, h0
        sshll v16.8h, v1.8b, #0
        sshll2 v17.8h, v1.16b, #0
        sshll v18.8h, v2.8b, #0
        sshll2 v19.8h, v2.16b, #0
        scvtf v16.8h, v16.8h
        scvtf v17.8h, v17.8h
        scvtf v18.8h, v18.8h
        scvtf v19.8h, v19.8h
        fcvtl v20.4s, v16.4h
        fcvtl2 v21.4s, v16.8h
        fcvtl v22.4s, v17.4h
        fcvtl2 v23.4s, v17.8h
        fcvtl v24.4s, v18.4h
        fcvtl2 v25.4s, v18.8h
        fcvtl v26.4s, v19.4h
        fcvtl2 v27.4s, v19.8h
        .irp r,20,21,22,23,24,25,26,27
        fmul v\r\().4s, v\r\().4s, v0.s[0]
        .endr
        subs %w[n], %w[n], #1
        .if %c[shift]
        // Split this vector across the ends. The final aligned store
        // overwrites the temporary copy of lane 0 at dst[28].
        ext v27.16b, v27.16b, v27.16b, #12
        str s27, [%[dst]]
        str q27, [%[dst], #112]
        stur q20, [%[dst], #4]
        stur q21, [%[dst], #20]
        stur q22, [%[dst], #36]
        stur q23, [%[dst], #52]
        stur q24, [%[dst], #68]
        stur q25, [%[dst], #84]
        stur q26, [%[dst], #100]
        .else
        str q20, [%[dst], #0]
        str q21, [%[dst], #16]
        str q22, [%[dst], #32]
        str q23, [%[dst], #48]
        str q24, [%[dst], #64]
        str q25, [%[dst], #80]
        str q26, [%[dst], #96]
        str q27, [%[dst], #112]
        .endif
        add %[dst], %[dst], #128
        b.ne 1b
    )" : [src] "+&r"(src), [dst] "+&r"(dst), [n] "+&r"(blocks)
       : [q4] "i"(int(Q4)), [shift] "i"(int(Shift))
       : "cc","memory","v0","v1","v2","v3","v6","v7","v16","v17","v18","v19",
         "v20","v21","v22","v23","v24","v25","v26","v27");
}
#endif

#ifdef FG_WAVE8
extern "C" void pf_wave11_v4(const uint8_t *, float *);
#endif

template<bool Q4>
static inline void fg_expand_v(const uint8_t *src, float *dst, int blocks) {
#ifdef FG_WAVE4
    if (blocks <= 0) return;
#ifdef FG_WAVE8
    if (Q4 && blocks == 8) {
        pf_wave11_v4(src, dst);
        return;
    }
#endif
    if (!Q4 && (reinterpret_cast<uintptr_t>(dst) & 15) == 12)
        fg_expand_v_asm<Q4, true>(src, dst, blocks);
    else
        fg_expand_v_asm<Q4, false>(src, dst, blocks);
#else
    for (int b = 0; b < blocks; ++b) {
        const uint8_t *blk = src + size_t(b) * (Q4 ? 18 : 34);
        float16_t dh;
        std::memcpy(&dh, blk, sizeof(dh));
        int8x16_t lo, hi;
        if constexpr (Q4) {
            const auto q = vld1q_u8(blk + 2);
            lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, vdupq_n_u8(15))), vdupq_n_s8(8));
            hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q, 4)), vdupq_n_s8(8));
        } else {
            const auto *q = reinterpret_cast<const int8_t *>(blk + 2);
            lo = vld1q_s8(q);
            hi = vld1q_s8(q + 16);
        }
        const int16x8_t v[] = {vmovl_s8(vget_low_s8(lo)), vmovl_high_s8(lo),
                               vmovl_s8(vget_low_s8(hi)), vmovl_high_s8(hi)};
        for (int k = 0; k < 4; ++k) {
            float *p = dst + 32*b + 8*k;
            vst1q_f32(p, vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v[k]))), float(dh)));
            vst1q_f32(p+4, vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(v[k])), float(dh)));
        }
    }
#endif
}
