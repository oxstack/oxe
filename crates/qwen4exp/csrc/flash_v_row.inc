// Expand one quantized V row for all active heads and query lanes.
// Signed byte codes are exactly representable in half, including -128.
// Convert eight integers at once, then widen BEFORE the FP32 multiply.
// The intermediate product can be outside the half range.
template<bool Q4>
static inline void fg_expand_v(const uint8_t *src, float *dst, int blocks) {
#ifdef FG_WAVE4
    if (blocks <= 0) return;
    asm volatile(R"(
        .if %c[q4]
        movi v6.16b, #15
        movi v7.16b, #8
        .endif
    1:
        ldr h0, [%[src]], #2
        .if %c[q4]
        ldr q1, [%[src]], #16
        ushr v2.16b, v1.16b, #4
        and v1.16b, v1.16b, v6.16b
        sub v2.16b, v2.16b, v7.16b
        sub v1.16b, v1.16b, v7.16b
        .else
        ldp q1, q2, [%[src]], #32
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
        st1 {v20.4s-v23.4s}, [%[dst]], #64
        st1 {v24.4s-v27.4s}, [%[dst]], #64
        b.ne 1b
    )" : [src] "+&r"(src), [dst] "+&r"(dst), [n] "+&r"(blocks)
       : [q4] "i"(int(Q4))
       : "cc","memory","v0","v1","v2","v6","v7","v16","v17","v18","v19",
         "v20","v21","v22","v23","v24","v25","v26","v27");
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
