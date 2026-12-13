// General GQA score path. The specialized eight-head path above it in
// flash_graph.cpp uses a different Q8 normalization and must stay separate.
// One K row feeds up to 16 F16 queries, or eight Q8 queries plus eight
// block-local F32 sums. Each accumulator sees the same increasing groups
// of four dimensions as the intrinsics loop. Caller folds, scales and masks.
#ifdef FG_WAVE4
template<int Heads, bool Q8>
static inline void fg_gqa_qk(const float *const *q, const char *key, float32x4_t *acc) {
    static_assert(Heads % 4 == 0 && Heads >= 4 && Heads <= (Q8 ? 8 : 16));
    static_assert(HEAD_D > 0 && HEAD_D % 32 == 0);
    int count = HEAD_D / (Q8 ? 32 : 8);
    asm volatile(R"(
        .macro init a,b
        .if \a < %c[heads]
        ldp x\a,x\b,[%[q],#(8*\a)]
        .endif
        .endm
        init 0,1
        init 2,3
        init 4,5
        init 6,7
        init 8,9
        init 10,11
        init 12,13
        init 14,15
        .irp r,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
        .if \r < 16 + %c[heads]
        movi v\r\().4s,#0
        .endif
        .endr
        // Interleave two queries so the two FMAs for each query
        // are separated by independent work.
        .macro dots a,b,c,d
        .if \a < %c[heads]
        ldp q2,q3,[x\a],#32
        ldp q4,q5,[x\b],#32
        fmla v\c\().4s,v0.4s,v2.4s
        fmla v\d\().4s,v0.4s,v4.4s
        fmla v\c\().4s,v1.4s,v3.4s
        fmla v\d\().4s,v1.4s,v5.4s
        .endif
        .endm
    1:
        .if %c[q8]
        ldr h6,[%[k]],#2
        mov w16,#4
        fcvt s6,h6
        .irp r,24,25,26,27,28,29,30,31
        .if \r < 24 + %c[heads]
        movi v\r\().4s,#0
        .endif
        .endr
    2:
        ldr d7,[%[k]],#8
        sshll v7.8h,v7.8b,#0
        scvtf v7.8h,v7.8h
        fcvtl v0.4s,v7.4h
        fcvtl2 v1.4s,v7.8h
        dots 0,1,24,25
        dots 2,3,26,27
        dots 4,5,28,29
        dots 6,7,30,31
        subs w16,w16,#1
        b.ne 2b
        fmla v16.4s,v24.4s,v6.s[0]
        fmla v17.4s,v25.4s,v6.s[0]
        fmla v18.4s,v26.4s,v6.s[0]
        fmla v19.4s,v27.4s,v6.s[0]
        .if %c[heads] == 8
        fmla v20.4s,v28.4s,v6.s[0]
        fmla v21.4s,v29.4s,v6.s[0]
        fmla v22.4s,v30.4s,v6.s[0]
        fmla v23.4s,v31.4s,v6.s[0]
        .endif
        .else
        ldr q7,[%[k]],#16
        fcvtl v0.4s,v7.4h
        fcvtl2 v1.4s,v7.8h
        dots 0,1,16,17
        dots 2,3,18,19
        dots 4,5,20,21
        dots 6,7,22,23
        dots 8,9,24,25
        dots 10,11,26,27
        dots 12,13,28,29
        dots 14,15,30,31
        .endif
        subs %w[n],%w[n],#1
        b.ne 1b
        st1 {v16.4s-v19.4s},[%[dst]],#64
        .if %c[heads] >= 8
        st1 {v20.4s-v23.4s},[%[dst]],#64
        .endif
        .if %c[heads] >= 12
        st1 {v24.4s-v27.4s},[%[dst]],#64
        .endif
        .if %c[heads] == 16
        st1 {v28.4s-v31.4s},[%[dst]]
        .endif
        .purgem init
        .purgem dots
    )" : [k] "+&r"(key), [dst] "+&r"(acc), [n] "+&r"(count)
       : [q] "r"(q), [heads] "i"(Heads), [q8] "i"(int(Q8))
       : "x0","x1","x2","x3","x4","x5","x6","x7","x8","x9","x10","x11","x12","x13","x14","x15","x16",
         "v0","v1","v2","v3","v4","v5","v6","v7","v16","v17","v18","v19","v20","v21","v22","v23",
         "v24","v25","v26","v27","v28","v29","v30","v31","cc","memory");
}

static inline bool fg_gqa_tile(const float *const *q, const char *key, float32x4_t *acc,
                                 int64_t groups, bool q8) {
    if (groups < 4 || groups > 16 || groups % 4) return false;
    if (q8) {
        if (groups >= 8) fg_gqa_qk<8, true>(q, key, acc);
        if (groups == 16) fg_gqa_qk<8, true>(q+8, key, acc+8);
        if (groups % 8) fg_gqa_qk<4, true>(q+groups-4, key, acc+groups-4);
    } else {
        switch (groups) {
            case 4:  fg_gqa_qk<4, false>(q, key, acc); break;
            case 8:  fg_gqa_qk<8, false>(q, key, acc); break;
            case 12: fg_gqa_qk<12, false>(q, key, acc); break;
            case 16: fg_gqa_qk<16, false>(q, key, acc); break;
        }
    }
    return true;
}
#endif

static inline void fg_gqa_reference(const float *const *qs, const char *krow, float32x4_t *acc,
                                    int64_t groups, bool is_q80) {
    constexpr int64_t MAX_G = 16;
    for (int64_t q = 0; q < groups; ++q) acc[q] = vdupq_n_f32(0.0f);
    if (is_q80) {
        const uint8_t * kb = reinterpret_cast<const uint8_t *>(krow);
        for (int64_t blk_i = 0; blk_i < HEAD_D / 32; ++blk_i) {
            const uint8_t * blk = kb + (size_t) blk_i * 34;
            float16_t dh;
            std::memcpy(&dh, blk, sizeof(dh));
            const float d = (float) dh;
            const int8_t * qs8 = reinterpret_cast<const int8_t *>(blk + 2);
            float32x4_t bacc[MAX_G];
            for (int64_t q = 0; q < groups; ++q) bacc[q] = vdupq_n_f32(0.0f);
            for (int h = 0; h < 2; ++h) {
                const int64_t i0 = blk_i * 32 + h * 16;
                const int8x16_t q8 = vld1q_s8(qs8 + h * 16);
                const int16x8_t qlo = vmovl_s8(vget_low_s8(q8));
                const int16x8_t qhi = vmovl_s8(vget_high_s8(q8));
                const float32x4_t kv0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(qlo)));
                const float32x4_t kv1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(qlo)));
                const float32x4_t kv2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(qhi)));
                const float32x4_t kv3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(qhi)));
                for (int64_t q = 0; q < groups; ++q) {
                    bacc[q] = vfmaq_f32(bacc[q], kv0, vld1q_f32(qs[q] + i0 + 0));
                    bacc[q] = vfmaq_f32(bacc[q], kv1, vld1q_f32(qs[q] + i0 + 4));
                    bacc[q] = vfmaq_f32(bacc[q], kv2, vld1q_f32(qs[q] + i0 + 8));
                    bacc[q] = vfmaq_f32(bacc[q], kv3, vld1q_f32(qs[q] + i0 + 12));
                }
            }
            for (int64_t q = 0; q < groups; ++q) acc[q] = vfmaq_n_f32(acc[q], bacc[q], d);
        }
    } else {
        const float16_t * kh = reinterpret_cast<const float16_t *>(krow);
        for (int64_t i = 0; i < HEAD_D; i += 4) {
            const float32x4_t kv = vcvt_f32_f16(vld1_f16(kh + i));
            for (int64_t q = 0; q < groups; ++q) {
                acc[q] = vfmaq_f32(acc[q], kv, vld1q_f32(qs[q] + i));
            }
        }
    }
}

static inline void fg_gqa_scores(const float *const *qs, const char *krow, float32x4_t *acc,
                                 int64_t groups, bool is_q80) {
#ifdef FG_WAVE4
    if (fg_gqa_tile(qs, krow, acc, groups, is_q80)) return;
#endif
    fg_gqa_reference(qs, krow, acc, groups, is_q80);
}
