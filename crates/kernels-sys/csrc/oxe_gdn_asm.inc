// GDN x4, S_v divisible by 16 so all four rows exist. Each half-step
// loads two vectors per row before any store (including in-place state).
// v16..31 hold four independent sums per row, interleaved by half-step.
#define GDN_ZERO \
    ".irp reg,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31\n" \
    "movi v\\reg\\().4s, #0\n .endr\n"
#define GDN_LOAD(p, suffix) \
    "ldp q0, q1, [%[" #p "0]]" suffix "\n" \
    "ldp q2, q3, [%[" #p "1]]" suffix "\n" \
    "ldp q4, q5, [%[" #p "2]]" suffix "\n" \
    "ldp q6, q7, [%[" #p "3]]" suffix "\n"
#define GDN_SAVE_DOT(i, j, a, b, row, x, y) \
    "stp q" #a ", q" #b ", [%[o" #row "]], #32\n" \
    "fmla v" #i ".4s, v" #a ".4s, v" #x ".4s\n" \
    "fmla v" #j ".4s, v" #b ".4s, v" #y ".4s\n"
#define GDN_DOT_LO(x, y) \
    GDN_SAVE_DOT(16, 17, 0, 1, 0, x, y) \
    GDN_SAVE_DOT(18, 19, 2, 3, 1, x, y) \
    GDN_SAVE_DOT(20, 21, 4, 5, 2, x, y) \
    GDN_SAVE_DOT(22, 23, 6, 7, 3, x, y)
#define GDN_DOT_HI(x, y) \
    GDN_SAVE_DOT(24, 25, 0, 1, 0, x, y) \
    GDN_SAVE_DOT(26, 27, 2, 3, 1, x, y) \
    GDN_SAVE_DOT(28, 29, 4, 5, 2, x, y) \
    GDN_SAVE_DOT(30, 31, 6, 7, 3, x, y)
#define GDN_DECAY(dot) \
    "ldp q8, q9, [%[k]], #32\n" \
    GDN_LOAD(i, ", #32") \
    ".irp reg,0,1,2,3,4,5,6,7\n" \
    "fmul v\\reg\\().4s, v\\reg\\().4s, %[g].4s\n .endr\n" \
    dot(8, 9)
#define GDN_RANK1(a, b, row) \
    "fmla v" #a ".4s, v8.4s, %[d].s[" #row "]\n" \
    "fmla v" #b ".4s, v9.4s, %[d].s[" #row "]\n"
#define GDN_UPDATE(dot) \
    "ldp q8, q9, [%[k]], #32\n ldp q10, q11, [%[q]], #32\n" \
    GDN_LOAD(o, "") \
    GDN_RANK1(0, 1, 0) GDN_RANK1(2, 3, 1) \
    GDN_RANK1(4, 5, 2) GDN_RANK1(6, 7, 3) \
    dot(10, 11)

// GGML_F32x4_REDUCE: (0+2)+(1+3), then two pairwise adds.
// Pack one reduced row per lane so all four deltas can share a register.
#define GDN_FOLD(a, b, c, d) \
    "fadd v" #a ".4s, v" #a ".4s, v" #c ".4s\n" \
    "fadd v" #b ".4s, v" #b ".4s, v" #d ".4s\n"
#define GDN_REDUCE \
    GDN_FOLD(16, 17, 24, 25) GDN_FOLD(18, 19, 26, 27) \
    GDN_FOLD(20, 21, 28, 29) GDN_FOLD(22, 23, 30, 31) \
    GDN_FOLD(16, 18, 17, 19) GDN_FOLD(20, 22, 21, 23) \
    "faddp v16.4s, v16.4s, v18.4s\n faddp v20.4s, v20.4s, v22.4s\n" \
    "faddp %[sum].4s, v16.4s, v20.4s\n"
#define GDN_PASS(op) \
    GDN_ZERO "1:\n" op(GDN_DOT_LO) op(GDN_DOT_HI) \
    "subs %[n], %[n], #16\n b.ne 1b\n" GDN_REDUCE
#define GDN_OUTPUTS \
    [sum] "=w"(sum), [n] "+&r"(n), [k] "+&r"(k), \
    [o0] "+&r"(o0), [o1] "+&r"(o1), [o2] "+&r"(o2), [o3] "+&r"(o3)
#define GDN_CLOBBERS \
    "memory", "cc", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", \
    "v8", "v9", "v10", "v11", "v16", "v17", "v18", "v19", "v20", "v21", \
    "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31"
    for (int64_t j = 0; j < S_v; j += 4) {
        const float * i0 = s_in + j * S_v;
        const float * i1 = i0 + S_v;
        const float * i2 = i1 + S_v;
        const float * i3 = i2 + S_v;
        float * o0 = s_out + j * S_v;
        float * o1 = o0 + S_v;
        float * o2 = o1 + S_v;
        float * o3 = o2 + S_v;
        const float * k = k_d;
        int64_t n = S_v;
        float32x4_t sum;
        asm volatile(GDN_PASS(GDN_DECAY)
                     : GDN_OUTPUTS, [i0] "+&r"(i0), [i1] "+&r"(i1), [i2] "+&r"(i2), [i3] "+&r"(i3)
                     : [g] "w"(vg)
                     : GDN_CLOBBERS);
        const float32x4_t d = vmulq_n_f32(vsubq_f32(vld1q_f32(v_d + j), sum), beta_val);
#ifndef GDN_PRIVATE_DELTA
        vst1q_f32(delta + j, d);
#endif

        o0 = s_out + j * S_v;
        o1 = o0 + S_v;
        o2 = o1 + S_v;
        o3 = o2 + S_v;
        k = k_d;
        const float * q = q_d;
        n = S_v;
        asm volatile(GDN_PASS(GDN_UPDATE)
                     : GDN_OUTPUTS, [q] "+&r"(q)
                     : [d] "w"(d)
                     : GDN_CLOBBERS);
        vst1q_f32(attn_data + j, vmulq_n_f32(sum, scale));
    }
#undef GDN_CLOBBERS
#undef GDN_OUTPUTS
#undef GDN_PASS
#undef GDN_REDUCE
#undef GDN_FOLD
#undef GDN_UPDATE
#undef GDN_RANK1
#undef GDN_DECAY
#undef GDN_DOT_HI
#undef GDN_DOT_LO
#undef GDN_SAVE_DOT
#undef GDN_LOAD
#undef GDN_ZERO
