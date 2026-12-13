// v16..31 are the 4x4 grid of 2x2 dots.
// Reload each A pair as soon as its last consumer has issued. The four
// scale vectors remain live through all chunks. Adjacent quads are 64 B apart.
#define PF_DOT_ROW(a, i, j, k, l) \
    "smmla v" #i ".4s, v" #a ".16b, v4.16b\n" \
    "smmla v" #j ".4s, v" #a ".16b, v5.16b\n" \
    "smmla v" #k ".4s, v" #a ".16b, v6.16b\n" \
    "smmla v" #l ".4s, v" #a ".16b, v7.16b\n"
#define PF_CHUNK(next_a, next_b) \
    PF_DOT_ROW(0, 16, 17, 18, 19) \
    PF_DOT_ROW(1, 20, 21, 22, 23) \
    next_a \
    PF_DOT_ROW(2, 24, 25, 26, 27) \
    PF_DOT_ROW(3, 28, 29, 30, 31) \
    next_b
#define PF_A(off) "ldp q0, q1, [%[a0], #" #off "]\n"
#define PF_REST(off) \
    "ldp q2, q3, [%[a1], #" #off "]\n" \
    "ldp q4, q5, [%[b0], #" #off "]\n" \
    "ldp q6, q7, [%[b1], #" #off "]\n"

// ZIP the two token pairs into rows. Round the scale product separately
// before the single fused update, exactly as in oxe_pf_q80_accum_quad.
#define PF_QUAD(i, j, k, l, ad, bd, dst, lo, hi) \
    "zip1 v0.2d, v" #i ".2d, v" #j ".2d\n" \
    "zip2 v1.2d, v" #i ".2d, v" #j ".2d\n" \
    "zip1 v2.2d, v" #k ".2d, v" #l ".2d\n" \
    "zip2 v3.2d, v" #k ".2d, v" #l ".2d\n" \
    "ldp q8, q9, [%[" #dst "], #" #lo "]\n" \
    "ldp q10, q11, [%[" #dst "], #" #hi "]\n" \
    "fmul v4.4s, v" #bd ".4s, v" #ad ".s[0]\n" \
    "fmul v5.4s, v" #bd ".4s, v" #ad ".s[1]\n" \
    "fmul v6.4s, v" #bd ".4s, v" #ad ".s[2]\n" \
    "fmul v7.4s, v" #bd ".4s, v" #ad ".s[3]\n" \
    "scvtf v0.4s, v0.4s\n scvtf v1.4s, v1.4s\n" \
    "scvtf v2.4s, v2.4s\n scvtf v3.4s, v3.4s\n" \
    "fmla v8.4s, v0.4s, v4.4s\n fmla v9.4s, v1.4s, v5.4s\n" \
    "fmla v10.4s, v2.4s, v6.4s\n fmla v11.4s, v3.4s, v7.4s\n" \
    "stp q8, q9, [%[" #dst "], #" #lo "]\n" \
    "stp q10, q11, [%[" #dst "], #" #hi "]\n"
OXE_PF_INLINE void oxe_pf_q80_tile_8x8_asm(const block_q8_0x4 * a0, const block_q8_0x4 * a1,
                                           const block_q8_0x4 * b0, const block_q8_0x4 * b1,
                                           const float32x4_t * ad, const float32x4_t * bd,
                                           float * f00, float * f10) {
    asm volatile(
        "ldp q12, q13, [%[ad]]\n ldp q14, q15, [%[bd]]\n"
        PF_A(0) PF_REST(0)
        ".irp reg,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31\n"
        "movi v\\reg\\().4s, #0\n .endr\n"
        PF_CHUNK(PF_A(32), PF_REST(32))
        PF_CHUNK(PF_A(64), PF_REST(64))
        PF_CHUNK(PF_A(96), PF_REST(96))
        PF_CHUNK("", "")
        PF_QUAD(16, 17, 20, 21, 12, 14, f00, 0, 32)
        PF_QUAD(18, 19, 22, 23, 12, 15, f00, 64, 96)
        PF_QUAD(24, 25, 28, 29, 13, 14, f10, 0, 32)
        PF_QUAD(26, 27, 30, 31, 13, 15, f10, 64, 96)
        :
        : [a0] "r"(a0->qs), [a1] "r"(a1->qs), [b0] "r"(b0->qs), [b1] "r"(b1->qs),
          [ad] "r"(ad), [bd] "r"(bd),
          [f00] "r"(f00), [f10] "r"(f10)
        : "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",
          "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
          "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}
#undef PF_QUAD
#undef PF_REST
#undef PF_A
#undef PF_CHUNK
#undef PF_DOT_ROW
