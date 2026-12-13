// GGML has four independent stripes per score. Store completed stripes
// in a per-thread tile and fold (0 + 2) + (1 + 3) before widening.
// One 4x4 outer product uses v0..7 for the eight inputs and v16..31
// for the running sums. No partial sum leaves a register in the K loop.
// The first fold overwrites stripe 0, so only two stripes need storage.
inline void dot_f16_4x4(int n, const __fp16 *const x[4], const __fp16 *const y[4], float *out) {
    if (n <= 0) {
        std::fill_n(out, 16, 0.0f);
        return;
    }
    alignas(64) static thread_local float16x8_t tile[2][16];
    asm volatile(R"(
        .macro zero r
        mov v\r\().16b, v16.16b
        .endm
        .macro widen r
        fcvtl2 v0.4s, v\r\().8h
        fcvtl v\r\().4s, v\r\().4h
        fadd v\r\().4s, v\r\().4s, v0.4s
        .endm
        .macro row x, a, b, c, d
        fmla v\a\().8h, v\x\().8h, v4.8h
        fmla v\b\().8h, v\x\().8h, v5.8h
        fmla v\c\().8h, v\x\().8h, v6.8h
        fmla v\d\().8h, v\x\().8h, v7.8h
        .endm
        .macro stripe j
        movi v16.8h, #0
        .irp r,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
        zero \r
        .endr
        mov x9, #(16*\j)
    1:
        ldr q0, [%[x0], x9]
        ldr q4, [%[y0], x9]
        ldr q5, [%[y1], x9]
        ldr q6, [%[y2], x9]
        ldr q7, [%[y3], x9]
        ldr q1, [%[x1], x9]
        row 0,16,17,18,19
        ldr q2, [%[x2], x9]
        row 1,20,21,22,23
        ldr q3, [%[x3], x9]
        add x9, x9, #64
        row 2,24,25,26,27
        cmp x9, %[n], lsl #1
        row 3,28,29,30,31
        b.lo 1b
        .endm
        .macro save offset
        stp q16, q17, [%[tile], #(\offset+0)]
        stp q18, q19, [%[tile], #(\offset+32)]
        stp q20, q21, [%[tile], #(\offset+64)]
        stp q22, q23, [%[tile], #(\offset+96)]
        stp q24, q25, [%[tile], #(\offset+128)]
        stp q26, q27, [%[tile], #(\offset+160)]
        stp q28, q29, [%[tile], #(\offset+192)]
        stp q30, q31, [%[tile], #(\offset+224)]
        .endm
        .macro fold a, b, c, d, offset
        ldp q0, q1, [%[tile], #(\offset+16*(\a-16))]
        ldp q2, q3, [%[tile], #(\offset+16*(\a-14))]
        fadd v\a\().8h, v0.8h, v\a\().8h
        fadd v\b\().8h, v1.8h, v\b\().8h
        fadd v\c\().8h, v2.8h, v\c\().8h
        fadd v\d\().8h, v3.8h, v\d\().8h
        .endm
        .macro reduce a, b, c, d
        fold \a,\b,\c,\d,256
        fold \a,\b,\c,\d,0
        widen \a
        widen \b
        widen \c
        widen \d
        faddp v\a\().4s, v\a\().4s, v\b\().4s
        faddp v\c\().4s, v\c\().4s, v\d\().4s
        faddp v\a\().4s, v\a\().4s, v\c\().4s
        .endm
        stripe 0
        save 0
        stripe 2
        fold 16,17,18,19,0
        fold 20,21,22,23,0
        fold 24,25,26,27,0
        fold 28,29,30,31,0
        save 0
        stripe 1
        save 256
        stripe 3
        reduce 16,17,18,19
        reduce 20,21,22,23
        reduce 24,25,26,27
        reduce 28,29,30,31
        stp q16, q20, [%[out]]
        stp q24, q28, [%[out], #32]
        .purgem zero
        .purgem widen
        .purgem row
        .purgem stripe
        .purgem save
        .purgem fold
        .purgem reduce
    )" : : [n] "r"(int64_t(n)), [out] "r"(out), [tile] "r"(tile),
           [x0] "r"(x[0]), [x1] "r"(x[1]), [x2] "r"(x[2]), [x3] "r"(x[3]),
           [y0] "r"(y[0]), [y1] "r"(y[1]), [y2] "r"(y[2]), [y3] "r"(y[3])
         : "x9", "cc", "memory", "v0","v1","v2","v3","v4","v5","v6","v7",
           "v16","v17","v18","v19","v20","v21","v22","v23",
           "v24","v25","v26","v27","v28","v29","v30","v31");
}
