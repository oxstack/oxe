// One row pair x 16 tokens, all 256 weights. Inline so the compiler can
// hand us eight running sums and eight d_w*d_x products in registers,
// and emit its own vmlsq (fused on Clang, separate on GCC) for the bias.
// v16..23 are independent integer dots, v24..29 packed/unpacked weights,
// v30..31 X. Each k step visits all eight dots before reusing any.
// X is [4 sub-block pairs][8 k steps][8 token pairs][16 bytes].
OXE_VL_INLINE void oxe_q4k_dot16(const uint8_t *w, const int8_t *x, const int16_t *sc,
                                float32x4_t (&a)[8], const float (&d)[8][4]) {
    asm volatile(R"(
        .macro dots weight, offset
        ldp q30, q31, [%[x], #(\offset + 0)]
        smmla v16.4s, \weight, v30.16b
        smmla v17.4s, \weight, v31.16b
        ldp q30, q31, [%[x], #(\offset + 32)]
        smmla v18.4s, \weight, v30.16b
        smmla v19.4s, \weight, v31.16b
        ldp q30, q31, [%[x], #(\offset + 64)]
        smmla v20.4s, \weight, v30.16b
        smmla v21.4s, \weight, v31.16b
        ldp q30, q31, [%[x], #(\offset + 96)]
        smmla v22.4s, \weight, v30.16b
        smmla v23.4s, \weight, v31.16b
        .endm
        .macro clear_dots
        .irp r,v16.4s,v17.4s,v18.4s,v19.4s,v20.4s,v21.4s,v22.4s,v23.4s
        movi \r, #0
        .endr
        .endm
        .macro accumulate
        ldr d24, [%[sc]], #8
        sshll v24.4s, v24.4h, #0
        .irp r,v16.4s,v17.4s,v18.4s,v19.4s,v20.4s,v21.4s,v22.4s,v23.4s
        mul \r, \r, v24.4s
        .endr
        .irp r,v16.4s,v17.4s,v18.4s,v19.4s,v20.4s,v21.4s,v22.4s,v23.4s
        scvtf \r, \r
        .endr
        fmla %0.4s, %[d0].4s, v16.4s
        fmla %1.4s, %[d1].4s, v17.4s
        fmla %2.4s, %[d2].4s, v18.4s
        fmla %3.4s, %[d3].4s, v19.4s
        fmla %4.4s, %[d4].4s, v20.4s
        fmla %5.4s, %[d5].4s, v21.4s
        fmla %6.4s, %[d6].4s, v22.4s
        fmla %7.4s, %[d7].4s, v23.4s
        .endm
        mov w9, #4
    1:
        ldr q24, [%[w]]
        ldr q25, [%[w], #64]
        movi v30.16b, #15
        ldr q26, [%[w], #128]
        ldr q27, [%[w], #192]
        and v28.16b, v24.16b, v30.16b
        and v29.16b, v25.16b, v30.16b
        clear_dots
        dots v28.16b, 0
        dots v29.16b, 128
        movi v30.16b, #15
        and v28.16b, v26.16b, v30.16b
        and v29.16b, v27.16b, v30.16b
        ushr v25.16b, v25.16b, #4
        ushr v26.16b, v26.16b, #4
        ushr v27.16b, v27.16b, #4
        dots v28.16b, 256
        dots v29.16b, 384
        ushr v28.16b, v24.16b, #4
        accumulate
        clear_dots
        dots v28.16b, 512
        dots v25.16b, 640
        dots v26.16b, 768
        dots v27.16b, 896
        accumulate
        add %[x], %[x], #1024
        add %[w], %[w], #256
        subs w9, w9, #1
        b.ne 1b
        .purgem dots
        .purgem clear_dots
        .purgem accumulate
    )"
        : "+&w"(a[0]), "+&w"(a[1]), "+&w"(a[2]), "+&w"(a[3]),
          "+&w"(a[4]), "+&w"(a[5]), "+&w"(a[6]), "+&w"(a[7]),
          [x] "+&r"(x), [w] "+&r"(w), [sc] "+&r"(sc)
        : [d0] "w"(vld1q_f32(d[0])), [d1] "w"(vld1q_f32(d[1])),
          [d2] "w"(vld1q_f32(d[2])), [d3] "w"(vld1q_f32(d[3])),
          [d4] "w"(vld1q_f32(d[4])), [d5] "w"(vld1q_f32(d[5])),
          [d6] "w"(vld1q_f32(d[6])), [d7] "w"(vld1q_f32(d[7]))
        : "x9", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
          "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "cc", "memory");
}
