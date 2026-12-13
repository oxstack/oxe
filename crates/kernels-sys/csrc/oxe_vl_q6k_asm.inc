// One pair of rows, 256 weights. Keep NP sums in compiler-selected registers.
// v8..11 are four independent dots, v12..19 their paired X loads. Each
// subgroup uses the same four unpacked W vectors and two signed scales.
// Only the integer reduction is reordered. The caller owns all float math.
template <int NP>
OXE_VL_INLINE void oxe_q6k_dots(const uint8_t *l, const uint8_t *h, const int8_t *s,
                               const int8_t (*tile)[4][NP][64], int32x4_t (&out)[NP]) {
    static_assert(NP >= 1 && NP <= 8);
    int32x4_t a[8];
    // Visit sub-blocks 0,2 then 1,3 so each QH vector is loaded once.
    const int8_t *x = tile[0][0][0], *x2 = tile[0][2][0];
    // Replicate each signed scale into two words, then sign extend with SSHR.
    const uint8x16_t repeat = {0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1};
    asm volatile(R"(
        .macro group ptr, base, off, w0, w1, sc, a0, a1, a2, a3
        .if %c[np] > \base
        ldp q12, q13, [\ptr, #(\base*64 + \off)]
        movi v8.4s, #0
        .if %c[np] > \base+1
        ldp q14, q15, [\ptr, #(\base*64 + \off + 64)]
        movi v9.4s, #0
        .endif
        .if %c[np] > \base+2
        ldp q16, q17, [\ptr, #(\base*64 + \off + 128)]
        movi v10.4s, #0
        .endif
        .if %c[np] > \base+3
        ldp q18, q19, [\ptr, #(\base*64 + \off + 192)]
        movi v11.4s, #0
        .endif
        smmla v8.4s, \w0, v12.16b
        .if %c[np] > \base+1
        smmla v9.4s, \w0, v14.16b
        .endif
        .if %c[np] > \base+2
        smmla v10.4s, \w0, v16.16b
        .endif
        .if %c[np] > \base+3
        smmla v11.4s, \w0, v18.16b
        .endif
        smmla v8.4s, \w1, v13.16b
        .if %c[np] > \base+1
        smmla v9.4s, \w1, v15.16b
        .endif
        .if %c[np] > \base+2
        smmla v10.4s, \w1, v17.16b
        .endif
        .if %c[np] > \base+3
        smmla v11.4s, \w1, v19.16b
        .endif
        mla \a0, v8.4s, \sc
        .if %c[np] > \base+1
        mla \a1, v9.4s, \sc
        .endif
        .if %c[np] > \base+2
        mla \a2, v10.4s, \sc
        .endif
        .if %c[np] > \base+3
        mla \a3, v11.4s, \sc
        .endif
        .endif
        .endm

        .macro subblock sb, ptr
        .if \sb < 2
        ldr q24, [%[h], #(\sb*128)]
        ldr q25, [%[h], #(\sb*128 + 64)]
        .else
        ushr v24.16b, v24.16b, #2
        ushr v25.16b, v25.16b, #2
        .endif
        ldr q20, [%[l], #(\sb*128)]
        ldr q21, [%[l], #(\sb*128 + 64)]
        ldr h26, [%[s], #(\sb*8)]
        ldr h27, [%[s], #(\sb*8 + 32)]
        tbl v26.16b, {v26.16b}, %[repeat].16b
        tbl v27.16b, {v27.16b}, %[repeat].16b
        and v22.16b, v24.16b, v29.16b
        and v23.16b, v25.16b, v29.16b
        and v12.16b, v24.16b, v28.16b
        and v13.16b, v25.16b, v28.16b
        sri v22.16b, v20.16b, #4
        sri v23.16b, v21.16b, #4
        sli v20.16b, v12.16b, #4
        sli v21.16b, v13.16b, #4
        sshr v26.4s, v26.4s, #24
        sshr v27.4s, v27.4s, #24
        sub v20.16b, v20.16b, v30.16b
        sub v21.16b, v21.16b, v30.16b
        sub v22.16b, v22.16b, v30.16b
        sub v23.16b, v23.16b, v30.16b
        group \ptr, 0,  0, v20.16b, v21.16b, v26.4s, %0.4s, %1.4s, %2.4s, %3.4s
        group \ptr, 4,  0, v20.16b, v21.16b, v26.4s, %4.4s, %5.4s, %6.4s, %7.4s
        group \ptr, 0, 32, v22.16b, v23.16b, v27.4s, %0.4s, %1.4s, %2.4s, %3.4s
        group \ptr, 4, 32, v22.16b, v23.16b, v27.4s, %4.4s, %5.4s, %6.4s, %7.4s
        .if (\sb & 1)
        add \ptr, \ptr, #(%c[np]*192)
        .else
        add \ptr, \ptr, #(%c[np]*64)
        .endif
        .endm
        movi v28.16b, #3
        movi v29.16b, #48
        movi v30.16b, #32
        mov w9, #2
        .irp r,%0.4s,%1.4s,%2.4s,%3.4s,%4.4s,%5.4s,%6.4s,%7.4s
        movi \r, #0
        .endr
    1:
        subblock 0, %[x]
        subblock 2, %[x2]
        subblock 1, %[x]
        subblock 3, %[x2]
        add %[l], %[l], #512
        add %[h], %[h], #256
        add %[s], %[s], #64
        subs w9, w9, #1
        b.ne 1b
        .purgem subblock
        .purgem group
    )"
        : "=&w"(a[0]), "=&w"(a[1]), "=&w"(a[2]), "=&w"(a[3]),
          "=&w"(a[4]), "=&w"(a[5]), "=&w"(a[6]), "=&w"(a[7]),
          [l] "+&r"(l), [h] "+&r"(h), [s] "+&r"(s), [x] "+&r"(x), [x2] "+&r"(x2)
        : [np] "i"(NP), [repeat] "w"(repeat)
        : "x9", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
          "v24", "v25", "v26", "v27", "v28", "v29", "v30", "cc", "memory");
    for (int p = 0; p < NP; ++p) out[p] = a[p];
}
