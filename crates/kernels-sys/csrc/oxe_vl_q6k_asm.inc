// One pair of rows, 256 weights. Keep NP sums in compiler-selected registers.
// v8..11 are four independent dots, v12..19 their paired X loads. Each
// subgroup uses the same four unpacked W vectors and two signed scales.
// Only the integer reduction is reordered. The caller owns all float math.
template <int NP, bool Fused = false>
OXE_VL_INLINE void oxe_q6k_dots(const uint8_t *l, const uint8_t *h, const int8_t *s,
                               const int8_t (*tile)[4][NP][64], int32x4_t (&out)[NP]) {
    static_assert(NP >= 1 && NP <= 8);
    int32x4_t a[8];
    // Visit sub-blocks 0,2 then 1,3 so each QH vector is loaded once.
    const int8_t *x = tile[0][0][0], *x2 = tile[0][2][0];
    // Replicate each signed scale into two words, then sign extend with SSHR.
    const uint8x16_t repeat = {0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1};
    asm volatile(R"(
        // Fused and up to four verify pairs use LDP and clear only live sums.
        // Each 64-byte activation record feeds two independent dots.
        // Interleave low/high halves of two pairs before either MLA.
        .macro group ptr, base, a, b
        .if %c[np] > \base
        .if %c[paired]
        ldp q12, q13, [\ptr]
        ldp q14, q15, [\ptr, #32]
        add \ptr, \ptr, #64
        .else
        ld1 {v12.16b-v15.16b}, [\ptr], #64
        .endif
        movi v8.4s, #0
        movi v9.4s, #0
        .if %c[np] > \base+1
        .if %c[paired]
        ldp q16, q17, [\ptr]
        ldp q18, q19, [\ptr, #32]
        add \ptr, \ptr, #64
        .else
        ld1 {v16.16b-v19.16b}, [\ptr], #64
        .endif
        movi v10.4s, #0
        movi v11.4s, #0
        .endif
        smmla v8.4s, v20.16b, v12.16b
        smmla v9.4s, v22.16b, v14.16b
        .if %c[np] > \base+1
        smmla v10.4s, v20.16b, v16.16b
        smmla v11.4s, v22.16b, v18.16b
        .endif
        smmla v8.4s, v21.16b, v13.16b
        smmla v9.4s, v23.16b, v15.16b
        .if %c[np] > \base+1
        smmla v10.4s, v21.16b, v17.16b
        smmla v11.4s, v23.16b, v19.16b
        .endif
        mla \a, v8.4s, v26.4s
        .if %c[np] > \base+1
        mla \b, v10.4s, v26.4s
        .endif
        mla \a, v9.4s, v27.4s
        .if %c[np] > \base+1
        mla \b, v11.4s, v27.4s
        .endif
        .endif
        .endm

        .macro subblock sb, ptr
        .if \sb < 2
        ldr q24, [%[h], #(\sb*128)]
        ldr q25, [%[h], #(\sb*128 + 64)]
        // Flip bit 5 in all four codes. Keep this plane for sb+2.
        eor v24.16b, v24.16b, v30.16b
        eor v25.16b, v25.16b, v30.16b
        .endif
        ldr q14, [%[l], #(\sb*128)]
        ldr q15, [%[l], #(\sb*128 + 64)]
        ldr h26, [%[s], #(\sb*8)]
        ldr h27, [%[s], #(\sb*8 + 32)]
        tbl v26.16b, {v26.16b}, %[repeat].16b
        tbl v27.16b, {v27.16b}, %[repeat].16b
        // Signed byte = 4*(code-32). SRI supplies the upper nibble
        // in bits 5:2, then AND clears the two stray low bits.
        shl v20.16b, v14.16b, #2
        shl v21.16b, v15.16b, #2
        .if \sb < 2
        shl v22.16b, v24.16b, #2
        shl v23.16b, v25.16b, #2
        sli v20.16b, v24.16b, #6
        sli v21.16b, v25.16b, #6
        .else
        ushr v22.16b, v24.16b, #2
        ushr v23.16b, v25.16b, #2
        sli v20.16b, v22.16b, #6
        sli v21.16b, v23.16b, #6
        .endif
        sshr v26.4s, v26.4s, #24
        sshr v27.4s, v27.4s, #24
        .if \sb < 2
        sri v22.16b, v14.16b, #2
        sri v23.16b, v15.16b, #2
        and v22.16b, v22.16b, v28.16b
        and v23.16b, v23.16b, v28.16b
        .else
        sri v24.16b, v14.16b, #2
        sri v25.16b, v15.16b, #2
        and v22.16b, v24.16b, v28.16b
        and v23.16b, v25.16b, v28.16b
        .endif
        group \ptr, 0, %0.4s, %1.4s
        group \ptr, 2, %2.4s, %3.4s
        group \ptr, 4, %4.4s, %5.4s
        group \ptr, 6, %6.4s, %7.4s
        .if (\sb & 1)
        add \ptr, \ptr, #(%c[np]*128)
        .endif
        .endm
        movi v28.16b, #252
        movi v30.16b, #170
        mov w9, #2
        .macro clear reg, idx
        .if !%c[paired] || %c[np] > \idx
        movi \reg, #0
        .endif
        .endm
        clear %0.4s, 0
        clear %1.4s, 1
        clear %2.4s, 2
        clear %3.4s, 3
        clear %4.4s, 4
        clear %5.4s, 5
        clear %6.4s, 6
        clear %7.4s, 7
        .purgem clear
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
        : [np] "i"(NP), [paired] "i"(Fused || NP <= 4), [repeat] "w"(repeat)
        : "x9", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
          "v24", "v25", "v26", "v27", "v28", "v29", "v30", "cc", "memory");
    for (int p = 0; p < NP; ++p) out[p] = a[p];
}
