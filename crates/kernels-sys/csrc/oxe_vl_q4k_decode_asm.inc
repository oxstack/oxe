// Decode eight rows against one Q8_K block. Stream the original 8-byte
// activation chunks directly with LD1R. v10..13 and v14..17 are the low
// and high nibble dots. Each SDOT chain gets seven independent intervening
// dots. Leave the final minimum subtraction to the compiler as in verify.
OXE_VL_INLINE void oxe_q4k_decode_block(const block_q4_Kx8 &w, const int8_t *x,
                                       int16x8_t sums, float32x4_t d0, float32x4_t d1,
                                       float32x4_t &a0, float32x4_t &a1,
                                       int32x4_t &b0, int32x4_t &b1) {
    const uint8_t *q = w.qs, *s = w.scales;
    const int8_t *y = x + 32;
    // Each 12-byte record holds four scales, four mins and four shared
    // bytes. Gather two records together, splitting those shared bytes
    // into low (scale) and high (min) nibbles before inserting bits 4..5.
    const uint8x16_t first = {0,1,2,3,4,5,6,7,12,13,14,15,16,17,18,19};
    const uint8x16_t last = {8,9,10,11,8,9,10,11,20,21,22,23,20,21,22,23};
    const int8x16_t shift = {0,0,0,0,-4,-4,-4,-4,0,0,0,0,-4,-4,-4,-4};
    asm volatile(R"(
        .macro step off
        ldp q18, q19, [%[q], #\off]
        ldp q20, q21, [%[q], #(\off + 32)]
        ld1r {v26.2d}, [%[x]], #8
        ld1r {v27.2d}, [%[y]], #8
        and v22.16b, v18.16b, v28.16b
        and v23.16b, v19.16b, v28.16b
        and v24.16b, v20.16b, v28.16b
        and v25.16b, v21.16b, v28.16b
        ushr v18.16b, v18.16b, #4
        ushr v19.16b, v19.16b, #4
        ushr v20.16b, v20.16b, #4
        ushr v21.16b, v21.16b, #4
        sdot v10.4s, v22.16b, v26.16b
        sdot v11.4s, v23.16b, v26.16b
        sdot v12.4s, v24.16b, v26.16b
        sdot v13.4s, v25.16b, v26.16b
        sdot v14.4s, v18.16b, v27.16b
        sdot v15.4s, v19.16b, v27.16b
        sdot v16.4s, v20.16b, v27.16b
        sdot v17.4s, v21.16b, v27.16b
        .endm
        movi v28.16b, #15
        movi v29.16b, #63
        mov w9, #4
    1:
        .irp r,v10.4s,v11.4s,v12.4s,v13.4s,v14.4s,v15.4s,v16.4s,v17.4s
        movi \r, #0
        .endr
        ldr q30, [%[s]]
        ldr d31, [%[s], #16]
        step 0
        tbl v18.16b, {v30.16b,v31.16b}, %[first].16b
        tbl v31.16b, {v30.16b,v31.16b}, %[last].16b
        ushr v19.16b, v18.16b, #6
        ushl v31.16b, v31.16b, %[shift].16b
        and v30.16b, v18.16b, v29.16b
        sli v31.16b, v19.16b, #4
        step 64
        trn1 v18.4s, v30.4s, v31.4s
        trn2 v31.4s, v30.4s, v31.4s
        ushll v20.8h, v31.8b, #0
        ushll2 v21.8h, v31.16b, #0
        ushll v30.8h, v18.8b, #0
        ushll2 v31.8h, v18.16b, #0
        smlal %2.4s, v20.4h, %[bs].h[0]
        smlal2 %3.4s, v20.8h, %[bs].h[0]
        smlal %2.4s, v21.4h, %[bs].h[1]
        smlal2 %3.4s, v21.8h, %[bs].h[1]
        step 128
        step 192
        add %[q], %[q], #256
        addp v10.4s, v10.4s, v11.4s
        addp v12.4s, v12.4s, v13.4s
        addp v14.4s, v14.4s, v15.4s
        addp v16.4s, v16.4s, v17.4s
        ushll v22.4s, v30.4h, #0
        ushll2 v23.4s, v30.8h, #0
        ushll v24.4s, v31.4h, #0
        ushll2 v25.4s, v31.8h, #0
        mul v10.4s, v10.4s, v22.4s
        mul v12.4s, v12.4s, v23.4s
        mul v14.4s, v14.4s, v24.4s
        mul v16.4s, v16.4s, v25.4s
        scvtf v10.4s, v10.4s
        scvtf v12.4s, v12.4s
        scvtf v14.4s, v14.4s
        scvtf v16.4s, v16.4s
        ext %[bs].16b, %[bs].16b, %[bs].16b, #4
        add %[s], %[s], #24
        fmla %0.4s, %[d0].4s, v10.4s
        fmla %1.4s, %[d1].4s, v12.4s
        add %[x], %[x], #32
        add %[y], %[y], #32
        fmla %0.4s, %[d0].4s, v14.4s
        fmla %1.4s, %[d1].4s, v16.4s
        subs w9, w9, #1
        b.ne 1b
        .purgem step
    )"
        : "+&w"(a0), "+&w"(a1), "+&w"(b0), "+&w"(b1), [bs] "+&x"(sums),
          [q] "+&r"(q), [s] "+&r"(s), [x] "+&r"(x), [y] "+&r"(y)
        : [first] "w"(first), [last] "w"(last), [shift] "w"(shift),
          [d0] "w"(d0), [d1] "w"(d1)
        : "x9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17",
          "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26",
          "v27", "v28", "v29", "v30", "v31", "cc", "memory");
}
