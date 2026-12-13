// One 2x2 quadrant. Keep all four 32-stride chains per score live
// through the reduction, including when the caller repeats a tail row.
inline void dot_f16_2x2(int n, const __fp16 *x0, const __fp16 *x1,
                       const __fp16 *y0, const __fp16 *y1, float *out) {
#define AT_ZERO(i) "movi v" #i ".8h, #0\n"
#define AT_DOT(i,x,y) "fmla v" #i ".8h, v" #x ".8h, v" #y ".8h\n"
#define AT_REDUCE(a,b,c,d) \
    "fadd v" #a ".8h, v" #a ".8h, v" #c ".8h\n" \
    "fadd v" #b ".8h, v" #b ".8h, v" #d ".8h\n" \
    "fadd v" #a ".8h, v" #a ".8h, v" #b ".8h\n" \
    "fcvtl2 v" #b ".4s, v" #a ".8h\n" \
    "fcvtl v" #a ".4s, v" #a ".4h\n" \
    "fadd v" #a ".4s, v" #a ".4s, v" #b ".4s\n"
    __asm__ volatile(
        AT_ZERO(0) AT_ZERO(1) AT_ZERO(2) AT_ZERO(3)
        AT_ZERO(4) AT_ZERO(5) AT_ZERO(6) AT_ZERO(7)
        AT_ZERO(8) AT_ZERO(9) AT_ZERO(10) AT_ZERO(11)
        AT_ZERO(12) AT_ZERO(13) AT_ZERO(14) AT_ZERO(15)
        "cbz %w[n], 2f\n"
        "1: ld1 {v16.8h-v19.8h}, [%[x0]], #64\n"
        "ld1 {v24.8h-v27.8h}, [%[y0]], #64\n"
        "ld1 {v20.8h-v23.8h}, [%[x1]], #64\n"
        "ld1 {v28.8h-v31.8h}, [%[y1]], #64\n"
        AT_DOT(0,16,24) AT_DOT(1,17,25) AT_DOT(2,18,26) AT_DOT(3,19,27)
        AT_DOT(8,20,24) AT_DOT(9,21,25) AT_DOT(10,22,26) AT_DOT(11,23,27)
        AT_DOT(4,16,28) AT_DOT(5,17,29) AT_DOT(6,18,30) AT_DOT(7,19,31)
        "subs %w[n], %w[n], #32\n"
        AT_DOT(12,20,28) AT_DOT(13,21,29) AT_DOT(14,22,30) AT_DOT(15,23,31)
        "b.gt 1b\n"
        "2:\n"
        AT_REDUCE(0,1,2,3) AT_REDUCE(4,5,6,7)
        AT_REDUCE(8,9,10,11) AT_REDUCE(12,13,14,15)
        // Two levels of pairwise addition, just like vaddvq_f32.
        "faddp v0.4s, v0.4s, v4.4s\n"
        "faddp v8.4s, v8.4s, v12.4s\n"
        "faddp v0.4s, v0.4s, v8.4s\n"
        "str d0, [%[out]]\n"
        "add %[out], %[out], #16\n"
        "st1 {v0.d}[1], [%[out]]\n"
        : [x0] "+&r"(x0), [x1] "+&r"(x1), [y0] "+&r"(y0), [y1] "+&r"(y1),
          [n] "+&r"(n), [out] "+&r"(out)
        : : "memory", "cc", "v0","v1","v2","v3","v4","v5","v6","v7",
            "v8","v9","v10","v11","v12","v13","v14","v15","v16","v17","v18","v19",
            "v20","v21","v22","v23","v24","v25","v26","v27","v28","v29","v30","v31");
#undef AT_ZERO
#undef AT_DOT
#undef AT_REDUCE
}
