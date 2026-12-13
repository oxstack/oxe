// pg_mk_f32_elem, packed K rounded to eight by the caller. v16..31
// stay live across the entire reduction. v0..7 hold widened B rows,
// v8..11 retain four packed rows across the low/high boundary. Reload
// the remaining two pairs to leave room for double-buffered A.
#define PG_A(lo, hi, off) \
    "ldr q" #hi ", [%[a], #" #off "]\n" \
    "fcvtl v" #lo ".4s, v" #hi ".4h\n" \
    "fcvtl2 v" #hi ".4s, v" #hi ".8h\n"
#define PG_ROW(i, j, b, lo, hi, lane) \
    "fmla v" #i ".4s, v" #lo ".4s, v" #b ".s[" #lane "]\n" \
    "fmla v" #j ".4s, v" #hi ".4s, v" #b ".s[" #lane "]\n"
#define PG_STEP(lo, hi, lane, next) \
    PG_ROW(16, 17, 0, lo, hi, lane) \
    PG_ROW(18, 19, 1, lo, hi, lane) \
    PG_ROW(20, 21, 2, lo, hi, lane) \
    PG_ROW(22, 23, 3, lo, hi, lane) \
    next \
    PG_ROW(24, 25, 4, lo, hi, lane) \
    PG_ROW(26, 27, 5, lo, hi, lane) \
    PG_ROW(28, 29, 6, lo, hi, lane) \
    PG_ROW(30, 31, 7, lo, hi, lane)
#define PG_B(op, shape) \
    op " v0.4s, v8." shape "\n" op " v1.4s, v9." shape "\n" \
    op " v2.4s, v10." shape "\n" op " v3.4s, v11." shape "\n" \
    op " v4.4s, v4." shape "\n" op " v5.4s, v5." shape "\n" \
    op " v6.4s, v6." shape "\n" op " v7.4s, v7." shape "\n"
    for (int half = 0; half < 2; ++half) {
        const __fp16 * a = Ap + half * 8;
        const __fp16 * b = Bp;
        int left = K;
        asm volatile(
            ".irp reg,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31\n"
            "movi v\\reg\\().4s, #0\n .endr\n"
            "cmp %w[k], #0\n b.le 2f\n"
            "1:\n"
            "ldp q8, q9, [%[b]]\n ldp q10, q11, [%[b], #32]\n"
            "ldp q4, q5, [%[b], #64]\n ldp q6, q7, [%[b], #96]\n"
            PG_A(12, 13, 0)
            PG_B("fcvtl", "4h")
            PG_STEP(12, 13, 0, PG_A(14, 15, 32))
            PG_STEP(14, 15, 1, PG_A(12, 13, 64))
            PG_STEP(12, 13, 2, PG_A(14, 15, 96))
            PG_STEP(14, 15, 3, PG_A(12, 13, 128))
            "ldp q4, q5, [%[b], #64]\n ldp q6, q7, [%[b], #96]\n"
            "add %[b], %[b], #128\n"
            PG_B("fcvtl2", "8h")
            PG_STEP(12, 13, 0, PG_A(14, 15, 160))
            PG_STEP(14, 15, 1, PG_A(12, 13, 192))
            PG_STEP(12, 13, 2, PG_A(14, 15, 224))
            PG_STEP(14, 15, 3, "add %[a], %[a], #256\n subs %w[k], %w[k], #8\n")
            "b.gt 1b\n"
            "2:\n"
            "stp q16, q17, [%[t]]\n stp q18, q19, [%[t], #64]\n"
            "stp q20, q21, [%[t], #128]\n stp q22, q23, [%[t], #192]\n"
            "stp q24, q25, [%[t], #256]\n stp q26, q27, [%[t], #320]\n"
            "stp q28, q29, [%[t], #384]\n stp q30, q31, [%[t], #448]\n"
            : [a] "+&r"(a), [b] "+&r"(b), [k] "+&r"(left)
            : [t] "r"(T + half * 8)
            : "memory", "cc", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
              "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
              "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
              "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
    }
#undef PG_B
#undef PG_STEP
#undef PG_ROW
#undef PG_A
