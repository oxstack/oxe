// Shared by the fused two-level tile and IQ4_NL. Each group of eight
// registers is ordered by token pair, then row pair. v0..7 stay live
// across the entire K dimension. v24..31 are recycled for the scale fold.
#define PF_ZERO(r) "movi v" #r ".4s, #0\n"
#define PF_CVT(r) "scvtf v" #r ".4s, v" #r ".4s\n"
#define PF_ACC(op) op(0) op(1) op(2) op(3) op(4) op(5) op(6) op(7)
#define PF_A(op) op(8) op(9) op(10) op(11) op(12) op(13) op(14) op(15)
#define PF_B(op) op(16) op(17) op(18) op(19) op(20) op(21) op(22) op(23)

#define PF_STEP(a,b,c,d,e,f,g,h,u,v) \
    "ld1 {v24.16b-v27.16b}, [%[x]], #64\n" \
    "smmla v" #a ".4s, v24.16b, v" #u ".16b\n" \
    "smmla v" #b ".4s, v24.16b, v" #v ".16b\n" \
    "smmla v" #c ".4s, v25.16b, v" #u ".16b\n" \
    "smmla v" #d ".4s, v25.16b, v" #v ".16b\n" \
    "smmla v" #e ".4s, v26.16b, v" #u ".16b\n" \
    "smmla v" #f ".4s, v26.16b, v" #v ".16b\n" \
    "smmla v" #g ".4s, v27.16b, v" #u ".16b\n" \
    "smmla v" #h ".4s, v27.16b, v" #v ".16b\n"
#define PF_DOT16(...) \
    "ld1 {v28.16b-v31.16b}, [%[w]], #64\n" \
    PF_STEP(__VA_ARGS__,28,29) PF_STEP(__VA_ARGS__,30,31)
#define PF_DOT_B PF_DOT16(16,17,18,19,20,21,22,23)

// Broadcast adjacent dx values as [a,a,b,b] and dw as [c,d,c,d].
#define PF_SCALES(xoff,woff) \
    "ldp q24, q25, [%[dx], #" #xoff "]\n" \
    "ldr q30, [%[dw], #" #woff "]\n" \
    "zip1 v26.4s, v24.4s, v24.4s\n" \
    "zip2 v27.4s, v24.4s, v24.4s\n" \
    "zip1 v28.4s, v25.4s, v25.4s\n" \
    "zip2 v29.4s, v25.4s, v25.4s\n" \
    "dup v31.2d, v30.d[1]\n" \
    "dup v30.2d, v30.d[0]\n"
#define PF_LANES(op) \
    op(0,8,16,26,30) op(1,9,17,26,31) op(2,10,18,27,30) op(3,11,19,27,31) \
    op(4,12,20,28,30) op(5,13,21,28,31) op(6,14,22,29,30) op(7,15,23,29,31)
#define PF_SCALE_B(i,a,b,x,w) "fmul v" #b ".4s, v" #x ".4s, v" #w ".4s\n"
#define PF_FOLD(i,a,b,x,w) "fmla v" #i ".4s, v" #a ".4s, v" #b ".4s\n"
#define PF_STORE_PAIR(i,j) \
    "zip1 v24.2d, v" #i ".2d, v" #j ".2d\n" \
    "zip2 v25.2d, v" #i ".2d, v" #j ".2d\n" \
    "stp q24, q25, [%[y]], #32\n"
#define PF_STORE PF_STORE_PAIR(0,1) PF_STORE_PAIR(2,3) PF_STORE_PAIR(4,5) PF_STORE_PAIR(6,7)
#define PF_REGS "cc", "memory", "v0","v1","v2","v3","v4","v5","v6","v7", \
    "v8","v9","v10","v11","v12","v13","v14","v15","v16","v17","v18","v19", \
    "v20","v21","v22","v23","v24","v25","v26","v27","v28","v29","v30","v31"

#define PF_MLA(i,a,b,x,w) "mla v" #a ".4s, v" #b ".4s, v" #w ".4s\n"
#define PF_TWO(count,extra) \
    __asm__ volatile( \
        PF_ACC(PF_ZERO) \
        "cbz %[n], 3f\n" \
        "1: mov %w[s], #" #count "\n" \
        PF_A(PF_ZERO) \
        "2: prfm pldl1keep, [%[w], #256]\n" \
        PF_B(PF_ZERO) PF_DOT_B extra \
        "ldr d24, [%[sc]], #8\n" \
        "subs %w[s], %w[s], #1\n" \
        "sxtl v24.4s, v24.4h\n" \
        "dup v30.2d, v24.d[0]\n" \
        "dup v31.2d, v24.d[1]\n" \
        PF_LANES(PF_MLA) \
        "b.ne 2b\n" \
        PF_SCALES(0,0) PF_A(PF_CVT) PF_LANES(PF_SCALE_B) \
        "add %[dx], %[dx], #32\n" \
        "add %[dw], %[dw], #16\n" \
        "subs %[n], %[n], #1\n" \
        PF_LANES(PF_FOLD) \
        "b.ne 1b\n" \
        "3:\n" PF_STORE \
        : [x] "+&r"(x), [w] "+&r"(w), [dx] "+&r"(dx), [dw] "+&r"(dw), \
          [sc] "+&r"(wsc), [n] "+&r"(nchunk), [s] "=&r"(sub), [y] "+&r"(y) \
        : : PF_REGS)

// A and B dots occupy v8..15 and v16..23. Round B first, then
// fuse A into B, then add the pair to the running sum separately.
#define PF_PRODUCT(op,x,a,b,c,d) \
    "fmul v24.4s, v30.4s, v" #x ".4s\n" \
    "fmul v25.4s, v31.4s, v" #x ".4s\n" \
    #op " v" #a ".4s, v24.4s, v" #c ".4s\n" \
    #op " v" #b ".4s, v25.4s, v" #d ".4s\n"
#define PF_ADD(i,a,b,x,w) "fadd v" #i ".4s, v" #i ".4s, v" #b ".4s\n"
#define PF_DOT_A PF_DOT16(8,9,10,11,12,13,14,15)
#define PF_PAIR() \
    __asm__ volatile( \
        PF_ACC(PF_ZERO) \
        "cbz %[n], 2f\n" \
        "1: prfm pldl1keep, [%[w], #256]\n" \
        PF_A(PF_ZERO) PF_DOT_A PF_DOT_A \
        PF_B(PF_ZERO) PF_DOT_B PF_DOT_B \
        PF_SCALES(32,16) PF_B(PF_CVT) \
        PF_PRODUCT(fmul,26,16,17,16,17) PF_PRODUCT(fmul,27,18,19,18,19) \
        PF_PRODUCT(fmul,28,20,21,20,21) PF_PRODUCT(fmul,29,22,23,22,23) \
        PF_SCALES(0,0) PF_A(PF_CVT) \
        PF_PRODUCT(fmla,26,16,17,8,9) PF_PRODUCT(fmla,27,18,19,10,11) \
        PF_PRODUCT(fmla,28,20,21,12,13) PF_PRODUCT(fmla,29,22,23,14,15) \
        "add %[dx], %[dx], #64\n" \
        "add %[dw], %[dw], #32\n" \
        "subs %[n], %[n], #1\n" \
        PF_LANES(PF_ADD) \
        "b.ne 1b\n" \
        "2:\n" PF_STORE \
        : [x] "+&r"(x), [w] "+&r"(w), [dx] "+&r"(dx), [dw] "+&r"(dw), \
          [n] "+&r"(npair), [y] "+&r"(y) : : PF_REGS)
