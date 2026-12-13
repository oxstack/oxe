// Eight rows, one Q8_K activation. Keep each high-bit plane in v8..15
// for both sub-blocks. SRI/SLI insert nibbles without sign extension.
// v0..7 accumulate low/high dots, outputs accumulate scaled integers.
// Two free SIMD registers carry the caller's FP32 accumulators.
OXE_VL_INLINE void oxe_q6_decode(const block_q6_Kx8 &w, const int8_t *x,
                               int32x4_t &lo, int32x4_t &hi) {
    const auto *l = w.ql;
    const auto *h = w.qh;
    const auto *s = w.scales;
    const auto *y = x + 64;
    asm volatile(R"(
        .macro unpack a,b,c,d,u,v,off
        ldp q16,q17,[%[l],#\off]
        and v20.16b,v\u\().16b,v27.16b
        and v21.16b,v\v\().16b,v27.16b
        and v18.16b,v\u\().16b,v26.16b
        and v19.16b,v\v\().16b,v26.16b
        sri v20.16b,v16.16b,#4
        sri v21.16b,v17.16b,#4
        sli v16.16b,v18.16b,#4
        sli v17.16b,v19.16b,#4
        sub v20.16b,v20.16b,v28.16b
        sub v21.16b,v21.16b,v28.16b
        sub v16.16b,v16.16b,v28.16b
        sub v17.16b,v17.16b,v28.16b
        sdot v\c\().4s,v20.16b,v25.16b
        sdot v\d\().4s,v21.16b,v25.16b
        sdot v\a\().4s,v16.16b,v24.16b
        sdot v\b\().4s,v17.16b,v24.16b
        .endm
        .macro fold a,b,c,d,off
        ldr d16,[%[s],#\off]
        addp v17.4s,v\a\().4s,v\b\().4s
        addp v18.4s,v\c\().4s,v\d\().4s
        sshll v16.8h,v16.8b,#0
        sshll2 v19.4s,v16.8h,#0
        sshll v16.4s,v16.4h,#0
        mla %0.4s,v17.4s,v16.4s
        mla %1.4s,v18.4s,v19.4s
        .endm
        .macro subgroup sb
        .if \sb < 2
        ldp q8,q9,[%[h],#(128*\sb)]
        ldp q10,q11,[%[h],#(128*\sb+32)]
        ldp q12,q13,[%[h],#(128*\sb+64)]
        ldp q14,q15,[%[h],#(128*\sb+96)]
        .else
        .irp r,v8.16b,v9.16b,v10.16b,v11.16b,v12.16b,v13.16b,v14.16b,v15.16b
        ushr \r,\r,#2
        .endr
        .endif
        add x9,%[x],#(16*\sb)
        add x10,%[y],#(16*\sb)
        ld1r {v24.2d},[x9],#8
        ld1r {v25.2d},[x10],#8
        .irp r,v0.4s,v1.4s,v2.4s,v3.4s,v4.4s,v5.4s,v6.4s,v7.4s
        movi \r,#0
        .endr
        unpack 0,1,4,5,8,9,(128*\sb)
        unpack 2,3,6,7,10,11,(128*\sb+32)
        ld1r {v24.2d},[x9]
        ld1r {v25.2d},[x10]
        unpack 0,1,4,5,12,13,(128*\sb+64)
        unpack 2,3,6,7,14,15,(128*\sb+96)
        fold 0,1,2,3,(8*\sb)
        fold 4,5,6,7,(8*\sb+32)
        .endm
        movi %0.4s,#0
        movi %1.4s,#0
        movi v26.16b,#3
        movi v27.16b,#48
        movi v28.16b,#32
        mov w11,#2
    1:
        subgroup 0
        subgroup 2
        subgroup 1
        subgroup 3
        add %[l],%[l],#512
        add %[h],%[h],#256
        add %[s],%[s],#64
        add %[x],%[x],#128
        add %[y],%[y],#128
        subs w11,w11,#1
        b.ne 1b
        .purgem subgroup
        .purgem unpack
        .purgem fold
    )" : "=&w"(lo), "=&w"(hi), [l] "+&r"(l), [h] "+&r"(h), [s] "+&r"(s),
         [x] "+&r"(x), [y] "+&r"(y)
       : : "x9","x10","x11","cc","memory",
           "v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13","v14","v15",
           "v16","v17","v18","v19","v20","v21","v24","v25","v26","v27","v28");
}
