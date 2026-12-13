// Four key rows by eight queries. For a single eight-query group, zip
// keys in registers. With multiple groups the caller packs keys once.
// Keep v0..7 for K, v8..11 for Q, v12 for key scales and v16..23
// for integer partials. The compiler assigns the eight output registers.
template<bool Packed>
static inline __attribute__((always_inline)) void oxe_qk8(
    int count, const void *k0, const void *k1, const void *k2, const void *k3,
    const void *q0, const void *q1, const float *d0, const float *d1,
    float32x4_t &a, float32x4_t &b, float32x4_t &c, float32x4_t &d,
    float32x4_t &e, float32x4_t &f, float32x4_t &g, float32x4_t &h) {
    asm volatile(R"(
        .macro keys lo,hi,ptr,off
        ldp q8,q9,[\ptr],#32
        ldp q10,q11,[\off],#32
        zip1 v\lo\().2d,v8.2d,v10.2d
        zip2 v\hi\().2d,v8.2d,v10.2d
        .endm
        .macro dot4 ptr,l,h
        ldp q8,q9,[\ptr]
        ldp q10,q11,[\ptr,#32]
        add \ptr,\ptr,#64
        smmla v\l\().4s,v0.16b,v8.16b
        smmla v\h\().4s,v4.16b,v8.16b
        smmla v\l\().4s,v1.16b,v9.16b
        smmla v\h\().4s,v5.16b,v9.16b
        smmla v\l\().4s,v2.16b,v10.16b
        smmla v\h\().4s,v6.16b,v10.16b
        smmla v\l\().4s,v3.16b,v11.16b
        smmla v\h\().4s,v7.16b,v11.16b
        .endm
        .macro fold a,b,l,h,dy,i,j
        zip1 v0.2d,v\l\().2d,v\h\().2d
        zip2 v1.2d,v\l\().2d,v\h\().2d
        fmul v2.4s,\dy,v12.s[\i]
        fmul v3.4s,\dy,v12.s[\j]
        scvtf v0.4s,v0.4s
        scvtf v1.4s,v1.4s
        fmla \a,v0.4s,v2.4s
        fmla \b,v1.4s,v3.4s
        .endm
        .irp reg,%0.4s,%1.4s,%2.4s,%3.4s,%4.4s,%5.4s,%6.4s,%7.4s
        movi \reg,#0
        .endr
    1:
        .if %c[packed]
        ldp q0,q1,[%[k0]]
        ldp q2,q3,[%[k0],#32]
        add %[k0],%[k0],#64
        ldp q4,q5,[%[k1]]
        ldp q6,q7,[%[k1],#32]
        add %[k1],%[k1],#64
        ldr q12,[%[k2]],#16
        .else
        ld1 {v12.h}[0],[%[k0]],#2
        ld1 {v12.h}[1],[%[k1]],#2
        ld1 {v12.h}[2],[%[k2]],#2
        ld1 {v12.h}[3],[%[k3]],#2
        keys 0,1,%[k0],%[k1]
        zip1 v2.2d,v9.2d,v11.2d
        zip2 v3.2d,v9.2d,v11.2d
        fcvtl v12.4s,v12.4h
        keys 4,5,%[k2],%[k3]
        zip1 v6.2d,v9.2d,v11.2d
        zip2 v7.2d,v9.2d,v11.2d
        .endif
        .irp reg,16,17,18,19,20,21,22,23
        movi v\reg\().4s,#0
        .endr
        dot4 %[q0],16,20
        dot4 %[q0],17,21
        ldr q13,[%[d0]],#16
        dot4 %[q1],18,22
        ldr q14,[%[d1]],#16
        dot4 %[q1],19,23
        fold %0.4s,%2.4s,16,17,v13.4s,0,1
        fold %4.4s,%6.4s,20,21,v13.4s,2,3
        fold %1.4s,%3.4s,18,19,v14.4s,0,1
        fold %5.4s,%7.4s,22,23,v14.4s,2,3
        subs %w[n],%w[n],#1
        b.ne 1b
        .purgem keys
        .purgem dot4
        .purgem fold
    )" : "=&w"(a), "=&w"(b), "=&w"(c), "=&w"(d), "=&w"(e), "=&w"(f), "=&w"(g), "=&w"(h),
         [k0] "+&r"(k0), [k1] "+&r"(k1), [k2] "+&r"(k2), [k3] "+&r"(k3),
         [q0] "+&r"(q0), [q1] "+&r"(q1), [d0] "+&r"(d0), [d1] "+&r"(d1), [n] "+&r"(count)
       : [packed] "i"(int(Packed))
       : "v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","v10","v11",
         "v12","v13","v14","v16","v17","v18","v19","v20","v21","v22","v23","cc","memory");
}
