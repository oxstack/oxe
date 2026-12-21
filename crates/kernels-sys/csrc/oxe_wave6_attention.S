// Full 32-position chunk. The eight score vectors survive the maximum
// reduction. The shared exp4 macro includes GGML's half-round trip.
entry oxe_w6_weights32
    lsl x1,x1,#2
    adr x8,.Lpoly
    ld1 {v16.4s,v17.4s,v18.4s},[x8]
    dup v19.4s,v16.s[0]
    dup v28.4s,v18.s[1]
    dup v29.4s,v18.s[2]
1:
    ldp q20,q21,[x0]
    ldp q22,q23,[x0,#32]
    ldp q24,q25,[x0,#64]
    ldp q26,q27,[x0,#96]
    add x0,x0,x1
    fmul v1.4s,v20.4s,v0.s[0]
    fmul v2.4s,v21.4s,v0.s[0]
    fmul v3.4s,v22.4s,v0.s[0]
    fmul v4.4s,v23.4s,v0.s[0]
    fmul v5.4s,v24.4s,v0.s[0]
    fmul v6.4s,v25.4s,v0.s[0]
    fmul v7.4s,v26.4s,v0.s[0]
    fmul v30.4s,v27.4s,v0.s[0]
    fmax v1.4s,v1.4s,v3.4s
    fmax v2.4s,v2.4s,v4.4s
    fmax v5.4s,v5.4s,v7.4s
    fmax v6.4s,v6.4s,v30.4s
    fmax v1.4s,v1.4s,v5.4s
    fmax v2.4s,v2.4s,v6.4s
    fmax v1.4s,v1.4s,v2.4s
    fmaxv s30,v1.4s
    str s30,[x4],#4
    fneg s30,s30
    dup v30.4s,v30.s[0]
    movi v31.4s,#0
    .irp i,20,21,22,23,24,25,26,27
    exp4 v\i,x2,30,31,1
    .endr
    faddp v31.4s,v31.4s,v31.4s
    faddp s31,v31.2s
    str s31,[x5],#4
    subs w3,w3,#1
    b.ne 1b
finish oxe_w6_weights32

// For a complete 32-cell chunk the four FMA chains have one term
// each. Keep the +0 seed (including signed zeros) and reduce two
// adjacent output channels together, in the reference's (0+2)+(1+3) order.
.macro w6_half a,b,c,d,dst
    .irp i,4,5,6,7
    clearvec \i
    .endr
    fmla v4.8h,v0.8h,v\a\().8h
    fmla v5.8h,v1.8h,v\b\().8h
    fmla v6.8h,v2.8h,v\c\().8h
    fmla v7.8h,v3.8h,v\d\().8h
    fadd v4.8h,v4.8h,v6.8h
    fadd v5.8h,v5.8h,v7.8h
    fadd v4.8h,v4.8h,v5.8h
    fcvtl v5.4s,v4.4h
    fcvtl2 v4.4s,v4.8h
    fadd v\dst\().4s,v5.4s,v4.4s
.endm
entry oxe_w6_half32
    fmov x9,d8
    fmov x10,d9
    fmov x11,d10
    fmov x12,d11
    lsl x1,x1,#1
    lsl x5,x2,#2
    add x6,x4,x5
    add x7,x6,x5
    add x8,x7,x5
    ldp q16,q17,[x3]
    ldp q18,q19,[x3,#32]
    ldp q20,q21,[x3,#64]
    ldp q22,q23,[x3,#96]
    ldp q24,q25,[x3,#128]
    ldp q26,q27,[x3,#160]
    ldp q28,q29,[x3,#192]
    ldp q30,q31,[x3,#224]
1:
    ldp q0,q1,[x0]
    ldp q2,q3,[x0,#32]
    add x0,x0,x1
    w6_half 16,17,18,19,8
    w6_half 20,21,22,23,9
    w6_half 24,25,26,27,10
    w6_half 28,29,30,31,11
    ldp q0,q1,[x0]
    ldp q2,q3,[x0,#32]
    add x0,x0,x1
    w6_half 16,17,18,19,4
    faddp v8.4s,v8.4s,v4.4s
    w6_half 20,21,22,23,4
    faddp v9.4s,v9.4s,v4.4s
    w6_half 24,25,26,27,4
    faddp v10.4s,v10.4s,v4.4s
    w6_half 28,29,30,31,4
    faddp v11.4s,v11.4s,v4.4s
    faddp v8.4s,v8.4s,v9.4s
    faddp v10.4s,v10.4s,v11.4s
    str d8,[x4],#8
    st1 {v8.d}[1],[x6],#8
    str d10,[x7],#8
    st1 {v10.d}[1],[x8],#8
    subs w2,w2,#2
    b.ne 1b
    fmov d8,x9
    fmov d9,x10
    fmov d10,x11
    fmov d11,x12
finish oxe_w6_half32
.purgem w6_half

// x0 points to a Q8_0 block scale. x5 selects a 16- or 8-code slice.
// Fold d*p into PV, eliminating the second float scratch matrix.
.macro w6_pv heads
entry oxe_w6_pv_\heads
    lsl x4,x4,#2
.if \heads == 8
    adr x7,.Lextend
    ldp q2,q3,[x7]
.else
    // Like PV8, gather each signed byte into bits 31:24 for SCVTF.
    // ORR selects bytes 8..15 without changing the 0xff zero-fill indices.
    fmov x8,d8
    fmov x9,d9
    fmov x10,d10
    fmov x11,d11
    adr x7,.Lextend
    ldp q8,q9,[x7]
    movi v10.16b,8
    orr v11.16b,v9.16b,v10.16b
    orr v10.16b,v8.16b,v10.16b
.endif
    .irp i,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
    clearvec \i
    .endr
1:
    ldr h5,[x0]
.if \heads == 8
    ldr d6,[x0,x5]
    ldp q4,q7,[x2],#32
    fcvt s5,h5
    add x0,x0,x1
    tbl v0.16b,{v6.16b},v2.16b
    tbl v1.16b,{v6.16b},v3.16b
    fmul v4.4s,v4.4s,v5.s[0]
    fmul v5.4s,v7.4s,v5.s[0]
    scvtf v0.4s,v0.4s,#24
    scvtf v1.4s,v1.4s,#24
    pv8step 16,17,4,0
    pv8step 18,19,4,1
    pv8step 20,21,4,2
    pv8step 22,23,4,3
    pv8step 24,25,5,0
    pv8step 26,27,5,1
    pv8step 28,29,5,2
    pv8step 30,31,5,3
.else
    ldr q6,[x0,x5]
    ldr q4,[x2],#16
    fcvt s5,h5
    add x0,x0,x1
    fmul v4.4s,v4.4s,v5.s[0]
    tbl v0.16b,{v6.16b},v8.16b
    tbl v1.16b,{v6.16b},v9.16b
    tbl v2.16b,{v6.16b},v10.16b
    tbl v3.16b,{v6.16b},v11.16b
    scvtf v0.4s,v0.4s,#24
    scvtf v1.4s,v1.4s,#24
    scvtf v2.4s,v2.4s,#24
    scvtf v3.4s,v3.4s,#24
    pv4step 16,17,18,19,0
    pv4step 20,21,22,23,1
    pv4step 24,25,26,27,2
    pv4step 28,29,30,31,3
.endif
    subs w6,w6,#1
    b.ne 1b
.if \heads == 8
    stp q16,q17,[x3]
    add x3,x3,x4
    stp q18,q19,[x3]
    add x3,x3,x4
    stp q20,q21,[x3]
    add x3,x3,x4
    stp q22,q23,[x3]
    add x3,x3,x4
    stp q24,q25,[x3]
    add x3,x3,x4
    stp q26,q27,[x3]
    add x3,x3,x4
    stp q28,q29,[x3]
    add x3,x3,x4
    stp q30,q31,[x3]
    add x3,x3,x4
.else
    stp q16,q17,[x3]
    stp q18,q19,[x3,#32]
    fmov d8,x8
    fmov d9,x9
    fmov d10,x10
    fmov d11,x11
    add x3,x3,x4
    stp q20,q21,[x3]
    stp q22,q23,[x3,#32]
    add x3,x3,x4
    stp q24,q25,[x3]
    stp q26,q27,[x3,#32]
    add x3,x3,x4
    stp q28,q29,[x3]
    stp q30,q31,[x3,#32]
.endif
finish oxe_w6_pv_\heads
.endm
w6_pv 4
w6_pv 8

// Four V channels shared by all sixteen heads. Preserve time order.
entry oxe_w6_pv_16
    lsl x4,x4,#2
    adr x7,.Lextend
    ldr q2,[x7]
    .irp i,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
    clearvec \i
    .endr
1:
    ldr h5,[x0]
    ldr s6,[x0,x5]
    ldp q1,q3,[x2]
    ldp q4,q7,[x2,#32]
    add x2,x2,#64
    fcvt s5,h5
    add x0,x0,x1
    tbl v0.16b,{v6.16b},v2.16b
    .irp i,1,3,4,7
    fmul v\i\().4s,v\i\().4s,v5.s[0]
    .endr
    scvtf v0.4s,v0.4s,#24
    fmla v16.4s,v0.4s,v1.s[0]
    fmla v17.4s,v0.4s,v1.s[1]
    fmla v18.4s,v0.4s,v1.s[2]
    fmla v19.4s,v0.4s,v1.s[3]
    fmla v20.4s,v0.4s,v3.s[0]
    fmla v21.4s,v0.4s,v3.s[1]
    fmla v22.4s,v0.4s,v3.s[2]
    fmla v23.4s,v0.4s,v3.s[3]
    fmla v24.4s,v0.4s,v4.s[0]
    fmla v25.4s,v0.4s,v4.s[1]
    fmla v26.4s,v0.4s,v4.s[2]
    fmla v27.4s,v0.4s,v4.s[3]
    fmla v28.4s,v0.4s,v7.s[0]
    fmla v29.4s,v0.4s,v7.s[1]
    fmla v30.4s,v0.4s,v7.s[2]
    fmla v31.4s,v0.4s,v7.s[3]
    subs w6,w6,#1
    b.ne 1b
    .irp i,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
    str q\i,[x3]
    add x3,x3,x4
    .endr
finish oxe_w6_pv_16

// Chunk rescale. Same ordered FMA and final two multiplies as Wave 4.
entry oxe_w6_merge
    lsl x2,x2,#2
    cmp w6,#64
    b.lo 4f
1:
    mov w7,w0
    mov x8,x1
    mov x9,x3
    .irp i,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
    clearvec \i
    .endr
2:
    ldr s1,[x9],#4
    fcmp s1,#0.0
    b.eq 3f
    .irp i,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
    ldr q2,[x8,#((\i-16)*16)]
    fmla v\i\().4s,v2.4s,v1.s[0]
    .endr
3:
    add x8,x8,x2
    subs w7,w7,#1
    b.ne 2b
    .irp i,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
    ldr q2,[x4,#((\i-16)*16)]
    fmul v\i\().4s,v\i\().4s,v0.s[0]
    fmul v\i\().4s,v\i\().4s,v2.4s
    str q\i,[x5,#((\i-16)*16)]
    .endr
    add x1,x1,#256
    add x4,x4,#256
    add x5,x5,#256
    subs w6,w6,#64
    cmp w6,#64
    b.hs 1b
    cbz w6,5f
4:
1:
    mov w7,w0
    mov x8,x1
    mov x9,x3
    .irp i,16,17,18,19
    clearvec \i
    .endr
2:
    ldr s1,[x9],#4
    fcmp s1,#0.0
    b.eq 3f
    .irp i,16,17,18,19
    ldr q2,[x8,#((\i-16)*16)]
    fmla v\i\().4s,v2.4s,v1.s[0]
    .endr
3:
    add x8,x8,x2
    subs w7,w7,#1
    b.ne 2b
    .irp i,16,17,18,19
    ldr q2,[x4,#((\i-16)*16)]
    fmul v\i\().4s,v\i\().4s,v0.s[0]
    fmul v\i\().4s,v\i\().4s,v2.4s
    str q\i,[x5,#((\i-16)*16)]
    .endr
    add x1,x1,#64
    add x4,x4,#64
    add x5,x5,#64
    subs w6,w6,#16
    b.ne 1b
5:
finish oxe_w6_merge

// Two adjacent V channels by two heads. Finish both head pairs
// before advancing V, so even a 128 KiB V tile needs only one sweep.
.macro w6_dot_pair ptr,off,a,b,c,d,e,f,g,h
    ldp q8,q9,[\ptr,#\off]
    ldp q10,q11,[\ptr,#(\off+32)]
    fmla v\a\().8h,v8.8h,v0.8h
    fmla v\b\().8h,v9.8h,v1.8h
    fmla v\c\().8h,v10.8h,v2.8h
    fmla v\d\().8h,v11.8h,v3.8h
    fmla v\e\().8h,v8.8h,v4.8h
    fmla v\f\().8h,v9.8h,v5.8h
    fmla v\g\().8h,v10.8h,v6.8h
    fmla v\h\().8h,v11.8h,v7.8h
.endm
entry oxe_w6_half256
    fmov x12,d8
    fmov x13,d9
    fmov x14,d10
    fmov x15,d11
    lsl x1,x1,#1
    lsl x5,x2,#2
1:
    mov x7,x4
    add x8,x0,x1
    mov x9,x3
    mov w11,#2
2:
    add x10,x9,#512
    add x6,x7,x5
    .irp i,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
    clearvec \i
    .endr
    .irp off,0,64,128,192,256,320,384,448
    ldp q0,q1,[x9,#\off]
    ldp q2,q3,[x9,#(\off+32)]
    ldp q4,q5,[x10,#\off]
    ldp q6,q7,[x10,#(\off+32)]
    w6_dot_pair x0,\off,16,17,18,19,20,21,22,23
    w6_dot_pair x8,\off,24,25,26,27,28,29,30,31
    .endr
    reduce 16,17,18,19,x7
    reduce 20,21,22,23,x6
    reduce 24,25,26,27,x7
    reduce 28,29,30,31,x6
    add x9,x9,#1024
    add x7,x4,x5,lsl #1
    subs w11,w11,#1
    b.ne 2b
    add x4,x4,#8
    add x0,x0,x1,lsl #1
    subs w2,w2,#2
    b.ne 1b
    fmov d8,x12
    fmov d9,x13
    fmov d10,x14
    fmov d11,x15
finish oxe_w6_half256
.purgem w6_dot_pair
