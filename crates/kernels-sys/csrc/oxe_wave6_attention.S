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

// Four heads. Hold all four probability rows across the channel loop.
.macro w6_half a,b,c,d,ptr
    movi v4.4s,#0
    movi v5.4s,#0
    movi v6.4s,#0
    movi v7.4s,#0
    fmla v4.8h,v0.8h,v\a\().8h
    fmla v5.8h,v1.8h,v\b\().8h
    fmla v6.8h,v2.8h,v\c\().8h
    fmla v7.8h,v3.8h,v\d\().8h
    reduce 4,5,6,7,\ptr
.endm
entry oxe_w6_half32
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
    w6_half 16,17,18,19,x4
    w6_half 20,21,22,23,x6
    w6_half 24,25,26,27,x7
    w6_half 28,29,30,31,x8
    subs w2,w2,#1
    b.ne 1b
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
    sshll2 v7.8h,v6.16b,#0
    sshll v6.8h,v6.8b,#0
    fmul v4.4s,v4.4s,v5.s[0]
    sshll v2.4s,v7.4h,#0
    sshll2 v3.4s,v7.8h,#0
    sshll v0.4s,v6.4h,#0
    sshll2 v1.4s,v6.8h,#0
    scvtf v0.4s,v0.4s
    scvtf v1.4s,v1.4s
    scvtf v2.4s,v2.4s
    scvtf v3.4s,v3.4s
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

// Chunk rescale. Same ordered FMA and final two multiplies as Wave 4.
entry oxe_w6_merge
    lsl x2,x2,#2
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
    b.ne 1b
finish oxe_w6_merge

// Two V channels by two heads. Each 32-cell step loads four vectors
// per dot on average, sharing both the weights and the V rows.
.macro w6_dot_pair ptr,a,b,c,d,e,f,g,h
    ldp q8,q9,[\ptr]
    ldp q10,q11,[\ptr,#32]
    add \ptr,\ptr,#64
    fmla v\a\().8h,v8.8h,v0.8h
    fmla v\b\().8h,v9.8h,v1.8h
    fmla v\c\().8h,v10.8h,v2.8h
    fmla v\d\().8h,v11.8h,v3.8h
    fmla v\e\().8h,v8.8h,v4.8h
    fmla v\f\().8h,v9.8h,v5.8h
    fmla v\g\().8h,v10.8h,v6.8h
    fmla v\h\().8h,v11.8h,v7.8h
.endm
entry oxe_w6_half_pair
    fmov x12,d8
    fmov x13,d9
    fmov x14,d10
    fmov x15,d11
    lsl x1,x1,#1
    add x6,x4,x2,lsl #2
1:
    mov x7,x0
    add x8,x0,x1
    mov x9,x3
    add x10,x3,x5,lsl #1
    mov w11,w5
    .irp i,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
    clearvec \i
    .endr
2:
    ldp q0,q1,[x9]
    ldp q2,q3,[x9,#32]
    add x9,x9,#64
    ldp q4,q5,[x10]
    ldp q6,q7,[x10,#32]
    add x10,x10,#64
    w6_dot_pair x7,16,17,18,19,20,21,22,23
    w6_dot_pair x8,24,25,26,27,28,29,30,31
    subs w11,w11,#32
    b.ne 2b
    reduce 16,17,18,19,x4
    reduce 20,21,22,23,x6
    reduce 24,25,26,27,x4
    reduce 28,29,30,31,x6
    add x0,x0,x1,lsl #1
    subs w2,w2,#2
    b.ne 1b
    fmov d8,x12
    fmov d9,x13
    fmov d10,x14
    fmov d11,x15
finish oxe_w6_half_pair
.purgem w6_dot_pair
