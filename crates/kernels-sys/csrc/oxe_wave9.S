#if defined(__linux__) && defined(__ARM_FEATURE_MATMUL_INT8) && !defined(KERNELS_SYS_APPLE_LINUX) && !defined(WAVE14_TRIAL) && !defined(WAVE14_VERIFY)
#define OXE_DECODE_PAIR ldp
#define OXE_DECODE_PREFETCH pldl1keep
#else
#define OXE_DECODE_PAIR ldnp
#define OXE_DECODE_PREFETCH pldl1strm
#endif
// Native 8x8 panels. x0 gate, x1 up, x2 Q8_K, x3 dst,
// w4 8-row groups, w5 256-column blocks. Reuse Wave 2's exact exp4.
// Wave 10 passes a 256-float tile in x3, packed output in x4 and
// 32 or 64 row groups in w5. K is always 2048 on those entry points.
// v24..27 FP32 gate/up, v28..31 integer bias (Q4) or block sum (Q6).
.macro gu_start pack,workspace=0
    stp d8,d9,[sp,-64]!
    stp d10,d11,[sp,16]
    stp d12,d13,[sp,32]
    stp d14,d15,[sp,48]
.if \pack || \workspace
    sub sp,sp,112
.endif
.if \pack
    // x3 is a reusable 256-float tile, x4 the Q8_K destination.
    stp x3,x4,[sp,32]
    mov w4,w5
    mov w5,8
    movi v8.4s,0
    movi v9.4s,0
.endif
    mov w15,w5
1:
    mov x7,x2
    mov w8,w15
    movi v24.4s,0
    movi v25.4s,0
    movi v26.4s,0
    movi v27.4s,0
2:
    movi v28.4s,0
    movi v29.4s,0
    movi v30.4s,0
    movi v31.4s,0
    add x9,x7,4
.endm

.macro silu_pair gate,up
    fsub v0.4s,v31.4s,v\gate\().4s
    exp4
    fadd v5.4s,v22.4s,v5.4s
    fdiv v5.4s,v\gate\().4s,v5.4s
    fmul v5.4s,v5.4s,v\up\().4s
    str q5,[x3],16
.endm

.macro gu_end bytes,pack,raw=0,workspace=0
    add x0,x0,\bytes
    add x1,x1,\bytes
    add x7,x7,292
    subs w8,w8,1
    bne 2b
.if \raw
    // Preserve both projections for RoPE and the later attention gate.
    stp q24,q25,[x3],32
    stp q26,q27,[x6],32
.else
    poly_init
    movi v31.4s,0
    // Start the second exp4's range reduction independently of the first.
    fsub v10.4s,v31.4s,v25.4s
    mov v11.16b,v19.16b
    fsub v0.4s,v31.4s,v24.4s
    fmla v11.4s,v10.4s,v16.s[1]
    fsub v14.4s,v11.4s,v19.4s
    exp4
    fadd v5.4s,v22.4s,v5.4s
    fdiv v23.4s,v24.4s,v5.4s
    exp4 0,0,1
    fadd v5.4s,v22.4s,v5.4s
    fdiv v5.4s,v25.4s,v5.4s
    fmul v23.4s,v23.4s,v26.4s
    fmul v5.4s,v5.4s,v27.4s
    stp q23,q5,[x3],32
.if \pack
    fmax v2.4s,v23.4s,v5.4s
    fmin v3.4s,v23.4s,v5.4s
    fmax v8.4s,v8.4s,v2.4s
    fmin v9.4s,v9.4s,v3.4s
    and w5,w4,31
    cmp w5,1
    bne .Lnext\@
    // Both signed extrema are ready. The Wave 2 packer resolves sign
    // ties and unordered inputs before the fused rounding step.
    mov x10,x0
    mov x11,x1
    mov w12,w4
    ldp x0,x1,[sp,32]
    fmaxv s0,v8.4s
    fminv s1,v9.4s
    mov w6,-127
    scvtf s30,w6
    fmov s31,1.0
    movi v25.4s,0x7f,msl 16
    movi v27.4s,0x40,lsl 16
    movi v29.4s,0x4b,lsl 24
    orr v29.4s,0x40,lsl 16
    pack_q8k 1,1
8:
    add x1,x1,292
    str x1,[sp,40]
    ldr x3,[sp,32]
    movi v8.4s,0
    movi v9.4s,0
    mov x0,x10
    mov x1,x11
    mov w4,w12
.Lnext\@:
.endif
.endif
    subs w4,w4,1
    bne 1b
.if \pack || \workspace
    add sp,sp,112
.endif
    ldp d10,d11,[sp,16]
    ldp d12,d13,[sp,32]
    ldp d14,d15,[sp,48]
    ldp d8,d9,[sp],64
.endm

.macro gu_scale w,off
    ldr q16,[\w,#\off]
    ldr s18,[x7]
    fcvtl2 v17.4s,v16.8h
    fcvtl v16.4s,v16.4h
    fmul v16.4s,v16.4s,v18.s[0]
    fmul v17.4s,v17.4s,v18.s[0]
.endm

.macro gu_block w,a,b,c,d,q4
    gu_scale \w,(16*\q4)
    scvtf v\c\().4s,v\c\().4s
    scvtf v\d\().4s,v\d\().4s
    fmul v16.4s,v16.4s,v\c\().4s
    fmul v17.4s,v17.4s,v\d\().4s
.if \q4
    fsub v\a\().4s,v\a\().4s,v16.4s
    fsub v\b\().4s,v\b\().4s,v17.4s
.else
    fadd v\a\().4s,v\a\().4s,v16.4s
    fadd v\b\().4s,v\b\().4s,v17.4s
.endif
.endm

.macro gu4_step ptr,lo,hi,stream
.if \stream
    OXE_DECODE_PAIR q16,q17,[\ptr]
    OXE_DECODE_PAIR q18,q19,[\ptr,32]
    add \ptr,\ptr,64
.else
    ldp q16,q17,[\ptr],32
    ldp q18,q19,[\ptr],32
.endif
    and v20.16b,v16.16b,v23.16b
    and v21.16b,v17.16b,v23.16b
    and v22.16b,v18.16b,v23.16b
    sdot v0.4s,v20.16b,v\lo\().16b
    and v20.16b,v19.16b,v23.16b
    ushr v16.16b,v16.16b,4
    ushr v17.16b,v17.16b,4
    ushr v18.16b,v18.16b,4
    ushr v19.16b,v19.16b,4
    sdot v1.4s,v21.16b,v\lo\().16b
    sdot v2.4s,v22.16b,v\lo\().16b
    sdot v3.4s,v20.16b,v\lo\().16b
    sdot v4.4s,v16.16b,v\hi\().16b
    sdot v5.4s,v17.16b,v\hi\().16b
    sdot v6.4s,v18.16b,v\hi\().16b
    sdot v7.4s,v19.16b,v\hi\().16b
.endm
.macro gu4_fold l,h,a,b,c,d,lane
    ushll v18.4s,v20.4h,0
    ushll2 v19.4s,v20.8h,0
    smlal v\c\().4s,v21.4h,v1.h[\lane]
    smlal2 v\d\().4s,v21.8h,v1.h[\lane]
    mul v18.4s,v18.4s,v\l\().4s
    mul v19.4s,v19.4s,v\h\().4s
    scvtf v18.4s,v18.4s
    scvtf v19.4s,v19.4s
    fmla v\a\().4s,v16.4s,v18.4s
    fmla v\b\().4s,v17.4s,v19.4s
.endm
.macro gu4_panel w,ptr,sc,a,b,c,d,pack,slot,stream
    movi v0.4s,0
    movi v1.4s,0
    movi v2.4s,0
    movi v3.4s,0
    movi v4.4s,0
    movi v5.4s,0
    movi v6.4s,0
    movi v7.4s,0
    // Four high stripes stay live. Reload the low stripes for up so
    // v8/v9 can retain signed extrema across all 32 panels.
.if \stream
    prfm OXE_DECODE_PREFETCH,[\ptr,#2304]
.endif
    ld1r {v10.2d},[x5],8
    ld1r {v11.2d},[x5],8
    gu4_step \ptr,10,12,\stream
    gu4_step \ptr,11,13,\stream
.if \stream
    prfm OXE_DECODE_PREFETCH,[\ptr,#2304]
.endif
    ld1r {v10.2d},[x5],8
    ld1r {v11.2d},[x5],8
    gu4_step \ptr,10,14,\stream
    gu4_step \ptr,11,15,\stream
    addp v0.4s,v0.4s,v1.4s
    addp v2.4s,v2.4s,v3.4s
    addp v4.4s,v4.4s,v5.4s
    addp v6.4s,v6.4s,v7.4s
    ldr d1,[x14]
    addp v1.4h,v1.4h,v1.4h
.if \pack
    ldp q16,q17,[sp,\slot]
.else
    gu_scale \w,0
.endif
    ldr q18,[\sc],16
    ldr d19,[\sc],8
    ldp q3,q5,[x17]
    ldp q7,q22,[x17,32]
    tbl v20.16b,{v18.16b,v19.16b},v3.16b
    tbl v21.16b,{v18.16b,v19.16b},v5.16b
    ushr v18.16b,v20.16b,6
    ushl v21.16b,v21.16b,v7.16b
    and v20.16b,v20.16b,v22.16b
    sli v21.16b,v18.16b,4
    trn1 v3.4s,v20.4s,v21.4s
    trn2 v5.4s,v20.4s,v21.4s
    ushll v20.8h,v3.8b,0
    ushll v21.8h,v5.8b,0
    gu4_fold 0,2,\a,\b,\c,\d,0
    ushll2 v20.8h,v3.16b,0
    ushll2 v21.8h,v5.16b,0
    gu4_fold 4,6,\a,\b,\c,\d,1
.endm

.p2align 4
.Lgu4_table:
    .byte 0,1,2,3,4,5,6,7,12,13,14,15,16,17,18,19
    .byte 8,9,10,11,8,9,10,11,20,21,22,23,20,21,22,23
    .byte 0,0,0,0,-4,-4,-4,-4,0,0,0,0,-4,-4,-4,-4
    .fill 16,1,63
.macro gu4_kernel name,pack,stream=0,raw=0
entry \name
    adr x17,.Lgu4_table
    gu_start \pack,(\raw & \stream)
.if \stream
    prfm OXE_DECODE_PREFETCH,[x0,#2304]
    prfm OXE_DECODE_PREFETCH,[x1,#2304]
.endif
    add x10,x0,128
    add x11,x1,128
    add x12,x0,32
    add x13,x1,32
    add x14,x7,260
    movi v23.16b,15
.if \pack || (\raw && \stream)
    gu_scale x0,0
    stp q16,q17,[sp,48]
    gu_scale x1,0
    stp q16,q17,[sp,80]
.else
    mov w16,4
.endif
3:
    .rept 1+3*(\pack | (\raw & \stream))
    mov x5,x9
    add x9,x9,32
    ld1r {v12.2d},[x9],8
    ld1r {v13.2d},[x9],8
    ld1r {v14.2d},[x9],8
    ld1r {v15.2d},[x9],8
    gu4_panel x0,x10,x12,24,25,28,29, (\pack | (\raw & \stream)),48,\stream
    sub x5,x5,32
    gu4_panel x1,x11,x13,26,27,30,31, (\pack | (\raw & \stream)),80,\stream
    add x14,x14,8
    .endr
.if !(\pack || (\raw && \stream))
    subs w16,w16,1
    bne 3b
.endif
    gu_block x0,24,25,28,29,1
    gu_block x1,26,27,30,31,1
    gu_end 1152,\pack,\raw,(\raw & \stream)
finish \name
.endm
gu4_kernel oxe_w9_gu4,0
gu4_kernel oxe_w10_gu4,1
#ifdef __linux__
gu4_kernel oxe_w13_gu4,1,1
// x0 Q, x1 gate, x2 activation, x3 Q output, w4 panels, w5 blocks,
// x6 gate output. Both projections share the same activation stripes.
gu4_kernel oxe_q_gate_q4,0,1,1
gu4_kernel oxe_q_gate_q4_base,0,0,1
#endif

// Q6 high planes cover two subgroups, separated by 32 input codes.
// Re-read the small plane from L1 to keep both activation halves live.
.macro gu6_dot l,h,off,a,b,x,y,shift
.if gu6_stream
    .if (\off & 16) == 0
    OXE_DECODE_PAIR q16,q12,[\l,#\off]
    OXE_DECODE_PAIR q17,q13,[\h,#\off]
    .else
    mov v16.16b,v12.16b
    mov v17.16b,v13.16b
    .endif
.else
    ldr q16,[\l,#\off]
    ldr q17,[\h,#\off]
.endif
.if \shift
    ushr v17.16b,v17.16b,2
    // The right shift already clears bits 7:6 before SRI.
    and v18.16b,v17.16b,v21.16b
    sri v17.16b,v16.16b,4
    sub v17.16b,v17.16b,v23.16b
    sli v16.16b,v18.16b,4
    sdot v\b\().4s,v17.16b,v\y\().16b
.else
    and v18.16b,v17.16b,v22.16b
    sri v18.16b,v16.16b,4
    and v17.16b,v17.16b,v21.16b
    sli v16.16b,v17.16b,4
    sub v18.16b,v18.16b,v23.16b
    sdot v\b\().4s,v18.16b,v\y\().16b
.endif
    sub v16.16b,v16.16b,v23.16b
    sdot v\a\().4s,v16.16b,v\x\().16b
.endm
.macro gu6_fold s,off,a,b,c,d,i,j
    ldr d16,[\s,#\off]
    addp v17.4s,v\a\().4s,v\b\().4s
    addp v18.4s,v\c\().4s,v\d\().4s
    sshll v16.8h,v16.8b,0
    sshll2 v19.4s,v16.8h,0
    sshll v16.4s,v16.4h,0
    mla v\i\().4s,v17.4s,v16.4s
    mla v\j\().4s,v18.4s,v19.4s
.endm
.macro gu6_panel l,h,s,i,j,shift
    movi v0.4s,0
    movi v1.4s,0
    movi v2.4s,0
    movi v3.4s,0
    movi v4.4s,0
    movi v5.4s,0
    movi v6.4s,0
    movi v7.4s,0
    gu6_dot \l,\h,0,0,4,14,10,\shift
    gu6_dot \l,\h,16,1,5,14,10,\shift
    gu6_dot \l,\h,32,2,6,14,10,\shift
    gu6_dot \l,\h,48,3,7,14,10,\shift
    gu6_dot \l,\h,64,0,4,15,11,\shift
    gu6_dot \l,\h,80,1,5,15,11,\shift
    gu6_dot \l,\h,96,2,6,15,11,\shift
    gu6_dot \l,\h,112,3,7,15,11,\shift
    gu6_fold \s,0,0,1,2,3,\i,\j
    gu6_fold \s,32,4,5,6,7,\i,\j
    add \l,\l,128
    add \s,\s,8
.endm
.macro gu6_step shift
    ld1r {v14.2d},[x9],8
    ld1r {v15.2d},[x9],8
    ld1r {v10.2d},[x6],8
    ld1r {v11.2d},[x6],8
    gu6_panel x10,x12,x14,28,29,\shift
    gu6_panel x11,x13,x16,30,31,\shift
    add x12,x12,128
    add x13,x13,128
.endm
.macro gu6_kernel name,pack,stream=0
.set gu6_stream,\stream
entry \name
    gu_start \pack
.if \stream
    .set hint,1680
    .rept 14
    prfm OXE_DECODE_PREFETCH,[x0,#hint]
    prfm OXE_DECODE_PREFETCH,[x1,#hint]
    .set hint,hint+128
    .endr
.endif
    add x10,x0,144
    add x11,x1,144
    add x12,x0,1168
    add x13,x1,1168
    add x14,x0,16
    add x16,x1,16
    add x6,x9,64
    movi v21.16b,3
    movi v22.16b,48
    movi v23.16b,32
.if !\pack
    mov w17,2
.endif
3:
    .rept 1+1*\pack
    gu6_step 0
    gu6_step 0
    sub x12,x12,256
    sub x13,x13,256
    gu6_step 1
    gu6_step 1
    add x14,x14,32
    add x16,x16,32
    add x9,x9,64
    add x6,x6,64
    .endr
.if !\pack
    subs w17,w17,1
    bne 3b
.endif
    gu_block x0,24,25,28,29,0
    gu_block x1,26,27,30,31,0
    gu_end 1680,\pack
finish \name
.endm
gu6_kernel oxe_w9_gu6,0
#ifdef __linux__
gu6_kernel oxe_w10_gu6,1,1
gu6_kernel oxe_w10_gu6_base,1
#else
gu6_kernel oxe_w10_gu6,1
#endif

// .oxe2 v2 four-row panels. v24/v25 carry the two accumulators.
// x0,x1 advance together through a gate/up panel pair.
.macro v2_init
    mov w15,w5
1:
    movi v24.4s,0
    movi v25.4s,0
    mov x7,x2
    mov w8,w15
2:
    mov x9,x0
    mov x10,x1
    ld1r {v4.4s},[x7],4
    movi v26.4s,0
    movi v27.4s,0
.endm
.macro v2_finish
    add x7,x7,288
    subs w8,w8,1
    bne 2b
    poly_init
    movi v31.4s,0
    silu_pair 24,25
    subs w4,w4,1
    bne 1b
.endm
.macro v2_six ptr,meta,sum,g
    ldr q4,[\meta,#(4*\g)]
    sshll v5.8h,v4.8b,0
    sshll2 v6.8h,v4.16b,0
    sshll v4.4s,v5.4h,0
    sshll2 v5.4s,v5.8h,0
    sshll2 v7.4s,v6.8h,0
    sshll v6.4s,v6.4h,0
    movi v28.4s,0
    movi v29.4s,0
    movi v30.4s,0
    movi v31.4s,0
    v2_six_dot \ptr,0
    v2_six_dot \ptr,1
    v2_six_dot \ptr,2
    v2_six_dot \ptr,3
    mla v\sum\().4s,v28.4s,v4.4s
    mla v\sum\().4s,v29.4s,v5.4s
    mla v\sum\().4s,v30.4s,v6.4s
    mla v\sum\().4s,v31.4s,v7.4s
.endm
.macro v2_six_dot ptr,i
    ldr q16,[\ptr,#(16*\i)]
    ldr q17,[\ptr,#(16*\i+64)]
    ldr q18,[\ptr,#(16*\i+128)]
    mov v19.16b,v16.16b
    sli v19.16b,v17.16b,2
    sli v19.16b,v18.16b,4
    shl v19.16b,v19.16b,2
    sshr v16.16b,v16.16b,2
    sshr v17.16b,v17.16b,2
    sshr v18.16b,v18.16b,2
    sshr v19.16b,v19.16b,2
    sdot v28.4s,v16.16b,v0.4b[\i]
    sdot v29.4s,v17.16b,v1.4b[\i]
    sdot v30.4s,v18.16b,v2.4b[\i]
    sdot v31.4s,v19.16b,v3.4b[\i]
.endm
entry oxe_w9_v2_gu6
    v2_init
    ldr d22,[x0,64]
    ldr d23,[x1,64]
    add x0,x0,72
    add x1,x1,72
    fcvtl v22.4s,v22.4h
    fcvtl v23.4s,v23.4h
    fmul v22.4s,v22.4s,v4.4s
    fmul v23.4s,v23.4s,v4.4s
    .irp g,0,4,8,12
    ldp q0,q1,[x7,#(16*\g)]
    ldp q2,q3,[x7,#(16*\g+32)]
    v2_six x0,x9,26,\g
    v2_six x1,x10,27,\g
    add x0,x0,192
    add x1,x1,192
    .endr
    scvtf v26.4s,v26.4s
    scvtf v27.4s,v27.4s
    fmul v26.4s,v26.4s,v22.4s
    fmul v27.4s,v27.4s,v23.4s
    fadd v24.4s,v24.4s,v26.4s
    fadd v25.4s,v25.4s,v27.4s
    v2_finish
finish oxe_w9_v2_gu6
// Direct Q4 v2. Two token rows and two projections. x0 gate, x1 up,
// x2 activation pointers, x3 output pointers, w4 panels, w5 blocks.
.macro dual_step ptr,l,h,v,w,i
    ldp q20,q21,[\ptr],32
    and v22.16b,v20.16b,v31.16b
    and v23.16b,v21.16b,v31.16b
    ushr v20.16b,v20.16b,4
    ushr v21.16b,v21.16b,4
    sdot v16.4s,v22.16b,v\l\().4b[\i]
    sdot v17.4s,v20.16b,v\h\().4b[\i]
    sdot v18.4s,v22.16b,v\v\().4b[\i]
    sdot v19.4s,v20.16b,v\w\().4b[\i]
    sdot v16.4s,v23.16b,v\l\().4b[(\i+1)]
    sdot v17.4s,v21.16b,v\h\().4b[(\i+1)]
    sdot v18.4s,v23.16b,v\v\().4b[(\i+1)]
    sdot v19.4s,v21.16b,v\w\().4b[(\i+1)]
.endm
.macro dual_group p,m,a,b,c,d,s,t,g
    movi v16.4s,0
    movi v17.4s,0
    movi v18.4s,0
    movi v19.4s,0
    dual_step \p,0,2,4,6,0
    dual_step \p,0,2,4,6,2
    dual_step \p,1,3,5,7,0
    dual_step \p,1,3,5,7,2
    ldr d20,[\m,#(4*\g)]
    ldr d21,[\m,#(32+4*\g)]
    uxtl v20.8h,v20.8b
    uxtl v21.8h,v21.8b
    uxtl2 v22.4s,v20.8h
    uxtl v20.4s,v20.4h
    mul v16.4s,v16.4s,v20.4s
    mul v17.4s,v17.4s,v22.4s
    mul v18.4s,v18.4s,v20.4s
    mul v19.4s,v19.4s,v22.4s
    smlal v\c\().4s,v21.4h,v14.h[\g]
    smlal2 v\c\().4s,v21.8h,v14.h[(\g+1)]
    smlal v\d\().4s,v21.4h,v15.h[\g]
    smlal2 v\d\().4s,v21.8h,v15.h[(\g+1)]
    scvtf v16.4s,v16.4s
    scvtf v17.4s,v17.4s
    scvtf v18.4s,v18.4s
    scvtf v19.4s,v19.4s
    fmla v\a\().4s,v\s\().4s,v16.4s
    fmla v\b\().4s,v\t\().4s,v18.4s
    fmla v\a\().4s,v\s\().4s,v17.4s
    fmla v\b\().4s,v\t\().4s,v19.4s
.endm
.macro dual_scale p,a,b,off
    ldr d\a,[\p,#\off]
    fcvtl v\a\().4s,v\a\().4h
    fmul v\b\().4s,v\a\().4s,v30.s[1]
    fmul v\a\().4s,v\a\().4s,v30.s[0]
.endm
entry oxe_w9_v2_pair4
    stp d8,d9,[sp,-64]!
    stp d10,d11,[sp,16]
    stp d12,d13,[sp,32]
    stp d14,d15,[sp,48]
    mov w15,w5
    ldp x13,x14,[x3]
1:
    mov w8,w15
    ldp x9,x10,[x2]
    .irp i,8,9,10,11
    movi v\i\().4s,0
    .endr
2:
    movi v31.16b,15
    .irp i,12,13,28,29
    movi v\i\().4s,0
    .endr
    ldr s30,[x9],4
    ld1 {v30.s}[1],[x10],4
    dual_scale x0,24,25,64
    dual_scale x1,26,27,64
    ldp q20,q21,[x9,256]
    ldp q22,q23,[x10,256]
    addp v14.8h,v20.8h,v21.8h
    addp v15.8h,v22.8h,v23.8h
    mov x11,x0
    mov x12,x1
    add x0,x0,80
    add x1,x1,80
    .irp g,0,2,4,6
    ldp q0,q1,[x9,#(32*\g)]
    ldp q2,q3,[x9,#(32*\g+32)]
    ldp q4,q5,[x10,#(32*\g)]
    ldp q6,q7,[x10,#(32*\g+32)]
    dual_group x0,x11,8,9,12,13,24,25,\g
    dual_group x1,x12,10,11,28,29,26,27,\g
    .endr
    dual_scale x11,24,25,72
    dual_scale x12,26,27,72
    .irp i,12,13,28,29
    scvtf v\i\().4s,v\i\().4s
    .endr
    fmul v24.4s,v24.4s,v12.4s
    fmul v25.4s,v25.4s,v13.4s
    fmul v26.4s,v26.4s,v28.4s
    fmul v27.4s,v27.4s,v29.4s
    fsub v8.4s,v8.4s,v24.4s
    fsub v9.4s,v9.4s,v25.4s
    fsub v10.4s,v10.4s,v26.4s
    fsub v11.4s,v11.4s,v27.4s
    add x9,x9,288
    add x10,x10,288
    subs w8,w8,1
    bne 2b
    poly_init
    movi v31.4s,0
    mov x3,x13
    silu_pair 8,10
    mov x13,x3
    mov x3,x14
    silu_pair 9,11
    mov x14,x3
    subs w4,w4,1
    bne 1b
    ldp d10,d11,[sp,16]
    ldp d12,d13,[sp,32]
    ldp d14,d15,[sp,48]
    ldp d8,d9,[sp],64
finish oxe_w9_v2_pair4

#undef OXE_DECODE_PAIR
#undef OXE_DECODE_PREFETCH
