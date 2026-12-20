// Multi-token ARM64 OXSTQ1/OXSTQ2 verification kernels (M=1..8) and batched
// sparse W2 column accumulation (n=1..8) using exact IEEE-754 f16 LUT decode.
// Preserves exact 0-ULP accumulation order of oxe_stq_rows_1_* and
// oxe_stq_column_* / oxe_stq_wide_*.
// Zero reserved platform register touches and zero hot-loop stack spills.
.text
.arch armv8.2-a+dotprod

.macro vfn_begin name
.p2align 4
.ifdef OXE_DARWIN
.globl _\name
_\name:
.else
.global \name
.type \name,%function
\name:
.endif
.endm

.macro vfn_end name
.ifndef OXE_DARWIN
.size \name,.-\name
.endif
.endm

.macro vreduce_dot dot, scale_vec, factor, sum
    scvtf \dot\().4s,\dot\().4s
    fmul \dot\().4s,\dot\().4s,\scale_vec\().4s
    fmul \dot\().4s,\dot\().4s,\factor
    fadd \sum\().4s,\sum\().4s,\dot\().4s
.endm

.macro vstep m, rate, lane, t, x0r, x1r, x2r, x3r, d0r, d1r, d2r, d3r
.if \lane == 0
.if \t == 0
    shl v28.16b,v25.16b,#2
.else
    sli v28.16b,v25.16b,#2
.endif
    and v28.16b,v28.16b,v29.16b
.elseif \lane == 1
    and v28.16b,v25.16b,v29.16b
.elseif \lane == 2
    ushr v28.16b,v25.16b,#2
    and v28.16b,v28.16b,v29.16b
.else
    ushr v28.16b,v25.16b,#4
.endif
.if (\rate == 6) || ((\rate == 5) && (\lane & 1))
.if \rate == 5
    .set hi, (\t / 2)
.else
    .set hi, \t
.endif
.if hi == 0
    shl v31.16b,v26.16b,#1
    bit v28.16b,v31.16b,v30.16b
.elseif hi == 1
    bit v28.16b,v26.16b,v30.16b
.else
    ushr v31.16b,v26.16b,#(hi-1)
    bit v28.16b,v31.16b,v30.16b
.endif
.endif
    tbl v31.16b,{v27.16b},v28.16b
.if \t == 3
    ushr v28.16b,v25.16b,#6
.endif
    sdot \d0r\().4s,v31.16b,\x0r\().4b[\lane]
.if \m >= 2
    sdot \d1r\().4s,v31.16b,\x1r\().4b[\lane]
.endif
.if \m >= 3
    sdot \d2r\().4s,v31.16b,\x2r\().4b[\lane]
.endif
.if \m >= 4
    sdot \d3r\().4s,v31.16b,\x3r\().4b[\lane]
.endif
.endm

// Full M=1..8 step operating directly on v0..v{M-1} inputs and v16..v{16+M-1} dots.
.macro vstep_wide m, rate, lane, t
    vstep \m,\rate,\lane,\t,v0,v1,v2,v3,v16,v17,v18,v19
.if \m >= 5
    sdot v20.4s,v31.16b,v4.4b[\lane]
.endif
.if \m >= 6
    sdot v21.4s,v31.16b,v5.4b[\lane]
.endif
.if \m >= 7
    sdot v22.4s,v31.16b,v6.4b[\lane]
.endif
.if \m == 8
    sdot v23.4s,v31.16b,v7.4b[\lane]
.endif
.endm

.macro vload_hi rate, ptr
.if \rate == 5
    ldr d26,[\ptr,#32]
    ushr v31.8b,v26.8b,#4
    ins v26.d[1],v31.d[0]
.elseif \rate == 6
    ldr q26,[\ptr,#32]
.endif
.endm

.macro vload_inputs_half m, ptr, off
    ldr q0,[\ptr,#(\off)]
.if \m >= 2
    ldr q1,[\ptr,#(32+\off)]
.endif
.if \m >= 3
    ldr q2,[\ptr,#(64+\off)]
.endif
.if \m >= 4
    ldr q3,[\ptr,#(96+\off)]
.endif
.if \m >= 5
    ldr q4,[\ptr,#(128+\off)]
.endif
.if \m >= 6
    ldr q5,[\ptr,#(160+\off)]
.endif
.if \m >= 7
    ldr q6,[\ptr,#(192+\off)]
.endif
.if \m == 8
    ldr q7,[\ptr,#(224+\off)]
.endif
.endm

.macro vzero_dots_m m
    movi v16.4s,#0
.if \m >= 2
    movi v17.4s,#0
.endif
.if \m >= 3
    movi v18.4s,#0
.endif
.if \m >= 4
    movi v19.4s,#0
.endif
.if \m >= 5
    movi v20.4s,#0
.endif
.if \m >= 6
    movi v21.4s,#0
.endif
.if \m >= 7
    movi v22.4s,#0
.endif
.if \m == 8
    movi v23.4s,#0
.endif
.endm

.macro vload_factors m, ptr
.if \m == 1
    ldr s26,[\ptr],#4
.elseif \m == 2
    ldr d26,[\ptr],#8
.elseif \m == 3
    ldr d26,[\ptr]
    ldr s31,[\ptr,#8]
    add \ptr,\ptr,#12
.elseif \m == 4
    ldr q26,[\ptr],#16
.elseif \m == 5
    ldr q26,[\ptr]
    ldr s31,[\ptr,#16]
    add \ptr,\ptr,#20
.elseif \m == 6
    ldr q26,[\ptr]
    ldr d31,[\ptr,#16]
    add \ptr,\ptr,#24
.elseif \m == 7
    ldr q26,[\ptr]
    ldr d31,[\ptr,#16]
    ldr s24,[\ptr,#24]
    add \ptr,\ptr,#28
.else
    ldp q26,q31,[\ptr],#32
.endif
.endm

.macro vreduce_m1_4 m, scale_vec, d0, d1, d2, d3, s0, s1, s2, s3
    vreduce_dot \d0,\scale_vec,v26.s[0],\s0
.if \m >= 2
    vreduce_dot \d1,\scale_vec,v26.s[1],\s1
.endif
.if \m == 3
    vreduce_dot \d2,\scale_vec,v31.s[0],\s2
.elseif \m == 4
    vreduce_dot \d2,\scale_vec,v26.s[2],\s2
    vreduce_dot \d3,\scale_vec,v26.s[3],\s3
.endif
.endm

// ============================================================================
// Integer tile primitive for M = 2, 3, 5, 6, 7 (completes M=1..8 with zero
// fallback alongside oxe_stq_{1,4,8}_{4,5,6} in oxe_stq_arm64.S).
// ABI: oxe_stq_M_RATE(w, x, out, levels)
// ============================================================================
.macro vdot_tile m, rate
vfn_begin oxe_stq_\m\()_\rate
    ldr q24,[x3]
    windows \rate
    vload_hi \rate,x0
    vzero_dots_m \m
.irp off,0,16
    ldr q25,[x0,#\off]
    vload_inputs_half \m,x1,\off
    vstep_wide \m,\rate,0,(\off/4+0)
    vstep_wide \m,\rate,1,(\off/4+1)
    vstep_wide \m,\rate,2,(\off/4+2)
    vstep_wide \m,\rate,3,(\off/4+3)
.endr
    stp q16,q17,[x2]
.if \m >= 3
    str q18,[x2,#32]
.endif
.if \m >= 5
    str q19,[x2,#48]
    str q20,[x2,#64]
.endif
.if \m >= 6
    str q21,[x2,#80]
.endif
.if \m >= 7
    str q22,[x2,#96]
.endif
    ret
vfn_end oxe_stq_\m\()_\rate
.endm

.irp width,2,3,5,6,7
    vdot_tile \width,4
    vdot_tile \width,5
    vdot_tile \width,6
.endr

// ============================================================================
// Multi-group matrix projection (M = 1..8, rate = 4..6).
// ABI: oxe_stq_mat_g1_M_RATE(w, q, out, levels, factors, tiles, groups, out_stride)
// x0=w, x1=q, x2=out, x3=levels, x4=factors, x5=tiles, x6=groups, x7=out_stride
// M<=4 touches zero callee-saved registers. M>=5 saves only d8..d{7+M}.
// ============================================================================
.macro mat_g1 m, rate
vfn_begin oxe_stq_mat_g1_\m\()_\rate
    cbz x6,9f
.if \m == 5
    stp d8,d9,[sp,#-48]!
    stp d10,d11,[sp,#16]
    str d12,[sp,#32]
.elseif \m == 6
    stp d8,d9,[sp,#-48]!
    stp d10,d11,[sp,#16]
    stp d12,d13,[sp,#32]
.elseif \m == 7
    stp d8,d9,[sp,#-64]!
    stp d10,d11,[sp,#16]
    stp d12,d13,[sp,#32]
    str d14,[sp,#48]
.elseif \m == 8
    stp d8,d9,[sp,#-64]!
    stp d10,d11,[sp,#16]
    stp d12,d13,[sp,#32]
    stp d14,d15,[sp,#48]
.endif
    ldr q24,[x3]
    windows \rate
    mov x11,x1
    mov x12,x4
    mov x13,x5
1:
    mov x1,x11
    mov x4,x12
    mov x5,x13
.if \m <= 4
    movi v4.4s,#0
.if \m >= 2
    movi v5.4s,#0
.endif
.if \m >= 3
    movi v6.4s,#0
.endif
.if \m == 4
    movi v7.4s,#0
.endif
.else
    movi v8.4s,#0
    movi v9.4s,#0
    movi v10.4s,#0
    movi v11.4s,#0
    movi v12.4s,#0
.if \m >= 6
    movi v13.4s,#0
.endif
.if \m >= 7
    movi v14.4s,#0
.endif
.if \m == 8
    movi v15.4s,#0
.endif
.endif
    ldr x3,[x0],#8
    ldr q25,[x0]
2:
    mov w10,#4
3:
    vload_hi \rate,x0
    vzero_dots_m \m
    vload_inputs_half \m,x1,0
    vstep_wide \m,\rate,0,0
    vstep_wide \m,\rate,1,1
    vstep_wide \m,\rate,2,2
    vstep_wide \m,\rate,3,3
    ldr q25,[x0,#16]
    vload_inputs_half \m,x1,16
    vstep_wide \m,\rate,0,4
    vstep_wide \m,\rate,1,5
    vstep_wide \m,\rate,2,6
    vstep_wide \m,\rate,3,7
    fmov d28,x3
    fcvtl v28.4s,v28.4h
    vload_factors \m,x4
    add x0,x0,#(8*\rate)
    add x1,x1,#(32*\m)
    subs w10,w10,#1
    b.ne 4f
    subs x5,x5,#1
    b.eq 5f
    ldr x3,[x0],#8
4:
    ldr q25,[x0]
5:
.if \m <= 4
    vreduce_m1_4 \m,v28,v16,v17,v18,v19,v4,v5,v6,v7
.else
    vreduce_dot v16,v28,v26.s[0],v8
    vreduce_dot v17,v28,v26.s[1],v9
    vreduce_dot v18,v28,v26.s[2],v10
    vreduce_dot v19,v28,v26.s[3],v11
    vreduce_dot v20,v28,v31.s[0],v12
.if \m >= 6
    vreduce_dot v21,v28,v31.s[1],v13
.endif
.if \m == 7
    vreduce_dot v22,v28,v24.s[0],v14
.elseif \m == 8
    vreduce_dot v22,v28,v31.s[2],v14
    vreduce_dot v23,v28,v31.s[3],v15
.endif
.endif
    cbnz w10,3b
    cbnz x5,2b
.if \m <= 4
    str q4,[x2]
.if \m >= 2
    add x17,x2,x7
    str q5,[x17]
.endif
.if \m >= 3
    add x17,x17,x7
    str q6,[x17]
.endif
.if \m == 4
    add x17,x17,x7
    str q7,[x17]
.endif
.else
    str q8,[x2]
    add x17,x2,x7
    str q9,[x17]
    add x17,x17,x7
    str q10,[x17]
    add x17,x17,x7
    str q11,[x17]
    add x17,x17,x7
    str q12,[x17]
.if \m >= 6
    add x17,x17,x7
    str q13,[x17]
.endif
.if \m >= 7
    add x17,x17,x7
    str q14,[x17]
.endif
.if \m == 8
    add x17,x17,x7
    str q15,[x17]
.endif
.endif
    add x2,x2,#16
    subs x6,x6,#1
    b.ne 1b
.if \m == 5
    ldr d12,[sp,#32]
    ldp d10,d11,[sp,#16]
    ldp d8,d9,[sp],#48
.elseif \m == 6
    ldp d12,d13,[sp,#32]
    ldp d10,d11,[sp,#16]
    ldp d8,d9,[sp],#48
.elseif \m == 7
    ldr d14,[sp,#48]
    ldp d12,d13,[sp,#32]
    ldp d10,d11,[sp,#16]
    ldp d8,d9,[sp],#64
.elseif \m == 8
    ldp d14,d15,[sp,#48]
    ldp d12,d13,[sp,#32]
    ldp d10,d11,[sp,#16]
    ldp d8,d9,[sp],#64
.endif
9:
    ret
vfn_end oxe_stq_mat_g1_\m\()_\rate
.endm

// Dual-group (8 output rows at once) for M=2..4: loads Q8 input and factors
// ONCE per 2 groups. Handles odd tail group with G=1 fallback.
.macro vblock_steps m, rate, ptr, x0l, x1l, x2l, x3l, x0h, x1h, x2h, x3h, d0, d1, d2, d3
    vload_hi \rate,\ptr
    ldr q25,[\ptr]
    movi \d0\().4s,#0
.if \m >= 2
    movi \d1\().4s,#0
.endif
.if \m >= 3
    movi \d2\().4s,#0
.endif
.if \m >= 4
    movi \d3\().4s,#0
.endif
    vstep \m,\rate,0,0,\x0l,\x1l,\x2l,\x3l,\d0,\d1,\d2,\d3
    vstep \m,\rate,1,1,\x0l,\x1l,\x2l,\x3l,\d0,\d1,\d2,\d3
    vstep \m,\rate,2,2,\x0l,\x1l,\x2l,\x3l,\d0,\d1,\d2,\d3
    vstep \m,\rate,3,3,\x0l,\x1l,\x2l,\x3l,\d0,\d1,\d2,\d3
    ldr q25,[\ptr,#16]
    vstep \m,\rate,0,4,\x0h,\x1h,\x2h,\x3h,\d0,\d1,\d2,\d3
    vstep \m,\rate,1,5,\x0h,\x1h,\x2h,\x3h,\d0,\d1,\d2,\d3
    vstep \m,\rate,2,6,\x0h,\x1h,\x2h,\x3h,\d0,\d1,\d2,\d3
    vstep \m,\rate,3,7,\x0h,\x1h,\x2h,\x3h,\d0,\d1,\d2,\d3
    add \ptr,\ptr,#(8*\rate)
.endm

.macro mat_g2_ldp m, ptr
.if \m == 2
    ldp q0,q2,[\ptr]
    ldp q1,q3,[\ptr,#32]
.elseif \m == 3
    ldp q0,q3,[\ptr]
    ldp q1,q12,[\ptr,#32]
    ldp q2,q13,[\ptr,#64]
.else
    ldp q0,q12,[\ptr]
    ldp q1,q13,[\ptr,#32]
    ldp q2,q14,[\ptr,#64]
    ldp q3,q15,[\ptr,#96]
.endif
.endm

.macro mat_g2 m, rate
vfn_begin oxe_stq_mat_g2_\m\()_\rate
    cbz x6,9f
.if \m == 3
    stp d8,d9,[sp,#-32]!
    stp d12,d13,[sp,#16]
.elseif \m == 4
    stp d8,d9,[sp,#-64]!
    stp d10,d11,[sp,#16]
    stp d12,d13,[sp,#32]
    stp d14,d15,[sp,#48]
.endif
    ldr q24,[x3]
    windows \rate
    mov x11,x1
    mov x12,x4
    mov x13,x5
    mov x14,#(8+32*\rate)
    mul x14,x14,x5
    cmp x6,#2
    b.lo 6f
1:
    add x8,x0,x14
    mov x1,x11
    mov x4,x12
    mov x5,x13
    movi v4.4s,#0
    movi v5.4s,#0
    movi v6.4s,#0
    movi v7.4s,#0
.if \m >= 3
    movi v8.4s,#0
    movi v9.4s,#0
.endif
.if \m == 4
    movi v10.4s,#0
    movi v11.4s,#0
.endif
    ldr x3,[x0],#8
    ldr x9,[x8],#8
2:
    mov w10,#4
3:
    mat_g2_ldp \m,x1
.if \m == 2
    vblock_steps 2,\rate,x0,v0,v1,v0,v0,v2,v3,v2,v2,v16,v17,v16,v16
    vblock_steps 2,\rate,x8,v0,v1,v0,v0,v2,v3,v2,v2,v18,v19,v18,v18
.elseif \m == 3
    vblock_steps 3,\rate,x0,v0,v1,v2,v0,v3,v12,v13,v3,v16,v17,v18,v16
    vblock_steps 3,\rate,x8,v0,v1,v2,v0,v3,v12,v13,v3,v19,v20,v21,v19
.else
    vblock_steps 4,\rate,x0,v0,v1,v2,v3,v12,v13,v14,v15,v16,v17,v18,v19
    vblock_steps 4,\rate,x8,v0,v1,v2,v3,v12,v13,v14,v15,v20,v21,v22,v23
.endif
    fmov d28,x3
    fmov d24,x9
    fcvtl v28.4s,v28.4h
    fcvtl v24.4s,v24.4h
    vload_factors \m,x4
    add x1,x1,#(32*\m)
    subs w10,w10,#1
    b.ne 4f
    subs x5,x5,#1
    b.eq 4f
    ldr x3,[x0],#8
    ldr x9,[x8],#8
4:
.if \m == 2
    vreduce_m1_4 2,v28,v16,v17,v16,v16,v4,v5,v4,v4
    vreduce_m1_4 2,v24,v18,v19,v18,v18,v6,v7,v6,v6
.elseif \m == 3
    vreduce_m1_4 3,v28,v16,v17,v18,v16,v4,v5,v6,v4
    vreduce_m1_4 3,v24,v19,v20,v21,v19,v7,v8,v9,v7
.else
    vreduce_m1_4 4,v28,v16,v17,v18,v19,v4,v5,v6,v7
    vreduce_m1_4 4,v24,v20,v21,v22,v23,v8,v9,v10,v11
.endif
    cbnz w10,3b
    cbnz x5,2b
.if \m == 2
    stp q4,q6,[x2]
    add x17,x2,x7
    stp q5,q7,[x17]
.elseif \m == 3
    stp q4,q7,[x2]
    add x17,x2,x7
    stp q5,q8,[x17]
    add x17,x17,x7
    stp q6,q9,[x17]
.else
    stp q4,q8,[x2]
    add x17,x2,x7
    stp q5,q9,[x17]
    add x17,x17,x7
    stp q6,q10,[x17]
    add x17,x17,x7
    stp q7,q11,[x17]
.endif
    add x2,x2,#32
    add x0,x0,x14
    sub x6,x6,#2
    cmp x6,#2
    b.hs 1b
    cbz x6,8f
6:
    mov x1,x11
    mov x4,x12
    mov x5,x13
    movi v4.4s,#0
    movi v5.4s,#0
.if \m >= 3
    movi v6.4s,#0
.endif
.if \m == 4
    movi v7.4s,#0
.endif
    ldr x3,[x0],#8
7:
    mov w10,#4
10:
    mat_g2_ldp \m,x1
.if \m == 2
    vblock_steps 2,\rate,x0,v0,v1,v0,v0,v2,v3,v2,v2,v16,v17,v16,v16
.elseif \m == 3
    vblock_steps 3,\rate,x0,v0,v1,v2,v0,v3,v12,v13,v3,v16,v17,v18,v16
.else
    vblock_steps 4,\rate,x0,v0,v1,v2,v3,v12,v13,v14,v15,v16,v17,v18,v19
.endif
    fmov d28,x3
    fcvtl v28.4s,v28.4h
    vload_factors \m,x4
    add x1,x1,#(32*\m)
    subs w10,w10,#1
    b.ne 11f
    subs x5,x5,#1
    b.eq 11f
    ldr x3,[x0],#8
11:
    vreduce_m1_4 \m,v28,v16,v17,v18,v19,v4,v5,v6,v7
    cbnz w10,10b
    cbnz x5,7b
    str q4,[x2]
    add x17,x2,x7
    str q5,[x17]
.if \m >= 3
    add x17,x17,x7
    str q6,[x17]
.endif
.if \m == 4
    add x17,x17,x7
    str q7,[x17]
.endif
8:
.if \m == 3
    ldp d12,d13,[sp,#16]
    ldp d8,d9,[sp],#32
.elseif \m == 4
    ldp d14,d15,[sp,#48]
    ldp d12,d13,[sp,#32]
    ldp d10,d11,[sp,#16]
    ldp d8,d9,[sp],#64
.endif
9:
    ret
vfn_end oxe_stq_mat_g2_\m\()_\rate
.endm

.irp width,1,2,3,4,5,6,7,8
    mat_g1 \width,4
    mat_g1 \width,5
    mat_g1 \width,6
.endr

.irp width,2,3,4
    mat_g2 \width,4
    mat_g2 \width,5
    mat_g2 \width,6
.endr

// ============================================================================
// Batched sparse W2 column accumulation (OXSTQ2) with static pre-split BF16
// LUT decode. All 16 STQ reconstruction levels are exact integers in
// [-112, 90], so their FP32 representations have zero low-16 bits and
// tbl+tbl+zip+4xshll(#16) yields exact 0-ULP IEEE-754 bit identity without
// s_f16_prologue or fcvtl.
//
// 1) oxe_stq_sparse_batch1_RATE(w_base, cols1, out_base, _levels, count, tiles)
//    SparseCol1 (8 B): { w_off: u32, val: f32 } — register-resident half-tiles.
// 2) oxe_stq_sparse_batch_RATE(w_base, cols4, out_base, _levels, count, tiles)
//    SparseCol4 (32 B): { w_off: u32, n: u32 (1..=4), off: [u16; 4], val: [f32; 4] }
// 3) oxe_stq_sparse_batch8_RATE(w_base, cols8, out_base, _levels, count, tiles)
//    SparseCol8 (56 B): { w_off: u32, n: u32 (1..=8), off: [u16; 8], val: [f32; 8] }
// ============================================================================
.p2align 4
904:
    .byte 0xb4,0x70,0xb4,0x70,0x08,0x30,0x08,0x30,0x30,0x08,0x30,0x08,0x70,0xb4,0x70,0xb4
    .byte 0xc2,0xc2,0xc2,0xc2,0xc2,0xc1,0xc2,0xc1,0x41,0x42,0x41,0x42,0x42,0x42,0x42,0x42
.p2align 4
905:
    .byte 0xb4,0x70,0xe0,0x94,0x08,0x30,0x3c,0xb0,0x30,0x08,0x00,0xb0,0x70,0xb4,0x3c,0x94
    .byte 0xc2,0xc2,0xc2,0xc2,0xc2,0xc1,0xc2,0xc1,0x41,0x42,0x00,0x41,0x42,0x42,0x42,0x42
.p2align 4
906:
    .byte 0xe0,0xb4,0x00,0x30,0x94,0x70,0xb0,0x08,0x3c,0x08,0x3c,0x70,0xb0,0x30,0x94,0xb4
    .byte 0xc2,0xc2,0x00,0x41,0xc2,0xc2,0x41,0x42,0xc2,0xc2,0x42,0x42,0xc1,0xc1,0x42,0x42

.macro s_load_bf16_lut rate, lo_reg, hi_reg
    adr x15, 90\rate\()b
    ldp \lo_reg, \hi_reg, [x15]
.if \rate == 5
    movi v29.16b, #13
    movi v30.16b, #2
.elseif \rate == 6
    movi v29.16b, #15
    movi v30.16b, #2
.else
    movi v29.16b, #15
.endif
.endm

.macro s_load_hi_u rate, ptr
.if \rate == 5
    ldur d26, [\ptr, #34]
    ushr v31.8b, v26.8b, #4
    ins v26.d[1], v31.d[0]
.elseif \rate == 6
    ldur q26, [\ptr, #34]
.endif
.endm

.macro s_step_b1 rate, lane, t, a0, a1, a2, a3
.if \lane == 0
.if \t == 0
    shl v28.16b, v25.16b, #2
.else
    sli v28.16b, v25.16b, #2
.endif
    and v28.16b, v28.16b, v29.16b
.elseif \lane == 1
    and v28.16b, v25.16b, v29.16b
.elseif \lane == 2
    ushr v28.16b, v25.16b, #2
    and v28.16b, v28.16b, v29.16b
.else
    ushr v28.16b, v25.16b, #4
.endif
.if (\rate == 6) || ((\rate == 5) && (\lane & 1))
.if \rate == 5
    .set hi, (\t / 2)
.else
    .set hi, \t
.endif
.if hi == 0
    shl v31.16b, v26.16b, #1
    bit v28.16b, v31.16b, v30.16b
.elseif hi == 1
    bit v28.16b, v26.16b, v30.16b
.else
    ushr v31.16b, v26.16b, #(hi - 1)
    bit v28.16b, v31.16b, v30.16b
.endif
.endif
    tbl v22.16b, {v24.16b}, v28.16b
    tbl v23.16b, {v27.16b}, v28.16b
.if \t == 3
    ushr v28.16b, v25.16b, #6
.endif
    zip1 v21.16b, v22.16b, v23.16b
    zip2 v31.16b, v22.16b, v23.16b
    shll v16.4s, v21.4h, #16
    shll2 v17.4s, v21.8h, #16
    shll v18.4s, v31.4h, #16
    shll2 v19.4s, v31.8h, #16
    fmla \a0\().4s, v16.4s, v20.s[0]
    fmla \a1\().4s, v17.4s, v20.s[0]
    fmla \a2\().4s, v18.4s, v20.s[0]
    fmla \a3\().4s, v19.4s, v20.s[0]
.endm

// M=1 register-resident half-tile accumulation (v0..v15 = 64 floats across all cols).
.macro sparse_batch1 rate
vfn_begin oxe_stq_sparse_batch1_\rate
    cbz x4, 9f
    cbz x5, 9f
    stp d8, d9, [sp, #-64]!
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
    s_load_bf16_lut \rate, q24, q27
    mov x10, #0
    mov x11, x2
1:
    ldp q0, q1, [x11]
    ldp q2, q3, [x11, #32]
    ldp q4, q5, [x11, #64]
    ldp q6, q7, [x11, #96]
    ldp q8, q9, [x11, #128]
    ldp q10, q11, [x11, #160]
    ldp q12, q13, [x11, #192]
    ldp q14, q15, [x11, #224]
    mov x9, x1
    mov x12, x4
2:
    ldr w7, [x9], #4
    ldr s20, [x9], #4
    add x6, x0, x7
    add x6, x6, x10
    ldr h21, [x6]
    fcvt s21, h21
    fmul s20, s20, s21
    s_load_hi_u \rate, x6
    ldur q25, [x6, #2]
    s_step_b1 \rate, 0, 0, v0, v1, v2, v3
    s_step_b1 \rate, 1, 1, v4, v5, v6, v7
    s_step_b1 \rate, 2, 2, v8, v9, v10, v11
    s_step_b1 \rate, 3, 3, v12, v13, v14, v15
    subs x12, x12, #1
    b.ne 2b
    stp q0, q1, [x11]
    stp q2, q3, [x11, #32]
    stp q4, q5, [x11, #64]
    stp q6, q7, [x11, #96]
    stp q8, q9, [x11, #128]
    stp q10, q11, [x11, #160]
    stp q12, q13, [x11, #192]
    stp q14, q15, [x11, #224]

    ldp q0, q1, [x11, #256]
    ldp q2, q3, [x11, #288]
    ldp q4, q5, [x11, #320]
    ldp q6, q7, [x11, #352]
    ldp q8, q9, [x11, #384]
    ldp q10, q11, [x11, #416]
    ldp q12, q13, [x11, #448]
    ldp q14, q15, [x11, #480]
    mov x9, x1
    mov x12, x4
3:
    ldr w7, [x9], #4
    ldr s20, [x9], #4
    add x6, x0, x7
    add x6, x6, x10
    ldr h21, [x6]
    fcvt s21, h21
    fmul s20, s20, s21
    s_load_hi_u \rate, x6
    ldur q25, [x6, #2]
    ushr v28.16b, v25.16b, #6
    ldur q25, [x6, #18]
    s_step_b1 \rate, 0, 4, v0, v1, v2, v3
    s_step_b1 \rate, 1, 5, v4, v5, v6, v7
    s_step_b1 \rate, 2, 6, v8, v9, v10, v11
    s_step_b1 \rate, 3, 7, v12, v13, v14, v15
    subs x12, x12, #1
    b.ne 3b
    stp q0, q1, [x11, #256]
    stp q2, q3, [x11, #288]
    stp q4, q5, [x11, #320]
    stp q6, q7, [x11, #352]
    stp q8, q9, [x11, #384]
    stp q10, q11, [x11, #416]
    stp q12, q13, [x11, #448]
    stp q14, q15, [x11, #480]

    add x10, x10, #(2 + 8 * \rate)
    add x11, x11, #512
    subs x5, x5, #1
    b.ne 1b
    ldp d14, d15, [sp, #48]
    ldp d12, d13, [sp, #32]
    ldp d10, d11, [sp, #16]
    ldp d8, d9, [sp], #64
9:
    ret
vfn_end oxe_stq_sparse_batch1_\rate
.endm

.macro s_step_f16 rate, lane, t
.if \lane == 0
.if \t == 0
    shl v28.16b,v25.16b,#2
.else
    sli v28.16b,v25.16b,#2
.endif
    and v28.16b,v28.16b,v29.16b
.elseif \lane == 1
    and v28.16b,v25.16b,v29.16b
.elseif \lane == 2
    ushr v28.16b,v25.16b,#2
    and v28.16b,v28.16b,v29.16b
.else
    ushr v28.16b,v25.16b,#4
.endif
.if (\rate == 6) || ((\rate == 5) && (\lane & 1))
.if \rate == 5
    .set hi, (\t / 2)
.else
    .set hi, \t
.endif
.if hi == 0
    shl v31.16b,v26.16b,#1
    bit v28.16b,v31.16b,v30.16b
.elseif hi == 1
    bit v28.16b,v26.16b,v30.16b
.else
    ushr v31.16b,v26.16b,#(hi-1)
    bit v28.16b,v31.16b,v30.16b
.endif
.endif
    tbl v16.16b,{v14.16b},v28.16b
    tbl v17.16b,{v15.16b},v28.16b
.if \t == 3
    ushr v28.16b,v25.16b,#6
.endif
    zip1 v31.16b,v16.16b,v17.16b
    zip2 v24.16b,v16.16b,v17.16b
.if (\lane & 1) == 0
    shll v6.4s,v31.4h,#16
    shll2 v7.4s,v31.8h,#16
    shll v22.4s,v24.4h,#16
    shll2 v23.4s,v24.8h,#16
.else
    shll v18.4s,v31.4h,#16
    shll2 v19.4s,v31.8h,#16
    shll v20.4s,v24.4h,#16
    shll2 v21.4s,v24.8h,#16
.endif
.endm

.macro s_apply_vec ptr, fvec
    ldp q0,q1,[\ptr]
    ldp q2,q3,[\ptr,#32]
    fmla v0.4s,v6.4s,\fvec
    fmla v1.4s,v7.4s,\fvec
    fmla v2.4s,v22.4s,\fvec
    fmla v3.4s,v23.4s,\fvec
    stp q0,q1,[\ptr]
    stp q2,q3,[\ptr,#32]
    ldp q4,q5,[\ptr,#64]
    ldp q16,q17,[\ptr,#96]
    fmla v4.4s,v18.4s,\fvec
    fmla v5.4s,v19.4s,\fvec
    fmla v16.4s,v20.4s,\fvec
    fmla v17.4s,v21.4s,\fvec
    stp q4,q5,[\ptr,#64]
    stp q16,q17,[\ptr,#96]
    add \ptr,\ptr,#128
.endm

.macro s_apply_lane ptr, fvec, lane
    ldp q0,q1,[\ptr]
    ldp q2,q3,[\ptr,#32]
    ldp q4,q5,[\ptr,#64]
    ldp q16,q17,[\ptr,#96]
    fmla v0.4s,v6.4s,\fvec\().s[\lane]
    fmla v1.4s,v7.4s,\fvec\().s[\lane]
    fmla v2.4s,v22.4s,\fvec\().s[\lane]
    fmla v3.4s,v23.4s,\fvec\().s[\lane]
    fmla v4.4s,v18.4s,\fvec\().s[\lane]
    fmla v5.4s,v19.4s,\fvec\().s[\lane]
    fmla v16.4s,v20.4s,\fvec\().s[\lane]
    fmla v17.4s,v21.4s,\fvec\().s[\lane]
    stp q0,q1,[\ptr]
    stp q2,q3,[\ptr,#32]
    stp q4,q5,[\ptr,#64]
    stp q16,q17,[\ptr,#96]
    add \ptr,\ptr,#128
.endm

.macro s_pair_apply_f16 rate, t0, t1, l0, l1, count
    s_step_f16 \rate,\l0,\t0
    s_step_f16 \rate,\l1,\t1
.if \count == 1
    s_apply_vec x9,v10.4s
.else
    s_apply_lane x9,v10,0
.if \count >= 2
    s_apply_lane x10,v10,1
.endif
.if \count >= 3
    s_apply_lane x11,v10,2
.endif
.if \count >= 4
    s_apply_lane x12,v10,3
.endif
.if \count >= 5
    s_apply_lane x13,v11,0
.endif
.if \count >= 6
    s_apply_lane x14,v11,1
.endif
.if \count >= 7
    s_apply_lane x15,v11,2
.endif
.if \count == 8
    s_apply_lane x17,v11,3
.endif
.endif
.endm

.macro s_col_loop_f16 rate, count
2\count\():
    ldr h5,[x6],#2
    fcvt s5,h5
.if \count == 1
    fmul s10,s8,s5
    dup v10.4s,v10.s[0]
.elseif \count == 2
    fmul v10.2s,v8.2s,v5.s[0]
.elseif \count <= 4
    fmul v10.4s,v8.4s,v5.s[0]
.else
    fmul v10.4s,v8.4s,v5.s[0]
    fmul v11.4s,v9.4s,v5.s[0]
.endif
    vload_hi \rate,x6
    ldr q25,[x6]
    s_pair_apply_f16 \rate,0,1,0,1,\count
    s_pair_apply_f16 \rate,2,3,2,3,\count
    ldr q25,[x6,#16]
    s_pair_apply_f16 \rate,4,5,0,1,\count
    s_pair_apply_f16 \rate,6,7,2,3,\count
    add x6,x6,#(8*\rate)
    subs x16,x16,#1
    b.ne 2\count\()b
.endm

.macro sparse_batch_f16 rate
vfn_begin oxe_stq_sparse_batch_\rate
    cbz x4,9f
    stp d8,d9,[sp,#-48]!
    stp d10,d14,[sp,#16]
    str d15,[sp,#32]
    s_load_bf16_lut \rate, q14, q15
1:
    ldp w7,w8,[x1]
    add x6,x0,x7
    mov x16,x5
    cmp w8,#1
    b.eq 10f
    cmp w8,#2
    b.eq 11f
    cmp w8,#3
    b.eq 12f
    ldrh w9,[x1,#8]
    ldrh w10,[x1,#10]
    ldrh w11,[x1,#12]
    ldrh w12,[x1,#14]
    ldr q8,[x1,#16]
    add x9,x2,x9
    add x10,x2,x10
    add x11,x2,x11
    add x12,x2,x12
    s_col_loop_f16 \rate,4
    b 19f
12:
    ldrh w9,[x1,#8]
    ldrh w10,[x1,#10]
    ldrh w11,[x1,#12]
    ldr q8,[x1,#16]
    add x9,x2,x9
    add x10,x2,x10
    add x11,x2,x11
    s_col_loop_f16 \rate,3
    b 19f
11:
    ldrh w9,[x1,#8]
    ldrh w10,[x1,#10]
    ldr d8,[x1,#16]
    add x9,x2,x9
    add x10,x2,x10
    s_col_loop_f16 \rate,2
    b 19f
10:
    ldrh w9,[x1,#8]
    ldr s8,[x1,#16]
    add x9,x2,x9
    s_col_loop_f16 \rate,1
19:
    add x1,x1,#32
    subs x4,x4,#1
    b.ne 1b
    ldr d15,[sp,#32]
    ldp d10,d14,[sp,#16]
    ldp d8,d9,[sp],#48
9:
    ret
vfn_end oxe_stq_sparse_batch_\rate
.endm

.macro sparse_batch8_f16 rate
vfn_begin oxe_stq_sparse_batch8_\rate
    cbz x4,9f
    stp d8,d9,[sp,#-48]!
    stp d10,d11,[sp,#16]
    stp d14,d15,[sp,#32]
    s_load_bf16_lut \rate, q14, q15
1:
    ldp w7,w8,[x1]
    add x6,x0,x7
    mov x16,x5
    cmp w8,#4
    b.hi 14f
    cmp w8,#1
    b.eq 10f
    cmp w8,#2
    b.eq 11f
    cmp w8,#3
    b.eq 12f
    ldrh w9,[x1,#8]
    ldrh w10,[x1,#10]
    ldrh w11,[x1,#12]
    ldrh w12,[x1,#14]
    ldp d8,d9,[x1,#24]
    ins v8.d[1],v9.d[0]
    add x9,x2,x9
    add x10,x2,x10
    add x11,x2,x11
    add x12,x2,x12
    s_col_loop_f16 \rate,4
    b 19f
14:
    ldrh w9,[x1,#8]
    ldrh w10,[x1,#10]
    ldrh w11,[x1,#12]
    ldrh w12,[x1,#14]
    ldrh w13,[x1,#16]
    ldp d8,d9,[x1,#24]
    ins v8.d[1],v9.d[0]
    add x9,x2,x9
    add x10,x2,x10
    add x11,x2,x11
    add x12,x2,x12
    add x13,x2,x13
    cmp w8,#5
    b.eq 15f
    ldrh w14,[x1,#18]
    add x14,x2,x14
    cmp w8,#6
    b.eq 16f
    ldrh w15,[x1,#20]
    add x15,x2,x15
    cmp w8,#7
    b.eq 17f
    ldrh w17,[x1,#22]
    ldp d9,d24,[x1,#40]
    ins v9.d[1],v24.d[0]
    add x17,x2,x17
    s_col_loop_f16 \rate,8
    b 19f
17:
    ldp d9,d24,[x1,#40]
    ins v9.d[1],v24.d[0]
    s_col_loop_f16 \rate,7
    b 19f
16:
    ldr d9,[x1,#40]
    s_col_loop_f16 \rate,6
    b 19f
15:
    ldr s9,[x1,#40]
    s_col_loop_f16 \rate,5
    b 19f
12:
    ldrh w9,[x1,#8]
    ldrh w10,[x1,#10]
    ldrh w11,[x1,#12]
    ldp d8,d9,[x1,#24]
    ins v8.d[1],v9.d[0]
    add x9,x2,x9
    add x10,x2,x10
    add x11,x2,x11
    s_col_loop_f16 \rate,3
    b 19f
11:
    ldrh w9,[x1,#8]
    ldrh w10,[x1,#10]
    ldr d8,[x1,#24]
    add x9,x2,x9
    add x10,x2,x10
    s_col_loop_f16 \rate,2
    b 19f
10:
    ldrh w9,[x1,#8]
    ldr s8,[x1,#24]
    add x9,x2,x9
    s_col_loop_f16 \rate,1
19:
    add x1,x1,#56
    subs x4,x4,#1
    b.ne 1b
    ldp d14,d15,[sp,#32]
    ldp d10,d11,[sp,#16]
    ldp d8,d9,[sp],#48
9:
    ret
vfn_end oxe_stq_sparse_batch8_\rate
.endm

.irp rate,4,5,6
    sparse_batch1 \rate
    sparse_batch_f16 \rate
    sparse_batch8_f16 \rate
.endr

.ifndef OXE_DARWIN
.section .note.GNU-stack,"",%progbits
.previous
.endif
