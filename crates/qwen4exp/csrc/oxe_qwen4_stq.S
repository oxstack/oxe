// Adapted from NeMo E17. Distinct symbols allow both engines in one binary.
#ifdef __APPLE__
#define QROWS _oxe_qwen4_rows_
#define QSTQ _oxe_qwen4_stq_
#else
#define QROWS oxe_qwen4_rows_
#define QSTQ oxe_qwen4_stq_
#endif
// x0: 16 interleaved four-row streams, x1: M consecutive Q8 payloads,
// x2: M x four i32 sums, x3: signed reconstruction levels.
// Tile entry points use only caller-saved SIMD registers. State starts at zero every 32 columns.
.text
.arch armv8.2-a+dotprod
.macro inputs m, off
    ldr q0,[x1,#(\off)]
.if \m >= 4
    ldr q1,[x1,#(32+\off)]
    ldr q2,[x1,#(64+\off)]
    ldr q3,[x1,#(96+\off)]
.endif
.if \m == 8
    ldr q4,[x1,#(128+\off)]
    ldr q5,[x1,#(160+\off)]
    ldr q6,[x1,#(192+\off)]
    ldr q7,[x1,#(224+\off)]
.endif
.endm
.macro step m, rate, lane, t, prev, cur
    // Extract each pair directly from the packed byte. Alternate the
    // previous and current symbols so SLI consumes the old state in place.
.if \lane == 0
    and \cur\().16b,v25.16b,v29.16b
.else
    ushr \cur\().16b,v25.16b,#(2*\lane)
.if \lane != 3
    and \cur\().16b,\cur\().16b,v29.16b
.endif
.endif
.if (\rate == 6) || ((\rate == 5) && (\lane & 1))
    // Place bit t (bit t/2 for half-rate) directly into symbol bit 2.
.if \rate == 5
    .set hi, (\t / 2)
.else
    .set hi, \t
.endif
.if hi < 2
    shl v31.16b,v26.16b,#(2-hi)
    bit \cur\().16b,v31.16b,v30.16b
.elseif hi == 2
    bit \cur\().16b,v26.16b,v30.16b
.else
    ushr v31.16b,v26.16b,#(hi-2)
    bit \cur\().16b,v31.16b,v30.16b
.endif
.endif
    sli \prev\().16b,\cur\().16b,#1
    tbl v31.16b,{v24.16b},\prev\().16b
    sdot v16.4s,v31.16b,v0.4b[\lane]
.if \m >= 4
    sdot v17.4s,v31.16b,v1.4b[\lane]
    sdot v18.4s,v31.16b,v2.4b[\lane]
    sdot v19.4s,v31.16b,v3.4b[\lane]
.endif
.if \m == 8
    sdot v20.4s,v31.16b,v4.4b[\lane]
    sdot v21.4s,v31.16b,v5.4b[\lane]
    sdot v22.4s,v31.16b,v6.4b[\lane]
    sdot v23.4s,v31.16b,v7.4b[\lane]
.endif
.endm
.macro tile m, rate
    movi v27.16b,#0
.if \rate > 4
.if \rate == 5
    ldr d26,[x0,#32]
    ushr v31.8b,v26.8b,#4
    ins v26.d[1],v31.d[0]
.else
    ldr q26,[x0,#32]
.endif
.endif
    movi v16.4s,#0
.if \m >= 4
    movi v17.4s,#0
    movi v18.4s,#0
    movi v19.4s,#0
.endif
.if \m == 8
    movi v20.4s,#0
    movi v21.4s,#0
    movi v22.4s,#0
    movi v23.4s,#0
.endif
.irp off,0,16
    ldr q25,[x0,#\off]
    inputs \m,\off
    step \m,\rate,0,(\off/4+0),v27,v28
    step \m,\rate,1,(\off/4+1),v28,v27
    step \m,\rate,2,(\off/4+2),v27,v28
    step \m,\rate,3,(\off/4+3),v28,v27
.endr
.endm
.macro kernel m, rate
.p2align 4
.global QSTQ\m\()_\rate
QSTQ\m\()_\rate:
    ldr q24,[x3]
    movi v29.16b,#3
.if \rate > 4
    movi v30.16b,#4
.endif
    tile \m,\rate
.if \m == 1
    str q16,[x2]
.else
    stp q16,q17,[x2]
    stp q18,q19,[x2,#32]
.endif
.if \m == 8
    stp q20,q21,[x2,#64]
    stp q22,q23,[x2,#96]
.endif
    ret
.endm
.irp width,1,4,8
    kernel \width,4
    kernel \width,5
    kernel \width,6
.endr

// Four output rows over K=512 or 2048. x0 points to scales then four
// payloads, x1 is block-major Q8, x2 is M x four f32, x3 is LUT,
// x4 is block-major f32 activation scales, x5 is K/128.
// Save the ABI-preserved low halves in caller-saved GPRs. The reduction
// rounds both multiplies separately, in the same order as the Rust oracle.
.macro rows m, rate
.p2align 5
.global QROWS\m\()_\rate
QROWS\m\()_\rate:
    ldr q24,[x3]
    movi v29.16b,#3
.if \rate > 4
    movi v30.16b,#4
.endif
    fmov x9,d8
    movi v8.4s,#0
.if \m >= 4
    fmov x10,d9
    movi v9.4s,#0
    fmov x11,d10
    movi v10.4s,#0
    fmov x12,d11
    movi v11.4s,#0
.endif
.if \m == 8
    fmov x13,d12
    movi v12.4s,#0
    fmov x14,d13
    movi v13.4s,#0
    fmov x15,d14
    movi v14.4s,#0
    fmov x16,d15
    movi v15.4s,#0
.endif

// The narrower kernels have a spare vector for the four tile scales.
1:
.if \m < 8
    ldr d7,[x0],#8
    fcvtl v7.4s,v7.4h
.else
    ldr x6,[x0],#8
.endif
    mov w7,#4
2:
    tile \m,\rate
.if \m == 8
    fmov d25,x6
    fcvtl v25.4s,v25.4h
.endif
.if \m == 1
    ldr s0,[x4],#4
.elseif \m == 4
    ldr q0,[x4],#16
.else
    ldp q0,q1,[x4],#32
.endif
    add x0,x0,#(8*\rate)
    add x1,x1,#(32*\m)
    scvtf v16.4s,v16.4s
.if \m >= 4
    scvtf v17.4s,v17.4s
    scvtf v18.4s,v18.4s
    scvtf v19.4s,v19.4s
.endif
.if \m == 8
    scvtf v20.4s,v20.4s
    scvtf v21.4s,v21.4s
    scvtf v22.4s,v22.4s
    scvtf v23.4s,v23.4s
.endif
.if \m < 8
    fmul v16.4s,v16.4s,v7.4s
.if \m == 4
    fmul v17.4s,v17.4s,v7.4s
    fmul v18.4s,v18.4s,v7.4s
    fmul v19.4s,v19.4s,v7.4s
.endif
.else
    fmul v16.4s,v16.4s,v25.4s
    fmul v17.4s,v17.4s,v25.4s
    fmul v18.4s,v18.4s,v25.4s
    fmul v19.4s,v19.4s,v25.4s
    fmul v20.4s,v20.4s,v25.4s
    fmul v21.4s,v21.4s,v25.4s
    fmul v22.4s,v22.4s,v25.4s
    fmul v23.4s,v23.4s,v25.4s
.endif
    fmul v16.4s,v16.4s,v0.s[0]
.if \m >= 4
    fmul v17.4s,v17.4s,v0.s[1]
    fmul v18.4s,v18.4s,v0.s[2]
    fmul v19.4s,v19.4s,v0.s[3]
.endif
.if \m == 8
    fmul v20.4s,v20.4s,v1.s[0]
    fmul v21.4s,v21.4s,v1.s[1]
    fmul v22.4s,v22.4s,v1.s[2]
    fmul v23.4s,v23.4s,v1.s[3]
.endif
    fadd v8.4s,v8.4s,v16.4s
.if \m >= 4
    fadd v9.4s,v9.4s,v17.4s
    fadd v10.4s,v10.4s,v18.4s
    fadd v11.4s,v11.4s,v19.4s
.endif
.if \m == 8
    fadd v12.4s,v12.4s,v20.4s
    fadd v13.4s,v13.4s,v21.4s
    fadd v14.4s,v14.4s,v22.4s
    fadd v15.4s,v15.4s,v23.4s
.endif

    subs w7,w7,#1
    b.ne 2b
    subs x5,x5,#1
    b.ne 1b
    str q8,[x2,#0]
    fmov d8,x9
.if \m >= 4
    str q9,[x2,#16]
    fmov d9,x10
    str q10,[x2,#32]
    fmov d10,x11
    str q11,[x2,#48]
    fmov d11,x12
.endif
.if \m == 8
    str q12,[x2,#64]
    fmov d12,x13
    str q13,[x2,#80]
    fmov d13,x14
    str q14,[x2,#96]
    fmov d14,x15
    str q15,[x2,#112]
    fmov d15,x16
.endif

    ret
.endm
.irp width,1,4,8
    rows \width,4
    rows \width,5
    rows \width,6
.endr
