// Adapted from NeMo E17. Distinct symbols allow both engines in one binary.
// All widths M=1..8 and rates 4/5/6/7, keeping the low-branch inner loop that
// avoids branch/fcvtl stalls on Oryon-1 while eliminating multi-pass decode for M=2,3,5,6,7.
#ifdef __APPLE__
#define QROWS _oxe_qwen4_rows_
#else
#define QROWS oxe_qwen4_rows_
#endif
.text
.arch armv8.2-a+dotprod
#include "stq_high.S.inc"
.macro inputs m, off
    ldr q0,[x1,#(\off)]
.if \m >= 2
    ldr q1,[x1,#(32+\off)]
.endif
.if \m >= 3
    ldr q2,[x1,#(64+\off)]
.endif
.if \m >= 4
    ldr q3,[x1,#(96+\off)]
.endif
.if \m >= 5
    ldr q4,[x1,#(128+\off)]
.endif
.if \m >= 6
    ldr q5,[x1,#(160+\off)]
.endif
.if \m >= 7
    ldr q6,[x1,#(192+\off)]
.endif
.if \m == 8
    ldr q7,[x1,#(224+\off)]
.endif
.endm
// A four-bit window contains [current pair | unused | prior low bit].
// For 2 bpw both values of bit 1 map to the same level. For 2.5 bpw
// mask it off on even steps. Insert the extra plane there on wide steps.
// Only step 4 needs state from another byte (v27). Step 0 resets it.
.macro step m, rate, lane, t
.if \lane == 0
.if \t == 0
    shl v28.16b,v25.16b,#2
    and v28.16b,v28.16b,v29.16b
.else
    sli v27.16b,v25.16b,#2
    and v28.16b,v27.16b,v29.16b
.endif
.elseif \lane == 1
    and v28.16b,v25.16b,v29.16b
.elseif \lane == 2
    ushr v28.16b,v25.16b,#2
    and v28.16b,v28.16b,v29.16b
.else
    ushr v28.16b,v25.16b,#4
.if \t == 3
    ushr v27.16b,v25.16b,#6
.endif
.endif
.if (\rate >= 6) || ((\rate == 5) && (\lane & 1))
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
.if (\rate == 7) && (\lane & 1)
    stq_high v28,\t,15,2
.else
    tbl v31.16b,{v24.16b},v28.16b
.endif
    sdot v16.4s,v31.16b,v0.4b[\lane]
.if \m >= 2
    sdot v17.4s,v31.16b,v1.4b[\lane]
.endif
.if \m >= 3
    sdot v18.4s,v31.16b,v2.4b[\lane]
.endif
.if \m >= 4
    sdot v19.4s,v31.16b,v3.4b[\lane]
.endif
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
.macro tile m, rate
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
.irp off,0,16
    ldr q25,[x0,#\off]
    inputs \m,\off
    step \m,\rate,0,(\off/4+0)
    step \m,\rate,1,(\off/4+1)
    step \m,\rate,2,(\off/4+2)
    step \m,\rate,3,(\off/4+3)
.endr
.endm
// Four output rows over K=512 or 2048. x0 points to scales then four
// payloads, x1 is block-major Q8, x2 is M x four f32, x3 is LUT,
// x4 is block-major f32 activation scales, x5 is K/128.
// Save the ABI-preserved low halves in caller-saved GPRs. The reduction
// rounds both multiplies separately, in the same order as the Rust oracle.
.macro rows m, rate
.p2align 5
.global QROWS\m\()_\rate
#ifndef __APPLE__
.type QROWS\m\()_\rate,%function
#endif
QROWS\m\()_\rate:
    ldr q24,[x3]
.if \rate == 5
    movi v29.16b,#13
.else
    movi v29.16b,#15
.endif
.if \rate > 4
    movi v30.16b,#2
.endif
    fmov x9,d8
    movi v8.4s,#0
.if \m >= 2
    fmov x10,d9
    movi v9.4s,#0
.endif
.if \m >= 3
    fmov x11,d10
    movi v10.4s,#0
.endif
.if \m >= 4
    fmov x12,d11
    movi v11.4s,#0
.endif
.if \m >= 5
    fmov x13,d12
    movi v12.4s,#0
.endif
.if \m >= 6
    fmov x14,d13
    movi v13.4s,#0
.endif
.if \m >= 7
    fmov x15,d14
    movi v14.4s,#0
.endif
.if \m == 8
    fmov x16,d15
    movi v15.4s,#0
.endif

// Widths < 8 have a spare vector (v7) for the four tile scales.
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
.elseif \m == 2
    ldr d0,[x4],#8
.elseif \m == 3
    ldr d0,[x4],#8
    ld1 {v0.s}[2],[x4],#4
.elseif \m == 4
    ldr q0,[x4],#16
.elseif \m == 5
    ldr q0,[x4],#16
    ldr s1,[x4],#4
.elseif \m == 6
    ldr q0,[x4],#16
    ldr d1,[x4],#8
.elseif \m == 7
    ldr q0,[x4],#16
    ldr d1,[x4],#8
    ld1 {v1.s}[2],[x4],#4
.else
    ldp q0,q1,[x4],#32
.endif
    add x0,x0,#(8*\rate)
    add x1,x1,#(32*\m)
    scvtf v16.4s,v16.4s
.if \m >= 2
    scvtf v17.4s,v17.4s
.endif
.if \m >= 3
    scvtf v18.4s,v18.4s
.endif
.if \m >= 4
    scvtf v19.4s,v19.4s
.endif
.if \m >= 5
    scvtf v20.4s,v20.4s
.endif
.if \m >= 6
    scvtf v21.4s,v21.4s
.endif
.if \m >= 7
    scvtf v22.4s,v22.4s
.endif
.if \m == 8
    scvtf v23.4s,v23.4s
.endif
.if \m < 8
    fmul v16.4s,v16.4s,v7.4s
.if \m >= 2
    fmul v17.4s,v17.4s,v7.4s
.endif
.if \m >= 3
    fmul v18.4s,v18.4s,v7.4s
.endif
.if \m >= 4
    fmul v19.4s,v19.4s,v7.4s
.endif
.if \m >= 5
    fmul v20.4s,v20.4s,v7.4s
.endif
.if \m >= 6
    fmul v21.4s,v21.4s,v7.4s
.endif
.if \m >= 7
    fmul v22.4s,v22.4s,v7.4s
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
.if \m >= 2
    fmul v17.4s,v17.4s,v0.s[1]
.endif
.if \m >= 3
    fmul v18.4s,v18.4s,v0.s[2]
.endif
.if \m >= 4
    fmul v19.4s,v19.4s,v0.s[3]
.endif
.if \m >= 5
    fmul v20.4s,v20.4s,v1.s[0]
.endif
.if \m >= 6
    fmul v21.4s,v21.4s,v1.s[1]
.endif
.if \m >= 7
    fmul v22.4s,v22.4s,v1.s[2]
.endif
.if \m == 8
    fmul v23.4s,v23.4s,v1.s[3]
.endif
    fadd v8.4s,v8.4s,v16.4s
.if \m >= 2
    fadd v9.4s,v9.4s,v17.4s
.endif
.if \m >= 3
    fadd v10.4s,v10.4s,v18.4s
.endif
.if \m >= 4
    fadd v11.4s,v11.4s,v19.4s
.endif
.if \m >= 5
    fadd v12.4s,v12.4s,v20.4s
.endif
.if \m >= 6
    fadd v13.4s,v13.4s,v21.4s
.endif
.if \m >= 7
    fadd v14.4s,v14.4s,v22.4s
.endif
.if \m == 8
    fadd v15.4s,v15.4s,v23.4s
.endif
    subs w7,w7,#1
    b.ne 2b
    subs x5,x5,#1
    b.ne 1b
    str q8,[x2,#0]
    fmov d8,x9
.if \m >= 2
    str q9,[x2,#16]
    fmov d9,x10
.endif
.if \m >= 3
    str q10,[x2,#32]
    fmov d10,x11
.endif
.if \m >= 4
    str q11,[x2,#48]
    fmov d11,x12
.endif
.if \m >= 5
    str q12,[x2,#64]
    fmov d12,x13
.endif
.if \m >= 6
    str q13,[x2,#80]
    fmov d13,x14
.endif
.if \m >= 7
    str q14,[x2,#96]
    fmov d14,x15
.endif
.if \m == 8
    str q15,[x2,#112]
    fmov d15,x16
.endif
    ret
#ifndef __APPLE__
.size QROWS\m\()_\rate,.-QROWS\m\()_\rate
#endif
.endm
.irp width,1,2,3,4,5,6,7,8
    rows \width,4
    rows \width,5
    rows \width,6
    rows \width,7
.endr
#ifndef __APPLE__
.section .note.GNU-stack,"",%progbits
#endif
