// Adapted from NeMo E17. Distinct symbols allow both engines in one binary.
#ifdef __APPLE__
#define QSTQ _oxe_qwen4_stq_
#else
#define QSTQ oxe_qwen4_stq_
#endif
// x0: 16 interleaved four-row streams, x1: M consecutive Q8 payloads,
// x2: M x four i32 sums, x3: signed reconstruction levels.
// Tile entry points use only caller-saved SIMD registers. State starts at zero every 32 columns.
.text
.arch armv8.2-a+dotprod
#include "stq_high.S.inc"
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
.if (\rate >= 6) || ((\rate == 5) && (\lane & 1))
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
.if (\rate == 7) && (\lane & 1)
    stq_high \prev,\t,3,4
.else
    tbl v31.16b,{v24.16b},\prev\().16b
.endif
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
    kernel \width,7
.endr
