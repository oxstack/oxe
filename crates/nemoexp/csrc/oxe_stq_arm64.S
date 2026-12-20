// x0: 16 interleaved four-row streams, x1: M consecutive Q8 payloads,
// x2: M x four i32 sums, x3: signed reconstruction levels.
// Only caller-saved SIMD registers. State starts at zero every 32 columns.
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
// Interleave pairs of signed levels so the high-plane bit selects
// the second half of the original LUT. Preserve v24 across row blocks.
.macro windows rate
.if \rate == 4
    zip1 v27.8h,v24.8h,v24.8h
.else
    ext v27.16b,v24.16b,v24.16b,#8
    zip1 v27.8h,v24.8h,v27.8h
    movi v30.16b,#2
.endif
.if \rate == 5
    movi v29.16b,#13
.else
    movi v29.16b,#15
.endif
.endm

// A four-bit window contains [current pair | unused | prior low bit].
// For 2 bpw both values of bit 1 map to the same level. For 2.5 bpw
// mask it off on even steps. Insert the extra plane there on wide steps.
// Only step 4 needs state from another byte (v28). Step 0 resets it.
.macro step m, rate, lane, t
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
.if \m == -1
    wide_add \lane,\rate
.elseif \m == 0
    sparse_add \lane
.else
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
.endif
.endm
.macro block m, rate
    windows \rate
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
    step \m,\rate,0,(\off/4+0)
    step \m,\rate,1,(\off/4+1)
    step \m,\rate,2,(\off/4+2)
    step \m,\rate,3,(\off/4+3)
.endr
.endm
.macro kernel m, rate
.p2align 4
.ifdef OXE_DARWIN
.globl _oxe_stq_\m\()_\rate
_oxe_stq_\m\()_\rate:
.else
.global oxe_stq_\m\()_\rate
oxe_stq_\m\()_\rate:
.endif
    ldr q24,[x3]
    block \m,\rate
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

// x0: one column of 128-weight tiles, x1: active row offsets (bytes),
// x2: output base, x3: LUT, x4: compact h, x5: active count, x6: tiles.
// Each TBL serves every active row.
.macro sparse_expand a,b,c,d
    sshll v16.8h,v31.8b,#0
    sshll2 v17.8h,v31.16b,#0
    sshll \a\().4s,v16.4h,#0
    sshll2 \b\().4s,v16.8h,#0
    sshll \c\().4s,v17.4h,#0
    sshll2 \d\().4s,v17.8h,#0
    scvtf \a\().4s,\a\().4s
    scvtf \b\().4s,\b\().4s
    scvtf \c\().4s,\c\().4s
    scvtf \d\().4s,\d\().4s
.endm

.macro sparse_add lane
    // Decode adjacent steps in pairs. Keep the first 16 floats in
    // v6/v7/v22/v23 so both steps share the row lookup and scale.
.if (\lane & 1) == 0
    sparse_expand v6,v7,v22,v23
.else
    sparse_expand v18,v19,v20,v21
    mov x7,#0
1:
    ldr x9,[x1,x7,lsl #3]
    ldr s4,[x4,x7,lsl #2]
    add x9,x2,x9
    fmul s4,s4,s5
    ldp q0,q1,[x9]
    ldp q2,q3,[x9,#32]
    add x7,x7,#1
    fmla v0.4s,v6.4s,v4.s[0]
    fmla v1.4s,v7.4s,v4.s[0]
    fmla v2.4s,v22.4s,v4.s[0]
    fmla v3.4s,v23.4s,v4.s[0]
    stp q0,q1,[x9]
    stp q2,q3,[x9,#32]
    ldp q0,q1,[x9,#64]
    ldp q2,q3,[x9,#96]
    fmla v0.4s,v18.4s,v4.s[0]
    fmla v1.4s,v19.4s,v4.s[0]
    fmla v2.4s,v20.4s,v4.s[0]
    fmla v3.4s,v21.4s,v4.s[0]
    cmp x7,x5
    stp q0,q1,[x9,#64]
    stp q2,q3,[x9,#96]
    b.lo 1b
    add x2,x2,#128
.endif
.endm

// Keep the original decoder for wide 2 and 2.5 bpw columns. At eight
// active rows the window variant regresses on M2 at these two rates.
.macro wide_pair rate, lane, t, prev, cur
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
.if (\rate == 5) && (\lane & 1)
    // Place half-rate bit t/2 directly into symbol bit 2.
    .set hi, (\t / 2)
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
    wide_add \lane,\rate
.endm

.macro column_tiles wide,rate
.if \wide && (\rate < 6)
    movi v29.16b,#3
    movi v30.16b,#4
.else
    windows \rate
.endif
2:
    ldr h5,[x0],#2
    fcvt s5,h5
.if \wide
    // One factor per row for all eight trellis steps in this tile.
    fmul v10.4s,v8.4s,v5.s[0]
    fmul v11.4s,v9.4s,v5.s[0]
.if \rate < 6
    movi v27.16b,#0
.endif
.endif
.if \rate == 5
    ldr d26,[x0,#32]
    ushr v31.8b,v26.8b,#4
    ins v26.d[1],v31.d[0]
.elseif \rate == 6
    ldr q26,[x0,#32]
.endif
.irp off,0,16
    ldr q25,[x0,#\off]
.if \wide && (\rate < 6)
    wide_pair \rate,0,(\off/4+0),v27,v28
    wide_pair \rate,1,(\off/4+1),v28,v27
    wide_pair \rate,2,(\off/4+2),v27,v28
    wide_pair \rate,3,(\off/4+3),v28,v27
.else
    step -\wide,\rate,0,(\off/4+0)
    step -\wide,\rate,1,(\off/4+1)
    step -\wide,\rate,2,(\off/4+2)
    step -\wide,\rate,3,(\off/4+3)
.endif
.endr
    add x0,x0,#(8*\rate)
    subs x6,x6,#1
    b.ne 2b
.endm

.macro sparse rate
.p2align 4
.ifdef OXE_DARWIN
.globl _oxe_stq_column_\rate
_oxe_stq_column_\rate:
.else
.global oxe_stq_column_\rate
oxe_stq_column_\rate:
.endif
    ldr q24,[x3]
    column_tiles 0,\rate
    ret
.endm
.irp rate,4,5,6
    sparse \rate
.endr
