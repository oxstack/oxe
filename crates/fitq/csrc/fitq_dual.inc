// SPDX-License-Identifier: MIT
// Two banks of four rows: v16..19 and v20..23. The dot stage may
// overwrite v0..7 and both banks, but preserves constants and v31.
Lleft:  .long 8,16,24,32
Lright: .long -24,-16,-8,0
Lshort: .long -8,-16,-24,-32
Lprev:  .long 24,16,8,0

.macro dual_windows b,width
.if \b == 10
 // Five words per bank. For lane i, concatenate words i and i+1
 // shifted left by 8*(i+1); H uses the same shifts one word earlier.
 // The two overlapping loads end exactly at byte 20 of each bank.
 ldr q0,[x0]
 ldur q1,[x0,#4]
 ldur q2,[x0,#20]
 ldur q3,[x0,#24]
 add x0,x0,#40
 ext v4.16b,v31.16b,v0.16b,#12
 ext v5.16b,v1.16b,v2.16b,#12
 mov v31.16b,v3.16b
 ushl v19.4s,v0.4s,v28.4s
 ushl v23.4s,v2.4s,v28.4s
 ushl v4.4s,v4.4s,v28.4s
 ushl v5.4s,v5.4s,v28.4s
 ushl v1.4s,v1.4s,v29.4s
 ushl v3.4s,v3.4s,v29.4s
 ushl v0.4s,v0.4s,v29.4s
 ushl v2.4s,v2.4s,v29.4s
 orr v19.16b,v19.16b,v1.16b
 orr v23.16b,v23.16b,v3.16b
 orr v4.16b,v4.16b,v0.16b
 orr v5.16b,v5.16b,v2.16b
.else
.if \b == 6
 // Three words per bank. The unused high word of the second load
 // overlaps the fine plane on the last iteration, never the next tile.
 ldr q0,[x0]
 ldur q1,[x0,#12]
 add x0,x0,#24
 ext v2.16b,v0.16b,v0.16b,#12
 ext v3.16b,v1.16b,v1.16b,#12
 ushl v19.4s,v0.4s,v28.4s
 ushl v23.4s,v1.4s,v28.4s
 ushl v2.4s,v2.4s,v29.4s
 ushl v3.4s,v3.4s,v29.4s
 orr v19.16b,v19.16b,v2.16b
 orr v23.16b,v23.16b,v3.16b
 bic v19.4s,#255,lsl #24
 bic v23.4s,#255,lsl #24
.else
 ldp q19,q23,[x0],32
.endif
 ext v4.16b,v31.16b,v19.16b,#12
 ext v5.16b,v19.16b,v23.16b,#12
 mov v31.16b,v23.16b
.endif
 ushr v16.4s,v19.4s,#(3*\b)
 ushr v20.4s,v23.4s,#(3*\b)
 ushr v17.4s,v19.4s,#(2*\b)
 ushr v21.4s,v23.4s,#(2*\b)
 ushr v18.4s,v19.4s,#\b
 ushr v22.4s,v23.4s,#\b
 sli v16.4s,v4.4s,#(\width-3*\b)
 sli v20.4s,v5.4s,#(\width-3*\b)
 sli v17.4s,v4.4s,#(\width-2*\b)
 sli v21.4s,v5.4s,#(\width-2*\b)
 sli v18.4s,v4.4s,#(\width-\b)
 sli v22.4s,v5.4s,#(\width-\b)
.if \b == 6
 bic v16.4s,#255,lsl #24
 bic v20.4s,#255,lsl #24
 bic v17.4s,#255,lsl #24
 bic v21.4s,#255,lsl #24
 bic v18.4s,#255,lsl #24
 bic v22.4s,#255,lsl #24
 ldp q4,q6,[x6],32
.elseif \b == 8
 ld2 {v4.4s,v5.4s},[x6],32
 ld2 {v6.4s,v7.4s},[x6],32
.endif
.endm

.macro dual_phase b,a,c,p,fa,fc
 mul v0.4s,v\a\().4s,v24.s[\p]
 mul v1.4s,v\c\().4s,v24.s[\p]
.if \b != 6
 mul v2.4s,v\a\().4s,v25.s[\p]
 mul v3.4s,v\c\().4s,v25.s[\p]
.endif
 and v\a\().16b,v0.16b,v26.16b
 and v\c\().16b,v1.16b,v26.16b
 usra v\a\().16b,v0.16b,#4
 usra v\c\().16b,v1.16b,#4
.if \b != 6
 and v0.16b,v2.16b,v26.16b
 and v1.16b,v3.16b,v26.16b
.if \b == 8
 usra v0.16b,v2.16b,#4
 usra v1.16b,v3.16b,#4
.endif
 add v\a\().16b,v\a\().16b,v0.16b
 add v\c\().16b,v\c\().16b,v1.16b
.endif
.if \b == 8
 mul v\a\().16b,v\a\().16b,v28.16b
 mul v\c\().16b,v\c\().16b,v28.16b
.if (\p & 1) == 0
 and v0.16b,v\fa\().16b,v26.16b
 and v1.16b,v\fc\().16b,v26.16b
.else
 ushr v0.16b,v\fa\().16b,#4
 ushr v1.16b,v\fc\().16b,#4
.endif
 mla v\a\().16b,v0.16b,v30.16b
 mla v\c\().16b,v1.16b,v30.16b
 sub v\a\().16b,v\a\().16b,v27.16b
 sub v\c\().16b,v\c\().16b,v27.16b
.elseif \b == 6
.if \p == 0
 shl v0.16b,v4.16b,#2
 shl v1.16b,v6.16b,#2
.elseif \p == 1
 mov v0.16b,v4.16b
 mov v1.16b,v6.16b
.else
 ushr v0.16b,v4.16b,#(2*\p-2)
 ushr v1.16b,v6.16b,#(2*\p-2)
.endif
 and v0.16b,v0.16b,v30.16b
 and v1.16b,v1.16b,v30.16b
 add v\a\().16b,v\a\().16b,v0.16b
 add v\c\().16b,v\c\().16b,v1.16b
.endif
.endm

.macro dual_kernel label,b,width
\label:
 ldr q24,Lk0
 movi v26.16b,#15
 add x6,x0,#(8*\b)
 ldur q31,[x6,#-16]
.if \b != 6
 ldr q25,Lk1
.endif
.if \b == 10
 ldr q28,Lleft
 ldr q29,Lright
.elseif \b == 6
 prfm pldl1keep,[x0,#112]
 ldr q28,Lshort
 ldr q29,Lprev
 movi v30.16b,#12
.else
 prfm pldl1keep,[x0,#192]
 movi v28.16b,#3
 movi v30.16b,#4
 movi v27.16b,#120
.endif
 mov w4,#2
1:
 dual_windows \b,\width
 dual_phase \b,16,20,0,4,6
 dual_phase \b,17,21,1,4,6
 dual_phase \b,18,22,2,5,7
 dual_phase \b,19,23,3,5,7
 adr x15,2f
 mov x8,x1
 mov x9,x2
#ifdef PACKED_MM
 // Use the previous pair's dead low register to avoid four moves.
 zip1 v7.4s,v16.4s,v17.4s
 zip2 v17.4s,v16.4s,v17.4s
 zip1 v16.4s,v18.4s,v19.4s
 zip2 v19.4s,v18.4s,v19.4s
 zip1 v18.4s,v20.4s,v21.4s
 zip2 v21.4s,v20.4s,v21.4s
 zip1 v20.4s,v22.4s,v23.4s
 zip2 v23.4s,v22.4s,v23.4s
#endif
 br x14
2:
 add x2,x2,#32
 subs w4,w4,#1
 b.ne 1b
 ret
.endm
