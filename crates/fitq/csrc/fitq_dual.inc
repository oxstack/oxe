// SPDX-License-Identifier: MIT
// Two banks of four rows: v16..19 and v20..23. The dot stage may
// overwrite v0..7 and both banks, but preserves constants and v31.
Lleft:  .long 8,16,24,32
Lright: .long -24,-16,-8,0
// Four little-endian 24-bit windows in three packed words. Each
// fourth byte maps outside the table, zeroing the high byte.
Lshort_bytes: .byte 1,2,3,255,6,7,0,255,11,4,5,255,8,9,10,255
// Each 8-bit step splices the previous word's low bytes with
// the current high bytes. Two-register TBL also handles lane zero.
Ltbl0: .byte 19,12,13,14,23,16,17,18,27,20,21,22,31,24,25,26
Ltbl1: .byte 18,19,12,13,22,23,16,17,26,27,20,21,30,31,24,25
Ltbl2: .byte 17,18,19,12,21,22,23,16,25,26,27,20,29,30,31,24
.macro dual_windows b,width,q,f
.if \b == 8 && (\f == 2 || \q == 4)
 ldp q1,q2,[x0],32
 tbl v16.16b,{v0.16b,v1.16b},v29.16b
 tbl v20.16b,{v1.16b,v2.16b},v29.16b
.if \f == 2
 tbl v17.16b,{v0.16b,v1.16b},v28.16b
 tbl v21.16b,{v1.16b,v2.16b},v28.16b
.else
 tbl v17.16b,{v0.16b,v1.16b},v30.16b
 tbl v21.16b,{v1.16b,v2.16b},v30.16b
.endif
 tbl v18.16b,{v0.16b,v1.16b},v31.16b
 tbl v22.16b,{v1.16b,v2.16b},v31.16b
 mov v19.16b,v1.16b
 mov v23.16b,v2.16b
.elseif \b == 12
 wide_windows 16,17,18,19
 wide_windows 20,21,22,23
 movi v7.4s,#17
.else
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
 // Two overlapping loads confined to these 24 bytes, including T1p5.
 ldr q0,[x0]
.if \f == 0
 ldur q1,[x0,#8]
 ext v1.16b,v1.16b,v1.16b,#4
.else
 // Fq3p5 has a fine plane after the last bank.
 ldur q1,[x0,#12]
.endif
 add x0,x0,#24
 tbl v19.16b,{v0.16b},v28.16b
 tbl v23.16b,{v1.16b},v28.16b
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
.endif
.endif
.if \f == 3
 // Three interleaved fine words per pair of lanes. The high bits
 // of each word together form the fourth six-bit field.
 ld3 {v0.4s,v1.4s,v2.4s},[x6],48
 zip1 v4.4s,v0.4s,v2.4s
 zip2 v6.4s,v0.4s,v2.4s
 ushr v0.16b,v0.16b,#6
 ushr v3.16b,v1.16b,#6
 sli v0.16b,v3.16b,#2
 ushr v2.16b,v2.16b,#6
 sli v0.16b,v2.16b,#4
 zip1 v5.4s,v1.4s,v0.4s
 zip2 v7.4s,v1.4s,v0.4s
.elseif \f == 1
 ldr q0,[x6],16
 ushr v1.16b,v0.16b,#4
 zip1 v4.4s,v0.4s,v1.4s
 zip2 v6.4s,v0.4s,v1.4s
.elseif \f == 2
 ldp q4,q6,[x6],32
.elseif \f == 4
 ld2 {v4.4s,v5.4s},[x6],32
 ld2 {v6.4s,v7.4s},[x6],32
.endif
.endm

.macro dual_phase b,q,f,a,c,p,fa,fc
 mul v0.4s,v\a\().4s,v24.s[\p]
 mul v1.4s,v\c\().4s,v24.s[\p]
.if \q == 0
 and v2.16b,v0.16b,v26.16b
 and v3.16b,v1.16b,v26.16b
.if \b == 12
 mla v0.4s,v2.4s,v7.4s
 mla v1.4s,v3.4s,v7.4s
.else
 mla v0.4s,v2.4s,v25.4s
 mla v1.4s,v3.4s,v25.4s
.endif
 eor v\a\().16b,v0.16b,v27.16b
 eor v\c\().16b,v1.16b,v27.16b
.else
.if \q >= 3
 mul v2.4s,v\a\().4s,v25.s[\p]
 mul v3.4s,v\c\().4s,v25.s[\p]
.endif
 and v\a\().16b,v0.16b,v26.16b
 and v\c\().16b,v1.16b,v26.16b
 usra v\a\().16b,v0.16b,#4
 usra v\c\().16b,v1.16b,#4
.if \q >= 3
 and v0.16b,v2.16b,v26.16b
 and v1.16b,v3.16b,v26.16b
.if \q == 4
 usra v0.16b,v2.16b,#4
 usra v1.16b,v3.16b,#4
.endif
 add v\a\().16b,v\a\().16b,v0.16b
 add v\c\().16b,v\c\().16b,v1.16b
.endif
.if \f == 3
 shl v\a\().16b,v\a\().16b,#2
 shl v\c\().16b,v\c\().16b,#2
.if (\p & 1)
 ushr v0.16b,v\fa\().16b,#3
 ushr v1.16b,v\fc\().16b,#3
 and v0.16b,v0.16b,v29.16b
 and v1.16b,v1.16b,v29.16b
.else
 and v0.16b,v\fa\().16b,v29.16b
 and v1.16b,v\fc\().16b,v29.16b
.endif
 mla v\a\().16b,v0.16b,v29.16b
 mla v\c\().16b,v1.16b,v29.16b
 sub v\a\().16b,v\a\().16b,v27.16b
 sub v\c\().16b,v\c\().16b,v27.16b
.elseif \f == 4
.if \b == 6
 // Both Fq5p5 and T6 subtract 128. Fq5p5 needs the shift
 // registers for its 24-bit windows, so form 3*q directly.
 shl v0.16b,v\a\().16b,#1
 shl v1.16b,v\c\().16b,#1
 add v\a\().16b,v\a\().16b,v0.16b
 add v\c\().16b,v\c\().16b,v1.16b
.elseif \q != 4
 mul v\a\().16b,v\a\().16b,v28.16b
 mul v\c\().16b,v\c\().16b,v28.16b
.endif
.if (\p & 1) == 0
 and v0.16b,v\fa\().16b,v26.16b
 and v1.16b,v\fc\().16b,v26.16b
.else
 ushr v0.16b,v\fa\().16b,#4
 ushr v1.16b,v\fc\().16b,#4
.endif
.if \q == 4
 shl v0.16b,v0.16b,#2
 shl v1.16b,v1.16b,#2
 mla v0.16b,v\a\().16b,v28.16b
 mla v1.16b,v\c\().16b,v28.16b
 sub v\a\().16b,v0.16b,v27.16b
 sub v\c\().16b,v1.16b,v27.16b
.else
 mla v\a\().16b,v0.16b,v30.16b
 mla v\c\().16b,v1.16b,v30.16b
 sub v\a\().16b,v\a\().16b,v27.16b
 sub v\c\().16b,v\c\().16b,v27.16b
.endif
.elseif \f == 2
.if \p == 3
 // Fold the last fine shift into the byte addition.
 and v0.16b,v4.16b,v27.16b
 and v1.16b,v6.16b,v27.16b
 usra v\a\().16b,v0.16b,#4
 usra v\c\().16b,v1.16b,#4
.else
.if \p == 1
 and v0.16b,v4.16b,v30.16b
 and v1.16b,v6.16b,v30.16b
.else
.if \p == 0
 shl v0.16b,v4.16b,#2
 shl v1.16b,v6.16b,#2
.else
 ushr v0.16b,v4.16b,#(2*\p-2)
 ushr v1.16b,v6.16b,#(2*\p-2)
.endif
 and v0.16b,v0.16b,v30.16b
 and v1.16b,v1.16b,v30.16b
.endif
 add v\a\().16b,v\a\().16b,v0.16b
 add v\c\().16b,v\c\().16b,v1.16b
.endif
.elseif \f == 1
.if \p == 3
 and v0.16b,v4.16b,v30.16b
 and v1.16b,v6.16b,v30.16b
.else
 shl v0.16b,v4.16b,#(3-\p)
 shl v1.16b,v6.16b,#(3-\p)
 and v0.16b,v0.16b,v30.16b
 and v1.16b,v1.16b,v30.16b
.endif
 add v\a\().16b,v\a\().16b,v0.16b
 add v\c\().16b,v\c\().16b,v1.16b
.endif
.endif
.endm

.macro dual_decode b,width,q,f
 dual_windows \b,\width,\q,\f
 dual_phase \b,\q,\f,16,20,0,4,6
 dual_phase \b,\q,\f,17,21,1,4,6
 dual_phase \b,\q,\f,18,22,2,5,7
 dual_phase \b,\q,\f,19,23,3,5,7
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
.endm

.macro dual_kernel label,b,width,q,f,copies=1
\label\()_init:
.if \q == 0
 ldr q24,Lsyav
 movi v25.4s,#17
 movi v26.16b,#135
 movi v27.16b,#128
.else
 ldr q24,Lk0
 ldr q25,Lk1
 movi v26.16b,#15
.endif
.if \b == 12
 ldr q25,Lwide_left
 ldr q28,Lfirst_left
 ldr q29,Lfirst_right
 ldr q30,Lwide_right
.elseif \f == 3
 movi v29.16b,#7
 movi v27.16b,#128
.elseif \b == 10
 ldr q28,Lleft
 ldr q29,Lright
.elseif \b == 6
 ldr q28,Lshort_bytes
.elseif \b == 8 && (\f == 2 || \q == 4)
 ldr q29,Ltbl0
 ldr q31,Ltbl2
.if \f == 2
 ldr q28,Ltbl1
.endif
.endif
.if \f == 4
.if \q == 4
 movi v28.16b,#3
 ldr q30,Ltbl1
 movi v27.16b,#120
.elseif \b == 6
 movi v30.16b,#4
 movi v27.16b,#128
.else
 movi v28.16b,#4
 movi v30.16b,#3
 movi v27.16b,#128
.endif
.elseif \f == 2
 movi v30.16b,#12
 movi v27.16b,#192
.elseif \f == 1
 movi v30.16b,#8
.endif
 adr x7,\label
 ret
\label:
.if \b == 6 && \f == 2
 prfm pldl1keep,[x0,#112]
.endif
 add x6,x0,#(8*\b)
.if \b == 12
 ldur d31,[x6,#-8]
.elseif \b == 8 && (\f == 2 || \q == 4)
 ldur q0,[x6,#-16]
.else
 ldur q31,[x6,#-16]
.endif
.if \copies == 1
 mov w4,#2
.endif
1:
 .rept \copies
 dual_decode \b,\width,\q,\f
 adr x15,2f
 mov x8,x1
 mov x9,x2
 br x14
2:
 add x2,x2,#32
.if \b == 8 && (\f == 2 || \q == 4)
 ldur q0,[x0,#-16]
.endif
 .endr
.if \copies == 1
 subs w4,w4,#1
 b.ne 1b
.endif
 ret
.endm
