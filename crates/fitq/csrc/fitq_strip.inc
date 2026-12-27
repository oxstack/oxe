// SPDX-License-Identifier: MIT
// x0 weights, x1 activations, x2 output, x3 T, w4 codec, x5 K,
// x6 Strip, x7 scratch [K/128, count, T, 16] i32, followed by one
// (scale/denom, sum*correction) pair per activation. Private tile routines
// preserve x3, x5 and x16-x17. Resolve the codec just once per strip.
.globl STRIP
STRIP:
 stp x29,x30,[sp,#-160]!
 mov x29,sp
 stp x19,x20,[sp,#16]
 stp x21,x22,[sp,#32]
 stp x23,x24,[sp,#48]
 stp x25,x26,[sp,#64]
 stp x27,x28,[sp,#80]
 stp d8,d9,[sp,#-64]!
 stp d10,d11,[sp,#16]
 stp d12,d13,[sp,#32]
 stp d14,d15,[sp,#48]
 // The six input-major FQ codes can broadcast a phase to the entire
 // strip (and its optional up matrix) without staging activations.
 cmp w4,#8
 ccmp w4,#4,#4,ne
 cset x8,ls
 cmp x3,#8
 csel x8,x8,xzr,ls
 str x8,[x29,#144]
 ldr x9,[x6,#40]
 str x9,[x29,#136]
#ifdef PACKED_MM
 sub sp,sp,#2048
 ldr x9,[x6]
 cmp x9,#1
 ccmp x3,#8,#2,eq
 cset x12,ls
 bic x12,x12,x8
 str x12,[x29,#104]
 cbz x12,1f
 sub sp,sp,#2048
1:
#endif
 mov x19,x0
 mov x20,x1
 mov x21,x2
 mov x22,x6
 mov x23,x7
 ldr x24,[x22,#48]
 select_dot
 // All strip decoders emit two banks. Initialize partials in phase
 // zero instead of clearing and then rereading the entire panel.
 mov x12,x14
 adr x8,Linit_offsets
#ifdef PACKED_MM
 lsr x9,x3,#1
#else
 mov x9,x3
#endif
 ldrsw x14,[x8,x9,lsl #2]
 add x14,x8,x14
 ldr x8,[x29,#144]
 cbz x8,7f
 adr x8,Lhot_offsets
 add x8,x8,x3,lsl #3
 ldp w14,w12,[x8]
 add x14,x8,w14,sxtw
 add x12,x8,w12,sxtw
 b 8f
7:
#ifndef PACKED_MM
 cmp w4,#3
 b.ne 8f
 cmp x3,#4
 b.lo 8f
 adr x14,Lfq_init
 adr x12,Lfq_add
#endif
8:
 stp x14,x12,[x29,#112]
 adr x27,Ldispatch
 ldrsw x8,[x27,w4,uxtw #2]
 add x27,x27,x8
 // Initialize the decoder constants once. The dot and correction loops
 // preserve these registers across all phases and K blocks.
 blr x27
 mov x27,x7
 // Denominators 2 and 256 have exact binary reciprocals.
 ldr w8,[x22,#32]
 scvtf s7,w8
 fmov s0,#1.0
 fdiv s7,s0,s7
 // Form the correction exactly once per activation. The integer
 // numerator must be complete before SCVTF, with FMUL then FADD.
 ldr w7,[x22,#36]
 mul x9,x24,x3
 ldr x10,[x22]
 mul x10,x10,x9
 add x11,x23,x10,lsl #6
 str x23,[x29,#96]
 str x11,[x29,#128]
 mov x8,x20
1:
 ldp w10,w12,[x8,#128]
 fmov s0,w10
 mul w12,w12,w7
 fmul s0,s0,s7
 fmov w10,s0
 stp w10,w12,[x11],8
 add x8,x8,#136
 subs x9,x9,#1
 b.ne 1b
 adr x11,Lhot_tile
 adr x8,Lfq35
 cmp x27,x8
 adr x8,Lfast35_table
 b.eq 2f
 adr x8,Lfq4
 cmp x27,x8
 adr x8,Lfast4_table
 b.eq 2f
 adr x8,Lfq6
 cmp x27,x8
 b.ne 3f
 adr x8,Lfast6_table
2:
 cmp x3,#8
 b.hi 3f
 ldrsw x11,[x8,x3,lsl #2]
 add x11,x8,x11
3:
Lblock:
 ldp x14,x12,[x29,#112]
 ldr x8,[x29,#144]
 cbnz x8,Lhot_block
#ifdef PACKED_MM
 ldr x13,[x29,#104]
 // Phase-major scratch, 16 tokens maximum. Walk each pair once.
 mov x8,x20
 add x9,sp,#1024
 lsr x10,x3,#1
 cbz x10,3f
2:
 add x11,x8,#136
 .irp phase,0,2,4,6
 ldp q0,q2,[x8,#(16*\phase)]
 ldp q1,q3,[x11,#(16*\phase)]
 zip1 v4.2d,v0.2d,v1.2d
 zip2 v5.2d,v0.2d,v1.2d
 zip1 v6.2d,v2.2d,v3.2d
 zip2 v7.2d,v2.2d,v3.2d
 stp q4,q5,[x9,#(256*\phase-1024)]
 stp q6,q7,[x9,#(256*\phase-768)]
 .endr
 add x8,x8,#272
 add x9,x9,#32
 subs x10,x10,#1
 b.ne 2b
3:
 tbz x3,#0,4f
 sub x9,x9,#1024
 cbz x13,5f
 .irp phase,0,1,2,3,4,5,6,7
 ldr q0,[x8,#(16*\phase)]
 zip1 v1.2d,v0.2d,v0.2d
 zip2 v2.2d,v0.2d,v0.2d
 str q1,[x9,#(256*\phase)]
 str q2,[x9,#(256*\phase+16)]
 .endr
 b 4f
5:
 .irp phase,0,1,2,3,4,5,6,7
 ldr q0,[x8,#(16*\phase)]
 str q0,[x9,#(256*\phase)]
 .endr
4:
 cbnz x13,Lregister_tiles
#endif
 // Plain8 is row-major. Consume all 128 bytes of each row before
 // moving across columns to avoid revisiting strided cache lines.
 adr x8,Lplain
 cmp x27,x8
 b.eq Lplain_block
 mov x25,#0
Lphase:
 mov x16,x23
 mov x28,x19
 ldp x26,x17,[x22]
#ifdef PACKED_MM
 add x1,sp,x25,lsl #4
#else
 add x1,x20,x25
#endif
Ltile:
#ifdef __linux__
 prfm pldl1strm,[x28,#1152]
 prfm pldl1strm,[x28,#1408]
#endif
 mov x0,x28
 mov x2,x16
 blr x27
 add x28,x28,x17
 add x16,x16,x3,lsl #6
 subs x26,x26,#1
 b.ne Ltile
 mov x14,x12
 ldr x8,[x22,#16]
 add x19,x19,x8
 add x25,x25,#16
 cmp x25,#128
 b.ne Lphase
 b Lcorrect
Lplain_block:
 cmp x3,#3
 b.ls Lplain_short
 mov x16,x23
 mov x28,x19
 ldp x26,x17,[x22]
Lplain_tile:
 ldr x14,[x29,#112]
 mov x25,#0
Lplain_phase:
 add x0,x28,x25
 mov x2,x16
#ifdef PACKED_MM
 add x1,sp,x25,lsl #4
#else
 add x1,x20,x25
#endif
 bl Lplain
 mov x14,x12
 add x25,x25,#16
 cmp x25,#128
 b.ne Lplain_phase
 add x28,x28,x17
 add x16,x16,x3,lsl #6
 subs x26,x26,#1
 b.ne Lplain_tile
 add x19,x19,#128
 b Lcorrect
// x13 is the optional second matrix cursor. x16 walks a single
// contiguous panel, so the reduction sees [gate | up] for each row.
Lhot_block:
 mov x25,#0
Lhot_phase:
 add x1,x20,x25
 adr x8,Lload_offsets
 ldrsw x9,[x8,x3,lsl #2]
 add x8,x8,x9
 br x8
Lloaded:
 mov x16,x23
 mov x28,x19
 ldr x13,[x29,#136]
 ldp x26,x17,[x22]
 cbz x13,Lhot_start
 lsr x26,x26,#1
Lhot_start:
 cbz x25,Lhot_tile
 br x11
.p2align 5
Lhot_tile:
#ifdef __linux__
 prfm pldl1strm,[x28,#512]
 prfm pldl1strm,[x28,#576]
#endif
 mov x0,x28
 mov x2,x16
 blr x27
 add x28,x28,x17
 add x16,x16,x3,lsl #6
 subs x26,x26,#1
 b.ne Lhot_tile
Lhot_next:
 cbz x13,1f
 mov x28,x13
 mov x13,#0
 ldr x26,[x22]
 lsr x26,x26,#1
 ldr x8,[x22,#16]
 add x8,x28,x8
 str x8,[x29,#136]
 b Lhot_start
1:
 mov x14,x12
 ldr x8,[x22,#16]
 add x19,x19,x8
 add x25,x25,#16
 cmp x25,#128
 b.ne Lhot_phase
Lcorrect:
 ldr x17,[x22]
 mul x17,x17,x3
 lsl x17,x17,#6
 add x23,x23,x17
 mov x8,#136
 madd x20,x8,x3,x20
 subs x24,x24,#1
 b.ne Lblock

 // Change traversal at the integer/FP32 boundary. For one tile hold
 // four (SDOT) or eight (paired SMMLA) vectors through every K block.
 // Resume the ordered FP32 sum only when K spans multiple panels.
 ldr x14,[x22,#56]
 ldr x23,[x29,#96]
 ldr x20,[x29,#128]
 ldr w6,[x22,#32]
 dup v1.4s,w6
 ldr x12,[x22,#24]
 lsl x13,x3,#3
 mov x10,x3
Lrows:
 ldr x26,[x22]
 mov x15,x23
 mov x9,x21
#ifdef PACKED_MM
 cmp x10,#2
 b.lo Lcolumn
 add x11,x9,x12
Lpair_column:
 mov x8,x20
 mov x16,x15
 ldr x24,[x22,#48]
 cbz x14,2f
 ldp q8,q9,[x9]
 ldp q10,q11,[x9,#32]
 ldp q12,q13,[x11]
 ldp q14,q15,[x11,#32]
 b 1f
2:
 .irp r,8,9,10,11,12,13,14,15
 movi v\r\().4s,#0
 .endr
1:
 ldp s0,s2,[x8]
 ldp s3,s4,[x8,#8]
 dup v2.4s,v2.s[0]
 dup v4.4s,v4.s[0]
.macro reduce_pair off,even,odd
 ldr q5,[x16,#\off]
 ldr q6,[x16,#(64+\off)]
 uzp1 v7.4s,v5.4s,v6.4s
 uzp2 v6.4s,v5.4s,v6.4s
 mul v7.4s,v7.4s,v1.4s
 mul v6.4s,v6.4s,v1.4s
 add v7.4s,v7.4s,v2.4s
 add v6.4s,v6.4s,v4.4s
 scvtf v7.4s,v7.4s
 scvtf v6.4s,v6.4s
 fmul v7.4s,v7.4s,v0.s[0]
 fmul v6.4s,v6.4s,v3.s[0]
 fadd v\even\().4s,v\even\().4s,v7.4s
 fadd v\odd\().4s,v\odd\().4s,v6.4s
.endm
 reduce_pair 0,8,12
 reduce_pair 16,9,13
 reduce_pair 32,10,14
 reduce_pair 48,11,15
 add x16,x16,x17
 add x8,x8,x13
 subs x24,x24,#1
 b.ne 1b
 stp q8,q9,[x9],32
 stp q10,q11,[x9],32
 stp q12,q13,[x11],32
 stp q14,q15,[x11],32
 add x15,x15,x3,lsl #6
 subs x26,x26,#1
 b.ne Lpair_column
 add x20,x20,#16
 add x23,x23,#128
 add x21,x21,x12,lsl #1
 subs x10,x10,#2
 b.ne Lrows
 b Lreturn_strip
#endif
Lcolumn:
 mov x8,x20
 mov x16,x15
 ldr x24,[x22,#48]
 cbz x14,2f
 ldp q8,q9,[x9]
 ldp q10,q11,[x9,#32]
 b 1f
2:
 .irp r,8,9,10,11
 movi v\r\().4s,#0
 .endr
1:
 ldp s0,s2,[x8]
 ldp q16,q17,[x16]
 ldp q18,q19,[x16,#32]
 dup v2.4s,v2.s[0]
.macro reduce_one r,acc
 mul v\r\().4s,v\r\().4s,v1.4s
 add v\r\().4s,v\r\().4s,v2.4s
 scvtf v\r\().4s,v\r\().4s
 fmul v\r\().4s,v\r\().4s,v0.s[0]
 fadd v\acc\().4s,v\acc\().4s,v\r\().4s
.endm
 reduce_one 16,8
 reduce_one 17,9
 reduce_one 18,10
 reduce_one 19,11
 add x16,x16,x17
 add x8,x8,x13
 subs x24,x24,#1
 b.ne 1b
 stp q8,q9,[x9],32
 stp q10,q11,[x9],32
 add x15,x15,x3,lsl #6
 subs x26,x26,#1
 b.ne Lcolumn
 add x20,x20,#8
 add x23,x23,#64
 add x21,x21,x12
 subs x10,x10,#1
 b.ne Lrows
Lreturn_strip:
 sub sp,x29,#64
 ldp d10,d11,[sp,#16]
 ldp d12,d13,[sp,#32]
 ldp d14,d15,[sp,#48]
 ldp d8,d9,[sp],#64
 ldp x19,x20,[sp,#16]
 ldp x21,x22,[sp,#32]
 ldp x23,x24,[sp,#48]
 ldp x25,x26,[sp,#64]
 ldp x27,x28,[sp,#80]
 ldp x29,x30,[sp],160
 ret

// Short Plain8 strips can consume four consecutive rows directly,
// avoiding the full 16-column transpose and all partial sum reloads.
.p2align 5
Lplain_short:
 mov x16,x23
 mov x28,x19
 ldr x26,[x22]
Lshort_tile:
 add x11,x20,#136
 cmp x3,#1
 csel x11,x20,x11,eq
 add x13,x11,#136
 cmp x3,#3
 csel x13,x11,x13,lo
 mov x0,x28
 mov x9,x16
 mov x10,#4
.macro short_group extra
Lshort_group\extra:
 add x1,x0,x5
 add x2,x1,x5
 add x4,x2,x5
 movi v16.4s,#0
 movi v17.4s,#0
.if \extra
 movi v18.4s,#0
 movi v19.4s,#0
#ifndef PACKED_MM
 movi v20.4s,#0
 movi v21.4s,#0
 movi v22.4s,#0
 movi v23.4s,#0
 movi v24.4s,#0
 movi v25.4s,#0
 movi v26.4s,#0
 movi v28.4s,#0
#endif
.else
#ifndef PACKED_MM
 movi v18.4s,#0
 movi v19.4s,#0
#endif
.endif
 .irp off,0,16,32,48,64,80,96,112
 ldr q0,[x0,#\off]
 ldr q1,[x1,#\off]
 ldr q2,[x2,#\off]
 ldr q3,[x4,#\off]
 ldr q4,[x20,#\off]
 eor v0.16b,v0.16b,v27.16b
 eor v1.16b,v1.16b,v27.16b
 eor v2.16b,v2.16b,v27.16b
 eor v3.16b,v3.16b,v27.16b
#ifdef PACKED_MM
 ldr q5,[x11,#\off]
 zip1 v6.2d,v4.2d,v5.2d
 zip2 v7.2d,v4.2d,v5.2d
 trn1 v4.2d,v0.2d,v1.2d
 trn2 v5.2d,v0.2d,v1.2d
 trn1 v0.2d,v2.2d,v3.2d
 trn2 v1.2d,v2.2d,v3.2d
 smmla v16.4s,v4.16b,v6.16b
 smmla v17.4s,v0.16b,v6.16b
 smmla v16.4s,v5.16b,v7.16b
 smmla v17.4s,v1.16b,v7.16b
.if \extra
 ldr q2,[x13,#\off]
 zip1 v6.2d,v2.2d,v2.2d
 zip2 v7.2d,v2.2d,v2.2d
 smmla v18.4s,v4.16b,v6.16b
 smmla v19.4s,v0.16b,v6.16b
 smmla v18.4s,v5.16b,v7.16b
 smmla v19.4s,v1.16b,v7.16b
.endif
#else
 sdot v16.4s,v0.16b,v4.16b
 sdot v17.4s,v1.16b,v4.16b
 sdot v18.4s,v2.16b,v4.16b
 sdot v19.4s,v3.16b,v4.16b
.if \extra
 ldr q5,[x11,#\off]
 ldr q6,[x13,#\off]
 sdot v20.4s,v0.16b,v5.16b
 sdot v21.4s,v1.16b,v5.16b
 sdot v22.4s,v2.16b,v5.16b
 sdot v23.4s,v3.16b,v5.16b
 sdot v24.4s,v0.16b,v6.16b
 sdot v25.4s,v1.16b,v6.16b
 sdot v26.4s,v2.16b,v6.16b
 sdot v28.4s,v3.16b,v6.16b
.endif
#endif
 .endr
#ifdef PACKED_MM
 cmp x3,#1
 b.eq 1f
 str q17,[x9,#64]
.if \extra
 uzp1 v18.4s,v18.4s,v19.4s
 str q18,[x9,#128]
.endif
 b 2f
1:
 uzp1 v16.4s,v16.4s,v17.4s
2:
#else
 addp v0.4s,v16.4s,v17.4s
 addp v1.4s,v18.4s,v19.4s
 addp v16.4s,v0.4s,v1.4s
.if \extra
 addp v0.4s,v20.4s,v21.4s
 addp v1.4s,v22.4s,v23.4s
 addp v20.4s,v0.4s,v1.4s
 str q20,[x9,#64]
 cmp x3,#3
 b.ne 1f
 addp v0.4s,v24.4s,v25.4s
 addp v1.4s,v26.4s,v28.4s
 addp v24.4s,v0.4s,v1.4s
 str q24,[x9,#128]
1:
.endif
#endif
 str q16,[x9],16
 add x0,x4,x5
 subs x10,x10,#1
 b.ne Lshort_group\extra
 b Lshort_end
.endm
#ifdef PACKED_MM
 cmp x3,#2
#else
 cmp x3,#1
#endif
 b.hi Lshort_group1
 short_group 0
 short_group 1
Lshort_end:
 add x16,x16,x3,lsl #6
 mov x28,x0
 subs x26,x26,#1
 b.ne Lshort_tile
 add x19,x19,#128
 b Lcorrect

// The selected load and dot routines agree on the live rows in v8..15.
// Both matrices use the same routines and the same registers per phase.
.p2align 3
Lload_offsets:
 .long 0
 .irp n,1,2,3,4,5,6,7,8
 .long Lload\n-Lload_offsets
 .endr
Lhot_offsets:
 .long 0,0
 .irp n,1,2,3,4,5,6,7,8
Lhot_row\n:
 .long Lhot_init\n-Lhot_row\n,Lhot_add\n-Lhot_row\n
 .endr
 .irp n,1,2,3,4,5,6,7,8
Lload\n:
 load_rows \n
 b Lloaded
.p2align 5
Lhot_init\n:
 hot_dot \n,1
 br x15
.p2align 5
Lhot_add\n:
 hot_dot \n,0
 br x15
 .endr

// After initialization the three wide FQ decoders have no per-bank
// calls. Keep the activation registers and both weight banks live.
.macro inline_loop label,n,b,width,q,f
.p2align 5
\label\()_\n:
#ifdef __linux__
 prfm pldl1strm,[x28,#512]
 prfm pldl1strm,[x28,#576]
#endif
 mov x0,x28
 add x6,x0,#(8*\b)
 .if \b == 8
 ldur q0,[x6,#-16]
 .else
 ldur q31,[x6,#-16]
 .endif
 .irp off,0,32
 .if \b == 8 && \off == 32
 ldur q0,[x0,#-16]
 .endif
 dual_decode \b,\width,\q,\f
 add x9,x16,#\off
 hot_dot \n,0
 .endr
 add x28,x28,x17
 add x16,x16,x3,lsl #6
 subs x26,x26,#1
 b.ne \label\()_\n
 b Lhot_next
.endm
.macro inline_table label,b,width,q,f
\label\()_table:
 .long Lhot_tile-\label\()_table
 .irp n,1,2,3,4,5,6,7,8
#ifdef PACKED_MM
 .if \n==4 || \n==6 || \n==8
#else
 .if \n==1 || \n==2 || \n==3 || \n==5
#endif
 .long \label\()_\n-\label\()_table
 .else
 .long Lhot_tile-\label\()_table
 .endif
 .endr
#ifdef PACKED_MM
 .irp n,4,6,8
#else
 .irp n,1,2,3,5
#endif
 inline_loop \label,\n,\b,\width,\q,\f
 .endr
.endm
inline_table Lfast35,6,24,2,2
inline_table Lfast4,8,32,3,2
inline_table Lfast6,8,32,4,4
