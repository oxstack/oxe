// SPDX-License-Identifier: MIT
// x0 weights, x1 activations, x2 output, x3 T, w4 codec, x5 K,
// x6 Strip, x7 scratch (count*T rows of 16 i32). Private tile routines
// preserve x3, x5 and x16-x17. Resolve the codec just once per strip.
.globl STRIP
STRIP:
 stp x29,x30,[sp,#-128]!
 mov x29,sp
 stp x19,x20,[sp,#16]
 stp x21,x22,[sp,#32]
 stp x23,x24,[sp,#48]
 stp x25,x26,[sp,#64]
 stp x27,x28,[sp,#80]
#ifdef PACKED_MM
 sub sp,sp,#2048
 // A single tile has no adjacent columns to amortize the phase walk.
 // Reserve the extra decoded tile and callee saves only in this case.
 ldr x8,[x6]
 cmp x8,#1
 ccmp x3,#8,#2,eq
 cset x12,ls
 str x12,[x29,#104]
 b.hi 1f
 stp d8,d9,[sp,#-64]!
 stp d10,d11,[sp,#16]
 stp d12,d13,[sp,#32]
 stp d14,d15,[sp,#48]
 sub sp,sp,#2048
1:
#endif
 mov x19,x0
 mov x20,x1
 mov x21,x2
 mov x22,x6
 mov x23,x7
 lsr x24,x5,#7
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
#ifndef PACKED_MM
 // Fq3p5 ABI index 3. Other codecs retain their original frame.
 cmp w4,#3
 b.ne 8f
 cmp x3,#4
 b.lo 8f
 stp d8,d9,[sp,#-64]!
 stp d10,d11,[sp,#16]
 stp d12,d13,[sp,#32]
 stp d14,d15,[sp,#48]
 adr x14,Lfq_init
 adr x12,Lfq_add
8:
#endif
 stp x14,x12,[x29,#112]
 adr x27,Ldispatch
 ldrsw x8,[x27,w4,uxtw #2]
 add x27,x27,x8
 // Initialize v24..v30 once. The decoder, dot and correction loops
 // preserve these registers across all phases and K blocks.
 blr x27
 mov x27,x7
 // Denominators 2 and 256 have exact binary reciprocals.
 ldr w8,[x22,#32]
 scvtf s7,w8
 fmov s0,#1.0
 fdiv s7,s0,s7
 str s7,[x29,#96]
Lblock:
 ldp x14,x12,[x29,#112]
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
Lcorrect:

 // Apply the exact integer centre correction before FP32 conversion.
 ldr x17,[x22,#24]
 ldp w6,w7,[x22,#32]
 dup v1.4s,w6
 ldr s7,[x29,#96]
 mov x28,x21
 // Sweep adjacent columns before moving to the next token pair.
 // Each scale and integer correction is computed just once per K block.
 mov x8,x20
 mov x10,x3
 mov x15,x23
#ifdef PACKED_MM
 cmp x10,#2
 b.lo Lsingle_row
Ltwo:
 ldr s0,[x8,#128]
 ldr s16,[x8,#264]
 ldr w11,[x8,#132]
 ldr w12,[x8,#268]
 mov x9,x28
 add x13,x28,x17
 fmul s0,s0,s7
 fmul s16,s16,s7
 mul w11,w11,w7
 mul w12,w12,w7
 dup v2.4s,w11
 dup v17.4s,w12
 ldr x26,[x22]
 mov x16,x15
Lpair_column:
 .irp off,0,32
 ldp q3,q20,[x16,#\off]
 ldp q4,q21,[x16,#(64+\off)]
 ldp q18,q22,[x9,#\off]
 ldp q19,q23,[x13,#\off]
 uzp1 v5.4s,v3.4s,v4.4s
 uzp2 v6.4s,v3.4s,v4.4s
 uzp1 v3.4s,v20.4s,v21.4s
 uzp2 v4.4s,v20.4s,v21.4s
 mul v5.4s,v5.4s,v1.4s
 mul v6.4s,v6.4s,v1.4s
 mul v3.4s,v3.4s,v1.4s
 mul v4.4s,v4.4s,v1.4s
 add v5.4s,v5.4s,v2.4s
 add v6.4s,v6.4s,v17.4s
 add v3.4s,v3.4s,v2.4s
 add v4.4s,v4.4s,v17.4s
 scvtf v5.4s,v5.4s
 scvtf v6.4s,v6.4s
 scvtf v3.4s,v3.4s
 scvtf v4.4s,v4.4s
 fmul v5.4s,v5.4s,v0.s[0]
 fmul v6.4s,v6.4s,v16.s[0]
 fmul v3.4s,v3.4s,v0.s[0]
 fmul v4.4s,v4.4s,v16.s[0]
 fadd v18.4s,v18.4s,v5.4s
 fadd v19.4s,v19.4s,v6.4s
 fadd v22.4s,v22.4s,v3.4s
 fadd v23.4s,v23.4s,v4.4s
 stp q18,q22,[x9,#\off]
 stp q19,q23,[x13,#\off]
 .endr
 add x16,x16,x3,lsl #6
 add x9,x9,#64
 add x13,x13,#64
 subs x26,x26,#1
 b.ne Lpair_column
 add x15,x15,#128
 add x8,x8,#272
 add x28,x28,x17,lsl #1
 sub x10,x10,#2
 cmp x10,#2
 b.hs Ltwo
 cbz x10,Lnext_block
#endif
Lsingle_row:
 mov x9,x28
 ldr x26,[x22]
 mov x16,x15
 ldr s0,[x8,#128]
 ldr w11,[x8,#132]
 fmul s0,s0,s7
 mul w11,w11,w7
 dup v2.4s,w11
Lcolumn:
 .irp off,0,32
 ldp q3,q5,[x16,#\off]
 ldp q4,q6,[x9,#\off]
 mul v3.4s,v3.4s,v1.4s
 mul v5.4s,v5.4s,v1.4s
 add v3.4s,v3.4s,v2.4s
 add v5.4s,v5.4s,v2.4s
 scvtf v3.4s,v3.4s
 scvtf v5.4s,v5.4s
 fmul v3.4s,v3.4s,v0.s[0]
 fmul v5.4s,v5.4s,v0.s[0]
 fadd v4.4s,v4.4s,v3.4s
 fadd v6.4s,v6.4s,v5.4s
 stp q4,q6,[x9,#\off]
 .endr
 add x16,x16,x3,lsl #6
 add x9,x9,#64
 subs x26,x26,#1
 b.ne Lcolumn
 add x8,x8,#136
 add x15,x15,#64
 add x28,x28,x17
 subs x10,x10,#1
 b.ne Lsingle_row
Lnext_block:
 mov x20,x8
 subs x24,x24,#1
 b.ne Lblock
#ifdef PACKED_MM
 ldr x12,[x29,#104]
 cbz x12,1f
 add sp,sp,#2048
 ldp d10,d11,[sp,#16]
 ldp d12,d13,[sp,#32]
 ldp d14,d15,[sp,#48]
 ldp d8,d9,[sp],#64
1:
 add sp,sp,#2048
#else
 cmp sp,x29
 b.eq 8f
 ldp d10,d11,[sp,#16]
 ldp d12,d13,[sp,#32]
 ldp d14,d15,[sp,#48]
 ldp d8,d9,[sp],#64
8:
#endif
 ldp x19,x20,[sp,#16]
 ldp x21,x22,[sp,#32]
 ldp x23,x24,[sp,#48]
 ldp x25,x26,[sp,#64]
 ldp x27,x28,[sp,#80]
 ldp x29,x30,[sp],128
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
