// SPDX-License-Identifier: MIT
// x0 weights, x1 activations, x2 output, x3 T, w4 codec, x5 K,
// x6 Strip, x7 scratch (count*T rows of 16 i32). Private tile routines
// preserve x3, x5 and x16-x17. Resolve the codec just once per strip.
.globl STRIP
STRIP:
 stp x29,x30,[sp,#-112]!
 mov x29,sp
 stp x19,x20,[sp,#16]
 stp x21,x22,[sp,#32]
 stp x23,x24,[sp,#48]
 stp x25,x26,[sp,#64]
 stp x27,x28,[sp,#80]
#ifdef PACKED_MM
 sub sp,sp,#2048
#endif
 mov x19,x0
 mov x20,x1
 mov x21,x2
 mov x22,x6
 mov x23,x7
 lsr x24,x5,#7
 select_dot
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
 ldr x26,[x22]
 mul x26,x26,x3
 mov x16,x23
 movi v0.16b,#0
 // Each scratch row is 64 bytes. Clear pairs without stepping
 // outside the final odd-sized strip.
 tbz x26,#0,1f
 stp q0,q0,[x16]
 stp q0,q0,[x16,#32]
 add x16,x16,#64
1:
 lsr x26,x26,#1
 cbz x26,3f
2:
 stp q0,q0,[x16]
 stp q0,q0,[x16,#32]
 stp q0,q0,[x16,#64]
 stp q0,q0,[x16,#96]
 add x16,x16,#128
 subs x26,x26,#1
 b.ne 2b
3:
#ifdef PACKED_MM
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
 .irp phase,0,1,2,3,4,5,6,7
 ldr q0,[x8,#(16*\phase)]
 str q0,[x9,#(256*\phase)]
 .endr
4:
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
 mov x0,x28
 mov x2,x16
 blr x27
 add x28,x28,x17
 add x16,x16,x3,lsl #6
 subs x26,x26,#1
 b.ne Ltile
 ldr x8,[x22,#16]
 add x19,x19,x8
 add x25,x25,#16
 cmp x25,#128
 b.ne Lphase
 b Lcorrect
Lplain_block:
 mov x16,x23
 mov x28,x19
 ldp x26,x17,[x22]
Lplain_tile:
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
 add sp,sp,#2048
#endif
 ldp x19,x20,[sp,#16]
 ldp x21,x22,[sp,#32]
 ldp x23,x24,[sp,#48]
 ldp x25,x26,[sp,#64]
 ldp x27,x28,[sp,#80]
 ldp x29,x30,[sp],112
 ret
