// SPDX-License-Identifier: MIT
// x0 weights, x1 activations, x2 output, x3 T, w4 codec, x5 K,
// x6 Strip, x7 scratch (count*T rows of 16 i32). Private tile routines
// preserve x3, x5 and x16-x17. Resolve the codec just once per strip.
.globl STRIP
STRIP:
 stp x29,x30,[sp,#-96]!
 mov x29,sp
 stp x19,x20,[sp,#16]
 stp x21,x22,[sp,#32]
 stp x23,x24,[sp,#48]
 stp x25,x26,[sp,#64]
 stp x27,x28,[sp,#80]
#ifdef PACKED_MM
 sub sp,sp,#256
#endif
 mov x19,x0
 mov x20,x1
 mov x21,x2
 mov x22,x6
 mov x23,x7
 lsr x24,x5,#7
 adr x27,Ldispatch
 add x27,x27,w4,uxtw #2
Lblock:
 ldr x26,[x22]
 mul x26,x26,x3
 mov x16,x23
 movi v0.16b,#0
1:
 stp q0,q0,[x16],32
 stp q0,q0,[x16],32
 subs x26,x26,#1
 b.ne 1b
 mov x25,#0
Lphase:
 mov x16,x23
 mov x28,x19
 ldp x26,x17,[x22]
 add x1,x20,x25
#ifdef PACKED_MM
 pack_tokens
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

 // Apply the exact integer centre correction before FP32 conversion.
 ldr x26,[x22]
 ldr x17,[x22,#24]
 ldp w6,w7,[x22,#32]
 dup v1.4s,w6
 scvtf s7,w6
 mov x16,x23
 mov x28,x21
Lcolumn:
 mov x8,x20
 mov x9,x28
 mov x10,x3
#ifdef PACKED_MM
 // Consume [a0,b0,a1,b1] and [a2,b2,a3,b3] directly. Each
 // activation has its own correction and scale. Avoid scratch writeback.
 cmp x10,#2
 b.lo Ltoken
Ltwo:
 ldr s0,[x8,#128]
 ldr s16,[x8,#264]
 ldr w11,[x8,#132]
 ldr w12,[x8,#268]
 add x13,x9,x17
 fdiv s0,s0,s7
 fdiv s16,s16,s7
 mul w11,w11,w7
 mul w12,w12,w7
 dup v2.4s,w11
 dup v17.4s,w12
 .irp off,0,16,32,48
 ldr q3,[x16,#\off]
 ldr q4,[x16,#(64+\off)]
 ldr q18,[x9,#\off]
 ldr q19,[x13,#\off]
 uzp1 v5.4s,v3.4s,v4.4s
 uzp2 v6.4s,v3.4s,v4.4s
 mul v5.4s,v5.4s,v1.4s
 mul v6.4s,v6.4s,v1.4s
 add v5.4s,v5.4s,v2.4s
 add v6.4s,v6.4s,v17.4s
 scvtf v5.4s,v5.4s
 scvtf v6.4s,v6.4s
 fmul v5.4s,v5.4s,v0.s[0]
 fmul v6.4s,v6.4s,v16.s[0]
 fadd v18.4s,v18.4s,v5.4s
 fadd v19.4s,v19.4s,v6.4s
 str q18,[x9,#\off]
 str q19,[x13,#\off]
 .endr
 add x16,x16,#128
 add x8,x8,#272
 add x9,x13,x17
 sub x10,x10,#2
 cmp x10,#2
 b.hs Ltwo
 cbz x10,Lnext_column
#endif
Ltoken:
 ldr s0,[x8,#128]
 ldr w11,[x8,#132]
 fdiv s0,s0,s7
 mul w11,w11,w7
 dup v2.4s,w11
 .irp off,0,16,32,48
 ldr q3,[x16],16
 ldr q4,[x9,#\off]
 mul v3.4s,v3.4s,v1.4s
 add v3.4s,v3.4s,v2.4s
 scvtf v3.4s,v3.4s
 fmul v3.4s,v3.4s,v0.s[0]
 fadd v4.4s,v4.4s,v3.4s
 str q4,[x9,#\off]
 .endr
 add x8,x8,#136
 add x9,x9,x17
 subs x10,x10,#1
 b.ne Ltoken
Lnext_column:
 add x28,x28,#64
 subs x26,x26,#1
 b.ne Lcolumn
 mov x20,x8
 subs x24,x24,#1
 b.ne Lblock
#ifdef PACKED_MM
 add sp,sp,#256
#endif
 ldp x19,x20,[sp,#16]
 ldp x21,x22,[sp,#32]
 ldp x23,x24,[sp,#48]
 ldp x25,x26,[sp,#64]
 ldp x27,x28,[sp,#80]
 ldp x29,x30,[sp],96
 ret
