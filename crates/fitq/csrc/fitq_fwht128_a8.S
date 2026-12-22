// SPDX-License-Identifier: MIT
// x0 input, x1 LSB-first signs (null = identity), x2 Activation128.
// Inverse entry: x0 in-place output, x1 signs. Scratch bounded to 512 B.
#ifdef __APPLE__
#define A8 _fitq_a8
#define INV _fitq_inverse
#else
#define A8 fitq_a8
#define INV fitq_inverse
#endif
.text
.p2align 4
.globl INV
INV:
 cbz x1,Ldone
 mov x2,x0
 mov w3,#1
 b Ltransform
.globl A8
A8:
 mov w3,#0
Ltransform:
 sub sp,sp,#512
 mov x4,sp
 adr x5,Lshifts
 ldr q16,[x5]
 mov x6,#32
 mov w7,#0
Lload:
 ldr q0,[x0],16
 cbnz w3,Lfirst
 cbz x1,Lstore
 lsr x8,x7,#1
 ldrb w8,[x1,x8]
 tbz w7,#0,Lsign
 lsr w8,w8,#4
Lsign:
 dup v1.4s,w8
 ushl v1.4s,v1.4s,v16.4s
 ushr v1.4s,v1.4s,#31
 shl v1.4s,v1.4s,#31
 eor v0.16b,v0.16b,v1.16b
Lfirst:
 // First two stages within one register.
 uzp1 v1.4s,v0.4s,v0.4s
 uzp2 v2.4s,v0.4s,v0.4s
 fadd v3.4s,v1.4s,v2.4s
 fsub v4.4s,v1.4s,v2.4s
 zip1 v0.4s,v3.4s,v4.4s
 ext v1.16b,v0.16b,v0.16b,#8
 fadd v2.4s,v0.4s,v1.4s
 fsub v3.4s,v0.4s,v1.4s
 zip1 v0.2d,v2.2d,v3.2d
Lstore:
 str q0,[x4],16
 add w7,w7,#1
 subs x6,x6,#1
 b.ne Lload
 cbz x1,Lquant
 mov x5,#16
Lstage:
 mov x4,sp
 add x6,sp,#512
Lgroup:
 add x7,x4,x5
 mov x8,x7
Lbutterfly:
 ldr q0,[x4]
 ldr q1,[x7]
 fadd v2.4s,v0.4s,v1.4s
 fsub v3.4s,v0.4s,v1.4s
 str q2,[x4],16
 str q3,[x7],16
 cmp x4,x8
 b.ne Lbutterfly
 mov x4,x7
 cmp x4,x6
 b.ne Lgroup
 lsl x5,x5,#1
 cmp x5,#512
 b.ne Lstage
 ldr s17,Lnorm
 mov x4,sp
 mov x7,#0
Lnormalize:
 ldr q0,[x4]
 fmul v0.4s,v0.4s,v17.s[0]
 cbz w3,Lscaled
 lsr x8,x7,#1
 ldrb w8,[x1,x8]
 tbz w7,#0,Lflip
 lsr w8,w8,#4
Lflip:
 dup v1.4s,w8
 ushl v1.4s,v1.4s,v16.4s
 ushr v1.4s,v1.4s,#31
 shl v1.4s,v1.4s,#31
 eor v0.16b,v0.16b,v1.16b
 str q0,[x2],16
Lscaled:
 str q0,[x4],16
 add x7,x7,#1
 cmp x7,#32
 b.ne Lnormalize
 cbnz w3,Lreturn
Lquant:
 mov x4,sp
 mov x6,#32
 movi v0.4s,#0
1:
 ldr q1,[x4],16
 fabs v1.4s,v1.4s
 fmax v0.4s,v0.4s,v1.4s
 subs x6,x6,#1
 b.ne 1b
 fmaxv s0,v0.4s
 ldr s1,Lfloor
 fmax s0,s0,s1
 mov w8,#127
 scvtf s1,w8
 fdiv s2,s0,s1
 fdiv s3,s1,s0
 str s2,[x2,#128]
 mov x4,sp
 mov x6,#8
 movi v16.4s,#0
2:
 ldp q4,q5,[x4],32
 ldp q6,q7,[x4],32
 fmul v4.4s,v4.4s,v3.s[0]
 fmul v5.4s,v5.4s,v3.s[0]
 fmul v6.4s,v6.4s,v3.s[0]
 fmul v7.4s,v7.4s,v3.s[0]
 fcvtns v4.4s,v4.4s
 fcvtns v5.4s,v5.4s
 fcvtns v6.4s,v6.4s
 fcvtns v7.4s,v7.4s
 xtn v0.4h,v4.4s
 xtn2 v0.8h,v5.4s
 xtn v1.4h,v6.4s
 xtn2 v1.8h,v7.4s
 xtn v2.8b,v0.8h
 xtn2 v2.16b,v1.8h
 str q2,[x2],16
 saddlp v0.8h,v2.16b
 sadalp v16.4s,v0.8h
 subs x6,x6,#1
 b.ne 2b
 addv s0,v16.4s
 str s0,[x2,#4]
Lreturn:
 add sp,sp,#512
Ldone:
 ret
.p2align 4
Lshifts: .long 31,30,29,28
Lnorm: .float 0.08838834764831845
Lfloor: .float 1.0e-8
