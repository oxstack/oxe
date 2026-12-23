// SPDX-License-Identifier: MIT
// x0 input, x1 LSB-first signs (null = identity), x2 Activation128.
// Inverse entry: x0 in-place output, x1 signs. Only the ABI-preserved D lanes touch the stack.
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
 stp d8,d9,[sp,#-64]!
 stp d10,d11,[sp,#16]
 stp d12,d13,[sp,#32]
 stp d14,d15,[sp,#48]
 cbz x1,Lidentity

// Park four lanes in caller-saved integer registers to free SIMD temporaries.
.macro park r,a,b
 fmov \a,\r\().d[1]
 umov \b,\r\().d[0]
.endm
.macro take r,a,b
 ins \r\().d[0],\b
 ins \r\().d[1],\a
.endm
.macro flip r,tmp,shift,mask
 dup \tmp\().4s,w12
 lsr w12,w12,#4
 ushl \tmp\().4s,\tmp\().4s,\shift\().4s
 and \tmp\().16b,\tmp\().16b,\mask\().16b
 eor \r\().16b,\r\().16b,\tmp\().16b
.endm
.macro first r,a,b
 uzp1 \a\().4s,\r\().4s,\r\().4s
 uzp2 \b\().4s,\r\().4s,\r\().4s
 fadd \r\().4s,\a\().4s,\b\().4s
 fsub \a\().4s,\a\().4s,\b\().4s
 zip1 \r\().4s,\r\().4s,\a\().4s
 ext \a\().16b,\r\().16b,\r\().16b,#8
 fadd \b\().4s,\r\().4s,\a\().4s
 fsub \r\().4s,\r\().4s,\a\().4s
 zip1 \r\().2d,\b\().2d,\r\().2d
.endm
.macro pair a,b,t
 fadd \t\().4s,\a\().4s,\b\().4s
 fsub \b\().4s,\a\().4s,\b\().4s
 mov \a\().16b,\t\().16b
.endm
 ldr q30,Lshifts
 movi v31.4s,#128,lsl #24
// Four input vectors share a sign word (the next group uses its high half).
.macro group a,b,c,d,t,u,shift,mask
 ldp q\a,q\b,[x0],32
 ldp q\c,q\d,[x0],32
 cbnz w3,1f
 .if (\a % 8) == 0
 ldr w12,[x1,#(\a / 2)]
 .endif
 flip v\a,\t,\shift,\mask
 flip v\b,\t,\shift,\mask
 flip v\c,\t,\shift,\mask
 flip v\d,\t,\shift,\mask
1:
 first v\a,\t,\u
 first v\b,\t,\u
 first v\c,\t,\u
 first v\d,\t,\u
.endm
 group 0,1,2,3,v28,v29,v30,v31
 group 4,5,6,7,v28,v29,v30,v31
 group 8,9,10,11,v28,v29,v30,v31
 group 12,13,14,15,v28,v29,v30,v31
 group 16,17,18,19,v28,v29,v30,v31
 group 20,21,22,23,v28,v29,v30,v31
 group 24,25,26,27,v28,v29,v30,v31
 park v0,x4,x5
 park v1,x6,x7
 park v2,x8,x9
 park v3,x10,x11
 mov v2.16b,v30.16b
 mov v3.16b,v31.16b
 group 28,29,30,31,v0,v1,v2,v3
 take v1,x6,x7
 take v2,x8,x9
 take v3,x10,x11
// Alternate the free vector between v0 and v31 at each stage.
// Stride 4
 pair v2,v3,v0
 pair v4,v5,v0
 pair v6,v7,v0
 pair v8,v9,v0
 pair v10,v11,v0
 pair v12,v13,v0
 pair v14,v15,v0
 pair v16,v17,v0
 pair v18,v19,v0
 pair v20,v21,v0
 pair v22,v23,v0
 pair v24,v25,v0
 pair v26,v27,v0
 pair v28,v29,v0
 pair v30,v31,v0
 park v31,x6,x7
 take v0,x4,x5
 pair v0,v1,v31
// Stride 8
 pair v0,v2,v31
 pair v1,v3,v31
 pair v4,v6,v31
 pair v5,v7,v31
 pair v8,v10,v31
 pair v9,v11,v31
 pair v12,v14,v31
 pair v13,v15,v31
 pair v16,v18,v31
 pair v17,v19,v31
 pair v20,v22,v31
 pair v21,v23,v31
 pair v24,v26,v31
 pair v25,v27,v31
 pair v28,v30,v31
 park v0,x4,x5
 take v31,x6,x7
 pair v29,v31,v0
// Stride 16
 pair v1,v5,v0
 pair v2,v6,v0
 pair v3,v7,v0
 pair v8,v12,v0
 pair v9,v13,v0
 pair v10,v14,v0
 pair v11,v15,v0
 pair v16,v20,v0
 pair v17,v21,v0
 pair v18,v22,v0
 pair v19,v23,v0
 pair v24,v28,v0
 pair v25,v29,v0
 pair v26,v30,v0
 pair v27,v31,v0
 park v31,x6,x7
 take v0,x4,x5
 pair v0,v4,v31
// Stride 32
 pair v0,v8,v31
 pair v1,v9,v31
 pair v2,v10,v31
 pair v3,v11,v31
 pair v4,v12,v31
 pair v5,v13,v31
 pair v6,v14,v31
 pair v7,v15,v31
 pair v16,v24,v31
 pair v17,v25,v31
 pair v18,v26,v31
 pair v19,v27,v31
 pair v20,v28,v31
 pair v21,v29,v31
 pair v22,v30,v31
 park v0,x4,x5
 take v31,x6,x7
 pair v23,v31,v0
// Stride 64
 pair v1,v17,v0
 pair v2,v18,v0
 pair v3,v19,v0
 pair v4,v20,v0
 pair v5,v21,v0
 pair v6,v22,v0
 pair v7,v23,v0
 pair v8,v24,v0
 pair v9,v25,v0
 pair v10,v26,v0
 pair v11,v27,v0
 pair v12,v28,v0
 pair v13,v29,v0
 pair v14,v30,v0
 pair v15,v31,v0
 park v31,x6,x7
 take v0,x4,x5
 pair v0,v16,v31
 park v27,x4,x5
 park v29,x8,x9
 park v30,x10,x11
 ldr s31,Lnorm
 cbnz w3,Linverse
 fmul v0.4s,v0.4s,v31.s[0]
 fabs v30.4s,v0.4s
 mov v29.16b,v30.16b
 .irp r,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v28
 fmul \r\().4s,\r\().4s,v31.s[0]
 fabs v30.4s,\r\().4s
 fmax v29.4s,v29.4s,v30.4s
 .endr
 take v27,x4,x5
 fmul v27.4s,v27.4s,v31.s[0]
 fabs v30.4s,v27.4s
 fmax v29.4s,v29.4s,v30.4s
 park v27,x4,x5
 take v27,x6,x7
 fmul v27.4s,v27.4s,v31.s[0]
 fabs v30.4s,v27.4s
 fmax v29.4s,v29.4s,v30.4s
 park v27,x6,x7
 take v27,x8,x9
 fmul v27.4s,v27.4s,v31.s[0]
 fabs v30.4s,v27.4s
 fmax v29.4s,v29.4s,v30.4s
 park v27,x8,x9
 take v27,x10,x11
 fmul v27.4s,v27.4s,v31.s[0]
 fabs v30.4s,v27.4s
 fmax v29.4s,v29.4s,v30.4s
 park v27,x10,x11
 b Lquant
Lidentity:
 ldp q0,q1,[x0],32
 ldp q2,q3,[x0],32
 ldp q4,q5,[x0],32
 ldp q6,q7,[x0],32
 ldp q8,q9,[x0],32
 ldp q10,q11,[x0],32
 ldp q12,q13,[x0],32
 ldp q14,q15,[x0],32
 ldp q16,q17,[x0],32
 ldp q18,q19,[x0],32
 ldp q20,q21,[x0],32
 ldp q22,q23,[x0],32
 ldp q24,q25,[x0],32
 ldp q26,q27,[x0],32
 ldp q28,q29,[x0],32
 ldp q30,q31,[x0],32
 park v27,x4,x5
 park v31,x6,x7
 park v29,x8,x9
 park v30,x10,x11
 movi v29.4s,#0
 .irp r,v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26
 fabs v30.4s,\r\().4s
 fmax v29.4s,v29.4s,v30.4s
 .endr
 take v27,x4,x5
 fabs v30.4s,v27.4s
 fmax v29.4s,v29.4s,v30.4s
 fabs v30.4s,v28.4s
 fmax v29.4s,v29.4s,v30.4s
 take v27,x8,x9
 fabs v30.4s,v27.4s
 fmax v29.4s,v29.4s,v30.4s
 take v27,x10,x11
 fabs v30.4s,v27.4s
 fmax v29.4s,v29.4s,v30.4s
 take v27,x6,x7
 fabs v30.4s,v27.4s
 fmax v29.4s,v29.4s,v30.4s
Lquant:
 fmaxv s29,v29.4s
 ldr s30,Lfloor
 fmax s29,s29,s30
 mov w12,#127
 scvtf s30,w12
 fdiv s31,s29,s30
 fdiv s29,s30,s29
 str s31,[x2,#128]
 movi v30.4s,#0
.macro pack a,b,c,d
 fmul \a\().4s,\a\().4s,v29.s[0]
 fcvtns \a\().4s,\a\().4s
 fmul \b\().4s,\b\().4s,v29.s[0]
 fcvtns \b\().4s,\b\().4s
 fmul \c\().4s,\c\().4s,v29.s[0]
 fcvtns \c\().4s,\c\().4s
 fmul \d\().4s,\d\().4s,v29.s[0]
 fcvtns \d\().4s,\d\().4s
 xtn \a\().4h,\a\().4s
 xtn2 \a\().8h,\b\().4s
 xtn \c\().4h,\c\().4s
 xtn2 \c\().8h,\d\().4s
 xtn \a\().8b,\a\().8h
 xtn2 \a\().16b,\c\().8h
 st1 {\a\().16b},[x2],#16
 saddlp \a\().8h,\a\().16b
 sadalp v30.4s,\a\().8h
.endm
 pack v0,v1,v2,v3
 pack v4,v5,v6,v7
 pack v8,v9,v10,v11
 pack v12,v13,v14,v15
 pack v16,v17,v18,v19
 pack v20,v21,v22,v23
 take v27,x4,x5
 pack v24,v25,v26,v27
 take v1,x6,x7
 take v2,x8,x9
 take v3,x10,x11
 pack v28,v2,v3,v1
 addv s30,v30.4s
 str s30,[x2,#4]
 b Lreturn
Linverse:
 ldr q29,Lshifts
 movi v30.4s,#128,lsl #24
 .irp r,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26
 .if (\r % 8) == 0
 ldr w12,[x1,#(\r / 2)]
 .endif
 fmul v\r\().4s,v\r\().4s,v31.s[0]
 flip v\r,v27,v29,v30
 str q\r,[x2],16
 .endr
 take v1,x4,x5
 fmul v1.4s,v1.4s,v31.s[0]
 flip v1,v27,v29,v30
 str q1,[x2],16
 fmul v28.4s,v28.4s,v31.s[0]
 flip v28,v27,v29,v30
 str q28,[x2],16
 take v1,x8,x9
 fmul v1.4s,v1.4s,v31.s[0]
 flip v1,v27,v29,v30
 str q1,[x2],16
 take v1,x10,x11
 fmul v1.4s,v1.4s,v31.s[0]
 flip v1,v27,v29,v30
 str q1,[x2],16
 take v1,x6,x7
 fmul v1.4s,v1.4s,v31.s[0]
 flip v1,v27,v29,v30
 str q1,[x2],16
Lreturn:
 ldp d14,d15,[sp,#48]
 ldp d12,d13,[sp,#32]
 ldp d10,d11,[sp,#16]
 ldp d8,d9,[sp],64
Ldone:
 ret
.p2align 4
Lshifts: .long 31,30,29,28
Lnorm: .float 0.08838834764831845
Lfloor: .float 1.0e-8
