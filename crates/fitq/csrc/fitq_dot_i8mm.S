// SPDX-License-Identifier: MIT
.arch armv8.2-a+i8mm+dotprod
// Pack each activation pair once per strip phase. Keep the final
// unpaired token verbatim for the duplicate-lane odd tail.
.macro pack_tokens
 mov x8,x1
 mov x9,sp
 lsr x10,x3,#1
 cbz x10,2f
1:
 ldr q0,[x8],136
 ldr q1,[x8],136
 zip1 v4.2d,v0.2d,v1.2d
 zip2 v5.2d,v0.2d,v1.2d
 stp q4,q5,[x9],32
 subs x10,x10,#1
 b.ne 1b
2:
 tbz x3,#0,3f
 ldr q0,[x8]
 str q0,[x9]
3:
 mov x1,sp
.endm
// The standalone tile ABI accepts and returns planar i32 partials.
// Only the fused path keeps pairs interleaved between phases.
.macro transpose_pairs op
 mov x8,x17
 lsr x10,x3,#1
 cbz x10,2f
1:
 .irp off,0,16,32,48
 ldr q0,[x8,#\off]
 ldr q1,[x8,#(64+\off)]
 \op\()1 v2.4s,v0.4s,v1.4s
 \op\()2 v3.4s,v0.4s,v1.4s
 str q2,[x8,#\off]
 str q3,[x8,#(64+\off)]
 .endr
 add x8,x8,#128
 subs x10,x10,#1
 b.ne 1b
2:
.endm
#define PACKED_MM
#include "fitq_arm64_common.inc"
#ifdef __APPLE__
entry _fitq_i8mm
#else
entry fitq_i8mm
#endif
.macro pair
 ldp q4,q5,[x8],32
 ldr q2,[x9]
 ldr q3,[x9,#64]
 smmla v2.4s,v20.16b,v4.16b
 smmla v3.4s,v21.16b,v4.16b
 smmla v2.4s,v22.16b,v5.16b
 smmla v3.4s,v23.16b,v5.16b
 str q3,[x9,#64]
 str q2,[x9],128
.endm
 .irp count,8,7,6,5,4,3,2,1
Ldot_\count:
 pair
 .endr
Ldot_0:
 tbz x3,#0,Ldone
Lodd:
 // Duplicate the final token without ever reading a nonexistent neighbour.
 ldr q0,[x8]
 ldr q2,[x9]
 zip1 v4.2d,v0.2d,v0.2d
 zip2 v5.2d,v0.2d,v0.2d
 zip1 v6.4s,v2.4s,v2.4s
 zip2 v7.4s,v2.4s,v2.4s
 smmla v6.4s,v20.16b,v4.16b
 smmla v7.4s,v21.16b,v4.16b
 smmla v6.4s,v22.16b,v5.16b
 smmla v7.4s,v23.16b,v5.16b
 uzp1 v2.4s,v6.4s,v7.4s
 str q2,[x9]
Ldone:
 br x15
Ldot_offsets:
 .irp count,0,1,2,3,4,5,6,7,8
 .long Ldot_\count-Ldot_offsets
 .endr
.macro dual_pair odd,init=0
.if \odd
 ldr q0,[x8]
 zip1 v4.2d,v0.2d,v0.2d
 zip2 v5.2d,v0.2d,v0.2d
.if \init
 movi v0.4s,#0
 movi v1.4s,#0
 movi v2.4s,#0
 movi v3.4s,#0
.else
 ldp q2,q6,[x9]
 zip1 v0.4s,v2.4s,v2.4s
 zip2 v1.4s,v2.4s,v2.4s
 zip1 v2.4s,v6.4s,v6.4s
 zip2 v3.4s,v6.4s,v6.4s
.endif
.else
 ldp q4,q5,[x8],32
.if \init
 movi v0.4s,#0
 movi v1.4s,#0
 movi v2.4s,#0
 movi v3.4s,#0
.else
 ldp q0,q2,[x9]
 ldp q1,q3,[x9,#64]
.endif
.endif
 smmla v0.4s,v7.16b,v4.16b
 smmla v1.4s,v17.16b,v4.16b
 smmla v2.4s,v18.16b,v4.16b
 smmla v3.4s,v21.16b,v4.16b
 smmla v0.4s,v16.16b,v5.16b
 smmla v1.4s,v19.16b,v5.16b
 smmla v2.4s,v20.16b,v5.16b
 smmla v3.4s,v23.16b,v5.16b
.if \odd
 uzp1 v4.4s,v0.4s,v1.4s
 uzp1 v5.4s,v2.4s,v3.4s
 stp q4,q5,[x9],64
.else
 stp q1,q3,[x9,#64]
 stp q0,q2,[x9],128
.endif
.endm
 .irp count,8,7,6,5,4,3,2,dot
Ldual_\count:
 dual_pair 0
 .endr
Ldual_0:
 tbz x3,#0,Ldual_done
Ldual_odd:
 dual_pair 1
Ldual_done:
 br x15
Ldual_offsets:
 .irp count,0,dot,2,3,4,5,6,7,8
 .long Ldual_\count-Ldual_offsets
 .endr
 .irp count,8,7,6,5,4,3,2,dot
Linit_\count:
 dual_pair 0,1
 .endr
Linit_0:
 tbz x3,#0,Linit_done
Linit_odd:
 dual_pair 1,1
Linit_done:
 br x15
Linit_offsets:
 .irp count,0,dot,2,3,4,5,6,7,8
 .long Linit_\count-Linit_offsets
 .endr
#ifdef __APPLE__
#define STRIP _fitq_strip_i8mm
#else
#define STRIP fitq_strip_i8mm
#endif
// Keep four zipped activation pairs live, including a duplicated
// final token for an odd width. Neither matrix reloads the A8 phase.
.macro load_pair a,b,n
 ldr q0,[x1],136
 .if \n > 1
 ldr q1,[x1],136
 .else
 mov v1.16b,v0.16b
 .endif
 zip1 v\a\().2d,v0.2d,v1.2d
 zip2 v\b\().2d,v0.2d,v1.2d
.endm
.macro load_rows n
 load_pair 8,9,\n
 .if \n > 2
 load_pair 10,11,(\n-2)
 .endif
 .if \n > 4
 load_pair 12,13,(\n-4)
 .endif
 .if \n > 6
 load_pair 14,15,(\n-6)
 .endif
.endm
// v7 is live weight data. v22 is free after the decoder's ZIPs.
.macro mm_start n,init,a,b,c,d,off
 .if \init
 movi v\a\().4s,#0
 movi v\b\().4s,#0
 movi v\c\().4s,#0
 movi v\d\().4s,#0
 .elseif \n == 1
 ldp q\a,q\c,[x9,#\off]
 zip2 v\b\().4s,v\a\().4s,v\a\().4s
 zip1 v\a\().4s,v\a\().4s,v\a\().4s
 zip2 v\d\().4s,v\c\().4s,v\c\().4s
 zip1 v\c\().4s,v\c\().4s,v\c\().4s
 .else
 ldp q\a,q\c,[x9,#\off]
 ldp q\b,q\d,[x9,#(64+\off)]
 .endif
.endm
.macro mm_end n,a,b,c,d,off
 .if \n == 1
 uzp1 v\a\().4s,v\a\().4s,v\b\().4s
 uzp1 v\c\().4s,v\c\().4s,v\d\().4s
 .else
 stp q\b,q\d,[x9,#(64+\off)]
 .endif
 stp q\a,q\c,[x9,#\off]
.endm
.macro mm_low a,b,c,d,x
 smmla v\a\().4s,v7.16b,v\x\().16b
 smmla v\b\().4s,v17.16b,v\x\().16b
 smmla v\c\().4s,v18.16b,v\x\().16b
 smmla v\d\().4s,v21.16b,v\x\().16b
.endm
.macro mm_high a,b,c,d,x
 smmla v\a\().4s,v16.16b,v\x\().16b
 smmla v\b\().4s,v19.16b,v\x\().16b
 smmla v\c\().4s,v20.16b,v\x\().16b
 smmla v\d\().4s,v23.16b,v\x\().16b
.endm
.macro hot_mm_group n,init,a,b,c,d
 mm_start \n,\init,0,1,2,3,0
 .if \n > 2
 mm_start (\n-2),\init,4,5,6,22,128
 .endif
 mm_low 0,1,2,3,\a
 .if \n > 2
 mm_low 4,5,6,22,\c
 .endif
 mm_high 0,1,2,3,\b
 .if \n > 2
 mm_high 4,5,6,22,\d
 .endif
 mm_end \n,0,1,2,3,0
 .if \n > 2
 mm_end (\n-2),4,5,6,22,128
 .endif
.endm
.macro hot_dot n,init
 hot_mm_group \n,\init,8,9,10,11
 .if \n > 4
 add x9,x9,#256
 hot_mm_group (\n-4),\init,12,13,14,15
 .endif
.endm
#include "fitq_strip.inc"

// Stage one decoded 16 x 128 tile. Each bank is consumed once by
// every token pair, with v8..v23 accumulating all eight phases.
.p2align 5
Lstage_bank:
 stp q7,q17,[x12]
 stp q18,q21,[x12,#32]
 stp q16,q19,[x12,#64]
 stp q20,q23,[x12,#96]
 add x12,x12,#128
 br x15

Lregister_tiles:
 adr x14,Lstage_bank
 mov x16,x23
 mov x25,#0
 add x12,sp,#2048
 mov x13,x19
Lreg_phase:
 mov x0,x13
 blr x27
 ldr x8,[x22,#16]
 add x13,x13,x8
 add x25,x25,#16
 cmp x25,#128
 b.ne Lreg_phase
 add x12,sp,#2048
 mov x11,#2
Lreg_bank:
 mov x8,sp
 mov x9,x12
 mov x10,#8
 cmp x3,#2
 b.ls Lpairs1
 cmp x3,#4
 b.ls Lpairs2
 cmp x3,#6
 b.ls Lpairs3
 b Lpairs4

.macro mm4 a,b,c,d,t
 smmla v\a\().4s,v0.16b,v\t\().16b
 smmla v\b\().4s,v1.16b,v\t\().16b
 smmla v\c\().4s,v2.16b,v\t\().16b
 smmla v\d\().4s,v3.16b,v\t\().16b
.endm
.macro half_step count,off
 ldp q0,q1,[x9,#\off]
 ldp q2,q3,[x9,#(\off+32)]
 ldr q4,[x8,#(\off/4)]
.if \count >= 2
 ldr q5,[x8,#(32+\off/4)]
.endif
.if \count >= 3
 ldr q6,[x8,#(64+\off/4)]
.endif
.if \count == 4
 ldr q7,[x8,#(96+\off/4)]
.endif
 mm4 8,9,10,11,4
.if \count >= 2
 mm4 12,13,14,15,5
.endif
.if \count >= 3
 mm4 16,17,18,19,6
.endif
.if \count == 4
 mm4 20,21,22,23,7
.endif
.endm
.macro finish_pair a,b,c,d,last
.if \last
 tbz x3,#0,1f
 uzp1 v0.4s,v\a\().4s,v\b\().4s
 uzp1 v1.4s,v\c\().4s,v\d\().4s
 stp q0,q1,[x9]
 b Lreg_next
1:
.endif
 stp q\a,q\c,[x9]
 stp q\b,q\d,[x9,#64]
 add x9,x9,#128
.endm
.macro reg_loop count
.p2align 5
Lpairs\count:
 .if \count >= 1
 movi v8.4s,#0
 movi v9.4s,#0
 movi v10.4s,#0
 movi v11.4s,#0
 .endif
 .if \count >= 2
 movi v12.4s,#0
 movi v13.4s,#0
 movi v14.4s,#0
 movi v15.4s,#0
 .endif
 .if \count >= 3
 movi v16.4s,#0
 movi v17.4s,#0
 movi v18.4s,#0
 movi v19.4s,#0
 .endif
 .if \count >= 4
 movi v20.4s,#0
 movi v21.4s,#0
 movi v22.4s,#0
 movi v23.4s,#0
 .endif
1:
 half_step \count,0
 half_step \count,64
 add x8,x8,#256
 add x9,x9,#256
 subs x10,x10,#1
 b.ne 1b
 mov x9,x16
 finish_pair 8,9,10,11,(\count==1)
.if \count >= 2
 finish_pair 12,13,14,15,(\count==2)
.endif
.if \count >= 3
 finish_pair 16,17,18,19,(\count==3)
.endif
.if \count == 4
 finish_pair 20,21,22,23,1
.endif
 b Lreg_next
.endm
reg_loop 1
reg_loop 2
reg_loop 3
reg_loop 4
Lreg_next:
 add x12,x12,#128
 add x16,x16,#32
 subs x11,x11,#1
 b.ne Lreg_bank
 mov x19,x13
 b Lcorrect
