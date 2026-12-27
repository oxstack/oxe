// SPDX-License-Identifier: MIT
.arch armv8.2-a+dotprod
#include "fitq_arm64_common.inc"
#ifdef __APPLE__
entry _fitq_sdot
#else
entry fitq_sdot
#endif
.macro single
 ldr q0,[x8],136
 ldr q1,[x9]
 sdot v1.4s,v16.16b,v0.4b[0]
 sdot v1.4s,v17.16b,v0.4b[1]
 sdot v1.4s,v18.16b,v0.4b[2]
 sdot v1.4s,v19.16b,v0.4b[3]
 str q1,[x9],64
.endm
.macro dual_single init=0
 ldr q0,[x8],136
.if \init
 movi v1.4s,#0
 movi v2.4s,#0
.else
 ldp q1,q2,[x9]
.endif
 sdot v1.4s,v16.16b,v0.4b[0]
 sdot v2.4s,v20.16b,v0.4b[0]
 sdot v1.4s,v17.16b,v0.4b[1]
 sdot v2.4s,v21.16b,v0.4b[1]
 sdot v1.4s,v18.16b,v0.4b[2]
 sdot v2.4s,v22.16b,v0.4b[2]
 sdot v1.4s,v19.16b,v0.4b[3]
 sdot v2.4s,v23.16b,v0.4b[3]
 stp q1,q2,[x9],64
.endm
.macro dual_pair init=0
 ldr q0,[x8],136
.if \init
 movi v1.4s,#0
 movi v2.4s,#0
.else
 ldp q1,q2,[x9]
.endif
 ldr q3,[x8],136
.if \init
 movi v4.4s,#0
 movi v5.4s,#0
.else
 ldp q4,q5,[x9,#64]
.endif
 sdot v1.4s,v16.16b,v0.4b[0]
 sdot v2.4s,v20.16b,v0.4b[0]
 sdot v4.4s,v16.16b,v3.4b[0]
 sdot v5.4s,v20.16b,v3.4b[0]
 sdot v1.4s,v17.16b,v0.4b[1]
 sdot v2.4s,v21.16b,v0.4b[1]
 sdot v4.4s,v17.16b,v3.4b[1]
 sdot v5.4s,v21.16b,v3.4b[1]
 sdot v1.4s,v18.16b,v0.4b[2]
 sdot v2.4s,v22.16b,v0.4b[2]
 sdot v4.4s,v18.16b,v3.4b[2]
 sdot v5.4s,v22.16b,v3.4b[2]
 sdot v1.4s,v19.16b,v0.4b[3]
 sdot v2.4s,v23.16b,v0.4b[3]
 sdot v4.4s,v19.16b,v3.4b[3]
 sdot v5.4s,v23.16b,v3.4b[3]
 stp q4,q5,[x9,#64]
 stp q1,q2,[x9],128
.endm

.macro dot_pair
 ldr q0,[x8],136
 ldr q1,[x9]
 ldr q3,[x8],136
 ldr q4,[x9,#64]
 sdot v1.4s,v16.16b,v0.4b[0]
 sdot v4.4s,v16.16b,v3.4b[0]
 sdot v1.4s,v17.16b,v0.4b[1]
 sdot v4.4s,v17.16b,v3.4b[1]
 sdot v1.4s,v18.16b,v0.4b[2]
 sdot v4.4s,v18.16b,v3.4b[2]
 sdot v1.4s,v19.16b,v0.4b[3]
 sdot v4.4s,v19.16b,v3.4b[3]
 str q4,[x9,#64]
 str q1,[x9],128
.endm
// Odd widths end with one independent token.
.macro chains name,one,two
.p2align 5
 .irp count,16,14,12,10,8,6,4,2
\name\()_\count:
 \two
 .endr
\name\()_0:
 br x15
 .irp count,15,13,11,9,7,5,3
\name\()_\count:
 \two
 .endr
\name\()_1:
 \one
 br x15
.p2align 5
\name\()_short3:
 \one
\name\()_short2:
 \one
 \one
 br x15
\name\()_offsets:
 .irp count,0,1,short2,short3,4,5,6,7,8,9,10,11,12,13,14,15,16
 .long \name\()_\count-\name\()_offsets
 .endr
.endm
chains Ldot,single,dot_pair
chains Ldual,dual_single,dual_pair
.macro first_one
 dual_single 1
.endm
.macro first_pair
 dual_pair 1
.endm
chains Linit,first_one,first_pair
#ifdef __APPLE__
#define STRIP _fitq_strip_sdot
#else
#define STRIP fitq_strip_sdot
#endif
// One copy of each 16-byte activation feeds every bank of gate and up.
// Four rows use eight independent SDOT chains. M8 issues two groups
// against the same decoded weights without loading another activation.
.macro load_rows n
 .irp i,8,9,10,11,12,13,14,15
 .if \i < 8+\n
 ldr q\i,[x1],136
 .endif
 .endr
.endm
.macro hot_sdot_group n,init,a,b,c,d
 .if \init
 movi v0.4s,#0
 movi v1.4s,#0
 .if \n >= 2
 movi v2.4s,#0
 movi v3.4s,#0
 .endif
 .if \n >= 3
 movi v4.4s,#0
 movi v5.4s,#0
 .endif
 .if \n >= 4
 movi v6.4s,#0
 movi v7.4s,#0
 .endif
 .else
 ldp q0,q1,[x9]
 .if \n >= 2
 ldp q2,q3,[x9,#64]
 .endif
 .if \n >= 3
 ldp q4,q5,[x9,#128]
 .endif
 .if \n >= 4
 ldp q6,q7,[x9,#192]
 .endif
 .endif
 hot_sdot_lane \n,\a,\b,\c,\d,16,20,0
 hot_sdot_lane \n,\a,\b,\c,\d,17,21,1
 hot_sdot_lane \n,\a,\b,\c,\d,18,22,2
 hot_sdot_lane \n,\a,\b,\c,\d,19,23,3
 stp q0,q1,[x9]
 .if \n >= 2
 stp q2,q3,[x9,#64]
 .endif
 .if \n >= 3
 stp q4,q5,[x9,#128]
 .endif
 .if \n >= 4
 stp q6,q7,[x9,#192]
 .endif
.endm
.macro hot_sdot_lane n,a,b,c,d,lo,hi,i
 sdot v0.4s,v\lo\().16b,v\a\().4b[\i]
 sdot v1.4s,v\hi\().16b,v\a\().4b[\i]
 .if \n >= 2
 sdot v2.4s,v\lo\().16b,v\b\().4b[\i]
 sdot v3.4s,v\hi\().16b,v\b\().4b[\i]
 .endif
 .if \n >= 3
 sdot v4.4s,v\lo\().16b,v\c\().4b[\i]
 sdot v5.4s,v\hi\().16b,v\c\().4b[\i]
 .endif
 .if \n >= 4
 sdot v6.4s,v\lo\().16b,v\d\().4b[\i]
 sdot v7.4s,v\hi\().16b,v\d\().4b[\i]
 .endif
.endm
.macro hot_dot n,init
 hot_sdot_group \n,\init,8,9,10,11
 .if \n > 4
 add x9,x9,#256
 hot_sdot_group (\n-4),\init,12,13,14,15
 .endif
.endm
#include "fitq_strip.inc"

// Wider Fq3p5 prefill strips load their activation groups on demand.
.macro fq_four init
 .irp a,8,9,10,11
 ldr q\a,[x8],136
 .endr
 hot_sdot_group 4,\init,8,9,10,11
 add x9,x9,#256
.endm
// M8 holds all eight activation rows across both four-column banks.
.macro fq_eight_lane w,i
 sdot v0.4s,v\w\().16b,v8.4b[\i]
 sdot v1.4s,v\w\().16b,v9.4b[\i]
 sdot v2.4s,v\w\().16b,v10.4b[\i]
 sdot v3.4s,v\w\().16b,v11.4b[\i]
 sdot v4.4s,v\w\().16b,v12.4b[\i]
 sdot v5.4s,v\w\().16b,v13.4b[\i]
 sdot v6.4s,v\w\().16b,v14.4b[\i]
 sdot v7.4s,v\w\().16b,v15.4b[\i]
.endm
.macro fq_eight_bank init,off,a,b,c,d
.if \init
 movi v0.4s,#0
 movi v1.4s,#0
 movi v2.4s,#0
 movi v3.4s,#0
 movi v4.4s,#0
 movi v5.4s,#0
 movi v6.4s,#0
 movi v7.4s,#0
.else
 ldr q0,[x9,#(0+\off)]
 ldr q1,[x9,#(64+\off)]
 ldr q2,[x9,#(128+\off)]
 ldr q3,[x9,#(192+\off)]
 ldr q4,[x9,#(256+\off)]
 ldr q5,[x9,#(320+\off)]
 ldr q6,[x9,#(384+\off)]
 ldr q7,[x9,#(448+\off)]
.endif
 fq_eight_lane \a,0
 fq_eight_lane \b,1
 fq_eight_lane \c,2
 fq_eight_lane \d,3
 str q0,[x9,#(0+\off)]
 str q1,[x9,#(64+\off)]
 str q2,[x9,#(128+\off)]
 str q3,[x9,#(192+\off)]
 str q4,[x9,#(256+\off)]
 str q5,[x9,#(320+\off)]
 str q6,[x9,#(384+\off)]
 str q7,[x9,#(448+\off)]
.endm
.macro fq_rows name,init
.p2align 5
\name:
 mov x10,x3
 cmp x10,#8
 b.lo 2f
1:
 .irp a,8,9,10,11,12,13,14,15
 ldr q\a,[x8],136
 .endr
 fq_eight_bank \init,0,16,17,18,19
 fq_eight_bank \init,16,20,21,22,23
 add x9,x9,#512
 sub x10,x10,#8
 cmp x10,#8
 b.hs 1b
2:
 tbz x10,#2,3f
 fq_four \init
 sub x10,x10,#4
3:
 cbz x10,5f
4:
 dual_single \init
 subs x10,x10,#1
 b.ne 4b
5:
 br x15
.endm
fq_rows Lfq_init,1
fq_rows Lfq_add,0
