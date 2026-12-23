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
#include "fitq_strip.inc"
