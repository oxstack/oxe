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
 .irp count,16,15,14,13,12,11,10,9,8,7,6,5,4,3,2,1
Ldot_\count:
 single
 .endr
Ldot_0:
 br x15
Ldot_offsets:
 .irp count,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16
 .long Ldot_\count-Ldot_offsets
 .endr
.macro dual_single
 ldr q0,[x8],136
 ldp q1,q2,[x9]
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
 .irp count,16,15,14,13,12,11,10,9,8,7,6,5,4,3,2,dot
Ldual_\count:
 dual_single
 .endr
Ldual_0:
 br x15
 // For eight tokens interleave two independent dot chains per bank.
 // The base of each scratch pair advances only after both stores.
.p2align 5
Ldual_pairs:
 .rept 4
 ldr q0,[x8],136
 ldp q1,q2,[x9]
 ldr q3,[x8],136
 ldp q4,q5,[x9,#64]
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
 .endr
 br x15
Ldual_offsets:
 .irp count,0,dot,2,3,4,5,6,7,pairs,9,10,11,12,13,14,15,16
 .long Ldual_\count-Ldual_offsets
 .endr
#ifdef __APPLE__
#define STRIP _fitq_strip_sdot
#else
#define STRIP fitq_strip_sdot
#endif
#include "fitq_strip.inc"
