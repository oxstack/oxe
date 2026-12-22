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
Ldot:
 mov x8,x1
 mov x9,x2
 cmp x3,#1
 b.eq Lsingle
 cmp x3,#4
 b.eq Lfour
 cmp x3,#8
 b.eq Leight
 cmp x3,#16
 b.eq Lsixteen
 mov x10,x3
1: single
 subs x10,x10,#1
 b.ne 1b
 br x15
Lsixteen:
 .rept 8
 single
 .endr
Leight:
 .rept 4
 single
 .endr
Lfour:
 .rept 3
 single
 .endr
Lsingle:
 single
 br x15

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
Ldual_dot:
 mov x8,x1
 mov x9,x2
 cmp x3,#1
 b.eq Ldual_one
 cmp x3,#4
 b.eq Ldual_four
 cmp x3,#8
 b.eq Ldual_eight
 cmp x3,#16
 b.eq Ldual_sixteen
 mov x10,x3
1: dual_single
 subs x10,x10,#1
 b.ne 1b
 br x15
Ldual_sixteen:
 .rept 8
 dual_single
 .endr
Ldual_eight:
 .rept 4
 dual_single
 .endr
Ldual_four:
 .rept 3
 dual_single
 .endr
Ldual_one:
 dual_single
 br x15
#ifdef __APPLE__
#define STRIP _fitq_strip_sdot
#else
#define STRIP fitq_strip_sdot
#endif
#include "fitq_strip.inc"
