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
