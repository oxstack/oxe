// SPDX-License-Identifier: MIT
.arch armv8.2-a+i8mm+dotprod
#include "fitq_arm64_common.inc"
#ifdef __APPLE__
entry _fitq_i8mm
#else
entry fitq_i8mm
#endif
.macro pair
 ldr q0,[x8],136
 ldr q1,[x8],136
 ldr q2,[x9]
 ldr q3,[x9,#64]
 zip1 v4.2d,v0.2d,v1.2d
 zip2 v5.2d,v0.2d,v1.2d
 zip1 v6.4s,v2.4s,v3.4s
 zip2 v7.4s,v2.4s,v3.4s
 smmla v6.4s,v20.16b,v4.16b
 smmla v7.4s,v21.16b,v4.16b
 smmla v6.4s,v22.16b,v5.16b
 smmla v7.4s,v23.16b,v5.16b
 uzp1 v2.4s,v6.4s,v7.4s
 uzp2 v3.4s,v6.4s,v7.4s
 str q2,[x9],64
 str q3,[x9],64
.endm
Ldot:
 mov x8,x1
 mov x9,x2
 zip1 v20.4s,v16.4s,v17.4s
 zip2 v21.4s,v16.4s,v17.4s
 zip1 v22.4s,v18.4s,v19.4s
 zip2 v23.4s,v18.4s,v19.4s
 cmp x3,#4
 b.eq Lfour
 cmp x3,#8
 b.eq Leight
 cmp x3,#16
 b.eq Lsixteen
 lsr x10,x3,#1
 cbz x10,Lodd
1: pair
 subs x10,x10,#1
 b.ne 1b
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
Lsixteen:
 .rept 4
 pair
 .endr
Leight:
 .rept 2
 pair
 .endr
Lfour:
 pair
 pair
 br x15

.macro pack_pair a,b
 zip1 v0.4s,v\a\().4s,v\b\().4s
 zip2 v\b\().4s,v\a\().4s,v\b\().4s
 mov v\a\().16b,v0.16b
.endm
.macro dual_pair odd
 ldr q0,[x8],136
 ldp q2,q6,[x9]
.if \odd
 mov v1.16b,v0.16b
 mov v3.16b,v2.16b
 mov v7.16b,v6.16b
.else
 ldr q1,[x8],136
 ldp q3,q7,[x9,#64]
.endif
 zip1 v4.2d,v0.2d,v1.2d
 zip2 v5.2d,v0.2d,v1.2d
 zip1 v0.4s,v2.4s,v3.4s
 zip2 v1.4s,v2.4s,v3.4s
 zip1 v2.4s,v6.4s,v7.4s
 zip2 v3.4s,v6.4s,v7.4s
 smmla v0.4s,v16.16b,v4.16b
 smmla v1.4s,v17.16b,v4.16b
 smmla v2.4s,v20.16b,v4.16b
 smmla v3.4s,v21.16b,v4.16b
 smmla v0.4s,v18.16b,v5.16b
 smmla v1.4s,v19.16b,v5.16b
 smmla v2.4s,v22.16b,v5.16b
 smmla v3.4s,v23.16b,v5.16b
 uzp1 v4.4s,v0.4s,v1.4s
 uzp1 v5.4s,v2.4s,v3.4s
 stp q4,q5,[x9],64
.if !\odd
 uzp2 v6.4s,v0.4s,v1.4s
 uzp2 v7.4s,v2.4s,v3.4s
 stp q6,q7,[x9],64
.endif
.endm
Ldual_dot:
 mov x8,x1
 mov x9,x2
 pack_pair 16,17
 pack_pair 18,19
 pack_pair 20,21
 pack_pair 22,23
 cmp x3,#4
 b.eq Ldual_four
 cmp x3,#8
 b.eq Ldual_eight
 cmp x3,#16
 b.eq Ldual_sixteen
 lsr x10,x3,#1
 cbz x10,Ldual_odd
1: dual_pair 0
 subs x10,x10,#1
 b.ne 1b
 tbz x3,#0,Ldual_done
Ldual_odd:
 dual_pair 1
Ldual_done:
 br x15
Ldual_sixteen:
 .rept 4
 dual_pair 0
 .endr
Ldual_eight:
 .rept 2
 dual_pair 0
 .endr
Ldual_four:
 dual_pair 0
 dual_pair 0
 br x15
