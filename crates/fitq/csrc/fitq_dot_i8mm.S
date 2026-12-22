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
 cmp x3,#12
 b.eq Ltwelve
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
 pair
 pair
Ltwelve:
 .rept 2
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
.if \odd
 ldr q0,[x8]
 ldp q2,q6,[x9]
 zip1 v4.2d,v0.2d,v0.2d
 zip2 v5.2d,v0.2d,v0.2d
 zip1 v0.4s,v2.4s,v2.4s
 zip2 v1.4s,v2.4s,v2.4s
 zip1 v2.4s,v6.4s,v6.4s
 zip2 v3.4s,v6.4s,v6.4s
.else
 ldp q4,q5,[x8],32
 ldp q0,q2,[x9]
 ldp q1,q3,[x9,#64]
.endif
 smmla v0.4s,v16.16b,v4.16b
 smmla v1.4s,v17.16b,v4.16b
 smmla v2.4s,v20.16b,v4.16b
 smmla v3.4s,v21.16b,v4.16b
 smmla v0.4s,v18.16b,v5.16b
 smmla v1.4s,v19.16b,v5.16b
 smmla v2.4s,v22.16b,v5.16b
 smmla v3.4s,v23.16b,v5.16b
.if \odd
 uzp1 v4.4s,v0.4s,v1.4s
 uzp1 v5.4s,v2.4s,v3.4s
 stp q4,q5,[x9],64
.else
 stp q0,q2,[x9],64
 stp q1,q3,[x9],64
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
 cmp x3,#12
 b.eq Ldual_twelve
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
 dual_pair 0
 dual_pair 0
Ldual_twelve:
 .rept 2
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

#ifdef __APPLE__
#define STRIP _fitq_strip_i8mm
#else
#define STRIP fitq_strip_i8mm
#endif
#include "fitq_strip.inc"
