// SPDX-License-Identifier: MIT
// x0 partials, x1 accumulated output, w2 denominator, w3 correction * sum,
// s0 alpha / denominator. 16 contiguous rows per token.
#ifdef __APPLE__
#define ACC _fitq_accumulate
#else
#define ACC fitq_accumulate
#endif
.text
.globl ACC
ACC:
 dup v1.4s,w2
 dup v2.4s,w3
 mov w4,#4
1:
 ldr q3,[x0],16
 ldr q4,[x1]
 mul v3.4s,v3.4s,v1.4s
 add v3.4s,v3.4s,v2.4s
 scvtf v3.4s,v3.4s
 fmul v3.4s,v3.4s,v0.s[0]
 fadd v4.4s,v4.4s,v3.4s
 str q4,[x1],16
 subs w4,w4,#1
 b.ne 1b
 ret
#ifdef __APPLE__
#define ORDERED _fitq_scale_ordered
#define SCALE _fitq_scale
#else
#define ORDERED fitq_scale_ordered
#define SCALE fitq_scale
#endif
.globl SCALE
SCALE:
1:
 ldr q1,[x1],16
 ldr q2,[x0]
 fmul v1.4s,v1.4s,v0.s[0]
 fmul v2.4s,v2.4s,v1.4s
 str q2,[x0],16
 subs x2,x2,#4
 b.ne 1b
 ret

// Round accumulator * unit before applying each column scale.
.globl ORDERED
ORDERED:
1:
 ldr q1,[x1],16
 ldr q2,[x0]
 fmul v2.4s,v2.4s,v0.s[0]
 fmul v2.4s,v2.4s,v1.4s
 str q2,[x0],16
 subs x2,x2,#4
 b.ne 1b
 ret
