#if defined(__linux__) && defined(__ARM_FEATURE_MATMUL_INT8) && !defined(KERNELS_SYS_APPLE_LINUX) && !defined(WAVE14_TRIAL) && !defined(WAVE14_VERIFY)
#define OXE_DECODE_PAIR ldp
#define OXE_DECODE_PREFETCH pldl1keep
#else
#define OXE_DECODE_PAIR ldnp
#define OXE_DECODE_PREFETCH pldl1strm
#endif
#include "oxe_asm_macros.h"
// One packed Q4_K block. x0 codes, x1 paired Q8 tiles, x2 scales,
// x3 acc[p][q][4], x4 duplicated weight deltas, x5 activation deltas.
// Each pair load covers adjacent q. Four dot chains per token pair stay
// live across the four k steps. The caller applies the minimum once.
.text
.macro narrow_dot p,a,b,c,d
.if \p < pairs
    ldp q12,q13,[x6],32
    smmla v\a\().4s,v8.16b,v12.16b
    smmla v\b\().4s,v9.16b,v13.16b
    smmla v\c\().4s,v10.16b,v12.16b
    smmla v\d\().4s,v11.16b,v13.16b
.endif
.endm

.macro narrow_fold p,a,b,acc
.if \p < pairs
    ldr q12,[x5,#(16*\p)]
    mul v\a\().4s,v\a\().4s,v8.4s
    mul v\b\().4s,v\b\().4s,v9.4s
    fmul v12.4s,v12.4s,v10.4s
    scvtf v\a\().4s,v\a\().4s
    scvtf v\b\().4s,v\b\().4s
    fmla v\acc\().4s,v12.4s,v\a\().4s
    fmla v\acc\().4s,v12.4s,v\b\().4s
.endif
.endm

.macro narrow_acc op
    \op q0,q1,[x3]
.if pairs >= 2
    \op q2,q3,[x3,#64]
.endif
.if pairs >= 3
    \op q4,q5,[x3,#128]
.endif
.if pairs >= 4
    \op q6,q7,[x3,#192]
.endif
.endm

.macro narrow name,np
.set pairs,\np
.p2align 5
OXE_FUNC_BEGIN(\name)
OXE_SYM(\name):
    stp d8,d9,[sp,#-64]!
    stp d10,d11,[sp,#16]
    stp d12,d13,[sp,#32]
    stp d14,d15,[sp,#48]
    movi v14.16b,#15
    prfm OXE_DECODE_PREFETCH,[x0,#1024]
    prfm OXE_DECODE_PREFETCH,[x0,#1152]
    mov w11,#2
1:  narrow_acc ldp
    mov x6,x1
    mov x7,x2
    mov x9,x0
    mov w8,#4
2:
.if pairs >= 1
    movi v16.4s,#0
    movi v17.4s,#0
    movi v18.4s,#0
    movi v19.4s,#0
.endif
.if pairs >= 2
    movi v20.4s,#0
    movi v21.4s,#0
    movi v22.4s,#0
    movi v23.4s,#0
.endif
.if pairs >= 3
    movi v24.4s,#0
    movi v25.4s,#0
    movi v26.4s,#0
    movi v27.4s,#0
.endif
.if pairs >= 4
    movi v28.4s,#0
    movi v29.4s,#0
    movi v30.4s,#0
    movi v31.4s,#0
.endif
    .rept 4
    OXE_DECODE_PAIR q9,q11,[x9]
    add x9,x9,#64
    and v8.16b,v9.16b,v14.16b
    and v10.16b,v11.16b,v14.16b
    ushr v9.16b,v9.16b,#4
    ushr v11.16b,v11.16b,#4
    narrow_dot 0,16,17,18,19
    narrow_dot 1,20,21,22,23
    narrow_dot 2,24,25,26,27
    narrow_dot 3,28,29,30,31
    .endr
    ldr q11,[x7]
    ldr q10,[x4]
    sshll v8.4s,v11.4h,#0
    sshll2 v9.4s,v11.8h,#0
    narrow_fold 0,16,17,0
    narrow_fold 1,20,21,2
    narrow_fold 2,24,25,4
    narrow_fold 3,28,29,6
    ldr q11,[x7,#64]
    ldr q10,[x4,#16]
    add x7,x7,#16
    sshll v8.4s,v11.4h,#0
    sshll2 v9.4s,v11.8h,#0
    narrow_fold 0,18,19,1
    narrow_fold 1,22,23,3
    narrow_fold 2,26,27,5
    narrow_fold 3,30,31,7
    subs w8,w8,#1
    b.ne 2b
    narrow_acc stp
    add x0,x0,#32
    add x2,x2,#128
    add x3,x3,#32
    add x4,x4,#32
    subs w11,w11,#1
    b.ne 1b
    ldp d10,d11,[sp,#16]
    ldp d12,d13,[sp,#32]
    ldp d14,d15,[sp,#48]
    ldp d8,d9,[sp],#64
    ret
OXE_FUNC_END(\name)
.endm
narrow oxe_q4k_narrow1,1
narrow oxe_q4k_narrow2,2
narrow oxe_q4k_narrow3,3
narrow oxe_q4k_narrow4,4
OXE_STACK_NOTE

#undef OXE_DECODE_PAIR
#undef OXE_DECODE_PREFETCH
