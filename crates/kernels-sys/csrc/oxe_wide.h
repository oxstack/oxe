#include "oxe_asm_macros.h"
// x0 packed groups, x1 paired activations, x2 repeated activation deltas,
// x3 split sums (Q4 only), w4 blocks, w5 groups, x6 output pointers, w7 lanes.
// x8 output byte offset. Q6 also reserves up to 512 bytes for the FP32 fold.
.macro wide_begin name,np,tail
.set pairs,\np
.set odd,\tail
.p2align 5
OXE_FUNC_BEGIN(\name)
OXE_SYM(\name):
    stp d8,d9,[sp,#-64]!
    stp d10,d11,[sp,#16]
    stp d12,d13,[sp,#32]
    stp d14,d15,[sp,#48]
    mov x8,#0
.endm

.macro wide_finish name
    ldp d10,d11,[sp,#16]
    ldp d12,d13,[sp,#32]
    ldp d14,d15,[sp,#48]
    ldp d8,d9,[sp],#64
    ret
OXE_FUNC_END(\name)
.endm
.macro emit4 p,a,b
.if \p < pairs
    ldr x11,[x6,#(16*\p)]
    uzp1 v8.4s,v\a\().4s,v\b\().4s
    str q8,[x11,x8]
.if !odd || (\p != pairs-1)
    ldr x11,[x6,#(16*\p+8)]
    uzp2 v9.4s,v\a\().4s,v\b\().4s
    str q9,[x11,x8]
.endif
.endif
.endm
