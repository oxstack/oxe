#include "../../kernels-sys/csrc/oxe_asm_macros.h"

// One raw weight row, T=2..8 Q8_K columns. x0 weights, x1 activations,
// x2 activation byte stride, x3 output, x4 output byte stride, x5 blocks,
// x6 T, x7 fold (0/1 Q4_K, 2/3/4 Q5_K). No padded token reads.
// v16..23 hold integer dots, v24..31 the ordered FP32 block sums.
.text
.macro lanes op
    \op 16,24
    \op 17,25
    cmp x6,2
    b.eq 9f
    \op 18,26
    cmp x6,3
    b.eq 9f
    \op 19,27
    cmp x6,4
    b.eq 9f
    \op 20,28
    cmp x6,5
    b.eq 9f
    \op 21,29
    cmp x6,6
    b.eq 9f
    \op 22,30
    cmp x6,7
    b.eq 9f
    \op 23,31
9:
.endm

.macro dot_pair acc,sum
    ldp q4,q5,[x8]
    movi v6.4s,0
    movi v7.4s,0
    sdot v6.4s,v0.16b,v4.16b
    sdot v6.4s,v1.16b,v5.16b
    ldp q4,q5,[x8,32]
    add x8,x8,x2
    sdot v7.4s,v2.16b,v4.16b
    sdot v7.4s,v3.16b,v5.16b
    mla v\acc\().4s,v6.4s,v10.s[0]
    mla v\acc\().4s,v7.4s,v10.s[1]
.endm

.macro finish acc,sum
    add x9,x8,260
    ldr s2,[x8]
    ldp q0,q1,[x9]
    add x8,x8,x2
    addv s3,v\acc\().4s
    addp v0.8h,v0.8h,v1.8h
    smull v1.4s,v0.4h,v11.4h
    smlal2 v1.4s,v0.8h,v11.8h
    fmul v2.2s,v15.2s,v2.s[0]
    addv s1,v1.4s
    scvtf s3,s3
    dup s4,v2.s[1]
    scvtf s1,s1
    // Q4 subtracts the min from the running sum before adding the dot.
    // Q5 forms a block difference first. Match the linked FMA contraction.
    cmp x7,1
    b.hi 5f
    b.eq 4f
    fmsub s\sum,s4,s1,s\sum
    fmadd s\sum,s2,s3,s\sum
    b 8f
4:
    fmul s4,s4,s1
    fmul s2,s2,s3
    fsub s\sum,s\sum,s4
    fadd s\sum,s\sum,s2
    b 8f
5:
    cmp x7,3
    b.hs 6f
    fmul s4,s4,s1
    fnmsub s2,s2,s3,s4
    b 7f
6:
    fmul s2,s2,s3
    b.ne 3f
    fmsub s2,s4,s1,s2
    b 7f
3:
    fmul s4,s4,s1
    fsub s2,s2,s4
7:
    fadd s\sum,s\sum,s2
8:
.endm

.macro emit acc,sum
    str s\sum,[x3]
    add x3,x3,x4
.endm

.p2align 4
OXE_FUNC_BEGIN(fg_mtp_q45)
OXE_SYM(fg_mtp_q45):
    stp d8,d9,[sp,-64]!
    stp d10,d11,[sp,16]
    stp d12,d13,[sp,32]
    stp d14,d15,[sp,48]
    movi v12.16b,15
    .irp reg,24,25,26,27,28,29,30,31
        movi v\reg\().4s,0
    .endr
1:
    // Load the 16-byte header once. Bytes 4..11 contain the first
    // four scales/minima and the upper two bits of the last four.
    ldr q0,[x0],16
    fcvtl v15.4s,v0.4h
    ext v1.16b,v0.16b,v0.16b,4
    dup v2.2s,v0.s[3]
    ushr v3.8b,v2.8b,4
    and v2.8b,v2.8b,v12.8b
    zip1 v2.2s,v2.2s,v3.2s
    ushr v3.8b,v1.8b,6
    shl v3.8b,v3.8b,4
    orr v2.8b,v2.8b,v3.8b
    movi v3.8b,63
    and v1.8b,v1.8b,v3.8b
    zip1 v4.2s,v1.2s,v2.2s
    zip2 v5.2s,v1.2s,v2.2s
    ushll v13.8h,v4.8b,0
    ushll v11.8h,v5.8b,0
    cmp x7,2
    b.lo 2f
    ldp q8,q9,[x0],32
2:
    .irp reg,16,17,18,19,20,21,22,23
        movi v\reg\().4s,0
    .endr
    add x10,x1,4
    mov x11,4
0:
    ldp q4,q5,[x0],32
    and v0.16b,v4.16b,v12.16b
    and v1.16b,v5.16b,v12.16b
    ushr v2.16b,v4.16b,4
    ushr v3.16b,v5.16b,4
    cmp x7,2
    b.lo 3f
    // Shift each successive pair of high bits into bit 4.
    shl v6.16b,v8.16b,4
    shl v7.16b,v9.16b,4
    movi v14.16b,16
    bit v0.16b,v6.16b,v14.16b
    bit v1.16b,v7.16b,v14.16b
    shl v6.16b,v8.16b,3
    shl v7.16b,v9.16b,3
    bit v2.16b,v6.16b,v14.16b
    bit v3.16b,v7.16b,v14.16b
    ushr v8.16b,v8.16b,2
    ushr v9.16b,v9.16b,2
3:
    ushll v10.4s,v13.4h,0
    ext v13.16b,v13.16b,v13.16b,4
    mov x8,x10
    lanes dot_pair
    add x10,x10,64
    subs x11,x11,1
    b.ne 0b
    mov x8,x1
    lanes finish
    add x1,x1,292
    subs x5,x5,1
    b.ne 1b
    lanes emit
    ldp d14,d15,[sp,48]
    ldp d12,d13,[sp,32]
    ldp d10,d11,[sp,16]
    ldp d8,d9,[sp],64
    ret
OXE_FUNC_END(fg_mtp_q45)
OXE_STACK_NOTE
