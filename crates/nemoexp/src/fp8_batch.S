#include "../../kernels-sys/csrc/oxe_asm_macros.h"
// x0 weights, x1 UE8M0 scales (unused for 16-bit), x2 input pointers,
// x3 positive block count, x4 output. Two independent vectors per token
// preserve native_dot's eight FP32 sums. No contraction or reassociation.
.text
.p2align 4
1:
    // E4M3FN -> binary16 exceptions indexed by (magnitude + 1) & 127.
    // NaN, zero, subnormals, then the first seven normals.
    .byte 0,0,0,0,0,0,0,0,0,0,128,0,128,0,128,0
    .byte 126,0,24,28,30,32,33,34,35,36,36,37,37,38,38,39

.macro accumulate ptr,lo,hi
    ldp q0,q1,[\ptr],#32
    fmul v0.4s,v30.4s,v0.4s
    fmul v1.4s,v31.4s,v1.4s
    fadd \lo,\lo,v0.4s
    fadd \hi,\hi,v1.4s
.endm
.macro group m
    accumulate x5,v8.4s,v9.4s
    accumulate x6,v10.4s,v11.4s
    accumulate x7,v12.4s,v13.4s
    accumulate x8,v14.4s,v15.4s
.if \m == 8
    accumulate x9,v16.4s,v17.4s
    accumulate x10,v18.4s,v19.4s
    accumulate x11,v20.4s,v21.4s
    accumulate x12,v22.4s,v23.4s
.endif
.endm
.macro expand m
    ldr q2,[x0],#16
    and v3.16b,v2.16b,v24.16b
    add v4.16b,v3.16b,v25.16b
    and v4.16b,v4.16b,v24.16b
    add v5.16b,v3.16b,v26.16b
    shl v3.16b,v3.16b,#7
    ushr v5.16b,v5.16b,#1
    tbx v3.16b,{v28.16b},v4.16b
    tbx v5.16b,{v29.16b},v4.16b
    bif v5.16b,v2.16b,v24.16b
    zip1 v6.16b,v3.16b,v5.16b
    zip2 v7.16b,v3.16b,v5.16b
    fcvtl v30.4s,v6.4h
    fcvtl2 v31.4s,v6.8h
    fmul v30.4s,v30.4s,v27.s[0]
    fmul v31.4s,v31.4s,v27.s[0]
    group \m
    fcvtl v30.4s,v7.4h
    fcvtl2 v31.4s,v7.8h
    fmul v30.4s,v30.4s,v27.s[0]
    fmul v31.4s,v31.4s,v27.s[0]
    group \m
.endm
.macro finish a,b
    mov s1,v\a\().s[1]
    mov s2,v\a\().s[2]
    mov s3,v\a\().s[3]
    mov s5,v\b\().s[1]
    mov s6,v\b\().s[2]
    mov s7,v\b\().s[3]
    fadd s0,s\a,s1
    fadd s0,s0,s2
    fadd s0,s0,s3
    fadd s0,s0,s\b
    fadd s0,s0,s5
    fadd s0,s0,s6
    fadd s0,s0,s7
    str s0,[x4],#4
.endm
.macro batch m,bits
    stp d8,d9,[sp,#-64]!
    stp d10,d11,[sp,#16]
    stp d12,d13,[sp,#32]
    stp d14,d15,[sp,#48]
    ldp x5,x6,[x2]
    ldp x7,x8,[x2,#16]
    movi v8.4s,#0
    movi v9.4s,#0
    movi v10.4s,#0
    movi v11.4s,#0
    movi v12.4s,#0
    movi v13.4s,#0
    movi v14.4s,#0
    movi v15.4s,#0
.if \m == 8
    ldp x9,x10,[x2,#32]
    ldp x11,x12,[x2,#48]
    movi v16.4s,#0
    movi v17.4s,#0
    movi v18.4s,#0
    movi v19.4s,#0
    movi v20.4s,#0
    movi v21.4s,#0
    movi v22.4s,#0
    movi v23.4s,#0
.endif
.if \bits == 8
    adr x13,1b
    ldp q28,q29,[x13]
    movi v24.16b,#127
    movi v25.16b,#1
    movi v26.16b,#64
    mov w14,#0x00400000
    mov w15,#0x7fc00000
2:
    prfm pldl1strm,[x0,#1024]
    ldrb w13,[x1],#1
    lsl w16,w13,#23
    cmp w13,#0
    csel w16,w14,w16,eq
    cmp w13,#255
    csel w16,w15,w16,eq
    fmov s27,w16
    expand \m
    expand \m
.else
2:
    prfm pldl1strm,[x0,#1024]
    ldr q2,[x0],#16
.if \bits == 16
    fcvtl v30.4s,v2.4h
    fcvtl2 v31.4s,v2.8h
.else
    shll v30.4s,v2.4h,#16
    shll2 v31.4s,v2.8h,#16
.endif
    group \m
.endif
    subs x3,x3,#1
    b.ne 2b
    finish 8,9
    finish 10,11
    finish 12,13
    finish 14,15
.if \m == 8
    finish 16,17
    finish 18,19
    finish 20,21
    finish 22,23
.endif
    ldp d14,d15,[sp,#48]
    ldp d12,d13,[sp,#32]
    ldp d10,d11,[sp,#16]
    ldp d8,d9,[sp],#64
    ret
.endm

.p2align 5
OXE_FUNC_BEGIN(nemo_batch_fp8_4)
OXE_SYM(nemo_batch_fp8_4):
    batch 4,8
OXE_FUNC_END(nemo_batch_fp8_4)

.p2align 5
OXE_FUNC_BEGIN(nemo_batch_fp8_8)
OXE_SYM(nemo_batch_fp8_8):
    batch 8,8
OXE_FUNC_END(nemo_batch_fp8_8)

.p2align 5
OXE_FUNC_BEGIN(nemo_batch_f16_8)
OXE_SYM(nemo_batch_f16_8):
    batch 8,16
OXE_FUNC_END(nemo_batch_f16_8)

.p2align 5
OXE_FUNC_BEGIN(nemo_batch_bf16_8)
OXE_SYM(nemo_batch_bf16_8):
    batch 8,0
OXE_FUNC_END(nemo_batch_bf16_8)
// Decode one token across four consecutive F16 rows. Share each
// activation load and keep four independent pairs of accumulators.
.macro half_row ptr,lo,hi
    ldr q2,[\ptr],#16
    fcvtl v3.4s,v2.4h
    fcvtl2 v4.4s,v2.8h
    fmul v3.4s,v3.4s,v0.4s
    fmul v4.4s,v4.4s,v1.4s
    fadd \lo,\lo,v3.4s
    fadd \hi,\hi,v4.4s
.endm
.p2align 5
OXE_FUNC_BEGIN(nemo_half_rows)
OXE_SYM(nemo_half_rows):
    add x5,x0,x2,lsl #4
    add x6,x5,x2,lsl #4
    add x7,x6,x2,lsl #4
    movi v16.4s,#0
    movi v17.4s,#0
    movi v18.4s,#0
    movi v19.4s,#0
    movi v20.4s,#0
    movi v21.4s,#0
    movi v22.4s,#0
    movi v23.4s,#0
3:
    ldp q0,q1,[x1],#32
    half_row x0,v16.4s,v17.4s
    half_row x5,v18.4s,v19.4s
    half_row x6,v20.4s,v21.4s
    half_row x7,v22.4s,v23.4s
    subs x2,x2,#1
    b.ne 3b
    mov x4,x3
    finish 16,17
    finish 18,19
    finish 20,21
    finish 22,23
    ret
OXE_FUNC_END(nemo_half_rows)
OXE_STACK_NOTE
