#include "../../kernels-sys/csrc/oxe_asm_macros.h"
// One weight row, T independent activation and destination pointers.
// x0 weights, x1 acts, x2 outputs, x3 row, x4 blocks, x5 T (1..8),
// x6 contraction flags (bit 0 scalar, bit 1 vector), x7 weight block bytes.
// x8..15 walk the columns. Only caller-saved registers are touched.
.text
.p2align 4
Liq_values:
    .byte -127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113

// Each operation takes column pointer, first/second accumulator, pointer offset.
.macro lanes op
    \op x8,16,24,0
    cmp x5,#1
    b.eq 9f
    \op x9,17,25,8
    cmp x5,#2
    b.eq 9f
    \op x10,18,26,16
    cmp x5,#3
    b.eq 9f
    \op x11,19,27,24
    cmp x5,#4
    b.eq 9f
    \op x12,20,28,32
    cmp x5,#5
    b.eq 9f
    \op x13,21,29,40
    cmp x5,#6
    b.eq 9f
    \op x14,22,30,48
    cmp x5,#7
    b.eq 9f
    \op x15,23,31,56
9:
.endm

.macro init_col ptr,a,b,off
    ldr \ptr,[x1,#\off]
    movi v\a\().4s,#0
    movi v\b\().4s,#0
.endm
.macro store_col ptr,a,b,off
    ldr x16,[x2,#\off]
    str s\a,[x16,x3,lsl #2]
.endm
.macro scalar_add a
    tbz x6,#0,7f
    fmadd s\a,s4,s5,s\a
    b 8f
7:  fmul s4,s4,s5
    fadd s\a,s\a,s4
8:
.endm

// IQ4_XS: accumulate scaled integer vectors over eight 32-value groups.
.macro iq_dot ptr,a,b,off
    ldp q4,q5,[\ptr],#32
    movi v6.4s,#0
    sdot v6.4s,v0.16b,v4.16b
    sdot v6.4s,v1.16b,v5.16b
    mla v\b\().4s,v6.4s,v2.s[0]
.endm
.macro iq_fold ptr,a,b,off
    sub \ptr,\ptr,#260
    ldr s5,[\ptr]
    add \ptr,\ptr,#292
    fmul s5,s5,s3
    addv s4,v\b\().4s
    scvtf s4,s4
    scalar_add \a
    movi v\b\().4s,#0
.endm
.macro iq_start ptr,a,b,off
    add \ptr,\ptr,#4
.endm

// Q4_0 / Q8_0: ggml keeps even and odd FP32 vector sums separate.
.macro load_weight
    ldr h2,[x0],#2
    fcvt s2,h2
    cmp x7,#34
    b.eq 5f
    ldr q1,[x0],#16
    movi v0.16b,#15
    and v0.16b,v0.16b,v1.16b
    ushr v1.16b,v1.16b,#4
    movi v3.16b,#8
    sub v0.16b,v0.16b,v3.16b
    sub v1.16b,v1.16b,v3.16b
    b 6f
5:  ldp q0,q1,[x0],#32
6:
.endm
.macro q_dot ptr
    ldr h5,[\ptr],#2
    ldp q6,q7,[\ptr],#32
    movi v4.4s,#0
    fcvt s5,h5
    sdot v4.4s,v0.16b,v6.16b
    sdot v4.4s,v1.16b,v7.16b
.endm
.macro q_acc ptr,acc
    q_dot \ptr
    fmul s5,s5,s2
    scvtf v4.4s,v4.4s
    tbz x6,#1,7f
    fmla v\acc\().4s,v4.4s,v5.s[0]
    b 8f
7:  fmul v4.4s,v4.4s,v5.s[0]
    fadd v\acc\().4s,v\acc\().4s,v4.4s
8:
.endm
.macro even_col ptr,a,b,off
    q_acc \ptr,\a
.endm
.macro odd_col ptr,a,b,off
    q_acc \ptr,\b
.endm
.macro reduce_col ptr,a,b,off
    faddp v\a\().4s,v\a\().4s,v\b\().4s
    faddp v\a\().4s,v\a\().4s,v\a\().4s
    faddp s\a,v\a\().2s
.endm
.macro tail_col ptr,a,b,off
    q_dot \ptr
    addv s4,v4.4s
    scvtf s4,s4
    // Q4 multiplies the integer sum by d_w first. Q8 combines scales first.
    cmp x7,#34
    b.eq 5f
    fmul s4,s4,s2
    b 6f
5:  fmul s5,s5,s2
6:  scalar_add \a
.endm

.p2align 5
OXE_FUNC_BEGIN(fg_mtp_raw)
OXE_SYM(fg_mtp_raw):
    lanes init_col
    cmp x7,#136
    b.ne Lpairs
    adr x16,Liq_values
    ldr q7,[x16]
Lblock:
    lanes iq_start
    ldr h3,[x0],#2
    ldrh w17,[x0],#2
    ldr w1,[x0],#4
    fcvt s3,h3
    mov w16,#8
Lgroup:
    ldr q1,[x0],#16
    movi v0.16b,#15
    and v0.16b,v0.16b,v1.16b
    ushr v1.16b,v1.16b,#4
    tbl v0.16b,{v7.16b},v0.16b
    tbl v1.16b,{v7.16b},v1.16b
    and w7,w1,#15
    bfi w7,w17,#4,#2
    sub w7,w7,#32
    fmov s2,w7
    lsr w1,w1,#4
    lsr w17,w17,#2
    lanes iq_dot
    subs w16,w16,#1
    b.ne Lgroup
    lanes iq_fold
    subs x4,x4,#1
    b.ne Lblock
    b Lstore
Lpairs:
    cmp x4,#2
    b.lo Lreduce
    load_weight
    lanes even_col
    load_weight
    lanes odd_col
    sub x4,x4,#2
    b Lpairs
Lreduce:
    lanes reduce_col
    cbz x4,Lstore
    load_weight
    lanes tail_col
Lstore:
    lanes store_col
    ret
OXE_FUNC_END(fg_mtp_raw)
OXE_STACK_NOTE
