#define CPM5_FIXED
#include "oxe_wave13_ldnp.S"
.set rows,4
asymmetric oxe_cpm5_down_q4k_k512_1,4,1
six oxe_cpm5_down_q6k_k512_1,1

// Same pair ABI as Wave 8. Each accumulator holds two rows x two tokens.
.macro pair6 shift
    ldr q22,[x8],#16
    ldr q23,[x9],#16
    movi v0.4s,#0
    movi v1.4s,#0
    movi v2.4s,#0
    movi v3.4s,#0
    movi v4.4s,#0
    movi v5.4s,#0
    movi v6.4s,#0
    movi v7.4s,#0
    sixpair 0,\shift,0,1,4,5,0,0,1
    sixpair 32,\shift,2,3,6,7,0,0,1
    ldr q22,[x8],#16
    ldr q23,[x9],#16
    sixpair 64,\shift,0,1,4,5,0,0,1
    sixpair 96,\shift,2,3,6,7,0,0,1
    ldr d16,[x11],#8
    ldr d17,[x11,#24]
    sshll v16.8h,v16.8b,#0
    zip1 v18.8h,v16.8h,v16.8h
    zip2 v19.8h,v16.8h,v16.8h
    sshll v20.4s,v18.4h,#0
    sshll2 v21.4s,v18.8h,#0
    sshll v22.4s,v19.4h,#0
    sshll2 v23.4s,v19.8h,#0
    mla v12.4s,v0.4s,v20.4s
    mla v13.4s,v1.4s,v21.4s
    mla v14.4s,v2.4s,v22.4s
    mla v15.4s,v3.4s,v23.4s
    sshll v17.8h,v17.8b,#0
    zip1 v18.8h,v17.8h,v17.8h
    zip2 v19.8h,v17.8h,v17.8h
    sshll v20.4s,v18.4h,#0
    sshll2 v21.4s,v18.8h,#0
    sshll v22.4s,v19.4h,#0
    sshll2 v23.4s,v19.8h,#0
    mla v12.4s,v4.4s,v20.4s
    mla v13.4s,v5.4s,v21.4s
    mla v14.4s,v6.4s,v22.4s
    mla v15.4s,v7.4s,v23.4s
    add x6,x6,#128
    add x7,x7,#128
.endm

.macro down6_2 name
OXE_FUNC_BEGIN(\name)
OXE_SYM(\name):
    stp d8,d9,[sp,#-64]!
    stp d10,d11,[sp,#16]
    stp d12,d13,[sp,#32]
    stp d14,d15,[sp,#48]
    movi v31.16b,#170
    movi v30.16b,#252
1:
    mov x8,x1
    mov x10,x2
    movi v8.4s,#0
    movi v9.4s,#0
    movi v10.4s,#0
    movi v11.4s,#0
    mov w12,#2
2:
    add x6,x0,#144
    add x7,x0,#1168
    add x9,x8,#128
    add x11,x0,#16
    movi v12.4s,#0
    movi v13.4s,#0
    movi v14.4s,#0
    movi v15.4s,#0
    mov w13,#2
3:
    pair6 0
    pair6 0
    sub x7,x7,#256
    pair6 2
    pair6 2
    add x8,x8,#128
    add x9,x9,#128
    add x11,x11,#32
    subs w13,w13,#1
    b.ne 3b
    ldr q0,[x0]
    ld1r {v1.2d},[x10]
    fcvtl v2.4s,v0.4h
    fcvtl2 v3.4s,v0.8h
    zip1 v4.4s,v2.4s,v2.4s
    zip2 v5.4s,v2.4s,v2.4s
    zip1 v6.4s,v3.4s,v3.4s
    zip2 v7.4s,v3.4s,v3.4s
    scale6 4,12,8
    scale6 5,13,9
    scale6 6,14,10
    scale6 7,15,11
    add x0,x0,#1680
    add x10,x10,#40
    subs w12,w12,#1
    b.ne 2b
    uzp1 v0.4s,v8.4s,v9.4s
    uzp1 v1.4s,v10.4s,v11.4s
    uzp2 v2.4s,v8.4s,v9.4s
    uzp2 v3.4s,v10.4s,v11.4s
    stp q0,q1,[x3],#32
    stp q2,q3,[x4],#32
    subs w5,w5,#1
    b.ne 1b
    ldp d10,d11,[sp,#16]
    ldp d12,d13,[sp,#32]
    ldp d14,d15,[sp,#48]
    ldp d8,d9,[sp],#64
    ret
OXE_FUNC_END(\name)
.endm
.macro scale6 a,b,c
    fmul v\a\().4s,v\a\().4s,v1.4s
    scvtf v\b\().4s,v\b\().4s,#2
    fmul v\b\().4s,v\b\().4s,v\a\().4s
    fadd v\c\().4s,v\c\().4s,v\b\().4s
.endm
down6_2 oxe_cpm5_down_q6k_k512_2

// More than one pair: amortize the unpack across independent SMMLAs.
// Process two rows at a time, retaining the first block's FP32 results
// in v8..15 until the second block's integer reduction is complete.
.macro accumulate6 sum
    ldp q24,q25,[x13]
    ldp q26,q27,[x13,#128]
    movi v16.4s,#0
    movi v17.4s,#0
    smmla v16.4s,v20.16b,v24.16b
    smmla v17.4s,v22.16b,v26.16b
    smmla v16.4s,v21.16b,v25.16b
    smmla v17.4s,v23.16b,v27.16b
    add x13,x13,#1104
    mla v\sum\().4s,v16.4s,v18.4s
    mla v\sum\().4s,v17.4s,v19.4s
.endm

.macro finish6 sum,acc
    ld1r {v17.2d},[x13]
    add x13,x13,#1104
    scvtf v\sum\().4s,v\sum\().4s,#2
    fmul v17.4s,v17.4s,v16.4s
    fmul v\sum\().4s,v\sum\().4s,v17.4s
    fadd v\acc\().4s,v\acc\().4s,v\sum\().4s
.endm

.macro save_pair acc
    ldp x14,x15,[x13],#16
    uzp1 v16.4s,v\acc\().4s,v\acc\().4s
    uzp2 v17.4s,v\acc\().4s,v\acc\().4s
    str d16,[x14,x3]
    str d17,[x15,x3]
.endm

.macro wide6 np
.p2align 5
.Lwide6_\np:
    stp d8,d9,[sp,#-64]!
    stp d10,d11,[sp,#16]
    stp d12,d13,[sp,#32]
    stp d14,d15,[sp,#48]
    movi v31.16b,#170
    movi v30.16b,#252
    movi v29.16b,#0
    movi v28.16b,#1
    zip1 v29.2d,v29.2d,v28.2d
    mov w4,#8
1:
    mov x5,#0
2:
    mov x6,x0
    mov x7,x1
    mov x8,#0
    movi v8.4s,#0
    movi v9.4s,#0
.if \np >= 4
    movi v10.4s,#0
    movi v11.4s,#0
.endif
.if \np == 8
    movi v12.4s,#0
    movi v13.4s,#0
    movi v14.4s,#0
    movi v15.4s,#0
.endif
3:
    add x9,x6,x5,lsl #3
    add x9,x9,#144
    add x10,x9,#1024
    add x11,x6,x5
    add x11,x11,#16
    movi v0.4s,#0
    movi v1.4s,#0
.if \np >= 4
    movi v2.4s,#0
    movi v3.4s,#0
.endif
.if \np == 8
    movi v4.4s,#0
    movi v5.4s,#0
    movi v6.4s,#0
    movi v7.4s,#0
.endif
    mov x12,x7
    mov w14,#2
4:
    mov w15,#4
5:
    ldr q24,[x9]
    ldr q25,[x9,#64]
    ldr q26,[x10]
    ldr q27,[x10,#64]
    ldr h18,[x11]
    ldr h19,[x11,#32]
    eor v26.16b,v26.16b,v31.16b
    eor v27.16b,v27.16b,v31.16b
    tbl v18.16b,{v18.16b},v29.16b
    tbl v19.16b,{v19.16b},v29.16b
    shl v20.16b,v24.16b,#2
    shl v21.16b,v25.16b,#2
    sshr v18.4s,v18.4s,#24
    sshr v19.4s,v19.4s,#24
    cmp w15,#2
    b.le 6f
    sli v20.16b,v26.16b,#6
    sli v21.16b,v27.16b,#6
    shl v22.16b,v26.16b,#2
    shl v23.16b,v27.16b,#2
    b 7f
6:
    ushr v28.16b,v26.16b,#2
    sli v20.16b,v28.16b,#6
    ushr v28.16b,v27.16b,#2
    sli v21.16b,v28.16b,#6
    mov v22.16b,v26.16b
    mov v23.16b,v27.16b
7:
    sri v22.16b,v24.16b,#2
    sri v23.16b,v25.16b,#2
    and v22.16b,v22.16b,v30.16b
    and v23.16b,v23.16b,v30.16b
    mov x13,x12
    accumulate6 0
    accumulate6 1
.if \np >= 4
    accumulate6 2
    accumulate6 3
.endif
.if \np == 8
    accumulate6 4
    accumulate6 5
    accumulate6 6
    accumulate6 7
.endif
    add x9,x9,#128
    add x10,x10,#128
    add x11,x11,#8
    add x12,x12,#32
    subs w15,w15,#1
    b.eq 8f
    cmp w15,#2
    b.ne 5b
    sub x10,x10,#256
    b 5b
8:
    add x11,x11,#32
    add x12,x12,#128
    subs w14,w14,#1
    b.ne 4b
    add x13,x6,x5,lsl #1
    ldr s16,[x13]
    fcvtl v16.4s,v16.4h
    zip1 v16.4s,v16.4s,v16.4s
    add x13,x1,#1024
    add x13,x13,x8
    finish6 0,8
    finish6 1,9
.if \np >= 4
    finish6 2,10
    finish6 3,11
.endif
.if \np == 8
    finish6 4,12
    finish6 5,13
    finish6 6,14
    finish6 7,15
.endif
    add x6,x6,#1680
    add x7,x7,#512
    add x8,x8,#40
    cmp x8,#80
    b.lo 3b
    mov x13,x2
    save_pair 8
    save_pair 9
.if \np >= 4
    save_pair 10
    save_pair 11
.endif
.if \np == 8
    save_pair 12
    save_pair 13
    save_pair 14
    save_pair 15
.endif
    add x3,x3,#8
    add x5,x5,#2
    cmp x5,#8
    b.lo 2b
    add x0,x0,#3360
    subs w4,w4,#1
    b.ne 1b
    ldp d10,d11,[sp,#16]
    ldp d12,d13,[sp,#32]
    ldp d14,d15,[sp,#48]
    ldp d8,d9,[sp],#64
    ret
.endm
wide6 2
wide6 4
wide6 8

// Q4_K: each loaded weight feeds up to four pairs before advancing.
// Keep both nibble dots, block bias, FP32 scale and ordered result live.
.macro four_dot lo,hi
    ldp q28,q29,[x13]
    ldp q30,q31,[x13,#64]
    movi v\lo\().4s,#0
    movi v\hi\().4s,#0
    smmla v\lo\().4s,v20.16b,v28.16b
    smmla v\hi\().4s,v24.16b,v30.16b
    smmla v\lo\().4s,v21.16b,v29.16b
    smmla v\hi\().4s,v25.16b,v31.16b
    ldp q28,q29,[x13,#32]
    ldp q30,q31,[x13,#96]
    add x13,x13,#1104
    smmla v\lo\().4s,v22.16b,v28.16b
    smmla v\hi\().4s,v26.16b,v30.16b
    smmla v\lo\().4s,v23.16b,v29.16b
    smmla v\hi\().4s,v27.16b,v31.16b
.endm

.macro four_scale bias,scale
    ld1r {v28.2d},[x13]
    add x13,x13,#1104
    movi v\bias\().4s,#0
    fmul v\scale\().4s,v28.4s,v29.4s
.endm

.macro four_fold lo,hi,bias,scale,acc
    ldr d28,[x13]
    add x13,x13,#1104
    mul v\lo\().4s,v\lo\().4s,v20.4s
    mul v\hi\().4s,v\hi\().4s,v21.4s
    zip1 v29.2s,v28.2s,v28.2s
    zip2 v30.2s,v28.2s,v28.2s
    scvtf v\lo\().4s,v\lo\().4s
    scvtf v\hi\().4s,v\hi\().4s
    smlal v\bias\().4s,v22.4h,v29.4h
    smlal v\bias\().4s,v23.4h,v30.4h
    fmla v\acc\().4s,v\scale\().4s,v\lo\().4s
    fmla v\acc\().4s,v\scale\().4s,v\hi\().4s
.endm

.macro four_bias bias,acc
    ld1r {v28.2d},[x13]
    add x13,x13,#1104
    scvtf v\bias\().4s,v\bias\().4s
    fmul v28.4s,v28.4s,v29.4s
    fmul v\bias\().4s,v\bias\().4s,v28.4s
    fsub v\acc\().4s,v\acc\().4s,v\bias\().4s
.endm

.macro wide4 np
.p2align 5
.Lwide4_\np:
    stp d8,d9,[sp,#-64]!
    stp d10,d11,[sp,#16]
    stp d12,d13,[sp,#32]
    stp d14,d15,[sp,#48]
    sub sp,sp,#256
    mov w4,#8
1:
    // Decode the 16 scale/min records once per panel for all four row pairs.
    mov x16,sp
    add x11,x0,#32
    adr x13,.Ltables
    ldp q26,q27,[x13]
    ldr q28,[x13,#32]
    movi v31.16b,#63
    mov w17,#8
5:
    ldr q24,[x11]
    ldr d25,[x11,#16]
    add x11,x11,#24
    tbl v29.16b,{v24.16b,v25.16b},v26.16b
    tbl v30.16b,{v24.16b,v25.16b},v27.16b
    ushr v24.16b,v29.16b,#6
    ushl v30.16b,v30.16b,v28.16b
    and v29.16b,v29.16b,v31.16b
    sli v30.16b,v24.16b,#4
    trn1 v24.4s,v29.4s,v30.4s
    trn2 v25.4s,v29.4s,v30.4s
    stp q24,q25,[x16],#32
    subs w17,w17,#1
    b.eq 6f
    cmp w17,#4
    b.ne 5b
    add x11,x11,#1056
    b 5b
6:
    mov x5,#0
2:
    mov x6,x0
    mov x7,x1
    mov x11,sp
    add x12,x1,#1024
    movi v8.4s,#0
    movi v9.4s,#0
    movi v10.4s,#0
    movi v11.4s,#0
    mov w14,#2
3:
    add x8,x6,x5,lsl #3
    add x8,x8,#128
    add x9,x6,x5,lsl #1
    add x10,x12,#8
    ldr s29,[x9]
    fcvtl v29.4s,v29.4h
    zip1 v29.4s,v29.4s,v29.4s
    mov x13,x12
    four_scale 0,12
    four_scale 1,13
.if \np == 4
    four_scale 2,14
    four_scale 3,15
.endif
    mov w15,#4
4:
    ldr q24,[x8]
    ldr q25,[x8,#64]
    ldr q26,[x8,#128]
    ldr q27,[x8,#192]
    movi v28.16b,#15
    and v20.16b,v24.16b,v28.16b
    and v21.16b,v25.16b,v28.16b
    and v22.16b,v26.16b,v28.16b
    and v23.16b,v27.16b,v28.16b
    ushr v24.16b,v24.16b,#4
    ushr v25.16b,v25.16b,#4
    ushr v26.16b,v26.16b,#4
    ushr v27.16b,v27.16b,#4
    mov x13,x7
    four_dot 4,16
    four_dot 5,17
.if \np == 4
    four_dot 6,18
    four_dot 7,19
.endif
    ldp q24,q25,[x11],#32
    dup v26.16b,w5
    adr x13,.Lselect_pair
    ldr q27,[x13]
    add v26.16b,v26.16b,v27.16b
    tbl v20.16b,{v24.16b},v26.16b
    tbl v22.16b,{v25.16b},v26.16b
    ushll v20.8h,v20.8b,#0
    ushll v22.8h,v22.8b,#0
    ext v23.16b,v22.16b,v22.16b,#8
    ushll2 v21.4s,v20.8h,#0
    ushll v20.4s,v20.4h,#0
    mov x13,x10
    four_fold 4,16,0,12,8
    four_fold 5,17,1,13,9
.if \np == 4
    four_fold 6,18,2,14,10
    four_fold 7,19,3,15,11
.endif
    add x10,x10,#8
    add x7,x7,#128
    add x8,x8,#256
    subs w15,w15,#1
    b.ne 4b
    ldr s29,[x9,#16]
    fcvtl v29.4s,v29.4h
    zip1 v29.4s,v29.4s,v29.4s
    mov x13,x12
    four_bias 0,8
    four_bias 1,9
.if \np == 4
    four_bias 2,10
    four_bias 3,11
.endif
    add x6,x6,#1152
    add x12,x12,#40
    subs w14,w14,#1
    b.ne 3b
    mov x13,x2
    save_pair 8
    save_pair 9
.if \np == 4
    save_pair 10
    save_pair 11
.endif
    add x3,x3,#8
    add x5,x5,#2
    cmp x5,#8
    b.lo 2b
    add x0,x0,#2304
    subs w4,w4,#1
    b.ne 1b
    add sp,sp,#256
    ldp d10,d11,[sp,#16]
    ldp d12,d13,[sp,#32]
    ldp d14,d15,[sp,#48]
    ldp d8,d9,[sp],#64
    ret
.endm
.Lselect_pair:
.byte 0,0,1,1,8,8,9,9,0,0,1,1,8,8,9,9
wide4 2
wide4 4

// Pack each pair once, then reuse a small panel tile across all pairs.
// x0 panels, x1 Q8_K pointers, x2 destination pointers, x3 lanes.
.macro multi name,pair,single,stride,bits
OXE_FUNC_BEGIN(\name)
OXE_SYM(\name):
    stp x29,x30,[sp,#-80]!
    mov x29,sp
    stp x19,x20,[sp,#16]
    stp x21,x22,[sp,#32]
    stp x23,x24,[sp,#48]
    stp x25,x26,[sp,#64]
    mov x19,x0
    mov x20,x1
    mov x21,x2
    and x22,x3,#-2
    mov x23,x3
    mov x4,#552
    mul x4,x22,x4
    sub sp,sp,x4
    mov x4,sp
    mov x5,#0
1:
    add x6,x20,x5,lsl #3
    ldp x7,x8,[x6]
    add x9,x4,#1024
    mov w10,#2
2:
    ldr s0,[x7],#4
    ldr s1,[x8],#4
    stp s0,s1,[x9],#8
    mov w11,#8
3:
    ldp q0,q1,[x7],#32
    ldp q2,q3,[x8],#32
    zip1 v4.2d,v0.2d,v2.2d
    zip2 v5.2d,v0.2d,v2.2d
    zip1 v6.2d,v1.2d,v3.2d
    zip2 v7.2d,v1.2d,v3.2d
    stp q4,q5,[x4],#32
    stp q6,q7,[x4],#32
    subs w11,w11,#1
    b.ne 3b
    ldp q0,q1,[x7],#32
    ldp q2,q3,[x8],#32
    addp v0.8h,v0.8h,v1.8h
    addp v2.8h,v2.8h,v3.8h
    zip1 v4.8h,v0.8h,v2.8h
    zip2 v5.8h,v0.8h,v2.8h
    stp q4,q5,[x9],#32
    subs w10,w10,#1
    b.ne 2b
    mov x4,x9
    add x5,x5,#2
    cmp x5,x22
    b.lo 1b
    mov x24,#0
4:
    mov x25,#0
    mov x26,sp
5:
    mov x0,x19
    mov x1,x26
    sub x6,x22,x25
    add x2,x21,x25,lsl #3
    mov x3,x24
 .if \bits == 6
    cmp x6,#16
    b.ne 7f
    bl .Lwide\bits\()_8
    mov x25,#16
    b 9f
7:
 .endif
    cmp x6,#8
    b.lo 8f
    bl .Lwide\bits\()_4
    add x26,x26,#4096
    add x26,x26,#320
    add x25,x25,#8
    b 9f
8:
    cmp x6,#4
    b.lo 6f
    bl .Lwide\bits\()_2
    add x26,x26,#2208
    add x25,x25,#4
    b 9f
6:
    add x2,x26,#1024
    add x6,x21,x25,lsl #3
    ldp x3,x4,[x6]
    add x3,x3,x24
    add x4,x4,x24
    mov w5,#8
    bl OXE_SYM(\pair)
    add x26,x26,#1104
    add x25,x25,#2
9:
    cmp x25,x22
    b.lo 5b
    cmp x22,x23
    b.eq 6f
    mov x0,x19
    ldr x1,[x20,x22,lsl #3]
    ldr x2,[x21,x22,lsl #3]
    add x2,x2,x24
    mov w3,#8
    bl OXE_SYM(\single)
6:
    mov x6,#(\stride*16)
    add x19,x19,x6
    add x24,x24,#256
    cmp x24,#8192
    b.lo 4b
    mov sp,x29
    ldp x19,x20,[sp,#16]
    ldp x21,x22,[sp,#32]
    ldp x23,x24,[sp,#48]
    ldp x25,x26,[sp,#64]
    ldp x29,x30,[sp],#80
    ret
OXE_FUNC_END(\name)
.endm
// Wave 8 is a fast-only symbol in the Darwin CPU variant archive.
#ifdef __APPLE__
#define CPM5_PAIR4 oxe_ggml_cpp_v86_oxe_w8_down2
#else
#define CPM5_PAIR4 oxe_w8_down2
#endif
multi oxe_cpm5_down_q4k_k512_np,CPM5_PAIR4,oxe_cpm5_down_q4k_k512_1,1152,4
multi oxe_cpm5_down_q6k_k512_np,oxe_cpm5_down_q6k_k512_2,oxe_cpm5_down_q6k_k512_1,1680,6

// x0 gate, x1 up, x2 down, x3 input table, x4 output table.
// Keep the packed intermediate inside the frame across both calls.
.macro whole name,down,lanes,pair=0,gu4=oxe_w13_gu4
OXE_FUNC_BEGIN(\name)
OXE_SYM(\name):
    stp x29,x30,[sp,#-32]!
    mov x29,sp
    stp x2,x4,[sp,#16]
.if \lanes == 1
    sub sp,sp,#1728
    ldr x2,[x3]
    add x4,sp,#63
    and x4,x4,#-64
    add x3,x4,#640
    mov w5,#64
#ifdef __linux__
    bl OXE_SYM(\gu4)
#else
    bl OXE_SYM(oxe_w10_gu4)
#endif
    add x1,sp,#63
    and x1,x1,#-64
    ldp x0,x2,[x29,#16]
    ldr x2,[x2]
    mov w3,#256
.else
    // Four tiles and aligned packed storage for a pair or two Q8_K rows.
    sub sp,sp,#4096
    sub sp,sp,#1472
#ifndef __linux__
    mov x2,x1
    mov x1,x0
    mov w0,#4
#endif
    add x4,sp,#16
    add x5,sp,#32
    add x6,sp,#48
#ifndef __linux__
    mov w7,#2
    str w7,[sp]
#endif
    add x8,sp,#127
    and x8,x8,#-64
    add x9,x8,#640
    stp x8,x9,[x6]
    add x8,x8,#1280
    add x9,x8,#1024
    stp x8,x9,[x4]
    add x8,x8,#2048
    add x9,x9,#2048
    stp x8,x9,[x5]
#ifdef __linux__
    mov x2,x3
    mov x3,x4
    mov x4,x5
    mov x5,x6
    bl OXE_SYM(oxe_cpm5_pair)
    ldp x0,x2,[x29,#16]
    ldp x3,x4,[x2]
    ldr x1,[sp,#48]
    add x2,x1,#1024
    mov w5,#256
    bl OXE_SYM(\pair)
    b 9f
#else
    bl OXE_SYM(oxe_w10_lanes)
    ldp x0,x2,[x29,#16]
    add x1,sp,#48
    mov x3,#2
#endif
.endif
    bl OXE_SYM(\down)
9:
    mov sp,x29
    ldp x29,x30,[sp],#32
    ret
OXE_FUNC_END(\name)
.endm
whole oxe_cpm5_exp_q444_1,oxe_cpm5_down_q4k_k512_1,1
whole oxe_cpm5_exp_q446_1,oxe_cpm5_down_q6k_k512_1,1
whole oxe_cpm5_exp_q444_2,oxe_cpm5_down_q4k_k512_np,2,CPM5_PAIR4
whole oxe_cpm5_exp_q446_2,oxe_cpm5_down_q6k_k512_np,2,oxe_cpm5_down_q6k_k512_2
#ifdef __linux__
// Oryon temporal (ldp, zero pldl1strm) variants; leaves Apple/generic offsets intact.
.set rows,0
.set oryon_no_strm,1
asymmetric oxe_cpm5_down_q4k_k512_1_oryon,4,1
six oxe_cpm5_down_q6k_k512_1_oryon,1
down6_2 oxe_cpm5_down_q6k_k512_2_oryon
multi oxe_cpm5_down_q4k_k512_np_oryon,CPM5_PAIR4,oxe_cpm5_down_q4k_k512_1_oryon,1152,4
multi oxe_cpm5_down_q6k_k512_np_oryon,oxe_cpm5_down_q6k_k512_2_oryon,oxe_cpm5_down_q6k_k512_1_oryon,1680,6
whole oxe_cpm5_exp_q444_1_oryon,oxe_cpm5_down_q4k_k512_1_oryon,1,0,oxe_w10_gu4
whole oxe_cpm5_exp_q446_1_oryon,oxe_cpm5_down_q6k_k512_1_oryon,1,0,oxe_w10_gu4
whole oxe_cpm5_exp_q444_2_oryon,oxe_cpm5_down_q4k_k512_np_oryon,2,CPM5_PAIR4,oxe_w10_gu4
whole oxe_cpm5_exp_q446_2_oryon,oxe_cpm5_down_q6k_k512_np_oryon,2,oxe_cpm5_down_q6k_k512_2_oryon,oxe_w10_gu4
.set oryon_no_strm,0
#endif
OXE_STACK_NOTE
