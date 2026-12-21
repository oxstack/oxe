// Included by Wave 2 to share the exact signed-tie packer and Wave 5
// weighted block loop. Square in FP32 before widening in memory order.
.macro sum4
    fmul v0.4s,v0.4s,v0.4s
    fcvtl v1.2d,v0.2s
    fcvtl2 v2.2d,v0.4s
    fadd d24,d24,d1
    dup d1,v1.d[1]
    fadd d24,d24,d1
    fadd d24,d24,d2
    dup d2,v2.d[1]
    fadd d24,d24,d2
.endm

// x15 row, x16 weights, x1 packed output, x12 tile or full normalized
// row for a float router. x13 width, s23 eps.
.macro norm_finish retain
    ucvtf d1,x13
    fdiv d24,d24,d1
    fcvt s0,d24
    fadd s0,s0,s23
    fsqrt s0,s0
    fmov s31,#1.0
    fdiv s23,s31,s0
    mov w6,#-127
    scvtf s30,w6
    movi v25.4s,#0x7f,msl #16
    movi v27.4s,#0x40,lsl #16
    movi v29.4s,#0x4b,lsl #24
    orr v29.4s,#0x40,lsl #16
    lsr x17,x13,#8
    weighted_q8_blocks \retain
.endm

.macro residual name,retain
entry \name
    fmov s23,s0
    movi v24.2d,#0
    mov x8,#0
    lsl x9,x6,#2
1:
    ldr q0,[x0,x8]
    cbz x1,2f
    ldr q1,[x1,x8]
    fadd v0.4s,v0.4s,v1.4s
2:
    str q0,[x4,x8]
    sum4
    add x8,x8,#16
    cmp x8,x9
    b.lo 1b
    mov x15,x4
    mov x16,x2
    mov x1,x3
    mov x12,x5
    mov x13,x6
    norm_finish \retain
finish \name
.endm
residual oxe_cpm5_res_rms_q8k_1,0
residual oxe_cpm5_res_rms_q8k_row,1

// ep, x1, weights, k_eff, s0 shared multiplier, norm, packed,
// output, tile, s1 eps. Shared slot is always 16, even after pruning.
.macro moe_reduce name,retain
entry \name
    ldr x12,[sp] // ninth integer argument is the slot stride in bytes
    fmov s22,s0
    fmov s23,s1
    movi v24.2d,#0
    mov x8,#0
    add x14,x0,x12,lsl #4
1:
    add x9,x0,x8
    mov x10,x2
    mov x11,x3
    ldr s2,[x10],#4
    ldp q16,q17,[x9]
    ldp q18,q19,[x9,#32]
    .irp r,v16.4s,v17.4s,v18.4s,v19.4s
    fmul \r,\r,v2.s[0]
    .endr
2:
    subs x11,x11,#1
    b.eq 3f
    add x9,x9,x12
    ldr s2,[x10],#4
    ldp q4,q5,[x9]
    ldp q6,q7,[x9,#32]
    .irp r,v4.4s,v5.4s,v6.4s,v7.4s
    fmul \r,\r,v2.s[0]
    .endr
    fadd v16.4s,v16.4s,v4.4s
    fadd v17.4s,v17.4s,v5.4s
    fadd v18.4s,v18.4s,v6.4s
    fadd v19.4s,v19.4s,v7.4s
    b 2b
3:
    .irp r,v16.4s,v17.4s,v18.4s,v19.4s
    ldr q1,[x14,x8]
    ldr q2,[x1,x8]
    fmul v1.4s,v1.4s,v22.s[0]
    fadd v0.4s,\r,v1.4s
    fadd v0.4s,v0.4s,v2.4s
    str q0,[x6,x8]
    sum4
    add x8,x8,#16
    .endr
    cmp x8,#8192
    b.lo 1b
    mov x15,x6
    mov x16,x4
    mov x1,x5
    mov x12,x7
    mov x13,#2048
    norm_finish \retain
finish \name
.endm
moe_reduce oxe_cpm5_moe_reduce_rms_q8k_1,0
moe_reduce oxe_cpm5_moe_reduce_rms_q8k_row,1
