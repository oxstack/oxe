// One 256-row tile, three SMMLA pairs followed by an SDOT lane.
// x0 gate, x1 up, x2 contiguous Q8_K input, x3 strided Q8_K output,
// x4 packed pair scratch (4416 bytes), x5 projection scratch (5120 bytes),
// x6 output lane stride in bytes.
// The caller reuses the draft scratch, keeping the worker frame small.
OXE_FUNC_BEGIN(oxe_dspark_gu4_q8k_7lane_strided)
OXE_SYM(oxe_dspark_gu4_q8k_7lane_strided):
    stp x29,x30,[sp,#-80]!
    mov x29,sp
    stp x19,x20,[sp,#16]
    stp x21,x22,[sp,#32]
    stp x23,x24,[sp,#48]
    stp x25,x26,[sp,#64]
    mov x19,x0
    mov x20,x1
    mov x21,x2
    mov x22,x3
    mov x23,x4
    mov x24,x5
    mov w25,#3
    mov x26,x6
1:
    mov x7,x21
    add x8,x7,#2336
    mov x4,x23
    add x9,x4,#4096
    mov w10,#8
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
    mov x21,x8
    mov x0,x19
    mov x1,x23
    add x2,x23,#4096
    mov x3,x24
    add x4,x24,#1024
    mov w5,#32
    bl .Ldspark_pair
    mov x0,x20
    mov x1,x23
    add x2,x23,#4096
    add x3,x24,#2048
    add x4,x24,#3072
    mov w5,#32
    bl .Ldspark_pair
    mov x0,x24
    add x1,x24,#2048
    mov x2,x22
    mov w3,#256
    add x4,x24,#4096
    bl OXE_SYM(oxe_w5_gate)
    add x22,x22,x26
    add x0,x24,#1024
    add x1,x24,#3072
    mov x2,x22
    mov w3,#256
    add x4,x24,#4096
    bl OXE_SYM(oxe_w5_gate)
    add x22,x22,x26
    subs w25,w25,#1
    b.ne 1b
    mov x0,x19
    mov x1,x20
    mov x2,x21
    mov x3,x24
    mov x4,x22
    mov w5,#32
    bl OXE_SYM(oxe_w10_gu4)
    ldp x19,x20,[sp,#16]
    ldp x21,x22,[sp,#32]
    ldp x23,x24,[sp,#48]
    ldp x25,x26,[sp,#64]
    ldp x29,x30,[sp],#80
    ret
OXE_FUNC_END(oxe_dspark_gu4_q8k_7lane_strided)
