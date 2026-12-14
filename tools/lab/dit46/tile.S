// Two rows per A vector, two columns per B vector. K is in 64-bit
// chunks per row. Output stride in bytes. Only caller-saved registers.
.text
.macro tile name, op, lanes
.global \name
.type \name,%function
\name:
    movi v16.4s,#0
    movi v17.4s,#0
    movi v18.4s,#0
    movi v19.4s,#0
    movi v20.4s,#0
    movi v21.4s,#0
    movi v22.4s,#0
    movi v23.4s,#0
    movi v24.4s,#0
    movi v25.4s,#0
    movi v26.4s,#0
    movi v27.4s,#0
    movi v28.4s,#0
    movi v29.4s,#0
    movi v30.4s,#0
    movi v31.4s,#0
1:
    ldp q0,q1,[x0],32
    ldp q4,q5,[x1],32
    ldp q2,q3,[x0],32
    ldp q6,q7,[x1],32
    \op v16.4s, v0.\lanes, v4.\lanes
    \op v17.4s, v0.\lanes, v5.\lanes
    \op v18.4s, v0.\lanes, v6.\lanes
    \op v19.4s, v0.\lanes, v7.\lanes
    \op v20.4s, v1.\lanes, v4.\lanes
    \op v21.4s, v1.\lanes, v5.\lanes
    \op v22.4s, v1.\lanes, v6.\lanes
    \op v23.4s, v1.\lanes, v7.\lanes
    \op v24.4s, v2.\lanes, v4.\lanes
    \op v25.4s, v2.\lanes, v5.\lanes
    \op v26.4s, v2.\lanes, v6.\lanes
    \op v27.4s, v2.\lanes, v7.\lanes
    \op v28.4s, v3.\lanes, v4.\lanes
    \op v29.4s, v3.\lanes, v5.\lanes
    \op v30.4s, v3.\lanes, v6.\lanes
    \op v31.4s, v3.\lanes, v7.\lanes
    subs w3,w3,1
    b.ne 1b
    uzp1 v0.2d,v16.2d,v17.2d
    uzp1 v1.2d,v18.2d,v19.2d
    uzp2 v2.2d,v16.2d,v17.2d
    uzp2 v3.2d,v18.2d,v19.2d
    stp q0,q1,[x2]
    add x2,x2,x4
    stp q2,q3,[x2]
    add x2,x2,x4
    uzp1 v0.2d,v20.2d,v21.2d
    uzp1 v1.2d,v22.2d,v23.2d
    uzp2 v2.2d,v20.2d,v21.2d
    uzp2 v3.2d,v22.2d,v23.2d
    stp q0,q1,[x2]
    add x2,x2,x4
    stp q2,q3,[x2]
    add x2,x2,x4
    uzp1 v0.2d,v24.2d,v25.2d
    uzp1 v1.2d,v26.2d,v27.2d
    uzp2 v2.2d,v24.2d,v25.2d
    uzp2 v3.2d,v26.2d,v27.2d
    stp q0,q1,[x2]
    add x2,x2,x4
    stp q2,q3,[x2]
    add x2,x2,x4
    uzp1 v0.2d,v28.2d,v29.2d
    uzp1 v1.2d,v30.2d,v31.2d
    uzp2 v2.2d,v28.2d,v29.2d
    uzp2 v3.2d,v30.2d,v31.2d
    stp q0,q1,[x2]
    add x2,x2,x4
    stp q2,q3,[x2]
    add x2,x2,x4
    ret
.size \name,.-\name
.endm
tile int_tile,smmla,16b
tile bf_tile,bfmmla,8h
.section .note.GNU-stack,"",%progbits

// A single NHWC convolution tap. Four pixels, sixteen output channels,
// 128 input and output channels, accumulating in FP32 across taps.
.text
.global conv_tap
.type conv_tap,%function
conv_tap:
    add x3,x2,#0
    ld1 {v16.4s-v19.4s},[x3]
    add x3,x2,#512
    ld1 {v20.4s-v23.4s},[x3]
    add x3,x2,#1024
    ld1 {v24.4s-v27.4s},[x3]
    add x3,x2,#1536
    ld1 {v28.4s-v31.4s},[x3]
    mov w4,#128
1:
    ld1 {v0.4s-v3.4s},[x1]
    ldr s4,[x0]
    ldr s5,[x0,#512]
    ldr s6,[x0,#1024]
    ldr s7,[x0,#1536]
    add x0,x0,#4
    add x1,x1,#512
    fmla v16.4s,v0.4s,v4.s[0]
    fmla v17.4s,v1.4s,v4.s[0]
    fmla v18.4s,v2.4s,v4.s[0]
    fmla v19.4s,v3.4s,v4.s[0]
    fmla v20.4s,v0.4s,v5.s[0]
    fmla v21.4s,v1.4s,v5.s[0]
    fmla v22.4s,v2.4s,v5.s[0]
    fmla v23.4s,v3.4s,v5.s[0]
    fmla v24.4s,v0.4s,v6.s[0]
    fmla v25.4s,v1.4s,v6.s[0]
    fmla v26.4s,v2.4s,v6.s[0]
    fmla v27.4s,v3.4s,v6.s[0]
    fmla v28.4s,v0.4s,v7.s[0]
    fmla v29.4s,v1.4s,v7.s[0]
    fmla v30.4s,v2.4s,v7.s[0]
    fmla v31.4s,v3.4s,v7.s[0]
    subs w4,w4,#1
    b.ne 1b
    add x3,x2,#0
    st1 {v16.4s-v19.4s},[x3]
    add x3,x2,#512
    st1 {v20.4s-v23.4s},[x3]
    add x3,x2,#1024
    st1 {v24.4s-v27.4s},[x3]
    add x3,x2,#1536
    st1 {v28.4s-v31.4s},[x3]
    ret
.size conv_tap,.-conv_tap
