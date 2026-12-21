// x3 and x4 hold a full, initialized set. Resolve ties in slot order.
entry oxe_w4_top64
    mov x5,#0
1:
    ldp q16,q17,[x3]
    ldp q18,q19,[x3,#32]
    ldp q20,q21,[x3,#64]
    ldp q22,q23,[x3,#96]
    ldp q24,q25,[x3,#128]
    ldp q26,q27,[x3,#160]
    ldp q28,q29,[x3,#192]
    ldp q30,q31,[x3,#224]
    fmin v1.4s,v16.4s,v17.4s
    fmin v2.4s,v18.4s,v19.4s
    fmin v3.4s,v20.4s,v21.4s
    fmin v4.4s,v22.4s,v23.4s
    fmin v5.4s,v24.4s,v25.4s
    fmin v6.4s,v26.4s,v27.4s
    fmin v7.4s,v28.4s,v29.4s
    fmin v0.4s,v30.4s,v31.4s
    fmin v1.4s,v1.4s,v2.4s
    fmin v3.4s,v3.4s,v4.4s
    fmin v5.4s,v5.4s,v6.4s
    fmin v7.4s,v7.4s,v0.4s
    fmin v1.4s,v1.4s,v3.4s
    fmin v5.4s,v5.4s,v7.4s
    fmin v0.4s,v1.4s,v5.4s
    fminv s0,v0.4s
    dup v0.4s,v0.s[0]
2:
    sub x7,x1,x5
    cmp x7,#4
    b.lo 3f
    add x8,x0,x5,lsl #2
    ldr q1,[x8]
    fcmgt v1.4s,v1.4s,v0.4s
    umaxv s1,v1.4s
    fmov w8,s1
    cbnz w8,3f
    add x5,x5,#4
    b 2b
3:
    cmp x5,x1
    b.hs 6f
    ldr s1,[x0,x5,lsl #2]
    add x8,x2,x5
    add x5,x5,#1
    fcmp s1,s0
    b.le 3b
    mov x6,#0
4:
    ldr q2,[x3,x6]
    fcmeq v2.4s,v2.4s,v0.4s
    xtn v2.4h,v2.4s
    fmov x7,d2
    cbnz x7,5f
    add x6,x6,#16
    cmp x6,#256
    b.lo 4b
    b 6f
5:
    rbit x7,x7
    clz x7,x7
    add x6,x6,x7,lsr #2
    str s1,[x3,x6]
    str w8,[x4,x6]
    b 1b
6:
finish oxe_w4_top64
