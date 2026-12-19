#include "../../kernels-sys/csrc/oxe_asm_macros.h"
// AAPCS64. Eight Q heads per query. Each 34-byte K block feeds
// all queries before advancing. Q layout [token][16 heads][256].
.text
.macro leaf name
.p2align 5
#ifndef __APPLE__
.hidden \name
#endif
OXE_FUNC_BEGIN(\name)
OXE_SYM(\name):
.endm
.macro endleaf name
    ret
OXE_FUNC_END(\name)
.endm

.macro slice op,k,off
    ldr q16,[x5,#\off+0]
    ldr q17,[x5,#\off+512]
    ldr q18,[x5,#\off+1024]
    ldr q19,[x5,#\off+1536]
    ldr q20,[x5,#\off+2048]
    ldr q21,[x5,#\off+2560]
    ldr q22,[x5,#\off+3072]
    ldr q23,[x5,#\off+3584]
    \op v0.8h,v16.8h,v\k\().8h
    \op v1.8h,v17.8h,v\k\().8h
    \op v2.8h,v18.8h,v\k\().8h
    \op v3.8h,v19.8h,v\k\().8h
    \op v4.8h,v20.8h,v\k\().8h
    \op v5.8h,v21.8h,v\k\().8h
    \op v6.8h,v22.8h,v\k\().8h
    \op v7.8h,v23.8h,v\k\().8h
.endm

// x0 K, x1 first group of Q, x2 scales, x3 [16][8] accumulators,
// w4 nonempty lane mask. Only selected slots may be read or written.
leaf fg_w8_qk
    stp d8,d9,[sp,#-48]!
    stp d10,d11,[sp,#16]
    str d12,[sp,#32]
    mov w6,8
1:
    ldr h12,[x0],2
    ldp q16,q17,[x0],32
    fcvt s12,h12
    sshll v8.8h,v16.8b,0
    sshll2 v9.8h,v16.16b,0
    sshll v10.8h,v17.8b,0
    sshll2 v11.8h,v17.16b,0
    .irp r,8,9,10,11
    scvtf v\r\().8h,v\r\().8h
    .endr
    mov w7,w4
2:
    rbit w8,w7
    clz w8,w8
    sub w9,w7,1
    and w7,w7,w9
    add x5,x1,x8,lsl 13
    add x9,x2,x8,lsl 8
    add x10,x3,x8,lsl 5
    slice fmul,8,0
    slice fmla,9,16
    slice fmla,10,32
    slice fmla,11,48
    ldp q16,q17,[x9]
    cmp w6,8
    bne 3f
    movi v24.4s,0
    movi v25.4s,0
    b 4f
3:
    ldp q24,q25,[x10]
4:
    fmul v16.4s,v16.4s,v12.s[0]
    fmul v17.4s,v17.4s,v12.s[0]
    fcvtl2 v18.4s,v0.8h
    fcvtl v0.4s,v0.4h
    fadd v0.4s,v0.4s,v18.4s
    fcvtl2 v18.4s,v1.8h
    fcvtl v1.4s,v1.4h
    fadd v1.4s,v1.4s,v18.4s
    fcvtl2 v18.4s,v2.8h
    fcvtl v2.4s,v2.4h
    fadd v2.4s,v2.4s,v18.4s
    fcvtl2 v18.4s,v3.8h
    fcvtl v3.4s,v3.4h
    fadd v3.4s,v3.4s,v18.4s
    fcvtl2 v18.4s,v4.8h
    fcvtl v4.4s,v4.4h
    fadd v4.4s,v4.4s,v18.4s
    fcvtl2 v18.4s,v5.8h
    fcvtl v5.4s,v5.4h
    fadd v5.4s,v5.4s,v18.4s
    fcvtl2 v18.4s,v6.8h
    fcvtl v6.4s,v6.4h
    fadd v6.4s,v6.4s,v18.4s
    fcvtl2 v18.4s,v7.8h
    fcvtl v7.4s,v7.4h
    fadd v7.4s,v7.4s,v18.4s

    faddp v0.4s,v0.4s,v1.4s
    faddp v2.4s,v2.4s,v3.4s
    faddp v4.4s,v4.4s,v5.4s
    faddp v6.4s,v6.4s,v7.4s
    faddp v0.4s,v0.4s,v2.4s
    faddp v4.4s,v4.4s,v6.4s
    fmla v24.4s,v0.4s,v16.4s
    fmla v25.4s,v4.4s,v17.4s
    stp q24,q25,[x10]
    cbnz w7,2b
    add x1,x1,64
    add x2,x2,32
    subs w6,w6,1
    bne 1b
    ldr d12,[sp,32]
    ldp d10,d11,[sp,16]
    ldp d8,d9,[sp],48
endleaf fg_w8_qk

// Full 16-position PV tile. Output stride 256 floats. Keep the
// accumulator order even for zero weights and the first position.
.macro pv a,b,w,l
    fmla v\a\().4s,v0.4s,v\w\().s[\l]
    fmla v\b\().4s,v1.4s,v\w\().s[\l]
.endm
leaf fg_w8_pv
    mov w4,32
1:
    mov x5,x0
    mov x6,x1
    mov x7,x2
    cbnz w3,2f
    .irp r,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
    movi v\r\().4s,0
    .endr
    b 3f
2:
    ldp q16,q17,[x7]
    add x7,x7,1024
    ldp q18,q19,[x7]
    add x7,x7,1024
    ldp q20,q21,[x7]
    add x7,x7,1024
    ldp q22,q23,[x7]
    add x7,x7,1024
    ldp q24,q25,[x7]
    add x7,x7,1024
    ldp q26,q27,[x7]
    add x7,x7,1024
    ldp q28,q29,[x7]
    add x7,x7,1024
    ldp q30,q31,[x7]
    add x7,x7,1024
3:
    .irp off,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    ldr q0,[x5,#(1024*\off)]
    ldr q1,[x5,#(1024*\off+16)]
    ldp q2,q3,[x6,#(32*\off)]
    pv 16,17,2,0
    pv 18,19,2,1
    pv 20,21,2,2
    pv 22,23,2,3
    pv 24,25,3,0
    pv 26,27,3,1
    pv 28,29,3,2
    pv 30,31,3,3
    .endr
    mov x7,x2
    stp q16,q17,[x7]
    add x7,x7,1024
    stp q18,q19,[x7]
    add x7,x7,1024
    stp q20,q21,[x7]
    add x7,x7,1024
    stp q22,q23,[x7]
    add x7,x7,1024
    stp q24,q25,[x7]
    add x7,x7,1024
    stp q26,q27,[x7]
    add x7,x7,1024
    stp q28,q29,[x7]
    add x7,x7,1024
    stp q30,q31,[x7]
    add x7,x7,1024
    add x0,x0,32
    add x2,x2,32
    subs w4,w4,1
    bne 1b
endleaf fg_w8_pv

// Two 128-wide rows. Update and consume the rounded state immediately
// in both q[t] and (after decay) k[t+1]. Only the decayed operand crosses
// the reduction barrier in a private 1 KiB slab. v0..7 readout, v8..15 key.
.macro reduce a,b,c,d,e,f,g,h
    fadd v\a\().4s,v\a\().4s,v\c\().4s
    fadd v\b\().4s,v\b\().4s,v\d\().4s
    fadd v\e\().4s,v\e\().4s,v\g\().4s
    fadd v\f\().4s,v\f\().4s,v\h\().4s
    fadd v\a\().4s,v\a\().4s,v\b\().4s
    fadd v\e\().4s,v\e\().4s,v\f\().4s
    faddp v\a\().4s,v\a\().4s,v\e\().4s
    faddp v\a\().4s,v\a\().4s,v\a\().4s
.endm
.macro stripe phase,off,src,dst
    ldp q16,q17,[\src,#\off]
    ldp q18,q19,[\src,#\off+32]
    ldp q20,q21,[\src,#\off+512]
    ldp q22,q23,[\src,#\off+544]
.ifnc \phase,first
    ldp q24,q25,[x9,#\off+0]
    ldp q26,q27,[x9,#\off+32]
    fmla v16.4s,v24.4s,v30.s[0]
    fmla v17.4s,v25.4s,v30.s[0]
    fmla v18.4s,v26.4s,v30.s[0]
    fmla v19.4s,v27.4s,v30.s[0]
    fmla v20.4s,v24.4s,v30.s[1]
    fmla v21.4s,v25.4s,v30.s[1]
    fmla v22.4s,v26.4s,v30.s[1]
    fmla v23.4s,v27.4s,v30.s[1]
    ldp q24,q25,[x10,#\off+0]
    ldp q26,q27,[x10,#\off+32]
    fmla v0.4s,v16.4s,v24.4s
    fmla v1.4s,v17.4s,v25.4s
    fmla v2.4s,v18.4s,v26.4s
    fmla v3.4s,v19.4s,v27.4s
    fmla v4.4s,v20.4s,v24.4s
    fmla v5.4s,v21.4s,v25.4s
    fmla v6.4s,v22.4s,v26.4s
    fmla v7.4s,v23.4s,v27.4s
.endif
.ifnc \phase,last
    ldp q24,q25,[x11,#\off+0]
    ldp q26,q27,[x11,#\off+32]
    fmul v16.4s,v16.4s,v29.4s
    fmul v17.4s,v17.4s,v29.4s
    fmul v18.4s,v18.4s,v29.4s
    fmul v19.4s,v19.4s,v29.4s
    fmul v20.4s,v20.4s,v29.4s
    fmul v21.4s,v21.4s,v29.4s
    fmul v22.4s,v22.4s,v29.4s
    fmul v23.4s,v23.4s,v29.4s
    fmla v8.4s,v16.4s,v24.4s
    fmla v9.4s,v17.4s,v25.4s
    fmla v10.4s,v18.4s,v26.4s
    fmla v11.4s,v19.4s,v27.4s
    fmla v12.4s,v20.4s,v24.4s
    fmla v13.4s,v21.4s,v25.4s
    fmla v14.4s,v22.4s,v26.4s
    fmla v15.4s,v23.4s,v27.4s
.endif
.ifc \phase,last
    stnp q16,q17,[\dst,#\off]
    stnp q18,q19,[\dst,#\off+32]
    stnp q20,q21,[\dst,#\off+512]
    stnp q22,q23,[\dst,#\off+544]
.else
    stp q16,q17,[\dst,#\off]
    stp q18,q19,[\dst,#\off+32]
    stp q20,q21,[\dst,#\off+512]
    stp q22,q23,[\dst,#\off+544]
.endif
.endm
.macro sweep phase,src,dst
.ifnc \phase,first
    movi v0.4s,0
    movi v1.4s,0
    movi v2.4s,0
    movi v3.4s,0
    movi v4.4s,0
    movi v5.4s,0
    movi v6.4s,0
    movi v7.4s,0
.endif
.ifnc \phase,last
    movi v8.4s,0
    movi v9.4s,0
    movi v10.4s,0
    movi v11.4s,0
    movi v12.4s,0
    movi v13.4s,0
    movi v14.4s,0
    movi v15.4s,0
.endif
    stripe \phase,0,\src,\dst
    stripe \phase,64,\src,\dst
    stripe \phase,128,\src,\dst
    stripe \phase,192,\src,\dst
    stripe \phase,256,\src,\dst
    stripe \phase,320,\src,\dst
    stripe \phase,384,\src,\dst
    stripe \phase,448,\src,\dst
.ifnc \phase,first
    reduce 0,1,2,3,4,5,6,7
    ldr x15,[x2,24]
    fmul v0.2s,v0.2s,v31.s[0]
    str d0,[x15,x4]
.endif
.endm

// dst, src, steps, count, byte offset within v/y/delta, scratch, scale
leaf fg_w8_gdn
    stp d8,d9,[sp,-64]!
    stp d10,d11,[sp,16]
    stp d12,d13,[sp,32]
    stp d14,d15,[sp,48]
    fmov s31,s0
    ldr x11,[x2]
    add x16,x2,40
    ld1r {v29.4s},[x16]
    sweep first,x1,x5
2:
    reduce 8,9,10,11,12,13,14,15
    ldp x9,x10,[x2]
    ldr x15,[x2,16]
    ldr d30,[x15,x4]
    ldr s28,[x2,44]
    ldr x15,[x2,32]
    fsub v30.2s,v30.2s,v8.2s
    fmul v30.2s,v30.2s,v28.s[0]
    cbz x15,3f
    str d30,[x15,x4]
3:
    subs w3,w3,1
    beq 4f
    ldr x11,[x2,48]
    add x16,x2,88
    ld1r {v29.4s},[x16]
    sweep bridge,x5,x5
    add x2,x2,48
    b 2b
4:
    sweep last,x5,x0
    ldp d10,d11,[sp,16]
    ldp d12,d13,[sp,32]
    ldp d14,d15,[sp,48]
    ldp d8,d9,[sp],64
endleaf fg_w8_gdn
OXE_STACK_NOTE
