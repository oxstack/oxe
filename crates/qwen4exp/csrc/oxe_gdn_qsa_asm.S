#include "../../kernels-sys/csrc/oxe_asm_macros.h"
// AAPCS64 leaf kernels. No stack. Preserve d8/d9 in x15/x17 in the paired slab.
.text
.macro entry name
.p2align 5
#ifndef __APPLE__
.hidden \name
#endif
OXE_FUNC_BEGIN(\name)
OXE_SYM(\name):
.endm
.macro finish name
    ret
OXE_FUNC_END(\name)
.endm

// Four rows by 128 floats. Keep four partials per row, matching red4.
.macro clear16
    movi v16.4s, #0
    movi v17.4s, #0
    movi v18.4s, #0
    movi v19.4s, #0
    movi v20.4s, #0
    movi v21.4s, #0
    movi v22.4s, #0
    movi v23.4s, #0
    movi v24.4s, #0
    movi v25.4s, #0
    movi v26.4s, #0
    movi v27.4s, #0
    movi v28.4s, #0
    movi v29.4s, #0
    movi v30.4s, #0
    movi v31.4s, #0
.endm
.macro fold16
    fadd v16.4s,v16.4s,v24.4s
    fadd v17.4s,v17.4s,v25.4s
    fadd v18.4s,v18.4s,v26.4s
    fadd v19.4s,v19.4s,v27.4s
    fadd v20.4s,v20.4s,v28.4s
    fadd v21.4s,v21.4s,v29.4s
    fadd v22.4s,v22.4s,v30.4s
    fadd v23.4s,v23.4s,v31.4s
    fadd v16.4s,v16.4s,v20.4s
    fadd v17.4s,v17.4s,v21.4s
    fadd v18.4s,v18.4s,v22.4s
    fadd v19.4s,v19.4s,v23.4s
    faddp v16.4s,v16.4s,v17.4s
    faddp v18.4s,v18.4s,v19.4s
    faddp v16.4s,v16.4s,v18.4s
.endm

// Two rows and two vectors at a time. A depth-128 slab uses the same
// 512-byte stride for input, staging, and output. x8/x9 point at rows 2,3.
.macro pair phase,store,src,dst,off,i,j,a,b,c,d
    ldp q5,q6,[\src,#\off]
    ldp q7,q8,[\src,#512+\off]
.ifc \phase,decay
    fmul v5.4s,v5.4s,v0.s[0]
    fmul v6.4s,v6.4s,v0.s[0]
    fmul v7.4s,v7.4s,v0.s[0]
    fmul v8.4s,v8.4s,v0.s[0]
.else
    fmul v5.4s,v5.4s,v9.s[0]
    fmul v6.4s,v6.4s,v9.s[0]
    fmul v7.4s,v7.4s,v9.s[0]
    fmul v8.4s,v8.4s,v9.s[0]
    fmla v5.4s,v1.4s,v0.s[\i]
    fmla v6.4s,v2.4s,v0.s[\i]
    fmla v7.4s,v1.4s,v0.s[\j]
    fmla v8.4s,v2.4s,v0.s[\j]
.endif
.ifnc \phase,decay
.ifnc \store,discard
    \store q5,q6,[\dst,#\off]
    \store q7,q8,[\dst,#512+\off]
.endif
.endif
.ifnc \phase,commit
    fmla v\a\().4s,v5.4s,v3.4s
    fmla v\b\().4s,v6.4s,v4.4s
    fmla v\c\().4s,v7.4s,v3.4s
    fmla v\d\().4s,v8.4s,v4.4s
.endif
.endm

.macro operands phase,off
.ifc \phase,decay
    ldp q3,q4,[x10,#\off]
.else
    ldp q1,q2,[x10,#\off]
    .ifc \phase,output
    ldp q3,q4,[x3,#\off]
    .endif
.endif
.endm

.macro pass phase,store,src,dst
    mov x12,\src
    add x8,x12,#1024
.ifnc \phase,decay
    mov x13,\dst
    add x9,x13,#1024
.endif
    mov x10,x4
    mov w11,#4
.ifnc \phase,commit
    clear16
.endif
1:
    operands \phase,0
    pair \phase,\store,x12,x13,0,0,1,16,20,17,21
    pair \phase,\store,x8,x9,0,2,3,18,22,19,23
    operands \phase,32
    pair \phase,\store,x12,x13,32,0,1,24,28,25,29
    pair \phase,\store,x8,x9,32,2,3,26,30,27,31
    operands \phase,64
    pair \phase,\store,x12,x13,64,0,1,16,20,17,21
    pair \phase,\store,x8,x9,64,2,3,18,22,19,23
    operands \phase,96
    pair \phase,\store,x12,x13,96,0,1,24,28,25,29
    pair \phase,\store,x8,x9,96,2,3,26,30,27,31
    add x8,x8,#128
    add x10,x10,#128
    add x12,x12,#128
.ifnc \phase,decay
    add x9,x9,#128
    add x13,x13,#128
.endif
.ifc \phase,output
    add x3,x3,#128
.endif
    subs w11,w11,#1
    b.ne 1b
.ifnc \phase,commit
    fold16
.endif
.endm

// dst, unused staging pointer, src, q, k, v+row, y+row, delta+row, decay, beta, scale
// The key pass only reads the 2 KiB source. Recompute the same rounded
// decay from L1 before the update FMA, saving 2 KiB of intermediate stores.
// In-place updates are safe because each pair loads before storing and
// the entire key reduction completes before the first destination write.
entry fg_w3_stream
    mov w14,#1
    b .Lslab
OXE_FUNC_END(fg_w3_stream)
entry fg_w3_slab
    mov w14,#0
.Lslab:
    fmov x17,d9
    fmov s9,s0
    fmov x15,d8
    fmov w16,s2
    pass decay,stp,x2,x1
    ldr q0,[x5]
    fsub v0.4s,v0.4s,v16.4s
    fmul v0.4s,v0.4s,v1.s[0]
    cbz x7,2f
    str q0,[x7]
2:
    // A terminal side branch only needs its journal and attention.
    // Keep the update in registers through the unchanged query fold.
    cbnz x0,8f
    cbz x6,6f
    pass output,discard,x2,x0
    b 5f
8:
    cbz x6,3f
    cbz w14,4f
    pass output,stnp,x2,x0
    b 5f
4:
    pass output,stp,x2,x0
5:
    fmov s2,w16
    fmul v16.4s,v16.4s,v2.s[0]
    str q16,[x6]
    b 6f
3:
    cbz w14,7f
    pass commit,stnp,x2,x0
    b 6f
7:
    pass commit,stp,x2,x0
6:
    fmov d9,x17
    fmov d8,x15
finish fg_w3_slab

// Journal replay. Keep the tile in registers through all accepted steps.
// x0 committed, x1 base, x2 keys, x3 deltas, x4 decay, w5 depth,
// w6 first row, x7 optional second destination for deferred seed.
.macro tile op,ptr
    \op q16,q17,[\ptr]
    \op q18,q19,[\ptr,#32]
    add \ptr,\ptr,#512
    \op q20,q21,[\ptr]
    \op q22,q23,[\ptr,#32]
    add \ptr,\ptr,#512
    \op q24,q25,[\ptr]
    \op q26,q27,[\ptr,#32]
    add \ptr,\ptr,#512
    \op q28,q29,[\ptr]
    \op q30,q31,[\ptr,#32]
.endm
.macro update lane,a,b,c,d
    fmla v\a\().4s,v2.4s,v1.s[\lane]
    fmla v\b\().4s,v3.4s,v1.s[\lane]
    fmla v\c\().4s,v4.4s,v1.s[\lane]
    fmla v\d\().4s,v5.4s,v1.s[\lane]
.endm
entry fg_w3_replay
    mov x8,#0
1:
    add x9,x1,x8
    tile ldp,x9
    mov x9,#0
2:
    ldr x10,[x2,x9,lsl #3]
    ldr x11,[x3,x9,lsl #3]
    ldr s0,[x4,x9,lsl #2]
    add x10,x10,x8
    add x11,x11,w6,uxtw #2
    ldr q1,[x11]
    ldp q2,q3,[x10]
    ldp q4,q5,[x10,#32]
    .irp r,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
    fmul v\r\().4s,v\r\().4s,v0.s[0]
    .endr
    add x9,x9,#1
    update 0,16,17,18,19
    update 1,20,21,22,23
    update 2,24,25,26,27
    update 3,28,29,30,31
    cmp w9,w5
    b.lo 2b
    add x9,x0,x8
    tile stp,x9
    cbz x7,3f
    add x9,x7,x8
    tile stp,x9
3:
    add x8,x8,#64
    cmp x8,#512
    b.lo 1b
finish fg_w3_replay

// FP64 L2 reduction, same eight chains and fold as fg_neon_sum_sq_f64.
.macro squares
    .irp off,0,64,128,192,256,320,384,448
    ldp q24,q25,[x0,#\off]
    ldp q26,q27,[x0,#\off+32]
    fcvtl v0.2d,v24.2s
    fcvtl2 v1.2d,v24.4s
    fcvtl v2.2d,v25.2s
    fcvtl2 v3.2d,v25.4s
    fcvtl v4.2d,v26.2s
    fcvtl2 v5.2d,v26.4s
    fcvtl v6.2d,v27.2s
    fcvtl2 v7.2d,v27.4s
    .if \off == 0
    fmul v16.2d,v0.2d,v0.2d
    fmul v17.2d,v1.2d,v1.2d
    fmul v18.2d,v2.2d,v2.2d
    fmul v19.2d,v3.2d,v3.2d
    fmul v20.2d,v4.2d,v4.2d
    fmul v21.2d,v5.2d,v5.2d
    fmul v22.2d,v6.2d,v6.2d
    fmul v23.2d,v7.2d,v7.2d
    .else
    fmla v16.2d,v0.2d,v0.2d
    fmla v17.2d,v1.2d,v1.2d
    fmla v18.2d,v2.2d,v2.2d
    fmla v19.2d,v3.2d,v3.2d
    fmla v20.2d,v4.2d,v4.2d
    fmla v21.2d,v5.2d,v5.2d
    fmla v22.2d,v6.2d,v6.2d
    fmla v23.2d,v7.2d,v7.2d
    .endif
    .endr
    fadd v0.2d,v16.2d,v18.2d
    fadd v1.2d,v17.2d,v19.2d
    fadd v2.2d,v20.2d,v22.2d
    fadd v3.2d,v21.2d,v23.2d
    fadd v0.2d,v0.2d,v2.2d
    fadd v1.2d,v1.2d,v3.2d
    fadd v0.2d,v0.2d,v1.2d
    faddp d0,v0.2d
.endm
entry fg_w3_squares
    squares
finish fg_w3_squares

// Q/K heads: FP64 mean, FP32 epsilon and reciprocal sqrt, then scale.
entry fg_w3_l2
    fmov s28,s0
    fmov s29,s1
    mov x2,x0
    squares
    mov w3,#128
    ucvtf d1,w3
    fdiv d0,d0,d1
    fcvt s0,d0
    fadd s0,s0,s28
    fsqrt s0,s0
    fmov s1,#1.0
    fdiv s0,s1,s0
    fmul s0,s0,s29
    mov w3,#8
1:
    ldp q1,q2,[x2],#32
    ldp q3,q4,[x2],#32
    fmul v1.4s,v1.4s,v0.s[0]
    fmul v2.4s,v2.4s,v0.s[0]
    fmul v3.4s,v3.4s,v0.s[0]
    fmul v4.4s,v4.4s,v0.s[0]
    stp q1,q2,[x1],#32
    stp q3,q4,[x1],#32
    subs w3,w3,#1
    b.ne 1b
finish fg_w3_l2

// Planar verify taps. Two independent SiLU chains as in fg_gdn_decode_128.
entry fg_w3_conv
    ldp x3,x4,[x0]
    ldp x5,x6,[x0,#16]
    ldp x7,x8,[x0,#32]
    ldp x9,x10,[x0,#48]
    mov w11,#16
    ld4r {v24.4s-v27.4s},[x2],#16
    ld4r {v28.4s-v31.4s},[x2]
1:
    ldp q0,q4,[x3],#32
    ldp q1,q5,[x7],#32
    ldp q2,q6,[x4],#32
    ldp q3,q7,[x8],#32
    fmul v0.4s,v0.4s,v1.4s
    fmul v4.4s,v4.4s,v5.4s
    ldp q16,q17,[x5],#32
    ldp q18,q19,[x9],#32
    fmla v0.4s,v2.4s,v3.4s
    fmla v4.4s,v6.4s,v7.4s
    ldp q20,q21,[x6],#32
    ldp q22,q23,[x10],#32
    fmla v0.4s,v16.4s,v18.4s
    fmla v4.4s,v17.4s,v19.4s
    fmla v0.4s,v20.4s,v22.4s
    fmla v4.4s,v21.4s,v23.4s
    mov v3.16b, v30.16b
    mov v7.16b, v30.16b
    fneg v1.4s, v0.4s
    fneg v5.4s, v4.4s
    fmax v1.4s, v1.4s, v24.4s
    fmax v5.4s, v5.4s, v24.4s
    fmin v1.4s, v1.4s, v25.4s
    fmin v5.4s, v5.4s, v25.4s
    fmul v2.4s, v1.4s, v26.4s
    fmul v6.4s, v5.4s, v26.4s
    mov v16.16b, v31.16b
    mov v20.16b, v31.16b
    frintn v2.4s, v2.4s
    frintn v6.4s, v6.4s
    fmov v17.4s, #0.5
    fmov v21.4s, #0.5
    fmls v1.4s, v2.4s, v27.4s
    fmls v5.4s, v6.4s, v27.4s
    movi v18.4s, #127
    fmov v22.4s, #1.0
    fmls v1.4s, v2.4s, v28.4s
    fmls v5.4s, v6.4s, v28.4s
    fcvtzs v2.4s, v2.4s
    fcvtzs v6.4s, v6.4s
    fmla v3.4s, v29.4s, v1.4s
    fmla v7.4s, v29.4s, v5.4s
    add v2.4s, v2.4s, v18.4s
    add v6.4s, v6.4s, v18.4s
    fmov v18.4s, #1.0
    fmla v16.4s, v3.4s, v1.4s
    fmla v20.4s, v7.4s, v5.4s
    shl v2.4s, v2.4s, #23
    shl v6.4s, v6.4s, #23
    fmla v17.4s, v16.4s, v1.4s
    fmla v21.4s, v20.4s, v5.4s
    fmov v19.4s, #1.0
    fmov v23.4s, #1.0
    fmla v18.4s, v17.4s, v1.4s
    fmla v22.4s, v21.4s, v5.4s
    fmov v3.4s, #1.0
    fmov v7.4s, #1.0
    fmla v19.4s, v18.4s, v1.4s
    fmla v23.4s, v22.4s, v5.4s
    subs w11, w11, #1
    fmla v3.4s, v19.4s, v2.4s
    fmla v7.4s, v23.4s, v6.4s
    frecpe v1.4s, v3.4s
    frecpe v5.4s, v7.4s
    frecps v2.4s, v3.4s, v1.4s
    frecps v6.4s, v7.4s, v5.4s
    fmul v1.4s, v1.4s, v2.4s
    fmul v5.4s, v5.4s, v6.4s
    frecps v2.4s, v3.4s, v1.4s
    frecps v6.4s, v7.4s, v5.4s
    fmul v1.4s, v1.4s, v2.4s
    fmul v5.4s, v5.4s, v6.4s
    fmul v0.4s, v0.4s, v1.4s
    fmul v4.4s, v4.4s, v5.4s
    stp q0, q4, [x1], #32
    b.ne 1b
finish fg_w3_conv

// Four consecutive widened pool keys share each query load. Keep the NEON
// per-head FMA chain intact, parallelizing over independent pools instead.
.macro dots key,a,b,c,d
    fmla v\a\().4s,v\key\().4s,v0.4s
    fmla v\b\().4s,v\key\().4s,v1.4s
    fmla v\c\().4s,v\key\().4s,v2.4s
    fmla v\d\().4s,v\key\().4s,v3.4s
.endm
.macro relu a,b,c,d
    faddp v\a\().4s,v\a\().4s,v\b\().4s
    faddp v\c\().4s,v\c\().4s,v\d\().4s
    faddp v\a\().4s,v\a\().4s,v\c\().4s
    fmax v\a\().4s,v\a\().4s,v1.4s
    fmul v\a\().4s,v\a\().4s,v0.s[0]
.endm
.macro query
    ldr q0,[x1]
    ldr q1,[x1,#512]
    ldr q2,[x1,#1024]
    ldr q3,[x1,#1536]
    add x1,x1,#16
.endm
.macro scores name,packed
entry \name
    fmov w4,s0
    clear16
    mov w3,#32
1:
.if \packed
    // A single consumer never needs a widened scratch tile.
    ldr d4,[x0]
    ldr d5,[x0,#256]
    ldr d6,[x0,#512]
    ldr d7,[x0,#768]
    add x0,x0,#8
    query
    fcvtl v4.4s,v4.4h
    fcvtl v5.4s,v5.4h
    fcvtl v6.4s,v6.4h
    fcvtl v7.4s,v7.4h
.else
    query
    ldr q4,[x0]
    ldr q5,[x0,#512]
    ldr q6,[x0,#1024]
    ldr q7,[x0,#1536]
    add x0,x0,#16
.endif
    dots 4,16,17,18,19
    dots 5,20,21,22,23
    dots 6,24,25,26,27
    dots 7,28,29,30,31
    subs w3,w3,#1
    b.ne 1b
    fmov s0,w4
    movi v1.4s,#0
    relu 16,17,18,19
    relu 20,21,22,23
    relu 24,25,26,27
    relu 28,29,30,31
    faddp v16.4s,v16.4s,v20.4s
    faddp v24.4s,v24.4s,v28.4s
    faddp v16.4s,v16.4s,v24.4s
    str q16,[x2]
finish \name
.endm
scores fg_w3_scores,0
scores fg_w3_packed,1

// Select each extremum directly into its FMA. Negative zero uses hi.
entry fg_w3_upper
    fmov w4,s0
    movi v16.4s,#0
    movi v17.4s,#0
    movi v18.4s,#0
    movi v19.4s,#0
    mov w3,#32
1:
    query
    ldr q4,[x0],#16
    ldr q5,[x2],#16
    fcmlt v20.4s,v0.4s,#0
    fcmlt v21.4s,v1.4s,#0
    fcmlt v22.4s,v2.4s,#0
    fcmlt v23.4s,v3.4s,#0
    .irp i,20,21,22,23
    bsl v\i\().16b,v4.16b,v5.16b
    .endr
    fmla v16.4s,v20.4s,v0.4s
    fmla v17.4s,v21.4s,v1.4s
    fmla v18.4s,v22.4s,v2.4s
    fmla v19.4s,v23.4s,v3.4s
    subs w3,w3,#1
    b.ne 1b
    fmov s0,w4
    movi v1.4s,#0
    relu 16,17,18,19
    faddp v16.4s,v16.4s,v16.4s
    faddp s0,v16.2s
finish fg_w3_upper

// 4 heads x 4 Q8_0 blocks. Widen once per branch before the prefix scan.
.p2align 4
.Lindices:
    // As in oxe_w4_pv8, gather each signed byte into bits 31:24.
    // TBL zeros the other bytes. SCVTF #24 recovers the exact integer.
    .word 0x00ffffff,0x01ffffff,0x02ffffff,0x03ffffff
    .word 0x04ffffff,0x05ffffff,0x06ffffff,0x07ffffff
    .word 0x08ffffff,0x09ffffff,0x0affffff,0x0bffffff
    .word 0x0cffffff,0x0dffffff,0x0effffff,0x0fffffff
entry fg_w3_query_q8
    adr x3,.Lindices
    ldp q20,q21,[x3]
    ldp q22,q23,[x3,#32]
    mov w2,#16
1:
    ldr h0,[x0],#2
    ldp q1,q2,[x0],#32
    fcvt s0,h0
    tbl v24.16b,{v1.16b},v20.16b
    tbl v25.16b,{v1.16b},v21.16b
    tbl v26.16b,{v1.16b},v22.16b
    tbl v27.16b,{v1.16b},v23.16b
    tbl v28.16b,{v2.16b},v20.16b
    tbl v29.16b,{v2.16b},v21.16b
    tbl v30.16b,{v2.16b},v22.16b
    tbl v31.16b,{v2.16b},v23.16b
    scvtf v24.4s,v24.4s,#24
    scvtf v25.4s,v25.4s,#24
    scvtf v26.4s,v26.4s,#24
    scvtf v27.4s,v27.4s,#24
    scvtf v28.4s,v28.4s,#24
    scvtf v29.4s,v29.4s,#24
    scvtf v30.4s,v30.4s,#24
    scvtf v31.4s,v31.4s,#24
    fmul v24.4s,v24.4s,v0.s[0]
    fmul v25.4s,v25.4s,v0.s[0]
    fmul v26.4s,v26.4s,v0.s[0]
    fmul v27.4s,v27.4s,v0.s[0]
    fmul v28.4s,v28.4s,v0.s[0]
    fmul v29.4s,v29.4s,v0.s[0]
    fmul v30.4s,v30.4s,v0.s[0]
    fmul v31.4s,v31.4s,v0.s[0]
    stp q24,q25,[x1],#32
    stp q26,q27,[x1],#32
    stp q28,q29,[x1],#32
    stp q30,q31,[x1],#32
    subs w2,w2,#1
    b.ne 1b
finish fg_w3_query_q8
OXE_STACK_NOTE
