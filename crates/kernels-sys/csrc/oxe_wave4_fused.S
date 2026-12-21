#include "oxe_asm_macros.h"
// Included by oxe_wave2.S. AAPCS64 leaves. x0..17, v0..7 and v16..31 only.
// A Q8_K scale depends on all 256 floats. Reuse one caller-owned 1 KiB
// tile across all blocks/rows, folding absmax into production of the tile.
// The pack macros preserve the distinct GEMV and GEMM rounding contracts.

// Verify has four separate input and output pointers. Share the ordered
// reduction with prefill but write GEMV blocks directly to each lane.
entry oxe_w4_lanes
    mov x17,x0
    ldp x6,x7,[x0]
    ldp x8,x9,[x0,#16]
    mov x5,xzr
    b .Lfold
    OXE_FUNC_END(oxe_w4_lanes)

// x0 rows (updated if residual supplied), x1 weights, x2 Q8_Kx4,
// x3 width, x4 tile, x5 optional residual rows, s0 epsilon.
entry oxe_w4_rms4
    mov x17,xzr
    mov x6,x0
    add x7,x6,x3,lsl #2
    add x8,x7,x3,lsl #2
    add x9,x8,x3,lsl #2
.Lfold:
    mov x10,x0
    mov x11,x1
    mov x12,x2
    mov x13,x3
    mov x14,x4
    mov v23.16b,v0.16b
    movi v24.2d,#0
    movi v25.2d,#0
    movi v26.2d,#0
    movi v27.2d,#0
    // Four independent ordered f64 folds hide the loop-carried latency.
    lsr x15,x3,#2
    cbz x5,.Lrms_no_add
    sub x5,x5,x0
    b .Lrms_add
.macro fold_rows addend
    ldr q0,[x6]
    ldr q1,[x7]
    ldr q2,[x8]
    ldr q3,[x9]
.if \addend
    ldr q4,[x6,x5]
    ldr q5,[x7,x5]
    ldr q6,[x8,x5]
    ldr q7,[x9,x5]
    fadd v0.4s,v0.4s,v4.4s
    fadd v1.4s,v1.4s,v5.4s
    fadd v2.4s,v2.4s,v6.4s
    fadd v3.4s,v3.4s,v7.4s
    str q0,[x6]
    str q1,[x7]
    str q2,[x8]
    str q3,[x9]
.endif
    add x6,x6,#16
    add x7,x7,#16
    add x8,x8,#16
    add x9,x9,#16
    fmul v0.4s,v0.4s,v0.4s
    fmul v1.4s,v1.4s,v1.4s
    fmul v2.4s,v2.4s,v2.4s
    fmul v3.4s,v3.4s,v3.4s
    fcvtl v4.2d,v0.2s
    fcvtl v5.2d,v1.2s
    fcvtl v6.2d,v2.2s
    fcvtl v7.2d,v3.2s
    fcvtl2 v0.2d,v0.4s
    fcvtl2 v1.2d,v1.4s
    fcvtl2 v2.2d,v2.4s
    fcvtl2 v3.2d,v3.4s
    fadd d24,d24,d4
    fadd d25,d25,d5
    fadd d26,d26,d6
    fadd d27,d27,d7
    mov d4,v4.d[1]
    mov d5,v5.d[1]
    mov d6,v6.d[1]
    mov d7,v7.d[1]
    fadd d24,d24,d4
    fadd d25,d25,d5
    fadd d26,d26,d6
    fadd d27,d27,d7
    fadd d24,d24,d0
    fadd d25,d25,d1
    fadd d26,d26,d2
    fadd d27,d27,d3
    mov d0,v0.d[1]
    mov d1,v1.d[1]
    mov d2,v2.d[1]
    mov d3,v3.d[1]
    fadd d24,d24,d0
    fadd d25,d25,d1
    fadd d26,d26,d2
    fadd d27,d27,d3
    subs x15,x15,#1
.endm
.Lrms_add:
    fold_rows 1
    b.ne .Lrms_add
    b .Lscales
.Lrms_no_add:
    fold_rows 0
    b.ne .Lrms_no_add
.Lscales:
    ins v24.d[1],v25.d[0]
    ins v26.d[1],v27.d[0]
    scvtf d1,x13
    dup v1.2d,v1.d[0]
    fdiv v24.2d,v24.2d,v1.2d
    fdiv v26.2d,v26.2d,v1.2d
    fcvtn v0.2s,v24.2d
    fcvtn2 v0.4s,v26.2d
    dup v23.4s,v23.s[0]
    fadd v0.4s,v0.4s,v23.4s
    fsqrt v0.4s,v0.4s
    fmov v1.4s,#1.0
    fdiv v23.4s,v1.4s,v0.4s
    mov x3,#0
.Lnorm_row:
    mov x15,x11
    mov x1,x12
    cbz x17,.Lcontiguous
    ldr x10,[x17,x3,lsl #3]
    ldr x1,[x12,x3,lsl #3]
.Lcontiguous:
    lsr x16,x13,#8
.Lnorm_block:
    mov x4,x14
    mov x5,x14
    mov w6,#16
    .irp i,0,1,2,3
    movi v\i\().4s,#0
    .endr
.Lweighted:
    ldp q4,q5,[x10],#32
    ldp q6,q7,[x10],#32
    ldp q16,q17,[x15],#32
    ldp q18,q19,[x15],#32
    .irp i,4,5,6,7
    fmul v\i\().4s,v\i\().4s,v23.s[0]
    .endr
    fmul v4.4s,v4.4s,v16.4s
    fmul v5.4s,v5.4s,v17.4s
    fmul v6.4s,v6.4s,v18.4s
    fmul v7.4s,v7.4s,v19.4s
    stp q4,q5,[x5],#32
    stp q6,q7,[x5],#32
    absmax16
    subs w6,w6,#1
    b.ne .Lweighted
    mov w6,#-127
    scvtf s30,w6
    fmov s31,#1.0
    cbnz x17,.Llane_pack
    pack_mat4
    add x1,x1,#1168
    b .Lpacked
.Llane_pack:
    mov x9,x3
    mov x3,x5
    mov x0,x14
    movi v25.4s,#0x7f,msl #16
    movi v27.4s,#0x40,lsl #16
    movi v29.4s,#0x4b,lsl #24
    orr v29.4s,#0x40,lsl #16
    pack_q8k
8:
    mov x3,x9
    add x1,x1,#292
.Lpacked:
    subs x16,x16,#1
    b.ne .Lnorm_block
    ext v23.16b,v23.16b,v23.16b,#4
    add x3,x3,#1
    cmp x3,#4
    b.lo .Lnorm_row
finish oxe_w4_rms4

// gate, up, packed output, width, tile. Pipeline two exp4 groups.
.macro gate_pack name,mat,table=0,paired=0
entry \name
.if \paired
    mov x17,x5
    mov x8,x6
.endif
    poly_init
    mov x10,x0
    mov x11,x1
    mov x12,x2
    mov x13,x3
    mov x14,x4
    mov x15,#0
.Lgate_row\@:
    mov x1,x12
    lsr x16,x13,#8
.Lgate_block\@:
    mov x3,x14
    movi v23.4s,#0
    movi v24.4s,#0
    dup v25.4s,v17.s[1]
    dup v31.4s,v17.s[3]
.if \table
    movi v21.4s,#0
.endif
    mov w7,#32
.Lgate_loop\@:
    ldp q30,q29,[x10],#32
    ldp q28,q27,[x11],#32
    fneg v0.4s,v30.4s
    exp4 1,\table
    fadd v5.4s,v22.4s,v5.4s
    fneg v0.4s,v29.4s
    fdiv v26.4s,v30.4s,v5.4s
    exp4 1,\table
    fadd v5.4s,v22.4s,v5.4s
    fmul v26.4s,v26.4s,v28.4s
    fdiv v5.4s,v29.4s,v5.4s
    fmul v5.4s,v5.4s,v27.4s
    stp q26,q5,[x3],#32
    fmax v0.4s,v26.4s,v5.4s
    fmin v1.4s,v26.4s,v5.4s
    fmax v23.4s,v23.4s,v0.4s
    fmin v24.4s,v24.4s,v1.4s
    subs w7,w7,#1
    b.ne .Lgate_loop\@
.if \table
    // Check exceptional exponents once per block. If any lane needs the
    // extended polynomial, replay this and remaining blocks via Wave 4.
    umaxv s21,v21.4s
    fmov w6,s21
    cbz w6,.Lnormal\@
    mov x2,x1
    sub x0,x10,#1024
    sub x1,x11,#1024
    lsl x3,x16,#8
    mov x4,x14
    b OXE_SYM(oxe_w4_gate)
.Lnormal\@:
.endif
    mov w6,#-127
    scvtf s30,w6
    fmov s31,#1.0
    fmaxv s0,v23.4s
    fminv s1,v24.4s
.if \mat
    mov x4,x14
    mov x5,x3
    mov x3,x15
    pack_mat4 1
    add x1,x1,#1168
.else
    mov x0,x14
    movi v25.4s,#0x7f,msl #16
    movi v27.4s,#0x40,lsl #16
    movi v29.4s,#0x4b,lsl #24
    orr v29.4s,#0x40,lsl #16
    pack_q8k 1,\table,\paired
8:
    add x1,x1,#292
.endif
    subs x16,x16,#1
    b.ne .Lgate_block\@
.if \mat
    add x15,x15,#1
    cmp x15,#4
    b.lo .Lgate_row\@
.endif
finish \name
.endm
gate_pack oxe_w4_gate,0
gate_pack oxe_w4_gate4,1
#ifdef __linux__
gate_pack oxe_cpm5_gate_pair,0,0,1
#endif

// x0 input, x1 destination, x2 cos/sin, x3 rotated width,
// x4 optional f32 mirror (Q). NeoX contracts the second product only.
// Keep both halves of 32 NeoX pairs live until both scales are known.
.macro rotate split,lo,hi
    ld2 {v24.4s,v25.4s},[x2],#32
.if \split
    ldr q26,[x0],#16
    ldr q27,[x5],#16
.else
    ld2 {v26.4s,v27.4s},[x0],#32
.endif
    fmul v28.4s,v26.4s,v24.4s
    fmul v29.4s,v27.4s,v24.4s
.if \split
    fmls v28.4s,v25.4s,v27.4s
    fmla v29.4s,v26.4s,v25.4s
    mov v\lo\().16b,v28.16b
    mov v\hi\().16b,v29.16b
.else
    fmul v26.4s,v26.4s,v25.4s
    fmul v27.4s,v27.4s,v25.4s
    fsub v28.4s,v28.4s,v27.4s
    fadd v29.4s,v26.4s,v29.4s
    zip1 v\lo\().4s,v28.4s,v29.4s
    zip2 v\hi\().4s,v28.4s,v29.4s
.endif
.endm

.macro rope_pack name,split,quant
entry \name
.if \split
    add x5,x0,x3,lsl #1
.if \quant
    lsr x6,x3,#6
    mov x7,#34
    madd x6,x6,x7,x1
.else
    add x6,x1,x3
    add x7,x4,x3,lsl #1
.endif
.endif
.if \quant
    mov w8,#127
    scvtf s30,w8
    fmov s31,#1.0
.Lrope\@:
.if \split
    rotate 1,0,16
    rotate 1,1,17
    rotate 1,2,18
    rotate 1,3,19
    rotate 1,4,20
    rotate 1,5,21
    rotate 1,6,22
    rotate 1,7,23
    pack_q80
    mov x8,x1
    mov x1,x6
    mov v0.16b,v16.16b
    mov v1.16b,v17.16b
    mov v2.16b,v18.16b
    mov v3.16b,v19.16b
    mov v4.16b,v20.16b
    mov v5.16b,v21.16b
    mov v6.16b,v22.16b
    mov v7.16b,v23.16b
    pack_q80
    mov x6,x1
    mov x1,x8
    subs x3,x3,#64
.else
    rotate 0,0,1
    rotate 0,2,3
    rotate 0,4,5
    rotate 0,6,7
    pack_q80
    subs x3,x3,#32
.endif
.else
.Lrope\@:
    rotate \split,0,1
    cbz x4,.Lhalf\@
.if \split
    str q0,[x4],#16
    str q1,[x7],#16
.else
    stp q0,q1,[x4],#32
.endif
.Lhalf\@:
    fcvtn v0.4h,v0.4s
.if \split
    fcvtn v1.4h,v1.4s
    str d0,[x1],#8
    str d1,[x6],#8
.else
    fcvtn2 v0.8h,v1.4s
    str q0,[x1],#16
.endif
    subs x3,x3,#8
.endif
    b.ne .Lrope\@
finish \name
.endm
rope_pack oxe_w4_neox_f16,1,0
rope_pack oxe_w4_pair_f16,0,0
rope_pack oxe_w4_neox_q80,1,1
rope_pack oxe_w4_pair_q80,0,1

// Softmax router: x0 logits, x1 exp scratch, x2 ids, x3 weights,
// x4 expert count (multiple of four), x5 k. Return zero for ties
// affecting selection or unordered input. Never rank raw logits:
// rounding the normalized probabilities can create new ties.
entry oxe_w4_router
    mov x7,x5
    poly_init
    mov x8,x0
    lsr x9,x4,#2
    ldr q30,[x0]
1:
    ldr q0,[x8],#16
    fmax v30.4s,v30.4s,v0.4s
    subs x9,x9,#1
    b.ne 1b
    fmaxv s30,v30.4s
    dup v30.4s,v30.s[0]
    fmov d31,xzr
    mov x8,x1
    lsr x9,x4,#2
1:
    ldr q0,[x0],#16
    fsub v0.4s,v0.4s,v30.4s
    exp4
    str q5,[x8],#16
    faddp v5.4s,v5.4s,v5.4s
    faddp s5,v5.2s
    fcvt d5,s5
    fadd d31,d31,d5
    subs x9,x9,#1
    b.ne 1b
    fmov d0,#1.0
    fdiv d0,d0,d31
    fcvt s0,d0
    mov x8,#0
    mov x9,#0
    fmov s4,#-1.0
    fmov s3,#-1.0
.Lselect:
    ldr s1,[x1,x8,lsl #2]
    fmul s1,s1,s0
    fcmp s1,s3
    b.vs .Lretry
    b.lt .Lnext
    b.eq .Ltie
    cmp x9,x7
    cinc x9,x9,lo
    sub x10,x9,#1
.Linsert:
    cbz x10,.Lplace
    sub x11,x10,#1
    ldr s2,[x3,x11,lsl #2]
    fcmp s1,s2
    b.lt .Lplace
    b.eq .Lmark
    ldr w12,[x2,x11,lsl #2]
    str s2,[x3,x10,lsl #2]
    str w12,[x2,x10,lsl #2]
    mov x10,x11
    b .Linsert
.Lmark:
    fmax s4,s4,s1
.Lplace:
    str s1,[x3,x10,lsl #2]
    str w8,[x2,x10,lsl #2]
    cmp x9,x7
    b.ne .Lnext
    sub x11,x7,#1
    ldr s3,[x3,x11,lsl #2]
    b .Lnext
.Ltie:
    fmax s4,s4,s1
.Lnext:
    add x8,x8,#1
    cmp x8,x4
    b.lo .Lselect
    fcmp s4,s3
    b.ge .Lretry
    mov x8,#0
    fmov d0,xzr
1:
    ldr s1,[x3,x8,lsl #2]
    fcvt d1,s1
    fadd d0,d0,d1
    add x8,x8,#1
    cmp x8,x7
    b.lo 1b
    fcvt s0,d0
    mov w8,#0x38800000
    fmov s1,w8
    fmax s0,s0,s1
1:
    sub x7,x7,#1
    ldr s1,[x3,x7,lsl #2]
    fdiv s1,s1,s0
    str s1,[x3,x7,lsl #2]
    cbnz x7,1b
    mov w0,#1
    ret
.Lretry:
    mov w0,#0
finish oxe_w4_router

// Recurrent value head: rms_norm_mul(gdn, weight) * silu(z).
// Neither normalized head nor activated z is materialized. x0 gdn,
// x1 weight, x2 output, x3 width, x4 z, s0 epsilon.
entry oxe_w4_gdn_gate
    mov x7,x4
    rms_scale
    fmov s23,s0
    poly_init
    movi v31.4s,#0
1:
    ldr q30,[x7],#16
    ldr q29,[x0],#16
    ldr q28,[x1],#16
    fsub v0.4s,v31.4s,v30.4s
    fmul v29.4s,v29.4s,v23.s[0]
    exp4
    fadd v5.4s,v22.4s,v5.4s
    fmul v29.4s,v29.4s,v28.4s
    fdiv v5.4s,v30.4s,v5.4s
    subs x3,x3,#4
    fmul v5.4s,v29.4s,v5.4s
    str q5,[x2],#16
    b.ne 1b
finish oxe_w4_gdn_gate
