// x0 packed row, x1 block-major activations, x2 blocks, x3 M, x4 output.
// x5 points at 64 signed byte quads for VQ or is null for SyAv trellis.
#ifdef __APPLE__
#define DOT _oxq2h_trellis
#else
#define DOT oxq2h_trellis
#endif
.text
.p2align 4
.globl DOT
DOT:
    .irp n,16,17,18,19,20,21,22,23
    movi v\n\().4s, #0
    .endr
    cbnz x5, 1f
    mov w6, #0xc449
    movk w6, #0x8754, lsl #16
    dup v5.4s, w6
    movi v6.16b, #0x87
    // USHL uses the signed low byte of each lane.
    mov w6, #0xfa00
    movk w6, #0xeef4, lsl #16
    fmov s7, w6
    uxtl v7.8h, v7.8b
    uxtl v7.4s, v7.4h
1:
    prfm pldl1strm, [x0, #1024]
    ldrh w8, [x0], #2
    ldrb w9, [x0], #1
    orr w8, w8, w9, lsl #16
    cbz x5, 2f
    .irp lane,0,1,2,3
    ubfx w9, w8, #(6*\lane), #6
    ldr w10, [x5, x9, lsl #2]
    mov v0.s[\lane], w10
    .endr
    b 3f
2:
    dup v0.4s, w8
    ushl v0.4s, v0.4s, v7.4s
    shl v0.4s, v0.4s, #16
    ushr v0.4s, v0.4s, #16
    mul v0.4s, v0.4s, v5.4s
    and v1.16b, v0.16b, v6.16b
    shl v2.4s, v1.4s, #4
    add v1.4s, v1.4s, v2.4s
    add v0.4s, v0.4s, v1.4s
3:
    sxtl2 v4.8h, v0.16b
    sxtl v0.8h, v0.8b
    sxtl2 v1.4s, v0.8h
    sxtl v0.4s, v0.4h
    sxtl v2.4s, v4.4h
    sxtl2 v3.4s, v4.8h
    scvtf v0.4s, v0.4s
    scvtf v1.4s, v1.4s
    scvtf v2.4s, v2.4s
    scvtf v3.4s, v3.4s
    mov x11, x3
    .irp n,16,17,18,19,20,21,22,23
    ldp q24, q25, [x1], #32
    ldp q26, q27, [x1], #32
    fmla v\n\().4s, v0.4s, v24.4s
    fmla v\n\().4s, v1.4s, v25.4s
    fmla v\n\().4s, v2.4s, v26.4s
    fmla v\n\().4s, v3.4s, v27.4s
    subs x11, x11, #1
    b.eq 5f
    .endr
5:
    subs x2, x2, #1
    b.ne 1b
    .irp n,16,17,18,19,20,21,22,23
    faddp v\n\().4s, v\n\().4s, v\n\().4s
    faddp s\n, v\n\().2s
    str s\n, [x4], #4
    subs x3, x3, #1
    b.eq 6f
    .endr
6:
    ret
#ifndef __APPLE__
.section .note.GNU-stack,"",%progbits
#endif
