// x0 packed row, x1 block-major Q8 panels (16 bytes + scale),
// x2 blocks, x3 M, x4 results, x5 signed byte codebook.
#include "../../kernels-sys/csrc/oxe_asm_macros.h"
.arch armv8.2-a+dotprod
.text
.p2align 4
OXE_FUNC_BEGIN(oxq2h_vq_sdot_t8_panel)
OXE_SYM(oxq2h_vq_sdot_t8_panel):
    stp d8, d9, [sp, #-64]!
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
    ld1 {v0.16b-v3.16b}, [x5], #64
    ld1 {v4.16b-v7.16b}, [x5], #64
    ld1 {v8.16b-v11.16b}, [x5], #64
    ld1 {v12.16b-v15.16b}, [x5]
    // Shift each six-bit code into bits 2..7 then replicate its byte.
    mov w6, #0xfc02
    movk w6, #0xf0f6, lsl #16
    fmov s24, w6
    uxtl v24.8h, v24.8b
    uxtl v24.4s, v24.4h
    mov w6, #0x0100
    movk w6, #0x0302, lsl #16
    dup v25.4s, w6
    mov w9, #0x0400
    movk w9, #0x0c08, lsl #16
    fmov s26, w9
    zip1 v26.8b, v26.8b, v26.8b
    zip1 v26.16b, v26.16b, v26.16b
    movi v31.16b, #0x40
    // Retain the eight FP results across all 16-block integer panels.
    movi v29.4s, #0
    movi v30.4s, #0
0:
    mov x11, #16
    cmp x2, x11
    csel x11, x2, x11, lo
    sub x2, x2, x11
    mov x12, x1
    .irp n,16,17,18,19,20,21,22,23
    movi v\n\().4s, #0
    .endr
1:
    prfm pldl1strm, [x0, #1024]
    ldrh w8, [x0], #2
    ldrb w9, [x0], #1
    orr w8, w8, w9, lsl #16
    dup v27.4s, w8
    ushl v27.4s, v27.4s, v24.4s
    bic v27.4s, #3
    tbl v27.16b, {v27.16b}, v26.16b
    orr v27.16b, v27.16b, v25.16b
    tbl v28.16b, {v0.16b-v3.16b}, v27.16b
    sub v27.16b, v27.16b, v31.16b
    tbx v28.16b, {v4.16b-v7.16b}, v27.16b
    sub v27.16b, v27.16b, v31.16b
    tbx v28.16b, {v8.16b-v11.16b}, v27.16b
    sub v27.16b, v27.16b, v31.16b
    tbx v28.16b, {v12.16b-v15.16b}, v27.16b
    mov x10, x3
    .irp n,16,17,18,19,20,21,22,23
    ldr q27, [x1], #20
    sdot v\n\().4s, v28.16b, v27.16b
    subs x10, x10, #1
    b.eq 2f
    .endr
2:
    subs x11, x11, #1
    b.ne 1b
    // Reduce four tokens together. Inactive accumulators are zero.
    // Gather only scales belonging to the current panel.
    movi v27.4s, #0
    movi v28.4s, #0
    add x12, x12, #16
    mov x10, x3
    mov x13, #20
    .irp lane,0,1,2,3
    ld1 {v27.s}[\lane], [x12], x13
    subs x10, x10, #1
    b.eq 3f
    .endr
    .irp lane,0,1,2,3
    ld1 {v28.s}[\lane], [x12], x13
    subs x10, x10, #1
    b.eq 3f
    .endr
3:
    addp v16.4s, v16.4s, v17.4s
    addp v18.4s, v18.4s, v19.4s
    addp v20.4s, v20.4s, v21.4s
    addp v22.4s, v22.4s, v23.4s
    addp v16.4s, v16.4s, v18.4s
    addp v20.4s, v20.4s, v22.4s
    scvtf v16.4s, v16.4s
    scvtf v20.4s, v20.4s
    fmla v29.4s, v16.4s, v27.4s
    fmla v30.4s, v20.4s, v28.4s
    cbnz x2, 0b
    // Store only M lanes as required by the panel ABI.
    .irp lane,0,1,2,3
    st1 {v29.s}[\lane], [x4], #4
    subs x3, x3, #1
    b.eq 4f
    .endr
    .irp lane,0,1,2,3
    st1 {v30.s}[\lane], [x4], #4
    subs x3, x3, #1
    b.eq 4f
    .endr
4:
    ldp d14, d15, [sp, #48]
    ldp d12, d13, [sp, #32]
    ldp d10, d11, [sp, #16]
    ldp d8, d9, [sp], #64
    ret
OXE_FUNC_END(oxq2h_vq_sdot_t8_panel)
OXE_STACK_NOTE
