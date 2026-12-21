// x0 packed row, x1 block-major Q8 panels (16 bytes + scale),
// x2 blocks, x3 M, x4 results, x5 signed byte codebook.
#ifdef __APPLE__
#define VQ _oxq2h_vq_sdot
#else
#define VQ oxq2h_vq_sdot
#endif
.arch armv8.2-a+dotprod
.text
.p2align 4
.globl VQ
VQ:
    stp d8, d9, [sp, #-64]!
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
    ld1 {v0.16b-v3.16b}, [x5], #64
    ld1 {v4.16b-v7.16b}, [x5], #64
    ld1 {v8.16b-v11.16b}, [x5], #64
    ld1 {v12.16b-v15.16b}, [x5]
    .irp n,16,17,18,19,20,21,22,23
    movi v\n\().4s, #0
    .endr
    // Shift each six-bit code into bits 2..7 then replicate its byte.
    mov w6, #0xfc02
    movk w6, #0xf0f6, lsl #16
    fmov s24, w6
    uxtl v24.8h, v24.8b
    uxtl v24.4s, v24.4h
    mov w6, #0x0100
    movk w6, #0x0302, lsl #16
    dup v25.4s, w6
    // 1.5 * 2^23 has unit spacing for all possible signed dot sums.
    mov w6, #0x4b400000
    mov w9, #0x0400
    movk w9, #0x0c08, lsl #16
    fmov s26, w9
    zip1 v26.8b, v26.8b, v26.8b
    zip1 v26.16b, v26.16b, v26.16b
    movi v31.16b, #0x40
1:
    ldrh w8, [x0], #2
    ldrb w9, [x0], #1
    orr w8, w8, w9, lsl #16
    dup v27.4s, w8
    ushl v27.4s, v27.4s, v24.4s
    movi v29.16b, #0xfc
    and v27.16b, v27.16b, v29.16b
    tbl v27.16b, {v27.16b}, v26.16b
    orr v27.16b, v27.16b, v25.16b
    tbl v28.16b, {v0.16b-v3.16b}, v27.16b
    sub v27.16b, v27.16b, v31.16b
    tbx v28.16b, {v4.16b-v7.16b}, v27.16b
    sub v27.16b, v27.16b, v31.16b
    tbx v28.16b, {v8.16b-v11.16b}, v27.16b
    sub v27.16b, v27.16b, v31.16b
    tbx v28.16b, {v12.16b-v15.16b}, v27.16b
    fmov s27, w6
    mov x10, x3
    .irp n,16,17,18,19,20,21,22,23
    ldr q30, [x1], #16
    fmov s29, w6
    sdot v29.4s, v28.16b, v30.16b
    ldr s30, [x1], #4
    addv s29, v29.4s
    fsub s29, s29, s27
    fmadd s\n, s29, s30, s\n
    subs x10, x10, #1
    b.eq 2f
    .endr
2:
    subs x2, x2, #1
    b.ne 1b
    .irp n,16,17,18,19,20,21,22,23
    str s\n, [x4], #4
    .endr
    ldp d14, d15, [sp, #48]
    ldp d12, d13, [sp, #32]
    ldp d10, d11, [sp, #16]
    ldp d8, d9, [sp], #64
    ret
#ifndef __APPLE__
.section .note.GNU-stack,"",%progbits
#endif
