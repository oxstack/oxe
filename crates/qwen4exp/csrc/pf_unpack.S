// Linux AArch64 LE. Four expert rows -> [step][row][8] SMMLA codes.
// x0 input, x1 blocks per row, x2 codes, x3 subscales (unused for NL),
// x4 float scales, x5 lookup table. Only caller-saved registers.
.text
.macro leaf name
.p2align 7
.global \name
.hidden \name
.type \name, %function
\name:
    cmp x1, #0
    b.le 9f
.endm
.macro finish name
9:  ret
.size \name, .-\name
.endm

.macro rows bytes
    mov x6, #\bytes
    mul x6, x6, x1
    add x7, x0, x6
    add x8, x7, x6
    add x9, x8, x6
    ldr q31, [x5]
    movi v30.16b, #15
.endm

// Transpose packed bytes first. Each table lookup now yields two
// contiguous 8-weight rows, so each step needs just one paired store.
.macro codes offset
    ldur q0, [x0, #\offset]
    ldur q1, [x7, #\offset]
    ldur q2, [x8, #\offset]
    ldur q3, [x9, #\offset]
    zip1 v4.2d, v0.2d, v1.2d
    zip2 v5.2d, v0.2d, v1.2d
    zip1 v6.2d, v2.2d, v3.2d
    zip2 v7.2d, v2.2d, v3.2d
    and v24.16b, v4.16b, v30.16b
    ushr v4.16b, v4.16b, #4
    and v26.16b, v6.16b, v30.16b
    ushr v6.16b, v6.16b, #4
    and v25.16b, v5.16b, v30.16b
    ushr v5.16b, v5.16b, #4
    and v27.16b, v7.16b, v30.16b
    ushr v7.16b, v7.16b, #4
    tbl v24.16b, {v31.16b}, v24.16b
    tbl v26.16b, {v31.16b}, v26.16b
    tbl v25.16b, {v31.16b}, v25.16b
    tbl v27.16b, {v31.16b}, v27.16b
    tbl v4.16b, {v31.16b}, v4.16b
    tbl v6.16b, {v31.16b}, v6.16b
    tbl v5.16b, {v31.16b}, v5.16b
    tbl v7.16b, {v31.16b}, v7.16b
    stp q24, q26, [x2]
    stp q25, q27, [x2, #32]
    stp q4, q6, [x2, #64]
    stp q5, q7, [x2, #96]
    add x2, x2, #128
.endm

.macro scales
    ldr h20, [x0]
    ld1 {v20.h}[1], [x7]
    ld1 {v20.h}[2], [x8]
    ld1 {v20.h}[3], [x9]
    fcvtl v20.4s, v20.4h
    str q20, [x4], #16
.endm

leaf pf_unpack_nl
    rows 18
1:  scales
    codes 2
    .irp r,0,7,8,9
        add x\r, x\r, #18
    .endr
    subs x1, x1, #1
    b.ne 1b
finish pf_unpack_nl

// Each scales_h byte provides four 2-bit fields. Shift each field
// to bits 4:5 of the corresponding unpacked scales_l nibble.
.macro xs_scale r, dst
    ldur s0, [x\r, #4]
    ldur h1, [x\r, #2]
    and v2.8b, v0.8b, v30.8b
    ushr v0.8b, v0.8b, #4
    tbl v1.8b, {v1.16b}, v18.8b
    zip1 v2.8b, v2.8b, v0.8b
    ushl v1.8b, v1.8b, v19.8b
    and v1.8b, v1.8b, v28.8b
    orr v2.8b, v2.8b, v1.8b
    sub v2.8b, v2.8b, v29.8b
    sxtl v\dst\().8h, v2.8b
.endm

leaf pf_unpack_xs
    rows 136
    adr x10, .Lfields
    ldp d18, d19, [x10]
    movi v28.8b, #48
    movi v29.8b, #32
1:  scales
    xs_scale 0, 21
    xs_scale 7, 22
    xs_scale 8, 23
    xs_scale 9, 24
    st4 {v21.8h-v24.8h}, [x3], #64
    .irp off,8,24,40,56,72,88,104,120
        codes \off
    .endr
    .irp r,0,7,8,9
        add x\r, x\r, #136
    .endr
    subs x1, x1, #1
    b.ne 1b
finish pf_unpack_xs
.p2align 3
.Lfields:
.byte 0,0,0,0,1,1,1,1, 4,2,0,-2,4,2,0,-2

// IQ2_S R4. Gather two rows at a time from four packed 10-bit indices
// per row. Each 8-byte index load uses five bytes and stays within the
// 40-byte sub-block. v24..27 select sign bytes for each pair of rows.
.macro gather shift, dst, mask
    ubfx x10, x7, #\shift, #10
    ubfx x11, x8, #\shift, #10
    tbl v\mask\().16b, {v30.16b}, v\mask\().16b
    ldr d\dst, [x5, x10, lsl #3]
    add x11, x5, x11, lsl #3
    ld1 {v\dst\().d}[1], [x11]
    cmtst v\mask\().16b, v\mask\().16b, v31.16b
.endm
.macro pair offset, start
    ldur x7, [x0, #\offset]
    ldur x8, [x0, #(\offset+5)]
    add v0.16b, v24.16b, v23.16b
    add v1.16b, v25.16b, v23.16b
    add v2.16b, v26.16b, v23.16b
    add v3.16b, v27.16b, v23.16b
    gather 0, 4, 0
    gather 10, 5, 1
    gather 20, 6, 2
    gather 30, 7, 3
    eor v4.16b, v4.16b, v0.16b
    eor v5.16b, v5.16b, v1.16b
    eor v6.16b, v6.16b, v2.16b
    eor v7.16b, v7.16b, v3.16b
    sub v4.16b, v4.16b, v0.16b
    sub v5.16b, v5.16b, v1.16b
    sub v6.16b, v6.16b, v2.16b
    sub v7.16b, v7.16b, v3.16b
    str q4, [x2, #\start]
    str q5, [x2, #(\start+32)]
    str q6, [x2, #(\start+64)]
    str q7, [x2, #(\start+96)]
.endm
leaf pf_unpack_iq2s
    adr x6, .Lsign
    ldp q31, q24, [x6]
    movi v22.16b, #1
    add v25.16b, v24.16b, v22.16b
    add v26.16b, v25.16b, v22.16b
    add v27.16b, v26.16b, v22.16b
    movi v28.8b, #15
1:  ldr d16, [x0], #8
    mov x6, #8
    fcvtl v16.4s, v16.4h
    str q16, [x4], #16
2:  ldur q30, [x0, #20]
    ldr s16, [x0, #36]
    and v17.8b, v16.8b, v28.8b
    ushr v16.8b, v16.8b, #4
    zip1 v17.2s, v17.2s, v16.2s
    ushll v17.8h, v17.8b, #1
    orr v17.8h, #1
    str q17, [x3], #16
    movi v23.16b, #0
    pair 0, 0
    movi v23.16b, #8
    pair 10, 16
    add x0, x0, #40
    add x2, x2, #128
    subs x6, x6, #1
    b.ne 2b
    subs x1, x1, #1
    b.ne 1b
finish pf_unpack_iq2s
.p2align 4
.Lsign:
.byte 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128
.byte 0,0,0,0,0,0,0,0, 4,4,4,4,4,4,4,4
.section .note.GNU-stack,"",%progbits
