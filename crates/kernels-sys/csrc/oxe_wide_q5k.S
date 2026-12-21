#include "oxe_wide.h"
.text
// Q5 uses the paired activation tile. x0 group, x1 codes, x2 deltas,
// x3 sums, w4 blocks, w5 row pair (bit 8 contracts the minimum),
// x6 partial output and x7 scale gather indices.
.macro product5 p,a,b,c
.if odd && (\p == np-1)
    sdot \a,\b,\c
.else
    smmla \a,\b,\c
.endif
.endm
.macro pairs op
    .if np > 0
    \op 0,24,0
    .endif
    .if np > 1
    \op 1,25,0
    .endif
    .if np > 2
    \op 2,26,0
    .endif
    .if np > 3
    \op 3,27,0
    .endif
    .if np > 4
    \op 4,28,0
    .endif
    .if np > 5
    \op 5,29,0
    .endif
    .if np > 6
    \op 6,30,0
    .endif
    .if np > 7
    \op 7,31,0
    .endif
.endm

    .macro restore p, f, i
        ldr q\f, [x6, #(64*\p)]
    .endm
    .macro save p, f, i
        str q\f, [x6, #(64*\p)]
    .endm
    .macro unpack h, l, u, off
        ldr q\l, [x0, #\off]
        and v18.16b, v\h\().16b, v22.16b
        and v\u\().16b, v\h\().16b, v23.16b
        ushr v\h\().16b, v\h\().16b, #2
        shl v\u\().16b, v\u\().16b, #3
        sri v\u\().16b, v\l\().16b, #4
        sli v\l\().16b, v18.16b, #4
    .endm
    .macro dot p, f, i
        movi v18.4s, #0
        movi v19.4s, #0
        ldp q20, q21, [x1, #(128*\p)]
        ldp q22, q23, [x1, #(128*\p+64)]
        product5 \p, v18.4s, v4.16b, v20.16b
        product5 \p, v19.4s, v8.16b, v22.16b
        product5 \p, v18.4s, v5.16b, v21.16b
        product5 \p, v19.4s, v9.16b, v23.16b
        ldp q20, q21, [x1, #(128*\p+32)]
        ldp q22, q23, [x1, #(128*\p+96)]
        product5 \p, v18.4s, v6.16b, v20.16b
        product5 \p, v19.4s, v10.16b, v22.16b
        product5 \p, v18.4s, v7.16b, v21.16b
        product5 \p, v19.4s, v11.16b, v23.16b
        .if odd && (\p == np-1)
        addp v18.4s,v18.4s,v19.4s
        zip2 v19.4s,v18.4s,v18.4s
        zip1 v18.4s,v18.4s,v18.4s
        .endif
        ldr d20, [x3, #(8*\p)]
        mul v18.4s, v18.4s, v14.4s
        mul v19.4s, v19.4s, v15.4s
        zip1 v20.4s, v20.4s, v20.4s
        .if np > 4 || (np == 4 && \p >= 2)
        ldr q22, [x2, #(16*\p)]
        fmul v23.4s, v16.4s, v22.4s
        fmul v22.4s, v17.4s, v22.4s
        .endif
        smull v21.4s, v12.4h, v20.4h
        scvtf v18.4s, v18.4s
        scvtf v19.4s, v19.4s
        smlal2 v21.4s, v12.8h, v20.8h
        scvtf v21.4s, v21.4s
        .if np == 4 && \p == 0
        apply \f,28,29
        .elseif np == 4 && \p == 1
        apply \f,30,31
        .elseif np > 3
        apply \f,23,22
        .elseif \p == 0
        apply \f,16,17
        .elseif \p == 1
        apply \f,28,29
        .else
        apply \f,30,31
        .endif
    .endm
    .macro apply f, d, m
        fmla v\f\().4s, v\d\().4s, v18.4s
        fmla v\f\().4s, v\d\().4s, v19.4s
        tbz w5,#8,6f
        fmls v\f\().4s, v21.4s, v\m\().4s
        b 7f
6:      fmul v21.4s, v\m\().4s, v21.4s
        fsub v\f\().4s, v\f\().4s, v21.4s
7:
    .endm
    .macro group second
        ldr s16, [x12, #(8*\second)]
        ldr s17, [x12, #(16+8*\second)]
        ldr q0, [x10, #(32*\second)]
        ldr q1, [x10, #(64+32*\second)]
        ldr q2, [x10, #(128+32*\second)]
        ldr q3, [x10, #(192+32*\second)]
        zip1 v16.4h, v16.4h, v16.4h
        zip1 v17.4h, v17.4h, v17.4h
        fcvtl v16.4s, v16.4h
        fcvtl v17.4s, v17.4h
        .if np == 4
        ldp q18, q19, [x2]
        fmul v28.4s, v16.4s, v18.4s
        fmul v29.4s, v17.4s, v18.4s
        fmul v30.4s, v16.4s, v19.4s
        fmul v31.4s, v17.4s, v19.4s
        .elseif np <= 3
        ldr q18, [x2]
        .if np >= 2
        ldr q19, [x2, #16]
        fmul v28.4s, v16.4s, v19.4s
        fmul v29.4s, v17.4s, v19.4s
        .endif
        .if np == 3
        ldr q20, [x2, #32]
        fmul v30.4s, v16.4s, v20.4s
        fmul v31.4s, v17.4s, v20.4s
        .endif
        fmul v16.4s, v16.4s, v18.4s
        fmul v17.4s, v17.4s, v18.4s
        .endif
        mov w9, #4
    2:
        ldr q12, [x11]
        ldr d13, [x11, #16]
        movi v22.16b, #1
        movi v23.16b, #2
        .if np <= 2
        tbl v14.16b, {v12.16b,v13.16b}, v30.16b
        .elseif np == 3
        tbl v14.16b, {v12.16b,v13.16b}, v27.16b
        .else
        ldr q14, [x7]
        tbl v14.16b, {v12.16b,v13.16b}, v14.16b
        .endif
        .if np > 2
        tbz w5, #1, 3f
        .endif
        .if \second || np > 2
        ldp q15, q20, [x7, #16]
        ushr v14.16b, v14.16b, #6
        tbl v15.16b, {v12.16b,v13.16b}, v15.16b
        ushl v15.16b, v15.16b, v20.16b
        sli v15.16b, v14.16b, #4
        .if np > 2
        b 4f
        .endif
        .endif
        .if !\second || np > 2
    3:
        movi v15.16b, #63
        and v15.16b, v14.16b, v15.16b
        .endif
    4:
        unpack 0, 4, 8, 0
        ushll v13.8h, v15.8b, #0
        ushll2 v12.8h, v15.16b, #0
        unpack 1, 5, 9, 64
        ushll v14.4s, v13.4h, #0
        ushll2 v15.4s, v13.8h, #0
        unpack 2, 6, 10, 128
        prfm pldl1strm, [x0, #2816]
        prfm pldl1strm, [x0, #2944]
        unpack 3, 7, 11, 192
        .if \second
        dot 0,26,0
        .if np == 2
        dot 1,27,0
        .endif
        .else
        pairs dot
        .endif
        add x1, x1, #(128*np)
        add x3, x3, #(8*np)
        add x0, x0, #256
        add x11, x11, #24
        subs w9, w9, #1
        b.ne 2b
    .endm

.macro wide5 name,n,tail
    wide_begin \name,\n,\tail
    .set np,\n
    and x8,x5,#3
    add x12,x0,x8,lsl #2
    add x11,x0,#32
    add x10,x0,#128
    add x10,x10,x8,lsl #4
    add x0,x10,#256
        pairs restore
        .if np <= 2
        ldr q26, [x6, #32]
        .if np == 2
        ldr q27, [x6, #96]
        .endif
        ldr q30, [x7]
        .elseif np == 3
        ldr q27, [x7]
        .endif
    1:
        prfm pldl1strm, [x12, #2816]
        prfm pldl1strm, [x10, #2816]
        prfm pldl1strm, [x10, #2944]
        group 0
        .if np <= 2
        // Revisit the same four steps for rows q+2.
        sub x0, x0, #(1024-32)
        sub x11, x11, #96
        sub x1, x1, #(512*np)
        sub x3, x3, #(32*np)
        group 1
        sub x0, x0, #32
        .endif
        add x2, x2, #(16*np)
        add x0, x0, #384
        add x11, x11, #1312
        add x12, x12, #1408
        add x10, x10, #1408
        subs w4, w4, #1
        b.ne 1b
        .if np <= 2
        str q26, [x6, #32]
        .if np == 2
        str q27, [x6, #96]
        .endif
        .endif
        pairs save
        wide_finish \name
.endm
wide5 oxe_wide5_2,1,0
wide5 oxe_wide5_3,2,1
wide5 oxe_wide5_4,2,0
wide5 oxe_wide5_5,3,1
wide5 oxe_wide5_6,3,0
wide5 oxe_wide5_7,4,1
wide5 oxe_wide5_8,4,0
wide5 oxe_wide5_9,5,1
wide5 oxe_wide5_10,5,0
wide5 oxe_wide5_11,6,1
wide5 oxe_wide5_12,6,0
wide5 oxe_wide5_13,7,1
wide5 oxe_wide5_14,7,0
wide5 oxe_wide5_15,8,1
wide5 oxe_wide5_16,8,0

// One lane. x0 weights, x1 Q8, x2 gather, x3 output, w4 blocks,
// w5 groups, w6 contraction flag.
    wide_begin oxe_wide5_1,1,1
    mov x7,x1
    mov w8,w4
5:  mov x1,x7
    mov w4,w8

        .macro code r, h, l, u
        ushl v\h\().16b, v\h\().16b, v15.16b
        and v26.16b, v\h\().16b, v28.16b
        and v27.16b, v\h\().16b, v29.16b
        shl v27.16b, v27.16b, #3
        sri v27.16b, v\r\().16b, #4
        sli v\r\().16b, v26.16b, #4
        sdot v\l\().4s, v\r\().16b, v24.16b
        sdot v\u\().4s, v27.16b, v25.16b
        .endm
        .macro step off
        ldp q20, q21, [x10, #\off]
        ldp q22, q23, [x10, #(\off+32)]
        ldp q16, q17, [x11, #\off]
        ldp q18, q19, [x11, #(\off+32)]
        ld1r {v24.2d}, [x12], #8
        ld1r {v25.2d}, [x13], #8
        code 16,20,0,4
        code 17,21,1,5
        code 18,22,2,6
        code 19,23,3,7
        .endm
        movi v12.4s, #0
        movi v13.4s, #0
        movi v28.16b, #1
        movi v29.16b, #2
        movi v30.16b, #254
        movi v31.16b, #63
    1:
        ldp q8, q10, [x0]
        ld1r {v16.4s}, [x1], #4
        ldp q14, q17, [x1, #256]
        fcvtl2 v9.4s, v8.8h
        fcvtl2 v11.4s, v10.8h
        fcvtl v8.4s, v8.4h
        fcvtl v10.4s, v10.4h
        addp v14.8h, v14.8h, v17.8h
        add x10, x0, #128
        add x11, x0, #384
        mov x12, x1
        add x13, x1, #32
        add x14, x0, #32
        fmul v8.4s, v8.4s, v16.4s
        fmul v9.4s, v9.4s, v16.4s
        fmul v10.4s, v10.4s, v16.4s
        fmul v11.4s, v11.4s, v16.4s
        movi v15.16b, #0
        mov w9, #4
    2:
        .irp r,0,1,2,3,4,5,6,7
        movi v\r\().4s, #0
        .endr
        step 0
        prfm pldl1strm, [x11, #1408]
        step 64
        prfm pldl1strm, [x11, #1536]
        step 128
        step 192
        ldr q16, [x14]
        ldr d17, [x14, #16]
        ldp q18, q19, [x2]
        ldr q20, [x2, #32]
        addp v0.4s, v0.4s, v1.4s
        addp v2.4s, v2.4s, v3.4s
        addp v4.4s, v4.4s, v5.4s
        addp v6.4s, v6.4s, v7.4s
        tbl v18.16b, {v16.16b,v17.16b}, v18.16b
        tbl v19.16b, {v16.16b,v17.16b}, v19.16b
        ushr v21.16b, v18.16b, #6
        ushl v19.16b, v19.16b, v20.16b
        and v18.16b, v18.16b, v31.16b
        sli v19.16b, v21.16b, #4
        trn1 v16.4s, v18.4s, v19.4s
        trn2 v17.4s, v18.4s, v19.4s
        ushll v18.8h, v16.8b, #0
        ushll2 v19.8h, v16.16b, #0
        ushll v20.8h, v17.8b, #0
        ushll2 v21.8h, v17.16b, #0
        ushll v1.4s, v18.4h, #0
        ushll2 v3.4s, v18.8h, #0
        ushll v5.4s, v19.4h, #0
        ushll2 v7.4s, v19.8h, #0
        smull v22.4s, v20.4h, v14.h[0]
        smull2 v23.4s, v20.8h, v14.h[0]
        mul v0.4s, v0.4s, v1.4s
        mul v2.4s, v2.4s, v3.4s
        mul v4.4s, v4.4s, v5.4s
        mul v6.4s, v6.4s, v7.4s
        smlal v22.4s, v21.4h, v14.h[1]
        smlal2 v23.4s, v21.8h, v14.h[1]
        .irp r,0,2,4,6,22,23
        scvtf v\r\().4s, v\r\().4s
        .endr
        fmla v12.4s, v8.4s, v0.4s
        fmla v13.4s, v9.4s, v2.4s
        ext v14.16b, v14.16b, v14.16b, #4
        add v15.16b, v15.16b, v30.16b
        fmla v12.4s, v8.4s, v4.4s
        fmla v13.4s, v9.4s, v6.4s
        tbz w6,#0,6f
        fmls v12.4s, v22.4s, v10.4s
        fmls v13.4s, v23.4s, v11.4s
        b 7f
6:      fmul v22.4s, v10.4s, v22.4s
        fmul v23.4s, v11.4s, v23.4s
        fsub v12.4s, v12.4s, v22.4s
        fsub v13.4s, v13.4s, v23.4s
7:
        add x11, x11, #256
        add x12, x12, #32
        add x13, x13, #32
        add x14, x14, #24
        subs w9, w9, #1
        b.ne 2b
        add x0, x0, #1408
        add x1, x1, #288
        subs w4, w4, #1
        b.ne 1b
        stp q12, q13, [x3]
        add x3,x3,#32
        subs w5,w5,#1
        b.ne 5b
        .purgem code
        .purgem step
    wide_finish oxe_wide5_1
OXE_STACK_NOTE
