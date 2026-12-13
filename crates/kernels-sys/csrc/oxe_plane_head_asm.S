// Q6_K planes. AAPCS64 leaf kernels, v8-v15 untouched. Four independent
// SDOT chains per 64 weights. ADDP collects four 16-weight group sums in
// scale order. Never round until all 16 signed scales have been applied.
.text
.macro groups offset, residual
    ldp q16, q17, [x5, #(\offset*64)]
    ldp q18, q19, [x5, #(\offset*64+32)]
.if \residual
    ldr q20, [x4, #(\offset*16)]
    movi v24.4s, #0
    movi v25.4s, #0
    ushr v21.16b, v20.16b, #2
    ushr v22.16b, v20.16b, #4
    ushr v23.16b, v20.16b, #6
    and v20.16b, v20.16b, v30.16b
    and v21.16b, v21.16b, v30.16b
    and v22.16b, v22.16b, v30.16b
.else
    ldp q20, q22, [x0, #(\offset*32)]
    movi v24.4s, #0
    movi v25.4s, #0
    // Recenter both nibbles and keep each in the high four bits.
    eor v20.16b, v20.16b, v30.16b
    eor v22.16b, v22.16b, v30.16b
    and v21.16b, v20.16b, v31.16b
    and v23.16b, v22.16b, v31.16b
    shl v20.16b, v20.16b, #4
    shl v22.16b, v22.16b, #4
.endif
    movi v26.4s, #0
    movi v27.4s, #0
    sdot v24.4s, v20.16b, v16.16b
    sdot v25.4s, v21.16b, v17.16b
    sdot v26.4s, v22.16b, v18.16b
    sdot v27.4s, v23.16b, v19.16b
    sshll v6.4s, v7.4h, #0
    ext v7.16b, v7.16b, v7.16b, #8
    addp v24.4s, v24.4s, v25.4s
    addp v26.4s, v26.4s, v27.4s
    addp v24.4s, v24.4s, v26.4s
    mla v2.4s, v24.4s, v6.4s
.endm

.macro block residual
    ldr q28, [x0, #128]
    ldr h29, [x0, #144]
    ldr s5, [x2]
    add x5, x2, #4
    movi v2.4s, #0
    sshll v7.8h, v28.8b, #0
    fcvt s29, h29
.if !\residual
    ldp q16, q17, [x3]
    ldp q18, q19, [x3, #32]
    sshll2 v20.8h, v28.16b, #0
    abs v21.8h, v7.8h
    abs v22.8h, v20.8h
    smull v3.4s, v16.4h, v7.4h
    smull v4.4s, v18.4h, v21.4h
    smlal2 v3.4s, v16.8h, v7.8h
    smlal2 v4.4s, v18.8h, v21.8h
    smlal v3.4s, v17.4h, v20.4h
    smlal v4.4s, v19.4h, v22.4h
    smlal2 v3.4s, v17.8h, v20.8h
    smlal2 v4.4s, v19.8h, v22.8h
.endif
    groups 0, \residual
    fmul s5, s5, s29
    groups 1, \residual
    sshll2 v7.8h, v28.16b, #0
    groups 2, \residual
    groups 3, \residual
    addv s2, v2.4s
    add x0, x0, #146
    add x2, x2, #292
.endm

// (High*, blocks, Activation*, Bounds*, partial*) -> {lower, upper}
.p2align 5
.global oxe_plane_interval
.type oxe_plane_interval,%function
oxe_plane_interval:
.Linterval:
    movi v30.16b, #0x88
    movi v31.16b, #0xf0
    movi v0.2s, #0
1:
    prfm pldl1keep, [x0, #1024]
    prfm pldl1keep, [x0, #1088]
    block 0
    // Signed nibbles stay shifted by four through the dot (<= 2^29).
    // Divide once per block to restore the two zero residual bits.
    sshr v2.2s, v2.2s, #2
    // center +/- radius is always even, including negative scales.
    shsub v6.4s, v3.4s, v4.4s
    shadd v4.4s, v3.4s, v4.4s
    addv s3, v6.4s
    addv s4, v4.4s
    str s2, [x4], #4
    dup v2.2s, v2.s[0]
    zip1 v3.2s, v3.2s, v4.2s
    add x3, x3, #64
    add v3.2s, v3.2s, v2.2s
    dup v5.2s, v5.s[0]
    scvtf v3.2s, v3.2s
    fcmgt v6.2s, v5.2s, #0
    fmul v3.2s, v3.2s, v5.2s
    rev64 v4.2s, v3.2s
    bsl v6.8b, v3.8b, v4.8b
    subs w1, w1, #1
    fadd v0.2s, v0.2s, v6.2s
    b.ne 1b
    mov s1, v0.s[1]
    ret
.size oxe_plane_interval,.-oxe_plane_interval

// (High*, blocks, Activation*, partial*, Low*) -> score
.p2align 5
.global oxe_plane_refine
.type oxe_plane_refine,%function
oxe_plane_refine:
.Lrefine:
    movi v30.16b, #3
    fmov s0, wzr
1:
    block 1
    ldr s3, [x3], #4
    add x4, x4, #64
    add v2.2s, v2.2s, v3.2s
    subs w1, w1, #1
    scvtf s2, s2
    fmul s2, s2, s5
    fadd s0, s0, s2
    b.ne 1b
    ret
.size oxe_plane_refine,.-oxe_plane_refine

// (Hit*, k, score, id). Stable descending score, ascending id on ties.
.p2align 5
.global oxe_plane_insert
.type oxe_plane_insert,%function
oxe_plane_insert:
.Linsert:
    add x3, x0, w1, uxtw #3
    mov x4, x3
1:
    ldur s1, [x3, #-8]
    ldur w5, [x3, #-4]
    fcmp s0, s1
    b.mi 3f
    b.gt 2f
    cmp w2, w5
    b.ge 3f
2:
    cmp x3, x4
    b.eq 4f
    str s1, [x3]
    str w5, [x3, #4]
4:
    sub x3, x3, #8
    cmp x3, x0
    b.ne 1b
3:
    cmp x3, x4
    b.eq 5f
    str s0, [x3]
    str w2, [x3, #4]
5:
    ret
.size oxe_plane_insert,.-oxe_plane_insert

// Scan one contiguous partition. Private calls target local labels whose
// clobbers are x0-x5 and caller-saved SIMD only. x6-x17 stay live throughout.
// Return the number of refined rows, or -1 to discard the whole partition.
.p2align 5
.global oxe_plane_scan
.type oxe_plane_scan,%function
oxe_plane_scan:
    mov x17, x30
    mov w12, w6
    mov w13, w7
    mov x6, x0                // high row
    mov x7, x1                // low row
    mov x8, x2                // ScanLane[0]
    mov w9, #48
    umaddl x9, w3, w9, x8     // lane end
    mov w10, w4               // blocks
    mov w11, w5               // k
    mov w16, #0
.Lrow:
    mov x14, x8
    mov w15, #0
.Lcert:
    mov x0, x6
    mov w1, w10
    ldr x2, [x14]
    ldp x3, x4, [x14, #32]
    bl .Linterval
    // Reject nonfinite bounds and endpoints that would expand to infinity.
    mov w0, #0x7f800000
    sub w0, w0, #1
    fmov s2, w0
    fneg s3, s2
    fcmp s0, s3
    b.le .Linvalid
    fcmp s1, s2
    b.pl .Linvalid
    cbnz w15, .Lcert_next
    // nextafter(upper,+inf), including both signed zeros.
    fmov w1, s1
    fcmp s1, #0
    csel w1, wzr, w1, eq
    add w2, w1, #1
    sub w1, w1, #1
    csel w1, w1, w2, mi
    fmov s1, w1
    ldr x0, [x14, #8]
    add x0, x0, w11, uxtw #3
    ldur s2, [x0, #-8]
    fcmp s1, s2
    cset w15, ge
    ldr w2, [x14, #24]
    cbz w2, .Lcert_next
    ldr x1, [x14, #16]
.Lwatch:
    ldr w3, [x1, #4]
    add x1, x1, #8
    cmp w3, w12
    cinc w15, w15, eq
    subs w2, w2, #1
    b.ne .Lwatch
.Lcert_next:
    add x14, x14, #48
    cmp x14, x9
    b.ne .Lcert
    cbz w15, .Lnext
    add w16, w16, #1
    mov x14, x8
.Lexact:
    mov x0, x6
    mov w1, w10
    ldr x2, [x14]
    ldr x3, [x14, #40]
    mov x4, x7
    bl .Lrefine
    fmov w0, s0
    ubfx w0, w0, #23, #8
    cmp w0, #255
    b.eq .Linvalid
    ldr w2, [x14, #24]
    cbz w2, .Lrank
    ldr x1, [x14, #16]
.Lrecord:
    ldr w3, [x1, #4]
    cmp w3, w12
    b.ne 1f
    str s0, [x1]
1:
    add x1, x1, #8
    subs w2, w2, #1
    b.ne .Lrecord
.Lrank:
    ldr x0, [x14, #8]
    mov w1, w11
    mov w2, w12
    bl .Linsert
    add x14, x14, #48
    cmp x14, x9
    b.ne .Lexact
.Lnext:
    mov w0, #146
    add w12, w12, #1
    umaddl x6, w10, w0, x6
    add x7, x7, x10, lsl #6
    cmp w12, w13
    b.ne .Lrow
    mov w0, w16
    ret x17
.Linvalid:
    mov w0, #-1
    ret x17
.size oxe_plane_scan,.-oxe_plane_scan
.section .note.GNU-stack,"",%progbits
