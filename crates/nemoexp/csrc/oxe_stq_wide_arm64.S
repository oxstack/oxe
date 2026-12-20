// Same ABI as oxe_stq_column, with full eight-entry offset and value
// arrays. Preserve d8-d11 in caller-saved GPRs across the tile loop.
// x8..x15 hold independent output cursors. Each row consumes 32
// weights and advances by 128 bytes. Only active cursors are dereferenced.
.macro apply_row ptr, scale, count, rate
.if \rate == 6
    // The window LUT lives in v27, freeing v24 for one broadcast.
    // Finish each 64-byte half separately to keep M5/M6 ahead on M2.
    dup v24.4s,\scale
    ldp q0,q1,[\ptr]
    ldp q2,q3,[\ptr,#32]
    fmla v0.4s,v6.4s,v24.4s
    fmla v1.4s,v7.4s,v24.4s
    fmla v2.4s,v22.4s,v24.4s
    fmla v3.4s,v23.4s,v24.4s
    stp q0,q1,[\ptr]
    stp q2,q3,[\ptr,#32]
    ldp q4,q5,[\ptr,#64]
    ldp q16,q17,[\ptr,#96]
    fmla v4.4s,v18.4s,v24.4s
    fmla v5.4s,v19.4s,v24.4s
    fmla v16.4s,v20.4s,v24.4s
    fmla v17.4s,v21.4s,v24.4s
    stp q4,q5,[\ptr,#64]
    stp q16,q17,[\ptr,#96]
.else
    ldp q0,q1,[\ptr]
    ldp q2,q3,[\ptr,#32]
    ldp q4,q5,[\ptr,#64]
    ldp q16,q17,[\ptr,#96]
    fmla v0.4s,v6.4s,\scale
    fmla v1.4s,v7.4s,\scale
    fmla v2.4s,v22.4s,\scale
    fmla v3.4s,v23.4s,\scale
    fmla v4.4s,v18.4s,\scale
    fmla v5.4s,v19.4s,\scale
    fmla v16.4s,v20.4s,\scale
    fmla v17.4s,v21.4s,\scale
    stp q0,q1,[\ptr]
    stp q2,q3,[\ptr,#32]
    stp q4,q5,[\ptr,#64]
    stp q16,q17,[\ptr,#96]
.endif
    add \ptr,\ptr,#128
.if \count < 8
    cmp x5,#\count
    b.eq 1f
.endif
.endm

.macro wide_add lane, rate
.if (\lane & 1) == 0
    sparse_expand v6,v7,v22,v23
.else
    sparse_expand v18,v19,v20,v21
    apply_row x8,v10.s[0],1,\rate
    apply_row x9,v10.s[1],2,\rate
    apply_row x10,v10.s[2],3,\rate
    apply_row x11,v10.s[3],4,\rate
    apply_row x12,v11.s[0],5,\rate
    apply_row x13,v11.s[1],6,\rate
    apply_row x14,v11.s[2],7,\rate
    apply_row x15,v11.s[3],8,\rate
1:
.endif
.endm

.macro wide_column rate
.p2align 4
.ifdef OXE_DARWIN
.globl _oxe_stq_wide_\rate
_oxe_stq_wide_\rate:
.else
.global oxe_stq_wide_\rate
oxe_stq_wide_\rate:
.endif
    ldr q24,[x3]
    // Both tables have eight initialized entries, including unused lanes.
    fmov x16,d8
    fmov x17,d9
    fmov x7,d10
    fmov x3,d11
    ldp q8,q9,[x4]
    ldp x8,x9,[x1]
    ldp x10,x11,[x1,#16]
    ldp x12,x13,[x1,#32]
    ldp x14,x15,[x1,#48]
.irp i,8,9,10,11,12,13,14,15
    add x\i,x2,x\i
.endr
    column_tiles 1,\rate
    fmov d8,x16
    fmov d9,x17
    fmov d10,x7
    fmov d11,x3
    ret
.endm
.irp rate,4,5,6
    wide_column \rate
.endr
