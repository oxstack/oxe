#include "oxe_asm_macros.h"
// x0 = 768 code bytes, x1 = eight Q8_K blocks, x2 = row metadata,
// d0 = upward rounded activation norm. Return the widened bound in d0.
// For each triple of vectors, bits 0:2 and 3:5 encode six groups.
// The top two bits of each byte jointly store the remaining two groups.
.text
.macro pair src
    and v4.16b,v\src\().16b,v16.16b
    ushr v5.16b,v\src\().16b,#3
    ldp q6,q7,[x1],#32
    and v5.16b,v5.16b,v16.16b
    sub v4.16b,v4.16b,v17.16b
    sub v5.16b,v5.16b,v17.16b
    sdot v18.4s,v4.16b,v6.16b
    sdot v19.4s,v5.16b,v7.16b
.endm
.macro plane3_body name,keep=0
.p2align 6
OXE_FUNC_BEGIN(\name)
OXE_SYM(\name):
    fmov d20,d0
    movi v16.16b,#7
    movi v17.16b,#4
    movi v21.2d,#0
    mov w3,#8
1:
.if \keep
    prfm pldl1keep,[x0,#1152]
.else
    prfm pldl1strm,[x0,#1152]
.endif
    ldr s22,[x1],#4
    movi v18.4s,#0
    movi v19.4s,#0
    .irp half,0,1
    .if \half
    ldr q0,[x0]
    .if \keep
    ldp q1,q2,[x0,#16]
    .else
    ldnp q1,q2,[x0,#16]
    .endif
    .else
    .if \keep
    ldp q0,q1,[x0]
    .else
    ldnp q0,q1,[x0]
    .endif
    ldr q2,[x0,#32]
    .endif
    add x0,x0,#48
    pair 0
    pair 1
    pair 2
    ushr v4.16b,v0.16b,#6
    ushr v5.16b,v1.16b,#6
    ushr v0.16b,v2.16b,#4
    ushr v1.16b,v2.16b,#5
    ldp q6,q7,[x1],#32
    and v0.16b,v0.16b,v17.16b
    and v1.16b,v1.16b,v17.16b
    orr v4.16b,v4.16b,v0.16b
    orr v5.16b,v5.16b,v1.16b
    sub v4.16b,v4.16b,v17.16b
    sub v5.16b,v5.16b,v17.16b
    sdot v18.4s,v4.16b,v6.16b
    sdot v19.4s,v5.16b,v7.16b
    .endr
    add x1,x1,#32
    add v18.4s,v18.4s,v19.4s
    addv s18,v18.4s
    scvtf s18,s18
    fcvt d18,s18
    fcvt d22,s22
    fmadd d21,d22,d18,d21
    subs w3,w3,#1
    b.ne 1b
    ldp s1,s2,[x2]
    ldr s3,[x2,#8]
    fcvt d1,s1
    fcvt d2,s2
    fcvt d3,s3
    fadd d2,d2,d3
    fmul d0,d2,d20
    fmadd d0,d21,d1,d0
    ret
OXE_FUNC_END(\name)
.endm
plane3_body oxe_plane3_upper,0
#ifdef __linux__
plane3_body oxe_plane3_upper_keep,1
#endif
.purgem plane3_body
OXE_STACK_NOTE
