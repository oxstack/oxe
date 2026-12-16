// Production fold and pair macros. Specialize the staged output case,
// fully unrolling both 128-wide passes with immediate offsets.
#include "../../crates/qwen4exp/csrc/oxe_gdn_qsa_asm.S"
.text
entry lab_slab
    fmov x17,d9
    fmov s9,s0
    fmov x15,d8
    fmov w16,s2
    add x8,x2,#1024
    add x9,x0,#1024
    mov x10,x4
    clear16
    .irp off,0,64,128,192,256,320,384,448
    operands decay,\off
    pair decay,stp,x2,x0,\off,0,1,16,20,17,21
    pair decay,stp,x8,x9,\off,2,3,18,22,19,23
    operands decay,32+\off
    pair decay,stp,x2,x0,32+\off,0,1,24,28,25,29
    pair decay,stp,x8,x9,32+\off,2,3,26,30,27,31
    .endr
    fold16
    ldr q0,[x5]
    fsub v0.4s,v0.4s,v16.4s
    fmul v0.4s,v0.4s,v1.s[0]
    str q0,[x7]
    clear16
    .irp off,0,64,128,192,256,320,384,448
    operands output,\off
    pair output,stp,x2,x0,\off,0,1,16,20,17,21
    pair output,stp,x8,x9,\off,2,3,18,22,19,23
    operands output,32+\off
    pair output,stp,x2,x0,32+\off,0,1,24,28,25,29
    pair output,stp,x8,x9,32+\off,2,3,26,30,27,31
    .endr
    fold16
    fmov s2,w16
    fmul v16.4s,v16.4s,v2.s[0]
    str q16,[x6]
    fmov d9,x17
    fmov d8,x15
finish lab_slab
