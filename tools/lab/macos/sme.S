// Standalone single-thread throughput probe. Enter with streaming mode and ZA off.
.text
.p2align 4
.globl _sme_trial
_sme_trial:
    smstart
    cntw x2
    ptrue p0.s
    fmov z0.s, #1.0
    zero {za}
1:
    .rept 8
    fmopa za0.s, p0/m, p0/m, z0.s, z0.s
    fmopa za1.s, p0/m, p0/m, z0.s, z0.s
    fmopa za2.s, p0/m, p0/m, z0.s, z0.s
    fmopa za3.s, p0/m, p0/m, z0.s, z0.s
    .endr
    subs x0,x0,#1
    b.ne 1b
    mov w12, #0
2:
    .irp t,0,1,2,3
    st1w {za\t\()h.s[w12,0]}, p0, [x1]
    addvl x1,x1,#1
    .endr
    add w12,w12,#1
    cmp w12,w2
    b.lo 2b
    smstop
    mov x0,x2
    ret
