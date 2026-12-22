// SPDX-License-Identifier: MIT
// x0 tile, x1 token-major Activation128 + phase offset, x2 token-major
// [T,16] i32 partials, x3 T, w4 CodeId, x5 plain8 row stride.
// Keep v8-v15 untouched. v16..19 hold four rows, one vector per phase.
.macro join dst,hi,lo,shift
 extr w14, w\hi, w\lo, #\shift
 mov \dst, w14
.endm
.macro windows b
.if \b == 8
 ldr q19,[x0],16
 ext v20.16b,v31.16b,v19.16b,#12
 mov v31.16b,v19.16b
.elseif \b == 6
 ldp w8,w9,[x0],8
 ldr w10,[x0],4
 lsr w14,w8,8
 fmov s19,w14
 join v19.s[1],8,9,16
 join v19.s[2],9,10,24
 mov v19.s[3],w10
 bic v19.4s,#255,lsl #24
 ext v20.16b,v31.16b,v19.16b,#12
 mov v31.16b,v19.16b
.else
 ldp w8,w9,[x0],8
 ldp w10,w11,[x0],8
 ldr w12,[x0],4
.if \b == 10
 join v20.s[0],7,8,24
 join v20.s[1],8,9,16
 join v20.s[2],9,10,8
 mov v20.s[3],w11
 join v19.s[0],8,9,24
 join v19.s[1],9,10,16
 join v19.s[2],10,11,8
 mov v19.s[3],w12
 mov w7,w12
.else
 ldr w13,[x0],4
 join v20.s[0],7,8,16
 mov v20.s[1],w9
 join v20.s[2],10,11,16
 mov v20.s[3],w12
 join v19.s[0],8,9,16
 mov v19.s[1],w10
 join v19.s[2],11,12,16
 mov v19.s[3],w13
 join v16.s[0],7,8,20
 join v16.s[1],8,9,4
 join v16.s[2],10,11,20
 join v16.s[3],11,12,4
 mov w7,w13
.endif
.endif
.if \b == 6
 ushr v16.4s,v19.4s,#18
 sli v16.4s,v20.4s,#6
 ushr v17.4s,v19.4s,#12
 sli v17.4s,v20.4s,#12
 ushr v18.4s,v19.4s,#6
 sli v18.4s,v20.4s,#18
.else
.if \b != 12
 ushr v16.4s,v19.4s,#(3*\b)
 sli v16.4s,v20.4s,#(32-3*\b)
.endif
 ushr v17.4s,v19.4s,#(2*\b)
 sli v17.4s,v20.4s,#(32-2*\b)
 ushr v18.4s,v19.4s,#\b
 sli v18.4s,v20.4s,#(32-\b)
.endif
.if \b == 6
 bic v16.4s,#255,lsl #24
 bic v17.4s,#255,lsl #24
 bic v18.4s,#255,lsl #24
 bic v19.4s,#255,lsl #24

.endif
.endm

// Deinterleave planar fine words into v20..v23, one byte per weight.
.macro fine f
.if \f == 1
 ldr d0,[x6],8
 ushr v1.8b,v0.8b,#4
 zip1 v20.4s,v0.4s,v1.4s
 ushr v21.16b,v20.16b,#1
 ushr v22.16b,v20.16b,#2
 ushr v23.16b,v20.16b,#3
.elseif \f == 2
 ldr q20,[x6],16
 ushr v21.16b,v20.16b,#2
 ushr v22.16b,v20.16b,#4
 ushr v23.16b,v20.16b,#6
.elseif \f == 3
 ld3 {v0.2s,v1.2s,v2.2s},[x6],24
 zip1 v20.4s,v0.4s,v2.4s
 ushr v21.16b,v20.16b,#3
 ushr v3.8b,v0.8b,#6
 ushr v4.8b,v1.8b,#4
 movi v5.8b,#4
 and v4.8b,v4.8b,v5.8b
 orr v3.8b,v3.8b,v4.8b
 zip1 v22.4s,v1.4s,v3.4s
 ushr v3.8b,v1.8b,#7
 ushr v4.8b,v2.8b,#5
 movi v5.8b,#6
 and v4.8b,v4.8b,v5.8b
 orr v3.8b,v3.8b,v4.8b
 ushr v1.8b,v1.8b,#3
 zip1 v23.4s,v1.4s,v3.4s
.elseif \f == 4
 ld2 {v20.4s,v21.4s},[x6],32
 mov v22.16b,v21.16b
 ushr v21.16b,v20.16b,#4
 ushr v23.16b,v22.16b,#4
.endif
.endm
.macro phase r,p,fr,q,f,sc,delta,d
 mul v0.4s,v\r\().4s,v24.s[\p]
.if \q == 0
 and v1.16b,v0.16b,v26.16b
 shl v2.4s,v1.4s,#4
 add v0.4s,v0.4s,v1.4s
 add v\r\().4s,v0.4s,v2.4s
.else
.if \q >= 3
 mul v1.4s,v\r\().4s,v25.s[\p]
.endif
 ushr v2.16b,v0.16b,#4
 and v0.16b,v0.16b,v26.16b
 add v\r\().16b,v0.16b,v2.16b
.if \q >= 3
 and v2.16b,v1.16b,v26.16b
 add v\r\().16b,v\r\().16b,v2.16b
.endif
.if \q == 4
 ushr v1.16b,v1.16b,#4
 add v\r\().16b,v\r\().16b,v1.16b
.endif
.if \sc != 1
 mul v\r\().16b,v\r\().16b,v28.16b
.endif
.if \f != 0
 and v0.16b,v\fr\().16b,v29.16b
 mla v\r\().16b,v0.16b,v30.16b
.endif
.endif
.if \d != 0
 sub v\r\().16b,v\r\().16b,v27.16b
.endif
.endm
.macro kernel label,b,f,q,sc,delta,d
\label:
.if \q == 0
 ldr q24,Lsyav
 movi v26.16b,#135
.else
 ldr q24,Lk0
 ldr q25,Lk1
 movi v26.16b,#15
.endif
 movi v27.16b,#\d
 movi v28.16b,#\sc
 movi v29.16b,#((1<<\f)-1)
 movi v30.16b,#\delta
 add x6,x0,#(8*\b)
 ldur w7,[x6,#-4]
 mov v31.s[3],w7
 mov w4,#4
1:
 windows \b
 fine \f
 phase 16,0,20,\q,\f,\sc,\delta,\d
 phase 17,1,21,\q,\f,\sc,\delta,\d
 phase 18,2,22,\q,\f,\sc,\delta,\d
 phase 19,3,23,\q,\f,\sc,\delta,\d
 adr x15,2f
 b Ldot
2:
 add x2,x2,#16
 subs w4,w4,#1
 b.ne 1b
 ret
.endm
.text
.p2align 4
Lk0: .long 0xA4B0A0D3,0x56A38BFB,0x67BC822D,0xED744423
Lk1: .long 0xCA260199,0xE0A3BAE7,0x30541CA5,0x6764AA37
Lsyav: .long 0x229C08B7,0x1721C301,0x1CBE79B1,0xEF93FDED
#include "fitq_dual.inc"
// x24 remaining A8 blocks, x25 phase in bytes. Each group spans
// min(512, remaining K) columns. Gather only this tile, including a
// short final group, before entering the canonical SyAv decoder.
.macro grouped label,size,target
\label:
 sub x8,x5,x24,lsl #7
 add x8,x8,x25
 and x9,x8,#-512
 sub x10,x5,x9
 mov x11,#512
 cmp x10,x11
 csel x10,x10,x11,lo
 and x8,x8,#511
 add x0,x0,x8
 mov x11,#(\size/16)
 madd x0,x9,x11,x0
 ld1 {v0.16b},[x0],x10
 ld1 {v1.16b},[x0],x10
 ld1 {v2.16b},[x0],x10
 sub sp,sp,#96
.if \size == 80
 // T2p5 stores the fifth word of each bank together in plane five.
 ld1 {v3.16b},[x0],x10
 ldr q4,[x0]
 str q0,[sp]
 stur q1,[sp,#20]
 stur q2,[sp,#40]
 stur q3,[sp,#60]
 str s4,[sp,#16]
 add x8,sp,#36
 st1 {v4.s}[1],[x8]
 add x8,sp,#56
 st1 {v4.s}[2],[x8]
 add x8,sp,#76
 st1 {v4.s}[3],[x8]
.else
 stp q0,q1,[sp]
 str q2,[sp,#32]
.if \size == 64
 ldr q3,[x0]
 str q3,[sp,#48]
.endif
.endif
 mov x0,sp
 str x30,[sp,#80]
 bl \target
 ldr x30,[sp,#80]
 add sp,sp,#96
 ret
.endm

.macro entry name
.globl \name
\name:
#ifdef PACKED_MM
 sub sp,sp,#256
 pack_tokens
 mov x16,x30
 mov x17,x2
 transpose_pairs zip
 bl 4f
 transpose_pairs uzp
 add sp,sp,#256
 ret x16
4:
#endif
 adr x7,Ldispatch
 add x7,x7,w4,uxtw #2
 br x7
Ldispatch:
 b Lfq2
 b Lfq25
 b Lfq3
 b Lfq35
 b Lfq4
 b Lfq45
 b Lfq5
 b Lfq55
 b Lfq6
 b Lplain
 b Lt2
 b Lt25
 b Lt3
 b Lfq35
 b Lfq4
 b Lfq5
 b Lt6
 b Lt15
 b Lgroup15
 b Lgroup2
 b Lgroup25
 grouped Lgroup15,48,Lt15
 grouped Lgroup2,64,Lt2
 grouped Lgroup25,80,Lt25
 kernel Lt15,6,0,0,1,0,128
 kernel Lfq2,8,0,3,1,0,0
 dual_kernel Lfq25,10,32
 kernel Lfq3,8,1,2,1,8,0
 dual_kernel Lfq35,6,24
 kernel Lfq4,8,2,3,1,4,0
 kernel Lfq45,10,2,3,1,4,0
 kernel Lfq5,8,3,3,4,7,128
 kernel Lfq55,6,4,3,3,4,128
 dual_kernel Lfq6,8,32
 kernel Lt2,8,0,0,1,0,128
 kernel Lt25,10,0,0,1,0,128
 kernel Lt3,12,0,0,1,0,128
 kernel Lt6,8,4,3,4,3,128
Lplain:
 mov w4,#4
 movi v27.16b,#128
1:
 ldr q0,[x0]
 add x0,x0,x5
 eor v0.16b,v0.16b,v27.16b
 ldr q1,[x0]
 add x0,x0,x5
 eor v1.16b,v1.16b,v27.16b
 ldr q2,[x0]
 add x0,x0,x5
 eor v2.16b,v2.16b,v27.16b
 ldr q3,[x0]
 add x0,x0,x5
 eor v3.16b,v3.16b,v27.16b

 trn1 v4.4s,v0.4s,v1.4s
 trn2 v5.4s,v0.4s,v1.4s
 trn1 v6.4s,v2.4s,v3.4s
 trn2 v7.4s,v2.4s,v3.4s
 trn1 v16.2d,v4.2d,v6.2d
 trn1 v17.2d,v5.2d,v7.2d
 trn2 v18.2d,v4.2d,v6.2d
 trn2 v19.2d,v5.2d,v7.2d
 adr x15,2f
 b Ldot
2:
 add x2,x2,#16
 subs w4,w4,#1
 b.ne 1b
 ret
.endm
