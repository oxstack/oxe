// SPDX-License-Identifier: MIT
// x0 tile, x1 token-major Activation128 + phase offset, x2 token-major
// [T,16] i32 partials, x3 T, w4 CodeId, x5 plain8 row stride.
// Keep v8-v15 untouched. v16..19 hold four rows, one vector per phase.
.macro wide_windows a,b,c,d
 // T3: six words ABCDEF and the previous word G. Interleave
 // GACD, ABDE and BCEF, then splice the alternating 48-bit banks.
 ld3 {v0.2s,v1.2s,v2.2s},[x0],24
 ext v3.8b,v31.8b,v2.8b,#4
 mov v31.8b,v2.8b
 zip1 v4.4s,v3.4s,v0.4s
 zip1 v3.4s,v0.4s,v1.4s
 zip1 v5.4s,v1.4s,v2.4s
 ushl v\a\().4s,v4.4s,v28.4s
 ushl v0.4s,v3.4s,v29.4s
 ushl v6.4s,v4.4s,v25.4s
 ushl v1.4s,v3.4s,v30.4s
 ushl v\d\().4s,v3.4s,v25.4s
 ushl v2.4s,v5.4s,v30.4s
 orr v\a\().16b,v\a\().16b,v0.16b
 orr v6.16b,v6.16b,v1.16b
 orr v\d\().16b,v\d\().16b,v2.16b
 ushr v\b\().4s,v\d\().4s,#24
 sli v\b\().4s,v6.4s,#8
 ushr v\c\().4s,v\d\().4s,#12
 sli v\c\().4s,v6.4s,#20
.endm
.macro windows b,f
.if \b == 8
 ldr q19,[x0],16
 ext v20.16b,v31.16b,v19.16b,#12
 mov v31.16b,v19.16b
.elseif \b == 10
 // Five-word bank, matching the dual decoder. The final load ends at
 // byte 20 even for a tile ending immediately before a guard page.
 ldr q0,[x0]
 ldur q1,[x0,#4]
 add x0,x0,#20
 ext v2.16b,v31.16b,v0.16b,#12
 mov v31.16b,v1.16b
 ushl v19.4s,v0.4s,v28.4s
 ushl v20.4s,v2.4s,v28.4s
.if \f == 0
 ushl v1.4s,v1.4s,v25.4s
 ushl v0.4s,v0.4s,v25.4s
.else
 ushl v1.4s,v1.4s,v27.4s
 ushl v0.4s,v0.4s,v27.4s
.endif
 orr v19.16b,v19.16b,v1.16b
 orr v20.16b,v20.16b,v0.16b
.else
 wide_windows 16,17,18,19
.endif
.if \b != 12
 ushr v16.4s,v19.4s,#(3*\b)
 sli v16.4s,v20.4s,#(32-3*\b)
 ushr v17.4s,v19.4s,#(2*\b)
 sli v17.4s,v20.4s,#(32-2*\b)
 ushr v18.4s,v19.4s,#\b
 sli v18.4s,v20.4s,#(32-\b)
.endif
.endm

// Deinterleave planar fine words into v20..v23, one byte per weight.
.macro fine f
.if \f == 2
 ldr q20,[x6],16
 ushr v21.16b,v20.16b,#2
 ushr v22.16b,v20.16b,#4
 ushr v23.16b,v20.16b,#6
.elseif \f == 3
 ld3 {v0.2s,v1.2s,v2.2s},[x6],24
 zip1 v20.4s,v0.4s,v2.4s
 ushr v21.16b,v20.16b,#3
 ushr v3.8b,v0.8b,#6
 ushr v4.8b,v1.8b,#6
 sli v3.8b,v4.8b,#2
 zip1 v22.4s,v1.4s,v3.4s
 ushr v3.8b,v1.8b,#7
 ushr v4.8b,v2.8b,#6
 sli v3.8b,v4.8b,#1
 ushr v1.8b,v1.8b,#3
 zip1 v23.4s,v1.4s,v3.4s
.elseif \f == 4
 ld2 {v20.4s,v21.4s},[x6],32
 mov v22.16b,v21.16b
 ushr v21.16b,v20.16b,#4
 ushr v23.16b,v22.16b,#4
.endif
.endm
.macro phase r,p,fr,q,f,sc,delta,d,b
 mul v0.4s,v\r\().4s,v24.s[\p]
.if \q == 0
 and v1.16b,v0.16b,v26.16b
.if \b == 12
 // T3 uses v30 for the alternating window shifts.
 shl v2.4s,v1.4s,#4
 add v0.4s,v0.4s,v1.4s
 add v0.4s,v0.4s,v2.4s
.else
 mla v0.4s,v1.4s,v30.4s
.endif
 eor v\r\().16b,v0.16b,v27.16b
.else
.if \q >= 3
 mul v1.4s,v\r\().4s,v25.s[\p]
.endif
 and v\r\().16b,v0.16b,v26.16b
 usra v\r\().16b,v0.16b,#4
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
.if \d != 0
 sub v\r\().16b,v\r\().16b,v27.16b
.endif
.endif
.endm
.macro kernel label,b,f,q,sc,delta,d
\label\()_init:
.if \q == 0
 ldr q24,Lsyav
 movi v26.16b,#135
.else
 ldr q24,Lk0
 ldr q25,Lk1
 movi v26.16b,#15
.endif
 movi v27.16b,#\d
.if \b == 12
 ldr q25,Lwide_left
 ldr q28,Lfirst_left
 ldr q29,Lfirst_right
 ldr q30,Lwide_right
.else
.if \b == 10
 ldr q28,Lleft
 // T2p5 has no second hash. Fq4p5 has no byte offset.
.if \f == 0
 ldr q25,Lright
.else
 ldr q27,Lright
.endif
.else
 movi v28.16b,#\sc
.endif
 movi v29.16b,#((1<<\f)-1)
.if \q == 0
 movi v30.4s,#17
.else
 movi v30.16b,#\delta
.endif
.endif
 adr x7,\label
 ret
\label:
 add x6,x0,#(8*\b)
.if \b <= 10
 ldur q31,[x6,#-16]
.else
 ldur d31,[x6,#-8]
.endif
 mov w4,#4
1:
 windows \b,\f
 fine \f
 phase 16,0,20,\q,\f,\sc,\delta,\d,\b
 phase 17,1,21,\q,\f,\sc,\delta,\d,\b
 phase 18,2,22,\q,\f,\sc,\delta,\d,\b
 phase 19,3,23,\q,\f,\sc,\delta,\d,\b
 adr x15,2f
 mov x8,x1
 mov x9,x2
#ifdef PACKED_MM
 zip1 v20.4s,v16.4s,v17.4s
 zip2 v21.4s,v16.4s,v17.4s
 zip1 v22.4s,v18.4s,v19.4s
 zip2 v23.4s,v18.4s,v19.4s
#endif
 br x14
2:
 add x2,x2,#16
 subs w4,w4,#1
 b.ne 1b
 ret
.endm
.text
.p2align 4
Lwide_left:   .long 16,32,16,32
Lwide_right:  .long -16,0,-16,0
Lfirst_left:  .long 12,28,12,28
Lfirst_right: .long -20,-4,-20,-4
Lk0: .long 0xA4B0A0D3,0x56A38BFB,0x67BC822D,0xED744423
Lk1: .long 0xCA260199,0xE0A3BAE7,0x30541CA5,0x6764AA37
Lsyav: .long 0x229C08B7,0x1721C301,0x1CBE79B1,0xEF93FDED
#include "fitq_dual.inc"
// x24 remaining A8 blocks, x25 phase in bytes. Each group spans
// min(512, remaining K) columns. Gather only this tile, including a
// short final group, before entering the canonical SyAv decoder.
.macro grouped label,size,target
\label\()_init:
 mov x11,x30
 bl \target\()_init
 adr x7,\label
 ret x11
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

// x14 selects the suffix of the unrolled dot loop once per strip or
// standalone tile. Rust validates T=1..16. Each table entry names an
// instruction boundary, including the no-pair tail for odd I8MM.
.macro select_dot
 adr x8,Ldot_offsets
 adr x9,Ldual_offsets
 // Dual decoders in Ldispatch: 0..20.
 mov w10,#0xffff
 movk w10,#31,lsl #16
 lsr w10,w10,w4
 tst w10,#1
 csel x8,x9,x8,ne
#ifdef PACKED_MM
 lsr x9,x3,#1
#else
 mov x9,x3
#endif
 ldrsw x14,[x8,x9,lsl #2]
 add x14,x8,x14
.endm

.macro plain_bank a,b,c,d
 ldr q0,[x0]
 ldr q1,[x0,x5]
 add x0,x0,x5,lsl #1
 ldr q2,[x0]
 ldr q3,[x0,x5]
 add x0,x0,x5,lsl #1
 eor v0.16b,v0.16b,v27.16b
 eor v1.16b,v1.16b,v27.16b
 eor v2.16b,v2.16b,v27.16b
 eor v3.16b,v3.16b,v27.16b
#ifdef PACKED_MM
 trn1 v\a\().2d,v0.2d,v1.2d
 trn1 v\b\().2d,v2.2d,v3.2d
 trn2 v\c\().2d,v0.2d,v1.2d
 trn2 v\d\().2d,v2.2d,v3.2d
#else
 trn1 v4.4s,v0.4s,v1.4s
 trn2 v5.4s,v0.4s,v1.4s
 trn1 v6.4s,v2.4s,v3.4s
 trn2 v7.4s,v2.4s,v3.4s
 trn1 v\a\().2d,v4.2d,v6.2d
 trn1 v\b\().2d,v5.2d,v7.2d
 trn2 v\c\().2d,v4.2d,v6.2d
 trn2 v\d\().2d,v5.2d,v7.2d
#endif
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
 select_dot
 adr x7,Ldispatch
 ldrsw x8,[x7,w4,uxtw #2]
 add x7,x7,x8
 mov x12,x30
 blr x7
 mov x30,x12
 br x7
Ldispatch:
 .long Lfq2_init-Ldispatch
 .long Lfq25_init-Ldispatch
 .long Lfq3_init-Ldispatch
 .long Lfq35_init-Ldispatch
 .long Lfq4_init-Ldispatch
 .long Lfq45_init-Ldispatch
 .long Lfq5_init-Ldispatch
 .long Lfq55_init-Ldispatch
 .long Lfq6_init-Ldispatch
 .long Lplain_init-Ldispatch
 .long Lt2_init-Ldispatch
 .long Lt25_init-Ldispatch
 .long Lt3_init-Ldispatch
 .long Lfq35_init-Ldispatch
 .long Lfq4_init-Ldispatch
 .long Lfq5_init-Ldispatch
 .long Lt6_init-Ldispatch
 .long Lt15_init-Ldispatch
 .long Lgroup15_init-Ldispatch
 .long Lgroup2_init-Ldispatch
 .long Lgroup25_init-Ldispatch
 grouped Lgroup15,48,Lt15
 grouped Lgroup2,64,Lt2
 grouped Lgroup25,80,Lt25
 dual_kernel Lt15,6,24,0,0
 dual_kernel Lfq2,8,32,3,0
 dual_kernel Lfq25,10,32,3,0,2
 dual_kernel Lfq3,8,32,2,1
 dual_kernel Lfq35,6,24,2,2
 dual_kernel Lfq4,8,32,3,2
 dual_kernel Lfq45,10,32,3,2
 dual_kernel Lfq5,8,32,3,3
 dual_kernel Lfq55,6,24,3,4
 dual_kernel Lfq6,8,32,4,4
 dual_kernel Lt2,8,32,0,0
 dual_kernel Lt25,10,32,0,0
 dual_kernel Lt3,12,32,0,0
 dual_kernel Lt6,8,32,3,4
Lplain_init:
 movi v27.16b,#128
 adr x7,Lplain
 ret
Lplain:
 .rept 2
#ifdef PACKED_MM
 // Match the dual SMMLA column pairs without an intermediate transpose.
 plain_bank 7,17,16,19
 plain_bank 18,21,20,23
#else
 plain_bank 16,17,18,19
 plain_bank 20,21,22,23
#endif
 adr x15,2f
 mov x8,x1
 mov x9,x2
 br x14
2:
 add x2,x2,#32
 .endr
 ret
.endm
