// SPDX-License-Identifier: MIT
// LLVM MC assembler macros for the v73 forms absent in LLVM a5871cf.
// Public ISA fields: Rs[20:16], packet parse[15:14], Rt[12:8].
// Parse 01 continues the pair, 11 ends it. Never split a multiply packet.
.macro oxn_dot a, ar, w, wr
.word 0x920040e0 | (\a << 16) | (\ar << 8)
.word 0x9200e0e0 | (\w << 16) | (\wr << 8)
.endm
.macro oxn_clear
.word 0xa6e0c011
.endm
.macro oxn_after_ub dst, range, retain
.word 0xa6e0c006 | (\dst << 16) | (\range << 8) | (\retain << 3)
.endm
.macro oxn_after_uh dst, range
.word 0xa6e0e00b | (\dst << 16) | (\range << 8)
.endm
// Legacy fused FP16 convert + store, distinct from mxmem(...)=cvt.
.macro oxn_after_hf dst, range
.word 0xa6e0e004 | (\dst << 16) | (\range << 8)
.endm
