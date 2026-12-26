// The extra eight bytes store four odd-step bits in each nibble.
// Insert bit 4 in either lookup order. Reuse the two mask registers
// for the expanded LUT, then restore them for the next step.
.macro stq_high index, t, low_mask, high_mask
    ldr d29,[x0,#48]
    ushr v31.8b,v29.8b,#4
    ins v29.d[1],v31.d[0]
    shl v31.16b,v29.16b,#(4-(\t/2))
    movi v30.16b,#16
    bit \index\().16b,v31.16b,v30.16b
    ldp q29,q30,[x3]
    tbl v31.16b,{v29.16b,v30.16b},\index\().16b
    movi v29.16b,#\low_mask
    movi v30.16b,#\high_mask
.endm
