#include <metal_stdlib>
using namespace metal;
// One independently bounded stream per thread. All rows have a two-byte guard.
kernel void scalar(device const uchar *src [[buffer(0)]],
                device uchar *dst [[buffer(1)]],
                constant ushort *lut [[buffer(2)]],
                device const uint2 *index [[buffer(3)]],
                uint lane [[thread_position_in_grid]]) {
    uint2 tile=index[lane/32];
    src += tile.x+(lane%32)*tile.y;
    dst += lane * 210;
    uint pos = 0;
    for (uint i = 0; i < 210; i += 4) {
        uint packed = 0;
        for (uint bit = 0; bit < 8; ++bit) {
            uint j = pos >> 3;
            uint w = src[j] | (uint(src[j+1]) << 8) | (uint(src[j+2]) << 16);
            uint entry = lut[(w >> (pos & 7)) & 1023];
            pos += entry >> 8;
            packed |= (((entry & 15) * 0x204081u) & 0x01010101u) << bit;
        }
        for (uint b = 0; b < min(4u,210-i); ++b)
            dst[i+b] = uchar(packed >> (8*b));
    }
}
kernel void raw(device const uchar *src [[buffer(0)]],
                device uchar *dst [[buffer(1)]],
                uint lane [[thread_position_in_grid]]) {
    for (uint i = 0; i < 210; ++i) dst[lane*210+i] = src[lane*210+i];
}

// Two canonical codes fit in ten bits. Stage the pair table once per
// 256 streams. Each group of eight codes consumes at most 40 bits.
kernel void luth(device const uchar *src [[buffer(0)]],
                 device uchar *dst [[buffer(1)]],
                 constant ushort *lut [[buffer(2)]],
                 device const uint2 *index [[buffer(3)]],
                 uint lane [[thread_position_in_grid]],
                 uint tid [[thread_index_in_threadgroup]]) {
    threadgroup ushort pairs[1024];
    for (uint i=tid; i<1024; i+=256) {
        ushort a=lut[i], b=lut[i>>(a>>8)];
        pairs[i]=(a&15)|((b&15)<<4)|((a&0xff00)+(b&0xff00));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint2 tile=index[lane/32];
    src += tile.x+(lane%32)*tile.y;
    dst += lane*210;
    uint pos=0;
    for (uint i=0; i<210; i+=4) {
        device const uchar *p=src+(pos>>3);
        uint lo=as_type<uint>(*((device const packed_uchar4 *)p));
        uint hi=as_type<uint>(*((device const packed_uchar4 *)(p+4)));
        uint shift=pos&7, packed=0;
        for (uint bit=0; bit<8; bit+=2) {
            // At most 37 bits precede the final pair.
            uint word=shift>=32 ? hi>>(shift&31) :
                (lo>>shift) | (shift ? hi<<(32-shift) : 0u);
            uint pair=pairs[word&1023];
            shift+=pair>>8;
            uint a=((pair&15)*0x204081u)&0x01010101u;
            uint b=(((pair>>4)&15)*0x204081u)&0x01010101u;
            packed|=(a|(b<<1))<<bit;
        }
        pos=(pos&~7u)+shift;
        for (uint b=0; b<min(4u,210-i); ++b) dst[i+b]=uchar(packed>>(8*b));
    }
}
