#include <metal_stdlib>
using namespace metal;
// One independently bounded stream per thread. All rows have a two-byte guard.
kernel void luth(device const uchar *src [[buffer(0)]],
                device uchar *dst [[buffer(1)]],
                constant ushort *lut [[buffer(2)]],
                constant uint &stride [[buffer(3)]],
                uint lane [[thread_position_in_grid]]) {
    src += lane * stride;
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
