#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

constant float mx[16]={0,1,2,3,4,6,8,12,-0.f,-1,-2,-3,-4,-6,-8,-12};
// A tree reduction across blocks changes the FP32 reference order.
// Gather eight coalesced products into each of the four original sums.
inline float ordered_sum(float acc,float term,uint lane) {
    for (ushort i=0;i<8;++i) acc+=simd_shuffle(term,ushort(i*4+lane%4));
    return acc;
}
kernel void panel(device const uchar4 *q, device const float4 *x, device float *y,
                  constant uint *dims, uint row [[threadgroup_position_in_grid]],
                  uint lane [[thread_index_in_simdgroup]]) {
    uint n=dims[0], k=dims[1], width=dims[2], blocks=k/width;
    if (row>=n) return;
    size_t nibble=size_t(n)*k/2;
    device const uchar *meta=(device const uchar *)q+nibble;
    uint j=lane/4;
    float acc=0;
    for (uint i=0;i<blocks;++i) {
        uint b=row*blocks+i;
        if (width==32) {
            uint e=meta[b];
            size_t side=((nibble+n*blocks+127)&~size_t(127))-nibble;
            if (e==255 || e>meta[side+row/32]) { if (!lane) y[row]=NAN; return; }
            float scale=as_type<float>(e<2 ? (1u<<(21+e)) : ((e-1)<<23));
            uchar v=(q[4*b+j%4][lane%4]>>(j/4*4))&15;
            float term=mx[v]*scale*x[i*8+j][lane%4];
            acc=ordered_sum(acc,term,lane);
        } else {
            device const uchar *s=meta+16*b+4;
            float2 d=float2(((device const half2 *)meta)[4*b]);
            for (uint g=0;g<8;++g) {
                uint sc=g<4 ? s[g]&63 : (s[g+4]&15)|((s[g-4]>>6)<<4);
                uint mn=g<4 ? s[g+4]&63 : (s[g+4]>>4)|((s[g]>>6)<<4);
                uchar v=(q[b*32+g/2*8+j][lane%4]>>(g%2*4))&15;
                float term=((d.x*sc)*float(v)-d.y*mn)*x[i*64+g*8+j][lane%4];
                acc=ordered_sum(acc,term,lane);
            }
        }
    }
    acc+=simd_shuffle_xor(acc,1);
    acc+=simd_shuffle_xor(acc,2);
    if (!lane) y[row]=acc;
}
