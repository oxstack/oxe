#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

constant float mx[16]={0,1,2,3,4,6,8,12,-0.f,-1,-2,-3,-4,-6,-8,-12};
kernel void panel(device const uchar4 *q, device const float4 *x, device float *y,
                  constant uint *dims, uint row [[thread_position_in_grid]]) {
    uint n=dims[0], k=dims[1], width=dims[2], blocks=k/width;
    if (row>=n) return;
    device const uchar *meta=(device const uchar *)(q+n*k/8);
    float4 acc=0;
    for (uint i=0;i<blocks;++i) {
        uint b=row*blocks+i;
        if (width==32) {
            uint e=meta[b];
            uint side=(n*blocks+127)&~127u;
            if (e==255 || e>meta[side+row/32]) { y[row]=NAN; return; }
            float scale=as_type<float>(e<2 ? (1u<<(21+e)) : ((e-1)<<23));
            for (uint j=0;j<8;++j) {
                uchar4 v=(q[4*b+j%4]>>(j/4*4))&15;
                acc+=(float4(mx[v.x],mx[v.y],mx[v.z],mx[v.w])*scale)*x[i*8+j];
            }
        } else {
            device const uchar *s=meta+16*b+4;
            float2 d=float2(((device const half2 *)meta)[4*b]);
            for (uint g=0;g<8;++g) {
                uint sc=g<4 ? s[g]&63 : (s[g+4]&15)|((s[g-4]>>6)<<4);
                uint mn=g<4 ? s[g+4]&63 : (s[g+4]>>4)|((s[g]>>6)<<4);
                for (uint j=0;j<8;++j) {
                    uchar4 v=(q[b*32+g/2*8+j]>>(g%2*4))&15;
                    acc+=((d.x*sc)*float4(v)-d.y*mn)*x[i*64+g*8+j];
                }
            }
        }
    }
    y[row]=(acc.x+acc.y)+(acc.z+acc.w);
}
