#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

// 8 adjacent pixels/tokens by 8 output channels. Ideogram weights are
// output-major. Transpose the weight tile in registers during the load.
kernel void dit(device const float *x, device const float *w, device float *y,
                constant uint4 &d, uint2 p [[threadgroup_position_in_grid]]) {
    uint k=d.z, n=d.w;
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float,8,8>(0.f);
    for (uint i=0; i<k; i+=8) {
        simdgroup_float8x8 a,b;
        simdgroup_load(a,x+p.y*8*k+i,k);
        simdgroup_load(b,w+p.x*8*k+i,k,ulong2(0),true);
        simdgroup_multiply_accumulate(acc,a,b,acc);
    }
    simdgroup_store(acc,y+p.y*8*n+p.x*8,n);
}

// FLUX.2 VAE, NHWC, same-size 3x3. Keep CPU tap and channel order.
kernel void vae(device const float *x, device const float4 *w, device float4 *y,
                constant uint4 &d, device const float4 *bias,
                uint2 p [[thread_position_in_grid]]) {
    uint h=d.x,width=d.y,k=d.z,n=d.w;
    if (p.x>=n/4 || p.y>=width*h) return;
    float4 v=bias[p.x];
    for (uint tap=0; tap<9; ++tap) {
        uint row=p.y/width+tap/3-1, col=p.y%width+tap%3-1;
        if (row>=h || col>=width) continue;
        uint offset=((p.x/4*9+tap)*k)*4+p.x%4;
        for (uint i=0; i<k; ++i)
            v=fma(float4(x[(row*width+col)*k+i]),w[offset+i*4],v);
    }
    y[p.y*(n/4)+p.x]=v;
}
