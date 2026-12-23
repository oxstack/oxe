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

// Four simdgroups own 16x32 quadrants. Stage one K stripe for all
// quadrants, lowering the current NHWC tap without an im2col allocation.
kernel void image_tile(device const float *x, device const float *w, device float *y,
                       constant uint4 &d, device const float *bias,
                       constant uint &taps, uint2 tile [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half lhs[32*16], rhs[64*16];
    threadgroup float result[32*64];
    uint m=d.x*d.y,k=d.z,n=d.w;
    uint r0=tile.y*32,c0=tile.x*64;
    uint r=sg/2*16,c=sg%2*32;
    simdgroup_float8x8 acc[8];
    for (uint i=0;i<8;++i) acc[i]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    for (uint t=0;t<taps;++t) for (uint h=0;h<k;h+=16) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i=tid;i<512;i+=128) {
            uint p=r0+i/16;
            uint a=p/d.y,b=p%d.y;
            if (taps==9) { a+=t/3-1; b+=t%3-1; }
            lhs[i]=p<m && a<d.x && b<d.y ? half(x[(a*d.y+b)*k+h+i%16]) : half(0);
        }
        for (uint i=tid;i<1024;i+=128) {
            uint col=c0+i/16,j=h+i%16;
            uint off=taps==1 ? col*k+j : ((col/16*9+t)*k+j)*16+col%16;
            rhs[i]=col<n ? half(w[off]) : half(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j=0;j<16;j+=8) {
            simdgroup_half8x8 a[2],b[4];
            for (uint u=0;u<2;++u) simdgroup_load(a[u],lhs+(r+u*8)*16+j,16);
            for (uint v=0;v<4;++v) simdgroup_load(b[v],rhs+(c+v*8)*16+j,16,ulong2(0),true);
            for (uint u=0;u<2;++u) for (uint v=0;v<4;++v)
                simdgroup_multiply_accumulate(acc[u*4+v],a[u],b[v],acc[u*4+v]);
        }
    }
    for (uint i=0;i<8;++i)
        simdgroup_store(acc[i],result+(r+i/4*8)*64+c+i%4*8,64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i=tid;i<2048;i+=128) {
        uint row=r0+i/64,col=c0+i%64;
        if (row<m && col<n) y[row*n+col]=result[i]+(taps==9 ? bias[col] : 0.f);
    }
}

// One workgroup per channel group. A second centered pass keeps small
// variances accurate when a group has a large common offset.
kernel void image_norm(device const float *x, device const float *gain, device float *y,
                       constant uint4 &d, device const float *bias,
                       uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float partial[8];
    uint k=d.z, width=k/d.w,count=d.x*d.y*width;
    float mean=0,inv=0;
    for (uint pass=0;pass<2;++pass) {
        float sum=0;
        for (uint i=tid;i<count;i+=256) {
            float v=x[i/width*k+group*width+i%width]-mean;
            sum+=pass ? v*v : v;
        }
        sum=simd_sum(sum);
        if (tid%32==0) partial[tid/32]=sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float avg=simd_sum(tid%32<8 ? partial[tid%32] : 0.f)/float(count);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (pass) inv=rsqrt(avg+1e-6f);
        else mean=avg;
    }
    for (uint i=tid;i<count;i+=256) {
        uint c=group*width+i%width,j=i/width*k+c;
        float v=(x[j]-mean)*inv*gain[c]+bias[c];
        y[j]=v/(1.f+exp(-v));
    }
}
