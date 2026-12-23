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

// Each thread owns a row and reuses the complete 16-byte code block.
// Keep the four CPU accumulators independent until the final reduction.
inline float mx_scale(device const uchar *meta, uint n, uint blocks, uint r, uint b) {
    size_t bytes=size_t(n)*blocks;
    size_t side=((17*bytes+127)&~size_t(127))-16*bytes;
    uint e=meta[b];
    if (e==255 || e>meta[side+r/32]) return NAN;
    return as_type<float>(e<2 ? (1u<<(21+e)) : ((e-1)<<23));
}
kernel void mx_rows(device const uint4 *q, device const float4 *x, device float *y,
                    constant uint4 &d, uint2 p [[thread_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]]) {
    uint blocks=d.y/32;
    device const uchar *meta=(device const uchar *)(q+size_t(d.x)*blocks);
    // Each group of eight lanes reads 128 adjacent bytes. Transpose
    // into row order with a padded stride before the ordered dot.
    threadgroup uint4 stripe[32][9];
    threadgroup float scales[32][9];
    float4 acc=0;
    for (uint base=0;base<blocks;base+=8) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint a=lane/8;a<32;a+=4) {
            uint r=p.x-lane+a,i=base+lane%8;
            if (r<d.x && i<blocks) {
                uint b=r*blocks+i;
                stripe[a][lane%8]=q[b];
                scales[a][lane%8]=mx_scale(meta,d.x,blocks,r,b);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (p.x<d.x) for (uint i=0;i<min(8u,blocks-base);++i) {
            float scale=scales[lane][i];
            uint4 codes=stripe[lane][i];
            for (uint j=0;j<8;++j) {
                uchar4 v=as_type<uchar4>(codes[j%4]>>(4*(j/4)))&15;
                acc+=float4(mx[v.x],mx[v.y],mx[v.z],mx[v.w])*scale*x[(p.y*blocks+base+i)*8+j];
            }
        }
    }
    if (p.x<d.x) y[p.y*d.x+p.x]=(acc.x+acc.y)+(acc.z+acc.w);
}

// One SIMD group computes eight tokens by eight output rows. Each lane
// decodes its two B elements directly in the matrix fragment.
kernel void mx_tile(device const uchar *q, device const float *x, device float *y,
                    constant uint4 &d, uint2 tile [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]]) {
    uint i=lane/16*4+lane/2%4,j=lane/8%2*4+lane%2*2;
    uint r=tile.x*8+j,t=tile.y*8+i,blocks=d.y/32;
    device const uchar *meta=q+size_t(d.x)*blocks*16;
    simdgroup_float8x8 acc=make_filled_simdgroup_matrix<float,8,8>(0.f);
    for (uint h=0;h<d.y;h+=32) {
        for (uint u=0;u<32;u+=8) {
            simdgroup_half8x8 a,b;
            for (uint l=0;l<2;++l) {
                a.thread_elements()[l]=t<d.w ? half(x[t*d.y+h+u+j+l]) : half(0);
                float v=0;
                if (r+l<d.x) {
                    uint block=(r+l)*blocks+h/32;
                    uchar code=(q[size_t(block)*16+u%16+i]>>(u/16*4))&15;
                    v=mx[code]*mx_scale(meta,d.x,blocks,r+l,block);
                }
                b.thread_elements()[l]=half(v);
            }
            simdgroup_multiply_accumulate(acc,a,b,acc);
        }
    }
    if (t<d.w) for (uint l=0;l<2;++l)
        if (r+l<d.x) y[t*d.x+r+l]=acc.thread_elements()[l];
}
