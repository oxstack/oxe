#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

// The aligned middle is borrowed. Only rows straddling the first/last
// partial VM pages are copied (including the adjacent partial row).
struct View { uint first, last, offset, stride; };
struct Params { uint n, m, format, blocks; View index, kv; };
inline device const uchar *row_ptr(device const uchar *middle, device const uchar *edges,
                                   View v, uint i) {
    if (i < v.first) return edges + i*v.stride;
    if (i >= v.last) return edges + (v.first+i-v.last)*v.stride;
    return middle + (i*v.stride-v.offset);
}
inline float4 levels(uchar4 packed, uint shift, constant float *lut) {
    uint4 c = (uint4(packed) >> shift) & 15u;
    return float4(lut[c.x],lut[c.y],lut[c.z],lut[c.w]);
}
// Descending priority, NaNs last. Both zeros have the same priority.
inline uint priority(float x) {
    if (isnan(x)) return 0;
    uint b = x == 0 ? 0 : as_type<uint>(x);
    return b ^ ((b >> 31) ? 0xffffffffu : 0x80000000u);
}

// One thread owns one key. Stage contiguous words, then read the tile
// with an odd bank stride. Preserve CPU channel and block reduction order.
kernel void score(constant Params &p [[buffer(0)]], device uint *keys [[buffer(1)]],
                  device const uchar *middle [[buffer(2)]], device const uchar *edges [[buffer(3)]],
                  constant float4 *iq [[buffer(4)]], constant float *proj [[buffer(5)]],
                  constant float *lut [[buffer(6)]], constant uint &injected [[buffer(7)]], uint t [[thread_index_in_threadgroup]],
                  uint g [[threadgroup_position_in_grid]]) {
    if (injected) {
        uint i=64*g+t;
        if (i<p.n) for (uint m=0;m<p.m;m++) {
            uint j=m*p.n+i;
            keys[j]=priority(as_type<float>(keys[j]));
        }
        return;
    }
    threadgroup uint tile[64*65];
    uint width = p.index.stride/4;
    uint count = min(64u,p.n-64*g);
    uint vectors=width/4;
    for (uint j=t; j<count*vectors; j+=64) {
        uint r=j/vectors, col=j%vectors;
        auto src=row_ptr(middle,edges,p.index,64*g+r);
        ((threadgroup packed_uint4*)(tile+65*r))[col]=((device const packed_uint4*)src)[col];
    }
    // Both compressed formats have one trailing word.
    if (width%4 && t<count) {
        auto src=row_ptr(middle,edges,p.index,64*g+t);
        tile[t*65+width-1]=((device const uint*)src)[width-1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t>=count) return;
    uint i=64*g+t;
    threadgroup const uchar *src=(threadgroup const uchar*)(tile+65*t);
    float totals[16]={};
    if (p.format==2) {
        for (uint b=0;b<2;b++) {
            auto block=src+34*b;
            float scale=float(*(threadgroup const half*)block);
            float4 acc[16]={};
            for (uint j=0;j<16;j++) {
                auto bytes=*(threadgroup const packed_uchar4*)(block+2+4*(j%8));
                float4 k=levels(uchar4(bytes),4*(j/8),lut);
                for (uint h=0;h<4*p.m;h++) acc[h]+=iq[h*32+16*b+j]*k;
            }
            for (uint h=0;h<4*p.m;h++) {
                float4 a=acc[h];
                totals[h]+=((a.x+a.y)+(a.z+a.w))*scale;
            }
        }
    } else {
        for (uint j=0;j<32;j++) {
            float4 k;
            if (p.format==0) {
                k=float4(*(threadgroup const packed_half4*)(src+8*j));
            } else {
                auto v=(threadgroup const ushort*)(src+4+6*j);
                ushort d=(v[0]>>12)|((v[1]>>12)<<4)|((v[2]>>12)<<8);
                k=float4(as_type<short4>(ushort4(v[0],v[1],v[2],d)<<4)>>4)
                    *as_type<float>(tile[65*t]);
            }
            for (uint h=0;h<4*p.m;h++) {
                float4 a=iq[32*h+j]*k;
                totals[h]+=a.x; totals[h]+=a.y; totals[h]+=a.z; totals[h]+=a.w;
            }
        }
    }
    for (uint m=0;m<p.m;m++) {
        float s=0;
        for (uint h=4*m;h<4*m+4;h++) s+=max(totals[h],0.f)*proj[h];
        keys[m*p.n+i]=priority(s);
    }
}

// State holds the winning prefix and one-based remaining rank.
// Exclude invisible positions even if every visible score is NaN.
kernel void histogram(constant Params &p [[buffer(0)]], device const uint *keys [[buffer(1)]],
                      device uint *bins [[buffer(2)]], device const uint2 *state [[buffer(3)]],
                      constant uint &shift [[buffer(4)]], uint t [[thread_index_in_threadgroup]],
                      uint2 g [[threadgroup_position_in_grid]]) {
    threadgroup atomic_uint hist[256];
    atomic_store_explicit(hist+t,0,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint mask=~(0xffffffffu>>(24-shift));
    uint prefix=shift==24 ? 0 : state[g.y].x;
    for (uint i=g.x*1024+t;i<min((g.x+1)*1024,p.n-p.m+1+g.y);i+=256) {
        uint k=keys[g.y*p.n+i];
        if ((k&mask)==prefix)
            atomic_fetch_add_explicit(hist+((k>>shift)&255),1,memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bins[(g.y*p.blocks+g.x)*256+t]=atomic_load_explicit(hist+t,memory_order_relaxed);
}

// Exclusive scan over up to 16 SIMD groups.
inline uint2 scan(uint2 x,uint t,threadgroup uint2 *s) {
    uint2 y=simd_prefix_exclusive_sum(x);
    if (t%32==31) s[t/32]=x+y;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint2 base=0;
    for (uint j=0;j<t/32;j++) base+=s[j];
    return base+y;
}
kernel void cutoff(constant Params &p [[buffer(0)]], device const uint *bins [[buffer(2)]],
                   device uint2 *state [[buffer(3)]], constant uint &shift [[buffer(4)]],
                   uint t [[thread_index_in_threadgroup]], uint m [[threadgroup_position_in_grid]]) {
    threadgroup uint2 s[8];
    uint n=0;
    for (uint i=0;i<p.blocks;i++) n+=bins[(m*p.blocks+i)*256+255-t];
    uint2 prev=shift==24 ? uint2(0,2048) : state[m];
    uint above=scan(uint2(n,0),t,s).x;
    threadgroup_barrier(mem_flags::mem_device);
    if (above<prev.y && prev.y<=above+n)
        state[m]=uint2(prev.x|((255-t)<<shift),prev.y-above);
}

kernel void counts(constant Params &p [[buffer(0)]], device const uint *keys [[buffer(1)]],
                   device uint2 *offset [[buffer(2)]], device const uint2 *state [[buffer(3)]],
                   uint t [[thread_index_in_threadgroup]], uint2 g [[threadgroup_position_in_grid]]) {
    threadgroup uint2 s[8];
    uint2 c=0;
    for (uint i=g.x*1024+t;i<min((g.x+1)*1024,p.n-p.m+1+g.y);i+=256) {
        uint k=keys[g.y*p.n+i], limit=state[g.y].x;
        c+=uint2(k>limit,k==limit);
    }
    uint2 total=scan(c,t,s)+c;
    if (t==255) offset[g.y*p.blocks+g.x]=total;
}
kernel void offsets(constant Params &p [[buffer(0)]], device uint2 *offset [[buffer(2)]],
                    uint t [[thread_index_in_threadgroup]], uint m [[threadgroup_position_in_grid]]) {
    threadgroup uint2 s[16];
    uint i=m*p.blocks+t;
    uint2 base=scan(t<p.blocks ? offset[i] : uint2(0),t,s);
    if (t<p.blocks) offset[i]=base;
}
kernel void scatter(constant Params &p [[buffer(0)]], device const uint *keys [[buffer(1)]],
                    device const uint2 *offset [[buffer(2)]], device const uint2 *state [[buffer(3)]],
                    device uint *ids [[buffer(4)]], uint t [[thread_index_in_threadgroup]],
                    uint2 g [[threadgroup_position_in_grid]]) {
    threadgroup uint2 s[8];
    uint2 limit=state[g.y], c=0;
    uint first=g.x*1024+4*t, n=p.n-p.m+1+g.y;
    uint k[4];
    for (uint j=0;j<4;j++) {
        k[j]=first+j<n ? keys[g.y*p.n+first+j] : 0;
        if (first+j<n) c+=uint2(k[j]>limit.x,k[j]==limit.x);
    }
    uint2 base=offset[g.y*p.blocks+g.x]+scan(c,t,s);
    uint out=base.x+min(base.y,limit.y);
    for (uint j=0;j<4 && first+j<n;j++) {
        if (k[j]>limit.x || (k[j]==limit.x && base.y++<limit.y))
            ids[g.y*2048+out++]=first+j;
    }
}

// 64 independent partitions. Each SIMD group owns a head and shares
// the same eight decoded KV rows with the other fifteen groups.
kernel void attention(constant Params &p [[buffer(0)]], device const uint *ids [[buffer(1)]],
                      device const uchar *middle [[buffer(2)]], device const uchar *edges [[buffer(3)]],
                      device const float4 *q [[buffer(4)]], device float *partials [[buffer(5)]],
                      constant float *lut [[buffer(6)]], uint t [[thread_index_in_threadgroup]],
                      uint2 g [[threadgroup_position_in_grid]]) {
    constexpr uint pitch=128+1;
    threadgroup float4 tile[8*pitch];
    uint lane=t%32, head=g.y*16+t/32;
    float4 a=q[head*64+lane], b=q[head*64+lane+32], va=0, vb=0;
    float high=-INFINITY, z=0;
    for (uint j=0;j<32;j+=8) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint r=t/64, d=t%64;
        auto src=row_ptr(middle,edges,p.kv,ids[g.y*2048+32*g.x+j+r]);
        if (p.format==2) {
            auto block=src+34*(d/8);
            float scale=float(*(device const half*)block);
            uchar4 bytes=uchar4(*(device const packed_uchar4*)(block+2+4*(d%8)));
            uint o=r*pitch+(d/8)*16+d%8;
            tile[o]=levels(bytes,0,lut)*scale;
            tile[o+8]=levels(bytes,4,lut)*scale;
        } else {
            for (uint v=0;v<2;v++) {
                auto ptr=src+v*(p.kv.stride/2);
                tile[r*pitch+64*v+d]=p.format==0 ? float4(((device const half4*)ptr)[d])
                    : float4(((device const char4*)(ptr+4))[d]) * *(device const float*)ptr;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i=0;i<8;i++) {
            auto k=tile+i*pitch+lane;
            float score=simd_sum(dot(a,k[0])+dot(b,k[32]))/16.f;
            float next=max(score,high);
            float f=exp(high-next), w=exp(score-next);
            z=z*f+w; va=va*f+w*k[64]; vb=vb*f+w*k[96]; high=next;
        }
    }
    auto dst=partials+(head*64+g.x)*260;
    ((device float4*)dst)[lane]=va;
    ((device float4*)dst)[lane+32]=vb;
    if (!lane) { dst[256]=high; dst[257]=z; }
}
kernel void merge(device const float *partials [[buffer(0)]], device float *out [[buffer(1)]],
                  uint t [[thread_index_in_threadgroup]], uint head [[threadgroup_position_in_grid]]) {
    threadgroup float weights[64];
    threadgroup float sums[64];
    auto src=partials+head*64*260;
    if (t<64) sums[t]=src[t*260+256];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t<64) {
        float high=-INFINITY;
        for (uint i=0;i<64;i++) high=max(high,sums[i]);
        weights[t]=exp(sums[t]-high);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t<64) sums[t]=weights[t]*src[t*260+257];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float z=0,v=0;
    for (uint i=0;i<64;i++) { z+=sums[i]; v+=weights[i]*src[i*260+t]; }
    out[head*256+t]=v/z;
}
