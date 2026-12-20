#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

// Match fg_gdn_slab4_step's four NEON vector accumulators, then its
// pairwise horizontal reduction. Two independent rows share a SIMD group.
inline float gdn_reduce(float x) {
    x += simd_shuffle_xor(x, 8);
    x += simd_shuffle_xor(x, 4);
    x += simd_shuffle_xor(x, 1);
    return x + simd_shuffle_xor(x, 2);
}

// Qwen4-35B prefill recurrence only. Post-convolution Q/K are normalized.
// gates holds {exp(g), beta}, so the caller controls exponential rounding.
// One 32-thread group per pair of state rows, 64 groups per value head.
// Retain each row across the prompt and commit the final state once.
kernel void gdn_prefill(device const float *query, device const float *key,
                        device const float *value, device const float2 *gates,
                        device float *state, device float *out, constant uint &rows,
                        uint2 tile [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    uint h = tile.y, row = 2*tile.x + lane/16, col = lane%16;
    state += (h*128+row)*128 + col;
    float s[8];
    for (uint i = 0; i < 8; ++i) s[i] = state[i*16];
    for (uint t = 0; t < rows; ++t) {
        uint qk = (t*16+h%16)*128 + col;
        uint v = (t*32+h)*128 + row;
        float2 gate = gates[t*32+h];
        float dot = 0;
        for (uint i = 0; i < 8; ++i) {
            s[i] *= gate.x;
            dot = fma(s[i], key[qk+i*16], dot);
        }
        float delta = (value[v] - gdn_reduce(dot)) * gate.y;
        float y = 0;
        for (uint i = 0; i < 8; ++i) {
            s[i] = fma(key[qk+i*16], delta, s[i]);
            y = fma(s[i], query[qk+i*16], y);
        }
        y = gdn_reduce(y);
        if (col == 0) out[v] = y * 0.08838834764831845f;
    }
    for (uint i = 0; i < 8; ++i) state[i*16] = s[i];
}

// Eight-token WY blocks. The two Gram matrices are independent of the
// incoming state and shared across all 16 output-column tiles of a head.
// Products of decay factors avoid dividing by a vanishing prefix product.
struct WyBlock {
    float lower[64], causal[64], prefix[8], suffix[8];
};

kernel void gdn_gram(device const float *q, device const float *k, device const float2 *gate,
                     device WyBlock *blocks, constant uint &rows,
                     uint2 p [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint h = p.y, base = p.x*8, count = min(8u,rows-base);
    auto kk = make_filled_simdgroup_matrix<float,8,8>(0.f);
    auto qk = kk;
    threadgroup float a[64], b[64];
    for (uint i=0; i<128; i+=8) {
        for (uint j=lane; j<64; j+=32) {
            uint src = ((base+min(j/8,count-1))*16+h%16)*128+i+j%8;
            a[j] = k[src];
            b[j] = q[src];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 key,query,kt;
        simdgroup_load(key,a,8);
        simdgroup_load(query,b,8);
        simdgroup_load(kt,a,8,ulong2(0),true);
        simdgroup_multiply_accumulate(kk,key,kt,kk);
        simdgroup_multiply_accumulate(qk,query,kt,qk);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(kk,a,8);
    simdgroup_store(qk,b,8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    device WyBlock &block = blocks[p.x*32+h];
    gate += base*32+h;
    for (uint j=lane; j<64; j+=32) {
        uint t=j/8, r=j%8;
        float decay = 1;
        for (uint i=r+1; i<=t && i<count; ++i) decay *= gate[i*32].x;
        block.lower[j] = t<count && r<t ? a[j]*decay*gate[t*32].y : 0;
        block.causal[j] = t<count && r<=t ? b[j]*decay : 0;
        if (r==0) block.prefix[t] = decay*gate[0].x;
        if (t==count-1) block.suffix[r] = r<count ? decay : 0;
    }
}

// One SIMD group retains eight rows of S transposed across chunks.
// Solve (I+lower) delta = beta (V - prefix K S), then update S and Y.
kernel void gdn_wy(device const float *q, device const float *k, device const float *v,
                   device const float2 *gate, device float *state, device float *out,
                   constant uint &rows, device const WyBlock *blocks,
                   uint2 p [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint h=p.y, col=p.x*8;
    state += (h*128+col)*128;
    simdgroup_float8x8 s[16];
    for (uint i=0; i<16; ++i) simdgroup_load(s[i],state+i*8,128,ulong2(0),true);
    threadgroup float a[64], b[64], delta[64];
    for (uint base=0; base<rows; base+=8) {
        uint count=min(8u,rows-base);
        device const WyBlock &block=blocks[base/8*32+h];
        auto ks=make_filled_simdgroup_matrix<float,8,8>(0.f);
        auto qs=ks;
        for (uint i=0; i<16; ++i) {
            simdgroup_float8x8 key,query;
            uint src=(base*16+h%16)*128+i*8;
            if (count==8) {
                simdgroup_load(key,k+src,2048);
                simdgroup_load(query,q+src,2048);
            } else {
                for (uint j=lane; j<64; j+=32) {
                    uint r=src+min(j/8,count-1)*2048+j%8;
                    a[j]=k[r];
                    b[j]=q[r];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_load(key,a,8);
                simdgroup_load(query,b,8);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            simdgroup_multiply_accumulate(ks,key,s[i],ks);
            simdgroup_multiply_accumulate(qs,query,s[i],qs);
        }
        simdgroup_store(ks,a,8);
        simdgroup_store(qs,b,8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane<8) {
            for (uint t=0; t<8; ++t) {
                uint id=(base+t)*32+h;
                float d=0;
                if (t<count) {
                    d=gate[id].y*(v[id*128+col+lane]-block.prefix[t]*a[t*8+lane]);
                    for (uint r=0; r<t; ++r) d=fma(-block.lower[t*8+r],delta[r*8+lane],d);
                }
                delta[t*8+lane]=d;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 change,causal;
        simdgroup_load(change,delta,8);
        simdgroup_load(causal,block.causal,8);
        auto y=make_filled_simdgroup_matrix<float,8,8>(0.f);
        simdgroup_multiply_accumulate(y,causal,change,y);
        simdgroup_store(y,a,8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j=lane; j<count*8; j+=32)
            out[((base+j/8)*32+h)*128+col+j%8]=(a[j]+b[j]*block.prefix[j/8])*0.08838834764831845f;
        // Each lane owns two adjacent columns of the transposed key.
        // Scale them directly, avoiding 16 threadgroup round trips.
        uint r=lane/16*4+lane/2%4, c=lane/8%2*4+lane%2*2;
        uint src=((base+min(c,count-1))*16+h%16)*128+r;
        uint next=((base+min(c+1,count-1))*16+h%16)*128+r;
        float2 suffix=float2(block.suffix[c],block.suffix[c+1]);
        float decay=block.prefix[count-1];
        for (uint i=0; i<16; ++i) {
            simdgroup_float8x8 kt;
            kt.thread_elements()[0]=k[src+i*8]*suffix.x;
            kt.thread_elements()[1]=k[next+i*8]*suffix.y;
            for (uint e=0;e<2;++e) s[i].thread_elements()[e]*=decay;
            simdgroup_multiply_accumulate(s[i],kt,change,s[i]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i=0; i<16; ++i) simdgroup_store(s[i],state+i*8,128,ulong2(0),true);
}

#ifdef QWEN_STEP
// Each record contains the rounded delta actually used by the update.
// Keep the state immediately BEFORE this window for arbitrary rejection.
// Logical positions map to physical proposal rows only after the prefix.
struct StepPath {
    uint depth;
    uint node[25];
    uint physical(uint base,uint pos) const device {
        return pos<base ? pos : base+node[pos-base];
    }
    uint tap(uint history,uint lag) const device {
        return lag>depth ? history+depth-lag : history+node[depth-lag];
    }
};
// Advance into a separate bank while the CPU drafts. Keep the original
// state and journal available for a shorter commit or checkpoint export.
kernel void step_advance(device const float *state, device const float *key,
                         device const float *delta, device const float2 *gate,
                         device float *next, constant uint &n,
                         uint2 tile [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    uint h=tile.y, row=2*tile.x+lane/16, col=lane%16;
    uint offset=(h*128+row)*128+col;
    float s[8];
    for(uint i=0;i<8;++i) s[i]=state[offset+i*16];
    for(uint t=0;t<n;++t) {
        float d=delta[(t*32+h)*128+row], decay=gate[t*32+h].x;
        uint j=(t*16+h%16)*128+col;
        for(uint i=0;i<8;++i) s[i]=fma(key[j+i*16],d,s[i]*decay);
    }
    for(uint i=0;i<8;++i) next[offset+i*16]=s[i];
}

kernel void step_gdn(device const float *q, device const float *k,
                     device const float *v, device const float2 *gate,
                     device float *state, device float *out, device float *delta,
                     device const float *oldK, device const float *oldDelta,
                     device const float2 *oldGate, device const StepPath *paths, constant uint2 &span,
                     uint2 tile [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
    uint h=tile.y, row=2*tile.x+lane/16, col=lane%16;
    state+=(h*128+row)*128+col;
    float s[8];
    for(uint i=0;i<8;++i) s[i]=state[i*16];
    for(uint t=0;t<span.x;++t) {
        float d=oldDelta[(t*32+h)*128+row], decay=oldGate[t*32+h].x;
        uint j=(t*16+h%16)*128+col;
        for(uint i=0;i<8;++i) s[i]=fma(oldK[j+i*16],d,s[i]*decay);
    }
    if(span.x) for(uint i=0;i<8;++i) state[i*16]=s[i];
    for(uint t=0;t<span.y;++t) {
        // Contiguous children inherit the register state. At a fork,
        // replay only the ancestors from the immutable verification base.
        auto path=paths+t;
        if(t && path->node[path->depth-1]!=t-1) {
            simdgroup_barrier(mem_flags::mem_device);
            for(uint i=0;i<8;++i) s[i]=state[i*16];
            for(uint a=0;a<path->depth;++a) {
                uint u=path->node[a], j=(u*16+h%16)*128+col;
                float d=delta[(u*32+h)*128+row], decay=gate[u*32+h].x;
                for(uint i=0;i<8;++i) s[i]=fma(k[j+i*16],d,s[i]*decay);
            }
        }
        uint j=(t*16+h%16)*128+col, r=(t*32+h)*128+row;
        float2 g=gate[t*32+h];
        float sum=0;
        for(uint i=0;i<8;++i) {
            s[i]*=g.x;
            sum=fma(s[i],k[j+i*16],sum);
        }
        float d=(v[r]-gdn_reduce(sum))*g.y;
        float y=0;
        for(uint i=0;i<8;++i) {
            s[i]=fma(k[j+i*16],d,s[i]);
            y=fma(s[i],q[j+i*16],y);
        }
        y=gdn_reduce(y);
        if(!col) { delta[r]=d; out[r]=y*0.08838834764831845f; }
    }
}
#endif
