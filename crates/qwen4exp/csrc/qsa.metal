#include <metal_stdlib>
using namespace metal;

// One SIMD group handles all eight query heads sharing a KV head. The
// compact selector belongs to a single token, including the causal tail.
struct QsaBlock { half d; char x[32]; };
// Resident prefill stages half operands. The chain chooses projected
// or Q8-reconstructed current rows. Step attention reads Q8 directly.
#if defined(QWEN_GROUPED) && !defined(QWEN_STEP)
struct QsaInput { half x[32]; };
inline half qsa_read(device const QsaInput *a,uint i,uint d) { return a[i].x[d]; }
#else
using QsaInput=QsaBlock;
inline half qsa_read(device const QsaInput *a,uint i,uint d) { return half(a[i].x[d])*a[i].d; }
#endif
kernel void qsa(device const float *q, device const QsaInput *k, device const QsaInput *v,
                device const uint *mask, device float *out, constant uint4 &shape,
                uint2 tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint r = lane/16*4+lane/2%4, c = lane/8%2*4+lane%2*2;
    uint off = (tile.y*16+tile.x*8+r)*256;
    mask += tile.y*shape.x;
    uint count = *mask++;
    k += tile.x*shape.z;
    v += tile.x*shape.z;
    simdgroup_half8x8 query[32];
    float2 result[32] = {};
    for (uint i=0;i<32;++i) {
        query[i].thread_elements()[0] = half(q[off+i*8+c]);
        query[i].thread_elements()[1] = half(q[off+i*8+c+1]);
    }
    float peak = -INFINITY, mass = 0;
    for (uint base=0;base<count;base+=32) {
        float2 scores[4];
        float high = peak;
        for (uint j=0;j<4;++j) {
            auto acc = make_filled_simdgroup_matrix<float,8,8>(0.f);
            uint pos = base+j*8+c;
            auto a = k + mask[min(pos,count-1)]*shape.y;
            auto b = k + mask[min(pos+1,count-1)]*shape.y;
            for (uint i=0;i<32;++i) {
                simdgroup_half8x8 key;
                uint d = i%4*8+r;
                key.thread_elements()[0] = qsa_read(a,i/4,d);
                key.thread_elements()[1] = qsa_read(b,i/4,d);
                simdgroup_multiply_accumulate(acc,query[i],key,acc);
            }
            float2 s = float2(acc.thread_elements()[0],acc.thread_elements()[1])/16.f;
            scores[j] = select(float2(-INFINITY),s,uint2(pos,pos+1)<count);
            high = max(high,max(scores[j].x,scores[j].y));
        }
        high = max(high,simd_shuffle_xor(high,1));
        high = max(high,simd_shuffle_xor(high,8));
        float factor = exp(peak-high);
        peak = high;
        simdgroup_half8x8 probs[4];
        float subtotal=0;
        for (uint j=0;j<4;++j) {
            float2 p=exp(scores[j]-peak);
            probs[j].thread_elements()[0]=half(p.x);
            probs[j].thread_elements()[1]=half(p.y);
            subtotal+=p.x+p.y;
        }
        subtotal+=simd_shuffle_xor(subtotal,1);
        subtotal+=simd_shuffle_xor(subtotal,8);
        mass=mass*factor+subtotal;
        // All 32 value fragments visit the same four selected rows.
        // Resolve the sparse mask once, including the partial last tile.
        uint indices[4];
        for (uint j=0;j<4;++j) indices[j]=mask[min(base+j*8+r,count-1)]*shape.y;
        for (uint i=0;i<32;++i) {
            auto acc = make_filled_simdgroup_matrix<float,8,8>(0.f);
            for (uint j=0;j<4;++j) {
                auto a=v+indices[j]+i/4;
                uint d=i%4*8+c;
                simdgroup_half8x8 value;
                value.thread_elements()[0]=qsa_read(a,0,d);
                value.thread_elements()[1]=qsa_read(a,0,d+1);
                simdgroup_multiply_accumulate(acc,probs[j],value,acc);
            }
            result[i]=fma(result[i],float2(factor),float2(acc.thread_elements()[0],acc.thread_elements()[1]));
        }
    }
    for (uint i=0;i<32;++i)
        *(device float2 *)(out+off+i*8+c)=result[i]/mass;
}
