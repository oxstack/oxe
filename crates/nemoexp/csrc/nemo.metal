#include <metal_stdlib>
#pragma clang fp contract(off)
using namespace metal;

struct Route {
    device const uchar *image;
    device const uint4 *index;
    float weight;
    uint rowMajor;
};

constant float lut[] = {0,.5,1,1.5,2,3,4,6,0,-.5,-1,-1.5,-2,-3,-4,-6};
inline float mx(uchar e, uint code) {
    // Match the CPU's doubled LUT including the exceptional UE8M0 endpoints.
    uint bits = e < 2 ? (1u << (21+e)) : ((uint(e)-1)<<23);
    return (2*lut[code])*as_type<float>(bits);
}

// One lane consumes four adjacent pairs. The record's eight trailing
// padding bytes allow a full lookahead even on the final leaf.
inline uint pairs(device const uchar *p, thread uint &pos, constant ushort *table) {
    uint out = 0;
    for (uint i=0; i<4; ++i) {
        device const uchar *s = p+(pos>>3);
        uint word = ((uint(s[0])<<16)|(uint(s[1])<<8)|s[2]) << (pos&7);
        ushort a = table[(word>>16)&255];
        uint n = a>>12, value = a&255;
        if (!n) {
            n = a>>8;
            ushort b = table[((word<<n)>>16)&255];
            value |= (b&15)<<4;
            n += (b>>8)&15;
        }
        pos += n;
        out |= value<<(i*8);
    }
    return out;
}

// One independent group per (token, rank). Each output component has
// its own completion counter, so no group ever waits for another.
template<bool Zip>
inline void moe(device const Route *routes, device const float *x, device float *y,
                constant uint4 &shape, constant ushort *table, threadgroup float *h,
                threadgroup uint *tile, device atomic_uint *done, uint group, uint tid) {
    uint d=shape.x, hidden=shape.y, k=shape.z, stride=d/32, blocks=hidden*stride;
    uint lane=tid%4;
    uint token=group/k;
    x += token*d;
    {
        Route r=routes[group];
        bool zip=Zip && r.index!=nullptr;
        device const uchar *p=r.image;
        device const uchar *sc=zip ? p+1+blocks : p+17*blocks;
        for (uint i=tid/4; i<hidden; i+=256) {
            uint pos=zip ? r.index[i][lane] : 0;
            float acc=0;
            for (uint b=0; b<stride; ++b) {
                uint j=i*stride+b;
                uchar e=zip ? p[1+j] : p[j*17];
                uint word=zip ? pairs(p,pos,table) : 0;
                uint4 codes;
                for (uint s=0;s<4;++s) {
                    codes[s]=zip ? simd_shuffle(word,ushort((tid&28)+s))>>(lane*8)
                                 : p[j*17+1+lane+s*4];
                }
                // Transpose four adjacent streams into the four NEON chains.
                for (uint halfrow=0; halfrow<2; ++halfrow) {
                    for (uint s=0; s<4; ++s) {
                        uint c=(codes[s]>>(4*halfrow))&15;
                        acc+=mx(e,c)*x[b*32+halfrow*16+4*s+lane];
                    }
                }
            }
            acc+=simd_shuffle_xor(acc,1);
            acc+=simd_shuffle_xor(acc,2);
            if (!lane) {
                float a=precise::tanh(max(acc,0.f)/16.f)*16.f;
                h[i]=a*a;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sum=0;
        for (uint b=0; b<hidden/32; ++b) {
            if (zip) {
                // One tile of 32 hidden neurons, never a materialized expert.
                for (uint t=tid; t<128; t+=1024) {
                    uint pos=r.index[hidden+b*32+t/4][t%4];
                    for (uint j=0; j<stride; ++j)
                        tile[(t/4*stride+j)*4+t%4]=pairs(p,pos,table);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid<d && r.rowMajor) {
                device const uchar *v=sc+(tid*(hidden/32)+b)*17;
                #pragma unroll 8
                for (uint j=0;j<32;++j) {
                    uint c=(v[1+j%16]>>(4*(j/16)))&15;
                    sum+=mx(v[0],c)*h[b*32+j];
                }
            } else if (tid<d) {
                uchar e=sc[b*d+tid];
                uint off=tid/32*16+tid%16;
                #pragma unroll 8
                for (uint j=0; j<32; ++j) {
                    uint idx=j*(d/2)+off;
                    uint v=zip ? tile[idx/4]>>(8*(idx%4)) : sc[blocks+b*16*d+idx];
                    sum+=mx(e,(v>>(tid%32>=16 ? 4 : 0))&15)*h[b*32+j];
                }
            }
            if (zip) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid<d) {
            uint idx=token*d+tid;
            device float *partials=(device float *)(done+shape.w*d);
            partials[group*d+tid]=sum*r.weight;
            // Publish before the relaxed RMW. The last writer acquires all
            // previous publications and sums in the CPU router order.
            atomic_thread_fence(mem_flags::mem_device,memory_order_seq_cst,thread_scope_device);
            if (atomic_fetch_add_explicit(done+idx,1u,memory_order_relaxed)==k-1) {
                atomic_thread_fence(mem_flags::mem_device,memory_order_seq_cst,thread_scope_device);
                float result=0;
                for (uint i=0;i<k;++i) result+=partials[(token*k+i)*d+tid];
                y[idx]=result;
            }
        }
    }
}

#define MOE(name,z) kernel void name(device const Route *r [[buffer(0)]], \
    device const float *x [[buffer(1)]], device float *y [[buffer(2)]], \
    constant uint4 &s [[buffer(3)]], constant ushort *table [[buffer(4)]], \
    device atomic_uint *done [[buffer(5)]], uint t [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]) { \
    threadgroup float h[4096]; threadgroup uint tile[z ? 3072 : 1]; \
    moe<z>(r,x,y,s,table,h,tile,done,t,i); }
MOE(nemo_mxfp4_moe_ffn,false)
MOE(nemo_oxmx4z_decode_and_moe,true)

kernel void nemo_unpack(device const Route *r [[buffer(0)]], device uchar *out [[buffer(2)]],
                        constant ushort *table [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    uint row=i/4, lane=i%4, pos=r->index[row][lane];
    for (uint j=0; j<24; ++j) {
        uint b=row*24+j;
        uint dst=b<98304 ? b*17 : 17*98304+b-98304;
        if (!lane) out[dst]=r->image[1+b];
        uint word=pairs(r->image,pos,table);
        dst=b<98304 ? dst+1 : 18*98304+(b-98304)*16;
        for (uint k=0;k<4;++k) out[dst+4*lane+k]=uchar(word>>(8*k));
    }
}

struct Block { char values[32]; float scale; };
kernel void nemo_dense_gemv(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]], constant uint4 &s [[buffer(3)]],
    device const ushort *peaks [[buffer(4)]], uint2 id [[thread_position_in_grid]]) {
    uint cols=s.x, rows=s.y, kind=s.z, row=id.x/8, lane=id.x%8;
    if (row>=rows) return;
    // A four-token verify shares each weight read across four dot products.
    if (s.w==4 && kind<2) {
        float4 accum=0;
        device const ushort *v=(device const ushort *)w+row*cols;
        for (uint j=lane;j<cols;j+=8) {
            float a=kind ? as_type<float>(uint(v[j])<<16) : float(as_type<half>(v[j]));
            accum+=a*float4(x[j],x[cols+j],x[2*cols+j],x[3*cols+j]);
        }
        float4 total=0;
        for (uint i=0;i<8;++i) total+=simd_shuffle(accum,ushort((id.x&24)+i));
        if (!lane) for (uint t=0;t<4;++t) y[t*rows+row]=total[t];
        return;
    }
    float sum=0;
    if (kind<2) {
        device const ushort *v=(device const ushort *)w+row*cols;
        for (uint j=lane;j<cols;j+=8) {
            float a=kind ? as_type<float>(uint(v[j])<<16) : float(as_type<half>(v[j]));
            sum+=a*x[id.y*cols+j];
        }
        float total=0;
        for (uint i=0;i<8;++i) total+=simd_shuffle(sum,ushort((id.x&24)+i));
        sum=total;
    } else {
        device const Block *a=(device const Block *)x+id.y*(cols/32);
        float4 batch=0;
        for (uint j=0;j<cols/32;++j) {
            uint tile=(row/4)*(cols/32)+j, r=row%4;
            device const uchar *p=w+tile*(kind==2 ? 128 : 72);
            ushort peak=kind==2 ? peaks[tile*4+r] : ((device const ushort*)p)[r];
            float scale=as_type<float>(uint(peak)<<16);
            if (kind==2) scale/=127.f;
            int4 q;
            if (kind==2) {
                q=int4(((device const char4*)p)[lane*4+r]);
            } else {
                uchar4 v=((device const uchar4*)(p+8))[lane%4*4+r];
                q=int4((v>>(lane/4*4))&15)-8;
            }
            if (s.w==4) {
                int4 dots;
                float4 scales;
                for (uint t=0;t<4;++t) {
                    device const Block &b=a[t*(cols/32)+j];
                    dots[t]=int(dot(float4(q),float4(((device const char4*)b.values)[lane])));
                    scales[t]=b.scale;
                }
                for (ushort mask=4;mask;mask>>=1) dots+=simd_shuffle_xor(dots,mask);
                batch+=float4(dots)*(scale*scales);
                continue;
            }
            float partial=dot(float4(q),float4(((device const char4*)a[j].values)[lane]));
            for (ushort mask=4;mask;mask>>=1) partial+=simd_shuffle_xor(partial,mask);
            sum+=partial*(scale*a[j].scale);
        }
        if (s.w==4) {
            if (!lane) for (uint t=0;t<4;++t) y[t*rows+row]=batch[t];
            return;
        }
    }
    if (!lane) y[id.y*rows+row]=sum;
}

kernel void nemo_lm_head(device const float *y [[buffer(2)]], constant uint4 &s [[buffer(3)]],
    device uint *ids [[buffer(5)]], uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float values[32];
    threadgroup uint indices[32];
    uint lane=tid%32;
    float best=-INFINITY;
    uint winner=0xffffffff;
    for (uint i=tid;i<s.y;i+=1024) {
        float v=y[t*s.y+i];
        if (v>best) { best=v; winner=i; }
    }
    float top=simd_max(best);
    uint id=simd_min(best==top ? winner : 0xffffffffu);
    if (!lane) { values[tid/32]=top; indices[tid/32]=id; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid<32) {
        float global=simd_max(values[lane]);
        uint index=simd_min(values[lane]==global ? indices[lane] : 0xffffffffu);
        if (!lane) ids[t]=index;
    }
}
