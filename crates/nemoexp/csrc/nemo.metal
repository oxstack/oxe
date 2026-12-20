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

// Mixed compressed routes decode into bounded threadgroup memory.
kernel void nemo_oxmx4z_decode_and_moe(device const Route *routes [[buffer(0)]],
    device const float *x [[buffer(1)]], constant uint4 &shape [[buffer(3)]],
    constant ushort *table [[buffer(4)]], device float *partials [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float h[4096];
    threadgroup uint tile[3072];
    uint d=shape.x, hidden=shape.y, k=shape.z, stride=d/32, blocks=hidden*stride;
    uint lane=tid%4;
    uint token=group/k;
    x += token*d;
    {
        Route r=routes[group];
        bool zip=r.index!=nullptr;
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
            partials[group*d+tid]=sum*r.weight;
        }
    }
}

// Split each raw route across the grid. One thread preserves the four
// independent CPU chains, including their final pairwise reduction.
kernel void nemo_up(device const Route *routes [[buffer(0)]], device const float *x [[buffer(1)]],
    constant uint4 &s [[buffer(3)]], device float *hidden [[buffer(6)]],
    uint2 id [[thread_position_in_grid]]) {
    uint stride=s.x/32;
    device const uchar *p=routes[id.y].image+id.x*stride*17;
    device const float4 *v=(device const float4 *)(x+(id.y/s.z)*s.x);
    float4 acc=0;
    for (uint b=0;b<stride;++b,p+=17) {
        uchar e=p[0];
        float scale=as_type<float>(e<2 ? (1u<<(21+e)) : ((uint(e)-1)<<23));
        #pragma unroll
        for (uint j=0;j<8;++j) {
            uchar4 c=(uchar4(*(device const packed_uchar4 *)(p+1+(j%4)*4))>>(4*(j/4)))&15;
            float4 w=float4(lut[c.x],lut[c.y],lut[c.z],lut[c.w]);
            acc+=((2*w)*scale)*v[8*b+j];
        }
    }
    float a=precise::tanh(max((acc.x+acc.y)+(acc.z+acc.w),0.f)/16.f)*16.f;
    hidden[id.y*s.y+id.x]=a*a;
}

kernel void nemo_down(device const Route *routes [[buffer(0)]], constant uint4 &s [[buffer(3)]],
    device float *partials [[buffer(5)]], device const float *hidden [[buffer(6)]],
    uint2 id [[thread_position_in_grid]], uint2 grid [[threads_per_grid]]) {
    Route r=routes[id.y];
    uint d=s.x, n=s.y/32, blocks=n*d, i=id.x;
    device const uchar *sc=r.image+17*blocks;
    device const float *h=hidden+id.y*s.y;
    // Larger panels have enough independent work to vectorize four adjacent
    // outputs. At decode width keep one output per thread for occupancy.
    if (grid.x==d/4) {
        uint off=i/8*4+i%4;
        float4 sums=0;
        for (uint b=0;b<n;++b) {
            uchar4 e=((device const uchar4*)sc)[b*d/4+i];
            uint4 bits=select((uint4(e)-1)<<23,uint4(1)<<(21+(uint4(e)&1)),uint4(e)<2);
            float4 scale=as_type<float4>(bits);
            device const uchar4 *p=(device const uchar4*)(sc+blocks+b*16*d);
            #pragma unroll 8
            for (uint j=0;j<32;++j) {
                uchar4 c=(p[j*(d/8)+off]>>(i%8>=4 ? 4 : 0))&15;
                float4 w=float4(lut[c.x],lut[c.y],lut[c.z],lut[c.w]);
                sums+=((2*w)*scale)*h[b*32+j];
            }
        }
        ((device float4*)partials)[id.y*d/4+i]=sums*r.weight;
        return;
    }
    float sum=0;
    if (r.rowMajor) {
        for (uint b=0;b<n;++b) {
            device const uchar *v=sc+(i*n+b)*17;
            #pragma unroll
            for (uint j=0;j<32;++j)
                sum+=mx(v[0],(v[1+j%16]>>(4*(j/16)))&15)*h[b*32+j];
        }
    } else {
        uint off=i/32*16+i%16;
        for (uint b=0;b<n;++b) {
            uchar e=sc[b*d+i];
            device const uchar *p=sc+blocks+b*16*d+off;
            #pragma unroll
            for (uint j=0;j<32;++j)
                sum+=mx(e,(p[j*(d/2)]>>(i%32>=16 ? 4 : 0))&15)*h[b*32+j];
        }
    }
    partials[id.y*d+i]=sum*r.weight;
}

// Serial dispatch boundaries publish the previous stage. Sum in router order.
kernel void nemo_combine(device float *y [[buffer(2)]], constant uint4 &s [[buffer(3)]],
    device const float *partials [[buffer(5)]], uint2 id [[thread_position_in_grid]]) {
    float sum=0;
    for (uint i=0;i<s.z;++i) sum+=partials[(id.y*s.z+i)*s.x+id.x];
    y[id.y*s.x+id.x]=sum;
}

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
// Complete each integer dot before applying its two scales. Moving the
// reduction past the scale changes FP32 rounding and can change the winner.
kernel void nemo_q8(device const char4 *w [[buffer(0)]], device const Block *x [[buffer(1)]],
    device float *y [[buffer(2)]], constant uint4 &s [[buffer(3)]],
    device const ushort *peaks [[buffer(4)]], uint2 id [[thread_position_in_grid]]) {
    uint row=id.x, n=s.x/32;
    float acc=0;
    if (s.w==4) {
        // Four output rows consume the same input blocks.
        float4 sums[4]={0,0,0,0};
        for (uint j=0;j<n;++j) {
            uint tile=row*n+j;
            float4 scales=as_type<float4>(uint4(((device const ushort4*)peaks)[tile])<<16)/127.f;
            float4 dots[4]={0,0,0,0};
            #pragma unroll 2
            for (uint i=0;i<8;++i) {
                float4x4 q;
                #pragma unroll
                for (uint r=0;r<4;++r) q[r]=float4(w[32*tile+i*4+r]);
                #pragma unroll
                for (uint t=0;t<4;++t)
                    dots[t]+=float4(((device const char4*)x[t*n+j].values)[i])*q;
            }
            #pragma unroll
            for (uint t=0;t<4;++t) sums[t]+=dots[t]*(scales*x[t*n+j].scale);
        }
        for (uint t=0;t<4;++t) ((device float4*)y)[t*(s.y/4)+row]=sums[t];
        return;
    }
    for (uint j=0;j<n;++j) {
        uint tile=(row/4)*n+j;
        float scale=as_type<float>(uint(peaks[4*tile+row%4])<<16)/127.f;
        device const Block &b=x[id.y*n+j];
        float a=0;
        #pragma unroll
        for (uint i=0;i<8;++i)
            a+=dot(float4(w[32*tile+i*4+row%4]),float4(((device const char4*)b.values)[i]));
        acc+=a*(scale*b.scale);
    }
    y[id.y*s.y+row]=acc;
}

kernel void nemo_dense_gemv(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]], constant uint4 &s [[buffer(3)]],
    uint2 id [[thread_position_in_grid]]) {
    uint cols=s.x, rows=s.y, kind=s.z;
    // A four-token verify shares each weight read across four dot products.
    if (s.w==4 && kind<2) {
        uint row=id.x/2, lane=id.x%2;
        float4 accum[4]={0,0,0,0};
        device const ushort4 *v=(device const ushort4 *)w+row*(cols/4);
        for (uint j=lane;j<cols/4;j+=2) {
            float4 a=kind ? as_type<float4>(uint4(v[j])<<16) : float4(as_type<half4>(v[j]));
            #pragma unroll
            for (uint t=0;t<4;++t) accum[t]+=a*((device const float4*)x)[j+t*(cols/4)];
        }
        #pragma unroll
        for (uint t=0;t<4;++t) {
            float4 a=accum[t], b=simd_shuffle_xor(a,1);
            if (!lane) y[t*rows+row]=a.x+a.y+a.z+a.w+b.x+b.y+b.z+b.w;
        }
        return;
    }
    uint row=id.x/8, lane=id.x%8;
    float sum=0;
    if (kind<2) {
        device const ushort *v=(device const ushort *)w+row*cols;
        #pragma unroll 4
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
            device const uchar *p=w+tile*72;
            ushort peak=((device const ushort*)p)[r];
            float scale=as_type<float>(uint(peak)<<16);
            uchar4 v=((device const uchar4*)(p+8))[lane%4*4+r];
            int4 q=int4((v>>(lane/4*4))&15)-8;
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

#ifdef NEMO_STQ
// STQ paths start in state zero. The predecessor is the low bit of
// the previous symbol, even when the current symbol has a third bit.
struct Trellis {
    device const uchar *w;
    uint rate, m;
    char levels[16];
};

inline uint stq_path(device const uchar *p, uint i, uint rate) {
    uint lo = p[i] | (uint(p[i+16]) << 8);
    uint hi = 0;
    if (rate == 6) hi = p[32+i];
    if (rate == 5) {
        uint nibble = (p[32+i%8] >> (4*(i/8))) & 15;
        hi = ((nibble | (nibble << 2)) & 51);
        hi = ((hi | (hi << 1)) & 85) << 1;
    }
    return lo | (hi << 16);
}

inline uint stq_index(uint path, uint t) {
    uint prev = ((path << 2) >> (2*t)) & 1;
    return prev | (((path >> (2*t)) & 3) << 1) | (((path >> (16+t)) & 1) << 3);
}

// One thread owns a row. Accumulate integer dots in 32-element blocks,
// then apply the two rounded products in ARM projection order.
kernel void nemo_stq_project(constant Trellis *jobs, device const char4 *input,
                             device const float *factors, device float *out,
                             constant uint &cols, uint3 id [[thread_position_in_grid]], uint3 grid [[threads_per_grid]]) {
    constant Trellis &job = jobs[id.z];
    if (id.y >= job.m) return;
    // Each SIMD half holds a complete codebook. All 32 lanes visit
    // the same tile and token, including the sparse skip below.
    int level = job.levels[id.x%16];
    uint bytes = job.rate*8, tile = 8+4*bytes;
    uint rows = cols == 768 ? 4096 : 768;
    device const uchar *w = job.w + (cols == 768 ? 0 : 6144*tile)
                            + id.x/4*(cols/128)*tile;
    float sum = 0;
    for (uint j=0; j<cols/128; ++j, w+=tile) {
        float scale = float(((device const half *)w)[id.x%4]);
        for (uint b=0; b<4; ++b) {
            uint k = id.z*grid.y*(cols/32)+(4*j+b)*job.m+id.y;
            device const uchar *p = w+8+b*bytes;
            uint4 paths;
            for (uint i=0; i<4; ++i) paths[i]=stq_path(p,4*(id.x%4)+i,job.rate);
            int total = 0;
            #pragma unroll
            for (uint t=0; t<8; ++t) {
                char4 x = input[8*k+t];
                for (uint i=0; i<4; ++i)
                    total += int(x[i])*simd_shuffle(level,ushort(stq_index(paths[i],t)));
            }
            sum += (float(total)*scale)*factors[k];
        }
    }
    if (cols == 768) {
        float a = precise::tanh(max(sum,0.f)/16.f)*16.f;
        sum = a*a;
    }
    out[(id.z*grid.y+id.y)*rows+id.x] = sum;
}

// Each group of 16 adjacent lanes follows the 16 interleaved paths in
// a sparse column. Skip zero activations before touching column data.
kernel void nemo_stq_sparse(constant Trellis *jobs, device const float *h,
                            device float *partial, uint3 id [[thread_position_in_grid]], uint3 grid [[threads_per_grid]]) {
    constant Trellis &job = jobs[id.z];
    if (id.y >= job.m) return;
    uint row=id.z*grid.y+id.y, stripe=id.x/96, tile=id.x%96/16, lane=id.x%16;
    int level=job.levels[lane];
    uint stride=2+job.rate*8;
    device const uchar *down=job.w+4096*6*stride;
    float sums[8]={};
    for (uint c=stripe*64; c<(stripe+1)*64; ++c) {
        float a=h[row*4096+c];
        if (a==0) continue;
        device const uchar *p=down+(6*c+tile)*stride;
        float factor=a*float(*(device const half *)p);
        uint path=stq_path(p+2,lane,job.rate);
        #pragma unroll
        for (uint t=0; t<8; ++t)
            sums[t]=fma(float(simd_shuffle(level,ushort(stq_index(path,t)))),factor,sums[t]);
    }
    for (uint t=0; t<8; ++t)
        partial[(row*64+stripe)*768+tile*128+t*16+lane]=sums[t];
}

kernel void nemo_stq_reduce(constant Trellis *jobs, device const float *partial,
                            device float *out, uint3 id [[thread_position_in_grid]], uint3 grid [[threads_per_grid]]) {
    if (id.y >= jobs[id.z].m) return;
    uint row=id.z*grid.y+id.y;
    float sum=0;
    for (uint s=0; s<64; ++s) sum+=partial[(row*64+s)*768+id.x];
    out[row*768+id.x]=sum;
}
#endif
