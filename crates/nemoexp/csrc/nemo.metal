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
    constant uint &sparse [[buffer(7)]],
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
                    // Four lanes own one independent bitstream quartet.
                    // The host checked every W2 exponent before enabling skips.
                    if (sparse && h[b*32+t/4]==0.f) continue;
                    uint pos=r.index[hidden+b*32+t/4][t%4];
                    for (uint j=0; j<stride; ++j)
                        tile[(t/4*stride+j)*4+t%4]=pairs(p,pos,table);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (zip && sparse && tid<d) {
                // Build a uniform bit mask in each SIMD group and consume
                // live neurons in increasing order, preserving FP32 sums.
                uint bit=tid&31;
                uint live=simd_sum(h[b*32+bit]!=0.f ? 1u<<bit : 0u);
                uchar e=sc[b*d+tid];
                uint off=tid/32*16+tid%16;
                while (live) {
                    uint j=ctz(live);
                    live&=live-1;
                    uint idx=j*(d/2)+off;
                    uint v=tile[idx/4]>>(8*(idx%4));
                    sum+=mx(e,(v>>(tid%32>=16 ? 4 : 0))&15)*h[b*32+j];
                }
            } else if (tid<d && r.rowMajor) {
                device const uchar *v=sc+(tid*(hidden/32)+b)*17;
                #pragma unroll 8
                for (uint j=0;j<32;++j) {
                    if (sparse && h[b*32+j]==0.f && v[0]<=252) continue;
                    uint c=(v[1+j%16]>>(4*(j/16)))&15;
                    sum+=mx(v[0],c)*h[b*32+j];
                }
            } else if (tid<d) {
                uchar e=sc[b*d+tid];
                uint off=tid/32*16+tid%16;
                #pragma unroll 8
                for (uint j=0; j<32; ++j) {
                    if (sparse && h[b*32+j]==0.f && e<=252) continue;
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

struct Projection {
    float z[16], perp, abs_z, c;
    uint trace;
};

template<uint R>
inline bool skip_row(device const uchar *base, uint i, constant Projection &p) {
    device const uchar *row=base+i*(8+R/2);
    float p0=*(device const float *)row;
    float alpha=float(*(device const half *)(row+4));
    float scale=float(*(device const half *)(row+6));
    // Rust has already rejected nonfinite inputs and projections.
    if (!isfinite(p.c)) return false;
    if (alpha<0.f) return true;
    float sum=0;
    #pragma unroll
    for (uint j=0; j<R/2; ++j) {
        uint code=row[8+j];
        int lo=int((code&15)^8)-8, hi=int((code>>4)^8)-8;
        sum+=float(lo)*p.z[2*j]+float(hi)*p.z[2*j+1];
    }
    // Match the CPU bound before cancellation. Tail codes have magnitude at most 7.
    float head=p0*p.z[0], quant=0.5f*scale*p.abs_z, residual=p.c*alpha*p.perp;
    float magnitude=abs(head)+16.f*quant+residual;
    float margin=magnitude*(16.f*FLT_EPSILON)+FLT_MIN;
    float upper=head+scale*sum+quant+residual+margin;
    return isfinite(upper) && upper<=0.f;
}

kernel void nemo_up_screen(device const Route *routes [[buffer(0)]], device const float *x [[buffer(1)]],
    constant uint4 &s [[buffer(3)]], constant Projection &p [[buffer(4)]],
    device float *hidden [[buffer(6)]], constant uint &rank [[buffer(7)]],
    uint2 id [[thread_position_in_grid]]) {
    // Raw routes have no compressed index. This dispatch binds sketches there.
    device const uchar *base=(device const uchar *)routes[id.y].index;
    uint lane=id.x&3;
    id.x>>=2;
    uint dst=id.y*s.y+id.x;
    if (rank==8 ? skip_row<8>(base,id.x,p) : skip_row<16>(base,id.x,p)) {
        // A negative zero tags skips only for diagnostic readback.
        if (!lane) hidden[dst]=p.trace ? -0.f : 0.f;
        return;
    }
    // Preserve the four independent FP32 chains and pairwise reduction.
    device const uchar *w=routes[id.y].image+id.x*408;
    float acc=0;
    for (uint b=0; b<24; ++b,w+=17) {
        uchar e=w[0];
        #pragma unroll
        for (uint j=0; j<8; ++j) {
            uint code=(w[1+lane+(j%4)*4]>>(4*(j/4)))&15;
            acc+=mx(e,code)*x[b*32+j*4+lane];
        }
    }
    acc+=simd_shuffle_xor(acc,1);
    acc+=simd_shuffle_xor(acc,2);
    if (!lane) {
        float a=precise::tanh(max(acc,0.f)/16.f)*16.f;
        hidden[dst]=a*a;
    }
}

// M=1 packed routes. Turn the shared activation vector into one live
// mask per SIMD group. Preserve ascending W2 order and exceptional weights.
kernel void nemo_down_screen(device const Route *routes [[buffer(0)]], constant uint4 &s [[buffer(3)]],
    device float *partials [[buffer(5)]], device const float *hidden [[buffer(6)]],
    uint2 id [[thread_position_in_grid]]) {
    Route r=routes[id.y];
    uint d=s.x, n=s.y/32, blocks=n*d, i=id.x;
    device const uchar *sc=r.image+17*blocks;
    device const float *h=hidden+id.y*s.y;
    uint off=i/32*16+i%16;
    float sum=0;
    for (uint b=0;b<n;++b) {
        uchar e=sc[b*d+i];
        device const uchar *p=sc+blocks+b*16*d+off;
        uint bit=i&31;
        uint live=simd_sum(h[b*32+bit]!=0.f ? 1u<<bit : 0u);
        if (e>252) live=~0u;
        while (live) {
            uint j=ctz(live);
            live&=live-1;
            sum+=mx(e,(p[j*(d/2)]>>(i%32>=16 ? 4 : 0))&15)*h[b*32+j];
        }
    }
    partials[id.y*d+i]=sum*r.weight;
}

kernel void nemo_bucket_up(device const Route *routes [[buffer(0)]], device const float *x [[buffer(1)]],
    constant uint4 &s [[buffer(3)]], device float *hidden [[buffer(6)]],
    constant uint4 *panels [[buffer(7)]], uint2 id [[thread_position_in_grid]]) {
    uint4 slots=panels[id.y];
    uint stride=s.x/32;
    device const uchar *p=routes[slots.x].image+id.x*stride*17;
    float4 acc[4]={};
    for (uint b=0;b<stride;++b,p+=17) {
        uchar e=p[0];
        float scale=as_type<float>(e<2 ? (1u<<(21+e)) : ((uint(e)-1)<<23));
        #pragma unroll
        for (uint j=0;j<8;++j) {
            uchar4 c=(uchar4(*(device const packed_uchar4 *)(p+1+(j%4)*4))>>(4*(j/4)))&15;
            float4 w=float4(lut[c.x],lut[c.y],lut[c.z],lut[c.w]);
            float4 weights=(2*w)*scale;
            for(uint t=0;t<4;++t) if(slots[t]!=UINT_MAX) {
                auto v=(device const float4 *)(x+(slots[t]/s.z)*s.x);
                acc[t]+=weights*v[8*b+j];
            }
        }
    }
    for(uint t=0;t<4;++t) if(slots[t]!=UINT_MAX) {
        float4 v=acc[t];
        float a=precise::tanh(max((v.x+v.y)+(v.z+v.w),0.f)/16.f)*16.f;
        hidden[slots[t]*s.y+id.x]=a*a;
    }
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
                // Extreme exponents can overflow before multiplication
                // by zero. Preserve the dense IEEE result in that case.
                if (h[b*32+j]==0.f && all(e<=uchar4(252))) continue;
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
            for (uint j=0;j<32;++j) {
                if (h[b*32+j]==0.f && v[0]<=252) continue;
                sum+=mx(v[0],(v[1+j%16]>>(4*(j/16)))&15)*h[b*32+j];
            }
        }
    } else {
        uint off=i/32*16+i%16;
        for (uint b=0;b<n;++b) {
            uchar e=sc[b*d+i];
            device const uchar *p=sc+blocks+b*16*d+off;
            #pragma unroll
            for (uint j=0;j<32;++j) {
                if (h[b*32+j]==0.f && e<=252) continue;
                sum+=mx(e,(p[j*(d/2)]>>(i%32>=16 ? 4 : 0))&15)*h[b*32+j];
            }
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
    ulong offset;
    uint rate, m;
    char levels[16];
    char2 pairs[128];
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

// Four consecutive lanes load all 16 paths of a block in 32-bit words.
// One SIMD group covers two tiles (eight blocks) of the same four rows.
// Integer products and their sums fit exactly in FP32. Apply the two
// rounded scales and add blocks in ARM order to preserve activation signs.
template<uint M>
kernel void nemo_stq_project(constant Trellis *jobs, device const char4 *input,
                             device const float *factors, device float *out,
                             constant uint &cols, device const uchar *arena,
                             constant uint &pitch, uint3 id [[thread_position_in_grid]]) {
    constant Trellis &job = jobs[id.z];
    uint lane=id.x%32, row=lane%4, group=id.x/32;
    uint bytes=job.rate*8, tile=8+4*bytes, blocks=cols/32;
    uint rows=cols==768?4096:768, base=id.z*pitch;
    device const uchar *start=arena+job.offset+(cols==768?0:6144*tile)+group*(cols/128)*tile;
    float sums[M]={};
    for (uint b=0;b<blocks;b+=8) {
        uint block=b+lane/4;
        device const uchar *w=start+(block/4)*tile;
        float scale=float(((device const half *)w)[row]);
        device const uint *p=(device const uint *)(w+8+(block%4)*bytes);
        uint lo=p[row], hi=p[row+4], extra=0;
        if(job.rate==6) extra=p[row+8];
        // At 2.5 bits the upper planes for paths 8..15 share bytes
        // with paths 0..7. Spread four bits to odd steps in each byte.
        if(job.rate==5) {
            uint nib=(p[8+row%2]>>(4*(row/2)))&0x0f0f0f0f;
            nib=(nib|(nib<<2))&0x33333333;
            extra=((nib|(nib<<1))&0x55555555)<<1;
        }
        uint k=base*blocks+block*job.m;
        float dots[M]={};
        // Two successive steps need one predecessor bit, two low
        // symbols and two optional high bits. One lookup returns both
        // signed levels, independently in each of the four byte lanes.
        #pragma unroll
        for (uint t=0; t<8; t+=2) {
            uint sym=t<4?lo:hi;
            uint prev=t==0?0:((t<=4?lo:hi)>>(2*((t+3)%4)))&0x01010101;
            uint idx=prev|(((sym>>(2*(t%4)))&0x0f0f0f0f)<<1)|(((extra>>t)&0x03030303)<<5);
            float4 first, second;
            #pragma unroll
            for (uint i=0;i<4;++i) {
                char2 pair=job.pairs[(idx>>(8*i))&127];
                first[i]=pair.x;
                second[i]=pair.y;
            }
            #pragma unroll
            for (uint a=0;a<M;++a) {
                if (a>=job.m) break;
                uint q=8*(k+a)+t;
                dots[a]+=dot(first,float4(input[q]))+dot(second,float4(input[q+1]));
            }
        }
        #pragma unroll
        for(uint a=0;a<M;++a) {
            if(a>=job.m) break;
            float v=(dots[a]*scale)*factors[k+a];
            for(uint i=0;i<8;++i) sums[a]+=simd_shuffle(v,ushort(row+i*4));
        }
    }
    if(lane>=4) return;
    #pragma unroll
    for(uint a=0;a<M;++a) {
        if(a>=job.m) break;
        float sum = sums[a];
        if (cols == 768) {
            float v = precise::tanh(max(sum,0.f)/16.f)*16.f;
            sum = v*v;
        }
        out[(base+a)*rows+group*4+row] = sum;
    }
}

// One group owns 128 output rows. Its 32 stripes scan disjoint ranges of
// columns. Reuse the same 16 KiB reduction storage for each token.
template<uint M>
kernel void nemo_stq_sparse(constant Trellis *jobs, device const float *h,
                            device float *out, device const uchar *arena,
                            constant uint &pitch, uint3 group [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    constant Trellis &job = jobs[group.z];
    uint base=group.z*pitch, stripe=tid/16, lane=tid%16;
    uint stride=2+job.rate*8;
    device const uchar *down=arena+job.offset+4096*6*stride;
    int lut = job.levels[lane];
    float sums[M][8]={};
    for (uint c=stripe*128; c<(stripe+1)*128; ++c) {
        float act[M]={};
        bool active=false;
        #pragma unroll
        for (uint a=0;a<M;++a) {
            if (a<job.m) act[a]=h[(base+a)*4096+c];
            active |= act[a]!=0;
        }
        if (!active) continue;
        device const uchar *p=down+(6*c+group.x)*stride;
        float scale=float(*(device const half *)p);
        uint path=stq_path(p+2,lane,job.rate);
        #pragma unroll
        for (uint t=0; t<8; ++t) {
            // The other half of this SIMD group may have skipped c.
            float level=simd_shuffle(lut,ushort(stq_index(path,t)+(tid&16)));
            #pragma unroll
            for (uint a=0;a<M;++a)
                sums[a][t]=fma(level,act[a]*scale,sums[a][t]);
        }
    }
    threadgroup float scratch[32*128];
    #pragma unroll
    for (uint a=0;a<M;++a) {
        if (a>=job.m) break;
        if (a) threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint t=0;t<8;++t) scratch[stripe*128+t*16+lane]=sums[a][t];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid<128) {
            float sum=0;
            for (uint s=0;s<32;++s) sum+=scratch[s*128+tid];
            out[(base+a)*768+group.x*128+tid]=sum;
        }
    }
}

#define STQ_KERNELS(M) \
template [[host_name("nemo_stq_project" #M)]] kernel void nemo_stq_project<M>(constant Trellis *, device const char4 *, device const float *, device float *, constant uint &, device const uchar *, constant uint &, uint3); \
template [[host_name("nemo_stq_sparse" #M)]] kernel void nemo_stq_sparse<M>(constant Trellis *, device const float *, device float *, device const uchar *, constant uint &, uint3, uint);
STQ_KERNELS(1)
STQ_KERNELS(2)
STQ_KERNELS(4)
STQ_KERNELS(8)
#endif

// One group owns one [128,64] state. Eight tokens give 24 rank-one
// reflections interleaved with eight read-only queries. Within the chunk,
// project the incoming state once and solve for the WY updates by forward
// substitution. Products of intervening decays avoid dividing by alpha.
kernel void nemo_gdp_wy_prefill(device const float *mixed, device const float *ab,
                                device float4 *state, device float4 *out, constant uint &rows,
                                uint h [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float key[32][128];
    threadgroup float gram[32][32];
    threadgroup float4 y[32][16];
    threadgroup float scale[32];
    state+=h*128*16;
    const uint col=tid%16, r=tid/16;
    for(uint first=0;first<rows;first+=8) {
        uint n=min(8u,rows-first)*4;
        for(uint i=tid;i<n*128;i+=512) {
            uint j=i/128;
            key[j][i%128]=mixed[(first+j/4)*16896+(((j+1)%4)*24+h)*128+i%128];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(tid<n) {
            float sum=-0.f;
            for(uint i=0;i<128;++i) sum+=key[tid][i]*key[tid][i];
            scale[tid]=1.f/sqrt(sum+1e-6f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint i=tid;i<n*128;i+=512) key[i/128][i%128]*=scale[i/128];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 p=0;
        if(r<n) {
            for(uint i=0;i<128;++i) p+=key[r][i]*state[i*16+col];
        }
        for(uint i=tid;i<n*32;i+=512) {
            uint a=i/32,b=i%32;
            if(b>=a || b%4==3) continue;
            float dot=0;
            for(uint j=0;j<128;++j) dot+=key[a][j]*key[b][j];
            gram[a][b]=dot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Each projection lane maintains its own pending residual.
        // Broadcast each completed rank-one coefficient to all later rows.
        for(uint j=0;j<n;++j) {
            uint t=first+j/4;
            if(j%4==0) p*=ab[t*96+h];
            if(r==j) {
                if(j%4==3) {
                    out[(h*rows+t)*16+col]=p/sqrt(128.f);
                } else {
                    uint v=(j%4)*24+h;
                    float4 value=((device const float4 *)mixed)[t*4224+3072+v*16+col];
                    y[j][col]=(value-p)*ab[t*96+24+v];
                }
            }
            if(j%4!=3) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if(r>j && r<n) p+=gram[r][j]*y[j][col];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint i=tid;i<2048;i+=512) {
            float4 s=state[i];
            for(uint j=0;j<n;j+=4) {
                s*=ab[(first+j/4)*96+h];
                for(uint b=j;b<j+3;++b) s+=key[b][i/16]*y[b][col];
            }
            state[i]=s;
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
}

// One SIMD group per dense accumulator lane. Stable prefix ranks retain
// the j = lane, lane+8, ... order even when an entire stripe is empty.
kernel void nemo_w2_compact(device const float *x [[buffer(1)]],
    constant uint4 &s [[buffer(3)]], device ushort *indices [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_simdgroup]]) {
    device ushort *dst=indices+group*(1+s.x/8);
    uint count=0;
    for(uint base=0;base<s.x;base+=256) {
        uint i=base+tid*8+group;
        uint live=i<s.x && (as_type<uint>(x[i])&0x7fffffffu)!=0;
        // Disjoint lane bits make the sum a 32-lane membership mask.
        uint mask=simd_sum(live<<tid);
        uint rank=popcount(mask & ((1u<<tid)-1u));
        if(live) dst[1+count+rank]=ushort(i);
        count+=popcount(mask);
    }
    if(!tid) dst[0]=ushort(count);
}

kernel void nemo_w2_sparse(device const ushort *w [[buffer(0)]],
    device const float *x [[buffer(1)]], device float *y [[buffer(2)]],
    constant uint4 &s [[buffer(3)]], device const ushort *indices [[buffer(5)]],
    uint id [[thread_position_in_grid]]) {
    uint row=id/8, lane=id%8;
    device const ushort *src=indices+lane*(1+s.x/8);
    float sum=0;
    for(uint i=1;i<=src[0];++i) {
        uint j=src[i];
        ushort v=w[row*s.x+j];
        float a=s.z==5 ? as_type<float>(uint(v)<<16) : float(as_type<half>(v));
        sum+=a*x[j];
    }
    float total=0;
    for(uint i=0;i<8;++i) total+=simd_shuffle(sum,ushort((id&24)+i));
    if(!lane) y[row]=total;
}

// A SIMD group shares key normalization across four value channels. Each
// lane keeps a 4x4 tile of [head][key][value] in registers across tokens.
kernel void nemo_gdp_recurrent(device const float4 *mixed, device const float *ab,
                               device float4 *state, device float4 *out, constant uint &rows,
                               constant uint &snapshot, uint tid [[thread_position_in_grid]]) {
    uint lane = tid % 32, channel = tid / 32, h = channel / 16, v = channel % 16;
    state += h * 2048 + lane * 64 + v;
    float4 s[4] = {state[0], state[16], state[32], state[48]};
    for (uint t = 0; t < rows; ++t) {
        device const float4 *x = mixed + t * 4224;
        device const float *g = ab + t * 96;
        #pragma unroll
        for (uint i = 0; i < 4; ++i) s[i] *= g[h];
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            float4 k = x[(((j + 1) % 4) * 24 + h) * 32 + lane];
            k *= 1.f / sqrt(simd_sum(dot(k, k)) + 1e-6f);
            float4 p = simd_sum(s[0]*k.x + s[1]*k.y + s[2]*k.z + s[3]*k.w);
            if (j < 3) {
                uint rank = j * 24 + h;
                float4 d = (x[3072 + rank * 16 + v] - p) * g[24 + rank];
                #pragma unroll
                for (uint i = 0; i < 4; ++i) s[i] = fma(float4(k[i]), d, s[i]);
            } else if (!lane) {
                out[(h * rows + t) * 16 + v] = p / sqrt(128.f);
            }
        }
        if (!t && snapshot) {
            for (uint i = 0; i < 4; ++i) state[24 * 2048 + i * 16] = s[i];
        }
    }
    for (uint i = 0; i < 4; ++i) state[i * 16] = s[i];
}

// Keys are ordered FP32 bit patterns of the CPU sigmoid+bias scores.
// One SIMD group per token. Equal keys select the lower expert ID.
kernel void nemo_step_topk(device const uint *keys, device uint *ids, constant uint3 &shape,
                           uint token [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    uint local[16];
    for (uint j=0; j<shape.x/32; ++j)
        local[j] = keys[(32*j+lane)*shape.y+token];
    for (uint i=0; i<shape.z; ++i) {
        uint best=0, index=0;
        for (uint j=0; j<shape.x/32; ++j) {
            if (local[j]>best) {
                best=local[j];
                index=32*j+lane;
            }
        }
        uint winner=simd_min(best==simd_max(best) ? index : 0xffffffffu);
        if (lane==0) ids[token*shape.z+i]=winner;
        if (index==winner) local[index/32]=0;
    }
}

kernel void nemo_residual(device float *shared, device const float *routed,
                          uint i [[thread_position_in_grid]]) {
    shared[i] += routed[i];
}

#ifdef BATCH_MMA_PROBE
inline float4 batch_weight(device const uchar *w,uint n,uint k,uint stride) {
    auto p=w+(n*(stride/32)+k/32)*17;
    uchar4 code=(*(device const packed_uchar4 *)(p+1+k%16)>>(k%32>=16 ? 4 : 0))&15;
    return float4(mx(p[0],code.x),mx(p[0],code.y),mx(p[0],code.z),mx(p[0],code.w));
}
inline float batch_post(float v) {
    float a=precise::tanh(max(v,0.f)/16.f)*16.f;
    return a*a;
}
#endif
