// The prompt router computes eight rows at a time. Give each expert
// its own SIMD group here, preserving the exact lane and reduction order.
kernel void narrow_router(device const float *x, device const float *w, device float *prob,
                          uint2 p [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    float sum=0;
    for (uint k=lane;k<2048;k+=32) sum=fma(x[p.y*2048+k],w[p.x*2048+k],sum);
    float s=simd_sum(sum);
    if (!lane) prob[p.y*160+p.x]=1.f/(1.f+exp(-s));
}

// One descriptor per sixteen occurrences of an expert. Each route keeps its
// original output slot so scheduling cannot change the final reduction.
kernel void narrow_routes(device const float *prob, device const float *bias,
                          device Route *routes, device atomic_uint *counts,
                          device uint *starts, device uint *panels, device uint *slots,
                          constant float &scale, constant uint &rows,
                          uint tid [[thread_index_in_threadgroup]]) {
    if (tid<160) atomic_store_explicit(counts+tid,0,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_device);
    uint lane=tid%32, t=tid/32;
    for (;t<rows;t+=8) select_routes(prob,bias,routes,counts,scale,t,lane);
    threadgroup_barrier(mem_flags::mem_device);
    if (tid<32) {
        uint base=0;
        for (uint e=lane;e<160;e+=32) {
            uint count=atomic_load_explicit(counts+e,memory_order_relaxed);
            uint n=(count+15)/16;
            uint index=base+simd_prefix_exclusive_sum(n);
            starts[e]=index*16;
            for (uint j=0;j<n;++j) panels[index+j]=e|(min(16u,count-j*16)<<8);
            base+=simd_sum(n);
        }
        if (!tid) {
            starts[160]=base;
            // Indirect argument triples for pair and down, four SIMD groups per TG.
            starts[161]=512/32; starts[162]=base; starts[163]=1;
            starts[164]=2048/32; starts[165]=base; starts[166]=1;
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (tid<rows*16) {
        slots[starts[routes[tid].expert]+routes[tid].rank]=tid;
        routes[tid].rank=tid;
    }
}

// Eight consecutive elements from a packed Q4_K x8 stripe. Factor the
// minimum out of the dot product, sharing the activation sum for gate/up.
struct Stripe {
    float4 lo, hi;
    float d, m;
    float accumulate(float4 a, float4 b, float total, float sum) const {
        return fma(d,dot(a,lo)+dot(b,hi),fma(-m,total,sum));
    }
};

inline Stripe stripe(device const uchar *w, uint n, uint k, uint K) {
    auto block=w+(n/8*(K/256)+k/256)*1152;
    uint r=n%8, j=k%256/32;
    auto sc=block+32+j*12+r%4;
    uint scale=r<4 ? sc[0]&63 : (sc[8]&15)|((sc[0]>>6)<<4);
    uint bias=r<4 ? sc[4]&63 : (sc[8]>>4)|((sc[4]>>6)<<4);
    auto packed=(device const uint2 *)(block+128+j/2*256+k%32/8*64+r*8);
    uint2 code=(*packed>>(j%2*4))&0x0f0f0f0fu;
    auto dm=(device const half *)block;
    return Stripe{float4(as_type<uchar4>(code.x)),float4(as_type<uchar4>(code.y)),
                  float(dm[r])*scale,float(dm[r+8])*bias};
}

// Two adjacent packed rows per lane make each four-lane read one
// contiguous 64-byte stripe. Preserve the original eight partial sums.
struct MiniPair4 {
    uint4 code;
    float2 d, m;
    Stripe get(uint h) const {
        uint2 bits=h ? code.zw : code.xy;
        return Stripe{float4(as_type<uchar4>(bits.x)),float4(as_type<uchar4>(bits.y)),d[h],m[h]};
    }
};

inline MiniPair4 mini_gemv_q4k_x8(device const uchar *block,uint r,uint j,
                                 float2 d,float2 m,uint4 packed) {
    auto sc=block+32+j*12+r%4;
    uint2 a=uint2(*(device const uchar2 *)sc);
    uint2 b=uint2(*(device const uchar2 *)(sc+4));
    uint2 c=uint2(*(device const uchar2 *)(sc+8));
    uint2 scale=r<4 ? a&63u : (c&15u)|((a>>6)<<4);
    uint2 bias=r<4 ? b&63u : (c>>4)|((b>>6)<<4);
    return MiniPair4{(packed>>(j%2*4))&0x0f0f0f0fu,d*float2(scale),m*float2(bias)};
}

inline uint4 mini_gemv_q6k_x8(device const uchar *block,uint offset,uint j) {
    auto lo=*(device const uint4 *)(block+144+(j/4*8+j%2*4)*64+offset);
    auto hi=*(device const uint4 *)(block+1168+j/4*256+offset);
    return ((lo>>(j/2%2*4))&0x0f0f0f0fu)|(((hi>>(j%4*2))&0x03030303u)<<4);
}

template<uint Q,uint W,bool Pair>
inline void dual_dot(device const uchar *w, device const uchar *up,
                     device const float4 *x,device float *y,const thread uint *slot,
                     uint live,uint expert,uint col,uint lane,uint K,uint N) {
    float sum[W][2]={},other[W][2]={};
    uint r=lane%4*2, stripe=lane/4%4, offset=stripe*64+r*8;
    for (uint base=lane/16*256;base<K;base+=512) {
        uint off=((expert*(N/8)+col)*(K/256)+base/256)*(Q==4 ? 1152 : 1680);
        auto g=w+off;
        auto u=Pair ? up+off : g;
        float2 d=float2(((device const half2 *)g)[r/2]);
        float2 m=float2(((device const half2 *)g)[r/2+4]);
        float2 du=float2(((device const half2 *)u)[r/2]);
        float2 mu=float2(((device const half2 *)u)[r/2+4]);
        #pragma unroll
        for (uint j=0;j<8;++j) {
            uint k=base+j*32+stripe*8;
            uint idx=128+j/2*256+offset;
            MiniPair4 gate,upward;
            uint4 codes;
            float2 scale;
            if (Q==4) {
                gate=mini_gemv_q4k_x8(g,r,j,d,m,*(device const uint4 *)(g+idx));
                if (Pair) upward=mini_gemv_q4k_x8(u,r,j,du,mu,*(device const uint4 *)(u+idx));
            } else {
                codes=mini_gemv_q6k_x8(g,offset,j);
                scale=d*float2(*(device const char2 *)(g+16+(2*j+stripe/2)*8+r));
            }
            #pragma unroll
            for (uint h=0;h<2;++h) {
                float4 lo,hi;
                if (Q==6) {
                    lo=float4(half4((float4(as_type<uchar4>(codes[2*h]))-32.f)*scale[h]));
                    hi=float4(half4((float4(as_type<uchar4>(codes[2*h+1]))-32.f)*scale[h]));
                }
                #pragma unroll
                for (uint t=0;t<W;++t) {
                    auto a=x+(Pair ? slot[t]/16 : slot[t])*(K/4)+k/4;
                    if (Q==4) {
                        float total=dot(a[0]+a[1],float4(1));
                        sum[t][h]=gate.get(h).accumulate(a[0],a[1],total,sum[t][h]);
                        if (Pair) other[t][h]=upward.get(h).accumulate(a[0],a[1],total,other[t][h]);
                    } else {
                        sum[t][h]+=dot(a[0],lo);
                        sum[t][h]+=dot(a[1],hi);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (uint t=0;t<W;++t) {
        if (t>=live) break;
        for (uint h=0;h<2;++h) {
            float g=sum[t][h],u=other[t][h];
            for (uint delta=16;delta>=4;delta/=2) {
                g+=simd_shuffle_xor(g,delta);
                if (Pair) u+=simd_shuffle_xor(u,delta);
            }
            if (lane<4) y[slot[t]*N+col*8+r+h]=Pair ? quotient(g,1.f+exp_arm(-g))*u : g;
        }
    }
}

// Shared and dense single-row FFNs have no route indirection. Row
// zero addresses the same activation for both halves of the fused pair.
kernel void mini_single_pair(device const uchar *gate,device const uchar *up,
                             device const float4 *x,device float *y,constant uint &width,
                             uint i [[thread_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    uint slot=0;
    dual_dot<4,1,true>(gate,up,x,y,&slot,1,0,i/32,lane,2048,width);
}

// Wide panels process four outputs at a time to bound register pressure.
// Eight lanes per output split two adjacent
// K blocks into four stripes each with a width-independent reduction.
template<uint Q, uint W, bool Pair>
inline void narrow_dot(device const uchar *w, device const uchar *up,
                       device const float4 *x, device float *y,
                       const thread uint *slot, uint live, uint expert,
                       uint col, uint lane, uint K=Pair ? 2048 : 512, uint N=Pair ? 512 : 2048) {
    if (W<=4) {
        dual_dot<Q,W,Pair>(w,up,x,y,slot,live,expert,col,lane,K,N);
        return;
    }
    uint bytes=K*N/256*(Q==4 ? 144 : 210);
    w+=expert*bytes;
    if (Pair) up+=expert*bytes;
    for (uint side=0;side<2;++side) {
        float sum[W]={}, other[W]={};
        uint n=col*8+side*4+lane%4;
        for (uint base=lane/16*256;base<K;base+=512) {
            #pragma unroll
            for (uint j=0;j<8;++j) {
                uint k=base+j*32+lane/4%4*8;
                Stripe g,u;
                float4 lo,hi;
                if (Q==4) {
                    g=stripe(w,n,k,K);
                    if (Pair) u=stripe(up,n,k,K);
                } else {
                    lo=float4(unpack4(w,Q,n,k,K));
                    hi=float4(unpack4(w,Q,n,k+4,K));
                }
                #pragma unroll
                for (uint t=0;t<W;++t) {
                    auto a=x+(Pair ? slot[t]/16 : slot[t])*(K/4)+k/4;
                    if (Q==4) {
                        float total=dot(a[0]+a[1],float4(1));
                        sum[t]=g.accumulate(a[0],a[1],total,sum[t]);
                        if (Pair) other[t]=u.accumulate(a[0],a[1],total,other[t]);
                    } else {
                        sum[t]+=dot(a[0],lo);
                        sum[t]+=dot(a[1],hi);
                    }
                }
            }
        }
        #pragma unroll
        for (uint t=0;t<W;++t) {
            if (t>=live) break;
            float g=sum[t], u=other[t];
            for (uint delta=16;delta>=4;delta/=2) {
                g+=simd_shuffle_xor(g,delta);
                if (Pair) u+=simd_shuffle_xor(u,delta);
            }
            if (lane<4) y[slot[t]*N+n]=Pair ? quotient(g,1.f+exp_arm(-g))*u : g;
        }
    }
}

template<uint Q, bool Pair>
kernel void narrow(device const uchar *w, device const uchar *up,
                   device const float4 *x, device float *y, device const uint *starts,
                   device const uint *panels, device const uint *slots,
                   uint2 p [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    if (p.y>=starts[160]) return;
    uint desc=panels[p.y], live=desc>>8;
    uint slot[16];
    for (uint t=0;t<16;++t) slot[t]=slots[p.y*16+min(t,live-1)];
    #define TILE(W) narrow_dot<Q,W,Pair>(w,up,x,y,slot,live,desc&255,p.x/32,lane)
    if (live==1) TILE(1);
    else if (live==2) TILE(2);
    else if (live<=4) TILE(4);
    else if (live<=8) TILE(8);
    else TILE(16);
    #undef TILE
}
#define NARROW(NAME,Q,PAIR) template [[host_name(NAME)]] kernel void narrow<Q,PAIR>(device const uchar *,device const uchar *,device const float4 *,device float *,device const uint *,device const uint *,device const uint *,uint2,uint);
NARROW("narrow_pair",4,true)
NARROW("narrow_down4",4,false)
NARROW("narrow_down6",6,false)
#undef NARROW

kernel void direct_routes(device const float *prob, device const float *bias,
                          device Route *routes, constant float &scale,
                          uint lane [[thread_index_in_simdgroup]]) {
    select_routes(prob,bias,routes,nullptr,scale,0,lane);
}

template<uint Q, bool Pair>
kernel void direct(device const uchar *w, device const uchar *up,
                   device const float4 *x, device float *y, device const Route *routes,
                   uint2 p [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint slot=p.y;
    narrow_dot<Q,1,Pair>(w,up,x,y,&slot,1,routes[slot].expert,p.x/32,lane);
}
#define DIRECT(NAME,Q,PAIR) template [[host_name(NAME)]] kernel void direct<Q,PAIR>(device const uchar *,device const uchar *,device const float4 *,device float *,device const Route *,uint2,uint);
DIRECT("direct_pair",4,true)
DIRECT("direct_down4",4,false)
DIRECT("direct_down6",6,false)
#undef DIRECT

// Contiguous token rows for shared/dense FFN, attention and output head.
// Keep all sixteen rows in a single weight pass.
template<uint Q>
kernel void mini_linear(device const uchar *w, device const float4 *x, device float *y,
                        constant uint *shape, uint2 p [[thread_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    uint live=shape[2];
    uint slot[16];
    for (uint i=0;i<16;++i) slot[i]=min(i,live-1);
    #define LINEAR(W) narrow_dot<Q,W,false>(w,w,x,y,slot,live,0,p.x/32,lane,shape[0],shape[1])
    if (live==1) LINEAR(1);
    else if (live==2) LINEAR(2);
    else if (live<=4) LINEAR(4);
    else if (live<=8) LINEAR(8);
    else LINEAR(16);
    #undef LINEAR
}
#define LINEAR_OP(Q) template [[host_name("mini_linear" #Q)]] kernel void mini_linear<Q>(device const uchar *,device const float4 *,device float *,constant uint *,uint2,uint);
LINEAR_OP(4)
LINEAR_OP(6)
#undef LINEAR_OP

// Raw GGUF Q4_K embedding rows, unlike the packed projection stripes.
kernel void mini_embed(device const uchar *matrix, constant uint *ids, device float *x,
                       uint2 p [[thread_position_in_grid]]) {
    auto b=matrix+(ids[p.y]*8+p.x/256)*144;
    uint g=p.x%256/32;
    auto s=b+4+g%4;
    uint scale=g<4 ? s[0]&63 : (s[8]&15)|((s[0]>>6)<<4);
    uint bias=g<4 ? s[4]&63 : (s[8]>>4)|((s[4]>>6)<<4);
    uint q=(b[16+g/2*32+p.x%32]>>(g%2*4))&15;
    auto dm=(device const half *)b;
    x[p.y*2048+p.x]=float(dm[0])*scale*q-float(dm[1])*bias;
}

// The logical sequence is prefix followed by the root-to-lane path.
// Compact before reduction so a sibling never changes a SIMD lane's sum.
struct MiniPath {
    uint base, first, ctx, stride, layer;
    uint masks[16], positions[16];
    uint count(uint t) const constant { return base+popcount(masks[t]); }
    uint physical(uint t, uint i) const constant {
        if (i<base) return i;
        uint bits=masks[t];
        for (uint j=base;j<i;++j) bits&=bits-1;
        return base+ctz(bits);
    }
};

kernel void mini_append(device const float *q, device const float *k, device const float *v,
                        device float *query, device half *kv, device const float2 *rope,
                        constant MiniPath &b, uint2 p [[thread_position_in_grid]]) {
    uint t=p.y, h=p.x/64, i=p.x%64;
    float2 cs=rope[b.positions[t]*64+i];
    uint j=t*4096+h*128+i;
    query[j]=q[j]*cs.x-q[j+64]*cs.y;
    query[j+64]=q[j+64]*cs.x+q[j]*cs.y;
    if (h>=2) return;
    j=t*256+h*128+i;
    uint dst=b.base+b.first+t;
    uint head=b.layer*2+h;
    uint key=(head*b.ctx+dst)*128+i;
    kv[key]=half(k[j]*cs.x-k[j+64]*cs.y);
    kv[key+64]=half(k[j+64]*cs.x+k[j]*cs.y);
    uint value=28*256*b.ctx+(head*128+i)*b.stride+dst;
    kv[value]=half(v[j]);
    kv[value+64*b.stride]=half(v[j+64]);
}

kernel void mini_scores(device const float4 *query, device const half4 *kv,
                        device float *scores, constant MiniPath &b,
                        uint2 p [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    // Four adjacent query heads share a KV head. Fetch each packed key
    // once without changing the SIMD reduction on any individual query.
    uint t=p.y/8, index=p.x/32;
    if (index>=b.count(t)) return;
    uint head=b.layer*2+p.y%8/4;
    uint key=head*b.ctx+b.physical(t,index);
    float4 k=float4(kv[key*32+lane]);
    #pragma unroll
    for (uint h=0;h<4;++h) {
        uint row=p.y*4+h;
        float score=simd_sum(dot(query[row*32+lane],k));
        if (!lane) scores[row*b.ctx+index]=score*rsqrt(128.f);
    }
}

// A full threadgroup per query keeps each lane's long-context scan short.
// Both reductions use only the logical sequence length.
kernel void mini_softmax(device float *scores, constant MiniPath &b,
                         uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float maxima[4], masses[4];
    uint n=b.count(row/32);
    scores+=row*b.ctx;
    float peak=-INFINITY;
    for (uint j=tid;j<n;j+=128) peak=max(peak,scores[j]);
    peak=simd_max(peak);
    if (tid%32==0) maxima[tid/32]=peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    peak=max(max(maxima[0],maxima[1]),max(maxima[2],maxima[3]));
    float mass=0;
    for (uint j=tid;j<n;j+=128) {
        float a=exp(scores[j]-peak);
        scores[j]=a;
        mass+=a;
    }
    mass=simd_sum(mass);
    if (tid%32==0) masses[tid/32]=mass;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mass=(masses[0]+masses[1])+(masses[2]+masses[3]);
    for (uint j=tid;j<n;j+=128) scores[j]/=mass;
}

kernel void mini_values(device const float *scores, device const half *kv,
                        device const float *gate, device float *out, constant MiniPath &b,
                        uint2 p [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint t=p.y/8, head=b.layer*2+p.y%8/4, channel=p.x/32*4;
    auto v=kv+28*256*b.ctx+(head*128+channel)*b.stride;
    float4 sum[4]={};
    // Group by logical index, never by prefix length. The vector and
    // path-gather cases issue exactly the same four FMAs per channel.
    uint n=b.count(t);
    for (uint j=lane*4;j<n;j+=128) {
        if (j+4<=b.base && b.stride%4==0) {
            float4 values[4];
            #pragma unroll
            for (uint c=0;c<4;++c)
                values[c]=float4(*(device const half4 *)(v+c*b.stride+j));
            #pragma unroll
            for (uint h=0;h<4;++h) {
                float4 prob=*(device const float4 *)(scores+(p.y*4+h)*b.ctx+j);
                #pragma unroll
                for (uint k=0;k<4;++k)
                    sum[h]=fma(float4(prob[k]),float4(values[0][k],values[1][k],values[2][k],values[3][k]),sum[h]);
            }
        } else {
            for (uint k=j;k<min(j+4,n);++k) {
                uint r=b.physical(t,k);
                float4 values=float4(v[r],v[r+b.stride],v[r+2*b.stride],v[r+3*b.stride]);
                #pragma unroll
                for (uint h=0;h<4;++h)
                    sum[h]=fma(float4(scores[(p.y*4+h)*b.ctx+k]),values,sum[h]);
            }
        }
    }
    #pragma unroll
    for (uint h=0;h<4;++h) {
        float4 result=simd_sum(sum[h]);
        uint i=(p.y*4+h)*128+channel;
        if (!lane) {
            float4 gates=*(device const float4 *)(gate+i);
            *(device float4 *)(out+i)=result/(1.f+exp(-gates));
        }
    }
}
