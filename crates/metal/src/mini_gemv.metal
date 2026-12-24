// The prompt router computes eight rows at a time. Give each expert
// its own SIMD group here, preserving the exact lane and reduction order.
kernel void narrow_router(device const float *x, device const float *w, device float *prob,
                          uint2 p [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    float sum=0;
    for (uint k=lane;k<2048;k+=32) sum=fma(x[p.y*2048+k],w[p.x*2048+k],sum);
    float s=simd_sum(sum);
    if (!lane) prob[p.y*160+p.x]=1.f/(1.f+exp(-s));
}

#ifndef MINI_PANEL
#define MINI_PANEL 4
#endif
// One descriptor per panel of an expert. Each route keeps its
// original output slot so scheduling cannot change the final reduction.
kernel void narrow_routes(device const float *prob, device const float *bias,
                          device Route *routes, device atomic_uint *counts,
                          device uint *starts, device uint *panels, device uint *slots,
                          constant float &scale, constant uint &rows, constant uint &sharedCount,
                          constant uint &keep,
                          uint tid [[thread_index_in_threadgroup]]) {
    if (tid<160) atomic_store_explicit(counts+tid,0,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_device);
    uint lane=tid%32, t=tid/32;
    for (;t<rows;t+=8) select_routes(prob,bias,routes,counts,scale,t,lane,keep);
    threadgroup_barrier(mem_flags::mem_device);
    if (tid<32) {
        uint base=0;
        for (uint e=lane;e<160;e+=32) {
            uint count=atomic_load_explicit(counts+e,memory_order_relaxed);
            uint n=(count+MINI_PANEL-1)/MINI_PANEL;
            uint index=base+simd_prefix_exclusive_sum(n);
            starts[e]=index*MINI_PANEL;
            for (uint j=0;j<n;++j) panels[index+j]=e|(min(uint(MINI_PANEL),count-j*MINI_PANEL)<<8);
            base+=simd_sum(n);
        }
        if (!tid) {
            starts[160]=base;
            // Indirect argument triples for pair and down, two SIMD groups per TG.
            starts[161]=512/16; starts[162]=base; starts[163]=1;
            starts[164]=2048/16; starts[165]=base+sharedCount; starts[166]=1;
            if (sharedCount) {
                for (uint i=0;i<sharedCount;++i) panels[base+i]=min(uint(MINI_PANEL),rows-i*MINI_PANEL)<<8;
                for (uint t=0;t<rows;++t) slots[base*MINI_PANEL+t]=256+t;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (tid<rows*16 && tid%16<keep) {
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

// Decode two channels in parallel in the low and high byte of each word.
inline MiniPair4 mini_gemv_q4k_x8(device const uchar *block,uint r,uint j,
                                 float2 d,float2 m,uint4 packed) {
    // Six naturally aligned words per header. r is even. Select the
    // channel pair without loading a fourth word from the next header.
    auto sc=(device const ushort *)(block+32)+j*6+(r/2)%2;
    ushort a=sc[0],b=sc[2],c=sc[4];
    ushort scale=r<4 ? a&0x3f3f : (c&0x0f0f)|((a&0xc0c0)>>2);
    ushort bias=r<4 ? b&0x3f3f : ((c&0xf0f0)>>4)|((b&0xc0c0)>>2);
    return MiniPair4{(packed>>(j%2*4))&0x0f0f0f0fu,
                     d*float2(as_type<uchar2>(scale)),m*float2(as_type<uchar2>(bias))};
}

inline uint4 mini_gemv_q6k_x8(device const uchar *block,uint offset,uint j) {
    auto lo=*(device const uint4 *)(block+144+(j/4*8+j%2*4)*64+offset);
    auto hi=*(device const uint4 *)(block+1168+j/4*256+offset);
    return ((lo>>(j/2%2*4))&0x0f0f0f0fu)|(((hi>>(j%4*2))&0x03030303u)<<4);
}

template<uint Q,uint W,bool Pair,bool Add=false,bool Local=false,typename Input>
inline void dual_dot(device const uchar *w, device const uchar *up,
                     Input x,device float *y,const thread uint *slot,
                     uint live,uint expert,uint col,uint lane,uint K,uint N,
                     threadgroup float *tile=nullptr) {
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
            for (uint t=0;t<W;++t) {
                auto a=x+(Pair ? slot[t]/16 : slot[t])*(K/4)+k/4;
                float4 left=a[0],right=a[1];
                float total=dot(left+right,float4(1));
                #pragma unroll
                for (uint h=0;h<2;++h) {
                    if (Q==4) {
                        sum[t][h]=gate.get(h).accumulate(left,right,total,sum[t][h]);
                        if (Pair) other[t][h]=upward.get(h).accumulate(left,right,total,other[t][h]);
                    } else {
                        float4 lo=float4(half4((float4(as_type<uchar4>(codes[2*h]))-32.f)*scale[h]));
                        float4 hi=float4(half4((float4(as_type<uchar4>(codes[2*h+1]))-32.f)*scale[h]));
                        sum[t][h]+=dot(left,lo);
                        sum[t][h]+=dot(right,hi);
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
            if (lane<4) {
                uint index=slot[t]*N+col*8+r+h;
                if (Local) tile[r+h]=g;
                else if (Add) y[index]+=g;
                else y[index]=Pair ? quotient(g,1.f+exp_arm(-g))*u : g;
            }
        }
    }
}

// Place shared activations after the 16 x 16 routed slots. The router
// and shared pair have no dependencies on one another.
kernel void mini_shared_router(device const float *x, device const float *w, device float *prob,
                               device const uchar *gate, device const uchar *up, device float *hidden,
                               uint2 p [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    if (p.x<160) {
        float sum=0;
        for (uint k=lane;k<2048;k+=32) sum=fma(x[p.y*2048+k],w[p.x*2048+k],sum);
        float s=simd_sum(sum);
        if (!lane) prob[p.y*160+p.x]=1.f/(1.f+exp(-s));
    } else {
        uint slot=0;
        dual_dot<4,1,true>(gate,up,(device const float4 *)(x+p.y*2048),hidden+(256+p.y)*512,
                           &slot,1,0,p.x-160,lane,2048,512);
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

kernel void mini_linear4_resadd(device const uchar *w, device const float4 *x, device float *y,
                                uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint slot=0;
    dual_dot<4,1,false,true>(w,w,x,y,&slot,1,0,i/32,lane,4096,2048);
}

template<uint Q, bool Pair>
kernel void narrow(device const uchar *w, device const uchar *up,
                   device const float4 *x, device float *y, device const uint *starts,
                   device const uint *panels, device const uint *slots,
                   uint2 p [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    // The extra down panel has no routed expert. Its independent
    // matrix is bound in the otherwise unused up argument.
    if (!Pair && p.y>=starts[160]) w=up;
    uint desc=panels[p.y], live=desc>>8;
    uint slot[MINI_PANEL];
    for (uint t=0;t<MINI_PANEL;++t) slot[t]=slots[p.y*MINI_PANEL+min(t,live-1)];
    #define TILE(W) dual_dot<Q,W,Pair>(w,up,x,y,slot,live,desc&255,p.x/32,lane,Pair ? 2048 : 512,Pair ? 512 : 2048)
    if (live==1) TILE(1);
    else if (live==2) TILE(2);
    else if (live==3) TILE(3);
#if MINI_PANEL == 8
    else if (live>4) TILE(8);
#endif
    else TILE(4);
    #undef TILE
}
#define NARROW(NAME,Q,PAIR) template [[host_name(NAME)]] kernel void narrow<Q,PAIR>(device const uchar *,device const uchar *,device const float4 *,device float *,device const uint *,device const uint *,device const uint *,uint2,uint);
NARROW("narrow_pair",4,true)
NARROW("narrow_down4",4,false)
NARROW("narrow_down6",6,false)
#undef NARROW

kernel void direct_routes(device const float *prob, device const float *bias,
                          device Route *routes, constant float &scale, constant uint &keep,
                          uint lane [[thread_index_in_simdgroup]]) {
    select_routes(prob,bias,routes,nullptr,scale,0,lane,keep);
}

template<uint Q, bool Pair>
kernel void direct(device const uchar *w, device const uchar *up,
                   device const float4 *x, device float *y, device const Route *routes,
                   constant uint &keep, uint2 p [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    bool shared=!Pair && p.y==keep;
    uint slot=shared ? 256 : p.y;
    uint expert=shared ? 0 : routes[slot].expert;
    dual_dot<Q,1,Pair>(shared ? up : w,up,x,y,&slot,1,expert,p.x/32,lane,Pair ? 2048 : 512,Pair ? 512 : 2048);
}
#define DIRECT(NAME,Q,PAIR) template [[host_name(NAME)]] kernel void direct<Q,PAIR>(device const uchar *,device const uchar *,device const float4 *,device float *,device const Route *,constant uint &,uint2,uint);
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
    #define LINEAR(W) dual_dot<Q,W,false>(w,w,x,y,slot,live,0,p.x/32,lane,shape[0],shape[1])
    if (live==1) LINEAR(1);
    else if (live==2) LINEAR(2);
    else if (live==3) LINEAR(3);
    else if (live==4) LINEAR(4);
    else if (live<=8) LINEAR(8);
    else LINEAR(16);
    #undef LINEAR
}
#define LINEAR_OP(Q) template [[host_name("mini_linear" #Q)]] kernel void mini_linear<Q>(device const uchar *,device const float4 *,device float *,constant uint *,uint2,uint);
LINEAR_OP(4)
LINEAR_OP(6)
#undef LINEAR_OP

// Separate pipelines avoid padding irregular verification blocks to
// eight rows without increasing register pressure in the common kernel.
template<uint Q, uint W>
kernel void mini_verify_linear(device const uchar *w, device const float4 *x, device float *y,
                               constant uint *shape, uint2 p [[thread_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]]) {
    uint slot[W];
    for (uint i=0;i<W;++i) slot[i]=i;
    dual_dot<Q,W,false>(w,w,x,y,slot,W,0,p.x/32,lane,shape[0],shape[1]);
}
#define VERIFY_LINEAR(Q,W) template [[host_name("mini_verify_" #Q "_" #W)]] kernel void mini_verify_linear<Q,W>(device const uchar *,device const float4 *,device float *,constant uint *,uint2,uint);
VERIFY_LINEAR(4,5)
VERIFY_LINEAR(4,6)
VERIFY_LINEAR(4,7)
VERIFY_LINEAR(6,5)
VERIFY_LINEAR(6,6)
VERIFY_LINEAR(6,7)
#undef VERIFY_LINEAR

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

// Four SIMD groups project two adjacent eight-channel stripes from
// each NeoX half. The norm uses the same 32 partial sums as mini_norm.
kernel void mini_qkv(device const float *x, device const float *weight,
                     device const uchar *q, device const uchar *gate,
                     device const uchar *k, device const uchar *v,
                     device float *query, device float *gates, device half *kv,
                     device const float2 *rope, constant MiniPath &b, constant uint &vq,
                     uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float norm[2048], tile[32];
    uint lane=tid%32, simd=tid/32;
    float sum=0;
    for (uint i=lane;i<2048;i+=32) sum+=x[i]*x[i];
    float d=rsqrt(simd_sum(sum)/2048.f+1e-6f);
    for (uint i=tid;i<2048;i+=128) norm[i]=(x[i]*d)*weight[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint block=group<256 ? group%128 : group%8;
    uint head=block/4;
    uint col=head*16+block%4*2+simd%2+simd/2*8;
    uint slot=0;
    auto w=group<128 ? q : group<256 ? gate : group<264 ? k : v;
    auto a=(threadgroup const float4 *)norm;
    if (group>=264 && vq==6)
        dual_dot<6,1,false,false,true>(w,w,a,query,&slot,1,0,col,lane,2048,256,tile+simd*8);
    else
        dual_dot<4,1,false,false,true>(w,w,a,query,&slot,1,0,col,lane,2048,4096,tile+simd*8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid>=16) return;
    uint i=block%4*16+tid, index=head*128+i, dst=b.base+b.first;
    float lo=tile[tid],hi=tile[tid+16];
    float2 cs=rope[b.positions[0]*64+i];
    if (group<128) {
        query[index]=lo*cs.x-hi*cs.y;
        query[index+64]=hi*cs.x+lo*cs.y;
    } else if (group<256) {
        gates[index]=lo;
        gates[index+64]=hi;
    } else if (group<264) {
        uint key=((b.layer*2+head)*b.ctx+dst)*128+i;
        kv[key]=half(lo*cs.x-hi*cs.y);
        kv[key+64]=half(hi*cs.x+lo*cs.y);
    } else {
        uint value=28*256*b.ctx+((b.layer*2+head)*128+i)*b.stride+dst;
        kv[value]=half(lo);
        kv[value+64*b.stride]=half(hi);
    }
}

// Each packed row carries its own bank, logical prefix and append
// destination. Masks and positions retain the original packed row index.
#if MINI_SPANS
struct MiniRow {
    device half *bank;
    MiniPath path;
    uint dst;
};
#define MINI_PATH constant MiniRow *batch
#define MINI_ROW(t) constant MiniPath &b=batch[t].path
#else
#define MINI_PATH constant MiniPath &b
#define MINI_ROW(t)
#endif
kernel void mini_append(device const float *q, device const float *k, device const float *v,
                        device float *query, device half *kv, device const float2 *rope,
                        MINI_PATH, uint2 p [[thread_position_in_grid]]) {
    uint t=p.y, h=p.x/64, i=p.x%64;
    MINI_ROW(t);
#if MINI_SPANS
    kv=batch[t].bank;
#endif
    float2 cs=rope[b.positions[t]*64+i];
    uint j=t*4096+h*128+i;
    query[j]=q[j]*cs.x-q[j+64]*cs.y;
    query[j+64]=q[j+64]*cs.x+q[j]*cs.y;
    if (h>=2) return;
    j=t*256+h*128+i;
#if MINI_SPANS
    uint dst=batch[t].dst;
#else
    uint dst=b.base+b.first+t;
#endif
    uint head=b.layer*2+h;
    uint key=(head*b.ctx+dst)*128+i;
    kv[key]=half(k[j]*cs.x-k[j+64]*cs.y);
    kv[key+64]=half(k[j+64]*cs.x+k[j]*cs.y);
    uint value=28*256*b.ctx+(head*128+i)*b.stride+dst;
    kv[value]=half(v[j]);
    kv[value+64*b.stride]=half(v[j+64]);
}

kernel void mini_scores(device const float4 *query, device const half4 *kv,
                        device float *scores, MINI_PATH,
                        uint2 p [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    // Eight adjacent query heads share a KV head. Fetch each packed key
    // once without changing the SIMD reduction on any individual query.
    uint t=p.y/4, index=p.x/32;
    MINI_ROW(t);
#if MINI_SPANS
    kv=(device const half4 *)batch[t].bank;
#endif
    if (index>=b.count(t)) return;
    uint head=b.layer*2+p.y%4/2;
    uint key=head*b.ctx+b.physical(t,index);
    float4 k=float4(kv[key*32+lane]);
    #pragma unroll
    for (uint h=0;h<8;++h) {
        uint row=p.y*8+h;
        float score=simd_sum(dot(query[row*32+lane],k));
        if (!lane) scores[row*b.ctx+index]=score*rsqrt(128.f);
    }
}

// A full threadgroup per query keeps each lane's long-context scan short.
// Both reductions use only the logical sequence length.
kernel void mini_softmax(device float *scores, MINI_PATH,
                         uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    // Hold a short row on chip for both scans and the normalized write.
    threadgroup float maxima[4], masses[4], cache[4352];
    MINI_ROW(row/32);
    uint n=b.count(row/32);
    scores+=row*b.ctx;
    float peak=-INFINITY;
    for (uint j=tid;j<n;j+=128) {
        float v=scores[j];
        if (n<=4352) cache[j]=v;
        peak=max(peak,v);
    }
    peak=simd_max(peak);
    if (tid%32==0) maxima[tid/32]=peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    peak=max(max(maxima[0],maxima[1]),max(maxima[2],maxima[3]));
    float mass=0;
    for (uint j=tid;j<n;j+=128) {
        float a=exp((n<=4352 ? cache[j] : scores[j])-peak);
        if (n<=4352) cache[j]=a;
        else scores[j]=a;
        mass+=a;
    }
    mass=simd_sum(mass);
    if (tid%32==0) masses[tid/32]=mass;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mass=(masses[0]+masses[1])+(masses[2]+masses[3]);
    for (uint j=tid;j<n;j+=128) scores[j]=(n<=4352 ? cache[j] : scores[j])/mass;
}

kernel void mini_values(device const float *scores, device const half *kv,
                        device const float *gate, device float *out, MINI_PATH,
                        uint2 p [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint t=p.y/8;
    MINI_ROW(t);
#if MINI_SPANS
    kv=batch[t].bank;
#endif
    uint head=b.layer*2+p.y%8/4, channel=p.x/32*4;
    auto v=kv+28*256*b.ctx+(head*128+channel)*b.stride;
    float4 sum[4]={};
    // Group by logical index, never by prefix length. The vector and
    // path-gather cases issue exactly the same four FMAs per channel.
    uint n=b.count(t);
    for (uint j=lane*4;j<n;j+=128) {
        if (j+4<=b.base && b.stride%4==0 && b.ctx%4==0) {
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

// Combine directly into the residual in the same route order as combine
// followed by mini_finish. Shared rows follow all 256 provisional routes.
#undef MINI_ROW
#undef MINI_PATH

kernel void mini_merge(device float *x, device const float *projected, device const Route *routes,
                       device float *taps, constant uint2 &cfg, uint2 p [[thread_position_in_grid]]) {
    float sum=0;
    for (uint j=0;j<16;++j) {
        Route r=routes[p.y*16+j];
        if (r.weight!=0) sum+=r.weight*projected[r.rank*2048+p.x];
    }
    uint i=p.y*2048+p.x;
    x[i]+=projected[256*2048+i]+sum;
    if (cfg.y<5) taps[(p.y*5+cfg.y)*2048+p.x]=x[i];
}

// One stable (maximum, mass, weighted value) summary per logical 256-key
// interval and query head. No sibling or physical slot affects the split.
struct MiniPartial {
    float4 value[32];
    float peak, mass;
};

// Four groups per row, two per KV head. Each K/V load feeds two
// four-head vectors. Keep each vector's reduction order and partial
// layout unchanged, including the gathered suffix of a tree path.
kernel void mini_flash_decode(device const float4 *query, device const half *kv,
                              device MiniPartial *partials, constant MiniPath &b,
                              uint2 p [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    uint t=p.y/4, start=p.x*256, n=b.count(t);
    if (start>=n) return;
    uint len=min(256u,n-start), head=b.layer*2+p.y%4/2;
    uint lane=tid%32, group=tid/32, pitch=(b.ctx+255)/256;
    threadgroup float4 scores[2][256], peaks[2][8], masses[2][8];
    auto keys=(device const half4 *)kv+head*b.ctx*32;
    auto v=kv+28*256*b.ctx+head*128*b.stride;
    auto dst=partials+p.y*8*pitch+p.x;
    float4 q[8];
    for (uint h=0;h<8;++h) q[h]=query[(p.y*8+h)*32+lane];
    bool prefix=start+256<=b.base;
    for (uint i=group;i<len;i+=8) {
        uint pos=prefix ? start+i : b.physical(t,start+i);
        float4 k=float4(keys[pos*32+lane]);
        for (uint z=0;z<2;++z) {
            auto u=q+4*z;
            float4 s=simd_sum(float4(dot(u[0],k),dot(u[1],k),dot(u[2],k),dot(u[3],k)));
            if (!lane) scores[z][i]=s*rsqrt(128.f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint z=0;z<2;++z) {
        float4 a=tid<len ? scores[z][tid] : float4(-INFINITY);
        float4 peak=simd_max(a);
        if (!lane) peaks[z][group]=peak;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        peak=peaks[z][0];
        for (uint i=1;i<8;++i) peak=max(peak,peaks[z][i]);
        a=exp(a-peak);
        scores[z][tid]=a;
        float4 mass=simd_sum(a);
        if (!lane) masses[z][group]=mass;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!tid) {
            mass=masses[z][0];
            for (uint i=1;i<8;++i) mass+=masses[z][i];
            for (uint h=0;h<4;++h) {
                dst[(4*z+h)*pitch].peak=peak[h];
                dst[(4*z+h)*pitch].mass=mass[h];
            }
        }
    }
    // Each lane owns eight positions across sixteen transposed channels.
    // Four channels at a time keep the partial sums in registers and
    // let the writer store full vectors. The lane and FMA order are fixed.
    #pragma unroll
    for (uint d=0;d<16;d+=4) {
        float4 sum[2][4]={};
        for (uint i=lane;i<len;i+=32) {
            uint pos=prefix ? start+i : b.physical(t,start+i);
            #pragma unroll
            for (uint c=0;c<4;++c) {
                float4 value=float4(v[(group*16+d+c)*b.stride+pos]);
                for (uint z=0;z<2;++z) sum[z][c]=fma(scores[z][i],value,sum[z][c]);
            }
        }
        for (uint z=0;z<2;++z) {
            for (uint c=0;c<4;++c) sum[z][c]=simd_sum(sum[z][c]);
            if (!lane) for (uint h=0;h<4;++h)
                dst[(4*z+h)*pitch].value[group*4+d/4]=float4(sum[z][0][h],sum[z][1][h],sum[z][2][h],sum[z][3][h]);
        }
    }
}

kernel void mini_flash_merge(device const MiniPartial *partials, device const float4 *gate,
                             device float4 *out, constant MiniPath &b,
                             uint row [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
    auto src=partials+row*((b.ctx+255)/256);
    uint count=(b.count(row/32)+255)/256;
    float peak=src[0].peak;
    for (uint i=1;i<count;++i) peak=max(peak,src[i].peak);
    float4 sum=0;
    float mass=0;
    for (uint i=0;i<count;++i) {
        float w=exp(src[i].peak-peak);
        mass=fma(w,src[i].mass,mass);
        sum=fma(float4(w),src[i].value[lane],sum);
    }
    uint j=row*32+lane;
    out[j]=(sum/mass)/(1.f+exp(-gate[j]));
}

#ifdef BATCH_MMA_PROBE
inline float4 batch_weight(device const uchar *w,uint n,uint k,uint stride) {
    uint j=k/32%8,r=n%8/2*2;
    auto block=w+(n/8*(stride/256)+k/256)*1152;
    auto header=(device const half2 *)block;
    uint off=128+j/2*256+k%32/8*64+r*8;
    auto pair=mini_gemv_q4k_x8(block,r,j,float2(header[r/2]),float2(header[r/2+4]),
        *(device const uint4 *)(block+off));
    auto stripe=pair.get(n%2);
    return (k%8 ? stripe.hi : stripe.lo)*stripe.d-stripe.m;
}
inline float batch_post(float v) { return v; }
#endif

// Relaxed verification only. A SIMD group multiplies eight packed
// output channels by up to eight tokens with FP32 accumulation.
template<uint Q>
kernel void mini_matrix(device const uchar *w, device const float *x, device float *y,
                        constant uint *shape, uint2 p [[thread_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    uint k=shape[0], n=shape[1], rows=shape[2]-8*p.y;
    uint r=lane/16*4+lane/2%4, c=lane/8%2*4+lane%2*2;
    uint col=p.x/32;
    x+=p.y*8*k;
    y+=p.y*8*n;
    uint l=min(c,rows-1)*k+r, h=min(c+1,rows-1)*k+r;
    auto acc=make_filled_simdgroup_matrix<float,8,8>(0.f);
    for (uint base=0;base<k;base+=256) {
        auto g=w+(col*(k/256)+base/256)*(Q==4 ? 1152 : 1680);
        auto header=(device const half *)g;
        float d=float(header[r]);
        #pragma unroll
        for (uint j=0;j<8;++j) {
            float scale=0,bias=0;
            if (Q==4) {
                auto sc=g+32+j*12+r%4;
                uchar a=sc[0],b=sc[4],z=sc[8];
                scale=d*float(r<4?a&63:(z&15)|((a&192)>>2));
                bias=float(header[r+8])*float(r<4?b&63:(z>>4)|((b&192)>>2));
            }
            #pragma unroll
            for (uint t=0;t<4;++t) {
                uint stripe=t*64+r*8+c;
                half2 weight;
                if (Q==4) {
                    auto bytes=*(device const uchar2 *)(g+128+j/2*256+stripe);
                    weight=half2(float2((bytes>>(j%2*4))&15)*scale-bias);
                } else {
                    auto lo=*(device const uchar2 *)(g+144+(j/4*8+j%2*4)*64+stripe);
                    auto hi=*(device const uchar2 *)(g+1168+j/4*256+stripe);
                    auto codes=((lo>>(j/2%2*4))&15)|(((hi>>(j%4*2))&3)<<4);
                    float s=d*float(((device const char *)g)[16+(2*j+t/2)*8+r]);
                    weight=half2((float2(codes)-32.f)*s);
                }
                uint offset=base+j*32+t*8;
                simdgroup_half8x8 left,right;
                left.thread_elements()[0]=weight.x;
                left.thread_elements()[1]=weight.y;
                right.thread_elements()[0]=half(x[offset+l]);
                right.thread_elements()[1]=half(x[offset+h]);
                simdgroup_multiply_accumulate(acc,left,right,acc);
            }
        }
    }
    if (c<rows) y[c*n+col*8+r]=acc.thread_elements()[0];
    if (c+1<rows) y[(c+1)*n+col*8+r]=acc.thread_elements()[1];
}
#define MATRIX_OP(Q) template [[host_name("mini_matrix" #Q)]] kernel void mini_matrix<Q>(device const uchar *,device const float *,device float *,constant uint *,uint2,uint);
MATRIX_OP(4)
MATRIX_OP(6)
#undef MATRIX_OP

// One thread publishes only the live prefix. After a stop, already encoded
// ticks use a safe embedding and write only to the uncommitted KV suffix.
kernel void mini_chain(device const uint *record, device uint *state,
                       constant uint *stops) {
    if (state[2]) return;
    uint id=record[0];
    if (record[5] || id>=130560 || record[6]!=130560) {
        state[2]=2;
        state[0]=0;
        return;
    }
    state[0]=id;
    state[3+state[1]]=id;
    state[1]++;
    for (uint i=0;i<stops[0];++i)
        if (id==stops[1+i]) state[2]=1;
}

// Follow only children whose proposed token equals the exact parent winner.
// Word 0 feeds mini_embed. Words 1..3 are its indirect grid. The host still
// owns the committed path and can discard this prediction at any boundary.
kernel void mini_accept(device const uint *records, constant uint *ids,
                        constant MiniPath &path, constant uint &rows, device uint *next) {
    uint node=0;
    for(uint i=1;i<rows;++i) {
        if((path.masks[i]^(1u<<i))==path.masks[node] && ids[i]==records[node*12])
            node=i;
    }
    uint id=records[node*12];
    next[0]=id<130560 ? id : 0;
    next[1]=64;
    next[2]=1;
    next[3]=1;
    next[4]=node;
}
