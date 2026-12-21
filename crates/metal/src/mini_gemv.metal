// The prompt router computes eight rows at a time. Give each expert
// its own SIMD group here, preserving the exact lane and reduction order.
kernel void narrow_router(device const float *x, device const float *w, device float *prob,
                          uint2 p [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    float sum=0;
    for (uint k=lane;k<2048;k+=32) sum=fma(x[p.y*2048+k],w[p.x*2048+k],sum);
    float s=simd_sum(sum);
    if (!lane) prob[p.y*160+p.x]=1.f/(1.f+exp(-s));
}

// One descriptor per eight occurrences of an expert. Each route keeps its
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
            uint n=(count+7)/8;
            uint index=base+simd_prefix_exclusive_sum(n);
            starts[e]=index*8;
            for (uint j=0;j<n;++j) panels[index+j]=e|(min(8u,count-j*8)<<8);
            base+=simd_sum(n);
        }
        if (!tid) starts[160]=base;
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

// Four outputs per SIMD group. Eight lanes per output split two adjacent
// K blocks into four stripes each with a width-independent reduction.
template<uint Q, uint W, bool Pair>
inline void narrow_dot(device const uchar *w, device const uchar *up,
                       device const float4 *x, device float *y,
                       const thread uint *slot, uint live, uint expert,
                       uint col, uint lane, uint K=Pair ? 2048 : 512, uint N=Pair ? 512 : 2048) {
    uint bytes=K*N/256*(Q==4 ? 144 : 210);
    w+=expert*bytes;
    if (Pair) up+=expert*bytes;
    float sum[W]={}, other[W]={};
    uint n=col*4+lane%4;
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

template<uint Q, bool Pair>
kernel void narrow(device const uchar *w, device const uchar *up,
                   device const float4 *x, device float *y, device const uint *starts,
                   device const uint *panels, device const uint *slots,
                   uint2 p [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    if (p.y>=starts[160]) return;
    uint desc=panels[p.y], live=desc>>8;
    uint slot[8];
    for (uint t=0;t<8;++t) slot[t]=slots[p.y*8+min(t,live-1)];
    #define TILE(W) narrow_dot<Q,W,Pair>(w,up,x,y,slot,live,desc&255,p.x,lane)
    if (live==1) TILE(1);
    else if (live==2) TILE(2);
    else if (live<=4) TILE(4);
    else TILE(8);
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
                   uint2 p [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint slot=p.y;
    narrow_dot<Q,1,Pair>(w,up,x,y,&slot,1,routes[slot].expert,p.x,lane);
}
#define DIRECT(NAME,Q,PAIR) template [[host_name(NAME)]] kernel void direct<Q,PAIR>(device const uchar *,device const uchar *,device const float4 *,device float *,device const Route *,uint2,uint);
DIRECT("direct_pair",4,true)
DIRECT("direct_down4",4,false)
DIRECT("direct_down6",6,false)
#undef DIRECT

// Contiguous token rows for shared/dense FFN, attention and output head.
// The second panel reuses the same K sequence as the first.
template<uint Q>
kernel void mini_linear(device const uchar *w, device const float4 *x, device float *y,
                        constant uint *shape, uint2 p [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    uint live=min(8u,shape[2]-8*p.y);
    uint slot[8];
    for (uint i=0;i<8;++i) slot[i]=8*p.y+min(i,live-1);
    #define LINEAR(W) narrow_dot<Q,W,false>(w,w,x,y,slot,live,0,p.x,lane,shape[0],shape[1])
    if (live==1) LINEAR(1);
    else if (live==2) LINEAR(2);
    else if (live<=4) LINEAR(4);
    else LINEAR(8);
    #undef LINEAR
}
#define LINEAR_OP(Q) template [[host_name("mini_linear" #Q)]] kernel void mini_linear<Q>(device const uchar *,device const float4 *,device float *,constant uint *,uint2,uint);
LINEAR_OP(4)
LINEAR_OP(6)
#undef LINEAR_OP
