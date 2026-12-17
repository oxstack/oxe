// Four IQ4_NL blocks per n-gram row. The table exceeds 4 GiB.
kernel void step_embedding(device const uchar *table,device float *out,constant uint *ids,
                           uint row [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    constexpr char lut[]={-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
    auto block=table+ulong(ids[row])*72+lane/8*18;
    float scale=float(*(device const half *)block);
    for(uint j=0;j<2;++j) {
        uint k=lane%8*2+j;
        uchar code=block[2+k];
        out[row*128+lane/8*32+k]=scale*lut[code&15];
        out[row*128+lane/8*32+k+16]=scale*lut[code>>4];
    }
}

// The same SIMD reduction order at every width is essential for replay.
template<uint W, uint Q, uint Outputs=0, bool Wide=false>
kernel void step_mm(device const uchar *w,device const float4 *x,device float *y,
                    constant uint3 &dims,uint2 p [[thread_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]]) {
    // A SIMD group owns one tile. Wide Q6 dispatches put adjacent
    // token tiles for the same packed outputs in one threadgroup.
    p=uint2(p.y,p.x/32);
    if(Wide && Q==6 && p.y*W>=dims.z) return;
    uint first=p.y*W, width=dims.x/4;
    // Adjacent quantized outputs reuse each activation. Keep the lane's K
    // sequence and the half rounding of unpack4 identical at every width.
    constexpr uint N=Outputs ? Outputs : Q==8 ? (W<=4 ? 4 : 2) : Q==17 ? 1 :
                     W<=2 ? 8 : W<=4 ? (Q==6 ? 4 : 8) : W==8 ? 2 : 1;
    float sums[N][W]={};
    // One 256-code K block per SIMD group iteration. Two adjacent
    // float4s per lane share scale, minimum and high-bit addressing.
    constexpr uint V=Q==8 || Q==17 ? 1 : 2;
    // Predicate the partial Q8 tile instead of repeating its last activation.
    constexpr bool skipTail=Wide || W>8 || (Q==8 && W==8);
    for(uint j=lane*V;j<width;j+=32*V) {
        #pragma unroll
        for(uint h=0;h<V;++h) {
            float4 a[N];
            for(uint r=0;r<N;++r) a[r]=float4(unpack4(w,Q,p.x*N+r,(j+h)*4,dims.x));
            #pragma unroll
            for(uint t=0;t<W;++t) {
                if(skipTail && first+t>=dims.z) continue;
                uint col=skipTail ? first+t : min(first+t,dims.z-1);
                float4 v=x[col*width+j+h];
                for(uint r=0;r<N;++r) sums[r][t]+=dot(a[r],v);
            }
        }
    }
    #pragma unroll
    for(uint t=0;t<W;++t) {
        if(first+t>=dims.z) continue;
        for(uint r=0;r<N;++r) {
            float s=simd_sum(sums[r][t]);
            if(!lane) y[(first+t)*dims.y+p.x*N+r]=s;
        }
    }
}
#define MM(W,Q) template [[host_name("step_mm" #Q "_" #W)]] kernel void step_mm<W,Q>(device const uchar *,device const float4 *,device float *,constant uint3 &,uint2,uint);
#define WIDTHS(Q) MM(1,Q) MM(2,Q) MM(3,Q) MM(4,Q) MM(8,Q) MM(13,Q)
WIDTHS(8)
// Keep T4 on the branch-free pipeline.
template [[host_name("step_q8_wide")]] kernel void step_mm<4,8,0,true>(
    device const uchar *,device const float4 *,device float *,constant uint3 &,uint2,uint);
WIDTHS(17)
WIDTHS(6)
MM(1,5) MM(2,5) MM(3,5) MM(4,5)
template [[host_name("step_q6_wide")]] kernel void step_mm<4,6,0,true>(
    device const uchar *,device const float4 *,device float *,constant uint3 &,uint2,uint);
// The common split tree has six nodes. Two output channels keep all
// six accumulators per output resident in a single Q6_K pass.
template [[host_name("step_mm6_6")]] kernel void step_mm<6,6,2>(
    device const uchar *,device const float4 *,device float *,constant uint3 &,uint2,uint);
MM(25,6)
// The 8192 -> 256 hyperconnection and 2048 -> 512 K/V
// projections need more independent groups than a four-output tile gives.
#define SMALL(W) template [[host_name("step_small_" #W)]] kernel void step_mm<W,8,1>(device const uchar *,device const float4 *,device float *,constant uint3 &,uint2,uint);
SMALL(1) SMALL(2) SMALL(3) SMALL(4) SMALL(8) SMALL(13)
#undef SMALL
#undef WIDTHS
#undef MM

// Down and injection both consume the four normalized streams. Append
// four groups for injection and apply the pointwise functions at writeback.
template<uint W>
kernel void step_hc(device const uchar *down,device const uchar *inject,
                    device const float4 *x,device float *low,device float *inj,
                    constant uint &rows,uint2 p [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]],
                    uint group [[simdgroup_index_in_threadgroup]]) {
    // Two independent outputs share a threadgroup. Keep the reduction
    // within each SIMD group and preserve the lane order at every width.
    p.x=p.x*2+group;
    uint first=p.y*W;
    bool scale=p.x>=256;
    auto w=scale ? inject : down;
    float sum[W]={};
    // R4 stores four half scales and four interleaved rows per block.
    // Load one scale per lane for 32 blocks, then broadcast within
    // each eight-lane subgroup. Preserve the original per-lane dot order.
    w+=(p.x%256)/4*256*136;
    uint row=p.x%4;
    for(uint base=0;base<256;base+=32) {
        float d=float(((device const half *)(w+(base+lane)*136))[row]);
        #pragma unroll
        for(uint k=0;k<32;k+=4) {
            uint block=base+k+lane/8;
            float scale=simd_shuffle(d,k+lane/8);
            auto codes=*(device const char4 *)(w+block*136+8+lane%8/2*32+row*8+lane%2*4);
            half4 a=half(scale)*half4(codes);
            #pragma unroll
            for(uint t=0;t<W;++t)
                sum[t]+=dot(float4(a),x[min(first+t,rows-1)*2048+(base+k)*8+lane]);
        }
    }
    for(uint t=0;t<W;++t) if(first+t<rows) {
        float v=simd_sum(sum[t])*.25f;
        if(!lane) {
            if(scale) inj[(first+t)*4+p.x-256]=2.f*logistic(v);
            else low[(first+t)*256+p.x]=v*logistic(v);
        }
    }
}
#define HC(W) template [[host_name("step_hc_" #W)]] kernel void step_hc<W>(device const uchar *,device const uchar *,device const float4 *,device float *,device float *,constant uint &,uint2,uint,uint);
HC(1) HC(2) HC(3) HC(4) HC(6)
#undef HC

// Four SIMD groups project four adjacent features each, one group
// per stream. Keep all gates local until the four-way reduction.
template<uint W>
kernel void step_raise(device const uchar *w,device const float4 *low,
                       device const float *norm,device float *mixed,constant uint &rows,
                       uint2 p [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    uint first=p.y*W,lane=tid%32,r=tid/32;
    threadgroup float gates[4][W][4];
    float sums[4][W]={};
    // Eight blocks of four scales exactly fill one SIMD group.
    w+=(p.x+r*512)*8*136;
    float d=float(((device const half *)(w+lane/4*136))[lane%4]);
    for(uint j=lane;j<64;j+=32) {
        for(uint h=0;h<4;++h) {
            float scale=simd_shuffle(d,j/8*4+h);
            auto codes=*(device const char4 *)(w+j/8*136+8+j%8/2*32+h*8+j%2*4);
            half4 a=half(scale)*half4(codes);
            for(uint t=0;t<W;++t)
                sums[h][t]+=dot(float4(a),low[min(first+t,rows-1)*64+j]);
        }
    }
    for(uint t=0;t<W;++t) for(uint h=0;h<4;++h) {
        float gate=simd_sum(sums[h][t]);
        if(!lane) gates[r][t][h]=gate;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint t=tid/4;
    if(t<W && first+t<rows) {
        float v=0;
        uint col=p.x*4+tid%4;
        for(uint i=0;i<4;++i)
            v+=norm[(first+t)*8192+i*2048+col]*logistic(gates[i][t][tid%4]);
        mixed[(first+t)*2048+col]=v*.25f;
    }
}
#define RAISE(W) template [[host_name("step_raise_" #W)]] kernel void step_raise<W>(device const uchar *,device const float4 *,device const float *,device float *,constant uint &,uint2,uint);
RAISE(1) RAISE(2) RAISE(3) RAISE(4) RAISE(6)
#undef RAISE

// One SIMD group per shared channel. Both projections consume the same
// FP32 input, and only the activated product goes to device memory.
template<uint W>
kernel void step_shared(device const uchar *gate,device const uchar *up,
                        device const float4 *x,device float *out,constant uint &rows,
                        uint2 p [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    p=p.yx;
    uint first=p.y*W;
    float g[W]={},u[W]={};
    // Two independent packed loads per iteration at four rows. Keep
    // the FP32 dot sequence identical on partial and complete tiles.
    constexpr uint U=W<=2 ? 8 : W==4 ? 2 : 1;
    for(uint base=lane;base<512;base+=32*U) {
        #pragma unroll
        for(uint h=0;h<U;++h) {
            uint j=base+h*32;
            float4 a=float4(unpack4(gate,8,p.x,j*4,2048));
            float4 b=float4(unpack4(up,8,p.x,j*4,2048));
            #pragma unroll
            for(uint t=0;t<W;++t) {
                float4 v=x[min(first+t,rows-1)*512+j];
                g[t]+=dot(a,v);
                u[t]+=dot(b,v);
            }
        }
    }
    for(uint t=0;t<W;++t) if(first+t<rows) {
        float v=simd_sum(g[t]),z=simd_sum(u[t]);
        if(!lane) out[(first+t)*512+p.x]=v*logistic(v)*z;
    }
}
#define SHARED(W) template [[host_name("step_shared_" #W)]] kernel void step_shared<W>(device const uchar *,device const uchar *,device const float4 *,device float *,constant uint &,uint2,uint);
SHARED(1) SHARED(2) SHARED(3) SHARED(4) SHARED(6) SHARED(8) SHARED(13)
#undef SHARED

kernel void step_post_norm(device float4 *res, device const float4 *out,
                           device const float *inject, device const float4 *gamma,
                           device float4 *norm, uint row [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    float ss=0;
    float4 cached[16];
    for(uint j=lane;j<512;j+=32) {
        float4 v=res[row*512+j]+out[row/4*512+j]*inject[row];
        res[row*512+j]=cached[j/32]=v;
        ss+=dot(v,v);
    }
    float s=rsqrt(simd_sum(ss)/2048.f+1.e-6f);
    for(uint j=lane;j<512;j+=32) norm[row*512+j]=cached[j/32]*s*gamma[row%4*512+j];
}

// One compact descriptor per active expert. Lanes for each expert are
// contiguous. A token visits an expert at most once, hence <=25 entries.
struct StepTile { uint offset, count, route[25]; };
// Up to four tokens fit all routes in one SIMD group. Each token's
// SIMD group selects eight experts. Group zero then compacts the first
// occurrences and writes the complete tile for each distinct expert.
kernel void step_route(device const float *scores,device Pick *picks,
                       device StepTile *tiles,constant uint *map,constant uint &routes,device uint *grid,constant uint2 &widths,
                       uint row [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint ids[32];
    Pick best8[8];
    expert_top8(scores,row,lane,best8);
    if(!lane) for(uint i=0;i<8;++i) {
        uint r=row*8+i;
        ids[r]=best8[i].expert;
        best8[i].rank=r;
        picks[r]=best8[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(row) return;
    uint expert=ids[min(lane,routes-1)];
    uint first=lane<routes;
    for(uint i=0;i<routes;++i) if(i<lane && ids[i]==expert) first=0;
    uint slot=simd_prefix_exclusive_sum(first);
    uint count=simd_sum(first);
    if(!lane) {
        grid[0]=widths.x; grid[3]=widths.y;
        grid[1]=grid[4]=count;
        grid[2]=grid[5]=1;
    }
    if(first) {
        uint n=0;
        for(uint i=lane;i<routes;++i) if(ids[i]==expert) tiles[slot].route[n++]=i;
        tiles[slot].offset=map[expert];
        tiles[slot].count=n;
    }
}
kernel void step_tiles(device Pick *picks,device const uint *counts,
                       device StepTile *tiles,constant uint *map,constant uint &routes,device uint *grid,constant uint2 &widths,
                       uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint start[256];
    threadgroup uint sizes[8];
    uint live=counts[tid]!=0;
    uint size=simd_sum(live);
    if(tid%32==0) sizes[tid/32]=size;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n=simd_prefix_exclusive_sum(live);
    for(uint i=0;i<tid/32;++i) n+=sizes[i];
    start[tid]=n;
    // MTLDispatchThreadgroupsIndirectArguments is three tightly packed
    // uints. The last prefix plus its own flag counts all live experts.
    if(tid==255) {
        grid[0]=widths.x; grid[3]=widths.y;
        grid[1]=grid[4]=n+(counts[tid]!=0);
        grid[2]=grid[5]=1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(counts[tid]) {
        tiles[n].offset=map[tid];
        tiles[n].count=counts[tid];
    }
    if(tid<routes) {
        Pick p=picks[tid];
        tiles[start[p.expert]].route[p.rank]=tid;
        picks[tid].rank=tid;
    }
}

// One aligned load covers eight K values in both R4 rows. Each 2048-wide
// gate/up row has eight 256-value blocks. Keep unpack4's final half rounding.
inline void step_r4_pair(device const uchar *w,uint n,uint k,thread half4 (&v)[2][2]) {
    constexpr char lut[]={-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
    w+=(n/4*8+k/256)*560;
    uint sub=k%256/32;
    uint2 bits=*(device const uint2 *)(w+48+sub*64+k%32/8*16+n%2*8);
    for(uint r=0;r<2;++r) {
        uint i=n%2+r*2;
        float d=((device const float *)w)[i]*char(w[16+sub*4+i]);
        for(uint h=0;h<2;++h) {
            uchar4 c=as_type<uchar4>((bits[h]>>(r*4))&0x0f0f0f0fu);
            v[r][h]=half4(d*float4(lut[c.x],lut[c.y],lut[c.z],lut[c.w]));
        }
    }
}

// Adjacent float4 dots share the scale, minimum and packed K stripe.
// In Q5_K the matching high bits come from the first four stripes.
template<typename T> inline T step_load(device const uchar *p) { return *(device const T *)p; }
template<typename T> inline T step_load(threadgroup const uchar *p) { return *(threadgroup const T *)p; }

template<uint Q,typename Codes,typename Ptr>
inline Codes step_codes(Ptr stripe,uint j) {
    Codes lo=step_load<Codes>(stripe+(Q==5 ? 256 : 0)+j/8*256);
    Codes code=(lo>>(j/4%2*4))&0x0f0f0f0fu;
    if(Q==5) code|=((step_load<Codes>(stripe)>>(j/4))&0x01010101u)<<4;
    return code;
}

template<typename Ptr>
inline void step_unpack(Ptr w,uint r,uint j,uint2 code,thread half4 *v) {
    auto a=w+32+j/4*12+r%4;
    uint sc=r<4 ? a[0]&63 : (a[8]&15) | ((a[0]>>6)<<4);
    uint bias=r<4 ? a[4]&63 : (a[8]>>4) | ((a[4]>>6)<<4);
    float d=float(step_load<half>(w+2*r))*sc;
    float m=float(step_load<half>(w+2*r+16))*bias;
    for(uint h=0;h<2;++h) v[h]=half4(d*float4(as_type<uchar4>(code[h]))-m);
}

template<uint Q>
inline void step_stripe(device const uchar *w,uint n,uint k,uint width,thread half4 *v) {
    uint r=n%8,j=k%256/8;
    w+=(n/8*(width/256)+k/256)*(Q==4 ? 1152 : 1408);
    step_unpack(w,r,j,step_codes<Q,uint2>(w+128+j%4*64+r*8,j),v);
}

// Every pair starts on an even channel in an eight-channel block.
// A single aligned uint4 loads both adjacent eight-code stripes.
template<uint Q>
inline void step_pair(device const uchar *w,uint n,uint k,uint width,thread half4 v[2][2]) {
    uint r=n%8,j=k%256/8;
    w+=(n/8*(width/256)+k/256)*(Q==4 ? 1152 : 1408);
    uint4 code=step_codes<Q,uint4>(w+128+j%4*64+r*8,j);
    step_unpack(w,r,j,code.xy,v[0]);
    step_unpack(w,r+1,j,code.zw,v[1]);
}

// Specialize common route counts so the K loop has no per-token
// condition. A partial final tile repeats the last valid input only.
template<uint Q,uint W,bool down>
inline void step_routes(device const uchar *w,device const float4 *x,device float *out,
                        device const uint *ids,uint n,uint bytes,uint row,uint lane) {
    constexpr uint width=down ? 512 : 2048;
    // R4 stores channel pairs (0,2) and (1,3) in the same bytes.
    constexpr uint delta=Q==23 ? 2 : 1;
    if(Q==23) row=row/4*4+row%4/2;
    // At eight routes the gate/up kernel already holds 32 accumulators.
    // Decode four values at a time there to limit register pressure.
    constexpr bool low=Q==2 || Q==3 || Q==42;
    constexpr bool paired=!low && (down || W<=4);
    uint routes[W];
    float2 g[W]={},u[W]={};
    for(uint t=0;t<W;++t) routes[t]=ids[min(t,n-1)];
    for(uint j=lane*2;j<width/4;j+=64) {
        half4 va[2][2],vb[2][2];
        if(paired && Q==23) {
            step_r4_pair(w,row,j*4,va);
            step_r4_pair(w+bytes,row,j*4,vb);
        } else if(paired && W<=2) {
            step_pair<Q>(w,row,j*4,width,va);
            if(!down) step_pair<Q>(w+bytes,row,j*4,width,vb);
        } else if(paired) for(uint r=0;r<2;++r) {
            step_stripe<Q>(w,row+r,j*4,width,va[r]);
            if(!down) step_stripe<Q>(w+bytes,row+r,j*4,width,vb[r]);
        }
        #pragma unroll
        for(uint h=0;h<2;++h) {
            float4 a[2],b[2];
            for(uint r=0;r<2;++r) {
                if(low) {
                    a[r]=low_bit_weights(w,Q,row+r,(j+h)*4,width);
                    if(!down) b[r]=low_bit_weights(w+bytes,Q,row+r,(j+h)*4,width);
                    continue;
                }
                if(!paired) {
                    a[r]=float4(unpack4(w,Q,row+r*delta,(j+h)*4,width));
                    b[r]=float4(unpack4(w+bytes,Q,row+r*delta,(j+h)*4,width));
                    continue;
                }
                a[r]=float4(va[r][h]);
                if(!down) b[r]=float4(vb[r][h]);
            }
            #pragma unroll
            for(uint t=0;t<W;++t) {
                uint route=routes[t];
                float4 v=x[(down ? route : route/8)*(width/4)+j+h];
                g[t]+=float2(dot(float4(a[0]),v),dot(float4(a[1]),v));
                if(!down) u[t]+=float2(dot(float4(b[0]),v),dot(float4(b[1]),v));
            }
        }
    }
    for(uint t=0;t<W;++t) if(t<n) {
        float2 v=simd_sum(g[t]);
        if(!down) {
            float2 z=simd_sum(u[t]);
            for(uint r=0;r<2;++r) v[r]=v[r]*logistic(v[r])*z[r];
        }
        if(!lane) {
            auto dst=out+routes[t]*(down ? 2048 : 512)+row;
            dst[0]=v.x;
            dst[delta]=v.y;
        }
    }
}

template<uint Q,uint Tile=8,bool down=(Q==5)>
kernel void step_expert(device const uchar *arena, device const float4 *x,device float *out,
                        device const StepTile *tiles,constant uint &bytes,
                        uint2 p [[thread_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    // One SIMD group per channel pair, independent of dispatch width.
    p.x/=32;
    auto tile=tiles+p.y;
    uint count=tile->count;
    if(!count) return;
    auto w=arena+tile->offset+(down ? 2*bytes : 0);
    for(uint first=0;first<count;first+=Tile) {
        uint n=min(Tile,count-first);
        auto ids=tile->route+first;
        if(n==1) step_routes<Q,1,down>(w,x,out,ids,n,bytes,2*p.x,lane);
        else if(n==2) step_routes<Q,2,down>(w,x,out,ids,n,bytes,2*p.x,lane);
        else if(Tile==4 || n<=4) step_routes<Q,4,down>(w,x,out,ids,n,bytes,2*p.x,lane);
        else step_routes<Q,8,down>(w,x,out,ids,n,bytes,2*p.x,lane);
    }
}
#define EXPERT(Q) template [[host_name("step_expert" #Q)]] kernel void step_expert<Q>(device const uchar *,device const float4 *,device float *,device const StepTile *,constant uint &,uint2,uint);
EXPERT(2)
EXPERT(3)
EXPERT(42)
EXPERT(4)
EXPERT(23)
EXPERT(5)
#undef EXPERT
#define PROJECT(Q,D,NAME) template [[host_name(NAME)]] kernel void step_expert<Q,8,D>(device const uchar *,device const float4 *,device float *,device const StepTile *,constant uint &,uint2,uint);
PROJECT(5,false,"step_gate5")
PROJECT(2,true,"step_down2")
PROJECT(3,true,"step_down3")
PROJECT(4,true,"step_down4")
PROJECT(42,true,"step_down42")
#undef PROJECT
// An expert appears at most once per token. Keep the eight-route
// accumulator path out of the common one-to-four-row down projection.
template [[host_name("step_down_small")]] kernel void step_expert<5,4>(
    device const uchar *,device const float4 *,device float *,device const StepTile *,constant uint &,uint2,uint);

// Stage exactly one R8 block per projection. All four SIMD groups visit
// the same route tiles and K blocks, including the partial final tile.
template<uint Q,uint W>
inline void staged_routes(device const uchar *w,device const float4 *x,device float *out,
                          device const uint *ids,uint n,uint bytes,uint base,uint tid,
                          threadgroup uint4 *packed) {
    constexpr bool down=Q==5;
    constexpr uint blocks=down ? 2 : 8, vectors=down ? 88 : 72;
    uint pair=tid/32*2,lane=tid%32;
    float2 g[W]={},u[W]={};
    uint routes[W];
    for(uint t=0;t<W;++t) routes[t]=ids[min(t,n-1)];
    for(uint k=0;k<blocks;++k) {
        auto src=w+(base*blocks+k)*vectors*16;
        for(uint i=tid;i<vectors*(down ? 1 : 2);i+=128)
            packed[i]=((device const uint4 *)(src+(i/vectors)*bytes))[i%vectors];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        half4 a[2][2],b[2][2];
        for(uint m=0;m<(down ? 1u : 2u);++m) {
            auto block=(threadgroup const uchar *)(packed+m*vectors);
            uint4 codes=step_codes<Q,uint4>(block+128+lane%4*64+pair*8,lane);
            if(!m) {
                step_unpack(block,pair,lane,codes.xy,a[0]);
                step_unpack(block,pair+1,lane,codes.zw,a[1]);
            } else {
                step_unpack(block,pair,lane,codes.xy,b[0]);
                step_unpack(block,pair+1,lane,codes.zw,b[1]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint h=0;h<2;++h) for(uint t=0;t<W;++t) {
            uint r=down ? routes[t] : routes[t]/8;
            float4 v=x[(r*blocks+k)*64+lane*2+h];
            g[t]+=float2(dot(float4(a[0][h]),v),dot(float4(a[1][h]),v));
            if(!down) u[t]+=float2(dot(float4(b[0][h]),v),dot(float4(b[1][h]),v));
        }
    }
    for(uint t=0;t<n;++t) {
        float2 v=simd_sum(g[t]);
        if(!down) {
            float2 z=simd_sum(u[t]);
            for(uint i=0;i<2;++i) v[i]=v[i]*logistic(v[i])*z[i];
        }
        if(!lane) ((device float2 *)out)[routes[t]*(down ? 1024 : 256)+base*4+pair/2]=v;
    }
}

template<uint Q>
kernel void step_staged(device const uchar *arena,device const float4 *x,device float *out,
                        device const StepTile *tiles,constant uint &bytes,
                        uint2 p [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint4 packed[Q==5 ? 88 : 144];
    auto tile=tiles+p.y;
    auto w=arena+tile->offset+(Q==5 ? 2*bytes : 0);
    for(uint first=0;first<tile->count;first+=8) {
        uint n=min(8u,tile->count-first);
        auto ids=tile->route+first;
        if(n==1) staged_routes<Q,1>(w,x,out,ids,n,bytes,p.x,tid,packed);
        else if(n==2) staged_routes<Q,2>(w,x,out,ids,n,bytes,p.x,tid,packed);
        else if(n<=4) staged_routes<Q,4>(w,x,out,ids,n,bytes,p.x,tid,packed);
        else staged_routes<Q,8>(w,x,out,ids,n,bytes,p.x,tid,packed);
    }
}
#define STAGED(Q) template [[host_name("step_staged" #Q)]] kernel void step_staged<Q>(device const uchar *,device const float4 *,device float *,device const StepTile *,constant uint &,uint2,uint);
STAGED(4)
STAGED(5)
#undef STAGED

template<uint W>
inline void ExpertFrontLanes(device const uchar *w,device const float4 *x,device const uint *ids,
                             uint n,uint row,uint lane,threadgroup float4 *dst) {
    float4 sum[W]={};
    for(uint j=lane*2;j<512;j+=64) {
        for(uint pair=0;pair<4;pair+=2) {
            half4 a[2][2];
            step_pair<4>(w,row+pair,j*4,2048,a);
            for(uint h=0;h<2;++h) for(uint t=0;t<W;++t) {
                float4 v=x[ids[min(t,n-1)]/8*512+j+h];
                for(uint r=0;r<2;++r) sum[t][pair+r]+=dot(float4(a[r][h]),v);
            }
        }
    }
    for(uint t=0;t<n;++t) {
        float4 v=simd_sum(sum[t]);
        if(!lane) dst[t]=v;
    }
}

kernel void step_split4(device const uchar *arena,device const float4 *x,device float *out,
                        device const StepTile *tiles,constant uint &bytes,
                        uint2 p [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float4 parts[2][25];
    auto tile=tiles+p.y;
    auto w=arena+tile->offset+tid/32*bytes;
    for(uint first=0;first<tile->count;first+=8) {
        uint n=min(8u,tile->count-first);
        auto ids=tile->route+first;
        auto dst=parts[tid/32]+first;
        if(n==1) ExpertFrontLanes<1>(w,x,ids,n,p.x*4,tid%32,dst);
        else if(n==2) ExpertFrontLanes<2>(w,x,ids,n,p.x*4,tid%32,dst);
        else if(n<=4) ExpertFrontLanes<4>(w,x,ids,n,p.x*4,tid%32,dst);
        else ExpertFrontLanes<8>(w,x,ids,n,p.x*4,tid%32,dst);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint t=tid/4;t<tile->count;t+=16) {
        float g=parts[0][t][tid%4];
        out[tile->route[t]*512+p.x*4+tid%4]=g*logistic(g)*parts[1][t][tid%4];
    }
}

// Histories are token-major in the record banks, channel-major in ggml.
kernel void step_history(device const float *prev,device float *next,constant uint &accepted,
                         uint i [[thread_position_in_grid]]) {
    next[i]=prev[accepted*8192+i];
}
template<bool BF>
kernel void step_ple_apply(device const float *x,device const ushort4 *w,device const float *gated,
                     device float *res,device const StepPath *paths,uint i [[thread_position_in_grid]]) {
    float s=0;
    for(uint j=0;j<4;++j) s+=x[paths[i/8192].tap(9,9-j*3)*8192+i%8192]*ple_coefficient<BF>(w[i%8192][j]);
    res[i]+=gated[i]+s*logistic(s);
}
template [[host_name("step_ple")]] kernel void step_ple_apply<false>(device const float *,device const ushort4 *,device const float *,device float *,device const StepPath *,uint);
template [[host_name("step_ple_bf16")]] kernel void step_ple_apply<true>(device const float *,device const ushort4 *,device const float *,device float *,device const StepPath *,uint);
kernel void step_tail(device const half *prev,device half *tail,device const float *raw,
                      constant uint2 &span,uint i [[thread_position_in_grid]]) {
    uint t=i/128;
    tail[i]=t<32 ? prev[span.x*128+i] : half(raw[i-32*128]);
}
// Only nodes ending a complete group of four are read by QSA or commit.
kernel void step_tree_pool(device const half *tail,device float *avg,device const StepPath *paths,
                           uint i [[thread_position_in_grid]]) {
    float s=0;
    for(uint j=0;j<4;++j) s+=float(tail[paths[i/128].tap(32,3-j)*128+i%128]);
    avg[i]=s*.25f;
}
kernel void step_pool(device const half *tail,device float *avg,constant uint &offset,
                      uint i [[thread_position_in_grid]]) {
    float s=0;
    for(uint j=0;j<4;++j) s+=float(tail[(32-offset+4*(i/128)+j)*128+i%128]);
    avg[i]=s*.25f;
}
// Spread each vocabulary row over 256 SIMD groups. Both levels choose
// the lowest token ID on ties, including ties between separate stripes.
kernel void step_max_stripe(device const float *x,device uint *partial,constant uint &width,
                            uint2 p [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    x+=p.y*width;
    float v=-INFINITY;
    uint id=UINT_MAX;
    for(uint i=p.x*32+lane;i<width;i+=256*32) if(x[i]>v) { v=x[i]; id=i; }
    float high=simd_max(v);
    uint winner=simd_min(v==high ? id : UINT_MAX);
    if(!lane) partial[p.y*256+p.x]=winner;
}

kernel void step_argmax(device const float *x,device uint *ids,device const uint *tokens,
                        device float *watched,constant uint2 &dims,device const uint *partial,
                        uint t [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float best[8];
    threadgroup uint index[8];
    x+=t*dims.x;
    uint id=partial[t*256+tid];
    float v=id==UINT_MAX ? -INFINITY : x[id];
    float high=simd_max(v);
    uint winner=simd_min(v==high ? id : UINT_MAX);
    if(tid%32==0) { best[tid/32]=high; index[tid/32]=winner; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!tid) {
        for(uint i=0;i<8;++i)
            if(best[i]>v || (best[i]==v && index[i]<id)) { v=best[i]; id=index[i]; }
        ids[t]=id;
        watched[t]=t+1<dims.y ? x[tokens[t+1]] : -INFINITY;
    }
}
kernel void step_reset(device uint *counts,uint i [[thread_position_in_grid]]) { counts[i]=0; }
kernel void step_indices(device const float4 *q,device const half4 *k,device uint *mask,
                        device uint *storage,device const StepPath *paths,device const half4 *pools,
                        constant uint2 &indexing,uint t [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    auto path=paths+t;
    uint base=indexing.x, end=base+path->depth+1;
    uint n=end/4, ntail=end%4;
    mask+=2052*t;
    if(!tid) mask[0]=4*min(n,512u)+ntail;
    mask++;
    if(n<=512) {
        for(uint i=tid;i<end;i+=256) mask[i]=path->physical(base,i);
        return;
    }
    device uint *scores=storage+t*16384;
    threadgroup uint totals[8], threshold;
    for(uint i=tid/32;i<n;i+=8) {
        float4 dots=0;
        uint lane=tid%32;
        float4 key=indexing.y && i>=base/4 ?
            float4(pools[path->node[4*i+3-base]*32+lane]) : float4(k[i*32+lane]);
        for(uint h=0;h<4;++h) dots[h]=dot(key,q[t*128+h*32+lane]);
        dots=max(simd_sum(dots),float4(0.f));
        if(!lane) scores[i]=as_type<uint>(dots.x+dots.y+dots.z+dots.w);
    }
    if(!tid) { threshold=0; }
    threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);
    for(int b=30;b>=0;--b) {
        uint test=threshold|(1u<<b), count=0;
        for(uint j=tid;j<n;j+=256) count+=scores[j]>=test;
        count=simd_sum(count);
        if(tid%32==0) totals[tid/32]=count;
        threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);
        if(!tid) {
            uint num=0;
            for(uint j=0;j<8;++j) num+=totals[j];
            if(num>=512) threshold=test;
        }
        threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);
    }
    uint above=0;
    for(uint j=tid;j<n;j+=256) above+=scores[j]>threshold;
    above=simd_sum(above);
    if(tid%32==0) totals[tid/32]=above;
    threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);
    if(!tid) {
        uint ties=512;
        for(uint j=0;j<8;++j) ties-=totals[j];
        uint count=0;
        for(uint i=0;i<n && count<512;++i) {
            if(scores[i]>threshold || (scores[i]==threshold && ties)) {
                if(scores[i]==threshold) --ties;
                scores[count++]=i;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);
    for(uint i=tid;i<2048;i+=256) mask[i]=path->physical(base,scores[i/4]*4+i%4);
    if(tid<ntail) mask[2048+tid]=path->physical(base,n*4+tid);
}


// At width one each of eight SIMD groups owns a different expert for
// the same output channel. Fold in ranked order, then inject all streams.
kernel void step_down_one(device const uchar *arena,device const float4 *x,
                          device const Pick *picks,constant uint *map,constant uint &bytes,
                          device const float *shared,device const float *scale,
                          device const float *inject,device float *res,
                          uint row [[threadgroup_position_in_grid]],
                          uint group [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float values[8];
    auto w=arena+map[picks[group].expert]+2*bytes;
    float s=0;
    for(uint j=lane*2;j<128;j+=64) {
        half4 v[2];
        step_stripe<5>(w,row,j*4,512,v);
        for(uint h=0;h<2;++h) s+=dot(float4(v[h]),x[group*128+j+h]);
    }
    s=simd_sum(s);
    if(!lane) values[group]=s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!group && lane<4) {
        float v=0;
        for(uint i=0;i<8;++i) v+=values[i]*picks[i].weight;
        v+=shared[row]*scale[0];
        res[lane*2048+row]+=v*inject[lane];
    }
}

// 16 query heads, two keys and two values. The gated half of each
// query stays in the projection buffer until the attention output.
kernel void step_qkv(device const float *query,device const float *key,device const float *value,
                     device const float *qn,device const float *kn,device float *q,
                     device QsaBlock *kc,device QsaBlock *vc,device const StepPath *paths,constant uint &base,
                     uint2 p [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    uint pos=base+paths[p.y].depth,head=p.x%2;
    uint block=((base+p.y)*2+head)*8;
    if(p.x>=18) {
        for(uint i=0;i<8;++i) qsa_append(value[(p.y*2+head)*256+i*32+lane],vc,block+i,lane);
        return;
    }
    bool isKey=p.x>=16;
    auto x=isKey ? key+(p.y*2+head)*256 : query+(p.y*16+p.x)*512;
    auto gamma=isKey ? kn : qn;
    float ss=0, a[8];
    for(uint i=0;i<8;++i) {
        a[i]=x[i*32+lane];
        ss+=a[i]*a[i];
    }
    float scale=rsqrt(simd_sum(ss)/256.f+1.e-6f);
    for(uint i=0;i<8;++i) a[i]=a[i]*scale*gamma[i*32+lane];
    float angle=float(pos)*pow(1.e7f,-float(lane)/32.f);
    float first=a[0];
    a[0]=first*cos(angle)-a[1]*sin(angle);
    a[1]=first*sin(angle)+a[1]*cos(angle);
    for(uint i=0;i<8;++i) {
        if(isKey) qsa_append(a[i],kc,block+i,lane);
        else q[(p.y*16+p.x)*256+i*32+lane]=a[i];
    }
}

// One token per threadgroup. Keep the SiLU bottleneck local and let each
// SIMD group finish all four streams for an adjacent quad of features.
kernel void step_hc_local(device const uchar *down,device const uchar *inject,
                          device const uchar *raise,device const float4 *norm,
                          device float4 *mixed,device float *inj,constant uint &hasInject,
                          uint token [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float4 low[64];
    uint lane=tid%32,sg=tid/32;
    norm+=token*2048;
    for(uint r=sg;r<256+4*hasInject;r+=8) {
        auto w=r<256 ? down : inject;
        float s=0;
        for(uint j=lane;j<2048;j+=32)
            s+=dot(float4(unpack4(w,8,r%256,j*4,8192)),norm[j]);
        float v=simd_sum(s)*.25f;
        if(!lane) {
            if(r<256) ((threadgroup float *)low)[r]=v*logistic(v);
            else inj[token*4+r-256]=2.f*logistic(v);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint col=sg;col<512;col+=8) {
        float4 result=0;
        for(uint stream=0;stream<4;++stream) {
            uint quad=stream*512+col;
            float4 sums=0;
            for(uint j=lane;j<64;j+=32) {
                float4 v=low[j];
                for(uint h=0;h<4;++h)
                    sums[h]+=dot(float4(unpack4(raise,8,quad*4+h,j*4,256)),v);
            }
            float4 gates=simd_sum(sums);
            if(!lane) for(uint h=0;h<4;++h) result[h]+=norm[quad][h]*logistic(gates[h]);
        }
        if(!lane) mixed[token*512+col]=result*.25f;
    }
}

// Eight routed pairs and two independent shared rows. Splitting shared K
// would change the SIMD reduction tree, so each group owns a complete row.
kernel void step_tail10(device const uchar *arena,device const float4 *x,
                        device const Pick *picks,constant uint *map,constant uint &bytes,
                        device const uchar *shared,device const float4 *up,
                        device const float *scale,device const float *inject,device float *res,
                        uint2 p [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float2 routed[8];
    threadgroup float common[2];
    uint sg=tid/32,lane=tid%32,row=p.x*2;
    picks+=p.y*8;
    if(sg<8) {
        auto w=arena+map[picks[sg].expert]+2*bytes;
        float2 sum=0;
        for(uint j=lane*2;j<128;j+=64) {
            half4 a[2][2];
            step_pair<5>(w,row,j*4,512,a);
            for(uint h=0;h<2;++h) {
                float4 v=x[picks[sg].rank*128+j+h];
                sum+=float2(dot(float4(a[0][h]),v),dot(float4(a[1][h]),v));
            }
        }
        sum=simd_sum(sum);
        if(!lane) routed[sg]=sum;
    } else {
        float s=0;
        for(uint j=lane;j<128;j+=32)
            s+=dot(float4(unpack4(shared,8,row+sg-8,j*4,512)),up[p.y*128+j]);
        s=simd_sum(s);
        if(!lane) common[sg-8]=s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid<8) {
        uint h=tid%2,stream=p.y*4+tid/2;
        float v=0;
        for(uint i=0;i<8;++i) v+=routed[i][h]*picks[i].weight;
        v+=common[h]*scale[p.y];
        res[stream*2048+row+h]+=v*inject[stream];
    }
}
