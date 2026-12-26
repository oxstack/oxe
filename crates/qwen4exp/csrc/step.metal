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

// One SIMD threadgroup per output, including wide verification. Each lane
// owns eight consecutive codes per block. Reuse its two float4s across
// every live row in registers, with identical dot and reduction order.
template<uint Q,uint W>
kernel void step_dense(device const uchar *w,device const float4 *x,device float *y,
                       constant uint3 &dims,uint n [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    float sums[W]={};
    uint width=dims.x/4;
    for(uint j=lane*2;j<width;j+=64) {
        float4 a=dense_weights(w,Q,n,j*4,dims.x);
        float4 b=dense_weights(w,Q,n,j*4+4,dims.x);
        #pragma unroll
        for(uint t=0;t<W;++t) {
            if(W>4 && t>=dims.z) continue;
            sums[t]+=dot(a,x[t*width+j]);
            sums[t]+=dot(b,x[t*width+j+1]);
        }
    }
    #pragma unroll
    for(uint t=0;t<W;++t) {
        if(W>4 && t>=dims.z) continue;
        float sum=simd_sum(sums[t]);
        if(!lane) y[t*dims.y+n]=sum;
    }
}
#define DENSE_STEP(Q,W) template [[host_name("step_mm" #Q "_" #W)]] kernel void step_dense<Q,W>(device const uchar *,device const float4 *,device float *,constant uint3 &,uint,uint);
#define DENSE_WIDTHS(Q) DENSE_STEP(Q,1) DENSE_STEP(Q,2) DENSE_STEP(Q,3) DENSE_STEP(Q,4) DENSE_STEP(Q,8) DENSE_STEP(Q,16) DENSE_STEP(Q,25)
DENSE_WIDTHS(3)
DENSE_WIDTHS(4)
DENSE_WIDTHS(40)
#undef DENSE_WIDTHS
#undef DENSE_STEP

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
// Packed QSA. One output per SIMD group keeps the full row panel
// in registers, with the exact GEMV K sequence and no repeated tail loads.
#define QSA_MM(Q,W) template [[host_name("step_qsa" #Q "_" #W)]] kernel void step_mm<W,Q,1,true>(device const uchar *,device const float4 *,device float *,constant uint3 &,uint2,uint);
#define QSA_WIDTHS(Q) QSA_MM(Q,8) QSA_MM(Q,16) QSA_MM(Q,25)
QSA_WIDTHS(5)
QSA_WIDTHS(6)
QSA_WIDTHS(8)
QSA_WIDTHS(17)
#undef QSA_WIDTHS
#undef QSA_MM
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
    w+=(p.x%256)/4*256*136;
    uint row=p.x%4;
#if defined(QWEN_ROUTED)
    constexpr bool direct=true;
#elif defined(QWEN_STEP_TILES)
    constexpr bool direct=W==1;
#else
    constexpr bool direct=false;
#endif
    if(direct) {
        // Each eight-lane subgroup reads its common scale directly from
        // the same R4 block as the codes. Keep the 32-float4 lane stride.
#ifdef QWEN_STEP_TILES
        #pragma unroll 8
#endif
        for(uint j=lane;j<2048;j+=32) {
            auto block=w+j/8*136;
            half d=((device const half *)block)[row];
            auto codes=*(device const char4 *)(block+8+j%8/2*32+row*8+j%2*4);
            half4 a=d*half4(codes);
            #pragma unroll
            for(uint t=0;t<W;++t)
                sum[t]+=dot(float4(a),x[min(first+t,rows-1)*2048+j]);
        }
    } else {
        // R4 stores four half scales and four interleaved rows per block.
        // Load one scale per lane for 32 blocks, then broadcast within
        // each eight-lane subgroup. Preserve the original per-lane dot order.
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

// One SIMD group per expert on four-row verification. Reuse each
// FP32 router weight four times without changing the lane reduction.
kernel void step_scores4(device const float4 *x,device const float4 *w,device float *scores,
                         uint expert [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    float sums[4]={};
    for(uint j=lane;j<512;j+=32) {
        float4 b=w[expert*512+j];
        for(uint t=0;t<4;++t) sums[t]+=dot(x[t*512+j],b);
    }
    for(uint t=0;t<4;++t) {
        float score=simd_sum(sums[t]);
        if(!lane) scores[t*256+expert]=score;
    }
}

// One compact descriptor per active expert. Lanes for each expert are
// contiguous. A token visits an expert at most once, hence <=25 entries.
struct StepTile { uint offset, count, route[25]; };
// One SIMD group per token selects the experts in ranked order.
// One SIMD group per token. Publish the survivors of the relative
// cutoff before counting cross-token reuse for the singleton pass.
inline void step_prune(thread Pick *best,threadgroup uint *ids,constant float *policy,
                       uint routes,uint row,uint lane) {
    uint floorK=uint(policy[2]);
    if(!lane) {
        // Check exponent bits so Metal fast math cannot assume finite weights.
        for(uint i=0;i<8;++i)
            if((as_type<uint>(best[i].weight)&0x7f800000u)==0x7f800000u)
                best[i].weight=0;
        if(policy[3]>0) {
            uint k=min(uint(policy[3]),8u);
            float orig=0, kept=0;
            for(uint i=0;i<8;++i) {
                float w=best[i].weight;
                orig+=w*w;
                if(i<k) kept+=w*w;
                else best[i].weight=0;
            }
            float scale=kept>0 ? sqrt(orig/kept) : 0;
            if(!isfinite(scale)) scale=0;
            for(uint i=0;i<k;++i)
                if(best[i].weight!=0) best[i].weight*=scale;
            return;
        }
        uint n=8;
        while(n>(floorK ? floorK : 6u) && best[n-1].weight<policy[0]*best[0].weight)
            best[--n].weight=0;
        if(n<8) {
            float total=0;
            for(uint i=0;i<n;++i) total+=best[i].weight;
            total=max(total,6.103515625e-5f);
            for(uint i=0;i<n;++i) best[i].weight/=total;
        }
        for(uint i=0;i<8;++i) ids[row*8+i]=best[i].weight ? best[i].expert : UINT_MAX;
    }
    if(policy[1]<=0) return;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!lane) {
        uint active=0;
        for(uint i=0;i<8;++i) active+=uint(best[i].weight>0);
        uint before=active;
        for(uint i=8;i>1 && active>(floorK ? floorK : 3u);) {
            thread Pick &p=best[--i];
            if(p.weight==0 || p.weight>=policy[1]) continue;
            uint hits=0;
            for(uint j=0;j<routes;++j) hits+=uint(ids[j]==p.expert);
            if(hits==1) { p.weight=0; --active; }
        }
        if(active<before) {
            float total=0;
            for(uint i=0;i<8;++i) total+=best[i].weight;
            total=max(total,6.103515625e-5f);
            for(uint i=0;i<8;++i) best[i].weight/=total;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Wider decode batches retain the general tile builder. Exclude removed
// experts from the counts as well as the scatter so ranks stay dense.
kernel void step_choose_pruned(device const float *scores,device Pick *picks,device atomic_uint *counts,
                               constant float *policy,constant uint &routes,
                               uint row [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint ids[128];
    Pick best[8];
    expert_top8(scores,row,lane,best);
    step_prune(best,ids,policy,routes,row,lane);
    if(!lane) for(uint i=0;i<8;++i) {
        auto p=best[i];
        if(p.weight!=0) p.rank=atomic_fetch_add_explicit(counts+p.expert,1,memory_order_relaxed);
        picks[row*8+i]=p;
    }
}

kernel void step_route(device const float *scores,device Pick *picks,
                       device StepTile *tiles,constant uint *map,constant uint &routes,device uint *grid,
                       constant float *policy,uint row [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
#ifdef QWEN_MOE_TILES
    threadgroup uint ids[64];
#else
    threadgroup uint ids[32];
#endif
    Pick best8[8];
    expert_top8(scores,row,lane,best8);
    if(policy[0]>0 || policy[1]>0 || policy[3]>0) step_prune(best8,ids,policy,routes,row,lane);
    if(!lane) for(uint i=0;i<8;++i) {
        uint r=row*8+i;
        ids[r]=best8[i].weight ? best8[i].expert : UINT_MAX;
        best8[i].rank=r;
        picks[r]=best8[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef QWEN_MOE_TILES
    // Compare all 64 route IDs in parallel. Each of the first eight
    // lanes keeps the two masks for one of its token's experts.
    threadgroup uint sizes[8];
    uint lo=ids[min(lane,routes-1)],hi=ids[min(lane+32,routes-1)];
    uint2 hits=0;
    uint bit=1u<<lane;
    for(uint i=0;i<8;++i) {
        uint e=ids[row*8+i];
        uint2 mask=simd_sum(uint2(lane<routes && lo==e ? bit : 0,
                                  lane+32<routes && hi==e ? bit : 0));
        if(lane==i) hits=mask;
    }
    uint first=lane<8 && ids[row*8+lane]!=UINT_MAX && (hits.x ? ctz(hits.x) : 32+ctz(hits.y))==row*8+lane;
    uint slot=simd_prefix_exclusive_sum(first);
    uint count=simd_sum(first);
    if(!lane) sizes[row]=count;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=0;i<row;++i) slot+=sizes[i];
    if(!lane && (row+1)*8==routes) {
        uint groups=routes>=16 ? 4 : 1;
        grid[0]=256/groups; grid[3]=1024/groups;
        grid[1]=grid[4]=slot+count;
        grid[2]=grid[5]=1;
    }
    if(first) {
        uint n=0;
        for(uint h=0;h<2;++h) for(uint mask=hits[h];mask;mask&=mask-1)
            tiles[slot].route[n++]=32*h+ctz(mask);
        tiles[slot].offset=map[ids[row*8+lane]];
        tiles[slot].count=n;
    }
#else
    if(row) return;
    uint expert=ids[min(lane,routes-1)];
    uint first=lane<routes && expert!=UINT_MAX;
    for(uint i=0;i<routes;++i) if(i<lane && ids[i]==expert) first=0;
    uint slot=simd_prefix_exclusive_sum(first);
    uint count=simd_sum(first);
    if(!lane) {
        uint groups=routes>=16 ? 4 : 1;
        grid[0]=256/groups; grid[3]=1024/groups;
        grid[1]=grid[4]=count;
        grid[2]=grid[5]=1;
    }
    if(first) {
        uint n=0;
        for(uint i=lane;i<routes;++i) if(ids[i]==expert) tiles[slot].route[n++]=i;
        tiles[slot].offset=map[expert];
        tiles[slot].count=n;
    }
#endif
}
kernel void step_tiles(device Pick *picks,device const uint *counts,
                       device StepTile *tiles,constant uint *map,constant uint &routes,device uint *grid,
                       uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint start[256];
    threadgroup uint sizes[8];
    // Continuation prefill can have more than 25 hits on one
    // expert. Keep the existing StepTile layout and split its routes.
    uint live=(counts[tid]+24)/25;
    uint size=simd_sum(live);
    if(tid%32==0) sizes[tid/32]=size;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n=simd_prefix_exclusive_sum(live);
    for(uint i=0;i<tid/32;++i) n+=sizes[i];
    start[tid]=n;
    // MTLDispatchThreadgroupsIndirectArguments is three tightly packed
    // uints. The last prefix plus its own flag counts all live experts.
    if(tid==255) {
        // The general selector always launches 128 threads, including
        // short prefill windows. Only step_route varies the SIMD count.
        grid[0]=64; grid[3]=256;
        grid[1]=grid[4]=n+live;
        grid[2]=grid[5]=1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint j=0;j<live;++j) {
        tiles[n+j].offset=map[tid];
        tiles[n+j].count=min(25u,counts[tid]-25*j);
    }
    for(uint i=tid;i<routes;i+=256) {
        Pick p=picks[i];
        if(p.weight==0) continue;
        tiles[start[p.expert]+p.rank/25].route[p.rank%25]=i;
        picks[i].rank=i;
    }
}

// One aligned load covers eight K values in both R4 rows. Each 2048-wide
// gate/up row has eight 256-value blocks. Keep unpack4's final half rounding.
inline void step_r4_pair(device const uchar *w,uint n,uint k,thread half4 (&v)[2][2]) {
    // Each lane owns eight adjacent K values in a 256-value block.
    w+=(n/4*8+k/256)*560;
    uint sub=k%256/32;
    uint2 bits=*(device const uint2 *)(w+48+sub*64+k%32/8*16+n%2*8);
    for(uint r=0;r<2;++r) {
        uint i=n%2+r*2;
        float d=((device const float *)w)[i]*char(w[16+sub*4+i]);
        for(uint h=0;h<2;++h) {
            uchar4 c=as_type<uchar4>((bits[h]>>(r*4))&0x0f0f0f0fu);
            v[r][h]=half4(d*iq4_lookup(c));
        }
    }
}

// Adjacent float4 dots share the scale, minimum and packed K stripe.
// In Q5_K the matching high bits come from the first four stripes.
template<uint Q,typename Codes>
inline Codes step_codes(device const uchar *stripe,uint j) {
    Codes lo=*(device const Codes *)(stripe+(Q==5 ? 256 : 0)+j/8*256);
    Codes code=(lo>>(j/4%2*4))&0x0f0f0f0fu;
    if(Q==5) code|=((*(device const Codes *)stripe>>(j/4))&0x01010101u)<<4;
    return code;
}

inline void step_unpack(device const uchar *w,uint r,uint j,uint2 code,thread half4 *v) {
    auto a=w+32+j/4*12+r%4;
    uint sc=r<4 ? a[0]&63 : (a[8]&15) | ((a[0]>>6)<<4);
    uint bias=r<4 ? a[4]&63 : (a[8]>>4) | ((a[4]>>6)<<4);
    float d=float(((device const half *)w)[r])*sc;
    float m=float(((device const half *)w)[r+8])*bias;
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
    // Each stripe starts at an even channel. Fetch both channels'
    // scale and minimum together, sharing the packed high bits.
    auto a=w+32+j/4*12+r%4;
    uint2 sc=uint2(*(device const uchar2 *)a);
    uint2 bias=uint2(*(device const uchar2 *)(a+4));
    if(r<4) {
        sc&=63;
        bias&=63;
    } else {
        uint2 hi=uint2(*(device const uchar2 *)(a+8));
        sc=(hi&15)|((sc>>6)<<4);
        bias=(hi>>4)|((bias>>6)<<4);
    }
    auto scales=(device const half2 *)w;
    float2 d=float2(scales[r/2])*float2(sc);
    float2 m=float2(scales[4+r/2])*float2(bias);
    // At 2^10 the half spacing is one. All five code bits fit in the
    // significand and subtraction is exact. Widen before scale and bias.
    for(uint i=0;i<2;++i) for(uint h=0;h<2;++h) {
        ushort4 bits=ushort4(as_type<uchar4>(code[2*i+h]));
        float4 value=float4(as_type<half4>(bits|ushort(0x6400))-1024.h);
        v[i][h]=half4(d[i]*value-m[i]);
    }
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
    // Reuse both channels even at eight routes for Q4_K and IQ4_XS.
    // Keep the narrower Q5_K loads for the eight-route projection.
    constexpr bool low=Q==2 || Q==3 || Q==42;
    constexpr bool widePair=routedPairs() && (Q==4 || Q==23);
    constexpr bool paired=!low && (down || W<=4 || widePair);
    uint routes[W];
    float2 g[W]={},u[W]={};
    for(uint t=0;t<W;++t) routes[t]=ids[min(t,n-1)];
    for(uint j=lane*2;j<width/4;j+=64) {
        half4 va[2][2],vb[2][2];
        if(paired && Q==23) {
            step_r4_pair(w,row,j*4,va);
            step_r4_pair(w+bytes,row,j*4,vb);
        } else if(paired && (W<=4 || widePair)) {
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

// For short windows, use both channel pairs of a Q5_K half
// block. Reuse each activation across four output channels and retain
// the original two float4 dots per lane in each 256-value K block.
template<uint W>
inline void step_down_sums(device const uchar *w,device const float4 *x,uint row,uint lane,
                           thread const uint (&routes)[W],thread float2 (&sums)[W][2]) {
    for(uint j=lane*2;j<128;j+=64) {
        for(uint r=0;r<2;++r) {
            half4 v[2][2];
            step_pair<5>(w,row+2*r,j*4,512,v);
            for(uint h=0;h<2;++h) {
                float4 a=float4(v[0][h]),b=float4(v[1][h]);
                for(uint t=0;t<W;++t) {
                    float4 val=x[routes[t]*128+j+h];
                    sums[t][r]+=float2(dot(a,val),dot(b,val));
                }
            }
        }
    }
}

template<uint W>
inline void step_down_quad(device const uchar *w,device const float4 *x,device float *out,
                           device const StepTile *tile,uint row,uint lane) {
    float2 sums[W][2]={};
    uint routes[W];
    for(uint t=0;t<W;++t) routes[t]=tile->route[min(t,tile->count-1)];
    step_down_sums<W>(w,x,row,lane,routes,sums);
    for(uint t=0;t<W;++t) if(t<tile->count) for(uint r=0;r<2;++r) {
        float2 val=simd_sum(sums[t][r]);
        if(!lane) *(device float2 *)(out+routes[t]*2048+row+2*r)=val;
    }
}

kernel void step_down_small(device const uchar *arena,device const float4 *x,device float *out,
                            device const StepTile *tiles,constant uint &bytes,
                            uint2 p [[thread_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    auto tile=tiles+p.y;
    auto w=arena+tile->offset+2*bytes;
    uint row=p.x/32*4;
    if(!tile->count) return;
    if(tile->count==1) step_down_quad<1>(w,x,out,tile,row,lane);
    else if(tile->count==2) step_down_quad<2>(w,x,out,tile,row,lane);
    else if(tile->count<=4) step_down_quad<4>(w,x,out,tile,row,lane);
#ifdef QWEN_MOE_TILES
    else if(tile->count>6) step_down_quad<8>(w,x,out,tile,row,lane);
#endif
    else step_down_quad<6>(w,x,out,tile,row,lane);
}

#ifdef QWEN_MOE_TILES
// One SIMD group handles a complete quartet. IQ4_XS packs (0,2)
// and (1,3) together. Q4_K packs adjacent channel pairs.
template<uint Q,uint W>
inline void step_gate_quad(device const uchar *w,device const float4 *x,device float *out,
                           device const StepTile *tile,uint bytes,uint row,uint lane) {
    float2 gate[W][2]={},up[W][2]={};
    uint routes[W];
    for(uint t=0;t<W;++t) routes[t]=tile->route[min(t,tile->count-1)];
    constexpr uint stride=Q==23 ? 1 : 2;
    for(uint j=lane*2;j<512;j+=64) {
        float4 v[W][2];
        for(uint t=0;t<W;++t) for(uint h=0;h<2;++h)
            v[t][h]=x[(routes[t]/8)*512+j+h];
        for(uint r=0;r<2;++r) {
            half4 a[2][2],b[2][2];
            if(Q==23) {
                step_r4_pair(w,row+r,j*4,a);
                step_r4_pair(w+bytes,row+r,j*4,b);
            } else {
                step_pair<4>(w,row+2*r,j*4,2048,a);
                step_pair<4>(w+bytes,row+2*r,j*4,2048,b);
            }
            for(uint h=0;h<2;++h) for(uint t=0;t<W;++t) {
                float4 val=v[t][h];
                gate[t][r]+=float2(dot(float4(a[0][h]),val),dot(float4(a[1][h]),val));
                up[t][r]+=float2(dot(float4(b[0][h]),val),dot(float4(b[1][h]),val));
            }
        }
    }
    for(uint t=0;t<W;++t) if(t<tile->count) for(uint r=0;r<2;++r) {
        float2 g=simd_sum(gate[t][r]),u=simd_sum(up[t][r]);
        if(!lane) for(uint h=0;h<2;++h)
            out[routes[t]*512+row+r*stride+h*(3-stride)]=g[h]*logistic(g[h])*u[h];
    }
}

template<uint Q>
kernel void step_quad(device const uchar *arena,device const float4 *x,device float *out,
                      device const StepTile *tiles,constant uint &bytes,
                      uint2 p [[thread_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    auto tile=tiles+p.y;
    auto w=arena+tile->offset;
    uint row=p.x/32*4;
    if(tile->count==1) step_gate_quad<Q,1>(w,x,out,tile,bytes,row,lane);
    else step_gate_quad<Q,2>(w,x,out,tile,bytes,row,lane);
}
#define QUAD(Q) template [[host_name("step_quad" #Q)]] kernel void step_quad<Q>(device const uchar *,device const float4 *,device float *,device const StepTile *,constant uint &,uint2,uint);
QUAD(4)
QUAD(23)
#undef QUAD

// Three and four tokens benefit from a smaller live accumulator set.
// Omit the general eight-route loop and avoid padding three hits to four.
template<uint Q>
kernel void step_short(device const uchar *arena,device const float4 *x,device float *out,
                       device const StepTile *tiles,constant uint &bytes,
                       uint2 p [[thread_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    auto tile=tiles+p.y;
    auto w=arena+tile->offset;
    uint row=p.x/32*2, n=tile->count;
    if(n==1) step_routes<Q,1,false>(w,x,out,tile->route,n,bytes,row,lane);
    else if(n==2) step_routes<Q,2,false>(w,x,out,tile->route,n,bytes,row,lane);
    else if(n==3) step_routes<Q,3,false>(w,x,out,tile->route,n,bytes,row,lane);
    else step_routes<Q,4,false>(w,x,out,tile->route,n,bytes,row,lane);
}
#define SHORT(Q) template [[host_name("step_short" #Q)]] kernel void step_short<Q>(device const uchar *,device const float4 *,device float *,device const StepTile *,constant uint &,uint2,uint);
SHORT(4)
SHORT(23)
#undef SHORT
#endif

template<uint Q,bool down=(Q==5)>
kernel void step_expert(device const uchar *arena, device const float4 *x,device float *out,
                        device const StepTile *tiles,constant uint &bytes,
                        uint2 p [[thread_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    // One SIMD group per channel pair, independent of dispatch width.
    p.x/=32;
    auto tile=tiles+p.y;
    uint count=tile->count;
    if(!count) return;
    auto w=arena+tile->offset+(down ? 2*bytes : 0);
    constexpr uint Tile=8;
    for(uint first=0;first<count;first+=Tile) {
        uint n=min(Tile,count-first);
        auto ids=tile->route+first;
        if(n==1) step_routes<Q,1,down>(w,x,out,ids,n,bytes,2*p.x,lane);
        else if(n==2) step_routes<Q,2,down>(w,x,out,ids,n,bytes,2*p.x,lane);
        else if(n<=4) step_routes<Q,4,down>(w,x,out,ids,n,bytes,2*p.x,lane);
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
#define PROJECT(Q,D,NAME) template [[host_name(NAME)]] kernel void step_expert<Q,D>(device const uchar *,device const float4 *,device float *,device const StepTile *,constant uint &,uint2,uint);
PROJECT(5,false,"step_gate5")
PROJECT(2,true,"step_down2")
PROJECT(3,true,"step_down3")
PROJECT(4,true,"step_down4")
PROJECT(42,true,"step_down42")
#undef PROJECT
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
    auto logits=x;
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
        watched[t]=!dims.y && t ? logits[tokens[t]] : t+1<dims.y ? x[tokens[t+1]] : -INFINITY;
    }
}
kernel void step_reset(device uint *counts,uint i [[thread_position_in_grid]]) { counts[i]=0; }
// Eight SIMD groups cover 32 pools. Reuse each query across four keys
// while preserving the lane and head reduction order for each score.
kernel void step_pool_scores(device const float4 *q,device const half4 *k,device uint *storage,
                             device const StepPath *paths,device const half4 *pools,
                             constant uint2 &indexing,uint2 group [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    uint t=group.y, first=group.x*32+tid/32, lane=tid%32;
    auto path=paths+t;
    uint base=indexing.x, n=(base+path->depth+1)/4;
    if(n<=512 || first>=n) return;
    float4 query[4];
    for(uint h=0;h<4;++h) query[h]=q[t*128+h*32+lane];
    for(uint i=first;i<min(n,first+32u);i+=8) {
        float4 key=indexing.y && i>=base/4 ?
            float4(pools[path->node[4*i+3-base]*32+lane]) : float4(k[i*32+lane]);
        float4 dots;
        for(uint h=0;h<4;++h) dots[h]=dot(key,query[h]);
        dots=max(simd_sum(dots),float4(0.f));
        if(!lane) storage[t*16384+i]=as_type<uint>(dots.x+dots.y+dots.z+dots.w);
    }
}

kernel void step_indices(device uint *mask,device const uint *storage,device const StepPath *paths,
                         constant uint &base,uint t [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
    auto path=paths+t;
    uint end=base+path->depth+1;
    uint n=end/4, ntail=end%4;
    mask+=2052*t;
    if(!tid) mask[0]=4*min(n,512u)+ntail;
    mask++;
    if(n<=512) {
        for(uint i=tid;i<end;i+=256) mask[i]=path->physical(base,i);
        return;
    }
    device const uint *scores=storage+t*16384;
    threadgroup uint2 counts[8];
    // Narrow the boundary bucket five bits at a time. Each SIMD group
    // owns one histogram. All groups derive the same next bucket, so
    // there is no serial threshold update or device fence per round.
    threadgroup atomic_uint bins[256];
    threadgroup uint boundary[32];
    uint prefix=0, fixedBits=0, remaining=512, lane=tid%32;
    for(int shift=27;;shift=max(0,shift-5)) {
        atomic_store_explicit(bins+tid,0u,memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint j=tid;j<n;j+=256) {
            uint value=scores[j];
            if((value&fixedBits)==prefix)
                atomic_fetch_add_explicit(bins+(tid/32)*32+((value>>shift)&31),1u,memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint count=0;
        for(uint g=0;g<8;++g)
            count+=atomic_load_explicit(bins+g*32+31-lane,memory_order_relaxed);
        uint above=simd_prefix_exclusive_sum(count);
        bool owner=above<remaining && remaining<=above+count;
        prefix|=simd_sum(owner ? (31-lane)<<shift : 0u);
        fixedBits=UINT_MAX<<shift;
        remaining-=simd_sum(owner ? above : 0u);
        uint size=simd_sum(owner ? count : 0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!shift) break;
        if(size<=32) {
            // The ordered walk below breaks ties by original pool index.
            if(!tid) atomic_store_explicit(bins,0u,memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for(uint j=tid;j<n;j+=256) {
                uint value=scores[j];
                if((value&fixedBits)==prefix)
                    boundary[atomic_fetch_add_explicit(bins,1u,memory_order_relaxed)]=value;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint v=lane<size ? boundary[lane] : 0;
            for(uint width=2;width<=32;width*=2)
                for(uint d=width/2;d;d/=2) {
                    uint peer=simd_shuffle_xor(v,d);
                    v=((lane&width)!=0)==((lane&d)!=0) ? max(v,peer) : min(v,peer);
                }
            prefix=simd_sum(lane+1==remaining ? v : 0u);
            break;
        }
    }
    // Partition pools in index order. Each SIMD group counts its own
    // winners and threshold ties before assigning global output offsets.
    uint group=tid/32, span=(n+7)/8;
    uint begin=group*span, stop=min(begin+span,n);
    uint2 local=0;
    for(uint j=begin+lane;j<stop;j+=32) {
        uint score=scores[j];
        local+=uint2(score>prefix,score==prefix);
    }
    local=simd_sum(local);
    if(!lane) counts[group]=local;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint2 before=0;
    uint ties=512;
    for(uint g=0;g<8;++g) {
        ties-=counts[g].x;
        if(g<group) before+=counts[g];
    }
    uint offset=before.x+min(before.y,ties);
    ties-=min(before.y,ties);
    threadgroup uint selected[512];
    for(uint j=begin;j<stop;j+=32) {
        uint score=j+lane<stop ? scores[j+lane] : 0;
        uint equal=j+lane<stop && score==prefix;
        uint rank=simd_prefix_exclusive_sum(equal);
        uint take=score>prefix || (equal && rank<ties);
        uint slot=offset+simd_prefix_exclusive_sum(take);
        if(take && slot<512) selected[slot]=j+lane;
        offset+=simd_sum(take);
        ties-=min(ties,simd_sum(equal));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=tid;i<2048;i+=256) mask[i]=path->physical(base,selected[i/4]*4+i%4);
    if(tid<ntail) mask[2048+tid]=path->physical(base,n*4+tid);
}


// At width one each of eight SIMD groups owns a different expert for
// the same four channels. Fold in ranked order, then inject all streams.
kernel void step_down_one(device const uchar *arena,device const float4 *x,
                          device const Pick *picks,constant uint *map,constant uint &bytes,
                          device const float *shared,device const float *scale,
                          device const float *inject,device float *res,
                          uint row [[threadgroup_position_in_grid]],
                          uint group [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    // Project four consecutive channels per expert. After the SIMD
    // reduction each lane in the first group updates one stream/channel.
    threadgroup float4 values[8];
    if(picks[group].weight!=0) {
        auto w=arena+map[picks[group].expert]+2*bytes;
        uint routes[1]={group};
        float2 sums[1][2]={};
        step_down_sums<1>(w,x,row*4,lane,routes,sums);
        float4 result=simd_sum(float4(sums[0][0],sums[0][1]));
        if(!lane) values[group]=result;
    } else if(!lane) values[group]=0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!group && lane<16) {
        uint channel=row*4+lane%4, stream=lane/4;
        float v=0;
        for(uint i=0;i<8;++i) v+=values[i][lane%4]*picks[i].weight;
        v+=shared[channel]*scale[0];
        res[stream*2048+channel]+=v*inject[stream];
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

// One cached L2 norm per remaining 256 weights. Use exactly the half
// values consumed by step_mm, including any unpack rounding.
template<uint Q>
kernel void head_norm(device const uchar *w,device float *norms,
                      uint r [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    for(uint g=0;g<5;++g) {
        float4 a=float4(unpack4(w,Q,r,(192+64*g+lane)*4,2048));
        float4 b=float4(unpack4(w,Q,r,(224+64*g+lane)*4,2048));
        float n=precise::sqrt(simd_sum(dot(a,a)+dot(b,b)));
        if(!lane) norms[5*r+g]=n;
    }
}

// A conservative input cap prevents even the sum of 2048 absolute
// products from overflowing (finite unpacked weights are <=65504).
kernel void head_input(device const float4 *x,device float *norms,
                       uint t [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    x+=512*t;
    bool valid=true;
    for(uint j=lane;j<512;j+=32) valid &= all(abs(x[j])<=0x1p55f);
    valid=simd_all(valid);
    for(uint g=0;g<5;++g) {
        float4 a=x[192+64*g+lane],b=x[224+64*g+lane];
        float n=precise::sqrt(simd_sum(dot(a,a)+dot(b,b)));
        if(!lane) norms[5*t+g]=valid ? n : INFINITY;
    }
}

template<uint Q>
kernel void head_bound(device const uchar *w,device const float4 *x,device const float *norms,
                       device float2 *bounds,device const float *xn,constant uint &width,
                       uint2 p [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    x+=p.y*512;
    constexpr uint V=Q==8 ? 1 : 2;
    float sum=0,mag=0;
    for(uint j=lane*V;j<192;j+=32*V) for(uint h=0;h<V;++h) {
        float4 a=float4(unpack4(w,Q,p.x,(j+h)*4,2048));
        sum+=dot(a,x[j+h]);
        mag+=dot(abs(a),abs(x[j+h]));
    }
    float mid=simd_sum(sum),mass=simd_sum(mag);
    if(lane) return;
    float radius=0;
    for(uint g=0;g<5;++g) radius+=norms[5*p.x+g]*xn[5*p.y+g];
    // Both dots, grouped Cauchy bounds and endpoint rounding together
    // cost < 8 gamma(128) times absolute mass. Include a floor for FTZ
    // squared inputs (5 * sqrt(256 * FLT_MIN) * 16 * 65504 < 1e-10).
    radius+=(mass+radius)*0x1p-12f+1.e-10f;
    float2 b=float2(mid-radius,mid+radius);
    bounds[p.y*width+p.x]=all(isfinite(b)) ? b : float2(-INFINITY,INFINITY);
}

inline float2 head_insert(float2 pair,float v) {
    return float2(max(pair.x,v),max(pair.y,min(pair.x,v)));
}

// Keep duplicate maxima. A single invalid interval disables all pruning
// for its token, so even nonfinite rows follow exhaustive evaluation.
kernel void head_cut(device const float2 *bounds,device float *cut,constant uint2 &dims,
                     uint t [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float2 stripe[8];
    float2 best=float2(-INFINITY);
    bool valid=true;
    for(uint i=tid;i<dims.x;i+=256) {
        float2 b=bounds[t*dims.x+i];
        valid &= isfinite(b.y);
        best=head_insert(best,b.x);
    }
    // Merge sorted pairs, retaining duplicate maxima and invalid sentinels.
    if(!valid) best=float2(INFINITY);
    for(uint delta=16;delta;delta>>=1) {
        float2 peer=simd_shuffle_xor(best,delta);
        best=head_insert(head_insert(best,peer.x),peer.y);
    }
    if(tid%32==0) stripe[tid/32]=best;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid<32) {
        best=tid<8 ? stripe[tid] : float2(-INFINITY);
        for(uint delta=4;delta;delta>>=1) {
            float2 peer=simd_shuffle_xor(best,delta);
            best=head_insert(head_insert(best,peer.x),peer.y);
        }
        if(!tid) cut[t]=isfinite(best.x) ? (dims.y>1 ? best.y : best.x) : -INFINITY;
    }
}

kernel void head_second(device const float *x,device const uint *ids,device float *second,
                        constant uint &width,uint t [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float stripe[8];
    float v=-INFINITY;
    for(uint i=tid;i<width;i+=256) if(i!=ids[t]) v=max(v,x[t*width+i]);
    v=simd_max(v);
    if(tid%32==0) stripe[tid/32]=v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!tid) {
        for(uint j=1;j<8;++j) v=max(v,stripe[j]);
        second[t]=v;
    }
}

template<uint Q>
kernel void head_refine(device const uchar *w,device const float4 *x,device const float2 *bounds,
                        device const float *cut,device float *result,device const uint *tokens,constant uint2 &dims,
                        uint2 p [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    uint i=p.y*dims.x+p.x;
    bool watched=p.y+1<dims.y && tokens[p.y+1]==p.x;
    if(!watched && bounds[i].y<cut[p.y]) {
        if(!lane) result[i]=-INFINITY;
        return;
    }
    constexpr uint V=Q==8 ? 1 : 2;
    float sum=0;
    for(uint j=lane*V;j<512;j+=32*V) for(uint h=0;h<V;++h)
        sum+=dot(float4(unpack4(w,Q,p.x,(j+h)*4,2048)),x[p.y*512+j+h]);
    float score=simd_sum(sum);
    if(!lane) result[i]=score;
}
#define SCREEN(Q) \
template [[host_name("head_norm" #Q)]] kernel void head_norm<Q>(device const uchar *,device float *,uint,uint); \
template [[host_name("head_bound" #Q)]] kernel void head_bound<Q>(device const uchar *,device const float4 *,device const float *,device float2 *,device const float *,constant uint &,uint2,uint); \
template [[host_name("head_refine" #Q)]] kernel void head_refine<Q>(device const uchar *,device const float4 *,device const float2 *,device const float *,device float *,device const uint *,constant uint2 &,uint2,uint);
SCREEN(5)
SCREEN(6)
SCREEN(8)
#undef SCREEN

// Rank FP32 bits exactly like Rust total_cmp. A nonfinite input wins the
// sentinel rank so the host can fall back to the original exhaustive row.
inline uint step_rank(uint bits) {
    return (bits&0x7fffffffu)>=0x7f800000u ? UINT_MAX :
           (bits&0x80000000u ? ~bits : bits^0x80000000u);
}

// Rank first, then smaller token ID. Rank zero pads short lists and is
// strictly below every finite FP32 rank, including negative zero.
inline uint2 step_better(uint2 a,uint2 b) {
    return a.x>b.x || (a.x==b.x && a.y<b.y) ? a : b;
}
inline uint2 step_order(uint2 a,uint2 b,bool high) {
    return (a.x>b.x || (a.x==b.x && a.y<b.y))==high ? a : b;
}
inline uint2 step_sort32(uint2 a,uint lane) {
    for(uint w=2;w<=32;w*=2)
        for(uint d=w/2;d;d/=2)
            a=step_order(a,simd_shuffle_xor(a,d),bool(lane&w)==bool(lane&d));
    return a;
}
inline uint2 step_merge32(uint2 a,uint lane) {
    for(uint d=16;d;d/=2)
        a=step_order(a,simd_shuffle_xor(a,d),!(lane&d));
    return a;
}
// Each SIMD group holds a descending 64-entry list in two registers
// per lane. Reverse the second input and retain the upper bitonic half.
inline void step_merge64(thread uint2 &a,thread uint2 &b,uint2 c,uint2 d,uint lane) {
    uint2 x=step_better(a,simd_shuffle_xor(d,31));
    uint2 y=step_better(b,simd_shuffle_xor(c,31));
    a=step_merge32(step_better(x,y),lane);
    b=step_merge32(step_order(x,y,false),lane);
}
// Insert the next winner from every lane in parallel. Once no lane
// beats the kth entry all remaining candidates are dominated.
inline bool step_insert(thread uint2 &a,thread uint2 &b,uint2 v,uint k,uint lane) {
    uint2 cut=simd_shuffle(k<=32 ? a : b,(k-1)%32);
    if(!simd_any(v.x>cut.x || (v.x==cut.x && v.y<cut.y))) return false;
    uint2 next=step_sort32(v,lane);
    if(k<=32) a=step_merge32(step_better(a,simd_shuffle_xor(next,31)),lane);
    else step_merge64(a,b,next,uint2(0,UINT_MAX),lane);
    return true;
}

kernel void step_topk_stripe(device const uint *x, device uint2 *lists, constant uint &k,
                             uint2 p [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    x+=p.y*248320;
    uint ranks[31];
    uint base=p.x*32+lane;
    for(uint j=0;j<31;++j) {
        uint i=base+j*8192;
        ranks[j]=i<248320 ? step_rank(x[i]) : 0;
    }
    uint2 a=0,b=0;
    for(uint r=0;r<min(k,31u);++r) {
        uint best=0,idx=0;
        for(uint j=0;j<31;++j) if(ranks[j]>best) { best=ranks[j]; idx=j; }
        if(!step_insert(a,b,uint2(best,base+idx*8192),k,lane)) break;
        ranks[idx]=0;
    }
    lists+=(p.y*256+p.x)*k;
    if(lane<k) lists[lane]=a;
    if(lane+32<k) lists[lane+32]=b;
}

inline uint2 step_hit(uint2 entry) {
    uint high=entry.x;
    return uint2(high==UINT_MAX ? 0x7fc00000u :
        (high&0x80000000u ? high^0x80000000u : ~high),entry.y);
}

kernel void step_topk_merge(device const uint2 *lists, device uint2 *hits, constant uint &k,
                            uint t [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint cursor[8];
    uint2 head[8];
    for(uint j=0;j<8;++j) {
        cursor[j]=(t*256+lane+j*32)*k;
        head[j]=lists[cursor[j]];
    }
    uint2 a=0,b=0;
    for(uint r=0;r<k;++r) {
        uint2 best=head[0];
        uint idx=0;
        for(uint j=1;j<8;++j) {
            if(head[j].x>best.x || (head[j].x==best.x && head[j].y<best.y)) {
                best=head[j]; idx=j;
            }
        }
        if(!step_insert(a,b,best,k,lane)) break;
        if(r+1<k) head[idx]=lists[++cursor[idx]];
    }
    hits+=t*k;
    if(lane<k) hits[lane]=step_hit(a);
    if(lane+32<k) hits[lane+32]=step_hit(b);
}

// Parallelize independent eight-key products. Store the matrix fragments
// in lane order, padded to a complete 32-key softmax update.
kernel void step_qk(device const float *q,device const QsaInput *k,device const uint *mask,
                    device float2 *tiles,uint2 p [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]]) {
    uint r=lane/16*4+lane/2%4, c=lane/8%2*4+lane%2*2;
    mask+=p.y/2*2052;
    uint count=*mask++;
    if(p.x/4*32>=count) return;
    uint pos=p.x*8+c;
    k+=p.y%2*8;
    auto a=k+mask[min(pos,count-1)]*16;
    auto b=k+mask[min(pos+1,count-1)]*16;
    q+=(p.y*8+r)*256+c;
    auto acc=make_filled_simdgroup_matrix<float,8,8>(0.f);
    for(uint i=0;i<32;++i) {
        simdgroup_half8x8 query,key;
        query.thread_elements()[0]=half(q[i*8]);
        query.thread_elements()[1]=half(q[i*8+1]);
        uint d=i%4*8+r;
        key.thread_elements()[0]=qsa_read(a,i/4,d);
        key.thread_elements()[1]=qsa_read(b,i/4,d);
        simdgroup_multiply_accumulate(acc,query,key,acc);
    }
    float2 s=float2(acc.thread_elements()[0],acc.thread_elements()[1])/16.f;
    tiles[(p.y*260+p.x)*32+lane]=select(float2(-INFINITY),s,uint2(pos,pos+1)<count);
}

// Split only the value dimension. Each SIMD group reproduces the
// original running maximum, mass and FP32 accumulation in key order.
kernel void step_pv(device const float2 *tiles,device const QsaInput *v,device const uint *mask,
                    device const float *full,device float *out,uint2 p [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]]) {
    uint r=lane/16*4+lane/2%4, c=lane/8%2*4+lane%2*2;
    uint part=p.x, off=(p.y*8+r)*256;
    mask+=p.y/2*2052;
    uint count=*mask++;
    tiles+=p.y*260*32;
    v+=p.y%2*8;
    float2 result[4]={};
    float peak = -INFINITY, mass = 0;
    for (uint base=0;base<count;base+=32) {
        float2 scores[4];
        float high = peak;
        for (uint j=0;j<4;++j) {
            scores[j]=tiles[(base/8+j)*32+lane];
            high = max(high,max(scores[j].x,scores[j].y));
        }
        high = max(high,simd_shuffle_xor(high,1));
        high = max(high,simd_shuffle_xor(high,8));
        float factor = exp(peak-high);
        peak = high;
        simdgroup_half8x8 probs[4];
        float subtotal=0;
        for (uint j=0;j<4;++j) {
            float2 prob=exp(scores[j]-peak);
            probs[j].thread_elements()[0]=half(prob.x);
            probs[j].thread_elements()[1]=half(prob.y);
            subtotal+=prob.x+prob.y;
        }
        subtotal+=simd_shuffle_xor(subtotal,1);
        subtotal+=simd_shuffle_xor(subtotal,8);
        mass=mass*factor+subtotal;
        // All four value fragments visit the same selected rows.
        // Resolve the sparse mask once, including the partial last tile.
        uint indices[4];
        for (uint j=0;j<4;++j) indices[j]=mask[min(base+j*8+r,count-1)]*16;
        for (uint i=0;i<4;++i) {
            auto acc = make_filled_simdgroup_matrix<float,8,8>(0.f);
            for (uint j=0;j<4;++j) {
                auto a=v+indices[j]+part;
                uint d=i*8+c;
                simdgroup_half8x8 value;
                value.thread_elements()[0]=qsa_read(a,0,d);
                value.thread_elements()[1]=qsa_read(a,0,d+1);
                simdgroup_multiply_accumulate(acc,probs[j],value,acc);
            }
            result[i]=fma(result[i],float2(factor),float2(acc.thread_elements()[0],acc.thread_elements()[1]));
        }
    }
    // Apply the independent output gate before writing back.
    for (uint i=0;i<4;++i) {
        uint index=off+part*32+i*8+c;
        uint gate=off*2+256+part*32+i*8+c;
        float2 y=result[i]/mass;
        *(device float2 *)(out+index)=y*float2(logistic(full[gate]),logistic(full[gate+1]));
    }
}

#ifdef BATCH_MMA_PROBE
inline float4 batch_weight(device const uchar *w,uint n,uint k,uint stride) {
    return float4(unpack4(w,8,n,k,stride));
}
inline float batch_post(float v) { return v; }
#endif
