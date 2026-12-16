// The same SIMD reduction order at every width is essential for replay.
template<uint W, uint Q>
kernel void step_mm(device const uchar *w,device const float4 *x,device float *y,
                    constant uint3 &dims,uint2 p [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]]) {
    uint first=p.y*W, width=dims.x/4;
    float sums[W]={};
    for(uint j=lane;j<width;j+=32) {
        float4 a=float4(unpack4(w,Q,p.x,j*4,dims.x));
        for(uint t=0;t<W;++t)
            if(first+t<dims.z) sums[t]+=dot(a,x[(first+t)*width+j]);
    }
    for(uint t=0;t<W;++t) {
        float s=simd_sum(sums[t]);
        if(!lane && first+t<dims.z) y[(first+t)*dims.y+p.x]=s;
    }
}
#define MM(W,Q) template [[host_name("step_mm" #Q "_" #W)]] kernel void step_mm<W,Q>(device const uchar *,device const float4 *,device float *,constant uint3 &,uint2,uint);
#define WIDTHS(Q) MM(1,Q) MM(4,Q) MM(8,Q) MM(13,Q)
WIDTHS(8)
WIDTHS(17)
WIDTHS(6)
#undef WIDTHS
#undef MM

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
kernel void step_tiles(device Pick *picks,device const uint *counts,
                       device StepTile *tiles,constant uint *map,constant uint &routes,
                       uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint start[256];
    uint n=0;
    for(uint i=0;i<tid;++i) n+=counts[i]!=0;
    start[tid]=n;
    if(tid<routes) tiles[tid].count=0;
    threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);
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

template<uint Q>
kernel void step_expert(device const uchar *arena, device const float4 *x,device float *out,
                        device const StepTile *tiles,constant uint &bytes,
                        uint2 p [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    constexpr bool down=Q==5;
    constexpr uint width=down ? 512 : 2048;
    auto tile=tiles+p.y;
    uint count=tile->count;
    if(!count) return;
    auto w=arena+tile->offset+(down ? 2*bytes : 0);
    for(uint first=0;first<count;first+=8) {
        uint n=min(8u,count-first);
        float g[8]={}, u[8]={};
        for(uint j=lane;j<width/4;j+=32) {
            float4 a=float4(unpack4(w,Q,p.x,j*4,width));
            float4 b=0;
            if(!down) b=float4(unpack4(w+bytes,Q,p.x,j*4,width));
            for(uint i=0;i<n;++i) {
                uint r=tile->route[first+i];
                float4 v=x[(down ? r : r/8)*(width/4)+j];
                g[i]+=dot(a,v);
                if(!down) u[i]+=dot(b,v);
            }
        }
        for(uint i=0;i<n;++i) {
            float v=simd_sum(g[i]);
            if(!down) v=v*logistic(v)*simd_sum(u[i]);
            if(!lane) out[tile->route[first+i]*(down ? 2048 : 512)+p.x]=v;
        }
    }
}
#define EXPERT(Q) template [[host_name("step_expert" #Q)]] kernel void step_expert<Q>(device const uchar *,device const float4 *,device float *,device const StepTile *,constant uint &,uint2,uint);
EXPERT(4)
EXPERT(23)
EXPERT(5)
#undef EXPERT

// Histories are token-major in the record banks, channel-major in ggml.
kernel void step_history(device const float *prev,device float *next,constant uint &accepted,
                         uint i [[thread_position_in_grid]]) {
    next[i]=prev[accepted*8192+i];
}
kernel void step_ple(device const float *x,device const half4 *w,device const float *gated,
                     device float *res,uint i [[thread_position_in_grid]]) {
    float s=0;
    for(uint j=0;j<4;++j) s+=x[i+j*3*8192]*float(w[i%8192][j]);
    res[i]+=gated[i]+s*logistic(s);
}
kernel void step_tail(device const half *prev,device half *tail,device const float *raw,
                      constant uint2 &span,uint i [[thread_position_in_grid]]) {
    uint t=i/128;
    tail[i]=t<32 ? prev[span.x*128+i] : half(raw[i-32*128]);
}
kernel void step_pool(device const half *tail,device float *avg,constant uint &offset,
                      uint i [[thread_position_in_grid]]) {
    float s=0;
    for(uint j=0;j<4;++j) s+=float(tail[(32-offset+4*(i/128)+j)*128+i%128]);
    avg[i]=s*.25f;
}
kernel void step_argmax(device const float *x,device uint *ids,device const uint *tokens,
                        device float *watched,constant uint2 &dims,
                        uint t [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float best[8];
    threadgroup uint index[8];
    x+=t*dims.x;
    float v=-INFINITY;
    uint id=UINT_MAX;
    for(uint i=tid;i<dims.x;i+=256) if(x[i]>v) { v=x[i]; id=i; }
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
                        device uint *storage,constant uint &base,uint t [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    uint n=(base+t+1)/4, ntail=(base+t+1)%4;
    mask+=2052*t;
    if(!tid) mask[0]=4*min(n,512u)+ntail;
    mask++;
    if(n<=512) {
        for(uint i=tid;i<=base+t;i+=256) mask[i]=i;
        return;
    }
    device uint *scores=storage+t*16384;
    threadgroup uint totals[8], threshold;
    for(uint i=tid/32;i<n;i+=8) {
        float4 dots=0;
        uint lane=tid%32;
        float4 key=float4(k[i*32+lane]);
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
    for(uint i=tid;i<2048;i+=256) mask[i]=scores[i/4]*4+i%4;
    if(tid<ntail) mask[2048+tid]=n*4+tid;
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
    for(uint j=lane;j<128;j+=32)
        s+=dot(float4(unpack4(w,5,row,j*4,512)),x[group*128+j]);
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
                     device QsaBlock *kc,device QsaBlock *vc,constant uint &base,
                     uint2 p [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    uint pos=base+p.y,head=p.x%2;
    uint block=(pos*2+head)*8;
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
