#include <metal_simdgroup_matrix>
// Qwen4-35B. Every group is one SIMD unless stated otherwise.
inline float logistic(float z) { return 1.f/(1.f+exp(-z)); }
inline float square_sum(float4 x) { return simd_sum(dot(x,x)); }
kernel void hc_norm(device const float4 *x, device const float4 *gamma, device float4 *xn,
                    uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    float ss=0;
    float4 cached[16];
    for (uint j=lane;j<512;j+=32) {
        float4 v=x[row*512+j];
        cached[j/32]=v;
        ss+=dot(v,v);
    }
    float s=rsqrt(simd_sum(ss)/2048.f+1.e-6f);
    for (uint j=lane;j<512;j+=32) xn[row*512+j]=cached[j/32]*s*gamma[row%4*512+j];
}

// The recurrent output gate can run on the CPU matrix unit while Metal
// computes the convolution and WY recurrence. Expand Q8 directly to FP32.
kernel void gate_rows(device const uchar *w,device float4 *weights,
                      uint i [[thread_position_in_grid]]) {
    uint n=i/512,k=i%512*4;
    w+=(n/4*64+k/32)*136;
    weights[i]=float(((device const half *)w)[n%4])*
        float4(*(device const char4 *)(w+8+(k/8%4*4+n%4)*8+k%8));
}

template<uint Q>
kernel void hc_inject_impl(device const uchar *w,device const float4 *x,device float *inj,
                      uint2 p [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    float sum=0;
    for (uint j=lane;j<2048;j+=32)
        sum+=dot(x[p.y*2048+j],Q==3 || Q==34 || Q==40 ?
            dense_weights(w,Q,p.x,j*4,8192) : float4(unpack4(w,Q,p.x,j*4,8192)));
    sum=simd_sum(sum);
    if (!lane) inj[p.y*4+p.x]=2.f*logistic(sum*.25f);
}

template [[host_name("hc_inject")]] kernel void hc_inject_impl<8>(device const uchar *,device const float4 *,device float *,uint2,uint);
template [[host_name("hc_inject_bf16")]] kernel void hc_inject_impl<17>(device const uchar *,device const float4 *,device float *,uint2,uint);

template [[host_name("hc_inject3")]] kernel void hc_inject_impl<3>(device const uchar *,device const float4 *,device float *,uint2,uint);
template [[host_name("hc_inject4")]] kernel void hc_inject_impl<34>(device const uchar *,device const float4 *,device float *,uint2,uint);
template [[host_name("hc_inject40")]] kernel void hc_inject_impl<40>(device const uchar *,device const float4 *,device float *,uint2,uint);

kernel void hc_silu(device float *y,uint i [[thread_position_in_grid]]) {
    float a=y[i]*.25f;
    y[i]=a*logistic(a);
}

kernel void hc_mix(device const float *xn,device const float *gate,device float *mixed,
                   uint i [[thread_position_in_grid]]) {
    uint off=i/2048*8192+i%2048;
    float s=0;
    for(uint j=0;j<4;++j,off+=2048) s+=xn[off]*logistic(gate[off]);
    mixed[i]=s*.25f;
}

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

kernel void hc_post(device float4 *res,device const float4 *y,device const float *inject,
                    uint i [[thread_position_in_grid]]) {
    res[i]+=y[i/2048*512+i%512]*inject[i/512];
}

// Input history is stored as three consecutive values per channel.
kernel void recurrent_conv(device const float *x,device const float4 *w,device const float *history,
                           device float *q,device float *k,device float *v,
#ifdef QWEN_STEP
                           device const StepPath *paths,
#else
                           constant uint &fresh,
#endif
                           uint2 p [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    uint ch=p.x*128+lane*4;
    float4 out;
    for(uint j=0;j<4;++j) {
        float4 a;
        for(uint h=0;h<4;++h)
#ifdef QWEN_STEP
            a[h]=x[paths[p.y].tap(3,3-h)*8192+ch+j];
#else
            a[h]=p.y+h<3 ? (fresh ? 0.f : history[(ch+j)*3+p.y+h]) : x[(p.y+h-3)*8192+ch+j];
#endif
        float z=dot(a,w[ch+j]);
        out[j]=z*logistic(z);
    }
    if(p.x<32) {
        out*=rsqrt(square_sum(out)+1.e-6f);
        *(device float4 *)((p.x<16 ? q : k)+p.y*2048+ch%2048)=out;
    } else *(device float4 *)(v+p.y*4096+ch%4096)=out;
}
kernel void recurrent_history(device const float *tail,device float *hist,uint i [[thread_position_in_grid]]) {
    hist[i]=tail[i%3*8192+i/3];
}
template<uint Q>
kernel void recurrent_gate_projection(device const uchar *beta,device const uchar *alpha,device const float4 *x,
                            device const float *dt,device const float *a,device float2 *g,
                            uint2 p [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    float2 s=0;
    for(uint j=lane;j<512;j+=32) {
        float4 v=x[p.y*512+j];
        if(Q==0) {
            uint i=p.x*512+j;
            s+=float2(dot(v,((device const float4 *)beta)[i]),dot(v,((device const float4 *)alpha)[i]));
        } else if(Q==3 || Q==4 || Q==40) {
            s+=float2(dot(v,dense_weights(beta,Q,p.x,j*4,2048)),
                      dot(v,dense_weights(alpha,Q,p.x,j*4,2048)));
        } else s+=float2(dot(v,float4(unpack4(beta,Q,p.x,j*4,2048))),
                  dot(v,float4(unpack4(alpha,Q,p.x,j*4,2048))));
    }
    s=simd_sum(s);
    if (!lane) {
        float z=s.y+dt[p.x];
        g[p.y*32+p.x]=float2(exp((max(z,0.f)+log(1.f+exp(-abs(z))))*a[p.x]),logistic(s.x));
    }
}
#define GATES(Q,NAME) template [[host_name(NAME)]] kernel void recurrent_gate_projection<Q>(device const uchar *,device const uchar *,device const float4 *,device const float *,device const float *,device float2 *,uint2,uint);
GATES(8,"recurrent_gates")
GATES(17,"recurrent_bf16")
GATES(0,"recurrent_f32")
GATES(3,"recurrent3")
GATES(4,"recurrent4")
GATES(40,"recurrent40")
#undef GATES
kernel void recurrent_norm(device float4 *y,device const float4 *gamma,device const float4 *z,
                           uint row [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    uint i=row*32+lane;
    float4 v=y[i],g=z[i];
    y[i]=v*rsqrt(square_sum(v)/128.f+1.e-6f)*gamma[lane]/(1.f+exp(-g));
}

struct Pick { uint expert, rank; float weight; };
kernel void expert_scores(device const float4 *x,device const float4 *w,device float *scores,
                          uint2 p [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    float sum[8]={};
    for(uint j=lane;j<512;j+=32) {
        float4 a=x[p.y*512+j];
        for(uint i=0;i<8;++i) sum[i]+=dot(a,w[(p.x*8+i)*512+j]);
    }
    for(uint i=0;i<8;++i) {
        float f=simd_sum(sum[i]);
        if(!lane) scores[p.y*256+p.x*8+i]=f;
    }
}
// Prefill shares each FP32 router weight across four tokens. Keep the
// same lane ownership, dot order and final reduction as expert_scores.
kernel void expert_scores4(device const float4 *x,device const float4 *w,device float *scores,
                           constant uint &rows,uint2 p [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    float sum[4][4]={};
    for(uint j=lane;j<512;j+=32) {
        float4 a[4];
        for(uint t=0;t<4;++t) a[t]=x[min(p.y*4+t,rows-1)*512+j];
        for(uint i=0;i<4;++i) {
            float4 b=w[(p.x*4+i)*512+j];
            for(uint t=0;t<4;++t) sum[t][i]+=dot(a[t],b);
        }
    }
    for(uint t=0;t<4 && p.y*4+t<rows;++t) for(uint i=0;i<4;++i) {
        float f=simd_sum(sum[t][i]);
        if(!lane) scores[(p.y*4+t)*256+p.x*4+i]=f;
    }
}
// Both routing paths use the same tie break, mass and reduction order.
inline void expert_top8(device const float *scores,uint row,uint lane,thread Pick *best8) {
    float s[8];
    for(uint i=0;i<8;++i) {
        float v=scores[row*256+i*32+lane];
        s[i]=isfinite(v) ? v : -FLT_MAX;
    }
    float peak=0,total=0;
    for(uint i=0;i<8;++i) {
        uint id=lane;
        float val=-INFINITY;
        for(uint j=0;j<8;++j) if(s[j]>val) { val=s[j]; id=j*32+lane; }
        float best=simd_max(val);
        uint e=simd_min(best==val ? id : 256u);
        if(lane==e%32) s[e/32]=-INFINITY;
        if(!i) peak=best;
        float mass=exp(best-peak);
        total+=mass;
        if(!lane) best8[i]=Pick{e,0,mass};
    }
    total=max(total,6.103515625e-5f);
    if(!lane) for(uint i=0;i<8;++i) best8[i].weight/=total;
}
kernel void expert_choose(device const float *scores,device Pick *picks,device atomic_uint *counts,
                          uint row [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    Pick best8[8];
    expert_top8(scores,row,lane,best8);
    if(!lane) for(uint i=0;i<8;++i) {
        auto p=best8[i];
        p.rank=atomic_fetch_add_explicit(counts+p.expert,1,memory_order_relaxed);
        picks[row*8+i]=p;
    }
}
kernel void expert_reset(device uint *counts,device RoutedTile *tiles,constant uint &limit,
                         uint i [[thread_position_in_grid]]) {
    if(i<256) counts[i]=0;
    if(i<limit) tiles[i].offset=UINT_MAX;
}
kernel void expert_tiles(device const uint *counts,device uint *starts,device RoutedTile *tiles,
                         constant uint *map,uint e [[thread_position_in_grid]]) {
    uint first=0;
    for(uint i=0;i<e;++i) first+=(counts[i]+63)/64;
    starts[e]=first;
    for(uint j=0;j<counts[e];j+=64) {
        device RoutedTile &tile=tiles[first+j/64];
        tile.offset=map[e];
        for(uint k=min(counts[e]-j,64u);k<64;++k) tile.route[k]=UINT_MAX;
    }
}
kernel void expert_assign(device Pick *picks,device const uint *starts,device RoutedTile *tiles,
                          constant uint &routes,uint i [[thread_position_in_grid]]) {
    if(i>=routes) return;
    uint rank=picks[i].rank+64*starts[picks[i].expert];
    tiles[rank/64].route[rank%64]=i;
    picks[i].rank=rank;
}
kernel void shared_scale(device const float4 *x,device const float4 *w,device float *scales,
                         uint row [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    float s=0;
    for(uint i=lane;i<512;i+=32) s+=dot(x[row*512+i],w[i]);
    s=simd_sum(s);
    if(!lane) scales[row]=logistic(s);
}
kernel void shared_act(device float *gate,device const float *up,uint i [[thread_position_in_grid]]) {
    float s=gate[i];
    gate[i]=s*logistic(s)*up[i];
}
kernel void expert_post(device float4 *res,device const float4 *out,device const Pick *picks,
                        device const float4 *shared,device const float *scales,device const float *inject,
                        uint i [[thread_position_in_grid]]) {
    uint t=i/512;
    float4 v=0;
    for(uint j=0;j<8;++j) {
        Pick p=picks[t*8+j];
        if(p.weight!=0) v+=out[p.rank*512+i%512]*p.weight;
    }
    v+=shared[i]*scales[t];
    for(uint j=0;j<4;++j) res[(t*4+j)*512+i%512]+=v*inject[t*4+j];
}
#ifdef QWEN_STEP
// One group owns a token. Share the routed sum across all four streams,
// then preserve hc_norm's lane ownership and reduction order exactly.
kernel void step_expert_norm(device float4 *res,device const float4 *out,device const Pick *picks,
                             device const float4 *shared,device const float *scales,device const float *inject,
                             device const float4 *gamma,device float4 *norm,
                             uint t [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],uint stream [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 update[512];
    for(uint j=tid;j<512;j+=128) {
        float4 v=0;
        for(uint k=0;k<8;++k) {
            Pick p=picks[t*8+k];
            if(p.weight!=0) v+=out[p.rank*512+j]*p.weight;
        }
        update[j]=v+shared[t*512+j]*scales[t];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint row=t*4+stream;
    float ss=0;
    float4 cached[16];
    for(uint j=lane;j<512;j+=32) {
        float4 v=res[row*512+j]+update[j]*inject[row];
        res[row*512+j]=cached[j/32]=v;
        ss+=dot(v,v);
    }
    float s=rsqrt(simd_sum(ss)/2048.f+1.e-6f);
    for(uint j=lane;j<512;j+=32) norm[row*512+j]=cached[j/32]*s*gamma[stream*512+j];
}
#endif
kernel void tap_rows(device const float4 *res,device float4 *taps,constant uint4 &dims,
                     uint i [[thread_position_in_grid]]) {
    uint t=i/512+dims.x;
    float4 v;
    if(dims.w) v=res[t*512+i%512];
    else {
        v=0;
        for(uint j=0;j<4;++j) v+=res[(t*4+j)*512+i%512];
        v*=.25f;
    }
    taps[(i/512*dims.y+dims.z)*512+i%512]=v;
}
// All text coordinates have the same position. IMRoPE rotates the first
// 64 channels as two 32-channel halves, leaving the rest unchanged.
kernel void qsa_rope(device float *x,device const float *gamma,device float *y,
#ifdef QWEN_STEP
                     device const StepPath *paths,
#endif
                     constant uint4 &shape,constant uint &base,uint2 p [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
    uint d=shape.x;
    x+=(p.y*shape.y+p.x)*shape.z;
    y+=(p.y*shape.y+p.x)*d;
    float s=0;
    for(uint j=lane;j<d;j+=32) s+=x[j]*x[j];
    s=rsqrt(simd_sum(s)/float(d)+1.e-6f);
    uint pos=base+p.y*shape.w;
#ifdef QWEN_STEP
    if(shape.w==1) pos=base+paths[p.y].depth;
    if(shape.w==0) pos=(base+paths[p.y].depth)&~3u;
#endif
    float angle=float(pos)*pow(1.e7f,-float(lane)/32.f);
    float a=x[lane]*s*gamma[lane],b=x[lane+32]*s*gamma[lane+32];
    y[lane]=a*cos(angle)-b*sin(angle);
    y[lane+32]=a*sin(angle)+b*cos(angle);
    for(uint j=64+lane;j<d;j+=32) y[j]=x[j]*s*gamma[j];
}
inline half qsa_restore(char code,half scale) {
    return half(code)*scale;
}
inline half qsa_append(float v,device QsaBlock *cache,uint row,uint lane) {
    // Retain each block's length, and choose the direction with the
    // lowest squared reconstruction error after rounding the stored scale.
    float peak=simd_max(abs(v)), norm=simd_sum(v*v);
    float best=INFINITY, scale=0, code=0;
    for(uint step=0;step<=16;++step) {
        float limit=120.f+.5f*step;
        float d=float(half(peak/limit));
        float q=clamp(rint(d>0 ? v/d : 0.f),-127.f,127.f);
        float energy=simd_sum(q*q);
        d=float(half(energy>0 ? sqrt(norm/energy) : 0.f));
        float error=v-q*d;
        float loss=simd_sum(error*error);
        if(loss<best) { best=loss; scale=d; code=q; }
    }
    if(!lane) cache[row].d=half(scale);
    cache[row].x[lane]=char(code);
    // Cast through the actual storage types, including signed zero.
    return qsa_restore(char(code),half(scale));
}
kernel void qsa_cache(device const float *x,device QsaBlock *cache,device half *prompt,
                      uint row [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    float v=x[row*32+lane];
    prompt[row*32+lane]=half(v);
    qsa_append(v,cache,row,lane);
}
kernel void qsa_cache_self(device const float *x,device QsaBlock *cache,device half *prompt,
                           uint row [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    uint i=row*32+lane;
    // Write reconstructed FP16 directly to QSA scratch once per element.
    prompt[i]=qsa_append(x[i],cache,row,lane);
}
kernel void qsa_gate(device float *y,device const float *full,uint i [[thread_position_in_grid]]) {
    y[i]*=logistic(full[i/256*512+256+i%256]);
}
// Reconstruct prior rows using the same arithmetic as qsa_cache_self.
kernel void qsa_prefix(device const QsaBlock *cache,device half *prompt,
                       uint i [[thread_position_in_grid]]) {
    prompt[i]=qsa_restore(cache[i/32].x[i%32],cache[i/32].d);
}

// Read the partial pool before updating the circular raw-key history.
kernel void qsa_pool(device const float *raw,device float *avg,device const half *tail,
                     constant uint &base,uint i [[thread_position_in_grid]]) {
    uint first=(base&~3u)+(i/128)*4;
    float s=0;
    for(uint j=0;j<4;++j) {
        uint pos=first+j;
        s+=float(pos<base ? tail[pos%32*128+i%128] : half(raw[(pos-base)*128+i%128]));
    }
    avg[i]=s*.25f;
}
kernel void qsa_tail(device const float *raw,device half *tail,constant uint2 &span,
                     uint i [[thread_position_in_grid]]) {
    uint t=i/128;
    if(t>=span.y) return;
    uint last=t+(span.y-1-t)/32*32;
    tail[(span.x+last)%32*128+i%128]=half(raw[last*128+i%128]);
}
kernel void qsa_pool_store(device const float *src,device half *dst,uint i [[thread_position_in_grid]]) {
    dst[i]=half(src[i]);
}

kernel void hc_init(device const float4 *x,device float4 *res,uint i [[thread_position_in_grid]]) {
    res[i]=x[i/2048*512+i%512];
}

kernel void ple_mix(device const float4 *key,device const float4 *query,device const float4 *value,
                    device float4 *gated,uint row [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]]) {
    float sum=0;
    for(uint j=lane;j<512;j+=32)
        sum+=dot(key[row*512+j],query[row*512+j]);
    float score=simd_sum(sum)*rsqrt(2048.f);
    float g=logistic(sign(score)*sqrt(max(abs(score),1.e-6f)));
    for(uint j=lane;j<512;j+=32) gated[row*512+j]=value[row/4*512+j]*g;
}

template<bool BF>
inline float ple_coefficient(ushort v) {
    return BF ? as_type<float>(uint(v)<<16) : float(as_type<half>(v));
}
template<bool BF>
kernel void ple_conv_apply(device const float *values,device const ushort4 *w,device const float *gated,
                     device float *res,device const float *hist,uint i [[thread_position_in_grid]]) {
    uint t=i/8192;
    float sum=0;
    for(uint k=0;k<4;++k) {
        uint lag=9-3*k;
        float x=t>=lag ? values[i-lag*8192] : hist[i%8192*9+t+9-lag];
        sum+=x*ple_coefficient<BF>(w[i%8192][k]);
    }
    res[i]+=gated[i]+sum*logistic(sum);
}
template [[host_name("ple_conv")]] kernel void ple_conv_apply<false>(device const float *,device const ushort4 *,device const float *,device float *,device const float *,uint);
template [[host_name("ple_conv_bf16")]] kernel void ple_conv_apply<true>(device const float *,device const ushort4 *,device const float *,device float *,device const float *,uint);

kernel void ple_history(device const float *last,device float *hist,uint i [[thread_position_in_grid]]) {
    hist[i]=last[i%9*8192+i/9];
}

// Compact in pool order. One SIMD group ranks ties and accepted
// entries in parallel. Keep scores immutable while gathering winners.
inline void select_pools(device const uint *scores,uint n,uint threshold,
                         threadgroup const uint *above,threadgroup uint *selected,uint tid) {
    if(tid<32) {
        uint ties=512;
        for(uint j=0;j<8;++j) ties-=above[j];
        uint count=0;
        for(uint i=0;i<n && count<512;i+=32) {
            uint score=i+tid<n ? scores[i+tid] : 0;
            uint equal=i+tid<n && score==threshold;
            uint rank=simd_prefix_exclusive_sum(equal);
            uint take=score>threshold || (equal && rank<ties);
            uint slot=count+simd_prefix_exclusive_sum(take);
            if(take && slot<512) selected[slot]=i+tid;
            count+=simd_sum(take);
            ties-=min(ties,simd_sum(equal));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Select the 512 highest-scoring complete pools. Positive FP32 score bits
// have the same order as unsigned integers. Count ties in pool order.
template<uint Slots>
kernel void qsa_indices(device const float4 *q,device const half4 *k,device uint *mask,
                        device uint *scores,constant uint &base,uint t [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    uint n=(base+t+1)/4, ntail=(base+t+1)%4;
    mask+=2052*t;
    if(!tid) mask[0]=4*min(n,512u)+ntail;
    mask++;
    if(n<=512) {
        for(uint i=tid;i<=base+t;i+=256) mask[i]=i;
        return;
    }
    // wide is dead until the query projection. Give each row its own
    // score slice. Keep the smaller register footprint through 16K.
    scores+=Slots*256*t;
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
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    uint values[Slots];
    for(uint j=0;j<Slots;++j) values[j]=tid+j*256<n ? scores[tid+j*256] : 0;
    for(int b=30;b>=0;--b) {
        uint test=threshold|(1u<<b), count=0;
        for(uint j=0;j<Slots;++j) count+=values[j]>=test;
        count=simd_sum(count);
        if(tid%32==0) totals[tid/32]=count;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!tid) {
            uint num=0;
            for(uint j=0;j<8;++j) num+=totals[j];
            if(num>=512) threshold=test;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint above=0;
    for(uint j=0;j<Slots;++j) above+=values[j]>threshold;
    above=simd_sum(above);
    if(tid%32==0) totals[tid/32]=above;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup uint selected[512];
    select_pools(scores,n,threshold,totals,selected,tid);
    for(uint i=tid;i<2048;i+=256) mask[i]=selected[i/4]*4+i%4;
    if(tid<ntail) mask[2048+tid]=n*4+tid;
}

template [[host_name("qsa_indices")]] kernel void qsa_indices<16>(
    device const float4 *,device const half4 *,device uint *,device uint *,constant uint &,uint,uint);
template [[host_name("qsa_indices_long")]] kernel void qsa_indices<24>(
    device const float4 *,device const half4 *,device uint *,device uint *,constant uint &,uint,uint);

// 8192 pools exactly fill the dead wide slice (8192 uints per row).
template [[host_name("qsa_indices_32k")]] kernel void qsa_indices<32>(
    device const float4 *,device const half4 *,device uint *,device uint *,constant uint &,uint,uint);

// Two independent Q8_0 projections with the same 2048-wide input.
// Fold the second set of 512 output channels into the dispatch X axis.
kernel void expand_pair8(device const uchar *left, device const uchar *right,
                         device Panel4 *packed, uint2 p [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
    auto w = p.x < 8 ? left : right;
    uint n = p.x%8*64, k = p.y*32;
    for (uint h=0; h<4; ++h)
        packed[(p.x*64*2048+k*64)/4+tid*4+h] =
            unpack4(w,8,n+tid/2,k+tid%2*16+h*4,2048);
}
template<uint Q>
kernel void panel_pair(device const uchar *left, device const uchar *right,
                       device const float *x, device float *aout, device float *bout,
                       constant uint &rows, uint2 p [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]]) {
    threadgroup PanelScalar a[2048], b[2048];
    auto w = p.x<8 ? left : right;
    matrix_tile(w,x,p.x<8 ? aout : bout,uint4(Q,2048,512,rows),
                uint2(p.x%8,p.y),tid,p.y*64+tid/2,a,b);
}
#define PAIR_PANEL(Q) template [[host_name("panel_pair" #Q)]] kernel void panel_pair<Q>(device const uchar *, device const uchar *, device const float *, device float *, device float *, constant uint &, uint2, uint);
PAIR_PANEL(8)
PAIR_PANEL(16)
#undef PAIR_PANEL

// Same unpack4 conversion and panel layout as expand6.
kernel void expand5(device const uchar *w, device Panel4 *out, constant uint4 &p,
                    uint2 tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint n = tile.x*64, k = tile.y*32;
    for (uint h=0; h<4; ++h)
        out[(n*p.y+k*64)/4+tid*4+h] = unpack4(w,5,n+tid/2,k+tid%2*16+h*4,p.y);
}
// One SIMD per short continuation tile. Same FP16 inputs and ascending
// FP32 MMA sequence as panel8, without threadgroup panel staging.
kernel void qwen_short8(device const uchar *w,device const float *x,device float *y,
                   constant uint4 &p,uint2 tile [[threadgroup_position_in_grid]],
                   uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint U=2,V=2;
    uint r=lane/16*4+lane/2%4, c=lane/8%2*4+lane%2*2;
    uint m=tile.y*8*U, n=tile.x*8*V;
    simdgroup_float8x8 acc[U][V];
    for(uint i=0;i<U;i++) for(uint j=0;j<V;j++)
        acc[i][j]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    for(uint k=0;k<p.y;k+=32) {
        for(uint t=0;t<4;t++) {
            simdgroup_half8x8 a[U], b[V];
            for(uint i=0;i<U;i++) {
                uint row=m+i*8+r;
                half2 h=row<p.w ? half2(*(device const float2 *)(x+row*p.y+k+t*8+c)) : half2(0);
                a[i].thread_elements()[0]=h.x;
                a[i].thread_elements()[1]=h.y;
            }
            for(uint j=0;j<V;j++) {
                device const uchar *block=w+((n+j*8+c)/4*(p.y/32)+k/32)*136;
                device const char *q=(device const char *)(block+8+t*32+c%4*8+r);
                float2 scale=float2(((device const half2 *)block)[c%4/2]);
                half2 h=half2(float2(q[0],q[8])*scale);
                b[j].thread_elements()[0]=h.x;
                b[j].thread_elements()[1]=h.y;
            }
            for(uint i=0;i<U;i++) for(uint j=0;j<V;j++)
                simdgroup_multiply_accumulate(acc[i][j],a[i],b[j],acc[i][j]);
        }
    }
    for(uint i=0;i<U;i++) for(uint j=0;j<V;j++)
        simdgroup_store(acc[i][j],y+(m+i*8)*p.z+n+j*8,p.z);
}

// expand{5,6,8} already writes 64 contiguous rows of 32 halfs per
// K slab. Load B fragments in place, without a second staging copy.
// Four SIMD groups share the activation slab and visit K in panel16 order.
kernel void slab16(device const half *packed, device const float4 *x, device float *y,
                   constant uint4 &p, uint2 tile [[threadgroup_position_in_grid]],
                   uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half a[64*32];
    uint m=tile.y*64, n=tile.x*64, i=tid/64*32, j=tid/32%2*32;
    simdgroup_float8x8 acc[4][4];
    for(uint u=0;u<4;++u) for(uint v=0;v<4;++v)
        acc[u][v]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    for(uint k=0;k<p.y;k+=32) {
        uint row=m+tid/2;
        half4 values[4];
        for(uint h=0;h<4;++h)
            values[h]=row<p.w ? half4(x[(row*p.y+k)/4+tid%2*4+h]) : half4(0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint h=0;h<4;++h)
            *(threadgroup half4 *)(a+(tid%2*2+h/2)*512+tid/2*8+h%2*4)=values[h];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for(uint t=0;t<32;t+=8) {
            simdgroup_half8x8 l[4],r[4];
            for(uint u=0;u<4;++u) {
                simdgroup_load(l[u],a+(i+u*8)*8+t*64,8);
                simdgroup_load(r[u],packed+n*p.y+k*64+(j+u*8)*32+t,32,ulong2(0),true);
            }
            for(uint u=0;u<4;++u) for(uint v=0;v<4;++v)
                simdgroup_multiply_accumulate(acc[u][v],l[u],r[v],acc[u][v]);
        }
    }
    for(uint u=0;u<4;++u) for(uint v=0;v<4;++v)
        simdgroup_store(acc[u][v],y+(m+i+u*8)*p.z+n+j+v*8,p.z);
}

// Preserve the panel path's half operands and FP32 8-wide MMA sequence.
// Up tiles put 16 matching columns from each stream in one threadgroup.
// Down tiles use the ordinary contiguous 64 columns and fuse SiLU.
template<bool Up>
inline void hc_panel(device const uchar *w,device const float *x,device const float *norm,
                     device float *dst,uint rows,uint2 tile,uint tid,
                     threadgroup half *a,threadgroup half *b,threadgroup float *values) {
    constexpr uint width=Up ? 256 : 8192;
    uint first=tile.y*64,channel=tile.x*(Up ? 16 : 64);
    uint row=first+tid/2,col=channel+(Up ? tid/32*2048+tid/2%16 : tid/2);
    uint i=tid/64*32,j=tid/32%2*32;
    simdgroup_float8x8 acc[4][4];
    for(uint u=0;u<4;++u) for(uint v=0;v<4;++v)
        acc[u][v]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    for(uint k=0;k<width;k+=32) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint h=0;h<4;++h) {
            uint offset=tid%2*16+h*4;
            uint index=offset/8*512+tid/2*8+offset%8;
            *(threadgroup half4 *)(a+index)=row<rows ?
                half4(*(device const float4 *)(x+row*width+k+offset)) : half4(0);
            *(threadgroup half4 *)(b+index)=unpack4(w,8,col,k+offset,width);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint t=0;t<32;t+=8) {
            simdgroup_half8x8 lhs[4],rhs[4];
            for(uint u=0;u<4;++u) {
                simdgroup_load(lhs[u],a+(i+8*u)*8+t*64,8);
                simdgroup_load(rhs[u],b+(j+8*u)*8+t*64,8,ulong2(0),true);
            }
            for(uint u=0;u<4;++u) for(uint v=0;v<4;++v)
                simdgroup_multiply_accumulate(acc[u][v],lhs[u],rhs[v],acc[u][v]);
        }
    }
    for(uint u=0;u<4;++u) for(uint v=0;v<4;++v)
        simdgroup_store(acc[u][v],values+(i+8*u)*64+j+8*v,64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint pos=tid;pos<(Up ? 1024u : 4096u);pos+=128) {
        uint token=first+pos/(Up ? 16 : 64);
        if(token>=rows) continue;
        if(Up) {
            uint c=channel+pos%16;
            float sum=0;
            for(uint r=0;r<4;++r)
                sum+=norm[token*8192+r*2048+c]*logistic(values[pos/16*64+r*16+pos%16]);
            dst[token*2048+c]=sum*.25f;
        } else {
            float v=values[pos]*.25f;
            dst[token*256+channel+pos%64]=v*logistic(v);
        }
    }
}

kernel void hc_down_inject(device const uchar *w,device const uchar *inject,
                           device const float *x,device float *low,device float *inj,
                           constant uint &rows,uint2 tile [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half a[2048],b[2048];
    threadgroup float values[4096];
    if(tile.x<4) {
        hc_panel<false>(w,x,x,low,rows,tile,tid,a,b,values);
        return;
    }
    uint row=tile.y*64+tile.x-4;
    if(row>=rows) return;
    uint lane=tid%32,col=tid/32;
    float sum=0;
    for(uint j=lane;j<2048;j+=32)
        sum+=dot(((device const float4 *)x)[row*2048+j],float4(unpack4(inject,8,col,j*4,8192)));
    sum=simd_sum(sum);
    if(!lane) inj[row*4+col]=2.f*logistic(sum*.25f);
}

kernel void hc_up_mix(device const uchar *w,device const float *low,device const float *norm,
                      device float *mixed,constant uint &rows,uint2 tile [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half a[2048],b[2048];
    threadgroup float values[4096];
    hc_panel<true>(w,low,norm,mixed,rows,tile,tid,a,b,values);
}
