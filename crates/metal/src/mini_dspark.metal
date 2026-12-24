// Prefix K/V is materialized from verified features only. Local diffusion
// rows attend bidirectionally and are never appended to persistent state.
struct DraftShape {
    uint rows, pending, ctx, stride, start, end, position, layer;
};

kernel void draft_rotate(device float *x, device const float *norm,
                         device const float *v, device half *keys, device half *values,
                         constant DraftShape &b, constant uint &heads,
                         uint2 p [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    bool append=p.y>=b.rows;
    uint pos=append ? b.end-b.pending+p.y-b.rows : b.position+p.y;
    uint offset=(p.y*heads+p.x)*128;
    x+=offset;
    float4 z=float4(x[lane],x[lane+32],x[lane+64],x[lane+96]);
    float scale=rsqrt(simd_sum(dot(z,z))/128.f+1e-6f);
    for (uint i=lane;i<64;i+=32) {
        float theta=float(pos)*pow(5000000.f,-float(i)/64.f);
        float c=cos(theta),s=sin(theta);
        float a=x[i]*scale*norm[i], d=x[i+64]*scale*norm[i+64];
        float lo=a*c-d*s, hi=d*c+a*s;
        if (append) {
            uint h=b.layer*2+p.x;
            uint k=(h*b.ctx+pos)*128+i, j=(h*128+i)*b.stride+pos;
            keys[k]=half(lo);
            keys[k+64]=half(hi);
            values[j]=half(v[offset+i]);
            values[j+64*b.stride]=half(v[offset+i+64]);
        } else {
            x[i]=lo;
            x[i+64]=hi;
        }
    }
}

kernel void draft_attention(device const float4 *query, device const float4 *k,
                            device const float *v, device const half4 *keys,
                            device const half *values, device float *out,
                            constant DraftShape &b, uint row [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    // One SIMD group per key, one thread per value component.
    threadgroup float scores[128], peaks[4], masses[4];
    uint lane=tid%32, group=tid/32, head=row%32/16, h=b.layer*2+head;
    uint prefix=b.end-b.start, count=prefix+b.rows;
    float4 q=query[row*32+lane];
    float peak=-INFINITY, mass=0, sum=0;
    for (uint base=0;base<count;base+=128) {
        uint size=min(128u,count-base);
        for (uint j=group;j<size;j+=4) {
            uint i=base+j;
            float4 key=i<prefix ? float4(keys[(h*b.ctx+b.start+i)*32+lane])
                                : k[((i-prefix)*2+head)*32+lane];
            float s=simd_sum(dot(q,key));
            if (!lane) scores[j]=s*rsqrt(128.f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float score=tid<size ? scores[tid] : -INFINITY;
        float high=simd_max(score);
        if (!lane) peaks[group]=high;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Rescale both running sums to the new maximum before adding this tile.
        float next=max(peak,max(max(peaks[0],peaks[1]),max(peaks[2],peaks[3])));
        float scale=exp(peak-next);
        peak=next;
        float weight=exp(score-peak);
        scores[tid]=weight;
        float partial=simd_sum(weight);
        if (!lane) masses[group]=partial;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mass=mass*scale+(masses[0]+masses[1]+masses[2]+masses[3]);
        sum*=scale;
        for (uint j=0;j<size;++j) {
            uint i=base+j;
            float value=i<prefix ? float(values[(h*128+tid)*b.stride+b.start+i])
                                 : v[((i-prefix)*2+head)*128+tid];
            sum=fma(scores[j],value,sum);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    out[row*128+tid]=sum/mass;
}

// The owner of the removed maximum rescans its stripe. Break ties by
// the lowest static vocabulary row. Only 64 pairs per slot leave Metal.
kernel void draft_top64(device const float *logits, device uint2 *top,
                        uint row [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float peaks[8];
    threadgroup uint ids[8];
    uint lane=tid%32, group=tid/32;
    logits+=row*16384;
    uint2 seen=0;
    float best=-INFINITY;
    uint index=UINT_MAX;
    for (uint rank=0;rank<64;++rank) {
        if (index==UINT_MAX) {
            best=-INFINITY;
            for (uint i=0;i<64;++i) {
                uint j=i*256+tid;
                float score=logits[j];
                if (!(seen[i/32]&(1u<<(i%32))) && score>best) {
                    best=score;
                    index=j;
                }
            }
        }
        float peak=simd_max(best);
        uint id=simd_min(peak==best ? index : UINT_MAX);
        if (!lane) {
            peaks[group]=peak;
            ids[group]=id;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float candidate=lane<8 ? peaks[lane] : -INFINITY;
        peak=simd_max(candidate);
        id=simd_min(lane<8 && peak==candidate ? ids[lane] : UINT_MAX);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!tid) top[row*64+rank]=uint2(id,as_type<uint>(peak));
        if (index==id && id!=UINT_MAX) {
            uint i=index/256;
            seen[i/32]|=1u<<(i%32);
            index=UINT_MAX;
        }
    }
}

// Draft-only 8 x 16 panel. A single SIMD group stages one 32-wide K
// interval. Never substitute this half-input path in target verification.
kernel void draft_tile(device const uchar *w, device const float *x, device float *y,
                       constant uint *shape, uint group [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half a[256], b[512];
    uint k=shape[0], n=shape[1], rows=shape[2];
    uint row=lane%8, stripe=lane/8, r=row%4*2;
    auto block=w+(group*2+row/4)*(k/256)*1152;
    simdgroup_float8x8 c[2];
    for (uint i=0;i<2;++i) c[i]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    for (uint base=0;base<k;base+=256) {
        // Adjacent sub-blocks share the packed codes. Expose both
        // nibbles and the constant scale offsets to the compiler.
        auto g=block+base/256*1152;
        #pragma unroll
        for (uint j=0;j<8;++j) {
            auto scales=(device const half2 *)g;
            auto packed=*(device const uint4 *)(g+128+j/2*256+stripe*64+r*8);
            auto pair=mini_gemv_q4k_x8(g,r,j,float2(scales[r/2]),float2(scales[4+r/2]),packed);
            auto input=(device const float4 *)(x+min(row,rows-1)*k+base+j*32+stripe*8);
            half4 lo=half4(input[0]), hi=half4(input[1]);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            auto src=(threadgroup half4 *)(a+stripe*64+row*8);
            src[0]=lo;
            src[1]=hi;
            #pragma unroll
            for (uint i=0;i<2;++i) {
                Stripe s=pair.get(i);
                auto dst=(threadgroup half4 *)(b+stripe*128+(row*2+i)*8);
                dst[0]=half4(s.lo*s.d-s.m);
                dst[1]=half4(s.hi*s.d-s.m);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint t=0;t<4;++t) {
                simdgroup_half8x8 l,right;
                simdgroup_load(l,a+t*64,8);
                for (uint i=0;i<2;++i) {
                    simdgroup_load(right,b+t*128+i*64,8,ulong2(0),true);
                    simdgroup_multiply_accumulate(c[i],l,right,c[i]);
                }
            }
        }
    }
    for (uint i=0;i<2;++i) simdgroup_store(c[i],y+group*16+i*8,n);
}
