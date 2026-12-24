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
        uint j=0;
        if ((b.start|b.stride)%4==0) {
            for (;j+4<=size && base+j+4<=prefix;j+=4) {
                uint offset=(h*128+tid)*b.stride+b.start+base+j;
                float4 value=float4(*(device const half4 *)(values+offset));
                for (uint i=0;i<4;++i) sum=fma(scores[j+i],value[i],sum);
            }
        }
        for (;j<size;++j) {
            uint i=base+j;
            float value=i<prefix ? float(values[(h*128+tid)*b.stride+b.start+i])
                                 : v[((i-prefix)*2+head)*128+tid];
            sum=fma(scores[j],value,sum);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    out[row*128+tid]=sum/mass;
}

// Each SIMD group ranks a disjoint stripe. Only its winner revisits
// its 16 entries. The final 32-way merge advances one cursor per rank.
kernel void draft_stripes(device const float *logits, device uint2 *stripes,
                          uint2 p [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    logits+=p.y*16384;
    uint first=p.x*512+lane;
    uint seen=0, index=UINT_MAX;
    float best=-INFINITY;
    for (uint rank=0;rank<64;++rank) {
        if (index==UINT_MAX) {
            best=-INFINITY;
            #pragma unroll
            for (uint i=0;i<16;++i) {
                uint j=first+i*32;
                float score=logits[j];
                if (!(seen&(1u<<i)) && score>best) {
                    best=score;
                    index=j;
                }
            }
        }
        float peak=simd_max(best);
        uint id=simd_min(peak==best ? index : UINT_MAX);
        if (!lane) stripes[(p.y*32+p.x)*64+rank]=uint2(id,as_type<uint>(peak));
        if (index==id && id!=UINT_MAX) {
            seen|=1u<<((id-first)/32);
            index=UINT_MAX;
        }
    }
}

kernel void draft_top64(device const uint2 *stripes, device uint2 *top,
                        uint row [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    stripes+=(row*32+lane)*64;
    uint cursor=0;
    uint2 item=stripes[0];
    for (uint rank=0;rank<64;++rank) {
        float score=as_type<float>(item.y);
        float peak=simd_max(score);
        uint id=simd_min(score==peak ? item.x : UINT_MAX);
        if (!lane) top[row*64+rank]=uint2(id,as_type<uint>(peak));
        if (item.x==id && id!=UINT_MAX && rank<63) item=stripes[++cursor];
    }
}

// Draft only. Keep the original four-SIMD register tile at widths 5–8.
// Both variants use the same 8x8 fragment layout and FP32 accumulation.
template<bool Wide>
kernel void draft_projection(device const uchar *w, device const float *x, device float *y,
                       constant uint *shape, uint2 p [[thread_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    uint k=shape[0], n=shape[1], rows=shape[2];
    uint r=lane/16*4+lane/2%4, c=lane/8%2*4+lane%2*2;
    uint col=p.x/32;
    // Two independent planes for 9–16 rows. Each group shares one
    // transposed 8 x 256 activation panel across 64 output channels.
    threadgroup half panel[Wide ? 256 : 1][8];
    if (Wide) {
        x+=p.y*8*k;
        y+=p.y*8*n;
        rows-=p.y*8;
    }
    uint l=min(c,rows-1)*k+r, h=min(c+1,rows-1)*k+r;
    w+=col*(k/256)*1152;
    auto acc=make_filled_simdgroup_matrix<float,8,8>(0.f);
    for (uint base=0;base<k;base+=256) {
        if (Wide) {
            for (uint i=p.x%256;i<512;i+=256) {
                auto a=(device const float4 *)(x+min(i/64,rows-1)*k+base);
                half4 v=half4(a[i%64]);
                for (uint t=0;t<4;++t) panel[i%64*4+t][i/64]=v[t];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        auto g=w+base/256*1152;
        auto scales=(device const half *)g;
        float d=float(scales[r]),m=float(scales[r+8]);
        #pragma unroll
        for (uint j=0;j<8;++j) {
            auto sc=g+32+j*12+r%4;
            uchar a=sc[0],b=sc[4],z=sc[8];
            float scale=d*float(r<4?a&63:(z&15)|((a&192)>>2));
            float bias=m*float(r<4?b&63:(z>>4)|((b&192)>>2));
            auto codes=g+128+j/2*256+r*8+c;
            #pragma unroll
            for (uint t=0;t<4;++t) {
                uchar2 bytes=*(device const uchar2 *)(codes+t*64);
                half2 weight=half2(float2((bytes>>(j%2*4))&15)*scale-bias);
                uint offset=j*32+t*8;
                simdgroup_half8x8 left,right;
                left.thread_elements()[0]=weight.x;
                left.thread_elements()[1]=weight.y;
                right.thread_elements()[0]=Wide ? panel[offset+r][c] : half(x[base+offset+l]);
                right.thread_elements()[1]=Wide ? panel[offset+r][c+1] : half(x[base+offset+h]);
                simdgroup_multiply_accumulate(acc,left,right,acc);
            }
        }
        if (Wide) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (Wide) {
        // The FC destination holds only nine rows. Never store padding.
        if (c<rows) y[c*n+col*8+r]=acc.thread_elements()[0];
        if (c+1<rows) y[(c+1)*n+col*8+r]=acc.thread_elements()[1];
    } else {
        simdgroup_store(acc,y+col*8,n,ulong2(0),true);
    }
}

template [[host_name("draft_tile")]] kernel void draft_projection<false>(
    device const uchar *,device const float *,device float *,constant uint *,uint2,uint);
template [[host_name("draft_wide")]] kernel void draft_projection<true>(
    device const uchar *,device const float *,device float *,constant uint *,uint2,uint);
