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
    threadgroup float scores[4360], peaks[4], masses[4];
    uint lane=tid%32, group=tid/32, head=row%32/16, h=b.layer*2+head;
    uint prefix=b.end-b.start, count=prefix+b.rows;
    float4 q=query[row*32+lane];
    for (uint i=group;i<count;i+=4) {
        float4 key=i<prefix ? float4(keys[(h*b.ctx+b.start+i)*32+lane])
                            : k[((i-prefix)*2+head)*32+lane];
        float s=simd_sum(dot(q,key));
        if (!lane) scores[i]=s*rsqrt(128.f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float peak=-INFINITY;
    for (uint i=tid;i<count;i+=128) peak=max(peak,scores[i]);
    peak=simd_max(peak);
    if (!lane) peaks[group]=peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    peak=max(max(peaks[0],peaks[1]),max(peaks[2],peaks[3]));
    float mass=0;
    for (uint i=tid;i<count;i+=128) {
        scores[i]=exp(scores[i]-peak);
        mass+=scores[i];
    }
    mass=simd_sum(mass);
    if (!lane) masses[group]=mass;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mass=masses[0]+masses[1]+masses[2]+masses[3];
    float sum=0;
    for (uint i=0;i<prefix;++i)
        sum=fma(scores[i],float(values[(h*128+tid)*b.stride+b.start+i]),sum);
    for (uint i=0;i<b.rows;++i)
        sum=fma(scores[prefix+i],v[(i*2+head)*128+tid],sum);
    out[row*128+tid]=sum/mass;
}
