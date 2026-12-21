// Q6_K x8 -> 128 bytes of nibbles, 18 bytes of scales and 64 bytes
// of residues per block. One SIMD group owns a 2048-wide vocabulary row.
kernel void planes_pack(device const uchar *w, device uint *high, device uchar *meta,
                        device ushort *low, uint row [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    uint r=row%8;
    for(uint b=0;b<8;++b) {
        auto p=w+(row/8*8+b)*1680;
        uint block=row*8+b;
        if(lane<16) meta[block*18+lane]=p[16+lane*8+r];
        if(lane<2) meta[block*18+16+lane]=p[2*r+lane];
        auto a=p+144+(lane/16*8+lane%8)*64+r*8;
        auto h=p+1168+(lane/16*4+lane%4)*64+r*8;
        uint top=0,bottom=0;
        for(uint j=0;j<8;++j) {
            uint code=((a[j]>>(lane/8%2*4))&15)|(((h[j]>>(lane/4%4*2))&3)<<4);
            top|=(code>>2)<<(4*j);
            bottom|=(code&3)<<(2*j);
        }
        high[block*32+lane]=top;
        low[block*32+lane]=ushort(bottom);
    }
}

// Reconstruct the original half conversion before each dot. Scalar
// high-dot + low-dot cannot reproduce rounding at this boundary.
struct PlaneBase { int2 codes; float scale; };
inline float4 plane_weights(int codes,float scale,uint bits) {
    uint4 residual=(uint4(bits)>>uint4(0,2,4,6))&3;
    return float4(half4(scale*(float4(as_type<char4>(codes))+float4(residual))));
}
inline PlaneBase plane_base(uint hi,device const uchar *meta,uint block,uint lane) {
    auto p=meta+18*block;
    float scale=float(*(device const half *)(p+16))*char(p[lane/2]);
    uint4 shift=uint4(0,4,8,12);
    return {int2(as_type<int>(char4(int4((uint4(hi)>>shift)&15)*4-32)),
                 as_type<int>(char4(int4((uint4(hi)>>(shift+16))&15)*4-32))),scale};
}
inline float plane_dot(float s,PlaneBase a,ushort lo,device const float4 *x) {
    s+=dot(plane_weights(a.codes.x,a.scale,lo),x[0]);
    s+=dot(plane_weights(a.codes.y,a.scale,lo>>8),x[1]);
    return s;
}

kernel void planes_seed(device const uint *high,device const uchar *meta,device const ushort *low,
                        device const float4 *x,device float *scores,device const uint *hot,
                        uint t [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    uint row=hot[t];
    float sum=0;
    for(uint b=0;b<8;++b) {
        uint block=row*8+b,j=block*32+lane;
        sum=plane_dot(sum,plane_base(high[j],meta,block,lane),low[j],x+b*64+lane*2);
    }
    float score=simd_sum(sum);
    if(!lane) scores[row]=score;
}
kernel void planes_cut(device const float *scores,device const uint *hot,device float *cut,
                       uint lane [[thread_index_in_simdgroup]]) {
    float best=-INFINITY;
    for(uint i=lane;i<1025;i+=32) best=max(best,scores[hot[i]]);
    float s=simd_max(best);
    if(!lane) *cut=s;
}

// The two endpoints for each code enclose every possible residual in
// [0,3]. Select by activation sign after half rounding, then follow the
// dense dot and SIMD order. This also handles negative group scales.
kernel void planes_bound(device const uint4 *high,device const uchar *meta,device const float4 *x,
                         device const float *cut,device atomic_uint *grid,device uint *ids,
                         device PlaneBase *bases,device float *scores,device const uint *cold,
                         uint t [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    uint row=cold[t];
    PlaneBase cache[8];
    float upper=0;
    for(uint b=0;b<8;++b) {
        uint block=row*8+b;
        uint4 v=high[block*8+lane/4];
        PlaneBase a=plane_base(v[lane%4],meta,block,lane);
        cache[b]=a;
        for(uint h=0;h<2;++h) {
            float4 u=x[b*64+lane*2+h];
            float4 left=plane_weights(a.codes[h],a.scale,0);
            float4 right=plane_weights(a.codes[h],a.scale,255);
            upper+=dot(select(min(left,right),max(left,right),u>=0),u);
        }
    }
    float bound=nextafter(simd_sum(upper),INFINITY);
    if(isfinite(bound) && bound<*cut) {
        if(!lane) scores[row]=-INFINITY;
        return;
    }
    uint slot=0;
    if(!lane) {
        slot=atomic_fetch_add_explicit(grid,1u,memory_order_relaxed);
        ids[slot]=row;
    }
    slot=simd_broadcast_first(slot);
    for(uint b=0;b<8;++b) bases[slot*256+b*32+lane]=cache[b];
}
kernel void planes_low(device const ushort *low,device const float4 *x,device const uint *ids,
                       device const PlaneBase *bases,device float *scores,
                       uint slot [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    uint row=ids[slot];
    float sum=0;
    for(uint b=0;b<8;++b) {
        uint j=b*32+lane;
        sum=plane_dot(sum,bases[slot*256+j],low[row*256+j],x+j*2);
    }
    float score=simd_sum(sum);
    if(!lane) scores[row]=score;
}
