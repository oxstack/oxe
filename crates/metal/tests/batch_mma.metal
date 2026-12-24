// Isolated numerical probe. Packed formats supply batch_weight and batch_post.
// Each SIMD group consumes a 16-wide K panel for eight rows and 16 outputs.
kernel void batch_mma(device const uchar *w, device const float4 *x, device float *y,
                      constant uint4 &p, uint2 tile [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float a[128], b[256];
    uint m=tile.y*8, n=tile.x*16;
    simdgroup_float8x8 c[2];
    for(uint i=0;i<2;++i) c[i]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    for(uint k=0;k<p.x;k+=16) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        uint t=m+lane/4;
        *(threadgroup float4 *)(a+lane*4)=t<p.z ? x[(t*p.x+k)/4+lane%4] : float4(0);
        for(uint i=0;i<2;++i)
            *(threadgroup float4 *)(b+lane*8+i*4)=batch_weight(w,n+lane/2,k+lane%2*8+i*4,p.x);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for(uint h=0;h<16;h+=8) {
            simdgroup_float8x8 l,r;
            simdgroup_load(l,a+h,16);
            for(uint i=0;i<2;++i) {
                simdgroup_load(r,b+i*128+h,16,ulong2(0),true);
                simdgroup_multiply_accumulate(c[i],l,r,c[i]);
            }
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=0;i<2;++i) simdgroup_store(c[i],a+i*8,16);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=lane;i<128;i+=32)
        if(m+i/16<p.z) y[(m+i/16)*p.y+n+i%16]=batch_post(a[i]);
}
