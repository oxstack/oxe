// One SIMD group owns all eight verification lanes and 16 channels.
// Avoid computing 56 padded rows or synchronizing across SIMD groups.
kernel void matrix_verify(device const uchar *w, device const float *x, device float *y,
                          constant uint4 &p, uint tile [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    threadgroup PanelScalar a[8*16], b[16*16];
    uint n = tile*16;
    simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float,8,8>(0.f);
    simdgroup_float8x8 c1 = make_filled_simdgroup_matrix<float,8,8>(0.f);
    for (uint k=0; k<p.y; k+=16) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        *(threadgroup Panel4 *)(a+lane*4) =
            Panel4(*(device const float4 *)(x+lane/4*p.y+k+lane%4*4));
        for (uint h=0; h<8; h+=4)
            *(threadgroup Panel4 *)(b+lane*8+h) = unpack4(w,p.x,n+lane/2,k+lane%2*8+h,p.y);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint t=0; t<16; t+=8) {
            PanelMatrix l,r0,r1;
            simdgroup_load(l,a+t,16);
            simdgroup_load(r0,b+t,16,ulong2(0),true);
            simdgroup_load(r1,b+128+t,16,ulong2(0),true);
            simdgroup_multiply_accumulate(c0,l,r0,c0);
            simdgroup_multiply_accumulate(c1,l,r1,c1);
        }
    }
    simdgroup_store(c0,y+n,p.z);
    simdgroup_store(c1,y+n+8,p.z);
}
