// One SIMD group per 16 channels. At M16 either launch two M8 groups
// or reuse each unpacked weight fragment across both activation tiles.
template<uint Groups>
inline void verify_panel(device const uchar *w, device const float *x, device float *y,
                         uint4 p, uint lane, threadgroup PanelScalar *a,
                         threadgroup PanelScalar *b) {
    simdgroup_float8x8 c[Groups][2];
    for (uint g=0; g<Groups; ++g)
        for (uint j=0; j<2; ++j)
            c[g][j] = make_filled_simdgroup_matrix<float,8,8>(0.f);
    for (uint k=0; k<p.y; k+=16) {
        Panel4 acts[Groups];
        for (uint g=0; g<Groups; ++g)
            acts[g] = Panel4(*(device const float4 *)(x+(8*g+lane/4)*p.y+k+lane%4*4));
        Panel4 lo = unpack4(w,p.x,p.w+lane/2,k+lane%2*8,p.y);
        Panel4 hi = unpack4(w,p.x,p.w+lane/2,k+lane%2*8+4,p.y);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint g=0; g<Groups; ++g)
            *(threadgroup Panel4 *)(a+128*g+lane*4) = acts[g];
        *(threadgroup Panel4 *)(b+lane*8) = lo;
        *(threadgroup Panel4 *)(b+lane*8+4) = hi;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint t=0; t<16; t+=8) {
            PanelMatrix r0,r1;
            simdgroup_load(r0,b+t,16,ulong2(0),true);
            simdgroup_load(r1,b+128+t,16,ulong2(0),true);
            for (uint g=0; g<Groups; ++g) {
                PanelMatrix l;
                simdgroup_load(l,a+128*g+t,16);
                simdgroup_multiply_accumulate(c[g][0],l,r0,c[g][0]);
                simdgroup_multiply_accumulate(c[g][1],l,r1,c[g][1]);
            }
        }
    }
    for (uint g=0; g<Groups; ++g)
        for (uint j=0; j<2; ++j)
            simdgroup_store(c[g][j],y+p.w+8*j+8*g*p.z,p.z);
}

kernel void matrix_verify(device const uchar *w, device const float *x, device float *y,
                          constant uint4 &p, uint2 tile [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    threadgroup PanelScalar a[16*16], b[16*16];
    uint4 shape = uint4(p.xyz,tile.x*16);
    if (p.w == 16)
        verify_panel<2>(w,x,y,shape,lane,a,b);
    else
        verify_panel<1>(w,x+tile.y*8*p.y,y+tile.y*8*p.z,shape,lane,a,b);
}
