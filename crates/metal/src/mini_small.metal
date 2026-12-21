// Share one 64x32 activation panel between 32 query and 32 gate channels.
// The two matrices need not be adjacent in the mapped weight arena.
kernel void mini_q_gate(device const uchar *q,device const uchar *gate,device const float *x,
                        device float *a,device float *b,constant uint &rows,
                        uint2 tile [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half acts[2048], weights[2048];
    uint first=tile.y*64, col=tile.x*32, row=tid/64*32;
    uint input=min(first+tid/2,rows-1);
    simdgroup_float8x8 sum[4][4];
    for (uint i=0;i<4;++i)
        for (uint j=0;j<4;++j)
            sum[i][j]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    for (uint k=0;k<2048;k+=32) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint h=0;h<4;++h) {
            uint off=tid%2*16+h*4;
            uint idx=tid/2*32+off;
            *(threadgroup half4 *)(acts+idx)=half4(*(device const float4 *)(x+input*2048+k+off));
            *(threadgroup half4 *)(weights+idx)=unpack4(tid<64 ? q : gate,4,col+tid/2%32,k+off,2048);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint t=0;t<32;t+=8) {
            simdgroup_half8x8 left[4],right[4];
            for (uint i=0;i<4;++i) {
                simdgroup_load(left[i],acts+(row+i*8)*32+t,32);
                simdgroup_load(right[i],weights+(tid/32%2*32+i*8)*32+t,32,ulong2(0),true);
            }
            for (uint i=0;i<4;++i)
                for (uint j=0;j<4;++j)
                    simdgroup_multiply_accumulate(sum[i][j],left[i],right[j],sum[i][j]);
        }
    }
    auto dest=tid/32%2 ? b : a;
    for (uint i=0;i<4;++i)
        for (uint j=0;j<4;++j)
            simdgroup_store(sum[i][j],dest+(first+row+i*8)*4096+col+j*8,4096);
}
