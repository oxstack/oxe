// One SIMD group per token selects the top 16. Each expert occurs at most
// once per token, so an eight-row fragment holds every occurrence.
kernel void mini_compact(device const float *prob, device const float *bias,
                         device Route *routes, device atomic_uint *counts,
                         device uint *starts, device uint *experts, device uint *tokens,
                         constant float &scale, constant uint &rows,
                         uint tid [[thread_index_in_threadgroup]]) {
    uint lane=tid%32, t=tid/32;
    if (t<rows) select_routes(prob,bias,routes,counts,scale,t,lane);
    threadgroup_barrier(mem_flags::mem_device);
    if (t==0) {
        uint base=0;
        for (uint e=lane;e<160;e+=32) {
            uint live=atomic_load_explicit(counts+e,memory_order_relaxed)!=0;
            uint slot=base+simd_prefix_exclusive_sum(live);
            starts[e]=slot*8;
            if (live) experts[slot]=e;
            base+=simd_sum(live);
        }
        if (!lane) starts[160]=base;
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (tid<rows*16) {
        uint row=starts[routes[tid].expert]+routes[tid].rank;
        tokens[row]=tid/16;
        routes[tid].rank=row;
    }
}

// Four 8x8 fragments per SIMD group. Keep the panel K order (including
// half operand rounding) instead of reducing independent lane dot products.
// For paired projections two fragments belong to each matrix.
template<uint Q, uint K, uint N, bool Pair>
inline void mini_tile(device const uchar *w, device const uchar *other,
                      device const float *x, device float *y, device float *z,
                      uint col, uint input, uint lane, threadgroup half *panel) {
    simdgroup_float8x8 sum[4];
    for (uint i=0;i<4;++i) sum[i]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    uint c=lane/8%2*4+lane%2*2;
    // R=4. Each lane unpacks four adjacent output rows for one
    // eight-element slice. Four slices share a single panel barrier.
    uint row=lane%8*4, slice=lane/8*8;
    uint n=col+(Pair ? row%16 : row);
    auto weights=Pair && row>=16 ? other : w;
    for (uint k=0;k<K;k+=32) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint h=0;h<4;++h) {
            auto dst=(threadgroup half4 *)(panel+slice*32+(row+h)*8);
            dst[0]=unpack4(weights,Q,n+h,k+slice,K);
            dst[1]=unpack4(weights,Q,n+h,k+slice+4,K);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint t=0;t<32;t+=8) {
            half2 a=half2(*(device const float2 *)(x+input*K+k+t+c));
            simdgroup_half8x8 left;
            left.thread_elements()[0]=a.x;
            left.thread_elements()[1]=a.y;
            for (uint i=0;i<4;++i) {
                simdgroup_half8x8 right;
                simdgroup_load(right,panel+t*32+i*64,8,ulong2(0),true);
                simdgroup_multiply_accumulate(sum[i],left,right,sum[i]);
            }
        }
    }
    for (uint i=0;i<4;++i) {
        auto dest=Pair && i>=2 ? z : y;
        simdgroup_store(sum[i],dest+col+(Pair ? i%2 : i)*8,N);
    }
}

kernel void mini_pair(device const uchar *gate,device const uchar *up,device const float *x,
                      device float *y,device const uint *starts,device const uint *experts,
                      device const uint *tokens,constant uint &rows,device float *z,
                      uint2 tile [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    if (tile.y>=starts[160]) return;
    uint offset=experts[tile.y]*512*8*144;
    uint r=lane/16*4+lane/2%4;
    uint input=min(tokens[tile.y*8+r],rows-1);
    threadgroup half panel[1024];
    mini_tile<4,2048,512,true>(gate+offset,up+offset,x,y+tile.y*4096,z+tile.y*4096,
                               tile.x*16,input,lane,panel);
}

template<uint Q>
kernel void mini_down(device const uchar *w,device const float *x,device float *y,
                      device const uint *starts,device const uint *experts,
                      uint2 tile [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    if (tile.y>=starts[160]) return;
    uint offset=experts[tile.y]*2048*2*(Q==4 ? 144 : 210);
    uint r=lane/16*4+lane/2%4;
    threadgroup half panel[1024];
    mini_tile<Q,512,2048,false>(w+offset,w,x,y+tile.y*16384,y,tile.x*32,tile.y*8+r,lane,panel);
}
template [[host_name("mini_down4")]] kernel void mini_down<4>(
    device const uchar *,device const float *,device float *,device const uint *,device const uint *,uint2,uint);
template [[host_name("mini_down6")]] kernel void mini_down<6>(
    device const uchar *,device const float *,device float *,device const uint *,device const uint *,uint2,uint);

kernel void mini_head(device const uchar *w,device const float *x,device float *y,
                      uint tile [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half panel[1024];
    mini_tile<6,2048,130560,false>(w,w,x,y,y,tile*32,0,lane,panel);
}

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
