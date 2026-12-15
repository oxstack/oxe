// Qwen4 live expert audit. The caller groups the eight routes per token
// into 64-row tiles and translates logical IDs through the resident pool.
struct RoutedTile {
    uint offset;
    uint route[64];
};

template<uint Q>
kernel void qwen_pair(device const uchar *arena, device const float *x, device float *gate,
                      device float *up, device const RoutedTile *tiles, constant uint &rows,
                      uint2 p [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup PanelScalar a[2048], b[2048];
    auto tile = tiles+p.y;
    if (tile->offset==UINT_MAX) return;
    uint offset = tile->offset+(p.x/8)*(Q==4 ? 144u : 140u)*4096;
    auto routes = tiles[p.y].route;
    uint parts = routes[16]==UINT_MAX ? 1 : routes[32]==UINT_MAX ? 2 : routes[48]==UINT_MAX ? 3 : 4;
    switch (parts) {
        case 1: matrix_tile<1>(arena+offset,x,p.x<8 ? gate : up,uint4(Q,2048,512,rows),uint2(p.x%8,p.y),tid,tile->route[tid/2]/8,a,b); break;
        case 2: matrix_tile<2>(arena+offset,x,p.x<8 ? gate : up,uint4(Q,2048,512,rows),uint2(p.x%8,p.y),tid,tile->route[tid/2]/8,a,b); break;
        case 3: matrix_tile<3>(arena+offset,x,p.x<8 ? gate : up,uint4(Q,2048,512,rows),uint2(p.x%8,p.y),tid,tile->route[tid/2]/8,a,b); break;
        case 4: matrix_tile<4>(arena+offset,x,p.x<8 ? gate : up,uint4(Q,2048,512,rows),uint2(p.x%8,p.y),tid,tile->route[tid/2]/8,a,b); break;
    }
}

template [[host_name("qwen_pair4")]] kernel void qwen_pair<4>(
    device const uchar *, device const float *, device float *, device float *,
    device const RoutedTile *, constant uint &, uint2, uint);
template [[host_name("qwen_pair_iq4")]] kernel void qwen_pair<23>(
    device const uchar *, device const float *, device float *, device float *,
    device const RoutedTile *, constant uint &, uint2, uint);

kernel void qwen_swish(device float *gate, device const float *up, uint2 pos [[thread_position_in_grid]]) {
    uint i = pos.y*32768+pos.x;
    float g = gate[i];
    gate[i] = (g/(1.f+exp(-g)))*up[i];
}

kernel void qwen_down(device const uchar *arena, device const float *x, device float *y,
                      device const RoutedTile *tiles, constant uint &gate_bytes,
                      uint2 p [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup PanelScalar a[2048], b[2048];
    if (tiles[p.y].offset==UINT_MAX) return;
    uint offset = tiles[p.y].offset+gate_bytes*2;
    auto routes = tiles[p.y].route;
    uint parts = routes[16]==UINT_MAX ? 1 : routes[32]==UINT_MAX ? 2 : routes[48]==UINT_MAX ? 3 : 4;
    switch (parts) {
        case 1: matrix_tile<1>(arena+offset,x,y,uint4(5,512,2048,UINT_MAX),p,tid,p.y*64+tid/2,a,b); break;
        case 2: matrix_tile<2>(arena+offset,x,y,uint4(5,512,2048,UINT_MAX),p,tid,p.y*64+tid/2,a,b); break;
        case 3: matrix_tile<3>(arena+offset,x,y,uint4(5,512,2048,UINT_MAX),p,tid,p.y*64+tid/2,a,b); break;
        case 4: matrix_tile<4>(arena+offset,x,y,uint4(5,512,2048,UINT_MAX),p,tid,p.y*64+tid/2,a,b); break;
    }
}

// Restore route-major order directly in the graph output allocation.
kernel void qwen_scatter(device const float4 *src, device float4 *dest,
                         device const RoutedTile *tiles, constant uint2 &span, uint2 p [[thread_position_in_grid]]) {
    uint route = tiles[p.y/64].route[p.y%64];
    if (route >= span.x && route < span.y)
        dest[(route-span.x)*512+p.x] = src[p.y*512+p.x];
}
