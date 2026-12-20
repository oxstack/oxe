// Qwen4 live expert audit. The caller groups the eight routes per token
// into 64-row tiles and translates logical IDs through the resident pool.
struct RoutedTile {
    uint offset;
    uint route[64];
};

template<uint Q,bool Fused=false>
kernel void qwen_pair(device const uchar *arena, device const float *x, device float *gate,
                      device float *up, device const RoutedTile *tiles, constant uint &rows,
                      uint2 p [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup PanelScalar a[2048], b[2048];
    auto tile = tiles+p.y;
    if (tile->offset==UINT_MAX) return;
    constexpr uint bytes=Q==42 ? 72 : Q==2 ? 84 : Q==3 ? 110 : Q==4 ? 144 : Q==5 ? 176 : 140;
    constexpr uint pairBytes=Fused ? bytes*4096 : 0;
    uint offset=tile->offset+(Fused ? 0 : (p.x/8)*bytes*4096);
    auto dst=Fused || p.x<8 ? gate : up;
    uint2 tilePos=Fused ? p : uint2(p.x%8,p.y);
    auto routes = tiles[p.y].route;
    uint parts = routes[16]==UINT_MAX ? 1 : routes[32]==UINT_MAX ? 2 : routes[48]==UINT_MAX ? 3 : 4;
    switch (parts) {
        case 1: matrix_tile<1,pairBytes>(arena+offset,x,dst,uint4(Q,2048,512,rows),tilePos,tid,tile->route[tid/2]/8,a,b); break;
        case 2: matrix_tile<2,pairBytes>(arena+offset,x,dst,uint4(Q,2048,512,rows),tilePos,tid,tile->route[tid/2]/8,a,b); break;
        case 3: matrix_tile<3,pairBytes>(arena+offset,x,dst,uint4(Q,2048,512,rows),tilePos,tid,tile->route[tid/2]/8,a,b); break;
        case 4: matrix_tile<4,pairBytes>(arena+offset,x,dst,uint4(Q,2048,512,rows),tilePos,tid,tile->route[tid/2]/8,a,b); break;
    }
}

#define PAIR(Q,NAME) template [[host_name(NAME)]] kernel void qwen_pair<Q>(device const uchar *, device const float *, device float *, device float *, device const RoutedTile *, constant uint &, uint2, uint);
PAIR(2,"qwen_pair2")
PAIR(3,"qwen_pair3")
PAIR(4,"qwen_pair4")
PAIR(5,"qwen_pair5")
PAIR(23,"qwen_pair_iq4")
PAIR(42,"qwen_pair42")
#undef PAIR
#define FUSED(Q) template [[host_name("qwen_swiglu" #Q)]] kernel void qwen_pair<Q,true>(device const uchar *, device const float *, device float *, device float *, device const RoutedTile *, constant uint &, uint2, uint);
FUSED(4)
FUSED(23)
#undef FUSED

kernel void qwen_swish(device float *gate, device const float *up, uint2 pos [[thread_position_in_grid]]) {
    uint i = pos.y*32768+pos.x;
    float g = gate[i];
    gate[i] = (g/(1.f+exp(-g)))*up[i];
}

kernel void qwen_swish_active(device float *gate, device const float *up,
                       device const RoutedTile *tiles, uint2 pos [[thread_position_in_grid]]) {
    if (tiles[pos.y].offset == UINT_MAX || tiles[pos.y].route[pos.x/512] == UINT_MAX) return;
    uint i = pos.y*32768+pos.x;
    float g = gate[i];
    gate[i] = (g/(1.f+exp(-g)))*up[i];
}

template<uint Q>
kernel void qwen_down_panel(device const uchar *arena, device const float *x, device float *y,
                      device const RoutedTile *tiles, constant uint &gate_bytes,
                      uint2 p [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup PanelScalar a[2048], b[2048];
    if (tiles[p.y].offset==UINT_MAX) return;
    uint offset = tiles[p.y].offset+gate_bytes*2;
    auto routes = tiles[p.y].route;
    uint parts = routes[16]==UINT_MAX ? 1 : routes[32]==UINT_MAX ? 2 : routes[48]==UINT_MAX ? 3 : 4;
    switch (parts) {
        case 1: matrix_tile<1>(arena+offset,x,y,uint4(Q,512,2048,UINT_MAX),p,tid,p.y*64+tid/2,a,b); break;
        case 2: matrix_tile<2>(arena+offset,x,y,uint4(Q,512,2048,UINT_MAX),p,tid,p.y*64+tid/2,a,b); break;
        case 3: matrix_tile<3>(arena+offset,x,y,uint4(Q,512,2048,UINT_MAX),p,tid,p.y*64+tid/2,a,b); break;
        case 4: matrix_tile<4>(arena+offset,x,y,uint4(Q,512,2048,UINT_MAX),p,tid,p.y*64+tid/2,a,b); break;
    }
}

#define DOWN(Q,NAME) template [[host_name(NAME)]] kernel void qwen_down_panel<Q>(device const uchar *, device const float *, device float *, device const RoutedTile *, constant uint &, uint2, uint);
DOWN(2,"qwen_down2")
DOWN(3,"qwen_down3")
DOWN(4,"qwen_down4")
DOWN(5,"qwen_down")
DOWN(42,"qwen_down42")
#undef DOWN

// Restore route-major order directly in the graph output allocation.
kernel void qwen_scatter(device const float4 *src, device float4 *dest,
                         device const RoutedTile *tiles, constant uint2 &span, uint2 p [[thread_position_in_grid]]) {
    uint route = tiles[p.y/64].route[p.y%64];
    if (route >= span.x && route < span.y)
        dest[(route-span.x)*512+p.x] = src[p.y*512+p.x];
}

// Short windows share a weight fragment across up to eight routes. Each
// SIMD group owns eight output channels. Keep gate and up in registers
// and scatter the result directly, without 64-row padding or a swish pass.
template<uint Q>
kernel void qwen_window(device const uchar *arena, device const float *input,
                        device float *output, device const RoutedTile *tiles,
                        constant uint &gate_bytes, uint2 tile [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    constexpr bool down = Q == 5;
    constexpr uint width = down ? 512 : 2048;
    constexpr uint channels = down ? 2048 : 512;
    // Same Apple 8x8 fragment layout as the resident QSA kernel.
    uint r = lane/16*4 + lane/2%4, c = lane/8%2*4 + lane%2*2;
    uint route = tiles[tile.y].route[r];
    uint row = down ? route : route/8;
    auto w = arena + tiles[tile.y].offset + (down ? 2*gate_bytes : 0);
    auto gate = make_filled_simdgroup_matrix<float,8,8>(0.f);
    auto up = make_filled_simdgroup_matrix<float,8,8>(0.f);
    // Dequantize each weight once per eight routes. Two consecutive
    // K fragments use all four codes loaded by each SIMD lane.
    uint src = (c%4)*2 + (c/4)*16 + r/4;
    for (uint k=0; k<width; k+=16) {
        uint n = tile.x*8+r;
        half4 wa = unpack4(w,Q,n,k+c*2,width);
        half4 wb = 0;
        if (!down) wb = unpack4(w+gate_bytes,Q,n,k+c*2,width);
        for (uint h=0; h<2; ++h) {
            simdgroup_half8x8 x, a, b;
            float2 v = 0;
            if (route != UINT_MAX)
                v = *(device const float2 *)(input + row*width + k+8*h+c);
            for (uint j=0; j<2; ++j) {
                x.thread_elements()[j] = half(v[j]);
                a.thread_elements()[j] = simd_shuffle(wa,ushort(src+2*j+8*h))[r%4];
                if (!down)
                    b.thread_elements()[j] = simd_shuffle(wb,ushort(src+2*j+8*h))[r%4];
            }
            simdgroup_multiply_accumulate(gate,x,a,gate);
            if (!down) simdgroup_multiply_accumulate(up,x,b,up);
        }
    }
    if (route == UINT_MAX) return;
    for (uint j=0; j<2; ++j) {
        float g = gate.thread_elements()[j];
        output[route*channels+tile.x*8+c+j] =
            down ? g : (g/(1.f+exp(-g)))*up.thread_elements()[j];
    }
}
#define WINDOW(Q) template [[host_name("qwen_window" #Q)]] kernel void qwen_window<Q>(device const uchar *, device const float *, device float *, device const RoutedTile *, constant uint &, uint2, uint);
WINDOW(4)
WINDOW(23)
WINDOW(5)
#undef WINDOW
