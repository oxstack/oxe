#ifdef PANEL_BF16
using PanelScalar = bfloat;
using Panel4 = bfloat4;
using PanelMatrix = simdgroup_bfloat8x8;
#else
using PanelScalar = half;
using Panel4 = half4;
using PanelMatrix = simdgroup_half8x8;
#endif

// Each thread unpacks two aligned eight-code segments from the CPU cache.
// Keep scales in float until the final conversion to the matrix operand.
inline Panel4 unpack4(device const uchar *w, uint q, uint n, uint k, uint stride) {
    uint r = n % 8, j = k % 256 / 8;
    if (q == 8) {
        w += (n / 4 * (stride / 32) + k / 32) * 136;
        return Panel4(float(((device const half *)w)[n%4]) *
            float4(*(device const char4 *)(w+k%8+8+(j%4*4+n%4)*8)));
    }
    w += (n / 8 * (stride / 256) + k / 256) * (q == 4 ? 1152 : q == 5 ? 1408 : 1680);
    float d = ((device const half *)w)[r];
    if (q == 4 || q == 5) {
        device const uchar *s = w + 32 + j/4*12 + r%4;
        uint sc = r < 4 ? s[0]&63 : (s[8]&15) | ((s[0]>>6)<<4);
        uint bias = r < 4 ? s[4]&63 : (s[8]>>4) | ((s[4]>>6)<<4);
        // The Q5_K x8 pack inserts four 64-byte high-bit stripes before
        // the Q4-style nibbles. Each bit selects a 32-element sub-block.
        device const uchar *stripe = w + 128 + j%4*64 + r*8 + k%8;
        uchar4 lo = *(device const uchar4 *)(stripe + (q == 5 ? 256 : 0) + j/8*256);
        uchar4 code = (lo >> (j/4%2*4)) & 15;
        if (q == 5) {
            uchar4 hi = *(device const uchar4 *)stripe;
            code |= ((hi >> (j/4)) & 1) << 4;
        }
        return Panel4((d*sc)*float4(code) -
                     float(((device const half *)w)[8+r])*bias);
    }
    uchar4 lo = *(device const uchar4 *)(w+k%8+144+(j/16*8+j%8)*64+r*8);
    uchar4 hi = *(device const uchar4 *)(w+k%8+1168+(j/16*4+j%4)*64+r*8);
    uchar4 code = ((lo >> (j/8%2*4)) & 15) | (((hi >> (j/4%4*2)) & 3)<<4);
    return Panel4((d*char(w[16+j/2*8+r]))*(float4(code)-32.f));
}

// Four SIMD groups share a 64x32 panel of each operand. Each group owns
// 32x32 outputs, with FP32 accumulators persistent across the K loop.
inline void matrix_tile(device const uchar *w, device const float *x, device float *y,
                        uint4 p, uint2 tile, uint tid, uint input,
                        threadgroup PanelScalar *a, threadgroup PanelScalar *b) {
    uint m = tile.y*64, n = tile.x*64;
    uint i = tid/64*32, j = tid/32%2*32;
    simdgroup_float8x8 c[4][4];
    for (uint u=0; u<4; ++u)
        for (uint v=0; v<4; ++v)
            c[u][v] = make_filled_simdgroup_matrix<float,8,8>(0.f);
    for (uint k=0; k<p.y; k+=32) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint col = tid%2*16;
        for (uint h=0; h<16; h+=4) {
            *(threadgroup Panel4 *)(a+tid*16+h) = input < p.w ?
                Panel4(*(device const float4 *)(x+input*p.y+k+col+h)) : Panel4(0);
            *(threadgroup Panel4 *)(b+tid*16+h) = unpack4(w,p.x,n+tid/2,k+col+h,p.y);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint t=0; t<32; t+=8) {
            PanelMatrix l[4], r[4];
            for (uint u=0; u<4; ++u) {
                simdgroup_load(l[u],a+(i+8*u)*32+t,32);
                simdgroup_load(r[u],b+(j+8*u)*32+t,32,ulong2(0),true);
            }
            for (uint u=0; u<4; ++u)
                for (uint v=0; v<4; ++v)
                    simdgroup_multiply_accumulate(c[u][v],l[u],r[v],c[u][v]);
        }
    }
    // Output allocations round up to 64 rows. Consumers read only p.w.
    for (uint u=0; u<4; ++u)
        for (uint v=0; v<4; ++v)
            simdgroup_store(c[u][v],y+(m+i+8*u)*p.z+n+j+8*v,p.z);
}

kernel void matrix_panel(device const uchar *w, device const float *x, device float *y,
                         constant uint4 &p, uint2 tile [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
    threadgroup PanelScalar a[2048], b[2048];
    matrix_tile(w, x, y, p, tile, tid, tile.y*64+tid/2, a, b);
}

// One descriptor per group of up to 64 routes to the same expert.
// Gather activations directly, without duplicating input rows on the CPU.
struct ExpertTile { uint offset; uint token[64]; };
kernel void routed_panel(device const uchar *w, device const float *x, device float *y,
                         constant uint4 &p, device const ExpertTile *routes,
                         uint2 tile [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
    threadgroup PanelScalar a[2048], b[2048];
    device const ExpertTile &route = routes[tile.y];
    matrix_tile(w + route.offset, x, y, p, tile, tid, route.token[tid/2], a, b);
}
