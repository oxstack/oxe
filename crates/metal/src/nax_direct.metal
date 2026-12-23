// Define OXE_BITS as 4 or 8. K is a multiple of 64, N a multiple of 64.
// Shape buffer is { M, N, K }. Weights are N x K, low nibble first.
#include <metal_stdlib>
using namespace metal;
#ifndef OXE_BITS
#define OXE_BITS 4
#endif
#if OXE_BITS != 4 && OXE_BITS != 8
#error "OXE_BITS must be 4 or 8"
#endif
#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#if OXE_BITS == 4
using Packed = uint4b_format;
#else
using Packed = uint8_t;
#endif
// Dispatch (N/64, ceil(M/32)) threadgroups of 128 threads.
kernel void nax_direct(device const half *a [[buffer(0)]],
                       device const uchar *w [[buffer(1)]],
                       device const float *s [[buffer(2)]],
                       device const float *b [[buffer(3)]],
                       device float *y [[buffer(4)]],
                       constant uint *shape [[buffer(5)]],
                       uint2 tile [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]]) {
    uint n = shape[1], k = shape[2], groups = k / 64;
    uint row = tile.y * 32, col = tile.x * 64;
    if (row >= shape[0] || col >= n) return;
    uint rows = min(32u, shape[0] - row);
    auto x = tensor<device const half, dextents<int,2>, tensor_inline>(
        a + ulong(row)*k, dextents<int,2>{int(k),int(rows)}, array<int,2>{1,int(k)});
    auto q = tensor<device const Packed, dextents<int,2>, tensor_inline>(
        w + ulong(col)*(k/(8/OXE_BITS)), dextents<int,2>{int(k),64}, array<int,2>{1,int(k)});
    constexpr auto desc = matmul2d_descriptor(32,64,64,false,true,false,
                                             matmul2d_descriptor::mode::multiply);
    matmul2d<desc,execution_simdgroups<4>> op;
    using X = decltype(x.slice<64,dynamic_extent>(0,0));
    using Q = decltype(q.slice<64,64>(0,0));
    auto part = op.get_destination_cooperative_tensor<X,Q,float>();
    auto total = op.get_destination_cooperative_tensor<X,Q,float>();
    threadgroup float sums[32];
    for (uint g=0; g<groups; ++g) {
        if (tid < rows) {
            float sum = 0;
            for (uint j=0; j<64; ++j) sum += float(a[ulong(row+tid)*k + g*64+j]);
            sums[tid] = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto left = x.slice<64,dynamic_extent>(int(g*64),0);
        auto right = q.slice<64,64>(int(g*64),0);
        op.run(left,right,part);
        #pragma unroll
        for (ushort i=0; i<total.get_capacity(); ++i) {
            if (!total.is_valid_element(i)) continue;
            auto ij = total.get_multidimensional_index(i);
            uint r = uint(ij[1]), c = uint(ij[0]);
            if (r >= rows || c >= 64) continue;
            ulong off = ulong(col+c)*groups + g;
            if (g == 0) {
                total[i] = fma(s[off], part[i], b[off] * sums[r]);
            } else {
                total[i] = fma(s[off], part[i], fma(b[off], sums[r], total[i]));
            }
            if (g+1 == groups) y[ulong(row+r)*n+col+c] = total[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#else
// Metal 3 fallback dispatches one thread per (column, row).
kernel void packed_scalar(device const half *a [[buffer(0)]],
                          device const uchar *w [[buffer(1)]],
                          device const float *s [[buffer(2)]],
                          device const float *b [[buffer(3)]],
                          device float *y [[buffer(4)]],
                          constant uint *shape [[buffer(5)]],
                          uint2 pos [[thread_position_in_grid]]) {
    if (pos.x >= shape[1] || pos.y >= shape[0]) return;
    uint k = shape[2];
    float v = 0;
    for (uint j=0; j<k; ++j) {
        ulong i = ulong(pos.x)*k+j;
#if OXE_BITS == 4
        uint q = (w[i/2] >> (4*(i&1))) & 15;
#else
        uint q = w[i];
#endif
        v += float(a[ulong(pos.y)*k+j])*(s[i/64]*float(q)+b[i/64]);
    }
    y[ulong(pos.y)*shape[1]+pos.x] = v;
}
#endif
