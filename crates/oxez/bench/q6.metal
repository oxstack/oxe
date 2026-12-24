#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

// One row per lane, 32 independent states per SIMD group. The encoder
// serializes renormalization bytes in ascending active-lane order.
kernel void head(device const uchar *w, device const uint *offsets,
                 device const uchar *stream, device const uint *table,
                 device const float *x, device float *y, device uchar *check,
                 uint row [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint lut[4096];
    uint pos = 0, state = 0;
#if PACKED
    for (uint i = lane; i < 4096; i += 32) lut[i] = table[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    pos = offsets[row / 32];
    for (uint i = 0; i < 4; ++i) state |= uint(stream[pos + i * 32 + lane]) << (8 * i);
    pos += 128;
#endif
    float sum = 0;
    for (uint b = 0; b < 8; ++b) {
        uint block = row * 8 + b;
        device const uchar *p = w + block * (PACKED ? 146 : 210);
        device const uchar *sc = p + (PACKED ? 128 : 192);
        float d = float(as_type<half>(ushort(ushort(sc[16]) | (ushort(sc[17]) << 8))));
#if CHECK
        for (uint j = 0; j < 128; ++j) check[210 * block + j] = p[j];
        for (uint j = 0; j < 18; ++j) check[210 * block + 192 + j] = sc[j];
#endif
        for (uint i = 0; i < 64; ++i) {
#if PACKED
            uint entry = lut[state & 4095];
            uint hi = entry >> 24;
            state = ((entry >> 12) & 4095) * (state >> 12) + (entry & 4095);
            for (uint step = 0; step < 2; ++step) {
                uint need = state < 65536;
                uint index = simd_prefix_exclusive_sum(need);
                if (need) state = (state << 8) | stream[pos + index];
                pos += simd_sum(need);
            }
#else
            uint hi = p[128 + i];
#endif
#if CHECK
            check[210 * block + 128 + i] = uchar(hi);
#endif
            for (uint j = 0; j < 4; ++j) {
                uint k = i / 32 * 128 + j * 32 + i % 32;
                uint lo = p[i / 32 * 64 + j % 2 * 32 + i % 32] >> (j / 2 * 4);
                int q = int((lo & 15) | (((hi >> (2 * j)) & 3) << 4)) - 32;
                sum += d * float(as_type<char>(sc[k / 16])) * float(q) * x[b * 256 + k];
            }
        }
    }
    y[row] = sum;
}
