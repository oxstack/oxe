#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

// Match fg_gdn_slab4_step's four NEON vector accumulators, then its
// pairwise horizontal reduction. Two independent rows share a SIMD group.
inline float gdn_reduce(float x) {
    x += simd_shuffle_xor(x, 8);
    x += simd_shuffle_xor(x, 4);
    x += simd_shuffle_xor(x, 1);
    return x + simd_shuffle_xor(x, 2);
}

// Qwen4-35B prefill recurrence only. Post-convolution Q/K are normalized.
// gates holds {exp(g), beta}, so the caller controls exponential rounding.
// One 32-thread group per pair of state rows, 64 groups per value head.
// Retain each row across the prompt and commit the final state once.
kernel void gdn_prefill(device const float *query, device const float *key,
                        device const float *value, device const float2 *gates,
                        device float *state, device float *out, constant uint &rows,
                        uint2 tile [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    uint h = tile.y, row = 2*tile.x + lane/16, col = lane%16;
    state += (h*128+row)*128 + col;
    float s[8];
    for (uint i = 0; i < 8; ++i) s[i] = state[i*16];
    for (uint t = 0; t < rows; ++t) {
        uint qk = (t*16+h%16)*128 + col;
        uint v = (t*32+h)*128 + row;
        float2 gate = gates[t*32+h];
        float dot = 0;
        for (uint i = 0; i < 8; ++i) {
            s[i] *= gate.x;
            dot = fma(s[i], key[qk+i*16], dot);
        }
        float delta = (value[v] - gdn_reduce(dot)) * gate.y;
        float y = 0;
        for (uint i = 0; i < 8; ++i) {
            s[i] = fma(key[qk+i*16], delta, s[i]);
            y = fma(s[i], query[qk+i*16], y);
        }
        y = gdn_reduce(y);
        if (col == 0) out[v] = y * 0.08838834764831845f;
    }
    for (uint i = 0; i < 8; ++i) state[i*16] = s[i];
}
