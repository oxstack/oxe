#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

// One SIMD group owns one output channel and up to four routed tokens.
// Integer sums may be reassociated. Float updates stay in GGUF block order.
template <uint q, uint width, bool lanes>
inline void project(device const uchar *weights, device const char *acts, device float *out,
                    uint4 shape, uint2 pos, uint lane) {
    uint blocks = shape.y, cols = shape.z;
    uint group = q == 8 ? 4 : 8;
    uint row = pos.x % group;
    uint wb = q == 8 ? 136 : (q == 4 ? 1152 : 1680);
    uint ab = (q == 8 ? 34 : 292) * width;
    device const uchar *w = weights + (pos.x / group) * blocks * wb;
    device const char *a = acts + pos.y * blocks * ab;
    float4 acc = 0;
    for (uint b = 0; b < blocks; ++b, w += wb, a += ab) {
        int scale = 1, bias = 0;
        if (q == 4) {
            device const uchar *s = w + 32 + (lane / 4) * 12 + row % 4;
            scale = row < 4 ? s[0] & 63 : (s[8] & 15) | ((s[0] >> 6) << 4);
            bias = row < 4 ? s[4] & 63 : (s[8] >> 4) | ((s[4] >> 6) << 4);
        } else if (q == 6) {
            scale = char(w[16 + (lane / 2) * 8 + row]);
        }
        int4 dotp = 0, correction = 0;
#pragma unroll
        for (uint j = 0; j < (q == 8 ? 1u : 8u); ++j) {
            int code;
            if (q == 4) {
                uint idx = (lane / 8) * 4 + lane % 4;
                code = (w[128 + idx * 64 + row * 8 + j] >> ((lane / 4 % 2) * 4)) & 15;
            } else if (q == 6) {
                uint lo = (lane / 16) * 8 + lane % 8, hi = (lane / 16) * 4 + lane % 4;
                uint low = w[144 + lo * 64 + row * 8 + j] >> ((lane / 8 % 2) * 4);
                uint high = w[1168 + hi * 64 + row * 8 + j] >> ((lane / 4 % 4) * 2);
                code = int((low & 15) | ((high & 3) << 4)) - 32;
            } else {
                code = char(w[8 + (lane / 8) * 32 + row * 8 + lane % 8]);
            }
            uint k = q == 8 ? lane : lane * 8 + j;
            for (uint t = 0; t < width; ++t) {
                int v = a[(q == 8 ? 2 : 4) * width + (k / 8 * width + t) * 8 + k % 8];
                dotp[t] += code * v;
                correction[t] += v;
            }
        }
        int4 sums = simd_sum(dotp * scale);
        int4 mins = simd_sum(correction * bias);
        if (q == 4 && (width == 1 || lanes)) {
            // GEMV rounds after each scaled 32-code subblock. The dense
            // GEMM instead applies the bias first and rounds once per block.
            int4 part = dotp * scale;
            part += simd_shuffle_xor(part, 1);
            part += simd_shuffle_xor(part, 2);
            for (uint t = 0; t < width; t++) {
                float x = ((device const float *)a)[t];
                float d = float(((device const half *)w)[row]) * x;
                for (uint sub = 0; sub < 8; ++sub)
                    acc[t] = fma(float(simd_broadcast(part[t], sub * 4)), d, acc[t]);
                acc[t] -= float(mins[t]) * (float(((device const half *)w)[8 + row]) * x);
            }
        } else if (lane == 0) {
            float d = float(((device const half *)w)[row]);
            for (uint t = 0; t < width; ++t) {
                float x = q == 8 ? float(((device const half *)a)[t]) : ((device const float *)a)[t];
                if (q == 4)
                    acc[t] -= float(mins[t]) * (float(((device const half *)w)[8 + row]) * x);
                acc[t] =
                    q == 8 ? fma(float(sums[t]), d * x, acc[t]) : acc[t] + float(sums[t]) * (d * x);
            }
        }
    }
    if (lane == 0) {
        for (uint t = 0; t < width; ++t)
            out[(pos.y * width + t) * cols + pos.x] = acc[t];
    }
}

#define PANEL(name, q, width, lanes)                                                                   \
    kernel void name(device const uchar *weights [[buffer(0)]], device const char *acts [[buffer(1)]], \
                     device float *out [[buffer(2)]], constant uint4 &shape [[buffer(3)]],             \
                     uint2 pos [[threadgroup_position_in_grid]],                                       \
                     uint lane [[thread_index_in_simdgroup]]) {                                        \
        project<q, width, lanes>(weights, acts, out, shape, pos, lane);                                \
    }
PANEL(q4_decode, 4, 1, true)
PANEL(q4_dense, 4, 4, false)
PANEL(q4_lanes, 4, 4, true)
PANEL(q6_decode, 6, 1, true)
PANEL(q6_dense, 6, 4, false)
PANEL(q8_decode, 8, 1, true)
PANEL(q8_dense, 8, 4, false)
