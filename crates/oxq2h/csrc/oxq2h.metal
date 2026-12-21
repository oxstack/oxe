#include <metal_stdlib>
using namespace metal;

inline float4 syav(uint code) {
    uint r = (code & 63u) * 0x8754c449u;
    uint y = r & 0x87878787u;
    return float4(as_type<char4>((y + (y << 4)) + r));
}

struct Block {
    float4 v[4];
};

inline Block had(Block x) {
    for (uint i = 0; i < 16; i++)
        x.v[i / 4][i % 4] *= (0x96b5 & (1 << i)) ? -0.25f : 0.25f;
    for (uint i = 0; i < 4; i++) {
        float4 a = x.v[i];
        float4 b = float4(a.x + a.y, a.x - a.y, a.z + a.w, a.z - a.w);
        x.v[i] = float4(b.xy + b.zw, b.xy - b.zw);
    }
    float4 a = x.v[0] + x.v[1], b = x.v[0] - x.v[1];
    float4 c = x.v[2] + x.v[3], d = x.v[2] - x.v[3];
    return Block{{a + c, b + d, a - c, b - d}};
}

kernel void rotate(device const Block *x, device Block *y, uint i [[thread_position_in_grid]]) {
    y[i] = had(x[i]);
}

// One 128-thread group per row tile. The host supplies the initial scale
// using the codec's ordered FP32 energy sum. Preserve first-minimum ties.
kernel void oxq2h_pack(device const Block *x, device const float *initial, device uint4 *out,
                       device float *fit, constant uint2 &args,
                       uint row [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_threadgroup]]) {
    threadgroup uchar bytes[2048];
    threadgroup float2 terms[2048];
    uint blocks = args.x;
    bool q4 = args.y != 0;
    float s = initial[row];
    float2 stats = 0;
    for (uint base = 0; base < blocks; base += 128) {
        uint i = base + lane;
        if (i < blocks) {
            Block w = had(x[row * blocks + i]);
            uint bits = 0;
            for (uint j = 0; j < 4; j++) {
                float4 a = w.v[j], q = 0;
                if (q4) {
                    q = clamp(round(precise::divide(a, float4(s))), -8.f, 7.f);
                    uint4 u = uint4(q + 8.f);
                    bytes[8 * i + 2 * j] = u.x | (u.y << 4);
                    bytes[8 * i + 2 * j + 1] = u.z | (u.w << 4);
                } else {
                    float best = INFINITY;
                    for (uint code = 0; code < 64; code++) {
                        float4 v = syav(code);
                        float4 e = a - s * v;
                        float cost = e.x * e.x + e.y * e.y + e.z * e.z + e.w * e.w;
                        if (cost < best) {
                            best = cost;
                            bits = (bits & ((1u << (6 * j)) - 1)) | (code << (6 * j));
                            q = v;
                        }
                    }
                }
                for (uint u = 0; u < 4; u++)
                    terms[lane * 16 + j * 4 + u] = float2(a[u] * q[u], q[u] * q[u]);
            }
            if (!q4) {
                bytes[3 * i] = bits;
                bytes[3 * i + 1] = bits >> 8;
                bytes[3 * i + 2] = bits >> 16;
            }
        }
        // SyAv squared norms cross 2^24 on wide rows. A tree reduction
        // changes the fitted scale, so fold both terms in codec order.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!lane) {
            for (uint j = 0; j < min(128u, blocks - base) * 16; j++)
                stats += terms[j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!lane)
        fit[row] = stats.y == 0 ? 0 : precise::divide(stats.x, stats.y);
    uint n = blocks * (q4 ? 8 : 3);
    if (lane * 16 < n) {
        uint4 word = 0;
        for (uint j = 0; j < 16; j++)
            if (lane * 16 + j < n)
                word[j / 4] |= uint(bytes[lane * 16 + j]) << (8 * (j % 4));
        out[row * ((n + 15) / 16) + lane] = word;
    }
}

// Resident uint4 holds two Q4 blocks or five SyAv blocks. Down tiles
// are transposed across output rows for contiguous SIMD-group loads.
struct Shape {
    uint k, hi, lo, gated;
};
template <uint M, bool Q4, uint Step = 1>
inline void tile(uint4 w, device const float4 *x, uint width, uint base, thread float4 (&acc)[M]) {
    constexpr uint count = Q4 ? 2 : 5;
#pragma unroll
    for (uint j = 0; j < count; j++) {
        uint bits = j == 0   ? w.x
                    : j == 1 ? (w.x >> 24) | (w.y << 8)
                    : j == 2 ? (w.y >> 16) | (w.z << 16)
                    : j == 3 ? (w.z >> 8)
                             : w.w;
#pragma unroll
        for (uint p = 0; p < 4; p++) {
            float4 v;
            if (Q4) {
                uint u = w[2 * j + p / 2] >> (16 * (p % 2));
                v = float4((uint4(u) >> uint4(0, 4, 8, 12)) & 15u) - 8.f;
            } else
                v = syav(bits >> (6 * p));
#pragma unroll
            for (uint t = 0; t < M; t++)
                acc[t] = fma(v, x[t * width + base + 4 * j * Step + p], acc[t]);
        }
    }
}

template <uint M, bool Q4>
inline void up(device const uint4 *w, device const float *scales, device const float4 *x,
               device Block *hidden, constant Shape &s, uint2 grid, uint tid,
               threadgroup float *scratch) {
    uint rows = Q4 ? s.hi : s.lo;
    uint group = grid.x;
    uint r = group * 16 + tid / 16, lane = tid % 16;
    constexpr uint span = Q4 ? 8 : 20;
    uint width = ((s.k / 4 + 639) / 640) * 640;
    uint cols = (s.k / 4 + 16 * span - 1) / (16 * span) * 16;
    float h[M] = {};
    for (uint proj = 0; proj <= s.gated; proj++) {
        uint row = (grid.y * (1 + s.gated) + proj) * rows + min(r, rows - 1);
        float4 a[M] = {};
        for (uint i = lane; i < cols; i += 16)
            tile<M, Q4, 16>(w[row * cols + i], x, width, (i - lane) * span + lane * 4, a);
        for (uint t = 0; t < M; t++) {
            bool upper = (tid & 16) != 0;
            float d = dot(a[t], float4(1));
            float2 pair = simd_sum(upper ? float2(0, d) : float2(d, 0));
            float v = (upper ? pair.y : pair.x) * scales[row];
            if (!s.gated)
                h[t] = max(v, 0.f) * max(v, 0.f);
            else if (!proj)
                h[t] = v / (1.f + exp(-v));
            else
                h[t] *= v;
        }
    }
    if (!lane)
        for (uint t = 0; t < M; t++)
            scratch[t * 16 + tid / 16] = r < rows ? h[t] : 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < M) {
        Block b;
        for (uint j = 0; j < 16; j++)
            b.v[j / 4][j % 4] = scratch[tid * 16 + j];
        hidden[(grid.y * M + tid) * ((rows + span * 4 - 1) / (span * 4) * span / 4) + group] =
            had(b);
    }
}

template <uint M>
inline void down(device const uint4 *hi, device const uint4 *lo, device const float *hs,
                 device const float *ls, device const float4 *xh, device const float4 *xl,
                 device float *out, constant Shape &s, uint tid, uint2 grid,
                 threadgroup float *partial) {
    uint part = tid / 32, row = grid.x * 32 + tid % 32;
    float4 a[M] = {}, b[M] = {};
    uint nh = (s.hi + 31) / 32, nl = (s.lo + 79) / 80;
    hi += grid.y * nh * s.k;
    lo += grid.y * nl * s.k;
    hs += grid.y * s.k;
    ls += grid.y * s.k;
    xh += grid.y * M * nh * 8;
    xl += grid.y * M * nl * 20;
    out += grid.y * M * s.k;
    for (uint i = part; i < nh; i += 4)
        tile<M, true>(hi[i * s.k + row], xh, nh * 8, i * 8, a);
    for (uint i = part; i < nl; i += 4)
        tile<M, false>(lo[i * s.k + row], xl, nl * 20, i * 20, b);
    for (uint t = 0; t < M; t++)
        partial[t * 128 + tid] = dot(a[t], float4(hs[row])) + dot(b[t], float4(ls[row]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32)
        for (uint t = 0; t < M; t++) {
            threadgroup float *p = partial + t * 128 + tid;
            out[t * s.k + row] = (p[0] + p[32]) + (p[64] + p[96]);
        }
}

#define SPECIALIZE(M)                                                                              \
    kernel void high##M(device const uint4 *w, device const float *sc, device const float4 *x,     \
                        device Block *y, constant Shape &s,                                        \
                        uint2 g [[threadgroup_position_in_grid]],                                  \
                        uint i [[thread_index_in_threadgroup]]) {                                  \
        threadgroup float tmp[M * 16];                                                             \
        up<M, true>(w, sc, x, y, s, g, i, tmp);                                                    \
    }                                                                                              \
    kernel void low##M(device const uint4 *w, device const float *sc, device const float4 *x,      \
                       device Block *y, constant Shape &s,                                         \
                       uint2 g [[threadgroup_position_in_grid]],                                   \
                       uint i [[thread_index_in_threadgroup]]) {                                   \
        threadgroup float tmp[M * 16];                                                             \
        up<M, false>(w, sc, x, y, s, g, i, tmp);                                                   \
    }                                                                                              \
    kernel void down##M(device const uint4 *hi, device const uint4 *lo, device const float *hs,    \
                        device const float *ls, device const float4 *xh, device const float4 *xl,  \
                        device float *y, constant Shape &s,                                        \
                        uint2 g [[threadgroup_position_in_grid]],                                  \
                        uint i [[thread_index_in_threadgroup]]) {                                  \
        threadgroup float tmp[M * 128];                                                            \
        down<M>(hi, lo, hs, ls, xh, xl, y, s, i, g, tmp);                                          \
    }
SPECIALIZE(1)
SPECIALIZE(2)
SPECIALIZE(4)
SPECIALIZE(8)
