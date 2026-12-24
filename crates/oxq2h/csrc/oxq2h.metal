#include <metal_stdlib>
using namespace metal;

inline float4 syav(uint code) {
    uint r = code * 0x8754c449u;
    uint y = r & 0x87878787u;
    return float4(as_type<char4>((y + (y << 4)) + r));
}

struct Block {
    float4 v[4];
};

inline Block butterfly(Block x) {
    for (uint i = 0; i < 4; i++) {
        float4 a = x.v[i];
        float4 b = float4(a.x + a.y, a.x - a.y, a.z + a.w, a.z - a.w);
        x.v[i] = float4(b.xy + b.zw, b.xy - b.zw);
    }
    float4 a = x.v[0] + x.v[1], b = x.v[0] - x.v[1];
    float4 c = x.v[2] + x.v[3], d = x.v[2] - x.v[3];
    return Block{{a + c, b + d, a - c, b - d}};
}

inline Block had(Block x) {
    for (uint i = 0; i < 16; i++)
        x.v[i / 4][i % 4] *= (0x96b5 & (1 << i)) ? -0.25f : 0.25f;
    return butterfly(x);
}

// BOOK, block signs and FP32 normalizers come from the Rust codec.
constant char4 book[64] = {/*BOOK*/};
constant uint signs[8] = {/*SIGNS*/};
constant float norms[9] = {/*NORMS*/};

// One group per padded row. The highest bit where the block index
// differs from the block count identifies its power-of-two chunk.
kernel void fwht(device Block *x, constant uint2 &args, uint row [[threadgroup_position_in_grid]],
                 uint i [[thread_index_in_threadgroup]]) {
    threadgroup Block tmp[256];
    uint n = args.x, at = row * args.y + i;
    for (uint j = n + i; j < args.y; j += 256)
        x[row * args.y + j] = Block{};
    uint level = i < n ? 31 - clz(i ^ n) : 0;
    if (i < n) {
        Block a = x[at];
        bool flip = (signs[i / 32] >> (i % 32)) & 1;
        for (uint j = 0; j < 16; j++)
            if (flip != bool(0x7888 & (1 << j)))
                a.v[j / 4][j % 4] *= -1.f;
        tmp[i] = butterfly(a);
    }
    for (uint step = 1; step < n; step *= 2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (step < (1u << level) && !(i & step)) {
            for (uint j = 0; j < 4; j++) {
                float4 a = tmp[i].v[j], b = tmp[i + step].v[j];
                tmp[i].v[j] = a + b;
                tmp[i + step].v[j] = a - b;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i < n) {
        Block b = tmp[i];
        for (uint j = 0; j < 4; j++)
            b.v[j] *= norms[level];
        x[at] = b;
    }
}

kernel void rotate(device const Block *x, device Block *y, uint i [[thread_position_in_grid]]) {
    y[i] = had(x[i]);
}

// One 128-thread group per row tile. For legacy the host supplies the initial scale
// using the codec's ordered FP32 energy sum. Preserve first-minimum ties.
kernel void oxq2h_pack(device const Block *x, device const float *initial, device uint4 *out,
                       device float *fit, constant uint2 &args,
                       uint row [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_threadgroup]]) {
    // Match the CPU codec's separately rounded centroid errors and
    // ordered squared distances, including first-minimum ties.
    #pragma clang fp contract(off)
    threadgroup uchar bytes[2048];
    threadgroup float2 terms[2048];
    uint blocks = args.x;
    bool q4 = args.y == 1, vq = args.y == 2;
    threadgroup float seed;
    if (vq) {
        if (!lane) {
            float energy = 0;
            for (uint i = 0; i < blocks; i++)
                for (uint j = 0; j < 4; j++) {
                    float4 a = x[row * blocks + i].v[j];
                    for (uint u = 0; u < 4; u++)
                        energy += a[u] * a[u];
                }
            float rms = precise::sqrt(precise::divide(energy, float(blocks * 16)));
            seed = isfinite(rms) ? max(precise::divide(rms, 48.f), FLT_MIN) : INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float s = vq ? seed : initial[row];
    float2 stats = 0;
    for (uint base = 0; base < blocks; base += 128) {
        uint i = base + lane;
        if (i < blocks) {
            Block w = x[row * blocks + i];
            if (!vq)
                w = had(w);
            uint bits = 0;
            Block chosen;
            if (q4) {
                for (uint j = 0; j < 4; j++) {
                    float4 q = clamp(round(precise::divide(w.v[j], float4(s))), -8.f, 7.f);
                    chosen.v[j] = q;
                    uint4 u = uint4(q + 8.f);
                    bytes[8 * i + 2 * j] = u.x | (u.y << 4);
                    bytes[8 * i + 2 * j + 1] = u.z | (u.w << 4);
                }
            } else {
                // Reuse each scaled centroid across all four subvectors.
                // Keep the searches independent and visit codes in order.
                float4 best = INFINITY;
                uint4 ids = 0;
                for (uint code = 0; code < 64; code++) {
                    float4 v = s * (vq ? float4(book[code]) : syav(code));
                    #pragma unroll
                    for (uint j = 0; j < 4; j++) {
                        float4 e = w.v[j] - v;
                        float cost = e.x * e.x + e.y * e.y + e.z * e.z + e.w * e.w;
                        if (cost < best[j]) {
                            best[j] = cost;
                            ids[j] = code;
                        }
                    }
                }
                for (uint j = 0; j < 4; j++) {
                    bits |= ids[j] << (6 * j);
                    chosen.v[j] = vq ? float4(book[ids[j]])
                                     : (best[j] == INFINITY ? float4(0) : syav(ids[j]));
                }
            }
            for (uint j = 0; j < 4; j++) {
                float4 a = w.v[j], q = chosen.v[j];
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
        fit[row] = !isfinite(s) ? INFINITY : (stats.y == 0 ? 0 : precise::divide(stats.x, stats.y));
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
    uint k, hi, lo, gated, coding;
};
// Stage the constant bytes once per group for divergent centroid
// indices. The ordered kernel and packer read book directly.
template <uint Coding> inline void stage_table(threadgroup uint *table, uint tid) {
    if (Coding == 1) {
        if (tid < 64)
            table[tid] = as_type<uint>(book[tid]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <uint Coding> inline float4 decode4(uint bits, uint p, threadgroup uint *table) {
    uint window = (bits & 0xffffffu) >> (6 * p);
    if (Coding == 1)
        return float4(as_type<char4>(table[window & 63u]));
    return syav(window & (Coding == 2 ? 65535u : 63u));
}

inline uint block_bits(uint4 w, uint j) {
    return j == 0   ? w.x
           : j == 1 ? (w.x >> 24) | (w.y << 8)
           : j == 2 ? (w.y >> 16) | (w.z << 16)
           : j == 3 ? (w.z >> 8)
                    : w.w;
}

template <uint M, bool Q4, uint Coding, uint Step = 1>
inline void tile(uint4 w, device const float4 *x, uint width, uint base, thread float4 (&acc)[M],
                 threadgroup uint *table, uint left) {
    constexpr uint Count = Q4 ? 2 : 5;
#pragma unroll
    for (uint j = 0; j < Count; j++) {
        // Skip complete stripes of padding. Each up lane consumes a
        // block every 16 blocks, down rows consume consecutive blocks.
        if (Coding != 0 && j * 16 * Step >= left)
            break;
        uint bits = block_bits(w, j);
#pragma unroll
        for (uint p = 0; p < 4; p++) {
            float4 v;
            if (Q4) {
                uint u = w[2 * j + p / 2] >> (16 * (p % 2));
                v = float4((uint4(u) >> uint4(0, 4, 8, 12)) & 15u) - 8.f;
            } else
                v = decode4<Coding>(bits, p, table);
#pragma unroll
            for (uint t = 0; t < M; t++)
                acc[t] = fma(v, x[t * width + base + 4 * j * Step + p], acc[t]);
        }
    }
}

template <uint M, bool Q4, uint Coding>
inline void up(device const uint4 *w, device const float *scales, device const float4 *x,
               device Block *hidden, constant Shape &s, uint2 grid, uint tid,
               threadgroup float *scratch, threadgroup uint *table) {
    stage_table<Coding>(table, tid);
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
        for (uint i = lane; i < cols; i += 16) {
            uint base = (i - lane) * span + lane * 4;
            uint4 weights = w[row * cols + i];
            uint left = s.k - (i - lane) * span * 4;
            tile<M, Q4, Coding, 16>(weights, x, width, base, a, table, left);
        }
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
            s.coding ? b : had(b);
    }
}

template <uint M, uint Coding>
inline void down(device const uint4 *hi, device const uint4 *lo, device const float *hs,
                 device const float *ls, device const float4 *xh, device const float4 *xl,
                 device float *out, constant Shape &s, uint tid, uint2 grid,
                 threadgroup float *partial, threadgroup uint *table) {
    stage_table<Coding>(table, tid);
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
    for (uint i = part; i < nh; i += 4) {
        uint4 weights = hi[i * s.k + row];
        tile<M, true, Coding>(weights, xh, nh * 8, i * 8, a, table, s.hi - i * 32);
    }
    for (uint i = part; i < nl; i += 4) {
        uint4 weights = lo[i * s.k + row];
        uint left = s.lo - i * 80;
        tile<M, false, Coding>(weights, xl, nl * 20, i * 20, b, table, left);
    }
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
        threadgroup uint table[64];                                                                \
        threadgroup float tmp[M * 16];                                                             \
        up<M, true, 0>(w, sc, x, y, s, g, i, tmp, table);                                          \
    }

#define CODEC(M, C)                                                                                \
    kernel void low##C##M(device const uint4 *w, device const float *sc, device const float4 *x,   \
                          device Block *y, constant Shape &s,                                      \
                          uint2 g [[threadgroup_position_in_grid]],                                \
                          uint i [[thread_index_in_threadgroup]]) {                                \
        threadgroup uint table[64];                                                                \
        threadgroup float tmp[M * 16];                                                             \
        up<M, false, C>(w, sc, x, y, s, g, i, tmp, table);                                         \
    }                                                                                              \
    kernel void down##C##M(device const uint4 *hi, device const uint4 *lo, device const float *hs, \
                           device const float *ls, device const float4 *xh,                        \
                           device const float4 *xl, device float *y, constant Shape &s,            \
                           uint2 g [[threadgroup_position_in_grid]],                               \
                           uint i [[thread_index_in_threadgroup]]) {                               \
        threadgroup uint table[64];                                                                \
        threadgroup float tmp[M * 128];                                                            \
        down<M, C>(hi, lo, hs, ls, xh, xl, y, s, i, g, tmp, table);                                \
    }
#define WIDTH(M) SPECIALIZE(M) CODEC(M, 0) CODEC(M, 1) CODEC(M, 2)
WIDTH(1)
WIDTH(2)
WIDTH(4)
WIDTH(8)

// Match the four NEON accumulators and pairwise horizontal sum. One
// thread owns a whole output, visiting blocks in wire order even for
// striped gate/up storage. Keep high and low down scales separate.
struct Ordered {
    uint k, n, gated, coding, low, down, m, pitch, plane;
};
kernel void ordered(device const uint4 *w, device const float *scales, device const float4 *x,
                    device float *out, constant Ordered &s,
                    uint2 grid [[thread_position_in_grid]]) {
    uint r = grid.x, token = grid.y % s.m, expert = grid.y / s.m;
    uint rows = s.down ? s.k : s.n * (1 + s.gated);

    uint per = s.low ? 5 : 2;
    uint blocks = ((s.down ? s.n : s.k) + 15) / 16;
    uint cols = (blocks + per - 1) / per;
    uint hiddenPitch = ((s.n + 16 * per - 1) / (16 * per)) * (16 * per);
    if (!s.down && r >= s.n && r < hiddenPitch)
        out[grid.y * hiddenPitch + r] = 0;
    if (r >= rows)
        return;
    uint row = expert * rows + r;
    if (s.down) {
        w += expert * rows * cols + r;
        x += grid.y * (hiddenPitch / 4);
    } else {
        w += row * ((cols + 15) / 16 * 16);
        x += token * (s.pitch / 4);
    }
    float4 acc = 0;
    for (uint i = 0; i < blocks; i++) {
        uint col = s.down ? i / per * rows : i / (16 * per) * 16 + i % 16;
        uint j = (s.down ? i : i / 16) % per;
        uint4 word = w[col];
        uint bits = block_bits(word, j) & 0xffffffu;
        for (uint p = 0; p < 4; p++) {
            float4 v;
            if (!s.low) {
                uint u = word[2 * j + p / 2] >> (16 * (p % 2));
                v = float4((uint4(u) >> uint4(0, 4, 8, 12)) & 15u) - 8.f;
            } else {
                uint win = bits >> (6 * p);
                v = s.coding == 1 ? float4(book[win & 63u])
                                  : syav(win & (s.coding == 2 ? 65535u : 63u));
            }
            acc = fma(v, x[i * 4 + p], acc);
        }
    }
    float v = ((acc.x + acc.y) + (acc.z + acc.w)) * scales[row];
    if (s.down) {
        uint at = grid.y * s.k + r;
        out[at] = (s.low ? out[at] : 0.f) + v;
    } else {
        uint at = grid.y * hiddenPitch + r % s.n;
        if (s.gated)
            out[at + (r / s.n) * s.plane] = v;
        else
            out[at] = max(v, 0.f) * max(v, 0.f);
    }
}

kernel void rotate_hidden(device Block *x, uint i [[thread_position_in_grid]]) { x[i] = had(x[i]); }
