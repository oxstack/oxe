#include <metal_stdlib>
using namespace metal;

// BITS and GROUP are compile-time specializations for the checkpoint.
constant uint PACK = 32 / BITS;
struct Shape {
    uint k, n, m, format;
};
inline float param(ushort v, bool bf) {
    return bf ? as_type<float>(uint(v) << 16) : float(as_type<half>(v));
}
inline float2 affine(device const ushort *s, device const ushort *b, uint i, uint fmt) {
    return float2(param(s[i], fmt & 1), param(b[i], fmt & 2));
}
inline float unpack(uint w, uint i, float2 sb) {
    return fma(float((w >> (i * BITS)) & ((1u << BITS) - 1)), sb.x, sb.y);
}
kernel void embedding(device const uint *w, device const ushort *s, device const ushort *b,
                      device const uint *ids, device float *x, constant Shape &p,
                      uint i [[thread_position_in_grid]]) {
    uint j = ids[i / p.k] * p.k + i % p.k;
    x[i] = unpack(w[j / PACK], j % PACK, affine(s, b, j / GROUP, p.format));
}

// Decode and all SAM rows use exactly the same lane assignment and reduction.
template <uint R>
inline void dot_rows(device const uint *w, device const ushort *s, device const ushort *b,
                     device const float *x, device float *y, constant Shape &p, device const float *bias,
                     uint2 t, uint lane, uint sg) {
    uint row = t.x * 4 + sg;
    if (row >= p.n)
        return;
    float4 acc[R] = {};
    for (uint c = lane * PACK; c < p.k; c += 32 * PACK) {
        uint j = row * p.k + c;
        float2 sb = affine(s, b, j / GROUP, p.format);
        uint word = w[j / PACK];
#pragma clang loop unroll(full)
        for (uint h = 0; h < PACK; h += 4) {

            float4 v = float4(unpack(word, h, sb), unpack(word, h + 1, sb), unpack(word, h + 2, sb),
                              unpack(word, h + 3, sb));
            for (uint r = 0; r < R; r++) {
                uint token = min(t.y * R + r, p.m - 1);
                float4 a = *(device const float4 *)(x + token * p.k + c + h);
                acc[r] = fma(a, v, acc[r]);
            }
        }
    }
    for (uint r = 0; r < R; r++) {
        float4 a = acc[r];
        float sum = simd_sum((a.x + a.y) + (a.z + a.w));
        uint token = t.y * R + r;
        if (!lane && token < p.m)
            y[token * p.n + row] = sum + bias[row];
    }
}

kernel void gemv(device const uint *w, device const ushort *s, device const ushort *b,
                 device const float *x, device float *y, constant Shape &p, device const float *bias,
                 uint2 t [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                 uint sg [[simdgroup_index_in_threadgroup]]) {
    dot_rows<1>(w, s, b, x, y, p, bias, t, lane, sg);
}
kernel void verify_rows(device const uint *w, device const ushort *s, device const ushort *b,
                        device const float *x, device float *y, constant Shape &p,
                        device const float *bias, uint2 t [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]]) {
    uint full = p.m / 8;
    if (t.y < full) {
        dot_rows<8>(w, s, b, x, y, p, bias, t, lane, sg);
    } else {
        // Each preceding full group spans two four-row tiles.
        t.y += full;
        dot_rows<4>(w, s, b, x, y, p, bias, t, lane, sg);
    }
}

// 32x32 output tile, four SIMD groups. Scratch rows are padded to 32.
kernel void gemm(device const uint *w, device const ushort *s, device const ushort *b,
                 device const float *x, device float *y, constant Shape &p, device const float *bias,
                 uint2 t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float a[1024], v[1024];
    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; i++)
        for (uint j = 0; j < 2; j++)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    uint r = tid / 4, col = tid % 4 * 8, m = t.y * 32, n = t.x * 32;
    uint u = tid / 64 * 16, z = (tid / 32 % 2) * 16;
    for (uint k = 0; k < p.k; k += 32) {
        uint idx = (n + r) * p.k + k + col;
        float2 sb = affine(s, b, idx / GROUP, p.format);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint h = 0; h < 8; h += PACK) {
            uint word = w[(idx + h) / PACK];
            for (uint i = 0; i < PACK; i++)
                v[col * 32 + r * 8 + h + i] = unpack(word, i, sb);
        }
        for (uint h = 0; h < 8; h += 4)
            *(threadgroup float4 *)(a + col * 32 + r * 8 + h) =
                m + r < p.m ? *(device const float4 *)(x + (m + r) * p.k + k + col + h) : float4(0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
        for (uint h = 0; h < 32; h += 8) {
            simdgroup_float8x8 l[2], right[2];
            for (uint i = 0; i < 2; i++) {
                simdgroup_load(l[i], a + (u + i * 8) * 8 + h * 32, 8);
                simdgroup_load(right[i], v + (z + i * 8) * 8 + h * 32, 8, ulong2(0), true);
            }
            for (uint i = 0; i < 2; i++)
                for (uint j = 0; j < 2; j++)
                    simdgroup_multiply_accumulate(acc[i][j], l[i], right[j], acc[i][j]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < 2; i++)
        for (uint j = 0; j < 2; j++)
            simdgroup_store(acc[i][j], a + (u + 8 * i) * 32 + z + 8 * j, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (m + r < p.m)
        for (uint h = 0; h < 8; h++)
            y[(m + r) * p.n + n + col + h] = a[r * 32 + col + h] + bias[n + col + h];
}

struct Params {
    uint h, q, k, d, f, pos, window;
    float eps, scale;
};
kernel void rms(device const float *x, device const float *w, device float *y, constant Params &p,
                constant uint &width, uint row [[threadgroup_position_in_grid]],
                uint lane [[thread_index_in_simdgroup]]) {
    uint start = row * width;
    float sum = 0;
    for (uint j = lane; j < width; j += 32)
        sum += x[start + j] * x[start + j];
    float inv = rsqrt(simd_sum(sum) / width + p.eps);
    for (uint j = lane; j < width; j += 32)
        y[start + j] = x[start + j] * (inv * w[j]);
}
kernel void rope(device float *q, device const float *k, device const float *v, device float *keys,
                 device float *values, device const float *freq, constant Params &p,
                 uint i [[thread_position_in_grid]]) {
    uint t = 2 * i / (p.q + p.k), j = i % ((p.q + p.k) / 2), d = p.d / 2;
    bool query = j < p.q / 2;
    uint a = j - (query ? 0 : p.q / 2);
    uint off = (query ? p.q : p.k) * t + a / d * p.d + a % d;
    float x = query ? q[off] : k[off], y = query ? q[off + d] : k[off + d];
    float angle = float(p.pos + t) * freq[a % d];
    float sn = sin(angle), cs = cos(angle);
    float l = x * cs - y * sn, r = y * cs + x * sn;
    if (query) {
        q[off] = l;
        q[off + d] = r;
    } else {
        uint dst = p.pos * p.k + off;
        keys[dst] = l;
        keys[dst + d] = r;
        values[dst] = v[off];
        values[dst + d] = v[off + d];
    }
}
// Split a head across eight SIMD groups, then merge online softmax statistics.
// The split depends only on the query position, including during SAM replay.
kernel void attention(device const float *q, device const float *keys, device const float *values,
                      device float *out, constant Params &p, uint i [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 partial[256];
    threadgroup float2 stats[8];
    uint end = p.pos + i / (p.q / p.d) + 1, head = i % (p.q / p.d) / (p.q / p.k);
    uint stride = p.d / 32, off = lane * stride;
    float4 query = 0, acc = 0;
    for (uint j = 0; j < stride; j++)
        query[j] = q[i * p.d + off + j];
    float peak = -INFINITY, sum = 0;
    uint groups = end <= 64 ? 1 : 8;
    if (sg >= groups)
        return;
    for (uint t = end - min(end, p.window) + sg; t < end; t += groups) {
        uint idx = t * p.k + head * p.d + off;
        float dotp = 0;
        for (uint j = 0; j < stride; j++)
            dotp += query[j] * keys[idx + j];
        float score = simd_sum(dotp) * p.scale;
        float next = max(peak, score), a = exp(peak - next), b = exp(score - next);
        sum = sum * a + b;
        for (uint j = 0; j < stride; j++)
            acc[j] = acc[j] * a + b * values[idx + j];
        peak = next;
    }
    if (groups > 1) {
        partial[sg * 32 + lane] = acc;
        if (!lane)
            stats[sg] = float2(peak, sum);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg)
            return;
        peak = simd_max(lane < 8 ? stats[lane].x : -INFINITY);
        acc = 0;
        sum = 0;
        for (uint g = 0; g < 8; g++) {
            float scale = exp(stats[g].x - peak);
            sum += scale * stats[g].y;
            acc += scale * partial[g * 32 + lane];
        }
    }
    for (uint j = 0; j < stride; j++)
        out[i * p.d + off + j] = acc[j] / sum;
}
kernel void residual(device float *x, device const float *v, uint i [[thread_position_in_grid]]) {
    x[i] += v[i];
}
kernel void swiglu(device float *g, device const float *u, uint i [[thread_position_in_grid]]) {
    g[i] = u[i] * (g[i] / (1 + exp(-g[i])));
}
// Lowest ID wins ties. A sentinel propagates nonfinite logits to Rust.
kernel void winner(device const float *x, device uint *out, constant uint &n,
                   uint lane [[thread_index_in_simdgroup]]) {
    float best = -INFINITY;
    uint id = n;
    bool bad = false;
    for (uint j = lane; j < n; j += 32) {
        bad |= !isfinite(x[j]);
        if (x[j] > best) {
            best = x[j];
            id = j;
        }
    }
    float top = simd_max(best);
    uint result = simd_min(best == top ? id : n);
    if (simd_any(bad))
        result = n;
    if (!lane)
        *out = result;
}
