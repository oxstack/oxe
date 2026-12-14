#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

// Correct the reciprocal estimate with a fused remainder on normal inputs.
inline float quotient(float a, float b) {
    float q = a / b;
    return q + fma(-q,b,a) / b;
}
// Match the normal-range polynomial in oxe_wave2.S (ggml_v_expf).
inline float exp_arm(float x) {
    float rounded = fma(x, as_type<float>(0x3fb8aa3bu), 12582912.f);
    float n = rounded - 12582912.f;
    if (abs(n) > 126.f) return exp(x);
    float scale = as_type<float>((as_type<uint>(rounded) << 23) + 0x3f800000u);
    float r = fma(-n, as_type<float>(0x3f317200u), x);
    r = fma(-n, as_type<float>(0x35bfbe8eu), r);
    float a = fma(r, as_type<float>(0x3e2aaf33u), as_type<float>(0x3efffedbu));
    float b = fma(r, as_type<float>(0x3c072010u), as_type<float>(0x3d2b9f17u));
    float poly = fma(fma(b, r*r, a), r*r, r*as_type<float>(0x3f7ffff6u));
    return fma(poly, scale, scale);
}

// Carry the rounding residual through the SIMD reduction. The CPU sums
// rounded float squares in double precision before rounding the mean.
inline float2 add_pair(float2 x, float2 y) {
    float s = x.x + y.x;
    float t = s - x.x;
    float err = ((x.x - (s - t)) + (y.x - t)) + (x.y + y.y);
    return float2(s,err);
}
// Nanbeige 4.3. One SIMD group per token or head unless otherwise noted.
// All buffers stay live through both loops. The KV slab is indexed by
// logical layer, unlike the shared physical projection buffers.
kernel void embed(device const uchar *w, device float *x, constant uint *ids,
                  uint2 pos [[thread_position_in_grid]]) {
    uint b = (ids[pos.y] * 96 + pos.x / 32) * 34;
    x[pos.y * 3072 + pos.x] = float(*(device const half *)(w + b)) * char(w[b + 2 + pos.x % 32]);
}

kernel void rms(device const float *x, device const float *w, device float *y,
                uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint base = row * 3072;
    float2 sum = 0;
    for (uint i = lane; i < 3072; i += 32) {
        float a = x[base+i];
        sum = add_pair(sum,float2(a*a,0));
    }
    for (uint delta = 16; delta; delta >>= 1)
        sum = add_pair(sum,simd_shuffle_xor(sum,delta));
    float mean = sum.x / 3072.f;
    mean += (fma(-mean,3072.f,sum.x) + sum.y) / 3072.f;
    float value = mean + 1e-5f;
    float root = sqrt(value);
    root += fma(-root,root,value) / (2.f * root);
    float d = quotient(1.f,root);
    for (uint i = lane; i < 3072; i += 32)
        y[base+i] = (x[base+i] * d) * w[i];
}

// Quantize on device into the existing decode or interleaved four- or eight-row layout.
kernel void pack_act(device const float *x, device char *a, constant uint4 &shape,
                     uint2 pos [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    bool q8 = shape.x == 8;
    uint width = shape.w;
    uint t = pos.y % width, len = q8 ? 32 : 256;
    x += (pos.y * shape.y + pos.x) * len;
    a += (pos.y / width * shape.y + pos.x) * (q8 ? 34 : 292) * width;
    float peak = 0;
    for (uint j = lane; j < len; j += 32)
        peak = max(peak, abs(x[j]));
    peak = simd_max(peak);
    uint first = len;
    for (uint j = lane; j < len; j += 32)
        if (abs(x[j]) == peak) first = min(first, j);
    first = simd_min(first);
    float inv = peak == 0 ? 0 : (q8 ? quotient(1.f,quotient(peak,127.f)) : quotient(-127.f,x[min(first,len-1)]));
    if (lane == 0) {
        if (q8) ((device half *)a)[t] = half(quotient(peak,127.f));
        else ((device float *)a)[t] = inv == 0 ? 0 : quotient(1.f,inv);
    }
    for (uint j = lane; j < len; j += 32) {
        // Wave 2 Q8_K rounds the exact product once via a biased FMA.
        float v = q8 ? rint(x[j] * inv) : fma(x[j],inv,12582912.f) - 12582912.f;
        a[(q8 ? 2 : 4) * width + (j / 8 * width + t) * 8 + j % 8] =
            char(clamp(v, -127.f, 127.f));
    }
}

// One SIMD group packs a 32-code block. Both attention operands and
// resident K/V use signed codes and a binary16 scale.
struct Block { half scale; char code[32]; };
inline void pack_block(device Block &dst, float x, uint lane) {
    float d = quotient(simd_max(abs(x)),127.f);
    if (lane == 0) dst.scale = half(d);
    dst.code[lane] = d == 0 ? 0 : char(clamp(rint(x * quotient(1.f,d)), -127.f, 127.f));
}
inline float rotate_pair(float x, float2 angle, uint lane) {
    float other = simd_shuffle_xor(x, 1);
    return x * angle.x + ((lane & 1) ? other : -other) * angle.y;
}

// b = {prefix, layer, capacity, attention SIMD groups}. Rotate adjacent pairs.
kernel void rotate_cache(device const float *q, device const float *k, device const float *v,
                         device Block *kv, constant uint4 &b, device Block *query, device const float2 *rope,
                         uint2 p [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint token = b.x + p.y;
    uint index = p.x * 32 + lane;
    float2 angle = rope[token * 64 + index % 128 / 2];
    pack_block(query[p.y * 192 + p.x], rotate_pair(q[p.y * 6144 + index], angle, lane), lane);
    if (p.x < 32) {
        uint slot = (b.y * b.z + token) * 64 + p.x;
        uint j = p.y * 1024 + index;
        pack_block(kv[slot], rotate_pair(k[j], angle, lane), lane);
        pack_block(kv[slot + 32], v[j], lane);
    }
}

kernel void attend(device const Block *q, device const Block *kv, device float *out,
                   constant uint4 &b, uint2 p [[threadgroup_position_in_grid]],
                   threadgroup float *scores [[threadgroup(0)]],
                   uint group [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
    uint head = p.y * 48 + p.x;
    q += head * 4;
    kv += b.y * b.z * 64 + (p.x / 6) * 4;
    // Split keys across groups, then split PV by output channel.
    // A single head never spills its attention weights to device memory.
    threadgroup float peaks[4];
    float peak = -INFINITY;
    uint n = b.x + p.y + 1;
    for (uint j = group; j < n; j += b.w) {
        float score = 0;
        for (uint i = 0; i < 4; ++i) {
            device const Block &key = kv[j * 64 + i];
            int sum = simd_sum(int(q[i].code[lane]) * int(key.code[lane]));
            score = fma(float(sum),float(q[i].scale)*float(key.scale),score);
        }
        score *= rsqrt(128.f);
        if (lane == 0) scores[j] = score;
        peak = max(peak,score);
    }
    if (lane == 0) peaks[group] = peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (group == 0) {
        for (uint g = 1; g < b.w; ++g) peak = max(peak, peaks[g]);
        // oxe_w2_soft_exp rounds a four-score pairwise sum before adding
        // it to a wide accumulator. Masked scores contribute positive zero.
        float2 total = 0;
        for (uint j = lane*4; j < n; j += 128) {
            float4 terms = 0;
            for (uint r = 0; r < 4 && j+r < n; ++r) {
                terms[r] = exp_arm(scores[j+r] - peak);
                scores[j+r] = terms[r];
            }
            total = add_pair(total,float2((terms.x+terms.y)+(terms.z+terms.w),0));
        }
        for (uint delta = 16; delta; delta >>= 1)
            total = add_pair(total,simd_shuffle_xor(total,delta));
        float inv = quotient(1.f,total.x);
        inv += (fma(-inv,total.x,1.f) - inv*total.y) / total.x;
        if (lane == 0) peaks[0] = inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = peaks[0];
    for (uint i = group; i < 4; i += b.w) {
        float sum = 0;
        // The CPU assigns KV8 PV work in 256-position chunks, then
        // merges the independently rounded partials in position order.
        for (uint start = 0; start < n; start += 256) {
            float partial = 0;
            for (uint j = start; j < min(n,start+256); ++j) {
                device const Block &v = kv[j * 64 + 32 + i];
                float prob = float(half(scores[j] * inv));
                partial = fma(prob * float(v.scale), float(v.code[lane]), partial);
            }
            sum += partial;
        }
        out[head * 128 + i * 32 + lane] = sum;
    }
}

kernel void residual(device float *x, device const float *y, uint i [[thread_position_in_grid]]) {
    x[i] += y[i];
}
kernel void swiglu(device float *gate, device const float *up, uint i [[thread_position_in_grid]]) {
    float g = gate[i];
    gate[i] = quotient(g,1.f + exp_arm(-g)) * up[i];
}
kernel void winner(device const float *logits, device uint *ids,
                   uint t [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    float best = -INFINITY;
    uint id = 0;
    for (uint i = lane; i < 166144; i += 32) {
        float v = logits[t * 166144 + i];
        if (v > best) { best = v; id = i; }
    }
    float peak = simd_max(best);
    uint result = simd_min(best == peak ? id : 0xffffffffu);
    if (lane == 0) ids[t] = result;
}

// Audit hidden states without a host wait or changing the command boundary.
kernel void tap_hidden(device const float *x, device float *taps, constant uint2 &layer,
                       uint2 p [[thread_position_in_grid]]) {
    taps[(p.y * layer.y + layer.x) * 3072 + p.x] = x[p.y * 3072 + p.x];
}

// Eight lanes cooperate on a pair of channels. Three aligned 16-byte
// loads per lane cover four eight-code segments in both channels. Each
// low nibble and high bit plane is read once across the group.
inline int dot4s(uint w, uint a) {
    int4 v = int4(as_type<char4>(w)) * int4(as_type<char4>(a));
    return (v.x + v.y) + (v.z + v.w);
}
template<uint width>
inline void paired(device const uchar *weights, device const char *acts, device float *out,
                   uint4 shape, uint2 pos, uint lane) {
    uint pair = lane / 8, part = lane % 8;
    uint base = (part / 4) * 16 + part % 4;
    device const uchar *w = weights + pos.x * shape.y * 1680;
    device const char *a = acts + pos.y * shape.y * width * 292;
    float2 acc[width] = {};
    for (uint b = 0; b < shape.y; ++b, w += 1680, a += width * 292) {
        device const uint4 *low = (device const uint4 *)(w+144);
        device const uint4 *high = (device const uint4 *)(w+1168);
        uint idx = (part / 4 * 8 + part % 4) * 4 + pair;
        uint4 l0 = low[idx], l1 = low[idx+16], h = high[part*4+pair];
        int2 sums[width] = {};
        for (uint s = 0; s < 4; ++s) {
            uint4 bits = (((s & 1 ? l1 : l0) >> ((s/2)*4)) & 0x0f0f0f0fu)
                         | (((h >> (s*2)) & 0x03030303u) << 4);
            uint4 codes = (bits ^ 0x20202020u);
            // Sign-extend the six-bit two's complement fields independently.
            codes |= ((codes & 0x20202020u) * 6u);
            uint j = base + s*4;
            int2 sc = int2(*(device const char2 *)(w+16+j/2*8+2*pair));
            for (uint t = 0; t < width; ++t) {
                device const uint *xp = (device const uint *)(a+4*width+(j*width+t)*8);
                sums[t] += sc * int2(dot4s(codes.x,xp[0])+dot4s(codes.y,xp[1]),
                                     dot4s(codes.z,xp[0])+dot4s(codes.w,xp[1]));
            }
        }
        float2 scale = float2(((device const half2 *)w)[pair]);
        for (uint t = 0; t < width; ++t) {
            int2 r = sums[t];
            r += simd_shuffle_xor(r,4);
            r += simd_shuffle_xor(r,2);
            r += simd_shuffle_xor(r,1);
            acc[t] += float2(r) * (scale * ((device const float *)a)[t]);
        }
    }
    if (part == 0)
        for (uint t = 0; t < width; ++t)
            ((device float2 *)out)[(pos.y*width+t)*(shape.z/2)+pos.x*4+pair] = acc[t];
}

kernel void paired_one(device const uchar *w, device const char *x, device float *out,
                       constant uint4 &shape, uint2 pos [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    paired<1>(w,x,out,shape,pos,lane);
}
kernel void paired_four(device const uchar *w, device const char *x, device float *out,
                        constant uint4 &shape, uint2 pos [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    paired<4>(w,x,out,shape,pos,lane);
}

// Four lanes per Q8_0 channel. The 136-byte blocks are 8-byte aligned,
// while a single activation row has only two-byte alignment.
template<uint width>
inline void q8_group(device const uchar *weights, device const char *acts, device float *out,
                     uint4 shape, uint2 pos, uint lane) {
    uint channel = pos.x * 8 + lane / 4;
    uint row = channel % 4, part = lane % 4;
    device const uchar *w = weights + (channel / 4) * shape.y * 136;
    device const char *a = acts + pos.y * shape.y * width * 34;
    float acc[width] = {};
    for (uint b = 0; b < shape.y; ++b, w += 136, a += width * 34) {
        uint2 codes = ((device const uint2 *)(w + 8))[part * 4 + row];
        float d = float(((device const half *)w)[row]);
        for (uint t = 0; t < width; ++t) {
            device const ushort *p = (device const ushort *)(a + 2*width + (part*width+t)*8);
            uint2 x = as_type<uint2>(ushort4(p[0],p[1],p[2],p[3]));
            int sum = dot4s(codes.x,x.x) + dot4s(codes.y,x.y);
            sum += simd_shuffle_xor(sum,2);
            sum += simd_shuffle_xor(sum,1);
            acc[t] = fma(float(sum), d * float(((device const half *)a)[t]), acc[t]);
        }
    }
    if (part == 0)
        for (uint t = 0; t < width; ++t)
            out[(pos.y*width+t)*shape.z+channel] = acc[t];
}

kernel void group_one(device const uchar *w, device const char *x, device float *out,
                      constant uint4 &shape, uint2 pos [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
    q8_group<1>(w,x,out,shape,pos,lane);
}
kernel void group_four(device const uchar *w, device const char *x, device float *out,
                       constant uint4 &shape, uint2 pos [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    q8_group<4>(w,x,out,shape,pos,lane);
}

kernel void paired_eight(device const uchar *w, device const char *x, device float *out,
                        constant uint4 &shape, uint2 pos [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    paired<8>(w,x,out,shape,pos,lane);
}

kernel void group_eight(device const uchar *w, device const char *x, device float *out,
                       constant uint4 &shape, uint2 pos [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    q8_group<8>(w,x,out,shape,pos,lane);
}

// Research matrix path only. One SIMD group owns eight consecutive queries
// for one head. Stream 32 positions at a time, keeping the unnormalized
// output in registers and the online softmax state in the first eight lanes.
// Shape = {prefix, layer, capacity, live rows}. KV remains in decode format.
kernel void flash_prefill(device const Block *q, device const Block *kv, device float *out,
                           constant uint4 &b, uint2 tile [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half queries[8*128], panel[32*128], prob[8*32];
    threadgroup float scores[8*32], pv[8*128], factor[8];
    uint start = tile.y * 8;
    uint end = b.x + min(start + 8, b.w);
    kv += b.y * b.z * 64 + tile.x / 6 * 4;
    float result[32] = {};
    for (uint i = 0; i < 32; ++i) {
        uint t = min(start + i/4, b.w - 1);
        device const Block &src = q[(t*48 + tile.x)*4 + i%4];
        queries[i*32 + lane] = half(src.code[lane]) * src.scale;
    }
    float peak = -INFINITY, mass = 0;
    for (uint base = 0; base < end; base += 32) {
        for (uint i = 0; i < 128; ++i) {
            uint t = base + i/4;
            device const Block &src = kv[min(t, end-1)*64 + i%4];
            panel[i*32 + lane] = half(src.code[lane]) * src.scale;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 dots[4];
        for (uint j = 0; j < 4; ++j)
            dots[j] = make_filled_simdgroup_matrix<float,8,8>(0.f);
        for (uint k = 0; k < 128; k += 8) {
            simdgroup_half8x8 a, key;
            simdgroup_load(a, queries+k, 128);
            for (uint j = 0; j < 4; ++j) {
                simdgroup_load(key, panel+j*8*128+k, 128, ulong2(0), true);
                simdgroup_multiply_accumulate(dots[j], a, key, dots[j]);
            }
        }
        for (uint j = 0; j < 4; ++j)
            simdgroup_store(dots[j], scores+j*8, 32);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < 8) {
            uint visible = min(end, b.x + start + lane + 1);
            uint count = visible > base ? min(32u, visible - base) : 0;
            float prev = peak;
            for (uint j = 0; j < count; ++j)
                peak = max(peak, scores[lane*32+j] * rsqrt(128.f));
            float scale = exp(prev-peak);
            factor[lane] = scale;
            mass *= scale;
            for (uint j = 0; j < 32; ++j) {
                float value = j < count ? exp(scores[lane*32+j] * rsqrt(128.f) - peak) : 0.f;
                mass += value;
                prob[lane*32+j] = half(value);
            }
        }
        for (uint i = 0; i < 128; ++i) {
            uint t = base + i/4;
            device const Block &src = kv[min(t, end-1)*64 + 32 + i%4];
            panel[i*32 + lane] = half(src.code[lane]) * src.scale;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint col = 0; col < 128; col += 8) {
            auto sum = make_filled_simdgroup_matrix<float,8,8>(0.f);
            for (uint j = 0; j < 32; j += 8) {
                simdgroup_half8x8 a, v;
                simdgroup_load(a, prob+j, 32);
                simdgroup_load(v, panel+j*128+col, 128);
                simdgroup_multiply_accumulate(sum, a, v, sum);
            }
            simdgroup_store(sum, pv+col, 128);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < 32; ++i)
            result[i] = fma(result[i], factor[i/4], pv[i*32+lane]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < 32; ++i) {
        uint t = start + i/4;
        float norm = simd_shuffle(mass, i/4);
        if (t < b.w)
            out[(t*48+tile.x)*128 + i%4*32 + lane] = result[i] / norm;
    }
}
