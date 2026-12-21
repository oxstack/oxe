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
                     device atomic_uint *invalid,
                     uint2 pos [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    bool q8 = shape.x == 8;
    uint width = shape.w > 8 ? 4 : shape.w;
    bool panel = shape.w > 8 && pos.y < (shape.w & ~3u);
    uint t = pos.y % width, len = q8 ? 32 : 256;
    x += (pos.y * shape.y + pos.x) * len;
    a += (pos.y / width * shape.y + pos.x) * (q8 ? 34 : 292) * width;
    float peak = 0;
    bool bad = false;
    for (uint j = lane; j < len; j += 32) {
        bad |= !isfinite(x[j]);
        peak = max(peak, abs(x[j]));
    }
    // Keep the failure across projections, even for discarded prompt rows.
    // Zero the block so no nonfinite value reaches an integer conversion.
    if (simd_any(bad)) {
        if (!lane) {
            atomic_store_explicit(invalid, 1u, memory_order_relaxed);
            if (q8) ((device half *)a)[t] = 0;
            else ((device float *)a)[t] = 0;
        }
        for (uint j = lane; j < len; j += 32)
            a[(q8 ? 2 : 4) * width + (j / 8 * width + t) * 8 + j % 8] = 0;
        return;
    }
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
        // CPU quantize_mat4_raw rounds the product before converting.
        // quantize_row_raw uses a biased FMA for Q8_K tail and decode rows.
        float v = q8 || panel ? rint(x[j] * inv) : fma(x[j],inv,12582912.f) - 12582912.f;
        a[(q8 ? 2 : 4) * width + (j / 8 * width + t) * 8 + j % 8] =
            char(clamp(v, -127.f, 127.f));
    }
}

// One SIMD group packs a 32-code block. Both attention operands and
// resident K/V use signed codes and a binary16 scale.
struct Block { half scale; char code[32]; };
inline void pack_block(device Block &dst, float x, uint lane, device atomic_uint *invalid) {
    if (simd_any(!isfinite(x))) {
        if (!lane) atomic_store_explicit(invalid, 1u, memory_order_relaxed);
        x = 0;
    }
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
                         device atomic_uint *invalid,
                         uint2 p [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint token = b.x + p.y;
    uint index = p.x * 32 + lane;
    float2 angle = rope[token * 64 + index % 128 / 2];
    pack_block(query[p.y * 192 + p.x], rotate_pair(q[p.y * 6144 + index], angle, lane), lane, invalid);
    if (p.x < 32) {
        // Separate planes, each [layer][head][position][4 blocks].
        uint slot = ((b.y * 8 + p.x / 4) * b.z + token) * 4 + p.x % 4;
        uint j = p.y * 1024 + index;
        pack_block(kv[slot], rotate_pair(k[j], angle, lane), lane, invalid);
        pack_block(kv[slot + 44 * 32 * b.z], v[j], lane, invalid);
    }
}

kernel void attend(device const Block *q, device const Block *kv, device float *out,
                   constant uint4 &b, uint2 p [[threadgroup_position_in_grid]],
                   threadgroup float *scores [[threadgroup(0)]],
                   uint group [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
    uint head = p.y * 48 + p.x;
    q += head * 4;
    kv += (b.y * 8 + p.x / 6) * b.z * 4;
    // Split keys across groups, then split PV by output channel.
    // A single head never spills its attention weights to device memory.
    threadgroup float peaks[4];
    float peak = -INFINITY;
    uint n = b.x + p.y + 1;
    // Assign whole score tiles without changing softmax or PV reduction order.
    for (uint start = group * 256; start < n; start += 256 * b.w) {
        for (uint j = start; j < min(start + 256, n); ++j) {
            float score = 0;
            for (uint i = 0; i < 4; ++i) {
                device const Block &key = kv[j * 4 + i];
                int sum = simd_sum(int(q[i].code[lane]) * int(key.code[lane]));
                score = fma(float(sum),float(q[i].scale)*float(key.scale),score);
            }
            score *= rsqrt(128.f);
            if (lane == 0) scores[j] = score;
            peak = max(peak,score);
        }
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
                device const Block &v = kv[44 * 32 * b.z + j * 4 + i];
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
    uint id = 166144;
    bool bad = false;
    for (uint i = lane; i < 166144; i += 32) {
        float v = logits[t * 166144 + i];
        bad |= !isfinite(v);
        if (v > best) { best = v; id = i; }
    }
    float peak = simd_max(best);
    uint result = simd_min(best == peak ? id : 166144u);
    if (simd_any(bad)) result = 166144u;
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

// Matrix research path only. Keep Q, scores, probabilities and PV in
// registers. Each lane owns two columns of an 8x8 fragment. XOR 1 and
// XOR 8 cover the other three lanes in the same query row.
inline half2 kv_pair(device const Block &block, uint index) {
    return half2(block.code[index], block.code[index+1]) * block.scale;
}

#ifdef EXPAND_KV
// Reuse the completed projection scratch. One expansion per KV head
// replaces repeated Q8 unpacking across every query tile and GQA lane.
kernel void expand_kv(device const Block *cache, device half *scratch, constant uint4 &b,
                      uint2 p [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint stride = (b.x+b.w+31)&~31u;
    uint src = ((b.y*8+p.x/4)*b.z+min(p.y,b.x+b.w-1))*4+p.x%4;
    uint pos = p.y%8, dim = lane%8;
    uint dst = (p.x/4*stride+p.y/8*8)*128+(p.x%4*4+lane/8)*64;
    // Invert flash_prefill's SIMD lane-to-fragment mapping. Store K
    // transposed and V in row order, two adjacent halves per lane.
    uint ki = (dim/4*16+pos/4*8+dim%4*2+pos/2%2)*2+pos%2;
    uint vi = (pos/4*16+dim/4*8+pos%4*2+dim/2%2)*2+dim%2;
    scratch[dst+ki] = half(cache[src].code[lane])*cache[src].scale;
    src += 44*32*b.z;
    scratch[dst+stride*1024+vi] = half(cache[src].code[lane])*cache[src].scale;
}
kernel void flash_prefill(device const Block *q, device const half *kv, device float *out,
#elif defined(MINI_GRAPH)
kernel void flash_prefill(device const half *q, device const half *kv, device float *out,
                          device float *masses,
#ifdef MINI_EXPERIMENTAL
                          uint tid [[thread_index_in_threadgroup]],
#endif
#else
kernel void flash_prefill(device const Block *q, device const Block *kv, device float *out,
#endif
                          constant uint4 &b, uint2 tile [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    uint r = lane/16*4 + lane/2%4, c = lane/8%2*4 + lane%2*2;
    uint start = tile.y*8, row = start+r;
#ifdef MINI_GRAPH
#ifdef MINI_EXPERIMENTAL
    // Sixteen SIMD groups own the same eight positions for one KV head.
    // Load each packed K and V fragment once per threadgroup.
    threadgroup half2 keys[2048], values[2048];
    tile.x=tile.x*16+tid/32;
#endif
    // b = {padded V stride, layer, context, rows}
    constexpr uint heads = 32;
    uint end = min(start+8,b.w), visible = min(row+1,b.w);
    uint stride = (b.w+31)&~31u;
    uint valueOffset = stride*256;
    kv += tile.x/16*stride*128;
    q += (min(row,b.w-1)*32+tile.x)*128;
#else
    constexpr uint heads = 48;
    uint end = b.x + min(start+8, b.w);
    uint visible = b.x + min(row+1, b.w);
#ifdef EXPAND_KV
    uint stride = (b.x+b.w+31)&~31u;
    uint valueOffset = stride*1024;
    kv += tile.x/6*stride*128;
#else
    kv += (b.y*8 + tile.x/6)*b.z*4;
#endif
    q += (min(row,b.w-1)*48 + tile.x)*4;
#endif
    simdgroup_half8x8 query[16];
    float2 result[16] = {};
    for (uint k=0; k<16; ++k) {
#ifdef MINI_GRAPH
        half2 pair = half2(q[k*8+c],q[k*8+c+1]);
#else
        half2 pair = kv_pair(q[k/4], k%4*8+c);
#endif
        query[k].thread_elements()[0] = pair.x;
        query[k].thread_elements()[1] = pair.y;
    }
    float peak = -INFINITY, mass = 0;
    for (uint base=0; base<end; base+=32) {
#ifdef MINI_EXPERIMENTAL
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i=tid;i<2048;i+=512) {
            keys[i]=((device const half2 *)(kv+base*128))[i];
            values[i]=((device const half2 *)(kv+valueOffset+base*128))[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
        float2 scores[4];
        float highest = peak;
        for (uint j=0; j<4; ++j) {
            auto dot = make_filled_simdgroup_matrix<float,8,8>(0.f);
            uint key = base+j*8+c;
#if !defined(MINI_GRAPH) && !defined(EXPAND_KV)
            device const Block *a = kv + min(key,end-1)*4;
            device const Block *bkey = kv + min(key+1,end-1)*4;
#endif
            for (uint k=0; k<16; ++k) {
                simdgroup_half8x8 transposed;
#if defined(EXPAND_KV) || defined(MINI_GRAPH)
#ifdef MINI_EXPERIMENTAL
                half2 frag = keys[j*512+k*32+lane];
#else
                half2 frag = *(device const half2 *)(kv+(base+j*8)*128+k*64+lane*2);
#endif
                transposed.thread_elements()[0] = frag.x;
                transposed.thread_elements()[1] = frag.y;
#else
                uint i = k%4*8+r;
                transposed.thread_elements()[0] = half(a[k/4].code[i])*a[k/4].scale;
                transposed.thread_elements()[1] = half(bkey[k/4].code[i])*bkey[k/4].scale;
#endif
                simdgroup_multiply_accumulate(dot,query[k],transposed,dot);
            }
            float2 s = float2(dot.thread_elements()[0],dot.thread_elements()[1])*rsqrt(128.f);
            scores[j] = select(float2(-INFINITY),s,uint2(key,key+1)<visible);
            highest = max(highest,max(scores[j].x,scores[j].y));
        }
        highest = max(highest,simd_shuffle_xor(highest,1));
        highest = max(highest,simd_shuffle_xor(highest,8));
        float factor = exp(peak-highest);
        peak = highest;
        simdgroup_half8x8 prob[4];
        float subtotal = 0;
        for (uint j=0; j<4; ++j) {
            float2 p = exp(scores[j]-peak);
            subtotal += p.x+p.y;
            prob[j].thread_elements()[0] = half(p.x);
            prob[j].thread_elements()[1] = half(p.y);
        }
        subtotal += simd_shuffle_xor(subtotal,1);
        subtotal += simd_shuffle_xor(subtotal,8);
        mass = mass*factor + subtotal;
        for (uint k=0; k<16; ++k) {
            auto sum = make_filled_simdgroup_matrix<float,8,8>(0.f);
            for (uint j=0; j<4; ++j) {
                simdgroup_half8x8 value;
#if defined(EXPAND_KV) || defined(MINI_GRAPH)
#ifdef MINI_EXPERIMENTAL
                half2 frag = values[j*512+k*32+lane];
#else
                half2 frag = *(device const half2 *)(kv+valueOffset+(base+j*8)*128+k*64+lane*2);
#endif
                value.thread_elements()[0] = frag.x;
                value.thread_elements()[1] = frag.y;
#else
                uint t = min(base+j*8+r,end-1);
                half2 pair = kv_pair(kv[44*32*b.z+t*4+k/4],k%4*8+c);
                value.thread_elements()[0] = pair.x;
                value.thread_elements()[1] = pair.y;
#endif
                simdgroup_multiply_accumulate(sum,prob[j],value,sum);
            }
            result[k] = fma(result[k],float2(factor),float2(sum.thread_elements()[0],sum.thread_elements()[1]));
        }
    }
    if (row < b.w) {
        for (uint k=0; k<16; ++k) {
            uint pos = (row*heads+tile.x)*128+k*8+c;
#ifdef MINI_GRAPH
            // Leave the numerator and mass separate so gate application
            // retains its original FP32 multiply-then-divide order.
            if (k==0 && c==0) masses[row*heads+tile.x]=mass;
            out[pos] = result[k].x;
            out[pos+1] = result[k].y;
#else
            out[pos] = result[k].x/mass;
            out[pos+1] = result[k].y/mass;
#endif
        }
    }
}
