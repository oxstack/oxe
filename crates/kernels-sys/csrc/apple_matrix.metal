#ifdef PANEL_BF16
using PanelScalar = bfloat;
using Panel4 = bfloat4;
using PanelMatrix = simdgroup_bfloat8x8;
#else
using PanelScalar = half;
using Panel4 = half4;
using PanelMatrix = simdgroup_half8x8;
#endif

#ifdef QWEN_GROUPED
#ifdef QWEN_ROUTED
constexpr bool routedPairs() { return true; }
// Four signed IQ4_XS levels per word, in little-endian code order.
// Select a word with the upper two bits, then sign-extend its chosen
// byte. This avoids a cross-lane shuffle for every decoded weight.
inline float4 iq4_lookup(uchar4 codes) {
    uint4 c=uint4(codes);
    uint4 lo=select(uint4(0xbfad9881u),uint4(0xf6eaddcfu),(c&4)!=0);
    uint4 hi=select(uint4(0x26190d01u),uint4(0x71594535u),(c&4)!=0);
    uint4 words=select(lo,hi,c>=8);
    return float4(as_type<char4>(uchar4(words>>((c&3)*8))));
}

#else
constexpr bool routedPairs() { return false; }
// A constant-address-space codebook allows independent indexed reads
// without a cross-lane shuffle for each weight.
constant char iq4_levels[]={-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
inline float4 iq4_lookup(uchar4 c) {
    return float4(iq4_levels[c.x],iq4_levels[c.y],iq4_levels[c.z],iq4_levels[c.w]);
}

#endif

// Dense Q3_K and Q4_0 stay in GGUF order. Neither 110 nor 18 is a
// multiple of four, so load two aligned byte pairs per vector.
inline uchar4 dense_bytes(device const uchar *p) {
    auto v=(device const uchar2 *)p;
    return uchar4(v[0],v[1]);
}
inline float4 dense_weights(device const uchar *w,uint q,uint n,uint k,uint stride) {
    if(q==40) {
        w+=((n*stride+k)/32)*18;
        uchar4 codes=(dense_bytes(w+2+k%16)>>(k%32/16*4))&15;
        return float(*(device const half *)w)*(float4(codes)-8.f);
    }
    if(q==3) {
        w+=((n*stride+k)/256)*110;
        uint g=k%256/16;
        uint lo=(w[96+g%8]>>(g/8*4))&15;
        uint hi=(w[104+g%4]>>(g/4*2))&3;
        float d=float(*(device const half *)(w+108))*(int(lo+16*hi)-32);
        uchar4 codes=(dense_bytes(w+32+k%256/128*32+k%32)>>(k%128/32*2))&3;
        uchar4 high=(dense_bytes(w+k%32)>>(k%256/32))&1;
        return d*(float4(codes)+float4(high)*4.f-4.f);
    }
    // Only the four-row HC injection cannot be interleaved by eight.
    if(q==34) {
        w+=((n*stride+k)/256)*144;
        uint g=k%256/32;
        auto s=w+4+g%4;
        uint sc=g<4 ? s[0]&63 : (s[8]&15)|((s[0]>>6)<<4);
        uint bias=g<4 ? s[4]&63 : (s[8]>>4)|((s[4]>>6)<<4);
        uchar4 codes=(dense_bytes(w+16+g/2*32+k%32)>>(g%2*4))&15;
        auto dm=(device const half *)w;
        return (float(dm[0])*sc)*float4(codes)-float(dm[1])*bias;
    }
    // Packed Q4_K. Keep the dequantized vector in float for step dots.
    w+=(n/8*(stride/256)+k/256)*1152;
    uint r=n%8,g=k%256/32;
    auto s=w+32+g*12+r%4;
    uint sc=r<4 ? s[0]&63 : (s[8]&15)|((s[0]>>6)<<4);
    uint bias=r<4 ? s[4]&63 : (s[8]>>4)|((s[4]>>6)<<4);
    auto dm=(device const half *)w;
    uchar4 codes=*(device const uchar4 *)(w+128+g/2*256+k%32/8*64+r*8+k%8);
    return (float(dm[r])*sc)*float4((codes>>(g%2*4))&15)-float(dm[8+r])*bias;
}

// Q2_K and Q2_0 retain GGML row order. Q3_K uses the very same 8x8
// interleave as the CPU arena (make_block_q3_Kx8), never raw GGUF.
inline float4 low_bit_weights(device const uchar *w,uint q,uint n,uint k,uint stride) {
    if(q==42) {
        w+=((n*stride+k)/64)*18;
        uint code=w[2+k%64/4];
        return float(*(device const half *)w)*(float4((uint4(code)>>uint4(0,2,4,6))&3)-1.f);
    }
    if(q==2) {
        w+=((n*stride+k)/256)*84;
        uint sm=w[k%256/16];
        auto dm=(device const half *)(w+80);
        uint bits=*(device const uint *)(w+16+k%256/128*32+k%32);
        uchar4 codes=as_type<uchar4>((bits>>(k%128/32*2))&0x03030303u);
        return (float(dm[0])*(sm&15))*float4(codes)-float(dm[1])*(sm>>4);
    }
    w+=(n/8*(stride/256)+k/256)*880;
    uint r=n%8, g=k%256/16;
    uint lo=(w[16+g%8*8+r]>>(g/8*4))&15;
    uint hi=(w[80+g%4*8+r]>>(g/4*2))&3;
    float d=float(((device const half *)w)[r])*(int(lo+16*hi)-32);
    // Six eight-code stripes use the high six bits of X,Y,Z. The
    // remaining two straddle X/Y and Y/Z in the low two bits.
    auto p=(device const uint *)(w+112+(g/4*4+r/2)*48+r%2*8+k%8);
    uint i=k%64/8;
    uint bits=i<6 ? p[i/2*4]>>(5-i%2*3) :
              i==6 ? (p[0]&0x03030303u)|((p[4]&0x01010101u)<<2) :
                     ((p[4]>>1)&0x01010101u)|((p[8]&0x03030303u)<<1);
    return d*(float4(as_type<uchar4>((bits&0x07070707u)^0x04040404u))-4.f);
}
#endif

// Each thread unpacks two aligned eight-code segments from the CPU cache.
// Keep scales in float until the final conversion to the matrix operand.
inline Panel4 unpack4(device const uchar *w, uint q, uint n, uint k, uint stride) {
    uint r = n % 8, j = k % 256 / 8;
#ifdef QWEN_GROUPED
    // Internal panel selector 33 distinguishes raw dense from packed expert Q3_K.
    if (q==33 || q==40) return Panel4(dense_weights(w,q==33 ? 3 : 40,n,k,stride));
    if (q==2 || q==3 || q==42) return Panel4(low_bit_weights(w,q,n,k,stride));
    if (q == 17) {
        ushort4 bits=*(device const ushort4 *)(w+(n*stride+k)*2);
        return Panel4(as_type<float4>(uint4(bits)<<16));
    }
    if (q == 23) {
        // block_lut4_r4 stores rows 0/1 in low nibbles and 2/3 in high.
        w += (n/4*(stride/256)+k/256)*560;
        uint sub = j/4;
        float scale = ((device const float *)w)[n%4]*char(w[16+sub*4+n%4]);
        uchar4 codes = *(device const uchar4 *)(w+48+sub*64+j%4*16+n%2*8+k%8);
        codes = (codes >> (n/2%2*4)) & 15;
        return Panel4(scale*iq4_lookup(codes));
    }
#endif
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
        uchar4 code = as_type<uchar4>((as_type<uint>(lo) >> (j/4%2*4)) & 0x0f0f0f0fu);
        if (q == 5) {
            uchar4 hi = *(device const uchar4 *)stripe;
            code |= ((hi >> (j/4)) & 1) << 4;
        }
        return Panel4((d*sc)*float4(code) -
                     float(((device const half *)w)[8+r])*bias);
    }
    uchar4 lo = *(device const uchar4 *)(w+k%8+144+(j/16*8+j%8)*64+r*8);
    uchar4 hi = *(device const uchar4 *)(w+k%8+1168+(j/16*4+j%4)*64+r*8);
    uchar4 code = as_type<uchar4>(((as_type<uint>(lo) >> (j/8%2*4)) & 0x0f0f0f0fu) | (((as_type<uint>(hi) >> (j/4%4*2)) & 0x03030303u)<<4));
    return Panel4((d*char(w[16+j/2*8+r]))*(float4(code)-32.f));
}

// Four SIMD groups share a 64x32 panel of each operand. Each group owns
// 32x32 outputs, with FP32 accumulators persistent across the K loop.
template<uint U=4, uint PairBytes=0>
inline void matrix_tile(device const uchar *w, device const float *x, device float *y,
                        uint4 p, uint2 tile, uint tid, uint input,
                        threadgroup PanelScalar *a, threadgroup PanelScalar *b) {
    // A paired tile loads 32 gate and 32 up channels. Both panels
    // have 512 rows. The upper half of the group already indexes
    // rows 32..63, so advance by the remaining 480 packed rows.
    constexpr uint span=PairBytes ? 16 : 32;
    uint m=tile.y*64, n=tile.x*(2*span);
    uint i=tid/64*(8*U), j=tid/32%2*span;
    if(PairBytes && tid>=64) w+=PairBytes/16*15;
    simdgroup_float8x8 c[U][4];
    for (uint u=0; u<U; ++u)
        for (uint v=0; v<4; ++v)
            c[u][v] = make_filled_simdgroup_matrix<float,8,8>(0.f);
#ifdef QWEN_MOE_TILES
    // The fused gate/up panels have K=2048. Carry the next activation
    // stripe across the MMA loop and issue its load before unpacking.
    Panel4 ahead[4];
    if(PairBytes) for(uint h=0;h<4;++h)
        ahead[h]=tid<U*32 && input<p.w ? Panel4(*(device const float4 *)(x+input*2048+tid%2*16+h*4)) : Panel4(0);
#endif
    for (uint k=0; k<p.y; k+=32) {
        // Issue both device reads before waiting for the previous panel.
        // The barrier protects threadgroup storage only.
        Panel4 weights[4], acts[4];
        uint col = tid%2*16;
        for (uint h=0; h<4; ++h) {
#ifdef QWEN_MOE_TILES
            if(PairBytes) {
                acts[h]=ahead[h];
                if(k+32<2048 && tid<U*32 && input<p.w)
                    ahead[h]=Panel4(*(device const float4 *)(x+input*2048+k+32+col+h*4));
            } else
#endif
            acts[h] = tid<U*32 && input < p.w ? Panel4(*(device const float4 *)(x+input*p.y+k+col+h*4)) : Panel4(0);
        }
#ifdef RESIDENT_PANEL
        // Packed Q4_K and Q5_K panels share a scale and minimum across
        // both eight-code stripes. Q5_K stores the high bits in the first
        // four stripes, before the 256-byte nibble planes.
#ifdef QWEN_GROUPED
        if(p.x==23) {
            // One load supplies channels (0,2) or (1,3) of an R4
            // quartet. Split the nibbles into separate MMA rows.
            uint sub=k/32%8, r=tid/4%2;
            auto block=w+((n/4+tid/8)*(p.y/256)+k/256)*560;
            uint2 bits=*(device const uint2 *)(block+48+sub*64+tid%4*16+r*8);
            for(uint h=0;h<2;++h) {
                uint channel=r+h*2;
                float d=((device const float *)block)[channel]*char(block[16+sub*4+channel]);
                for(uint v=0;v<2;++v) {
                    uchar4 c=as_type<uchar4>((bits[v]>>(h*4))&0x0f0f0f0fu);
                    weights[h*2+v]=Panel4(d*iq4_lookup(c));
                }
            }
        } else
#endif
        if (p.x == 4 || p.x == 5) {
#ifdef QWEN_SLAB_PREFILL
            // One lane owns the same eight K positions in two adjacent
            // channels. A uint4 spans both rows, including the Q5 high plane.
            uint row=n+tid/4*2, r=row%8, section=k/32%8;
            auto block=w+(row/8*(p.y/256)+k/256)*(p.x==5 ? 1408 : 1152);
            auto stripe=block+128+r*8+tid%4*64;
            uint4 bits=*(device const uint4 *)(stripe+(p.x==5 ? 256 : 0)+section/2*256);
            bits=(bits>>(section%2*4))&0x0f0f0f0fu;
            if(p.x==5) bits|=((*(device const uint4 *)stripe>>section)&0x01010101u)<<4;
            for(uint h=0;h<2;++h) {
                auto scales=block+32+section*12+r%4+h;
                uint scale=r<4 ? scales[0]&63 : (scales[8]&15) | ((scales[0]>>6)<<4);
                uint bias=r<4 ? scales[4]&63 : (scales[8]>>4) | ((scales[4]>>6)<<4);
                float d=float(((device const half *)block)[r+h])*scale;
                float biasValue=float(((device const half *)block)[8+r+h])*bias;
                for(uint v=0;v<2;++v)
                    weights[2*h+v]=Panel4(float4(as_type<uchar4>(bits[2*h+v]))*d-biasValue);
            }
#else
            uint row = n + tid/2;
            uint r = row%8;
            uint section = k/32%8;
            device const uchar *block = w+(row/8*(p.y/256)+k/256)*(p.x==5 ? 1408 : 1152);
            device const uchar *scales = block+32+section*12+r%4;
            uint scale = r<4 ? scales[0]&63 : (scales[8]&15) | ((scales[0]>>6)<<4);
            uint bias = r<4 ? scales[4]&63 : (scales[8]>>4) | ((scales[4]>>6)<<4);
            float d = float(((device const half *)block)[r])*scale;
            float m = float(((device const half *)block)[8+r])*bias;
            device const uchar *stripe = block+128+r*8+tid%2*128;
            for(uint j=0;j<2;++j) {
                auto pair = stripe+j*64;
                uint2 bits = *(device const uint2 *)(pair+(p.x==5 ? 256 : 0)+section/2*256);
                bits = (bits >> (section%2*4)) & 0x0f0f0f0f;
                if (p.x==5) bits |= ((*(device const uint2 *)pair >> section) & 0x01010101u) << 4;
                weights[j*2] = Panel4(float4(as_type<uchar4>(bits.x))*d-m);
                weights[j*2+1] = Panel4(float4(as_type<uchar4>(bits.y))*d-m);
            }
#endif
        } else
#endif
        {
            for (uint h=0; h<4; ++h) {
#ifdef RESIDENT_PANEL
                if (p.x == 16)
                    weights[h] = *(device const Panel4 *)((device const PanelScalar *)w+n*p.y+k*64+tid*16+h*4);
                else
#endif
                    weights[h] = unpack4(w,p.x,n+tid/2,k+col+h*4,p.y);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint h=0; h<4; ++h) {
            // Four 64x8 slabs make each 8x8 fragment contiguous.
            uint offset = (col+h*4)/8*512+tid/2*8+h%2*4;
            *(threadgroup Panel4 *)(a+offset) = acts[h];
#if defined(QWEN_GROUPED) && defined(RESIDENT_PANEL)
            if(p.x==23) offset=tid%4*512+(tid/8*4+tid/4%2+h/2*2)*8+h%2*4;
#endif
#if defined(QWEN_SLAB_PREFILL) && defined(RESIDENT_PANEL)
            if(p.x==4 || p.x==5) offset=tid%4*512+tid/4*16+h*4;
#endif
            *(threadgroup Panel4 *)(b+offset) = weights[h];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint t=0; t<32; t+=8) {
            PanelMatrix l[U], r[4];
            for (uint u=0; u<U; ++u) {
                simdgroup_load(l[u],a+(i+8*u)*8+t*64,8);
            }
            for (uint u=0; u<4; ++u) {
                uint channel=PairBytes ? j+8*(u%2)+32*(u/2) : j+8*u;
                simdgroup_load(r[u],b+channel*8+t*64,8,ulong2(0),true);
            }
            for (uint u=0; u<U; ++u)
                for (uint v=0; v<4; ++v)
                    simdgroup_multiply_accumulate(c[u][v],l[u],r[v],c[u][v]);
        }
    }
    // Fuse SwiGLU while both FP32 fragments are in registers.
    // Keep the division order of qwen_swish and constant fragment indices.
    #pragma unroll
    for(uint u=0;u<U;++u) {
        #pragma unroll
        for(uint v=0;v<(PairBytes ? 2 : 4);++v) {
            if(PairBytes) {
                float2 g=float2(c[u][v].thread_elements()[0],c[u][v].thread_elements()[1]);
                float2 z=float2(c[u][v+2].thread_elements()[0],c[u][v+2].thread_elements()[1]);
                float2 out=(g/(1.f+exp(-g)))*z;
                simdgroup_float8x8 o;
                o.thread_elements()[0]=out.x;
                o.thread_elements()[1]=out.y;
                simdgroup_store(o,y+(m+i+8*u)*p.z+n+j+8*v,p.z);
            } else simdgroup_store(c[u][v],y+(m+i+8*u)*p.z+n+j+8*v,p.z);
        }
    }
}

kernel void matrix_panel(device const uchar *w, device const float *x, device float *y,
                         constant uint4 &p, uint2 tile [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
    threadgroup PanelScalar a[2048], b[2048];
    matrix_tile(w, x, y, p, tile, tid, tile.y*64+tid/2, a, b);
}

// Cold prompt graphs bind a fixed format per projection. Specialize the
// unpack before entering the K loop and retain the generic probe entry.
#ifdef RESIDENT_PANEL
template<uint Q>
kernel void resident_matrix(device const uchar *w, device const float *x, device float *y,
                            constant uint4 &p, uint2 tile [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    threadgroup PanelScalar a[2048], b[2048];
    matrix_tile(w, x, y, uint4(Q,p.yzw), tile, tid, tile.y*64+tid/2, a, b);
}

#define PANEL(Q) template [[host_name("panel" #Q)]] kernel void resident_matrix<Q>(device const uchar *, device const float *, device float *, constant uint4 &, uint2, uint);
PANEL(4)
PANEL(6)
PANEL(8)
PANEL(16)
#ifdef QWEN_GROUPED
template [[host_name("panel3")]] kernel void resident_matrix<33>(device const uchar *, device const float *, device float *, constant uint4 &, uint2, uint);
PANEL(40)
PANEL(5)
PANEL(17)
#endif

// Expand once per dense projection into a single reusable 64x32-tiled
// buffer. Unpacked values have exactly the same rounding as matrix_tile.
#ifdef QWEN_GROUPED
kernel void expand8(device const uchar *w, device Panel4 *out, constant uint4 &p,
                    uint2 tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint n = tile.x*64, k = tile.y*32;
    for (uint h=0; h<4; ++h)
        out[(n*p.y+k*64)/4+tid*4+h] = unpack4(w,8,n+tid/2,k+tid%2*16+h*4,p.y);
}
#endif
kernel void expand6(device const uchar *w, device Panel4 *out, constant uint4 &p,
                    uint2 tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint n = tile.x*64, k = tile.y*32;
    for (uint h=0; h<4; ++h)
        out[(n*p.y+k*64)/4+tid*4+h] = unpack4(w,6,n+tid/2,k+tid%2*16+h*4,p.y);
}
kernel void expand4(device const uchar *w, device Panel4 *out, constant uint4 &p,
                    uint2 tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint n = tile.x*64, k = tile.y*32;
    for (uint h=0; h<4; ++h)
        out[(n*p.y+k*64)/4+tid*4+h] = unpack4(w,4,n+tid/2,k+tid%2*16+h*4,p.y);
}
#undef PANEL
#endif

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
