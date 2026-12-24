// MiniCPM5 routed branch. Every slot has a single owner, even for tied
// scores. Selection includes the bias, normalization uses raw probabilities.
struct Route { uint expert, rank; float weight; };
kernel void router(device const float *x, device const float *w, device float *logits,
                   constant uint &rows, uint2 p [[threadgroup_position_in_grid]],
                   uint lane [[thread_index_in_simdgroup]]) {
    // Each lane retains its original reduction order. Share four weights
    // across eight tokens, keeping the 32 partial sums in registers.
    uint first = p.y * 8;
    float sum[8][4] = {};
    for (uint k=lane; k<2048; k+=32) {
        float weights[4];
        for (uint j=0; j<4; ++j) weights[j]=w[(p.x*4+j)*2048+k];
        for (uint i=0; i<8; ++i) {
            float a=x[min(first+i,rows-1)*2048+k];
            for (uint j=0; j<4; ++j) sum[i][j]=fma(a,weights[j],sum[i][j]);
        }
    }
    for (uint i=0; i<8; ++i) {
        for (uint j=0; j<4; ++j) {
            float s = simd_sum(sum[i][j]);
            if (lane==0 && first+i<rows)
                logits[(first+i)*160+p.x*4+j]=1.f/(1.f+exp(-s));
        }
    }
}

inline void select_routes(device const float *prob, device const float *bias, device Route *routes,
                          device atomic_uint *counts, float scale, uint t, uint lane, uint keep=16) {
    prob += t*160;
    float scores[5];
    for (uint i=0; i<5; ++i) {
        float s = prob[i*32+lane]+bias[i*32+lane];
        scores[i] = isfinite(s) ? s : -FLT_MAX;
    }
    float total = 0, retained = 0;
    for (uint j=0; j<16; ++j) {
        float best = -INFINITY;
        uint id = lane;
        for (uint i=0; i<5; ++i)
            if (scores[i]>best) { best = scores[i]; id = i*32+lane; }
        uint winner = simd_min(best==simd_max(best) ? id : 160u);
        if (winner%32==lane) scores[winner/32] = -INFINITY;
        if (lane==0) {
            uint rank = counts && j<keep ? atomic_fetch_add_explicit(counts+winner,1,memory_order_relaxed) : j;
            routes[t*16+j] = Route{winner,rank,prob[winner]};
            total += prob[winner];
            if (j<keep) retained += prob[winner];
        }
    }
    // Preserve the original full-width arithmetic on strict calls.
    // The square root limits amplification when discarding the tail.
    if (lane==0 && keep<16) {
        float factor=sqrt(max(1.f,total/max(retained,0.00006103515625f)));
        for (uint j=0; j<16; ++j) {
            float w=routes[t*16+j].weight/max(total,0.00006103515625f)*scale;
            routes[t*16+j].weight=j<keep ? w*factor : 0.f;
        }
    } else if (lane==0)
        for (uint j=0; j<16; ++j)
            routes[t*16+j].weight = routes[t*16+j].weight/max(total,0.00006103515625f)*scale;
}

kernel void choose(device const float *prob, device const float *bias, device Route *routes,
                   device atomic_uint *counts, constant float &scale,
                   uint t [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    select_routes(prob,bias,routes,counts,scale,t,lane);
}

// Round each bucket to 64 rows. At most 160 extra tiles, independent
// of skew. Empty and unused tiles never touch the weight mapping.
kernel void buckets(device atomic_uint *counts, device uint *starts, device uint *tiles,
                    uint lane [[thread_index_in_simdgroup]]) {
    uint base = 0;
    for (uint e=lane; e<160; e+=32) {
        uint count = atomic_load_explicit(counts+e,memory_order_relaxed);
        uint n = (count+63)/64;
        uint start = base+simd_prefix_exclusive_sum(n);
        starts[e] = start*64;
        for (uint j=0; j<n; ++j) {
            // The upper bits encode the number of 16-row groups. A
            // partially filled expert still owns its entire 64-row slot.
            uint live = min(64u,count-j*64);
            tiles[start+j] = e | (((live+15)/16)<<8);
        }
        base += simd_sum(n);
    }
    if (lane==0) starts[160] = base;
}

kernel void bucket_rows(device Route *routes, device const uint *starts, device uint *tokens,
                        uint s [[thread_position_in_grid]]) {
    uint row = starts[routes[s].expert]+routes[s].rank;
    tokens[row] = s/16;
    routes[s].rank = row;
}

kernel void grouped_pair(device const uchar *gate, device const uchar *up, device const float *x,
                           device float *y, device const uint *starts, device const uint *tiles,
                           device const uint *tokens, constant uint &rows,
                           uint2 tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (tile.y>=starts[160]) return;
    uint offset = (tiles[tile.y]&255)*512*8*144;
    // Each half loads 32 channels from a separate expert matrix.
    threadgroup PanelScalar a[2048], b[2048];
    device const uchar *w = (tid>=64 ? up : gate)+offset;
    uint input = tokens[tile.y*64+tid/2];
    uint4 shape(4,2048,512,rows);
    constexpr uint bytes=512*8*144;
    switch (tiles[tile.y]>>8) {
        case 1: matrix_tile<1,bytes>(w,x,y,shape,tile,tid,input,a,b); break;
        case 2: matrix_tile<2,bytes>(w,x,y,shape,tile,tid,input,a,b); break;
        case 3: matrix_tile<3,bytes>(w,x,y,shape,tile,tid,input,a,b); break;
        default: matrix_tile<4,bytes>(w,x,y,shape,tile,tid,input,a,b);
    }
}

template<uint Q>
kernel void grouped_down(device const uchar *w, device const float *x, device float *y,
                         device const uint *starts, device const uint *tiles,
                         uint2 tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (tile.y>=starts[160]) return;
    uint offset = (tiles[tile.y]&255)*2048*2*(Q==4 ? 144 : 210);
    threadgroup PanelScalar a[2048], b[2048];
    uint4 shape(Q,512,2048,starts[160]*64);
    uint input = tile.y*64+tid/2;
    switch (tiles[tile.y]>>8) {
        case 1: matrix_tile<1>(w+offset,x,y,shape,tile,tid,input,a,b); break;
        case 2: matrix_tile<2>(w+offset,x,y,shape,tile,tid,input,a,b); break;
        case 3: matrix_tile<3>(w+offset,x,y,shape,tile,tid,input,a,b); break;
        default: matrix_tile(w+offset,x,y,shape,tile,tid,input,a,b);
    }
}

template [[host_name("grouped_down4")]] kernel void grouped_down<4>(
    device const uchar *, device const float *, device float *, device const uint *, device const uint *, uint2, uint);
template [[host_name("grouped_down6")]] kernel void grouped_down<6>(
    device const uchar *, device const float *, device float *, device const uint *, device const uint *, uint2, uint);

kernel void combine(device const Route *routes, device const float *x, device float *y,
                    uint2 p [[thread_position_in_grid]]) {
    float sum = 0;
    for (uint j=0; j<16; ++j) {
        Route r = routes[p.y*16+j];
        if (r.weight!=0) sum += r.weight*x[r.rank*2048+p.x];
    }
    y[p.y*2048+p.x] = sum;
}

kernel void mini_norm(device const float *x, device const float *w, device float *y,
                      uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    float sum = 0;
    for (uint i=lane; i<2048; i+=32) sum += x[row*2048+i]*x[row*2048+i];
    float d = rsqrt(simd_sum(sum)/2048.f+1e-6f);
    for (uint i=lane; i<2048; i+=32) y[row*2048+i] = (x[row*2048+i]*d)*w[i];
}

// NeoX split halves. K is contiguous per position, V is transposed with
// the exact CPU stride including padding.
kernel void mini_rotate(device const float *q, device const float *k, device const float *v,
                        device half *query, device half *kv, device const float2 *rope,
                        constant uint4 &b, device half *scratch, uint2 p [[thread_position_in_grid]]) {
    uint i = p.x%64, h = p.x/64;
    uint t = min(p.y,b.w-1);
    float2 cs = rope[t*64+i];
    uint j = t*4096+h*128+i;
    if (p.y<b.w) {
        query[j] = half(q[j]*cs.x-q[j+64]*cs.y);
        query[j+64] = half(q[j+64]*cs.x+q[j]*cs.y);
    }
    if (h>=2) return;
    j = t*256+h*128+i;
    half2 key = half2(k[j]*cs.x-k[j+64]*cs.y,k[j+64]*cs.x+k[j]*cs.y);
    half2 value = half2(v[j],v[j+64]);
    if (p.y<b.w) {
        uint dst = ((b.y*2+h)*b.z+t)*128+i;
        kv[dst] = key.x;
        kv[dst+64] = key.y;
        uint vt = 28*256*b.z+((b.y*2+h)*128+i)*b.x+t;
        kv[vt] = value.x;
        kv[vt+64*b.x] = value.y;
    }
    // Pack an ephemeral copy in SIMD fragment order in the idle expert scratch.
    // The partial final tile replicates a valid row behind the causal mask.
    uint stride = (b.w+31)&~31u, pos = p.y%8, dim = i%8;
    uint dst = (h*stride+p.y/8*8)*128+i/8*64;
    uint ki = (dim/4*16+pos/4*8+dim%4*2+pos/2%2)*2+pos%2;
    uint vi = (pos/4*16+dim/4*8+pos%4*2+dim/2%2)*2+dim%2;
    scratch[dst+ki] = key.x;
    scratch[dst+ki+512] = key.y;
    scratch[dst+stride*256+vi] = value.x;
    scratch[dst+stride*256+vi+512] = value.y;
}

kernel void mini_finish(device float *x, device const float *shared, device const float *routed,
                        device float *taps, constant uint2 &cfg, uint2 p [[thread_position_in_grid]]) {
    uint i = p.y*2048+p.x;
    x[i] += cfg.x ? shared[i]+routed[i] : shared[i];
    if (cfg.y<5) taps[(p.y*5+cfg.y)*2048+p.x] = x[i];
}

// Prepare an FP32 row-major view for the parallel CPU projection. Keep
// the same operand rounding as the Metal matrix tiles.
kernel void mini_gate_rows(device const uchar *w,device float4 *out,
                           uint i [[thread_position_in_grid]]) {
    out[i]=float4(unpack4(w,4,i/512,i%512*4,2048));
}

kernel void mini_attention_gate(device float2 *context,device const float2 *gate,
                                device const float *masses,uint i [[thread_position_in_grid]]) {
    float2 result=context[i]*(1.f/(1.f+exp(-gate[i])));
    context[i]=result/masses[i/64];
}
