// MiniCPM5 routed branch. Every slot has a single owner, even for tied
// scores. Selection includes the bias, normalization uses raw probabilities.
struct Route { uint expert, rank; float weight; };
kernel void router(device const float *x, device const float *w, device float *logits,
                   uint2 p [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    float sum = 0;
    for (uint k=lane; k<2048; k+=32)
        sum = fma(x[p.y*2048+k],w[p.x*2048+k],sum);
    sum = simd_sum(sum);
    if (lane==0) logits[p.y*160+p.x] = 1.f/(1.f+exp(-sum));
}

kernel void choose(device const float *prob, device const float *bias, device Route *routes,
                   device atomic_uint *counts, constant float &scale,
                   uint t [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    prob += t*160;
    float scores[5];
    for (uint i=0; i<5; ++i) {
        float s = prob[i*32+lane]+bias[i*32+lane];
        scores[i] = isfinite(s) ? s : -FLT_MAX;
    }
    float total = 0;
    for (uint j=0; j<16; ++j) {
        float best = -INFINITY;
        uint id = lane;
        for (uint i=0; i<5; ++i)
            if (scores[i]>best) { best = scores[i]; id = i*32+lane; }
        uint winner = simd_min(best==simd_max(best) ? id : 160u);
        if (winner%32==lane) scores[winner/32] = -INFINITY;
        if (lane==0) {
            uint rank = atomic_fetch_add_explicit(counts+winner,1,memory_order_relaxed);
            routes[t*16+j] = Route{winner,rank,prob[winner]};
            total += prob[winner];
        }
    }
    if (lane==0)
        for (uint j=0; j<16; ++j)
            routes[t*16+j].weight = routes[t*16+j].weight/max(total,0.00006103515625f)*scale;
}

// Round each bucket to 64 rows. At most 160 extra tiles, independent
// of skew. Empty and unused tiles never touch the weight mapping.
kernel void buckets(device atomic_uint *counts, device uint *starts, device uint *tiles,
                    uint lane [[thread_index_in_simdgroup]]) {
    uint base = 0;
    for (uint e=lane; e<160; e+=32) {
        uint n = (atomic_load_explicit(counts+e,memory_order_relaxed)+63)/64;
        uint start = base+simd_prefix_exclusive_sum(n);
        starts[e] = start*64;
        for (uint j=0; j<n; ++j) tiles[start+j] = e;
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
                           device const uint *tokens, constant uint &rows, device float *other,
                           uint2 tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (tile.y>=starts[160]) return;
    uint offset = tiles[tile.y]*512*8*144;
    // Both panels share one dispatch. The down projection reuses
    // the up workspace once the elementwise activation is complete.
    threadgroup PanelScalar a[2048], b[2048];
    bool second = tile.x>=8;
    matrix_tile((second ? up : gate)+offset,x,second ? other : y,uint4(4,2048,512,rows),
                uint2(tile.x%8,tile.y),tid,tokens[tile.y*64+tid/2],a,b);
}

kernel void grouped_down(device const uchar *w, device const float *x, device float *y,
                         device const uint *starts, device const uint *tiles, constant uint &q,
                         uint2 tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (tile.y>=starts[160]) return;
    uint offset = tiles[tile.y]*2048*2*(q==4 ? 144 : 210);
    threadgroup PanelScalar a[2048], b[2048];
    matrix_tile(w+offset,x,y,uint4(q,512,2048,starts[160]*64),tile,tid,tile.y*64+tid/2,a,b);
}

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
                        constant uint4 &b, uint2 p [[thread_position_in_grid]]) {
    uint i = p.x%64, h = p.x/64;
    float2 cs = rope[p.y*64+i];
    uint j = p.y*4096+h*128+i;
    query[j] = half(q[j]*cs.x-q[j+64]*cs.y);
    query[j+64] = half(q[j+64]*cs.x+q[j]*cs.y);
    if (h>=2) return;
    j = p.y*256+h*128+i;
    uint dst = ((b.y*2+h)*b.z+p.y)*128+i;
    kv[dst] = half(k[j]*cs.x-k[j+64]*cs.y);
    kv[dst+64] = half(k[j+64]*cs.x+k[j]*cs.y);
    uint vt = 28*256*b.z+((b.y*2+h)*128+i)*b.x+p.y;
    kv[vt] = half(v[j]);
    kv[vt+64*b.x] = half(v[j+64]);
}

kernel void mini_finish(device float *x, device const float *shared, device const float *routed,
                        device float *taps, constant uint2 &cfg, uint2 p [[thread_position_in_grid]]) {
    uint i = p.y*2048+p.x;
    x[i] += cfg.x ? shared[i]+routed[i] : shared[i];
    if (cfg.y<5) taps[(p.y*5+cfg.y)*2048+p.x] = x[i];
}
