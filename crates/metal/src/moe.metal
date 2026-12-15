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

kernel void grouped_swiglu(device const uchar *gate, device const uchar *up, device const float *x,
                           device float *y, device const uint *starts, device const uint *tiles,
                           device const uint *tokens, constant uint &rows,
                           uint2 tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (tile.y>=starts[160]) return;
    uint offset = tiles[tile.y]*512*8*144;
    threadgroup PanelScalar a[4096], b[4096];
    matrix_tile<true>(gate+offset,x,y,uint4(4,2048,512,rows),tile,tid,
                      tokens[tile.y*64+tid/2],a,b,up+offset);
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
