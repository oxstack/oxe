kernel void winner(device const float *logits, device uint4 *output,
                        constant uint &width, uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float best[8], next[8];
    threadgroup uint ids[8], seconds[8], invalid[8];
    auto row=logits+size_t(t)*width;
    float a=-INFINITY, b=-INFINITY;
    uint i=~0u, j=~0u, bad=0;
    for (uint k=tid;k<width;k+=256) {
        float x=row[k];
        bad|=uint(!isfinite(x));
        if (x>a) { b=a; j=i; a=x; i=k; }
        else if (x>b) { b=x; j=k; }
    }
    for (uint pass=0;pass<2;++pass) {
        float peak=simd_max(a);
        uint first=simd_min(a==peak ? i : ~0u);
        float runner=simd_max(i==first ? b : a);
        uint second=simd_min((i==first ? b : a)==runner ? (i==first ? j : i) : ~0u);
        bad=simd_max(bad);
        if (pass) {
            if (!tid) {
                // Three uint4s per row. Re-read tied scores to preserve signed zero.
                if (bad || width < 2) {
                    output[3*t]=uint4(~0u);
                    output[3*t+1]=uint4(0,1,width,0);
                } else {
                    output[3*t]=uint4(first,second,as_type<uint>(row[first]),as_type<uint>(row[second]));
                    output[3*t+1]=uint4(as_type<uint>(row[first]-row[second]),0,width,0);
                }
                output[3*t+2]=uint4(0);
            }
            return;
        }
        if (tid%32==0) {
            uint g=tid/32;
            best[g]=peak; next[g]=runner; ids[g]=first; seconds[g]=second; invalid[g]=bad;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid>=32) return;
        a=tid<8 ? best[tid] : -INFINITY;
        b=tid<8 ? next[tid] : -INFINITY;
        i=tid<8 ? ids[tid] : ~0u;
        j=tid<8 ? seconds[tid] : ~0u;
        bad=tid<8 ? invalid[tid] : 0;
    }
}
