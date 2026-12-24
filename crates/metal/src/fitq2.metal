// Input-major FQ6 head. Each lane owns four consecutive output channels.
// A8 records are block-major, matching the native CPU projection.
struct A8Block { char4 q[32]; float scale; int sum; };
inline uint4 fq6(uint prev, uint cur, uint lo, uint hi) {
    uint4 x=uint4((prev<<8)|(cur>>24),(prev<<16)|(cur>>16),(prev<<24)|(cur>>8),cur);
    uint4 a=x*uint4(0xA4B0A0D3u,0x56A38BFBu,0x67BC822Du,0xED744423u);
    uint4 b=x*uint4(0xCA260199u,0xE0A3BAE7u,0x30541CA5u,0x6764AA37u);
    uint mask=0x0f0f0f0fu;
    return ((a&mask)+((a>>4)&mask)+(b&mask)+((b>>4)&mask))*3u
         + (uint4(lo,lo>>4,hi,hi>>4)&mask)*4u;
}

// Four six-bit transitions per channel. The 24-bit state wraps at
// the tile boundary. Each fine word contains four two-bit planes.
inline uint4 fq35(uint prev,uint cur,uint f) {
    uint4 x=uint4((prev<<6)|(cur>>18),(prev<<12)|(cur>>12),(prev<<18)|(cur>>6),cur);
    uint4 a=(x&0xffffffu)*uint4(0xA4B0A0D3u,0x56A38BFBu,0x67BC822Du,0xED744423u);
    return (a&0x0f0f0f0fu)+((a>>4)&0x0f0f0f0fu)
        + ((uint4(f,f>>2,f>>4,f>>6)&0x03030303u)<<2);
}

struct Pair { float a,b; uint i,j,bad; };
inline Pair empty_pair() { return Pair{-INFINITY,-INFINITY,~0u,~0u,0}; }
inline void insert_score(thread Pair &p,float x,uint i) {
    if (i==~0u) return;
    if (!isfinite(x)) { p.bad=1; return; }
    if (x>p.a || (x==p.a && i<p.i)) {
        p.b=p.a; p.j=p.i; p.a=x; p.i=i;
    } else if (x>p.b || (x==p.b && i<p.j)) {
        p.b=x; p.j=i;
    }
}
// Keep the original bits of the lowest-index tied score (including -0).
inline Pair reduce_pair(Pair p) {
    float a=simd_max(p.a);
    uint i=simd_min(p.a==a ? p.i : ~0u);
    uint bits=simd_or(p.i==i ? as_type<uint>(p.a) : 0u);
    float v=p.i==i ? p.b : p.a;
    uint id=p.i==i ? p.j : p.i;
    float b=simd_max(v);
    uint j=simd_min(v==b ? id : ~0u);
    uint second=simd_or(id==j ? as_type<uint>(v) : 0u);
    return Pair{as_type<float>(bits),as_type<float>(second),i,j,simd_max(p.bad)};
}

kernel void fitq_head(device const uint *w, device const A8Block *acts,
                      device const float4 *scales, device const uchar *signs,
                      device float4 *out, constant uint *dims, device Pair *partials,
                      uint tid [[thread_index_in_threadgroup]],
                      uint2 pos [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
    uint n=dims[0], blocks=dims[1], rows=dims[2];
    uint col=512*pos.x+4*tid;
    threadgroup char4 q[64*32];
    threadgroup Pair best[4];
    for (uint i=tid;i<blocks*32;i+=128)
        q[i]=acts[(i/32)*rows+pos.y].q[i%32];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    Pair p=empty_pair();
    if (col<n) {
        float4 z=0;
        for (uint b=0;b<blocks;++b) {
            device const A8Block &act=acts[b*rows+pos.y];
            // Accumulate across all eight tiles before reducing components.
            // Even the full block fits int32 (128 * 128 * 240).
            int4 acc=0,sums[4]={};
            for (uint j=0;j<8;++j) {
                if (dims[5]) {
                    uint index=dims[5]==2 ? (col/16)*(blocks*8)+b*8+j
                                         : (b*8+j)*(n/16)+col/16;
                    // Each four-channel lane owns exactly three state words.
                    // Only the preceding word is shared with a neighbour.
                    device const uint *tile=w+index*28;
                    uint r=col%16, start=(r/4)*3;
                    uint3 v=*((device const packed_uint3 *)(tile+start));
                    uint4 states=uint4(v.x>>8,((v.x&255)<<16)|(v.y>>16),
                                       ((v.y&65535)<<8)|(v.z>>24),v.z&0xffffffu);
                    uint4 fine=*((device const packed_uint4 *)(tile+12+r));
                    uint prev=tile[start ? start-1 : 11];
                    for (uint c=0;c<4;++c) {
                        uint4 packed=fq35(prev,states[c],fine[c]);
                        prev=states[c];
                        for(uint i=0;i<4;i++)
                            sums[c]+=int4(q[b*32+j*4+i])*int4(as_type<uchar4>(packed[i]));
                    }
                    continue;
                }
                device const uint *tile=w+((b*8+j)*(n/16)+col/16)*48;
                uint r=col%16;
                uint4 cur=*((device const packed_uint4 *)(tile+r));
                uint4 lo=*((device const packed_uint4 *)(tile+16+2*r));
                uint4 hi=*((device const packed_uint4 *)(tile+20+2*r));
                uint prev=tile[(r+15)&15];
                for (uint c=0;c<4;++c) {
                    uint4 v=c<2 ? lo : hi;
                    uint4 packed=fq6(prev,cur[c],v[2*(c%2)],v[2*(c%2)+1]);
                    prev=cur[c];
                    for(uint i=0;i<4;i++)
                        sums[c]+=int4(q[b*32+j*4+i])*int4(as_type<uchar4>(packed[i]));
                }
            }
            for(uint c=0;c<4;c++) acc[c]=sums[c].x+sums[c].y+sums[c].z+sums[c].w;
            z+=float4(acc-(dims[5] ? 21 : 120)*act.sum)*act.scale;
        }
        z*=scales[col/4]*as_type<float>(dims[3]);
        z=float4(z.x+z.y,z.x-z.y,z.z+z.w,z.z-z.w);
        z=float4(z.xy+z.zw,z.xy-z.zw);
        for (ushort step=1;step<32;step*=2) {
            float4 peer=simd_shuffle_xor(z,step);
            z=(lane&step) ? peer-z : z+peer;
        }
        z*=0.08838834764831845f;
        uint bits=signs[col/8]>>(col%8);
        z=select(z,-z,(bits&uint4(1,2,4,8))!=0);
        if (!dims[4]) out[(pos.y*n+col)/4]=z;
        else for (uint i=0;i<4;++i) insert_score(p,z[i],col+i);
    }
    if (!dims[4]) return;
    p=reduce_pair(p);
    if (!lane) best[tid/32]=p;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid>=32) return;
    p=empty_pair();
    if (tid<4) p=best[tid];
    p=reduce_pair(p);
    if (!tid) partials[pos.y*((n+511)/512)+pos.x]=p;
}

kernel void fitq_finish(device const Pair *partials,device uint4 *output,constant uint &n,
                        uint t [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    threadgroup Pair best[8];
    Pair p=empty_pair();
    uint count=(n+511)/512;
    for (uint k=tid;k<count;k+=256) {
        Pair v=partials[t*count+k];
        p.bad|=v.bad;
        insert_score(p,v.a,v.i);
        insert_score(p,v.b,v.j);
    }
    p=reduce_pair(p);
    if (!(tid%32)) best[tid/32]=p;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid>=32) return;
    p=empty_pair();
    if (tid<8) p=best[tid];
    p=reduce_pair(p);
    if (!tid) {
        output[3*t]=uint4(p.i,p.j,as_type<uint>(p.a),as_type<uint>(p.b));
        output[3*t+1]=uint4(as_type<uint>(p.a-p.b),p.bad,n,0);
        output[3*t+2]=uint4(0);
    }
}
