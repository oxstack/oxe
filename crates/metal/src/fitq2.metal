// Packed FITQ head. Each lane owns four consecutive output channels.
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

inline float4 fitq_finish4(float4 z, device const float4 *scales, device const uchar *signs,
                          constant uint *dims,uint col,uint lane) {
    z*=scales[col/4]*as_type<float>(dims[3]);
    if (!dims[6]) return z;
    z=float4(z.x+z.y,z.x-z.y,z.z+z.w,z.z-z.w);
    z=float4(z.xy+z.zw,z.xy-z.zw);
    for (ushort step=1;step<32;step*=2) {
        float4 peer=simd_shuffle_xor(z,step);
        z=(lane&step) ? peer-z : z+peer;
    }
    z*=0.08838834764831845f;
    uint bits=signs[col/8]>>(col%8);
    z=select(z,-z,(bits&uint4(1,2,4,8))!=0);
    return z;
}

// Each SIMD group decodes a different K block for all four rows.
// Exchange scaled partials, then let each group fold one row in exact
// CPU block order. Never reassociate the FP32 sum across blocks.
// The host sign-extends the four rows once. Each block holds 128 uint4s
// followed (after all blocks) by one float4 of original A8 scales per block.
kernel void fq35_dense4(device const uint *w, device const uint4 *expanded,
                        device const float4 *scales, device const uchar *signs,
                        device float4 *out, constant uint *dims,
                        uint2 pos [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    uint n=dims[0], blocks=dims[1], col=128*pos.x+4*lane;
    threadgroup float4 partial[4][4][32];
    float4 result=0;
    for (uint first=0;first<blocks;first+=4) {
        uint b=first+sg;
        if (b<blocks) {
            int4 sums[4]={};
            #pragma unroll 2
            for (uint j=0;j<8;++j) {
                device const uint *tile=w+((b*8+j)*(n/16)+col/16)*28;
                uint r=col%16, start=(r/4)*3;
                uint3 v=*((device const packed_uint3 *)(tile+start));
                uint4 states=uint4(v.x>>8,((v.x&255)<<16)|(v.y>>16),
                                   ((v.y&65535)<<8)|(v.z>>24),v.z&0xffffffu);
                uint4 fine=*((device const packed_uint4 *)(tile+12+r));
                uint prev=tile[start ? start-1 : 11];
                // Pack two centered columns into one modular uint MAD.
                // Each half sums eight products (8*128*21 <= 21504).
                // Bias the low sum before extraction to cancel its borrow
                // from the high half, then widen both before combining.
                uint4 packed[2][4];
                for (uint c=0;c<2;++c) {
                    uint4 x=fq35(prev,states[2*c],fine[2*c]);
                    uint4 y=fq35(states[2*c],states[2*c+1],fine[2*c+1]);
                    prev=states[2*c+1];
                    for(uint i=0;i<4;i++)
                        packed[c][i]=uint4(as_type<uchar4>(x[i]))+(uint4(as_type<uchar4>(y[i]))<<16)-0x150015u;
                }
                for(uint t=0;t<4;t++) {
                    for (uint c=0;c<2;++c) {
                        uint4 acc=0;
                        for (uint i=0;i<4;++i)
                            acc+=packed[c][i]*expanded[(b*4+t)*32+j*4+i];
                        uint2 z=acc.xy+acc.zw+32768u;
                        sums[t][2*c]+=int(z.x&65535u)+int(z.y&65535u)-65536;
                        sums[t][2*c+1]+=(int(z.x)>>16)+(int(z.y)>>16);
                    }
                }
            }
            for(uint t=0;t<4;t++)
                partial[sg][t][lane]=float4(sums[t])*as_type<float4>(expanded[blocks*128+b])[t];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint j=0;j<min(4u,blocks-first);j++)
            result+=partial[j][sg][lane];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    out[(sg*n+col)/4]=fitq_finish4(result,scales,signs,dims,col,lane);
}

// Each lane reuses one register load of sixteen activations for four
// output rows. One SIMD group owns the entire inverse FWHT-128.
template<uint Width>
kernel void fq35_dense(device const uint *w, device const A8Block *acts,
                       device const float4 *scales, device const uchar *signs,
                       device float4 *out, constant uint *dims,
                       uint2 pos [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    uint n=dims[0], blocks=dims[1], col=128*pos.x+4*lane;
    float4 result[Width]={};
    for (uint b=0;b<blocks;++b) {
        int4 sums[Width]={};
        for (uint j=0;j<8;++j) {
            device const uint *tile=w+((b*8+j)*(n/16)+col/16)*28;
            uint r=col%16, start=(r/4)*3;
            uint3 v=*((device const packed_uint3 *)(tile+start));
            uint4 states=uint4(v.x>>8,((v.x&255)<<16)|(v.y>>16),
                               ((v.y&65535)<<8)|(v.z>>24),v.z&0xffffffu);
            uint4 fine=*((device const packed_uint4 *)(tile+12+r));
            uint prev=tile[start ? start-1 : 11];
            uint4 packed[4];
            for (uint c=0;c<4;++c) {
                packed[c]=fq35(prev,states[c],fine[c]);
                prev=states[c];
            }
            for(uint t=0;t<Width;t++) {
                device const A8Block &act=acts[b*Width+t];
                uint4 a=*((device const packed_uint4 *)(act.q+4*j));
                for (uint c=0;c<4;++c) {
                    // Each component sums four products, bounded by
                    // 4 * 128 * 42 = 21504. Widen before the horizontal sum.
                    short4 acc=0;
                    for (uint i=0;i<4;++i)
                        acc+=short4(as_type<char4>(a[i]))*short4(as_type<uchar4>(packed[c][i]));
                    sums[t][c]+=int(acc.x)+acc.y+acc.z+acc.w;
                }
            }
        }
        for(uint t=0;t<Width;t++) {
            device const A8Block &act=acts[b*Width+t];
            result[t]+=float4(sums[t]-21*act.sum)*act.scale;
        }
    }
    for(uint t=0;t<Width;t++)
        out[(t*n+col)/4]=fitq_finish4(result[t],scales,signs,dims,col,lane);
}
#define FQ_ROWS(W) template [[host_name("fq35_dense" #W)]] kernel void fq35_dense<W>(device const uint *,device const A8Block *,device const float4 *,device const uchar *,device float4 *,constant uint *,uint2,uint);
FQ_ROWS(1)
FQ_ROWS(2)
FQ_ROWS(3)
FQ_ROWS(5)
FQ_ROWS(6)
FQ_ROWS(7)
#undef FQ_ROWS

// Pad an incomplete final panel with the last valid row. Stores below
// only expose the logical rows (including the 9-row tail of M=25).
// Four 8-channel fragments share an A8 panel. Integer inputs are exact
// in half and every partial dot is integral and below 128*128*42 < 2^24.
// Scale and inverse rotation stay in the original FP32 order.
template<uint Panels>
kernel void fq35_matrix(device const uint *w, device const A8Block *acts,
                        device const float4 *scales, device const uchar *signs,
                        device float4 *out, constant uint *dims,
                        uint2 pos [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    uint n=dims[0], blocks=dims[1], rows=dims[2];
    uint r=lane/16*4+lane/2%4, c=lane/8%2*4+lane%2*2;
    uint base=128*pos.x+32*sg;
    float2 result[Panels][4]={};
    for (uint b=0;b<blocks;++b) {
        simdgroup_float8x8 acc[Panels][4];
        for(uint p=0;p<Panels;p++)
            for(uint i=0;i<4;i++) acc[p][i]=make_filled_simdgroup_matrix<float,8,8>(0.f);
        #pragma unroll 4
        for(uint j=0;j<8;j++) {
            device const uint *tile=w+((b*8+j)*(n/16)+(base+lane)/16)*28;
            uint id=lane%16, start=id*24/32, shift=(id*24)%32;
            uint u=tile[start],v=tile[(start+1)%12];
            uint cur=shift==0 ? u>>8 : shift==8 ? u&0xffffffu :
                     ((u<<(shift-8))|(v>>(40-shift)))&0xffffffu;
            uint before=tile[start ? start-1 : 11];
            uint prev=shift==0 ? before : (before<<shift)|(u>>(32-shift));
            uint4 packed=fq35(prev,cur,tile[12+id]);
            for(uint h=0;h<2;++h) {
                simdgroup_half8x8 right[Panels];
                for(uint p=0;p<Panels;p++) {
                    uint t=b*rows+min(8*p+c,rows-1);
                    uint next=b*rows+min(8*p+c+1,rows-1);
                    uint idx=16*j+8*h+r;
                    right[p].thread_elements()[0]=half(((device const char *)acts[t].q)[idx]);
                    right[p].thread_elements()[1]=half(((device const char *)acts[next].q)[idx]);
                }
                for(uint i=0;i<4;++i) {
                    uint lo=simd_shuffle(packed[2*h],ushort(8*i+r));
                    uint hi=simd_shuffle(packed[2*h+1],ushort(8*i+r));
                    uchar4 pair=as_type<uchar4>((c<4 ? lo : hi)>>((c%4)*8));
                    simdgroup_half8x8 left;
                    left.thread_elements()[0]=half(pair.x);
                    left.thread_elements()[1]=half(pair.y);
                    for(uint p=0;p<Panels;p++)
                        simdgroup_multiply_accumulate(acc[p][i],left,right[p],acc[p][i]);
                }
            }
        }
        for(uint p=0;p<Panels;p++) {
            uint t=b*rows+min(8*p+c,rows-1);
            uint next=b*rows+min(8*p+c+1,rows-1);
            device const A8Block &a=acts[t], &d=acts[next];
            for(uint i=0;i<4;i++) {
                float2 dot=float2(acc[p][i].thread_elements()[0],acc[p][i].thread_elements()[1]);
                result[p][i]+=(dot-21.f*float2(a.sum,d.sum))*float2(a.scale,d.scale);
            }
        }
    }
    threadgroup float4 scratch[Panels*8*32];
    threadgroup float *z=(threadgroup float *)scratch;
    for(uint p=0;p<Panels;p++)
        for(uint i=0;i<4;i++) {
            uint idx=(8*p+c)*128+32*sg+8*i+r;
            z[idx]=result[p][i].x;
            z[idx+128]=result[p][i].y;
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint col=128*pos.x+4*lane;
    for(uint m=sg;m<rows;m+=4)
        out[(m*n+col)/4]=fitq_finish4(scratch[m*32+lane],scales,signs,dims,col,lane);
}
#define FQ_PANEL(P) template [[host_name("fq35_matrix" #P)]] kernel void fq35_matrix<P>(device const uint *,device const A8Block *,device const float4 *,device const uchar *,device float4 *,constant uint *,uint2,uint,uint);
FQ_PANEL(1)
FQ_PANEL(2)
#undef FQ_PANEL

// One channel spans four transitions. The ten-bit stream wraps at
// 640 bits. Extract each 32-bit history ending at its transition.
inline uint4 fitq_low(device const uint *tile,uint r,uint fmt) {
    uint4 x;
    if(fmt==4) {
        for(uint i=0;i<4;i++){
            uint end=40*r+10*(i+1), shift=end%32;
            uint hi=tile[(end/32+19)%20];
            x[i]=shift ? (hi<<shift)|(tile[end/32%20]>>(32-shift)) : hi;
        }
    } else {
        uint prev=tile[(r+15)%16], cur=tile[r];
        x=uint4((prev<<8)|(cur>>24),(prev<<16)|(cur>>16),(prev<<24)|(cur>>8),cur);
    }
    uint4 a=x*uint4(0xA4B0A0D3u,0x56A38BFBu,0x67BC822Du,0xED744423u);
    uint mask=0x0f0f0f0fu;
    uint4 q=(a&mask)+((a>>4)&mask);
    if(fmt==5) {
        uint f=tile[16+r/2]>>(4*(r%2));
        return q+((uint4(f,f>>1,f>>2,f>>3)&0x01010101u)<<3);
    }
    q+=(x*uint4(0xCA260199u,0xE0A3BAE7u,0x30541CA5u,0x6764AA37u))&mask;
    if(fmt==6) {
        uint f=tile[16+r];
        q+=(uint4(f,f>>2,f>>4,f>>6)&0x03030303u)<<2;
    }
    return q;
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
                uint fmt=dims[5];
                if (fmt>=3) {
                    uint stride=fmt==3 ? 16 : fmt==4 ? 20 : fmt==5 ? 24 : 32;
                    device const uint *tile=w+((b*8+j)*(n/16)+col/16)*stride;
                    for(uint c=0;c<4;c++) {
                        uint4 packed=fitq_low(tile,col%16+c,fmt);
                        for(uint i=0;i<4;i++)
                            sums[c]+=int4(q[b*32+j*4+i])*int4(as_type<uchar4>(packed[i]));
                    }
                    continue;
                }
                if (fmt) {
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
            uint fmt=dims[5];
            int twice=fmt==0 ? 240 : fmt<=2 ? 42 : fmt<=4 ? 45 : fmt==5 ? 38 : 57;
            z+=float4(2*acc-twice*act.sum)*(act.scale*0.5f);
        }
        z=fitq_finish4(z,scales,signs,dims,col,lane);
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
