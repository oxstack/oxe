// Input-major FQ6 head. Each lane owns four consecutive output channels.
// A8 records are block-major, matching the native CPU projection.
struct A8Block { char4 q[32]; float scale; int sum; };
inline uint4 fq6(device const uint *tile, uint r) {
    uint prev=tile[(r+15)&15], cur=tile[r];
    uint4 x=uint4((prev<<8)|(cur>>24),(prev<<16)|(cur>>16),(prev<<24)|(cur>>8),cur);
    uint4 a=x*uint4(0xA4B0A0D3u,0x56A38BFBu,0x67BC822Du,0xED744423u);
    uint4 b=x*uint4(0xCA260199u,0xE0A3BAE7u,0x30541CA5u,0x6764AA37u);
    uint mask=0x0f0f0f0fu;
    uint lo=tile[16+r*2], hi=tile[17+r*2];
    return ((a&mask)+((a>>4)&mask)+(b&mask)+((b>>4)&mask))*3u
         + (uint4(lo,lo>>4,hi,hi>>4)&mask)*4u;
}

kernel void fitq_head(device const uint *w, device const A8Block *acts,
                      device const float4 *scales, device const uchar *signs,
                      device float4 *out, constant uint4 &dims,
                      uint2 pos [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
    uint n=dims.x, blocks=dims.y, rows=dims.z;
    uint col=128*pos.x+4*lane;
    float4 z=0;
    for (uint b=0;b<blocks;++b) {
        device const A8Block &act=acts[b*rows+pos.y];
        int4 acc=0;
        for (uint j=0;j<8;++j) {
            device const uint *tile=w+((b*8+j)*(n/16)+col/16)*48;
            for (uint c=0;c<4;++c) {
                uint4 packed=fq6(tile,col%16+c);
                int4 sum=0;
                for (uint i=0;i<4;++i)
                    sum+=int4(act.q[j*4+i])*int4(as_type<uchar4>(packed[i]));
                acc[c]+=sum.x+sum.y+sum.z+sum.w;
            }
        }
        z+=float4(acc-120*act.sum)*act.scale;
    }
    z*=scales[col/4]*as_type<float>(dims.w);
    z=float4(z.x+z.y,z.x-z.y,z.z+z.w,z.z-z.w);
    z=float4(z.xy+z.zw,z.xy-z.zw);
    for (ushort step=1;step<32;step*=2) {
        float4 peer=simd_shuffle_xor(z,step);
        z=(lane&step) ? peer-z : z+peer;
    }
    z*=0.08838834764831845f;
    uint bits=signs[col/8]>>(col%8);
    out[(pos.y*n+col)/4]=select(z,-z,(bits&uint4(1,2,4,8))!=0);
}
