// Multiply integer codes, not dequantized weights. Every dot in a 16/32
// element subblock fits exactly in a float. Apply integer scales in int32
// before the single block conversion, retaining the CPU's rounding order.
template<uint Q>
inline void exact_tile(device const uchar *weights, device const char *acts,
                       device float *out, uint4 p, uint2 tile, uint lane) {
    constexpr uint W = Q == 8 ? 136 : Q == 4 ? 1152 : 1680;
    constexpr uint A = Q == 8 ? 136 : 1168;
    constexpr uint steps = Q == 6 ? 2 : 4;
    constexpr uint groups = Q == 8 ? 1 : Q == 4 ? 8 : 16;
    // Apple SIMD matrix lane owns two adjacent columns in one row.
    uint r = (lane/16)*4 + lane/2%4, c = (lane/8%2)*4 + lane%2*2;
    uint n = tile.x*32, m = tile.y*32;
    float2 acc[4][4] = {};
    for (uint b=0; b<p.y; ++b) {
        device const uchar *w = weights + ((n/(Q==8?4:8))*p.y+b)*W;
        device const char *a = acts + (m/4*p.y+b)*A;
        int2 sum[4][4] = {}, bias[4][4] = {};
        for (uint g=0; g<groups; ++g) {
            simdgroup_float8x8 dot[4][4];
            int2 total[4] = {};
            for (uint i=0; i<4; ++i)
                for (uint j=0; j<4; ++j)
                    dot[i][j] = make_filled_simdgroup_matrix<float,8,8>(0.f);
            for (uint t=0; t<steps; ++t) {
                uint k = g*steps+t;
                simdgroup_half8x8 l[4], h[4];
                for (uint i=0; i<4; ++i) {
                    device const uchar *z = w+i*p.y*W*(Q==8?2:1);
                    half2 v;
                    if (Q==8) {
                        v = half2(*(device const char2 *)(z+r/4*p.y*W+8+k*32+r%4*8+c));
                    } else if (Q==4) {
                        uchar2 lo = *(device const uchar2 *)(z+128+(k/8*4+k%4)*64+r*8+c);
                        v = half2((lo >> (g%2*4)) & 15);
                    } else {
                        uchar2 lo = *(device const uchar2 *)(z+144+(k/16*8+k%8)*64+r*8+c);
                        uchar2 hi = *(device const uchar2 *)(z+1168+(k/16*4+k%4)*64+r*8+c);
                        v = half2(((lo >> (k/8%2*4)) & 15) | (((hi >> (k/4%4*2)) & 3)<<4))-32.h;
                    }
                    l[i].thread_elements()[0]=v.x;
                    l[i].thread_elements()[1]=v.y;
                    device const char *x=a+min(i*2+c/4,(p.w-m)/4-1)*p.y*A+(Q==8?8:16)+k*32+c%4*8+r;
                    h[i].thread_elements()[0]=half(x[0]);
                    h[i].thread_elements()[1]=half(x[8]);
                    if (Q==4) total[i]+=int2(x[0],x[8]);
                }
                for (uint i=0; i<4; ++i)
                    for (uint j=0; j<4; ++j)
                        simdgroup_multiply_accumulate(dot[i][j],l[i],h[j],dot[i][j]);
            }
            if (Q==4) {
                for (uint j=0; j<4; ++j) {
                    total[j]+=simd_shuffle_xor(total[j],2);
                    total[j]+=simd_shuffle_xor(total[j],4);
                    total[j]+=simd_shuffle_xor(total[j],16);
                }
            }
            for (uint i=0; i<4; ++i) {
                device const uchar *z=w+i*p.y*W;
                int scale=1, mn=0;
                if (Q==4) {
                    device const uchar *s=z+32+g*12+r%4;
                    scale=r<4?s[0]&63:(s[8]&15)|((s[0]>>6)<<4);
                    mn=r<4?s[4]&63:(s[8]>>4)|((s[4]>>6)<<4);
                } else if (Q==6) scale=char(z[16+g*8+r]);
                for (uint j=0; j<4; ++j) {
                    sum[i][j]+=scale*int2(dot[i][j].thread_elements()[0],dot[i][j].thread_elements()[1]);
                    if (Q==4) bias[i][j]+=mn*total[j];
                }
            }
        }
        for (uint i=0; i<4; ++i) {
            device const half *d=(device const half *)(w+(Q==8?2*i+r/4:i)*p.y*W);
            for (uint j=0; j<4; ++j) {
                device const char *x=a+min(j*2+c/4,(p.w-m)/4-1)*p.y*A;
                float2 dx=Q==8?float2(((device const half2 *)x)[c%4/2]):((device const float2 *)x)[c%4/2];
                if (Q==4) acc[i][j]-=float2(bias[i][j])*(float(d[8+r])*dx);
                if (Q==8) acc[i][j]=fma(float2(sum[i][j]),float(d[r%4])*dx,acc[i][j]);
                else acc[i][j]+=float2(sum[i][j])*(float(d[r])*dx);
            }
        }
    }
    for (uint i=0; i<4; ++i)
        for (uint j=0; j<4; ++j) {
            // Tail lanes read the last complete four-row group. Suppress
            // their stores after all collective operations have finished.
            if (m+j*8+c>=p.w) continue;
            uint idx=(m+j*8+c)*p.z+n+i*8+r;
            out[idx]=acc[i][j].x;
            out[idx+p.z]=acc[i][j].y;
        }
}
#define EXACT(name,q) \
kernel void name(device const uchar *w, device const char *a, device float *y, constant uint4 &p, \
                 uint2 tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { \
    exact_tile<q>(w,a,y,p,tile,lane); \
}
EXACT(exact4,4)
EXACT(exact6,6)
EXACT(exact8,8)
