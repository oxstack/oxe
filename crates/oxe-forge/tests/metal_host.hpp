// Serial semantics for a single SIMD group. Host tests replace the cooperative
// lane stride with one and run lane zero. Each barrier then ends a full panel.
#include <bit>
#include <cassert>
#include <vector>
using uint = unsigned;
using uchar = unsigned char;
using ushort = unsigned short;
using ulong = unsigned long;
using half = _Float16;
using ulong2 = ulong;
#define kernel
#define device
#define threadgroup
#define threadgroup_barrier(flags)
namespace metal {
template<class T, class U> T as_type(U value) { return std::bit_cast<T>(value); }
using std::max;
struct simdgroup_half8x8 { half v[64]; };
struct simdgroup_float8x8 { float v[64]; };
template<class T,int R,int C>
simdgroup_float8x8 make_filled_simdgroup_matrix(T value) {
    assert(value == 0 && R == 8 && C == 8);
    return {};
}
void simdgroup_load(simdgroup_half8x8 &a,const half *p,uint pitch,
                    ulong2 offset=0,bool transpose=false) {
    assert(offset==0);
    for(uint i=0;i<64;++i) {
        uint r=i/8,c=i%8;
        a.v[i]=transpose?p[c*pitch+r]:p[r*pitch+c];
    }
}
void simdgroup_multiply_accumulate(simdgroup_float8x8 &out,simdgroup_half8x8 a,
                                   simdgroup_half8x8 b,simdgroup_float8x8 in) {
    out=in;
    for(uint i=0;i<64;++i)
        for(uint k=0;k<8;++k)
            out.v[i]+=float(a.v[i/8*8+k])*float(b.v[k*8+i%8]);
}
void simdgroup_store(simdgroup_float8x8 a,float *p,uint pitch) {
    for(uint i=0;i<64;++i) p[(i/8)*pitch+i%8]=a.v[i];
}
}

template<class F>
void check(F run,uint m,uint n,uint k,uint nr,uint block,uint bytes,bool bias,bool relu) {
    uint groups=(k+block-1)/block;
    std::vector<uchar> w(n*groups*bytes);
    std::vector<half> x(m*k);
    std::vector<float> y(m*n,-123456),b(n);
    for(uint i=0;i<m*k;++i) x[i]=int(i%17)-7;
    for(uint c=0;c<n;++c) {
        b[c]=float(c)-200;
        for(uint g=0;g<groups;++g) {
            uchar *p=&w[(c*groups+g)*bytes];
            // Every weight in this block is +/-1, alternating by column and group.
            bool neg=(c+g)%2;
            switch(bytes) {
            case 2: p[0]=128; p[1]=neg?191:63; break;
            case 34: p[1]=60; std::fill_n(p+2,32,neg?255:1); break;
            case 144:
                p[1]=60; p[3]=60;
                std::fill_n(p+4,8,1); std::fill_n(p+12,4,17);
                std::fill_n(p+16,128,neg?0:34);
                break;
            case 210:
                std::fill_n(p,128,17); std::fill_n(p+128,64,170);
                std::fill_n(p+192,16,neg?255:1); p[209]=60;
                break;
            }
        }
    }
    for(uint tile=0;tile*nr<n;++tile) run(x.data(),w.data(),y.data(),b.data(),tile,0);
    for(uint i=0;i<m*n;++i) {
        float expected=0;
        for(uint t=0;t<k;++t)
            expected+=float(x[i/n*k+t])*(((i%n+t/block)%2)?-1:1);
        if(bias) expected+=b[i%n];
        assert(y[i]==(relu?std::max(expected,0.f):expected));
    }
}
