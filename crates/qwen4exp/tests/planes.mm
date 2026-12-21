#include "../csrc/planes.inc"

// Model-free, opt-in diagnostic. Keep the packed reference and split
// representation out of the live server's resident memory budget.
static void check_planes(id<MTLDevice> dev,id<MTLLibrary> lib,id<MTLCommandQueue> queue) {
    using Buffer=id<MTLBuffer>;
    constexpr unsigned n=248320,k=2048;
    auto buffer=[&](size_t bytes) {
        auto b=[dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        assert(b);
        return b;
    };
    auto w=buffer(n*1680), x=buffer(k*4);
    auto raw=static_cast<unsigned char *>(w.contents);
    std::mt19937 random(17);
    for(unsigned i=0;i<w.length;i+=1680) {
        for(unsigned j=16;j<1680;j+=4) {
            uint32_t bits=random();
            memcpy(raw+i+j,&bits,4);
        }
        for(unsigned j=0;j<8;++j)
            reinterpret_cast<__fp16 *>(raw+i)[j]=(int(random()%17)-8)*0.0001f;
    }
    auto input=static_cast<float *>(x.contents);
    for(unsigned active:{0u,32u,k}) {
        for(unsigned i=0;i<k;++i) input[i]=i<active ? float(int(random()%127)-63)/64 : 0;
        assert(audit_planes(dev,lib,queue,w,0,x,n-1,nullptr));
    }
}
