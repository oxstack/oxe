#include <initializer_list>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "metal_scratch.h"
#include "ggml.h"
#include <cstring>

extern "C" bool fg_metal_qsa(ggml_tensor *dst) {
    @autoreleasepool {
        auto q=dst->src[0], k=dst->src[1], v=dst->src[2], mask=dst->src[3];
        if (q->ne[0]!=256 || q->ne[1]<128 || q->ne[1]>6144 || q->ne[2]!=16 ||
            q->type!=GGML_TYPE_F32 || q->nb[0]!=4 || dst->type!=GGML_TYPE_F32 ||
            dst->nb[0]!=4 || dst->nb[1]!=1024 || dst->nb[2]!=16384 ||
            k->ne[1]<1 || k->ne[1]>16384 || mask->type!=GGML_TYPE_I32 ||
            mask->nb[0]!=4 || mask->ne[0]<2 || mask->ne[0]>16385 || mask->ne[1]!=q->ne[1])
            return false;
        unsigned rows=q->ne[1], keys=k->ne[1], width=mask->ne[0];
        for (auto a : {k,v}) {
            if (a->ne[0]!=256 || a->ne[1]!=keys || a->ne[2]!=2 || a->type!=GGML_TYPE_Q8_0 ||
                a->nb[0]!=34) return false;
        }
        auto dev=MTLCreateSystemDefaultDevice();
        if (!dev.hasUnifiedMemory || dev.recommendedMaxWorkingSetSize<(24ull<<30)) return false;
        auto &pool = qwen_scratch();
        std::lock_guard guard(pool.lock);
        size_t off[5]={};
        id<MTLBuffer> buf[5]={};
        if (q->nb[1]==16384 && q->nb[2]==1024)
            buf[0]=pool.view(dev,q,rows*16384,off[0]);
        if (!buf[0]) {
            buf[0]=pool.get(dev,0,rows*16384);
            if (!buf[0]) return false;
            for (unsigned t=0;t<rows;++t)
                for (unsigned h=0;h<16;++h)
                    memcpy(static_cast<char *>(buf[0].contents)+(t*16+h)*1024,
                           static_cast<const char *>(q->data)+t*q->nb[1]+h*q->nb[2],1024);
        }
        unsigned shape[]={width,8,keys*8,0};
        if (k->nb[1]==544 && v->nb[1]==544 && k->nb[2]==272 && v->nb[2]==272) {
            buf[1]=pool.view(dev,k,keys*544,off[1]);
            buf[2]=pool.view(dev,v,keys*544,off[2]);
        }
        if (buf[1] && buf[2]) {
            shape[1]=16;
            shape[2]=8;
        } else {
            for (unsigned i=1;i<=2;++i) {
                auto a=dst->src[i];
                off[i]=0;
                buf[i]=pool.get(dev,i,keys*544);
                if (!buf[i]) return false;
                for (unsigned h=0;h<2;++h)
                    for (unsigned t=0;t<keys;++t)
                        memcpy(static_cast<char *>(buf[i].contents)+(h*keys+t)*272,
                               static_cast<const char *>(a->data)+t*a->nb[1]+h*a->nb[2],272);
            }
        }
        if (mask->nb[1]==width*4)
            buf[3]=pool.view(dev,mask,rows*width*4,off[3]);
        bool directMask=buf[3]!=nil;
        if (!directMask) buf[3]=pool.get(dev,3,rows*width*4);
        buf[4]=pool.view(dev,dst,rows*16384,off[4]);
        bool directOut=buf[4]!=nil;
        if (!directOut) buf[4]=pool.get(dev,4,rows*16384);
        if (!buf[3] || !buf[4]) return false;
        for (unsigned t=0;t<rows;++t) {
            auto m=reinterpret_cast<const uint32_t *>(static_cast<const char *>(mask->data)+t*mask->nb[1]);
            if (!*m || *m>=width || *m>keys) return false;
            for (unsigned i=1;i<=*m;++i) if (m[i]>=keys) return false;
            if (!directMask) memcpy(static_cast<unsigned *>(buf[3].contents)+t*width,m,(*m+1)*4);
        }
        // The scratch lock also serializes first use and retries after a
        // transient compilation failure. Never submit on a different device.
        static id<MTLComputePipelineState> pipeline=nil;
        if (!pipeline) {
            const char *src =
#include "qsa_source.h"
            ;
            auto opt=[MTLCompileOptions new];
            opt.mathMode=MTLMathModeSafe;
            auto lib=[dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:opt error:nil];
            auto fn=[lib newFunctionWithName:@"qsa"];
            if (!fn) return false;
            pipeline=[dev newComputePipelineStateWithFunction:fn error:nil];
        }
        if (pipeline.device!=dev || pipeline.threadExecutionWidth!=32) return false;
        static id<MTLCommandQueue> queue=nil;
        if (!queue) queue=[dev newCommandQueue];
        if (!queue) return false;
        auto cmd=[queue commandBuffer];
        auto enc=[cmd computeCommandEncoder];
        if (!enc) return false;
        [enc setComputePipelineState:pipeline];
        for (unsigned i=0;i<5;++i) [enc setBuffer:buf[i] offset:off[i] atIndex:i];
        [enc setBytes:shape length:sizeof(shape) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(2,rows,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status!=MTLCommandBufferStatusCompleted) return false;
        if (!directOut) memcpy(dst->data,buf[4].contents,size_t(rows)*16384);
        if (getenv(PROFILE_ENV))
            fprintf(stderr,"QSA rows=%u keys=%u gpu_ms=%.3f\n",rows,keys,
                (cmd.GPUEndTime-cmd.GPUStartTime)*1000);
        return true;
    }
}
