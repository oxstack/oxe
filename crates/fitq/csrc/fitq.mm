#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <unistd.h>
#include <memory>

namespace {
struct FitqQueue {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> head, top, dense, quad, panel, wide;
    id<MTLComputePipelineState> narrow[8]={};
    bool dense8=false;
    explicit FitqQueue(const char *source) {
        device=MTLCreateSystemDefaultDevice();
        if (!device.hasUnifiedMemory) return;
        auto options=[MTLCompileOptions new];
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        if (@available(macOS 15.0, *)) options.mathMode=MTLMathModeSafe;
        else
#endif
        {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            options.fastMathEnabled=NO;
#pragma clang diagnostic pop
        }
        NSError *error=nil;
        auto lib=[device newLibraryWithSource:[NSString stringWithUTF8String:source]
                                     options:options error:&error];
        if (!lib) { NSLog(@"FITQ Metal: %@",error); return; }
        auto pipeline=[&](NSString *name,NSUInteger threads) -> id<MTLComputePipelineState> {
            auto fn=[lib newFunctionWithName:name];
            NSError *failure=nil;
            auto state=fn ? [device newComputePipelineStateWithFunction:fn error:&failure] : nil;
            if (!state || state.threadExecutionWidth!=32 ||
                state.maxTotalThreadsPerThreadgroup<threads) {
                NSLog(@"FITQ Metal pipeline %@ unavailable or incompatible: %@",name,failure);
                return nil;
            }
            return state;
        };
        head=pipeline(@"fitq_head",128);
        dense=pipeline(@"fq35_dense1",32);
        panel=pipeline(@"fq35_matrix1",128);
        wide=pipeline(@"fq35_matrix2",128);
        const char *mode=std::getenv("OXE_METAL_DENSE8");
        dense8=mode && !strcmp(mode,"on");
        quad=pipeline(dense8 ? @"fq35_quad" : @"fq35_dense4",32);
        if (dense8) {
            for(unsigned i=2;i<8;++i) {
                if(i==4) continue;
                narrow[i]=pipeline([NSString stringWithFormat:@"fq35_dense%u",i],32);
                if(!narrow[i]) return;
            }
        }
        top=pipeline(@"fitq_finish",256);
        if (head && top && dense && quad && panel && wide)
            queue=[device newCommandQueue];
    }
};
struct Head {
    FitqQueue *gpu;
    id<MTLBuffer> w, a, scales, signs, y, partial, result;
    size_t offset;
    uint32_t n, blocks, unit, format;
};
}

extern "C" Head *oxe_fitq_create(const char *source, const uint32_t *dims, const void *weights,
                             size_t bytes, size_t offset, const void *scales, const void *signs) {
    @autoreleasepool {
        if (!source || !dims || !weights || !scales || !signs || !bytes ||
            uintptr_t(weights)%getpagesize() || bytes%getpagesize() || offset>=bytes || offset%4)
            return nullptr;
        const size_t n=dims[0], blocks=dims[1];
        // Upper bounds also prove all scratch products fit size_t and shader indices.
        if (n<128 || n>262144 || n%128 || !blocks || blocks>64 ||
            dims[2]>2 || n>(bytes-offset)/(dims[2] ? 56 : 96)/blocks) return nullptr;
        static FitqQueue gpu(source);
        if (!gpu.queue || bytes>gpu.device.maxBufferLength) return nullptr;
        auto h=std::unique_ptr<Head>(new(std::nothrow) Head{});
        if (!h) return nullptr;
        h->gpu=&gpu; h->offset=offset; h->n=n; h->blocks=blocks; h->unit=dims[3]; h->format=dims[2];
        h->w=[gpu.device newBufferWithBytesNoCopy:const_cast<void *>(weights) length:bytes
                           options:MTLResourceStorageModeShared deallocator:nil];
        auto alloc=[&](size_t len) {
            return [gpu.device newBufferWithLength:len options:MTLResourceStorageModeShared];
        };
        h->scales=alloc(4*n); h->signs=alloc(n/8);
        h->a=alloc(136*blocks*16); h->y=alloc(4*n*16);
        h->partial=alloc(20*((n+511)/512)*16); h->result=alloc(48*16);
        if (!h->w || !h->a || !h->scales || !h->signs || !h->y || !h->partial || !h->result)
            return nullptr;
        memcpy(h->scales.contents,scales,4*n);
        memcpy(h->signs.contents,signs,n/8);
        return h.release();
    }
}
extern "C" void oxe_fitq_destroy(Head *h) { delete h; }

extern "C" bool oxe_fitq_head(Head *h, const void *acts, uint32_t rows, bool greedy, void *dest, double *benchmark) {
    @autoreleasepool {
        if (!h || !acts || !dest || !rows || rows>16) return false;
        auto &gpu=*h->gpu;
        uint32_t dims[]={h->n,h->blocks,rows,h->unit,uint32_t(greedy),h->format};
        memcpy(h->a.contents,acts,136*h->blocks*rows);
        auto cmd=[gpu.queue commandBuffer];
        auto enc=[cmd computeCommandEncoder];
        if (!enc) return false;
        auto fast=rows==1 ? gpu.dense : rows==4 ? gpu.quad : rows==8 ? gpu.panel : gpu.wide;
        bool shared=!greedy && h->format==1 && (rows==1 || rows==4 || rows==8 || rows==16);
        // Compile-time row widths retain a single decode of each packed
        // weight. The greedy top-two reduction uses its own head path.
        const bool narrow=gpu.dense8 && !greedy && h->format==1 && rows>=2 && rows<8 && rows!=4;
        if (narrow) {
            shared=true;
            fast=gpu.narrow[rows];
        }
        if (shared && !fast) { [enc endEncoding]; return false; }
        [enc setComputePipelineState:(shared ? fast : gpu.head)];
        [enc setBuffer:h->w offset:h->offset atIndex:0];
        [enc setBuffer:h->a offset:0 atIndex:1];
        [enc setBuffer:h->scales offset:0 atIndex:2];
        [enc setBuffer:h->signs offset:0 atIndex:3];
        [enc setBuffer:h->y offset:0 atIndex:4];
        [enc setBytes:dims length:sizeof(dims) atIndex:5];
        if (!shared) [enc setBuffer:h->partial offset:0 atIndex:6];
        // Match the isolated Q4_K/Q6_K linear probe's 18 dispatches.
        for (unsigned i=0;i<(benchmark ? 18u : 1u);++i)
            if (shared)
                [enc dispatchThreadgroups:MTLSizeMake(h->n/128,1,1)
                     threadsPerThreadgroup:MTLSizeMake((narrow || rows<=4) ? 32 : 128,1,1)];
            else [enc dispatchThreadgroups:MTLSizeMake((h->n+511)/512,rows,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        if (greedy) {
            [enc setComputePipelineState:gpu.top];
            [enc setBuffer:h->partial offset:0 atIndex:0];
            [enc setBuffer:h->result offset:0 atIndex:1];
            [enc setBytes:dims length:4 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(rows,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        }
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.error) NSLog(@"FITQ Metal: %@",cmd.error.localizedDescription);
        if (cmd.status!=MTLCommandBufferStatusCompleted) return false;
        if (benchmark) *benchmark=(cmd.GPUEndTime-cmd.GPUStartTime)/18.;
        memcpy(dest,greedy ? h->result.contents : h->y.contents,rows*(greedy ? 48 : 4*h->n));
        return true;
    }
}
