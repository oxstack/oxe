#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <unistd.h>
#include <memory>
#include "../../metal/src/archive.h"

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
        const char *mode=std::getenv("OXE_METAL_DENSE8");
        dense8=mode && !strcmp(mode,"on");
        OxeMetalArchive cache;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        if (@available(macOS 15.0, *))
            cache.open(device,[NSString stringWithUTF8String:source],options,
                       dense8 ? @"dense8" : @"base",@"fitq2-");
#endif
        auto pipeline=[&](NSString *name,NSUInteger threads) -> id<MTLComputePipelineState> {
            auto fn=[lib newFunctionWithName:name];
            auto state=fn ? cache.pipeline(fn) : nil;
            if (!state || state.threadExecutionWidth!=32 ||
                state.maxTotalThreadsPerThreadgroup<threads) {
                NSLog(@"FITQ Metal pipeline %@ unavailable or incompatible",name);
                return nil;
            }
            return state;
        };
        head=pipeline(@"fitq_head",128);
        dense=pipeline(@"fq35_dense1",32);
        quad=pipeline(@"fq35_dense4",128);
        panel=pipeline(@"fq35_matrix1",128);
        wide=pipeline(@"fq35_matrix2",128);
        if (dense8) {
            for(unsigned i=2;i<8;++i) {
                if(i==4) continue;
                narrow[i]=pipeline([NSString stringWithFormat:@"fq35_dense%u",i],32);
                if(!narrow[i]) return;
            }
        }
        top=pipeline(@"fitq_finish",256);
        if (head && top && dense && quad && panel && wide) {
            cache.finish();
            queue=[device newCommandQueue];
        }
    }
};
FitqQueue &fitqQueue(const char *source) {
    static FitqQueue gpu(source);
    return gpu;
}
// Bytes per output channel per 128-element activation block, in
// dimensions() order. Keep both FFI entry points on the same bounds.
constexpr unsigned stride[]={96,56,56,32,40,48,64};
struct Head {
    FitqQueue *gpu;
    id<MTLBuffer> w, a, scales, signs, y, partial, result;
    size_t offset, scaleOffset, signOffset;
    bool rotate;
    uint32_t n, blocks, unit, format;
};
}

extern "C" Head *oxe_fitq_create(const char *source, const uint32_t *dims, const void *weights,
                             size_t bytes, size_t offset, const void *scales, const void *signs) {
    @autoreleasepool {
        if (!source || !dims || !weights || !scales || !bytes ||
            uintptr_t(weights)%getpagesize() || offset>=bytes || offset%4)
            return nullptr;
        const size_t n=dims[0], blocks=dims[1];
        // Upper bounds also prove all scratch products fit size_t and shader indices.
        if (n<16 || n>262144 || n%16 || (signs && n%128) || !blocks || blocks>64 ||
            dims[2]>6 || n>(bytes-offset)/stride[dims[2]]/blocks) return nullptr;
        auto &gpu=fitqQueue(source);
        if (!gpu.queue || bytes>gpu.device.maxBufferLength) return nullptr;
        auto h=std::unique_ptr<Head>(new(std::nothrow) Head{});
        if (!h) return nullptr;
        h->gpu=&gpu; h->offset=offset; h->n=n; h->blocks=blocks; h->unit=dims[3]; h->format=dims[2];
        h->rotate=signs!=nullptr;
        // The final page can fall outside the mapped shard. Copy only
        // that tensor in this case, never borrow beyond the Rust slice.
        if (bytes%getpagesize())
            h->w=[gpu.device newBufferWithBytes:weights length:bytes options:MTLResourceStorageModeShared];
        else h->w=[gpu.device newBufferWithBytesNoCopy:const_cast<void *>(weights) length:bytes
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
        if (signs) memcpy(h->signs.contents,signs,n/8);
        return h.release();
    }
}
extern "C" void oxe_fitq_destroy(Head *h) { delete h; }

// The quad shader reuses the same activations across all output tiles.
// Move the byte-to-word conversion out of that loop. This panel fits in
// the 16-row scratch used by both the readout and resident shards.
static void expandQuad(void *dest,const void *src,unsigned blocks) {
    constexpr size_t words=4*128;
    static_assert((words+4)*sizeof(uint32_t)<=16*136);
    auto bytes=static_cast<const unsigned char *>(src);
    auto dst=static_cast<uint32_t *>(dest);
    for(unsigned row=0;row<4*blocks;row++) {
        auto q=reinterpret_cast<const int8_t *>(bytes+row*136);
        for(unsigned i=0;i<128;i++) dst[row*128+i]=uint32_t(q[i]);
        memcpy(dst+blocks*words+row,bytes+row*136+128,sizeof(float));
    }
}

extern "C" bool oxe_fitq_head(Head *h, const void *acts, uint32_t rows, bool greedy, void *dest, double *benchmark) {
    @autoreleasepool {
        if (!h || !acts || !dest || !rows || rows>16) return false;
        auto &gpu=*h->gpu;
        uint32_t dims[]={h->n,h->blocks,rows,h->unit,uint32_t(greedy),h->format,h->rotate};
        const bool dense35=!greedy && h->n%128==0 && h->format==1;
        if(dense35 && rows==4) expandQuad(h->a.contents,acts,h->blocks);
        else memcpy(h->a.contents,acts,136*h->blocks*rows);
        auto cmd=[gpu.queue commandBuffer];
        auto enc=[cmd computeCommandEncoder];
        if (!enc) return false;
        auto fast=rows==1 ? gpu.dense : rows==4 ? gpu.quad : rows==8 ? gpu.panel : gpu.wide;
        bool shared=dense35 && (rows==1 || rows==4 || rows>=8);
        // Compile-time row widths retain a single decode of each packed
        // weight. The greedy top-two reduction uses its own head path.
        const bool narrow=gpu.dense8 && dense35 && rows>=2 && rows<8 && rows!=4;
        if (narrow) {
            shared=true;
            fast=gpu.narrow[rows];
        }
        if (shared && !fast) { [enc endEncoding]; return false; }
        [enc setComputePipelineState:(shared ? fast : gpu.head)];
        [enc setBuffer:h->w offset:h->offset atIndex:0];
        [enc setBuffer:h->a offset:0 atIndex:1];
        [enc setBuffer:h->scales offset:h->scaleOffset atIndex:2];
        [enc setBuffer:h->signs offset:h->signOffset atIndex:3];
        [enc setBuffer:h->y offset:0 atIndex:4];
        [enc setBytes:dims length:sizeof(dims) atIndex:5];
        if (!shared) [enc setBuffer:h->partial offset:0 atIndex:6];
        // Match the isolated Q4_K/Q6_K linear probe's 18 dispatches.
        for (unsigned i=0;i<(benchmark ? 18u : 1u);++i)
            if (shared)
                [enc dispatchThreadgroups:MTLSizeMake(h->n/128,1,1)
                     threadsPerThreadgroup:MTLSizeMake((narrow || rows==1) ? 32 : 128,1,1)];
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

// A single immutable mapping and bounded scratch per shard. All three
// planes are offsets into the retained mapping, checked again at submit.
extern "C" Head *oxe_fitq_shard(const char *source,const void *base,size_t bytes) {
    @autoreleasepool {
        auto &gpu=fitqQueue(source);
        auto dev=gpu.device;
        if(!gpu.queue || !base || uintptr_t(base)%getpagesize() || !bytes ||
           bytes%getpagesize() || bytes>dev.maxBufferLength) return nullptr;
        auto h=std::unique_ptr<Head>(new(std::nothrow) Head{});
        if(!h) return nullptr;
        h->gpu=&gpu;
        h->w=[dev newBufferWithBytesNoCopy:const_cast<void *>(base) length:bytes
                      options:MTLResourceStorageModeShared deallocator:nil];
        h->signs=h->scales=h->w;
        h->a=[dev newBufferWithLength:136*64*16 options:MTLResourceStorageModeShared];
        h->y=[dev newBufferWithLength:4*8192*16 options:MTLResourceStorageModeShared];
        h->partial=[dev newBufferWithLength:20*16*16 options:MTLResourceStorageModeShared];
        if(!h->w || !h->a || !h->y || !h->partial ||
           dev.currentAllocatedSize>dev.recommendedMaxWorkingSetSize) return nullptr;
        return h.release();
    }
}
extern "C" size_t oxe_fitq_allocated(const char *source) {
    @autoreleasepool { return fitqQueue(source).device.currentAllocatedSize; }
}
extern "C" bool oxe_fitq_project(Head *h,const uint32_t *dims,const size_t *offsets,
                                  const void *acts,uint32_t rows,float *out) {
    if(!h || !dims || !offsets) return false;
    size_t n=dims[0], blocks=dims[1], fmt=dims[2], bytes=h->w.length;
    auto fits=[&](size_t offset,size_t len) {
        return offset%4==0 && offset<bytes && len<=bytes-offset;
    };
    if(!n || n>8192 || n%16 || !blocks || blocks>64 || fmt>6 ||
       !fits(offsets[0],n*blocks*stride[fmt]) || offsets[1]%16 || !fits(offsets[1],4*n) ||
       (offsets[2]!=SIZE_MAX && (n%128 || !fits(offsets[2],n/8)))) return false;
    h->n=n; h->blocks=blocks; h->unit=dims[3]; h->format=fmt;
    h->offset=offsets[0]; h->scaleOffset=offsets[1];
    h->rotate=offsets[2]!=SIZE_MAX;
    h->signOffset=h->rotate ? offsets[2] : 0;
    return oxe_fitq_head(h,acts,rows,false,out,nullptr);
}
