#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <unistd.h>

namespace {
struct FitqQueue {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> head, top;
    explicit FitqQueue(const char *source) {
        device=MTLCreateSystemDefaultDevice();
        if (!device.hasUnifiedMemory) return;
        auto options=[MTLCompileOptions new];
        options.mathMode=MTLMathModeSafe;
        NSError *error=nil;
        auto lib=[device newLibraryWithSource:[NSString stringWithUTF8String:source]
                                     options:options error:&error];
        if (!lib) { NSLog(@"FITQ Metal: %@",error); return; }
        head=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"fitq_head"] error:&error];
        top=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"winner"] error:&error];
        if (head.threadExecutionWidth==32 && top.threadExecutionWidth==32 &&
            top.maxTotalThreadsPerThreadgroup>=256) queue=[device newCommandQueue];
    }
};
}

// The mapping is borrowed until command completion. Never round a slice
// outwards into bytes that the caller may not own.
extern "C" bool oxe_fitq_head(const char *source, const uint32_t *dims, const void *weights,
                             size_t bytes, size_t offset, const void *acts, const void *scales,
                             const void *signs, bool greedy, void *dest) {
    @autoreleasepool {
        static FitqQueue gpu(source);
        if (!gpu.queue || uintptr_t(weights)%getpagesize() || bytes%getpagesize() ||
            bytes>gpu.device.maxBufferLength) return false;
        const size_t n=dims[0], blocks=dims[1], rows=dims[2];
        auto w=[gpu.device newBufferWithBytesNoCopy:const_cast<void *>(weights) length:bytes
                           options:MTLResourceStorageModeShared deallocator:nil];
        auto copy=[&](const void *ptr,size_t len) {
            return [gpu.device newBufferWithBytes:ptr length:len options:MTLResourceStorageModeShared];
        };
        auto a=copy(acts,136*blocks*rows), s=copy(scales,4*n), bits=copy(signs,n/8);
        auto y=[gpu.device newBufferWithLength:4*n*rows options:MTLResourceStorageModeShared];
        auto result=greedy ? [gpu.device newBufferWithLength:48*rows options:MTLResourceStorageModeShared] : y;
        if (!w || !a || !s || !bits || !y || !result) return false;
        auto cmd=[gpu.queue commandBuffer];
        auto enc=[cmd computeCommandEncoder];
        if (!enc) return false;
        [enc setComputePipelineState:gpu.head];
        [enc setBuffer:w offset:offset atIndex:0];
        [enc setBuffer:a offset:0 atIndex:1];
        [enc setBuffer:s offset:0 atIndex:2];
        [enc setBuffer:bits offset:0 atIndex:3];
        [enc setBuffer:y offset:0 atIndex:4];
        [enc setBytes:dims length:16 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(n/128,rows,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        if (greedy) {
            [enc setComputePipelineState:gpu.top];
            [enc setBuffer:y offset:0 atIndex:0];
            [enc setBuffer:result offset:0 atIndex:1];
            [enc setBytes:dims length:4 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(rows,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        }
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status!=MTLCommandBufferStatusCompleted) return false;
        memcpy(dest,result.contents,result.length);
        return true;
    }
}
