#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

struct ImageQueue {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> conv, gemm, tile, norm;
    explicit ImageQueue(const char *src) {
        device = MTLCreateSystemDefaultDevice();
        if (!device.hasUnifiedMemory)
            return;
        auto options = [MTLCompileOptions new];
        options.mathMode = MTLMathModeSafe;
        NSError *err = nil;
        auto lib = [device newLibraryWithSource:[NSString stringWithUTF8String:src]
                                        options:options
                                          error:&err];
        if (!lib) { NSLog(@"Image Metal: %@",err); return; }
        conv = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"vae"] error:&err];
        gemm = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"dit"] error:&err];
        tile = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"image_tile"] error:&err];
        norm = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"image_norm"] error:&err];
        if (conv && gemm.threadExecutionWidth == 32)
            queue = [device newCommandQueue];
    }
};

static ImageQueue &imageQueue(const char *source) {
    static ImageQueue gpu(source);
    return gpu;
}

extern "C" uintptr_t oxe_image_prepare(const char *source, const float *w, size_t bytes) {
    @autoreleasepool {
        auto &gpu = imageQueue(source);
        if (!gpu.queue) return 0;
        id<MTLBuffer> buffer = [gpu.device newBufferWithBytes:w length:bytes
                                                    options:MTLResourceStorageModeShared];
        return (uintptr_t)(__bridge_retained void *)buffer;
    }
}

extern "C" void oxe_image_release(uintptr_t handle) {
    id<MTLBuffer> buffer = (__bridge_transfer id<MTLBuffer>)(void *)handle;
    (void)buffer;
}

// Caller bounds the shape and total temporary bytes. No shared mutable
// buffers across requests, and publish only after successful completion.
extern "C" bool oxe_image_run(const char *source, const uint32_t *shape, const float *x, const float *w,
                              const float *bias, float *out, uintptr_t handle, size_t offset) {
    @autoreleasepool {
        auto &gpu = imageQueue(source);
        if (!gpu.queue)
            return false;
        size_t m = shape[0] * shape[1], k = shape[2], n = shape[3];
        auto copy = [&](const float *src, size_t count) {
            return [gpu.device newBufferWithBytes:src
                                           length:count * 4
                                          options:MTLResourceStorageModeShared];
        };
        auto a = copy(x, m * k);
        size_t count = (bias ? 9 : 1) * k * n;
        id<MTLBuffer> b = handle ? (__bridge id<MTLBuffer>)(void *)handle : copy(w, count);
        if (offset > b.length || count * 4 > b.length - offset) return false;
        auto c = [gpu.device newBufferWithLength:m * n * 4 options:MTLResourceStorageModeShared];
        if (!a || !b || !c)
            return false;
        auto cmd = [gpu.queue commandBuffer];
        auto enc = [cmd computeCommandEncoder];
        if (!enc)
            return false;
        [enc setComputePipelineState:bias ? gpu.conv : gpu.gemm];
        [enc setBuffer:a offset:0 atIndex:0];
        [enc setBuffer:b offset:offset atIndex:1];
        [enc setBuffer:c offset:0 atIndex:2];
        [enc setBytes:shape length:16 atIndex:3];
        if (bias) {
            [enc setBytes:bias length:n * 4 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((n + 31) / 32, (m + 3) / 4, 1)
                threadsPerThreadgroup:MTLSizeMake(8, 4, 1)];
        } else {
            [enc dispatchThreadgroups:MTLSizeMake(n / 8, m / 8, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted)
            return false;
        memcpy(out, c.contents, c.length);
        return true;
    }
}

struct ImageStage {
    uint32_t shape[4], taps;
    const float *weights, *bias;
};

// All intermediate tensors stay in a pair of private/shared buffers until
// the last dispatch completes. The caller bounds the entire batch footprint.
extern "C" bool oxe_image_batch(const char *source, const ImageStage *stages, size_t count,
                                const float *input, size_t capacity, float *output) {
    @autoreleasepool {
        auto &gpu=imageQueue(source);
        if (!gpu.queue || gpu.tile.threadExecutionWidth!=32 || gpu.norm.threadExecutionWidth!=32 ||
            gpu.tile.maxTotalThreadsPerThreadgroup<128 || gpu.norm.maxTotalThreadsPerThreadgroup<256)
            return false;
        auto a=[gpu.device newBufferWithLength:capacity options:MTLResourceStorageModeShared];
        auto b=[gpu.device newBufferWithLength:capacity options:MTLResourceStorageModeShared];
        auto cmd=[gpu.queue commandBuffer];
        auto enc=[cmd computeCommandEncoder];
        if (!a || !b || !enc) return false;
        const auto *first=stages->shape;
        memcpy(a.contents,input,size_t(first[0])*first[1]*first[2]*4);
        size_t length=0;
        for (size_t i=0;i<count;++i) {
            const auto &op=stages[i];
            const auto *d=op.shape;
            const size_t m=d[0]*d[1], k=d[2], n=op.taps ? d[3] : k;
            auto copy=[&](const float *src,size_t len) {
                return [gpu.device newBufferWithBytes:src length:len*4 options:MTLResourceStorageModeShared];
            };
            auto w=copy(op.weights,op.taps ? op.taps*k*n : k);
            auto bias=op.bias ? copy(op.bias,n) : w;
            if (!w || !bias) return false;
            [enc setComputePipelineState:op.taps ? gpu.tile : gpu.norm];
            [enc setBuffer:a offset:0 atIndex:0];
            [enc setBuffer:w offset:0 atIndex:1];
            [enc setBuffer:b offset:0 atIndex:2];
            [enc setBytes:d length:16 atIndex:3];
            [enc setBuffer:bias offset:0 atIndex:4];
            if (op.taps) {
                [enc setBytes:&op.taps length:4 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((n+63)/64,(m+31)/32,1)
                    threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            } else {
                [enc dispatchThreadgroups:MTLSizeMake(d[3],1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            }
            auto tmp=a; a=b; b=tmp;
            length=m*n*4;
        }
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status!=MTLCommandBufferStatusCompleted) return false;
        memcpy(output,a.contents,length);
        return true;
    }
}
