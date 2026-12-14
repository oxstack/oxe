#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <unistd.h>

struct Panel {
    const void *weight, *act;
    float *out;
    size_t wbytes, abytes;
    uint32_t shape[4];
    const void *routes;
    size_t routeBytes;
};

struct Executor {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pipeline[9];

    explicit Executor(const char *source) {
        device = MTLCreateSystemDefaultDevice();
        if (!device.hasUnifiedMemory)
            return;
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.mathMode = MTLMathModeSafe;
        options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        NSError *error = nil;
        auto lib = [device newLibraryWithSource:[NSString stringWithUTF8String:source]
                                        options:options
                                          error:&error];
        NSArray *names = @[
            @"q4_decode", @"q4_dense", @"q4_lanes", @"q6_decode", @"q6_dense", @"q8_decode", @"q8_dense", @"matrix_panel", @"routed_panel"
        ];
        for (unsigned i = 0; i < 9; i++) {
            if (lib)
                pipeline[i] =
                    [device newComputePipelineStateWithFunction:[lib newFunctionWithName:names[i]]
                                                          error:&error];
            if (pipeline[i].threadExecutionWidth != 32) {
                if (error)
                    fprintf(stderr, "oxe Metal: %s\n", error.localizedDescription.UTF8String);
                return;
            }
        }
        queue = [device newCommandQueue];
    }
};

// Synchronous lifetime: no pointer or buffer referring to a model survives
// this call. Encode every independent projection before the single commit.
extern "C" int oxe_panels(const char *source, const Panel *ops, size_t count) {
    @autoreleasepool {
        static Executor gpu(source);
        if (!gpu.queue || count > 8)
            return 0;
        auto command = [gpu.queue commandBuffer];
        auto enc = [command computeCommandEncoder];
        if (!enc)
            return 0;

        id<MTLBuffer> results[8];
        const size_t mask = getpagesize() - 1;
        for (size_t i = 0; i < count; ++i) {
            const Panel &op = ops[i];
            uintptr_t addr = reinterpret_cast<uintptr_t>(op.weight);
            size_t offset = addr & mask;
            size_t bytes = (op.wbytes + offset + mask) & ~mask;
            auto weights = [gpu.device newBufferWithBytesNoCopy:reinterpret_cast<void *>(addr - offset)
                                                         length:bytes
                                                        options:MTLResourceStorageModeShared
                                                    deallocator:nil];
            auto acts = [gpu.device newBufferWithBytes:op.act
                                                length:op.abytes
                                               options:MTLResourceStorageModeShared];
            size_t len = sizeof(float) * op.shape[2] * op.shape[3];
            results[i] = [gpu.device newBufferWithLength:len options:MTLResourceStorageModeShared];
            if (!weights || !acts || !results[i]) {
                [enc endEncoding];
                return 0;
            }
            [enc setComputePipelineState:gpu.pipeline[op.routes ? 8 : op.shape[0] >= 7 ? 7 : op.shape[0]]];
            [enc setBuffer:weights offset:offset atIndex:0];
            [enc setBuffer:acts offset:0 atIndex:1];
            [enc setBuffer:results[i] offset:0 atIndex:2];
            if (op.shape[0] >= 7) {
                uint32_t args[] = {op.shape[0]-7, op.shape[1], op.shape[2], op.shape[3]};
                if (op.routes) {
                    auto tiles = [gpu.device newBufferWithBytes:op.routes length:op.routeBytes
                                                        options:MTLResourceStorageModeShared];
                    if (!tiles) {
                        [enc endEncoding];
                        return 0;
                    }
                    [enc setBuffer:tiles offset:0 atIndex:4];
                    args[3] = uint32_t(op.abytes / (sizeof(float) * args[1]));
                }
                [enc setBytes:args length:sizeof(args) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(args[2]/64, op.shape[3]/64, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                continue;
            }
            [enc setBytes:op.shape length:sizeof(op.shape) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(op.shape[2], (op.shape[3] + 3) / 4, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        [enc endEncoding];
        [command commit];
        [command waitUntilCompleted];
        if (command.status != MTLCommandBufferStatusCompleted)
            return 0;
        for (size_t i = 0; i < count; ++i)
            memcpy(ops[i].out, results[i].contents, results[i].length);
        return 1;
    }
}
