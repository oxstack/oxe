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
    id<MTLComputePipelineState> pipeline[12];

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
            @"q4_decode", @"q4_dense", @"q4_lanes", @"q6_decode", @"q6_dense", @"q8_decode", @"q8_dense", @"matrix_panel", @"routed_panel", @"exact4", @"exact6", @"exact8"
        ];
        for (unsigned i = 0; i < 12; i++) {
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
            // Page-align the mapping, preserving the packed row offset.
            // The caller holds inputs read-only until command completion.
            uintptr_t input = reinterpret_cast<uintptr_t>(op.act);
            size_t delta = input & mask;
            id<MTLBuffer> acts = nil;
            if (op.abytes >= (1u << 20) && delta % 8 == 0) {
                acts = [gpu.device newBufferWithBytesNoCopy:reinterpret_cast<void *>(input - delta)
                                                     length:(op.abytes + delta + mask) & ~mask
                                                    options:MTLResourceStorageModeShared
                                                deallocator:nil];
            }
            if (!acts) {
                delta = 0;
                acts = [gpu.device newBufferWithBytes:op.act length:op.abytes
                                               options:MTLResourceStorageModeShared];
            }
            size_t len = sizeof(float) * op.shape[2] * op.shape[3];
            results[i] = [gpu.device newBufferWithLength:len options:MTLResourceStorageModeShared];
            if (!weights || !acts || !results[i]) {
                [enc endEncoding];
                return 0;
            }
            unsigned kind = op.shape[0];
            bool tiled = (kind == 1 || kind == 4 || kind == 6) &&
                         op.shape[2] % 32 == 0 && op.shape[3] >= 32 && op.shape[3] % 4 == 0 &&
                         (uintptr_t(op.act) % 8 == 0);
            unsigned index = tiled ? (kind == 1 ? 9 : kind == 4 ? 10 : 11)
                                   : op.routes ? 8 : kind >= 7 ? 7 : kind;
            [enc setComputePipelineState:gpu.pipeline[index]];
            [enc setBuffer:weights offset:offset atIndex:0];
            [enc setBuffer:acts offset:delta atIndex:1];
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
            MTLSize grid = tiled ? MTLSizeMake(op.shape[2]/32, (op.shape[3]+31)/32, 1)
                                 : MTLSizeMake(op.shape[2], (op.shape[3] + 3)/4, 1);
            [enc dispatchThreadgroups:grid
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
