#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <initializer_list>
#include <unistd.h>

using Buffer = id<MTLBuffer>;

// One fixed-shape routed branch. Offsets come from the checked Rust loader.
// All staging and pipeline creation are outside the command timer.
extern "C" bool oxe_moe_probe(const char *source, void *mapping, size_t bytes, const size_t *offset,
                              uint32_t down, float scale, const float *input, float *output,
                              uint32_t rows, double *seconds) {
    @autoreleasepool {
        auto device = MTLCreateSystemDefaultDevice();
        size_t mask = getpagesize() - 1;
        if (!device.hasUnifiedMemory || device.recommendedMaxWorkingSetSize < (16ull << 30) ||
            !rows || rows > 4096 || !bytes || bytes > (16ull << 30) || (uintptr_t(mapping) & mask) ||
            (down != 4 && down != 6))
            return false;
        size_t length = (bytes + mask) & ~mask;
        if (length > device.maxBufferLength)
            return false;
        auto arena = [device newBufferWithBytesNoCopy:mapping length:length
                                             options:MTLResourceStorageModeShared deallocator:nil];
        auto queue = [device newCommandQueue];
        auto options = [MTLCompileOptions new];
        options.mathMode = MTLMathModeSafe;
        options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        NSError *error = nil;
        auto lib = [device newLibraryWithSource:[NSString stringWithUTF8String:source] options:options error:&error];
        NSArray *names = @[@"router", @"choose", @"buckets", @"bucket_rows",
                           @"grouped_swiglu", @"grouped_down", @"combine"];
        id<MTLComputePipelineState> ops[7];
        for (unsigned i = 0; i < 7; ++i) {
            auto fn = [lib newFunctionWithName:names[i]];
            if (!fn) return false;
            ops[i] = [device newComputePipelineStateWithFunction:fn error:&error];
            if (ops[i].threadExecutionWidth != 32 || ops[i].maxTotalThreadsPerThreadgroup < 128)
                return false;
        }
        unsigned tiles = (rows * 16 + 63) / 64 + 160;
        auto alloc = [&](size_t words) {
            return [device newBufferWithLength:words * 4 options:MTLResourceStorageModeShared];
        };
        auto x = alloc(rows * 2048), y = alloc(rows * 2048), prob = alloc(rows * 160);
        auto routes = alloc(rows * 16 * 3), counts = alloc(160), starts = alloc(161);
        auto experts = alloc(tiles), tokens = alloc(tiles * 64);
        auto hidden = alloc(tiles * 64 * 512), projected = alloc(tiles * 64 * 2048);
        if (!arena || !queue || !x || !y || !prob || !routes || !counts || !starts ||
            !experts || !tokens || !hidden || !projected)
            return false;
        memcpy(x.contents, input, x.length);
        memset(tokens.contents, 0xff, tokens.length);
        for (unsigned run = 0; run < 3; ++run) {
            memset(counts.contents, 0, counts.length);
            auto cmd = [queue commandBuffer];
            auto enc = [cmd computeCommandEncoder];
            if (!enc) return false;
            auto bind = [&](unsigned i, std::initializer_list<Buffer> buffers) {
                [enc setComputePipelineState:ops[i]];
                unsigned slot = 0;
                for (auto b : buffers) [enc setBuffer:b offset:0 atIndex:slot++];
            };
            auto send = [&](unsigned width, unsigned height = 1, unsigned threads = 32) {
                [enc dispatchThreadgroups:MTLSizeMake(width, height, 1)
                    threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
            };
            bind(0, {x, arena, prob});
            [enc setBufferOffset:offset[0] atIndex:1];
            send(160, rows);
            bind(1, {prob, arena, routes, counts});
            [enc setBufferOffset:offset[1] atIndex:1];
            [enc setBytes:&scale length:4 atIndex:4];
            send(rows);
            bind(2, {counts, starts, experts});
            send(1);
            bind(3, {routes, starts, tokens});
            send(rows, 1, 16);
            bind(4, {arena, arena, x, hidden, starts, experts, tokens});
            [enc setBufferOffset:offset[2] atIndex:0];
            [enc setBufferOffset:offset[3] atIndex:1];
            [enc setBytes:&rows length:4 atIndex:7];
            send(16, tiles, 128);
            bind(5, {arena, hidden, projected, starts, experts});
            [enc setBufferOffset:offset[4] atIndex:0];
            [enc setBytes:&down length:4 atIndex:5];
            send(32, tiles, 128);
            bind(6, {routes, projected, y});
            send(64, rows);
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) return false;
            seconds[run] = cmd.GPUEndTime - cmd.GPUStartTime;
        }
        memcpy(output, y.contents, y.length);
        return true;
    }
}
