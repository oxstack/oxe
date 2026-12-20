#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <unistd.h>

// Separate lazy library so existing Metal users pay no DSA compilation cost.
namespace {
const char source[] =
#include "nemo_dsa.inc"
;
using Buffer = id<MTLBuffer>;
enum Stage { Score, Histogram, Cutoff, Counts, Offsets, Scatter, Attention, Merge, End };
struct Backend {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pipeline[End];
    bool ready = false;

    Backend() {
        if (@available(macOS 15.0, *)) {
            device = MTLCreateSystemDefaultDevice();
            if (!device.hasUnifiedMemory || !(queue = [device newCommandQueue]))
                return;
            MTLCompileOptions *opts = [MTLCompileOptions new];
            opts.languageVersion = MTLLanguageVersion3_2;
            opts.mathMode = MTLMathModeSafe;
            opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
            NSError *error = nil;
            auto lib = [device newLibraryWithSource:@(source) options:opts error:&error];
            NSString *names[] = {@"score", @"histogram", @"cutoff", @"counts",
                                 @"offsets", @"scatter", @"attention", @"merge"};
            for (unsigned i = 0; i < End; ++i) {
                auto fn = [lib newFunctionWithName:names[i]];
                if (fn)
                    pipeline[i] = [device newComputePipelineStateWithFunction:fn error:&error];
                if (!pipeline[i] || pipeline[i].threadExecutionWidth != 32 ||
                    pipeline[i].maxTotalThreadsPerThreadgroup < 512) {
                    NSLog(@"Nano DSA unavailable at %@ (%@)", names[i], error);
                    return;
                }
            }
            ready = true;
        }
    }
    Buffer allocate(size_t size, const void *src = nullptr) {
        if (src)
            return [device newBufferWithBytes:src length:size options:MTLResourceStorageModeShared];
        return [device newBufferWithLength:size options:MTLResourceStorageModeShared];
    }
};

struct View { unsigned first, last, offset, stride; };
struct Params { unsigned n, m, format, blocks; View index, kv; };
struct Rows {
    Buffer middle, edges;
    bool bind(Backend &gpu, const unsigned char *data, unsigned n, unsigned stride, View &view) {
        unsigned page = getpagesize();
        unsigned start = (-uintptr_t(data)) % page;
        unsigned bytes = n * stride;
        if (start >= bytes || (bytes - start) / page == 0)
            return false;
        unsigned length = (bytes - start) / page * page;
        unsigned first = (start + stride - 1) / stride;
        unsigned last = (start + length) / stride;
        if (last < first || length > gpu.device.maxBufferLength)
            return false;
        view = {first, last, start, stride};
        middle = [gpu.device newBufferWithBytesNoCopy:const_cast<unsigned char *>(data + start)
                                                length:length options:MTLResourceStorageModeShared
                                           deallocator:nil];
        edges = gpu.allocate((first + n - last) * stride + 16);
        if (!middle || !edges)
            return false;
        auto dst = static_cast<unsigned char *>(edges.contents);
        memcpy(dst, data, first * stride);
        memcpy(dst + first * stride, data + last * stride, (n - last) * stride);
        return true;
    }
};
} // namespace

// Distinguish headless test machines from actual compilation failures.
extern "C" bool nemo_dsa_supported() {
    @autoreleasepool {
        if (@available(macOS 15.0, *))
            return [MTLCreateSystemDefaultDevice() hasUnifiedMemory];
        return false;
    }
}

// Rust validates every length against the Nano shape before entry. All
// borrowed storage remains alive until the final command has completed.
extern "C" bool nemo_dsa_run(unsigned n, unsigned m, unsigned format,
                             const unsigned char *index, const unsigned char *kv,
                             const float *iq, const float *proj, const float *q,
                             const float *lut, float *result, unsigned *selected,
                             double *times, const float *testScores) {
    @autoreleasepool {
        static Backend gpu;
        if (!gpu.ready || !m || m > 4 || n < 2048 + m - 1 || n > 524288 || format > 2)
            return false;
        unsigned indexBytes[] = {256, 196, 68}, rowBytes[] = {1024, 520, 272};
        Params p = {n, m, format, (n+1023)/1024, {}, {}};
        Rows idx, rows;
        if (!idx.bind(gpu, index, n, indexBytes[format], p.index) ||
            !rows.bind(gpu, kv, n, rowBytes[format], p.kv))
            return false;
        auto keys = gpu.allocate(n*m*4);
        auto bins = gpu.allocate(m*p.blocks*256*4);
        auto state = gpu.allocate(m*8);
        auto ids = gpu.allocate(m*2048*4);
        auto queries = gpu.allocate(m*4096*4, q);
        auto indexQ = gpu.allocate(m*512*4, iq);
        auto partials = gpu.allocate(m*16*64*260*4);
        auto out = gpu.allocate(m*4096*4);
        if (!keys || !bins || !state || !ids || !queries || !indexQ || !partials || !out)
            return false;

        // Profiling isolates stages in separate command buffers. Normal
        // execution and the fused benchmark have exactly one submission.
        for (unsigned step = 0; step < (times ? 3u : 1u); ++step) {
            auto cmd = [gpu.queue commandBuffer];
            auto enc = [cmd computeCommandEncoder];
            if (!enc) return false;
            auto bind = [&](unsigned slot, Buffer b) { [enc setBuffer:b offset:0 atIndex:slot]; };
            auto dispatch = [&](Stage stage, unsigned x, unsigned y, unsigned threads) {
                [enc setComputePipelineState:gpu.pipeline[stage]];
                [enc dispatchThreadgroups:MTLSizeMake(x,y,1)
                    threadsPerThreadgroup:MTLSizeMake(threads,1,1)];
            };
            [enc setBytes:&p length:sizeof(p) atIndex:0];
            bind(1, keys);
            if (!step) {
                bind(2, idx.middle);
                bind(3, idx.edges);
                bind(4, indexQ);
                [enc setBytes:proj length:m*16 atIndex:5];
                [enc setBytes:lut length:64 atIndex:6];
                if (testScores) {
                    memcpy(keys.contents, testScores, n*m*4);
                }
                unsigned injected = testScores != nullptr;
                [enc setBytes:&injected length:4 atIndex:7];
                dispatch(Score, (n+63)/64, 1, 64);
            }
            if (!times || step == 1) {
                bind(2, bins);
                bind(3, state);
                for (int shift = 24; shift >= 0; shift -= 8) {
                    [enc setBytes:&shift length:4 atIndex:4];
                    dispatch(Histogram, p.blocks, m, 256);
                    dispatch(Cutoff, m, 1, 256);
                }
                dispatch(Counts, p.blocks, m, 256);
                dispatch(Offsets, m, 1, 512);
                bind(4, ids);
                dispatch(Scatter, p.blocks, m, 256);
            }
            if (!times || step == 2) {
                bind(1, ids);
                bind(2, rows.middle);
                bind(3, rows.edges);
                bind(4, queries);
                bind(5, partials);
                [enc setBytes:lut length:64 atIndex:6];
                dispatch(Attention, 64, m, 512);
                bind(0, partials);
                bind(1, out);
                dispatch(Merge, 16*m, 1, 256);
            }
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted)
                return false;
            if (times) times[step] = (cmd.GPUEndTime - cmd.GPUStartTime)*1000;
        }
        memcpy(result, out.contents, m*4096*4);
        if (selected) memcpy(selected, ids.contents, m*2048*4);
        return true;
    }
}
