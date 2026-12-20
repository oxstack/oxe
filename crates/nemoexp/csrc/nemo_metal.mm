#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <unistd.h>
#include <unordered_map>

static const char source[] =
#include "nemo.inc"
    ;

struct Backend {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pipeline[5];
};
static Backend gpu;

// Called exactly once through Rust OnceLock. All dispatch state is call-local.
extern "C" bool nemo_metal_init(bool verbose) {
    @autoreleasepool {
        gpu.device = MTLCreateSystemDefaultDevice();
        if (@available(macOS 15.0, *)) {
            if (!gpu.device.hasUnifiedMemory ||
                gpu.device.argumentBuffersSupport != MTLArgumentBuffersTier2)
                return false;
        } else
            return false;
        gpu.queue = [gpu.device newCommandQueue];
        if (!gpu.queue)
            return false;
        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion3_2;
        {
            opts.mathMode = MTLMathModeSafe;
            opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        }
        NSError *error = nil;
        id<MTLLibrary> lib = [gpu.device newLibraryWithSource:@(source) options:opts error:&error];
        NSString *names[] = {@"nemo_mxfp4_moe_ffn", @"nemo_oxmx4z_decode_and_moe", @"nemo_unpack",
                             @"nemo_dense_gemv", @"nemo_lm_head"};
        for (unsigned i = 0; i < 5; ++i) {
            id<MTLFunction> fn = [lib newFunctionWithName:names[i]];
            if (fn)
                gpu.pipeline[i] = [gpu.device newComputePipelineStateWithFunction:fn error:&error];
            if (!gpu.pipeline[i] || gpu.pipeline[i].threadExecutionWidth != 32 ||
                gpu.pipeline[i].maxTotalThreadsPerThreadgroup < (i < 2 || i == 4 ? 1024u : 128u)) {
                if (verbose)
                    NSLog(@"Nano Metal unavailable at %@ (%@)", names[i], error);
                return false;
            }
        }
        return true;
    }
}

using Buffer = id<MTLBuffer>;
static Buffer shared(const void *ptr, size_t n) {
    const size_t page = getpagesize();
    if (!n || n > gpu.device.maxBufferLength)
        return nil;
    if (!(uintptr_t(ptr) % page) && !(n % page))
        return [gpu.device newBufferWithBytesNoCopy:const_cast<void *>(ptr)
                                             length:n
                                            options:MTLResourceStorageModeShared
                                        deallocator:nil];
    // Never round a borrowed slice out into a neighbouring allocation.
    if (n > 4 * 1024 * 1024)
        return nil;
    return [gpu.device newBufferWithBytes:ptr length:n options:MTLResourceStorageModeShared];
}

// Registration of a large no-copy buffer can dominate a decode. Only
// immutable, page-complete matrix allocations are retained between calls.
extern "C" uintptr_t nemo_metal_map(const void *p, size_t n) {
    @autoreleasepool {
        if (n < 4 * 1024 * 1024 || uintptr_t(p) % getpagesize() || n % getpagesize())
            return 0;
        return uintptr_t((__bridge_retained void *)shared(p, n));
    }
}
extern "C" void nemo_metal_unmap(uintptr_t handle) {
    @autoreleasepool {
        (void)(__bridge_transfer Buffer)(void *)handle;
    }
}
struct Image {
    const void *data;
    size_t bytes;
    const void *index;
    float weight;
    uintptr_t mapping;
    uint32_t rowMajor;
};
struct Route {
    uint64_t data, index;
    float weight;
    uint32_t reserved;
};
static_assert(sizeof(Route) == 24);

extern "C" bool nemo_metal_run(unsigned op, const unsigned *shape, const Image *images, const void *x,
                               size_t nx, void *y, size_t ny, const void *aux, size_t na,
                               unsigned *ids) {
    @autoreleasepool {
        if (@available(macOS 15.0, *)) {
            const unsigned rows = shape[1], k = shape[2], m = shape[3];
            id<MTLCommandBuffer> cb = [gpu.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (!enc)
                return false;
            Buffer out = [gpu.device newBufferWithLength:ny options:MTLResourceStorageModeShared];
            Buffer scratch = op < 2 ? [gpu.device newBufferWithLength:ny * (k + 1)
                                                              options:MTLResourceStorageModeShared]
                                    : nil;
            if (scratch)
                memset(scratch.contents, 0, ny);
            Buffer winners =
                ids ? [gpu.device newBufferWithLength:m * 4 options:MTLResourceStorageModeShared] : nil;
            Buffer input = nx ? shared(x, nx) : nil;
            Buffer extra = shared(aux, na);
            Buffer weights = nil;
            // Retain indirect resources until completion. Repeated routes
            // in a verify batch share the same mapping.
            std::unordered_map<const void *, Buffer> buffers;
            size_t staging = 0;
            auto address = [&](const void *p, size_t n) -> uint64_t {
                auto &b = buffers[p];
                if (!b) {
                    if (uintptr_t(p) % getpagesize() || n % getpagesize()) {
                        staging += n;
                        if (staging > 64 * 1024 * 1024)
                            return 0;
                    }
                    b = shared(p, n);
                    if (b)
                        [enc useResource:b usage:MTLResourceUsageRead];
                }
                return b.gpuAddress;
            };
            if (op == 3) {
                if (images->mapping) {
                    Buffer mapped = (__bridge Buffer)(void *)images->mapping;
                    if (mapped.contents == images->data && mapped.length >= images->bytes)
                        weights = mapped;
                }
                if (!weights)
                    weights = shared(images->data, images->bytes);
            } else {
                weights = [gpu.device newBufferWithLength:sizeof(Route) * k * m
                                                  options:MTLResourceStorageModeShared];
                auto *r = static_cast<Route *>(weights.contents);
                for (unsigned i = 0; r && i < k * m; ++i) {
                    auto &a = images[i];
                    r[i] = {address(a.data, a.bytes), a.index ? address(a.index, 8192 * 16) : 0,
                            a.weight, a.rowMajor};
                    if (!r[i].data || (a.index && !r[i].index)) {
                        weights = nil;
                        break;
                    }
                }
            }
            if ((op < 2 && !scratch) || !weights || !out || !extra || (nx && !input) ||
                (ids && !winners)) {
                [enc endEncoding];
                return false;
            }
            [enc setComputePipelineState:gpu.pipeline[op]];
            [enc setBuffer:weights offset:0 atIndex:0];
            if (nx)
                [enc setBuffer:input offset:0 atIndex:1];
            [enc setBuffer:out offset:0 atIndex:2];
            [enc setBytes:shape length:16 atIndex:3];
            [enc setBuffer:extra offset:0 atIndex:4];
            if (op < 2) {
                [enc setBuffer:scratch offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(m * k, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
            } else {
                MTLSize grid =
                    op == 2 ? MTLSizeMake(32768, 1, 1) : MTLSizeMake(rows * 8, m == 4 ? 1 : m, 1);
                [enc dispatchThreads:grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            if (ids) {
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [enc setComputePipelineState:gpu.pipeline[4]];
                [enc setBuffer:winners offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(m, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted)
                return false;
            memcpy(y, out.contents, ny);
            if (ids)
                memcpy(ids, winners.contents, m * 4);
            return true;
        }
        return false;
    }
}
