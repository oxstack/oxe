#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <unistd.h>
#include <unordered_map>
#include <mutex>

static const char source[] =
#include "nemo.inc"
    ;

struct Backend {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pipeline[9];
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
        NSString *names[] = {@"nemo_up",      @"nemo_oxmx4z_decode_and_moe",
                             @"nemo_unpack",  @"nemo_dense_gemv",
                             @"nemo_lm_head", @"nemo_down",
                             @"nemo_combine", @"nemo_q8", @"nemo_gdp_wy_prefill"};
        for (unsigned i = 0; i < 9; ++i) {
            id<MTLFunction> fn = [lib newFunctionWithName:names[i]];
            if (fn)
                gpu.pipeline[i] = [gpu.device newComputePipelineStateWithFunction:fn error:&error];
            if (!gpu.pipeline[i] || gpu.pipeline[i].threadExecutionWidth != 32 ||
                gpu.pipeline[i].maxTotalThreadsPerThreadgroup < (i == 1 || i == 4 ? 1024u : 128u)) {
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

// Retain only page-complete allocations. The cache owns each registration
// and releases it before retiring or replacing the backing storage.
extern "C" uintptr_t nemo_metal_map(const void *p, size_t n) {
    @autoreleasepool {
        if (!n || uintptr_t(p) % getpagesize() || n % getpagesize())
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
    uintptr_t auxiliary;
};
struct Route {
    uint64_t data, index;
    float weight;
    uint32_t reserved;
};
static_assert(sizeof(Route) == 24);

struct Run {
    unsigned op, shape[4];
    const Image *images;
    const void *x;
    size_t nx;
    void *y;
    size_t ny;
    const void *aux;
    size_t na;
    unsigned *ids;
};

// Bound retained scratch to one slot. Concurrent submissions and sweeps
// own distinct workspaces until the join, including on early return.
static std::mutex poolLock;
static Buffer spare;
static Buffer acquire(size_t bytes) {
    {
        std::lock_guard<std::mutex> lock(poolLock);
        if (spare && spare.length >= bytes) {
            Buffer result = spare;
            spare = nil;
            return result;
        }
    }
    return [gpu.device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
}

struct Result {
    Buffer out, winners, scratch;
};

static Buffer registeredBuffer(uintptr_t handle, const void *p, size_t n) {
    Buffer mapped = (__bridge Buffer)(void *)handle;
    return mapped && mapped.contents == p && mapped.length >= n ? mapped : shared(p, n);
}

static bool encode(id<MTLCommandBuffer> cb, const Run &run, Result &result, size_t &staging) {
    if (@available(macOS 15.0, *)) {
        const auto &[op, shape, images, x, nx, y, ny, aux, na, ids] = run;
        const unsigned rows = shape[1], k = shape[2], m = shape[3];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc)
            return false;
        Buffer out = [gpu.device newBufferWithLength:ny options:MTLResourceStorageModeShared];
        // Both supported widths are multiples of 32 floats. Place hidden
        // activations after the router partials in the same allocation.
        size_t partialBytes = ny * k;
        size_t hiddenBytes = op == 0 ? 4 * rows * k * m : 0;
        Buffer scratch = op < 2 ? acquire(partialBytes + hiddenBytes) : nil;
        bool vectorDown = m >= 4;
        Buffer winners =
            ids ? [gpu.device newBufferWithLength:m * 4 options:MTLResourceStorageModeShared] : nil;
        // Activations are transient and bounded. Copy them even if the
        // allocator happens to return a page-aligned address.
        Buffer input = nx ? [gpu.device newBufferWithBytes:x length:nx options:MTLResourceStorageModeShared] : nil;
        Buffer extra = registeredBuffer(op == 3 ? images->auxiliary : 0, aux, na);
        Buffer weights = nil;
        // Retain indirect resources until completion. Repeated routes
        // in a verify batch share the same mapping.
        std::unordered_map<const void *, Buffer> buffers;

        auto address = [&](const void *p, size_t n, uintptr_t handle) -> uint64_t {
            auto &b = buffers[p];
            if (!b) {
                if (uintptr_t(p) % getpagesize() || n % getpagesize()) {
                    staging += n;
                    if (staging > 64 * 1024 * 1024)
                        return 0;
                }
                b = registeredBuffer(handle, p, n);
                if (b)
                    [enc useResource:b usage:MTLResourceUsageRead];
            }
            return b.gpuAddress;
        };
        if (op == 3) {
            weights = registeredBuffer(images->mapping, images->data, images->bytes);
        } else {
            weights = [gpu.device newBufferWithLength:sizeof(Route) * k * m
                                              options:MTLResourceStorageModeShared];
            auto *r = static_cast<Route *>(weights.contents);
            for (unsigned i = 0; r && i < k * m; ++i) {
                auto &a = images[i];
                vectorDown &= !a.rowMajor;
                r[i] = {address(a.data, a.bytes, a.mapping),
                        a.index ? address(a.index, 8192 * 16, a.auxiliary) : 0, a.weight, a.rowMajor};
                if (!r[i].data || (a.index && !r[i].index)) {
                    weights = nil;
                    break;
                }
            }
        }
        if ((op < 2 && !scratch) || !weights || !out || !extra || (nx && !input) || (ids && !winners)) {
            [enc endEncoding];
            return false;
        }
        bool q8 = op == 3 && k == 2;
        [enc setComputePipelineState:gpu.pipeline[q8 ? 7 : op]];
        [enc setBuffer:weights offset:0 atIndex:0];
        if (nx)
            [enc setBuffer:input offset:0 atIndex:1];
        [enc setBuffer:out offset:0 atIndex:2];
        [enc setBytes:shape length:16 atIndex:3];
        [enc setBuffer:extra offset:0 atIndex:4];
        if (op < 2) {
            [enc setBuffer:scratch offset:0 atIndex:5];
            MTLSize group = MTLSizeMake(128, 1, 1);
            if (op == 0) {
                [enc setBuffer:scratch offset:partialBytes atIndex:6];
                [enc dispatchThreads:MTLSizeMake(rows, m * k, 1) threadsPerThreadgroup:group];
                [enc setComputePipelineState:gpu.pipeline[5]];
                MTLSize down = MTLSizeMake(vectorDown ? shape[0] / 4 : shape[0], m * k, 1);
                [enc dispatchThreads:down
                    threadsPerThreadgroup:MTLSizeMake(vectorDown ? 32 : 128, 1, 1)];
            } else {
                [enc dispatchThreadgroups:MTLSizeMake(m * k, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
            }
            [enc setComputePipelineState:gpu.pipeline[6]];
            [enc dispatchThreads:MTLSizeMake(shape[0], m, 1) threadsPerThreadgroup:group];
        } else {
            unsigned width = rows * (k < 2 && m == 4 ? 2 : 8);
            if (q8)
                width = m == 4 ? rows / 4 : rows;
            MTLSize grid = op == 2 ? MTLSizeMake(32768, 1, 1) : MTLSizeMake(width, m == 4 ? 1 : m, 1);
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
        result = {out, winners, scratch};
        return true;
    }
    return false;
}

// Independent sweeps share a submission. No borrowed resource escapes the join.
extern "C" bool nemo_metal_run(const Run *runs, size_t count) {
    @autoreleasepool {
        if (!count || count > 28)
            return false;
        id<MTLCommandBuffer> cb = [gpu.queue commandBuffer];
        Result results[28];
        size_t staging = 0;
        for (size_t i = 0; i < count; ++i)
            if (!encode(cb, runs[i], results[i], staging))
                return false;
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted)
            return false;
        if (results[0].scratch) {
            std::lock_guard<std::mutex> lock(poolLock);
            if (spare.length < results[0].scratch.length)
                spare = results[0].scratch;
        }
        for (size_t i = 0; i < count; ++i) {
            const auto &run = runs[i];
            if (run.op == 3) {
                auto **dst = static_cast<float **>(run.y);
                auto *src = static_cast<const float *>(results[i].out.contents);
                for (unsigned t = 0; t < run.shape[3]; ++t)
                    memcpy(dst[t], src + t * run.shape[1], run.shape[1] * sizeof(float));
            } else {
                memcpy(run.y, results[i].out.contents, run.ny);
            }
            if (runs[i].ids)
                memcpy(runs[i].ids, results[i].winners.contents, runs[i].shape[3] * 4);
        }
        return true;
    }
}

// Stage mutable buffers privately so a failed submission can fall back
// without applying the recurrence twice to a partially updated state.
extern "C" bool nemo_metal_gdp(const float *mixed, const float *ab, float *state,
                               float *out, unsigned rows) {
    @autoreleasepool {
        if (!rows || rows > 4096 || gpu.pipeline[8].maxTotalThreadsPerThreadgroup < 512)
            return false;
        const size_t ns = 24 * 128 * 64 * sizeof(float), ny = rows * 24 * 64 * sizeof(float);
        auto copy = [](const float *p, size_t n) {
            return [gpu.device newBufferWithBytes:p length:n options:MTLResourceStorageModeShared];
        };
        size_t nx = rows * 16896 * sizeof(float);
        Buffer x = shared(mixed, nx);
        if (!x) x = copy(mixed, nx);
        Buffer gates = copy(ab, rows * 96 * sizeof(float)), s = copy(state, ns);
        Buffer y = [gpu.device newBufferWithLength:ny options:MTLResourceStorageModeShared];
        if (!x || !gates || !s || !y) return false;
        auto cmd = [gpu.queue commandBuffer];
        auto enc = [cmd computeCommandEncoder];
        if (!enc) return false;
        [enc setComputePipelineState:gpu.pipeline[8]];
        [enc setBuffer:x offset:0 atIndex:0];
        [enc setBuffer:gates offset:0 atIndex:1];
        [enc setBuffer:s offset:0 atIndex:2];
        [enc setBuffer:y offset:0 atIndex:3];
        [enc setBytes:&rows length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(24,1,1) threadsPerThreadgroup:MTLSizeMake(512,1,1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return false;
        memcpy(state, s.contents, ns);
        memcpy(out, y.contents, ny);
        return true;
    }
}
