#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mutex>

// Rust OnceLock publishes these immutable objects after both formats compile.
static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> u4, u8, activationSums;

extern "C" bool oxe_direct_init(const char *source) {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (@available(macOS 26.0, *)) {
        @autoreleasepool {
            device = MTLCreateSystemDefaultDevice();
            if (![device supportsFamily:MTLGPUFamilyApple10]) return false;
            queue = [device newCommandQueue];
            if (!queue) return false;
            for (unsigned bits = 4; bits <= 8; bits += 4) {
                auto opts = [MTLCompileOptions new];
                opts.languageVersion = MTLLanguageVersion4_0;
                opts.mathMode = MTLMathModeSafe;
                opts.preprocessorMacros = @{@"OXE_BITS": @(bits)};
                auto lib = [device newLibraryWithSource:@(source) options:opts error:nullptr];
                auto fn = [lib newFunctionWithName:@"nax_direct"];
                if (!fn) return false;
                auto pipeline = [device newComputePipelineStateWithFunction:fn error:nullptr];
                if (pipeline.threadExecutionWidth != 32 ||
                    pipeline.maxTotalThreadsPerThreadgroup < 128) return false;
                if (bits == 4) {
                    u4 = pipeline;
                    auto sumFn = [lib newFunctionWithName:@"nax_activation_sums"];
                    if (!sumFn) return false;
                    activationSums = [device newComputePipelineStateWithFunction:sumFn error:nullptr];
                    if (activationSums.threadExecutionWidth != 32 ||
                        activationSums.maxTotalThreadsPerThreadgroup < 128) return false;
                } else {
                    u8 = pipeline;
                }
            }
            return true;
        }
    }
#else
    (void)source;
#endif
    return false;
}

// Only called with validated dimensions and slices, after successful init.
extern "C" bool oxe_direct_run(bool four, unsigned m, unsigned n, unsigned k,
                               const float *a, const uint8_t *w, const float *s,
                               const float *b, float *y) {
    @autoreleasepool {
        const size_t mk = size_t(m)*k, nk = size_t(n)*k, mn = size_t(m)*n;
        const size_t lengths[] = {mk*2, nk/(four ? 2 : 1), nk/16, nk/16, mn*4, mk/16};
        // One bounded high-water mark for the process. Hold the lease
        // through completion and readback, including the startup probes.
        static std::mutex lock;
        static id<MTLBuffer> buffers[6];
        std::lock_guard<std::mutex> guard(lock);
        size_t budget = device.recommendedMaxWorkingSetSize / 8;
        for (unsigned i = 0; i < 6; ++i) {
            size_t bytes = lengths[i];
            if (bytes > device.maxBufferLength) return false;
            size_t needed = buffers[i].length > bytes ? buffers[i].length : bytes;
            if (needed > budget) return false;
            budget -= needed;
        }
        for (unsigned i = 0; i < 6; ++i) {
            if (buffers[i].length < lengths[i]) {
                buffers[i] = nil;
                auto mode = i == 5 ? MTLResourceStorageModePrivate : MTLResourceStorageModeShared;
                buffers[i] = [device newBufferWithLength:lengths[i] options:mode];
                if (!buffers[i]) return false;
            }
        }
        auto sums = buffers[5];
        auto x = static_cast<__fp16 *>(buffers[0].contents);
        for (size_t i = 0; i < mk; ++i) x[i] = a[i];
        memcpy(buffers[1].contents, w, lengths[1]);
        memcpy(buffers[2].contents, s, lengths[2]);
        memcpy(buffers[3].contents, b, lengths[3]);
        memset(buffers[4].contents, 0xff, lengths[4]); // NaN marks unwritten outputs
        auto cb = [queue commandBuffer];
        auto enc = [cb computeCommandEncoder];
        if (!enc) return false;
        [enc setComputePipelineState:activationSums];
        for (unsigned i = 0; i < 5; ++i) [enc setBuffer:buffers[i] offset:0 atIndex:i];
        unsigned shape[] = {m,n,k};
        [enc setBytes:shape length:sizeof(shape) atIndex:5];
        [enc setBuffer:sums offset:0 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((k+255)/256,m,1)
            threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [enc setComputePipelineState:four ? u4 : u8];
        [enc dispatchThreadgroups:MTLSizeMake(n/64,(m+31)/32,1)
            threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return false;
        memcpy(y, buffers[4].contents, lengths[4]);
        return true;
    }
}
