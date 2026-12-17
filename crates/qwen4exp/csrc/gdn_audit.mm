#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "metal_scratch.h"
#include "ggml.h"
#include <algorithm>
#include <cmath>
#include <cstring>

// Run the two WY stages together on real post-convolution inputs. The caller snapshots the input bank.
extern "C" bool fg_metal_wy(const ggml_tensor *dst, const float *initial, float *state, int layer, bool publish) {
    @autoreleasepool {
        auto dev = MTLCreateSystemDefaultDevice();
        if (!dev.hasUnifiedMemory || dev.recommendedMaxWorkingSetSize < (16ull << 30))
            return false;
        auto options = [MTLCompileOptions new];
        options.mathMode = MTLMathModeSafe;
        options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        const char *source =
#include "gdn_source.h"
        ;
        static id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:source] options:options error:nil];
        auto pipeline = [&](NSString *name) {
            auto fn = [lib newFunctionWithName:name];
            return fn ? [dev newComputePipelineStateWithFunction:fn error:nil] : nil;
        };
        if (lib.device!=dev) return false;
        static id<MTLComputePipelineState> gram = pipeline(@"gdn_gram"), wy = pipeline(@"gdn_wy");
        if (gram.threadExecutionWidth != 32 || wy.threadExecutionWidth != 32) return false;
        const unsigned heads = 32, rows = dst->src[2]->ne[2], chunks = (rows+7)/8;
        if (!rows || rows > 16384) return false;
        auto &pool = qwen_scratch();
        std::lock_guard guard(pool.lock);
        unsigned slot_index=0;
        auto alloc = [&](size_t bytes) {
            return pool.get(dev,slot_index++,bytes*4);
        };
        id<MTLBuffer> buffers[] = {alloc(rows*2048), alloc(rows*2048), alloc(rows*4096),
                                    alloc(rows*64), alloc(32*128*128), alloc(rows*4096)};
        for (auto buf : buffers) if (!buf) return false;
        auto blocks = alloc(chunks*32*144);
        if (!blocks) return false;
        constexpr size_t state_bytes=32*128*128*sizeof(float);
        if (publish) {
            if (dst->type != GGML_TYPE_F32 || dst->nb[0] != sizeof(float) ||
                dst->ne[0] < int64_t(rows)*4096) return false;
            if (auto direct = pool.borrow(dev,state,state_bytes)) buffers[4]=direct;
            if (auto direct = pool.borrow(dev,dst->data,size_t(rows)*4096*4)) buffers[5]=direct;
        }
        memcpy(buffers[4].contents,initial,state_bytes);
        for (unsigned i=0; i<5; ++i) {
            auto src = dst->src[i];
            unsigned width = i<3 ? 128 : 1, n = i<2 ? 16 : 32;
            if (src->type != GGML_TYPE_F32 || src->ne[0]!=width || src->ne[1]!=n ||
                src->ne[2]!=rows || src->ne[3]!=1 || src->nb[0]!=4) return false;
            auto out = static_cast<float *>(buffers[std::min(i,3u)].contents);
            for (unsigned t=0; t<rows; ++t)
                for (unsigned h=0; h<n; ++h) {
                    auto ptr = static_cast<const char *>(src->data)+t*src->nb[2]+h*src->nb[1];
                    if (i<3) memcpy(out+(t*n+h)*128,ptr,128*4);
                    else {
                        float val;
                        memcpy(&val,ptr,4);
                        out[(t*n+h)*2+i-3] = i==3 ? expf(val) : val;
                    }
                }
        }
        static id<MTLCommandQueue> queue = [dev newCommandQueue];
        auto chunked = [queue commandBuffer];
        auto enc = [chunked computeCommandEncoder];
        if (!enc) return false;
        [enc setComputePipelineState:gram];
        [enc setBuffer:buffers[0] offset:0 atIndex:0];
        [enc setBuffer:buffers[1] offset:0 atIndex:1];
        [enc setBuffer:buffers[3] offset:0 atIndex:2];
        [enc setBuffer:blocks offset:0 atIndex:3];
        [enc setBytes:&rows length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(chunks,32,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        [enc setComputePipelineState:wy];
        for (unsigned i=0; i<6; ++i) [enc setBuffer:buffers[i] offset:0 atIndex:i];
        [enc setBytes:&rows length:4 atIndex:6];
        [enc setBuffer:blocks offset:0 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(16,32,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        [enc endEncoding];
        [chunked commit];
        [chunked waitUntilCompleted];
        if (chunked.status != MTLCommandBufferStatusCompleted) {
            // The CPU retry must start from the original recurrent bank.
            if (state == buffers[4].contents) memcpy(state,initial,state_bytes);
            return false;
        }
        if (publish) {
            if (dst->data != buffers[5].contents)
                memcpy(dst->data,buffers[5].contents,size_t(rows)*4096*4);
            if (state != buffers[4].contents) memcpy(state,buffers[4].contents,state_bytes);
            return true;
        }
        auto error = [&](unsigned index, const float *ref, unsigned count, unsigned width) {
            auto gpu = static_cast<const float *>(buffers[index].contents);
            float worst = 0;
            for (unsigned t=0; t<count; ++t)
                for (unsigned i=0; i<heads*width; ++i) {
                    unsigned j = t*32*width+i;
                    float d = fabsf(gpu[j]-ref[j]);
                    if (!std::isfinite(d)) return INFINITY;
                    worst = std::max(worst,d);
                }
            return worst;
        };
        fprintf(stderr,"WY audit layer=%d rows=%u heads=%u state_max_abs=%.9g output_max_abs=%.9g gpu_ms=%.3f\n",
                layer,rows,heads,error(4,state,1,128*128),
                error(5,static_cast<const float *>(dst->data),rows,128),
                (chunked.GPUEndTime-chunked.GPUStartTime)*1000);
        return true;
    }
}
