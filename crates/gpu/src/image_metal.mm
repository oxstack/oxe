#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <memory>
#include <array>
#include <string>

struct ImageQueue {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> conv, gemm, tile, norm, normStats, normApply, small, large, halo, branch, attention, mid,
        point, win, transform, inverse;
    id<MTLComputePipelineState> kgemm, kgemm64, kembed, knorm, kres, krope, kgate, kflash;
    explicit ImageQueue(const char *src) {
        device = MTLCreateSystemDefaultDevice();
        if (!device.hasUnifiedMemory)
            return;
        auto options = [MTLCompileOptions new];
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        if (@available(macOS 15.0, *)) {
            options.mathMode = MTLMathModeSafe;
        } else
#endif
        {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            options.fastMathEnabled = NO;
#pragma clang diagnostic pop
        }
        NSError *err = nil;
        auto lib = [device newLibraryWithSource:[NSString stringWithUTF8String:src]
                                        options:options
                                          error:&err];
        if (!lib) { NSLog(@"Image Metal: %@",err); return; }
        auto pipeline = [&](NSString *name) -> id<MTLComputePipelineState> {
            auto fn = [lib newFunctionWithName:name];
            return fn ? [device newComputePipelineStateWithFunction:fn error:nullptr] : nil;
        };
        mid = pipeline(@"mid_flash");
        point = pipeline(@"pointwise");
        transform = pipeline(@"win_input");
        inverse = pipeline(@"win_output");
        win = pipeline(@"win_product");
        kembed = pipeline(@"klein_embed");
        const char *tileMode = std::getenv("OXE_METAL_KLEIN64");
        bool use64 = tileMode && !strcmp(tileMode, "on");
#if defined(__arm64__)
        if (!tileMode)
            use64 = [NSProcessInfo processInfo].physicalMemory >= (36ULL << 30);
#endif
        if (use64) {
            kgemm64 = pipeline(@"klein_gemm64");
            if (kgemm64.threadExecutionWidth != 32 || kgemm64.maxTotalThreadsPerThreadgroup < 128) {
                NSLog(@"Klein 64x64 pipeline unavailable, retaining 32x32");
                kgemm64 = nil;
            }
        }
        kgemm = pipeline(@"klein_gemm");
        knorm = pipeline(@"klein_norm");
        kres = pipeline(@"klein_residual");
        krope = pipeline(@"klein_rope");
        kgate = pipeline(@"klein_gate");
        kflash = pipeline(@"klein_flash");
        conv = pipeline(@"vae");
        gemm = pipeline(@"dit");
        tile = pipeline(@"image_tile");
        norm = pipeline(@"image_norm");
        normStats = pipeline(@"image_norm_stats");
        normApply = pipeline(@"image_norm_apply");
        small = pipeline(@"image_small");
        large = pipeline(@"image_large");
        halo = pipeline(@"image_halo");
        attention = pipeline(@"image_attention");
        branch = pipeline(@"image_branch");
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
        if (cmd.error) NSLog(@"Metal: %@",cmd.error.localizedDescription);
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

namespace {
struct Dispatch {
    uint32_t shape[4];
    id<MTLBuffer> weights, bias;
    id<MTLComputePipelineState> op;
    MTLSize grid, threads;
    bool flagFirst;
    unsigned branch, option;
};
struct Batch {
    ImageQueue *gpu;
    id<MTLBuffer> input, scratch[2], bad, stats, skip, result, tiles, products;
    size_t count, inputCount, outputCount;
    bool halfStorage;
    Dispatch stages[128];
};
}

static ImageQueue &compactQueue(const char *source) {
    static ImageQueue gpu((std::string("#define IMG_HALF 1\n")+source).c_str());
    return gpu;
}

extern "C" Batch *oxe_image_plan(const char *source, const ImageStage *stages, size_t count,
                                 size_t capacity, bool halfStorage, bool replayable) {
    @autoreleasepool {
        if (!count || count>128 || !capacity || capacity>(512u<<20)) return nullptr;
        auto &gpu=halfStorage ? compactQueue(source) : imageQueue(source);
        if (!gpu.queue) return nullptr;
        auto plan=std::unique_ptr<Batch>(new(std::nothrow) Batch{});
        if (!plan) return nullptr;
        plan->gpu=&gpu;
        plan->count=count;
        plan->halfStorage=halfStorage;
        auto alloc=[&](size_t len) {
            return [gpu.device newBufferWithLength:len options:MTLResourceStorageModeShared];
        };
        size_t stride=halfStorage ? 2 : 4;
        if (stages->taps==5 && ((stages->shape[0]&1) || (stages->shape[1]&1))) return nullptr;
        size_t inH=stages->taps==5 ? stages->shape[0]/2 : stages->shape[0];
        size_t inW=stages->taps==5 ? stages->shape[1]/2 : stages->shape[1];
        plan->inputCount=inH*inW*stages->shape[2];
        if (plan->inputCount>capacity/stride) return nullptr;
        // One-shot calls can overwrite the input on the second stage.
        plan->input=alloc(replayable ? plan->inputCount*stride : capacity);
        plan->bad=alloc(4);
        plan->scratch[0]=alloc(capacity);
        if (count>1) plan->scratch[1]=replayable ? alloc(capacity) : plan->input;
        if (!plan->input || !plan->bad || !plan->scratch[0] || (count>1 && !plan->scratch[1]))
            return nullptr;
        for (size_t i=0;i<count;++i) {
            const auto &op=stages[i];
            auto &stage=plan->stages[i];
            memcpy(stage.shape,op.shape,16);
            const auto *d=op.shape;
            const size_t m=size_t(d[0])*d[1], k=d[2], n=op.taps && op.taps!=10 ? d[3] : k;
            if (m*k>capacity/stride || m*n>capacity/stride) return nullptr;
            auto copy=[&](const float *src,size_t len) {
                return [gpu.device newBufferWithBytes:src length:len*4 options:MTLResourceStorageModeShared];
            };
            if (op.taps == 13 || op.taps == 14) {
                if (!plan->tiles || !plan->products) {
                    plan->tiles = alloc(64u << 20);
                    plan->products = alloc(64u << 20);
                    if (!plan->tiles || !plan->products || !gpu.transform || !gpu.inverse)
                        return nullptr;
                }
                stage.option = op.taps == 14;
                stage.op = gpu.win;
                stage.threads = MTLSizeMake(k % 32 == 0 && n % 64 == 0 ? 128 : 32, 1, 1);
                if (stage.op.maxTotalThreadsPerThreadgroup < stage.threads.width) return nullptr;
                stage.flagFirst = true;
                stage.bias = copy(op.bias, n);
                stage.weights = alloc(16 * k * n * 2);
                if (!stage.weights || !stage.bias || stage.op.threadExecutionWidth != 32)
                    return nullptr;
                auto dst = static_cast<__fp16 *>(stage.weights.contents);
                // Transform the packed 3x3 weights once into G g G^T.
                const float G[4][3] = {{1, 0, 0}, {.5, .5, .5}, {.5, -.5, .5}, {0, 0, 1}};
                for (size_t j = 0; j < k; j++)
                    for (size_t c = 0; c < n; c++) {
                        auto weight = [&](size_t t) {
                            return op.weights[((c / 16 * 9 + t) * k + j) * 16 + c % 16];
                        };
                        for (size_t t = 0; t < 16; t++) {
                            float v = 0;
                            for (size_t q = 0; q < 9; q++)
                                v += G[t / 4][q / 3] * weight(q) * G[t % 4][q % 3];
                            dst[(t * k + j) * n + c] = v;
                        }
                    }
                plan->outputCount = m * n;
                continue;
            }
            auto pointWeights = [&]() -> id<MTLBuffer> {
                auto weights = alloc(k * n * sizeof(__fp16));
                if (weights) {
                    auto dst = static_cast<__fp16 *>(weights.contents);
                    for (size_t j = 0; j < k * n; ++j) dst[j] = op.weights[j];
                }
                return weights;
            };
            if (op.taps == 7 || op.taps == 8) {
                stage.weights = op.taps == 8 ? pointWeights() : plan->bad;
                stage.bias = op.taps == 8 ? copy(op.bias, n) : plan->bad;
                stage.op = op.taps == 8 ? gpu.point : gpu.mid;
                stage.grid = op.taps == 8 ? MTLSizeMake(n / 32, m / 32, 1) : MTLSizeMake(m / 8, 1, 1);
                stage.threads = MTLSizeMake(128, 1, 1);
                if (stage.op.maxTotalThreadsPerThreadgroup < 128) return nullptr;
                if (!stage.weights || !stage.bias || stage.op.threadExecutionWidth != 32)
                    return nullptr;
                plan->outputCount = m * n;
                continue;
            }
            if (op.taps==6) {
                stage.weights=stage.bias=plan->bad;
                stage.op=gpu.attention;
                if (stage.op.threadExecutionWidth!=32) return nullptr;
                stage.grid=MTLSizeMake(m,n/128,1);
                stage.threads=MTLSizeMake(32,1,1);
                plan->outputCount=m*n;
                continue;
            }
            if (op.taps>=2 && op.taps<=5) {
                stage.branch=op.taps;
                if (op.taps<=3 && !plan->skip) plan->skip=alloc(capacity);
                if (op.taps!=5 && !plan->skip) return nullptr;
                stage.bias=op.taps==3 ? copy(op.bias,n) : plan->bad;
                if (op.taps == 3 && plan->tiles && halfStorage && m % 32 == 0 && n % 32 == 0 &&
                    k % 16 == 0) {
                    stage.weights = pointWeights();
                    stage.op = gpu.point;
                    stage.grid = MTLSizeMake(n / 32, m / 32, 1);
                    stage.threads = MTLSizeMake(128, 1, 1);
                    if (stage.op.maxTotalThreadsPerThreadgroup < 128) return nullptr;
                    if (!stage.weights || !stage.bias || stage.op.threadExecutionWidth != 32)
                        return nullptr;
                    continue;
                }
                stage.weights=op.taps==3 ? copy(op.weights,k*n) : plan->bad;
                stage.op=gpu.branch;
                stage.grid=MTLSizeMake((m*n+255)/256,1,1);
                stage.threads=MTLSizeMake(256,1,1);
                if (!stage.weights || !stage.bias || stage.op.maxTotalThreadsPerThreadgroup<256)
                    return nullptr;
                plan->outputCount=m*n;
                continue;
            }
            stage.weights=copy(op.weights,op.taps==9 ? 9*k*((n+15)/16*16) : op.taps==1 ? k*n : k);
            stage.bias=op.bias ? copy(op.bias,n) : stage.weights;
            if (!stage.weights || !stage.bias) return nullptr;
            stage.threads=MTLSizeMake(128,1,1);
            stage.flagFirst=true;
            if (op.taps==9) {
                stage.op=gpu.halo;
                stage.grid=MTLSizeMake((d[1]+15)/16,(d[0]+7)/8,(n+15)/16);
            } else if (!op.taps || op.taps==10) {
                stage.option=op.taps==10;
                stage.op=gpu.norm;
                stage.flagFirst=false;
                stage.threads=MTLSizeMake(256,1,1);
                stage.grid=MTLSizeMake(d[3],1,1);
                if (halfStorage && d[3]==32 && (k==128 || k==256 || k==512) && m>=128*128) {
                    // A single serial encoder reuses 32 FP32 mean/inverse pairs.
                    if (!plan->stats) plan->stats=alloc(32*2*sizeof(float));
                    if (!plan->stats || gpu.normStats.threadExecutionWidth!=32 ||
                        gpu.normStats.maxTotalThreadsPerThreadgroup<256) return nullptr;
                    stage.op=gpu.normApply;
                    stage.grid=MTLSizeMake((m*k+1023)/1024,1,1);
                }
            } else if (k==16 && n==16 && m%16==0) {
                stage.op=gpu.small;
                stage.threads=MTLSizeMake(32,1,1);
                stage.grid=MTLSizeMake(m/16,1,1);
            } else if (k%32==0 && n%64==0 && m%64==0) {
                stage.op=gpu.large;
                stage.grid=MTLSizeMake(n/64,m/64,1);
            } else {
                stage.op=gpu.tile;
                stage.flagFirst=false;
                stage.grid=MTLSizeMake((n+63)/64,(m+31)/32,1);
            }
            if (stage.op.threadExecutionWidth!=32 ||
                stage.op.maxTotalThreadsPerThreadgroup<stage.threads.width) return nullptr;
            plan->outputCount=m*n;
        }
        return plan.release();
    }
}

extern "C" void oxe_image_free(Batch *plan) { delete plan; }

extern "C" bool oxe_image_batch(Batch *plan, const float *input) {
    @autoreleasepool {
        if (input) {
            if (plan->halfStorage) {
                auto dst=static_cast<__fp16 *>(plan->input.contents);
                for (size_t i=0;i<plan->inputCount;++i) dst[i]=input[i];
            } else memcpy(plan->input.contents,input,plan->inputCount*4);
        }
        auto bad=static_cast<uint32_t *>(plan->bad.contents);
        *bad=0;
        auto cmd=[plan->gpu->queue commandBuffer];
        auto enc=[cmd computeCommandEncoder];
        if (!enc) return false;
        auto a=plan->input;
        for (size_t i=0;i<plan->count;++i) {
            const auto &stage=plan->stages[i];
            bool save=stage.branch==2 || stage.branch==3;
            auto b=save ? plan->skip : plan->scratch[a==plan->scratch[0] ? 1 : 0];
            if (stage.op == plan->gpu->win) {
                const auto *d = stage.shape;
                auto threads = MTLSizeMake(32, 1, 1);
                for (unsigned start = 0; start < d[0] * d[1] / 4; start += 4096) {
                    [enc setComputePipelineState:plan->gpu->transform];
                    [enc setBuffer:a offset:0 atIndex:0];
                    [enc setBuffer:plan->tiles offset:0 atIndex:1];
                    [enc setBytes:d length:16 atIndex:2];
                    [enc setBytes:&start length:4 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(d[2] / 32, 4096, 1)
                        threadsPerThreadgroup:threads];
                    [enc setComputePipelineState:stage.op];
                    [enc setBuffer:plan->tiles offset:0 atIndex:0];
                    [enc setBuffer:stage.weights offset:0 atIndex:1];
                    [enc setBuffer:plan->products offset:0 atIndex:2];
                    [enc setBytes:d length:16 atIndex:3];
                    unsigned tile = stage.threads.width == 128 ? 64 : 32;
                    [enc dispatchThreadgroups:MTLSizeMake(d[3] / tile, 4096 / tile, 16)
                        threadsPerThreadgroup:stage.threads];
                    [enc setComputePipelineState:plan->gpu->inverse];
                    [enc setBuffer:plan->products offset:0 atIndex:0];
                    [enc setBytes:&start length:4 atIndex:1];
                    [enc setBuffer:b offset:0 atIndex:2];
                    [enc setBuffer:plan->bad offset:0 atIndex:4];
                    [enc setBuffer:stage.bias offset:0 atIndex:5];
                    [enc setBytes:&stage.option length:4 atIndex:6];
                    [enc setBuffer:plan->skip ?: plan->bad offset:0 atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(d[3] / 32, 4096, 1)
                        threadsPerThreadgroup:threads];
                }
                a = b;
                continue;
            }
            if (stage.op == plan->gpu->normApply) {
                [enc setComputePipelineState:plan->gpu->normStats];
                [enc setBuffer:a offset:0 atIndex:0];
                [enc setBuffer:plan->stats offset:0 atIndex:1];
                [enc setBytes:stage.shape length:16 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(stage.shape[3],1,1)
                    threadsPerThreadgroup:stage.threads];
                [enc setBuffer:plan->stats offset:0 atIndex:7];
            }
            [enc setComputePipelineState:stage.op];
            [enc setBuffer:a offset:0 atIndex:0];
            [enc setBuffer:stage.weights offset:0 atIndex:1];
            [enc setBuffer:b offset:0 atIndex:2];
            [enc setBytes:stage.shape length:16 atIndex:3];
            if (stage.op == plan->gpu->norm || stage.op == plan->gpu->normApply)
                [enc setBytes:&stage.option length:4 atIndex:6];
            if (stage.branch) {
                [enc setBytes:&stage.branch length:4 atIndex:6];
                [enc setBuffer:plan->skip ?: plan->bad offset:0 atIndex:7];
            }
            [enc setBuffer:stage.bias offset:0 atIndex:stage.flagFirst ? 5 : 4];
            [enc setBuffer:plan->bad offset:0 atIndex:stage.flagFirst ? 4 : 5];
            [enc dispatchThreadgroups:stage.grid threadsPerThreadgroup:stage.threads];
            if (!save) a=b;
        }
        plan->result=a;
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.error) NSLog(@"Image Metal: %@",cmd.error.localizedDescription);
        return cmd.status==MTLCommandBufferStatusCompleted && !*bad;
    }
}

extern "C" void oxe_image_read(Batch *plan, float *output) {
    auto src=plan->result.contents;
    if (plan->halfStorage) {
        auto data=static_cast<const __fp16 *>(src);
        for (size_t i=0;i<plan->outputCount;++i) output[i]=data[i];
    } else memcpy(output,src,plan->outputCount*4);
}

#include "klein.h"

extern "C" uint64_t oxe_image_allocated(const char *source) {
    @autoreleasepool { return compactQueue(source).device.currentAllocatedSize; }
}
