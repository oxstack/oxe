#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <memory>
#include <string>

struct ImageQueue {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> conv, gemm, tile, norm, small, large, halo, branch, attention;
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
        small = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"image_small"] error:&err];
        large = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"image_large"] error:&err];
        halo = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"image_halo"] error:&err];
        attention = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"image_attention"] error:&err];
        branch = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"image_branch"] error:&err];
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
    unsigned branch;
};
struct Batch {
    ImageQueue *gpu;
    id<MTLBuffer> input, scratch[2], bad, skip, result;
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
            const size_t m=size_t(d[0])*d[1], k=d[2], n=op.taps ? d[3] : k;
            if (m*k>capacity/stride || m*n>capacity/stride) return nullptr;
            auto copy=[&](const float *src,size_t len) {
                return [gpu.device newBufferWithBytes:src length:len*4 options:MTLResourceStorageModeShared];
            };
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
                stage.weights=op.taps==3 ? copy(op.weights,k*n) : plan->bad;
                stage.bias=op.taps==3 ? copy(op.bias,n) : plan->bad;
                stage.op=gpu.branch;
                stage.grid=MTLSizeMake((m*n+255)/256,1,1);
                stage.threads=MTLSizeMake(256,1,1);
                if (!stage.weights || !stage.bias || stage.op.maxTotalThreadsPerThreadgroup<256)
                    return nullptr;
                plan->outputCount=m*n;
                continue;
            }
            stage.weights=copy(op.weights,op.taps==9 ? 9*k*((n+15)/16*16) : op.taps ? op.taps*k*n : k);
            stage.bias=op.bias ? copy(op.bias,n) : stage.weights;
            if (!stage.weights || !stage.bias) return nullptr;
            stage.threads=MTLSizeMake(128,1,1);
            stage.flagFirst=true;
            if (op.taps==9) {
                stage.op=gpu.halo;
                stage.grid=MTLSizeMake((d[1]+15)/16,(d[0]+7)/8,(n+15)/16);
            } else if (!op.taps) {
                stage.op=gpu.norm;
                stage.flagFirst=false;
                stage.threads=MTLSizeMake(256,1,1);
                stage.grid=MTLSizeMake(d[3],1,1);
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
            [enc setComputePipelineState:stage.op];
            [enc setBuffer:a offset:0 atIndex:0];
            [enc setBuffer:stage.weights offset:0 atIndex:1];
            [enc setBuffer:b offset:0 atIndex:2];
            [enc setBytes:stage.shape length:16 atIndex:3];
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
