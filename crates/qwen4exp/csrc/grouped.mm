#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "metal_scratch.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <unistd.h>

struct RoutedTile { uint32_t offset, route[64]; };

extern "C" void fg_metal_expert_release(void *view) {
    @autoreleasepool {
        (void)CFBridgingRelease(view);
    }
}

// Bind only a completely resident layer. Publish only after successful completion.
extern "C" bool fg_metal_grouped(void **view, void *base, uint32_t slot, const int32_t *map,
                                  const float *x, const int32_t *ids, size_t id_stride,
                                  float *ref, unsigned rows, unsigned layer, bool iq4, bool publish) {
    // Keep the standalone audit and fallback within the same projection
    // budget as the resident chain. All strides below are in bytes.
    if (rows>6144) {
        if (rows>24576 || !x || !ids || !ref || id_stride<32 || id_stride>4096 || id_stride%4)
            return false;
        for (unsigned first=0; first<rows; first+=6144) {
            if (!fg_metal_grouped(view,base,slot,map,x+first*2048,ids+first*(id_stride/4),
                                  id_stride,ref+first*8*2048,std::min(rows-first,6144u),
                                  layer,iq4,publish)) return false;
        }
        return true;
    }
    @autoreleasepool {
        auto dev = MTLCreateSystemDefaultDevice();
        const unsigned bytes = (iq4 ? 140 : 144)*4096;
        if (!dev.hasUnifiedMemory || dev.recommendedMaxWorkingSetSize < (24ull<<30) ||
            !base || (uintptr_t(base)&(getpagesize()-1)) || !rows || rows>6144 ||
            slot != 2*bytes+176*4096 || id_stride < 32 || id_stride > 4096 || id_stride%4)
            return false;
        // Register the layer once. Re-registering 18 GiB for every
        // decode token costs more than the expert math itself.
        const size_t span = size_t(slot)*256;
        id<MTLBuffer> w = view ? (__bridge id<MTLBuffer>)*view : nil;
        if (!w) {
            w = [dev newBufferWithBytesNoCopy:base length:span
                         options:MTLResourceStorageModeShared deallocator:nil];
            if (!w) return false;
            if (view) *view = (__bridge_retained void *)w;
        }
        if (w.device!=dev || w.contents!=base || w.length!=span) return false;
        auto &pool = qwen_scratch();
        std::lock_guard guard(pool.lock);
        unsigned slot_index=0;
        auto alloc = [&](size_t bytes) {
            return pool.get(dev,slot_index++,bytes);
        };
        const bool window = rows<=25;
        const unsigned tileRows = window ? 8 : 64;
        const size_t descBytes = ((rows*8+tileRows-1)/tileRows+256)*sizeof(RoutedTile);
        auto desc = pool.get(dev,7,descBytes);
        if (!desc || !w) return false;
        memset(desc.contents, 0xff, descBytes);
        auto tiles = static_cast<RoutedTile *>(desc.contents);
        unsigned count[256]={}, start[256], groups=0;
        for (unsigned t=0; t<rows; ++t)
            for (unsigned j=0; j<8; ++j) {
                unsigned e = ids[t*(id_stride/4)+j];
                if (e>=256) return false;
                count[e]++;
            }
        for (unsigned e=0; e<256; ++e) {
            if (map[e]<0 || map[e]>=256) return false;
            start[e] = groups*tileRows;
            for (unsigned i=0; i<count[e]; i+=tileRows) tiles[groups++].offset = slot*map[e];
        }
        for (unsigned t=0; t<rows; ++t)
            for (unsigned j=0; j<8; ++j) {
                unsigned r = start[ids[t*(id_stride/4)+j]]++;
                tiles[r/tileRows].route[r%tileRows] = t*8+j;
            }
        unsigned slots = window ? rows*8 : groups*64;
        auto output = alloc(slots*2048*4), gate = alloc(slots*512*4);
        auto input = pool.input(dev,2,x,size_t(rows)*2048*4);
        if (!input || !gate || !output) return false;
        const char *source =
#include "grouped_source.h"
        ;
        auto opt = [MTLCompileOptions new];
        opt.mathMode = MTLMathModeSafe;
        static id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:source] options:opt error:nil];
        if (lib.device!=dev) return false;
        static id<MTLCommandQueue> queue = [dev newCommandQueue];
        NSArray *names = @[iq4 ? @"qwen_pair_iq4" : @"qwen_pair4", @"qwen_swish", @"qwen_down", @"qwen_scatter"];
        if (window) names = @[iq4 ? @"qwen_window23" : @"qwen_window4", @"qwen_window5"];
        static id<MTLComputePipelineState> cache[4][4];
        auto &pipeline=cache[iq4+2*window];
        for (unsigned i=0; i<names.count; ++i) {
            if (pipeline[i]) continue;
            auto fn = [lib newFunctionWithName:names[i]];
            if (!fn) return false;
            auto state = [dev newComputePipelineStateWithFunction:fn error:nil];
            if (state.threadExecutionWidth!=32 || state.maxTotalThreadsPerThreadgroup<128) return false;
            pipeline[i]=state;
        }
        auto cmd = [queue commandBuffer];
        auto enc = [cmd computeCommandEncoder];
        if (!enc) return false;
        auto send = [&](unsigned i, NSArray *buffers, unsigned width, unsigned arg) {
            [enc setComputePipelineState:pipeline[i]];
            for (unsigned j=0; j<buffers.count; ++j) [enc setBuffer:buffers[j] offset:0 atIndex:j];
            if (window || i!=1) [enc setBytes:&arg length:4 atIndex:buffers.count];
            [enc dispatchThreadgroups:MTLSizeMake(width,groups,1) threadsPerThreadgroup:MTLSizeMake(window ? 32 : 128,1,1)];
        };
        if (window) {
            send(0,@[w,input,gate,desc],64,bytes);
            send(1,@[w,gate,output,desc],256,bytes);
        } else {
            send(0,@[w,input,gate,output,desc],16,rows);
            send(1,@[gate,output],256,0);
            send(2,@[w,gate,output,desc],32,bytes);
        }
        // ggml typically aligns tensors to a cache line, not a VM page.
        // Bind only pages fully contained in the result. Two routes on
        // each side span 16 KiB, a full Apple Silicon page.
        const size_t page = getpagesize();
        const size_t edge = 2*2048*sizeof(float);
        const size_t total = size_t(rows)*8*2048*sizeof(float);
        const size_t skip = -uintptr_t(ref) & (page-1);
        auto dest = !window && publish && edge>=page && total>2*edge ?
            pool.borrow(dev,reinterpret_cast<char *>(ref)+skip,(total-skip)&~(page-1)) : nil;
        if (dest) {
            [enc setComputePipelineState:pipeline[3]];
            [enc setBuffer:output offset:0 atIndex:0];
            unsigned span[]={2,rows*8-2};
            [enc setBuffer:dest offset:edge-skip atIndex:1];
            [enc setBytes:span length:sizeof(span) atIndex:3];
            [enc setBuffer:desc offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(4,groups*64,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        }
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status!=MTLCommandBufferStatusCompleted) return false;
        const char *profile = getenv("OXE_METAL_RESIDENT_PROFILE");
        if (profile && !strcmp(profile,"1"))
            fprintf(stderr,"Grouped layer=%u rows=%u tiles=%u direct=%d gpu_ms=%.3f\n",
                    layer,rows,groups,dest!=nil,(cmd.GPUEndTime-cmd.GPUStartTime)*1000);
        double xx=0, xy=0, yy=0;
        auto y = static_cast<const float *>(output.contents);
        for (unsigned r=0; r<slots; ++r) {
            unsigned route = window ? r : tiles[r/64].route[r%64];
            if (route==UINT32_MAX || (dest && route>=2 && route<rows*8-2)) continue;
            if (publish) {
                memcpy(ref + route*2048, y + r*2048, 2048*sizeof(float));
                continue;
            }
            for (unsigned i=0; i<2048; ++i) {
                double a=ref[route*2048+i], b=y[r*2048+i];
                xx+=a*a; xy+=a*b; yy+=b*b;
            }
        }
        if (publish) return true;
        if (!std::isfinite(xy) || !(xx>0 && yy>0)) return false;
        fprintf(stderr,"Grouped audit layer=%u rows=%u iq4=%d tiles=%u cosine=%.9f gpu_ms=%.3f\n",
                layer,rows,iq4,groups,xy/std::sqrt(xx*yy),(cmd.GPUEndTime-cmd.GPUStartTime)*1000);
        return true;
    }
}

// Dense graph nodes consume original FP32 activations directly, avoiding
// the CPU activation pack and cross-worker column copies.
extern "C" bool fg_metal_dense(const ggml_tensor *dst,
                               unsigned format, unsigned k, unsigned n, unsigned rows) {
    @autoreleasepool {
        auto dev = MTLCreateSystemDefaultDevice();
        unsigned bytes = format==3 ? 110 : (format==4 || format==40) ? 144 : format==6 ? 210 : format==8 ? 272 : format==17 ? 512 : 0;
        if (!bytes || k<256 || k>8192 || k%256 || !n || n>16384 || n%64 ||
            rows<128 || rows>6144 || !dev.hasUnifiedMemory ||
            dev.recommendedMaxWorkingSetSize<(24ull<<30)) return false;
        auto &pool=qwen_scratch();
        std::lock_guard guard(pool.lock);
        size_t size=size_t(n)*(k/256)*bytes;
        size_t inputOff=0, outputOff=0;
        auto out=dst->data;
        auto w=pool.input(dev,2,dst->src[0]->data,size);
        auto input=pool.view(dev,dst->src[1],size_t(rows)*k*4,inputOff);
        if (!input) input=pool.input(dev,1,dst->src[1]->data,size_t(rows)*k*4);
        auto output=rows%64==0 ? pool.view(dev,dst,size_t(rows)*n*4,outputOff) : nil;
        bool direct=output!=nil;
        if (!output) output=pool.get(dev,0,size_t((rows+63)&~63u)*n*4);
        if (!w || !input || !output) return false;
        const char *source =
#include "grouped_source.h"
        ;
        static id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:source]
            options:[] { auto opt=[MTLCompileOptions new]; opt.mathMode=MTLMathModeSafe; return opt; }() error:nil];
        static id<MTLComputePipelineState> pipelines[7];
        auto expanded=format==8 && rows>=1024 ? pool.get(dev,6,size_t(k)*n*2) : nil;
        unsigned kind=expanded ? 16 : format;
        auto &pipeline=pipelines[kind==3 ? 5 : kind==40 ? 6 : kind==16 ? 4 : kind==17 ? 3 : (kind-4)/2];
        if (!pipeline) {
            auto fn=[lib newFunctionWithName:[NSString stringWithFormat:@"panel%u",kind]];
            if (!fn) return false;
            pipeline=[dev newComputePipelineStateWithFunction:fn error:nil];
        }
        if (pipeline.threadExecutionWidth!=32 || pipeline.maxTotalThreadsPerThreadgroup<128 ||
            pipeline.device!=dev) return false;
        static id<MTLCommandQueue> queue=[dev newCommandQueue];
        auto cmd=[queue commandBuffer];
        auto enc=[cmd computeCommandEncoder];
        if (!enc) return false;
        unsigned shape[]={format,k,n,rows};
        if (expanded) {
            static id<MTLComputePipelineState> expand=[dev newComputePipelineStateWithFunction:
                [lib newFunctionWithName:@"expand8"] error:nil];
            if (!expand || expand.maxTotalThreadsPerThreadgroup<128) { [enc endEncoding]; return false; }
            [enc setComputePipelineState:expand];
            [enc setBuffer:w offset:0 atIndex:0];
            [enc setBuffer:expanded offset:0 atIndex:1];
            [enc setBytes:shape length:16 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(n/64,k/32,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            w=expanded;
        }
        [enc setComputePipelineState:pipeline];
        [enc setBuffer:w offset:0 atIndex:0];
        [enc setBuffer:input offset:inputOff atIndex:1];
        [enc setBuffer:output offset:outputOff atIndex:2];
        [enc setBytes:shape length:16 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(n/64,(rows+63)/64,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status!=MTLCommandBufferStatusCompleted) return false;
        if (!direct) memcpy(out,output.contents,size_t(rows)*n*4);
        if (getenv(PROFILE_ENV))
            fprintf(stderr,"Dense rows=%u q=%u k=%u n=%u direct=%d gpu_ms=%.3f\n",rows,format,k,n,direct,
                (cmd.GPUEndTime-cmd.GPUStartTime)*1000);
        return true;
    }
}
