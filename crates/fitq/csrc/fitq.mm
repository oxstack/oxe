#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <unistd.h>
#include <memory>
#include <mutex>
#include <chrono>
#include "../../metal/src/archive.h"

namespace {
struct FitqQueue {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> top, reduce, prepare, quad, quad4;
    id<MTLComputePipelineState> tiled[7][5]={};
    id<MTLComputePipelineState> narrow[8]={};
    bool dense8=false;
    explicit FitqQueue(const char *source) {
        device=MTLCreateSystemDefaultDevice();
        if (!device.hasUnifiedMemory) return;
        auto options=[MTLCompileOptions new];
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        if (@available(macOS 15.0, *)) options.mathMode=MTLMathModeSafe;
        else
#endif
        {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            options.fastMathEnabled=NO;
#pragma clang diagnostic pop
        }
        NSError *error=nil;
        auto lib=[device newLibraryWithSource:[NSString stringWithUTF8String:source]
                                     options:options error:&error];
        if (!lib) { NSLog(@"FITQ Metal: %@",error); return; }
        const char *mode=std::getenv("OXE_METAL_DENSE8");
        dense8=mode && !strcmp(mode,"on");
        OxeMetalArchive cache;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        if (@available(macOS 15.0, *))
            cache.open(device,[NSString stringWithUTF8String:source],options,
                       dense8 ? @"dense8" : @"base",@"fitq2-");
#endif
        auto pipeline=[&](NSString *name,NSUInteger threads) -> id<MTLComputePipelineState> {
            auto fn=[lib newFunctionWithName:name];
            auto state=fn ? cache.pipeline(fn) : nil;
            if (!state || state.threadExecutionWidth!=32 ||
                state.maxTotalThreadsPerThreadgroup<threads) {
                NSLog(@"FITQ Metal pipeline %@ unavailable or incompatible",name);
                return nil;
            }
            return state;
        };
        prepare=pipeline(@"fitq_fwht128_a8",32);
        reduce=pipeline(@"fitq_top",128);
        quad=pipeline(@"fitq_quad1",128);
        quad4=pipeline(@"fitq_quad6",128);
        NSString *names[]={@"dense1",@"dense4",@"matrix1",@"matrix2",@"small"};
        for(unsigned f=0;f<7;f++) {
            for(unsigned i=0;i<5;i++) {
                tiled[f][i]=pipeline([NSString stringWithFormat:@"fitq_%@_%u",names[i],f],i==4 ? 256 : i<2 ? 32 : 128);
                if(!tiled[f][i]) return;
            }
        }
        if (dense8) {
            for(unsigned i=2;i<8;++i) {
                if(i==4) continue;
                narrow[i]=pipeline([NSString stringWithFormat:@"fitq_dense%u_1",i],32);
                if(!narrow[i]) return;
            }
        }
        top=pipeline(@"fitq_finish",256);
        if (top && prepare && reduce && quad && quad4) {
            cache.finish();
            queue=[device newCommandQueue];
        }
    }
};
FitqQueue &fitqQueue(const char *source) {
    static FitqQueue gpu(source);
    return gpu;
}
// Bytes per output channel per 128-element activation block, in
// dimensions() order. Keep both FFI entry points on the same bounds.
constexpr unsigned stride[]={96,56,56,32,40,48,64};
struct Head {
    FitqQueue *gpu;
    id<MTLBuffer> w, scales, signs;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
    id<MTLResidencySet> pinned=nil;
    ~Head() {
        if (@available(macOS 15.0,*))
            if(pinned) [gpu->queue removeResidencySet:pinned];
    }
#endif
    size_t offset;
    bool rotate;
    uint32_t n, blocks, unit, format;
};
}

extern "C" Head *oxe_fitq_create(const char *source, const uint32_t *dims, const void *weights,
                             size_t bytes, size_t offset, const void *scales, const void *signs) {
    @autoreleasepool {
        if (!source || !dims || !weights || !scales || !bytes ||
            uintptr_t(weights)%getpagesize() || offset>=bytes || offset%4)
            return nullptr;
        const size_t n=dims[0], blocks=dims[1];
        // Upper bounds also prove all scratch products fit size_t and shader indices.
        if (n<16 || n>262144 || n%16 || (signs && n%128) || !blocks || blocks>64 ||
            dims[2]>6 || n>(bytes-offset)/stride[dims[2]]/blocks) return nullptr;
        auto &gpu=fitqQueue(source);
        if (!gpu.queue || bytes>gpu.device.maxBufferLength) return nullptr;
        auto h=std::unique_ptr<Head>(new(std::nothrow) Head{});
        if (!h) return nullptr;
        h->gpu=&gpu; h->offset=offset; h->n=n; h->blocks=blocks; h->unit=dims[3]; h->format=dims[2];
        h->rotate=signs!=nullptr;
        // The final page can fall outside the mapped shard. Copy only
        // that tensor in this case, never borrow beyond the Rust slice.
        if (bytes%getpagesize())
            h->w=[gpu.device newBufferWithBytes:weights length:bytes options:MTLResourceStorageModeShared];
        else h->w=[gpu.device newBufferWithBytesNoCopy:const_cast<void *>(weights) length:bytes
                           options:MTLResourceStorageModeShared deallocator:nil];
        auto alloc=[&](size_t len) {
            return [gpu.device newBufferWithLength:len options:MTLResourceStorageModeShared];
        };
        h->scales=alloc(4*n); h->signs=alloc(n/8);
        if (!h->w || !h->scales || !h->signs) return nullptr;
        memcpy(h->scales.contents,scales,4*n);
        if (signs) memcpy(h->signs.contents,signs,n/8);
        return h.release();
    }
}
extern "C" void oxe_fitq_destroy(Head *h) { delete h; }

// The quad shader reuses the same activations across all output tiles.
// Move the byte-to-word conversion out of that loop. This panel fits in
// the 16-row scratch used by both the readout and resident shards.
static void expandQuad(void *dest,const void *src,unsigned blocks) {
    constexpr size_t words=4*128;
    static_assert((words+8)*sizeof(uint32_t)<=16*136);
    auto bytes=static_cast<const unsigned char *>(src);
    auto dst=static_cast<uint32_t *>(dest);
    for(unsigned row=0;row<4*blocks;row++) {
        auto q=reinterpret_cast<const int8_t *>(bytes+row*136);
        for(unsigned i=0;i<128;i++) dst[row*128+i]=uint32_t(q[i]);
        memcpy(dst+blocks*words+row,bytes+row*136+128,sizeof(float));
        memcpy(dst+blocks*(words+4)+row,bytes+row*136+132,sizeof(int32_t));
    }
}

// Immutable page bindings. A command buffer retains the Metal resources,
// and the Rust batch borrows their backing pages through completion.
extern "C" Head *oxe_fitq_shard(const char *source,const void *base,size_t bytes) {
    @autoreleasepool {
        auto &gpu=fitqQueue(source);
        auto dev=gpu.device;
        if(!gpu.queue || !base || uintptr_t(base)%getpagesize() || !bytes ||
           bytes%getpagesize() || bytes>dev.maxBufferLength) return nullptr;
        auto h=std::unique_ptr<Head>(new(std::nothrow) Head{});
        if(!h) return nullptr;
        h->gpu=&gpu;
        h->w=[dev newBufferWithBytesNoCopy:const_cast<void *>(base) length:bytes
                      options:MTLResourceStorageModeShared deallocator:nil];
        h->signs=h->scales=h->w;
        if(!h->w || dev.currentAllocatedSize>dev.recommendedMaxWorkingSetSize) return nullptr;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        if (@available(macOS 15.0,*)) {
            h->pinned=[dev newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:nil];
            if(!h->pinned) return nullptr;
            [h->pinned addAllocation:h->w];
            [h->pinned commit];
            [gpu.queue addResidencySet:h->pinned];
        }
#endif
        return h.release();
    }
}
extern "C" size_t oxe_fitq_allocated(const char *source) {
    @autoreleasepool { return fitqQueue(source).device.currentAllocatedSize; }
}

namespace {
// Exclusive leases extend through readback. Keep only small arenas warm.
// Aggregate active and cached capacity is bounded by 384 MiB.
constexpr size_t budget=384u<<20;
std::mutex poolLock;
// Per submitting thread, count commands, blocking waits and the old
// one-wait-per-16-row-panel schedule for the same projections.
thread_local uint64_t commands=0, waits=0, panels=0;
struct Slot { id<MTLBuffer> buffer; bool busy; };
Slot slots[8]={};
struct FitqMetalBatch {
    Slot *slot=nullptr;
    size_t used=0, limit=0, panelCount=0;
    // Cache only copied input bytes in this lease. Caller scratch may
    // change at the same address between successive expert encodes.
    size_t priorX=0, priorSigns=0, priorA=0;
    uint32_t priorRows=0, priorBlocks=0;
    bool priorQuad=false, priorRotate=false;
    id<MTLCommandBuffer> cmd;
    id<MTLComputeCommandEncoder> enc;
    bool committed=false, waited=false;
    ~FitqMetalBatch() {
        if(enc) [enc endEncoding];
        if(committed && !waited) [cmd waitUntilCompleted];
        if(slot) {
            std::lock_guard<std::mutex> guard(poolLock);
            if(slot->buffer.length>(8u<<20)) slot->buffer=nil;
            slot->busy=false;
        }
    }
    bool take(size_t bytes,size_t &offset) {
        offset=(used+15)&~size_t(15);
        if(offset>limit || bytes>limit-offset) return false;
        used=offset+bytes;
        return true;
    }
};
}
extern "C" FitqMetalBatch *oxe_fitq_begin(const char *source,size_t bytes) {
    @autoreleasepool {
        auto &gpu=fitqQueue(source);
        if(!gpu.queue || !bytes || bytes>(192u<<20)) return nullptr;
        auto b=std::unique_ptr<FitqMetalBatch>(new(std::nothrow) FitqMetalBatch{});
        if(!b) return nullptr;
        {
            std::lock_guard<std::mutex> guard(poolLock);
            size_t total=0;
            for(auto &s:slots) {
                total+=s.buffer.length;
                if(!s.busy && !b->slot) b->slot=&s;
            }
            if(!b->slot) return nullptr;
            auto &slot=*b->slot;
            slot.busy=true;
            if(slot.buffer.length<bytes) {
                total-=slot.buffer.length;
                slot.buffer=nil;
                size_t len=(bytes+16383)&~size_t(16383);
                if(len>budget-total) return nullptr;
                slot.buffer=[gpu.device newBufferWithLength:len options:MTLResourceStorageModeShared];
                if(!slot.buffer || gpu.device.currentAllocatedSize>gpu.device.recommendedMaxWorkingSetSize) {
                    slot.buffer=nil;
                    return nullptr;
                }
            }
        }
        b->limit=bytes;
        b->cmd=[gpu.queue commandBuffer];
        b->enc=[b->cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if(!b->enc) return nullptr;
        return b.release();
    }
}

// No Rust input or output pointer is retained. Return a byte offset into
// this batch's shared arena, readable only after a successful wait.
extern "C" size_t oxe_fitq_encode(FitqMetalBatch *b,const Head *h,const uint32_t *dims,
        const size_t *offsets,const void *input,const uint8_t *signs,uint32_t rows,
        bool raw,bool greedy,bool benchmark) {
    @autoreleasepool {
        if(!b || !b->enc || !h || !input || !rows || rows>2048) return SIZE_MAX;
        uint32_t n=h->n,blocks=h->blocks,fmt=h->format,unit=h->unit;
        size_t wo=h->offset,so=0,ro=0;
        bool rotate=h->rotate;
        if(offsets) {
            if(!dims || h->n) return SIZE_MAX;
            n=dims[0]; blocks=dims[1]; fmt=dims[2]; unit=dims[3];
            wo=offsets[0]; so=offsets[1]; rotate=offsets[2]!=SIZE_MAX;
            if(rotate) ro=offsets[2];
            auto fits=[&](size_t off,size_t len) {
                return off%4==0 && off<h->w.length && len<=h->w.length-off;
            };
            if(!n || n>8192 || n%16 || !blocks || blocks>64 || fmt>6 ||
               !fits(wo,n*blocks*stride[fmt]) || so%16 || !fits(so,4*n) ||
               (rotate && (n%128 || !fits(ro,n/8)))) return SIZE_MAX;
        } else if(!n) return SIZE_MAX;
        auto &gpu=*h->gpu;
        auto enc=b->enc;
        auto arena=b->slot->buffer;
        auto base=static_cast<uint8_t *>(arena.contents);
        size_t a,y,partial=0,result=0;
        bool small=blocks==1;
        bool quad=!small && n%128==0 && (fmt==1 || fmt==6) && rows==4;
        size_t actBytes=quad ? 2080*blocks : 136*blocks*rows;
        size_t groups=(n+511)/512;
        size_t len=512*blocks*rows;
        bool reuse=raw && rows==b->priorRows && blocks==b->priorBlocks &&
            quad==b->priorQuad && bool(signs)==b->priorRotate &&
            (!signs || !memcmp(base+b->priorSigns,signs,16*blocks)) &&
            !memcmp(base+b->priorX,input,len);
        if((!reuse && !b->take(actBytes,a)) || !b->take(size_t(4)*n*rows,y) ||
           (greedy && !b->take(20*groups*rows,partial)) ||
           (greedy && !b->take(48*rows,result))) return SIZE_MAX;
        if(reuse) a=b->priorA;
        else if(raw) {
            size_t x,s=0;
            if(!b->take(len,x) || (signs && !b->take(16*blocks,s))) return SIZE_MAX;
            memcpy(base+x,input,len);
            if(signs) memcpy(base+s,signs,16*blocks);
            b->priorRows=rows; b->priorBlocks=blocks;
            b->priorQuad=quad; b->priorRotate=signs!=nullptr;
            b->priorX=x; b->priorSigns=s; b->priorA=a;
            uint32_t prep[]={signs!=nullptr,blocks,rows,quad};
            [enc setComputePipelineState:gpu.prepare];
            [enc setBuffer:arena offset:x atIndex:0];
            [enc setBuffer:arena offset:s atIndex:1];
            [enc setBuffer:arena offset:a atIndex:2];
            [enc setBytes:prep length:sizeof(prep) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(blocks,rows,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        } else if(quad) expandQuad(base+a,input,blocks);
        else memcpy(base+a,input,actBytes);
        uint32_t args[]={n,blocks,rows,unit,0,fmt,rotate};
        unsigned threads=128;
        unsigned kind=rows==1 ? 0 : rows==4 ? 1 : rows<=8 ? 2 : 3;
        auto pipeline=gpu.tiled[fmt][kind];
        if(kind<2) threads=32;
        if(quad) { pipeline=fmt==6 ? gpu.quad4 : gpu.quad; threads=128; }
        if(gpu.dense8 && fmt==1 && rows>1 && rows<8 && rows!=4) {
            pipeline=gpu.narrow[rows];
            threads=32;
        }
        MTLSize grid=MTLSizeMake((n+127)/128,(rows+15)/16,1);
        if(small) {
            pipeline=gpu.tiled[fmt][4];
            threads=256;
            grid.height=rows;
        }
        [enc setComputePipelineState:pipeline];
        [enc setBuffer:h->w offset:wo atIndex:0];
        [enc setBuffer:arena offset:a atIndex:1];
        [enc setBuffer:h->scales offset:so atIndex:2];
        [enc setBuffer:h->signs offset:ro atIndex:3];
        [enc setBuffer:arena offset:y atIndex:4];
        [enc setBytes:args length:sizeof(args) atIndex:5];
        for(unsigned i=0;i<(benchmark ? 18u : 1u);i++) {
            if(i) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(threads,1,1)];
        }
        b->panelCount+=(rows+15)/16;
        if(!greedy) return y;
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:gpu.reduce];
        [enc setBuffer:arena offset:y atIndex:0];
        [enc setBuffer:arena offset:partial atIndex:1];
        [enc setBytes:args length:4 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(groups,rows,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:gpu.top];
        [enc setBuffer:arena offset:partial atIndex:0];
        [enc setBuffer:arena offset:result atIndex:1];
        [enc setBytes:args length:4 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(rows,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        return result;
    }
}
extern "C" void oxe_fitq_commit(FitqMetalBatch *b) {
    @autoreleasepool {
        [b->enc endEncoding];
        b->enc=nil;
        [b->cmd commit];
        b->committed=true;
        commands++;
        panels+=b->panelCount;
    }
}
extern "C" const void *oxe_fitq_wait(FitqMetalBatch *b,double *seconds) {
    @autoreleasepool {
        // Tiny decode batches often complete within one scheduling
        // interval. Bound active polling and sleep on larger projections.
        if(b->used<=256*1024) {
            auto until=std::chrono::steady_clock::now()+std::chrono::microseconds(165);
            while(b->cmd.status<MTLCommandBufferStatusCompleted &&
                  std::chrono::steady_clock::now()<until) {}
        }
        if(b->cmd.status<MTLCommandBufferStatusCompleted) {
            waits++;
            [b->cmd waitUntilCompleted];
        }
        b->waited=true;
        if(b->cmd.status!=MTLCommandBufferStatusCompleted) return nullptr;
        *seconds=b->cmd.GPUEndTime-b->cmd.GPUStartTime;
        return b->slot->buffer.contents;
    }
}
extern "C" void oxe_fitq_end(FitqMetalBatch *b) { @autoreleasepool { delete b; } }
extern "C" void oxe_fitq_counts(uint64_t *out) {
    out[0]=commands; out[1]=waits; out[2]=panels;
}
