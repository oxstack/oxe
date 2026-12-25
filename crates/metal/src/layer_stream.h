#pragma once
#include <algorithm>
#include <initializer_list>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <unistd.h>

static inline bool fitsResidency(uint64_t remaining, std::initializer_list<id<MTLBuffer>> buffers) {
    for (auto b : buffers) {
        const auto bytes=std::max(b.length,b.allocatedSize);
        if (bytes>remaining) return false;
        remaining-=bytes;
    }
    return true;
}

// Pack only validated tensor extents. No allocation or Metal binding spans
// the full mapping, and no command outlives the caller's mapped file.
struct MetalLayerStream {
    struct Slice { size_t offset, bytes; };
    id<MTLCommandQueue> transfer=nil;
    id<MTLEvent> ready=nil;
    id<MTLBuffer> banks[2]={nil,nil};
    void *base=nullptr;
    size_t length=0;
    uint64_t sequence=0;

    static bool enabled() {
        const char *value=std::getenv(LAYER_STREAM_ENV);
        return value && !std::strcmp(value,"1");
    }

    static size_t packed(const Slice *parts, unsigned count) {
        size_t size=0;
        for (unsigned i=0;i<count;++i) {
            if (parts[i].bytes > SIZE_MAX-size-255) return SIZE_MAX;
            size+=(parts[i].bytes+255)&~size_t(255);
        }
        return size;
    }

    bool setup(id<MTLDevice> device, void *mapping, size_t bytes, size_t largest) {
        if (!mapping || (uintptr_t(mapping)&(getpagesize()-1)) || !largest ||
            largest>device.maxBufferLength || largest>device.recommendedMaxWorkingSetSize/4)
            return false;
        base=mapping;
        length=bytes;
        transfer=[device newCommandQueue];
        ready=[device newEvent];
        for (auto &bank:banks)
            bank=[device newBufferWithLength:largest options:MTLResourceStorageModePrivate];
        return transfer && ready && banks[0] && banks[1];
    }

    // Upload L+1 concurrently with the encoded work for L. Drain both
    // commands before reporting errors or reusing the retired L bank.
    bool advance(id<MTLCommandQueue> queue,id<MTLCommandBuffer> __strong &cmd,
                 id<MTLComputeCommandEncoder> __strong &enc,id<MTLBuffer> __strong &arena,
                 const Slice *parts, unsigned count, size_t *offsets) {
        @autoreleasepool {
            id<MTLBlitCommandEncoder> blit=nil;
            auto abort=[&]() {
                if (blit) [blit endEncoding];
                if (enc) {
                    [enc endEncoding];
                    enc=nil;
                }
                return false;
            };
            auto dst=banks[sequence&1];
            if (packed(parts,count)>dst.length) return abort();
            auto copy=[transfer commandBuffer];
            blit=[copy blitCommandEncoder];
            if (!blit) return abort();
            size_t pos=0, mask=getpagesize()-1;
            for (unsigned i=0;i<count;++i) {
                auto [offset,n]=parts[i];
                if (!n || offset>length || n>length-offset || ((offset|n)&3)) return abort();
                size_t skip=offset&mask;
                if (n>SIZE_MAX-skip-mask) return abort();
                size_t span=(skip+n+mask)&~mask;
                if (span>queue.device.maxBufferLength) return abort();
                auto src=[queue.device newBufferWithBytesNoCopy:static_cast<char *>(base)+(offset-skip)
                             length:span options:MTLResourceStorageModeShared deallocator:nil];
                if (!src) return abort();
                [blit copyFromBuffer:src sourceOffset:skip toBuffer:dst destinationOffset:pos size:n];
                offsets[i]=pos;
                pos+=(n+255)&~size_t(255);
            }
            [blit endEncoding];
            blit=nil;
            [copy encodeSignalEvent:ready value:++sequence];
            [enc endEncoding];
            enc=nil;
            [cmd commit];
            [copy commit];
            [cmd waitUntilCompleted];
            [copy waitUntilCompleted];
            if (cmd.status!=MTLCommandBufferStatusCompleted ||
                copy.status!=MTLCommandBufferStatusCompleted) return false;
            arena=dst;
            cmd=[queue commandBuffer];
            [cmd encodeWaitForEvent:ready value:sequence];
            enc=[cmd computeCommandEncoder];
            return enc!=nil;
        }
    }
};
