#pragma once
#include <mutex>
#include "ggml.h"
extern "C" bool fg_metal_extent(const ggml_tensor *, size_t, uintptr_t *, size_t *);
#include <unistd.h>
#include <cstring>

// Share one bounded scratch set across layers and callers. Only owned
// buffers may enter the pool. No engine or weight mappings are retained.
// Each kernel overwrites every logical row that its consumers read.
struct QwenScratch {
    std::mutex lock;
    id<MTLBuffer> buffers[8] = {};
    // Borrow only full pages inside the live tensor. Do not round
    // outwards into allocator metadata or adjacent graph nodes.
    id<MTLBuffer> borrow(id<MTLDevice> dev, void *ptr, size_t size) {
        const auto mask = size_t(getpagesize()) - 1;
        if (!ptr || !size || ((uintptr_t(ptr) | size) & mask)) return nil;
        return [dev newBufferWithBytesNoCopy:ptr length:size
                                    options:MTLResourceStorageModeShared deallocator:nil];
    }

    // A tensor can start partway through a VM page. Borrow the
    // encompassing pages only when they fit the owning graph arena.
    id<MTLBuffer> view(id<MTLDevice> dev, const ggml_tensor *tensor, size_t bytes, size_t &offset) {
        uintptr_t base;
        size_t capacity;
        if (!fg_metal_extent(tensor, bytes, &base, &capacity)) return nil;
        const size_t mask = size_t(getpagesize()) - 1;
        auto ptr = uintptr_t(tensor->data);
        auto page = ptr & ~mask;
        size_t delta = ptr - page;
        if (!base || page < base || page-base > capacity || bytes > SIZE_MAX-mask-delta)
            return nil;
        size_t span = (delta+bytes+mask)&~mask;
        if (span > capacity-(page-base)) return nil;
        auto b = borrow(dev,reinterpret_cast<void *>(page),span);
        if (b) offset=delta;
        return b;
    }

    id<MTLBuffer> input(id<MTLDevice> dev, unsigned index, const void *ptr, size_t size) {
        auto view = borrow(dev, const_cast<void *>(ptr), size);
        if (view) return view;
        auto owned = get(dev,index,size);
        if (owned) memcpy(owned.contents,ptr,size);
        return owned;
    }

    id<MTLBuffer> get(id<MTLDevice> dev, unsigned index, size_t bytes) {
        if (index>=8 || !bytes || bytes>(512ull<<20)) return nil;
        auto &b = buffers[index];
        if (!b || b.device!=dev || b.length<bytes) {
            b = nil;
            b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        }
        return b;
    }
};

inline QwenScratch &qwen_scratch() {
    static QwenScratch pool;
    return pool;
}
