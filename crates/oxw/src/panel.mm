#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <unistd.h>

namespace {
struct PanelQueue {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> op, rows, tile;
    explicit PanelQueue(const char *src) {
        device=MTLCreateSystemDefaultDevice();
        if (!device.hasUnifiedMemory) return;
        auto options=[MTLCompileOptions new];
        options.mathMode=MTLMathModeSafe;
        NSError *err=nil;
        auto lib=[device newLibraryWithSource:[NSString stringWithUTF8String:src] options:options error:&err];
        if (!lib) { NSLog(@"OXF-3 Metal: %@",err); return; }
        op=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"panel"] error:&err];
        rows=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"mx_rows"] error:&err];
        tile=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"mx_tile"] error:&err];
        if (op.threadExecutionWidth==32) queue=[device newCommandQueue];
    }
};
}

extern "C" bool oxw_panel(const char *src, const void *base, size_t len, size_t offset,
                          const uint32_t *dims, const float *x, float *y, bool batch) {
    @autoreleasepool {
        static PanelQueue gpu(src);
        if (!gpu.queue || uintptr_t(base)%getpagesize() || len%getpagesize() ||
            len>gpu.device.maxBufferLength || offset>=len) return false;
        auto w=[gpu.device newBufferWithBytesNoCopy:const_cast<void *>(base) length:len
                           options:MTLResourceStorageModeShared deallocator:nil];
        auto a=[gpu.device newBufferWithBytes:x length:dims[1]*dims[3]*4 options:MTLResourceStorageModeShared];
        auto b=[gpu.device newBufferWithLength:dims[0]*dims[3]*4 options:MTLResourceStorageModeShared];
        auto cmd=[gpu.queue commandBuffer];
        auto enc=[cmd computeCommandEncoder];
        if (!w || !a || !b || !enc) return false;
        auto op=gpu.op;
        auto grid=MTLSizeMake(dims[0],1,1);
        if (batch) {
            bool tiled=dims[3]>=8;
            op=tiled ? gpu.tile : gpu.rows;
            grid=tiled ? MTLSizeMake((dims[0]+7)/8,(dims[3]+7)/8,1)
                       : MTLSizeMake((dims[0]+31)/32,dims[3],1);
        }
        if (op.threadExecutionWidth!=32) return false;
        [enc setComputePipelineState:op];
        [enc setBuffer:w offset:offset atIndex:0];
        [enc setBuffer:a offset:0 atIndex:1];
        [enc setBuffer:b offset:0 atIndex:2];
        [enc setBytes:dims length:16 atIndex:3];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.error) NSLog(@"Metal: %@",cmd.error.localizedDescription);
        if (cmd.status!=MTLCommandBufferStatusCompleted) return false;
        memcpy(y,b.contents,b.length);
        return true;
    }
}
