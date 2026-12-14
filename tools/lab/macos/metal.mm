// clang++ -std=c++17 -fobjc-arc -framework Metal -framework Foundation metal.mm
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <array>
#include <cstdio>

int main() { @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) return 1;
    printf("unified=%d recommended=%llu bytes\n", device.hasUnifiedMemory,
           (unsigned long long)device.recommendedMaxWorkingSetSize);
    NSString *source = @R"(
#include <metal_stdlib>
using namespace metal;
kernel void tile(device const half *x, device half *y, uint i [[threadgroup_position_in_grid]]) {
    simdgroup_half8x8 a,b,c;
    simdgroup_load(a,x+i*64,8);
    simdgroup_load(b,x+i*64,8);
    c = make_filled_simdgroup_matrix<half,8,8>(0);
    for (uint k=0;k<128;k++) simdgroup_multiply_accumulate(c,a,b,c);
    simdgroup_store(c,y+i*64,8);
})";
    NSError *error = nil;
    auto lib = [device newLibraryWithSource:source options:nil error:&error];
    if (!lib) { NSLog(@"%@", error); return 2; }
    auto pipe = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"tile"] error:&error];
    if (!pipe) { NSLog(@"%@", error); return 3; }
    auto queue = [device newCommandQueue];
    constexpr int groups = 32768, count = groups*64;
    auto x = [device newBufferWithLength:count*2 options:MTLResourceStorageModeShared];
    auto y = [device newBufferWithLength:count*2 options:MTLResourceStorageModeShared];
    if (!x || !y) return 4;
    std::fill_n((__fp16 *)x.contents, count, 0.125f);
    std::array<double,7> samples;
    for (int i=-1; i<7; ++i) {
        auto cmd = [queue commandBuffer];
        auto enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pipe];
        [enc setBuffer:x offset:0 atIndex:0];
        [enc setBuffer:y offset:0 atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(groups,1,1)
             threadsPerThreadgroup:MTLSizeMake(pipe.threadExecutionWidth,1,1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.error || cmd.GPUEndTime <= cmd.GPUStartTime) return 5;
        for (int j=0;j<count;++j) if (((__fp16 *)y.contents)[j]!=16) return 6;
        if (i>=0) samples[i]=cmd.GPUEndTime-cmd.GPUStartTime;
    }
    std::sort(samples.begin(),samples.end());
    printf("SIMD width %lu FP16 %.3f ms %.3f TFLOPS\n",(unsigned long)pipe.threadExecutionWidth,
           samples[3]*1e3, groups*128.*1024./samples[3]/1e12);
}}
