#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>

// Standalone scheduling diagnostic. Keep synthetic uniform panels separate
// from mini_gate.py, which measures the real route histogram and combine.
static constexpr int widths[] = {1, 2, 3, 4, 8, 16};

static NSString *shader() {
    auto source = [NSMutableString stringWithString:@"#define MINI_GRAPH 1\n"];
    for (NSString *file in @[
             @"metal/src/graph.metal", @"metal/src/winner.metal", @"kernels-sys/csrc/apple_matrix.metal", @"metal/src/verify.metal",
             @"kernels-sys/csrc/apple_exact.metal", @"metal/src/moe.metal", @"metal/src/mini_gemv.metal"
         ]) {
        auto path = [@"crates" stringByAppendingPathComponent:file];
        auto part = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:nullptr];
        if (!part)
            return nil;
        [source appendString:part];
        [source appendString:@"\n"];
        if ([file hasSuffix:@"graph.metal"])
            [source appendString:@"#define RESIDENT_PANEL 1\n"];
    }
    for (NSString *kind in @[ @"pair", @"down4", @"down6" ]) {
        bool pair = [kind isEqualToString:@"pair"];
        for (int w : widths) {
            [source appendFormat:
                        @"kernel void test_%@_%d(device const uchar *g, device const uchar *u,"
                         " device const float4 *x, device float *y, uint2 p [[thread_position_in_grid]],"
                         " uint lane [[thread_index_in_simdgroup]]) {"
                         " constexpr bool pair=%s; constexpr uint W=%d, K=pair?2048:512, N=pair?512:2048;"
                         " uint slot[W]; for(uint i=0;i<W;++i) slot[i]=pair?16*i:i;"
                         " uint row=pair?(p.y/16*256+p.y%%16):p.y*16;"
                         " dual_dot<%d,W,pair>(g,u,x+p.y*16*(K/4),y+row*N,slot,W,p.y,p.x/32,lane,K,N); }\n",
                        kind, w, pair ? "true" : "false", w, [kind isEqualToString:@"down6"] ? 6 : 4];
        }
    }
    return source;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        auto device = MTLCreateSystemDefaultDevice();
        auto queue = [device newCommandQueue];
        auto opt = [MTLCompileOptions new];
        opt.mathMode = MTLMathModeSafe;
        opt.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        NSError *err = nil;
        auto threads = argc == 2 ? std::strtoul(argv[1], nullptr, 10) : 128ul;
        if (threads < 32 || threads > 512 || (threads & (threads - 1)))
            return 1;
        auto src = shader();
        if (!src || !queue)
            return 1;
        auto lib = [device newLibraryWithSource:src options:opt error:&err];
        if (!lib) {
            NSLog(@"%@", err);
            return 1;
        }
        auto buf = [&](unsigned bytes, int v) {
            auto b = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            if (b)
                memset(b.contents, v, bytes);
            return b;
        };
        auto gate = buf(64 * 2048 * 2 * 210, 0x29), up = buf(64 * 2048 * 2 * 144, 0x24);
        auto x = buf(64 * 16 * 2048 * 4, 0x3d), y = buf(64 * 16 * 2048 * 4, 0);
        if (!gate || !up || !x || !y)
            return 1;
        for (NSString *kind : @[ @"pair", @"down4", @"down6" ]) {
            unsigned n = [kind isEqualToString:@"pair"] ? 512 : 2048;
            auto ref = buf(64 * n * 4, 0);
            if (!ref)
                return 1;
            for (int w : widths) {
                @autoreleasepool {
                    auto key = [NSString stringWithFormat:@"test_%@_%d", kind, w];
                    auto op = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:key]
                                                                    error:&err];
                    if (!op || op.maxTotalThreadsPerThreadgroup < threads)
                        return 2;
                    memset(y.contents, 0xff, y.length);
                    double times[9];
                    for (int r = -4; r < 9; ++r) {
                        auto cmd = [queue commandBuffer];
                        auto enc = [cmd computeCommandEncoder];
                        if (!enc)
                            return 3;
                        [enc setComputePipelineState:op];
                        [enc setBuffer:gate offset:0 atIndex:0];
                        [enc setBuffer:up offset:0 atIndex:1];
                        [enc setBuffer:x offset:0 atIndex:2];
                        [enc setBuffer:y offset:0 atIndex:3];
                        for (int j = 0; j < 4; ++j)
                            [enc dispatchThreadgroups:MTLSizeMake(n / (threads / 4), 64, 1)
                                threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
                        [enc endEncoding];
                        [cmd commit];
                        [cmd waitUntilCompleted];
                        if (cmd.status != MTLCommandBufferStatusCompleted)
                            return 3;
                        if (r >= 0)
                            times[r] = 250 * (cmd.GPUEndTime - cmd.GPUStartTime);
                    }
                    for (unsigned e = 0; e < 64; ++e) {
                        unsigned row = n == 512 ? e / 16 * 256 + e % 16 : e * 16;
                        auto a = (float *)ref.contents + e * n, b = (float *)y.contents + row * n;
                        if (!std::all_of(b, b + n, [](float v) { return std::isfinite(v) && v != 0; }))
                            return 4;
                        if (w == 1)
                            memcpy(a, b, n * 4);
                        for (int j = 0; j < w; ++j)
                            if (memcmp(a, b + j * n * (n == 512 ? 16 : 1), n * 4))
                                return 4;
                    }
                    std::sort(times, times + 9);
                    // One packed weight pass per expert, independent of W.
                    unsigned bytes = 64 * 2048 * 512 / 256 *
                                     (n == 512 ? 2 * 144 : [kind isEqualToString:@"down6"] ? 210 : 144);
                    printf("%s %lu %.6f %g %.1f GB/s\n", key.UTF8String, op.maxTotalThreadsPerThreadgroup,
                           times[4], *(float *)ref.contents, bytes / (times[4] * 1e6));
                    fflush(stdout);
                }
            }
        }
    }
}
