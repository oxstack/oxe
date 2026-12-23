// Run from the repository root. Synthetic packed projections, no KV writes.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <random>

enum Family { Qwen, Mini, Nano };
static bool compare(id<MTLDevice> device, Family family) {
    bool nano=family==Nano, mini=family==Mini;
    auto src=[NSMutableString stringWithString:@"#define BATCH_MMA_PROBE 1\n"];
    auto append=[&](NSString *file) {
        auto path=[@"crates" stringByAppendingPathComponent:file];
        auto part=[NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:nil];
        if (!part) abort();
        [src appendFormat:@"%@\n",part];
    };
    if (nano) append(@"nemoexp/csrc/nemo.metal");
    else if (mini) {
        [src appendString:@"#define MINI_GRAPH 1\n"];
        append(@"metal/src/graph.metal");
        append(@"metal/src/winner.metal");
        [src appendString:@"#define RESIDENT_PANEL 1\n"];
        for (NSString *file in @[@"kernels-sys/csrc/apple_matrix.metal",@"metal/src/verify.metal",
            @"kernels-sys/csrc/apple_exact.metal",@"metal/src/moe.metal",@"metal/src/mini_gemv.metal"]) append(file);
    } else {
        [src appendString:@"#include <metal_stdlib>\nusing namespace metal;\n#define RESIDENT_PANEL 1\n#define QWEN_GROUPED 1\n#define QWEN_STEP 1\n"];
        for (NSString *file in @[@"kernels-sys/csrc/apple_matrix.metal",@"qwen4exp/csrc/grouped.metal",
             @"metal/src/gdn.metal",@"qwen4exp/csrc/qsa.metal",@"qwen4exp/csrc/chain.metal",
             @"qwen4exp/csrc/step.metal",@"qwen4exp/csrc/planes.metal"]) append(file);
    }
    append(@"metal/tests/batch_mma.metal");
    auto opts=[MTLCompileOptions new];
    opts.mathMode=MTLMathModeSafe;
    opts.mathFloatingPointFunctions=MTLMathFloatingPointFunctionsPrecise;
    NSError *error=nil;
    auto lib=[device newLibraryWithSource:src options:opts error:&error];
    if (!lib) { fprintf(stderr,"%s\n",error.localizedDescription.UTF8String); return false; }
    auto queue=[device newCommandQueue];
    auto buffer=[&](unsigned bytes) {
        return [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    };
    unsigned k=nano ? 768 : 2048,n=nano ? 4096 : 2048;
    auto w=buffer(k*n*(nano ? 17 : mini ? 18 : 34)/32);
    auto x=buffer(25*k*4), y=buffer(25*n*4), ref=buffer(25*n*4);
    struct Route { uint64_t data,index; float weight; unsigned layout; };
    auto routes=buffer(25*sizeof(Route));
    if(!queue || !w || !x || !y || !ref || !routes) return false;
    std::mt19937 gen(73);
    auto bytes=(uint8_t *)w.contents;
    for(unsigned i=0;i<w.length;++i) bytes[i]=gen();
    unsigned stride=nano ? 17 : mini ? 1152 : 136;
    for(unsigned i=0;i<w.length;i+=stride) {
        if(nano) bytes[i]=119+gen()%5;
        else for(unsigned j=0;j<(mini ? 16u : 4u);++j)
            ((__fp16 *)(bytes+i))[j]=(1+gen()%16)/8192.f;
    }
    for(unsigned i=0;i<25*k;++i) ((float *)x.contents)[i]=(int(gen()%4096)-2048)/2027.f;
    for(unsigned i=0;i<25;++i) ((Route *)routes.contents)[i]={w.gpuAddress,0,1.f,0};
    for(unsigned m=1;m<=(family==Qwen ? 25u : 16u);++m) @autoreleasepool {
        double time[4]={};
        unsigned dims[]={k,n,m,0}, raw[]={k,n,1,m};
        auto run=[&](bool tile,unsigned rep,bool packed=false) {
            auto name=tile ? @"batch_mma" : nano ? @"nemo_up" : mini ? @"mini_linear4" :
                m>4 ? @"step_q8_wide" : [NSString stringWithFormat:@"step_mm8_%u",m];
            if(packed) name=m<=8 ? @"step_qsa8_8" : m<=16 ? @"step_qsa8_16" : @"step_qsa8_25";
            auto fn=[lib newFunctionWithName:name];
            if(!fn) return 0.;
            auto pipe=[device newComputePipelineStateWithFunction:fn error:nil];
            auto cmd=[queue commandBuffer];
            auto enc=[cmd computeCommandEncoder];
            if(!pipe || !enc) return 0.;
            [enc setComputePipelineState:pipe];
            bool indirect=nano && !tile;
            [enc setBuffer:indirect ? routes : w offset:0 atIndex:0];
            [enc setBuffer:x offset:0 atIndex:1];
            [enc setBuffer:tile ? y : ref offset:0 atIndex:indirect ? 6 : 2];
            [enc setBytes:indirect ? raw : dims length:16 atIndex:3];
            if(indirect) [enc useResource:w usage:MTLResourceUsageRead];
            auto grid=tile ? MTLSizeMake(n/16,(m+7)/8,1) :
                nano ? MTLSizeMake(n/128,m,1) : mini ? MTLSizeMake(n/32,1,1) : MTLSizeMake((m+3)/4,n/4,1);
            if(packed) grid=MTLSizeMake(1,n,1);
            for(unsigned i=0;i<rep;++i) [enc dispatchThreadgroups:grid
                threadsPerThreadgroup:MTLSizeMake(tile || family==Qwen ? 32 : 128,1,1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            return cmd.status==MTLCommandBufferStatusCompleted ? (cmd.GPUEndTime-cmd.GPUStartTime)*1e6/rep : 0.;
        };
        if(!run(false,4) || !run(true,4)) return false;
        auto before=device.currentAllocatedSize;
        for(unsigned i=0;i<4;++i) @autoreleasepool {
            time[i]=run(i==1 || i==2,16);
            if(!(time[i]>0)) return false;
        }
        if(before!=device.currentAllocatedSize) {fprintf(stderr,"allocation changed\n"); return false;}
        float maxErr=0;
        for(unsigned i=0;i<m*n;++i) {
            float a=((float *)ref.contents)[i],b=((float *)y.contents)[i];
            if(!std::isfinite(a) || !std::isfinite(b) || fabsf(a-b)>0.001f+0.001f*fabsf(a)) {fprintf(stderr,"mismatch %u %u %g %g\n",m,i,a,b); return false;}
            maxErr=std::max(maxErr,fabsf(a-b));
        }
        printf("%s M=%u us=%.2f %.2f %.2f %.2f max_abs=%g exact=%d\n",
            nano ? "Nano" : mini ? "Mini" : "Qwen",m,time[0],time[1],time[2],time[3],
            maxErr,!memcmp(y.contents,ref.contents,m*n*4));
        if(family==Qwen && m>4) {
            memset(y.contents,0xff,m*n*4);
            if(!run(true,1,true) || memcmp(y.contents,ref.contents,m*n*4)) return false;
        }
    }
    return true;
}

int main() {
    @autoreleasepool {
        auto dev=MTLCreateSystemDefaultDevice();
        if(!dev) return 1;
        for(auto family:{Qwen,Mini,Nano}) if(!compare(dev,family)) return 2;
    }
}
