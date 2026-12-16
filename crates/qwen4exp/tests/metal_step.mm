#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cassert>
#include <cstring>
#include <initializer_list>
#include <random>

// Compare journal replay against the direct Metal recurrence, including
// rejected suffixes. Check exact sparse selection with deliberately tied
// scores, across the first sparse pool and at maximum supported context.
int main() {
    @autoreleasepool {
        const char *src=
#include "step_source.h"
        ;
        auto dev=MTLCreateSystemDefaultDevice();
        auto queue=[dev newCommandQueue];
        auto opt=[MTLCompileOptions new];
        opt.mathMode=MTLMathModeSafe;
        opt.mathFloatingPointFunctions=MTLMathFloatingPointFunctionsPrecise;
        NSError *err=nil;
        auto lib=[dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:opt error:&err];
        if(!lib) { NSLog(@"%@",err); return 1; }
        using Buffer=id<MTLBuffer>;
        auto buffer=[&](size_t words) {
            auto b=[dev newBufferWithLength:words*4 options:MTLResourceStorageModeShared];
            assert(b);
            return b;
        };
        auto run=[&](NSString *name,std::initializer_list<Buffer> args,unsigned a,unsigned b=0) {
            auto fn=[lib newFunctionWithName:name];
            auto pipeline=[dev newComputePipelineStateWithFunction:fn error:nil];
            assert(pipeline);
            auto cmd=[queue commandBuffer];
            auto enc=[cmd computeCommandEncoder];
            [enc setComputePipelineState:pipeline];
            unsigned i=0;
            for(auto buf:args) [enc setBuffer:buf offset:0 atIndex:i++];
            unsigned dims[]={a,b};
            [enc setBytes:dims length:8 atIndex:i];
            if([name isEqualToString:@"step_indices"])
                [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            else
                [enc dispatchThreadgroups:MTLSizeMake(64,32,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            assert(cmd.status==MTLCommandBufferStatusCompleted);
        };
        auto q=buffer(25*2048),k=buffer(25*2048),v=buffer(25*4096),g=buffer(25*64);
        auto state=buffer(524288),ref=buffer(524288),initial=buffer(524288);
        auto y=buffer(25*4096),expected=buffer(25*4096),delta=buffer(25*4096);
        std::mt19937 rng(42);
        for(auto data:{q,k,v,initial,g}) {
            auto x=static_cast<float *>(data.contents);
            for(unsigned i=0;i<data.length/4;++i)
                x[i]=data==g ? (i%2 ? .6f : .99f) : (int(rng()%2001)-1000)*.0001f;
        }
        for(unsigned n=1;n<=25;++n) {
            memcpy(state.contents,initial.contents,state.length);
            memcpy(ref.contents,initial.contents,ref.length);
            run(@"step_gdn",{q,k,v,g,state,y,delta,k,delta,g},0,n);
            assert(!memcmp(state.contents,initial.contents,state.length));
            run(@"gdn_prefill",{q,k,v,g,ref,expected},n);
            assert(!memcmp(y.contents,expected.contents,n*4096*4));
            unsigned keep=(n+1)/2;
            memcpy(ref.contents,initial.contents,ref.length);
            run(@"gdn_prefill",{q,k,v,g,ref,expected},keep);
            run(@"step_gdn",{q,k,v,g,state,y,expected,k,delta,g},keep,1);
            assert(!memcmp(state.contents,ref.contents,state.length));
        }
        auto pk=buffer(16384*64),mask=buffer(2052),scores=buffer(16384);
        auto keys=static_cast<__fp16 *>(pk.contents);
        memset(q.contents,0,q.length);
        static_cast<float *>(q.contents)[0]=1.f;
        for(unsigned i=0;i<16384;++i) keys[128*i]=i%3==1 ? 2 : 1;
        for(unsigned n:{1,2048,2051,2052,6145,16387,65536}) {
            run(@"step_indices",{q,pk,mask,scores},n-1);
            auto ids=static_cast<unsigned *>(mask.contents);
            unsigned pools=n/4, count=0, high=(pools+1)/3;
            unsigned ties=high>=512 ? 0 : 512-high;
            for(unsigned i=0;i<pools && count<2048;++i) {
                if(i%3!=1) {
                    if(!ties) continue;
                    --ties;
                }
                for(unsigned j=0;j<4;++j) { ++count; assert(ids[count]==4*i+j); }
            }
            for(unsigned j=0;j<n%4;++j) { ++count; assert(ids[count]==4*pools+j); }
            assert(ids[0]==count);
        }
        puts("25 GDN replay widths and 7 QSA contexts passed");
    }
}
