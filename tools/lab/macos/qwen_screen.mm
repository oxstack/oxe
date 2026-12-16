// Diagnostic only. Input is the resident R8 head, eight FP32 head inputs
// and their eight full logit rows, in that order. Never publish sparse
// results to a verifier expecting the full vocabulary.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>

int main(int argc,char **argv) {
    @autoreleasepool {
        if(argc!=2) return 1;
        const char *src=
#include "step_source.h"
        R"metal(
// R8 stores bits 0..3 and 4..5 separately. Mask bits 0..1 before
// conversion. Half rounding is monotone, even for negative scales.
// Evaluate both ends in the exact lane order of step_mm. Pad for FP32
// rounding by 2^-14 times the sum of absolute envelope terms (well
// over 2*gamma(64) for a dot4, 16 additions and a 32-lane reduction).
kernel void envelope(device const uchar *w,device const float4 *x,device float2 *bounds,
                     uint2 p [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    uint r=p.x%8;
    float lower=0,upper=0,mag=0;
    for(uint stripe=lane*2;stripe<512;stripe+=64) for(uint i=stripe;i<stripe+2;++i) {
        uint k=i*4,j=k%256/8;
        auto b=w+(p.x/8*8+k/256)*1680;
        uint a=*(device const uint *)(b+k%8+144+(j/16*8+j%8)*64+r*8);
        uint h=*(device const uint *)(b+k%8+1168+(j/16*4+j%4)*64+r*8);
        uint bits=((a>>(j/8%2*4))&0x0c0c0c0cu)|(((h>>(j/4%4*2))&0x03030303u)<<4);
        float4 base=float4(as_type<uchar4>(bits))-32.f;
        float scale=float(((device const half *)b)[r])*char(b[16+j/2*8+r]);
        float4 v=x[p.y*512+i];
        float4 l=float4(half4(scale*base))*v;
        float4 u=float4(half4(scale*(base+3.f)))*v;
        lower+=dot(min(l,u),float4(1));
        upper+=dot(max(l,u),float4(1));
        mag+=dot(max(abs(l),abs(u)),float4(1));
    }
    float slack=simd_sum(mag)*0x1p-14f+1.e-30f;
    float2 interval=float2(simd_sum(lower)-slack,simd_sum(upper)+slack);
    if(!lane) bounds[p.y*248320+p.x]=all(isfinite(interval)) ? interval : float2(-INFINITY,INFINITY);
}
inline float exact_row(device const uchar *w,device const float4 *x,uint row,uint lane) {
    float sum=0;
    for(uint j=lane*2;j<512;j+=64) for(uint h=0;h<2;++h)
        sum+=dot(float4(unpack4(w,6,row,(j+h)*4,2048)),x[j+h]);
    return simd_sum(sum);
}
// The midpoint is a heuristic only. Recompute its winner exactly to
// obtain a much tighter lower bound on the true maximum. A weak pivot
// simply costs more refinement work. Recheck the actual draft as well.
kernel void threshold(device const float2 *bounds,device float2 *cut,
                      device const uchar *w,device const float4 *x,device const uint *draft,
                      uint t [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float best[8];
    threadgroup uint index[8];
    float v=-INFINITY;
    uint id=0;
    for(uint i=tid;i<248320;i+=256) {
        float2 b=bounds[t*248320+i];
        float score=b.x+b.y;
        if(score>v) { v=score; id=i; }
    }
    float peak=simd_max(v);
    uint winner=simd_min(v==peak ? id : UINT_MAX);
    if(tid%32==0) { best[tid/32]=peak; index[tid/32]=winner; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid<32) {
        uint group=0;
        for(uint j=1;j<8;++j) if(best[j]>best[group]) group=j;
        float pivot=exact_row(w,x+t*512,index[group],tid);
        float watched=exact_row(w,x+t*512,draft[t+1],tid);
        if(!tid) cut[t]=float2(isfinite(pivot) ? pivot : -INFINITY,watched);
    }
}
// Drop a suffix only when another exact logit strictly beats the draft.
// Equal scores are unresolved and must stay reachable.
kernel void reachable(device const float2 *cut,device uint *limit,
                      constant uint &rows,uint tid [[thread_position_in_grid]]) {
    if(tid) return;
    uint n=rows;
    for(uint t=0;t+1<rows;++t) {
        if(cut[t].y<cut[t].x) {
            n=t+1;
            break;
        }
    }
    limit[0]=n;
}
kernel void refine(device const uchar *w,device const float4 *x,device const float2 *bounds,
                   device const float2 *cut,device float *y,device const uint *limit,
                   uint2 p [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    if(p.y>=limit[0]) return;
    uint index=p.y*248320+p.x;
    if(bounds[index].y<cut[p.y].x) {
        if(!lane) y[index]=-INFINITY;
        return;
    }
    float sum=exact_row(w,x+p.y*512,p.x,lane);
    if(!lane) y[index]=sum;
}
)metal";
        auto dev=MTLCreateSystemDefaultDevice();
        auto queue=[dev newCommandQueue];
        auto opt=[MTLCompileOptions new];
        opt.mathMode=MTLMathModeSafe;
        opt.mathFloatingPointFunctions=MTLMathFloatingPointFunctionsPrecise;
        NSError *err=nil;
        auto lib=[dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:opt error:&err];
        if(!lib) { NSLog(@"%@",err); return 1; }
        auto alloc=[&](size_t n) {
            auto b=[dev newBufferWithLength:n options:MTLResourceStorageModeShared];
            if(!b) abort();
            return b;
        };
        constexpr unsigned vocab=248320;
        auto w=alloc(417177600),x=alloc(8*2048*4),ref=alloc(8*vocab*4);
        auto bounds=alloc(8*vocab*8),cut=alloc(64),y=alloc(8*vocab*4);
        FILE *f=fopen(argv[1],"rb");
        if(!f) return 2;
        for(auto b:{w,x,ref}) if(fread(b.contents,1,b.length,f)!=b.length) return 2;
        fclose(f);
        auto pipeline=[&](NSString *name) {
            auto p=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:nil];
            if(!p || p.threadExecutionWidth!=32) abort();
            return p;
        };
        auto screen=pipeline(@"envelope"),reduce=pipeline(@"threshold"),exact=pipeline(@"refine");
        auto prune=pipeline(@"reachable");
        auto draft=alloc(9*4),limit=alloc(4);
        // The fixed checkpoint test feeds IDs 196 through 203.
        for(unsigned i=0;i<9;++i) static_cast<unsigned *>(draft.contents)[i]=i<8 ? 196+i : 0;
        for(unsigned rows:{1,4,8}) for(bool linear:{false,true}) {
            *static_cast<unsigned *>(limit.contents)=rows;
            std::array<double,7> ms;
            for(int i=-2;i<7;++i) {
                auto cmd=[queue commandBuffer];
                auto enc=[cmd computeCommandEncoder];
                auto run=[&](id<MTLComputePipelineState> p,std::initializer_list<id<MTLBuffer>> args) {
                    [enc setComputePipelineState:p];
                    unsigned j=0;
                    for(auto b:args) [enc setBuffer:b offset:0 atIndex:j++];
                    [enc dispatchThreadgroups:p==reduce ? MTLSizeMake(rows,1,1) : MTLSizeMake(vocab,rows,1)
                        threadsPerThreadgroup:MTLSizeMake(p==reduce ? 256 : 32,1,1)];
                };
                run(screen,{w,x,bounds});
                run(reduce,{bounds,cut,w,x,draft});
                if(linear) {
                    [enc setComputePipelineState:prune];
                    unsigned j=0;
                    for(auto b:{cut,limit}) [enc setBuffer:b offset:0 atIndex:j++];
                    [enc setBytes:&rows length:4 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
                }
                run(exact,{w,x,bounds,cut,y,limit});
                [enc endEncoding];
                [cmd commit];
                [cmd waitUntilCompleted];
                if(cmd.status!=MTLCommandBufferStatusCompleted) return 3;
                if(i>=0) ms[i]=(cmd.GPUEndTime-cmd.GPUStartTime)*1000;
            }
            std::sort(ms.begin(),ms.end());
            auto limits=static_cast<float *>(bounds.contents);
            unsigned kept=0,n=*static_cast<unsigned *>(limit.contents);
            if(!n || n>rows || (!linear && n!=rows)) return 7;
            for(unsigned t=0;t<rows;++t) {
                auto a=static_cast<float *>(ref.contents)+t*vocab;
                auto b=static_cast<float *>(y.contents)+t*vocab;
                for(unsigned j=0;j<vocab;++j) {
                    auto pair=limits+2*(t*vocab+j);
                    if(!std::isfinite(a[j]) || !(pair[0]<=a[j] && a[j]<=pair[1])) return 4;
                    if(t>=n || b[j]==-INFINITY) continue;
                    if(a[j]!=b[j]) return 5;
                    ++kept;
                }
                auto winner=std::max_element(a,a+vocab)-a;
                if(t<n && winner!=std::max_element(b,b+vocab)-b) return 6;
                if(t+1==n && n<rows && winner==197+t) return 8;
            }
            printf("%u %d %u %u %u %.6f\n",rows,linear,n,kept,rows*vocab,ms[3]);
        }
    }
}
