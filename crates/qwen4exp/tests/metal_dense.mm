#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cassert>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>
#include "repack_subset.cpp"

// Dyadic fixture. All dequantized values fit half exactly, and even the
// absolute sum of products fits 24 significant bits. Thus both panel and
// step must match independent double dots exactly, regardless of order.
void check_dense(id<MTLDevice> dev,id<MTLLibrary> lib,bool panel) {
    auto queue=[dev newCommandQueue];
    auto alloc=[&](unsigned bytes) {
        auto b=[dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        assert(b);
        return b;
    };
    constexpr unsigned k=2048,n=64;
    std::mt19937 rng(917);
    // Also exercise rounding-sensitive step inputs. The single-row kernel
    // is the replay oracle for every row in every multi-row dispatch.
    for(unsigned q:{3,4,40}) for(bool exact:{true,false}) {
        if(panel && !exact) continue;
        unsigned block=q==3 ? 110 : 144;
        auto w=alloc(n*k/256*block),x=alloc(25*k*4),y=alloc(65*n*4);
        auto weights=static_cast<unsigned char *>(w.contents);
        auto input=static_cast<float *>(x.contents);
        auto output=static_cast<float *>(y.contents);
        std::vector<float> decoded(n*k),reference(25*n);
        for(unsigned r=0;r<n;r+=8) for(unsigned j=0;j<k;j+=256) {
            alignas(16) unsigned char raw[8*144];
            for(auto &v:raw) v=rng();
            for(unsigned h=0;h<8;++h) {
                auto b=raw+h*block;
                auto row=decoded.data()+(r+h)*k+j;
                auto scale=[&](unsigned off,float v) {
                    __fp16 d=exact ? v : v*0.913f;
                    memcpy(b+off,&d,2);
                };
                if(q==3) {
                    scale(108,(int(h)-4)/4096.f);
                    dequantize_row_q3_K((block_q3_K *)b,row,256);
                } else if(q==4) {
                    scale(0,1.f/8192); scale(2,1.f/4096);
                    dequantize_row_q4_K((block_q4_K *)b,row,256);
                } else {
                    for(unsigned i=0;i<256;++i) {
                        if(i%32==0) scale(i/32*18,1.f/128);
                        int code=(b[i/32*18+2+i%16]>>(i%32/16*4))&15;
                        __fp16 d;
                        memcpy(&d,b+i/32*18,2);
                        row[i]=(code-8)*float(d);
                    }
                }
                if(q!=4) memcpy(weights+((r+h)*k+j)/256*block,b,block);
            }
            if(q==4) {
                auto packed=make_block_q4_Kx8((block_q4_K *)raw,8);
                memcpy(weights+(r*k+j*8)/256*block,&packed,sizeof(packed));
            }
        }
        for(unsigned i=0;i<25*k;++i) input[i]=(int(rng()%9)-4)/(exact ? 32.f : 33.f);
        for(unsigned i=0;i<25*n;++i) {
            double sum=0;
            for(unsigned j=0;j<k;++j) sum+=double(input[i/n*k+j])*decoded[i%n*k+j];
            reference[i]=float(sum);
            if(exact) assert(reference[i]==sum);
        }
        auto singles=alloc(25*n*4);
        if(!exact) {
            auto name=[NSString stringWithFormat:@"step_mm%u_1",q];
            auto pipe=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:nil];
            assert(pipe);
            auto cmd=[queue commandBuffer];
            auto enc=[cmd computeCommandEncoder];
            [enc setComputePipelineState:pipe];
            [enc setBuffer:w offset:0 atIndex:0];
            unsigned dims[]={k,n,1,0};
            [enc setBytes:dims length:16 atIndex:3];
            for(unsigned t=0;t<25;++t) {
                [enc setBuffer:x offset:t*k*4 atIndex:1];
                [enc setBuffer:singles offset:t*n*4 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            }
            [enc endEncoding];
            [cmd commit]; [cmd waitUntilCompleted];
            assert(cmd.status==MTLCommandBufferStatusCompleted);
        }
        for(unsigned rows=1;rows<=25;++rows) @autoreleasepool {
            unsigned tile=rows<=4 ? rows : rows<=8 ? 8 : rows<=16 ? 16 : 25;
            NSString *name=panel ? [NSString stringWithFormat:@"panel%u",q] :
                                   [NSString stringWithFormat:@"step_mm%u_%u",q,tile];
            auto pipe=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:nil];
            assert(pipe);
            memset(y.contents,0xff,y.length);
            auto cmd=[queue commandBuffer];
            auto enc=[cmd computeCommandEncoder];
            [enc setComputePipelineState:pipe];
            [enc setBuffer:w offset:0 atIndex:0];
            [enc setBuffer:x offset:0 atIndex:1];
            [enc setBuffer:y offset:0 atIndex:2];
            unsigned stepDims[]={k,n,rows,0},panelDims[]={q,k,n,rows};
            [enc setBytes:(panel ? panelDims : stepDims) length:16 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(panel ? 1 : n,1,1)
                 threadsPerThreadgroup:MTLSizeMake(panel ? 128 : 32,1,1)];
            [enc endEncoding];
            [cmd commit]; [cmd waitUntilCompleted];
            assert(cmd.status==MTLCommandBufferStatusCompleted);
            if(!exact) assert(!memcmp(output,singles.contents,rows*n*4));
            for(unsigned i=0;i<rows*n;++i) {
                if(exact) assert(output[i]==reference[i]);
                else assert(std::abs(output[i]-reference[i])<2.e-6f);
            }
            for(unsigned i=(panel ? 64 : rows)*n;i<65*n;++i) assert(std::isnan(output[i]));
        }
        printf("dense %u %s widths 1..25 exact vs %s\n",q,panel ? "panel" : "step",
               exact ? "raw double dots" : "single rows");
    }
}
