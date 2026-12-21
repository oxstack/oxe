// Compile with -iquote pointing to the Flash build's generated step_source.h.
// Report effective packed-weight throughput, including dispatch and reduction.
// No claim about physical DRAM traffic or cache hit rates.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>

int main(int argc,char **argv) {
    // Compare the production four-column grid to a single register tile.
    bool wide=argc==2 && !strcmp(argv[1],"--tile8");
    bool panels=argc==2 && !strcmp(argv[1],"--panels");
    if(argc!=1 && !wide && !panels) return 1;
    @autoreleasepool {
        const char *src=
#include "step_source.h"
        R"metal(
// One SIMD group owns 32 output channels. Each 32-element weight
// stripe is staged once for all eight-token panels. This intentionally
// rounds activations to half, so it cannot replace the strict verifier.
template<uint Q,uint Panels>
kernel void lab_panel(device const uchar *w,device const float *x,device float *y,
                    constant uint3 &dims,uint row [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half a[Panels][256],b[1024];
    simdgroup_float8x8 c[Panels][4];
    for(uint p=0;p<Panels;++p) for(uint i=0;i<4;++i) c[p][i]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    for(uint k=0;k<dims.x;k+=32) {
        half4 v[8];
        for(uint j=0;j<8;++j) v[j]=unpack4(w,Q,row*32+tid,k+j*4,dims.x);
        half4 l[Panels][2];
        for(uint p=0;p<Panels;++p) {
            uint token=p*8+tid/4;
            for(uint j=0;j<2;++j)
                l[p][j]=token<dims.z ? half4(*(device const float4 *)(x+token*dims.x+k+tid%4*8+4*j)) : half4(0);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for(uint j=0;j<8;++j) *(threadgroup half4 *)(b+j/2*256+tid*8+j%2*4)=v[j];
        for(uint p=0;p<Panels;++p) for(uint j=0;j<2;++j)
            *(threadgroup half4 *)(a[p]+tid*8+j*4)=l[p][j];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for(uint p=0;p<Panels;++p) for(uint j=0;j<4;++j) {
            simdgroup_half8x8 lhs,rhs;
            simdgroup_load(lhs,a[p]+j*8,32);
            for(uint i=0;i<4;++i) {
                simdgroup_load(rhs,b+j*256+i*64,8,ulong2(0),true);
                simdgroup_multiply_accumulate(c[p][i],lhs,rhs,c[p][i]);
            }
        }
    }
    // The lab allocates complete panels, including the last partial one.
    for(uint p=0;p<Panels;++p) for(uint i=0;i<4;++i)
        simdgroup_store(c[p][i],y+p*8*dims.y+row*32+i*8,dims.y);
}
#define LAB_PANEL(Q,P) template [[host_name("panel" #Q "_" #P)]] kernel void lab_panel<Q,P>(device const uchar *,device const float *,device float *,constant uint3 &,uint,uint);
LAB_PANEL(6,1) LAB_PANEL(6,2) LAB_PANEL(6,4)
LAB_PANEL(8,1) LAB_PANEL(8,2) LAB_PANEL(8,4)
#undef LAB_PANEL
// Match the reference's 2048 -> 8192 shapes. Q4_0 and IQ4_NL are
// comparison-only GGUF layouts. The other formats use resident unpack4.
template<uint Q>
kernel void lab_four(device const uchar *w,device const float4 *x,device float *out,
                     constant uint3 &dims,uint row [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
    float sums[8]={};
    for(uint i=lane;i<512;i+=32) {
        uint k=i*4;
        float4 a;
        auto b=w+(row*64+k/32)*18;
        float scale=*((device const half *)b);
        constexpr char lut[]={-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
        for(uint r=0;r<4;++r) {
            int code=(b[2+k%16+r]>>(k%32/16*4))&15;
            a[r]=float(half(scale*(Q==0 ? code-8 : int(lut[code]))));
        }
        for(uint t=0;t<dims.z;++t) sums[t]+=dot(a,x[t*512+i]);
    }
    for(uint t=0;t<dims.z;++t) {
        float v=simd_sum(sums[t]);
        if(!lane) out[t*8192+row]=v;
    }
}
#define LAB(Q) template [[host_name("lab" #Q)]] kernel void lab_four<Q>(device const uchar *,device const float4 *,device float *,constant uint3 &,uint,uint);
LAB(0) LAB(1)
#define PROJECTION(W,Q) template [[host_name("lab" #Q "_" #W)]] kernel void step_mm<W,Q>(device const uchar *,device const float4 *,device float *,constant uint3 &,uint2,uint);
PROJECTION(1,4) PROJECTION(4,4) PROJECTION(8,4)
PROJECTION(8,5)
#undef PROJECTION
#undef LAB

// Comparison paths only. All three change step_mm arithmetic.
// Four SIMD groups partition K and merge partial sums in local memory.
kernel void split_k(device const uchar *w,device const float4 *x,device float *out,
                    constant uint3 &dims,uint row [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float partial[4][8];
    float sums[8]={};
    for(uint i=tid;i<512;i+=128) {
        float4 a=float4(unpack4(w,8,row,i*4,2048));
        for(uint t=0;t<dims.z;++t) sums[t]+=dot(a,x[t*512+i]);
    }
    for(uint t=0;t<dims.z;++t) {
        float v=simd_sum(sums[t]);
        if(tid%32==0) partial[tid/32][t]=v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid<dims.z) out[tid*512+row]=partial[0][tid]+partial[1][tid]+partial[2][tid]+partial[3][tid];
}
// A single 16-row panel uses 8x8 SIMD matrices with half activations.
kernel void short_panel(device const uchar *w,device const float *x,device float *y,
                    constant uint3 &dims,uint2 p [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half a[2048],b[2048];
    matrix_tile<1>(w,x,y,uint4(8,dims),p,tid,tid/2,a,b);
}
// Symmetric Q8 activation scaling per block of 32. Q8_0 weights
// have no bias term, so the Q8_1 scaled sum is unnecessary.
struct Activation { float scale; char4 codes[8]; };
kernel void quantize(device const float *x,device Activation *out,
                     uint block [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    float v=x[block*32+lane];
    float d=simd_max(abs(v))/127.f;
    if(!lane) out[block].scale=d;
    ((device char *)out[block].codes)[lane]=d>0 ? char(rint(v/d)) : 0;
}
kernel void integer8(device const uchar *w,device const Activation *x,device float *out,
                     constant uint3 &dims,uint row [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
    float sums[8]={};
    for(uint k=lane;k<64;k+=32) {
        auto b=w+(row/4*64+k)*136;
        float d=((device const half *)b)[row%4];
        char4 codes[8];
        for(uint i=0;i<8;++i) codes[i]=*(device const char4 *)(b+8+(i/2*4+row%4)*8+i%2*4);
        for(uint t=0;t<dims.z;++t) {
            auto a=x+t*64+k;
            int4 dot4=0;
            for(uint i=0;i<8;++i) dot4+=int4(codes[i])*int4(a->codes[i]);
            sums[t]+=(d*a->scale)*float(dot4.x+dot4.y+dot4.z+dot4.w);
        }
    }
    for(uint t=0;t<dims.z;++t) {
        float v=simd_sum(sums[t]);
        if(!lane) out[t*8192+row]=v;
    }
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
            memset(b.contents,0x21,n);
            return b;
        };
        auto weights=alloc(420u<<20),x=alloc(2<<20),out=alloc((panels ? 32 : 8)<<20),tiles=alloc(27*8*4);
        auto quant=alloc(8*64*36);
        auto pack=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"quantize"] error:&err];
        if(!pack) return 1;
        for(unsigned i=0;i<32*2048;++i) static_cast<float *>(x.contents)[i]=float(int(i%127)-63)/64;
        for(unsigned rows:{1,4,8,16,25}) {
            if(!panels && rows>8) continue;
            for(NSString *kind in @[@"mm8",@"lab0",@"lab1",@"lab4",@"lab5",@"lab6",
                                  @"short_panel",@"integer8",@"small",@"split_k",@"shared",@"mm6",@"expert4",@"expert23",@"expert5"]) {
                if(panels && ![kind isEqual:@"mm8"] && ![kind isEqual:@"mm6"]) continue;
                bool routed=[kind hasPrefix:@"expert"],down=[kind isEqual:@"expert5"];
                bool lab=[kind hasPrefix:@"lab"];
                bool split=[kind isEqual:@"split_k"];
                bool shared=[kind isEqual:@"shared"],small=split || [kind isEqual:@"small"],head=[kind isEqual:@"mm6"];
                bool matrix=[kind isEqual:@"short_panel"],integer=[kind isEqual:@"integer8"];
                unsigned tile=wide ? rows : std::min(rows,4u);
                NSString *name=lab || matrix || integer || split ? kind : routed ? [@"step_" stringByAppendingString:kind] :
                    [NSString stringWithFormat:@"step_%@_%u",kind,tile];
                if(!wide && rows>4 && [kind isEqual:@"mm8"]) name=@"step_q8_wide";
                bool packed=lab && ![kind isEqual:@"lab0"] && ![kind isEqual:@"lab1"];
                if(packed) name=[NSString stringWithFormat:@"%@_%u",[kind isEqual:@"lab6"] ? @"step_mm6" : kind,tile];
                // Production already instantiates the short Q5 K tiles.
                if([kind isEqual:@"lab5"] && tile<=4)
                    name=[NSString stringWithFormat:@"step_mm5_%u",tile];
                if(down && rows<=4) name=@"step_down_small";
                if(panels) name=[NSString stringWithFormat:@"panel%u_%u",head ? 6 : 8,(rows+7)/8];
                auto pipe=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&err];
                if(!pipe) { NSLog(@"%@",err); return 1; }
                unsigned n=head ? 248320 : small || shared ? 512 : 8192;
                unsigned dims[]={2048,n,rows,0};
                unsigned headChannels=tile<=2 ? 8 : tile==4 ? 4 : 2;
                unsigned channels=head ? headChannels : small || shared ? 1 : tile==8 ? 2 : 4;
                // The down-only fixture starts at the down matrix.
                unsigned gate=down ? 0 : 4096*([kind isEqual:@"expert23"] ? 140 : 144);
                unsigned stride=routed ? (down ? 4096*176 : gate*2) : 0;
                // Eight experts, each selected once by every input row.
                for(unsigned i=0;i<8;++i) {
                    auto tile=static_cast<unsigned *>(tiles.contents)+27*i;
                    tile[0]=i*stride;
                    tile[1]=rows;
                    for(unsigned t=0;t<rows;++t) tile[2+t]=8*t+i;
                }
                unsigned bytes=routed ? stride*8 : head ? n*8*210 : n*64*34*(shared ? 2 : 1);
                if(lab) {
                    channels=packed ? ([kind isEqual:@"lab6"] ? headChannels : tile==8 ? 2 : 8) : 1;
                    unsigned block=[kind isEqual:@"lab6"] ? 210 : [kind isEqual:@"lab5"] ? 176 : 144;
                    bytes=n*8*block;
                }
                unsigned copies=(420u<<20)/bytes;
                std::array<double,7> ms;
                for(int sample=-2;sample<7;++sample) {
                    auto cmd=[queue commandBuffer];
                    auto enc=[cmd computeCommandEncoder];
                    [enc setComputePipelineState:pipe];
                    for(unsigned i=0;i<copies;++i) {
                        unsigned offset=i*bytes,j=0;
                        if(integer) {
                            [enc setComputePipelineState:pack];
                            [enc setBuffer:x offset:0 atIndex:0];
                            [enc setBuffer:quant offset:0 atIndex:1];
                            [enc dispatchThreadgroups:MTLSizeMake(rows*64,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
                            [enc setComputePipelineState:pipe];
                        }
                        [enc setBuffer:weights offset:offset atIndex:j++];
                        if(shared) [enc setBuffer:weights offset:offset+bytes/2 atIndex:j++];
                        [enc setBuffer:integer ? quant : x offset:0 atIndex:j++];
                        [enc setBuffer:out offset:0 atIndex:j++];
                        if(routed) {
                            [enc setBuffer:tiles offset:0 atIndex:j++];
                            [enc setBytes:&gate length:4 atIndex:j];
                        } else if(shared) [enc setBytes:&rows length:4 atIndex:j];
                        else [enc setBytes:dims length:16 atIndex:j];
                        bool quad=down && rows<=4;
                        unsigned groups=quad ? 2 : routed && rows>=8 ? 4 : 1;
                        unsigned simds=quad ? 512 : down ? 1024 : 256;
                        MTLSize grid=routed ? MTLSizeMake(simds/groups,8,1) : MTLSizeMake(n/channels,1,1);
                        if(!routed && !split && (!lab || packed))
                            grid=MTLSizeMake((rows+tile-1)/tile,n/channels,1);
                        if(panels) grid=MTLSizeMake(n/32,1,1);
                        if(matrix || integer) grid=MTLSizeMake(matrix ? n/64 : n,1,1);
                        [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(matrix || split ? 128 : 32*groups,1,1)];
                    }
                    [enc endEncoding];
                    [cmd commit];
                    [cmd waitUntilCompleted];
                    if(cmd.status!=MTLCommandBufferStatusCompleted) return 2;
                    if(sample>=0) ms[sample]=(cmd.GPUEndTime-cmd.GPUStartTime)*1000/copies;
                }
                if(panels) {
                    // Every packed byte is 0x21. Decode this fixture independently
                    // and check every output, including zero-padded token rows.
                    __fp16 scale;
                    memcpy(&scale,weights.contents,sizeof(scale));
                    auto input=static_cast<const float *>(x.contents);
                    auto output=static_cast<const float *>(out.contents);
                    for(unsigned t=0;t<(rows+7)/8*8;++t) {
                        double expected=0,magnitude=0;
                        for(unsigned k=0;t<rows && k<2048;++k) {
                            int lo=(0x21>>(k/64%2*4))&15;
                            int hi=(0x21>>(k/32%4*2))&3;
                            int code=head ? lo+16*hi-32 : 1;
                            auto w=static_cast<__fp16>(float(scale)*33*code);
                            double term=double(w)*input[t*2048+k];
                            expected+=term;
                            magnitude+=std::abs(term);
                        }
                        // Allow FP32 accumulation error on cancellation-heavy
                        // dots. A padded row must still produce exactly zero.
                        for(unsigned i=0;i<n;++i) {
                            if(!(std::abs(output[t*n+i]-expected)<=2.e-6*magnitude)) {
                                fprintf(stderr,"panel mismatch at row %u column %u\n",t,i);
                                return 3;
                            }
                        }
                    }
                }
                std::sort(ms.begin(),ms.end());
                printf("%u %s %u %.6f %.2f\n",rows,(panels ? name : kind).UTF8String,bytes,ms[3],bytes/ms[3]/1e6);
            }
        }
    }
}
