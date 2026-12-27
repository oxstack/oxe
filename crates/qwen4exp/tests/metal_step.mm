#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <random>
#include <vector>
#include "metal_dense.mm"
#include "planes.mm"
#include "../csrc/step_policy.h"
#include "../csrc/view_budget.h"

static void check_step_policy() {
    // The expert pool is shared by two queues. An independent caller
    // must see both charges and can retry once the prefill views drop.
    ViewBudget pool, step, independent;
    assert(pool.claim(60,85));
    assert(step.claim(15,85));
    {
        ViewBudget prefill;
        assert(prefill.claim(10,85));
        assert(!independent.claim(1,85));
    }
    assert(independent.claim(10,85));
    pool.release();
    assert(!pool.claim(UINT64_MAX,85));
    assert(pool.claim(60,85));

    static_assert(step_async_l0(nullptr) && step_async_l0("1"));
    static_assert(!step_async_l0("0") && !step_async_l0("off"));
    static_assert(!step_async_l0("") && !step_async_l0("10"));
    assert(step_split_layer(true,false,true)==1);
    assert(step_split_layer(true,false,false)==1);
    assert(step_split_layer(true,true,true)==3);
    assert(step_split_layer(false,false,true)==3);
    assert(step_split_layer(false,false,false)==40);
    int32_t ids[]={1,2,3,4,5,6,7}, win[]={9,9};
    assert(!step_tail(7,nullptr,ids,win));
    win[0]=2;
    assert(!step_tail(7,nullptr,ids,win));
    win[1]=3;
    assert(step_tail(7,nullptr,ids,win)==0x7c);
    int32_t parents[]={-1,0,0,1,2,1,4};
    win[0]=3;
    assert(step_tail(7,parents,ids,win)==0x54);
    ids[1]=3; // Same ID, earlier sibling wins.
    assert(!step_tail(7,parents,ids,win));
    win[1]=6;
    assert(step_tail(7,parents,ids,win)==0x20);
}

// Compare journal replay against the direct Metal recurrence, including
// rejected suffixes. Check exact sparse selection with deliberately tied
// scores, across the first sparse pool and at maximum supported context.
int main(int argc,char **argv) {
    check_step_policy();
    bool full=argc==2 && !strcmp(argv[1],"--full-head");
    for(unsigned mode:{0u,1u,2u,3u}) @autoreleasepool {
        bool moe=mode==3, routed=mode==1, tilesEnabled=mode==2;
        const char *src=
#include "step_source.h"
        R"metal(
// Compare the vector loads against the original unpacker independently
// of the routed kernel. Cover every row, stripe and high-bit position.
kernel void check_stripes(device const uchar *w,device uint *errors,
                          constant uint &q,uint i [[thread_position_in_grid]]) {
    uint width=q==5 ? 512 : 2048;
    uint row=i/(width/8), k=i*8%width;
    half4 v[2];
    if(q==23) {
        half4 pair[2][2];
        step_r4_pair(w,row,k,pair);
        for(uint h=0;h<2;++h) v[h]=pair[row/2%2][h];
    } else if(q==4) step_stripe<4>(w,row,k,width,v);
    else step_stripe<5>(w,row,k,width,v);
    uint mismatch=0;
    for(uint h=0;h<2;++h)
        mismatch|=any(as_type<ushort4>(v[h])!=as_type<ushort4>(unpack4(w,q,row,k+4*h,width)));
    if(q==4 || q==5) {
        half4 pair[2][2];
        if(q==4) step_pair<4>(w,row&~1u,k,width,pair);
        else step_pair<5>(w,row&~1u,k,width,pair);
        for(uint h=0;h<2;++h)
            mismatch|=any(as_type<ushort4>(pair[row%2][h])!=as_type<ushort4>(v[h]));
    }
    errors[i]=mismatch;
}
)metal";
        auto dev=MTLCreateSystemDefaultDevice();
        auto queue=[dev newCommandQueue];
        auto opt=[MTLCompileOptions new];
        opt.preprocessorMacros=moe ? @{@"QWEN_MOE_TILES": @1} : routed ? @{@"QWEN_ROUTED": @1} :
            tilesEnabled ? @{@"QWEN_STEP_TILES": @1} : @{@"QWEN_SLAB_PREFILL": @1};
        opt.mathMode=MTLMathModeSafe;
        opt.mathFloatingPointFunctions=MTLMathFloatingPointFunctionsPrecise;
        NSError *err=nil;
        auto lib=[dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:opt error:&err];
        if(!lib) { NSLog(@"%@",err); return 1; }
        if(argc==2 && !strcmp(argv[1],"--planes")) { check_planes(dev,lib,queue); return 0; }
        check_dense(dev,lib,false);
        using Buffer=id<MTLBuffer>;
        auto buffer=[&](size_t words) {
            auto b=[dev newBufferWithLength:words*4 options:MTLResourceStorageModeShared];
            assert(b);
            return b;
        };
        // Compare the split and original online softmax, including the
        // last partially populated key tile and non-contiguous tree masks.
        {
            constexpr unsigned counts[]={1,31,32,33,129,160,511,1024,2048,2051};
            constexpr unsigned rows=std::size(counts), n=rows*4096;
            auto query=buffer(n), mask=buffer(rows*2052), ref=buffer(n), out=buffer(n);
            auto gate=buffer(n*2);
            auto k=buffer(2051*16*34/4), v=buffer(2051*16*34/4), tiles=buffer(rows*2*260*64);
            std::mt19937 random(701);
            for(unsigned i=0;i<n;++i)
                static_cast<float *>(query.contents)[i]=float(int(random()%201)-100)/57.f;
            for(unsigned i=0;i<2*n;++i)
                static_cast<float *>(gate.contents)[i]=float(int(random()%201)-100)/17.f;
            for(Buffer b:{k,v}) for(unsigned i=0;i<2051*16;++i) {
                auto block=static_cast<int8_t *>(b.contents)+34*i;
                __fp16 scale=float(random()%100)/4096.f;
                memcpy(block,&scale,2);
                for(unsigned j=2;j<34;++j) block[j]=int(random()%255)-127;
            }
            for(unsigned t=0;t<rows;++t) {
                auto m=static_cast<unsigned *>(mask.contents)+t*2052;
                m[0]=counts[t];
                for(unsigned j=0;j<counts[t];++j) m[1+j]=(j*17+t)%2051;
            }
            auto cmd=[queue commandBuffer];
            auto enc=[cmd computeCommandEncoder];
            auto launch=[&](NSString *name,std::initializer_list<Buffer> args,unsigned x,unsigned y) {
                auto pipe=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:nil];
                assert(pipe);
                [enc setComputePipelineState:pipe];
                unsigned i=0;
                for(auto b:args) [enc setBuffer:b offset:0 atIndex:i++];
                unsigned shape[]={2052,16,8,0};
                if([name isEqualToString:@"qsa"]) [enc setBytes:shape length:16 atIndex:i];
                [enc dispatchThreadgroups:MTLSizeMake(x,y,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            };
            launch(@"qsa",{query,k,v,mask,ref},2,rows);
            launch(@"qsa_gate",{ref,gate},n/32,1);
            launch(@"step_qk",{query,k,mask,tiles},260,2*rows);
            launch(@"step_pv",{tiles,v,mask,gate,out},8,2*rows);
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            assert(cmd.status==MTLCommandBufferStatusCompleted);
            assert(!memcmp(ref.contents,out.contents,n*4));
        }
        // Compare fused current-row reconstruction against a second
        // dispatch reading the actual Q8 blocks, including a zero block.
        {
            constexpr unsigned blocks=128, n=32*blocks;
            Buffer x=buffer(n), cache=buffer(blocks*34/4), baseline=buffer(blocks*34/4);
            Buffer original=buffer(n/2), current=buffer(n/2), prior=buffer(n/2);
            std::mt19937 rng(42);
            for(unsigned i=0;i<n;++i)
                ((float *)x.contents)[i]=i<32 ? 0.f : float(int(rng()%65536)-32768)/997.f;
            auto cmd=[queue commandBuffer];
            auto enc=[cmd computeCommandEncoder];
            for(NSString *name in @[@"qsa_cache",@"qsa_cache_self",@"qsa_prefix"]) {
                auto fn=[lib newFunctionWithName:name];
                auto pipe=[dev newComputePipelineStateWithFunction:fn error:nil];
                assert(pipe);
                [enc setComputePipelineState:pipe];
                if([name isEqualToString:@"qsa_prefix"]) {
                    [enc setBuffer:cache offset:0 atIndex:0];
                    [enc setBuffer:prior offset:0 atIndex:1];
                } else {
                    bool fused=[name isEqualToString:@"qsa_cache_self"];
                    [enc setBuffer:x offset:0 atIndex:0];
                    [enc setBuffer:fused ? cache : baseline offset:0 atIndex:1];
                    [enc setBuffer:fused ? current : original offset:0 atIndex:2];
                }
                [enc dispatchThreadgroups:MTLSizeMake(blocks,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            }
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            assert(cmd.status==MTLCommandBufferStatusCompleted);
            assert(!memcmp(cache.contents,baseline.contents,cache.length));
            assert(!memcmp(current.contents,prior.contents,current.length));
            assert(memcmp(current.contents,original.contents,current.length));
            // Independently decode the wire bytes. A shared mistake in
            // qsa_restore would also affect the prefix dispatch above.
            auto bytes=static_cast<const int8_t *>(cache.contents);
            auto staged=static_cast<const __fp16 *>(current.contents);
            for(unsigned block=0;block<blocks;++block) {
                __fp16 scale;
                memcpy(&scale,bytes+34*block,sizeof(scale));
                for(unsigned lane=0;lane<32;++lane) {
                    __fp16 expected=float(bytes[34*block+2+lane])*float(scale);
                    assert(!memcmp(&expected,staged+32*block+lane,sizeof(expected)));
                }
            }
        }
        // Both tiled kernels preserve all 256 router scores, including partial
        // four-token tiles. Guard the first row beyond the logical extent.
        {
            constexpr unsigned k=2048,n=256;
            Buffer w=buffer(k*n), x=buffer(k*8), ref=buffer(n*9), out=buffer(n*9);
            std::mt19937 random(147);
            for(Buffer b:{w,x}) for(unsigned i=0;i<b.length/4;++i)
                ((float *)b.contents)[i]=float(int(random()%2001)-1000)/997.f;
            for(unsigned rows=4;rows<=8;++rows) {
                auto cmd=[queue commandBuffer];
                auto enc=[cmd computeCommandEncoder];
                for(bool tiled:{false,true}) {
                    bool step=tiled && rows==4;
                    auto fn=[lib newFunctionWithName:step ? @"step_scores4" : tiled ? @"expert_scores4" : @"expert_scores"];
                    auto pipe=[dev newComputePipelineStateWithFunction:fn error:nil];
                    assert(pipe);
                    [enc setComputePipelineState:pipe];
                    [enc setBuffer:x offset:0 atIndex:0];
                    [enc setBuffer:w offset:0 atIndex:1];
                    [enc setBuffer:tiled ? out : ref offset:0 atIndex:2];
                    if(tiled && !step) [enc setBytes:&rows length:4 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(step ? 256 : tiled ? 64 : 32,tiled ? (rows+3)/4 : rows,1)
                         threadsPerThreadgroup:MTLSizeMake(32,1,1)];
                }
                [enc endEncoding];
                memset(ref.contents,0xa5,ref.length);
                memset(out.contents,0xa5,out.length);
                [cmd commit];
                [cmd waitUntilCompleted];
                assert(cmd.status==MTLCommandBufferStatusCompleted);
                assert(!memcmp(ref.contents,out.contents,out.length));
            }
        }
        // Compare packed Q5_K panels with expand5's scalar unpack4 path.
        // Randomize every code bit and use finite, nonuniform block scales.
        {
            constexpr unsigned k=512,n=128,rows=64;
            Buffer w=buffer(k*n/256*176/4), x=buffer(k*rows), packed=buffer(n*k/2);
            Buffer ref=buffer(rows*n), out=buffer(rows*n);
            std::mt19937 random(831);
            auto bytes=static_cast<uint8_t *>(w.contents);
            for(unsigned i=0;i<w.length;++i) bytes[i]=random();
            for(unsigned i=0;i<w.length;i+=1408) for(unsigned j=0;j<16;++j)
                ((__fp16 *)(bytes+i))[j]=float(random()%100+1)/8192.f;
            for(unsigned i=0;i<rows*k;++i) ((float *)x.contents)[i]=float(int(random()%201)-100)/89.f;
            auto cmd=[queue commandBuffer];
            auto enc=[cmd computeCommandEncoder];
            unsigned shape[]={5,k,n,rows};
            auto launch=[&](NSString *name,std::initializer_list<Buffer> args,unsigned height) {
                auto fn=[lib newFunctionWithName:name];
                auto pipe=[dev newComputePipelineStateWithFunction:fn error:nil];
                assert(pipe);
                [enc setComputePipelineState:pipe];
                unsigned i=0;
                for(auto b:args) [enc setBuffer:b offset:0 atIndex:i++];
                [enc setBytes:shape length:sizeof(shape) atIndex:i];
                [enc dispatchThreadgroups:MTLSizeMake(n/64,height,1)
                     threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            };
            launch(@"expand5",{w,packed},k/32);
            launch(@"panel16",{packed,x,ref},1);
            launch(@"panel5",{w,x,out},1);
            Buffer direct=buffer(rows*n);
            launch(@"slab16",{packed,x,direct},1);
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            assert(cmd.status==MTLCommandBufferStatusCompleted);
            assert(!memcmp(ref.contents,out.contents,out.length));
            assert(!memcmp(ref.contents,direct.contents,direct.length));
        }
        // Short Q8 projection must agree bitwise with the padded panel,
        // including the final partial tile of the restart suffix.
        for(unsigned rows : {24u,25u,31u,32u}) {
            constexpr unsigned k=256,n=128;
            Buffer w=buffer(k*n/32*34/4), x=buffer(k*rows);
            Buffer ref=buffer(64*n), out=buffer(32*n);
            std::mt19937 random(rows);
            for(unsigned i=0;i<w.length;i++) ((uint8_t *)w.contents)[i]=random()%56;
            for(unsigned i=0;i<rows*k;i++) ((float *)x.contents)[i]=float(int(random()%201)-100);
            for(bool small : {false,true}) {
                auto fn=[lib newFunctionWithName:small ? @"qwen_short8" : @"panel8"];
                auto pipeline=[dev newComputePipelineStateWithFunction:fn error:nil];
                assert(pipeline);
                auto cmd=[queue commandBuffer];
                auto enc=[cmd computeCommandEncoder];
                [enc setComputePipelineState:pipeline];
                [enc setBuffer:w offset:0 atIndex:0];
                [enc setBuffer:x offset:0 atIndex:1];
                [enc setBuffer:small ? out : ref offset:0 atIndex:2];
                unsigned shape[]={8,k,n,rows};
                [enc setBytes:shape length:16 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(small ? n/16 : n/64,small ? 2 : 1,1)
                    threadsPerThreadgroup:MTLSizeMake(small ? 32 : 128,1,1)];
                [enc endEncoding];
                [cmd commit];
                [cmd waitUntilCompleted];
                assert(cmd.status==MTLCommandBufferStatusCompleted);
            }
            assert(!memcmp(ref.contents,out.contents,rows*n*4));
        }
        auto run=[&](NSString *name,std::initializer_list<Buffer> args,unsigned a,unsigned b=0,
                     unsigned groups=1,unsigned rows=1) {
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
            if([name isEqualToString:@"recurrent_conv"])
                [enc dispatchThreadgroups:MTLSizeMake(64,b,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            else if([name isEqualToString:@"step_pool_scores"] || [name isEqualToString:@"step_indices"])
                [enc dispatchThreadgroups:MTLSizeMake(groups,rows,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            else if([name isEqualToString:@"qsa_pool"] || [name isEqualToString:@"qsa_tail"]) {
                unsigned groups=[name isEqualToString:@"qsa_tail"] ? 32 : (a%4+b)/4;
                [enc dispatchThreadgroups:MTLSizeMake(groups,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            } else
                [enc dispatchThreadgroups:MTLSizeMake(64,32,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            assert(cmd.status==MTLCommandBufferStatusCompleted);
        };
        // Exercise exact head replay with deterministic packed weights.
        // The zero activation forces a lowest-ID tie across every stripe.
        for(unsigned fmt:{5u,6u,8u}) @autoreleasepool {
            constexpr unsigned k=2048;
            unsigned n=full ? 248320 : 1024;
            unsigned block=fmt==5 ? 1408 : fmt==6 ? 1680 : 136;
            auto w=buffer(n*(fmt==8 ? 16 : 1)*block/4),x=buffer(25*k);
            auto norms=buffer(5*n),bounds=buffer(25*n*2),cut=buffer(25);
            auto xn=buffer(125),tokens=buffer(25);
            auto watched=static_cast<unsigned *>(tokens.contents);
            for(unsigned t=0;t<25;++t) watched[t]=t;
            auto ref=buffer(25*n),actual=buffer(25*n);
            auto raw=static_cast<unsigned char *>(w.contents);
            std::mt19937 random(17);
            for(unsigned i=0;i<w.length;i+=block) {
                for(unsigned j=0;j<block;j+=4) {
                    uint32_t bits=random();
                    memcpy(raw+i+j,&bits,4);
                }
                for(unsigned j=0;j<(fmt==5 ? 16 : fmt==6 ? 8 : 4);++j)
                    reinterpret_cast<__fp16 *>(raw+i)[j]=(1+random()%8)*0.0001f;
            }
            auto input=static_cast<float *>(x.contents);
            for(unsigned i=0;i<25*k;++i)
                input[i]=i>=k && i<2*k ? 0 : float(int(random()%127)-63)/64;
            // Force a nonempty pruned set while also testing nonzero tails.
            memset(input+768,0,1280*4);
            // Repeat the first block so equal and opposite products cancel
            // before the one-ULP activation difference.
            auto span=fmt==8 ? 32u : 256u;
            memcpy(raw+block,raw,block);
            // Ties, subnormals, near cancellation and one-ULP perturbations.
            for(unsigned j=0;j<k;++j) {
                input[2*k+j]=0x1p-149f;
                input[3*k+j]=j<span ? -1.f : j<2*span ? nextafterf(1.f,2.f) : 0.f;
            }
            input[4*k]=0x1p100f; // finite but unsafe for norm squaring
            input[5*k]=INFINITY;
            input[6*k]=NAN;
            size_t skipped=0;
            for(unsigned pass=1;pass<=26;++pass) {
                // One invalid weight in an omitted group invalidates the
                // entire cut, including otherwise prunable finite outputs.
                bool invalid=pass==26;
                unsigned rows=invalid ? 2 : pass;
                if(invalid) *reinterpret_cast<__fp16 *>(raw+block*(768/span))=NAN;
                auto cmd=[queue commandBuffer];
                auto enc=[cmd computeCommandEncoder];
                auto launch=[&](NSString *name,std::initializer_list<Buffer> args,
                                unsigned a,unsigned b,unsigned threads,bool dense=false) {
                    auto fn=[lib newFunctionWithName:name];
                    auto pipe=[dev newComputePipelineStateWithFunction:fn error:nil];
                    assert(pipe);
                    [enc setComputePipelineState:pipe];
                    unsigned i=0;
                    for(auto buf:args) [enc setBuffer:buf offset:0 atIndex:i++];
                    unsigned dims[]={k,n,rows,0};
                    if(dense) [enc setBytes:dims length:16 atIndex:i];
                    else if(i>2 || threads==256) [enc setBytes:dims+1 length:i==5 ? 4 : 8 atIndex:i];
                    [enc dispatchThreadgroups:MTLSizeMake(a,b,1) threadsPerThreadgroup:MTLSizeMake(threads,1,1)];
                };
                unsigned tile=fmt==6 && rows==6 ? 6 : std::min(rows,4u);
                unsigned tiles=(rows+tile-1)/tile;
                unsigned channels=fmt==8 ? 4 : fmt==5 || tile<=2 ? 8 : tile==6 ? 2 : 4;
                bool grouped=fmt==6 && rows>=8;
                NSString *name=grouped ? @"step_q6_wide" : fmt==8 && rows>4 ? @"step_q8_wide" :
                    [NSString stringWithFormat:@"step_mm%u_%u",fmt,tile];
                launch(name,{w,x,ref},grouped ? 1 : tiles,n/channels,grouped ? 32*tiles : 32,true);
                if(rows==1 || invalid) launch([NSString stringWithFormat:@"head_norm%u",fmt],{w,norms},n,1,32);
                launch(@"head_input",{x,xn},rows,1,32);
                launch([NSString stringWithFormat:@"head_bound%u",fmt],{w,x,norms,bounds,xn},n,rows,32);
                launch(@"head_cut",{bounds,cut},rows,1,256);
                launch([NSString stringWithFormat:@"head_refine%u",fmt],{w,x,bounds,cut,actual,tokens},n,rows,32);
                [enc endEncoding];
                [cmd commit];
                [cmd waitUntilCompleted];
                assert(cmd.status==MTLCommandBufferStatusCompleted);
                for(unsigned t=0;t<rows;++t) {
                    auto a=static_cast<float *>(actual.contents)+t*n;
                    auto r=static_cast<float *>(ref.contents)+t*n;
                    auto interval=static_cast<float *>(bounds.contents)+2*t*n;
                    if(invalid || t==5 || t==6) {
                        assert(static_cast<float *>(cut.contents)[t]==-INFINITY);
                        for(unsigned i=0;i<n;++i)
                            assert((std::isnan(r[i]) && std::isnan(a[i])) || a[i]==r[i]);
                        continue;
                    }
                    auto id=std::max_element(r,r+n)-r;
                    assert(std::max_element(a,a+n)-a==id && !memcmp(r+id,a+id,4));
                    if(t+1<rows) assert(!memcmp(a+watched[t+1],r+watched[t+1],4));
                    float second=-INFINITY;
                    for(unsigned i=0;i<n;++i) if(i!=id) second=std::max(second,r[i]);
                    for(unsigned i=0;i<n;++i) {
                        if((rows>1 && r[i]>=second) || t==4) assert(!memcmp(r+i,a+i,4));
                        assert(interval[2*i]<=r[i] && r[i]<=interval[2*i+1]);
                        if(a[i]==-INFINITY) ++skipped;
                        else assert(!memcmp(r+i,a+i,4));
                    }
                }
                if(rows==1) assert(skipped);
            }
            assert(skipped);
            printf("screen Q%u widths 1..25 vocab=%u exact IDs, scores and bounds, %zu skipped\n",fmt,n,skipped);
        }
        // Compare co-scheduled Q6_K tiles against independent four-row
        // groups, including each possible partial tile and a guard row.
        {
            constexpr unsigned k=2048,n=64;
            auto weights=buffer(n/8*(k/256)*1680/4),x=buffer(25*k);
            auto ref=buffer(26*n),actual=buffer(26*n);
            auto bytes=static_cast<unsigned char *>(weights.contents);
            for(unsigned i=0;i<weights.length;++i)
                bytes[i]=i%1680<16 ? (i%2 ? 0x20 : i%256) : (i*37+11)%256;
            auto input=static_cast<float *>(x.contents);
            for(unsigned i=0;i<25*k;++i) input[i]=float(int(i%127)-63)/64;
            for(unsigned rows=8;rows<=25;++rows) {
                unsigned dims[]={k,n,rows,0},tiles=(rows+3)/4;
                auto cmd=[queue commandBuffer];
                auto enc=[cmd computeCommandEncoder];
                for(bool grouped:{false,true}) {
                    auto fn=[lib newFunctionWithName:grouped ? @"step_q6_wide" : @"step_mm6_4"];
                    auto pipe=[dev newComputePipelineStateWithFunction:fn error:nil];
                    assert(pipe);
                    [enc setComputePipelineState:pipe];
                    [enc setBuffer:weights offset:0 atIndex:0];
                    [enc setBuffer:x offset:0 atIndex:1];
                    [enc setBuffer:grouped ? actual : ref offset:0 atIndex:2];
                    [enc setBytes:dims length:16 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(grouped ? 1 : tiles,n/4,1)
                         threadsPerThreadgroup:MTLSizeMake(grouped ? tiles*32 : 32,1,1)];
                }
                [enc endEncoding];
                memset(actual.contents,0xa5,actual.length);
                [cmd commit];
                [cmd waitUntilCompleted];
                assert(cmd.status==MTLCommandBufferStatusCompleted);
                assert(!memcmp(ref.contents,actual.contents,rows*n*4));
                auto result=static_cast<unsigned *>(actual.contents);
                for(unsigned i=rows*n;i<(rows+1)*n;++i) assert(result[i]==0xa5a5a5a5);
            }
            puts("18 grouped Q6_K widths matched independent tiles");
        }
        // Verify final and partial stripes, ties across SIMD groups,
        // watched logits and non-multiple-of-8192 vocabulary length.
        for(unsigned k : {8u,16u,32u,64u}) {
            constexpr unsigned width=248320,rows=6;
            auto x=buffer(rows*width),partial=buffer(rows*256);
            auto ids=buffer(rows),tokens=buffer(rows),watch=buffer(rows);
            auto data=static_cast<float *>(x.contents);
            auto input=static_cast<unsigned *>(tokens.contents);
            for(unsigned i=0;i<rows*width;++i) data[i]=-float(i%100+1);
            for(unsigned t=0;t<rows;++t) input[t]=t*57;
            data[width-1]=1;
            data[3]=-0.f;
            data[7]=0.f;
            // A whole top-64 in one stripe, including 22 in one lane.
            for(unsigned j=0;j<64;++j) data[width+32+j%3+(j/3)*8192]=float(j+3);
            data[width+256]=data[width+8192]=2;
            data[2*width+8192]=data[2*width+32]=3;
            std::fill(data+3*width,data+4*width,-1.f);
            // Force repeated advances in a single merge lane. Nonfinite
            // ranks must precede every finite rank and trigger host fallback.
            for(unsigned j=0;j<64;++j) data[4*width+j*1024]=float(64-j);
            data[5*width+33]=-INFINITY;
            data[5*width+7]=NAN;
            data[6*width-1]=INFINITY;
            auto cmd=[queue commandBuffer];
            auto enc=[cmd computeCommandEncoder];
            auto bind=[&](NSString *name) {
                auto fn=[lib newFunctionWithName:name];
                auto pipe=[dev newComputePipelineStateWithFunction:fn error:nil];
                assert(pipe);
                [enc setComputePipelineState:pipe];
            };
            unsigned dims[]={width,rows};
            bind(@"step_max_stripe");
            [enc setBuffer:x offset:0 atIndex:0];
            [enc setBuffer:partial offset:0 atIndex:1];
            [enc setBytes:dims length:4 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(256,rows,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            bind(@"step_argmax");
            [enc setBuffer:ids offset:0 atIndex:1];
            [enc setBuffer:tokens offset:0 atIndex:2];
            [enc setBuffer:watch offset:0 atIndex:3];
            [enc setBytes:dims length:8 atIndex:4];
            [enc setBuffer:partial offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(rows,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            auto lists=buffer(rows*256*k*2), hits=buffer(rows*k*2);
            bind(@"step_topk_stripe");
            [enc setBuffer:lists offset:0 atIndex:1];
            [enc setBytes:&k length:4 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(256,rows,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            bind(@"step_topk_merge");
            [enc setBuffer:lists offset:0 atIndex:0];
            [enc setBuffer:hits offset:0 atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(rows,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            assert(cmd.status==MTLCommandBufferStatusCompleted);
            for(unsigned t=0;t<rows;++t) {
                auto row=data+t*width;
                std::vector<unsigned> order(width);
                for(unsigned i=0;i<width;++i) order[i]=i;
                std::partial_sort(order.begin(),order.begin()+k,order.end(),[&](unsigned a,unsigned b) {
                    if(!std::isfinite(row[a]) || !std::isfinite(row[b]))
                        return std::isfinite(row[a])==std::isfinite(row[b]) ? a<b : !std::isfinite(row[a]);
                    if(row[a]==row[b] && std::signbit(row[a])!=std::signbit(row[b]))
                        return !std::signbit(row[a]);
                    return row[a]==row[b] ? a<b : row[a]>row[b];
                });
                for(unsigned i=0;i<k;++i) {
                    auto hit=static_cast<unsigned *>(hits.contents)+2*(t*k+i);
                    assert(hit[1]==order[i]);
                    if(!std::isfinite(row[order[i]])) assert(hit[0]==0x7fc00000u);
                    else assert(!memcmp(hit,row+order[i],4));
                }
                if(t==5) continue; // argmax has a separate finite-input contract
                assert(static_cast<unsigned *>(ids.contents)[t]==std::max_element(row,row+width)-row);
                assert(static_cast<float *>(watch.contents)[t]==(t+1<rows ? row[input[t+1]] : -INFINITY));
            }
        }
        // IQ4_NL has 16 low nibbles followed by 16 high nibbles
        // per block. Include non-monotone and repeated row IDs.
        {
            auto table=buffer(32*72/4),out=buffer(25*16*128);
            auto data=static_cast<unsigned char *>(table.contents);
            constexpr int lut[]={-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
            for(unsigned i=0;i<128;++i) {
                auto b=data+18*i;
                *reinterpret_cast<__fp16 *>(b)=__fp16((int(i)-64)/128.f);
                for(unsigned j=0;j<16;++j) b[2+j]=(i+j)%16+16*((i-j)%16);
            }
            unsigned pattern[]={31,0,17,31,15,7,2,9,1,2,16,3,8,5,11,29};
            unsigned ids[25*16];
            for(unsigned i=0;i<25*16;++i) ids[i]=pattern[i%16];
            auto fn=[lib newFunctionWithName:@"step_embedding"];
            auto pipeline=[dev newComputePipelineStateWithFunction:fn error:nil];
            assert(pipeline);
            auto cmd=[queue commandBuffer];
            auto enc=[cmd computeCommandEncoder];
            [enc setComputePipelineState:pipeline];
            [enc setBuffer:table offset:0 atIndex:0];
            [enc setBuffer:out offset:0 atIndex:1];
            [enc setBytes:ids length:sizeof(ids) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(25*16,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            assert(cmd.status==MTLCommandBufferStatusCompleted);
            for(unsigned i=0;i<25*16*128;++i) {
                int block=ids[i/128]*4+i%128/32;
                int code=(block+(i%32<16 ? 1 : -1)*int(i%16))&15;
                float expected=(block-64)/128.f*lut[code];
                assert(!memcmp(static_cast<float *>(out.contents)+i,&expected,4));
            }
        }
        auto q=buffer(25*2048),k=buffer(25*2048),v=buffer(25*4096),g=buffer(25*64);
        auto state=buffer(524288),ref=buffer(524288),initial=buffer(524288);
        auto y=buffer(25*4096),expected=buffer(25*4096),delta=buffer(25*4096);
        auto advanced=buffer(524288);
        auto paths=buffer(25*26);
        auto path=static_cast<unsigned *>(paths.contents);
        for(unsigned t=0;t<25;++t) {
            path[26*t]=t;
            for(unsigned i=0;i<=t;++i) path[26*t+1+i]=i;
        }
        std::mt19937 rng(42);
        for(auto data:{q,k,v,initial,g}) {
            auto x=static_cast<float *>(data.contents);
            for(unsigned i=0;i<data.length/4;++i)
                x[i]=data==g ? (i%2 ? .6f : .99f) : (int(rng()%2001)-1000)*.0001f;
        }
        for(unsigned n=1;n<=25;++n) {
            memcpy(state.contents,initial.contents,state.length);
            memcpy(ref.contents,initial.contents,ref.length);
            run(@"step_gdn",{q,k,v,g,state,y,delta,k,delta,g,paths},0,n);
            assert(!memcmp(state.contents,initial.contents,state.length));
            run(@"gdn_prefill",{q,k,v,g,ref,expected},n);
            assert(!memcmp(y.contents,expected.contents,n*4096*4));
            run(@"step_advance",{state,k,delta,g,advanced},n);
            assert(!memcmp(advanced.contents,ref.contents,state.length));
            assert(!memcmp(state.contents,initial.contents,state.length));
            unsigned keep=(n+1)/2;
            memcpy(ref.contents,initial.contents,ref.length);
            run(@"gdn_prefill",{q,k,v,g,ref,expected},keep);
            // Recommit a shorter path after publishing a full checkpoint.
            // The GPU export must also match the fallback CPU recurrence.
            run(@"step_advance",{state,k,delta,g,advanced},keep);
            assert(!memcmp(advanced.contents,ref.contents,state.length));
            auto values=static_cast<const float *>(advanced.contents);
            auto keys=static_cast<const float *>(k.contents);
            auto gates=static_cast<const float *>(g.contents);
            auto deltas=static_cast<const float *>(delta.contents);
            for(unsigned i=0;i<524288;++i) {
                unsigned h=i/(128*128), r=i/128%128, col=i%128;
                float value=static_cast<const float *>(initial.contents)[i];
                for(unsigned t=0;t<keep;++t)
                    value=std::fma(keys[(16*t+h%16)*128+col],deltas[(32*t+h)*128+r],
                                   value*gates[(32*t+h)*2]);
                assert(!memcmp(&value,values+i,sizeof(value)));
            }
            assert(!memcmp(state.contents,initial.contents,state.length));
            run(@"step_gdn",{q,k,v,g,state,y,expected,k,delta,g,paths},keep,1);
            assert(!memcmp(state.contents,ref.contents,state.length));
        }
        // A sibling of row 1 with identical inputs must produce the same
        // state update, even after evaluating the other branch.
        for(auto data:{q,k,v,g}) {
            auto stride=data.length/25;
            auto bytes=static_cast<char *>(data.contents);
            memcpy(bytes+2*stride,bytes+stride,stride);
        }
        path[52]=1;
        path[54]=2;
        memcpy(state.contents,initial.contents,state.length);
        run(@"step_gdn",{q,k,v,g,state,y,delta,k,delta,g,paths},0,3);
        for(auto data:{y,delta}) {
            auto bytes=static_cast<char *>(data.contents);
            assert(!memcmp(bytes+4096*4,bytes+8192*4,4096*4));
        }
        // Compare both the result and all journal entries, including a fork.
        auto conv=buffer(28*8192),weights=buffer(4*8192),journal=buffer(25*2048);
        auto changes=buffer(25*4096);
        for(auto data:{conv,weights}) {
            auto x=static_cast<float *>(data.contents);
            for(unsigned i=0;i<data.length/4;++i)
                x[i]=(int(rng()%2001)-1000)*.0001f;
        }
        // Keep the previous journal disjoint from all output planes.
        auto oldK=buffer(2*2048),oldD=buffer(2*4096);
        memcpy(oldK.contents,k.contents,oldK.length);
        memcpy(oldD.contents,delta.contents,oldD.length);
        for(unsigned n:{1u,2u,3u,4u,5u,6u,7u,8u,16u,25u}) {
            // Row 2 is a sibling of row 1 only in the three-row tree.
            path[52]=n==3 ? 1 : 2;
            path[54]=n==3 ? 2 : 1;
            run(@"recurrent_conv",{conv,weights,conv,q,k,v,paths},0,n);
            for(unsigned keep:{0u,2u}) {
                memcpy(state.contents,initial.contents,state.length);
                memcpy(ref.contents,initial.contents,ref.length);
                run(@"step_gdn",{q,k,v,g,state,y,delta,oldK,oldD,g,paths},keep,n);
                run(@"step_gdn_conv",{conv,weights,journal,g,ref,expected,changes,oldK,oldD,g,paths},keep,n);
                assert(!memcmp(state.contents,ref.contents,state.length));
                assert(!memcmp(journal.contents,k.contents,n*2048*4));
                assert(!memcmp(expected.contents,y.contents,n*4096*4));
                assert(!memcmp(changes.contents,delta.contents,n*4096*4));
            }
        }
        puts("GDN register convolution matched keys, deltas and output");
        // A continuation can finish an old pool and overwrite the same
        // ring slots. Compare both outputs to a single contiguous stream.
        for(unsigned base:{32,33,34,35}) for(unsigned rows:{24,26,54,127,128}) {
            auto raw=buffer(rows*128),avg=buffer((rows+3)/4*128),tail=buffer(32*64);
            auto ring=static_cast<__fp16 *>(tail.contents);
            for(unsigned t=base-32;t<base;++t)
                for(unsigned j=0;j<128;++j) ring[t%32*128+j]=t+j;
            for(unsigned i=0;i<rows*128;++i)
                static_cast<float *>(raw.contents)[i]=base+i/128+i%128;
            run(@"qsa_pool",{raw,avg,tail},base,rows);
            run(@"qsa_tail",{raw,tail},base,rows);
            for(unsigned i=0;i<(base%4+rows)/4*128;++i)
                assert(static_cast<float *>(avg.contents)[i]==base/4*4+i/128*4+i%128+1.5f);
            for(unsigned t=base+rows-32;t<base+rows;++t)
                for(unsigned j=0;j<128;++j) assert(ring[t%32*128+j]==t+j);
        }
        printf("QSA continuation pools and ring passed at all four offsets\n");
        auto pk=buffer(16384*64),mask=buffer(2052),scores=buffer(16384);
        auto keys=static_cast<__fp16 *>(pk.contents);
        memset(q.contents,0,q.length);
        static_cast<float *>(q.contents)[0]=1.f;
        for(unsigned i=0;i<16384;++i) keys[128*i]=i%3==1 ? 2 : 1;
        // The final prefill group writes all 6144 scores. Compare the
        // first band crossing, both sides of the second, and all tails.
        {
            constexpr unsigned rows=24576;
            auto queries=buffer(rows*512),masks=buffer(rows*2052),storage=buffer(rows*6144);
            auto input=static_cast<float *>(queries.contents);
            memset(input,0,queries.length);
            for(unsigned i=0;i<rows;++i) input[i*512]=1;
            auto fn=[lib newFunctionWithName:@"qsa_indices_long"];
            auto pipe=[dev newComputePipelineStateWithFunction:fn error:nil];
            assert(pipe);
            auto cmd=[queue commandBuffer];
            auto enc=[cmd computeCommandEncoder];
            [enc setComputePipelineState:pipe];
            unsigned slot=0;
            for(auto b:{queries,pk,masks,storage}) [enc setBuffer:b offset:0 atIndex:slot++];
            unsigned base=0;
            [enc setBytes:&base length:4 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(rows,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            assert(cmd.status==MTLCommandBufferStatusCompleted);
            for(unsigned n:{6144,6145,6148,12287,12288,12289,16381,16382,16383,16384,16385,16456,24573,24574,24575,24576}) {
                auto maskRow=static_cast<unsigned *>(masks.contents)+(n-1)*2052;
                assert(maskRow[0]==2048+n%4);
                for(unsigned i=0;i<2048;++i) assert(maskRow[1+i]==(3*(i/4)+1)*4+i%4);
                for(unsigned i=0;i<n%4;++i) assert(maskRow[2049+i]==n/4*4+i);
            }
            printf("QSA prefill ties and tails through 24576 rows passed\n");
        }
        auto indices=[&](unsigned base,Buffer fork=nil) {
            unsigned n=(base+path[0]+1)/4;
            if(n>512)
                run(@"step_pool_scores",{q,pk,scores,paths,fork ? fork : pk},base,fork!=nil,(n+31)/32);
            run(@"step_indices",{mask,scores,paths},base);
        };
        for(unsigned n:{1,2048,2051,2052,6145,16387,65536}) {
            indices(n-1);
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
        // Check the complete ordered mask against a CPU sort for both
        // dispersed and tightly clustered scores, including partial groups.
        for(unsigned pools:{513,1024,4097,16384}) {
            std::mt19937 rng(pools);
            std::vector<unsigned> order(pools);
            for(unsigned i=0;i<pools;++i) {
                order[i]=i;
                keys[i*128]=float(rng()%4096)/64;
            }
            std::partial_sort(order.begin(),order.begin()+512,order.end(),[&](unsigned a,unsigned b) {
                return keys[a*128]==keys[b*128] ? a<b : keys[a*128]>keys[b*128];
            });
            std::sort(order.begin(),order.begin()+512);
            indices(4*pools-1);
            auto ids=static_cast<unsigned *>(mask.contents);
            assert(ids[0]==2048);
            for(unsigned i=0;i<2048;++i) assert(ids[1+i]==4*order[i/4]+i%4);
        }
        // A single dispatch can cross the sparse boundary. Give each row
        // a different query and poison the unused score slots. Increasing
        // keys make the final 512 pools the winners in every sparse row.
        {
            constexpr unsigned base=2047,rows=25;
            auto queries=buffer(rows*512),linear=buffer(rows*26);
            auto masks=buffer(rows*2052),storage=buffer(rows*16384);
            memset(storage.contents,0xff,storage.length);
            for(unsigned t=0;t<rows;++t) {
                static_cast<float *>(queries.contents)[t*512]=float(t+1);
                auto nodes=static_cast<unsigned *>(linear.contents)+t*26;
                nodes[0]=t;
                for(unsigned j=0;j<=t;++j) nodes[1+j]=j;
            }
            for(unsigned i=0;i<(base+rows)/4;++i) keys[i*128]=float(i+1);
            run(@"step_pool_scores",{queries,pk,storage,linear,pk},base,0,((base+rows)/4+31)/32,rows);
            run(@"step_indices",{masks,storage,linear},base,0,rows);
            for(unsigned t=0;t<rows;++t) {
                unsigned end=base+t+1,n=end/4;
                auto values=static_cast<unsigned *>(storage.contents)+t*16384;
                auto ids=static_cast<unsigned *>(masks.contents)+t*2052;
                assert(values[n]==UINT_MAX);
                if(n<=512) assert(values[0]==UINT_MAX);
                else {
                    auto scores=static_cast<float *>(storage.contents)+t*16384;
                    for(unsigned i=0;i<n;++i) assert(scores[i]==float((i+1)*(t+1)));
                }
                assert(ids[0]==2048+end%4);
                for(unsigned i=0;i<ids[0];++i) assert(ids[1+i]==end-ids[0]+i);
            }
        }
        // Exhaust the tie budget one lane before a SIMD boundary.
        // A late winner in a partial group must displace the 512th zero,
        // and the masked lanes must not participate in the zero tie.
        {
            constexpr unsigned pools=545;
            memset(pk.contents,0,pk.length);
            keys[(pools-1)*128]=1;
            indices(4*pools-1);
            auto ids=static_cast<unsigned *>(mask.contents);
            assert(ids[0]==2048);
            for(unsigned i=0;i<2044;++i) assert(ids[1+i]==i);
            for(unsigned j=0;j<4;++j) assert(ids[2045+j]==(pools-1)*4+j);
            for(unsigned i=0;i<16384;++i) keys[128*i]=i%3==1 ? 2 : 1;
        }
        // A new high-scoring pool straddles the prefix and a fork.
        // Feed just the leaf's path to the selector. It must skip row 1
        // and use row 2 for both the pool score and the final KV index.
        auto pools=buffer(25*64);
        static_cast<__fp16 *>(pools.contents)[2*128]=10;
        path[0]=1;
        path[1]=0;
        path[2]=2;
        indices(2050,pools);
        auto chosen=static_cast<unsigned *>(mask.contents);
        assert(chosen[0]==2048);
        assert(chosen[2045]==2048 && chosen[2046]==2049);
        assert(chosen[2047]==2050 && chosen[2048]==2052);
        // Reuse the same buffers as the grid shrinks. Include expert 255
        // and routes that cross every SIMD prefix boundary.
        struct Pick { unsigned expert,rank; float weight; };
        static_assert(sizeof(Pick)==3*sizeof(unsigned));
        auto picks=buffer(1017*3),counts=buffer(256),tiles=buffer(297*27);
        auto map=buffer(256),grid=buffer(6);
        auto fn=[lib newFunctionWithName:@"step_tiles"];
        auto pipe=[dev newComputePipelineStateWithFunction:fn error:nil];
        assert(pipe && pipe.threadExecutionWidth==32);
        for(unsigned routes:{8u,32u,200u,432u,1016u}) for(unsigned distinct:{200u,37u,8u}) {
            memset(counts.contents,0,counts.length);
            auto freq=static_cast<unsigned *>(counts.contents);
            auto pick=static_cast<Pick *>(picks.contents);
            auto offsets=static_cast<unsigned *>(map.contents);
            for(unsigned i=0;i<routes;++i) {
                unsigned e=255-i%distinct;
                offsets[e]=e*4096;
                pick[i]={e,freq[e]++,1.f};
            }
            // A pruned pick must neither overwrite route zero nor acquire a rank.
            pick[routes]={255,0,0.f};
            unsigned submitted=routes+1;
            auto cmd=[queue commandBuffer];
            auto enc=[cmd computeCommandEncoder];
            [enc setComputePipelineState:pipe];
            unsigned index=0;
            for(auto b:{picks,counts,tiles,map}) [enc setBuffer:b offset:0 atIndex:index++];
            [enc setBytes:&submitted length:4 atIndex:4];
            [enc setBuffer:grid offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            assert(cmd.status==MTLCommandBufferStatusCompleted);
            assert(pick[routes].rank==0);
            unsigned n=0;
            for(unsigned e=256-distinct;e<256;++e) {
                for(unsigned first=0;first<freq[e];first+=25) {
                    auto tile=static_cast<unsigned *>(tiles.contents)+27*n++;
                    unsigned count=std::min(25u,freq[e]-first);
                    assert(tile[0]==offsets[e] && tile[1]==count);
                    for(unsigned j=0;j<count;++j) {
                        unsigned id=255-e+(first+j)*distinct;
                        assert(tile[2+j]==id && pick[id].rank==id);
                    }
                }
            }
            unsigned expectedGrid[]={64,n,1,256,n,1};
            assert(!memcmp(grid.contents,expectedGrid,sizeof(expectedGrid)));
        }
        // Cross-check compact routes against the full-width selector.
        // Include tied winners, disjoint tokens and partial overlap.
        auto oracle=buffer(64*3);
        auto offsets=static_cast<unsigned *>(map.contents);
        for(unsigned e=0;e<256;++e) offsets[e]=4096*e;
        for(unsigned rows=1;rows<=(moe ? 8 : 4);++rows) for(unsigned spacing:{8,3,0}) {
            unsigned routes=rows*8;
            auto values=static_cast<float *>(scores.contents);
            for(unsigned t=0;t<rows;++t) for(unsigned e=0;e<256;++e)
                values[t*256+e]=spacing ? -float((255-e+256-t*spacing)%256)/4 : 0.f;
            memset(counts.contents,0,counts.length);
            auto cmd=[queue commandBuffer];
            auto enc=[cmd computeCommandEncoder];
            auto bind=[&](NSString *name,std::initializer_list<Buffer> args) {
                auto pipeline=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:nil];
                assert(pipeline);
                [enc setComputePipelineState:pipeline];
                unsigned i=0;
                for(auto b:args) [enc setBuffer:b offset:0 atIndex:i++];
            };
            bind(@"expert_choose",{scores,oracle,counts});
            [enc dispatchThreadgroups:MTLSizeMake(rows,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            bind(@"step_route",{scores,picks,tiles,map});
            [enc setBytes:&routes length:4 atIndex:4];
            [enc setBuffer:grid offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(rows*32,1,1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            assert(cmd.status==MTLCommandBufferStatusCompleted);
            unsigned distinct=8+(rows-1)*spacing;
            unsigned groups=rows>=2 ? 4 : 1;
            unsigned expectedGrid[]={256/groups,distinct,1,1024/groups,distinct,1};
            assert(!memcmp(grid.contents,expectedGrid,sizeof(expectedGrid)));
            auto refPick=static_cast<unsigned *>(oracle.contents);
            auto pick=static_cast<unsigned *>(picks.contents);
            bool seen[64]={};
            for(unsigned i=0;i<distinct;++i) {
                auto tile=static_cast<unsigned *>(tiles.contents)+27*i;
                assert(tile[1]>0 && tile[1]<=rows);
                for(unsigned j=0;j<tile[1];++j) {
                    auto r=tile[2+j];
                    assert(r<routes && !seen[r]);
                    seen[r]=true;
                    unsigned e=pick[3*r];
                    assert(e==(spacing ? 255-r/8*spacing-r%8 : r%8));
                    assert(tile[0]==offsets[e] && e==refPick[3*r]);
                    assert(pick[3*r+1]==r && pick[3*r+2]==refPick[3*r+2]);
                }
            }
            for(unsigned i=0;i<routes;++i) assert(seen[i]);
        }
        // Compare every live channel of each routed panel specialization
        // with the original two projections and FP32 swish dispatch.
        opt.preprocessorMacros=@{};
        auto standard=[dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:opt error:&err];
        if(!standard) { NSLog(@"%@",err); return 1; }
        for(auto panels:{standard,lib}) for(unsigned format:{4,23}) {
            unsigned block=format==23 ? 560 : 1152;
            auto weights=buffer(2*block*(format==23 ? 1024 : 512)/4);
            auto raw=static_cast<unsigned char *>(weights.contents);
            for(unsigned i=0;i<weights.length;i+=block) {
                for(unsigned j=0;j<block;++j) raw[i+j]=rng();
                if(format==23) {
                    for(unsigned j=0;j<4;++j)
                        reinterpret_cast<float *>(raw+i)[j]=(1+rng()%8)*1.e-6f;
                } else {
                    for(unsigned j=0;j<16;++j)
                        reinterpret_cast<__fp16 *>(raw+i)[j]=(1+rng()%8)*1.e-4f;
                }
            }
            auto gate=buffer(64*512),up=buffer(64*512),product=buffer(64*512);
            auto desc=static_cast<unsigned *>(tiles.contents);
            auto pipeline=[&](NSString *name) {
                auto pipe=[dev newComputePipelineStateWithFunction:[panels newFunctionWithName:name] error:nil];
                assert(pipe);
                return pipe;
            };
            auto pair=pipeline(format==23 ? @"qwen_pair_iq4" : @"qwen_pair4");
            auto fused=pipeline([NSString stringWithFormat:@"qwen_swiglu%u",format]);
            auto swish=pipeline(@"qwen_swish");
            for(unsigned live:{1,16,17,32,33,48,49,64}) {
                desc[0]=0;
                for(unsigned j=0;j<64;++j) desc[j+1]=j<live ? (j*13)%200 : UINT_MAX;
                memset(product.contents,0xff,product.length);
                auto cmd=[queue commandBuffer];
                auto enc=[cmd computeCommandEncoder];
                for(auto pipe:{pair,fused}) {
                    [enc setComputePipelineState:pipe];
                    unsigned index=0,rows=25;
                    for(auto b:{weights,q,pipe==pair ? gate : product,up,tiles})
                        [enc setBuffer:b offset:0 atIndex:index++];
                    [enc setBytes:&rows length:4 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(16,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                }
                [enc setComputePipelineState:swish];
                [enc setBuffer:gate offset:0 atIndex:0];
                [enc setBuffer:up offset:0 atIndex:1];
                [enc dispatchThreadgroups:MTLSizeMake(256,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                [enc endEncoding];
                [cmd commit]; [cmd waitUntilCompleted];
                assert(cmd.status==MTLCommandBufferStatusCompleted);
                assert(!memcmp(product.contents,gate.contents,live*512*4));
                auto values=static_cast<float *>(product.contents);
                assert(std::all_of(values,values+live*512,[](float v){return std::isfinite(v);}));
                assert(std::any_of(values,values+live*512,[](float v){return v!=0;}));
            }
        }
        puts("Fused Q4_K and IQ4_XS SwiGLU matched all four prefill tile sizes");
        // FFN prefill must publish both the updated four-stream residual
        // and its normalization exactly as the two-dispatch path does.
        {
            constexpr unsigned rows=17, words=rows*8192;
            auto res=buffer(words),ref=buffer(words),gamma=buffer(8192),inj=buffer(rows*4);
            auto norm=buffer(words),baseline=buffer(words);
            for(auto b:{res,gamma,inj}) {
                auto data=static_cast<float *>(b.contents);
                for(unsigned i=0;i<b.length/4;++i) data[i]=(int(rng()%2001)-1000)*.001f;
            }
            memcpy(ref.contents,res.contents,res.length);
            auto cmd=[queue commandBuffer];
            auto enc=[cmd computeCommandEncoder];
            auto launch=[&](NSString *name,std::initializer_list<Buffer> args,unsigned groups) {
                auto pipe=[dev newComputePipelineStateWithFunction:[standard newFunctionWithName:name] error:nil];
                assert(pipe);
                [enc setComputePipelineState:pipe];
                unsigned i=0;
                for(auto b:args) [enc setBuffer:b offset:0 atIndex:i++];
                [enc dispatchThreadgroups:MTLSizeMake(groups,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            };
            launch(@"hc_post",{ref,q,inj},words/4/32);
            launch(@"hc_norm",{ref,gamma,baseline},rows*4);
            launch(@"step_post_norm",{res,q,inj,gamma,norm},rows*4);
            [enc endEncoding];
            [cmd commit]; [cmd waitUntilCompleted];
            assert(cmd.status==MTLCommandBufferStatusCompleted);
            assert(!memcmp(ref.contents,res.contents,res.length));
            assert(!memcmp(baseline.contents,norm.contents,norm.length));
        }
        // Compare the fused path to the old gate + up + activation
        // sequence, including partial tiles and seven consecutive tiles.
        auto gate=buffer(512*64*34/4),raise=buffer(512*64*34/4);
        for(auto b:{gate,raise}) {
            auto data=static_cast<unsigned char *>(b.contents);
            for(unsigned i=0;i<b.length;++i)
                data[i]=i%136<8 && i%2 ? 0x18+rng()%10 : rng();
        }
        auto product=buffer(25*512),tmp=buffer(25*512),fused=buffer(25*512);
        auto wide=buffer(25*8192),mixed=buffer(25*2048),reference=buffer(25*2048);
        auto hc=buffer(256*256*34/4),streams=buffer(25*8192);
        auto inject=buffer(25*4),injRef=buffer(25*4);
        auto packed=static_cast<unsigned char *>(hc.contents);
        for(unsigned i=0;i<hc.length;++i)
            packed[i]=i%136<8 && i%2 ? 0x18+rng()%10 : rng();
        auto input=static_cast<float *>(streams.contents);
        for(unsigned i=0;i<25*8192;++i) input[i]=(int(rng()%2001)-1000)*.0001f;
        memcpy(q.contents,input,q.length);
        for(unsigned rows:{1,2,3,4,5,6,8,9,13,14,25}) {
            unsigned width=std::min(rows,4u);
            unsigned tilesY=(rows+width-1)/width;
            unsigned fusedWidth=rows==6 ? 6 : width;
            unsigned fusedTiles=(rows+fusedWidth-1)/fusedWidth;
            unsigned dims[]={2048,512,rows,0};
            auto cmd=[queue commandBuffer];
            auto enc=[cmd computeCommandEncoder];
            auto bind=[&](NSString *name,std::initializer_list<Buffer> args) {
                auto fn=[lib newFunctionWithName:name];
                auto pipeline=[dev newComputePipelineStateWithFunction:fn error:nil];
                assert(pipeline);
                [enc setComputePipelineState:pipeline];
                unsigned i=0;
                for(auto b:args) [enc setBuffer:b offset:0 atIndex:i++];
            };
            for(auto b:{gate,raise}) {
                bind([NSString stringWithFormat:@"step_mm8_%u",width],{b,q,b==gate ? product : tmp});
                [enc setBytes:dims length:16 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(tilesY,128,1)
                     threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            }
            bind(@"shared_act",{product,tmp});
            [enc dispatchThreadgroups:MTLSizeMake(rows*4,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            bind([NSString stringWithFormat:@"step_shared_%u",fusedWidth],{gate,raise,q,fused});
            [enc setBytes:&rows length:4 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(fusedTiles,512,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            unsigned shape[]={8192,256,rows,0};
            bind([NSString stringWithFormat:@"step_small_%u",width],{hc,streams,y});
            [enc setBytes:shape length:16 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(tilesY,256,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            bind(@"hc_silu",{y});
            [enc dispatchThreadgroups:MTLSizeMake(2*rows,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            bind(@"hc_inject",{gate,streams,injRef});
            [enc dispatchThreadgroups:MTLSizeMake(4,rows,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            unsigned downWidth=tilesEnabled && (rows==5 || rows>=9) ? 1 : fusedWidth;
            bind([NSString stringWithFormat:@"step_hc_%u",downWidth],{hc,gate,streams,expected,inject});
            [enc setBytes:&rows length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(130,(rows+downWidth-1)/downWidth,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
            unsigned upShape[]={256,8192,rows,0};
            bind([NSString stringWithFormat:@"step_mm8_%u",width],{hc,y,wide});
            [enc setBytes:upShape length:16 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(tilesY,2048,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            bind(@"hc_mix",{streams,wide,reference});
            [enc dispatchThreadgroups:MTLSizeMake(16*rows,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            bind([NSString stringWithFormat:@"step_raise_%u",fusedWidth],{hc,expected,streams,mixed});
            [enc setBytes:&rows length:4 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(512,fusedTiles,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            assert(cmd.status==MTLCommandBufferStatusCompleted);
            assert(!memcmp(y.contents,expected.contents,rows*256*4));
            assert(!memcmp(mixed.contents,reference.contents,rows*2048*4));
            assert(!memcmp(inject.contents,injRef.contents,rows*4*4));
            assert(!memcmp(product.contents,fused.contents,rows*512*4));
        }
        // Generate ordinary GGUF blocks, using the CPU packer only for
        // the device input. Compare against independent raw row dots.
        for(unsigned format:{2,3,42,4,5}) for(unsigned mode:{0,1,2}) {
            bool down=mode==1, dense=mode==2;
            if((dense && format!=5) || (down && format==5) || (!mode && format==4)) continue;
            unsigned width=down ? 512 : 2048, stride=dense ? 16 : down ? 2048 : 512;
            unsigned block=format==2 ? 84 : format==3 ? 110 : format==42 ? 72 : format==4 ? 144 : 176;
            unsigned bytes=block*4096;
            auto weights=buffer(3*bytes/4),input=buffer(200*width),result=buffer(200*stride);
            auto x=static_cast<float *>(input.contents);
            for(unsigned i=0;i<200*width;++i) x[i]=(int(rng()%257)-128)/1024.f;
            std::vector<float> ref(2*16*width);
            for(unsigned matrix=0;matrix<(mode ? 1 : 2);++matrix) {
                auto w=static_cast<unsigned char *>(weights.contents)+(down ? 2 : matrix)*bytes;
                for(unsigned row=0;row<16;row+=8) for(unsigned k=0;k<width;k+=256) {
                    alignas(16) unsigned char raw[8*176];
                    for(auto &v:raw) v=rng();
                    for(unsigned r=0;r<8;++r) {
                        auto b=raw+r*block;
                        auto dst=ref.data()+((matrix*16+row+r)*width+k);
                        auto scale=[&](unsigned off,float d) {
                            __fp16 h=d;
                            memcpy(b+off,&h,2);
                        };
                        if(format==42) {
                            for(unsigned i=0;i<4;++i) scale(i*18,(i+1)/128.f);
                            for(unsigned j=0;j<256;++j)
                                dst[j]=((int(b[j/64*18+2+j%64/4]>>(2*(j%4)))&3)-1)*(j/64+1.f)/128.f;
                        } else if(format==2) {
                            scale(80,1.f/1024); scale(82,1.f/2048);
                            for(unsigned j=0;j<256;++j) {
                                int code=(b[16+j/128*32+j%32]>>(2*(j/32%4)))&3;
                                dst[j]=code*(b[j/16]&15)/1024.f-(b[j/16]>>4)/2048.f;
                            }
                        } else if(format==3) {
                            scale(108,(int(r)-4)/4096.f);
                            dequantize_row_q3_K((block_q3_K *)b,dst,256);
                        } else {
                            scale(0,1.f/8192); scale(2,1.f/4096);
                            if(format==4) dequantize_row_q4_K((block_q4_K *)b,dst,256);
                            else dequantize_row_q5_K((block_q5_K *)b,dst,256);
                        }
                    }
                    auto packed=w+(row*width/256+k/256*8)*block;
                    if(format==3) *(block_q3_Kx8 *)packed=make_block_q3_Kx8((block_q3_K *)raw,8);
                    else if(format==4) *(block_q4_Kx8 *)packed=make_block_q4_Kx8((block_q4_K *)raw,8);
                    else if(format==5) *(block_q5_Kx8 *)packed=make_block_q5_Kx8((block_q5_K *)raw,8);
                    else for(unsigned r=0;r<8;++r)
                        memcpy(w+((row+r)*width+k)/256*block,raw+r*block,block);
                }
            }
            // Exercise the separate 64-row prefill panels and their
            // matrix offsets on the same raw fixture, including a tail.
            if(!dense) {
                auto second=buffer(64*stride);
                auto tile=static_cast<unsigned *>(tiles.contents);
                tile[0]=0;
                NSString *name=[NSString stringWithFormat:down ? @"qwen_down%u" : @"qwen_pair%u",format];
                auto pipe=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:nil];
                assert(pipe);
                float panelError=0;
                for(unsigned rows:{1,17,33,49,64}) {
                    for(unsigned i=0;i<64;++i) tile[i+1]=i<rows ? (63-i)*8 : UINT_MAX;
                    auto cmd=[queue commandBuffer];
                    auto enc=[cmd computeCommandEncoder];
                    [enc setComputePipelineState:pipe];
                    unsigned index=0;
                    for(auto b:{weights,input,result}) [enc setBuffer:b offset:0 atIndex:index++];
                    if(!down) [enc setBuffer:second offset:0 atIndex:index++];
                    [enc setBuffer:tiles offset:0 atIndex:index++];
                    unsigned arg=down ? bytes : 64;
                    [enc setBytes:&arg length:4 atIndex:index];
                    [enc dispatchThreadgroups:MTLSizeMake(down ? 1 : 9,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                    [enc endEncoding];
                    [cmd commit]; [cmd waitUntilCompleted];
                    assert(cmd.status==MTLCommandBufferStatusCompleted);
                    for(unsigned m=0;m<(down ? 1 : 2);++m) {
                        auto out=static_cast<float *>((m ? second : result).contents);
                        for(unsigned i=0;i<rows;++i) for(unsigned r=0;r<16;++r) {
                            double target=0;
                            for(unsigned j=0;j<width;++j)
                                target+=double(x[(down ? i : 63-i)*width+j])*ref[(m*16+r)*width+j];
                            float actual=out[i*stride+r];
                            assert(std::isfinite(actual));
                            panelError=std::max(panelError,float(std::abs(target-actual)));
                        }
                    }
                }
                printf("format %u %s panel max absolute error %.9g\n",format,down ? "down" : "gate/up",panelError);
                assert(panelError<2.e-6f);
            }
            float error=0;
            for(unsigned rows=1;rows<=25;++rows) {
                unsigned tile=std::min(rows,4u);
                NSString *name=dense ? [NSString stringWithFormat:@"step_mm5_%u",tile] :
                    down ? [NSString stringWithFormat:@"step_down%u",format] :
                    format==5 ? @"step_gate5" : [NSString stringWithFormat:@"step_expert%u",format];
                auto pipe=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:nil];
                assert(pipe);
                for(unsigned routes=1;routes<=(dense ? 1 : std::min(rows,8u));++routes) {
                    unsigned count=0;
                    for(unsigned i=0;i<rows;) {
                        auto t=static_cast<unsigned *>(tiles.contents)+27*count++;
                        t[0]=0; t[1]=std::min(routes,rows-i);
                        for(unsigned j=0;j<t[1];++j,++i) t[2+j]=i*8+i%8;
                    }
                    memset(result.contents,0xff,result.length);
                    auto cmd=[queue commandBuffer];
                    auto enc=[cmd computeCommandEncoder];
                    [enc setComputePipelineState:pipe];
                    unsigned index=0;
                    for(auto b:{weights,input,result}) [enc setBuffer:b offset:0 atIndex:index++];
                    if(dense) {
                        unsigned dims[]={width,stride,rows,0};
                        [enc setBytes:dims length:16 atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((rows+tile-1)/tile,2,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
                    } else {
                        [enc setBuffer:tiles offset:0 atIndex:3];
                        [enc setBytes:&bytes length:4 atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(2,count,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                    }
                    [enc endEncoding];
                    [cmd commit]; [cmd waitUntilCompleted];
                    assert(cmd.status==MTLCommandBufferStatusCompleted);
                    for(unsigned i=0;i<rows;++i) for(unsigned r=0;r<16;++r) {
                        unsigned route=i*8+i%8;
                        auto dot=[&](unsigned m) {
                            double sum=0;
                            for(unsigned j=0;j<width;++j)
                                sum+=double(x[(down ? route : i)*width+j])*ref[(m*16+r)*width+j];
                            return sum;
                        };
                        double g=dot(0), target=mode ? g : g/(1+exp(-g))*dot(1);
                        float actual=static_cast<float *>(result.contents)[(dense ? i : route)*stride+r];
                        assert(std::isfinite(actual));
                        error=std::max(error,float(std::abs(target-actual)));
                    }
                }
            }
            printf("format %u %s max absolute error %.9g\n",format,dense ? "head" : down ? "down" : "gate/up",error);
            assert(error<2.e-6f);
        }
        // Compare contiguous tiles to 25 singleton experts sharing one
        // matrix. Sparse route IDs exercise both activation strides.
        auto arena=buffer(2*144*1024+176*1024),selected=buffer(200*512);
        auto one=buffer(200*2048),many=buffer(200*2048);
        auto values=static_cast<float *>(selected.contents);
        for(unsigned i=0;i<200*512;++i) values[i]=(int(rng()%2001)-1000)*.0001f;
        for(unsigned format:{4,23,5}) {
            bool down=format==5;
            unsigned bytes=down ? 0 : (format==23 ? 140 : 144)*4096;
            unsigned stride=down ? 2048 : 512;
            auto data=static_cast<unsigned char *>(arena.contents);
            unsigned block=down ? 1408 : format==23 ? 560 : 1152;
            for(unsigned i=0;i<arena.length;++i)
                data[i]=i%block<(format==23 ? 16 : 32) ? 0x21 : rng();
            if(format==23) {
                // R4 starts with four FP32 scales. A repeated 0x21 byte
                // makes every IQ4 weight round to zero in half precision.
                const float scales[]={0x1p-14f,0x1p-15f,-0x1p-14f,-0x1p-15f};
                for(unsigned i=0;i<2*bytes;i+=block)
                    memcpy(data+i,scales,sizeof(scales));
            }
            {
                constexpr unsigned stripes=2048*512/8;
                auto errors=buffer(stripes);
                auto fn=[lib newFunctionWithName:@"check_stripes"];
                auto check=[dev newComputePipelineStateWithFunction:fn error:nil];
                assert(check);
                auto cmd=[queue commandBuffer];
                auto enc=[cmd computeCommandEncoder];
                [enc setComputePipelineState:check];
                [enc setBuffer:arena offset:0 atIndex:0];
                [enc setBuffer:errors offset:0 atIndex:1];
                [enc setBytes:&format length:4 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(stripes/128,1,1)
                     threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                [enc endEncoding];
                [cmd commit];
                [cmd waitUntilCompleted];
                assert(cmd.status==MTLCommandBufferStatusCompleted);
                for(unsigned i=0;i<stripes;++i)
                    assert(!static_cast<unsigned *>(errors.contents)[i]);
            }
            auto name=[NSString stringWithFormat:@"step_expert%u",format];
            auto pipe=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:nil];
            assert(pipe);
            auto small=down ? [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"step_down_small"] error:nil] : nil;
            assert(!down || small);
            auto project=[&](unsigned width,Buffer result) {
                auto desc=static_cast<unsigned *>(tiles.contents);
                unsigned count=0;
                for(unsigned i=0;i<25;) {
                    auto tile=desc+27*count++;
                    tile[0]=0;
                    tile[1]=std::min(width,25-i);
                    for(unsigned j=0;j<tile[1];++j,++i) tile[2+j]=8*i+i%8;
                }
                memset(result.contents,0xff,result.length);
                auto cmd=[queue commandBuffer];
                auto enc=[cmd computeCommandEncoder];
                bool shortGate=moe && !down && (format==4 || format==23) && width>=2 && width<=4;
                bool gateQuad=shortGate && width==2;
                bool quad=down && width>=2 && width<=(moe ? 8 : 6);
                [enc setComputePipelineState:quad ? small : pipe];
                if(shortGate) {
                    auto fn=[lib newFunctionWithName:[NSString stringWithFormat:gateQuad ? @"step_quad%u" : @"step_short%u",format]];
                    [enc setComputePipelineState:[dev newComputePipelineStateWithFunction:fn error:nil]];
                }
                unsigned index=0;
                for(auto b:{arena,down ? selected : q,result,tiles})
                    [enc setBuffer:b offset:0 atIndex:index++];
                [enc setBytes:&bytes length:4 atIndex:index];
                // Exercise the same SIMD widths as the indirect step dispatch.
                unsigned groups=quad || gateQuad ? 2 : width>=2 ? 4 : 1;
                unsigned channels=quad || gateQuad ? 4 : 2;
                [enc dispatchThreadgroups:MTLSizeMake(stride/channels/groups,count,1)
                     threadsPerThreadgroup:MTLSizeMake(32*groups,1,1)];
                [enc endEncoding];
                [cmd commit];
                [cmd waitUntilCompleted];
                assert(cmd.status==MTLCommandBufferStatusCompleted);
            };
            project(1,one);
            for(unsigned width:{2,3,4,5,6,7,8,9,25}) {
                project(width,many);
                assert(!memcmp(one.contents,many.contents,one.length));
                for(unsigned i=0;i<25;++i)
                    assert(std::isfinite(static_cast<float *>(many.contents)[(8*i+i%8)*stride]));
            }
            if(down) {
                // Compare the single-token projection and residual update to
                // the first eight sparse singleton routes followed by expert_post.
                auto picks=buffer(8*3), shared=buffer(2048), scale=buffer(1), inject=buffer(4);
                auto reference=buffer(8192), fused=buffer(8192), input=buffer(8*512);
                for(unsigned i=0;i<8;++i) {
                    unsigned rank=9*i;
                    static_cast<Pick *>(picks.contents)[i]={i,rank,(i+1)/36.f};
                    memcpy(static_cast<float *>(input.contents)+i*512,values+rank*512,512*sizeof(float));
                }
                for(auto b:{shared,scale,inject,reference})
                    for(unsigned i=0;i<b.length/sizeof(float);++i)
                        static_cast<float *>(b.contents)[i]=(int(rng()%2001)-1000)*.001f;
                auto gamma=buffer(8192),residual=buffer(8192),normalized=buffer(8192),expected=buffer(8192);
                memcpy(gamma.contents,reference.contents,reference.length);
                memcpy(residual.contents,reference.contents,reference.length);
                memcpy(fused.contents,reference.contents,reference.length);
                auto cmd=[queue commandBuffer];
                auto enc=[cmd computeCommandEncoder];
                auto bind=[&](NSString *name,std::initializer_list<Buffer> args) {
                    auto fn=[lib newFunctionWithName:name];
                    auto pipeline=[dev newComputePipelineStateWithFunction:fn error:nil];
                    assert(pipeline);
                    [enc setComputePipelineState:pipeline];
                    unsigned i=0;
                    for(auto b:args) [enc setBuffer:b offset:0 atIndex:i++];
                };
                bind(@"expert_post",{reference,one,picks,shared,scale,inject});
                [enc dispatchThreadgroups:MTLSizeMake(4,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                bind(@"hc_norm",{reference,gamma,expected});
                [enc dispatchThreadgroups:MTLSizeMake(4,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
                bind(@"step_expert_norm",{residual,one,picks,shared,scale,inject,gamma,normalized});
                [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                unsigned offsets[8]={};
                bind(@"step_down_one",{arena,input,picks});
                [enc setBytes:offsets length:sizeof(offsets) atIndex:3];
                [enc setBytes:&bytes length:sizeof(bytes) atIndex:4];
                unsigned index=5;
                for(auto b:{shared,scale,inject,fused}) [enc setBuffer:b offset:0 atIndex:index++];
                [enc dispatchThreadgroups:MTLSizeMake(512,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
                [enc endEncoding];
                [cmd commit];
                [cmd waitUntilCompleted];
                assert(cmd.status==MTLCommandBufferStatusCompleted);
                assert(!memcmp(reference.contents,fused.contents,reference.length));
                assert(!memcmp(reference.contents,residual.contents,reference.length));
                assert(!memcmp(expected.contents,normalized.contents,expected.length));
            }
        }
        puts("Q4_K, R4 and Q5_K routed tiles matched singleton execution");
        puts("11 hyperconnection and shared expert widths matched the unfused path");
        puts("25 GDN replay widths, 8 QSA contexts and 15 indirect grids passed");
    }
}
