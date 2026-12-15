// Run from the repo root after building with
// clang++ -O2 -std=c++17 -fobjc-arc -framework Foundation -framework Metal tools/lab/macos/metal_prefill.mm
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

struct Block {
    __fp16 scale;
    int8_t codes[32];
};
static_assert(sizeof(Block) == 34);

// CPU control follows the four-vector reduction in fg_gdn_slab4_step.
static float reduce16(const float *a) {
    float r[4];
    for (int i = 0; i < 4; ++i)
        r[i] = (a[i]+a[i+8]) + (a[i+4]+a[i+12]);
    return (r[0]+r[1]) + (r[2]+r[3]);
}

template<unsigned Rows>
static bool check_gdn(id<MTLDevice> dev, id<MTLCommandQueue> queue, MTLCompileOptions *options) {
    NSError *err = nil;
    auto source = [NSString stringWithContentsOfFile:@"crates/metal/src/gdn.metal"
                                            encoding:NSUTF8StringEncoding error:&err];
    if (!source) return false;
    auto lib = [dev newLibraryWithSource:source options:options error:&err];
    auto fn = [lib newFunctionWithName:@"gdn_prefill"];
    auto pipe = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
    if (!pipe || pipe.threadExecutionWidth != 32) {
        NSLog(@"%@", err);
        return false;
    }
    constexpr unsigned rows = Rows;
    std::mt19937 rng(73);
    std::vector<float> q(rows*2048), k(q.size()), v(rows*4096), gates(rows*64);
    std::vector<float> state(32*128*128), out(v.size());
    for (auto *vec : {&q,&k,&v,&state})
        for (float &x : *vec) x = (int(rng()%255)-127)/1024.f;
    for (unsigned i = 0; i < gates.size(); i += 2) {
        gates[i] = std::exp(-float(rng()%127)/512.f);
        gates[i+1] = (rng()%256)/256.f;
    }
    auto initial = state;
    auto cmd = [queue commandBuffer];
    auto enc = [cmd computeCommandEncoder];
    if (!enc) return false;
    [enc setComputePipelineState:pipe];
    id<MTLBuffer> buffers[6];
    unsigned index = 0;
    for (auto *vec : {&q,&k,&v,&gates,&state,&out}) {
        buffers[index] = [dev newBufferWithBytes:vec->data() length:vec->size()*sizeof(float)
                                         options:MTLResourceStorageModeShared];
        if (!buffers[index]) return false;
        [enc setBuffer:buffers[index] offset:0 atIndex:index];
        ++index;
    }
    [enc setBytes:&rows length:sizeof(rows) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(64,32,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    [enc endEncoding];
    [cmd commit];
    if constexpr (rows <= 64) {
        for (unsigned t = 0; t < rows; ++t) {
            for (unsigned h = 0; h < 32; ++h) {
                unsigned x = (t*16+h%16)*128;
                for (unsigned r = 0; r < 128; ++r) {
                    unsigned y = (t*32+h)*128+r;
                    float *s = state.data() + (h*128+r)*128;
                    float kdot[16] = {}, qdot[16] = {};
                    for (unsigned i = 0; i < 128; ++i) {
                        s[i] *= gates[(t*32+h)*2];
                        kdot[i%16] = std::fma(s[i],k[x+i],kdot[i%16]);
                    }
                    float delta = (v[y]-reduce16(kdot))*gates[(t*32+h)*2+1];
                    for (unsigned i = 0; i < 128; ++i) {
                        s[i] = std::fma(k[x+i],delta,s[i]);
                        qdot[i%16] = std::fma(s[i],q[x+i],qdot[i%16]);
                    }
                    out[y] = reduce16(qdot)*(1.f/std::sqrt(128.f));
                }
            }
        }
    }
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) return false;
    if constexpr (rows <= 64) {
        if (memcmp(buffers[4].contents,state.data(),state.size()*sizeof(float)) ||
            memcmp(buffers[5].contents,out.data(),out.size()*sizeof(float))) return false;
    } else {
        // Long-shape comparison uses the sequential GPU kernel as oracle.
        memcpy(state.data(),buffers[4].contents,state.size()*sizeof(float));
        memcpy(out.data(),buffers[5].contents,out.size()*sizeof(float));
    }
    memcpy(buffers[4].contents,initial.data(),initial.size()*sizeof(float));
    memset(buffers[5].contents,0,out.size()*sizeof(float));
    auto gram = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gdn_gram"] error:&err];
    auto wy = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gdn_wy"] error:&err];
    constexpr unsigned chunks = (rows+7)/8;
    auto blocks = [dev newBufferWithLength:chunks*32*144*sizeof(float) options:MTLResourceStorageModeShared];
    if (!gram || !wy || !blocks) return false;
    auto chunked = [queue commandBuffer];
    enc = [chunked computeCommandEncoder];
    if (!enc) return false;
    [enc setComputePipelineState:gram];
    [enc setBuffer:buffers[0] offset:0 atIndex:0];
    [enc setBuffer:buffers[1] offset:0 atIndex:1];
    [enc setBuffer:buffers[3] offset:0 atIndex:2];
    [enc setBuffer:blocks offset:0 atIndex:3];
    [enc setBytes:&rows length:4 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(chunks,32,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    [enc setComputePipelineState:wy];
    for (unsigned i=0; i<6; ++i) [enc setBuffer:buffers[i] offset:0 atIndex:i];
    [enc setBytes:&rows length:4 atIndex:6];
    [enc setBuffer:blocks offset:0 atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(16,32,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    [enc endEncoding];
    [chunked commit];
    [chunked waitUntilCompleted];
    if (chunked.status != MTLCommandBufferStatusCompleted) return false;
    float worst = 0;
    index = 4;
    for (auto *vec : {&state,&out}) {
        auto actual = static_cast<const float *>(buffers[index++].contents);
        for (float expected : *vec) {
            if (!std::isfinite(*actual)) return false;
            worst = std::max(worst,std::abs(*actual++ - expected));
        }
    }
    printf("GDN WY rows=%u state and output max_abs=%.9g sequential_ms=%.3f WY_ms=%.3f\n",
           rows,worst,1000*(cmd.GPUEndTime-cmd.GPUStartTime),1000*(chunked.GPUEndTime-chunked.GPUStartTime));
    return worst < 1e-5f;
}

// The product rounds to -1.5f before FCVTNS on the full four-row path.
// A single biased FMA on the same input rounds to -1 on the scalar tail.
static bool check_rounding(id<MTLDevice> dev, id<MTLCommandQueue> queue, id<MTLLibrary> lib) {
    constexpr unsigned rows = 11;
    auto fn = [lib newFunctionWithName:@"pack_act"];
    auto pipeline = fn ? [dev newComputePipelineStateWithFunction:fn error:nil] : nil;
    if (!pipeline || pipeline.threadExecutionWidth != 32) return false;
    auto input = [dev newBufferWithLength:rows*256*4 options:MTLResourceStorageModeShared];
    auto output = [dev newBufferWithLength:12*292 options:MTLResourceStorageModeShared];
    if (!input || !output) return false;
    auto x = static_cast<float *>(input.contents);
    std::fill_n(x,rows*256,0.f);
    for (unsigned i=0; i<rows; ++i) {
        x[i*256] = 2.f;
        x[i*256+1] = 0x1.83060cp-6f;
    }
    auto cmd = [queue commandBuffer];
    auto enc = [cmd computeCommandEncoder];
    if (!enc) return false;
    [enc setComputePipelineState:pipeline];
    [enc setBuffer:input offset:0 atIndex:0];
    [enc setBuffer:output offset:0 atIndex:1];
    unsigned shape[] = {6,1,0,rows};
    [enc setBytes:shape length:sizeof(shape) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1,rows,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) return false;
    auto codes = static_cast<const int8_t *>(output.contents);
    for (unsigned i=0; i<rows; ++i) {
        unsigned j = i/4*1168 + 16 + i%4*8;
        if (codes[j]!=-127 || codes[j+1]!=(i<8 ? -2 : -1)) return false;
    }
    return true;
}

// The CPU gate reads FP32 rows produced from the ggml Q8_0 x4 layout.
// Exercise all four row lanes, both halves of the matrix and signed codes.
static bool check_gate(id<MTLDevice> dev, id<MTLCommandQueue> queue, MTLCompileOptions *options) {
    auto text=[NSString stringWithContentsOfFile:@"crates/qwen4exp/csrc/chain.metal"
                                         encoding:NSUTF8StringEncoding error:nil];
    if (!text) return false;
    auto begin=[text rangeOfString:@"kernel void gate_rows"].location;
    auto end=[text rangeOfString:@"kernel void hc_inject"].location;
    if (begin==NSNotFound || end==NSNotFound || begin>=end) return false;
    auto code=[text substringWithRange:NSMakeRange(begin,end-begin)];
    auto src=[@"#include <metal_stdlib>\nusing namespace metal;\n" stringByAppendingString:code];
    auto lib=[dev newLibraryWithSource:src options:options error:nil];
    auto fn=[lib newFunctionWithName:@"gate_rows"];
    auto pipe=fn ? [dev newComputePipelineStateWithFunction:fn error:nil] : nil;
    constexpr unsigned rows=8, width=2048;
    struct Pack { __fp16 scales[4]; int8_t codes[4][4][8]; };
    static_assert(sizeof(Pack)==136);
    auto raw=[dev newBufferWithLength:rows*width/128*sizeof(Pack) options:MTLResourceStorageModeShared];
    auto out=[dev newBufferWithLength:rows*width*4 options:MTLResourceStorageModeShared];
    if (!pipe || !raw || !out) return false;
    std::vector<float> expected(rows*width);
    auto blocks=static_cast<Pack *>(raw.contents);
    for (unsigned i=0;i<rows;++i) {
        for (unsigned j=0;j<width;++j) {
            auto &b=blocks[i/4*(width/32)+j/32];
            auto &scale=b.scales[i%4];
            scale=(i*17+j/32+1)/321.f;
            auto &code=b.codes[(j/8)%4][i%4][j%8];
            code=int((i*83+j*13)%256)-128;
            expected[i*width+j]=float(scale)*code;
        }
    }
    auto cmd=[queue commandBuffer];
    auto enc=[cmd computeCommandEncoder];
    [enc setComputePipelineState:pipe];
    [enc setBuffer:raw offset:0 atIndex:0];
    [enc setBuffer:out offset:0 atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(rows*width/512,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status!=MTLCommandBufferStatusCompleted ||
        memcmp(expected.data(),out.contents,expected.size()*sizeof(float))) return false;
    printf("Q8_0 x4 gate rows match FP32 expansion bitwise\n");
    return true;
}

// Check every top-512 candidate list, including ties and incomplete tails.
static bool check_pools(id<MTLDevice> dev,id<MTLCommandQueue> cq,MTLCompileOptions *options) {
    auto text=[NSString stringWithContentsOfFile:@"crates/qwen4exp/csrc/chain.metal"
                                         encoding:NSUTF8StringEncoding error:nil];
    if(!text) return false;
    auto start=[text rangeOfString:@"kernel void qsa_indices"];
    if(start.location==NSNotFound) return false;
    auto src=[@"#include <metal_stdlib>\nusing namespace metal;\n" stringByAppendingString:[text substringFromIndex:start.location]];
    auto lib=[dev newLibraryWithSource:src options:options error:nil];
    if(!lib) return false;
    auto pipe=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"qsa_indices"] error:nil];
    if(!pipe)return false;
    constexpr unsigned rows=6144;
    auto q=[dev newBufferWithLength:rows*512*4 options:MTLResourceStorageModeShared];
    auto k=[dev newBufferWithLength:rows/4*128*2 options:MTLResourceStorageModeShared];
    auto sel=[dev newBufferWithLength:rows*2052*4 options:MTLResourceStorageModeShared];
    for(unsigned i=0;i<rows;++i)((float*)q.contents)[i*512]=i%2;
    for(unsigned i=0;i<rows/4;++i)((__fp16*)k.contents)[i*128]=(i*173)%97;
    auto cmd=[cq commandBuffer];
    auto enc=[cmd computeCommandEncoder];
    [enc setComputePipelineState:pipe];
    [enc setBuffer:q offset:0 atIndex:0];
    [enc setBuffer:k offset:0 atIndex:1];
    [enc setBuffer:sel offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(rows,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
    [enc endEncoding];[cmd commit];[cmd waitUntilCompleted];
    if(cmd.status!=MTLCommandBufferStatusCompleted)return false;
    for(unsigned t=0;t<rows;++t) {
        std::vector<unsigned> idx;
        unsigned n=(t+1)/4;
        for(unsigned i=0;i<n;++i)idx.push_back(i);
        if(n>512) {
            if(t%2) std::stable_sort(idx.begin(),idx.end(),[](unsigned i,unsigned j){return (i*173)%97>(j*173)%97;});
            idx.resize(512);
            std::sort(idx.begin(),idx.end());
        }
        auto m=(unsigned*)sel.contents+t*2052;
        if(m[0]!=idx.size()*4+(t+1)%4)return false;
        for(unsigned i=0;i<m[0];++i) {
            unsigned j=i/4<idx.size()?idx[i/4]:n;
            if(m[i+1]!=j*4+i%4) {printf("mismatch t=%u i=%u got=%u want=%u\n",t,i,m[i+1],j*4+i%4);return false;}
        }
    }
    printf("QSA selection 6144/6144 rows OK %.3fms\n",(cmd.GPUEndTime-cmd.GPUStartTime)*1000);
    return true;
}

// Compare disjoint, non-prefix selections against a scalar FP32 softmax.
static bool check_qsa(id<MTLDevice> dev, id<MTLCommandQueue> queue, MTLCompileOptions *options) {
    auto source = [NSString stringWithContentsOfFile:@"crates/qwen4exp/csrc/qsa.metal"
                                            encoding:NSUTF8StringEncoding error:nil];
    if (!source) return false;
    auto lib = [dev newLibraryWithSource:source options:options error:nil];
    auto fn = [lib newFunctionWithName:@"qsa"];
    if (!fn) return false;
    auto pipe = [dev newComputePipelineStateWithFunction:fn error:nil];
    if (pipe.threadExecutionWidth != 32) return false;
    constexpr unsigned rows=7, keys=256, width=131;
    auto alloc=[&](unsigned bytes) {
        return [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    };
    id<MTLBuffer> buffers[] = {alloc(rows*16384),alloc(keys*544),alloc(keys*544),
                               alloc(rows*width*4),alloc(rows*16384)};
    for (auto b:buffers) if (!b) return false;
    std::mt19937 rng(124);
    auto q=static_cast<float *>(buffers[0].contents);
    auto k=static_cast<Block *>(buffers[1].contents);
    auto v=static_cast<Block *>(buffers[2].contents);
    auto mask=static_cast<unsigned *>(buffers[3].contents);
    auto out=static_cast<float *>(buffers[4].contents);
    for (unsigned i=0;i<rows*4096;++i) q[i]=float(int(rng()%256)-128)/128;
    for (auto ptr:{k,v}) for (unsigned i=0;i<keys*16;++i) {
        ptr[i].scale=0.002f*(1+rng()%4);
        for (auto &x:ptr[i].codes) x=int(rng()%255)-127;
    }
    unsigned counts[]={1,7,31,32,33,65,127};
    for (unsigned t=0;t<rows;++t) {
        mask[t*width]=counts[t];
        for (unsigned j=0;j<counts[t];++j) mask[t*width+1+j]=2*j+(t&1);
    }
    auto cmd=[queue commandBuffer];
    auto enc=[cmd computeCommandEncoder];
    [enc setComputePipelineState:pipe];
    for (unsigned i=0;i<5;++i) [enc setBuffer:buffers[i] offset:0 atIndex:i];
    unsigned shape[]={width,8,keys*8,0};
    [enc setBytes:shape length:sizeof(shape) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(2,rows,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status!=MTLCommandBufferStatusCompleted) return false;
    float worst=0;
    for (unsigned t=0;t<rows;++t) for (unsigned h=0;h<16;++h) {
        float total=0, sum[256]={};
        unsigned offset=(t*16+h)*256;
        for (unsigned j=0;j<counts[t];++j) {
            unsigned base=(h/8*keys+mask[t*width+1+j])*8;
            auto elem=[&](const Block *data,unsigned d) {
                auto &b=data[base+d/32];
                return float(b.scale)*b.codes[d%32];
            };
            float dot=0;
            for (unsigned d=0;d<256;++d) dot+=q[offset+d]*elem(k,d);
            float p=std::exp(dot/16);
            total+=p;
            for (unsigned d=0;d<256;++d) sum[d]+=p*elem(v,d);
        }
        for (unsigned d=0;d<256;++d) {
            float diff=std::abs(sum[d]/total-out[offset+d]);
            if (!std::isfinite(diff)) return false;
            worst=std::max(worst,diff);
        }
    }
    printf("QSA sparse heads=16 max_abs=%.8f\n",worst);
    return worst<0.001f;
}

int main() {
    @autoreleasepool {
        auto dev = MTLCreateSystemDefaultDevice();
        NSError *err = nil;
        auto src = [NSString stringWithContentsOfFile:@"crates/metal/src/graph.metal"
                                             encoding:NSUTF8StringEncoding error:&err];
        if (!src) return 1;
        auto options = [MTLCompileOptions new];
        options.mathMode = MTLMathModeSafe;
        options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        auto lib = [dev newLibraryWithSource:src options:options error:&err];
        auto fn = [lib newFunctionWithName:@"flash_prefill"];
        auto pipeline = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
        if (!pipeline || pipeline.threadExecutionWidth != 32) {
            NSLog(@"%@", err);
            return 1;
        }
        auto staged = [dev newLibraryWithSource:[@"#define EXPAND_KV 1\n" stringByAppendingString:src]
                                        options:options error:&err];
        if (!staged) { NSLog(@"%@", err); return 1; }
        auto expand = [dev newComputePipelineStateWithFunction:[staged newFunctionWithName:@"expand_kv"] error:&err];
        auto packed = [dev newComputePipelineStateWithFunction:[staged newFunctionWithName:@"flash_prefill"] error:&err];
        if (!expand || !packed) return 1;
        auto queue = [dev newCommandQueue];
        if (!check_gate(dev,queue,options)) return 1;
        if (!check_pools(dev,queue,options)) return 1;
        if (!check_qsa(dev,queue,options)) return 1;
        if (!check_rounding(dev, queue, lib)) return 1;
        puts("Q8_K panel and scalar tail rounding match CPU");
        if (!check_gdn<37>(dev, queue, options)) return 1;
        puts("Sequential GDN state and output match CPU bitwise at 37 rows");
        if (!check_gdn<5548>(dev, queue, options)) return 1;
        std::mt19937 rng(42);
        // Include a partially visible final key tile, an unaligned prefix,
        // all GQA heads, and both sides of the old capacity boundary.
        for (unsigned prefix : {0u, 5u, 499u, 2401u, 4059u}) {
            constexpr unsigned rows = 37;
            unsigned n = prefix + rows;
            std::vector<Block> query(rows*192), kv(n*64);
            for (auto *blocks : {&query, &kv}) {
                for (auto &b : *blocks) {
                    b.scale = (1 + rng()%8) / 512.f;
                    for (auto &c : b.codes) c = int(rng()%255) - 127;
                }
            }
            auto buffer = [&](std::vector<Block> &x) {
                return [dev newBufferWithBytes:x.data() length:x.size()*sizeof(Block)
                                       options:MTLResourceStorageModeShared];
            };
            auto q = buffer(query);
            // Exercise the final logical layer in the production plane layout.
            auto cache = [dev newBufferWithLength:44*n*64*sizeof(Block) options:MTLResourceStorageModeShared];
            if (!cache) return 1;
            auto dst = static_cast<Block *>(cache.contents);
            for (unsigned t=0; t<n; ++t)
                for (unsigned h=0; h<16; ++h)
                    memcpy(dst+(((h/8*44+43)*8+h%8)*n+t)*4, &kv[t*64+h*4], 4*sizeof(Block));
            auto output = [dev newBufferWithLength:rows*6144*sizeof(float) options:MTLResourceStorageModeShared];
            auto cmd = [queue commandBuffer];
            auto enc = [cmd computeCommandEncoder];
            if (!q || !cache || !output || !enc) return 1;
            unsigned args[] = {prefix, 43, n, rows};
            [enc setComputePipelineState:pipeline];
            [enc setBuffer:q offset:0 atIndex:0];
            [enc setBuffer:cache offset:0 atIndex:1];
            [enc setBuffer:output offset:0 atIndex:2];
            [enc setBytes:args length:sizeof(args) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(48,(rows+7)/8,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            unsigned stride = (n+31)&~31u;
            auto scratch = [dev newBufferWithLength:stride*1024*4 options:MTLResourceStorageModeShared];
            auto actual = [dev newBufferWithLength:output.length options:MTLResourceStorageModeShared];
            if (!scratch || !actual) return 1;
            [enc setComputePipelineState:expand];
            [enc setBuffer:cache offset:0 atIndex:0];
            [enc setBuffer:scratch offset:0 atIndex:1];
            [enc setBytes:args length:sizeof(args) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(32,stride,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            [enc setComputePipelineState:packed];
            [enc setBuffer:q offset:0 atIndex:0];
            [enc setBuffer:scratch offset:0 atIndex:1];
            [enc setBuffer:actual offset:0 atIndex:2];
            [enc setBytes:args length:sizeof(args) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(48,(rows+7)/8,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) return 1;
            if (memcmp(output.contents, actual.contents, output.length)) {
                fprintf(stderr, "Staged KV differs at prefix %u\n", prefix);
                return 1;
            }
            double worst = 0;
            for (unsigned t : {0u, 7u, 8u, 31u, 32u, rows-1}) {
                for (unsigned h = 0; h < 48; ++h) {
                    double sum[128] = {}, mass = 0;
                    for (unsigned j = 0; j <= prefix+t; ++j) {
                        const Block *k = &kv[j*64+h/6*4];
                        double dot = 0;
                        for (unsigned i = 0; i < 4; ++i) {
                            auto &a = query[(t*48+h)*4+i];
                            int d = 0;
                            for (int c = 0; c < 32; ++c) d += a.codes[c]*k[i].codes[c];
                            dot += double(d)*a.scale*k[i].scale;
                        }
                        double p = std::exp(dot/std::sqrt(128.));
                        mass += p;
                        for (int c = 0; c < 128; ++c) {
                            auto &v = k[32+c/32];
                            sum[c] += p*v.scale*v.codes[c%32];
                        }
                    }
                    for (int c = 0; c < 128; ++c) {
                        float y = static_cast<float *>(output.contents)[(t*48+h)*128+c];
                        if (!std::isfinite(y)) return 1;
                        worst = std::max(worst, std::abs(y-sum[c]/mass));
                    }
                }
            }
            printf("prefix=%u max_abs=%.8f\n", prefix, worst);
            if (worst > 0.001) return 1;
        }
    }
}
