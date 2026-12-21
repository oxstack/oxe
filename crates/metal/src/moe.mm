#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <initializer_list>
#include <unistd.h>
#include "profile.h"

using Buffer = id<MTLBuffer>;

// The source is fixed by the build. Both the isolated expert probe and
// the production graph use the same entry points. Retain no model data.
struct MiniProgram {
    id<MTLDevice> device;
    NSArray *names;
    NSArray<id<MTLComputePipelineState>> *ops;
    explicit MiniProgram(const char *source) {
        device = MTLCreateSystemDefaultDevice();
        auto options = [MTLCompileOptions new];
        options.mathMode = MTLMathModeSafe;
        options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        NSError *error = nil;
        auto lib = [device newLibraryWithSource:[NSString stringWithUTF8String:source] options:options error:&error];
#ifdef MINI_EXPERIMENTAL
        if (!lib) NSLog(@"MiniCPM5 shader compilation failed: %@", error.localizedDescription);
#endif
        names = @[@"router", @"choose", @"buckets", @"bucket_rows",
                           @"grouped_pair", @"grouped_down4", @"combine", @"mini_norm", @"panel4",
                           @"mini_rotate", @"flash_prefill", @"residual", @"swiglu", @"mini_finish", @"panel6", @"grouped_down6", @"expand4", @"panel16", @"mini_gate_rows", @"mini_attention_gate"];
#ifdef MINI_EXPERIMENTAL
        names = [names arrayByAddingObjectsFromArray:@[@"mini_compact", @"mini_pair", @"mini_down4",
                                                       @"mini_down6", @"mini_head", @"mini_q_gate"]];
#endif
        NSMutableArray *result = [NSMutableArray array];
        for (unsigned i = 0; i < names.count; ++i) {
            auto fn = [lib newFunctionWithName:names[i]];
            if (!fn) return;
            auto op = [device newComputePipelineStateWithFunction:fn error:&error];
            if (op.threadExecutionWidth != 32 || op.maxTotalThreadsPerThreadgroup < 128)
                return;
#ifdef MINI_EXPERIMENTAL
            if (i==20 && op.maxTotalThreadsPerThreadgroup<256) return;
#endif
#ifdef MINI_SHARED_GQA
            if (i==10 && op.maxTotalThreadsPerThreadgroup<512) return;
#endif
            [result addObject:op];
        }
        ops = [result copy];
    }
};

static const MiniProgram &mini_program(const char *source) {
    static const MiniProgram program(source);
    return program;
}

extern "C" void oxe_mini_prepare(const char *source) {
    @autoreleasepool { mini_program(source); }
}

// 15 offsets per block: norms and attention, shared/dense FFN, routed FFN.
struct Mini {
    size_t offsets[28][15], norm, head;
    uint32_t types[28][2], context, stride;
    void *kv;
    float *taps;
    const float *rope;
    void (*ready)(void *, const float *, size_t);
    void *contextPtr;
};

// One fixed-shape routed branch or the complete target prompt. Offsets come from the checked Rust loader.
// All staging and pipeline creation are outside the command timer.
extern "C" bool oxe_moe_probe(const char *source, void *mapping, size_t bytes, const size_t *offset,
                              uint32_t down, float scale, const float *input, float *output,
                              uint32_t rows, double *seconds, const Mini *model) {
    @autoreleasepool {
        auto device = MTLCreateSystemDefaultDevice();
        size_t mask = getpagesize() - 1;
        if (!device.hasUnifiedMemory || device.recommendedMaxWorkingSetSize < (16ull << 30) ||
            !rows || rows > 4096 || !bytes || bytes > (16ull << 30) || (uintptr_t(mapping) & mask) ||
            (down != 4 && down != 6))
            return false;
        size_t length = (bytes + mask) & ~mask;
        if (length > device.maxBufferLength)
            return false;
        auto arena = [device newBufferWithBytesNoCopy:mapping length:length
                                             options:MTLResourceStorageModeShared deallocator:nil];
        auto queue = [device newCommandQueue];
        auto &program = mini_program(source);
        if (program.device!=device || !program.ops) return false;
        auto names = program.names;
        auto ops = program.ops;
        unsigned tiles = (rows * 16 + 63) / 64 + 160;
        auto alloc = [&](size_t words) {
            return [device newBufferWithLength:words * 4 options:MTLResourceStorageModeShared];
        };
        unsigned padded = (rows + 63) & ~63u;
        auto x = alloc(padded * 2048), y = alloc(padded * 2048), prob = alloc(rows * 160);
        auto routes = alloc(rows * 16 * 3), counts = alloc(28 * 160), starts = alloc(161);
        auto experts = alloc(tiles), tokens = alloc(tiles * 64);
        auto hidden = alloc(tiles * 64 * 512), projected = alloc(tiles * 64 * 2048);
        if (!arena || !queue || !x || !y || !prob || !routes || !counts || !starts ||
            !experts || !tokens || !hidden || !projected)
            return false;
        Buffer kv, rope, norm, a, b, k, v, query, context, shared, taps;
        if (model) {
            if (model->context < rows || model->context > 32768 || model->stride < model->context ||
                model->stride > 65536 || (uintptr_t(model->kv) & mask))
                return false;
            size_t len = 28 * 256 * 2 * (model->context + model->stride);
            if ((len & mask) || len > device.maxBufferLength) return false;
            kv = [device newBufferWithBytesNoCopy:model->kv length:len
                                         options:MTLResourceStorageModeShared deallocator:nil];
            rope = [device newBufferWithBytes:model->rope length:rows*128*4 options:MTLResourceStorageModeShared];
            norm = alloc(padded*2048);
            a = alloc(padded*8192);
            b = alloc(padded*8192);
            k = alloc(padded*256);
            v = alloc(padded*256);
            query = alloc(padded*2048);
            context = alloc(padded*4096);
            shared = alloc(padded*2048);
            taps = alloc(model->taps ? rows*5*2048 : 1);
            if (!kv || !rope || !norm || !a || !b || !k || !v || !query || !context || !shared || !taps)
                return false;
        }
        memcpy(x.contents, input, rows*2048*4);
        memset(tokens.contents, 0xff, tokens.length);
        // Short isolated probes otherwise mostly measure the GPU frequency ramp.
        const unsigned warmup = !model && rows<=8 ? 12 : 0;
        for (unsigned run = 0; run < warmup + (model ? 1u : 3u); ++run) {
            memset(counts.contents, 0, counts.length);
            auto cmd = [queue commandBuffer];
            auto enc = [cmd computeCommandEncoder];
            if (!enc) return false;
            StageTimer timer;
            id<MTLSharedEvent> ready = nil;
            if (model && model->ready && model->taps && !timer.enabled)
                ready = [device newSharedEvent];
            if (names.count > 32) return false;
            Buffer gateWeights=nil;
            id<MTLSharedEvent> gateReady=nil, gateDone=nil;
            if (@available(macOS 12.0, *)) {
                if (model && !timer.enabled && rows>=768) {
                    gateWeights=alloc(2048*4096);
                    gateReady=[device newSharedEvent];
                    gateDone=[device newSharedEvent];
                    if(!gateReady || !gateDone || !gateWeights) return false;
                }
            }
            const unsigned parallelLayers=(gateWeights && gateReady && gateDone) ? 26 : 0;
            auto bind = [&](unsigned i, std::initializer_list<Buffer> buffers) {
                timer.begin(i, queue, cmd, enc);
                [enc setComputePipelineState:ops[i]];
                unsigned slot = 0;
                for (auto b : buffers) [enc setBuffer:b offset:0 atIndex:slot++];
            };
            auto send = [&](unsigned width, unsigned height = 1, unsigned threads = 32) {
                [enc dispatchThreadgroups:MTLSizeMake(width, height, 1)
                    threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
            };
            const unsigned promptRows = rows;
            auto routed = [&](Buffer inputRows, const size_t *off, unsigned kind, unsigned layer) {
                const unsigned tiles = (rows * 16 + 63) / 64 + 160;
                bind(0, {inputRows, arena, prob});
                [enc setBufferOffset:off[0] atIndex:1];
                [enc setBytes:&rows length:4 atIndex:3];
                send(40, (rows+7)/8);
#ifdef MINI_EXPERIMENTAL
                if (rows<=8) {
                    bind(20,{prob,arena,routes,counts,starts,experts,tokens});
                    [enc setBufferOffset:off[1] atIndex:1];
                    [enc setBufferOffset:layer*160*4 atIndex:3];
                    [enc setBytes:&scale length:4 atIndex:7];
                    [enc setBytes:&rows length:4 atIndex:8];
                    send(1,1,256);
                    unsigned slots=rows*16;
                    bind(21,{arena,arena,inputRows,hidden,starts,experts,tokens});
                    [enc setBufferOffset:off[2] atIndex:0];
                    [enc setBufferOffset:off[3] atIndex:1];
                    [enc setBytes:&rows length:4 atIndex:7];
                    [enc setBuffer:projected offset:0 atIndex:8];
                    send(32,slots);
                    bind(12,{hidden,projected});
                    send(slots*8*512/32);
                    bind(kind==4 ? 22 : 23,{arena,hidden,projected,starts,experts});
                    [enc setBufferOffset:off[4] atIndex:0];
                    send(64,slots);
                    bind(6,{routes,projected,y});
                    send(64,rows);
                    return;
                }
#endif
                bind(1, {prob, arena, routes, counts});
                [enc setBufferOffset:off[1] atIndex:1];
                [enc setBytes:&scale length:4 atIndex:4];
                [enc setBufferOffset:layer*160*4 atIndex:3];
                send(rows);
                bind(2, {counts, starts, experts});
                [enc setBufferOffset:layer*160*4 atIndex:0];
                send(1);
                bind(3, {routes, starts, tokens});
                send(rows, 1, 16);
                bind(4, {arena, arena, inputRows, hidden, starts, experts, tokens});
                [enc setBuffer:projected offset:0 atIndex:8];
                [enc setBufferOffset:off[2] atIndex:0];
                [enc setBufferOffset:off[3] atIndex:1];
                [enc setBytes:&rows length:4 atIndex:7];
                send(16, tiles, 128);
                bind(12,{hidden,projected});
                send(tiles*64*512/32);
                bind(kind == 4 ? 5 : 15, {arena, hidden, projected, starts, experts});
                [enc setBufferOffset:off[4] atIndex:0];
                send(32, tiles, 128);
                bind(6, {routes, projected, y});
                send(64, rows);
            };
            if (!model) {
                routed(x, offset, down, 0);
            } else {
                size_t residualOffset = 0;
                auto rms = [&](size_t weight) {
                    bind(7, {x, arena, norm});
                    if (residualOffset) [enc setBufferOffset:residualOffset atIndex:0];
                    [enc setBufferOffset:weight atIndex:1];
                    send(rows);
                };
                auto project = [&](size_t weight, unsigned q, unsigned width, unsigned channels,
                                   Buffer inputRows, Buffer dest, bool last=false) {
                    uint32_t shape[] = {q, width, channels, last ? 1u : rows};
                    // Reuse routed output between layers for full dense tiles.
                    if (!last && q == 4 && rows >= 768 && size_t(width)*channels*2 <= projected.length) {
                        bind(16, {arena, projected});
                        [enc setBufferOffset:weight atIndex:0];
                        [enc setBytes:shape length:16 atIndex:2];
                        send(channels/64, width/32, 128);
                        bind(17, {projected,inputRows,dest});
                    } else {
                        bind(q == 4 ? 8 : 14, {arena, inputRows, dest});
                        [enc setBufferOffset:weight atIndex:0];
                        if (last) [enc setBufferOffset:(rows-1)*width*4 atIndex:1];
                    }
                    [enc setBytes:shape length:16 atIndex:3];
                    send(channels/64, last ? 1 : (rows+63)/64, 128);
                };
                unsigned tap = 0;
                for (unsigned l=0; l<28; ++l) {
                    const auto w = model->offsets[l];
                    rms(w[0]);
                    if (l<parallelLayers) {
                        bind(18,{arena,gateWeights});
                        [enc setBufferOffset:w[4] atIndex:0];
                        send(2048*4096/4/128,1,128);
                        [enc endEncoding];
                        [cmd encodeSignalEvent:gateReady value:l+1];
                        enc=[cmd computeCommandEncoder];
                        if (!enc) return false;
                    }
#ifdef MINI_EXPERIMENTAL
                    bool paired=l>=parallelLayers && rows<768;
                    if (paired) {
                        bind(25,{arena,arena,norm,a,b});
                        [enc setBufferOffset:w[1] atIndex:0];
                        [enc setBufferOffset:w[4] atIndex:1];
                        [enc setBytes:&rows length:4 atIndex:5];
                        send(128,(rows+63)/64,128);
                    }
#else
                    constexpr bool paired=false;
#endif
                    if (!paired) project(w[1],4,2048,4096,norm,a);
                    project(w[2],4,2048,256,norm,k);
                    project(w[3],model->types[l][0],2048,256,norm,v);
                    if (!paired && l>=parallelLayers) project(w[4],4,2048,4096,norm,b);
                    uint32_t args[] = {model->stride,l,model->context,rows};
                    bind(9,{a,k,v,query,kv,rope});
                    [enc setBytes:args length:16 atIndex:6];
                    [enc setBuffer:hidden offset:0 atIndex:7];
                    send(64,(rows+31)&~31u);
                    bind(10,{query,hidden,context,a});
                    [enc setBytes:args length:16 atIndex:4];
#ifdef MINI_SHARED_GQA
                    send(2,(rows+7)/8,512);
#else
                    send(32,(rows+7)/8);
#endif
                    if (l<parallelLayers) {
                        [enc endEncoding];
                        [cmd encodeWaitForEvent:gateDone value:l+1];
                        enc=[cmd computeCommandEncoder];
                        if (!enc) return false;
                    }
                    bind(19,{context,b,a});
                    send(rows*16,1,128);
                    project(w[5],4,4096,2048,context,shared);
                    bind(11,{x,shared});
                    send(64*rows);
                    // Layer 27 has written every KV row. The last DSpark
                    // tap was layer 25. Only the final residual feeds the
                    // vocabulary head, so compact its FFN into scratch row 0.
                    if (l == 27) {
                        residualOffset = (rows-1)*2048*sizeof(float);
                        rows = 1;
                    }
                    rms(w[6]);
                    unsigned width = l ? 512 : 8192;
                    project(w[7],4,2048,width,norm,a);
                    project(w[8],4,2048,width,norm,b);
                    bind(12,{a,b});
                    send(rows*width/32);
                    project(w[9],model->types[l][1],width,2048,a,shared);
                    if (l) routed(norm,w+10,model->types[l][1],l);
                    bind(13,{x,shared,y,l <= 25 ? taps : b});
                    if (residualOffset) [enc setBufferOffset:residualOffset atIndex:0];
                    bool save = model->taps && (l==1 || l==7 || l==13 || l==19 || l==25);
                    uint32_t finish[] = {l,save ? tap++ : 5u};
                    [enc setBytes:finish length:8 atIndex:4];
                    send(64,rows);
                    // The last draft feature is now final. The remaining
                    // layers never touch the feature buffer again.
                    if (ready && l == 25) {
                        [enc endEncoding];
                        [cmd encodeSignalEvent:ready value:1];
                        enc = [cmd computeCommandEncoder];
                        if (!enc) return false;
                    }
                }
                rms(model->norm);
                // Last row only. Reuse the routed workspace for the 64-row
                // padded head, which fits even at the minimum tile count.
#ifdef MINI_EXPERIMENTAL
                bind(24,{arena,norm,projected});
                [enc setBufferOffset:model->head atIndex:0];
                send(130560/32);
#else
                project(model->head,6,2048,130560,norm,projected,true);
#endif
                rows = promptRows; // CPU gate overlap below still covers all rows.
            }
            [enc endEncoding];
            [cmd commit];
            if (@available(macOS 12.0, *)) {
                for(unsigned l=0;l<parallelLayers;++l) {
                    while (![gateReady waitUntilSignaledValue:l+1 timeoutMS:100]) {
                        if (cmd.status>=MTLCommandBufferStatusCompleted) return false;
                    }
                    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,rows,4096,2048,1.f,
                                (const float *)norm.contents,2048,(const float *)gateWeights.contents,2048,
                                0.f,(float *)b.contents,4096);
                    gateDone.signaledValue=l+1;
                }
            }
            if (ready) {
                if (@available(macOS 12.0, *)) {
                    while (cmd.status < MTLCommandBufferStatusCompleted) {
                        if ([ready waitUntilSignaledValue:1 timeoutMS:100]) {
                            model->ready(model->contextPtr, (const float *)taps.contents, taps.length/4);
                            break;
                        }
                    }
                }
            }
            [cmd waitUntilCompleted];
            if (!timer.ok || cmd.status != MTLCommandBufferStatusCompleted) return false;
            timer.report(cmd, names, promptRows);
            if (run>=warmup) seconds[run-warmup] = cmd.GPUEndTime - cmd.GPUStartTime;
        }
        if (model) {
            memcpy(output, projected.contents, 130560*4);
            if (model->taps) memcpy(model->taps,taps.contents,taps.length);
        } else {
            // For up to eight rows every active expert owns exactly one tile.
            if (rows<=8)
                fprintf(stderr,"Metal probe unique_experts=%u\n",((const uint32_t *)starts.contents)[160]);
            memcpy(output,y.contents,rows*2048*4);
        }
        return true;
    }
}
