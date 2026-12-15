#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <initializer_list>
#include <unistd.h>

using Buffer = id<MTLBuffer>;

// 15 offsets per block: norms and attention, shared/dense FFN, routed FFN.
struct Mini {
    size_t offsets[28][15], norm, head;
    uint32_t types[28][2], context, stride;
    void *kv;
    float *taps;
    const float *rope;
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
        auto options = [MTLCompileOptions new];
        options.mathMode = MTLMathModeSafe;
        options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        NSError *error = nil;
        auto lib = [device newLibraryWithSource:[NSString stringWithUTF8String:source] options:options error:&error];
        NSArray *names = @[@"router", @"choose", @"buckets", @"bucket_rows",
                           @"grouped_pair", @"grouped_down", @"combine", @"mini_norm", @"matrix_panel",
                           @"mini_rotate", @"flash_prefill", @"residual", @"swiglu", @"mini_finish"];
        id<MTLComputePipelineState> ops[14];
        for (unsigned i = 0; i < (14u); ++i) {
            auto fn = [lib newFunctionWithName:names[i]];
            if (!fn) return false;
            ops[i] = [device newComputePipelineStateWithFunction:fn error:&error];
            if (ops[i].threadExecutionWidth != 32 || ops[i].maxTotalThreadsPerThreadgroup < 128)
                return false;
        }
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
        for (unsigned run = 0; run < (model ? 1u : 3u); ++run) {
            memset(counts.contents, 0, counts.length);
            auto cmd = [queue commandBuffer];
            auto enc = [cmd computeCommandEncoder];
            if (!enc) return false;
            auto bind = [&](unsigned i, std::initializer_list<Buffer> buffers) {
                [enc setComputePipelineState:ops[i]];
                unsigned slot = 0;
                for (auto b : buffers) [enc setBuffer:b offset:0 atIndex:slot++];
            };
            auto send = [&](unsigned width, unsigned height = 1, unsigned threads = 32) {
                [enc dispatchThreadgroups:MTLSizeMake(width, height, 1)
                    threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
            };
            auto routed = [&](Buffer inputRows, const size_t *off, unsigned kind, unsigned layer) {
                bind(0, {inputRows, arena, prob});
                [enc setBufferOffset:off[0] atIndex:1];
                send(160, rows);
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
                bind(5, {arena, hidden, projected, starts, experts});
                [enc setBufferOffset:off[4] atIndex:0];
                [enc setBytes:&kind length:4 atIndex:5];
                send(32, tiles, 128);
                bind(6, {routes, projected, y});
                send(64, rows);
            };
            if (!model) {
                routed(x, offset, down, 0);
            } else {
                auto rms = [&](size_t weight) {
                    bind(7, {x, arena, norm});
                    [enc setBufferOffset:weight atIndex:1];
                    send(rows);
                };
                auto project = [&](size_t weight, unsigned q, unsigned width, unsigned channels,
                                   Buffer inputRows, Buffer dest, bool last=false) {
                    bind(8, {arena, inputRows, dest});
                    [enc setBufferOffset:weight atIndex:0];
                    if (last) [enc setBufferOffset:(rows-1)*width*4 atIndex:1];
                    uint32_t shape[] = {q, width, channels, last ? 1u : rows};
                    [enc setBytes:shape length:16 atIndex:3];
                    send(channels/64, last ? 1 : padded/64, 128);
                };
                unsigned tap = 0;
                for (unsigned l=0; l<28; ++l) {
                    const auto w = model->offsets[l];
                    rms(w[0]);
                    project(w[1],4,2048,4096,norm,a);
                    project(w[2],4,2048,256,norm,k);
                    project(w[3],model->types[l][0],2048,256,norm,v);
                    project(w[4],4,2048,4096,norm,b);
                    uint32_t args[] = {model->stride,l,model->context,rows};
                    bind(9,{a,k,v,query,kv,rope});
                    [enc setBytes:args length:16 atIndex:6];
                    send(64,rows);
                    bind(10,{query,kv,context,b});
                    [enc setBytes:args length:16 atIndex:4];
                    send(32,(rows+7)/8);
                    project(w[5],4,4096,2048,context,shared);
                    bind(11,{x,shared});
                    send(64*rows);
                    rms(w[6]);
                    unsigned width = l ? 512 : 8192;
                    project(w[7],4,2048,width,norm,a);
                    project(w[8],4,2048,width,norm,b);
                    bind(12,{a,b});
                    send(rows*width/32);
                    project(w[9],model->types[l][1],width,2048,a,shared);
                    if (l) routed(norm,w+10,model->types[l][1],l);
                    bind(13,{x,shared,y,taps});
                    bool save = model->taps && (l==1 || l==7 || l==13 || l==19 || l==25);
                    uint32_t finish[] = {l,save ? tap++ : 5u};
                    [enc setBytes:finish length:8 atIndex:4];
                    send(64,rows);
                }
                rms(model->norm);
                // Last row only. Reuse the routed workspace for the 64-row
                // padded head, which fits even at the minimum tile count.
                project(model->head,6,2048,130560,norm,projected,true);
            }
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) return false;
            seconds[run] = cmd.GPUEndTime - cmd.GPUStartTime;
        }
        if (model) {
            memcpy(output, projected.contents, 130560*4);
            if (model->taps) memcpy(model->taps,taps.contents,taps.length);
        } else {
            memcpy(output,y.contents,rows*2048*4);
        }
        return true;
    }
}
