#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <memory>
#include <new>
#include <unistd.h>
#include "profile.h"
#include "layer_stream.h"

// The Rust loader checks every layout and extent before constructing a graph.
// Tensor order: embedding, final norm, head, then 9 tensors per physical layer.
struct Tensor {
    size_t offset;
    size_t bytes;
    uint32_t q, k, n;
};
using Buffer = id<MTLBuffer>;
enum Op {
    Embed,
    Norm,
    Pack,
    Rotate,
    Attention,
    Add,
    Swi,
    Max,
    Q6,
    Q6Batch,
    Q8,
    Q8Batch,
    Tap,
    Q6Wide,
    Q8Wide,
    Panel6,
    Panel8,
    MatrixVerify,
    Flash,
    Exact6,
    Exact8,
    Expand6,
    Panel16,
    ExpandKV,
    Count
};
constexpr unsigned Tensors = 3 + 22 * 9;
struct GraphProgram {
    id<MTLDevice> device=MTLCreateSystemDefaultDevice();
    NSArray *names;
    id<MTLComputePipelineState> pipeline[Count]={};
    bool valid=false;

    explicit GraphProgram(const char *source) {
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.mathMode = MTLMathModeSafe;
        options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        NSError *error = nil;
        auto lib = [device newLibraryWithSource:[NSString stringWithUTF8String:source]
                                        options:options
                                          error:&error];
        names = @[
            @"embed", @"rms", @"pack_act", @"rotate_cache", @"attend", @"residual", @"swiglu", @"winner",
            @"paired_one", @"paired_four", @"group_one", @"group_four", @"tap_hidden", @"paired_eight",
            @"group_eight", @"panel6", @"panel8", @"matrix_verify", @"flash_prefill", @"exact6", @"exact8", @"expand6", @"panel16", @"expand_kv"
        ];
        for (unsigned i = 0; i < Count; ++i) {
            auto fn = [lib newFunctionWithName:names[i]];
            if (fn)
                pipeline[i] = [device newComputePipelineStateWithFunction:fn error:&error];
            if (pipeline[i].threadExecutionWidth != 32 || (i == Max && pipeline[i].maxTotalThreadsPerThreadgroup < 256)) {
                if (error)
                    fprintf(stderr, "Metal graph: %s\n", error.localizedDescription.UTF8String);
                return;
            }
        }
        valid=true;
    }
};

static const GraphProgram &resident_program(const char *source) {
    static GraphProgram program(source);
    return program;
}

extern "C" void oxe_graph_prepare(const char *source) {
    @autoreleasepool { resident_program(source); }
}

struct Graph {
    unsigned capacity, kvCapacity;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
    id<MTLResidencySet> pinned=nil;
    ~Graph() {
        if (@available(macOS 15.0,*)) {
            if (pinned) [queue removeResidencySet:pinned];
        }
    }
#endif
    NSArray *names;
    Buffer tokenIds, expanded;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pipeline[Count];
    Buffer resident;
    MetalLayerStream stream;
    MetalLayerStream::Slice parts[Tensors];
    size_t offsets[Tensors];
    uint32_t dims[Tensors][3];
    Buffer taps, rope, x, norm, packed, k, v, kv, gate, up, delta, logits, ids, invalid;

    bool setup(const char *source, const Tensor *t, const float *angles, void *mapping, size_t length, unsigned rows, void *external, size_t kvBytes) {
        if (rows < 512 || rows > 4096 || rows % 64)
            return false;
        capacity = rows;
        auto device = MTLCreateSystemDefaultDevice();
        if (!device.hasUnifiedMemory || device.recommendedMaxWorkingSetSize < (8ull << 30))
            return false;
        queue = [device newCommandQueue];
        if (!queue)
            return false;
        // Resident runs share only immutable pipelines. Standalone probes
        // can supply alternate source (including bfloat operands).
        auto install = [&](const GraphProgram &program) {
            if (!program.valid || program.device != device) return false;
            names = program.names;
            for (unsigned i=0; i<Count; ++i) pipeline[i] = program.pipeline[i];
            return true;
        };
        if (!(external ? install(resident_program(source)) : install(GraphProgram(source))))
            return false;
        // Short bursts can still use a single binding when the arena fits.
        const size_t mask = getpagesize() - 1;
        if (!length || length>SIZE_MAX-mask || (uintptr_t(mapping)&mask)) return false;
        bool enabled=MetalLayerStream::enabled();
        size_t rounded=(length+mask)&~mask;
        if (length<=(6ull<<30) && rounded<=device.maxBufferLength) {
            resident=[device newBufferWithBytesNoCopy:mapping length:rounded
                        options:MTLResourceStorageModeShared deallocator:nil];
        }
        if (!resident && !enabled) return false;
        for (unsigned i = 0; i < Tensors; ++i) {
            if ((t[i].offset & 15) || t[i].offset > length || t[i].bytes > length - t[i].offset)
                return false;
            parts[i]={t[i].offset,t[i].bytes};
            offsets[i] = t[i].offset;
            dims[i][0] = t[i].q;
            dims[i][1] = t[i].k;
            dims[i][2] = t[i].n;
        }
        if (enabled) {
            size_t largest=std::max(stream.packed(parts,1),stream.packed(parts+1,2));
            for (unsigned i=3;i<Tensors;i+=9)
                largest=std::max(largest,stream.packed(parts+i,9));
            if (!stream.setup(device,mapping,length,largest)) return false;
        }
        auto alloc = [&](Buffer __strong &b, size_t width) {
            b = [device newBufferWithLength:capacity * width * 4 options:MTLResourceStorageModeShared];
            return b != nil;
        };
        rope = [device newBufferWithBytes:angles
                                   length:capacity * 128 * 4
                                  options:MTLResourceStorageModeShared];
        constexpr size_t perToken = 44 * 64 * 34;
        kvCapacity = capacity;
        if (external) {
            if ((uintptr_t(external) & mask) || (kvBytes & mask) || kvBytes > device.maxBufferLength ||
                kvBytes % perToken || kvBytes / perToken > 32768 || kvBytes / perToken < 128)
                return false;
            kvCapacity = kvBytes / perToken;
            kv = [device newBufferWithBytesNoCopy:external length:kvBytes
                                           options:MTLResourceStorageModeShared deallocator:nil];
        } else {
            kv = [device newBufferWithLength:capacity * perToken options:MTLResourceStorageModeShared];
        }
        // Standalone decode retains its own KV until all commands complete.
        // External prefill views remain under the server's lifetime policy.
        auto mode=std::getenv("OXE_METAL_RESIDENT_KV");
        if (!external && mode && !strcmp(mode,"on")) {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
            if (@available(macOS 15.0,*)) {
                const auto limit=device.recommendedMaxWorkingSetSize/100*85;
                if (!resident || !kv || !rope || NSProcessInfo.processInfo.physicalMemory<(36ull<<30)
                    || ![device respondsToSelector:@selector(newResidencySetWithDescriptor:error:)]
                    || resident.length>limit || kv.length>limit-resident.length
                    || rope.length>limit-resident.length-kv.length) return false;
                pinned=[device newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:nil];
                if (!pinned) return false;
                [pinned addAllocation:resident];
                [pinned addAllocation:kv];
                [pinned addAllocation:rope];
                [pinned commit];
                [queue addResidencySet:pinned];
            } else return false;
#else
            return false;
#endif
        }
        // The largest eligible dense projection is 3072 x 10752.
        // A failed allocation keeps the direct packed path available.
        if (external && rows >= 1024)
            expanded = [device newBufferWithLength:3072*10752*2 options:MTLResourceStorageModeShared];
        logits = [device newBufferWithLength:8 * 166144 * 4 options:MTLResourceStorageModeShared];
        invalid = [device newBufferWithLength:4 options:MTLResourceStorageModeShared];
        // Packed rows hold at most 42 Q8_K blocks (12,264 bytes),
        // or 336 Q8_0 blocks. Packed queries need only 192 Q8_0 blocks.
        return invalid && rope && kv && logits && alloc(tokenIds, 1) && alloc(taps, 5 * 3072) && alloc(x, 3072) && alloc(norm, 3072) &&
               alloc(packed, 3072) && alloc(k, 1024) && alloc(v, 1024) &&
               alloc(gate, 10752) && alloc(up, 10752) && alloc(delta, 3072) &&
               alloc(ids, 12);
    }

    bool run(const uint32_t *tokens, unsigned rows, unsigned prefix, uint32_t *next, float *audit,
             float *features, void *ctx, void (*prepare)(void *), bool matrixVerify, bool integerPrefill) {
        if (!rows || prefix > capacity || rows > capacity - prefix || prefix + rows > kvCapacity)
            return false;
        auto cmd = [queue commandBuffer];
        auto enc = [cmd computeCommandEncoder];
        if (!enc)
            return false;
        auto failure = static_cast<uint32_t *>(invalid.contents);
        *failure = 0;
        StageTimer timer;
        Buffer arena=resident;
        bool streaming=stream.transfer && (rows>=512 || !resident);
        if (!streaming) {
            for (unsigned i=0;i<Tensors;++i) offsets[i]=parts[i].offset;
        } else {
            timer.enabled=false;
            if (!stream.advance(queue,cmd,enc,arena,parts,1,offsets)) return false;
        }
        static_assert(Count <= 32);
        auto bind = [&](Op op, std::initializer_list<Buffer> buffers) {
            timer.begin(op, queue, cmd, enc);
            [enc setComputePipelineState:pipeline[op]];
            unsigned i = 0;
            for (auto b : buffers)
                [enc setBuffer:b offset:0 atIndex:i++];
        };
        auto send = [&](unsigned groups, unsigned height = 1) {
            [enc dispatchThreadgroups:MTLSizeMake(groups, height, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        };
        const unsigned promptRows = rows;
        unsigned residualOffset = 0;
        auto rms = [&](unsigned i, Buffer dest) {
            bind(Norm, {x, arena, dest});
            if (residualOffset) [enc setBufferOffset:residualOffset atIndex:0];
            [enc setBufferOffset:offsets[i] atIndex:1];
            send(rows);
        };
        unsigned finalOffset = rows > 8 ? (rows-1)*3072*4 : 0;
        auto project = [&](unsigned i, Buffer input, Buffer dest, bool reuse = false) {
            auto d = dims[i];
            if (((rows > 8 && !integerPrefill) || (matrixVerify && rows == 8)) && i != 2) {
                uint32_t panel[] = {d[0], d[1], d[2], rows};
                if (expanded && rows >= 1024 && d[0] == 6 &&
                    size_t(d[1])*d[2] <= expanded.length/2) {
                    bind(Expand6, {arena, expanded});
                    [enc setBufferOffset:offsets[i] atIndex:0];
                    [enc setBytes:panel length:sizeof(panel) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(d[2]/64, d[1]/32, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    bind(Panel16, {expanded, input, dest});
                } else {
                    bind(rows == 8 ? MatrixVerify : (d[0] == 8 ? Panel8 : Panel6), {arena, input, dest});
                    [enc setBufferOffset:offsets[i] atIndex:0];
                }
                [enc setBytes:panel length:sizeof(panel) atIndex:3];
                if (rows == 8)
                    send(d[2] / 16);
                else
                    [enc dispatchThreadgroups:MTLSizeMake(d[2] / 64, (rows + 63) / 64, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
            bool eight = d[0] == 8;
            // pack_act interleaves four prompt rows per block. The final group
            // can read padding only within the 64-row-aligned workspace.
            // Its unused outputs never enter attention or the final head.
            unsigned width = rows > 8 ? 4 : rows;
            uint32_t shape[] = {d[0], d[1] / (eight ? 32u : 256u), d[2], rows};
            if (!reuse) {
                bind(Pack, {input, packed});
                [enc setBuffer:invalid offset:0 atIndex:3];
                if (i == 2 && finalOffset)
                    [enc setBufferOffset:finalOffset atIndex:0];
                [enc setBytes:shape length:sizeof(shape) atIndex:2];
                send(shape[1], rows);
            }
            if (rows > 8) {
                // The exact kernels own 32x32 tiles. Advertise the final
                // complete interleave group, never an incomplete pair.
                shape[3] = (rows + 3) & ~3u;
                bind(eight ? Exact8 : Exact6, {arena, packed, dest});
                [enc setBufferOffset:offsets[i] atIndex:0];
                [enc setBytes:shape length:sizeof(shape) atIndex:3];
                send(d[2] / 32, (rows + 31) / 32);
                return;
            }
            bind(eight ? (rows == 1   ? Q8
                          : rows == 4 ? Q8Batch
                                      : Q8Wide)
                       : (rows == 1   ? Q6
                          : rows == 4 ? Q6Batch
                                      : Q6Wide),
                 {arena, packed, dest});
            [enc setBufferOffset:offsets[i] atIndex:0];
            [enc setBytes:shape length:sizeof(shape) atIndex:3];
            send(d[2] / 8, (rows + width - 1) / width);
        };
        bind(Embed, {arena, x});
        [enc setBufferOffset:offsets[0] atIndex:0];
        // setBytes has a 4 KiB limit. Submissions are synchronous, so
        // the same shared allocation can hold the next prompt.
        memcpy(tokenIds.contents, tokens, rows * sizeof(*tokens));
        [enc setBuffer:tokenIds offset:0 atIndex:2];
        send(96, rows);
        // Sequential encoder. Attention consumes Q and context before
        // either FFN projection writes, so share the two larger buffers.
        Buffer q = gate, context = up;
        unsigned tapIndex = 0;
        for (unsigned l = 0; l < 44; ++l) {
            unsigned i = 3 + (l % 22) * 9;
            if (streaming && !stream.advance(queue,cmd,enc,arena,parts+i,9,offsets+i)) return false;
            // Four groups cover the four PV channel blocks. Short verify
            // batches need enough KV tiles to amortize synchronization.
            unsigned groups = prefix + rows >= 1024 || (rows > 8 && prefix + rows > 256) ? 4 : 1;
            uint32_t args[] = {prefix, l, kvCapacity, groups};
            rms(i, norm);
            project(i + 1, norm, q);
            project(i + 2, norm, k, dims[i + 1][0] == dims[i + 2][0]);
            project(i + 3, norm, v, dims[i + 2][0] == dims[i + 3][0]);
            bind(Rotate, {q, k, v, kv});
            [enc setBytes:args length:sizeof(args) atIndex:4];
            [enc setBuffer:packed offset:0 atIndex:5];
            [enc setBuffer:rope offset:0 atIndex:6];
            [enc setBuffer:invalid offset:0 atIndex:7];
            send(192, rows);
            if (rows > 8 && !integerPrefill) {
                // A float K projection row has room for both half K/V
                // planes. Capacity is rounded to 64 and includes prefix.
                args[3] = rows;
                bind(ExpandKV, {kv, k});
                [enc setBytes:args length:sizeof(args) atIndex:2];
                send(32, (prefix+rows+31)&~31u);
                bind(Flash, {packed, k, context});
                [enc setBytes:args length:sizeof(args) atIndex:3];
                send(48, (rows + 7) / 8);
            } else {
                bind(Attention, {packed, kv, context});
                [enc setBytes:args length:sizeof(args) atIndex:3];
                [enc setThreadgroupMemoryLength:((prefix + rows + 3) & ~3u) * sizeof(float) atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(48, rows, 1)
                    threadsPerThreadgroup:MTLSizeMake(32 * groups, 1, 1)];
            }
            project(i + 4, context, delta);
            bind(Add, {x, delta});
            send(rows * 96);
            // The final FFN has no KV writes or draft taps. Keep one
            // matrix tile, ending at the prediction row. Preserve the
            // integer and multi-output verification schedules.
            if (l == 43 && rows > 64 && !integerPrefill) {
                residualOffset = (rows-64)*3072*sizeof(float);
                finalOffset -= residualOffset;
                rows = 64;
            }
            rms(i + 5, norm);
            project(i + 6, norm, gate);
            project(i + 7, norm, up, dims[i + 6][0] == dims[i + 7][0]);
            bind(Swi, {gate, up});
            send(rows * 336);
            project(i + 8, gate, delta);
            bind(Add, {x, delta});
            if (residualOffset) [enc setBufferOffset:residualOffset atIndex:0];
            send(rows * 96);
            if ((audit && rows <= 8) || ((features || rows > 8) && (l == 1 || l == 10 || l == 22 || l == 32 || l == 40))) {
                bind(Tap, {x, taps});
                const bool full=audit && rows<=8;
                uint32_t tap[] = {full ? l : tapIndex++, full ? 44u : 5u};
                [enc setBytes:tap length:sizeof(tap) atIndex:2];
                send(96, rows);
            }
            if (streaming && (l==21 || l==43) &&
                !stream.advance(queue,cmd,enc,arena,parts+1,l==21 ? 1 : 2,offsets+1)) return false;
            if (l == 21) {
                rms(1, norm);
                std::swap(x, norm);
            }
        }
        rms(1, norm);
        // Only the last prompt row predicts a new token.
        if (rows > 8)
            rows = 1;
        project(2, norm, logits);
        bind(Max, {logits, ids});
        const unsigned vocab = 166144;
        [enc setBytes:&vocab length:4 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        if (prepare)
            prepare(ctx);
        [cmd waitUntilCompleted];
        if (cmd.error) NSLog(@"Metal: %@",cmd.error.localizedDescription);
        if (!timer.ok || cmd.status != MTLCommandBufferStatusCompleted || *failure)
            return false;
        timer.report(cmd, names, promptRows);
        for (unsigned i = 0; i < rows; ++i) {
            auto record = static_cast<const uint32_t *>(ids.contents) + 12*i;
            if (record[5] || record[0]>=vocab || record[6]!=vocab) return false;
            next[i] = record[0];
        }
        if (audit) {
            memcpy(audit, logits.contents, rows * 166144 * 4);
            if (promptRows <= 8) memcpy(audit + rows * 166144, taps.contents, rows * 44 * 3072 * 4);
        }
        if (features && promptRows <= 8) {
            const unsigned layers[] = {1, 10, 22, 32, 40};
            auto base = static_cast<const float *>(taps.contents);
            if (!audit) {
                memcpy(features,base,promptRows * 5 * 3072 * sizeof(float));
                return true;
            }
            for (unsigned t = 0; t < promptRows; ++t)
                for (unsigned l : layers) {
                    memcpy(features, base + (t * 44 + l) * 3072, 3072 * 4);
                    features += 3072;
                }
        }
        return true;
    }
};

extern "C" Graph *oxe_graph_open(const char *source, const Tensor *weights, const float *angles,
                                 void *mapping, size_t length, unsigned rows, void *external, size_t kvBytes) {
    @autoreleasepool {
        std::unique_ptr<Graph> g(new (std::nothrow) Graph{});
        return g && g->setup(source, weights, angles, mapping, length, rows, external, kvBytes) ? g.release() : nullptr;
    }
}
extern "C" bool oxe_graph_run(Graph *g, const uint32_t *tokens, unsigned rows, unsigned prefix,
                              uint32_t *next, float *logits, float *features, void *ctx,
                              void (*prepare)(void *), bool matrixVerify, bool integerPrefill) {
    @autoreleasepool {
        return g->run(tokens, rows, prefix, next, logits, features, ctx, prepare, matrixVerify, integerPrefill);
    }
}
extern "C" const float *oxe_graph_taps(Graph *g) {
    return static_cast<const float *>(g->taps.contents);
}
extern "C" void oxe_graph_drop(Graph *g) { delete g; }

// Optional phase handoff, before the first GPU verify. CPU exports each
// plane in [head][position][4 Q8_0 blocks] order. No in-flight commands.
extern "C" void oxe_graph_seed(Graph *g, unsigned layer, unsigned n, const uint8_t *k,
                               const uint8_t *v) {
    auto dst = static_cast<uint8_t *>(g->kv.contents);
    for (unsigned h = 0; h < 8; ++h) {
        size_t index = (layer * 8 + h) * g->capacity * 136;
        memcpy(dst + index, k + h * n * 136, n * 136);
        memcpy(dst + index + 44 * 8 * g->capacity * 136, v + h * n * 136, n * 136);
    }
}

extern "C" const uint8_t *oxe_graph_kv(Graph *g) {
    return static_cast<const uint8_t *>(g->kv.contents);
}

// One warmup followed by the median of five GPU spans. The two disjoint
// buffers exceed cache capacity. Account for both reads and writes.
extern "C" double oxe_metal_copy_gb_s() {
    @autoreleasepool {
        constexpr NSUInteger bytes = 64u << 20;
        constexpr unsigned copies = 8;
        auto dev = MTLCreateSystemDefaultDevice();
        auto queue = [dev newCommandQueue];
        auto src = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        auto dst = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!queue || !src || !dst) return 0;
        memset(src.contents, 0xa5, bytes);
        memset(dst.contents, 0, bytes);
        double rates[5];
        for (unsigned run = 0; run <= 5; ++run) {
            auto cmd = [queue commandBuffer];
            auto blit = [cmd blitCommandEncoder];
            if (!blit) return 0;
            for (unsigned i = 0; i < copies; ++i)
                [blit copyFromBuffer:src sourceOffset:0 toBuffer:dst destinationOffset:0 size:bytes];
            [blit endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) return 0;
            const double elapsed = cmd.GPUEndTime - cmd.GPUStartTime;
            if (!(elapsed > 0)) return 0;
            if (run) rates[run-1] = 2.0 * bytes * copies / elapsed / 1e9;
        }
        if (memcmp(src.contents, dst.contents, bytes)) return 0;
        std::sort(rates, rates + 5);
        return rates[2];
    }
}
