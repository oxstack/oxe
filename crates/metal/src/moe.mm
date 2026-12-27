#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <CommonCrypto/CommonDigest.h>
#include <initializer_list>
#include <chrono>
#include <atomic>
#include <mutex>
#include <cstring>
#include <unistd.h>
#include "profile.h"
#include "layer_stream.h"

using Buffer = id<MTLBuffer>;

// One replaceable file per shader configuration, GPU and OS build. The cache is an
// optimization only. A miss still builds the exact same Metal pipelines.
struct MiniArchive {
    id<MTLBinaryArchive> archive=nil;
    NSURL *url=nil;
    bool writing=false;

    void open(id<MTLDevice> device,const char *source,unsigned panel,bool chain) {
        auto env=NSProcessInfo.processInfo.environment;
        NSString *root=env[@"XDG_CACHE_HOME"];
        if (!root.length) root=[env[@"HOME"] stringByAppendingPathComponent:@"Library/Caches"];
        if (!root.isAbsolutePath) return;
        auto dir=[NSURL fileURLWithPath:[root stringByAppendingPathComponent:@"oxe/metal"] isDirectory:YES];
        auto fs=NSFileManager.defaultManager;
        if (![fs createDirectoryAtURL:dir withIntermediateDirectories:YES attributes:nil error:nil]) {
            NSLog(@"Metal: archive directory unavailable");
            return;
        }
        NSString *architecture=@"";
        if (@available(macOS 14.0,*)) architecture=device.architecture.name;
        auto key=[NSString stringWithFormat:@"%s/%u/%d/%@/%@/%@",source,panel,chain,
                  NSProcessInfo.processInfo.operatingSystemVersionString,device.name,architecture];
        auto data=[key dataUsingEncoding:NSUTF8StringEncoding];
        if (data.length>UINT32_MAX) return;
        unsigned char digest[CC_SHA256_DIGEST_LENGTH];
        CC_SHA256(data.bytes,CC_LONG(data.length),digest);
        auto name=[NSMutableString stringWithString:@"mini-"];
        for (auto byte:digest) [name appendFormat:@"%02x",byte];
        url=[dir URLByAppendingPathComponent:name];
        auto desc=[MTLBinaryArchiveDescriptor new];
        if ([fs fileExistsAtPath:url.path]) {
            desc.url=url;
            archive=[device newBinaryArchiveWithDescriptor:desc error:nil];
            if (archive) return;
            NSLog(@"Metal: rebuilding unreadable MiniCPM5 archive");
            desc.url=nil;
        }
        archive=[device newBinaryArchiveWithDescriptor:desc error:nil];
        writing=archive!=nil;
        if (!writing) NSLog(@"Metal: archive creation failed");
    }
    void save() {
        if (!writing) return;
        auto temp=[url URLByAppendingPathExtension:NSUUID.UUID.UUIDString];
        if (![archive serializeToURL:temp error:nil] ||
            rename(temp.fileSystemRepresentation,url.fileSystemRepresentation)) {
            [NSFileManager.defaultManager removeItemAtURL:temp error:nil];
            NSLog(@"Metal: archive save failed");
        }
    }
};

// The source is fixed by the build. Both the isolated expert probe and
// the production graph use the same entry points. Retain no model data.
struct MiniProgram {
    id<MTLDevice> device;
    id<MTLCommandQueue> sharedQueue;
    Buffer ping=nil;
    NSArray *names;
    NSArray<id<MTLComputePipelineState>> *ops;
#ifdef MINI_GEMV
    unsigned gemvBase=0;
    enum Gemv { Linear4, Linear6, Router, Routes, Pair, Down4, Down6,
                DirectRoutes, DirectPair, DirectDown4, DirectDown6, Embed, Append, Scores, Softmax, Values, SinglePair, Argmax, ResAdd, SharedRouter, Qkv, Merge, Flash, FlashMerge, DraftRotate, DraftAttention, DraftTop, DraftTile, DraftStripes,
                Verify45, Verify46, Verify47, Verify65, Verify66, Verify67, DraftWide, Matrix4, Matrix6, Chain, Accept, GemvCount };
    unsigned linearOp(unsigned q,unsigned rows) const {
        if (rows>=5 && rows<=7) return gemvBase+(q==4 ? Verify45 : Verify65)+(rows-5);
        return gemvBase+(q==4 ? Linear4 : Linear6);
    }
#endif
    bool multi=false, gpuChain=false;
    unsigned panelWidth=4;
    MiniProgram(const char *source, bool narrow) {
        device = MTLCreateSystemDefaultDevice();
        static id<MTLCommandQueue> queue = [device newCommandQueue];
        sharedQueue = queue;
        if (!sharedQueue) return;
        auto options = [MTLCompileOptions new];
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        if (@available(macOS 15.0, *)) {
            options.mathMode = MTLMathModeSafe;
            options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        } else
#endif
        {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            options.fastMathEnabled = NO;
#pragma clang diagnostic pop
        }
        if (narrow) {
            auto v=std::getenv("OXE_MINI_METAL_PANEL8");
            auto one=[](const char *s) {
                if (!s) return false;
                s+=strspn(s," \t\r\n\v\f");
                return *s=='1' && !s[1+strspn(s+1," \t\r\n\v\f")];
            };
            if (one(v)) panelWidth=8;
            auto spans=std::getenv("OXE_MINI_METAL_SPANS");
            multi=one(spans);
            options.preprocessorMacros=@{@"MINI_PANEL": @(panelWidth), @"MINI_SPANS": @(unsigned(multi))};
        }
        NSError *error = nil;
        auto lib = [device newLibraryWithSource:[NSString stringWithUTF8String:source] options:options error:&error];
#if defined(MINI_EXPERIMENTAL) || defined(MINI_GEMV)
        if (!lib) NSLog(@"MiniCPM5 shader compilation failed: %@", error.localizedDescription);
#endif
        names = @[@"router", @"choose", @"buckets", @"bucket_rows",
                           @"grouped_pair", @"grouped_down4", @"combine", @"mini_norm", @"panel4",
                           @"mini_rotate", @"flash_prefill", @"residual", @"swiglu", @"mini_finish", @"panel6", @"grouped_down6", @"expand4", @"panel16", @"mini_gate_rows", @"mini_attention_gate"];
#ifdef MINI_EXPERIMENTAL
        names = [names arrayByAddingObject:@"mini_q_gate"];
#endif
#ifdef MINI_GEMV
        if (narrow) {
            ping=[device newBufferWithLength:16384 options:MTLResourceStorageModeShared];
            if (!ping) return;
            const char *mode=std::getenv("OXE_METAL_GPU_CHAIN");
            gpuChain=mode && !strcmp(mode,"on");
            gemvBase = names.count;
            names = [names arrayByAddingObjectsFromArray:@[@"mini_linear4", @"mini_linear6",
                    @"narrow_router", @"narrow_routes",
                    @"narrow_pair", @"narrow_down4", @"narrow_down6", @"direct_routes",
                    @"direct_pair", @"direct_down4", @"direct_down6", @"mini_embed", @"mini_append", @"mini_scores", @"mini_softmax", @"mini_values", @"mini_single_pair", @"winner", @"mini_linear4_resadd", @"mini_shared_router", @"mini_qkv", @"mini_merge", @"mini_flash_decode", @"mini_flash_merge", @"draft_rotate", @"draft_attention", @"draft_top64", @"draft_tile", @"draft_stripes",
                    @"mini_verify_4_5", @"mini_verify_4_6", @"mini_verify_4_7",
                    @"mini_verify_6_5", @"mini_verify_6_6", @"mini_verify_6_7", @"draft_wide", @"mini_matrix4", @"mini_matrix6", @"mini_chain"]];
            if (gpuChain) names=[names arrayByAddingObject:@"mini_accept"];
            if (names.count!=gemvBase+GemvCount-!gpuChain) return;
        }
#endif
        if (names.count > StageTimer::capacity) return;
        MiniArchive cache;
        if (narrow) cache.open(device,source,panelWidth,gpuChain);
        const bool openedExisting = cache.archive != nil && !cache.writing;
        NSMutableArray *result = [NSMutableArray array];
        for (unsigned i = 0; i < names.count; ++i) {
            auto fn = [lib newFunctionWithName:names[i]];
            if (!fn) return;
            id<MTLComputePipelineState> op;
            if (cache.archive) {
                auto desc=[MTLComputePipelineDescriptor new];
                desc.computeFunction=fn;
                if (cache.writing && ![cache.archive addComputePipelineFunctionsWithDescriptor:desc error:&error]) {
                    NSLog(@"Metal: archive population failed");
                    cache.writing=false;
                }
                desc.binaryArchives=@[cache.archive];
                error=nil;
                op=[device newComputePipelineStateWithDescriptor:desc options:MTLPipelineOptionNone
                                                     reflection:nil error:&error];
                if (!op) {
                    NSLog(@"Metal: archive pipeline load failed for %@ (%@); falling back to live compile",
                          names[i], error.localizedDescription);
                    if (openedExisting && cache.url)
                        [NSFileManager.defaultManager removeItemAtURL:cache.url error:nil];
                    cache.archive=nil;
                    cache.writing=false;
                    error=nil;
                    op=[device newComputePipelineStateWithFunction:fn error:&error];
                }
            } else op=[device newComputePipelineStateWithFunction:fn error:&error];
            if (!op || op.threadExecutionWidth != 32 || op.maxTotalThreadsPerThreadgroup < 128)
                return;
#ifdef MINI_SHARED_GQA
            if (i==10 && op.maxTotalThreadsPerThreadgroup<512) return;
#endif
#ifdef MINI_GEMV
            if (narrow && (i==gemvBase+Routes || i==gemvBase+Argmax || i==gemvBase+Flash || i==gemvBase+DraftWide) && op.maxTotalThreadsPerThreadgroup<256) return;
#endif
            if (narrow && StageTimer().enabled)
                fprintf(stderr,"Metal limits %s threads=%lu static_bytes=%lu\n",
                        [names[i] UTF8String],(unsigned long)op.maxTotalThreadsPerThreadgroup,
                        (unsigned long)op.staticThreadgroupMemoryLength);
            [result addObject:op];
        }
        cache.save();
        ops = [result copy];
    }
};

// Ordinary cold prompts do not compile opt-in verification pipelines.
static const MiniProgram &mini_program(const char *source, bool narrow=false) {
#ifdef MINI_EXPERIMENTAL
    narrow=true;
#endif
#ifndef MINI_GEMV
    narrow=false;
#endif
    if (narrow) {
        static const MiniProgram decode(source,true);
        return decode;
    }
    static const MiniProgram program(source,false);
    return program;
}

extern "C" void oxe_mini_prepare(const char *source) {
    @autoreleasepool { mini_program(source); }
}

// Fixed scratch is reused in allocation order. The weight arena outlives
// the session. Rebind KV each burst because Rust can swap the active slot.
struct MiniMetalSession {
    const MiniProgram *program;
    id<MTLCommandQueue> queue;
    Buffer prediction;
    bool predicted=false;
    size_t predictedEmbedding=0;
    Buffer chain, weights, angles, kv, scratch[24];
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
    id<MTLResidencySet> resident=nil;
    bool attach(id<MTLDevice> dev) {
        if (@available(macOS 15.0, *)) {
            if (NSProcessInfo.processInfo.physicalMemory < (36ull<<30)) return false;
            if (![dev respondsToSelector:@selector(newResidencySetWithDescriptor:error:)]) return false;
            const auto limit=dev.recommendedMaxWorkingSetSize/100*85;
            if (!fitsResidency(limit,{weights,angles})) return false;
            auto desc=[MTLResidencySetDescriptor new];
            resident=[dev newResidencySetWithDescriptor:desc error:nil];
            if (!resident) return false;
            [resident addAllocation:weights];
            [resident addAllocation:angles];
            [resident commit];
            [queue addResidencySet:resident];
            return true;
        }
        return false;
    }
    ~MiniMetalSession() {
        if (@available(macOS 15.0, *)) {
            if (resident) [queue removeResidencySet:resident];
        }
    }
#endif
    // All bursts have completed before the owner may swap or free its KV.
    bool bindKv(Buffer next) {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        if (@available(macOS 15.0, *)) {
            if (resident) {
                const auto limit=program->device.recommendedMaxWorkingSetSize/100*85;
                if (kv) [resident removeAllocation:kv];
                kv=nil;
                if (next && !fitsResidency(limit,{weights,angles,next})) {
                    [resident commit];
                    return false;
                }
                if (next) [resident addAllocation:next];
                [resident commit];
            }
        }
#endif
        kv=next;
        return true;
    }
    MiniProfile profile;
    bool flash=false, unretained=false, prune=false;
    struct MiniDsparkSession {
        // Max eight draft rows, nine pending rows and sixteen combined rows.
        // The prediction writes the first embedding before draft submission.
        static constexpr unsigned words[]={8*2048,16*2048,9*2048,8*4096,16*256,16*256,
                                           8*4096,8*2048,8*8192,8*8192,8*16384,9*10240};
        Buffer arena=nil;
        bool prepare(id<MTLDevice> device) {
            if (!arena) {
                size_t total=0;
                for (unsigned n:words) total+=n;
                arena=[device newBufferWithLength:total*4 options:MTLResourceStorageModeShared];
                if (arena) memset(arena.contents,0,getpagesize());
            }
            return arena!=nil;
        }
    } draft;
};

static Buffer mini_weights(id<MTLDevice> device,void *mapping,size_t bytes) {
    size_t mask=getpagesize()-1;
    if (!device.hasUnifiedMemory || device.recommendedMaxWorkingSetSize<(16ull<<30) ||
        !mapping || !bytes || bytes>(16ull<<30) || (uintptr_t(mapping)&mask)) return nil;
    size_t length=(bytes+mask)&~mask;
    if (length>device.maxBufferLength) return nil;
    return [device newBufferWithBytesNoCopy:mapping length:length
                                     options:MTLResourceStorageModeShared deallocator:nil];
}

#ifdef MINI_GEMV
// The program has process lifetime. Publish only metadata, never a
// session or model pointer, to the request activity hook.
static std::atomic<const MiniProgram *> activeMini{nullptr};
// A weak reference never extends a lease. Only the independently owned
// immutable weight copy may be retained by an asynchronous ping.
static std::mutex draftWeightsMutex;
static __weak Buffer draftWeights;
static bool warmMini(const MiniProgram &program) {
    // Actual draft panels are warmed once with empty KV at model load.
    // Request pings only use an independent zero panel on the same queue.
    Buffer packed;
    {
        std::lock_guard<std::mutex> lock(draftWeightsMutex);
        packed=draftWeights;
    }
    if (!packed) return true;
    auto panel=program.ping;
    auto cmd=[program.sharedQueue commandBuffer];
    auto enc=[cmd computeCommandEncoder];
    if (!enc) return false;
    [enc setComputePipelineState:program.ops[program.gemvBase+MiniProgram::Linear4]];
    [enc setBuffer:packed offset:0 atIndex:0];
    [enc setBuffer:panel offset:9216 atIndex:1];
    [enc setBuffer:panel offset:12288 atIndex:2];
    unsigned dims[]={512,32,1};
    [enc setBytes:dims length:sizeof(dims) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    [enc endEncoding];
    [cmd commit];
    return true;
}
#endif

extern "C" MiniMetalSession *oxe_mini_new(const char *source, void *mapping, size_t bytes,
                                           const float *angles, unsigned context, bool flash, bool unretained) {
    @autoreleasepool {
        auto &program=mini_program(source,true);
        if ((program.multi && flash) || !program.ops || !context || context>32768) return nullptr;
        auto session=new MiniMetalSession{};
        session->flash=flash;
        const char *prune=std::getenv("OXE_MINI_METAL_PRUNE");
        session->prune=[](const char *v) {
                if (!v) return false;
                auto space=[](char c){ return c==' ' || (c>='\t' && c<='\r'); };
                while (space(*v)) ++v;
                if ((*v!='o' && *v!='O') || (v[1]!='n' && v[1]!='N')) return false;
                v+=2;
                while (space(*v)) ++v;
                return !*v;
            }(prune);
        session->unretained=unretained;
        session->program=&program;
        session->queue=program.sharedQueue;
        session->weights=mini_weights(program.device,mapping,bytes);
        session->angles=[program.device newBufferWithBytes:angles length:context*128*4
                                                  options:MTLResourceStorageModeShared];
        if (!session->queue || !session->weights || !session->angles || !session->draft.prepare(program.device)) {
            delete session;
            return nullptr;
        }
        const char *mode=std::getenv("OXE_METAL_RESIDENT_KV");
        if (mode && !strcmp(mode,"on")) {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
            if (!session->attach(program.device))
#endif
            {
                NSLog(@"MiniCPM5 Metal residency unavailable");
                delete session;
                return nullptr;
            }
        }
#ifdef MINI_GEMV
        activeMini.store(&program);
#endif
        session->profile.prepare(program.device);
        return session;
    }
}

extern "C" void oxe_mini_unbind(MiniMetalSession *session) {
    session->predicted=false;
    session->bindKv(nil);
}

extern "C" void oxe_mini_free(MiniMetalSession *session) {
    @autoreleasepool { delete session; }
}

struct MiniPath {
    uint32_t base, first, ctx, stride, layer, masks[16], positions[16];
};

// 15 offsets per block: norms and attention, shared/dense FFN, routed FFN.
struct MiniSpan { void *kv; uint32_t base, first, rows; };
struct Mini {
    size_t offsets[28][15], norm, head;
    uint32_t types[28][2], context, stride;
    void *kv;
    float *taps;
    const float *rope;
    void (*ready)(void *, const float *, size_t);
    void *contextPtr;
    MiniMetalSession *session;
    size_t embedding;
    const uint32_t *ids;
    float *hidden;
    uint32_t *top;
    MiniPath path;
    const MiniSpan *spans;
    uint32_t matrix, routed_k;
    uint32_t ticks, stops[17];
    uint32_t *chain_out;
};

// Encode one routed probe, cold prompt or resident target burst using checked offsets.
// All staging and pipeline creation are outside the command timer.
extern "C" bool oxe_moe_probe(const char *source, void *mapping, size_t bytes, const size_t *offset,
                              uint32_t down, float scale, const float *input, float *output,
                              uint32_t rows, double *seconds, const Mini *model) {
    @autoreleasepool {
        auto session=model ? model->session : nullptr;
        if (!rows || rows>(session ? 16u : 8192u) || (down!=4 && down!=6)) return false;
#ifndef MINI_GEMV
        if (session) return false;
#endif
        const unsigned ticks=session && model->ticks ? model->ticks : 1;
        const bool chaining=session && model->ticks;
        if (session) session->predicted=false;
        const bool predict=session && session->program->gpuChain && !chaining && model->top &&
            model->ids && model->taps && !model->spans && !model->path.first && !model->matrix;
        if (predict) {
            auto device=session->program->device;
            if (!session->prediction)
                session->prediction=[device newBufferWithLength:20 options:MTLResourceStorageModeShared];
            if (!session->prediction) return false;
        }
        if (chaining) {
            if (ticks>8 || rows!=1 || model->stops[0]>16 || !model->ids || !model->chain_out ||
                !model->top || model->spans || model->taps || model->matrix || model->path.first ||
                model->path.base>model->context || ticks>model->context-model->path.base ||
                model->path.positions[0]!=model->path.base ||
                model->path.masks[0]!=1) return false;
            if (!session->chain)
                session->chain=[session->program->device newBufferWithLength:44 options:MTLResourceStorageModeShared];
            if (!session->chain) return false;
            memset(session->chain.contents,0,44);
            memcpy(session->chain.contents,model->ids,4);
        }
        auto &program=session ? *session->program : mini_program(source,!model);
        if (!program.ops) return false;
        auto device=program.device;
        if (rows>4096 && (!model || device.recommendedMaxWorkingSetSize < (24ull<<30))) return false;
        const bool streaming=model && !session && rows>=512 && MetalLayerStream::enabled();
        MetalLayerStream stream;
        Buffer arena=session ? session->weights : (streaming ? nil : mini_weights(device,mapping,bytes));
        // Same checked Mini layout as the Rust loader. Keep the output
        // projection in its own stage so it need not be resident either.
        MetalLayerStream::Slice head[2]{};
        auto layerParts=[&](unsigned l, MetalLayerStream::Slice *parts) {
            const size_t width=l ? 512 : 8192;
            const size_t downBytes=model->types[l][1]==4 ? 144 : 210;
            const size_t sizes[]={8192,8*4096*144,8*256*144,
                8*256*(model->types[l][0]==4 ? 144u : 210u),8*4096*144,
                16*2048*144,8192,8*width*144,8*width*144,width/256*2048*downBytes,
                2048*160*4,160*4,8*512*160*144,8*512*160*144,2*2048*160*downBytes};
            unsigned count=l ? 15 : 10;
            for (unsigned i=0;i<count;++i) parts[i]={model->offsets[l][i],sizes[i]};
            return count;
        };
        if (streaming) {
            head[0]={model->norm,8192};
            head[1]={model->head,8*130560*210};
            size_t largest=stream.packed(head,2);
            for (unsigned l=0;l<28;++l) {
                MetalLayerStream::Slice parts[15];
                unsigned count=layerParts(l,parts);
                largest=std::max(largest,stream.packed(parts,count));
            }
            if (!device.hasUnifiedMemory || !stream.setup(device,mapping,bytes,largest)) return false;
        }
        auto queue=session ? session->queue : program.sharedQueue;
        size_t mask=getpagesize()-1;
        auto names = program.names;
        auto ops = program.ops;
        unsigned tiles = (rows * 16 + 63) / 64 + 160;
        unsigned next=0;
        auto alloc = [&](size_t words) -> Buffer {
            if (session) {
                if (next>=24) return nil;
                auto &slot=session->scratch[next++];
                if (!slot) slot=[device newBufferWithLength:words*4 options:MTLResourceStorageModeShared];
                return slot.length>=words*4 ? slot : nil;
            }
            return [device newBufferWithLength:words * 4 options:MTLResourceStorageModeShared];
        };
        unsigned padded = (rows + 63) & ~63u;
        unsigned capacity=session ? 16 : rows;
        auto x = alloc(padded * 2048), y = alloc(padded * 2048), prob = alloc(capacity * 160);
        auto routes = alloc(capacity * 16 * 3), counts = alloc(28 * 160), starts = alloc(167);
        // Narrow panels hold up to panelWidth occurrences and at most one partial
        // panel per expert. Each route owns one activation and output.
        unsigned descriptors = tiles, slots = tiles*64, panelRows = 64;
#ifdef MINI_GEMV
        if ((!model || session) && rows<=16) {
            panelRows = program.panelWidth;
            descriptors = 160 + capacity*16/panelRows + (session ? 4 : 0);
            slots = capacity*16 + (session ? 16 : 0);
        }
#endif
        auto experts = alloc(descriptors), tokens = alloc(descriptors * panelRows);
        auto hidden = alloc(slots * 512), projected = alloc(session ? 16*130560 : slots * 2048);
        if ((!arena && !streaming) || !queue || !x || !y || !prob || !routes || !counts || !starts ||
            !experts || !tokens || !hidden || !projected)
            return false;
        bool borrowedTaps=false;
        Buffer banks[16] = {};
        Buffer kv, rope, norm, a, b, k, v, query, context, shared, taps, scores;
        if (model) {
            if ((!model->spans && model->context < rows) || model->context > 32768 || model->stride < model->context ||
                model->stride > 65536 || (uintptr_t(model->kv) & mask))
                return false;
            size_t len = 28 * 256 * 2 * (model->context + model->stride);
            if ((len & mask) || len > device.maxBufferLength) return false;
            // The engine unbinds before slot swaps or remapping. Never
            // retain views of inactive slots whose owner could unmap them.
            if (model->spans) {
                if (!session || rows>16) return false;
                for (unsigned i=0, left=rows; left; ++i) {
                    const auto &span=model->spans[i];
                    if (!span.rows || span.rows>left || (uintptr_t(span.kv)&mask)) return false;
                    banks[i]=[device newBufferWithBytesNoCopy:span.kv length:len
                                     options:MTLResourceStorageModeShared deallocator:nil];
                    if (!banks[i]) return false;
                    left-=span.rows;
                }
                kv=banks[0];
            } else if (session) kv=session->kv;
            if (!kv || kv.contents!=model->kv || kv.length!=len) {
                kv=[device newBufferWithBytesNoCopy:model->kv length:len
                                           options:MTLResourceStorageModeShared deallocator:nil];
                if (session && !model->spans && !session->bindKv(kv)) return false;
            }
            rope = session ? session->angles :
                [device newBufferWithBytes:model->rope length:rows*128*4 options:MTLResourceStorageModeShared];
            if (session) {
                // MiniPartial rounds to 132 floats at float4 alignment.
                scores=alloc(16*32*(session->flash ? 132*((model->context+255)/256) : model->context));
                if (!scores) return false;
            }
            norm = alloc(padded*2048);
            a = alloc(padded*8192);
            b = alloc(padded*8192);
            k = alloc(padded*256);
            v = alloc(padded*256);
            query = alloc(session ? 16*4096 : padded*2048);
            context = alloc(padded*4096);
            shared = alloc(padded*2048);
            taps = alloc(session ? 16*5*2048 : model->taps ? rows*5*2048 : 1);
            // Only wrap complete pages inside the current mutable slice.
            // The borrowed view must not escape the synchronous submission.
            size_t tapBytes=rows*5*2048*sizeof(float);
            if (session && model->taps && !((uintptr_t(model->taps)|tapBytes)&mask)) {
                auto view=[device newBufferWithBytesNoCopy:model->taps length:tapBytes
                                                   options:MTLResourceStorageModeShared deallocator:nil];
                if (view) {
                    taps=view;
                    borrowedTaps=true;
                }
            }
            if (!kv || !rope || !norm || !a || !b || !k || !v || !query || !context || !shared || !taps)
                return false;
        }
        if (!session) memcpy(x.contents, input, rows*2048*4);
        if (!session) memset(tokens.contents, 0xff, tokens.length);
        // Short isolated probes otherwise mostly measure the GPU frequency ramp.
        unsigned warmup = seconds && !model && rows<=8 ? 12 : 0;
        unsigned repeats=1;
#ifdef MINI_GEMV
        if (seconds && !model && rows<=16 && !StageTimer().enabled) {
            repeats=16;
            warmup=8;
        }
#endif
        for (unsigned run = 0; run < warmup + (model || !seconds ? 1u : 3u); ++run) {
            if (!session) memset(counts.contents, 0, counts.length);
            auto probe=session && !chaining ? &session->profile : nullptr;
            if (probe) probe->count=0;
            auto stamp=[&]() {
                using namespace std::chrono;
                return probe && probe->wall ? duration<double,std::milli>(steady_clock::now().time_since_epoch()).count() : 0.;
            };
            double start=stamp();
            // The session owns every buffer through waitUntilCompleted.
            // Keep normal retention for borrowed tap views and callbacks.
            bool stable=session && session->unretained && !borrowedTaps && model && !model->ready;
            auto cmd = stable ? [queue commandBufferWithUnretainedReferences] : [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc=nil;
            auto stage=[&](MiniProfile::Stage next) {
                return !probe || probe->begin(cmd,enc,next);
            };
            if (!stage(MiniProfile::Other)) return false;
            if (!enc) enc=[cmd computeCommandEncoder];
            if (!enc) return false;
            auto abortEnc=[&]() {
                if (enc) {
                    [enc endEncoding];
                    enc=nil;
                }
                return false;
            };
            StageTimer timer;
            if (session || streaming) timer.enabled=false;
            id<MTLSharedEvent> ready = nil;
            if (model && model->ready && model->taps && !timer.enabled)
                ready = [device newSharedEvent];
            // The attention gate uses the resident Q4 projection when opted in.
            // Keep the existing prompt arithmetic as the strict default.
#ifdef MINI_GPU_GATE
            constexpr bool gpuGate=true;
#else
            constexpr bool gpuGate=false;
#endif
            Buffer gateWeights=nil;
            id<MTLSharedEvent> gateReady=nil, gateDone=nil;
            if (@available(macOS 12.0, *)) {
                if (model && !streaming && !timer.enabled && rows>=768 && !gpuGate) {
                    gateWeights=alloc(2048*4096);
                    gateReady=[device newSharedEvent];
                    gateDone=[device newSharedEvent];
                    if(!gateReady || !gateDone || !gateWeights) return abortEnc();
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
#ifdef MINI_GEMV
                if (((!model || session) && rows<=16)
#ifdef MINI_EXPERIMENTAL
                    || (model && rows<=8)
#endif
                ) {
                    const unsigned base=program.gemvBase;
                    uint32_t sharedCount=session ? (rows+panelRows-1)/panelRows : 0;
                    if (session) {
                        const auto w=model->offsets[layer];
                        bind(base+MiniProgram::SharedRouter,{inputRows,arena,prob,arena,arena,hidden});
                        [enc setBufferOffset:w[7] atIndex:3];
                        [enc setBufferOffset:w[8] atIndex:4];
                    } else bind(base+MiniProgram::Router,{inputRows,arena,prob});
                    [enc setBufferOffset:off[0] atIndex:1];
                    send(session ? 224 : 160,rows);
                    const bool direct=rows==1;
                    // Protect both ends of the model. A packed slot or prompt always uses all routes.
                    const unsigned keep=session && session->prune && !model->spans &&
                        layer>=3 && layer<26 && (model->routed_k==8 || model->routed_k==10)
                        ? model->routed_k : 16;
                    if (direct) {
                        bind(base+MiniProgram::DirectRoutes,{prob,arena,routes});
                        [enc setBufferOffset:off[1] atIndex:1];
                        [enc setBytes:&scale length:4 atIndex:3];
                        [enc setBytes:&keep length:4 atIndex:4];
                        send(1);
                    } else {
                        bind(base+MiniProgram::Routes,{prob,arena,routes,counts,starts,experts,tokens});
                        [enc setBufferOffset:off[1] atIndex:1];
                        [enc setBytes:&scale length:4 atIndex:7];
                        [enc setBytes:&rows length:4 atIndex:8];
                        [enc setBytes:&sharedCount length:4 atIndex:9];
                        [enc setBytes:&keep length:4 atIndex:10];
                        send(1,1,256);
                    }
                    auto projectExpert = [&](unsigned op, Buffer src, Buffer dst) {
                        if (direct) bind(base+op,{arena,arena,src,dst,routes});
                        else bind(base+op,{arena,arena,src,dst,starts,experts,tokens});
                    };
                    projectExpert(direct ? MiniProgram::DirectPair : MiniProgram::Pair,inputRows,hidden);
                    [enc setBufferOffset:off[2] atIndex:0];
                    [enc setBufferOffset:off[3] atIndex:1];
                    auto dispatchExperts = [&](unsigned n, unsigned args) {
                        // Two SIMD groups per threadgroup, eight outputs each.
                        // Keep the indirect grids in narrow_routes in sync.
                        if (direct) {
                            [enc setBytes:&keep length:4 atIndex:5];
                            send(n/16,keep+(session && n==2048),64);
                        }
                        else [enc dispatchThreadgroupsWithIndirectBuffer:starts indirectBufferOffset:args*4
                                  threadsPerThreadgroup:MTLSizeMake(64,1,1)];
                    };
                    dispatchExperts(512,161);
                    unsigned downOp=direct ? (kind==4 ? MiniProgram::DirectDown4 : MiniProgram::DirectDown6)
                                           : (kind==4 ? MiniProgram::Down4 : MiniProgram::Down6);
                    projectExpert(downOp,hidden,projected);
                    [enc setBufferOffset:off[4] atIndex:0];
                    if (session) [enc setBufferOffset:model->offsets[layer][9] atIndex:1];
                    dispatchExperts(2048,164);
                    if (!session) {
                        bind(6,{routes,projected,y});
                        send(64,rows);
                    }
                    return;
                }
#endif
                bind(0, {inputRows, arena, prob});
                [enc setBufferOffset:off[0] atIndex:1];
                [enc setBytes:&rows length:4 atIndex:3];
                send(40, (rows+7)/8);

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
                [enc setBufferOffset:off[2] atIndex:0];
                [enc setBufferOffset:off[3] atIndex:1];
                [enc setBytes:&rows length:4 atIndex:7];
                send(16, tiles, 128);
                bind(kind == 4 ? 5 : 15, {arena, hidden, projected, starts, experts});
                [enc setBufferOffset:off[4] atIndex:0];
                send(32, tiles, 128);
                bind(6, {routes, projected, y});
                send(64, rows);
            };
            if (!model) {
                for (unsigned i=0;i<(run<warmup ? repeats : 1);++i)
                    routed(x, offset, down, 0);
            } else for (unsigned tick=0;tick<ticks;++tick) {
#ifdef MINI_GEMV
                if (session) {
                    bind(program.gemvBase+MiniProgram::Embed,{arena});
                    [enc setBufferOffset:model->embedding atIndex:0];
                    if (chaining) [enc setBuffer:session->chain offset:0 atIndex:1];
                    else [enc setBytes:model->ids length:rows*4 atIndex:1];
                    [enc setBuffer:x offset:0 atIndex:2];
                    send(64,rows);
                }
#endif
                size_t residualOffset = 0;
                auto rms = [&](size_t weight) {
                    bind(7, {x, arena, norm});
                    if (residualOffset) [enc setBufferOffset:residualOffset atIndex:0];
                    [enc setBufferOffset:weight atIndex:1];
                    send(rows);
                };
                auto project = [&](size_t weight, unsigned q, unsigned width, unsigned channels,
                                   Buffer inputRows, Buffer dest, bool last=false) {
#ifdef MINI_GEMV
                    if (session
#ifdef MINI_EXPERIMENTAL
                        || last
#endif
                    ) {
                        uint32_t shape[]={width,channels,rows};
                        const bool matrix=session && model->matrix && rows>=6;
                        bind(matrix ? program.gemvBase+(q==4 ? MiniProgram::Matrix4 : MiniProgram::Matrix6) : program.linearOp(q,rows),{arena,inputRows,dest});
                        [enc setBufferOffset:weight atIndex:0];
                        [enc setBytes:shape length:sizeof(shape) atIndex:3];
                        send(channels/32,matrix ? (rows+7)/8 : 1,128);
                        return;
                    }
#endif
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
                    const auto *w = model->offsets[l];
                    size_t staged[15];
                    if (streaming) {
                        MetalLayerStream::Slice parts[15];
                        unsigned count=layerParts(l,parts);
                        if (!stream.advance(queue,cmd,enc,arena,parts,count,staged)) return false;
                        w=staged;
                    }
                    if (!stage(MiniProfile::QkvGate)) return false;
#ifdef MINI_GEMV
                    if (session && rows==1) {
                        MiniPath path=model->path;
                        path.base+=tick; path.positions[0]+=tick;
                        path.layer=l;
                        bind(program.gemvBase+MiniProgram::Qkv,{x,arena,arena,arena,arena,arena,query,b,kv,rope});
                        [enc setBufferOffset:w[0] atIndex:1];
                        [enc setBufferOffset:w[1] atIndex:2];
                        [enc setBufferOffset:w[4] atIndex:3];
                        [enc setBufferOffset:w[2] atIndex:4];
                        [enc setBufferOffset:w[3] atIndex:5];
                        [enc setBytes:&path length:sizeof(path) atIndex:10];
                        [enc setBytes:&model->types[l][0] length:4 atIndex:11];
                        send(272,1,128);
                    } else
#endif
                    {
                        rms(w[0]);
                        if (l<parallelLayers) {
                            bind(18,{arena,gateWeights});
                            [enc setBufferOffset:w[4] atIndex:0];
                            send(2048*4096/4/128,1,128);
                            [enc endEncoding];
                            enc=nil;
                            [cmd encodeSignalEvent:gateReady value:l+1];
                            enc=[cmd computeCommandEncoder];
                            if (!enc) return false;
                        }
#ifdef MINI_EXPERIMENTAL
                        bool paired=!session && l>=parallelLayers && rows<768;
                        if (paired) {
                            bind(20,{arena,arena,norm,a,b});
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
                    }
#ifdef MINI_GEMV
                    if (session) {
                        if (!stage(MiniProfile::Attention)) return false;
                        if (program.multi && !session->flash) {
                            // A single grid for each stage. All direct and
                            // indirect bindings live through command completion.
                            struct Row { uint64_t bank; MiniPath path; unsigned dst; };
                            static_assert(sizeof(Row)==160);
                            Row batch[16];
                            unsigned limit=0;
                            for (unsigned start=0,i=0;start<rows;++i) {
                                auto path=model->path;
                                path.base+=tick; path.positions[0]+=tick;
                                path.layer=l;
                                Buffer bank=kv;
                                unsigned n=rows;
                                if (model->spans) {
                                    auto &span=model->spans[i];
                                    bank=banks[i];
                                    path.base=span.base;
                                    path.first=span.first;
                                    n=span.rows;
                                }
                                if (@available(macOS 13.0,*)) {
                                    if (!bank.gpuAddress) return abortEnc();
                                    [enc useResource:bank usage:MTLResourceUsageRead|MTLResourceUsageWrite];
                                    for(unsigned t=0;t<n;++t)
                                        batch[start+t]={bank.gpuAddress,path,path.base+path.first+t};
                                } else return abortEnc();
                                limit=std::max(limit,path.base+path.first+n);
                                start+=n;
                            }
                            const unsigned base=program.gemvBase;
                            if (rows>1) {
                                bind(base+MiniProgram::Append,{a,k,v,query,kv,rope});
                                [enc setBytes:batch length:rows*sizeof(Row) atIndex:6];
                                send(64,rows);
                                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                            }
                            bind(base+MiniProgram::Scores,{query,kv,scores});
                            [enc setBytes:batch length:rows*sizeof(Row) atIndex:3];
                            send((limit+3)/4,rows*4,128);
                            bind(base+MiniProgram::Softmax,{scores});
                            [enc setBytes:batch length:rows*sizeof(Row) atIndex:1];
                            send(rows*32,1,128);
                            bind(base+MiniProgram::Values,{scores,kv,b,context});
                            [enc setBytes:batch length:rows*sizeof(Row) atIndex:4];
                            send(8,rows*8,128);
                        } else
                        for (unsigned start=0, i=0; start<rows; ++i) {
                            MiniPath path=model->path;
                            path.base+=tick; path.positions[0]+=tick;
                            path.layer=l;
                            const unsigned n=model->spans ? model->spans[i].rows : rows;
                            Buffer bank=model->spans ? banks[i] : kv;
                            if (model->spans) {
                                path.base=model->spans[i].base;
                                path.first=model->spans[i].first;
                                for (unsigned j=0; j<n; ++j) {
                                    path.masks[j]=model->path.masks[start+j];
                                    path.positions[j]=model->path.positions[start+j];
                                }
                            }
                            const unsigned base=program.gemvBase;
                            if (rows>1) {
                                bind(base+MiniProgram::Append,{a,k,v,query,bank,rope});
                                if (start) [enc setBufferOffset:start*4096*4 atIndex:0];
                                if (start) [enc setBufferOffset:start*256*4 atIndex:1];
                                if (start) [enc setBufferOffset:start*256*4 atIndex:2];
                                if (start) [enc setBufferOffset:start*4096*4 atIndex:3];
                                [enc setBytes:&path length:sizeof(path) atIndex:6];
                                send(64,n);
                            }
                            if (session->flash) {
                                bind(base+MiniProgram::Flash,{query,bank,scores});
                                if (start) [enc setBufferOffset:start*4096*4 atIndex:0];
                                [enc setBytes:&path length:sizeof(path) atIndex:3];
                                send((path.base+path.first+n+255)/256,n*4,256);
                                bind(base+MiniProgram::FlashMerge,{scores,b,context});
                                if (start) [enc setBufferOffset:start*4096*4 atIndex:1];
                                if (start) [enc setBufferOffset:start*4096*4 atIndex:2];
                                [enc setBytes:&path length:sizeof(path) atIndex:3];
                                send(n*32);
                            } else {
                                bind(base+MiniProgram::Scores,{query,bank,scores});
                                if (start) [enc setBufferOffset:start*4096*4 atIndex:0];
                                [enc setBytes:&path length:sizeof(path) atIndex:3];
                                send((path.base+path.first+n+3)/4,n*4,128);
                                bind(base+MiniProgram::Softmax,{scores});
                                [enc setBytes:&path length:sizeof(path) atIndex:1];
                                send(n*32,1,128);
                                bind(base+MiniProgram::Values,{scores,bank,b,context});
                                if (start) [enc setBufferOffset:start*4096*4 atIndex:2];
                                if (start) [enc setBufferOffset:start*4096*4 atIndex:3];
                                [enc setBytes:&path length:sizeof(path) atIndex:4];
                                send(8,n*8,128);
                            }
                            start+=n;
                        }
                    } else
#endif
                    {
                        uint32_t args[] = {model->stride,l,model->context,rows};
                        bind(9,{a,k,v,query,kv,rope});
                        [enc setBytes:args length:16 atIndex:6];
                        [enc setBuffer:hidden offset:0 atIndex:7];
                        send(64,(rows+31)&~31u);
                        auto waitGate=[&]() -> bool {
                            if (l<parallelLayers) {
                                [enc endEncoding];
                                enc=nil;
                                [cmd encodeWaitForEvent:gateDone value:l+1];
                                enc=[cmd computeCommandEncoder];
                                if (!enc) return false;
                            }
                            return true;
                        };
#ifdef MINI_FUSED_GATE
                        if (!waitGate()) return false;
                        bind(10,{query,hidden,context,b});
#else
                        bind(10,{query,hidden,context,a});
#endif
                        [enc setBytes:args length:16 atIndex:4];
#ifdef MINI_SHARED_GQA
                        send(2,(rows+7)/8,512);
#else
                        send(32,(rows+7)/8);
#endif
#ifndef MINI_FUSED_GATE
                        if (!waitGate()) return false;
                        bind(19,{context,b,a});
                        send(rows*16,1,128);
#endif
                    }
                    if (!stage(MiniProfile::Output)) return false;
#ifdef MINI_GEMV
                    if (session && rows==1) {
                        bind(program.gemvBase+MiniProgram::ResAdd,{arena,context,x});
                        [enc setBufferOffset:w[5] atIndex:0];
                        send(64,1,128);
                    } else
#endif
                    {
                        project(w[5],4,4096,2048,context,shared);
                        bind(11,{x,shared});
                        send(64*rows);
                    }
                    // Prompts need only the final logit row after the last
                    // KV write. Verification retains every lane through the head.
                    if (!session && l == 27) {
                        residualOffset = (rows-1)*2048*sizeof(float);
                        rows = 1;
                    }
                    if (!stage(l ? MiniProfile::Shared : MiniProfile::Dense)) return false;
                    rms(w[6]);
                    if (!session || !l) {
                        unsigned width = l ? 512 : 8192;
#ifdef MINI_GEMV
                        if (session && rows==1) {
                            bind(program.gemvBase+MiniProgram::SinglePair,{arena,arena,norm,a});
                            [enc setBufferOffset:w[7] atIndex:0];
                            [enc setBufferOffset:w[8] atIndex:1];
                            [enc setBytes:&width length:4 atIndex:4];
                            send(width/32,1,128);
                        } else
#endif
                        {
                            project(w[7],4,2048,width,norm,a);
                            project(w[8],4,2048,width,norm,b);
                            bind(12,{a,b});
                            send(rows*width/32);
                        }
                        project(w[9],model->types[l][1],width,2048,a,shared);
                    }
                    if (l && !stage(MiniProfile::Routed)) return false;
                    if (l) routed(norm,w+10,model->types[l][1],l);
                    if (!stage(MiniProfile::Other)) return false;
#ifdef MINI_GEMV
                    if (session && l) bind(program.gemvBase+MiniProgram::Merge,{x,projected,routes,taps});
                    else
#endif
                        bind(13,{x,shared,y,l <= 25 ? taps : b});
                    if (residualOffset) [enc setBufferOffset:residualOffset atIndex:0];
                    bool save = model->taps && (l==1 || l==7 || l==13 || l==19 || l==25);
                    uint32_t finish[] = {l,save ? tap++ : 5u};
                    [enc setBytes:finish length:8 atIndex:4];
                    send(64,rows);
                    // The last draft feature is now final. The remaining
                    // layers never touch the feature buffer again.
                    if (streaming && ready && l==26) {
                        model->ready(model->contextPtr,(const float *)taps.contents,taps.length/4);
                        ready=nil;
                    }
                    if (!streaming && ready && l == 25) {
                        [enc endEncoding];
                        enc=nil;
                        [cmd encodeSignalEvent:ready value:1];
                        enc = [cmd computeCommandEncoder];
                        if (!enc) return false;
                    }
                }
                if (!stage(MiniProfile::Head)) return false;
                size_t outputOffsets[]={model->norm,model->head};
                if (streaming && !stream.advance(queue,cmd,enc,arena,head,2,outputOffsets)) return false;
                rms(outputOffsets[0]);
                // Reuse projected scratch for all active vocabulary rows.
                project(outputOffsets[1],6,2048,130560,norm,projected,!session);
#ifdef MINI_GEMV
                if (session && model->top) {
                    bind(program.gemvBase+MiniProgram::Argmax,{projected,prob});
                    const unsigned vocab=130560;
                    [enc setBytes:&vocab length:4 atIndex:2];
                    send(rows,1,256);
                    if (predict) {
                        bind(program.gemvBase+MiniProgram::Accept,{prob});
                        [enc setBytes:model->ids length:rows*4 atIndex:1];
                        [enc setBytes:&model->path length:sizeof(MiniPath) atIndex:2];
                        [enc setBytes:&rows length:4 atIndex:3];
                        [enc setBuffer:session->prediction offset:0 atIndex:4];
                        send(1,1,1);
                        bind(program.gemvBase+MiniProgram::Embed,{arena,session->prediction,session->draft.arena});
                        [enc setBufferOffset:model->embedding atIndex:0];
                        [enc dispatchThreadgroupsWithIndirectBuffer:session->prediction
                            indirectBufferOffset:4 threadsPerThreadgroup:MTLSizeMake(32,1,1)];
                    }
                    if (chaining) {
                        bind(program.gemvBase+MiniProgram::Chain,{prob,session->chain});
                        [enc setBytes:model->stops length:sizeof(model->stops) atIndex:2];
                        send(1,1,1);
                    }
                }
#endif
                rows = promptRows; // CPU gate overlap below still covers all rows.
            }
            [enc endEncoding];
            double submit=stamp();
            [cmd commit];
            double submitted=stamp();
            if (@available(macOS 12.0, *)) {
                for(unsigned l=0;l<parallelLayers;++l) {
                    while (![gateReady waitUntilSignaledValue:l+1 timeoutMS:100]) {
                        if (cmd.status>=MTLCommandBufferStatusCompleted) {
                            if (cmd.error) NSLog(@"Metal: %@",cmd.error.localizedDescription);
                            return false;
                        }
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
            if (cmd.error) NSLog(@"Metal: %@",cmd.error.localizedDescription);
            if (!timer.ok || cmd.status != MTLCommandBufferStatusCompleted) return false;
            if (chaining && session->profile.wall)
                fprintf(stderr,"chain ticks=%u allocated=%zu gpu_ms=%.5f start=%.9f end=%.9f\n",
                        ticks,device.currentAllocatedSize,1000*(cmd.GPUEndTime-cmd.GPUStartTime),
                        cmd.GPUStartTime,cmd.GPUEndTime);
            if (probe) probe->report(cmd,model->path.base,submit-start,submitted-submit,stamp()-submitted);
            timer.report(cmd, names, promptRows);
            if (seconds && run>=warmup) seconds[run-warmup] = cmd.GPUEndTime - cmd.GPUStartTime;
        }
        if (chaining) {
            const auto *state=static_cast<const uint32_t *>(session->chain.contents);
            if (!state[1] || state[1]>ticks || state[2]>1) return false;
            memcpy(model->chain_out,state,44);
            return true;
        }
        if (model) {
            if (session && model->top) {
                for (unsigned i=0;i<rows;++i) {
                    auto record=static_cast<const uint32_t *>(prob.contents)+12*i;
                    if (record[5] || record[0]>=130560 || record[1]>=130560 || record[6]!=130560) return false;
                    memcpy(model->top+4*i,record,16);
                }
                if (predict) {
                    auto result=static_cast<const uint32_t *>(session->prediction.contents);
                    if (result[4]>=rows || result[0]!=model->top[4*result[4]]) return false;
                    session->predictedEmbedding=model->embedding;
                    session->predicted=true;
                }
            }
            else memcpy(output, projected.contents, (session ? rows : 1)*130560*4);
            if (session) memcpy(model->hidden,norm.contents,rows*2048*4);
            if (session) {
                if (session->profile.wall && model->taps)
                    fprintf(stderr,"mini_taps rows=%u direct=%d\n",rows,borrowedTaps);
            }
            if (model->taps && !borrowedTaps) memcpy(model->taps,taps.contents,rows*5*2048*4);
        } else {
            if (seconds && rows<=16) {
                unsigned unique=0;
                const auto *histogram=(const uint32_t *)counts.contents;
                for (unsigned e=0;e<160;++e) unique+=histogram[e]!=0;
                fprintf(stderr,"Metal probe unique_experts=%u\n",rows==1 ? 16 : unique);
            }
            memcpy(output,y.contents,rows*2048*4);
        }
        return true;
    }
}

#ifdef MINI_GEMV
// Probe one checked packed tensor. Keep the same weights and activations
// for the independent single-row dispatches and all 16 batch widths.
extern "C" bool oxe_mini_linear_probe(const char *source, const void *weights, size_t bytes,
                                       unsigned q, unsigned k, unsigned n,
                                       const float *input, float *output, bool draft) {
    @autoreleasepool {
        if ((q!=4 && q!=6) || !k || k%512 || k>8192 || !n || n%8 || n>130560 ||
            bytes!=size_t(k/256)*n*(q==4 ? 144 : 210) || bytes>(224ull<<20)) return false;
        if (draft && (q!=4 || n%64)) return false;
        auto &program=mini_program(source,true);
        auto device=program.device;
        if (!program.ops || device.recommendedMaxWorkingSetSize<(16ull<<30)) return false;
        auto queue=[device newCommandQueue];
        auto w=[device newBufferWithBytes:weights length:bytes options:MTLResourceStorageModeShared];
        auto x=[device newBufferWithBytes:input length:16*k*4 options:MTLResourceStorageModeShared];
        auto y=[device newBufferWithLength:16*n*4 options:MTLResourceStorageModeShared];
        auto ref=[device newBufferWithLength:16*n*4 options:MTLResourceStorageModeShared];
        if (!queue || !w || !x || !y || !ref) return false;
        // For draft verification compare the two-plane result with two
        // independent register tiles, including every partial second tile.
        for (unsigned rows=draft ? 9 : 1;rows<=16;++rows) {
            memset(y.contents,0xff,y.length);
            auto cmd=[queue commandBuffer];
            auto enc=[cmd computeCommandEncoder];
            if (!enc) return false;
            [enc setBuffer:w offset:0 atIndex:0];
            auto encode=[&](Buffer dst, unsigned start, unsigned width) {
                unsigned op=draft ? program.gemvBase+(width==8 ? MiniProgram::DraftTile : MiniProgram::DraftWide)
                                  : program.linearOp(q,width);
                [enc setComputePipelineState:program.ops[op]];
                unsigned shape[]={k,n,width};
                [enc setBuffer:x offset:start*k*4 atIndex:1];
                [enc setBuffer:dst offset:start*n*4 atIndex:2];
                [enc setBytes:shape length:sizeof(shape) atIndex:3];
                if (draft && width>8) {
                    [enc dispatchThreadgroups:MTLSizeMake(n/64,2,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
                    return;
                }
                unsigned groups=n%32 ? 1 : 4;
                [enc dispatchThreadgroups:MTLSizeMake(n/(8*groups),1,1)
                    threadsPerThreadgroup:MTLSizeMake(32*groups,1,1)];
            };
            if (rows==1 && (n==130560 || n==65536)) {
                for (unsigned rep=0;rep<16;++rep) encode(ref,0,1);
            }
            if (draft) {
                encode(ref,0,8);
                encode(ref,8,8);
            } else encode(ref,rows-1,1);
            encode(y,0,rows);
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.error) NSLog(@"Metal: %@",cmd.error.localizedDescription);
            if (cmd.status!=MTLCommandBufferStatusCompleted ||
                memcmp(y.contents,ref.contents,rows*n*4)) return false;
            if (draft) {
                auto data=static_cast<const uint32_t *>(y.contents);
                for (unsigned i=rows*n;i<16*n;++i) if (data[i]!=UINT32_MAX) return false;
            }
            if (n==65536 && (rows==1 || rows==4 || rows==8 || rows==9 || rows==16)) {
              for (unsigned trial=0;trial<8;++trial) {
                auto begin=std::chrono::steady_clock::now();
                auto timed=[queue commandBuffer];
                enc=[timed computeCommandEncoder];
                if (!enc) return false;
                [enc setBuffer:w offset:0 atIndex:0];
                for (unsigned rep=0;rep<18;++rep) encode(y,0,rows);
                [enc endEncoding];
                [timed commit];
                [timed waitUntilCompleted];
                double wall=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-begin).count()/18;
                if (timed.status!=MTLCommandBufferStatusCompleted ||
                    memcmp(y.contents,ref.contents,rows*n*4)) return false;
                if(trial>=3) fprintf(stderr,"Q%u_K N=%u M=%u gpu=%.3f wall=%.3f us (18 dispatches)\n",
                    q,n,rows,(timed.GPUEndTime-timed.GPUStartTime)*1e6/18,wall);
              }
            }
            if (rows==1 && (n==130560 || n==65536))
                fprintf(stderr,"Q%u_K N=%u %.1f GB/s (18 dispatches)\n",q,n,18.*bytes/1e9/(cmd.GPUEndTime-cmd.GPUStartTime));
        }
        memcpy(output,y.contents,16*n*4);
        return true;
    }
}
#endif

// A binding set lives only while both the DSpark allocations and the
// target session are live. ARC releases partially built sets on failure.
struct DraftViews {
    Buffer packed, keys, values;
    size_t weights[37], scales[22];
};

extern "C" size_t oxe_mini_allocated(const MiniMetalSession *s) {
    return s->program->device.currentAllocatedSize;
}

extern "C" void oxe_mini_free_draft(DraftViews *views) {
    @autoreleasepool { delete views; }
}

extern "C" DraftViews *oxe_mini_bind_draft(MiniMetalSession *s,
                                const uint8_t *const *matrices, const float *const *norms,
                                uint16_t *k, uint16_t *v, const uint32_t *shape) {
    @autoreleasepool {
        auto device=s->program->device;
        auto start=s->profile.wall ? clock_gettime_nsec_np(CLOCK_UPTIME_RAW) : 0;
        auto view=[&](const void *ptr,size_t bytes)->Buffer {
            if ((uintptr_t(ptr)|bytes)&(getpagesize()-1)) return nil;
            return [device newBufferWithBytesNoCopy:const_cast<void *>(ptr) length:bytes
                                             options:MTLResourceStorageModeShared deallocator:nil];
        };
        DraftViews bindings{};
        bindings.keys=view(k,(size_t(shape[2])*2560+16383)&~size_t(16383));
        bindings.values=view(v,(size_t(shape[3])*2560+16383)&~size_t(16383));
        if (!bindings.keys || !bindings.values) return nullptr;
        const unsigned widths[]={4096,256,256,4096,8192,8192,8192};
        size_t bytes=0;
        auto width=[&](unsigned i) { return i==0 ? 10240u : i==36 ? 16384u : widths[(i-1)%7]; };
        auto normWidth=[](unsigned i) { return i==21 || i%4<2 ? 2048u : 128u; };
        for (unsigned i=0;i<37;++i) {
            if (!matrices[i] || (uintptr_t(matrices[i])&(getpagesize()-1))) return nullptr;
            bindings.weights[i]=bytes;
            bytes+=width(i)*1152;
        }
        for (unsigned i=0;i<22;++i) {
            bindings.scales[i]=bytes;
            bytes+=normWidth(i)*4;
        }
        const auto limit=device.recommendedMaxWorkingSetSize/100*85;
        if (bytes>limit || !fitsResidency(limit-bytes,{s->weights,s->angles,s->draft.arena,
                                                      bindings.keys,bindings.values})) return nullptr;
        bindings.packed=[device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!bindings.packed) return nullptr;
        auto dst=static_cast<uint8_t *>(bindings.packed.contents);
        for (unsigned i=0;i<37;++i) memcpy(dst+bindings.weights[i],matrices[i],width(i)*1152);
        for (unsigned i=0;i<22;++i) memcpy(dst+bindings.scales[i],norms[i],normWidth(i)*4);
#ifdef MINI_GEMV
        {
            std::lock_guard<std::mutex> lock(draftWeightsMutex);
            draftWeights=bindings.packed;
        }
#endif
        if (s->profile.wall)
            fprintf(stderr,"mini_draft bind_ms=%.4f packed_bytes=%zu\n",
                    (clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-start)*1e-6,bytes);
        return new DraftViews(bindings);
    }
}

extern "C" bool oxe_mini_draft(MiniMetalSession *s, const DraftViews *views, size_t embedding,
                                const uint32_t *ids, const float *features,
                                const uint32_t *shape, float *hidden, uint32_t *top) {
#ifndef MINI_GEMV
    return false;
#else
    @autoreleasepool {
        using Clock=std::chrono::steady_clock;
        auto start=s->profile.wall ? Clock::now() : Clock::time_point{};
        const auto &program=*s->program;
        const unsigned base=program.gemvBase, rows=shape[0], pending=shape[1], total=rows+pending;
        const auto &weights=views->weights;
        const auto &scales=views->scales;
        auto keys=views->keys, values=views->values;
        // Consume at most once, even if encoding or completion fails.
        const bool reuse=s->predicted && s->predictedEmbedding==embedding &&
            static_cast<const uint32_t *>(s->prediction.contents)[0]==ids[0];
        s->predicted=false;
        auto &draft=s->draft;
        struct Slice {
            Buffer buffer;
            size_t offset;
            Slice(Buffer b,size_t start=0):buffer(b),offset(start) {}
            void *data() const { return static_cast<char *>(buffer.contents)+offset; }
        };
        size_t offset=0;
        auto scratch=[&](unsigned i) {
            Slice slice(draft.arena,offset);
            offset+=draft.words[i]*4;
            return slice;
        };
        auto scale=[&](unsigned i) { return Slice(views->packed,scales[i]); };
        auto x=scratch(0), norm=scratch(1), fc=scratch(2);
        auto q=scratch(3), key=scratch(4), val=scratch(5);
        auto context=scratch(6), proj=scratch(7), gate=scratch(8);
        auto up=scratch(9), output=scratch(10), input=scratch(11);
        auto stamp=[&] { return s->profile.wall ? clock_gettime_nsec_np(CLOCK_UPTIME_RAW)*1e-9 : 0.; };
        double encoded=stamp();
        uint32_t local[8];
        if (rows>unsigned(reuse)) {
            // A draft reads only a handful of embedding rows. Binding the
            // full target mapping here makes the first command pay for
            // residency of the entire model. The FC scratch is dead until
            // after embedding and has room for all eight packed rows.
            if (rows>8) return false;
            constexpr size_t rowBytes=8*144;
            constexpr size_t bytes=130560*rowBytes;
            if (embedding>s->weights.length || bytes>s->weights.length-embedding) return false;
            const auto src=static_cast<const uint8_t *>(s->weights.contents)+embedding;
            auto dst=static_cast<uint8_t *>(fc.data());
            for (unsigned i=0;i<rows-reuse;++i) {
                if (ids[i+reuse]>=130560) return false;
                local[i]=i;
                memcpy(dst+i*rowBytes,src+ids[i+reuse]*rowBytes,rowBytes);
            }
        }
        auto cmd=s->unretained ? [s->queue commandBufferWithUnretainedReferences] : [s->queue commandBuffer];
        if (!cmd) return false;
        auto &profile=s->profile;
        profile.count=0;
        id<MTLComputeCommandEncoder> enc=nil;
        if (!profile.begin(cmd,enc,MiniProfile::Other)) return false;
        if (!enc) enc=[cmd computeCommandEncoder];
        if (!enc) return false;
        auto bind=[&](unsigned op,std::initializer_list<Slice> args) {
            [enc setComputePipelineState:program.ops[op]];
            unsigned i=0;
            for (auto b:args) [enc setBuffer:b.buffer offset:b.offset atIndex:i++];
        };
        auto send=[&](unsigned w,unsigned h=1,unsigned threads=32) {
            [enc dispatchThreadgroups:MTLSizeMake(w,h,1) threadsPerThreadgroup:MTLSizeMake(threads,1,1)];
        };
        auto linear=[&](unsigned i,Slice src,Slice dst,unsigned in,unsigned out,unsigned n) {
            if (!profile.begin(cmd,enc,MiniProfile::DraftProjection)) return false;
            // Only K/V and the pending-feature projection can exceed eight rows.
            bool wide=n>8;
            auto op=wide ? MiniProgram::DraftWide : n>=5 ? MiniProgram::DraftTile : MiniProgram::Linear4;
            bind(base+op,{Slice(views->packed,weights[i]),src,dst});
            uint32_t dims[]={in,out,n};
            [enc setBytes:dims length:sizeof(dims) atIndex:3];
            if (wide) send(out/64,2,256);
            else send(out/32,1,128);
            return profile.begin(cmd,enc,MiniProfile::Other);
        };
        if (rows>unsigned(reuse)) {
            bind(base+MiniProgram::Embed,{fc});
            [enc setBytes:local length:(rows-reuse)*4 atIndex:1];
            [enc setBuffer:x.buffer offset:x.offset+reuse*2048*4 atIndex:2];
            send(64,rows-reuse);
        }
        if (pending) {
            // Rust has already gathered the accepted path in logical order.
            memcpy(input.data(),features,pending*10240*4);
            if (!linear(0,input,fc,10240,2048,pending)) return false;
            bind(7,{fc,scale(0),norm});
            [enc setBufferOffset:norm.offset+rows*2048*4 atIndex:2];
            send(pending);
        }
        uint32_t args[8];
        memcpy(args,shape,sizeof(args));
        for (unsigned l=0;l<5;++l) {
            unsigned m=1+l*7,a=1+l*4;
            args[7]=l;
            bind(7,{x,scale(a),norm});
            send(rows);
            if (!linear(m,norm,q,2048,4096,rows)) return false;
            if (!linear(m+1,norm,key,2048,256,total)) return false;
            if (!linear(m+2,norm,val,2048,256,total)) return false;
            auto rotate=[&](Slice src,unsigned index,unsigned heads,unsigned count) {
                bind(base+MiniProgram::DraftRotate,{src,scale(index),val,keys,values});
                [enc setBytes:args length:sizeof(args) atIndex:5];
                [enc setBytes:&heads length:4 atIndex:6];
                send(heads,count);
            };
            rotate(q,a+1,32,rows);
            rotate(key,a+2,2,total);
            bind(base+MiniProgram::DraftAttention,{q,key,val,keys,values,context});
            [enc setBytes:args length:sizeof(args) atIndex:6];
            send(rows*32,1,128);
            if (!linear(m+3,context,proj,4096,2048,rows)) return false;
            bind(11,{x,proj});
            send(rows*16,1,128);
            bind(7,{x,scale(a+3),norm});
            send(rows);
            if (!linear(m+4,norm,gate,2048,8192,rows)) return false;
            if (!linear(m+5,norm,up,2048,8192,rows)) return false;
            bind(12,{gate,up});
            send(rows*64,1,128);
            if (!linear(m+6,gate,proj,8192,2048,rows)) return false;
            bind(11,{x,proj});
            send(rows*16,1,128);
        }
        bind(7,{x,scale(21),norm});
        send(rows);
        if (!linear(36,norm,output,2048,16384,rows)) return false;
        if (!profile.begin(cmd,enc,MiniProfile::DraftShortlist)) return false;
        // Reuse the now-dead FFN activation for 32 sorted lists per row.
        bind(base+MiniProgram::DraftStripes,{output,up});
        send(32,rows);
        bind(base+MiniProgram::DraftTop,{up,proj});
        send(rows);
        [enc endEncoding];
        double commit=stamp();
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.error) NSLog(@"Metal: %@",cmd.error.localizedDescription);
        if (cmd.status!=MTLCommandBufferStatusCompleted) return false;
        if (profile.count) profile.report(cmd,shape[6],0,0,0);
        memcpy(hidden,norm.data(),rows*2048*4);
        memcpy(top,proj.data(),rows*64*8);
        if (s->profile.wall)
            fprintf(stderr,"mini_draft enc_ms=%.4f commit_ms=0 kernel_start_ms=%.4f kernel_end_ms=%.4f gpu_start_ms=%.4f gpu_end_ms=%.4f "
                    "rows=%u pending=%u gpu_ms=%.4f wall_ms=%.4f allocated=%zu warmup=%u\n",
                    1000*(encoded-commit),1000*(cmd.kernelStartTime-commit),1000*(cmd.kernelEndTime-commit),
                    1000*(cmd.GPUStartTime-commit),1000*(cmd.GPUEndTime-commit),rows,pending,1000*(cmd.GPUEndTime-cmd.GPUStartTime),
                    std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count(),
                    oxe_mini_allocated(s),shape[7]);
        return true;
    }
#endif
}

#ifdef MINI_GEMV
// Exercise the shortlist independently of the target verifier, which
// can hide incorrect proposals by rejecting them all.
extern "C" bool oxe_mini_top_probe(const char *source, const float *input, uint32_t *pairs) {
    @autoreleasepool {
        const auto &p=mini_program(source,true);
        if (!p.ops) return false;
        auto queue=[p.device newCommandQueue];
        auto cmd=[queue commandBuffer];
        auto enc=[cmd computeCommandEncoder];
        auto x=[p.device newBufferWithBytes:input length:16384*4 options:MTLResourceStorageModeShared];
        auto y=[p.device newBufferWithLength:64*8 options:MTLResourceStorageModeShared];
        auto stripes=[p.device newBufferWithLength:32*64*8 options:MTLResourceStorageModePrivate];
        if (!x || !y || !stripes || !enc) {
            if (enc) {
                [enc endEncoding];
                enc=nil;
            }
            return false;
        }
        [enc setComputePipelineState:p.ops[p.gemvBase+MiniProgram::DraftStripes]];
        [enc setBuffer:x offset:0 atIndex:0];
        [enc setBuffer:stripes offset:0 atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(32,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        [enc setComputePipelineState:p.ops[p.gemvBase+MiniProgram::DraftTop]];
        [enc setBuffer:stripes offset:0 atIndex:0];
        [enc setBuffer:y offset:0 atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.error) NSLog(@"Metal: %@",cmd.error.localizedDescription);
        if (cmd.status!=MTLCommandBufferStatusCompleted) return false;
        memcpy(pairs,y.contents,64*8);
        return true;
    }
}
#endif

extern "C" void *oxe_activity_begin() {
    @autoreleasepool {
#ifdef MINI_GEMV
        if (auto program=activeMini.load(); program && !warmMini(*program))
            NSLog(@"Metal: MiniCPM5 warm submission failed");
#endif
        id token=[NSProcessInfo.processInfo
            beginActivityWithOptions:NSActivityUserInitiatedAllowingIdleSystemSleep
            reason:@"Active model inference"];
        return (__bridge_retained void *)token;
    }
}

extern "C" void oxe_activity_end(void *handle) {
    @autoreleasepool {
        id token=(__bridge_transfer id)handle;
        [NSProcessInfo.processInfo endActivity:token];
    }
}
