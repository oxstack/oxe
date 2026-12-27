#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <CommonCrypto/CommonDigest.h>
#import <objc/runtime.h>
#include "chain.h"
#include "view_budget.h"
#include "slru.h"
#include "metal_scratch.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <initializer_list>
#include <iterator>
#include <map>
#include <string>

// Retained by the pool itself, so a queue retaining the set after the
// prewarm owner drops still holds the charge. Neither queue pays twice.
@interface OxePoolCharge : NSObject {
@public
    ViewBudget budget;
}
@end
@implementation OxePoolCharge
@end

namespace {
using Buffer=id<MTLBuffer>;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
struct WeightSet {
    id<MTLResidencySet> set=nil;
    uint64_t remaining=0,capacity=0;
    explicit WeightSet(id<MTLDevice> dev) {
        if(@available(macOS 15.0,*)) {
            if(NSProcessInfo.processInfo.physicalMemory < (36ull<<30)) return;
            if(![dev respondsToSelector:@selector(newResidencySetWithDescriptor:error:)]) return;
            auto limit=dev.recommendedMaxWorkingSetSize/100*85;
            capacity=remaining=limit;
            auto desc=[MTLResidencySetDescriptor new];
            set=[dev newResidencySetWithDescriptor:desc error:nil];
        }
    }
    bool add(Buffer b) {
        if(!set || !b) return false;
        if([set containsAllocation:b]) return true;
        auto bytes=std::max(b.length,b.allocatedSize);
        if(bytes>remaining) return false;
        remaining-=bytes;
        [set addAllocation:b];
        return true;
    }
};
#endif
struct Arg {
    Buffer b;
    size_t offset;
    Arg(Buffer buf=nil,size_t off=0):b(buf),offset(off){}
};
// "auto" isolates the shape-gated attention schedule. The default
// combines attention tiles and the hyperconnection schedule.
enum class StepTiles { Off, Attention, All };
static StepTiles stepTiles() {
    static const auto mode=[] {
        const char *v=std::getenv("OXE_METAL_STEP_TILES");
        if(v && !strcmp(v,"auto")) return StepTiles::Attention;
        return !v || !strcmp(v,"1") ? StepTiles::All : StepTiles::Off;
    }();
    return mode;
}
static constexpr bool stepAttentionTiles(StepTiles mode,unsigned rows) {
    return mode==StepTiles::All || (mode==StepTiles::Attention && rows>=4);
}
static_assert(!stepAttentionTiles(StepTiles::Off,6));
static_assert(!stepAttentionTiles(StepTiles::Attention,1));
static_assert(!stepAttentionTiles(StepTiles::Attention,2));
static_assert(!stepAttentionTiles(StepTiles::Attention,3));
static_assert(stepAttentionTiles(StepTiles::Attention,4));
static_assert(stepAttentionTiles(StepTiles::Attention,6));
static_assert(stepAttentionTiles(StepTiles::All,1));
enum class StepSchedule { Default, Fused, Single, Serial };
static StepSchedule stepSchedule() {
    static const auto mode=[] {
        const char *v=std::getenv("OXE_METAL_STEP_SCHEDULE");
        if(v && !strcmp(v,"fused")) return StepSchedule::Fused;
        if(v && !strcmp(v,"single")) return StepSchedule::Single;
        if(v && !strcmp(v,"serial")) return StepSchedule::Serial;
        return StepSchedule::Default;
    }();
    return mode;
}
static bool batchQsaEnabled() {
    static const bool enabled=[] {
        auto v=std::getenv("OXE_METAL_BATCH_QSA");
        return !v || !strcmp(v,"1");
    }();
    return enabled;
}
static bool moeTilesEnabled() {
    static const bool enabled=[] {
        const char *v=std::getenv("OXE_METAL_MOE_TILES");
        return v && !strcmp(v,"1");
    }();
    return enabled;
}
static bool routedEnabled() {
    static const bool enabled=[] {
        const char *v=std::getenv("OXE_METAL_ROUTED");
        return v && !strcmp(v,"1");
    }();
    return enabled;
}

static bool densePanel8() {
    static const bool enabled=[] {
        auto v=std::getenv("OXE_METAL_DENSE8");
        return v && !strcmp(v,"on");
    }();
    return enabled;
}

// One archive per complete set of pipelines. Publish only after every
// descriptor succeeds. Concurrent processes may safely race to replace it.
struct QwenArchive {
    id<MTLBinaryArchive> archive=nil;
    NSURL *url=nil;
    bool writing=false;

    void open(id<MTLDevice> dev,NSString *source,MTLCompileOptions *opt,NSString *variant) {
        auto process=NSProcessInfo.processInfo;
        auto env=process.environment;
        NSString *root=env[@"XDG_CACHE_HOME"];
        if(!root.length) root=[env[@"HOME"] stringByAppendingPathComponent:@"Library/Caches"];
        if(!root.isAbsolutePath) return;
        auto dir=[NSURL fileURLWithPath:[root stringByAppendingPathComponent:@"oxe/metal"] isDirectory:YES];
        auto fs=NSFileManager.defaultManager;
        if(![fs createDirectoryAtURL:dir withIntermediateDirectories:YES attributes:nil error:nil]) return;

        auto key=[NSMutableString stringWithFormat:@"%@/%@/%@/%@/%lu/%lu/%lu",dev.name,
                  dev.architecture.name,process.operatingSystemVersionString,variant,
                  (unsigned long)opt.mathMode,(unsigned long)opt.mathFloatingPointFunctions,
                  (unsigned long)opt.languageVersion];
        auto macros=opt.preprocessorMacros;
        for(NSString *name in [macros.allKeys sortedArrayUsingSelector:@selector(compare:)])
            [key appendFormat:@"/%@=%@",name,macros[name]];
        [key appendFormat:@"\n%@",source];
        auto bytes=[key dataUsingEncoding:NSUTF8StringEncoding];
        if(!bytes || bytes.length>UINT32_MAX) return;
        unsigned char digest[CC_SHA256_DIGEST_LENGTH];
        CC_SHA256(bytes.bytes,CC_LONG(bytes.length),digest);
        auto name=[NSMutableString stringWithString:@"qwen4-"];
        for(auto byte:digest) [name appendFormat:@"%02x",byte];
        url=[dir URLByAppendingPathComponent:name];
        auto desc=[MTLBinaryArchiveDescriptor new];
        if([fs fileExistsAtPath:url.path]) {
            desc.url=url;
            archive=[dev newBinaryArchiveWithDescriptor:desc error:nil];
            if(archive) return;
            desc.url=nil;
        }
        archive=[dev newBinaryArchiveWithDescriptor:desc error:nil];
        writing=archive!=nil;
    }

    id<MTLComputePipelineState> pipeline(id<MTLFunction> fn) {
        auto dev=fn.device;
        if(archive) {
            auto desc=[MTLComputePipelineDescriptor new];
            desc.computeFunction=fn;
            auto lookup=[&]() {
                desc.binaryArchives=@[archive];
                return [dev newComputePipelineStateWithDescriptor:desc
                    options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:nil];
            };
            if(!writing) {
                if(auto pipe=lookup()) return pipe;
                // A readable archive can lack a descriptor. Extend the opened
                // archive so earlier hits survive the atomic replacement.
                desc.binaryArchives=nil;
            }
            if([archive addComputePipelineFunctionsWithDescriptor:desc error:nil]) {
                writing=true;
                if(auto pipe=lookup()) return pipe;
            }
            // Unavailable archive or entry. Compile normally for this process.
            archive=nil;
            writing=false;
        }
        return [dev newComputePipelineStateWithFunction:fn error:nil];
    }

    void finish() {
        if(writing) {
            auto temp=[url URLByAppendingPathExtension:NSUUID.UUID.UUIDString];
            if(![archive serializeToURL:temp error:nil] ||
               rename(temp.fileSystemRepresentation,url.fileSystemRepresentation))
                [NSFileManager.defaultManager removeItemAtURL:temp error:nil];
            writing=false;
        }
        archive=nil;
    }
};

struct Chain {
    QwenArchive cache;
    std::mutex lock;
    id<MTLDevice> dev=MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue=[dev newCommandQueue];
    id<MTLLibrary> lib;
    std::map<std::string,id<MTLComputePipelineState>> pipes;
    Buffer scratch[25]={};
    Buffer history[40]={}, carry[40]={};
    bool slabPrefill=false;
    explicit Chain(bool step=false) {
        const char *source = step ?
#include "step_source.h"
        :
#include "chain_source.h"
        ;
        auto opt=[MTLCompileOptions new];
        // Select dense and expert variants together when compiling the
        // prefill library. Decode has a separate, unchanged numerical path.
        const char *mma=std::getenv("OXE_METAL_MMA_PREFILL");
        slabPrefill=!step && mma && !strcmp(mma,"on");
        auto macros=[NSMutableDictionary dictionary];
        if(slabPrefill) macros[@"QWEN_SLAB_PREFILL"]=@1;
        if(step && stepTiles()==StepTiles::All) macros[@"QWEN_STEP_TILES"]=@1;
        if(step && moeTilesEnabled()) macros[@"QWEN_MOE_TILES"]=@1;
        if(routedEnabled()) macros[@"QWEN_ROUTED"]=@1;
        opt.preprocessorMacros=macros;
        opt.mathMode=MTLMathModeSafe;
        opt.mathFloatingPointFunctions=MTLMathFloatingPointFunctionsPrecise;
        NSError *err=nil;
        auto shader=[NSString stringWithUTF8String:source];
        NSString *variant=step ?
            [NSString stringWithFormat:@"step/%d/%d/%d/%d",densePanel8(),batchQsaEnabled(),
             int(stepTiles()),int(stepSchedule())] : @"chain";
#ifdef QWEN_EMBED_STEP
        // The offline step library has exactly one macro enabled. Custom
        // variants and incompatible devices still use the source below.
        if(step && macros.count==1 && macros[@"QWEN_STEP_TILES"]) {
            static const char bytes[] =
#include "step_binary.h"
            ;
            constexpr size_t length=sizeof(bytes)-1;
            auto data=dispatch_data_create(bytes,length,nullptr,^{});
            lib=[dev newLibraryWithData:data error:nil];
            if(lib) {
                unsigned char digest[CC_SHA256_DIGEST_LENGTH];
                CC_SHA256(bytes,CC_LONG(length),digest);
                auto hash=[NSData dataWithBytes:digest length:sizeof digest];
                variant=[variant stringByAppendingFormat:@"/%@",[hash base64EncodedStringWithOptions:0]];
            }
        }
#endif
        if(!lib) lib=[dev newLibraryWithSource:shader options:opt error:&err];
        // Include host-only switches that change the set of prepared functions.
        if(lib) cache.open(dev,shader,opt,variant);
        if (!lib) fprintf(stderr,"Qwen4 Metal chain: %s\n",err.localizedDescription.UTF8String);
    }
    id<MTLComputePipelineState> pipeline(const char *name) {
        auto &pipe=pipes[name];
        if(!pipe) {
            auto fn=[lib newFunctionWithName:[NSString stringWithUTF8String:name]];
            if(fn) pipe=cache.pipeline(fn);
        }
        return pipe;
    }
};
Chain &native_chain() {
    static Chain chain;
    return chain;
}
}

// Leave the existing 28 GiB admission budget intact and reserve another
// 4 GiB for long-chain activations, routing, caches and PLE staging.
namespace {
constexpr bool long_enabled(const char *opt) {
    return !opt || (opt[0]=='1' && opt[1]=='\0');
}
bool q8_self() {
    static const bool enabled=[] {
        const char *opt=std::getenv("OXE_METAL_KV_Q8_SELF");
        return opt && long_enabled(opt);
    }();
    return enabled;
}
constexpr unsigned chain_rows(const char *opt, unsigned long long budget) {
    if(!long_enabled(opt) || budget<(32ull<<30)) return 6144u;
    // 8K additional rows need another 3 GiB including the host graph.
    return opt && budget>=(35ull<<30) ? 24576u : 16384u;
}
static_assert(chain_rows(nullptr,35ull<<30)==16384);
static_assert(chain_rows("1",35ull<<30)==24576);
static_assert(chain_rows("1",(35ull<<30)-1)==16384);
static_assert(chain_rows(nullptr,32ull<<30)==16384);
static_assert(chain_rows(nullptr,(32ull<<30)-1)==6144);
static_assert(chain_rows("1",(32ull<<30)-1)==6144);
static_assert(chain_rows("1",32ull<<30)==16384);
static_assert(chain_rows("0",48ull<<30)==6144);
static_assert(chain_rows("invalid",48ull<<30)==6144);
}

extern "C" unsigned fg_metal_chain_limit() {
    // CPU and streamed paths also query this limit. Avoid compiling a Metal
    // library or retaining chain resources just to inspect the device budget.
    static const unsigned limit=[] {
        const char *opt=std::getenv("OXE_METAL_QWEN_LONG");
        if(!long_enabled(opt)) return 6144u;
        @autoreleasepool {
            auto dev=MTLCreateSystemDefaultDevice();
            auto enabled=[](const char *name) {
                const char *s=std::getenv(name);
                return s && long_enabled(s);
            };
            // 32K logical positions, never more than 16K activations.
            if(dev.recommendedMaxWorkingSetSize>=(35ull<<30) &&
               (q8_self() || enabled("OXE_METAL_LONG_CHAIN_SEGMENT") || enabled("OXE_TURN_STATE_LADDER")))
                return 32768u;
            return chain_rows(opt,dev.recommendedMaxWorkingSetSize);
        }
    }();
    return limit;
}

extern "C" bool fg_metal_chain_prepare() {
    @autoreleasepool {
        auto &chain=native_chain();
        std::lock_guard guard(chain.lock);
        if(!chain.queue || !chain.lib || !chain.dev.hasUnifiedMemory ||
           chain.dev.recommendedMaxWorkingSetSize<(28ull<<30)) return false;
        for (NSString *name in chain.lib.functionNames)
            if(!chain.pipeline(name.UTF8String)) return false;
        chain.cache.finish();
        return true;
    }
}

// Drop reusable storage on hibernation or engine teardown. Other engines
// can share these pools, so wait for any synchronous submission to finish.
extern "C" void fg_metal_chain_release() {
    @autoreleasepool {
        auto &chain=native_chain();
        auto &hybrid=qwen_scratch();
        std::scoped_lock guard(chain.lock,hybrid.lock);
        for(auto &b:chain.scratch) b=nil;
        for(auto &b:chain.history) b=nil;
        for(auto &b:chain.carry) b=nil;
        for(auto &b:hybrid.buffers) b=nil;
    }
}

static unsigned denseLowFormat(ggml_tensor *t) {
    return t->type==GGML_TYPE_Q3_K ? 3 : t->type==GGML_TYPE_Q4_K ? 4 :
           t->type==GGML_TYPE_Q4_0 ? 40 : 0;
}

// One spelling defines both the slot and its Metal host name.
#define STEP_KERNELS(X) \
    X(tap_rows) X(expert_choose) X(expert_post) X(step_expert_norm) X(expert_scores) X(hc_init) X(hc_inject) X(hc_inject3)\
    X(hc_inject4) X(hc_inject40) X(hc_inject_bf16) X(hc_mix) X(hc_norm) X(hc_silu)\
    X(head_bound5) X(head_bound6) X(head_bound8) X(head_input) X(head_second) X(head_cut) X(head_norm5) X(head_norm6)\
    X(head_norm8) X(head_refine5) X(head_refine6) X(head_refine8) X(ple_mix) X(qsa)\
    X(qsa_gate) X(qsa_pool_store) X(qsa_rope) X(recurrent3) X(recurrent4) X(recurrent40)\
    X(recurrent_bf16) X(recurrent_conv) X(recurrent_f32) X(recurrent_gates) X(recurrent_norm)\
    X(shared_act) X(shared_scale) X(step_advance) X(step_argmax) X(step_topk_stripe) X(step_topk_merge) X(step_down2) X(step_down3)\
    X(step_down4) X(step_down42) X(step_down_one) X(step_down_small) X(step_embedding)\
    X(step_quad4) X(step_quad23) X(step_short4) X(step_short23) X(step_expert2) X(step_expert23) X(step_expert3) X(step_expert4) X(step_expert42)\
    X(step_expert5) X(step_gate5) X(step_gdn) X(step_gdn_conv) X(step_hc_1) X(step_hc_2) X(step_hc_3)\
    X(step_hc_4) X(step_hc_6) X(step_history) X(step_pool_scores) X(step_indices) X(step_max_stripe) X(step_mm17_1)\
    X(step_mm17_13) X(step_mm17_2) X(step_mm17_3) X(step_mm17_4) X(step_mm17_8) X(step_mm3_1)\
    X(step_mm3_16) X(step_mm3_2) X(step_mm3_25) X(step_mm3_3) X(step_mm3_4) X(step_mm3_8)\
    X(step_mm40_1) X(step_mm40_16) X(step_mm40_2) X(step_mm40_25) X(step_mm40_3) X(step_mm40_4)\
    X(step_mm40_8) X(step_mm4_1) X(step_mm4_16) X(step_mm4_2) X(step_mm4_25) X(step_mm4_3)\
    X(step_mm4_4) X(step_mm4_8) X(step_mm5_1) X(step_mm5_2) X(step_mm5_3) X(step_mm5_4)\
    X(step_mm6_1) X(step_mm6_2) X(step_mm6_3) X(step_mm6_4) X(step_mm6_6) X(step_mm6_8) X(step_mm8_8) X(step_small_8) X(step_mm8_1)\
    X(step_mm8_2) X(step_mm8_3) X(step_mm8_4) X(step_ple) X(step_ple_bf16) X(step_pool)\
    X(step_post_norm) X(step_q6_wide) X(step_q8_wide) X(step_qk) X(step_qkv) X(step_pv) X(step_raise_1)\
    X(step_raise_2) X(step_raise_3) X(step_raise_4) X(step_raise_6) X(step_reset) X(step_route) X(step_choose_pruned) X(step_scores4)\
    X(step_shared_1) X(step_shared_2) X(step_shared_3) X(step_shared_4) X(step_shared_6)\
    X(step_small_1) X(step_small_2) X(step_small_3) X(step_small_4) X(step_tail) X(step_tiles)\
    X(step_qsa5_8) X(step_qsa5_16) X(step_qsa5_25)\
    X(step_qsa6_8) X(step_qsa6_16) X(step_qsa6_25)\
    X(step_qsa8_8) X(step_qsa8_16) X(step_qsa8_25)\
    X(step_qsa17_8) X(step_qsa17_16) X(step_qsa17_25)\
    X(step_tree_pool)
#define STEP_SLOT(name) name,
enum class StepOp { STEP_KERNELS(STEP_SLOT) Count };
#undef STEP_SLOT
#define STEP_NAME(name) #name,
static constexpr const char *stepNames[]={STEP_KERNELS(STEP_NAME)};
#undef STEP_NAME
#undef STEP_KERNELS
static_assert(std::size(stepNames)==size_t(StepOp::Count));
static constexpr const char *stepName(StepOp op) { return stepNames[size_t(op)]; }

// Recomputing normalized keys in every recurrence group regresses decode.
// Keep the shader for the standalone parity test only.
static constexpr bool fuseGdnConv() { return false; }

struct StepPipelines {
    id<MTLComputePipelineState> slots[std::size(stepNames)]={};
    bool ready=false;
    explicit StepPipelines(Chain &chain) {
        auto lib=chain.lib;
        auto legacy=std::getenv("OXE_METAL_GDN_CONV_FUSE");
        if(legacy && !strcmp(legacy,"on"))
            fprintf(stderr,"Qwen4 fused GDN disabled, using separate convolution and recurrence\n");
        for(size_t i=0;i<std::size(stepNames);++i) {
            if(!densePanel8() && i>=size_t(StepOp::step_mm6_8) && i<=size_t(StepOp::step_small_8)) continue;
            if(!fuseGdnConv() && i==size_t(StepOp::step_gdn_conv)) continue;
            if(!batchQsaEnabled() && i>=size_t(StepOp::step_qsa5_8) && i<=size_t(StepOp::step_qsa17_25)) continue;
            if(i==size_t(StepOp::step_expert_norm) && stepSchedule()==StepSchedule::Default) continue;
            if(!moeTilesEnabled() && i>=size_t(StepOp::step_quad4) && i<=size_t(StepOp::step_short23)) continue;
            if(i==size_t(StepOp::step_scores4) && !routedEnabled() && !moeTilesEnabled()) continue;
            if(stepTiles()==StepTiles::Off && (i==size_t(StepOp::step_qk) || i==size_t(StepOp::step_pv))) continue;
            NSString *name=[NSString stringWithUTF8String:stepNames[i]];
            auto fn=[lib newFunctionWithName:name];
            if(!fn || ![fn.name isEqualToString:name]) {
                fprintf(stderr,"Qwen4 Metal step missing or mismatched kernel %s\n",stepNames[i]);
                return;
            }
            auto pipe=chain.cache.pipeline(fn);
            unsigned required=i==size_t(StepOp::step_choose_pruned) ? 512 : 256;
            if(pipe.threadExecutionWidth!=32 || pipe.maxTotalThreadsPerThreadgroup<required) {
                fprintf(stderr,"Qwen4 Metal step unavailable pipeline %s\n",stepNames[i]);
                return;
            }
            slots[i]=pipe;
        }
        chain.cache.finish();
        ready=true;
    }
    id<MTLComputePipelineState> operator[](StepOp op) const { return slots[size_t(op)]; }
};
static const StepPipelines &stepPipelines();

static StepOp injectKernel(ggml_tensor *t) {
    switch(denseLowFormat(t)) {
        case 3: return StepOp::hc_inject3;
        case 4: return StepOp::hc_inject4;
        case 40: return StepOp::hc_inject40;
        default: return t->type==GGML_TYPE_BF16 ? StepOp::hc_inject_bf16 : StepOp::hc_inject;
    }
}

static StepOp recurrentGates(const RecurrentLayer &a) {
    switch(denseLowFormat(a.beta)) {
        case 3: return StepOp::recurrent3;
        case 4: return StepOp::recurrent4;
        case 40: return StepOp::recurrent40;
    }
    return a.beta->type==GGML_TYPE_F32 ? StepOp::recurrent_f32 :
           a.beta->type==GGML_TYPE_BF16 ? StepOp::recurrent_bf16 : StepOp::recurrent_gates;
}

// Pool-owned views are valid only while the synchronous caller has paused
// eviction. Preserve the ordinary borrow path for an unwarmed context.
static Buffer expertBuffer(id<MTLDevice> dev,const ExpertView &e) {
    auto b=(__bridge Buffer)e.buffer;
    size_t bytes=size_t(e.slot)*256;
    if(b && b.device==dev && b.contents==e.base && b.length==bytes) return b;
    return qwen_scratch().borrow(dev,e.base,bytes);
}

// Encode an entire sequence of recurrent blocks. Only the final residual,
// draft taps and recurrent banks are published. Failure leaves the caller
// responsible for retrying from a fresh context.
extern "C" bool fg_metal_chain(RecurrentLayer *layers,unsigned count,unsigned rows,unsigned base,const PleView *ple,
                               const float *input,float *output,bool allRows,float *tapData,unsigned ntaps,
                               unsigned skip,unsigned tapMode) {
    @autoreleasepool {
        auto &chain=native_chain();
        std::lock_guard guard(chain.lock);
        auto dev=chain.dev;
        if (!chain.lib || rows<(base ? 24u : 128u) || rows>fg_metal_chain_limit() ||
            (fg_metal_chain_limit()==32768 && rows>16384) ||
            base>fg_metal_chain_limit()-rows || count!=40 || !ple ||
            !dev.hasUnifiedMemory || dev.recommendedMaxWorkingSetSize<(28ull<<30) ||
            skip>=rows || ntaps>8 || (ntaps && !tapData)) return false;
        unsigned capacity=(rows+63)&~63u, maxGroups=(std::min(rows,6144u)*8+63)/64+256;
        unsigned next=0;
        bool ok=true;
        auto alloc=[&](size_t words) -> Buffer {
            if(next>=25 || words>(192ull<<20) || words>dev.maxBufferLength/4) { ok=false; return nil; }
            auto &b=chain.scratch[next++];
            if(b && b.length>=words*4) return b;
            // Outside the segmented lab, keep growth beyond 4K local to this
            // submission. Drop the undersized buffer before allocating its
            // replacement so the long path needs no extra working set.
            b=nil;
            auto buf=[dev newBufferWithLength:words*4 options:MTLResourceStorageModeShared];
            if(!buf) ok=false;
            if(rows<=4096 || fg_metal_chain_limit()==32768) b=buf;
            return buf;
        };
        // The hyper-connection norm dies at hc_mix. During attention its
        // storage holds the result, then the routed SwiGLU tile after mix(1).
        auto res=alloc(capacity*8192), wide=alloc(capacity*8192);
        auto norm=alloc(std::max(capacity*8192,maxGroups*64*512));
        auto mixed=alloc(capacity*2048), inj=alloc(capacity*4), out=alloc(capacity*2048);
        // Q and K scratch also hold FP16 prefix + suffix for attention.
        unsigned kvWords=std::max(capacity*2048,(base+rows)*256);
        auto q=alloc(kvWords), k=alloc(kvWords), v=alloc(capacity*4096);
        // The recurrent convolution and history read wide before the WY
        // Gram matrix is needed. A later Z projection may reuse it again.
        auto gate=alloc(capacity*64), wy=wide, y=norm;
        auto low=alloc(capacity*512), up=alloc(capacity*512), scale=alloc(capacity);
        // PLE gates occupy all four residual streams, even when expert
        // projections are banded to 6144 rows.
        auto proj=alloc(std::max(capacity*8192,maxGroups*64*2048)), act=norm, tiles=alloc(maxGroups*65);
        auto picks=alloc(capacity*24), counts=alloc(256), starts=alloc(256);
        unsigned tapMask=0;
        for(unsigned l=0;l<count;++l) {
            if(layers[l].tap>=0 && unsigned(layers[l].tap)<ntaps)
                tapMask|=1u<<layers[l].tap;
        }
        if(tapMask!=(1u<<ntaps)-1) return false;
        const size_t tapWords=size_t(rows-skip)*2048*ntaps;
        auto taps=qwen_scratch().borrow(dev,tapData,tapWords*sizeof(float));
        if(!taps) taps=alloc(tapWords ? tapWords : 1);
        auto packed=alloc(8192*2048/2);
        auto pstate=alloc(9*8192);
        auto grid=alloc(6);
        id<MTLSharedEvent> ready=nil, done=nil;
        Buffer weights=nil;
        if (@available(macOS 12.0, *)) {
            // Preserve the existing Q4_K_S overlap schedule. Low-bit
            // expert chains keep the recurrent Z projection on Metal.
            // SGEMM consumes FP32 inputs, Metal consumes half panels. Use
            // the same overlap path for full ladder rungs and large chunks.
            // A common short tail still takes the Metal path.
            bool overlap=rows>=(q8_self() ? 512u : 768u);
            for(unsigned l=0;l<count;++l) {
                auto &a=layers[l];
                if(a.experts.down_format!=5 || (!a.query && a.z->type!=GGML_TYPE_Q8_0))
                    overlap=false;
            }
            if(overlap) {
                ready=[dev newSharedEvent];
                done=[dev newSharedEvent];
                weights=alloc(2048*4096);
                if(!ready || !done) return false;
            }
        } else return false;
        if(!ok) return false;
        if(base) memcpy(pstate.contents,ple->hist->data,9*8192*4);
        else memset(pstate.contents,0,9*8192*4);
        memcpy(mixed.contents,input,size_t(rows)*2048*4);
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        // Prefill borrows graph views only until the synchronous fence.
        // Detach on every exit, including failed gathers and GPU errors.
        ViewBudget prefillBudget;
        struct PrefillResidency {
            id<MTLCommandQueue> queue;
            id<MTLResidencySet> pool, dense;
            ~PrefillResidency() {
                if(dense) [queue removeResidencySet:dense];
                if(pool) [queue removeResidencySet:pool];
            }
        } wired{chain.queue,nil,nil};
        auto pool=(__bridge id<MTLResidencySet>)layers[0].experts.residency;
        WeightSet views(dev);
#endif
        auto cmd=[chain.queue commandBuffer];
        auto enc=[cmd computeCommandEncoder];
        if(!enc) return false;
        auto bind=[&](id<MTLComputePipelineState> pipe,std::initializer_list<Arg> args) {
            if(!ok) return;
            if(pipe.threadExecutionWidth!=32 || pipe.maxTotalThreadsPerThreadgroup<256) {ok=false;return;}
            [enc setComputePipelineState:pipe];
            unsigned i=0;
            for(auto arg:args) {
                if(!arg.b) {ok=false;return;}
                [enc setBuffer:arg.b offset:arg.offset atIndex:i++];
            }
        };
        auto start=[&](const char *name,std::initializer_list<Arg> args) {
            if(ok) bind(chain.pipeline(name),args);
        };
        auto send=[&](unsigned width,unsigned height=1,unsigned threads=32) {
            if(ok) [enc dispatchThreadgroups:MTLSizeMake(width,height,1) threadsPerThreadgroup:MTLSizeMake(threads,1,1)];
        };
        auto flat=[&](unsigned n){send(n/128,1,128);};
        auto weight=[&](ggml_tensor *t) -> Arg {
            size_t offset=0;
            size_t bytes=t->nb[1]*t->ne[1];
            auto b=qwen_scratch().view(dev,t,bytes,offset);
            if(!b) b=[dev newBufferWithBytes:t->data length:bytes options:MTLResourceStorageModeShared];
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
            if(views.set && !views.add(b)) views.set=nil;
#endif
            return Arg(b,offset);
        };
        auto dense=[&](ggml_tensor *t,Buffer x,Buffer dest) {
            unsigned width=t->ne[0], n=t->ne[1], shape[]={8,width,n,rows};
            auto w=weight(t);
            if(auto fmt=denseLowFormat(t)) {
                start(fmt==3 ? "panel3" : fmt==4 ? "panel4" : "panel40",{w,x,dest});
            } else if(t->type==GGML_TYPE_BF16) {
                start("panel17",{w,x,dest});
            } else if((t->type==GGML_TYPE_Q5_K || t->type==GGML_TYPE_Q6_K) &&
                      (rows<=6144 || size_t(width)*n>packed.length/2)) {
                start(t->type==GGML_TYPE_Q5_K ? "panel5" : "panel6",{w,x,dest});
            } else if(rows>=1024) {
                start(t->type==GGML_TYPE_Q5_K ? "expand5" :
                      t->type==GGML_TYPE_Q6_K ? "expand6" : "expand8",{w,packed});
                [enc setBytes:shape length:16 atIndex:2];
                send(n/64,width/32,128);
                start(chain.slabPrefill ? "slab16" : "panel16",{packed,x,dest});
            } else if(rows<=32 && t->type==GGML_TYPE_Q8_0) {
                start("qwen_short8",{w,x,dest});
                [enc setBytes:shape length:16 atIndex:3];
                send(n/16,(rows+15)/16,32);
                return;
            } else start("panel8",{w,x,dest});
            [enc setBytes:shape length:16 atIndex:3];
            send(n/64,capacity/64,128);
        };
        const bool preview=layers[0].experts.window_preview!=0;
        auto pair=[&](ggml_tensor *left,ggml_tensor *right,Buffer first,Buffer second) {
            auto a=weight(left), b=weight(right);
            if(rows>=1024) {
                start("expand_pair8",{a,b,packed});
                send(16,64,128);
                a=Arg(packed);
                b=Arg(packed,512*2048*2);
            }
            start(rows>=1024 ? "panel_pair16" : "panel_pair8",{a,b,mixed,first,second});
            [enc setBytes:&rows length:4 atIndex:5];
            send(16,capacity/64,128);
        };
        start("hc_init",{mixed,res}); flat(rows*2048);
        auto emb=[dev newBufferWithLength:size_t(rows)*2048*4 options:MTLResourceStorageModeShared];
        auto gathered=[dev newSharedEvent];
        if(!emb || !gathered || !ple->gather) { [enc endEncoding]; return false; }
        // Wide prompt bands may select all 256 experts. Reuse one layer
        // window, with explicit GPU release before each host overwrite.
        Buffer staging=nil;
        id<MTLSharedEvent> filled=nil, consumed=nil;
        if(layers[0].experts.slru_mb) {
            size_t span=0;
            for(unsigned l=0;l<count;++l)
                span=std::max(span,size_t(layers[l].experts.slot)*256);
            staging=[dev newBufferWithLength:span options:MTLResourceStorageModeShared];
            filled=[dev newSharedEvent];
            consumed=[dev newSharedEvent];
            if(!staging || !filled || !consumed) { [enc endEncoding]; return false; }
        }
        Buffer pending[40][4]={};
        Buffer history[40]={},state[40]={};
        for(unsigned l=0;l<count && ok;++l) {
            auto &a=layers[l];
            auto tap=[&](Buffer source) {
                if(a.tap<0 || unsigned(a.tap)>=ntaps) return;
                unsigned dims[]={skip,ntaps,unsigned(a.tap),tapMode};
                start("tap_rows",{source,taps});
                [enc setBytes:dims length:16 atIndex:2];
                flat((rows-skip)*512);
            };
            auto mix=[&](unsigned i) {
                if(i) start("step_post_norm",{res,out,inj,weight(a.norm[i]),norm});
                else start("hc_norm",{res,weight(a.norm[i]),norm});
                send(rows*4);
                start(stepName(injectKernel(a.inject[i])),{weight(a.inject[i]),norm,inj}); send(4,rows);
                dense(a.down[i],norm,low);
                start("hc_silu",{low}); flat(rows*256);
                dense(a.up[i],low,wide);
                start("hc_mix",{norm,wide,mixed}); flat(rows*2048);
            };
            if(l==1) {
                [enc endEncoding];
                [cmd encodeWaitForEvent:gathered value:1];
                enc=[cmd computeCommandEncoder];
                if(!enc) return false;
                dense(ple->key,emb,wide);
                dense(ple->value,emb,out);
                start("hc_norm",{wide,weight(ple->kn),norm}); send(rows*4);
                start("hc_norm",{res,weight(ple->qn),wide}); send(rows*4);
                start("ple_mix",{norm,wide,out,proj}); send(rows*4);
                start("hc_norm",{proj,weight(ple->cn),norm}); send(rows*4);
                start(ple->conv->type==GGML_TYPE_BF16 ? "ple_conv_bf16" : "ple_conv",{norm,weight(ple->conv),proj,res,pstate}); flat(rows*8192);
                start("ple_history",{Arg(norm,size_t(rows-9)*8192*4),pstate}); flat(9*8192);
            }
            mix(0);
            if(tapMode) tap(mixed);
            if(a.query) {
                // The decoder consumes interleaved K and V heads directly.
                auto cache=[&](ggml_tensor *t,size_t bytes,unsigned index) {
                    size_t offset=0;
                    auto buf=qwen_scratch().view(dev,t,bytes,offset);
                    if(!buf) {
                        buf=[dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
                        if(base && buf) memcpy(buf.contents,t->data,bytes);
                        pending[l][index]=buf;
                    }
                    return Arg(buf,offset);
                };
                unsigned total=base+rows, pools=total/4-base/4;
                auto advance=[](Arg a,size_t bytes) { return Arg(a.b,a.offset+bytes); };
                auto kc=cache(a.kc,total*544,0),vc=cache(a.vc,total*544,1);
                auto pk=cache(a.pk,total/4*256,2),tail=cache(a.tail,32*256,3);
                auto rope=[&](Buffer x,ggml_tensor *gamma,Buffer dest,unsigned d,unsigned heads,unsigned stride,unsigned step) {
                    unsigned dims[]={d,heads,stride,step};
                    start("qsa_rope",{x,weight(gamma),dest});
                    [enc setBytes:dims length:16 atIndex:3];
                    unsigned pos=step==4 ? base&~3u : base;
                    [enc setBytes:&pos length:4 atIndex:4];
                    send(heads,step==4 ? pools : rows);
                };
                dense(a.ik,mixed,low);
                start("qsa_pool",{low,up,tail});
                [enc setBytes:&base length:4 atIndex:3];send(pools,1,128);
                unsigned span[]={base,rows};
                start("qsa_tail",{low,tail});
                [enc setBytes:span length:8 atIndex:2]; send(32,1,128);
                rope(up,a.ik_norm,low,128,1,128,4);
                start("qsa_pool_store",{low,advance(pk,base/4*256)});flat(pools*128);
                dense(a.iq,mixed,low);
                rope(low,a.iq_norm,up,128,4,128,1);
                start(total>24576 ? "qsa_indices_32k" : total>16384 ? "qsa_indices_long" : "qsa_indices",{up,pk,proj,wide});
                [enc setBytes:&base length:4 atIndex:4]; send(rows,1,256);
                if(base) {
                    start("qsa_prefix",{kc,k}); flat(base*512);
                    start("qsa_prefix",{vc,q}); flat(base*512);
                }
                bool pairKV=(preview || rows>=1024) && a.key->type==GGML_TYPE_Q8_0 && a.value->type==GGML_TYPE_Q8_0;
                if(pairKV) pair(a.key,a.value,low,v);
                else dense(a.key,mixed,low);
                rope(low,a.k_norm,up,256,2,256,1);
                const char *cacheKernel=q8_self() ? "qsa_cache_self" : "qsa_cache";
                start(cacheKernel,{up,advance(kc,base*544),Arg(k,base*1024)});send(rows*16);
                if(!pairKV) dense(a.value,mixed,low);
                start(cacheKernel,{pairKV ? v : low,advance(vc,base*544),Arg(q,base*1024)});send(rows*16);
                dense(a.query,mixed,wide);
                rope(wide,a.q_norm,v,256,16,512,1);
                unsigned dims[]={2052,16,8,0};
                start("qsa",{v,k,q,proj,y});
                [enc setBytes:dims length:16 atIndex:5];send(2,rows);
                start("qsa_gate",{y,wide});flat(rows*4096);
            } else {
                if(weights) {
                    start("gate_rows",{weight(a.z),weights}); flat(4096*512);
                    [enc endEncoding];
                    [cmd encodeSignalEvent:ready value:l+1];
                    enc=[cmd computeCommandEncoder];
                    if(!enc) return false;
                }
                dense(a.qkv,mixed,wide);
                // Only cache owned scratch. Borrowed graph views cannot
                // survive a context change. Each submission reloads its own
                // history and GDN bank before dispatch, under chain.lock.
                const bool reuse=fg_metal_chain_limit()==32768;
                history[l]=reuse ? chain.history[l] : nil;
                if(!history[l]) history[l]=[dev newBufferWithLength:24576*4 options:MTLResourceStorageModeShared];
                if(reuse) chain.history[l]=history[l];
                state[l]=qwen_scratch().borrow(dev,a.state,524288*4);
                if(!state[l]) {
                    state[l]=reuse ? chain.carry[l] : nil;
                    if(!state[l]) state[l]=[dev newBufferWithLength:524288*4 options:MTLResourceStorageModeShared];
                    if(reuse) chain.carry[l]=state[l];
                }
                if(!history[l] || !state[l]) { [enc endEncoding]; return false; }
                if(base) {
                    memcpy(history[l].contents,a.history->data,24576*4);
                    if(state[l].contents!=a.state) memcpy(state[l].contents,a.state,524288*4);
                } else memset(state[l].contents,0,524288*4);
                unsigned fresh=base==0;
                start("recurrent_conv",{wide,weight(a.conv),history[l],q,k,v});
                [enc setBytes:&fresh length:4 atIndex:6]; send(64,rows);
                start("recurrent_history",{Arg(wide,size_t(rows-3)*8192*4),history[l]}); flat(24576);
                start(stepName(recurrentGates(a)),{weight(a.beta),weight(a.alpha),mixed,weight(a.dt),weight(a.a),gate});
                send(32,rows);
                start("gdn_gram",{q,k,gate,wy});
                [enc setBytes:&rows length:4 atIndex:4]; send((rows+7)/8,32);
                start("gdn_wy",{q,k,v,gate,state[l],y});
                [enc setBytes:&rows length:4 atIndex:6]; [enc setBuffer:wy offset:0 atIndex:7]; send(16,32);
                if(weights) {
                    [enc endEncoding];
                    [cmd encodeWaitForEvent:done value:l+1];
                    enc=[cmd computeCommandEncoder];
                    if(!enc) return false;
                } else dense(a.z,mixed,wide);
                start("recurrent_norm",{y,weight(a.g_norm),weights ? proj : wide}); send(rows*32);
            }
            dense(a.proj,y,out);
            mix(1);
            auto &e=a.experts;
            auto arena=staging ? staging : expertBuffer(dev,e);
            if(staging) {
                [enc endEncoding];
                [cmd encodeWaitForEvent:filled value:l+1];
                enc=[cmd computeCommandEncoder];
                if(!enc) return false;
            }
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
            if(!pool && views.set && !views.add(arena)) views.set=nil;
#endif
            if((preview || rows>=1024) && a.shared_gate->type==GGML_TYPE_Q8_0 && a.shared_up->type==GGML_TYPE_Q8_0) pair(a.shared_gate,a.shared_up,low,up);
            else {
                dense(a.shared_gate,mixed,low);
                dense(a.shared_up,mixed,up);
            }
            start("shared_act",{low,up}); flat(rows*512);
            dense(a.shared_down,low,out);
            start("shared_scale",{mixed,weight(a.shared_scale),scale}); send(rows);
            // The shared result stays live across bands. Route indices and
            // projection ranks are local to each band (1024 tiles maximum).
            for(unsigned first=0;first<rows;first+=6144) {
                unsigned nrows=std::min(rows-first,6144u), groups=(nrows*8+63)/64+256;
                bool window=rows<128 && e.down_format==5 && (e.gate_format==4 || e.gate_format==23);
                auto slice=[&](Buffer b,size_t stride){return Arg(b,first*stride*4);};
                auto x=slice(mixed,2048);
                start("expert_reset",{counts,tiles}); [enc setBytes:&groups length:4 atIndex:2];
                send((groups+127)/128,1,128);
                start("expert_scores4",{x,weight(a.router),low});
                [enc setBytes:&nrows length:4 atIndex:3]; send(64,(nrows+3)/4);
                start("expert_choose",{low,picks,counts}); send(nrows);
                unsigned routes=nrows*8;
                if(window) {
                    // At most 256 + floor(127*8/25) StepTiles (27
                    // words each) fit in the ordinary RoutedTile buffer.
                    const auto &pipes=stepPipelines();
                    if(!pipes.ready) { ok=false; break; }
                    bind(pipes[StepOp::step_tiles],{picks,counts,tiles});
                    [enc setBytes:e.offsets length:sizeof(e.offsets) atIndex:3];
                    [enc setBytes:&routes length:4 atIndex:4];
                    [enc setBuffer:grid offset:0 atIndex:5]; send(1,1,256);
                    auto project=[&](StepOp op,Arg input,Buffer output,unsigned offset) {
                        bind(pipes[op],{arena,input,output,tiles});
                        [enc setBytes:&e.gate length:4 atIndex:4];
                        if(ok) [enc dispatchThreadgroupsWithIndirectBuffer:grid indirectBufferOffset:offset
                            threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                    };
                    project(e.gate_format==4 ? StepOp::step_expert4 : StepOp::step_expert23,x,act,0);
                    project(StepOp::step_expert5,act,proj,12);
                } else {
                    start("expert_tiles",{counts,starts,tiles});
                    [enc setBytes:e.offsets length:sizeof(e.offsets) atIndex:3]; flat(256);
                    start("expert_assign",{picks,starts,tiles});
                    [enc setBytes:&routes length:4 atIndex:3]; send((routes+127)/128,1,128);
                    bool fused=e.gate_format==4 || e.gate_format==23;
                    auto gateName=fused ? "qwen_swiglu"+std::to_string(e.gate_format) : "qwen_pair"+std::to_string(e.gate_format);
                    start(gateName.c_str(),{arena,x,act,proj,tiles});
                    [enc setBytes:&nrows length:4 atIndex:5]; send(16,groups,128);
                    if(!fused) {
                        if(preview) start("qwen_swish_active",{act,proj,tiles});
                        else start("qwen_swish",{act,proj});
                        send(256,groups,128);
                    }
                    auto downName=e.down_format==5 ? "qwen_down" : "qwen_down"+std::to_string(e.down_format);
                    start(downName.c_str(),{arena,act,proj,tiles});
                    [enc setBytes:&e.gate length:4 atIndex:4]; send(32,groups,128);
                }
                start("expert_post",{slice(res,8192),proj,picks,slice(out,2048),
                                     slice(scale,1),slice(inj,4)});
                flat(nrows*512);
            }
            if(staging) {
                [enc endEncoding];
                [cmd encodeSignalEvent:consumed value:l+1];
                enc=[cmd computeCommandEncoder];
                if(!enc) return false;
            }
            if(!tapMode) tap(res);
        }
        [enc endEncoding];
        if(!ok) return false;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        if(pool) {
            wired.pool=pool;
            [chain.queue addResidencySet:pool];
        }
        if(views.set && prefillBudget.claim(views.capacity-views.remaining,views.capacity)) {
            [views.set commit];
            wired.dense=views.set;
            [chain.queue addResidencySet:views.set];
        }
#endif
        [cmd commit];
        if (@available(macOS 12.0, *)) {
            for(unsigned l=0;l<count;++l) {
                if(l==1) {
                    // The PLE data is only needed at the second layer.
                    // Release the GPU even on failure and drain before
                    // returning, so no KV writer can race the fallback.
                    ok=ple->gather(ple->context,(float *)emb.contents);
                    gathered.signaledValue=1;
                    if(!ok) {
                        if(done) done.signaledValue=count;
                        if(filled) filled.signaledValue=count;
                        [cmd waitUntilCompleted];
                        return false;
                    }
                }
                if(staging) {
                    while(l && ![consumed waitUntilSignaledValue:l timeoutMS:100])
                        if(cmd.status>=MTLCommandBufferStatusCompleted) return false;
                    auto &e=layers[l].experts;
                    memcpy(staging.contents,e.base,size_t(e.slot)*256);
                    filled.signaledValue=l+1;
                }
                if(!weights || layers[l].query) continue;
                while(![ready waitUntilSignaledValue:l+1 timeoutMS:100])
                    if(cmd.status>=MTLCommandBufferStatusCompleted) return false;
                // proj is unused from the start of this recurrent layer
                // until the output gate has consumed all rows.
                cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,rows,4096,2048,1.f,
                            (const float *)mixed.contents,2048,(const float *)weights.contents,2048,
                            0.f,(float *)proj.contents,4096);
                done.signaledValue=l+1;
            }
        }
        [cmd waitUntilCompleted];
        if(cmd.status!=MTLCommandBufferStatusCompleted) return false;
        // Native MTP pairs each token with its parent's four residual streams.
        // The graph selects the final row for the target head after this copy.
        const size_t outputRows=allRows ? rows : 1;
        memcpy(output,static_cast<const float *>(res.contents)+(rows-outputRows)*8192,
               outputRows*8192*sizeof(float));
        memcpy(ple->hist->data,pstate.contents,9*8192*4);
        for(unsigned l=0;l<count;++l) {
            auto &a=layers[l];
            if(a.query) {
                ggml_tensor *cache[]={a.kc,a.vc,a.pk,a.tail};
                for(unsigned i=0;i<4;++i)
                    if(pending[l][i]) memcpy(cache[i]->data,pending[l][i].contents,pending[l][i].length);
            } else {
                memcpy(a.history->data,history[l].contents,24576*4);
                if(a.state!=state[l].contents) memcpy(a.state,state[l].contents,524288*4);
            }
        }
        if(ntaps && tapData!=taps.contents)
            memcpy(tapData,taps.contents,tapWords*sizeof(float));
        if(fg_metal_chain_limit()==32768) {
            static unsigned long long segments=0; // protected by chain.lock
            fprintf(stderr,"metal_long_chain_segments=%llu\n",++segments);
        }
        fprintf(stderr,"Qwen4 Metal chain layers=%u rows=%u base=%u gpu_ms=%.3f\n",
                count,rows,base,(cmd.GPUEndTime-cmd.GPUStartTime)*1000);
        return true;
    }
}

extern "C" void oxe_qwen4_after_commit(void) __attribute__((weak_import));
#include "step_encoder.inc"
