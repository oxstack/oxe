#include <cmath>
#include <vector>
#include "step_policy.h"
#include "planes.inc"
#include <chrono>
#include <memory>
#include <sys/mman.h>

static Chain &step_chain() {
    static Chain chain(true);
    return chain;
}

static const StepPipelines &stepPipelines() {
    static const StepPipelines pipes(step_chain());
    return pipes;
}

// Called once under the prewarm lock before publishing resident_ready.
// Request residency without blocking an arriving request on a GPU fence.
extern "C" void *fg_metal_prewarm_experts(void *const *bases,const size_t *slots,void **views) {
    @autoreleasepool {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        auto dev=step_chain().dev;
        WeightSet weights(dev);
        auto set=weights.set;
        if(!set) return nullptr;
        Buffer buffers[40]={};
        for(unsigned i=0;i<40;++i) {
            // Rust has checked both formats. Bound the no-copy extent by
            // three Q2_0 through three Q5_K matrices, page aligned.
            if(slots[i]%4096 || slots[i]<216*4096 || slots[i]>528*4096) return nullptr;
            buffers[i]=qwen_scratch().borrow(dev,bases[i],slots[i]*256);
            if(!buffers[i]) return nullptr;
            if(!weights.add(buffers[i])) return nullptr;
        }
        [set commit];
        auto charge=[OxePoolCharge new];
        auto bytes=std::max<uint64_t>(set.allocatedSize,weights.capacity-weights.remaining);
        if(!charge || !charge->budget.claim(bytes,weights.capacity)) return nullptr;
        static char chargeKey;
        objc_setAssociatedObject(set,&chargeKey,charge,OBJC_ASSOCIATION_RETAIN_NONATOMIC);
        [set requestResidency];
        for(unsigned i=0;i<40;++i) views[i]=(__bridge_retained void *)buffers[i];
        return (__bridge_retained void *)set;
#else
        return nullptr;
#endif
    }
}

extern "C" void fg_metal_end_residency(void *handle) {
    @autoreleasepool {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        auto set=(__bridge_transfer id<MTLResidencySet>)handle;
        [set endResidency];
#endif
    }
}

// The model owns the mapping and outlives this diagnostic no-copy view.
struct MetalPle {
    Arg data;
    size_t rows;
};
void fg_free_metal_ple(MetalPle *p) { delete p; }
bool fg_ple_ready(MetalPle *p,const int32_t *ids,unsigned n) {
    if(!p) return false;
    for(unsigned i=0;i<n;++i) if(size_t(ids[i])>=p->rows) return false;
    return true;
}
bool fg_metal_step_supported() {
    @autoreleasepool {
        auto &chain=step_chain();
        std::lock_guard guard(chain.lock);
        if(!chain.dev.hasUnifiedMemory || chain.dev.recommendedMaxWorkingSetSize<(28ull<<30) ||
           !chain.queue || !chain.lib) return false;
        return stepPipelines().ready;
    }
}
MetalPle *fg_prepare_metal_ple(ggml_tensor *t,uint64_t available) {
    // Binding the multi-GiB mapping can stall the first GPU submission
    // for seconds. Prefer the bounded host gather during encoding.
    auto view=std::getenv("OXE_METAL_QWEN_PLE");
    if(!view || strcmp(view,"1")) return nullptr;
    // Admission happens before expert prewarm. Reserve 18.0625 GiB for R4
    // and another 6 GiB for the graph, KV, scratch and other processes.
    if(!t || !t->data || t->type!=GGML_TYPE_IQ4_NL || t->ne[0]!=128 ||
       t->ne[1]<=0 || t->ne[1]>INT32_MAX || t->ne[2]!=1 || t->ne[3]!=1 ||
       t->nb[0]!=18 || t->nb[1]!=72) return nullptr;
    const size_t bytes=size_t(t->ne[1])*72;
    constexpr size_t reserve=(18ull<<30)+(64ull<<20)+(6ull<<30);
    // Sparse access does not guarantee sparse physical residency.
    if(available<reserve+bytes) return nullptr;
    @autoreleasepool {
        auto dev=MTLCreateSystemDefaultDevice();
        size_t page=getpagesize();
        if(bytes<=page || !dev.hasUnifiedMemory || dev.maxBufferLength<bytes+page ||
           dev.recommendedMaxWorkingSetSize<bytes+reserve) return nullptr;
        auto p=std::unique_ptr<MetalPle>(new(std::nothrow) MetalPle);
        if(!p) return nullptr;
        // The final file page may be partial. Borrow complete pages only,
        // falling back for the entire batch if any ID reaches the tail.
        p->data.b=qwen_scratch().view(dev,t,bytes-page,p->data.offset);
        if(!p->data.b) return nullptr;
        p->rows=(p->data.b.length-p->data.offset)/72;
        auto base=static_cast<uint8_t *>(p->data.b.contents);
        auto size=p->data.b.length;
        if(!base) return nullptr;
        madvise(base,size,MADV_RANDOM);
        fprintf(stderr,"Qwen4 Metal PLE lazy view bytes=%zu available=%llu\n",size,available);
        return p.release();
    }
}
// Context-owned storage. No borrowed graph allocation is cached. Expert
// arenas are revalidated at every submission under the resident pool pause.
#include <arm_neon.h>
namespace {
constexpr unsigned MaxRows=25, Channels=8192;
// Split only the diagnostic run into timestamped compute passes. Retain
// the production submission boundary and one final completion wait.
enum Stage { Norm, HyperDown, HyperRaise, Ple, GdnQkv, Z, Conv, Gdn, Index, Query, Key, Value, Rope, Attention, Output, Router, GateUp, Down, Post, Shared, SharedDown, Head, Argmax, Screen, StageCount };
struct StepProfile {
    static constexpr unsigned Capacity=1024;
    id<MTLCounterSampleBuffer> samples=nil;
    Stage stages[Capacity];
    unsigned count=0;

    void prepare(id<MTLDevice> dev) {
        if(samples || ![dev supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) return;
        for(id<MTLCounterSet> set in dev.counterSets) {
            if(![set.name isEqualToString:MTLCommonCounterSetTimestamp]) continue;
            auto desc=[MTLCounterSampleBufferDescriptor new];
            desc.counterSet=set;
            desc.storageMode=MTLStorageModeShared;
            desc.sampleCount=2*Capacity;
            samples=[dev newCounterSampleBufferWithDescriptor:desc error:nil];
            break;
        }
    }
    id<MTLComputeCommandEncoder> begin(id<MTLCommandBuffer> cmd,Stage stage) {
        if(count>=Capacity) return nil;
        auto desc=[MTLComputePassDescriptor computePassDescriptor];
        auto a=desc.sampleBufferAttachments[0];
        a.sampleBuffer=samples;
        a.startOfEncoderSampleIndex=2*count;
        a.endOfEncoderSampleIndex=2*count+1;
        stages[count++]=stage;
        return [cmd computeCommandEncoderWithDescriptor:desc];
    }
    bool report(unsigned rows,double wall,double gpu,double gather) {
        auto data=[samples resolveCounterRange:NSMakeRange(0,2*count)];
        if(data.length!=2*count*sizeof(MTLCounterResultTimestamp)) return false;
        auto p=static_cast<const MTLCounterResultTimestamp *>(data.bytes);
        double ms[StageCount]={};
        for(unsigned i=0;i<count;++i) {
            auto lo=p[2*i].timestamp,hi=p[2*i+1].timestamp;
            if(!lo || hi==MTLCounterErrorValue || hi<lo) return false;
            ms[stages[i]]+=double(hi-lo)*1e-6;
        }
        static constexpr const char *labels[]={
            "Norm","HyperDown","HyperRaise","Ple","GdnQkv","Z",
            "Conv","Gdn","Index","Query","Key","Value",
            "Rope","Attention","Output","Router","GateUp","Down",
            "Post","Shared","SharedDown","Head","Argmax","Screen"};
        static_assert(sizeof(labels)/sizeof(*labels)==StageCount);
        fprintf(stderr,"metal_step_ms rows=%u wall=%.6f gpu=%.6f gather=%.6f",rows,wall,gpu,gather);
        double accounted=0;
        for(unsigned i=0;i<StageCount;++i) {
            fprintf(stderr," %s=%.6f",labels[i],ms[i]);
            accounted+=ms[i];
        }
        // Encoder intervals may overlap. This signed difference includes
        // gaps as well as overlaps and cannot be interpreted as stall time.
        fprintf(stderr," pass_sum_less_gpu=%.6f\n",accounted-gpu);
        return true;
    }
};
struct Records {
    Buffer conv, key, delta, gate;
};
struct LayerBuffers {
    Records bank[2];
    Buffer state, advanced, arena, pools;
    Arg cache[3];
    bool owned[3]={};
    RecurrentLayer layer{};
};
float *fp(Buffer b) { return static_cast<float *>(b.contents); }
void import_history(Buffer b,ggml_tensor *hist,unsigned n) {
    // MTLBuffer.contents is an Objective-C message. Resolve it once
    // per buffer, including the recurrent replay below.
    auto dst=fp(b);
    auto src=static_cast<const float *>(hist->data);
    for(unsigned j=0;j<Channels;++j)
        for(unsigned t=0;t<n;++t) dst[t*Channels+j]=src[j*n+t];
}
void export_history(ggml_tensor *hist,Buffer b,unsigned n,unsigned accepted) {
    auto src=fp(b);
    auto dst=static_cast<float *>(hist->data);
    for(unsigned j=0;j<Channels;++j)
        for(unsigned t=0;t<n;++t) dst[j*n+t]=src[(accepted+t)*Channels+j];
}
}
struct MetalStep {
    StepProfile profile;
    std::unique_ptr<ExpertSlru[]> cache;
    Buffer overflow=nil;
    uint64_t slabBytes=0, spill=0;
    size_t warmBytes=0, peakBytes=0, lastBytes=0;
    unsigned samples=0;
    void reportSlru() {
        if(!cache) return;
        uint64_t hits=0, requests=spill;
        for(unsigned i=0;i<40;++i) {
            hits+=cache[i].hits;
            requests+=cache[i].clock;
        }
        fprintf(stderr,"metal_slru hits=%llu requests=%llu spill=%llu bytes=%llu\n",
                hits,requests,spill,slabBytes);
        if(samples>320)
            fprintf(stderr,"metal_slru samples=%u warm=%zu peak=%zu last=%zu\n",
                    samples,warmBytes,peakBytes,lastBytes);
    }
    LayerBuffers layers[40];
    std::map<ggml_tensor *,Arg> weights;
    Buffer headNorm=nil, bounds=nil, sparse=nil, taps=nil;
    bool normReady=false;
    std::vector<unsigned> hot;
    ggml_tensor *normHead=nullptr;
    Buffer replayInput=nil, replayOutput=nil;
    Arg replayWeight;
    unsigned replayRows=0;
    Buffer scratch[24]={}, ple[2]={}, packedQkv=nil;
    ggml_tensor *pleHist=nullptr;
    unsigned bank=0,accepted=0,pos=0;
    bool live=false;
    id<MTLCommandQueue> queue=nil;
    id<MTLComputePipelineState> advance=nil;
    id<MTLCommandBuffer> pending=nil;
    bool drain() {
        if(!pending) return false;
        [pending waitUntilCompleted];
        bool ready=pending.status==MTLCommandBufferStatusCompleted;
        pending=nil;
        return ready;
    }
    // The pool set is shared and immutable. Keep context-specific dense
    // weights in a separate set so they can be released independently.
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
    ViewBudget budget;
    id<MTLResidencySet> warmed=nil,resident=nil;
#else
    static constexpr bool warmed=false,resident=false;
#endif
    bool triedResidency=false;
    bool triedAdvance=false;
    void detach() {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        if(warmed) [queue removeResidencySet:warmed];
        warmed=nil;
        if(resident) [queue removeResidencySet:resident];
        resident=nil;
        budget.release();
        triedResidency=false;
#endif
    }
    ~MetalStep() {
        reportSlru();
        drain();
        detach();
    }
};
// Replay only the projection. The final mixed inputs remain intact until
// the next step, including across accept/rewind. No KV mutation here.
bool fg_step_copy_head(MetalStep *s,unsigned row,float *dst) {
    @autoreleasepool {
        if(!s || row>=s->replayRows || !s->normHead) return false;
        std::lock_guard guard(step_chain().lock);
        auto cmd=[s->queue commandBuffer];
        auto enc=[cmd computeCommandEncoder];
        // The chain lock spans dispatch, completion and the host copy.
        auto output=s->replayOutput;
        if(!enc || !output) return false;
        auto q=s->normHead->type;
        auto op=q==GGML_TYPE_Q6_K ? StepOp::step_mm6_1 :
                q==GGML_TYPE_Q5_K ? StepOp::step_mm5_1 : StepOp::step_mm8_1;
        [enc setComputePipelineState:stepPipelines()[op]];
        [enc setBuffer:s->replayWeight.b offset:s->replayWeight.offset atIndex:0];
        [enc setBuffer:s->replayInput offset:row*2048*4 atIndex:1];
        [enc setBuffer:output offset:0 atIndex:2];
        unsigned dims[]={2048,248320,1,0};
        [enc setBytes:dims length:16 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1,248320/(q==GGML_TYPE_Q8_0 ? 4 : 8),1)
            threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if(cmd.status!=MTLCommandBufferStatusCompleted) return false;
        memcpy(dst,output.contents,248320*4);
        return true;
    }
}

void fg_step_free(MetalStep *s) {
    if(!s || !s->cache) { delete s; return; }
    // Weak probes never keep the buffers alive beyond context teardown.
    __weak id<MTLBuffer> views[41]={};
    for(unsigned i=0;i<40;++i) views[i]=s->layers[i].arena;
    views[40]=s->overflow;
    delete s;
    unsigned retained=0;
    for(unsigned i=0;i<41;++i) if(views[i]) ++retained;
    fprintf(stderr,"metal_slru retained_after_drop=%u\n",retained);
}
void fg_step_accept(MetalStep *s,unsigned n) {
    s->drain(); // A shorter re-commit supersedes any previous advance.
    s->accepted=n;
    s->live=true;
    if(!s->advance || !n) return;
    @autoreleasepool {
        auto cmd=[s->queue commandBuffer];
        auto enc=[cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if(!enc) return;
        [enc setComputePipelineState:s->advance];
        [enc setBytes:&n length:4 atIndex:5];
        for(auto &l:s->layers) {
            if(l.layer.query) continue;
            auto &b=l.bank[s->bank];
            unsigned i=0;
            for(auto buf:{l.state,b.key,b.delta,b.gate,l.advanced})
                [enc setBuffer:buf offset:0 atIndex:i++];
            [enc dispatchThreadgroups:MTLSizeMake(64,32,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        }
        [enc endEncoding];
        [cmd commit];
        s->pending=cmd;
    }
}

// Parents precede children, so forward compaction never destroys a
// later source. Keep the prefix and the pre-verify GDN state untouched.
void fg_step_compact(MetalStep *s,const int32_t *path,unsigned n) {
    s->drain();
    auto compact=[&](Buffer buf,size_t start,size_t stride) {
        auto base=static_cast<char *>(buf.contents)+start;
        for(unsigned r=1;r<n;++r)
            if(unsigned(path[r])!=r) memcpy(base+r*stride,base+path[r]*stride,stride);
    };
    compact(s->ple[s->bank],9*8192*4,8192*4);
    for(auto &l:s->layers) {
        auto &b=l.bank[s->bank];
        if(!l.layer.query) {
            compact(b.conv,3*8192*4,8192*4);
            compact(b.key,0,2048*4);
            compact(b.delta,0,4096*4);
            compact(b.gate,0,64*4);
            continue;
        }
        compact(b.conv,32*256,256);
        for(unsigned j=0;j<2;++j)
            compact(l.cache[j].b,l.cache[j].offset+s->pos*544,544);
        auto pk=static_cast<char *>(l.cache[2].b.contents)+l.cache[2].offset;
        auto pools=static_cast<char *>(l.pools.contents);
        for(unsigned r=0;r<n;++r)
            if((s->pos+r)%4==3) memcpy(pk+(s->pos+r)/4*256,pools+path[r]*256,256);
    }
}

// Checkpoint/backend boundary. The GPU base stays intact so rewind after
// serialization can publish a shorter prefix from the very same records.
void fg_step_finish(MetalStep *s,ggml_tensor *const *bank0) {
    if(!s || !s->live) return;
    const bool advanced=s->drain();
    unsigned n=s->accepted;
    export_history(s->pleHist,s->ple[s->bank],9,n);
    for(unsigned i=0;i<40;++i) {
        auto &l=s->layers[i];
        auto &a=l.layer;
        auto &b=l.bank[s->bank];
        if(a.query) {
            ggml_tensor *cache[]={a.kc,a.vc,a.pk};
            for(unsigned j=0;j<3;++j) if(l.owned[j]) {
                size_t count=j==2 ? (s->pos+n)/4 : s->pos+n;
                memcpy(cache[j]->data,l.cache[j].b.contents,count*cache[j]->nb[1]);
            }
            auto tail=static_cast<uint16_t *>(a.tail->data);
            auto src=static_cast<const uint16_t *>(b.conv.contents);
            for(unsigned t=0;t<32;++t)
                memcpy(tail+((s->pos+n+t)%32)*128,src+(n+t)*128,256);
            continue;
        }
        // Raw state access can normalize the CPU banks between a
        // checkpoint and rewind. Always write the currently active one.
        auto dst=bank0 ? static_cast<float *>(bank0[i]->data) : a.state;
        export_history(a.history,b.conv,3,n);
        // A successful advance already replayed exactly the accepted rows.
        // Copy out without swapping banks: a later rewind still needs the
        // original base. Missing or failed submissions use CPU replay.
        if(advanced) {
            memcpy(dst,l.advanced.contents,524288*sizeof(float));
            continue;
        }
        auto state=fp(l.state),key=fp(b.key),gate=fp(b.gate),delta=fp(b.delta);
        for(unsigned h=0;h<32;++h) for(unsigned r=0;r<128;++r) {
            unsigned row=(h*128+r)*128;
            for(unsigned j=0;j<128;j+=4) {
                auto v=vld1q_f32(state+row+j);
                for(unsigned t=0;t<n;++t) {
                    auto k=vld1q_f32(key+(t*16+h%16)*128+j);
                    v=vfmaq_n_f32(vmulq_n_f32(v,gate[(t*32+h)*2]),k,
                                  delta[(t*32+h)*128+r]);
                }
                vst1q_f32(dst+row+j,v);
            }
        }
    }
    s->live=false;
}

bool fg_metal_step(MetalStep *&ctx,RecurrentLayer *layers,const PleView &ple,
                   const StepIn &in,StepOut &result,bool &submitted) {
    @autoreleasepool {
        bool profile=in.gather_ms>=0;
        static const bool host=[] {
            auto v=std::getenv("OXE_METAL_STEP_PROFILE");
            return v && !strcmp(v,"host");
        }();
        const auto schedule=stepSchedule();
        static const bool disableConcurrency=[] {
            auto mode=std::getenv("OXE_METAL_CONC");
            return mode && !strcmp(mode,"off");
        }();
        const bool serial=schedule==StepSchedule::Serial || disableConcurrency;
        const bool fuse=schedule!=StepSchedule::Default;
        const bool single=schedule==StepSchedule::Serial || schedule==StepSchedule::Single;
        const bool timing=host || profile;
        using Clock=std::chrono::steady_clock;
        auto before=timing ? Clock::now() : Clock::time_point{};
        auto elapsed=[](Clock::time_point start) {
            return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        };
        double history_ms=0,state_ms=0,cache_ms=0;
        auto &chain=step_chain();
        std::lock_guard guard(chain.lock);
        auto dev=chain.dev;
        unsigned rows=in.rows,base=in.pos;
        if(!chain.lib || !rows || rows>MaxRows || in.sampleK>64 || !dev.hasUnifiedMemory ||
           dev.recommendedMaxWorkingSetSize<(28ull<<30)) return false;
        const auto &pipes=stepPipelines();
        if(!pipes.ready) return false;
        if(!ctx) ctx=new(std::nothrow) MetalStep;
        if(!ctx) return false;
        auto &s=*ctx;
        bool ok=true;
        unsigned slot=0,prev=s.bank,next=prev^1;
        auto alloc=[&](__strong Buffer &b,size_t words) -> Buffer {
            if(!b) b=[dev newBufferWithLength:words*4 options:MTLResourceStorageModeShared];
            if(!b || b.length<words*4) ok=false;
            return b;
        };
        auto tmp=[&](unsigned words) -> Buffer {
            if(slot>=24) { ok=false; return nil; }
            return alloc(s.scratch[slot++],words);
        };
        // Fixed capacity for all verify widths and up to eight tapped layers.
        if(in.tapCount) {
            if(in.tapCount>8 || !in.taps || in.chats) return false;
            alloc(s.taps,MaxRows*8*2048);
        }
        auto res=tmp(25*8192),wide=tmp(25*8192),norm=tmp(25*8192),mixed=tmp(25*2048);
        auto inj=tmp(25*4),out=tmp(25*2048),q=tmp(25*2048),v=tmp(25*4096);
        auto low=tmp(25*512),up=tmp(25*512),scale=tmp(25),proj=tmp(25*8*2048);
        auto tiles=tmp(200*27),counts=tmp(256),picks=tmp(25*24),emb=tmp(25*2048);
        auto logits=tmp(25*248320),ids=tmp(25),tokens=tmp(25),watch=tmp(25);
        // Keep each indirect grid for the diagnostic expert count.
        auto scores=tmp(25*16384),grid=tmp(40*6);
        // One depth and up to 25 root-to-node indices per row. Parent
        // bounds and topological order were checked in fg_decode_impl.
        auto paths=tmp(MaxRows*(MaxRows+1));
        auto lists=in.sampleK ? tmp(25*256*64*2) : nil;
        bool screening=in.auditHead || in.certHead;
        s.replayRows=0;
        if(screening) {
            alloc(s.headNorm,5*248320);
            alloc(s.bounds,2*MaxRows*248320);
            if(in.auditHead) alloc(s.sparse,MaxRows*248320);
            if(in.certHead) alloc(s.replayOutput,248320);
        }
        if(!ok) return false;
        auto path=static_cast<unsigned *>(paths.contents);
        for(unsigned t=0;t<rows;++t) {
            auto dst=path+26*t;
            int parent=in.parents ? in.parents[t] : int(t)-1;
            dst[0]=parent<0 ? 0 : path[26*parent]+1;
            if(parent>=0) memcpy(dst+1,path+26*parent+1,dst[0]*4);
            dst[1+dst[0]]=t;
        }
        auto current=alloc(s.ple[next],34*8192);
        s.pleHist=ple.hist;
        if(!ok) return false;
        auto stamp=profile ? Clock::now() : before;
        if(!s.live) import_history(current,ple.hist,9);
        if(profile) history_ms+=elapsed(stamp);
        memcpy(mixed.contents,in.embedding,rows*2048*4);
        const unsigned streams=in.chats ? in.chats->count : 1;
        MetalStep *states[16]={&s};
        unsigned lengths[16]={rows},bases[16]={base};
        if(auto *batch=in.chats) {
            if(!streams || streams>16 || in.parents || in.sampleK) return false;
            unsigned total=0;
            for(unsigned j=0;j<streams;++j) {
                auto &peer=*batch->steps[j];
                if(!peer) peer=new(std::nothrow) MetalStep;
                if(!peer || !batch->rows[j]) return false;
                states[j]=peer;
                lengths[j]=batch->rows[j];
                bases[j]=batch->base[j];
                total+=lengths[j];
                if(!j) continue;
                peer->pleHist=batch->history[j];
                auto dst=alloc(peer->ple[peer->bank^1],34*8192);
                if(!ok) return false;
                if(!peer->live) import_history(dst,peer->pleHist,9);
                for(unsigned i=0;i<40;++i) peer->layers[i].layer=batch->layers[j][i];
            }
            if(total!=rows || states[0]!=&s) return false;
            alloc(s.packedQkv,25*8192);
            if(!ok) return false;
        }
        if(in.relaxed) {
            // Address the child's token in its parent's complete logit row.
            auto offsets=static_cast<unsigned *>(tokens.contents);
            offsets[0]=0;
            for(unsigned t=1;t<rows;++t) {
                unsigned parent=in.parents ? unsigned(in.parents[t]) : t-1;
                if(parent>=t) return false;
                offsets[t]=parent*248320+in.tokens[t];
            }
        } else memcpy(tokens.contents,in.tokens,rows*4);
        // Queue residency must not extend a borrowed arena's lifetime
        // through another context's command buffers.
        if(!s.queue) s.queue=[dev newCommandQueue];
        if(!s.queue) return false;
        auto cmd=[s.queue commandBuffer];
        auto &probe=s.profile;
        if(profile) {
            probe.prepare(dev);
            probe.count=0;
            if(!probe.samples) {
                fprintf(stderr,"Metal step counters unavailable\n");
                profile=false;
            }
        }
        // Stage-boundary timestamps alone can include work from a sibling
        // encoder. A GPU event orders the passes without a host round trip.
        auto boundary=profile && in.isolate ? [dev newEvent] : nil;
        if(profile && in.isolate && !boundary) {
            fprintf(stderr,"Metal step isolation unavailable\n");
            profile=false;
        }
        auto encoder=[&]() {
            if(profile) return probe.begin(cmd,Norm);
            if(serial) return [cmd computeCommandEncoder];
            return [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        };
        auto enc=encoder();
        auto stage=[&](Stage nextStage) {
            if(!profile || !ok) return;
            [enc endEncoding];
            if(boundary) {
                [cmd encodeSignalEvent:boundary value:probe.count];
                [cmd encodeWaitForEvent:boundary value:probe.count];
            }
            enc=probe.begin(cmd,nextStage);
            if(!enc) ok=false;
        };
        if(!enc) return false;
        bool dispatched=false;
        unsigned barriers=0,dispatches=0;
        auto start=[&](StepOp op,std::initializer_list<Arg> args,bool independent=false) {
            // Default to ordered dispatch. Only independent siblings may
            // share a barrier interval. Diagnostic encoders are serial.
            if(ok && dispatched && !independent) {
                if(!serial && timing) ++barriers;
                if(!serial && !profile) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            if(host) ++dispatches;
            dispatched=true;
            if(!ok) return;
            if(op==StepOp::Count) { ok=false; return; }
            auto pipe=pipes[op];
            [enc setComputePipelineState:pipe];
            unsigned i=0;
            for(auto a:args) {
                if(!a.b) {
                    fprintf(stderr,"Qwen4 Metal step missing %s buffer %u\n",stepName(op),i);
                    ok=false; return;
                }
                [enc setBuffer:a.b offset:a.offset atIndex:i++];
            }
        };
        auto bytes=[&](unsigned i,const void *p,size_t n) {
            if(ok) [enc setBytes:p length:n atIndex:i];
        };
        auto send=[&](unsigned w,unsigned h=1,unsigned t=32) {
            if(ok) [enc dispatchThreadgroups:MTLSizeMake(w,h,1) threadsPerThreadgroup:MTLSizeMake(t,1,1)];
        };
        auto flat=[&](unsigned n) { send(n/128,1,128); };
        auto weight=[&](ggml_tensor *t) {
            auto &a=s.weights[t];
            if(!a.b) {
                size_t n=t->nb[1]*t->ne[1];
                a.b=qwen_scratch().view(dev,t,n,a.offset);
                if(!a.b) a.b=[dev newBufferWithBytes:t->data length:n options:MTLResourceStorageModeShared];
            }
            return a;
        };
        // A three-row chain needs no duplicate activation or fourth accumulator.
        unsigned group=rows<=4 ? rows : rows<=8 ? 8 : 13;
        auto dense=[&](ggml_tensor *t,Arg x,Arg y,bool independent=false,unsigned count=0) {
            unsigned rows=count ? count : in.rows;
            unsigned group=rows<=4 ? rows : rows<=8 ? 8 : 13;
            unsigned dims[]={unsigned(t->ne[0]),unsigned(t->ne[1]),rows,0};
            if(auto format=denseLowFormat(t)) {
                static constexpr StepOp low[][7]={
                    {StepOp::step_mm3_1,StepOp::step_mm3_2,StepOp::step_mm3_3,StepOp::step_mm3_4,StepOp::step_mm3_8,StepOp::step_mm3_16,StepOp::step_mm3_25},
                    {StepOp::step_mm4_1,StepOp::step_mm4_2,StepOp::step_mm4_3,StepOp::step_mm4_4,StepOp::step_mm4_8,StepOp::step_mm4_16,StepOp::step_mm4_25},
                    {StepOp::step_mm40_1,StepOp::step_mm40_2,StepOp::step_mm40_3,StepOp::step_mm40_4,StepOp::step_mm40_8,StepOp::step_mm40_16,StepOp::step_mm40_25},
                };
                unsigned col=rows<=4 ? rows-1 : rows<=8 ? 4 : rows<=16 ? 5 : 6;
                start(low[format==3 ? 0 : format==4 ? 1 : 2][col],{weight(t),x,y},independent);
                bytes(3,dims,16);
                send(dims[1]);
                return;
            }
            // Keep adjacent four-token tiles on the same output so they
            // can reuse packed cache lines without spilling accumulators.
            unsigned tile=t->type==GGML_TYPE_BF16 ? group : std::min(group,4u);
            if(t->type==GGML_TYPE_Q6_K && rows==6) tile=6;
            bool small=t->type==GGML_TYPE_Q8_0 && dims[1]<=512;
            if(densePanel8() && rows>4 && rows<=8 && tile!=6 &&
               (t->type==GGML_TYPE_Q6_K || t->type==GGML_TYPE_Q8_0)) {
                start(small ? StepOp::step_small_8 : t->type==GGML_TYPE_Q6_K ?
                      StepOp::step_mm6_8 : StepOp::step_mm8_8,{weight(t),x,y},independent);
                bytes(3,dims,16);
                send(1,dims[1]/(small ? 1 : 2));
                return;
            }
            const unsigned tiles=(rows+tile-1)/tile;
            bool grouped=t->type==GGML_TYPE_Q6_K && rows>=8;
            static constexpr StepOp dense4[][4]={
                {StepOp::step_small_1,StepOp::step_small_2,StepOp::step_small_3,StepOp::step_small_4},
                {StepOp::step_mm8_1,StepOp::step_mm8_2,StepOp::step_mm8_3,StepOp::step_mm8_4},
                {StepOp::step_mm5_1,StepOp::step_mm5_2,StepOp::step_mm5_3,StepOp::step_mm5_4},
                {StepOp::step_mm6_1,StepOp::step_mm6_2,StepOp::step_mm6_3,StepOp::step_mm6_4},
                {StepOp::step_mm17_1,StepOp::step_mm17_2,StepOp::step_mm17_3,StepOp::step_mm17_4},
            };
            StepOp op;
            if(grouped) op=StepOp::step_q6_wide;
            else if(tile==6) op=StepOp::step_mm6_6;
            else if(tile==8) op=StepOp::step_mm17_8;
            else if(tile==13) op=StepOp::step_mm17_13;
            else if(!small && t->type==GGML_TYPE_Q8_0 && rows>4) op=StepOp::step_q8_wide;
            else {
                unsigned family=small ? 0 : t->type==GGML_TYPE_Q8_0 ? 1 :
                    t->type==GGML_TYPE_Q5_K ? 2 : t->type==GGML_TYPE_Q6_K ? 3 : 4;
                op=dense4[family][tile-1];
            }
            start(op,{weight(t),x,y},independent);
            // Match the output channels per SIMD group in step_mm.
            unsigned channels=small ? 1 : t->type==GGML_TYPE_Q8_0 ? (tile<=4 ? 4 : 2)
                              : t->type==GGML_TYPE_Q5_K ? 8 : t->type==GGML_TYPE_Q6_K ? (tile<=2 ? 8 : tile<=4 ? 4 : tile<=8 ? 2 : 1) : 1;
            bytes(3,dims,16);
            send(grouped ? 1 : tiles,dims[1]/channels,grouped ? 32*tiles : 32);
        };
        auto history=[&](MetalStep &s,Buffer old,Buffer dst,unsigned n) {
            if(!s.live) return;
            // Private per-layer ping-pong banks. Neither the preceding HC
            // raise nor the previous layer touches this history. The next
            // projection barrier joins the copy before convolution.
            start(StepOp::step_history,{old,dst},true); bytes(2,&s.accepted,4); flat(n*8192);
        };
        bool normalized=false;
        auto mix=[&](ggml_tensor *gamma,ggml_tensor *down,ggml_tensor *raise,
                     ggml_tensor *inject,bool post) {
            if(!normalized) {
                if(post) start(StepOp::step_post_norm,{res,out,inj,weight(gamma),norm});
                else start(StepOp::hc_norm,{res,weight(gamma),norm});
                send(rows*4);
            }
            normalized=false;
            if(down->type!=GGML_TYPE_Q8_0 || raise->type!=GGML_TYPE_Q8_0 || (inject && inject->type!=GGML_TYPE_Q8_0)) {
                if(inject) {
                    start(injectKernel(inject),{weight(inject),norm,inj}); send(4,rows);
                }
                dense(down,norm,low,inject!=nullptr);
                start(StepOp::hc_silu,{low}); flat(rows*256);
                dense(raise,low,wide);
                start(StepOp::hc_mix,{norm,wide,mixed}); flat(rows*2048);
                return;
            }
            // A six-row tree fits a single projection without a padded tail.
            unsigned cols=rows==6 ? 6 : std::min(group,4u);
            static constexpr StepOp hc[]={StepOp::step_hc_1,StepOp::step_hc_2,StepOp::step_hc_3,StepOp::step_hc_4,StepOp::step_hc_6};
            stage(HyperDown);
            // For wide batches, one row per SIMD group trades repeated
            // cached weights for more groups and fewer live accumulators.
            unsigned downCols=stepTiles()==StepTiles::All && (rows==5 || rows>=9) ? 1 : cols;
            start(hc[downCols==6 ? 4 : downCols-1],{weight(down),weight(inject ? inject : down),norm,low,inj});
            bytes(5,&rows,4); send(inject ? 130 : 128,(rows+downCols-1)/downCols,64);
            static constexpr StepOp upMix[]={StepOp::step_raise_1,StepOp::step_raise_2,StepOp::step_raise_3,StepOp::step_raise_4,StepOp::step_raise_6};
            stage(HyperRaise);
            start(upMix[cols==6 ? 4 : cols-1],{weight(raise),low,norm,mixed});
            bytes(4,&rows,4); send(512,(rows+cols-1)/cols,128);
        };
        start(StepOp::hc_init,{mixed,res}); flat(rows*2048);
        // Consume a completed advance only at the next verification.
        // If it failed, inline replay still has the untouched base.
        bool advances[16]={};
        for(unsigned j=0;j<streams;++j) advances[j]=states[j]->drain() && states[j]->live;
        const bool bounded=layers[0].experts.slru_mb!=0;
        unsigned capacity=0;
        if(bounded) {
            // Sample at entry after the preceding autorelease pool drained.
            // The first 320-token suite warms all five prompt shapes.
            if(++s.samples>320) {
                s.lastBytes=dev.currentAllocatedSize;
                if(s.samples==321) s.warmBytes=s.lastBytes;
                s.peakBytes=std::max(s.peakBytes,s.lastBytes);
            }
            size_t largest=0;
            for(unsigned i=0;i<40;++i) largest=std::max(largest,size_t(layers[i].experts.slot));
            size_t budget=size_t(layers[0].experts.slru_mb)<<20;
            // Reserve both prefill and wide-union staging even if idle.
            if(!largest || budget<largest*(512+8*40)) { [enc endEncoding]; return false; }
            capacity=std::min<size_t>(256,(budget/largest-512)/40);
            if(!s.cache) s.cache.reset(new(std::nothrow) ExpertSlru[40]);
            if(!s.cache || !alloc(s.overflow,largest*64)) { [enc endEncoding]; return false; }
            s.slabBytes=s.overflow.length;
        }
        // Validate all borrowed arenas before submitting any GPU work.
        for(unsigned i=0;i<40;++i) {
            auto &l=s.layers[i];
            if(bounded && l.layer.experts.base!=layers[i].experts.base)
                s.cache[i]=ExpertSlru{};
            l.layer=layers[i];
            auto &e=l.layer.experts;
            if(bounded) {
                if(!alloc(l.arena,size_t(e.slot)*capacity/4)) { [enc endEncoding]; return false; }
                s.slabBytes+=l.arena.length;
                continue;
            }
            if(!l.arena || l.arena.contents!=e.base || l.arena.length!=size_t(e.slot)*256 ||
               (e.buffer && l.arena!=(__bridge Buffer)e.buffer)) {
                s.detach();
                l.arena=expertBuffer(dev,e);
            }
            if(!l.arena) { [enc endEncoding]; return false; }
        }
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        if(!s.warmed && layers[0].experts.residency) {
            s.warmed=(__bridge id<MTLResidencySet>)layers[0].experts.residency;
            [s.queue addResidencySet:s.warmed];
        }
#endif
        // Layer zero never binds emb. On the same tracked queue, submit
        // it before draining host I/O and dequantizing into shared memory.
        static const bool async=step_async_l0(std::getenv("OXE_METAL_PLE_ASYNC_L0"));
        unsigned split=(single || bounded) ? 40 : step_split_layer(async,in.table!=nullptr,s.warmed || s.resident);
        id<MTLCommandBuffer> prefix=nil;
        double wait=0,submit=0,commit_ms=0;
        if(bounded && !in.table && !ple.gather(ple.context,fp(emb))) {
            [enc endEncoding];
            return false;
        }
        // Each route pins its complete union before issuing disjoint fills.
        // Encode the expert kernels and next attention while the host copies.
        // Drain before submitting their first consumer, including on errors
        // so no worker can outlive the borrowed mapping or the shared arena.
        struct RouteFills {
            dispatch_group_t group;
            bool pending=false;
            void drain() {
                if(pending) dispatch_group_wait(group,DISPATCH_TIME_FOREVER);
                pending=false;
            }
            ~RouteFills() { drain(); }
        } fills{bounded ? dispatch_group_create() : nullptr};
        auto submitStep=[&]() {
            fills.drain();
            auto ready=timing ? Clock::now() : before;
            if(!prefix) {
                if(!bounded && split!=1 && !in.table && !ple.gather(ple.context,fp(emb))) return false;
                if(timing) {
                    wait=elapsed(ready);
                    submit=NSProcessInfo.processInfo.systemUptime;
                }
            }
            auto start=timing ? Clock::now() : before;
            [cmd commit];
            submitted=true;
            if(timing) commit_ms+=elapsed(start);
            return true;
        };
        for(unsigned i=0;i<40 && ok;++i) {
            if(i==split) {
                [enc endEncoding];
                if(!submitStep()) return false;
                prefix=cmd;
                dispatched=false;
                if(split==1) {
                    auto t=timing ? Clock::now() : before;
                    if(!ple.gather(ple.context,fp(emb))) {
                        [prefix waitUntilCompleted];
                        return false;
                    }
                    if(timing) wait=elapsed(t);
                }
                cmd=[s.queue commandBuffer];
                enc=encoder();
                if(!enc) { ok=false; break; }
            }
            auto &l=s.layers[i];
            auto &a=l.layer;
            auto &e=a.experts;
            if(i==1) {
                stage(Ple);

                if(in.table) {
                    start(StepOp::step_embedding,{in.table->data,emb});
                    bytes(2,in.pleRows,rows*16*sizeof(int32_t));
                    send(rows*16);
                }
                dense(ple.key,emb,wide); dense(ple.value,emb,out,true);
                start(StepOp::hc_norm,{wide,weight(ple.kn),norm}); send(rows*4);
                start(StepOp::hc_norm,{res,weight(ple.qn),proj},true); send(rows*4);
                start(StepOp::ple_mix,{norm,proj,out,wide}); send(rows*4);
                for(unsigned j=0,off=0;j<streams;off+=lengths[j++]) {
                    auto &peer=*states[j];
                    auto dst=peer.ple[peer.bank^1];
                    history(peer,peer.ple[peer.bank],dst,9);
                    Arg gated(wide,off*8192*4);
                    start(StepOp::hc_norm,{gated,weight(ple.cn),Arg(dst,9*8192*4)}); send(lengths[j]*4);
                    start(ple.conv->type==GGML_TYPE_BF16 ? StepOp::step_ple_bf16 : StepOp::step_ple,
                          {dst,weight(ple.conv),gated,Arg(res,off*8192*4),paths}); flat(lengths[j]*8192);
                }
            }
            stage(Norm);
            mix(a.norm[0],a.down[0],a.up[0],a.inject[0],false);
            auto capture=[&](Buffer src) {
                if(a.tap<0 || unsigned(a.tap)>=in.tapCount) return;
                unsigned dims[]={0,in.tapCount,unsigned(a.tap),in.tapMode};
                start(StepOp::tap_rows,{src,s.taps});
                bytes(2,dims,sizeof(dims));
                flat(rows*512);
            };
            if(in.tapMode) capture(mixed);
            auto packed=s.packedQkv;
            if(in.chats && !a.query) {
                stage(GdnQkv);
                dense(a.qkv,mixed,packed);
                stage(Z);
                dense(a.z,mixed,wide,true);
            }
            // The recurrent projection plane is idle on QSA layers. Keep IQ
            // there because attention overwrites norm one stream at a time.
            bool fused=in.chats && a.query && batchQsaEnabled();
            if(fused) {
                auto projectQsa=[&](ggml_tensor *t,Buffer dst,bool independent=true) {
                    if(rows<=4 || denseLowFormat(t)) {
                        dense(t,mixed,dst,independent);
                        return;
                    }
                    static constexpr StepOp ops[][3]={
                        {StepOp::step_qsa5_8,StepOp::step_qsa5_16,StepOp::step_qsa5_25},
                        {StepOp::step_qsa6_8,StepOp::step_qsa6_16,StepOp::step_qsa6_25},
                        {StepOp::step_qsa8_8,StepOp::step_qsa8_16,StepOp::step_qsa8_25},
                        {StepOp::step_qsa17_8,StepOp::step_qsa17_16,StepOp::step_qsa17_25},
                    };
                    unsigned family=t->type==GGML_TYPE_Q5_K ? 0 : t->type==GGML_TYPE_Q6_K ? 1 :
                                    t->type==GGML_TYPE_Q8_0 ? 2 : 3;
                    unsigned dims[]={unsigned(t->ne[0]),unsigned(t->ne[1]),rows,0};
                    start(ops[family][rows<=8 ? 0 : rows<=16 ? 1 : 2],{weight(t),mixed,dst},independent);
                    bytes(3,dims,16);
                    send(1,dims[1]);
                };
                bool search=false;
                for(unsigned j=0;j<streams;++j) search |= bases[j]+lengths[j]>=2052;
                stage(Index);
                projectQsa(a.ik,q,false);
                if(search) projectQsa(a.iq,packed);
                stage(Key);
                projectQsa(a.key,low);
                stage(Value);
                projectQsa(a.value,up);
                stage(Query);
                projectQsa(a.query,wide);
            }
            // Row-local dispatches reuse the packed linear path starting
            // at zero. Offset only the shared activation planes.
            auto mixedRows=mixed, normRows=norm, wideRows=wide;
            for(unsigned j=0,off=0;j<streams;off+=lengths[j++]) {
                auto &s=*states[j];
                auto &l=s.layers[i];
                auto &a=l.layer;
                auto &b=l.bank[s.bank^1], &old=l.bank[s.bank];
                unsigned rows=lengths[j], base=bases[j];
                bool advanced=advances[j];
                unsigned span[]={s.live ? s.accepted : 0,rows};
                unsigned gdnSpan[]={advanced ? 0 : span[0],rows};
                Arg mixed(mixedRows,off*2048*4),norm(normRows,off*4096*4),wide(wideRows,off*4096*4);
                if(!a.query) {
                    alloc(b.conv,28*8192); alloc(b.key,25*2048); alloc(b.delta,25*4096);
                    alloc(b.gate,25*64); alloc(l.state,524288);
                    if(!ok) break;
                    if(!s.live) {
                        if(profile) stamp=Clock::now();
                        import_history(b.conv,a.history,3);
                        if(profile) { history_ms+=elapsed(stamp); stamp=Clock::now(); }
                        memcpy(l.state.contents,a.state,524288*4);
                        if(profile) state_ms+=elapsed(stamp);
                    }
                    if(s.live) stage(Conv);
                    history(s,old.conv,b.conv,3);
                    stage(GdnQkv);
                    // QKV and Z read mixed and write disjoint projections.
                    if(in.chats) {
                        start(StepOp::step_history,{packed,Arg(b.conv,3*8192*4)});
                        bytes(2,&off,4); flat(rows*8192);
                    } else {
                        dense(a.qkv,mixed,Arg(b.conv,3*8192*4));
                        stage(Z);
                        dense(a.z,mixed,wide,true);
                    }
                    stage(Conv);
                    // Gates only read mixed, so they can overlap QKV and Z.
                    // History already lives in the disjoint next bank.
                    if(!fuseGdnConv()) {
                        start(StepOp::recurrent_conv,{b.conv,weight(a.conv),b.conv,q,b.key,v,paths});
                        send(64,rows);
                    }
                    start(recurrentGates(a),{weight(a.beta),weight(a.alpha),mixed,weight(a.dt),weight(a.a),b.gate},true);
                    send(32,rows);
                    auto &prior=s.live ? old : b;
                    stage(Gdn);
                    if(fuseGdnConv())
                        start(StepOp::step_gdn_conv,{b.conv,weight(a.conv),b.key,b.gate,advanced ? l.advanced : l.state,norm,b.delta,prior.key,prior.delta,prior.gate,paths});
                    else
                        start(StepOp::step_gdn,{q,b.key,v,b.gate,advanced ? l.advanced : l.state,norm,b.delta,prior.key,prior.delta,prior.gate,paths});
                    bytes(11,gdnSpan,8); send(64,32);
                    stage(Norm);
                    start(StepOp::recurrent_norm,{norm,weight(a.g_norm),wide}); send(rows*32);
                } else {
                    auto cache=[&](ggml_tensor *t,unsigned j) {
                        auto &view=l.cache[j];
                        if(!view.b) {
                            size_t size=t->nb[1]*t->ne[1];
                            if(!in.forceOwnedKv) view.b=qwen_scratch().view(dev,t,size,view.offset);
                            if(!view.b) {
                                view.b=[dev newBufferWithLength:size options:MTLResourceStorageModeShared];
                                l.owned[j]=true;
                            }
                        }
                        if(view.b && l.owned[j] && !s.live)
                            memcpy(view.b.contents,t->data,(j==2 ? base/4 : base)*t->nb[1]);
                        return view;
                    };
                    if(profile) stamp=Clock::now();
                    auto kc=cache(a.kc,0),vc=cache(a.vc,1),pk=cache(a.pk,2);
                    auto tail=alloc(b.conv,57*128/2);
                    if(!ok) break;
                    if(!s.live) {
                        auto src=static_cast<const uint16_t *>(a.tail->data);
                        for(unsigned t=0;t<32;++t)
                            memcpy(static_cast<uint16_t *>(tail.contents)+t*128,src+((base+t)%32)*128,256);
                    }
                    if(profile) cache_ms+=elapsed(stamp);
                    auto rope=[&](Arg x,ggml_tensor *gamma,Arg dst,unsigned d,unsigned heads,
                                  unsigned stride,unsigned step,unsigned pos,unsigned n,bool independent=false) {
                        unsigned shape[]={d,heads,stride,step};
                        start(StepOp::qsa_rope,{x,weight(gamma),dst,paths},independent);
                        bytes(4,shape,16); bytes(5,&pos,4); send(heads,n);
                    };
                    stage(Index);
                    // After HC raise, q, norm and out are free until attention.
                    // Keep index projections there so all five projections can
                    // read mixed together. The second group consumes disjoint
                    // outputs for KV append, index query rotation and tail copy.
                    const bool search=base+rows>=2052;
                    if(!fused) {
                        dense(a.ik,mixed,q,false,rows);
                        if(search) dense(a.iq,mixed,norm,true,rows);
                        stage(Key);
                        dense(a.key,mixed,low,true,rows);
                        stage(Value);
                        dense(a.value,mixed,up,true,rows);
                        stage(Query);
                        dense(a.query,mixed,wide,true,rows);
                    }
                    // Pool writes must stay inside this stream's KV slices.
                    const unsigned first=fused ? off : 0;
                    Arg keys(low,first*512*4),values(up,first*512*4);
                    Arg query=fused ? Arg(wideRows,first*8192*4) : wide;
                    Arg index=fused ? Arg(packed,first*512*4) : norm;
                    stage(Rope);
                    start(StepOp::step_qkv,{query,keys,values,weight(a.q_norm),weight(a.k_norm),v,kc,vc,paths});
                    bytes(9,&base,4); send(20,rows);
                    stage(Index);
                    if(search) rope(index,a.iq_norm,out,128,4,128,1,base,rows,true);
                    start(StepOp::step_tail,{s.live ? old.conv : tail,tail,Arg(q,first*128*4)},true); bytes(3,span,8);
                    flat((32+rows)*128);
                    unsigned off=base%4,pools=(off+rows)/4;
                    if(in.parents) {
                        // Each node can end a distinct pool even at equal depth.
                        alloc(l.pools,25*64);
                        start(StepOp::step_tree_pool,{tail,up,paths}); flat(rows*128);
                        rope(values,a.ik_norm,keys,128,1,128,0,base,rows);
                        start(StepOp::qsa_pool_store,{low,l.pools}); flat(rows*128);
                    } else if(pools) {
                        start(StepOp::step_pool,{tail,values}); bytes(2,&off,4); flat(pools*128);
                        rope(values,a.ik_norm,keys,128,1,128,4,base-off,pools);
                        start(StepOp::qsa_pool_store,{keys,Arg(pk.b,pk.offset+base/4*256)}); flat(pools*128);
                    }
                    if(search) {
                        // The deepest path has at most rows nodes. The score
                        // kernel checks each path separately before loading.
                        unsigned indexing[]={base,unsigned(in.parents!=nullptr)};
                        start(StepOp::step_pool_scores,{out,pk,scores,paths,in.parents ? Arg(l.pools) : pk});
                        bytes(5,indexing,8); send(((base+rows)/4+31)/32,rows,256);
                    }
                    start(StepOp::step_indices,{proj,scores,paths});
                    bytes(3,&base,4); send(rows,1,256);
                    stage(Attention);
                    if(stepAttentionTiles(stepTiles(),rows)) {
                        // The head runs after all layers. Borrow its scratch for
                        // 2 KV heads x 260 fragments x 64 floats per token.
                        start(StepOp::step_qk,{v,kc,proj,logits});
                        send(4*((std::min(base+rows,2051u)+31)/32),2*rows);
                        start(StepOp::step_pv,{logits,vc,proj,query,norm}); send(8,2*rows);
                    } else {
                        unsigned shape[]={2052,16,8,0};
                        start(StepOp::qsa,{v,kc,vc,proj,norm}); bytes(5,shape,16); send(2,rows);
                        start(StepOp::qsa_gate,{norm,query}); flat(rows*4096);
                    }
                }
            }
            stage(Output);
            dense(a.proj,norm,out);
            stage(Norm);
            mix(a.norm[1],a.down[1],a.up[1],a.inject[1],true);
            stage(Router);
            unsigned routes=rows*8, expertThreads=rows>=2 ? 128 : 32;
            const bool shortMoe=moeTilesEnabled() && rows>=2 && rows<=8;
            if(rows==4 && (routedEnabled() || shortMoe)) {
                start(StepOp::step_scores4,{mixed,weight(a.router),low}); send(256);
            } else {
                start(StepOp::expert_scores,{mixed,weight(a.router),low}); send(32,rows);
            }
            auto sharedFFN=[&]() {
                // Shared gate/up and router scores only read mixed. The
                // route selection barrier joins them before shared down
                // runs alongside expert gate/up (disjoint out and norm).
                stage(Shared);
                if(a.shared_gate->type==GGML_TYPE_Q8_0 && a.shared_up->type==GGML_TYPE_Q8_0) {
                    unsigned cols=rows==6 ? 6 : std::min(group,4u);
                    static constexpr StepOp shared[]={StepOp::step_shared_1,StepOp::step_shared_2,StepOp::step_shared_3,StepOp::step_shared_4,StepOp::step_shared_6};
                    start(shared[cols==6 ? 4 : cols-1],{weight(a.shared_gate),weight(a.shared_up),mixed,up},true);
                    bytes(4,&rows,4); send((rows+cols-1)/cols,512);
                } else {
                    // low still holds router scores. wide is free until the next HC mix.
                    dense(a.shared_gate,mixed,up,true);
                    dense(a.shared_up,mixed,wide,true);
                    start(StepOp::shared_act,{up,wide}); flat(rows*512);
                }
                start(StepOp::shared_scale,{mixed,weight(a.shared_scale),scale},true); send(rows);
            };
            if(!bounded) sharedFFN();
            stage(Router);
            const bool compact=rows<=4 || shortMoe;
            const bool interior=i>=in.edgeFirst && 39-i>=in.edgeLast;
            // Keep strict, protected copies and prompt passes on their original route.
            static const bool fixedK=[] {
                auto v=std::getenv("OXE_METAL_QWEN_FIXED_K");
                return [](const char *v) {
                if (!v) return false;
                auto space=[](char c){ return c==' ' || (c>='\t' && c<='\r'); };
                while (space(*v)) ++v;
                if ((*v!='o' && *v!='O') || (v[1]!='n' && v[1]!='N')) return false;
                v+=2;
                while (space(*v)) ++v;
                return !*v;
            }(v);
            }();
            const bool capped=fixedK && rows<=16 && in.tau>0 && (in.minK==6 || in.minK==4);
            const unsigned cap=capped && interior && i>=3 && i<38 ? in.minK : 0;
            const float prune[]={!capped && interior ? in.tau : 0.f,!capped && interior && rows>1 ? in.solo : 0.f,
                                 float(std::min(in.minK,8u)),float(cap)};
            if(compact) {
                start(StepOp::step_route,{low,picks,tiles});
                bytes(6,prune,sizeof(prune));
            } else {
                start(StepOp::step_reset,{counts},true); flat(256);
                if(prune[0]>0 || prune[1]>0 || cap) {
                    start(StepOp::step_choose_pruned,{low,picks,counts});
                    bytes(3,prune,sizeof(prune)); bytes(4,&routes,4);
                    send(1,1,rows*32);
                } else {
                    start(StepOp::expert_choose,{low,picks,counts}); send(rows);
                }
                start(StepOp::step_tiles,{picks,counts,tiles});
            }
            unsigned offsets[256];
            if(bounded) for(unsigned j=0;j<256;++j) offsets[j]=j;
            bytes(3,bounded ? offsets : e.offsets,sizeof(e.offsets));
            bytes(4,&routes,4);
            unsigned gridOffset=timing ? i*6*sizeof(unsigned) : 0;
            if(ok) [enc setBuffer:grid offset:gridOffset atIndex:5];
            send(1,1,compact ? rows*32 : 256);
            Buffer arena=l.arena;
            if(bounded && ok) {
                // Keep the exact GPU router. The tile offset initially holds
                // the expert ID. Submit independent shared work immediately.
                [enc endEncoding];
                auto route=cmd;
                fills.drain();
                [route commit];
                submitted=true;
                cmd=[s.queue commandBuffer];
                enc=encoder();
                dispatched=false;
                if(!enc) { [route waitUntilCompleted]; return false; }
                sharedFFN();
                dense(a.shared_down,up,out);
                [enc endEncoding];
                [cmd commit];
                [route waitUntilCompleted];
                unsigned n=static_cast<const unsigned *>(grid.contents)[gridOffset/4+1];
                auto tile=static_cast<unsigned *>(tiles.contents);
                bool needed[256]={};
                ok=ok && route.status==MTLCommandBufferStatusCompleted && n<=routes;
                for(unsigned j=0;ok && j<n;++j) {
                    unsigned id=tile[j*27];
                    if(id>=256) ok=false;
                    else needed[id]=true;
                }
                if(ok) {
                    unsigned map[256];
                    auto source=static_cast<const char *>(e.base);
                    if(n>capacity) {
                        arena=s.overflow;
                        s.spill+=n;
                        for(unsigned j=0;j<n;++j) map[tile[j*27]]=j;
                        for(unsigned id=0;id<256;++id) if(needed[id])
                            memcpy(static_cast<char *>(arena.contents)+size_t(map[id])*e.slot,
                                   source+e.offsets[id],e.slot);
                    } else {
                        auto dest=static_cast<char *>(arena.contents);
                        ok=s.cache[i].prepare(capacity,needed,map,[&](unsigned id,unsigned slot) {
                            size_t length=e.slot;
                            auto from=source+e.offsets[id];
                            auto to=dest+size_t(slot)*length;
                            fills.pending=true;
                            dispatch_group_async(fills.group,
                                dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^{
                                    memcpy(to,from,length);
                                });
                        });
                    }
                    if(ok) {
                        for(unsigned id=0;id<256;++id) offsets[id]=needed[id] ? map[id]*e.slot : 0;
                        for(unsigned j=0;j<n;++j) tile[j*27]=offsets[tile[j*27]];
                    }
                }
                [cmd waitUntilCompleted];
                if(!ok || cmd.status!=MTLCommandBufferStatusCompleted) return false;
                cmd=[s.queue commandBuffer];
                enc=encoder();
                dispatched=false;
                if(!enc) return false;
            }
            stage(GateUp);
            auto gateName=e.gate_format==2 ? StepOp::step_expert2 :
                e.gate_format==3 ? StepOp::step_expert3 :
                e.gate_format==4 ? StepOp::step_expert4 :
                e.gate_format==5 ? StepOp::step_gate5 :
                e.gate_format==23 ? StepOp::step_expert23 :
                e.gate_format==42 ? StepOp::step_expert42 : StepOp::Count;
            const bool shortGate=shortMoe && (e.gate_format==4 || e.gate_format==23);
            const bool quad=shortGate && rows==2;
            if(quad) gateName=e.gate_format==4 ? StepOp::step_quad4 : StepOp::step_quad23;
            else if(shortGate && rows<=4) gateName=e.gate_format==4 ? StepOp::step_short4 : StepOp::step_short23;
            start(gateName,{arena,mixed,norm,tiles});
            bytes(4,&e.gate,4);
            if(ok) [enc dispatchThreadgroupsWithIndirectBuffer:grid indirectBufferOffset:gridOffset
                       threadsPerThreadgroup:MTLSizeMake(quad ? 64 : expertThreads,1,1)];
            stage(SharedDown);
            if(!bounded) dense(a.shared_down,up,out,true);
            bool fusedDown=rows==1 && e.down_format==5;
            if(!fusedDown) {
                stage(Down);
                auto downName=e.down_format==2 ? StepOp::step_down2 :
                    e.down_format==3 ? StepOp::step_down3 :
                    e.down_format==4 ? StepOp::step_down4 :
                    e.down_format==5 ? (rows<=6 || shortMoe ? StepOp::step_down_small : StepOp::step_expert5) :
                    e.down_format==42 ? StepOp::step_down42 : StepOp::Count;
                start(downName,{arena,norm,proj,tiles});
                bytes(4,&e.gate,4);
                if(ok) [enc dispatchThreadgroupsWithIndirectBuffer:grid indirectBufferOffset:gridOffset+12
                           threadsPerThreadgroup:MTLSizeMake(downName==StepOp::step_down_small ? 64 : expertThreads,1,1)];
            }
            if(fusedDown) {
                stage(Down);
                start(StepOp::step_down_one,{arena,norm,picks});
                bytes(3,bounded ? offsets : e.offsets,sizeof(e.offsets)); bytes(4,&e.gate,4);
                if(ok) {
                    [enc setBuffer:out offset:0 atIndex:5];
                    [enc setBuffer:scale offset:0 atIndex:6];
                    [enc setBuffer:inj offset:0 atIndex:7];
                    [enc setBuffer:res offset:0 atIndex:8];
                }
                send(512,1,256);
            } else {
                stage(Post);
                // Layer one applies PLE to the residual before normalization.
                if(fuse && i!=0) {
                    auto gamma=i==39 ? in.norm : s.layers[i+1].layer.norm[0];
                    start(StepOp::step_expert_norm,{res,proj,picks,out,scale,inj,weight(gamma),norm});
                    send(rows,1,128);
                    normalized=true;
                } else {
                    start(StepOp::expert_post,{res,proj,picks,out,scale,inj}); flat(rows*512);
                }
            }
            if(!in.tapMode) capture(res);
        }
        stage(Norm);
        mix(in.norm,in.down,in.up,nullptr,false);
        // Offset only the row-dependent buffers. Keep the original token
        // horizon for the watched logit across the wave boundary.
        auto head=[&](unsigned first,unsigned n) {
            stage(Head);
            Arg output(logits,first*248320*4);
            dense(in.head,Arg(mixed,first*2048*4),output,false,n);
            stage(Argmax);
            unsigned dims[]={248320,in.relaxed ? 0u : rows-first};
            start(StepOp::step_max_stripe,{output,scores}); bytes(2,dims,4); send(256,n);
            start(StepOp::step_argmax,{output,Arg(ids,first*4),Arg(tokens,first*4),Arg(watch,first*4)});
            bytes(4,dims,8);
            if(ok) [enc setBuffer:scores offset:0 atIndex:5];
            send(n,1,256);
        };
        if(in.chats && !in.chats->winners) {
            stage(Head);
            dense(in.head,mixed,logits);
        } else if(!in.certHead) head(0,in.earlyHead ? 2 : rows);
        if(in.sampleK) {
            // Reuse the projection scratch for final (logit, ID) pairs.
            start(StepOp::step_topk_stripe,{logits,lists});
            bytes(2,&in.sampleK,4); send(256,rows);
            start(StepOp::step_topk_merge,{lists,proj});
            bytes(2,&in.sampleK,4); send(rows);
        }
        unsigned dims[]={248320,rows};
        if(in.relaxed) {
            start(StepOp::head_second,{logits,ids,low});
            bytes(3,dims,4); send(rows,1,256);
        }
        if(screening) {
            auto sparse=in.auditHead ? s.sparse : logits;
            auto winners=in.auditHead ? counts : ids;
            auto watched=in.auditHead ? inj : watch;
            stage(Screen);
            unsigned fmt=in.head->type==GGML_TYPE_Q6_K ? 1 : in.head->type==GGML_TYPE_Q5_K ? 0 : 2;
            static constexpr StepOp headNorm[]={StepOp::head_norm5,StepOp::head_norm6,StepOp::head_norm8};
            static constexpr StepOp bound[]={StepOp::head_bound5,StepOp::head_bound6,StepOp::head_bound8};
            static constexpr StepOp refine[]={StepOp::head_refine5,StepOp::head_refine6,StepOp::head_refine8};
            auto w=weight(in.head);
            if(s.normHead!=in.head) {
                start(headNorm[fmt],{w,s.headNorm});
                send(dims[0]);
            }
            start(StepOp::head_input,{mixed,low}); send(rows);
            start(bound[fmt],{w,mixed,s.headNorm,s.bounds,low});
            bytes(5,dims,4); send(dims[0],rows);
            start(StepOp::head_cut,{s.bounds,scale}); bytes(2,dims,8); send(rows,1,256);
            start(refine[fmt],{w,mixed,s.bounds,scale,sparse,tokens});
            bytes(6,dims,8); send(dims[0],rows);
            start(StepOp::step_max_stripe,{sparse,scores}); bytes(2,dims,4); send(256,rows);
            start(StepOp::step_argmax,{sparse,winners,tokens,watched}); bytes(4,dims,8);
            if(ok) [enc setBuffer:scores offset:0 atIndex:5];
            send(rows,1,256);
            if(rows>1) {
                start(StepOp::head_second,{sparse,winners,low});
                bytes(3,dims,4); send(rows,1,256);
            }
        }
        [enc endEncoding];
        if(!ok) {
            // No fallback may reuse scratch or release the pool mid-flight.
            [prefix waitUntilCompleted];
            return false;
        }
        static const bool requireKv=[] {
            auto v=std::getenv("OXE_METAL_RESIDENT_KV");
            return v && !strcmp(v,"on");
        }();
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        if(@available(macOS 15.0,*)) if(!s.triedResidency) {
            WeightSet weights(dev);
            s.triedResidency=NSProcessInfo.processInfo.physicalMemory < (36ull<<30)
                || ![dev respondsToSelector:@selector(newResidencySetWithDescriptor:error:)];
            if(weights.set) {
                bool fits=true;
                if(!s.warmed) for(auto &l:s.layers) fits=fits && weights.add(l.arena);
                for(auto &entry:s.weights) fits=fits && weights.add(entry.second.b);
                if(requireKv) for(auto &layer:s.layers) for(auto &view:layer.cache)
                    if(view.b) fits=fits && weights.add(view.b);
                if(fits && s.budget.claim(weights.capacity-weights.remaining,weights.capacity)) {
                    [weights.set commit];
                    [s.queue addResidencySet:weights.set];
                    s.resident=weights.set;
                    s.triedResidency=true;
                } else {
                    // Residency is a hint. Keep the tracked Metal command
                    // and its resources intact even on a full device.
                    s.triedResidency=!fits; // A competing claim can clear on the next step.
                }
            }
        }
#endif
        if(requireKv && !s.resident) {
            auto forbid=std::getenv("OXE_FORBID_FALLBACK");
            std::string_view fallback(forbid ? forbid : "");
            constexpr std::string_view whitespace = " \t\n\r\f\v";
            const auto first = fallback.find_first_not_of(whitespace);
            const auto last = fallback.find_last_not_of(whitespace);
            if(first != std::string_view::npos && fallback.substr(first, last-first+1) == "1") {
                [prefix waitUntilCompleted];
                return false;
            }
            static std::once_flag reported;
            std::call_once(reported,[] {
                fprintf(stderr,"Qwen4 KV residency unavailable, retaining Metal dispatch\n");
            });
        }
        if(!submitStep()) return false;
        double encoded=timing ? elapsed(before)-commit_ms : 0;
        auto submittedAt=host ? Clock::now() : before;
        if(oxe_qwen4_after_commit) oxe_qwen4_after_commit();
        [cmd waitUntilCompleted];
        double wake=profile ? NSProcessInfo.processInfo.systemUptime : 0;
        if(prefix && prefix.status!=MTLCommandBufferStatusCompleted) {
            [prefix waitUntilCompleted];
            if(prefix.status!=MTLCommandBufferStatusCompleted) cmd=prefix;
        }
        if(cmd.status!=MTLCommandBufferStatusCompleted) {
            fprintf(stderr,"Qwen4 Metal step failed: %s\n",cmd.error.localizedDescription.UTF8String);
            for(unsigned i=0;i<streams;++i) states[i]->live=false;
            return false;
        }
        if(host) {
            double gpu=(cmd.GPUEndTime-(prefix ? prefix.GPUStartTime : cmd.GPUStartTime))*1000;
            double sync=elapsed(submittedAt),wall=elapsed(before);
            // Effective weight footprint, excluding KV and activation traffic.
            uint64_t bytes=0;
            for(auto &entry:s.weights) bytes+=entry.first->nb[1]*entry.first->ne[1];
            auto grids=static_cast<const unsigned *>(grid.contents);
            for(unsigned i=0;i<40;++i) bytes+=uint64_t(grids[6*i+1])*layers[i].experts.slot;
            fprintf(stderr,"metal_step_time rows=%u live=%u buffers=%u barriers=%u dispatches=%u serial=%u encode=%.6f ple=%.6f commit=%.6f gpu=%.6f sync=%.6f wall=%.6f weight_gbs=%.3f\n",
                    rows,unsigned(s.live),prefix ? 2u : 1u,barriers,dispatches,unsigned(serial),encoded-wait,wait,
                    commit_ms,gpu,sync,wall,gpu>0 ? bytes/(gpu*1.e6) : 0);
        }
        if(profile) {
            // Count explicit barriers in the selected production schedule.
            // Counter collection itself always uses serial passes.
            fprintf(stderr,"metal_step_schedule rows=%u barriers=%u isolated=%u\n",rows,barriers,unsigned(in.isolate));
            double first=prefix ? prefix.GPUStartTime : cmd.GPUStartTime;
            double wall=elapsed(before),gpu=(cmd.GPUEndTime-first)*1000;
            // Buffer timestamps can overlap even on the same queue.
            double gap=prefix ? (cmd.GPUStartTime-prefix.GPUEndTime)*1000 : 0;
            unsigned experts=0;
            auto grids=static_cast<const unsigned *>(grid.contents);
            for(unsigned i=0;i<40;++i) experts+=grids[6*i+1];
            fprintf(stderr,"metal_step_host_ms rows=%u live=%u experts=%u history=%.6f state=%.6f cache=%.6f ple_wait=%.6f encode_other=%.6f buffer_gap=%.6f commit=%.6f submit_to_gpu=%.6f wake=%.6f\n",
                    rows,unsigned(s.live),experts,history_ms,state_ms,cache_ms,wait,encoded-history_ms-state_ms-cache_ms-wait,gap,
                    commit_ms,(first-submit)*1000,(wake-cmd.GPUEndTime)*1000);
            if(!probe.report(rows,wall,gpu,in.gather_ms))
                fprintf(stderr,"Metal step invalid timestamp samples\n");
        }
        static const bool planes=[] {
            auto v=std::getenv("OXE_METAL_Q6_PLANES_AUDIT");
            return v && !strcmp(v,"1");
        }();
        // Run once under the chain lock. Never substitute pruned logits
        // for the complete row used by sampling, recovery or replay.
        static bool audited=false;
        if(planes && !audited && !in.chats && !in.certHead && in.head->type==GGML_TYPE_Q6_K &&
           dev.recommendedMaxWorkingSetSize>dev.currentAllocatedSize+(768ull<<20)) {
            if(s.hot.empty()) {
                auto scores=fp(logits);
                std::vector<unsigned> order(248320);
                for(unsigned i=0;i<order.size();++i) {
                    if(!std::isfinite(scores[i])) return false;
                    order[i]=i;
                }
                std::partial_sort(order.begin(),order.begin()+1024,order.end(),
                                  [&](unsigned a,unsigned b) { return scores[a]>scores[b]; });
                s.hot.assign(order.begin(),order.begin()+1024);
            } else {
                auto w=weight(in.head);
                if(!audit_planes(dev,chain.lib,s.queue,w.b,w.offset,mixed,
                                 rows>1 ? in.tokens[1] : in.tokens[0],fp(logits),s.hot.data())) return false;
                audited=true;
            }
        }
        if(screening) {
            s.normHead=in.head;
            if(in.certHead) {
                s.replayInput=mixed;
                s.replayWeight=weight(in.head);
                s.replayRows=rows;
            }
            if(profile) {
                auto a=fp(in.auditHead ? s.sparse : logits);
                auto n=rows*248320;
                fprintf(stderr,"metal_survivors rows=%u kept=%zu total=%u\n",rows,
                        size_t(std::count_if(a,a+n,[](float v){return v!=-INFINITY;})),n);
            }
        }
        if(in.auditHead) {
            for(unsigned t=0;t<rows;++t) {
                auto id=static_cast<unsigned *>(ids.contents)[t];
                float second=-INFINITY;
                if(rows>1) for(unsigned j=0;j<248320;++j)
                    if(j!=id) second=std::max(second,fp(logits)[t*248320+j]);
                if((rows>1 && second!=fp(low)[t]) || memcmp(fp(watch)+t,fp(inj)+t,4) ||
                   id>=248320 || id!=static_cast<unsigned *>(counts.contents)[t] ||
                   memcmp(fp(logits)+t*248320+id,fp(s.sparse)+t*248320+id,4)) {
                    fprintf(stderr,"Metal head mismatch rows=%u row=%u\n",rows,t);
                    return false;
                }
            }
            fprintf(stderr,"Metal head exact rows=%u\n",rows);
        }
        uint32_t evaluated=(1u<<rows)-1;
        if(in.earlyHead) {
            auto winners=static_cast<const int32_t *>(ids.contents);
            auto tail=step_tail(rows,in.parents,in.tokens,winners);
            evaluated=3u|tail;
            if(tail) {
                cmd=[s.queue commandBuffer];
                enc=encoder();
                if(!enc) return false;
                // Preserve original row indices even for interleaved siblings.
                for(unsigned i=2;i<rows;) {
                    if(!(tail & (1u<<i))) { ++i; continue; }
                    unsigned first=i++;
                    while(i<rows && (tail & (1u<<i))) ++i;
                    head(first,i-first);
                }
                [enc endEncoding];
                if(!ok) return false;
                [cmd commit];
                [cmd waitUntilCompleted];
                if(cmd.status!=MTLCommandBufferStatusCompleted) {
                    for(unsigned j=0;j<streams;++j) states[j]->live=false;
                    return false;
                }
            }
        }
        for(unsigned j=0;j<streams;++j) {
            auto &peer=*states[j];
            if(advances[j]) for(auto &l:peer.layers) if(!l.layer.query) std::swap(l.state,l.advanced);
            peer.bank^=1; peer.pos=bases[j]; peer.live=false;
        }
        // Only speculative calls can overlap the next CPU draft. One
        // extra 2 MiB state per recurrent layer, allocated once.
        if(!in.chats && !s.triedAdvance && in.rows>1) {
            s.triedAdvance=true;
            bool ready=true;
            for(auto &l:s.layers) if(!l.layer.query) {
                l.advanced=[dev newBufferWithLength:l.state.length options:MTLResourceStorageModeShared];
                if(!l.advanced) { ready=false; break; }
            }
            if(ready) s.advance=pipes[StepOp::step_advance];
            if(!s.advance) for(auto &l:s.layers) l.advanced=nil;
        }
        if(in.tapCount) memcpy(in.taps,fp(s.taps),size_t(rows)*in.tapCount*2048*sizeof(float));
        result={fp(logits),fp(res),fp(watch),static_cast<const int32_t *>(ids.contents),evaluated,static_cast<const uint32_t *>(proj.contents),in.relaxed || (in.certHead && rows>1) ? fp(low) : nullptr};
        return true;
    }
}
