// Diagnostic only. Split before binding the next pipeline so no bindings
// cross command buffers. Accumulate GPU time without CPU submission gaps.
struct StageTimer {
    bool enabled, ok = true, started = false;
    unsigned last = 0;
    static constexpr unsigned capacity = 64;
    double ms[capacity] = {};
    unsigned calls[capacity] = {};

    StageTimer() {
        const char *flag = getenv(PROFILE_ENV);
        enabled = flag && !strcmp(flag, "1");
    }

    void record(id<MTLCommandBuffer> cmd) {
        ms[last] += (cmd.GPUEndTime - cmd.GPUStartTime) * 1000;
        ++calls[last];
    }

    void begin(unsigned op, id<MTLCommandQueue> queue,
               id<MTLCommandBuffer> __strong &cmd, id<MTLComputeCommandEncoder> __strong &enc) {
        if (!enabled || !ok) return;
        if (started) {
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            record(cmd);
            ok = cmd.status == MTLCommandBufferStatusCompleted;
            cmd = ok ? [queue commandBuffer] : nil;
            enc = [cmd computeCommandEncoder];
            ok = ok && enc != nil;
        }
        started = true;
        last = op;
    }

    void report(id<MTLCommandBuffer> cmd, NSArray *names, unsigned rows) {
        if (!enabled) return;
        record(cmd);
        for (unsigned i = 0; i < names.count; ++i)
            if (calls[i])
                fprintf(stderr, "Metal profile rows=%u stage=%s calls=%u gpu_ms=%.3f\n",
                        rows, [names[i] UTF8String], calls[i], ms[i]);
    }
};

// MiniCPM5 diagnostic mode. Stage timestamps use one command buffer.
// GPU events serialize diagnostic passes so sibling work cannot overlap.
struct MiniProfile {
    enum Stage { Other, QkvGate, Attention, Output, Dense, Shared, Routed, Head, DraftProjection, DraftShortlist, Count };
    static constexpr unsigned capacity=256;
    id<MTLCounterSampleBuffer> samples=nil;
    id<MTLEvent> fence=nil;
    Stage stages[capacity];
    unsigned count=0;
    bool wall=false;

    void prepare(id<MTLDevice> device) {
        const char *mode=getenv(PROFILE_ENV);
        wall=mode && (!strcmp(mode,"wall") || !strcmp(mode,"decode"));
        count=0;
        if (!wall || strcmp(mode,"decode") || samples ||
            ![device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) return;
        for (id<MTLCounterSet> set in device.counterSets) {
            if (![set.name isEqualToString:MTLCommonCounterSetTimestamp]) continue;
            auto desc=[MTLCounterSampleBufferDescriptor new];
            desc.counterSet=set;
            desc.storageMode=MTLStorageModeShared;
            desc.sampleCount=2*capacity;
            samples=[device newCounterSampleBufferWithDescriptor:desc error:nil];
            break;
        }
    }
    bool begin(id<MTLCommandBuffer> cmd,id<MTLComputeCommandEncoder> __strong &enc,Stage stage) {
        if (!samples || !wall) return true;
        if (count>=capacity) {
            if (enc) {
                [enc endEncoding];
                enc=nil;
            }
            return false;
        }
        if (count) {
            [enc endEncoding];
            enc=nil;
            [cmd encodeSignalEvent:fence value:count];
            [cmd encodeWaitForEvent:fence value:count];
        } else {
            fence=[cmd.device newEvent];
            if (!fence) {
                if (enc) {
                    [enc endEncoding];
                    enc=nil;
                }
                return false;
            }
        }
        auto desc=[MTLComputePassDescriptor computePassDescriptor];
        auto attachment=desc.sampleBufferAttachments[0];
        attachment.sampleBuffer=samples;
        attachment.startOfEncoderSampleIndex=2*count;
        attachment.endOfEncoderSampleIndex=2*count+1;
        stages[count++]=stage;
        enc=[cmd computeCommandEncoderWithDescriptor:desc];
        return enc!=nil;
    }
    void report(id<MTLCommandBuffer> cmd,unsigned pos,double encode,double commit,double wait) {
        if (!wall) return;
        double ms[Count]={};
        if (count) {
            auto data=[samples resolveCounterRange:NSMakeRange(0,2*count)];
            if (data.length!=2*count*sizeof(MTLCounterResultTimestamp)) return;
            auto p=static_cast<const MTLCounterResultTimestamp *>(data.bytes);
            for (unsigned i=0;i<count;++i) {
                auto lo=p[2*i].timestamp,hi=p[2*i+1].timestamp;
                if (!lo || hi==MTLCounterErrorValue || hi<lo) return;
                ms[stages[i]]+=double(hi-lo)*1e-6;
            }
        }
        if (ms[DraftProjection]) {
            fprintf(stderr,"draft_ms pos=%u projections=%.5f shortlist=%.5f\n",
                    pos,ms[DraftProjection],ms[DraftShortlist]);
            return;
        }
        fprintf(stderr,"mini_ms pos=%u passes=%u encode=%.5f commit=%.5f wait=%.5f gpu=%.5f other=%.5f qkv_gate=%.5f attn=%.5f out=%.5f dense=%.5f shared=%.5f routed=%.5f head=%.5f\n",
                pos,count,encode,commit,wait,(cmd.GPUEndTime-cmd.GPUStartTime)*1000,
                ms[Other],ms[QkvGate],ms[Attention],ms[Output],ms[Dense],ms[Shared],ms[Routed],ms[Head]);
    }
};
