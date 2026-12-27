// Model-free, run twice with the same temporary XDG_CACHE_HOME. See
// V0110-W1-METAL-PSO-BITONIC-1 for the build command and negative cases.
#include "../csrc/chain.mm"
#include <cassert>
#include <chrono>

// Reopen the serialized file independently. The production fallback can
// produce correct output even if every single archive entry is missing.
static unsigned checkArchive(Chain &chain,bool step) {
    auto desc=[MTLBinaryArchiveDescriptor new];
    desc.url=chain.cache.url;
    assert(desc.url);
    auto archive=[chain.dev newBinaryArchiveWithDescriptor:desc error:nil];
    assert(archive);
    unsigned count=0;
    auto check=[&](NSString *name) {
        auto pipeline=[MTLComputePipelineDescriptor new];
        pipeline.computeFunction=[chain.lib newFunctionWithName:name];
        assert(pipeline.computeFunction);
        pipeline.binaryArchives=@[archive];
        auto state=[chain.dev newComputePipelineStateWithDescriptor:pipeline
            options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:nil];
        assert(state);
        ++count;
    };
    if(step) {
        for(size_t i=0;i<std::size(stepNames);++i)
            if(stepPipelines().slots[i]) check([NSString stringWithUTF8String:stepNames[i]]);
    } else {
        for(NSString *name in chain.lib.functionNames) check(name);
    }
    assert(count);
    return count;
}

int main(int argc,char **argv) {
    @autoreleasepool {
        if(argc==2 && !strcmp(argv[1],"--partial")) {
            // Seed each empty cache with one valid entry. The next normal
            // run must repair both files and retain their existing entries.
            for(auto chain:{&native_chain(),&step_chain()}) {
                assert(chain->cache.writing);
                assert(chain->pipeline("qsa"));
                chain->cache.finish();
                assert([NSFileManager.defaultManager fileExistsAtPath:chain->cache.url.path]);
            }
            return 0;
        }
        using Clock=std::chrono::steady_clock;
        auto start=Clock::now();
        bool prefill=fg_metal_chain_prepare();
        auto middle=Clock::now();
        bool decode=fg_metal_step_supported();
        auto end=Clock::now();
        assert(prefill && decode);
        printf("chain %.3f ms step %.3f ms total %.3f ms\n",
               std::chrono::duration<double,std::milli>(middle-start).count(),
               std::chrono::duration<double,std::milli>(end-middle).count(),
               std::chrono::duration<double,std::milli>(end-start).count());
        if(argc==2 && !strcmp(argv[1],"--no-cache")) {
            assert(!native_chain().cache.url && !step_chain().cache.url);
            return 0;
        }
        assert(![native_chain().cache.url isEqual:step_chain().cache.url]);
        printf("archive hits: chain %u step %u\n",
               checkArchive(native_chain(),false),checkArchive(step_chain(),true));
    }
}
