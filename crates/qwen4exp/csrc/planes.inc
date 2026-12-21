// Diagnostic only. Allocate the split head once per audit, with a 64 MiB
// survivor workspace reused by serial chunks even if every bound ties.
static bool audit_planes(id<MTLDevice> dev,id<MTLLibrary> lib,id<MTLCommandQueue> queue,
                         id<MTLBuffer> w,size_t weightOffset,id<MTLBuffer> x,
                         unsigned draft,const float *expected,const unsigned *prior=nullptr) {
    using Buffer=id<MTLBuffer>;
    constexpr unsigned n=248320,k=2048,chunk=16384,seeds=1025;
    auto buffer=[&](size_t bytes) {
        auto b=[dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        return b;
    };
    auto high=buffer(n*1024), meta=buffer(n*144), low=buffer(n*512);
    auto ref=buffer(n*4),scores=buffer(n*4),hot=buffer(seeds*4),cold=buffer(n*4);
    auto cut=buffer(4),ids=buffer(chunk*4),base=buffer(chunk*256*16);
    auto grid=buffer(12*((n+chunk-1)/chunk));
    if(!high || !meta || !low || !ref || !scores || !hot || !cold || !cut || !ids || !base || !grid)
        return false;
    // Prior top logits supply the hot set. Use a permutation to avoid
    // evaluating a draft twice if it already belongs to the hot set.
    auto first=static_cast<unsigned *>(hot.contents);
    auto rest=static_cast<unsigned *>(cold.contents);
    if(prior) {
        memcpy(first,prior,1024*4);
        std::sort(first,first+1024);
        unsigned j=0;
        for(unsigned i=0;i<n;++i) {
            if(j<1024 && i==first[j]) ++j;
            else rest[i-j]=i;
        }
        if(j!=1024) return false;
    } else {
        for(unsigned i=0;i<1024;++i) first[i]=i;
        for(unsigned i=0;i<n-1024;++i) rest[i]=1024+i;
    }
    auto last=rest+n-1025;
    auto match=std::find(rest,last+1,draft);
    if(match<=last) std::swap(*match,*last);
    first[1024]=*last;
    auto pipeline=[&](NSString *name) {
        auto p=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:nil];
        if(!p || p.threadExecutionWidth!=32) return id<MTLComputePipelineState>(nil);
        return p;
    };
    auto pack=pipeline(@"planes_pack"),seed=pipeline(@"planes_seed"),bound=pipeline(@"planes_bound");
    auto threshold=pipeline(@"planes_cut"),refine=pipeline(@"planes_low"),dense=pipeline(@"step_mm6_1");
    if(!pack || !seed || !bound || !threshold || !refine || !dense) return false;
    auto run=[&](int mode) {
        @autoreleasepool {
            auto cmd=[queue commandBuffer];
            auto enc=[cmd computeCommandEncoder];
            if(!enc) return -1.;
            auto bind=[&](id<MTLComputePipelineState> p,std::initializer_list<Buffer> buffers) {
                [enc setComputePipelineState:p];
                unsigned i=0;
                for(auto b:buffers) [enc setBuffer:b offset:0 atIndex:i++];
            };
            auto send=[&](unsigned groups,unsigned height=1) {
                [enc dispatchThreadgroups:MTLSizeMake(groups,height,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            };
            if(mode==0) {
                bind(pack,{w,high,meta,low});
                [enc setBuffer:w offset:weightOffset atIndex:0];
                send(n);
            } else if(mode==1) {
                bind(dense,{w,x,ref});
                [enc setBuffer:w offset:weightOffset atIndex:0];
                unsigned dims[]={k,n,1,0};
                [enc setBytes:dims length:16 atIndex:3];
                send(1,n/8);
            } else {
                bind(seed,{high,meta,low,x,scores,hot});
                send(seeds);
                bind(threshold,{scores,hot,cut});
                send(1);
                for(unsigned first=0;first<n-seeds;first+=chunk) {
                    unsigned offset=12*(first/chunk);
                    auto args=static_cast<unsigned *>(grid.contents)+offset/4;
                    args[0]=0; args[1]=args[2]=1;
                    bind(bound,{high,meta,x,cut,grid,ids,base,scores,cold});
                    [enc setBuffer:grid offset:offset atIndex:4];
                    [enc setBuffer:cold offset:first*4 atIndex:8];
                    send(std::min(chunk,n-seeds-first));
                    bind(refine,{low,x,ids,base,scores});
                    [enc dispatchThreadgroupsWithIndirectBuffer:grid indirectBufferOffset:offset
                          threadsPerThreadgroup:MTLSizeMake(32,1,1)];
                }
            }
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if(cmd.status!=MTLCommandBufferStatusCompleted) return -1.;
            return (cmd.GPUEndTime-cmd.GPUStartTime)*1000;
        }
    };
    if(run(0)<0 || run(1)<0 || run(2)<0) return false;
    auto a=static_cast<float *>(scores.contents),r=static_cast<float *>(ref.contents);
    if(expected && memcmp(expected,r,n*4)) return false;
    unsigned pruned=0;
    for(unsigned i=0;i<n;++i) {
        if(a[i]==-INFINITY) {
            if(!(r[i]<*static_cast<float *>(cut.contents))) return false;
            ++pruned;
        } else if(memcmp(a+i,r+i,4)) return false;
    }
    if(std::max_element(a,a+n)-a!=std::max_element(r,r+n)-r) return false;
    double times[2][7];
    for(unsigned j=0;j<7;++j) for(unsigned m=0;m<2;++m) if((times[m][j]=run(m+1))<0) return false;
    for(auto &t:times) std::sort(t,t+7);
    fprintf(stderr,"Q6_K pruned=%u/%u dense=%.4f ms planes=%.4f ms exact\n",
            pruned,n,times[0][3],times[1][3]);
    return true;
}
