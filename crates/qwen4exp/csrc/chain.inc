// The host gathers the two embedding inputs. The GPU publishes one
// residual for the final CPU head, plus live decoder state and taps.
#include "chain.h"
// Mirror graph.rs packing. Q3_K, Q4_0 and four-output Q4_K injections
// retain raw GGUF rows. Never bind expert Q3_K x8 to a dense shader.
static bool chain_tensor(ggml_tensor *t,ggml_type type,int k,int n=1) {
    bool raw=type==GGML_TYPE_Q3_K || type==GGML_TYPE_Q4_0 || (type==GGML_TYPE_Q4_K && n==4);
    return t && t->data && t->type==type && t->ne[0]==k && t->ne[1]==n &&
           t->ne[2]==1 && t->ne[3]==1 && ggml_is_contiguous(t) &&
           (type==GGML_TYPE_F32 || type==GGML_TYPE_F16 || type==GGML_TYPE_BF16 || (raw ? !fg_is_repacked(t) : fg_is_repacked(t)));
}

static bool low_projection(ggml_tensor *t,int k,int n) {
    return metal_low_dense_enabled() &&
           (chain_tensor(t,GGML_TYPE_Q3_K,k,n) || chain_tensor(t,GGML_TYPE_Q4_K,k,n) ||
            chain_tensor(t,GGML_TYPE_Q4_0,k,n));
}

static bool byte_or_low(ggml_tensor *t,int k,int n) {
    return chain_tensor(t,GGML_TYPE_Q8_0,k,n) || low_projection(t,k,n);
}

static bool mix_projection(ggml_tensor *t,int k,int n) {
    return byte_or_low(t,k,n) || chain_tensor(t,GGML_TYPE_BF16,k,n);
}

// Preserve the original matched HC layouts outside the preview.
static bool mix_partner(ggml_tensor *t,ggml_tensor *down,int k,int n) {
    return (t && (t->type==down->type || metal_low_dense_enabled())) && mix_projection(t,k,n);
}

static bool chain_projection(ggml_tensor *t,int k,int n) {
    return mix_projection(t,k,n) ||
           chain_tensor(t,GGML_TYPE_Q5_K,k,n) || chain_tensor(t,GGML_TYPE_Q6_K,k,n);
}

static bool ple_layout(fg_ctx *c) {
    auto &a=c->m->layers[1];
    return chain_projection(a.ple_key,2048,8192) && chain_projection(a.ple_value,2048,2048) &&
           chain_tensor(a.ple_norm_key,GGML_TYPE_F32,2048,4) && chain_tensor(a.ple_norm_query,GGML_TYPE_F32,2048,4) &&
           chain_tensor(a.ple_norm_conv,GGML_TYPE_F32,2048,4) &&
           (chain_tensor(a.ple_conv1d,GGML_TYPE_F16,4,8192) || chain_tensor(a.ple_conv1d,GGML_TYPE_BF16,4,8192)) &&
           chain_tensor(c->p_l,GGML_TYPE_F32,73728);
}

static bool chain_layer(fg_ctx *c,int il,RecurrentLayer &r) {
    auto &a=c->m->layers[il];
    if(!chain_tensor(a.hc_attn_norm,GGML_TYPE_F32,2048,4) || !chain_tensor(a.hc_ffn_norm,GGML_TYPE_F32,2048,4) ||
       !byte_or_low(a.hc_attn_down,8192,256) || !mix_projection(a.hc_ffn_down,8192,256) ||
       !byte_or_low(a.hc_attn_up,256,8192) || !mix_partner(a.hc_ffn_up,a.hc_ffn_down,256,8192) ||
       !byte_or_low(a.hc_attn_inject,8192,4) || !mix_partner(a.hc_ffn_inject,a.hc_ffn_down,8192,4) ||
       !chain_tensor(a.ffn_gate_inp,GGML_TYPE_F32,2048,256) ||
       !chain_tensor(a.ffn_gate_inp_shexp,GGML_TYPE_F32,2048) || !byte_or_low(a.ffn_gate_shexp,2048,512) ||
       !byte_or_low(a.ffn_up_shexp,2048,512) || !byte_or_low(a.ffn_down_shexp,512,2048) ||
       !chain_projection(is_recr(il) ? a.ssm_out : a.wo,4096,2048)) return false;
    auto index_projection=[](ggml_tensor *t,int n) {
        return chain_tensor(t,GGML_TYPE_BF16,2048,n) || low_projection(t,2048,n);
    };
    if (is_recr(il)) {
        if (!chain_projection(a.wqkv,2048,8192) || !chain_projection(a.wqkv_gate,2048,4096) ||
       !chain_tensor(a.ssm_conv1d,GGML_TYPE_F32,4,8192) || !chain_tensor(a.ssm_dt,GGML_TYPE_F32,32) ||
       !chain_tensor(a.ssm_a,GGML_TYPE_F32,32) || !(mix_projection(a.ssm_beta,2048,32) || chain_tensor(a.ssm_beta,GGML_TYPE_F32,2048,32)) ||
       !chain_tensor(a.ssm_alpha,a.ssm_beta->type,2048,32) || !chain_tensor(a.ssm_norm,GGML_TYPE_F32,128) ||
            !chain_tensor(c->r_l[il],GGML_TYPE_F32,24576) || !chain_tensor(c->s_l[il],GGML_TYPE_F32,524288)) return false;
    } else if(!chain_projection(a.wq,2048,8192) || !mix_projection(a.wk,2048,512) ||
              !mix_projection(a.wv,2048,512) || !chain_tensor(a.attn_q_norm,GGML_TYPE_F32,256) ||
              !chain_tensor(a.attn_k_norm,GGML_TYPE_F32,256) || !index_projection(a.index_k_proj,128) ||
              !index_projection(a.index_q_proj,512) || !chain_tensor(a.index_q_norm,GGML_TYPE_F32,128) ||
              !chain_tensor(a.index_k_norm,GGML_TYPE_F32,128) || !chain_tensor(c->pk_l[il],GGML_TYPE_F16,128,c->n_ctx/4+1) ||
              !chain_tensor(c->ik_tail[il],GGML_TYPE_F16,128,32) ||
              c->kv_paged || !c->k_l[il] || !c->v_l[il] ||
              !c->k_l[il]->data || !c->v_l[il]->data ||
              c->k_l[il]->type!=GGML_TYPE_Q8_0 || c->v_l[il]->type!=GGML_TYPE_Q8_0 ||
              c->k_l[il]->ne[0]!=512 || c->v_l[il]->ne[0]!=512 ||
              c->k_l[il]->nb[1]!=544 || c->v_l[il]->nb[1]!=544 ||
              c->k_l[il]->ne[1]!=c->n_ctx || c->v_l[il]->ne[1]!=c->n_ctx) return false;
    r={{a.hc_attn_norm,a.hc_ffn_norm},{a.hc_attn_down,a.hc_ffn_down},
       {a.hc_attn_up,a.hc_ffn_up},{a.hc_attn_inject,a.hc_ffn_inject},
       a.wqkv,a.wqkv_gate,a.ssm_conv1d,a.ssm_dt,a.ssm_a,a.ssm_beta,a.ssm_alpha,a.ssm_norm,is_recr(il)?a.ssm_out:a.wo,
       a.ffn_gate_inp,a.ffn_gate_inp_shexp,a.ffn_gate_shexp,a.ffn_up_shexp,a.ffn_down_shexp,
       c->r_l[il],is_recr(il)?c->gdn_bank_ptr(il,c->gdn_bank):nullptr,{},c->dflash_taps.slot_for_layer(il),
       a.wq,a.wk,a.wv,a.attn_q_norm,a.attn_k_norm,a.index_q_proj,a.index_k_proj,a.index_q_norm,a.index_k_norm,
       c->k_l[il],c->v_l[il],c->pk_l[il],c->ik_tail[il]};
    fg_expert_call req{};
    req.kind=0x4d54;
    req.il=il;
    req.dst=reinterpret_cast<float *>(&r.experts);
    req.dst_nb1=sizeof(r.experts);
    c->expert_fn(&req,c->expert_ud);
    return r.experts.base!=nullptr;
}

static ggml_status chain_compute(fg_ctx *c,ggml_cgraph *gf,int rows,unsigned base,ggml_tensor *hidden) {
    auto &t=c->dflash_taps;
    if (t.active && (t.embd!=2048 || t.n_taps<1 || t.n_taps>8 ||
        t.last_skip<0 || t.last_skip>=rows || t.last_n_tokens!=rows-t.last_skip ||
        t.buf.size()<size_t(t.last_n_tokens)*2048*t.n_taps))
        return ggml_backend_graph_compute(c->backend,gf);
    std::vector<RecurrentLayer> layers(40);
    int gather=-1, limit=-1;
    int nn=ggml_graph_n_nodes(gf);
    for(int i=0;i<nn;++i) {
        auto *t=ggml_graph_node(gf,i);
        if(!strcmp(t->name,"ple_gather")) gather=i;
        if(!strcmp(t->name,"l_last-39")) limit=i+1;
    }
    auto full=[&]() { return ggml_backend_graph_compute(c->backend,gf); };
    if(gather<=1 || limit<=gather || limit>=nn || strcmp(ggml_graph_node(gf,0)->name,"ple_launch")) return full();
    auto embedding=ggml_graph_node(gf,1);
    auto features=ggml_graph_node(gf,gather);
    auto result=ggml_graph_node(gf,limit-1);
    auto check=[](ggml_tensor *t,ggml_type ty,int k,int n=1,int depth=1) {
        return t && t->data && t->type==ty && t->ne[0]==k && t->ne[1]==n &&
               t->ne[2]==depth && t->ne[3]==1 && ggml_is_contiguous(t);
    };
    auto &a=c->m->layers[1];
    if(strcmp(embedding->name,"model.input_embed") || !check(embedding,GGML_TYPE_F32,2048,rows) ||
       !check(features,GGML_TYPE_F32,128,rows*16) || (hidden && hidden!=result) ||
       !check(result,GGML_TYPE_F32,2048,4,hidden ? rows : 1) ||
       !ple_layout(c)) return full();
    for(int il=0;il<40;++il) if(!chain_layer(c,il,layers[il])) return full();
    std::vector<uint8_t> storage(ggml_graph_overhead_custom(nn,false)+1024);
    auto run=[&](int first,int limit) {
        auto ctx=ggml_init({storage.size(),storage.data(),true});
        if(!ctx) return GGML_STATUS_ALLOC_FAILED;
        auto g=ggml_new_graph_custom(ctx,nn,false);
        for(int i=first;i<limit;++i) ggml_graph_add_node(g,ggml_graph_node(gf,i));
        auto status=ggml_backend_graph_compute(c->backend,g);
        ggml_free(ctx);
        return status;
    };
    auto status=run(0,2);
    if(status!=GGML_STATUS_SUCCESS) return status;
    auto input=static_cast<const float *>(embedding->data);
    // The two embedding nodes can alias. The chain copies the input to
    // its own buffer before running gather on this same caller thread.
    auto gather_to=[&](float *dst) {
        if(c->m->ple_fn && features->src[2] && ((const float *)features->src[2]->data)[0]>0.5f) {
            const uint8_t *packed=nullptr;
            const int64_t count=int64_t(rows)*16;
            if(!c->m->ple_fn(FG_PLE_WAIT_PACKED,
                             static_cast<const int32_t *>(features->src[1]->data),
                             count,&packed,0,1,c->m->ple_ud) && packed) {
                memcpy(dst,packed,size_t(rows)*2048*sizeof(float));
                return true;
            }
        }
        status=run(gather,gather+1);
        if(status!=GGML_STATUS_SUCCESS) return false;
        memcpy(dst,features->data,size_t(rows)*2048*sizeof(float));
        return true;
    };
    PleView ple={a.ple_key,a.ple_value,a.ple_norm_key,a.ple_norm_query,a.ple_norm_conv,
                 a.ple_conv1d,c->p_l,&gather_to,[](void *ctx,float *dst) {
                     return (*static_cast<decltype(gather_to) *>(ctx))(dst);
                 }};
    // A failed continuation may already have changed live KV or state.
    // Fail closed so the caller invalidates the context.
    // Fresh retries reset recurrent state and overwrite every live KV row.
    if(!fg_metal_chain(layers.data(),40,rows,base,&ple,input,static_cast<float *>(result->data),hidden!=nullptr,
                       t.buf.data(),t.active ? t.n_taps : 0,t.active ? t.last_skip : 0,t.tap_mode))
        return base ? GGML_STATUS_FAILED : (status==GGML_STATUS_SUCCESS ? full() : status);
    c->invalidate_bounds();
    return run(limit,nn);
}

extern "C" bool fg_metal_step_enabled() {
    static const bool enabled=[] {
#if defined(__aarch64__) && TARGET_OS_OSX
        auto v=std::getenv("OXE_METAL_QWEN_STEP");
        return (!v || metal_option(v)=="1") && fg_metal_qwen_enabled() && fg_metal_step_supported();
#else
        return false;
#endif
    }();
    return enabled;
}

extern "C" bool fg_model_prepare_metal_ple(fg_model *m,uint64_t available) {
    if(!fg_metal_step_enabled() || m->metal_ple) return false;
    m->metal_ple=fg_prepare_metal_ple(m->per_layer_tok_embd,available);
    return m->metal_ple!=nullptr;
}

static bool step_embedding_layout(ggml_tensor *t,int width) {
    if(!t || !t->data || t->ne[0]!=width || !ggml_is_contiguous(t)) return false;
    switch(t->type) {
        case GGML_TYPE_Q3_K: case GGML_TYPE_Q4_K:
            if(!metal_low_dense_enabled()) return false;
            [[fallthrough]];
        case GGML_TYPE_IQ4_NL: case GGML_TYPE_BF16: case GGML_TYPE_F16:
        case GGML_TYPE_Q4_0: case GGML_TYPE_Q8_0:
            return width%ggml_blck_size(t->type)==0 && !fg_is_repacked(t) && ggml_get_type_traits(t->type)->to_float;
        default: return false;
    }
}

static bool step_layout(fg_ctx *c) {
    auto &m=*c->m;
    if(!chain_tensor(m.hc_head_norm,GGML_TYPE_F32,2048,4) ||
       !mix_projection(m.hc_head_down,8192,256) ||
       !mix_partner(m.hc_head_up,m.hc_head_down,256,8192) ||
       !(chain_tensor(m.output,GGML_TYPE_Q6_K,2048,N_VOCAB) || chain_tensor(m.output,GGML_TYPE_Q5_K,2048,N_VOCAB) ||
         byte_or_low(m.output,2048,N_VOCAB)) ||
       !ple_layout(c)) return false;
    return step_embedding_layout(m.tok_embd,2048) && step_embedding_layout(m.per_layer_tok_embd,128);
}

extern "C" bool fg_metal_chain_prepare();
extern "C" unsigned fg_ctx_metal_admission(fg_ctx *c) {
    if(!c->expert_fn || c->m->shape.layers!=40 || c->kv_paged || c->opts.profile || !ple_layout(c)) return 0;
    RecurrentLayer layer{};
    for(int il=0;il<40;++il) if(!chain_layer(c,il,layer)) return 0;
    unsigned flags=fg_metal_chain_prepare() ? 1u : 0u;
    if(c->n_ctx<=65536 && step_layout(c) && fg_metal_step_enabled()) flags|=2u;
    return flags;
}

extern "C" void fg_metal_strict_greedy(fg_ctx *c,bool enabled) {
    c->strictGreedy=enabled;
}

// Called after token append, before any CPU graph allocation or PLE launch.
// Gather token embeddings on the host. The optional PLE view consumes
// the same checked n-gram IDs as the bounded host worker.
static int run_step(fg_ctx *c,const int32_t *tokens,unsigned rows,unsigned base,
                    const int32_t *pleRows,const fg_ext *ext,float *logits,ChatHead *chats) {
    auto &m=*c->m;
    auto &a=m.layers[1];
    if(!step_layout(c)) return 1;
    std::vector<RecurrentLayer> layers(40);
    c->deferred.finish();
    for(int il=0;il<40;++il) if(!chain_layer(c,il,layers[il])) return 1;
    auto table=m.per_layer_tok_embd;
    auto valid=[](ggml_tensor *t,const int32_t *ids,unsigned n,int width) {
        if(!step_embedding_layout(t,width)) return false;
        for(unsigned i=0;i<n;++i) if(ids[i]<0 || ids[i]>=t->ne[1]) return false;
        return true;
    };
    unsigned count=rows*16;
    if(!valid(m.tok_embd,tokens,rows,2048) || !valid(table,pleRows,count,128)) return 1;
    auto gather=[](ggml_tensor *t,const int32_t *ids,unsigned n,float *dst,const uint8_t *raw) {
        auto convert=ggml_get_type_traits(t->type)->to_float;
        for(unsigned i=0;i<n;++i) {
            auto src=raw ? raw+i*t->nb[1] : static_cast<const uint8_t *>(t->data)+size_t(ids[i])*t->nb[1];
            convert(src,dst+i*t->ne[0],t->ne[0]);
        }
    };
    static const auto profiling=metal_option(std::getenv("OXE_METAL_STEP_PROFILE"));
    const bool isolate=profiling=="isolated";
    const bool profile=isolate || profiling=="1";
    auto before=profile ? ggml_time_us() : 0;
    // Use the same bounded row cache and worker as prefill. A launch
    // copies the IDs and drains any abandoned batch before buffer reuse.
    std::vector<float> input(rows*2048);
    auto gpu=fg_ple_ready(m.metal_ple,pleRows,count) ? m.metal_ple : nullptr;
    bool pending=!gpu && m.ple_fn && !m.ple_fn(FG_PLE_LAUNCH,pleRows,count,nullptr,0,1,m.ple_ud);
    gather(m.tok_embd,tokens,rows,input.data(),nullptr);
    auto finish=[&](float *dst) {
        const uint8_t *raw=nullptr;
        if(pending) {
            if(!m.ple_fn(FG_PLE_WAIT_PACKED,pleRows,count,&raw,0,1,m.ple_ud) && raw) {
                memcpy(dst,raw,size_t(count)*table->ne[0]*sizeof(float));
                return true;
            }
            if(m.ple_fn(FG_PLE_WAIT,pleRows,count,&raw,0,1,m.ple_ud)) raw=nullptr;
        }
        gather(table,pleRows,count,dst,raw);
        return true;
    };
    PleView ple={a.ple_key,a.ple_value,a.ple_norm_key,a.ple_norm_query,a.ple_norm_conv,
                 a.ple_conv1d,c->p_l,&finish,[](void *ctx,float *dst) {
                     return (*static_cast<decltype(finish) *>(ctx))(dst);
                 }};
    // Sampled top-k also uses argmax_out. Only strict greedy requests
    // can defer full replay to fg_step_copy_head.
    static const bool cert=metal_option(std::getenv("OXE_METAL_CERT_HEAD"))=="on";
    static const bool audit=metal_option(std::getenv("OXE_METAL_HEAD_AUDIT"))=="1";
    static const bool early=metal_option(std::getenv("OXE_METAL_HEAD_EARLY_STOP"))=="1";
    bool greedy=c->strictGreedy && !c->fused_am.sample_k && ext &&
                ext->argmax_out && !ext->logits_all && (ext->vmode==1 || (ext->vmode==0 && rows==1));
    static const bool topk=metal_option(std::getenv("OXE_METAL_TOPK"))=="1";
    bool supported=m.output->type==GGML_TYPE_Q6_K || m.output->type==GGML_TYPE_Q5_K ||
                   m.output->type==GGML_TYPE_Q8_0;
    bool relaxed=c->fused_am.relax_delta>0 && !chats;
    bool prune=c->allow_fast_decode && !chats && rows<=16;
    bool screen=!relaxed && greedy && supported && cert && !audit && !chats;
    // The draft owns one history. Validate the complete slot mapping
    // before submitting a step, including after a change of tap layers.
    auto &t=c->dflash_taps;
    if(t.active) {
        if(chats || rows>25 || t.n_taps<1 || t.n_taps>8 || t.embd!=2048) return 1;
        unsigned mask=0;
        for(auto &layer:layers)
            if(layer.tap>=0 && layer.tap<t.n_taps) mask|=1u<<layer.tap;
        if(mask!=(1u<<t.n_taps)-1) return 1;
        t.prepare(rows,2048);
    }
    StepIn in={base,rows,tokens,input.data(),
               m.hc_head_norm,m.hc_head_down,m.hc_head_up,m.output,profile ? (ggml_time_us()-before)*.001 : -1.,
               ext ? ext->tree_parent : nullptr,gpu,pleRows,c->forceOwnedKv,
               !relaxed && audit && greedy && supported && !chats,screen,!relaxed && early && greedy && !screen && !audit && !profile && rows>=4, topk && !chats ? unsigned(c->fused_am.sample_k) : 0,
               isolate,chats,relaxed,
               prune ? c->moe_prune_tau : 0.f,prune ? c->moe_prune_tau_solo : 0.f,
               unsigned(c->moe_prune_min_k),unsigned(c->moe_prune_edge_first),unsigned(c->moe_prune_edge_last),
               t.active ? t.buf.data() : nullptr,t.active ? unsigned(t.n_taps) : 0u,unsigned(t.tap_mode)};
    StepOut out{};
    // Before submission the CPU graph can resume from the last accepted
    // bank. A failed command may have written KV, so fail closed after commit.
    bool submitted=false;
    if(!fg_metal_step(c->step,layers.data(),ple,in,out,submitted)) return submitted ? -3 : 1;
    if(!(c->stepWidths&(1u<<rows))) {
        fprintf(stderr,"Qwen4 Metal step layers=40 rows=%u\n",rows);
        c->stepWidths|=1u<<rows;
    }
    c->invalidate_bounds();
    c->lane_drop_armed=c->lane_drop_enabled=0;
    c->active_lanes.store(rows,std::memory_order_relaxed);
    c->drop_layer.store(40,std::memory_order_relaxed);
    c->fused_am.logits_skipped=c->fused_am.active=c->fused_am.done=false;
    c->fused_am.saved_k=0;
    if(in.sampleK) {
        auto &am=c->fused_am;
        auto &part=am.sample_hits[0];
        part.resize(rows*in.sampleK);
        bool valid=true;
        for(size_t i=0;i<part.size();++i) {
            memcpy(&part[i].score,out.hits+2*i,4);
            part[i].id=out.hits[2*i+1];
            valid &= std::isfinite(part[i].score) && unsigned(part[i].id)<N_VOCAB;
        }
        am.nt=rows;
        am.nth=1;
        am.done=valid;
        am.metal_hits=valid;
        static std::once_flag reported;
        if(valid) std::call_once(reported,[&] {
            fprintf(stderr,"Qwen4 Metal sampled top-k k=%u rows=%u\n",in.sampleK,rows);
        });
        if(profile) fprintf(stderr,"metal_topk rows=%u k=%u valid=%d\n",rows,in.sampleK,valid);
    }
    if(chats) {
        if(chats->winners) {
            for(unsigned t=0;t<rows;++t) {
                int id=out.winners[t];
                if(id<0 || id>=N_VOCAB || !std::isfinite(out.logits[t*N_VOCAB+id])) return -3;
                chats->winners[t]=id;
            }
        }
        unsigned offset=0;
        for(unsigned i=0;i<chats->count;++i) {
            if(!chats->winners) memcpy(chats->outputs[i],out.logits+offset*N_VOCAB,chats->rows[i]*N_VOCAB*4);
            if(chats->hidden[i]) memcpy(chats->hidden[i],out.hidden+offset*8192,chats->rows[i]*8192*4);
            offset+=chats->rows[i];
        }
        c->metal_sparse=false;
        c->last_verify_logits=nullptr;
        c->last_verify_n=0;
        return 0;
    }
    c->metal_sparse=screen;
    c->last_verify_logits=screen ? nullptr : out.logits;
    c->last_verify_n=rows;
    c->skipped_head=((1u<<rows)-1) & ~out.evaluated;
    if(in.earlyHead)
        fprintf(stderr,"metal_verify rows=%u skipped=%d\n",rows,__builtin_popcount(c->skipped_head));
    if(ext && ext->h_all) memcpy(ext->h_all,out.hidden,rows*8192*4);
    if(ext && ext->argmax_out) {
        for(unsigned t=0;t<rows;++t) {
            if(c->skipped_head & (1u<<t)) {
                ext->argmax_out[t]=-1;
                c->fused_am.max_val[t]=c->fused_am.cand_val[t]=c->fused_am.second_val[t]=-INFINITY;
                continue;
            }
            int id=out.winners[t];
            if(id<0 || id>=N_VOCAB) return -3;
            ext->argmax_out[t]=id;
            c->fused_am.max_val[t]=out.logits[t*N_VOCAB+id];
            c->fused_am.cand_val[t]=out.watched[t];
            c->fused_am.second_val[t]=out.second ? out.second[t] : -INFINITY;
        }
    }
    if(ext && ext->vmode==1) {
        if(ext->logits_all) {
            auto start=profile ? ggml_time_us() : 0;
            memcpy(ext->logits_all,out.logits,rows*N_VOCAB*4);
            if(profile) fprintf(stderr,"metal_step_logits_ms rows=%u copy=%.6f\n",
                                rows,(ggml_time_us()-start)*.001);
        }
        auto &p=c->pend;
        p.gdn.clear(); p.gdn_layers.clear(); p.conv.clear();
        p.two_bank=false;
        p.tree_mode=in.parents!=nullptr;
        p.n=p.active_n=rows;
        p.p0=base;
        p.active=p.rewind_ok=c->stepVerify=true;
        c->mtp_stats[0]++;
        c->mtp_stats[1]+=rows;
    } else {
        fg_step_accept(c->step,rows);
        if(logits && !(ext && ext->argmax_out)) memcpy(logits,out.logits,N_VOCAB*4);
    }
    return 0;
}
