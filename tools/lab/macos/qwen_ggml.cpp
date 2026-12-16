// Build against the reference llama.cpp checkout and its Metal libraries.
// Time synchronized graph execution, including submission overhead.
#include "ggml-metal.h"
#include "ggml-alloc.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>

int main() {
    auto backend=ggml_backend_metal_init();
    if(!backend) return 1;
    for(int rows:{1,4,8}) {
        for(auto type:{GGML_TYPE_Q8_0,GGML_TYPE_Q4_K,GGML_TYPE_Q5_K,
                       GGML_TYPE_Q6_K,GGML_TYPE_IQ4_NL,GGML_TYPE_Q4_0}) {
            auto ctx=ggml_init({8<<20,nullptr,true});
            if(!ctx) return 1;
            auto graph=ggml_new_graph(ctx);
            auto x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,2048,rows);
            size_t bytes=0;
            while(bytes<380000000) {
                auto w=ggml_new_tensor_2d(ctx,type,2048,8192);
                bytes+=ggml_nbytes(w);
                ggml_build_forward_expand(graph,ggml_mul_mat(ctx,w,x));
            }
            auto buf=ggml_backend_alloc_ctx_tensors(ctx,backend);
            if(!buf) return 1;
            ggml_backend_buffer_clear(buf,0x21);
            std::array<double,7> ms;
            for(int i=-2;i<7;++i) {
                using Clock=std::chrono::steady_clock;
                auto start=Clock::now();
                if(ggml_backend_graph_compute(backend,graph)!=GGML_STATUS_SUCCESS) return 2;
                if(i>=0) ms[i]=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
            }
            std::sort(ms.begin(),ms.end());
            printf("%d %s %zu %.6f %.2f\n",rows,ggml_type_name(type),bytes,ms[3],bytes/ms[3]/1e6);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }
    }
    ggml_backend_free(backend);
}
