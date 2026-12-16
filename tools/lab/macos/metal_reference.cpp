// Compare teacher-forced distributions exported by the metal_reference
// example with llama.cpp Metal. Only this lab binary links against llama.
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

struct Comparison {
    unsigned hits = 0;
    double kl = 0, max_abs = 0;
    void add(const float *a, const float *b, int n) {
        auto x = std::max_element(a,a+n), y = std::max_element(b,b+n);
        hits += (x-a) == (y-b);
        double p=0, q=0, diff=0;
        for (int i=0; i<n; ++i) {
            max_abs = std::max(max_abs, std::abs(double(a[i])-b[i]));
            const double u = double(a[i])-*x, v = double(b[i])-*y;
            p += std::exp(u);
            q += std::exp(v);
            diff += std::exp(u)*(u-v);
        }
        kl += diff/p + std::log(q/p);
    }
};

int main(int argc, char **argv) {
    if (argc!=3) return 1;
    std::string dir = std::string(argv[2])+"/";
    std::ifstream ids(dir+"tokens");
    std::vector<llama_token> tokens;
    llama_token id;
    while (ids>>id) {
        if (tokens.size()>=6144) return 1;
        tokens.push_back(id);
    }
    if (!ids.eof() || tokens.size()<192) return 1;
    const int prompt = int(tokens.size())-64;
    llama_backend_init();
    auto mp = llama_model_default_params();
#ifdef OXE_LAB_FP32
    mp.n_gpu_layers=0;
    mp.use_extra_bufts=false;
#else
    mp.n_gpu_layers=99;
#endif
    auto model = llama_model_load_from_file(argv[1],mp);
    if (!model) return 1;
    int n = llama_vocab_n_tokens(llama_model_get_vocab(model));
    if (n!=166144 && n!=130560 && n!=248320) return 1;
    for (auto t : tokens) if (t<0 || t>=n) return 1;
    auto cp = llama_context_default_params();
    cp.n_threads = cp.n_threads_batch = 8;
    cp.n_ctx = 16384;
    cp.n_batch = cp.n_ubatch = prompt>4096 ? 6144 : 4096;
#ifdef OXE_LAB_FP32
    cp.type_k=cp.type_v=GGML_TYPE_F32;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.offload_kqv=cp.op_offload=false;
    std::ofstream reference(dir+"fp32",std::ios::binary);
#endif
    auto ctx = llama_init_from_model(model,cp);
    if (!ctx) return 1;
    auto batch = llama_batch_init(prompt,0,1);
    const char *name[] = {"fp32","llama","cpu","metal"};
    std::ifstream input[4];
    std::vector<float> rows[4];
    Comparison result[2][4];
    for (int j : {0,2,3}) {
#ifdef OXE_LAB_FP32
        if (!j) continue;
#endif
        input[j].open(dir+name[j],std::ios::binary);
        rows[j].resize(n);
    }
    for (int i=0; i<64; ++i) {
        batch.n_tokens = i ? 1 : prompt;
        for (int t=0; t<batch.n_tokens; ++t) {
            int pos = i ? prompt+i-1 : t;
            batch.token[t]=tokens[pos];
            batch.pos[t]=pos;
            batch.n_seq_id[t]=1;
            batch.seq_id[t][0]=0;
            batch.logits[t]=t==batch.n_tokens-1;
        }
        if (llama_decode(ctx,batch)) return 1;
        const float *logits[4];
        logits[1]=llama_get_logits_ith(ctx,-1);
        if (!logits[1]) return 1;
#ifdef OXE_LAB_FP32
        for (int t=0;t<n;++t) if (!std::isfinite(logits[1][t])) return 1;
        if (!reference.write(reinterpret_cast<const char *>(logits[1]),n*sizeof(float))) return 1;
        continue;
#endif
        for (int j : {0,2,3}) {
            if (!input[j].read(reinterpret_cast<char *>(rows[j].data()),n*sizeof(float))) return 1;
            logits[j]=rows[j].data();
        }
        for (auto row : logits)
            for (int t=0; t<n; ++t) if (!std::isfinite(row[t])) return 1;
        if (std::max_element(logits[3],logits[3]+n)-logits[3]!=tokens[prompt+i]) return 1;
        for (int a=0; a<2; ++a)
            for (int b=a+1; b<4; ++b) result[a][b].add(logits[a],logits[b],n);
    }
#ifdef OXE_LAB_FP32
    reference.close();
    if (!reference) return 1;
#else
    for (int j : {0,2,3}) if (input[j].peek()!=EOF) return 1;
    for (int a=0; a<2; ++a)
        for (int b=a+1; b<4; ++b)
            printf("reference=%s backend=%s rows=64 top1=%u mean_kl=%.12g max_abs=%.12g\n",
                   name[a],name[b],result[a][b].hits,result[a][b].kl/64,result[a][b].max_abs);
#endif
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
