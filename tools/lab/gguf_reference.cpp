// Offline oracle. Pass the exported fixture stem (without .gguf or .bin).
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <cstdio>
#include <string>

int main(int argc, char **argv) {
    if (argc < 2) return 1;
    int first = 1;
    const bool metal = std::string(argv[first]) == "--metal";
    const bool fp32 = std::string(argv[first]) == "--fp32";
    if (metal || fp32) ++first;
    if (first == argc) return 1;
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = metal ? 99 : 0;
    auto cp = llama_context_default_params();
    cp.n_ctx = 512;
    if (fp32) cp.type_k = cp.type_v = GGML_TYPE_F32;
    cp.n_threads = cp.n_threads_batch = 2;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.offload_kqv = cp.op_offload = metal;
    // The pinned llama graph ignores sliding_window. In the matched-mask
    // control, evict only rows outside the fixture's four-position window.
    const bool window = std::string(argv[first]) == "--window4";
    if (window && ++first + 1 != argc) return 1;
    bool passed = true;
    for (int a = first; a < argc; ++a) {
        std::string stem(argv[a]);
        std::ifstream input(stem + ".bin", std::ios::binary);
        std::string path = stem + ".gguf";
        if (fp32) {
            auto quant = llama_model_quantize_default_params();
            quant.ftype = LLAMA_FTYPE_ALL_F32;
            quant.pure = quant.allow_requantize = true;
            quant.nthread = 2;
            const std::string expanded = stem + ".fp32.gguf";
            if (llama_model_quantize(path.c_str(), expanded.c_str(), &quant)) return 8;
            path = expanded;
        }
        auto model = llama_model_load_from_file(path.c_str(), mp);
        if (!model || llama_vocab_n_tokens(llama_model_get_vocab(model)) != 64) return 2;
        auto ctx = llama_init_from_model(model, cp);
        if (!ctx) return 3;
        int hits = 0;
        float error = 0;
        double kl = 0;
        auto batch = llama_batch_ext_init(ctx);
        llama_pos pos = 0;
        for (llama_token token : {3,5,7,9,11,3,5,7}) {
            if (window && pos >= 4 && !llama_memory_seq_rm(llama_get_memory(ctx), 0, 0, pos-3)) return 4;
            llama_batch_ext_clear(batch);
            const int idx = llama_batch_ext_add_token(batch, 0, token);
            if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &pos)
                    || !llama_batch_ext_set_output_logits(batch, idx, true)
                    || llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) return 4;
            ++pos;
            auto logits = llama_get_logits_ith(ctx, -1);
            float target[64];
            if (!logits || !input.read(reinterpret_cast<char *>(target), sizeof target)) return 5;
            hits += std::max_element(target,target+64)-target == std::max_element(logits,logits+64)-logits;
            const double lmax = *std::max_element(logits, logits + 64);
            const double tmax = *std::max_element(target, target + 64);
            double p = 0, q = 0, delta = 0;
            for (int i = 0; i < 64; ++i) {
                float diff = std::abs(target[i]-logits[i]);
                if (!std::isfinite(diff)) return 6;
                error = std::max(error, diff);
                const double u = logits[i] - lmax, v = target[i] - tmax;
                p += std::exp(u);
                q += std::exp(v);
                delta += std::exp(u) * (u - v);
            }
            kl += delta / p + std::log(q / p);
        }
        std::printf("%s %d/8 max_abs %.8g mean_kl %.8g\n", argv[a], hits, error, kl / 8);
        passed &= hits == 8 && error < 0.05f;
        llama_batch_ext_free(batch);
        llama_free(ctx);
        llama_model_free(model);
    }
    llama_backend_free();
    return passed ? 0 : 7;
}
