// Compile with the graph's Oryon flags and link production ggml-base.
#include <algorithm>
#include <arm_neon.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "ggml.h"
namespace baseline {
#include "../../qwen4exp/csrc/flash_wave6.inc"
}
#define FG_WAVE6
namespace candidate {
#include "../../qwen4exp/csrc/flash_wave6.inc"
}
template<class F> void timed(int reps, F run) {
    double t[2][11];
    for (int j = 0; j < 11; ++j) {
        for (int arm : {j%2, 1-j%2}) {
            auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < reps; ++i) {
                run(arm);
                asm volatile("" ::: "memory");
            }
            t[arm][j] = std::chrono::duration<double,std::nano>(std::chrono::steady_clock::now()-start).count()/reps;
        }
    }
    for (auto &row : t) std::sort(row,row+11);
    printf("%.1f -> %.1f ns %.3fx\n",t[0][5],t[1][5],t[0][5]/t[1][5]);
}
int main() {
    for (int n : {31,32,128,256}) for (int offset : {0,1}) {
        std::vector<float> scores(8*n+1), m(8), o[2];
        for (auto &v : o) v.resize(8*n+16);
        for (int q = 0; q < 8; ++q) {
            float *p = scores.data()+offset+q*n;
            for (int i = 0; i < n; ++i) p[i] = sinf(i*0.123f+q)*13.f;
            p[0] = -0.f;
            p[1] = 0.f;
            p[2] = -1000.f;
            m[q] = *std::max_element(p,p+n);
        }
        auto run = [&](int arm) {
            alignas(64) float copy[8*256+1];
            memcpy(copy,scores.data(),scores.size()*4);
            auto *y = o[arm].data();
            (arm ? candidate::fg_soft8 : baseline::fg_soft8)(copy+offset,m.data(),n,y,y+8,y+16);
        };
        run(0); run(1);
        for (size_t i=0; i<o[0].size(); ++i) if (memcmp(&o[0][i],&o[1][i],4)) {printf("n=%d i=%zu %a vs %a\n",n,i,o[0][i],o[1][i]);return 1;}
        if (!offset) continue;
        printf("GQA8 n=%d ",n);
        timed(3000,run);
    }
    for (int d : {128,256}) {
        std::vector<ggml_fp16_t> v(d+1);
        std::vector<float> tmp(d), o[2];
        for (auto &y : o) y.resize(d+2);
        for (int i = 0; i <= d; ++i) v[i] = 0x2400 | ((i*19373)&0x83ff);
        // Check the accumulator, maximum and mass after each transition,
        // including equal signed zeros and a new maximum after underflow.
        for (int offset : {0,1}) {
            for (auto &y : o) {
                std::fill(y.begin(),y.end(),0.f);
                y[d] = -INFINITY;
            }
            for (int j = 0; j < 256; ++j) {
                float score = j == 0 ? -0.f : j == 1 ? 0.f : j == 2 ? -1024.f : 0.05f*j+(j%7);
                for (int arm : {0,1}) {
                    auto &y = o[arm];
                    (arm ? candidate::attn_online_step : baseline::attn_online_step)(
                        score,v.data()+offset,tmp.data(),y.data(),d,y[d],y[d+1]);
                }
                if (memcmp(o[0].data(),o[1].data(),o[0].size()*sizeof(float))) {
                    fprintf(stderr,"online mismatch d=%d offset=%d step=%d\n",d,offset,j);
                    return 2;
                }
            }
        }
        auto run = [&](int arm) {
            auto &y = o[arm];
            std::fill(y.begin(),y.end(),0.f);
            y[d] = -INFINITY;
            for (int j = 0; j < 256; ++j)
                (arm ? candidate::attn_online_step : baseline::attn_online_step)(
                    0.05f*j+(j%7),v.data()+1,tmp.data(),y.data(),d,y[d],y[d+1]);
        };
        run(0); run(1);
        if (memcmp(o[0].data(),o[1].data(),o[0].size()*4)) return 2;
        printf("online d=%d ",d);
        timed(300,run);
    }
}
