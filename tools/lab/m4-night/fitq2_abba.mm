// SPDX-License-Identifier: MIT
// Build against each revision's bridge. See V011-W3-FITQ2-METAL-1.
#include "fitq.mm"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <vector>

int main(int argc,char **argv) {
    if(argc!=2) return 1;
    std::ifstream file(argv[1]);
    if(!file) return 1;
    std::string source="#include <metal_stdlib>\nusing namespace metal;\n#pragma clang fp contract(off)\n";
    source.append(std::istreambuf_iterator<char>(file),{});
    constexpr unsigned n=65536, blocks=16;
    unsigned dims[]={n,blocks,1,0x3E14F4B8};
    constexpr size_t bytes=56*n*blocks;
    auto w=std::unique_ptr<unsigned char,decltype(&free)>(
        static_cast<unsigned char *>(valloc(bytes)),free);
    if(!w) return 1;
    unsigned seed=777;
    auto next=[&]() {
        seed=seed*1664525+1013904223;
        return seed>>24;
    };
    for(unsigned i=0;i<bytes;i++) w.get()[i]=next();
    std::vector<float> scales(n);
    for(unsigned i=0;i<n;i++) scales[i]=1.f/(1+i%17);
    auto head=std::unique_ptr<Head,decltype(&oxe_fitq_destroy)>(
        oxe_fitq_create(source.c_str(),dims,w.get(),bytes,0,scales.data(),w.get()),
        oxe_fitq_destroy);
    if(!head) return 1;
    struct Act { int8_t q[128]; float scale; int sum; };
    static_assert(sizeof(Act)==136);
    std::vector<Act> acts(blocks*16);
    std::vector<float> y(n*16);
    for(auto &v:acts) {
        v.scale=0.01f;
        for(auto &q:v.q) {
            q=int(next())-128;
            v.sum+=q;
        }
    }
    using Clock=std::chrono::steady_clock;
    for(unsigned m:{1,4,8,25}) {
        for(int trial=0;trial<8;trial++) {
            double gpu=0,wall=0;
            unsigned checksum=0;
            for(unsigned start=0;start<m;start+=16) {
                unsigned rows=std::min(m-start,16u);
                double seconds;
                auto begin=Clock::now();
                if(!oxe_fitq_head(head.get(),acts.data(),rows,false,y.data(),&seconds)) return 2;
                wall+=std::chrono::duration<double,std::micro>(Clock::now()-begin).count()/18;
                gpu+=seconds*1e6;
                for(unsigned i=0;i<n*rows;i++) {
                    unsigned bits;
                    memcpy(&bits,&y[i],4);
                    checksum=checksum*31+bits;
                }
            }
            if(trial>=3) printf("Fq3p5 M=%u gpu=%.3f wall=%.3f checksum=%u\n",m,gpu,wall,checksum);
        }
    }
}
