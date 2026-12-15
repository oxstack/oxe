// Standalone FP32 router and signed Q6_K subgroup controls on raw GGUF slices.
#import <Metal/Metal.h>
#include <algorithm>
#include <arm_neon.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <sys/sysctl.h>
#include <vector>

using namespace std;
using Panel = int(const void *, const void *, void *, size_t, size_t, size_t);
extern "C" {
int wave6_exact(const float *, const float *, float *, size_t, size_t, size_t, float *);
Panel wave6_float, wave6_int, wave6_bfloat;
}
static bool has(const char *name) {
    int value = 0;
    size_t len = sizeof value;
    return !sysctlbyname(name, &value, &len, nullptr, 0) && value == 1;
}

// Signed bytes and exact BF16 powers of two exercise all packed sublanes.
static bool check() {
    uint32_t a[32], b[32], out[256];
    for (unsigned i = 0; i < 32; ++i) {
        a[i] = 0xff020300 + i;
        b[i] = 0x0405fe00 + i;
    }
    if (!wave6_int(a,b,out,2,1,16)) return false;
    for (unsigned i = 0; i < 16; ++i)
        for (unsigned j = 0; j < 16; ++j)
            if (out[16*i+j] != i*j+(i+16)*(j+16)) return false;
    fill_n(a,32,0x40003f80);
    fill_n(b,32,0x4080bf80);
    return wave6_bfloat(a,b,out,2,1,16) &&
           all_of(out,out+256,[](auto x){ return x == 0x41600000; });
}

constexpr int K = 2048;
static void neon(const float *x, const float *w, float *y, int m, int n) {
    for (int j = 0; j < n; j += 16)
        for (int i = 0; i < m; ++i) {
            float32x4_t acc[4] = {};
            for (int k = 0; k < K; ++k)
                for (int r = 0; r < 4; ++r)
                    acc[r] = vfmaq_n_f32(acc[r],vld1q_f32(w+j*K+k*16+r*4),x[i*K+k]);
            for (int r = 0; r < 4; ++r)
                vst1q_f32(y+i*n+j+r*4,acc[r]);
        }
}

// Same 16 independent lanes and final fold as apple_sme.c.
static void lane_neon(const float *x, const float *w, float *y, int m, int n) {
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j) {
            float32x4_t acc[4] = {};
            for (int k = 0; k < K; k += 16)
                for (int r = 0; r < 4; ++r)
                    acc[r] = vfmaq_f32(acc[r], vld1q_f32(x+i*K+k+r*4), vld1q_f32(w+j*K+k+r*4));
            y[i*n+j] = vaddvq_f32(vaddq_f32(vaddq_f32(acc[0],acc[2]),vaddq_f32(acc[1],acc[3])));
        }
}

// Two neighboring lanes read different channels from the same K-major
// panel. Each thread holds the same 16 ordered sums as the NEON control.
static bool metal(const vector<float>& x, const vector<float>& raw, int n) {
    @autoreleasepool {
        auto device = MTLCreateSystemDefaultDevice();
        auto queue = [device newCommandQueue];
        auto options = [MTLCompileOptions new];
        options.mathMode = MTLMathModeSafe;
        NSError *error = nil;
        auto source = R"(
#include <metal_stdlib>
using namespace metal;
kernel void router(device const float4 *x, device const float *w, device float *out,
                   uint2 p [[thread_position_in_grid]], uint2 size [[threads_per_grid]]) {
    float4 acc[4] = {};
    for (uint k = 0; k < 2048; k += 16) {
        for (uint r = 0; r < 4; ++r) {
            float4 b;
            for (uint j = 0; j < 4; ++j)
                b[j] = w[(k+4*r+j)*size.x+p.x];
            acc[r] = fma(x[p.y*512+k/4+r], b, acc[r]);
        }
    }
    float4 s = (acc[0]+acc[2])+(acc[1]+acc[3]);
    out[p.y*size.x+p.x] = (s.x+s.y)+(s.z+s.w);
}
)";
        auto lib = [device newLibraryWithSource:[NSString stringWithUTF8String:source]
                                         options:options error:&error];
        auto fn = [lib newFunctionWithName:@"router"];
        if (!fn) return false;
        auto pipe = [device newComputePipelineStateWithFunction:fn error:&error];
        auto a = [device newBufferWithBytes:x.data() length:x.size()*4 options:MTLResourceStorageModeShared];
        auto b = [device newBufferWithLength:n*K*4 options:MTLResourceStorageModeShared];
        auto c = [device newBufferWithLength:16*n*4 options:MTLResourceStorageModeShared];
        if (!queue || !pipe || !a || !b || !c) return false;
        for (int j = 0; j < n; ++j)
            for (int k = 0; k < K; ++k)
                static_cast<float *>(b.contents)[k*n+j] = raw[j*K+k];
        vector<float> ref(16*n);
        lane_neon(x.data(),raw.data(),ref.data(),16,n);
        for (int m : {1,2,4,7,8,16}) {
            for (int rep = -1; rep < 7; ++rep) {
                auto start = chrono::steady_clock::now();
                auto cmd = [queue commandBuffer];
                auto enc = [cmd computeCommandEncoder];
                [enc setComputePipelineState:pipe];
                [enc setBuffer:a offset:0 atIndex:0];
                [enc setBuffer:b offset:0 atIndex:1];
                [enc setBuffer:c offset:0 atIndex:2];
                [enc dispatchThreads:MTLSizeMake(n,m,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
                [enc endEncoding];
                [cmd commit];
                [cmd waitUntilCompleted];
                double us = chrono::duration<double,micro>(chrono::steady_clock::now()-start).count();
                if (cmd.status != MTLCommandBufferStatusCompleted ||
                    memcmp(c.contents,ref.data(),m*n*sizeof(float))) return false;
                if (rep >= 0) printf("2 %d %d %.3f\n",n,m,us);
            }
        }
        return true;
    }
}

static int slot(int k, bool exact) {
    return exact ? k%4*(K/4)+k/4 : k;
}

// First sixteen rows of blk.0.ffn_gate.weight. Compare the exact integer
// partials before the block's floating activation and weight scales.
extern "C" int wave6_q6(const int8_t *, const int8_t *, const int8_t *, int32_t *, size_t);

static int dense(const uint8_t *raw) {
    constexpr int width = 3072;
    vector<int8_t> w(16*width), x(16*width), a(16*width), b(16*width), sc(width);
    vector<int32_t> ref(12*16*16), out(ref.size());
    for (int j = 0; j < 16; ++j) {
        for (int k = 0; k < width; ++k) {
            const auto *block = raw + (j*12+k/256)*210;
            int group = k%128/32, lane = k%32;
            int low = block[k%256/128*64+group%2*32+lane];
            int high = block[128+k%256/128*32+lane];
            int code = ((low >> (group/2*4)) & 15) | (((high >> (group*2)) & 3) << 4);
            w[j*width+k] = code-32;
            b[k/4*64+j*4+k%4] = code-32;
            sc[k/16*16+j] = int8_t(block[192+k%256/16]);
            x[j*width+k] = ((j*width+k)*137%255)-127;
        }
    }
    for (int m : {1,2,4,7,8,16}) {
        for (int rep = -1; rep < 7; ++rep) {
            double us[2];
            for (int step : {0,1}) {
                int sme = step ^ (rep&1);
                auto start = chrono::steady_clock::now();
                for (int loop = 0; loop < 64; ++loop) {
                    if (sme) {
                        for (int k = 0; k < width; k += 16)
                            for (int i = 0; i < m; ++i)
                                memcpy(a.data()+k*16+i*16,x.data()+i*width+k,16);
                        if (!wave6_q6(a.data(),b.data(),sc.data(),out.data(),m)) return 8;
                    } else {
                        for (int h = 0; h < 12; ++h)
                            for (int i = 0; i < m; ++i)
                                for (int j = 0; j < 16; ++j) {
                                    int32x4_t sum = {};
                                    for (int s = 0; s < 16; ++s) {
                                        int k = h*256+s*16;
                                        auto acts = vld1q_s8(x.data()+i*width+k);
                                        auto codes = vld1q_s8(w.data()+j*width+k);
                                        auto dot = vdotq_s32(vdupq_n_s32(0),acts,codes);
                                        sum = vmlaq_n_s32(sum,dot,sc[k+j]);
                                    }
                                    ref[(h*m+i)*16+j] = vaddvq_s32(sum);
                                }
                    }
                    asm volatile("" ::: "memory");
                }
                us[sme] = chrono::duration<double,micro>(chrono::steady_clock::now()-start).count()/64;
            }
            if (memcmp(ref.data(),out.data(),12*m*16*sizeof(int32_t))) return 9;
            if (rep >= 0) printf("3 16 %d %.3f %.3f\n",m,us[0],us[1]);
        }
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 2) return 1;
    if (!has("hw.optional.arm.FEAT_SME2") || !has("hw.optional.arm.SME_F32F32") ||
        !has("hw.optional.arm.SME_I8I32") || !has("hw.optional.arm.SME_B16F32")) return 77;
    if (!check()) return 2;
    FILE *file = fopen(argv[1],"rb");
    if (!file) return 3;
    vector<float> raw(K*256);
    auto bytes = fread(raw.data(),1,raw.size()*sizeof(float),file);
    if (fgetc(file)!=EOF || ferror(file)) return 4;
    fclose(file);
    if (bytes == 16*12*210)
        return dense(reinterpret_cast<const uint8_t *>(raw.data()));
    if (bytes != 160*K*sizeof(float) && bytes != 256*K*sizeof(float)) return 4;
    auto count = bytes/sizeof(float);
    int n = count/K;
    vector<float> w(count), x(16*K), a(16*K), y(16*n), ref(16*n);
    for (int i = 0; i < 16*K; ++i) x[i] = ((i*137%251)-125)/127.f;
    float scratch[256];
    for (bool exact : {false,true}) {
        for (int j = 0; j < n; ++j)
            for (int k = 0; k < K; ++k)
                w[j/16*16*K+slot(k,exact)*16+j%16] = raw[j*K+k];
        for (int m : {1,2,4,7,8,16}) {
            for (int rep = -1; rep < 7; ++rep) {
                double us[2];
                for (int step : {0,1}) {
                    int sme = step ^ (rep&1);
                    auto start = chrono::steady_clock::now();
                    for (int loop = 0; loop < 32; ++loop) {
                        if (sme) {
                            for (int k = 0; k < K; ++k)
                                for (int i = 0; i < m; ++i) a[slot(k,exact)*16+i] = x[i*K+k];
                            if (exact) {
                                if (!wave6_exact(a.data(),w.data(),y.data(),K,n/16,m,scratch)) return 5;
                            } else if (!wave6_float(a.data(),w.data(),y.data(),K,n/16,m)) return 5;
                        } else if (exact) lane_neon(x.data(),raw.data(),ref.data(),m,n);
                        else neon(x.data(),w.data(),ref.data(),m,n);
                        asm volatile("" ::: "memory");
                    }
                    us[sme] = chrono::duration<double,micro>(chrono::steady_clock::now()-start).count()/32;
                }
                if (memcmp(y.data(),ref.data(),m*n*sizeof(float)) ||
                    !all_of(y.begin(),y.begin()+m*n,[](float v){return isfinite(v);})) return 6;
                if (rep >= 0) printf("%d %d %d %.3f %.3f\n",exact,n,m,us[0],us[1]);
            }
        }
    }
    return metal(x,raw,n) ? 0 : 7;
}
