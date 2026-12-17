// Compare all short-window outputs with the 128-row resident panel, including
// partial tiles and experts shared by more than eight tokens. Run via metal_window.sh.
#define PROFILE_ENV "OXE_METAL_RESIDENT_PROFILE"
#include "grouped.mm"
#include <random>
#include <vector>

// The test doesn't own a ggml graph. Exercise the owned scratch fallback.
extern "C" bool fg_metal_extent(const ggml_tensor *, size_t, uintptr_t *, size_t *) {
    return false;
}

void check_dense(id<MTLDevice>,id<MTLLibrary>,bool);

int main() {
    @autoreleasepool {
        auto dev=MTLCreateSystemDefaultDevice();
        const char *source=
#include "grouped_source.h"
        ;
        auto opt=[MTLCompileOptions new];
        opt.mathMode=MTLMathModeSafe;
        opt.mathFloatingPointFunctions=MTLMathFloatingPointFunctionsPrecise;
        NSError *error=nil;
        auto lib=[dev newLibraryWithSource:[NSString stringWithUTF8String:source] options:opt error:&error];
        if(!lib) { NSLog(@"%@",error); return 1; }
        check_dense(dev,lib,true);
    }
    std::mt19937 rng(123);
    for (bool iq : {false, true}) {
        const unsigned gate = (iq ? 140 : 144)*4096;
        const unsigned slot = 2*gate + 176*4096;
        void *base = nullptr;
        if (posix_memalign(&base, getpagesize(), slot*256)) return 2;
        int map[256];
        for (int i=0; i<256; ++i) map[i] = 255-i;
        // Touch only the 24 physical slots reachable via the reversed map.
        // Randomize codes but supply finite scales in each repack format.
        for (unsigned j=0; j<24; ++j) {
            auto w = static_cast<uint8_t *>(base) + slot*j;
            for (unsigned i=0; i<slot; ++i) w[i] = rng();
            for (unsigned i=0; i<2*gate; i+=iq ? 560 : 1152) {
                if (iq) std::fill_n(reinterpret_cast<float *>(w+i), 4, .000001f);
                else std::fill_n(reinterpret_cast<__fp16 *>(w+i), 16, .00001f);
            }
            for (unsigned i=2*gate; i<slot; i+=1408)
                std::fill_n(reinterpret_cast<__fp16 *>(w+i), 16, .00001f);
        }
        std::vector<float> x(128*2048), ref(128*8*2048), result(ref.size());
        for (auto &v : x) v = float(int(rng()%100)-50)/50;
        int ids[128*8];
        for (int t=0; t<128; ++t)
            for (int j=0; j<8; ++j)
                ids[t*8+j] = 255-(j+(t%3==0 ? 0 : t%17));
        void *view = nullptr;
        auto run = [&](int n, float *y) {
            return fg_metal_grouped(&view, base, slot, map, x.data(), ids, 32, y, n, 0, iq, true);
        };
        if (!run(128, ref.data())) return 3;
        for (int n=1; n<=25; ++n) {
            std::fill(result.begin(), result.end(), NAN);
            if (!run(n, result.data())) return 4;
            for (int i=0; i<n*8*2048; ++i) {
                if (!std::isfinite(result[i]) || result[i]!=ref[i]) {
                    fprintf(stderr, "iq4=%d rows=%d index=%d got=%g expected=%g\\n",
                            iq, n, i, result[i], ref[i]);
                    return 5;
                }
            }
            if (!std::isnan(result[n*8*2048])) return 6;
        }
        fg_metal_expert_release(view);
        free(base);
    }
    puts("Q4_K and IQ4_XS widths 1..25 match the resident panel");
}
