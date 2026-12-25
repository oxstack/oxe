// Fixed 512 text + 4096 image graph. Keep all dimensions and offsets
// internal so tensors from a file cannot control dispatch or allocation.
namespace {
using Buffer = id<MTLBuffer>;
constexpr size_t H = 3072, T = 512, I = 4096, N = T + I;
constexpr unsigned InputCount = T * 7680 + I * 128;
static void splitHalf(__fp16 *dst, const float *src, size_t n, size_t stride) {
    for (size_t i = 0; i < n; ++i) {
        dst[i] = src[i];
        dst[stride + i] = src[i] - float(dst[i]);
    }
}
struct Klein {
    ImageQueue *gpu;
    unsigned doubles, singles, loaded;
    bool relaxed;
    Buffer weights[3 + 10 * 5 + 3 * 20];
    Buffer hidden, projected, joined, qkv, normalized, pe, mods, input, bad;
    size_t expected(unsigned index) const {
        constexpr size_t embeds[] = {7680 * H, 128 * H, H * 128};
        constexpr size_t stream[] = {3 * H * H, 256, H * H, 6 * H * H, 3 * H * H};
        constexpr size_t single[] = {9 * H * H, 256, 4 * H * H};
        if (index < 3)
            return embeds[index];
        index -= 3;
        if (index < 10 * doubles)
            return stream[index % 5];
        index -= 10 * doubles;
        return index < singles * 3 ? single[index % 3] : 0;
    }
};
} // namespace

static ImageQueue &relaxedKleinQueue(const char *source) {
    static ImageQueue gpu((std::string("#define IMG_HALF 1\n#define KLEIN_RELAXED 1\n") + source).c_str());
    return gpu;
}

extern "C" Klein *oxe_klein_new(const char *source, unsigned nd, unsigned ns, bool relaxed) {
    @autoreleasepool {
        auto &gpu = relaxed ? relaxedKleinQueue(source) : compactQueue(source);
        if (!gpu.queue || nd > 5 || ns > 20 || !nd || !ns)
            return nullptr;
        for (auto op : {gpu.kgemm, gpu.kembed, gpu.knorm, gpu.kres, gpu.krope, gpu.kgate, gpu.kflash})
            if (op.threadExecutionWidth != 32)
                return nullptr;
        if (gpu.kgemm.maxTotalThreadsPerThreadgroup < 32 ||
            gpu.kembed.maxTotalThreadsPerThreadgroup < 128 ||
            gpu.kflash.maxTotalThreadsPerThreadgroup < 128 ||
            gpu.kres.maxTotalThreadsPerThreadgroup < 256 ||
            gpu.kgate.maxTotalThreadsPerThreadgroup < 256)
            return nullptr;
        auto p = std::unique_ptr<Klein>(new (std::nothrow) Klein{});
        if (!p)
            return nullptr;
        p->gpu = &gpu;
        p->doubles = nd;
        p->singles = ns;
        auto alloc = [&](size_t bytes) {
            return [gpu.device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        };
        p->hidden = alloc(N * H * 4);
        p->relaxed = relaxed;
        p->projected = alloc(N * 9 * H * (relaxed ? 2 : 4));
        p->joined = alloc(N * 4 * H * 2);
        p->qkv = alloc(N * 3 * H * 2);
        p->normalized = alloc(N * H * 2);
        p->pe = alloc(N * 256 * 4);
        p->mods = alloc(17 * H * 4);
        p->input = alloc(InputCount * 4);
        p->bad = alloc(4);
        if (!p->hidden || !p->projected || !p->joined || !p->qkv || !p->normalized || !p->pe ||
            !p->mods || !p->input || !p->bad)
            return nullptr;
        return p.release();
    }
}
extern "C" void oxe_klein_delete(Klein *p) { delete p; }
extern "C" bool oxe_klein_load(Klein *p, const float *src, size_t n) {
    @autoreleasepool {
        if (!n || p->expected(p->loaded) != n)
            return false;
        bool embed = p->loaded < 2;
        auto b = [p->gpu->device newBufferWithLength:n * (embed ? 4 : 2)
                                             options:MTLResourceStorageModeShared];
        if (!b)
            return false;
        auto dst = static_cast<__fp16 *>(b.contents);
        if (embed)
            splitHalf(dst, src, n, n);
        else
            for (size_t i = 0; i < n; i++)
                dst[i] = src[i];
        p->weights[p->loaded++] = b;
        return true;
    }
}

extern "C" bool oxe_klein_step(Klein *p, const float *text, const float *image, const float *pe,
                               const float *mods, float *output) {
    @autoreleasepool {
        if (p->expected(p->loaded))
            return false;
        auto in = static_cast<__fp16 *>(p->input.contents);
        splitHalf(in, text, T * 7680, InputCount);
        splitHalf(in + T * 7680, image, I * 128, InputCount);
        memcpy(p->pe.contents, pe, N * 256 * 4);
        memcpy(p->mods.contents, mods, 17 * H * 4);
        auto bad = static_cast<unsigned *>(p->bad.contents);
        *bad = 0;
        auto &g = *p->gpu;
        auto cmd = [g.queue commandBuffer];
        auto enc = [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        auto sync = [&] { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
        const size_t element = p->relaxed ? 2 : 4;
        if (!enc)
            return false;
        using Shape = std::array<unsigned, 4>;
        auto launch = [&](id<MTLComputePipelineState> op, Buffer x, Buffer w, Buffer y, Shape shape,
                          size_t cols, size_t rows, size_t xo = 0, size_t wo = 0, size_t yo = 0) {
            [enc setComputePipelineState:op];
            [enc setBuffer:x offset:xo atIndex:0];
            [enc setBuffer:w offset:wo atIndex:1];
            [enc setBuffer:y offset:yo atIndex:2];
            [enc setBytes:shape.data() length:16 atIndex:3];
            size_t threads = (op == g.kres || op == g.kgate) ? 256 :
                             (op == g.kgemm64 || op == g.kembed || op == g.kflash) ? 128 : 32;
            [enc dispatchThreadgroups:MTLSizeMake(cols, rows, 1)
                threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        };
        [enc setBuffer:p->bad offset:0 atIndex:5];
        auto gemm = [&](Buffer x, unsigned wi, Buffer y, size_t m, unsigned k, unsigned n,
                        size_t off = 0, size_t dst = 0) {
            const unsigned tile = wi >= 2 && g.kgemm64 ? 64 : 32;
            launch(wi < 2 ? g.kembed : (tile == 64 ? g.kgemm64 : g.kgemm), x, p->weights[wi], y,
                   {k, n, wi < 2 ? InputCount : 0u, wi < 2 ? k * n : 0u}, n / tile, m / tile, off, 0, dst);
        };
        auto residual = [&](size_t start, size_t m, size_t mod, bool add = true) {
            launch(g.kres, p->projected, p->mods, p->hidden, {unsigned(add)}, H / 1024, m, start * H * element,
                   mod * H * 4, start * H * 4);
        };
        auto norm = [&](size_t start, size_t m, size_t mod) {
            launch(g.knorm, p->hidden, p->mods, p->normalized, {}, m, 1, start * H * 4, mod * H * 4, start * H * 2);
        };
        auto rope = [&](size_t start, size_t m, unsigned wi, unsigned stride) {
            [enc setBuffer:p->pe offset:start * 256 * 4 atIndex:4];
            launch(g.krope, p->projected, p->weights[wi], p->qkv, {stride}, m, 24, start * stride * element, 0,
                   start * 3 * H * 2);
        };
        auto flash = [&](unsigned stride) {
            launch(g.kflash, p->qkv, p->bad, p->joined, {stride}, N / 32, 24);
        };
        // Text and image have disjoint slices in each stage. Synchronize
        // only between stages, including before scratch is reused.
        gemm(p->input, 0, p->projected, T, 7680, H);
        gemm(p->input, 1, p->projected, I, 128, H, T * 7680 * 2, T * H * element);
        sync();
        residual(0, N, 0, false);
        unsigned wi = 3;
        for (unsigned block = 0; block < p->doubles; block++, wi += 10) {
            auto both = [&](auto op) {
                sync();
                op(0, T, wi, 0);
                op(T, I, wi + 5, 6);
            };
            both([&](size_t start, size_t m, unsigned, unsigned mod) { norm(start, m, mod); });
            both([&](size_t start, size_t m, unsigned base, unsigned) {
                gemm(p->normalized, base, p->projected, m, H, 3 * H,
                     start * H * 2, start * 3 * H * element);
            });
            both([&](size_t start, size_t m, unsigned base, unsigned) { rope(start, m, base + 1, 3 * H); });
            sync();
            flash(H);
            both([&](size_t start, size_t m, unsigned base, unsigned) {
                gemm(p->joined, base + 2, p->projected, m, H, H, start * H * 2, start * H * element);
            });
            both([&](size_t start, size_t m, unsigned, unsigned mod) { residual(start, m, mod + 2); });
            both([&](size_t start, size_t m, unsigned, unsigned mod) { norm(start, m, mod + 3); });
            both([&](size_t start, size_t m, unsigned base, unsigned) {
                gemm(p->normalized, base + 3, p->projected, m, H, 6 * H,
                     start * H * 2, start * 6 * H * element);
            });
            sync();
            launch(g.kgate, p->projected, p->bad, p->qkv, {6 * H, 0, 3 * H, 0}, 3 * H / 1024, N);
            both([&](size_t start, size_t m, unsigned base, unsigned) {
                gemm(p->qkv, base + 4, p->projected, m, 3 * H, H, start * 3 * H * 2, start * H * element);
            });
            both([&](size_t start, size_t m, unsigned, unsigned mod) { residual(start, m, mod + 5); });
        }
        for (unsigned block = 0; block < p->singles; block++, wi += 3) {
            sync();
            norm(0, N, 12);
            sync();
            gemm(p->normalized, wi, p->projected, N, H, 9 * H);
            sync();
            rope(0, N, wi + 1, 9 * H);
            sync();
            flash(4 * H);
            launch(g.kgate, p->projected, p->bad, p->joined, {9 * H, 3 * H, 4 * H, H}, 3 * H / 1024, N);
            sync();
            gemm(p->joined, wi + 2, p->projected, N, 4 * H, H);
            sync();
            residual(0, N, 14);
        }
        sync();
        norm(T, I, 15);
        sync();
        gemm(p->normalized, 2, p->projected, I, H, 128, T * H * 2);
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted || *bad)
            return false;
        if (p->relaxed) {
            auto src = static_cast<const __fp16 *>(p->projected.contents);
            for (size_t i = 0; i < I * 128; ++i) {
                output[i] = src[i];
                if (!__builtin_isfinite(output[i]))
                    return false;
            }
        } else {
            memcpy(output, p->projected.contents, I * 128 * 4);
        }
        return true;
    }
}
