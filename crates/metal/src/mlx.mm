#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <memory>
#include <vector>

namespace {
using Buffer = id<MTLBuffer>;
struct Params {
    unsigned h, q, k, d, f, pos, window;
    float eps, scale;
};
struct Config {
    Params p;
    unsigned layers, vocab, capacity, bits, group, tied, qknorm;
};
struct Tensor {
    const void *data;
    size_t bytes;
    unsigned bf;
};
struct Matrix {
    Buffer w, s, b, bias;
    unsigned format;
};
struct Layer {
    Buffer input, post, qnorm, knorm, keys, values;
    Matrix q, k, v, o, gate, up, down;
};
enum Op { Embed, Gemv, Verify, Gemm, Norm, Rope, Attention, Add, Swi, Winner, Count };
constexpr unsigned Batch = 128;
struct Graph {
    Config cfg;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pipe[Count] = {};
    std::vector<Layer> layers;
    Matrix embed, head;
    Buffer norm, freq, ids, x, z, q, k, v, att, gate, up, logits, winner;
    size_t budget = 0;
    bool valid = true;

    Buffer alloc(size_t bytes, const void *src = nullptr) {
        if (!valid || bytes > budget || bytes > dev.maxBufferLength) {
            valid = false;
            return nil;
        }
        budget -= bytes;
        Buffer buf = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!buf)
            valid = false;
        else if (src)
            memcpy(buf.contents, src, bytes);
        return buf;
    }
    bool open(const char *source, const Tensor *t) {
        queue = [dev newCommandQueue];
        if (!queue)
            return false;
        budget = dev.recommendedMaxWorkingSetSize * 3 / 4;
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.mathMode = MTLMathModeSafe;
        options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        options.preprocessorMacros = @{@"BITS" : @(cfg.bits), @"GROUP" : @(cfg.group)};
        NSError *error = nil;
        auto lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:source]
                                     options:options
                                       error:&error];
        NSArray *names = @[
            @"embedding", @"gemv", @"verify_rows", @"gemm", @"rms", @"rope", @"attention", @"residual",
            @"swiglu", @"winner"
        ];
        for (unsigned i = 0; i < Count; i++) {
            auto fn = [lib newFunctionWithName:names[i]];
            if (fn)
                pipe[i] = [dev newComputePipelineStateWithFunction:fn error:&error];
            if (pipe[i].threadExecutionWidth != 32 ||
                pipe[i].maxTotalThreadsPerThreadgroup < (i == Attention ? 256 : 128)) {
                NSLog(@"MLX Metal pipeline %@ failed: %@", names[i], error);
                return false;
            }
        }
        auto next = [&]() {
            auto a = *t++;
            return alloc(a.bytes, a.data);
        };
        auto matrix = [&]() {
            unsigned fmt = t[1].bf | (t[2].bf << 1);
            return Matrix{next(), next(), next(), next(), fmt};
        };
        auto p = cfg.p;
        freq = next();
        norm = next();
        embed = matrix();
        head = cfg.tied ? embed : matrix();
        layers.resize(cfg.layers);
        for (auto &l : layers) {
            l.input = next();
            l.post = next();
            if (cfg.qknorm) {
                l.qnorm = next();
                l.knorm = next();
            }
            l.q = matrix();
            l.k = matrix();
            l.v = matrix();
            l.o = matrix();
            l.gate = matrix();
            l.up = matrix();
            l.down = matrix();
            l.keys = alloc(size_t(cfg.capacity) * p.k * 4);
            l.values = alloc(size_t(cfg.capacity) * p.k * 4);
        }
        ids = alloc(Batch * 4);
        x = alloc(Batch * p.h * 4);
        z = alloc(Batch * p.h * 4);
        q = alloc(Batch * p.q * 4);
        att = alloc(Batch * p.q * 4);
        k = alloc(Batch * p.k * 4);
        v = alloc(Batch * p.k * 4);
        gate = alloc(Batch * p.f * 4);
        up = alloc(Batch * p.f * 4);
        logits = alloc(16 * cfg.vocab * 4);
        winner = alloc(4);
        return valid;
    }

    void project(id<MTLComputeCommandEncoder> enc, const Matrix &a, Buffer src, Buffer dst, unsigned in,
                 unsigned out, unsigned count, unsigned offset = 0, bool probeTile = false) {
        // The diagnostic can compare short tiles without changing strict KV.
        bool tile = (count > 16 || (probeTile && count >= 4)) && out % 32 == 0;
        [enc setComputePipelineState:pipe[tile ? Gemm : (count == 1 ? Gemv : Verify)]];
        [enc setBuffer:a.w offset:0 atIndex:0];
        [enc setBuffer:a.s offset:0 atIndex:1];
        [enc setBuffer:a.b offset:0 atIndex:2];
        [enc setBuffer:src offset:0 atIndex:3];
        [enc setBuffer:dst offset:0 atIndex:4];
        if (offset)
            [enc setBufferOffset:offset * 4 atIndex:3];
        unsigned shape[] = {in, out, count, a.format};
        [enc setBytes:shape length:sizeof(shape) atIndex:5];
        [enc setBuffer:a.bias offset:0 atIndex:6];
        // One group per full eight rows, then up to two four-row groups.
        unsigned groups = count / 8 + (count % 8 + 3) / 4;
        MTLSize grid = tile ? MTLSizeMake(out / 32, (count + 31) / 32, 1)
                            : MTLSizeMake((out + 3) / 4, groups, 1);
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    bool step(const unsigned *tokens, unsigned m, unsigned pos, unsigned rows, float *output,
              unsigned *argmax, float *auditX, float *auditY) {
        auto cmd = [queue commandBuffer];
        auto enc = [cmd computeCommandEncoder];
        if (!enc)
            return false;
        auto p = cfg.p;
        p.pos = pos;
        memcpy(ids.contents, tokens, m * 4);
        auto bind = [&](Op op, std::initializer_list<Buffer> buffers) {
            [enc setComputePipelineState:pipe[op]];
            unsigned i = 0;
            for (Buffer b : buffers)
                [enc setBuffer:b offset:0 atIndex:i++];
        };
        auto dispatch = [&](unsigned count) {
            [enc dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        };
        auto simd = [&](unsigned count) {
            [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        };
        auto rms = [&](Buffer src, Buffer w, Buffer dst, unsigned width, unsigned count) {
            bind(Norm, {src, w, dst});
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc setBytes:&width length:4 atIndex:4];
            simd(count);
        };
        bind(Embed, {embed.w, embed.s, embed.b, ids, x});
        unsigned shape[] = {p.h, cfg.vocab, m, embed.format};
        [enc setBytes:shape length:sizeof(shape) atIndex:5];
        dispatch(m * p.h);
        for (auto &l : layers) {
            rms(x, l.input, z, p.h, m);
            project(enc, l.q, z, q, p.h, p.q, m);
            project(enc, l.k, z, k, p.h, p.k, m);
            project(enc, l.v, z, v, p.h, p.k, m);
            if (cfg.qknorm) {
                rms(q, l.qnorm, q, p.d, m * p.q / p.d);
                rms(k, l.knorm, k, p.d, m * p.k / p.d);
            }
            bind(Rope, {q, k, v, l.keys, l.values, freq});
            [enc setBytes:&p length:sizeof(p) atIndex:6];
            dispatch(m * (p.q + p.k) / 2);
            bind(Attention, {q, l.keys, l.values, att});
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(m * p.q / p.d, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(pos + m <= 64 ? 32 : 256, 1, 1)];
            project(enc, l.o, att, z, p.q, p.h, m);
            bind(Add, {x, z});
            dispatch(m * p.h);
            rms(x, l.post, z, p.h, m);
            project(enc, l.gate, z, gate, p.h, p.f, m);
            project(enc, l.up, z, up, p.h, p.f, m);
            bind(Swi, {gate, up});
            dispatch(m * p.f);
            project(enc, l.down, gate, z, p.f, p.h, m);
            bind(Add, {x, z});
            dispatch(m * p.h);
        }
        if (rows) {
            // The up plane is dead after SwiGLU. Preserve the last down
            // result in z only for an admitted Apple10 audit.
            Buffer headInput=auditX ? up : z;
            rms(x, norm, headInput, p.h, m);
            project(enc, head, headInput, logits, p.h, cfg.vocab, rows, (m - rows) * p.h);
            if (argmax) {
                bind(Winner, {logits, winner});
                [enc setBytes:&cfg.vocab length:4 atIndex:2];
                simd(1);
            }
        }
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted)
            return false;
        if (auditX) {
            memcpy(auditX,gate.contents,size_t(m)*p.f*4);
            memcpy(auditY,z.contents,size_t(m)*p.h*4);
        }
        if (argmax)
            memcpy(argmax, winner.contents, 4);
        else if (rows)
            memcpy(output, logits.contents, rows * cfg.vocab * 4);
        return true;
    }
};
} // namespace

extern "C" void *oxe_mlx_open(const Config *cfg, const Tensor *t, const char *source) {
    @autoreleasepool {
        auto graph = std::make_unique<Graph>();
        graph->cfg = *cfg;
        return graph->open(source, t) ? graph.release() : nullptr;
    }
}
extern "C" bool oxe_mlx_step(Graph *g, const unsigned *tokens, unsigned m, unsigned pos, unsigned rows,
                             float *out, unsigned *argmax, float *auditX, float *auditY) {
    @autoreleasepool {
        if (auditX && (!auditY || m>Batch || g->cfg.p.f<g->cfg.p.h)) return false;
        return g->step(tokens, m, pos, rows, out, argmax, auditX, auditY);
    }
}
extern "C" void oxe_mlx_drop(Graph *g) {
    @autoreleasepool {
        delete g;
    }
}

// Exercise the exact projection encoder in isolation on a small fixture.
extern "C" bool oxe_mlx_test_project(Graph *g, const float *input, float *output, unsigned m, bool tile, double *micros) {
    @autoreleasepool {
        unsigned h = g->cfg.p.h;
        if (!m || m > Batch || g->cfg.vocab != h)
            return false;
        auto cmd = [g->queue commandBuffer];
        auto enc = [cmd computeCommandEncoder];
        if (!enc)
            return false;
        memcpy(g->x.contents, input, m * h * 4);
        unsigned repeat=micros ? 64 : 1;
        for(unsigned i=0;i<repeat;++i)
            g->project(enc, g->embed, g->x, g->z, h, h, m, 0, tile);
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted)
            return false;
        if(micros) *micros=(cmd.GPUEndTime-cmd.GPUStartTime)*1e6/repeat;
        memcpy(output, g->z.contents, m * h * 4);
        return true;
    }
}

// Device-wide allocations attributed to this process, sampled by the reload test.
extern "C" size_t oxe_mlx_allocated_bytes() {
    @autoreleasepool {
        return MTLCreateSystemDefaultDevice().currentAllocatedSize;
    }
}
