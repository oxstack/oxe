#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <new>

using Buffer = id<MTLBuffer>;
using Command = id<MTLCommandBuffer>;
using Pipeline = id<MTLComputePipelineState>;
using Encoder = id<MTLComputeCommandEncoder>;

struct Slot {
    Buffer x, initial, codes, fit;
    Command command;
    unsigned start, rows;
};

struct Context {
    Slot slots[2];
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    Pipeline pack, rotate, fwht, ordered, rotateHidden, high[4], low[3][4], down[3][4];
    Buffer input, rotated;

    Buffer alloc(size_t bytes) {
        return [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    }
};

extern "C" Context *oxq_create(const char *source) {
    @autoreleasepool {
        auto c = new (std::nothrow) Context{};
        if (!c)
            return nullptr;
        c->device = MTLCreateSystemDefaultDevice();
        c->queue = [c->device newCommandQueue];
        NSError *error = nil;
        auto options = [MTLCompileOptions new];
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        if (@available(macOS 15.0, *))
            options.mathMode = MTLMathModeSafe;
        else
#endif
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            options.fastMathEnabled = NO;
#pragma clang diagnostic pop
        auto lib = [c->device newLibraryWithSource:[NSString stringWithUTF8String:source]
                                           options:options
                                             error:&error];
        if (!lib || !c->queue) {
            if (error)
                NSLog(@"%@", error);
            delete c;
            return nullptr;
        }
        auto pipeline = [&](NSString *name, unsigned threads) -> Pipeline {
            auto fn = [lib newFunctionWithName:name];
            if (!fn)
                return nil;
            auto p = [c->device newComputePipelineStateWithFunction:fn error:&error];
            return p.threadExecutionWidth == 32 && p.maxTotalThreadsPerThreadgroup >= threads ? p
                                                                                              : nil;
        };
        c->pack = pipeline(@"oxq2h_pack", 128);
        c->rotate = pipeline(@"rotate", 32);
        c->fwht = pipeline(@"fwht", 256);
        c->ordered = pipeline(@"ordered", 128);
        c->rotateHidden = pipeline(@"rotate_hidden", 32);
        c->input = c->alloc(8 * 5120 * 4);
        c->rotated = c->alloc(8 * 5120 * 4);
        bool ok = c->pack && c->rotate && c->fwht && c->ordered && c->rotateHidden && c->input &&
                  c->rotated;
        for (unsigned i = 0; i < 4 && ok; i++) {
            c->high[i] = pipeline([NSString stringWithFormat:@"high%u", 1u << i], 256);
            ok = c->high[i] != nil;
            for (unsigned j = 0; j < 3 && ok; j++) {
                c->low[j][i] = pipeline([NSString stringWithFormat:@"low%u%u", j, 1u << i], 256);
                c->down[j][i] = pipeline([NSString stringWithFormat:@"down%u%u", j, 1u << i], 128);
                ok = c->low[j][i] && c->down[j][i];
            }
        }
        if (!ok) {
            delete c;
            return nullptr;
        }
        return c;
    }
}

extern "C" void oxq_destroy(Context *c) {
    @autoreleasepool {
        delete c;
    }
}

static void dispatch(Encoder e, Pipeline p, unsigned count, unsigned threads, unsigned batch = 1) {
    [e setComputePipelineState:p];
    [e dispatchThreadgroups:MTLSizeMake(count, batch, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
}

// Each slot owns its input and output until completion. No borrowed host
// pointer escapes this call, even when the other command fails.
extern "C" bool oxq_pack(Context *c, const float *weights, const unsigned *ids, unsigned k,
                         unsigned n, bool down, bool q4, const float *gains, unsigned char *dst) {
    @autoreleasepool {
        constexpr unsigned batch = 512;
        unsigned width = down ? n : k, total = down ? k : n;
        unsigned blocks = (width + 15) / 16, len = blocks * (q4 ? 8 : 3);
        unsigned pitch = (len + 15) & ~15u;
        // Grow lazily and reuse across projections. At most two slots
        // of 512 x 4096 FP32 inputs and 512 x 2048 code bytes each.
        auto &slots = c->slots;
        for (auto &s : slots) {
            if (s.command) {
                [s.command waitUntilCompleted];
                s.command = nil;
            }
            if (s.x.length < batch * blocks * 64)
                s.x = c->alloc(batch * blocks * 64);
            if (s.initial.length < batch * 4)
                s.initial = c->alloc(batch * 4);
            if (s.codes.length < batch * pitch)
                s.codes = c->alloc(batch * pitch);
            if (s.fit.length < batch * 4)
                s.fit = c->alloc(batch * 4);
            if (!s.x || !s.initial || !s.codes || !s.fit)
                return false;
        }
        auto drain = [&](Slot &s) {
            if (!s.command)
                return true;
            [s.command waitUntilCompleted];
            if (s.command.status != MTLCommandBufferStatusCompleted)
                return false;
            for (unsigned i = 0; i < s.rows; i++) {
                auto row = dst + (s.start + i) * (len + 4);
                float fit = ((float *)s.fit.contents)[i];
                if (!std::isfinite(fit))
                    return false;
                memcpy(row, &fit, 4);
                memcpy(row + 4, (char *)s.codes.contents + i * pitch, len);
            }
            s.command = nil;
            return true;
        };
        for (unsigned r = 0; r < total; r += batch) {
            @autoreleasepool {
                auto &s = slots[(r / batch) % 2];
                if (!drain(s))
                    return false;
                s.start = r;
                s.rows = std::min(batch, total - r);
                auto input = (float *)s.x.contents;
                auto initial = (float *)s.initial.contents;
                unsigned rows = s.rows;
                // Independent row stripes retain the CPU accumulation order.
                dispatch_apply((rows + 31) / 32, DISPATCH_APPLY_AUTO, ^(size_t stripe) {
                  unsigned begin = stripe * 32, end = std::min(begin + 32, rows);
                  if (down) {
                      for (unsigned j = 0; j < width; j++) {
                          auto src = weights + ids[j] * k + r;
                          for (unsigned i = begin; i < end; i++)
                              input[i * blocks * 16 + j] = gains ? src[i] / gains[j] : src[i];
                      }
                  }
                  for (unsigned i = begin; i < end; i++) {
                      float *x = input + i * blocks * 16;
                      if (!down)
                          memcpy(x, weights + ids[r + i] * k, width * 4);
                      std::fill(x + width, x + blocks * 16, 0.f);
                      if (gains)
                          continue;
                      float energy = 0;
                      for (unsigned j = 0; j < width; j++)
                          energy += x[j] * x[j];
                      initial[i] =
                          std::max(std::sqrt(energy / width) / (q4 ? 2.8f : 85.f), FLT_MIN);
                  }
                });
                for (unsigned i = 0; i < rows; i++)
                    if (!gains && !std::isfinite(initial[i]))
                        return false;
                s.command = [c->queue commandBuffer];
                auto e = [s.command computeCommandEncoder];
                if (!e) {
                    s.command = nil;
                    return false;
                }
                [e setBuffer:s.x offset:0 atIndex:0];
                if (gains) {
                    unsigned layout[] = {blocks, blocks};
                    [e setBytes:layout length:sizeof(layout) atIndex:1];
                    dispatch(e, c->fwht, rows, 256);
                }
                [e setBuffer:s.initial offset:0 atIndex:1];
                [e setBuffer:s.codes offset:0 atIndex:2];
                [e setBuffer:s.fit offset:0 atIndex:3];
                unsigned args[] = {blocks, gains ? 2u : unsigned(q4)};
                [e setBytes:args length:sizeof(args) atIndex:4];
                dispatch(e, c->pack, s.rows, 128);
                [e endEncoding];
                [s.command commit];
            }
        }
        return drain(slots[0]) && drain(slots[1]);
    }
}

struct Shape {
    unsigned k, hi, lo, gated, coding;
};
struct Resident {
    Shape shape;
    unsigned count;
    Buffer hidden[2], output;
    Buffer up[2], down[2], us[2], ds[2];
};

// Rust supplies validated expert payloads with both rate groups present.
extern "C" Resident *oxq_load(Context *c, Shape s, const unsigned char *const *sources,
                              unsigned count) {
    @autoreleasepool {
        auto w = new (std::nothrow) Resident{};
        if (!w)
            return nullptr;
        w->shape = s;
        w->count = count;
        // Count padding and scratch against the resident allocation limit.
        size_t budget = 256u << 20;
        auto reserve = [&](size_t bytes) -> Buffer {
            if (bytes > budget)
                return nil;
            budget -= bytes;
            return c->alloc(bytes);
        };
        w->output = reserve(count * s.k * 8 * 4);
        if (!w->output) {
            delete w;
            return nullptr;
        }
        for (unsigned g = 0; g < 2; g++) {
            unsigned n = g ? s.lo : s.hi;
            unsigned span = g ? 80 : 32;
            w->hidden[g] = reserve(size_t(count) * ((n + span - 1) / span) * span * 8 * 4);
            if (!w->hidden[g]) {
                delete w;
                return nullptr;
            }
            for (bool down : {false, true}) {
                unsigned rows = down ? s.k : n * (1 + s.gated);
                unsigned blocks = ((down ? n : s.k) + 15) / 16;
                unsigned len = blocks * (g ? 3 : 8), chunk = g ? 15 : 16;
                unsigned cols = (len + chunk - 1) / chunk;
                if (!down)
                    cols = (cols + 15) / 16 * 16;
                Buffer data = reserve(size_t(count) * rows * cols * 16),
                       scales = reserve(size_t(count) * rows * 4);
                if (!data || !scales) {
                    delete w;
                    return nullptr;
                }
                (down ? w->down : w->up)[g] = data;
                (down ? w->ds : w->us)[g] = scales;
                for (unsigned b = 0; b < count; b++) {
                    unsigned highBytes =
                        s.hi * (1 + s.gated) * (4 + s.k / 2) + s.k * (4 + ((s.hi + 15) / 16) * 8);
                    auto src = sources[b] + (g ? highBytes : 0);
                    if (down)
                        src += n * (1 + s.gated) * (4 + s.k / 16 * (g ? 3 : 8));
                    auto base = (char *)data.contents + b * rows * cols * 16;
                    memset(base, g ? 0 : 0x88, rows * cols * 16);
                    auto values = (char *)scales.contents + b * rows * 4;
                    for (unsigned i = 0; i < rows; i++, src += 4 + len) {
                        memcpy(values + i * 4, src, 4);
                        if (!down) {
                            // The 16 lanes read adjacent uint4s. Block j belongs
                            // to lane j%16 within each stripe of 16*per blocks.
                            unsigned size = g ? 3 : 8, per = chunk / size;
                            for (unsigned j = 0; j < blocks; j++) {
                                unsigned col = j / (16 * per) * 16 + j % 16;
                                memcpy(base + 16 * (i * cols + col) + size * ((j / 16) % per),
                                       src + 4 + size * j, size);
                            }
                            continue;
                        }
                        for (unsigned j = 0; j < cols; j++) {
                            unsigned at = j * rows + i;
                            memcpy(base + 16 * at, src + 4 + chunk * j,
                                   std::min(chunk, len - chunk * j));
                        }
                    }
                }
            }
        }
        return w;
    }
}

extern "C" void oxq_unload(Resident *w) {
    @autoreleasepool {
        delete w;
    }
}

static double run(Context *c, Resident *w, const float *x, unsigned tokens, bool exact, float *out,
                  unsigned outputTokens) {
    @autoreleasepool {
        // Pad the parallel path to a specialized width, then strip the
        // extra tokens independently for each expert on readback.
        unsigned lg = 0;
        while ((1u << lg) < tokens)
            ++lg;
        double firstSeconds = 0;
        unsigned m = exact ? tokens : 1u << lg, k = w->shape.k, pitch = (k + 2559) / 2560 * 2560;
        for (unsigned i = 0; i < m; i++) {
            auto row = (float *)(w->shape.coding ? c->rotated : c->input).contents + i * pitch;
            memcpy(row, x + (i % tokens) * k, k * 4);
            memset(row + k, 0, (pitch - k) * 4);
        }
        Command cmd = [c->queue commandBuffer];
        auto e = [cmd computeCommandEncoder];
        if (!e)
            return -1;
        if (w->shape.coding) {
            unsigned args[] = {k / 16, pitch / 16};
            [e setBuffer:c->rotated offset:0 atIndex:0];
            [e setBytes:args length:sizeof(args) atIndex:1];
            dispatch(e, c->fwht, m, 256);
        } else {
            [e setBuffer:c->input offset:0 atIndex:0];
            [e setBuffer:c->rotated offset:0 atIndex:1];
            [e setComputePipelineState:c->rotate];
            [e dispatchThreads:MTLSizeMake(m * pitch / 16, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        {
            auto s = w->shape;
            auto hiddenPitch = [&](unsigned g) {
                unsigned span = g ? 80 : 32;
                return ((g ? s.lo : s.hi) + span - 1) / span * span;
            };
            auto ordered = [&](Encoder enc, unsigned g, bool down) {
                unsigned n = g ? s.lo : s.hi;
                unsigned args[] = {
                    k, n, s.gated, s.coding, g, down, m, pitch, w->count * m * hiddenPitch(g)};
                [enc setBuffer:(down ? w->down[g] : w->up[g]) offset:0 atIndex:0];
                [enc setBuffer:(down ? w->ds[g] : w->us[g]) offset:0 atIndex:1];
                [enc setBuffer:(down ? w->hidden[g] : c->rotated) offset:0 atIndex:2];
                [enc setBuffer:(down ? w->output : w->hidden[g]) offset:0 atIndex:3];
                [enc setBytes:args length:sizeof(args) atIndex:4];
                unsigned rows = down ? k : std::max(hiddenPitch(g), n * (1 + s.gated));
                dispatch(enc, c->ordered, (rows + 127) / 128, 128, w->count * m);
            };
            for (unsigned g = 0; g < 2; g++) {
                if (exact) {
                    ordered(e, g, false);
                    continue;
                }
                [e setBuffer:w->up[g] offset:0 atIndex:0];
                [e setBuffer:w->us[g] offset:0 atIndex:1];
                [e setBuffer:c->rotated offset:0 atIndex:2];
                [e setBuffer:w->hidden[g] offset:0 atIndex:3];
                [e setBytes:&s length:sizeof(s) atIndex:4];
                dispatch(e, g ? c->low[s.coding][lg] : c->high[lg], ((g ? s.lo : s.hi) + 15) / 16,
                         256, w->count);
            }
            // Metal exp and the host expf differ by ulps. Only the ordered
            // SwiGLU path synchronizes here for the scalar activation.
            if (exact && s.gated) {
                [e endEncoding];
                [cmd commit];
                [cmd waitUntilCompleted];
                if (cmd.status != MTLCommandBufferStatusCompleted)
                    return -1;
                firstSeconds = cmd.GPUEndTime - cmd.GPUStartTime;
                for (unsigned g = 0; g < 2; g++) {
                    unsigned stride = hiddenPitch(g);
                    auto gate = (float *)w->hidden[g].contents;
                    auto up = gate + w->count * m * stride;
                    for (unsigned t = 0; t < w->count * m; t++) {
                        for (unsigned i = 0; i < (g ? s.lo : s.hi); i++) {
                            unsigned j = t * stride + i;
                            float v = gate[j];
                            gate[j] = (v / (1.f + std::exp(-v))) * up[j];
                        }
                    }
                }
                cmd = [c->queue commandBuffer];
                e = [cmd computeCommandEncoder];
                if (!e)
                    return -1;
            }
            if (s.coding || exact) {
                for (unsigned g = 0; g < 2; g++) {
                    unsigned n = g ? s.lo : s.hi;
                    unsigned args[] = {(n + 15) / 16, hiddenPitch(g) / 16};
                    [e setBuffer:w->hidden[g] offset:0 atIndex:0];
                    if (!s.coding) {
                        [e setComputePipelineState:c->rotateHidden];
                        [e dispatchThreads:MTLSizeMake(w->count * m * args[1], 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        continue;
                    }
                    [e setBytes:args length:sizeof(args) atIndex:1];
                    dispatch(e, c->fwht, w->count * m, 256);
                }
            }
            if (exact) {
                ordered(e, 0, true);
                ordered(e, 1, true);
            } else {
                for (unsigned g = 0; g < 2; g++) {
                    [e setBuffer:w->down[g] offset:0 atIndex:g];
                    [e setBuffer:w->ds[g] offset:0 atIndex:2 + g];
                    [e setBuffer:w->hidden[g] offset:0 atIndex:4 + g];
                }
                [e setBuffer:w->output offset:0 atIndex:6];
                [e setBytes:&s length:sizeof(s) atIndex:7];
                dispatch(e, c->down[s.coding][lg], k / 32, 128, w->count);
            }
        }
        [e endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted)
            return -1;
        for (unsigned b = 0; b < w->count; b++)
            memcpy(out + b * outputTokens * k, (float *)w->output.contents + b * m * k,
                   tokens * k * 4);
        return firstSeconds + (cmd.GPUEndTime - cmd.GPUStartTime);
    }
}

extern "C" double oxq_run(Context *c, Resident *w, const float *x, unsigned tokens, bool exact,
                          float *out) {
    // Ordered SwiGLU needs separate gate and up planes. Split wider calls
    // so both fit in the original eight-token hidden allocation.
    if (exact && w->shape.gated && tokens > 4) {
        double first = run(c, w, x, 4, true, out, tokens);
        if (first < 0)
            return -1;
        unsigned offset = 4 * w->shape.k;
        double second = run(c, w, x + offset, tokens - 4, true, out + offset, tokens);
        return second < 0 ? -1 : first + second;
    }
    return run(c, w, x, tokens, exact, out, tokens);
}
