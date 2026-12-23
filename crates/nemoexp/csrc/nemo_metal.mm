#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <unistd.h>
#include <unordered_map>
#include <mutex>
#include <memory>
#include <algorithm>

static const char source[] =
#include "nemo.inc"
    ;

struct Backend {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pipeline[21];
};
static Backend gpu;

// Called exactly once through Rust OnceLock. All dispatch state is call-local.
extern "C" bool nemo_metal_init(bool verbose, bool trellis, bool sparseW2, bool spectral) {
    @autoreleasepool {
        gpu.device = MTLCreateSystemDefaultDevice();
        if (@available(macOS 15.0, *)) {
            if (!gpu.device.hasUnifiedMemory ||
                gpu.device.argumentBuffersSupport != MTLArgumentBuffersTier2)
                return false;
        } else
            return false;
        gpu.queue = [gpu.device newCommandQueue];
        if (!gpu.queue)
            return false;
        MTLCompileOptions *opts = [MTLCompileOptions new];
        if (trellis)
            opts.preprocessorMacros = @{@"NEMO_STQ": @1};
        opts.languageVersion = MTLLanguageVersion3_2;
        {
            opts.mathMode = MTLMathModeSafe;
            opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        }
        NSError *error = nil;
        id<MTLLibrary> lib = [gpu.device newLibraryWithSource:@(source) options:opts error:&error];
        NSString *names[] = {@"nemo_up",      @"nemo_oxmx4z_decode_and_moe",
                             @"nemo_unpack",  @"nemo_dense_gemv",
                             @"nemo_lm_head", @"nemo_down",
                             @"nemo_combine", @"nemo_q8", @"nemo_gdp_wy_prefill",
                             @"nemo_stq_project1", @"nemo_stq_sparse1",
                             @"nemo_stq_project2", @"nemo_stq_sparse2",
                             @"nemo_stq_project4", @"nemo_stq_sparse4",
                             @"nemo_stq_project8", @"nemo_stq_sparse8",
                             @"nemo_w2_compact", @"nemo_w2_sparse", @"nemo_up_screen",
                             @"nemo_down_screen"};
        for (unsigned i = 0; i < (spectral ? 21u : 19u); ++i) {
            if (!sparseW2 && (i == 17 || i == 18)) continue;
            if (!trellis && i >= 9 && i < 17) continue;
            id<MTLFunction> fn = [lib newFunctionWithName:names[i]];
            if (fn)
                gpu.pipeline[i] = [gpu.device newComputePipelineStateWithFunction:fn error:&error];
            unsigned threads = i == 1 || i == 4 ? 1024u : 128u;
            if (i >= 10 && i < 17 && i % 2 == 0)
                threads = 512;
            if (!gpu.pipeline[i] || gpu.pipeline[i].threadExecutionWidth != 32 ||
                gpu.pipeline[i].maxTotalThreadsPerThreadgroup < threads) {
                if (verbose)
                    NSLog(@"Nano Metal unavailable at %@ (%@)", names[i], error);
                return false;
            }
        }
        return true;
    }
}

using Buffer = id<MTLBuffer>;
static Buffer shared(const void *ptr, size_t n) {
    const size_t page = getpagesize();
    if (!n || n > gpu.device.maxBufferLength)
        return nil;
    if (!(uintptr_t(ptr) % page) && !(n % page))
        return [gpu.device newBufferWithBytesNoCopy:const_cast<void *>(ptr)
                                             length:n
                                            options:MTLResourceStorageModeShared
                                        deallocator:nil];
    // Never round a borrowed slice out into a neighbouring allocation.
    if (n > 4 * 1024 * 1024)
        return nil;
    return [gpu.device newBufferWithBytes:ptr length:n options:MTLResourceStorageModeShared];
}

// Retain only page-complete allocations. The cache owns each registration
// and releases it before retiring or replacing the backing storage.
extern "C" uintptr_t nemo_metal_map(const void *p, size_t n) {
    @autoreleasepool {
        if (!n || uintptr_t(p) % getpagesize() || n % getpagesize())
            return 0;
        return uintptr_t((__bridge_retained void *)shared(p, n));
    }
}
extern "C" void nemo_metal_unmap(uintptr_t handle) {
    @autoreleasepool {
        (void)(__bridge_transfer Buffer)(void *)handle;
    }
}
struct Image {
    const void *data;
    size_t bytes;
    const void *index;
    float weight;
    uintptr_t mapping;
    uint32_t rowMajor;
    uintptr_t auxiliary;
};
struct Route {
    uint64_t data, index;
    float weight;
    uint32_t reserved;
};
static_assert(sizeof(Route) == 24);

struct Run {
    unsigned op, shape[4];
    const Image *images;
    const void *x;
    size_t nx;
    void *y;
    size_t ny;
    const void *aux;
    size_t na;
    unsigned *ids;
    unsigned sparse, rank;
    float *trace;
};

// Bound retained scratch to one slot. Concurrent submissions and sweeps
// own distinct workspaces until the join, including on early return.
static std::mutex poolLock;
static Buffer spare;
static Buffer acquire(size_t bytes) {
    {
        std::lock_guard<std::mutex> lock(poolLock);
        if (spare && spare.length >= bytes) {
            Buffer result = spare;
            spare = nil;
            return result;
        }
    }
    return [gpu.device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
}

struct Result {
    Buffer out, winners, scratch;
};

static Buffer registeredBuffer(uintptr_t handle, const void *p, size_t n) {
    Buffer mapped = (__bridge Buffer)(void *)handle;
    return mapped && mapped.contents == p && mapped.length >= n ? mapped : shared(p, n);
}

static bool encode(id<MTLCommandBuffer> cb, const Run &run, Result &result, size_t &staging) {
    if (@available(macOS 15.0, *)) {
        const auto &[op, shape, images, x, nx, y, ny, aux, na, ids, sparse, rank, trace] = run;
        if (rank && (op != 0 || shape[0] != 768 || shape[1] != 4096 || shape[3] != 1 ||
                     (rank != 8 && rank != 16) || na != 80 || !gpu.pipeline[19]))
            return false;
        const unsigned rows = shape[1], k = shape[2], m = shape[3];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc)
            return false;
        Buffer out = [gpu.device newBufferWithLength:ny options:MTLResourceStorageModeShared];
        // Both supported widths are multiples of 32 floats. Place hidden
        // activations after the router partials in the same allocation.
        size_t partialBytes = ny * k;
        size_t hiddenBytes = op == 0 ? 4 * rows * k * m : 0;
        Buffer scratch = op < 2 ? acquire(partialBytes + hiddenBytes) : nil;
        bool vectorDown = m >= 4;
        Buffer winners =
            ids ? [gpu.device newBufferWithLength:m * 4 options:MTLResourceStorageModeShared] : nil;
        // Activations are transient and bounded. Copy them even if the
        // allocator happens to return a page-aligned address.
        Buffer input = nx ? [gpu.device newBufferWithBytes:x length:nx options:MTLResourceStorageModeShared] : nil;
        Buffer extra = registeredBuffer(op == 3 ? images->auxiliary : 0, aux, na);
        Buffer weights = nil;
        // Retain indirect resources until completion. Repeated routes
        // in a verify batch share the same mapping.
        std::unordered_map<const void *, Buffer> buffers;

        auto address = [&](const void *p, size_t n, uintptr_t handle) -> uint64_t {
            auto &b = buffers[p];
            if (!b) {
                if (uintptr_t(p) % getpagesize() || n % getpagesize()) {
                    staging += n;
                    if (staging > 64 * 1024 * 1024)
                        return 0;
                }
                b = registeredBuffer(handle, p, n);
                if (b)
                    [enc useResource:b usage:MTLResourceUsageRead];
            }
            return b.gpuAddress;
        };
        if (op == 3) {
            weights = registeredBuffer(images->mapping, images->data, images->bytes);
        } else {
            weights = [gpu.device newBufferWithLength:sizeof(Route) * k * m
                                              options:MTLResourceStorageModeShared];
            auto *r = static_cast<Route *>(weights.contents);
            for (unsigned i = 0; r && i < k * m; ++i) {
                auto &a = images[i];
                vectorDown &= !a.rowMajor;
                const size_t indexBytes = rank ? rows * (8 + rank / 2) : 8192 * 16;
                r[i] = {address(a.data, a.bytes, a.mapping),
                        a.index ? address(a.index, indexBytes, a.auxiliary) : 0,
                        a.weight, a.rowMajor};
                if (!r[i].data || (a.index && !r[i].index)) {
                    weights = nil;
                    break;
                }
            }
        }
        if ((op < 2 && !scratch) || !weights || !out || !extra || (nx && !input) || (ids && !winners)) {
            [enc endEncoding];
            return false;
        }
        bool q8 = op == 3 && k == 2;
        [enc setComputePipelineState:gpu.pipeline[rank ? 19 : q8 ? 7 : op]];
        [enc setBuffer:weights offset:0 atIndex:0];
        if (nx)
            [enc setBuffer:input offset:0 atIndex:1];
        [enc setBuffer:out offset:0 atIndex:2];
        [enc setBytes:shape length:16 atIndex:3];
        [enc setBuffer:extra offset:0 atIndex:4];
        if (op == 3 && (k == 4 || k == 5)) {
            Buffer nz = [gpu.device newBufferWithLength:(shape[0] + 8) * sizeof(uint16_t)
                                                options:MTLResourceStorageModePrivate];
            if (!nz || !gpu.pipeline[17] || !gpu.pipeline[18]) {
                [enc endEncoding];
                return false;
            }
            [enc setBuffer:nz offset:0 atIndex:5];
            [enc setComputePipelineState:gpu.pipeline[17]];
            [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:gpu.pipeline[18]];
            [enc dispatchThreads:MTLSizeMake(rows * 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (op < 2) {
            [enc setBuffer:scratch offset:0 atIndex:5];
            MTLSize group = MTLSizeMake(128, 1, 1);
            if (op == 0) {
                [enc setBuffer:scratch offset:partialBytes atIndex:6];
                if (rank) [enc setBytes:&rank length:4 atIndex:7];
                [enc dispatchThreads:MTLSizeMake(rank ? 4 * rows : rows, m * k, 1) threadsPerThreadgroup:group];
                [enc setComputePipelineState:gpu.pipeline[rank ? 20 : 5]];
                MTLSize down = MTLSizeMake(vectorDown ? shape[0] / 4 : shape[0], m * k, 1);
                [enc dispatchThreads:down
                    threadsPerThreadgroup:MTLSizeMake(vectorDown ? 32 : 128, 1, 1)];
            } else {
                [enc setBytes:&sparse length:4 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(m * k, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
            }
            [enc setComputePipelineState:gpu.pipeline[6]];
            [enc dispatchThreads:MTLSizeMake(shape[0], m, 1) threadsPerThreadgroup:group];
        } else {
            unsigned width = rows * (k < 2 && m == 4 ? 2 : 8);
            if (q8)
                width = m == 4 ? rows / 4 : rows;
            MTLSize grid = op == 2 ? MTLSizeMake(32768, 1, 1) : MTLSizeMake(width, m == 4 ? 1 : m, 1);
            [enc dispatchThreads:grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        if (ids) {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:gpu.pipeline[4]];
            [enc setBuffer:winners offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(m, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
        }
        [enc endEncoding];
        result = {out, winners, scratch};
        return true;
    }
    return false;
}

// The caller owns exactly one ticket per sweep and joins before releasing
// the Run array or any no-copy mapping. Metal retains encoded resources.
struct Submission {
    id<MTLCommandBuffer> cb;
    Result results[28];

    bool submit(const Run *runs, size_t count) {
        if (!count || count > 28)
            return false;
        cb = [gpu.queue commandBuffer];
        if (!cb)
            return false;
        size_t staging = 0;
        for (size_t i = 0; i < count; ++i)
            if (!encode(cb, runs[i], results[i], staging))
                return false;
        [cb commit];
        return true;
    }

    bool complete(const Run *runs, size_t count, double *interval) {
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted)
            return false;
        if (interval) {
            interval[0] = cb.GPUStartTime;
            interval[1] = cb.GPUEndTime;
        }
        for (size_t i = 0; i < count; ++i) {
            const auto &run = runs[i];
            if (run.op == 3) {
                auto **dst = static_cast<float **>(run.y);
                auto *src = static_cast<const float *>(results[i].out.contents);
                for (unsigned t = 0; t < run.shape[3]; ++t)
                    memcpy(dst[t], src + t * run.shape[1], run.shape[1] * sizeof(float));
            } else {
                memcpy(run.y, results[i].out.contents, run.ny);
            }
            if (run.trace && run.op == 0) {
                size_t offset = run.ny * run.shape[2];
                memcpy(run.trace, static_cast<const char *>(results[i].scratch.contents) + offset,
                       4 * run.shape[1] * run.shape[2] * run.shape[3]);
            }
            if (runs[i].ids)
                memcpy(runs[i].ids, results[i].winners.contents, runs[i].shape[3] * 4);
        }
        if (results[0].scratch) {
            std::lock_guard<std::mutex> lock(poolLock);
            if (spare.length < results[0].scratch.length)
                spare = results[0].scratch;
        }
        return true;
    }
};

// Synchronous dense and expert calls retain their stack allocation.
extern "C" bool nemo_metal_run(const Run *runs, size_t count) {
    @autoreleasepool {
        Submission job{};
        return job.submit(runs, count) && job.complete(runs, count, nullptr);
    }
}

extern "C" Submission *nemo_metal_submit(const Run *runs, size_t count) {
    @autoreleasepool {
        std::unique_ptr<Submission> job(new (std::nothrow) Submission{});
        return job && job->submit(runs, count) ? job.release() : nullptr;
    }
}

extern "C" bool nemo_metal_complete(Submission *ticket, const Run *runs, size_t count, double *interval) {
    @autoreleasepool {
        std::unique_ptr<Submission> job(ticket);
        return job->complete(runs, count, interval);
    }
}

// A submission borrows complete page-aligned records from the STQ ring.
// The synchronous join precedes eviction, reuse and unmapping.
struct StqJob {
    size_t offset;
    const void *input, *factors;
    float *output;
    uint32_t rate, m;
    int8_t levels[16];
    uint64_t *zeros;
};
struct Trellis {
    uint64_t offset;
    uint32_t rate, m;
    int8_t levels[16];
    int8_t pairs[128][2];
};
static_assert(sizeof(Trellis) == 288);

// Largest staging layout includes W1 activations and sparse W2 outputs.
extern "C" uintptr_t nemo_metal_stq_scratch() {
    @autoreleasepool {
        return uintptr_t((__bridge_retained void *)[gpu.device
            newBufferWithLength:80 * (768 + 768 / 8 + 4096 * 4 + 768 * 4)
            options:MTLResourceStorageModeShared]);
    }
}

extern "C" bool nemo_metal_stq(uintptr_t handle, uintptr_t workspace,
                               const void *arena, size_t length, const StqJob *jobs,
                               unsigned count, unsigned cols, bool sparse) {
    @autoreleasepool {
        Buffer weights = (__bridge Buffer)(void *)handle;
        if (!weights || weights.contents != arena || weights.length != length ||
            !gpu.pipeline[16] || !count || count > 10 || (cols != 768 && cols != 4096) ||
            (sparse && cols != 768))
            return false;
        unsigned rows = sparse || cols == 4096 ? 768 : 4096;
        unsigned m = 0;
        for (unsigned i = 0; i < count; ++i) {
            if (!jobs[i].m || jobs[i].m > 8 || jobs[i].rate < 4 || jobs[i].rate > 6)
                return false;
            m = std::max(m, jobs[i].m);
        }
        // At most 80 rows. W2 reduces stripes in threadgroup memory.
        size_t slots = count * m;
        size_t n = slots * cols;
        size_t h = slots * 4096 * 4;
        size_t y = slots * rows * 4;
        size_t bytes = n + n / 8 + y + (sparse ? h : 0);
        Buffer scratch = (__bridge Buffer)(void *)workspace;
        if (!scratch || bytes > scratch.length)
            return false;
        auto ptr = (uint8_t *)scratch.contents;
        auto cb = [gpu.queue commandBuffer];
        auto enc = [cb computeCommandEncoder];
        if (!enc)
            return false;
        Trellis desc[10] = {};
        for (unsigned i = 0; i < count; ++i) {
            const auto &job = jobs[i];
            size_t len = 4096 * 12 * (2 + job.rate * 8);
            if (job.offset > weights.length || len > weights.length - job.offset) {
                [enc endEncoding];
                return false;
            }
            desc[i] = {job.offset, job.rate, job.m, {}, {}};
            memcpy(desc[i].levels, job.levels, 16);
            // The low bit of the first symbol becomes the next predecessor.
            for (unsigned k = 0; k < 128; ++k) {
                desc[i].pairs[k][0] = job.levels[(k & 7) | ((k >> 2) & 8)];
                desc[i].pairs[k][1] = job.levels[((k >> 1) & 1) | ((k >> 2) & 6) | ((k >> 3) & 8)];
            }
            memcpy(ptr + i * m * cols, job.input, job.m * cols);
            memcpy(ptr + n + i * m * cols / 8, job.factors, job.m * cols / 8);
        }
        size_t dst = n + n / 8;
        unsigned op = m == 1 ? 9 : m == 2 ? 11 : m <= 4 ? 13 : 15;
        [enc setBytes:desc length:count * sizeof(Trellis) atIndex:0];
        [enc setBuffer:scratch offset:0 atIndex:1];
        [enc setBuffer:scratch offset:n atIndex:2];
        [enc setBuffer:scratch offset:dst atIndex:3];
        [enc setBytes:&cols length:4 atIndex:4];
        [enc setBuffer:weights offset:0 atIndex:5];
        [enc setBytes:&m length:4 atIndex:6];
        [enc setComputePipelineState:gpu.pipeline[op]];
        [enc dispatchThreads:MTLSizeMake((cols == 768 ? 4096 : 768) * 8, 1, count)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (sparse) {
            [enc setBuffer:scratch offset:dst atIndex:1];
            [enc setBuffer:scratch offset:dst + h atIndex:2];
            [enc setBuffer:weights offset:0 atIndex:3];
            [enc setBytes:&m length:4 atIndex:4];
            [enc setComputePipelineState:gpu.pipeline[op + 1]];
            [enc dispatchThreadgroups:MTLSizeMake(6, 1, count)
                threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted)
            return false;
        for (unsigned i = 0; i < count; ++i) {
            if (cols == 768) {
                auto hidden = (const float *)(ptr + dst) + i * m * 4096;
                *jobs[i].zeros = std::count(hidden, hidden + jobs[i].m * 4096, 0.f);
            }
            size_t offset = dst + (sparse ? h : 0);
            memcpy(jobs[i].output, ptr + offset + i * m * rows * 4, jobs[i].m * rows * 4);
        }
        return true;
    }
}

// Stage mutable buffers privately so a failed submission can fall back
// without applying the recurrence twice to a partially updated state.
extern "C" bool nemo_metal_gdp(const float *mixed, const float *ab, float *state,
                               float *out, unsigned rows) {
    @autoreleasepool {
        if (!rows || rows > 4096 || gpu.pipeline[8].maxTotalThreadsPerThreadgroup < 512)
            return false;
        const size_t ns = 24 * 128 * 64 * sizeof(float), ny = rows * 24 * 64 * sizeof(float);
        auto copy = [](const float *p, size_t n) {
            return [gpu.device newBufferWithBytes:p length:n options:MTLResourceStorageModeShared];
        };
        size_t nx = rows * 16896 * sizeof(float);
        Buffer x = shared(mixed, nx);
        if (!x) x = copy(mixed, nx);
        Buffer gates = copy(ab, rows * 96 * sizeof(float)), s = copy(state, ns);
        Buffer y = [gpu.device newBufferWithLength:ny options:MTLResourceStorageModeShared];
        if (!x || !gates || !s || !y) return false;
        auto cmd = [gpu.queue commandBuffer];
        auto enc = [cmd computeCommandEncoder];
        if (!enc) return false;
        [enc setComputePipelineState:gpu.pipeline[8]];
        [enc setBuffer:x offset:0 atIndex:0];
        [enc setBuffer:gates offset:0 atIndex:1];
        [enc setBuffer:s offset:0 atIndex:2];
        [enc setBuffer:y offset:0 atIndex:3];
        [enc setBytes:&rows length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(24,1,1) threadsPerThreadgroup:MTLSizeMake(512,1,1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return false;
        memcpy(state, s.contents, ns);
        memcpy(out, y.contents, ny);
        return true;
    }
}
