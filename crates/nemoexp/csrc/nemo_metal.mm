#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <unistd.h>
#include <unordered_map>
#include <mutex>
#include <memory>
#include <algorithm>
#include <chrono>

static const char source[] =
#include "nemo.inc"
    ;

struct Backend {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pipeline[22];
    id<MTLComputePipelineState> stepTopK, residual, bucketUp;
};
static Backend gpu;

// Single-threaded benchmark counters, independent of overlapping callers.
static thread_local size_t commits, growths;
extern "C" size_t nemo_metal_commits() { return commits; }
extern "C" size_t nemo_metal_growths() { return growths; }

// Called exactly once through Rust OnceLock.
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
                             @"nemo_w2_compact", @"nemo_w2_sparse", @"nemo_gdp_recurrent",
                             @"nemo_up_screen", @"nemo_down_screen"};
        for (unsigned i = 0; i < (spectral ? 22u : 20u); ++i) {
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
        auto optional = [&](NSString *name) -> id<MTLComputePipelineState> {
            auto fn = [lib newFunctionWithName:name];
            return fn ? [gpu.device newComputePipelineStateWithFunction:fn error:nullptr] : nil;
        };
        auto bucket = std::getenv("OXE_NEMO_METAL_BUCKETS");
        if (bucket && !strcmp(bucket,"1")) {
            gpu.bucketUp = optional(@"nemo_bucket_up");
            if (!gpu.bucketUp || gpu.bucketUp.maxTotalThreadsPerThreadgroup < 128) return false;
        }
        gpu.stepTopK = optional(@"nemo_step_topk");
        gpu.residual = optional(@"nemo_residual");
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

// A submission owns its workspace until completion AND host copy-out.
// Separate slots keep async expert work independent of dense mixer calls.
// Contended calls get private storage and never wait for the owner.
struct Result {
    Buffer out, winners, input, routes, extra;
};

struct Workspace {
    Result results[28];
    Buffer temporary;
    size_t capacity = 0;

    Buffer reserve(Buffer __strong &slot, size_t bytes, const void *src = nullptr) {
        if (!bytes) return nil;
        if (slot.length < bytes) {
            if (bytes > gpu.device.maxBufferLength) return nil;
            Buffer next = [gpu.device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            if (!next) return nil;
            ++growths;
            capacity += next.allocatedSize;
            capacity -= slot.allocatedSize;
            slot = next;
        }
        if (src) memcpy(slot.contents, src, bytes);
        return slot;
    }
};

enum class Slot { Dense, Experts, GDP };
static std::mutex poolLock;
static std::unique_ptr<Workspace> pool[3];

struct Lease {
    const Slot slot;
    std::unique_ptr<Workspace> work;
    explicit Lease(Slot s) : slot(s) {
        {
            std::lock_guard<std::mutex> lock(poolLock);
            work = std::move(pool[size_t(slot)]);
        }
        if (!work) work.reset(new (std::nothrow) Workspace{});
    }
    ~Lease() {
        // Large offline sweeps may exceed the retained decode budget.
        if (!work || work->capacity > 64 * 1024 * 1024) return;
        std::lock_guard<std::mutex> lock(poolLock);
        auto &idle = pool[size_t(slot)];
        if (!idle || idle->capacity < work->capacity) idle.swap(work);
    }
};

static Buffer registeredBuffer(uintptr_t handle, const void *p, size_t n) {
    Buffer mapped = (__bridge Buffer)(void *)handle;
    return mapped && mapped.contents == p && mapped.length >= n ? mapped : shared(p, n);
}

static bool encode(id<MTLCommandBuffer> cb, const Run &run, Workspace &ws, Result &result, size_t &staging) {
    if (@available(macOS 15.0, *)) {
        const auto &[op, shape, images, x, nx, y, ny, aux, na, ids, sparse, rank, trace] = run;
        if (rank && (op != 0 || shape[0] != 768 || shape[1] != 4096 || shape[3] != 1 ||
                     (rank != 8 && rank != 16) || na != 80 || !gpu.pipeline[20] ||
                     !gpu.pipeline[21]))
            return false;
        if ((sparse || rank) && (shape[0] % 32 != 0))
            return false;
        const unsigned rows = shape[1], k = shape[2], m = shape[3];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc)
            return false;
        Buffer out = ws.reserve(result.out, ny);
        // Both supported widths are multiples of 32 floats. Place hidden
        // activations after the router partials in the same allocation.
        size_t partialBytes = ny * k;
        size_t hiddenBytes = op == 0 ? size_t(4) * rows * k * m : 0;
        Buffer scratch = op < 2 ? ws.reserve(ws.temporary, partialBytes + hiddenBytes) : nil;
        bool vectorDown = m >= 4;
        Buffer winners =
            ids ? ws.reserve(result.winners, m * 4) : nil;
        // Activations are transient and bounded. Copy them even if the
        // allocator happens to return a page-aligned address.
        Buffer input = ws.reserve(result.input, nx, x);
        Buffer extra = op == 3 && images->auxiliary
            ? registeredBuffer(images->auxiliary, aux, na)
            : (na <= 4 * 1024 * 1024 ? ws.reserve(result.extra, na, aux) : shared(aux, na));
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
            weights = ws.reserve(result.routes, sizeof(Route) * k * m);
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
        [enc setComputePipelineState:gpu.pipeline[rank ? 20 : q8 ? 7 : op]];
        [enc setBuffer:weights offset:0 atIndex:0];
        if (nx)
            [enc setBuffer:input offset:0 atIndex:1];
        [enc setBuffer:out offset:0 atIndex:2];
        [enc setBytes:shape length:16 atIndex:3];
        [enc setBuffer:extra offset:0 atIndex:4];
        if (op == 3 && (k == 4 || k == 5)) {
            Buffer nz = ws.reserve(ws.temporary, (shape[0] + 8) * sizeof(uint16_t));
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
                // Group up to four routes sharing the same raw image. Keep
                // original indices for hidden, down and ordered combine.
                if (!rank && gpu.bucketUp && m >= 4 && m <= 16 && k > 0 && k <= 10) {
                    struct Panel { unsigned slot[4]; };
                    Panel panels[160];
                    unsigned count = 0;
                    auto *routes = static_cast<const Route *>(weights.contents);
                    for (unsigned i = 0; i < k*m; ++i) {
                        unsigned j = 0;
                        while (j < count && (panels[j].slot[3] != UINT_MAX ||
                               routes[panels[j].slot[0]].data != routes[i].data)) ++j;
                        if (j == count) panels[count++] = {{i,UINT_MAX,UINT_MAX,UINT_MAX}};
                        else {
                            auto &slots = panels[j].slot;
                            *std::find(slots+1, slots+4, UINT_MAX) = i;
                        }
                    }
                    [enc setComputePipelineState:gpu.bucketUp];
                    [enc setBytes:panels length:count*sizeof(Panel) atIndex:7];
                    [enc dispatchThreads:MTLSizeMake(rows,count,1) threadsPerThreadgroup:group];
                } else {
                    if (rank) [enc setBytes:&rank length:4 atIndex:7];
                    [enc dispatchThreads:MTLSizeMake(rank ? 4 * rows : rows, m * k, 1) threadsPerThreadgroup:group];
                }
                [enc setComputePipelineState:gpu.pipeline[rank ? 21 : 5]];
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
        return true;
    }
    return false;
}

// Retaining command buffers own their encoded resources. The completion
// block owns only the signal, never a Rust pointer or the command buffer.
// The scope must drain even on unwind before releasing no-copy mappings.
struct Completion {
    Completion() = default;
    Completion(const Completion&) = delete;
    Completion& operator=(const Completion&) = delete;

    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    bool pending = false;

    bool submit(id<MTLCommandBuffer> cb) {
        if (!cb || !done) return false;
        auto signal = done;
        [cb addCompletedHandler:^(id<MTLCommandBuffer>) {
            dispatch_semaphore_signal(signal);
        }];
        pending = true;
        [cb commit];
        ++commits;
        return true;
    }

    void drain() {
        if (pending) dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
        pending = false;
    }
    ~Completion() { drain(); }
};

// Two dependency boundaries: routing before the expert lookup, and
// residual merge after the CPU's exact tanhf and normalization.
extern "C" bool nemo_metal_stage(const Run *runs, const unsigned *keys,
                                  unsigned experts, unsigned k, unsigned *ids) {
    @autoreleasepool {
        Lease lease(Slot::Dense);
        if (!lease.work) return false;
        auto &ws = *lease.work;
        auto cb = [gpu.queue commandBuffer];
        if (!cb) return false;
        unsigned m = runs[0].shape[3];
        size_t staging = 0;
        for (unsigned i = 0; i < (keys ? 1u : 2u); ++i)
            if (!encode(cb, runs[i], ws, ws.results[i], staging)) return false;
        auto enc = [cb computeCommandEncoder];
        if (!enc) return false;
        auto &r = ws.results[0];
        if (keys) {
            Buffer scores = ws.reserve(r.routes, m * experts * 4, keys);
            Buffer ranks = ws.reserve(r.winners, m * k * 4);
            if (!scores || !ranks || gpu.stepTopK.threadExecutionWidth != 32) {
                [enc endEncoding];
                return false;
            }
            unsigned shape[] = {experts,m,k,0};
            [enc setComputePipelineState:gpu.stepTopK];
            [enc setBuffer:scores offset:0 atIndex:0];
            [enc setBuffer:ranks offset:0 atIndex:1];
            [enc setBytes:shape length:sizeof(shape) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(m,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        } else {
            if (!gpu.residual) {
                [enc endEncoding];
                return false;
            }
            [enc setComputePipelineState:gpu.residual];
            [enc setBuffer:r.out offset:0 atIndex:0];
            [enc setBuffer:ws.results[1].out offset:0 atIndex:1];
            [enc dispatchThreads:MTLSizeMake(runs[0].ny/4,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        }
        [enc endEncoding];
        Completion completion;
        if (!completion.submit(cb)) return false;
        completion.drain();
        if (cb.status != MTLCommandBufferStatusCompleted) return false;
        memcpy(runs[0].y, r.out.contents, runs[0].ny);
        if (keys) memcpy(ids, r.winners.contents, m * k * 4);
        return true;
    }
}

struct Submission {
    id<MTLCommandBuffer> cb;
    Lease lease;
    Completion completion;
    explicit Submission(const Run &run) : lease(run.op == 3 ? Slot::Dense : Slot::Experts) {}

    bool submit(const Run *runs, size_t count) {
        if (!lease.work || !count || count > 28)
            return false;
        cb = [gpu.queue commandBuffer];
        if (!cb)
            return false;
        size_t staging = 0;
        for (size_t i = 0; i < count; ++i)
            if (!encode(cb, runs[i], *lease.work, lease.work->results[i], staging))
                return false;
        return completion.submit(cb);
    }

    bool complete(const Run *runs, size_t count, double *interval) {
        auto start = std::chrono::steady_clock::now();
        completion.drain();
        if (cb.status != MTLCommandBufferStatusCompleted)
            return false;
        if (interval) {
            interval[2] = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            interval[0] = cb.GPUStartTime;
            interval[1] = cb.GPUEndTime;
        }
        auto &results = lease.work->results;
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
                memcpy(run.trace, static_cast<const char *>(lease.work->temporary.contents) + offset,
                       4 * run.shape[1] * run.shape[2] * run.shape[3]);
            }
            if (runs[i].ids)
                memcpy(runs[i].ids, results[i].winners.contents, runs[i].shape[3] * 4);
        }
        return true;
    }
};

// Synchronous dense and expert calls retain their stack allocation.
extern "C" bool nemo_metal_run(const Run *runs, size_t count) {
    @autoreleasepool {
        if (!count) return false;
        Submission job(*runs);
        return job.submit(runs, count) && job.complete(runs, count, nullptr);
    }
}

extern "C" Submission *nemo_metal_submit(const Run *runs, size_t count) {
    @autoreleasepool {
        if (!count) return nullptr;
        std::unique_ptr<Submission> job(new (std::nothrow) Submission(*runs));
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
            !gpu.pipeline[16] || !count || count > 80 || (cols != 768 && cols != 4096) ||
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
        if (slots > 80) return false;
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
        size_t dst = n + n / 8;
        // setBytes holds at most ten descriptors per dispatch here. All
        // groups use disjoint padded slices of the existing scratch buffer.
        for (unsigned base = 0; base < count; base += 10) {
            unsigned batch = std::min(10u, count - base);
            size_t output = dst + base * m * (sparse ? 4096 : rows) * 4;
            Trellis desc[10] = {};
            for (unsigned i = 0; i < batch; ++i) {
                const auto &job = jobs[base + i];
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
                memcpy(ptr + (base + i) * m * cols, job.input, job.m * cols);
                memcpy(ptr + n + (base + i) * m * cols / 8, job.factors, job.m * cols / 8);
            }
            unsigned op = m == 1 ? 9 : m == 2 ? 11 : m <= 4 ? 13 : 15;
            [enc setBytes:desc length:batch * sizeof(Trellis) atIndex:0];
            [enc setBuffer:scratch offset:base * m * cols atIndex:1];
            [enc setBuffer:scratch offset:n + base * m * cols / 8 atIndex:2];
            [enc setBuffer:scratch offset:output atIndex:3];
            [enc setBytes:&cols length:4 atIndex:4];
            [enc setBuffer:weights offset:0 atIndex:5];
            [enc setBytes:&m length:4 atIndex:6];
            [enc setComputePipelineState:gpu.pipeline[op]];
            [enc dispatchThreads:MTLSizeMake((cols == 768 ? 4096 : 768) * 8, 1, batch)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            if (sparse) {
                [enc setBuffer:scratch offset:output atIndex:1];
                [enc setBuffer:scratch offset:dst + h + base * m * rows * 4 atIndex:2];
                [enc setBuffer:weights offset:0 atIndex:3];
                [enc setBytes:&m length:4 atIndex:4];
                [enc setComputePipelineState:gpu.pipeline[op + 1]];
                [enc dispatchThreadgroups:MTLSizeMake(6, 1, batch)
                    threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
            }
        }
        [enc endEncoding];
        Completion completion;
        if (!completion.submit(cb)) return false;
        completion.drain();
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
                               float *out, unsigned rows, bool recurrent, float *prefix, double *timing) {
    using Clock = std::chrono::steady_clock;
    auto start = Clock::now();
    @autoreleasepool {
        if (!rows || rows > (recurrent ? 256 : 4096) ||
            (!recurrent && gpu.pipeline[8].maxTotalThreadsPerThreadgroup < 512))
            return false;
        const size_t ns = 24 * 128 * 64 * sizeof(float), ny = rows * 24 * 64 * sizeof(float);
        Lease lease(Slot::GDP);
        if (!lease.work) return false;
        auto &ws = *lease.work;
        size_t nx = rows * 16896 * sizeof(float);
        Buffer x = recurrent ? nil : shared(mixed, nx);
        if (!x) x = ws.reserve(ws.results[0].input, nx, mixed);
        unsigned snapshot = prefix != nullptr;
        // Keep short scans in the GDP slot between calls.
        // Keep all state private until the entire command succeeds.
        size_t output = ns * (1 + snapshot);
        size_t gates = output + ny;
        size_t ng = rows * 96 * sizeof(float);
        Buffer scratch = ws.reserve(ws.temporary, gates + ng);
        if (!x || !scratch) return false;
        auto bytes = static_cast<uint8_t *>(scratch.contents);
        memcpy(bytes, state, ns);
        memcpy(bytes + gates, ab, ng);
        auto cmd = [gpu.queue commandBuffer];
        auto enc = [cmd computeCommandEncoder];
        if (!enc) return false;
        [enc setComputePipelineState:gpu.pipeline[recurrent ? 19 : 8]];
        [enc setBuffer:x offset:0 atIndex:0];
        [enc setBuffer:scratch offset:gates atIndex:1];
        [enc setBuffer:scratch offset:0 atIndex:2];
        [enc setBuffer:scratch offset:output atIndex:3];
        [enc setBytes:&rows length:4 atIndex:4];
        if (recurrent) [enc setBytes:&snapshot length:4 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(recurrent ? 96 : 24, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(recurrent ? 128 : 512, 1, 1)];
        [enc endEncoding];
        Completion completion;
        if (!completion.submit(cmd)) return false;
        auto submitted = Clock::now();
        completion.drain();
        auto finished = Clock::now();
        if (cmd.status != MTLCommandBufferStatusCompleted) return false;
        if (timing) {
            timing[0] = std::chrono::duration<double>(submitted - start).count();
            timing[1] = cmd.GPUEndTime - cmd.GPUStartTime;
            timing[2] = std::chrono::duration<double>(finished - submitted).count();
        }
        if (prefix) memcpy(prefix, bytes + ns, ns);
        memcpy(state, bytes, ns);
        memcpy(out, bytes + output, ny);
        return true;
    }
}

extern "C" size_t nemo_metal_allocated() {
    return gpu.device.currentAllocatedSize;
}
