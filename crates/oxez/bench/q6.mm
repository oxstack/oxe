// Standalone fixed-shape experiment. Reads exactly one 130560 x 2048
// GGML Q6_K matrix on stdin. No external compressed input is accepted.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <vector>

using Bytes = std::vector<uint8_t>;
constexpr unsigned rows = 130560, blocks = rows * 8;
static void require(bool ok) {
    if (!ok) {
        fprintf(stderr, "Q6_K benchmark failed\n");
        exit(1);
    }
}

struct Packed {
    Bytes fixed, stream;
    std::array<uint32_t, 4096> table{};
    std::array<uint32_t, rows / 32> offsets{};

    explicit Packed(const Bytes &raw) : fixed(blocks * 146) {
        unsigned count[256]{}, freq[256], base[256];
        for (unsigned i = 0; i < blocks; ++i) {
            auto p = raw.data() + i * 210;
            memcpy(&fixed[i * 146], p, 128);
            memcpy(&fixed[i * 146 + 128], p + 192, 18);
            for (unsigned j = 128; j < 192; ++j) ++count[p[j]];
        }
        // Reserve a slot per symbol, then apportion the other 3840 by CDF.
        uint64_t total = 0;
        for (unsigned c = 0; c < 256; ++c) {
            base[c] = c + total * 3840 / (blocks * 64);
            total += count[c];
            freq[c] = c + 1 + total * 3840 / (blocks * 64) - base[c];
            for (unsigned i = 0; i < freq[c]; ++i)
                table[base[c] + i] = (c << 24) | (freq[c] << 12) | i;
        }
        for (unsigned row = 0; row < rows; row += 32) {
            std::array<uint32_t, 32> state;
            state.fill(65536);
            Bytes payload;
            for (int i = 511; i >= 0; --i) {
                unsigned emitted[32]{}, n[32]{};
                for (unsigned l = 0; l < 32; ++l) {
                    auto c = raw[((row + l) * 8 + i / 64) * 210 + 128 + i % 64];
                    auto &s = state[l];
                    while (s >= freq[c] * 4096) {
                        emitted[l] = (emitted[l] << 8) | (s & 255);
                        s >>= 8;
                        ++n[l];
                    }
                    s = (s / freq[c] << 12) + base[c] + s % freq[c];
                }
                for (int j = 1; j >= 0; --j)
                    for (int l = 31; l >= 0; --l)
                        if (n[l] > unsigned(j)) payload.push_back(emitted[l] >> (8 * j));
            }
            offsets[row / 32] = stream.size();
            for (unsigned i = 0; i < 4; ++i)
                for (auto s : state) stream.push_back(s >> (8 * i));
            stream.insert(stream.end(), payload.rbegin(), payload.rend());
        }
    }
};

static void digest(const void *data, unsigned size) {
    unsigned char hash[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(data, size, hash);
    for (auto b : hash) printf("%02x", b);
    puts("");
}

int main() {
    @autoreleasepool {
        Bytes raw(blocks * 210);
        require(fread(raw.data(), 1, raw.size(), stdin) == raw.size());
        Packed packed(raw);
        printf("raw=%zu packed=%zu\n", raw.size(), packed.fixed.size() + packed.stream.size()
               + sizeof(packed.table) + sizeof(packed.offsets));
        auto gpu = MTLCreateSystemDefaultDevice();
        auto queue = [gpu newCommandQueue];
        auto source = [NSString stringWithContentsOfFile:@"q6.metal"
                                                encoding:NSUTF8StringEncoding error:nil];
        require(queue && source);
        auto buffer = [&](const auto &v) {
            auto result = [gpu newBufferWithBytes:v.data() length:v.size() * sizeof(v[0])
                                         options:MTLResourceStorageModeShared];
            require(result != nil);
            return result;
        };
        std::vector<float> x(2048), expected(rows);
        for (unsigned i = 0; i < x.size(); ++i) x[i] = (int(i * 37 % 257) - 128) / 128.f;
        auto original = buffer(raw);
        auto fixed = buffer(packed.fixed);
        auto out = buffer(expected);
        auto check = [gpu newBufferWithLength:raw.size() options:MTLResourceStorageModeShared];
        require(check != nil);
        id<MTLBuffer> args[] = {original, buffer(packed.offsets), buffer(packed.stream),
                                buffer(packed.table), buffer(x), out, check};
        id<MTLComputePipelineState> pipelines[3];
        for (int i = 0; i < 3; ++i) {
            auto opts = [MTLCompileOptions new];
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
            if (@available(macOS 15.0, *))
                opts.mathMode = MTLMathModeSafe;
            else
#endif
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
            opts.preprocessorMacros = @{@"PACKED": @(int(i > 0)), @"CHECK": @(int(i == 2))};
            NSError *error = nil;
            auto lib = [gpu newLibraryWithSource:source options:opts error:&error];
            if (!lib) NSLog(@"%@", error);
            require(lib != nil);
            pipelines[i] = [gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"head"]
                                                              error:&error];
            require(pipelines[i].threadExecutionWidth == 32);
        }
        auto run = [&](int i, int count) {
            using Clock = std::chrono::steady_clock;
            auto start = Clock::now();
            auto cmd = [queue commandBuffer];
            auto enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:pipelines[i]];
            args[0] = i ? fixed : original;
            for (int j = 0; j < 7; ++j) [enc setBuffer:args[j] offset:0 atIndex:j];
            for (int j = 0; j < count; ++j)
                [enc dispatchThreadgroups:MTLSizeMake(rows / 32, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count() / count;
            require(cmd.status == MTLCommandBufferStatusCompleted);
            return ms;
        };
        run(0, 1);
        memcpy(expected.data(), out.contents, out.length);
        for (auto f : expected) require(std::isfinite(f));
        run(2, 1);
        require(!memcmp(check.contents, raw.data(), raw.size()));
        require(!memcmp(out.contents, expected.data(), out.length));
        digest(check.contents, raw.size());
        digest(out.contents, out.length);
        run(1, 1);
        auto baseline = gpu.currentAllocatedSize;
        for (int i : {0, 1, 1, 0}) {
            double ms = run(i, 16);
            require(!memcmp(out.contents, expected.data(), out.length));
            printf("%c %.6f ms %.3f GB/s\n", 'A' + i, ms, raw.size() / ms / 1e6);
        }
        printf("allocation delta %lld\n", (long long)gpu.currentAllocatedSize - (long long)baseline);
    }
}
