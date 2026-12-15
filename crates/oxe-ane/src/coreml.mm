#import <CoreML/CoreML.h>
#include <algorithm>
#include <cmath>
#include <arm_neon.h>

// Rust serializes predictions per resident. Keep the provider and its
// fixed-shape input alive across all synchronous calls on that graph.
@interface OXEProgram : NSObject
@property(nonatomic, strong) MLModel *model;
@property(nonatomic, strong) MLMultiArray *input;
@property(nonatomic, strong) MLDictionaryFeatureProvider *provider;
@end
@implementation OXEProgram
@end

extern "C" bool oxe_ane_available() {
  @autoreleasepool {
    if (@available(macOS 15, *)) {
      for (id device in MLModel.availableComputeDevices)
        if ([device isKindOfClass:MLNeuralEngineComputeDevice.class])
          return true;
    }
    return false;
  }
}

extern "C" void *oxe_ane_load(const void *bytes, size_t len, size_t expectedConvs) {
  @autoreleasepool {
    @try {
      if (@available(macOS 15, *)) {
        NSError *error = nil;
        auto spec = [NSData dataWithBytes:bytes length:len];
        auto asset = [MLModelAsset modelAssetWithSpecificationData:spec
                                                      blobMapping:@{}
                                                            error:&error];
        if (!asset) {
          fprintf(stderr, "oxe-ane: %s\n", error.localizedDescription.UTF8String);
          return nullptr;
        }
        auto config = [MLModelConfiguration new];
        config.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
        auto done = dispatch_semaphore_create(0);
        __block MLModel *model = nil;
        [MLModel loadModelAsset:asset configuration:config
             completionHandler:^(MLModel *m, NSError *e) {
               model = m;
               if (!m) fprintf(stderr, "oxe-ane: %s\n", e.localizedDescription.UTF8String);
               dispatch_semaphore_signal(done);
             }];
        if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 30LL * NSEC_PER_SEC)) || !model)
          return nullptr;
        if (expectedConvs) {
          __block MLComputePlan *plan = nil;
          [MLComputePlan loadModelAsset:asset configuration:config
                      completionHandler:^(MLComputePlan *p, NSError *) {
                        plan = p;
                        dispatch_semaphore_signal(done);
                      }];
          if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 30LL * NSEC_PER_SEC)))
            return nullptr;
          size_t found = 0;
          for (MLModelStructureProgramOperation *op in
               plan.modelStructure.program.functions[@"main"].block.operations) {
            if (![[op.operatorName componentsSeparatedByString:@"."].lastObject isEqualToString:@"conv"]) continue;
            id device = [plan computeDeviceUsageForMLProgramOperation:op].preferredComputeDevice;
            if (![device isKindOfClass:MLNeuralEngineComputeDevice.class])
              return nullptr;
            ++found;
          }
          if (found != expectedConvs) return nullptr;
        }
        auto program = [OXEProgram new];
        program.model = model;
        return (__bridge_retained void *)program;
      }
    } @catch (NSException *e) {
      fprintf(stderr, "oxe-ane: %s\n", e.reason.UTF8String);
    }
    return nullptr;
  }
}

extern "C" void oxe_ane_release(void *model) {
  @autoreleasepool {
    (void)CFBridgingRelease(model);
  }
}

// Keep small batches on the original loop. A worker must own whole
// groups of four channels and the row loop uses complete 16-row blocks.
static bool tiledConversion(size_t rows, size_t channels) {
  return rows >= 512 && rows % 16 == 0 && channels % 4 == 0;
}

// Transpose four FP16 rows in registers. The two shuffles exchange
// individual elements, then adjacent pairs. No alignment requirement.
static inline float16x4x4_t transpose4(float16x4x4_t x) {
  auto a = vtrn_f16(x.val[0], x.val[1]);
  auto b = vtrn_f16(x.val[2], x.val[3]);
  for (int t = 0; t < 2; ++t) {
    auto pair = vtrn_u32(vreinterpret_u32_f16(a.val[t]),
                         vreinterpret_u32_f16(b.val[t]));
    x.val[t] = vreinterpret_f16_u32(pair.val[0]);
    x.val[t + 2] = vreinterpret_f16_u32(pair.val[1]);
  }
  return x;
}

// Predictions are synchronous. Divide large conversions into disjoint
// channel ranges, keeping the eight-row draft on its calling thread.
template<class Convert>
static bool convertChannels(size_t rows, size_t channels, Convert convert) {
  if (rows < 256 || channels < 256) return convert(0, channels);
  bool results[8] = {};
  bool *ok = results;
  dispatch_apply(8, DISPATCH_APPLY_AUTO, ^(size_t part) {
    ok[part] = convert(channels * part / 8, channels * (part + 1) / 8);
  });
  return std::all_of(results, results + 8, [](bool v) { return v; });
}

// One synchronous caller per model. Check the physical layout before copying.
extern "C" bool oxe_ane_run(void *ptr, size_t m, size_t k, size_t n,
                            const float *src, float *dst) {
  @autoreleasepool {
    @try {
      if (@available(macOS 15, *)) {
        OXEProgram *program = (__bridge OXEProgram *)ptr;
        if (!program.provider) {
          program.input = [[MLMultiArray alloc] initWithShape:@[@1, @(k), @1, @(m)]
                                                     dataType:MLMultiArrayDataTypeFloat16
                                                        error:nullptr];
          if (!program.input) return false;
          program.provider = [[MLDictionaryFeatureProvider alloc]
              initWithDictionary:@{@"x": [MLFeatureValue featureValueWithMultiArray:program.input]}
                           error:nullptr];
          if (!program.provider) return false;
        }
        auto x = program.input;
        __block bool ok = false;
        [x getMutableBytesWithHandler:^(void *bytes, NSInteger size, NSArray<NSNumber *> *s) {
          if (size < NSInteger(m*k*2) || s[1].unsignedLongValue != m || s[3].intValue != 1)
            return;
          ok = convertChannels(m, k, [=](size_t first, size_t end) {
            if (tiledConversion(m, end - first)) {
              auto out = static_cast<__fp16 *>(bytes);
              for (size_t base = 0; base < m; base += 16)
                for (size_t j = first; j < end; j += 4)
                  for (size_t i = base; i < base + 16; i += 4) {
                    float16x4x4_t tile;
                    for (int t = 0; t < 4; ++t)
                      tile.val[t] = vcvt_f16_f32(vld1q_f32(src + (i + t) * k + j));
                    tile = transpose4(tile);
                    for (int t = 0; t < 4; ++t)
                      vst1_f16(out + (j + t) * m + i, tile.val[t]);
                  }
              return true;
            }
            for (size_t base = 0; base < m; base += 16)
              for (size_t j = first; j < end; ++j)
                for (size_t i = base; i < std::min(base + 16, m); ++i)
                  ((_Float16 *)bytes)[j*m+i] = src[i*k+j];
            return true;
          });
        }];
        if (!ok) return false;
        auto result = [program.model predictionFromFeatures:program.provider error:nullptr];
        auto y = [result featureValueForName:@"y"].multiArrayValue;
        if (y.dataType != MLMultiArrayDataTypeFloat16 ||
            ![y.shape isEqual:@[@1, @(n), @1, @(m)]])
          return false;
        ok = false;
        [y getBytesWithHandler:^(const void *bytes, NSInteger size) {
          size_t stride = y.strides[1].unsignedLongValue;
          if (size <= 0 || stride < m || stride > size_t(size)/2/n ||
              y.strides[3].intValue != 1) return;
          ok = convertChannels(m, n, [=](size_t first, size_t end) {
            if (tiledConversion(m, end - first)) {
              auto in = static_cast<const __fp16 *>(bytes);
              uint16x4_t peak = vdup_n_u16(0);
              for (size_t base = 0; base < m; base += 16)
                for (size_t j = first; j < end; j += 4)
                  for (size_t i = base; i < base + 16; i += 4) {
                    float16x4x4_t tile;
                    for (int t = 0; t < 4; ++t) {
                      tile.val[t] = vld1_f16(in + (j + t) * stride + i);
                      auto bits = vreinterpret_u16_f16(tile.val[t]);
                      peak = vmax_u16(peak, vand_u16(bits, vdup_n_u16(0x7fff)));
                    }
                    tile = transpose4(tile);
                    for (int t = 0; t < 4; ++t)
                      vst1q_f32(dst + (i + t) * n + j, vcvt_f32_f16(tile.val[t]));
                  }
              // All FP16 infinities and NaNs have magnitude bits >= 0x7c00.
              return vmaxv_u16(peak) < 0x7c00;
            }
            for (size_t base = 0; base < m; base += 16)
              for (size_t j = first; j < end; ++j)
                for (size_t i = base; i < std::min(base + 16, m); ++i) {
                  float v = ((const _Float16 *)bytes)[j*stride+i];
                  if (!std::isfinite(v)) return false;
                  dst[i*n+j] = v;
                }
            return true;
          });
        }];
        return ok;
      }
    } @catch (NSException *) {}
    return false;
  }
}
