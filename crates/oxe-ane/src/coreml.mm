#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#include <algorithm>
#include <arm_neon.h>
#include <cmath>

// Rust serializes predictions per resident. Keep the provider and its
// fixed-shape input alive across all synchronous calls on that graph.
@interface OXEProgram : NSObject
@property(nonatomic, strong) MLModel *model;
@property(nonatomic, strong) MLPredictionOptions *options;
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

extern "C" void *oxe_ane_load(const void *bytes, size_t len,
                              size_t expectedConvs, bool imageFFN) {
  @autoreleasepool {
    @try {
      if (@available(macOS 15, *)) {
        NSError *error = nil;
        auto spec = [NSData dataWithBytes:bytes length:len];
        auto asset = [MLModelAsset modelAssetWithSpecificationData:spec
                                                       blobMapping:@{}
                                                             error:&error];
        if (!asset) {
          fprintf(stderr, "oxe-ane: %s\n",
                  error.localizedDescription.UTF8String);
          return nullptr;
        }
        auto config = [MLModelConfiguration new];
        config.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
        auto done = dispatch_semaphore_create(0);
        __block MLModel *model = nil;
        [MLModel loadModelAsset:asset
                  configuration:config
              completionHandler:^(MLModel *m, NSError *e) {
                model = m;
                if (!m)
                  fprintf(stderr, "oxe-ane: %s\n",
                          e.localizedDescription.UTF8String);
                dispatch_semaphore_signal(done);
              }];
        if (dispatch_semaphore_wait(
                done, dispatch_time(DISPATCH_TIME_NOW, 30LL * NSEC_PER_SEC)) ||
            !model)
          return nullptr;
        if (expectedConvs) {
          __block MLComputePlan *plan = nil;
          [MLComputePlan loadModelAsset:asset
                          configuration:config
                      completionHandler:^(MLComputePlan *p, NSError *) {
                        plan = p;
                        dispatch_semaphore_signal(done);
                      }];
          if (dispatch_semaphore_wait(
                  done, dispatch_time(DISPATCH_TIME_NOW, 30LL * NSEC_PER_SEC)))
            return nullptr;
          size_t found = 0, activations = 0;
          for (MLModelStructureProgramOperation *op in plan.modelStructure
                   .program.functions[@"main"]
                   .block.operations) {
            NSString *kind =
                [op.operatorName componentsSeparatedByString:@"."].lastObject;
            bool conv = [kind isEqualToString:@"conv"];
            if (!conv && !(imageFFN && ([kind isEqualToString:@"silu"] ||
                                        [kind isEqualToString:@"mul"])))
              continue;
            id device = [plan computeDeviceUsageForMLProgramOperation:op]
                            .preferredComputeDevice;
            if (![device isKindOfClass:MLNeuralEngineComputeDevice.class])
              return nullptr;
            if (conv)
              ++found;
            else
              ++activations;
          }
          if (found != expectedConvs || (imageFFN && activations != 2))
            return nullptr;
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

// Predictions are synchronous. Divide large conversions into disjoint
// channel ranges, keeping the eight-row draft on its calling thread.
template <class Convert>
static bool convertChannels(size_t rows, size_t channels, Convert convert) {
  if (rows < 256 || channels < 256)
    return convert(0, channels);
  bool results[8] = {};
  bool *ok = results;
  dispatch_apply(8, DISPATCH_APPLY_AUTO, ^(size_t part) {
    ok[part] = convert(channels * part / 8, channels * (part + 1) / 8);
  });
  return std::all_of(results, results + 8, [](bool v) { return v; });
}

// MLMultiArray retains the pixel buffer, which owns its IOSurface.
static MLMultiArray *surface(size_t m, size_t channels)
    API_AVAILABLE(macos(15)) {
  CVPixelBufferRef buffer = nullptr;
  NSDictionary *attrs =
      @{(__bridge NSString *)kCVPixelBufferIOSurfacePropertiesKey : @{}};
  if (CVPixelBufferCreate(
          nullptr, m, channels, kCVPixelFormatType_OneComponent16Half,
          (__bridge CFDictionaryRef)attrs, &buffer) != kCVReturnSuccess)
    return nil;
  @try {
    if (!CVPixelBufferGetIOSurface(buffer))
      return nil;
    return [[MLMultiArray alloc]
        initWithPixelBuffer:buffer
                      shape:@[ @1, @(channels), @1, @(m) ]];
  } @finally {
    CVPixelBufferRelease(buffer);
  }
}

// Four adjacent channels by four adjacent tokens. Both sides use
// contiguous vector loads/stores even when rows are many pages apart.
static inline void transpose(float16x4_t v[4]) {
  auto a = vtrn_f16(v[0], v[1]), b = vtrn_f16(v[2], v[3]);
  for (int i = 0; i < 2; ++i) {
    auto c = vtrn_u32(vreinterpret_u32_f16(a.val[i]),
                      vreinterpret_u32_f16(b.val[i]));
    v[i] = vreinterpret_f16_u32(c.val[0]);
    v[i + 2] = vreinterpret_f16_u32(c.val[1]);
  }
}

// One synchronous caller per model. Check the physical layout before copying.
extern "C" bool oxe_ane_run(void *ptr, size_t m, size_t k, size_t n,
                            const float *src, float *dst, void *next,
                            size_t nextN) {
  @autoreleasepool {
    @try {
      if (@available(macOS 15, *)) {
        OXEProgram *program = (__bridge OXEProgram *)ptr;
        if (!program.provider) {
          program.options = [MLPredictionOptions new];
          if (m >= 256 && m % 32 == 0) {
            program.input = surface(m, k);
            auto output = surface(m, n);
            if (!output)
              return false;
            program.options.outputBackings = @{@"y" : output};
          } else
            program.input =
                [[MLMultiArray alloc] initWithShape:@[ @1, @(k), @1, @(m) ]
                                           dataType:MLMultiArrayDataTypeFloat16
                                              error:nullptr];
          if (!program.input)
            return false;
          program.provider =
              [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{
                @"x" : [MLFeatureValue featureValueWithMultiArray:program.input]
              }
                                                                error:nullptr];
          if (!program.provider)
            return false;
        }
        auto x = program.input;
        __block bool ok = false;
        [x getMutableBytesWithHandler:^(void *bytes, NSInteger size,
                                        NSArray<NSNumber *> *s) {
          if (size < NSInteger(m * k * 2) || s[1].unsignedLongValue != m ||
              s[3].intValue != 1)
            return;
          ok = convertChannels(m, k, [=](size_t first, size_t end) {
            if (m >= 256 && m % 4 == 0 && (end - first) % 4 == 0) {
              for (size_t base = 0; base < m; base += 32)
                for (size_t j = first; j < end; j += 4)
                  for (size_t i = base; i < std::min(base + 32, m); i += 4) {
                    float16x4_t v[4];
                    for (int r = 0; r < 4; ++r)
                      v[r] = vcvt_f16_f32(vld1q_f32(src + (i + r) * k + j));
                    transpose(v);
                    for (int r = 0; r < 4; ++r)
                      vst1_f16((float16_t *)bytes + (j + r) * m + i, v[r]);
                  }
              return true;
            }
            for (size_t base = 0; base < m; base += 16)
              for (size_t j = first; j < end; ++j)
                for (size_t i = base; i < std::min(base + 16, m); ++i)
                  ((_Float16 *)bytes)[j * m + i] = src[i * k + j];
            return true;
          });
        }];
        if (!ok)
          return false;
        auto result = [program.model predictionFromFeatures:program.provider
                                                    options:program.options
                                                      error:nullptr];
        auto y = [result featureValueForName:@"y"].multiArrayValue;
        if (y.dataType != MLMultiArrayDataTypeFloat16 ||
            ![y.shape isEqual:@[ @1, @(n), @1, @(m) ]])
          return false;
        MLMultiArray *backing = program.options.outputBackings[@"y"];
        if (backing && y.pixelBuffer != backing.pixelBuffer)
          return false;
        if (next) {
          OXEProgram *second = (__bridge OXEProgram *)next;
          if (!second.options) {
            second.options = [MLPredictionOptions new];
            auto output = surface(m, nextN);
            if (!output)
              return false;
            second.options.outputBackings = @{@"y" : output};
          }
          auto features =
              [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{
                @"x" : [MLFeatureValue featureValueWithMultiArray:y]
              }
                                                                error:nullptr];
          if (!features)
            return false;
          result = [second.model predictionFromFeatures:features
                                                options:second.options
                                                  error:nullptr];
          y = [result featureValueForName:@"y"].multiArrayValue;
          n = nextN;
          if (y.dataType != MLMultiArrayDataTypeFloat16 ||
              ![y.shape isEqual:@[ @1, @(n), @1, @(m) ]])
            return false;
        }
        ok = false;
        [y getBytesWithHandler:^(const void *bytes, NSInteger size) {
          size_t stride = y.strides[1].unsignedLongValue;
          if (size <= 0 || stride < m || stride > size_t(size) / 2 / n ||
              y.strides[3].intValue != 1)
            return;
          ok = convertChannels(m, n, [=](size_t first, size_t end) {
            if (m >= 256 && m % 4 == 0 && (end - first) % 4 == 0) {
              for (size_t base = 0; base < m; base += 32)
                for (size_t j = first; j < end; j += 4)
                  for (size_t i = base; i < std::min(base + 32, m); i += 4) {
                    float16x4_t v[4];
                    for (int r = 0; r < 4; ++r)
                      v[r] = vld1_f16((const float16_t *)bytes +
                                      (j + r) * stride + i);
                    transpose(v);
                    for (int r = 0; r < 4; ++r) {
                      if (vmaxv_u16(vreinterpret_u16_f16(vabs_f16(v[r]))) >=
                          0x7c00)
                        return false;
                      vst1q_f32(dst + (i + r) * n + j, vcvt_f32_f16(v[r]));
                    }
                  }
              return true;
            }
            for (size_t base = 0; base < m; base += 16)
              for (size_t j = first; j < end; ++j)
                for (size_t i = base; i < std::min(base + 16, m); ++i) {
                  float v = ((const _Float16 *)bytes)[j * stride + i];
                  if (!std::isfinite(v))
                    return false;
                  dst[i * n + j] = v;
                }
            return true;
          });
        }];
        return ok;
      }
    } @catch (NSException *) {
    }
    return false;
  }
}
