#import <CoreML/CoreML.h>
#include <cmath>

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
        return (__bridge_retained void *)model;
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

// One synchronous caller per model. Check the physical layout before copying.
extern "C" bool oxe_ane_run(void *ptr, size_t m, size_t k, size_t n,
                            const float *src, float *dst) {
  @autoreleasepool {
    @try {
      if (@available(macOS 15, *)) {
        MLModel *model = (__bridge MLModel *)ptr;
        auto x = [[MLMultiArray alloc] initWithShape:@[@1, @(k), @1, @(m)]
                                           dataType:MLMultiArrayDataTypeFloat16
                                              error:nullptr];
        __block bool ok = false;
        [x getMutableBytesWithHandler:^(void *bytes, NSInteger size, NSArray<NSNumber *> *s) {
          if (size < NSInteger(m*k*2) || s[1].unsignedLongValue != m || s[3].intValue != 1)
            return;
          for (size_t i = 0; i < m; ++i)
            for (size_t j = 0; j < k; ++j)
              ((_Float16 *)bytes)[j*m+i] = src[i*k+j];
          ok = true;
        }];
        if (!ok) return false;
        auto input = [[MLDictionaryFeatureProvider alloc]
            initWithDictionary:@{@"x": [MLFeatureValue featureValueWithMultiArray:x]}
                         error:nullptr];
        if (!input) return false;
        auto result = [model predictionFromFeatures:input error:nullptr];
        auto y = [result featureValueForName:@"y"].multiArrayValue;
        if (y.dataType != MLMultiArrayDataTypeFloat16 ||
            ![y.shape isEqual:@[@1, @(n), @1, @(m)]])
          return false;
        ok = false;
        [y getBytesWithHandler:^(const void *bytes, NSInteger size) {
          size_t stride = y.strides[1].unsignedLongValue;
          if (size <= 0 || stride < m || stride > size_t(size)/2/n ||
              y.strides[3].intValue != 1) return;
          for (size_t i = 0; i < m; ++i)
            for (size_t j = 0; j < n; ++j) {
              float v = ((const _Float16 *)bytes)[j*stride+i];
              if (!std::isfinite(v)) return;
              dst[i*n+j] = v;
            }
          ok = true;
        }];
        return ok;
      }
    } @catch (NSException *) {}
    return false;
  }
}
