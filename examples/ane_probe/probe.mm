// Standalone fixed-shape scout. No engine state or model files are consumed.
#import <CoreML/CoreML.h>
#import <Metal/Metal.h>
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#include <algorithm>
#include <chrono>
#include <random>
#include <string>
#include <sys/resource.h>
#include <thread>
#include <vector>

using namespace std;
using Half = _Float16;
using Buffer = id<MTLBuffer>;
using Dict = NSMutableDictionary;
static double now() {
  return chrono::duration<double, micro>(
             chrono::steady_clock::now().time_since_epoch())
      .count();
}
static void check(bool ok, const char *what, NSError *error = nil) {
  if (!ok) {
    fprintf(stderr, "%s %s\n", what,
            error ? error.localizedDescription.UTF8String : "");
    exit(1);
  }
}

// Minimal length-delimited and varint fields from apple/coremltools
// mlmodel/format. Emit only exact NCHW 1x1 projections, with no protobuf
// library or converter.
static string var(size_t x) {
  string s;
  while (x >= 128) {
    s += char((x & 127) | 128);
    x >>= 7;
  }
  return s + char(x);
}
static string num(int key, size_t value) { return var(key * 8) + var(value); }
static string field(int key, const string &value) {
  return var(key * 8 + 2) + var(value.size()) + value;
}
static string scalar(int key, float x) {
  return field(key, string((char *)&x, 4));
}
struct Shape {
  int m, k, n, depth;
};
constexpr float scale = 1.f / 4096;
static string feature(string name, int c, int m) {
  auto array = num(1, 1) + num(1, c) + num(1, 1) + num(1, m) + num(2, 65552);
  return field(1, name) + field(3, field(5, array));
}
static NSData *specification(Shape s, bool q,
                             const vector<vector<int8_t>> &weights) {
  auto [m, k, n, d] = s;
  string net = num(5, 1), input = "x";
  for (int i = 0; i < d; i++) {
    auto &w = weights[i];
    string data;
    if (q) {
      string bytes(w.size(), 0);
      for (size_t j = 0; j < w.size(); j++)
        bytes[j] = char(w[j] + 128);
      data = field(30, bytes) +
             field(40, num(1, 8) + field(101, scalar(1, scale) +
                                                  scalar(2, -128 * scale)));
    } else {
      vector<Half> h(w.size());
      for (size_t j = 0; j < w.size(); j++)
        h[j] = w[j] * scale;
      data = field(2, string((char *)h.data(), 2 * h.size()));
    }
    string conv = num(1, n) + num(2, k) + num(10, 1) + num(20, 1) + num(20, 1) +
                  num(30, 1) + num(30, 1) + field(50, "") + field(90, data);
    string output = i + 1 == d ? "y" : "h" + to_string(i);
    net += field(1, field(1, "proj" + to_string(i)) + field(2, input) +
                        field(3, output) + field(100, conv));
    input = output;
  }
  auto model =
      num(1, 7) +
      field(2, field(1, feature("x", k, m)) + field(10, feature("y", n, m))) +
      field(500, net);
  return [NSData dataWithBytes:model.data() length:model.size()];
}

static MLModel *loadMemory(MLModelAsset *asset, MLModelConfiguration *config) {
  auto done = dispatch_semaphore_create(0);
  __block MLModel *model;
  [MLModel loadModelAsset:asset
            configuration:config
        completionHandler:^(MLModel *m, NSError *error) {
          check(m != nil, "memory load", error);
          model = m;
          dispatch_semaphore_signal(done);
        }];
  dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
  return model;
}

static NSArray *placement(MLModelAsset *asset, MLModelConfiguration *config) {
  dispatch_semaphore_t done = dispatch_semaphore_create(0);
  __block MLComputePlan *plan;
  [MLComputePlan loadModelAsset:asset
                  configuration:config
              completionHandler:^(MLComputePlan *p, NSError *e) {
                check(p != nil, "plan", e);
                plan = p;
                dispatch_semaphore_signal(done);
              }];
  dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
  NSMutableArray *devices = [NSMutableArray array];
  for (MLModelStructureNeuralNetworkLayer *layer in plan.modelStructure
           .neuralNetwork.layers) {
    auto device = [plan computeDeviceUsageForNeuralNetworkLayer:layer]
                      .preferredComputeDevice;
    [devices addObject:device ? NSStringFromClass([device class]) : @"unknown"];
  }
  return devices;
}

struct GPU {
  id<MTLDevice> device = MTLCreateSystemDefaultDevice();
  id<MTLCommandQueue> queue = [device newCommandQueue];
  id<MTLComputePipelineState> fp, q8, verify;
  GPU() {
    NSError *e = nil;
    NSString *src = @"#include <metal_stdlib>\nusing namespace metal;\n#define "
                    @"RESIDENT_PANEL 1\n";
    for (NSString *path in @[
           @"crates/kernels-sys/csrc/apple_matrix.metal",
           @"crates/metal/src/verify.metal"
         ]) {
      NSString *part = [NSString stringWithContentsOfFile:path
                                                 encoding:NSUTF8StringEncoding
                                                    error:&e];
      check(part != nil, "shader source", e);
      src = [src stringByAppendingString:part];
    }
    auto options = [MTLCompileOptions new];
    options.mathMode = MTLMathModeSafe;
    auto lib = [device newLibraryWithSource:src options:options error:&e];
    check(lib != nil, "library", e);
    auto build = [&](NSString *name) {
      NSError *err = nil;
      auto pipe = [device
          newComputePipelineStateWithFunction:[lib newFunctionWithName:name]
                                        error:&err];
      check(pipe != nil, "pipeline", err);
      return pipe;
    };
    fp = build(@"panel16");
    q8 = build(@"panel8");
    verify = build(@"matrix_verify");
  }
  Buffer buffer(size_t bytes) {
    auto buf = [device newBufferWithLength:bytes
                                   options:MTLResourceStorageModeShared];
    check(buf != nil, "Metal allocation");
    return buf;
  }
  Buffer pack(Shape s, bool q, const vector<int8_t> &w) {
    auto [m, k, n, d] = s;
    auto buf = buffer(q ? w.size() / 32 * 34 : w.size() * 2);
    for (int i = 0; i < n; i++)
      for (int j = 0; j < k; j++) {
        int8_t a = w[i * k + j];
        if (q) {
          auto block =
              (int8_t *)buf.contents + 136 * ((i / 4) * (k / 32) + j / 32);
          if (j % 32 == 0)
            ((Half *)block)[i % 4] = scale;
          block[8 + (j % 32 / 8 * 4 + i % 4) * 8 + j % 8] = a;
        } else {
          ((Half *)buf.contents)[(i / 64 * 64) * k + (j / 32) * 2048 +
                                 i % 64 * 32 + j % 32] = a * scale;
        }
      }
    return buf;
  }
};

template <class F> static double timed(F &call) {
  double t = now();
  call();
  return now() - t;
}
static double median(NSArray<NSNumber *> *a) {
  return
      [a sortedArrayUsingSelector:@selector(compare:)][a.count / 2].doubleValue;
}
template <class F> static Dict *measure(F &call, double ops) {
  double first = timed(call);
  call();
  call();
  NSMutableArray *samples = [NSMutableArray array];
  for (int i = 0; i < 11; i++)
    [samples addObject:@(timed(call))];
  double us = median(samples);
  return [@{
    @"first_us" : @(first),
    @"samples_us" : samples,
    @"us" : @(us),
    @"effective_tops" : @(ops / us / 1e6)
  } mutableCopy];
}

// Both workers rendezvous before every pair. Include wakeup and completion in
// span.
template <class F, class G> static NSDictionary *overlap(F &predict, G &gpu) {
  auto ready = dispatch_semaphore_create(0), go = dispatch_semaphore_create(0),
       done = dispatch_semaphore_create(0);
  constexpr int count = 17;
  double other = 0;
  thread worker([&] {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
    for (int i = 0; i < count * 2; i++) {
      dispatch_semaphore_signal(ready);
      dispatch_semaphore_wait(go, DISPATCH_TIME_FOREVER);
      other = timed(gpu);
      dispatch_semaphore_signal(done);
    }
  });
  NSMutableArray *spans = [NSMutableArray array], *ml = [NSMutableArray array],
                 *metal = [NSMutableArray array];
  NSMutableArray *aloneML = [NSMutableArray array],
                 *aloneGPU = [NSMutableArray array];
  for (int i = 0; i < count; i++) {
    double local = 0, span = 0, pairedGPU = 0, soloGPU = 0, soloML = 0;
    // Alternate which measurement comes first, using the same workers.
    for (int pass = 0; pass < 2; pass++) {
      bool pair = (pass + i) % 2;
      if (!pair)
        soloML = timed(predict);
      dispatch_semaphore_wait(ready, DISPATCH_TIME_FOREVER);
      double t = now();
      dispatch_semaphore_signal(go);
      if (pair)
        local = timed(predict);
      dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
      if (pair) {
        span = now() - t;
        pairedGPU = other;
      } else
        soloGPU = other;
    }
    if (i >= 6) {
      [aloneML addObject:@(soloML)];
      [aloneGPU addObject:@(soloGPU)];
      [spans addObject:@(span)];
      [ml addObject:@(local)];
      [metal addObject:@(pairedGPU)];
    }
  }
  worker.join();
  double wall = median(spans), a = median(aloneML), b = median(aloneGPU);
  return @{
    @"span_us" : spans,
    @"solo_coreml_us" : aloneML,
    @"solo_metal_us" : aloneGPU,
    @"coreml_delta_pct" : @(100 * (median(ml) / a - 1)),
    @"metal_delta_pct" : @(100 * (median(metal) / b - 1)),
    @"coreml_us" : ml,
    @"metal_us" : metal,
    @"us" : @(wall),
    @"saved_pct" : @(100 * (a + b - wall) / min(a, b)),
    @"speedup" : @((a + b) / wall)
  };
}

template <class F>
static void validate(Dict *stats, Shape s, const vector<float> &reference,
                     F read) {
  double sum = 0, err = 0, dot = 0, norm = 0;
  for (int i = 0; i < s.m; i++)
    for (int j = 0; j < s.n; j++) {
      double r = reference[i * s.n + j], value = read(i, j), diff = value - r;
      dot += r * value;
      norm += value * value;
      sum += r * r;
      err += diff * diff;
    }
  double rel = sqrt(err / sum);
  if (!(rel < .01))
    fprintf(stderr, "relative L2 %.6g\n", rel);
  check(rel < .01, "invalid projection");
  double cosine = dot / sqrt(sum * norm);
  check(cosine > .999, "projection cosine");
  stats[@"cosine"] = @(cosine);
  stats[@"relative_l2"] = @(rel);
}

static NSDictionary *bench(GPU &gpu, NSURL *file, Shape s, bool q) {
  auto [m, k, n, d] = s;
  fprintf(stderr, "%dx%dx%d x%d W%d\n", m, k, n, d, q ? 8 : 16);
  check(d == 1 || k == n, "chain requires square projections");
  double ops = 2. * m * k * n * d;
  vector<vector<int8_t>> w(d, vector<int8_t>(k * n));
  mt19937 gen(42);
  for (auto &a : w)
    for (auto &v : a)
      v = int(gen() % 255) - 127;
  NSError *e = nil;
  auto x = [[MLMultiArray alloc] initWithShape:@[ @1, @(k), @1, @(m) ]
                                      dataType:MLMultiArrayDataTypeFloat16
                                         error:&e];
  check(x != nil, "input", e);
  auto input = [[MLDictionaryFeatureProvider alloc]
      initWithDictionary:@{@"x" : [MLFeatureValue featureValueWithMultiArray:x]}
                   error:&e];
  check(input != nil, "features", e);
  Buffer xb = gpu.buffer(m * k * 4);
  auto data = (float *)xb.contents;
  check(x.strides[1].intValue == m && x.strides[3].intValue == 1,
        "input layout");
  auto activations = (Half *)x.dataPointer;
  for (int i = 0; i < m; i++)
    for (int j = 0; j < k; j++) {
      data[i * k + j] = (int(gen() % 255) - 127) / 128.f;
      activations[j * m + i] = data[i * k + j];
    }
  vector<float> ref(data, data + m * k), dest(m * n), weights(k * n);
  for (auto &layer : w) {
    for (int i = 0; i < k * n; i++)
      weights[i] = layer[i] * scale;
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, m, n, k, 1, ref.data(),
                k, weights.data(), k, 0, dest.data(), n);
    ref.swap(dest);
  }
  vector<float>().swap(weights);
  vector<Buffer> packed;
  for (auto &layer : w)
    packed.push_back(gpu.pack(s, q, layer));
  Buffer out = gpu.buffer(((m + 63) / 64) * 64 * n * 4),
         scratch = d > 1 ? gpu.buffer(out.length) : nil;
  bool small = q && m == 8;
  auto pipe = small ? gpu.verify : (q ? gpu.q8 : gpu.fp);
  auto metal = [&] {
    @autoreleasepool {
      auto cmd = [gpu.queue commandBuffer];
      auto enc = [cmd computeCommandEncoder];
      [enc setComputePipelineState:pipe];
      uint32_t dims[] = {q ? 8u : 16u, unsigned(k), unsigned(n), unsigned(m)};
      [enc setBytes:dims length:sizeof(dims) atIndex:3];
      Buffer src = xb;
      for (int i = 0; i < d; i++) {
        Buffer next = (d - i) % 2 ? out : scratch;
        [enc setBuffer:packed[i] offset:0 atIndex:0];
        [enc setBuffer:src offset:0 atIndex:1];
        [enc setBuffer:next offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(n / (small ? 16 : 64),
                                              (m + 63) / 64, 1)
            threadsPerThreadgroup:MTLSizeMake(small ? 32 : 128, 1, 1)];
        src = next;
      }
      [enc endEncoding];
      [cmd commit];
      [cmd waitUntilCompleted];
      check(cmd.status == MTLCommandBufferStatusCompleted, "Metal", cmd.error);
    }
  };
  Dict *mt = measure(metal, ops);
  validate(mt, s, ref, [&](int i, int j) {
    return ((float *)out.contents)[i * n + j];
  });
  Dict *row = [@{
    @"m" : @(m),
    @"k" : @(k),
    @"n" : @(n),
    @"depth" : @(d),
    @"weight_bits" : @(q ? 8 : 16),
    @"metal" : mt
  } mutableCopy];
  NSData *spec = specification(s, q, w);
  check([spec writeToURL:file atomically:NO], "write model");
  w.clear();
  double start = now();
  NSURL *url = [MLModel compileModelAtURL:file error:&e];
  check(url != nil, "compile", e);
  row[@"compile_us"] = @(now() - start);
  NSFileManager *fm = [NSFileManager defaultManager];
  check([fm removeItemAtURL:file error:&e], "cleanup source", e);
  for (NSString *key in @[ @"cpu", @"all", @"cpu_ane", @"memory" ]) {
    @autoreleasepool {
      auto cfg = [MLModelConfiguration new];
      cfg.computeUnits = [key isEqual:@"cpu"] ? MLComputeUnitsCPUOnly
                         : [key isEqual:@"all"]
                             ? MLComputeUnitsAll
                             : MLComputeUnitsCPUAndNeuralEngine;
      double t = now();
      bool memory = [key isEqual:@"memory"];
      MLModelAsset *asset =
          memory ? [MLModelAsset modelAssetWithSpecificationData:spec error:&e]
                 : [MLModelAsset modelAssetWithURL:url error:&e];
      check(asset != nil, "asset", e);
      auto model = memory ? loadMemory(asset, cfg)
                          : [MLModel modelWithContentsOfURL:url
                                              configuration:cfg
                                                      error:&e];
      check(model != nil, "load", e);
      double load = now() - t;
      MLMultiArray *y = nil;
      auto predict = [&] {
        @autoreleasepool {
          NSError *err = nil;
          auto result = [model predictionFromFeatures:input error:&err];
          check(result != nil, "predict", err);
          y = [result featureValueForName:@"y"].multiArrayValue;
        }
      };
      Dict *stats = measure(predict, ops);
      stats[@"load_us"] = @(load);
      check(y.count == m * n && y.dataType == MLMultiArrayDataTypeFloat16,
            "output");
      auto values = (Half *)y.dataPointer;
      int step = y.strides[1].intValue, col = y.strides[3].intValue;
      validate(stats, s, ref,
               [&](int i, int j) { return values[j * step + i * col]; });
      stats[@"preferred"] = placement(asset, cfg);
      row[key] = stats;
      if ([key isEqual:@"cpu_ane"]) {
        row[@"pair"] = overlap(predict, metal);
      }
    }
  }
  check([fm removeItemAtURL:url error:&e], "cleanup", e);
  return row;
}

int main(int argc, char **argv) {
  @autoreleasepool {
    bool images = argc == 3 && string(argv[2]) == "--images";
    check(argc == 2 || images, "workdir [--images]");
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
    NSURL *file = [[NSURL fileURLWithPath:@(argv[1])]
        URLByAppendingPathComponent:@"projection.mlmodel"];
    GPU gpu;
    NSMutableArray *rows = [NSMutableArray array];
    vector<Shape> shapes;
    if (images) {
      for (int m : {256, 512, 1024}) {
        shapes.push_back({m, 3072, 3072, 1});  // Klein attention output
        shapes.push_back({m, 4096, 12288, 1}); // Ideogram Qwen3 gate/up
      }
    } else {
      shapes = {{8, 64, 64, 1}};
      for (int m : {8, 16, 32, 64}) {
        for (int n : {2048, 4096, 6144, 8192})
          shapes.push_back({m, 2048, n, 1});
        shapes.push_back({m, 4096, 4096, 1});
        shapes.push_back({m, 2048, 2048, 5});
      }
      for (int m : {128, 512, 1024}) {
        shapes.push_back({m, 2560, 9728, 1});
        shapes.push_back({m, 3072, 3072, 1});
        shapes.push_back({m, 12288, 3072, 1});
        shapes.push_back({m, 4096, 12288, 1});
        shapes.push_back({m, 4608, 12288, 1});
      }
    }
    for (Shape s : shapes) {
      for (bool q : {false, true}) {
        if (images && !q) continue;
        @autoreleasepool {
          auto row = bench(gpu, file, s, q);
          [rows addObject:row];
        }
      }
    }
    struct rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    NSDictionary *report = @{
      @"device" : gpu.device.name,
      @"os" : NSProcessInfo.processInfo.operatingSystemVersionString,
      @"peak_rss_bytes" : @(usage.ru_maxrss),
      @"rows" : rows
    };
    auto json = [NSJSONSerialization dataWithJSONObject:report
                                                options:NSJSONWritingSortedKeys
                                                  error:nil];
    check(json != nil, "json");
    fwrite(json.bytes, 1, json.length, stdout);
    puts("");
  }
}
