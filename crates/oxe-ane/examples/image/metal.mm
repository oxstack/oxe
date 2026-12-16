#import <Metal/Metal.h>
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <libproc.h>
#include <mach/mach.h>
#include <sys/resource.h>
#include <unistd.h>
#include <vector>

using Buffer = id<MTLBuffer>;

extern "C" void resources(int64_t *values) {
  struct rusage usage{};
  getrusage(RUSAGE_SELF, &usage);
  values[0] = usage.ru_maxrss;
  mach_port_name_array_t names;
  mach_port_type_array_t types;
  mach_msg_type_number_t nn, nt;
  auto task = mach_task_self();
  if (mach_port_names(task, &names, &nn, &types, &nt) != KERN_SUCCESS)
    abort();
  values[1] = nn;
  vm_deallocate(task, (vm_address_t)names, nn * sizeof(*names));
  vm_deallocate(task, (vm_address_t)types, nt * sizeof(*types));
  proc_fdinfo fds[1024];
  int bytes = proc_pidinfo(getpid(), PROC_PIDLISTFDS, 0, fds, sizeof(fds));
  if (bytes <= 0 || bytes == sizeof(fds))
    abort();
  values[2] = bytes / sizeof(*fds);
}

// Same resident panel16 layout and launch geometry as examples/ane_probe.
extern "C" double baseline(int m, int k, int count, const _Float16 **weights,
                           const float *x, float *ref, float *gpu,
                           double *setup) {
  @autoreleasepool {
    using namespace std::chrono;
    const int n = 12288;
    std::vector<float> w(k * n), g(m * n), u(m * n);
    for (int i = 0; i < count; ++i) {
      int a = i == 2 ? n : k, b = i == 2 ? k : n;
      std::copy_n(weights[i], k * n, w.data());
      cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, m, b, a, 1,
                  i == 2 ? g.data() : x, a, w.data(), a, 0,
                  i == count - 1 ? ref
                  : i            ? u.data()
                                 : g.data(),
                  b);
      if (i == 1)
        for (int j = 0; j < m * n; ++j)
          g[j] = g[j] / (1 + std::exp(-g[j])) * u[j];
    }
    auto start = steady_clock::now();
    auto device = MTLCreateSystemDefaultDevice();
    auto queue = [device newCommandQueue];
    NSString *src = @"#include <metal_stdlib>\nusing namespace metal;\n#define "
                    @"RESIDENT_PANEL 1\n";
    src = [src stringByAppendingString:
                   [NSString stringWithContentsOfFile:
                                 @"crates/kernels-sys/csrc/apple_matrix.metal"
                                             encoding:NSUTF8StringEncoding
                                                error:nullptr]];
    src = [src stringByAppendingString:
                   @"\nkernel void swiglu(device float *g, device float *u, "
                   @"uint i [[thread_position_in_grid]]) { "
                   @"g[i]=g[i]/(1.f+exp(-g[i]))*u[i]; }"];
    NSError *error = nil;
    auto lib = [device newLibraryWithSource:src options:nil error:&error];
    if (!lib) {
      NSLog(@"%@", error);
      abort();
    }
    auto pipe = [&](NSString *name) {
      auto p = [device
          newComputePipelineStateWithFunction:[lib newFunctionWithName:name]
                                        error:nullptr];
      if (!p)
        abort();
      return p;
    };
    auto panel = pipe(@"panel16"), act = pipe(@"swiglu");
    auto alloc = [&](int bytes) {
      auto buf = [device newBufferWithLength:bytes
                                     options:MTLResourceStorageModeShared];
      if (!buf)
        abort();
      return buf;
    };
    Buffer input = alloc(m * k * 4), gate = alloc(m * n * 4),
           up = alloc(m * n * 4), down = alloc(m * k * 4);
    memcpy(input.contents, x, m * k * 4);
    Buffer packed[3];
    for (int i = 0; i < count; ++i) {
      int a = i == 2 ? n : k, b = i == 2 ? k : n;
      packed[i] = alloc(k * n * 2);
      auto dst = (_Float16 *)packed[i].contents;
      for (int r = 0; r < b; ++r)
        for (int j = 0; j < a; ++j)
          dst[r / 64 * 64 * a + j / 32 * 2048 + r % 64 * 32 + j % 32] =
              weights[i][r * a + j];
    }
    *setup = duration<double, std::milli>(steady_clock::now() - start).count();
    std::vector<double> times;
    for (int t = -2; t < 7; ++t) {
      start = steady_clock::now();
      auto cmd = [queue commandBuffer];
      auto enc = [cmd computeCommandEncoder];
      for (int i = 0; i < count; ++i) {
        unsigned a = i == 2 ? n : k, b = i == 2 ? k : n;
        uint32_t dims[] = {16, a, b, unsigned(m)};
        [enc setComputePipelineState:panel];
        [enc setBytes:dims length:sizeof(dims) atIndex:3];
        [enc setBuffer:packed[i] offset:0 atIndex:0];
        [enc setBuffer:(i == 2 ? gate : input) offset:0 atIndex:1];
        [enc setBuffer:(i == 2 ? down : i ? up : gate) offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(b / 64, m / 64, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (i == 1) {
          [enc setComputePipelineState:act];
          [enc setBuffer:gate offset:0 atIndex:0];
          [enc setBuffer:up offset:0 atIndex:1];
          [enc dispatchThreads:MTLSizeMake(m * n, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
      }
      [enc endEncoding];
      [cmd commit];
      [cmd waitUntilCompleted];
      if (cmd.status != MTLCommandBufferStatusCompleted)
        abort();
      double ms =
          duration<double, std::milli>(steady_clock::now() - start).count();
      if (t == -2)
        setup[1] = ms;
      if (t >= 0)
        times.push_back(ms);
    }
    memcpy(gpu, (count == 1 ? gate : down).contents,
           m * (count == 1 ? n : k) * 4);
    std::sort(times.begin(), times.end());
    return times[3];
  }
}
