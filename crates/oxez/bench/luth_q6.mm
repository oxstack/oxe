// clang++ -std=c++17 -fobjc-arc -framework Metal -framework Foundation luth_q6.mm -o luth
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstring>
int main() {
  @autoreleasepool {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
    if (@available(macOS 15.0, *)) {
      auto dev = MTLCreateSystemDefaultDevice();
      auto queue = [dev newCommandQueue];
      NSError *err = nil;
      NSString *src = [NSString stringWithContentsOfFile:@"luth_q6.metal"
                               encoding:NSUTF8StringEncoding error:&err];
      if (!src || !queue) return 1;
      auto lib = [dev newLibraryWithSource:src options:nil error:&err];
      if (!lib) { NSLog(@"%@", err); return 1; }
      const unsigned lanes = 32*16384, bytes = lanes*210;
      unsigned stride;
      unsigned short table[1024];
      if (fread(&stride,4,1,stdin)!=1 || stride<108 || stride>268 ||
          fread(table,2,1024,stdin)!=1024) return 2;
      for (auto v : table) if ((v>>8)>5 || (v>>8)<2) return 2;
      // Pad the last stream to cover even malformed input with all 5-bit entries.
      auto coded = [dev newBufferWithLength:lanes*stride+268 options:MTLResourceStorageModeShared];
      auto plain = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
      auto out = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
      if (!coded || !plain || !out) return 1;
      for (id<MTLBuffer> buf in @[coded,plain]) {
        unsigned tile = 32*(buf==coded ? stride : 210);
        auto p = static_cast<unsigned char *>([buf contents]);
        if (fread(p,1,tile,stdin)!=tile) return 2;
        for (unsigned i=1; i<lanes/32; ++i) memcpy(p+i*tile,p,tile);
      }
      for (NSString *name in @[@"raw",@"luth",@"luth",@"raw"]) {
        auto fn = [lib newFunctionWithName:name];
        auto state = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!state || state.threadExecutionWidth!=32) return 1;
        bool decode = [name isEqualToString:@"luth"];
        for (int trial=0; trial<6; ++trial) {
          memset(out.contents,0,bytes);
          auto cmd = [queue commandBuffer];
          auto enc = [cmd computeCommandEncoder];
          [enc setComputePipelineState:state];
          [enc setBuffer:(decode ? coded : plain) offset:0 atIndex:0];
          [enc setBuffer:out offset:0 atIndex:1];
          if (decode) {
            [enc setBytes:table length:sizeof(table) atIndex:2];
            [enc setBytes:&stride length:4 atIndex:3];
          }
          [enc dispatchThreads:MTLSizeMake(lanes,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
          [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
          if (cmd.error || memcmp(out.contents,plain.contents,bytes)) return 3;
          if (trial) printf("%s %.4f GB/s\n",name.UTF8String,bytes*1e-9/(cmd.GPUEndTime-cmd.GPUStartTime));
        }
      }
      return 0;
    }
#endif
    return 77;
  }
}
