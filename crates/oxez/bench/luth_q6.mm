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
      NSString *shader = [NSString stringWithContentsOfFile:@"luth_q6.metal"
                               encoding:NSUTF8StringEncoding error:&err];
      if (!shader || !queue) return 1;
      auto lib = [dev newLibraryWithSource:shader options:nil error:&err];
      if (!lib) { NSLog(@"%@", err); return 1; }

      unsigned stride;
      unsigned short table[1024];
      if (fread(&stride,4,1,stdin)!=1 || (stride && (stride<108 || stride>268)) ||
          fread(table,2,1024,stdin)!=1024) return 2;
      for (unsigned i=0; i<1024; ++i) {
        unsigned len=table[i]>>8;
        if (len<2 || len>5 || (table[i]&255)>15 ||
            table[i]!=table[i&((1u<<len)-1)]) return 2;
      }
      bool full=!stride;
      const unsigned lanes=full ? 130560*8 : 32*16384, bytes=lanes*210;
      auto alloc=[&](size_t n) {
        return [dev newBufferWithLength:n options:MTLResourceStorageModeShared];
      };
      // Up to 424 five-bit symbols and a final vector lookahead.
      auto coded=alloc(lanes*268+272), plain=alloc(bytes), out=alloc(bytes);
      auto index=alloc(lanes/32*8);
      if (!coded || !plain || !out || !index) return 1;
      auto offsets=static_cast<unsigned *>(index.contents);
      auto src=static_cast<unsigned char *>(coded.contents);
      auto ref=static_cast<unsigned char *>(plain.contents);
      unsigned used=0;
      for (unsigned i=0;i<lanes/32;++i) {
        if (full && (fread(&stride,4,1,stdin)!=1 || stride<108 || stride>268)) return 2;
        offsets[2*i]=used;
        offsets[2*i+1]=stride;
        if (full || !i) {
          if (fread(src+used,32,stride,stdin)!=stride ||
              fread(ref+i*6720,1,6720,stdin)!=6720) return 2;
        } else {
          memcpy(src+used,src,32*stride);
          memcpy(ref+i*6720,ref,6720);
        }
        used+=32*stride;
      }
      printf("raw=%u streams=%u index=%lu\n",bytes,used,(unsigned long)index.length);
      for (NSString *name in @[@"raw",@"scalar",@"luth",@"luth",@"scalar",@"raw"]) {
        auto fn = [lib newFunctionWithName:name];
        auto state = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!state || state.threadExecutionWidth!=32) return 1;
        bool decode = ![name isEqualToString:@"raw"];
        for (int trial=0; trial<12; ++trial) {
          memset(out.contents,0,bytes);
          auto cmd = [queue commandBuffer];
          auto enc = [cmd computeCommandEncoder];
          [enc setComputePipelineState:state];
          [enc setBuffer:(decode ? coded : plain) offset:0 atIndex:0];
          [enc setBuffer:out offset:0 atIndex:1];
          if (decode) {
            [enc setBytes:table length:sizeof(table) atIndex:2];
            [enc setBuffer:index offset:0 atIndex:3];
          }
          [enc dispatchThreads:MTLSizeMake(lanes,1,1) threadsPerThreadgroup:MTLSizeMake([name isEqualToString:@"luth"] ? 256 : 32,1,1)];
          [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
          if (cmd.status!=MTLCommandBufferStatusCompleted || memcmp(out.contents,plain.contents,bytes)) return 3;
          if (trial>=5) printf("%s %.5f ms %.4f GB/s\n",name.UTF8String,1e3*(cmd.GPUEndTime-cmd.GPUStartTime),bytes*1e-9/(cmd.GPUEndTime-cmd.GPUStartTime));
        }
      }
      return 0;
    }
#endif
    return 77;
  }
}
