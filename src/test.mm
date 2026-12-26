#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
id<MTLDevice> gpu;
id<MTLLibrary> compile(NSString *file) {
  NSError *err = nil;
  auto opts = [MTLCompileOptions new];
  opts.mathMode = MTLMathModeSafe;
  NSString *src = [NSString stringWithContentsOfFile:file encoding:NSUTF8StringEncoding error:&err];
  auto lib = src ? [gpu newLibraryWithSource:src options:opts error:&err] : nil;
  if (!lib)
    fprintf(stderr, "%s: %s\n", file.UTF8String, err.localizedDescription.UTF8String);
  return lib;
}
#ifndef MAIN
int main(int argc, char **argv) {
  @autoreleasepool {
    gpu = MTLCreateSystemDefaultDevice();
    int fails = 0;
    for (int i = 1; i < argc; i++)
      @autoreleasepool {
        if (!compile(@(argv[i])))
          fails++;
      }
    printf("%d libraries, %d failed\n", argc - 1, fails);
    return fails;
  }
}
#endif
