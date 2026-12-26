#include <cmath>
#include <pthread/qos.h>
#define MAIN
#import "test.mm"

#include <unistd.h>
#include <fcntl.h>
#include <unordered_map>
#include <vector>
#include <string>
#include <algorithm>
#include <chrono>
#include <fstream>
using namespace std;
using B = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;
using S = string;
using u = uint32_t;
using U = uint64_t;
id<MTLCommandQueue> queue41;
id<MTLCommandBuffer> cb;
id<MTLComputeCommandEncoder> enc;
unordered_map<S, Pipeline> pipes;
unordered_map<S, B> buf;
unordered_map<S, int> files;
NSDictionary *weights, *plan;
double timer() {
  return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count();
}
void require(bool b, S msg) {
  if (!b) {
    fprintf(stderr, "Failed %s\n", msg.c_str());
    exit(1);
  }
}
NSString *str(const S &s) { return @(s.c_str()); }
B alloc(size_t n) {
  B b = [gpu newBufferWithLength:max(n, size_t(32)) options:MTLResourceStorageModeShared];
  require(b != nil, "buffer " + to_string(n));
  return b;
}
B tmp(S n, size_t len = 1024 * 1024) {
  auto &b = buf[n];
  if (!b)
    b = alloc(len);
  return b;
}
B localTable(S n, size_t more = 0) {
  auto &b = buf["ref" + n];
  if (!b) {
    auto data = [NSData dataWithContentsOfFile:str("tables/" + n)];
    require(data != nil, "lookup " + n);
    b = alloc(data.length + more);
    memcpy(b.contents, data.bytes, data.length);
  }
  return b;
}
int getfd(NSString *s) {
  S file = s.UTF8String;
  if (!files.count(file)) {
    int f = open(file.c_str(), O_RDONLY);
    require(f >= 0, file);
    fcntl(f, F_NOCACHE, 1);
    files[file] = f;
  }
  return files[file];
}
void readW(S name, B b, U start = 0, U len = 0, U offset = 0) {
  NSArray *entry = weights[str(name)];
  require(entry != nil, name);
  int f = getfd(entry[0]);
  U size = [entry[2] unsignedLongLongValue];
  if (!len)
    len = size;
  require(start + len <= size && offset + len <= b.length, "read bounds " + name);
  U pos = [entry[1] unsignedLongLongValue] + start;
  while (len) {
    auto got = pread(f, (char *)b.contents + offset, min(len, 256ull << 20), pos);
    require(got > 0, "read " + name);
    offset += got;
    pos += got;
    len -= got;
  }
}
B weight(S n) {
  auto &b = buf[n];
  if (!b) {
    U bytes = [weights[str(n)][2] unsignedLongLongValue];
    require(bytes && bytes < 2000000000, n);
    b = alloc(bytes);
    readW(n, b);
  }
  return b;
}
void library(S file) {
  auto lib = compile(str(file));
  require(lib != nil, file);
  for (NSString *n in lib.functionNames) {
    NSError *err = nil;
    auto pipe = [gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:n] error:&err];
    if (!pipe) {
      NSLog(@"%@", err);
      exit(1);
    }
    pipes[n.UTF8String] = pipe;
  }
}
// All commands finish before the next begin(). Keep small constants in
// one aligned, shared arena so each decode avoids hundreds of allocations.
u cursor = 0;
void begin() {
  cursor = 0;
  cb = [queue41 commandBuffer];
  enc = [cb computeCommandEncoder];
}
void end() {
  [enc endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
  if (cb.error) {
    NSLog(@"%@", cb.error);
    exit(1);
  }
  enc = nil;
  cb = nil;
}
struct A {
  B b;
  U off;
  A(B b, U off = 0) : b(b), off(off) {}
};
void go(S name, u n, u tg, initializer_list<A> args, u ny = 1, u ty = 1, u nz = 1) {
  auto ps = pipes.at(name);
  [enc setComputePipelineState:ps];
  // The initializer list holds strong references through the encoding call.
  __unsafe_unretained id<MTLBuffer> buffers[31];
  NSUInteger offsets[31];
  if (args.size() > 31)
    require(false, name + " argument count");
  NSUInteger i = 0;
  for (const auto &a : args) {
    if (a.off >= a.b.length)
      require(false, name + " bounds");
    buffers[i] = a.b;
    offsets[i++] = a.off;
  }
  [enc setBuffers:buffers offsets:offsets withRange:NSMakeRange(0, i)];
  [enc dispatchThreads:MTLSizeMake(n, ny, nz) threadsPerThreadgroup:MTLSizeMake(tg, ty, 1)];
}
A scalarBytes(const void *data, u bytes) {
  static B storage = alloc(8 * 1048576);
  u off = cursor;
  cursor += (bytes + 255) & ~255u;
  require(cursor <= storage.length, "scalar arena overflow");
  memcpy((char *)storage.contents + off, data, bytes);
  return {storage, off};
}
A ints(initializer_list<u> args) { return scalarBytes(args.begin(), args.size() * 4); }
A f32(float v) { return scalarBytes(&v, 4); }
const u cells = 5120 * 2304;
void convert(S name, int q) {
  const u batch = 16;
  U size = U(384) * cells;
  auto w = buf[name + ".weight"] = alloc(size * q / 8);
  auto s = buf[name + ".scales"] = alloc(size / 32);
  auto b = buf[name + ".biases"] = alloc(size / 32);
  B raw = tmp("raw", cells * batch / 2), sc = tmp("sc", cells * batch / 32);
  for (U j = 0; j < 384; j += batch)
    @autoreleasepool {
      readW(name + ".weight", raw, j * cells / 2, raw.length);
      readW(name + ".scales", sc, j * cells / 32, sc.length);
      begin();
      go("packQ", cells * batch / 2, 256,
         {raw, sc, {w, j * cells * q / 8}, {s, j * cells / 32}, {b, j * cells / 32}, ints({u(q)})});
      end();
    }
}
S prefix(int i) { return "layers." + to_string(i) + "."; }
S layout[40];
void load(int n) {
  auto start = timer();
  auto desc = [MTLResidencySetDescriptor new];
  NSError *err = nil;
  id<MTLResidencySet> set = [gpu newResidencySetWithDescriptor:desc error:&err];
  require(set != nil, "residency");
  [queue41 addResidencySet:set];
  [set requestResidency];
  for (int i = 0; i < n; i++)
    @autoreleasepool {
      S p = prefix(i);
      for (int j : {1, 3, 2}) {
        S key = p + "ffn.experts.w" + to_string(j);
        int q = [plan[str("language_model." + key)] intValue];
        require(q == 2 || q == 3, key);
        convert(key, q);
        layout[i] += to_string(q);
      }
      for (NSString *key in weights) {
        S name = key.UTF8String;
        if (name.rfind(p, 0) == 0 && name.find(".ffn.experts.") == S::npos &&
            name.find(".engram.embed.") == S::npos && name.find(".attn.wo_a.") == S::npos)
          weight(name);
      }
      localTable("wo" + to_string(i));
      localTable("ws" + to_string(i));
      for (auto &it : buf)
        if (it.second.length > 1024 * 1024 && ![set containsAllocation:it.second])
          [set addAllocation:it.second];
      [set commit];
      printf("layer %d %s %.2f s %.3f GiB\n", i, layout[i].c_str(), timer() - start,
             gpu.currentAllocatedSize / 1073741824.0);
    }
  weight("embed.weight");
  if (n == 40)
    weight("head.weight");
}

void common() {
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
  gpu = MTLCreateSystemDefaultDevice();
  queue41 = [gpu newCommandQueue];
  weights =
      [NSJSONSerialization JSONObjectWithData:[NSData dataWithContentsOfFile:@"tables/weights.json"]
                                      options:0
                                        error:nil];
  plan = [NSJSONSerialization JSONObjectWithData:[NSData dataWithContentsOfFile:@"plan.json"]
                                         options:0
                                           error:nil];
  for (int i = 0; i < 12; i++)
    library("gen/lib" + to_string(i) + ".metal");
  for (S s : {"q222", "q333", "q322", "select"})
    library("gen/" + s + ".metal");
  library("base.metal");
  library("score.metal");
}

B pool, keys;
int tableStart = -1;
A trig(bool sine, bool comp, int pos) {
  if (tableStart >= 0) {
    require(pos >= tableStart && pos < tableStart + 80, "rotary range");
    return {tmp("table" + to_string(2 * comp + sine), 80 * 128), 128ull * (pos - tableStart)};
  }
  {
    S key = string("trig") + to_string(comp) + to_string(sine) + to_string(pos % 2);
    B b = tmp(key, 128);
    auto table = (float *)b.contents;
    double base = comp ? 160000 : 10000;
    auto fix = [=](double turns) { return 32 * log(65536 / (turns * 2 * M_PI)) / log(base); };
    float lo = floor(fix(32)), hi = ceil(fix(1));
    for (int i = 0; i < 32; i++) {
      float freq = 1.f / float(pow(base, i / 32.));
      float smooth = 1.f - clamp((float(i) - lo) / (hi - lo), 0.f, 1.f);
      if (comp)
        freq = (freq / 16.f) * (1.f - smooth) + freq * smooth;
      double a = float(pos) * freq;
      table[i] = sine ? sin(a) : cos(a);
    }
    return b;
  }
}
B cache(int i, int j) {
  return tmp("cold" + to_string(i) + "_" + to_string(j), j == 1   ? 160 * 528
                                                         : j == 2 ? 131072 * 288
                                                         : j == 3 ? 131072 * 68
                                                                  : 2048);
}
B pending(int i, int j, int r) {
  return tmp("pending" + to_string(i) + "_" + to_string(j) + "_" + to_string(r), 2048);
}
void index41(int i, int pos, int row = -1, bool stageOnly = false, int parent = -2, u scratch = 0) {
  u r = row < 0 ? 0 : row;
  A xn(tmp("xn"), 10240ull * r), qr(tmp("qr"), 2560ull * r), ci(tmp("ci"), 2048ull * r),
      cand(tmp("cand"), 65536ull * r);
  auto carry = [&](int j) {
    int from = pos % 2 ? (parent == -2 ? row - 1 : parent) : row;
    return from < 0 ? cache(i, j) : pending(i, j, from);
  };
  S p = prefix(i) + "attn.", co = p + "compressor.", idx = p + "indexer.";
  int ratio = i < 20 ? 2 : 1;
  u total = (pos + 1) / ratio;
  B z = tmp("zero");
  auto mat = [&](S path, A x, B dst, u n, u k) {
    go("linearBF", 32 * n, 128, {x, weight(path + ".weight"), dst, ints({k})});
  };
  A cos = trig(false, true, pos), sin = trig(true, true, pos);
  if (i <= 20) {
    pool = cache(i, 2);
    keys = cache(i, 3);
    if (ratio == 2 && pos % 2 == 0) {
      mat(co + "wkv", xn, carry(4), 512, 5120);
      mat(co + "wgate", xn, carry(5), 512, 5120);
    } else {
      mat(co + "wkv", xn, tmp("fresh"), 512, 5120);
      if (ratio == 2) {
        mat(co + "wgate", xn, tmp("gate"), 512, 5120);
        go("compress2", 512, 256, {carry(4), carry(5), tmp("fresh"), tmp("gate"), tmp("lat")});
      } else
        go("castBF", 512, 256, {tmp("fresh"), tmp("lat")});
      go("rmsShort", 32, 32, {tmp("lat"), weight(co + "norm.weight"), tmp("latent"), ints({512})});
      mat(idx + "wk", tmp("latent"), tmp("ikf"), 128, 512);
      go("castBF", 128, 128, {tmp("ikf"), tmp("ikb")});
      go("rmsShort", 32, 32, {tmp("ikb"), weight(idx + "k_norm.weight"), tmp("ik"), ints({128})});
      auto cc = trig(false, true, pos + 1 - ratio), ss = trig(true, true, pos + 1 - ratio);
      go("F43", 16, 256, {tmp("ik"), cc, ss, tmp("kr")});
      go("F44", 128, 128, {tmp("kr"), {keys, (scratch ? scratch : total - 1) * 68ull}});
      go("F50", 64, 256, {tmp("latent"), cc, ss, tmp("cp")});
      go("F51", 512, 256, {tmp("cp"), {pool, (scratch ? scratch : total - 1) * 288ull}});
    }
  }
  if (stageOnly)
    return;
  if (total <= 512) {
    if (i == 2 || i == 20)
      go("sequence", 512, 256, {ci});
    return;
  }
  go("F45", 1280, 256, {qr, tmp("ia")});
  go("F46", 32768, 256,
     {tmp("ia"), weight(idx + "wq_b.weight"), weight(idx + "wq_b.scales"), z, z, z, z, tmp("iq"),
      tmp("ignore")});
  go("F47", 512, 256, {tmp("iq"), cos, sin, tmp("rqi")});
  go("quantIndex", 4096, 256, {tmp("rqi"), tmp("iq4")});
  go("indexWeights", 8192, 256, {xn, weight(idx + "weights_proj.weight"), tmp("iwb")});
  u width = i > 20 && total > 16384 ? 16384 : total;
  auto meta = ints({32, total, width, u(pos), u(ratio), 0});
  go("scoreRows", ((width + 7) / 8) * 128, 128,
     {tmp("iq4"), keys, tmp("iwb"), cand, meta, tmp("score")});
  go("selectRows", 1024, 1024,
     {tmp("score"), cand, ci, ints({width, 512, i > 20 && total > 16384 ? 2u : 0u})});
  if (i == 20 && total > 16384) {
    go("reduce8", (total + 7) / 8, 256, {tmp("score"), tmp("max8"), ints({total})});
    go("selectRows", 1024, 1024, {tmp("max8"), z, cand, ints({(total + 7) / 8, 2048, 1})});
  }
}
