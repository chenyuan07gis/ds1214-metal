// Exercise the real host dispatch without loading a production model.
#define COHORT_TEST
// clang-format off
#include "parallel.mm"
#include "expert_test.inc"
// clang-format on

int main() {
  @autoreleasepool {
    initGPU();
    wideBuffers();
    for (auto path : {"gen/q222.metal", "tune/pair.metal", "fused/shared.metal",
                      "fused/affine.metal", "lanes/pack.metal", "cohort/matrix.metal"})
      library(path);
    checkMatrixKernels();
    for (u n = 2; n <= 6; n++)
      if (!pipes.count(kernel(11, n)))
        loadFamily(kernel(11, n));
    loadFamily("F14");
    mt19937 gen(779);
    laneMode = 31;
    sharedMode = 2;
    affineMask = 11;
    contractMode = 3;
    reuseMode = 3;
    layout[0] = "222";
    S f = prefix(0) + "ffn.";
    buf[f + "gate.weight"] = alloc(384 * 5120 * 2);
    auto bias = (float *)tmp("refbias0").contents;
    for (int j = 0; j < 384; j++)
      bias[j] = j < 6 ? 10 : -10;
    for (u i = 0; i < 3; i++) {
      S key = f + "experts.w" + to_string(i + 1);
      auto w = buf[key + ".weight"] = alloc(cells * 6 / 4);
      for (u j = 0; j < w.length / 4; j++)
        ((u *)w.contents)[j] = gen();
      for (S part : {".scales", ".biases"}) {
        auto v = buf[key + part] = alloc(6 * cells / 32);
        for (u j = 0; j < v.length / 2; j++)
          ((uint16_t *)v.contents)[j] = (gen() & 0x807f) | (120 << 7);
      }
      tiles[0][i] = {alloc(cells), alloc(cells / 32)};
    }
    for (u j = 0; j < 6 * 5120; j++)
      ((uint16_t *)tmp("xn").contents)[j] = (gen() & 0x807f) | (124 << 7);
    for (u n = 2; n <= 6; n++) {
      minGroup = 0;
      begin();
      experts(n, 0);
      end();
      auto ptr = (char *)tmp("ff").contents;
      vector<char> result(ptr, ptr + 10240 * n);
      require(any_of(result.begin(), result.end(), [](char v) { return v != 0; }),
              "nonzero test output");
      minGroup = n;
      for (indirect = 0; indirect < 2; indirect++)
        for (projections = 1; projections <= 3; projections++) {
          memset(ptr, 0xcd, result.size());
          begin();
          experts(n, 0);
          end();
          require(*(u *)tmp("matrixGrid").contents == 6, "routing");
          require(!memcmp(ptr, result.data(), result.size()), "host integration");
        }
    }
    puts("30/30 production dispatch tests passed");
  }
}
