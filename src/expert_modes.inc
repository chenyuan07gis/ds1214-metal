// Test the shared layout independently of the routed kernels. A bit per
// layout selects fused gate/up/down, bit 3 also enables it for narrow batches.
int sharedMode = 0, affineMask = 0;
bool fuseAt(int i, u n) {
  int bit = layout[i] == "222" ? 1 : layout[i] == "322" ? 2 : 4;
  return (affineMask & bit) && (n >= 4 || (affineMask & 8)) && reuseMode != 4;
}
struct SharedMatrix {
  B codes, scale;
};
SharedMatrix tiles[40][3];
void configureExperts(int mode, int mask) {
  require(mode >= 0 && mode <= 2 && mask >= 0 && mask < 16, "expert modes");
  affineMask = mask;
  if (mode == sharedMode)
    return;
  for (auto &layer : tiles)
    for (auto &m : layer)
      m = {};
  sharedMode = mode;
  if (!mode)
    return;
  double start = timer();
  for (int i = 0; i < 40; i++)
    @autoreleasepool {
      begin();
      for (int j = 0; j < 3; j++) {
        S key = prefix(i) + "ffn.shared_experts.w" + to_string(j + 1);
        auto &m = tiles[i][j];
        m.codes = alloc(mode == 1 ? 2 * cells : cells);
        m.scale = alloc(cells / 32);
        go("tileShared", cells / 4, 256,
           {weight(key + ".weight"), weight(key + ".scales"), m.codes, m.scale,
            ints({j == 1 ? 2304u : 5120u, u(mode)})});
      }
      end();
    }
  printf("shared tiles %d %.3f s %.3f GiB allocated\n", mode, timer() - start,
         gpu.currentAllocatedSize / 1073741824.);
}
