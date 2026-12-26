// Large batches stay resident across all 40 layers. Only the specific
// matrix dispatches with a fixed SIMD fragment shape need row tiling.
// Strides are bytes per token. A zero stride binds a read-only matrix.
void tiled(u count, u block, const S &name, u grid, u threads, initializer_list<A> args,
           initializer_list<u> strides, u ny = 1, u ty = 1) {
  if (count <= 6) {
    go(name, grid, threads, args, ny, ty);
    return;
  }
  require(count % block == 0 && args.size() == strides.size(), "matrix tile");
  auto ps = pipes.at(name);
  [enc setComputePipelineState:ps];
  for (u j = 0; j < count; j += block) {
    u i = 0;
    for (auto &a : args) {
      U stride = strides.begin()[i], offset = a.off + stride * j;
      require(offset < a.b.length && offset + stride * block <= a.b.length, "tile bounds " + name);
      [enc setBuffer:a.b offset:offset atIndex:i++];
    }
    [enc dispatchThreads:MTLSizeMake(grid, ny, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, ty, 1)];
  }
}
void wideBuffers() {
  // Allocate before any narrow prefill or reset. tmp() caches by name.
  for (auto k : {"state", "afterE", "hout"})
    tmp(k, 32 * 40960);
  for (auto k : {"q", "oq", "cand", "max8"})
    tmp(k, 32 * 65536);
  tmp("ekv", 32 * 51200);
  tmp("hq", 32 * 6 * 2304 * 4);
  tmp("terms", 32 * 6 * 5120 * 2);
  tmp("scoresAll", 32 * vocab * 4);
  tmp("batchedPV", 32 * 5 * 32768 * 4);
  tmp("rowScores", 32 * 131072 * 4);
}
