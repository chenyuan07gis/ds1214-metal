void checkMatrixKernels() {
  for (S k : {"groupTokens", "residualUp222", "multiUp", "multiQuant", "multiDown"})
    require(pipes.count(k) > 0, "missing matrix kernel " + k);
  for (S k : {"multiUp", "multiDown"})
    require(pipes.at(k).maxTotalThreadsPerThreadgroup >= 1024, "threadgroup capacity " + k);
}
// One dispatch plan per layer. The GPU may issue zero matrix groups.
// All three indirect dispatches use the same compact list; no CPU readback.
struct ExpertGroups {
  u slots, cut;
  bool indirect;
  B plans, other, grid, mid;
  ExpertGroups(u count, u threshold, bool dynamic)
      : slots(count), cut(threshold), indirect(dynamic), plans(tmp("occurrences")),
        other(tmp("residual")), grid(tmp("matrixGrid")), mid(tmp("beforeQ2")) {}
  void sortRoutes(B ids, B pairs) {
    go("groupTokens", 64, 64, {ids, pairs, plans, other, ints({slots}), ints({cut}), grid});
  }
  void dispatch(S name, u stage, u threads, u columns, initializer_list<A> args) {
    if (!indirect) {
      go(name, (slots / cut) * threads, threads, args, columns);
      return;
    }
    [enc setComputePipelineState:pipes.at(name)];
    u i = 0;
    for (auto &a : args)
      [enc setBuffer:a.b offset:a.off atIndex:i++];
    [enc dispatchThreadgroupsWithIndirectBuffer:grid
                           indirectBufferOffset:stage * 12
                          threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
  }
  void up(B rw, B x, B w, B s, B b, B v, B t, B z, B dest) {
    auto size = ints({cut});
    dispatch("multiUp", 0, 1024, 144, {plans, rw, size, x, w, s, b, v, t, z, mid});
    dispatch("multiQuant", 1, 32, 72, {plans, mid, dest, size});
  }
  void down(B x, B w, B s, B b, B dest) {
    dispatch("multiDown", 2, 1024, 160, {plans, x, w, s, b, dest, ints({cut})});
  }
};
