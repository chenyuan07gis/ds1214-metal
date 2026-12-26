// Diagnostic only. Splitting buffers adds overhead, so only compare like-sized passes.
#include <map>
bool measuring = false;
vector<pair<S, id<MTLCommandBuffer>>> marks;
void boundary(const char *label) {
  if (!measuring)
    return;
  [enc endEncoding];
  [cb commit];
  marks.emplace_back(label, cb);
  cb = [queue41 commandBuffer];
  enc = [cb computeCommandEncoder];
}
void summarize(u n) {
  map<S, double> totals;
  for (auto &sample : marks) {
    auto b = sample.second;
    [b waitUntilCompleted];
    require(!b.error, "timing buffer");
    totals[sample.first] += 1000. * (b.GPUEndTime - b.GPUStartTime);
  }
  printf("GPU rows %u", n);
  for (auto &p : totals)
    printf(" %s=%.3f", p.first.c_str(), p.second);
  printf("\n");
  marks.clear();
}
int reuseMode = 0, projMode = 0;
#include "expert_modes.inc"
bool pairAt(int i, u n) {
  if (fuseAt(i, n))
    return true;
  return n >= 2 && (reuseMode == 1 || (reuseMode == 2 && layout[i] == "222") ||
                    ((reuseMode == 3 || reuseMode == 4) && n >= 4));
}
bool projectAt(int id, u n) {
  return n >= 2 && (projMode == 1 || (projMode == id) || (projMode == 3 && n >= 3) ||
                    (projMode == 5 && id != 2));
}
