// Rows [0,trunk) are the usual chain. Additional rows are alternative
// children of a trunk node. They never see their siblings, including during
// compressed-key selection. Cache placement and model position are distinct.
struct Paths {
  u trunk, n;
  array<u, 32> depth{};
  Paths(u count, const vector<u> &forks) : trunk(count - forks.size()), n(count) {
    require(count >= 1 && count <= 32 && forks.size() < count, "tree size");
    for (u j = 0; j < n; j++) {
      depth[j] = j < trunk ? j : forks[j - trunk];
      require(j < trunk || (depth[j] > 0 && depth[j] < trunk), "invalid branch");
    }
  }
  // Zero means use the ordinary chronological cache. New completed
  // compressed rows get a private physical slot past all trunk writes.
  u extra(u start, u r, u ratio) const {
    if (r < trunk || (start + depth[r] + 1) % ratio)
      return 0;
    return (start + trunk) / ratio + r - trunk;
  }
};
int contractMode = 0;
double branchMin = 0;
int branchCap = 2;
void makeBranches(vector<u> &ids, vector<u> &forks, u pos) {
  if (branchMin <= 0 || ids.size() >= 6 || ids.size() < 2 || pos < 32770)
    return;
  auto props = (u *)tmp("proposal").contents;
  auto conf = (float *)tmp("confidence").contents;
  vector<pair<double, u>> choices;
  double prefix = 1;
  for (u d = 1; d < ids.size(); d++) {
    double mass = prefix * conf[5 + d - 1];
    u alt = props[5 + d - 1];
    if (alt < vocab && alt != 1 && alt != ids[d] && mass >= branchMin)
      choices.emplace_back(-mass, d);
    prefix *= conf[d - 1];
  }
  sort(choices.begin(), choices.end());
  for (auto candidate : choices) {
    u d = candidate.second;
    if (ids.size() == 6 || forks.size() >= u(branchCap))
      break;
    forks.push_back(d);
    ids.push_back(props[5 + d - 1]);
  }
}
